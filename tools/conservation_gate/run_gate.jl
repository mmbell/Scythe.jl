#!/usr/bin/env julia
# Conservation gate: one small model case per geometry, one table of conservation residuals.
# Run before long cluster launches; see README.md in this directory.
#
#   julia --project=<env> tools/conservation_gate/run_gate.jl --out <fresh dir>
#         [--members a,b] [--threads 2] [--list] [--post-only] [--strict]
#         [--simulations <dir>] [--project <env>]
#
# What it reads (nothing is re-derived; every number is the model's own census):
#   * dry mass, energy    : the DOMAIN census time series `census_domain.nc` (src/energy_budget.jl),
#                           read with `Scythe.read_census` -- over the nest directories for a
#                           nested member, which sums the patches' nominal regions to the whole
#                           domain. Per report interval: rho_d_budget / rho_d_int (no source) and
#                           E_budget / E_int (the change of int(E_t + alpha_e TKE) minus every
#                           booked source: surface fluxes, radiation, sponge, precipitation energy,
#                           diffusion), summed over the intervals. The energy column is therefore a
#                           budget RESIDUAL on every geometry.
#   * total-water budget  : the model's `Scythe: domain census` line in scythe_out.log ("water
#                           anchor: int rho_w=.. budget=.. (src=..)") on a single patch; on a nest,
#                           where each patch prints its own nominal region, the same rows from
#                           census_domain.nc summed over the nest directories. budget = (change of
#                           the domain water anchor) - (surface source: moisture flux and
#                           sedimentation through the ground).
#   * minima, rain        : the comprehensive NetCDF output (every patch of a nest).
# COVERAGE: the census has a row at every output time and one at the run's end (the final
# state is recorded after the last step, `census_final_record!`), so a member runs exactly its
# nominal duration and the census covers [0, duration]; the table prints the window. (Until
# 2026-12-16 the run's last output interval had no row and each member ran one output interval
# past its duration to cover the same window: the window, and so every number, means the same.)
#
# No resource settings live in the case configs: threads and the output root are flags here.

using Scythe
using Printf
using NCDatasets

const REPO = dirname(dirname(@__DIR__))

# ------------------------------------------------------------------------------------------
# THRESHOLDS: ONE TABLE, PROVISIONAL (the author sets the final ones). All relative and
# dimensionless: dry mass = |sum of interval budgets| / final int rho_d; water = |sum of
# interval budgets| / final domain water; energy = |sum of interval budget residuals| / final
# int E. A member whose metric exceeds its limit is flagged EXCEEDS in the table. Exit status is
# unchanged unless --strict is given (the gate fails hard only on a failed run or a non-finite
# value).
# ------------------------------------------------------------------------------------------
# Set from the measurements of 2026-12-14 (run_integ: one run per member, 2 threads, shared
# loaded laptop; integration branch of census-mass-energy + nest-border-relax) with the rule of
# the first version: dry mass and water at >= 30x the measured value, energy at 3-5x, and a
# rounding floor where the value is at rounding (1e-12 dry mass and energy, 1e-10 water).
const THRESHOLDS = Dict{String,NamedTuple}(
    #                dry mass   water budget  energy residual
    #                (measured: +3.2e-16 / 7.6e-13 / -1.8e-15: all at rounding)
    "xz_rirk_ice" => (dry = 1e-12, water = 1e-10, energy = 1e-12),
    #                (measured: +4.2e-10 / 1.4e-8 / +2.0e-10)
    "axisym"      => (dry = 1.5e-8, water = 5e-7, energy = 8e-10),
    #                (2026-12-14, the condensate nest register: auto is now dg_condensate on
    #                 nests; measured +5.6e-6 / 9.2e-5 / -8.2e-6 against the spline water's
    #                 +1.4e-5 / 4.3e-4 / -6.0e-6. What is left is the nest's own spline
    #                 exchange (the vapor, dry mass and E_t: nest_mass_refit and
    #                 nest_border_relax off); the register's own books close to rounding.
    #                 Dry and water re-set at >= 30x, energy kept)
    "axisym_nest" => (dry = 2e-4, water = 3e-3, energy = 2.5e-5),
    #                (measured: +4.3e-16 / 4.2e-15 / -6.1e-17: all at rounding)
    "rrr_box"     => (dry = 1e-12, water = 1e-10, energy = 1e-12),
    #                (measured: +1.2e-10 / 2.8e-9 / +1.6e-11)
    "rlr_bubble"  => (dry = 4e-9, water = 1e-7, energy = 6e-11),
    #                (measured: -3.0e-6 / 1.7e-4 / +2.4e-7; no mass refit exists on RLR)
    "rlr_nest"    => (dry = 1e-4, water = 6e-3, energy = 1e-6),
)
const THRESHOLDS_PROVISIONAL = true

# ------------------------------------------------------------------------------------------
# MEMBERS, as data. To add one: append an entry. The fields are the whole interface:
#   name       key of THRESHOLDS and the run subdirectory
#   case       directory under simulations/ whose run.jl is copied
#   config     the config copied to scythe_config.toml (relative to simulations/<case>/)
#   sets       `--set key=value` run-control overrides (grid size, placement, timestep)
#   duration   the window the census must cover [s]; the run lasts duration
#   interval   output (= census report) interval [s]
#   patches    1 for a single patch; n for a nest (one worker per patch, the member's threads
#              split between them, and the census summed over seg_01/nest1..n)
#   geometry   :slice | :axisym | :box | :rlr   (reported only)
#   rain       true if the member is expected to rain out (reported, never asserted)
#   note       one line for the README table
# ------------------------------------------------------------------------------------------
const MEMBERS = [
    (name = "xz_rirk_ice", case = "ocean_warm_bubble", config = "scythe_config.toml",
     sets = ["grid.boundaries=[0.0,150000.0]", "grid.num_cells=[25]",
             "initial_conditions.temperature_bubble.xc=75000.0", "timestep.ts=1.0"],
     duration = 3600.0, interval = 600.0, patches = 1, geometry = :slice, rain = true,
     note = "x-z RiRk warm bubble, MYNN + ice, single patch (150 km)"),
    (name = "axisym", case = "ocean_warm_bubble", config = "examples/axisym_control.toml",
     sets = ["timestep.ts=1.0"],
     duration = 1800.0, interval = 300.0, patches = 1, geometry = :axisym, rain = false,
     note = "axisymmetric RiRk bubble on the axis (48 km), single patch"),
    (name = "axisym_nest", case = "ocean_warm_bubble", config = "examples/axisym_control.toml",
     sets = ["grid.boundaries=[0.0,48000.0,96000.0]", "grid.num_cells=[8,4]", "timestep.ts=1.0"],
     duration = 1800.0, interval = 300.0, patches = 2, geometry = :axisym, rain = false,
     note = "axisymmetric RiRk bubble, 2-patch nest (child 0-48 km, parent to 96 km)"),
    (name = "rrr_box", case = "ocean_warm_bubble", config = "examples/rrr_120km.toml",
     sets = ["grid.boundaries=[0.0,60000.0]", "grid.num_cells=[8]",
             "grid.boundaries_j=[0.0,60000.0]", "grid.num_cells_j=[8]",
             "initial_conditions.temperature_bubble.xc=30000.0",
             "initial_conditions.temperature_bubble.yc=30000.0",
             "grid.num_cells_k=40", "timestep.ts=1.0"],
     duration = 600.0, interval = 200.0, patches = 1, geometry = :box, rain = false,
     note = "3-D RRR box warm bubble (60 km, 8x8)"),
    (name = "rlr_bubble", case = "ocean_warm_bubble", config = "examples/rlr_smoke.toml",
     sets = ["grid.num_cells_k=40", "timestep.ts=1.0"],
     duration = 600.0, interval = 200.0, patches = 1, geometry = :rlr, rain = false,
     note = "RLR bubble on the axis (48 km), default water transport on RLR"),
    (name = "rlr_nest", case = "ocean_warm_bubble", config = "examples/rlr_smoke.toml",
     sets = ["grid.boundaries=[0.0,48000.0,96000.0]", "grid.num_cells=[8,4]",
             "grid.num_cells_k=40", "timestep.ts=1.0"],
     duration = 300.0, interval = 100.0, patches = 2, geometry = :rlr, rain = false,
     note = "RLR bubble on the axis, 2-patch nest (child 0-48 km, parent to 96 km)"),
]

# ------------------------------------------------------------------------------------------
function parse_args(argv)
    o = Dict{String,Any}("threads" => 2, "members" => nothing, "out" => nothing,
                         "list" => false, "post-only" => false, "strict" => false,
                         "simulations" => joinpath(REPO, "simulations"),
                         "project" => dirname(Base.active_project()))
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a in ("--list", "--post-only", "--strict")
            o[a[3:end]] = true
        elseif a in ("--out", "--members", "--threads", "--simulations", "--project")
            i += 1
            i <= length(argv) || error("$a needs a value")
            o[a[3:end]] = a == "--threads" ? parse(Int, argv[i]) : argv[i]
        else
            error("unknown argument $a (see the header of run_gate.jl)")
        end
        i += 1
    end
    return o
end

# the case run in a fresh directory: run.jl + the config as scythe_config.toml, then run.jl
function run_member(m, root, o)
    dir = joinpath(root, m.name)
    out = joinpath(dir, "out")
    sims = o["simulations"]
    if !(o["post-only"])
        isdir(dir) && !isempty(readdir(dir)) &&
            error("$dir already holds a run (model output is never overwritten or deleted): " *
                  "give --out a fresh directory")
        mkpath(dir)
        cp(joinpath(sims, m.case, "run.jl"), joinpath(dir, "run.jl"))
        cp(joinpath(sims, m.case, m.config), joinpath(dir, "scythe_config.toml"))
    end
    isfile(joinpath(dir, "run.jl")) || error("$(dir) has no run.jl (--post-only needs a finished run)")
    wall = NaN; code = 0
    if !(o["post-only"])
        # the nominal duration: the census has a row at the run's end, so it covers [0, duration]
        sets = vcat(["output.dir=$out", "output.formats=[\"netcdf\"]",
                     "run.integration_time=$(m.duration)", "run.segment_length=0.0",
                     "output.interval=$(m.interval)"], m.sets)
        setargs = reduce(vcat, (["--set", s] for s in sets))
        nt = o["threads"]
        # a nest: one worker per patch, the member's threads split between them
        wargs = m.patches == 1 ? ["--workers", "1", "--worker-threads", "$nt"] :
                ["--workers-per-patch", join(fill("1", m.patches), ","),
                 "--worker-threads", "$(max(1, nt ÷ m.patches))"]
        cmd = Cmd(`$(Base.julia_cmd()) --project=$(o["project"]) -t 1 run.jl $setargs
                   $wargs --blas-threads 1`; dir = dir)
        t0 = time()
        p = run(pipeline(ignorestatus(cmd); stdout = joinpath(dir, "run.log"),
                         stderr = joinpath(dir, "run.log"), append = true))
        wall = time() - t0
        code = p.exitcode
    end
    return dir, out, wall, code
end

# the directories holding the census and the snapshots: the segment, or its nest1..n
function patch_dirs(m, seg)
    m.patches == 1 && return [seg]
    return [joinpath(seg, "nest$(i)") for i in 1:m.patches]
end

# the model's `Scythe: domain census` lines in a single patch's log: water anchor and its budget
function water_budget(logpath)
    # named captures (no literal capture indices: test_slot3_audit scans tools/)
    rx = r"domain census t=(?<t>\S+) s: .*water anchor: int rho_w=(?<w>\S+) kg/m2, budget=(?<b>\S+) kg/m2 \(src=(?<s>\S+), rel (\S+)\)"
    W = Float64[]; B = Float64[]; S = Float64[]; T = Float64[]
    for ln in eachline(logpath)
        mt = match(rx, ln)
        mt === nothing && continue
        push!(T, parse(Float64, mt[:t])); push!(W, parse(Float64, mt[:w]))
        push!(B, parse(Float64, mt[:b])); push!(S, parse(Float64, mt[:s]))
    end
    isempty(W) && error("no domain-census water-anchor lines in $logpath")
    # the first report is the t = 0 baseline (budget 0 by construction): it covers no interval
    return (n = length(W), t0 = T[1], tlast = T[end], wfinal = W[end], budget = sum(B[2:end]),
            rel = abs(sum(B[2:end])) / max(abs(W[end]), eps()),
            rel_worst = maximum(abs.(B[2:end]) ./ max.(abs.(W[2:end]), eps()); init = 0.0))
end

# the domain census (census_domain.nc), summed over the member's patch directories: per-interval
# relative budgets and their sums. Row 1 is the baseline (budgets 0).
function census_budgets(dirs)
    c = Scythe.read_census(dirs)
    n = length(c.time)
    n >= 2 || error("census_domain.nc has $(n) record(s): no interval covered")
    rel(b, I) = (sum = sum(b[2:end]) / I[end], worst = maximum(abs.(b[2:end] ./ I[2:end])))
    d = rel(c.rho_d_budget, c.rho_d_int); e = rel(c.E_budget, c.E_int); w = rel(c.rho_w_budget, c.rho_w_int)
    return (n = n, t0 = c.time[1], t1 = c.time[end], dry = d.sum, dry_worst = d.worst,
            energy = e.sum, energy_worst = e.worst, water = abs(w.sum), water_worst = w.worst,
            # domain means per unit area, summed over the window
            dry_area = sum(c.rho_d_budget) / c.weight[end], E_area = sum(c.E_budget) / c.weight[end],
            src_area = sum(c.src_total) / c.weight[end])
end

function minima_and_rain(dirs)
    mins = Dict("rho_v" => Inf, "rho_c" => Inf, "rho_r" => Inf, "rho_ice" => Inf)
    precip_max = 0.0; nonfinite = String[]; nfiles = 0
    core = ("p", "rho_d", "E_t", "u", "w", "rho_v", "rho_c", "rho_r")
    for seg in dirs
        # the snapshots are named by their time; census_domain.nc is not one
        files = filter(f -> endswith(f, ".nc") && tryparse(Float64, f[1:end-3]) !== nothing, readdir(seg))
        sort!(files; by = f -> parse(Float64, f[1:end-3]))
        isempty(files) && error("no NetCDF snapshots in $seg")
        nfiles += length(files)
        for f in files
            NCDatasets.NCDataset(joinpath(seg, f)) do ds
                fld(nm) = haskey(ds, nm) ? Float64.(coalesce.(ds[nm][:], NaN)) : nothing
                for nme in core
                    a = fld(nme)
                    a === nothing && continue
                    all(isfinite, a) || push!(nonfinite, "$nme@$(basename(seg))/$f")
                end
                for k in keys(mins)
                    a = fld(k)
                    a === nothing && continue
                    # an FV/DG field in the file is a cell mean; its `subcell_min` is the carried minimum
                    mins[k] = min(mins[k], get(ds[k].attrib, "subcell_min", minimum(a)))
                end
                pr = fld("precip_rate")
                pr === nothing || (precip_max = max(precip_max, maximum(pr)))
            end
        end
    end
    return (mins = mins, precip_max = precip_max, nonfinite = nonfinite, n = nfiles)
end

function evaluate(m, dir, out, wall, code, o)
    row = Dict{String,Any}("name" => m.name, "wall" => wall, "status" => "ok", "msgs" => String[])
    seg = joinpath(out, "seg_01")
    dirs = patch_dirs(m, seg)
    logp = joinpath(dirs[1], "scythe_out.log")
    if code != 0 || !isfile(logp)
        row["status"] = "FAIL"; push!(row["msgs"], "run exit code $code or no log ($(logp))")
        return row
    end
    try
        row["transport"] = any(l -> occursin("FV water transport", l), eachline(logp)) ? "dg" : "spline"
        cb = census_budgets(dirs)
        row["dry"] = cb.dry; row["dry_worst"] = cb.dry_worst
        row["energy"] = cb.energy; row["energy_worst"] = cb.energy_worst
        row["dry_area"] = cb.dry_area; row["E_area"] = cb.E_area; row["src_area"] = cb.src_area
        row["window"] = (cb.t0, cb.t1); row["nrep"] = cb.n
        if m.patches == 1
            # the water column: the domain line of the log; the NetCDF rows must say the same
            wb = water_budget(logp)
            row["water"] = wb.rel; row["water_worst"] = wb.rel_worst
            row["water_src"] = "log"
            row["water_nc_check"] = abs(wb.rel - cb.water) / max(cb.water, eps())
        else
            row["water"] = cb.water; row["water_worst"] = cb.water_worst; row["water_src"] = "nc"
        end
        mr = minima_and_rain(dirs)
        merge!(row, Dict("mins" => mr.mins, "precip_max" => mr.precip_max))
        isempty(mr.nonfinite) || (row["status"] = "FAIL";
                                  push!(row["msgs"], "non-finite: " * join(mr.nonfinite[1:min(end, 4)], ",")))
        isapprox(cb.t1 - cb.t0, m.duration; atol = 1e-6) ||
            push!(row["msgs"], "census window $(cb.t0)..$(cb.t1) s is not the nominal $(m.duration) s")
        for k in ("water", "dry", "energy", "water_worst", "dry_worst", "energy_worst")
            isfinite(row[k]) || (row["status"] = "FAIL"; push!(row["msgs"], "non-finite $k"))
        end
        for (k, v) in mr.mins
            isfinite(v) || (row["status"] = "FAIL"; push!(row["msgs"], "non-finite min $k"))
        end
    catch e
        row["status"] = "FAIL"
        push!(row["msgs"], "post-processing: " * sprint(showerror, e)[1:min(end, 300)])
    end
    return row
end

function print_table(rows, members, strict)
    th(n) = get(THRESHOLDS, n, (dry = Inf, water = Inf, energy = Inf))
    f(x) = x isa Real && isfinite(x) ? @sprintf("%+.2e", x) : "     n/a"
    exceeded = false
    println("\nCONSERVATION GATE  (thresholds PROVISIONAL: the author sets the final ones)")
    println("relative, summed over the census window (model census, census_domain.nc / domain line): ",
            "dry = sum of dry-mass budgets / int rho_d, water = |sum of water budgets| / domain water, ",
            "energy = sum of energy budget residuals (after every booked source) / int E")
    hdr = @sprintf("%-12s %-6s %7s %-5s %-11s %11s %11s %11s %11s %11s %11s %11s  %-8s",
                   "member", "wall_s", "trans", "rain", "window_s", "dry_mass", "water_bud", "energy",
                   "min_rho_v", "min_rho_c", "min_rho_r", "min_rho_ice", "status")
    println(hdr); println("-"^length(hdr))
    for r in rows
        if r["status"] != "ok" && !haskey(r, "dry")
            @printf("%-12s %-6s %s  %s\n", r["name"], isfinite(r["wall"]) ? @sprintf("%.0f", r["wall"]) : "n/a",
                    r["status"], join(r["msgs"], "; "))
            continue
        end
        t = th(r["name"])
        fl = String[]
        abs(r["dry"]) > t.dry && push!(fl, "dry")
        r["water"] > t.water && push!(fl, "water")
        abs(r["energy"]) > t.energy && push!(fl, "energy")
        isempty(fl) || (exceeded = true)
        mn = r["mins"]
        rain = r["precip_max"] > 1e-12 ? "yes" : "no"
        st = r["status"] == "ok" ? (isempty(fl) ? "ok" : "EXCEEDS:" * join(fl, ",")) : r["status"]
        win = @sprintf("%.0f-%.0f", r["window"]...)
        @printf("%-12s %-6.0f %7s %-5s %-11s %11s %11s %11s %11s %11s %11s %11s  %-8s\n",
                r["name"], r["wall"], r["transport"], rain, win, f(r["dry"]), f(r["water"]),
                f(r["energy"]), f(mn["rho_v"]), f(mn["rho_c"]), f(mn["rho_r"]), f(mn["rho_ice"]), st)
    end
    println("\nunits: minima in kg m-3 (regular-grid NetCDF, every patch); 'rain' = surface precip_rate > 0 in any ",
            "snapshot; window = the census's covered time (the run's own duration)")
    for r in rows
        haskey(r, "precip_max") || continue
        @printf("  %-12s worst interval rel: dry %.2e water %.2e energy %.2e; per area over the window: dry %+.3e kg/m2, energy residual %+.3e J/m2 (booked sources %+.3e J/m2); %d census records; water from %s%s; max precip_rate %.3e\n",
                r["name"], r["dry_worst"], r["water_worst"], r["energy_worst"], r["dry_area"], r["E_area"],
                r["src_area"], r["nrep"], r["water_src"] == "log" ? "the log's domain line" : "census_domain.nc summed over the nests",
                haskey(r, "water_nc_check") ? @sprintf(" (NetCDF rows agree to %.1e)", r["water_nc_check"]) : "",
                r["precip_max"])
    end
    println("\nPROVISIONAL limits (|dry|, water, |energy|):")
    for m in members
        t = th(m.name)
        @printf("  %-12s dry %.1e  water %.1e  energy %.1e\n", m.name, t.dry, t.water, t.energy)
    end
    for r in rows, msg in r["msgs"]
        println("  [$(r["name"])] $msg")
    end
    return exceeded
end

function main(argv)
    o = parse_args(argv)
    if o["list"]
        for m in MEMBERS
            println(rpad(m.name, 14), m.note)
        end
        return 0
    end
    o["out"] === nothing && error("--out <fresh output root> is required")
    names = o["members"] === nothing ? [m.name for m in MEMBERS] : split(o["members"], ",")
    members = [m for m in MEMBERS if m.name in names]
    length(members) == length(names) || error("unknown member in $(names); try --list")
    root = abspath(o["out"]); mkpath(root)
    rows = Dict{String,Any}[]
    for m in members
        println("== gate member $(m.name): $(m.note)"); flush(stdout)
        dir, out, wall, code = run_member(m, root, o)
        println("   run finished: exit $(code), wall $(round(wall; digits = 1)) s"); flush(stdout)
        push!(rows, evaluate(m, dir, out, wall, code, o))
    end
    exceeded = print_table(rows, members, o["strict"])
    failed = any(r -> r["status"] != "ok", rows)
    return failed ? 1 : (exceeded && o["strict"] ? 3 : 0)
end

exit(main(ARGS))
