#!/usr/bin/env julia
# Conservation gate: one small model case per geometry, one table of conservation residuals.
# Run before long cluster launches; see README.md in this directory.
#
#   julia --project=<env> tools/conservation_gate/run_gate.jl --out <fresh dir>
#         [--members a,b] [--threads 2] [--list] [--post-only] [--strict]
#         [--simulations <dir>] [--project <env>]
#
# What it reads (nothing is re-derived):
#   * total-water budget  : the model's own energy census line in scythe_out.log
#                           ("water anchor: int rho_w=.. budget=.. (src=..)"), where
#                           budget = (change of the domain water anchor over the interval)
#                           - (surface source, moisture flux and sedimentation through the ground).
#   * dry mass, energy    : the model writes no dry-mass or total-energy census; these are
#                           the repo's own quadrature (benchmarks/common/diagnostics.jl:
#                           mc_state + domain_integral) applied to the CSV output at the first
#                           and last output times, r-weighted on the axisymmetric cylinder
#                           (the shared conservation_drift weights it as a Cartesian slice).
#   * energy budget       : x-z only, via benchmarks/ocean_warm_bubble.jl `owb_diagnostics`
#                           (drift minus the surface sensible, latent, drag and precipitation
#                           energy input). Other geometries report the drift only, which still
#                           contains the (real) surface input.
#   * minima, rain        : the comprehensive NetCDF output.
#
# No resource settings live in the case configs: threads and the output root are flags here.

using Scythe
using TOML, Printf, Dates, Statistics
using NCDatasets

const REPO = dirname(dirname(@__DIR__))

# ------------------------------------------------------------------------------------------
# THRESHOLDS: ONE TABLE, PROVISIONAL (set from the first measurements; the author sets the
# final ones). A residual is "relative": dry mass and energy as |change| / |initial integral|,
# water as |sum of interval budgets| / (final domain water), all dimensionless. A member whose
# metric exceeds its limit is flagged EXCEEDS in the table. Exit status is unchanged unless
# --strict is given (the gate fails hard only on a failed run or a non-finite value).
# ------------------------------------------------------------------------------------------
# Set from the first measurements (2026-12-13, one run per member, 2 threads, shared loaded
# laptop; run_final2): dry mass and water budget at >= 30x the measured value (several are at
# rounding, so a rounding floor of 1e-12 / 1e-10 is used there); energy at 3-5x, because it is
# a physical residual/drift of a single run, not a rounding quantity.
const THRESHOLDS = Dict{String,NamedTuple}(
    #                dry mass   water budget  energy residual (x-z) / drift (others)
    #                (measured: -1.6e-16 .. 9.5e-16 / 4.5e-13 / r 1.28e-4)
    "xz_rirk_ice" => (dry = 1e-12, water = 1e-10, energy = 5e-4),
    #                (measured: 4.2e-10 / 7.0e-9 / d 8.4e-5)
    "axisym"      => (dry = 1e-8,  water = 2e-7,  energy = 3e-4),
    #                (measured: -4.3e-16 / 6.7e-15 / d 6.1e-6)
    "rrr_box"     => (dry = 1e-12, water = 1e-10, energy = 3e-5),
    #                (measured: 1.2e-10 / 1.1e-9 / d 6.4e-6)
    "rlr_bubble"  => (dry = 1e-8,  water = 3e-8,  energy = 3e-5),
)
const THRESHOLDS_PROVISIONAL = true

# ------------------------------------------------------------------------------------------
# MEMBERS, as data. To add one (e.g. nested axisymmetric, nested RLR): append an entry. The
# fields are the whole interface:
#   name       key of THRESHOLDS and the run subdirectory
#   case       directory under simulations/ whose run.jl is copied
#   config     the config copied to scythe_config.toml (relative to simulations/<case>/)
#   sets       `--set key=value` run-control overrides (grid size and duration only)
#   launch     extra run.jl flags (e.g. ["--workers-per-patch", "1,1"] for a nested member)
#   geometry   :slice | :axisym | :box | :rlr   (selects the quadrature and the energy path)
#   rain       true if the member is expected to rain out (reported, never asserted)
#   note       one line for the README table
# ------------------------------------------------------------------------------------------
const MEMBERS = [
    (name = "xz_rirk_ice", case = "ocean_warm_bubble", config = "scythe_config.toml",
     sets = ["grid.boundaries=[0.0,150000.0]", "grid.num_cells=[25]",
             "initial_conditions.temperature_bubble.xc=75000.0",
             "timestep.ts=1.0", "run.integration_time=3600.0", "output.interval=600.0"],
     launch = String[], geometry = :slice, rain = true,
     note = "x-z RiRk warm bubble, MYNN + ice, single patch (150 km)"),
    (name = "axisym", case = "ocean_warm_bubble", config = "examples/axisym_control.toml",
     sets = ["timestep.ts=1.0", "run.integration_time=1800.0", "output.interval=300.0"],
     launch = String[], geometry = :axisym, rain = false,
     note = "axisymmetric RiRk bubble on the axis (48 km), single patch"),
    (name = "rrr_box", case = "ocean_warm_bubble", config = "examples/rrr_120km.toml",
     sets = ["grid.boundaries=[0.0,60000.0]", "grid.num_cells=[8]",
             "grid.boundaries_j=[0.0,60000.0]", "grid.num_cells_j=[8]",
             "initial_conditions.temperature_bubble.xc=30000.0",
             "initial_conditions.temperature_bubble.yc=30000.0",
             "grid.num_cells_k=40", "timestep.ts=1.0",
             "run.integration_time=600.0", "output.interval=200.0"],
     launch = String[], geometry = :box, rain = false,
     note = "3-D RRR box warm bubble (60 km, 8x8)"),
    (name = "rlr_bubble", case = "ocean_warm_bubble", config = "examples/rlr_smoke.toml",
     sets = ["grid.num_cells_k=40", "timestep.ts=1.0",
             "run.integration_time=600.0", "output.interval=200.0"],
     launch = String[], geometry = :rlr, rain = false,
     note = "RLR bubble on the axis (48 km), default water transport on RLR"),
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
        sets = vcat(["output.dir=$out", "output.formats=[\"netcdf\",\"csv\"]"], m.sets)
        setargs = reduce(vcat, (["--set", s] for s in sets))
        nt = o["threads"]
        cmd = Cmd(`$(Base.julia_cmd()) --project=$(o["project"]) -t 1 run.jl $setargs
                   --workers 1 --worker-threads $nt --blas-threads 1 $(m.launch)`; dir = dir)
        t0 = time()
        p = run(pipeline(ignorestatus(cmd); stdout = joinpath(dir, "run.log"),
                         stderr = joinpath(dir, "run.log"), append = true))
        wall = time() - t0
        code = p.exitcode
    else
        wall = NaN
    end
    return dir, out, wall, code
end

# numeric tail of the "energy census" lines: water anchor and its budget per interval
function water_budget(logpath)
    rx = r"census t=(\S+) s: .*water anchor: int rho_w=(\S+) kg/m2, budget=(\S+) kg/m2 \(src=(\S+), rel (\S+)\)"
    W = Float64[]; B = Float64[]; S = Float64[]; T = Float64[]
    for ln in eachline(logpath)
        mt = match(rx, ln)
        mt === nothing && continue
        push!(T, parse(Float64, mt[1])); push!(W, parse(Float64, mt[2]))
        push!(B, parse(Float64, mt[3])); push!(S, parse(Float64, mt[4]))
    end
    isempty(W) && error("no energy-census water-anchor lines in $logpath")
    # the first report only sets the baseline (budget 0 by construction): it covers no interval
    return (n = length(W), tlast = T[end], wfinal = W[end], budget = sum(B[2:end]),
            src = sum(S[2:end]), rel = abs(sum(B[2:end])) / max(abs(W[end]), eps()),
            rel_worst = maximum(abs.(B[2:end]) ./ max.(abs.(W[2:end]), eps()); init = 0.0))
end

# the repo's own quadrature (benchmarks/common/diagnostics.jl) on the CSV states
function integrals(model, ref, tag, geometry)
    kDim = model.grid_params.kDim
    df = Main.CSV.read(joinpath(model.output_dir, "$(tag)_physical.csv"), Main.DataFrame)
    ncols = div(Main.nrow(df), kDim)
    Tk, p, rho_d, rho_v, rho_c, rho_t, rho_r = Main.mc_state(df, ref, kDim, ncols;
        transform = Scythe.condensate_transform_mode(model.options),
        mu = get(model.physical_params, :condensate_mu, 1.0e-7),
        rain_transform = Scythe.rain_transform_mode(model.options),
        rain_mu = get(model.physical_params, :rain_mu, 1.0e-7),
        vapor_mu = Scythe.vapor_mu(model.physical_params))
    E_t = df.E_t .+ repeat(Main.Springsteel.ref_total_energy(ref)[:, 1], ncols)
    # the axisymmetric cylinder: the shared helper weights it as a Cartesian slice
    rw = ones(1, ncols)
    if geometry === :axisym
        pts = Scythe.getGridpoints(Main.Springsteel.createGrid(model.grid_params))
        rw = reshape(pts[1:kDim:end, 1], 1, ncols)
    end
    I(f) = Main.domain_integral(reshape(f, kDim, ncols) .* rw, model)
    return (dry = I(rho_d), mass = I(rho_t), energy = I(E_t),
            water_mean = I(rho_t .- rho_d) * (model.grid_params.kMax - model.grid_params.kMin) /
                         I(ones(length(rho_d))))
end

# the shared `rebuild_reference` reads the height from mish column 2 (x-z); the box and the
# RLR cylinder carry it in the last column
function gate_reference(model)
    patch = Main.Springsteel.createGrid(model.grid_params)
    kDim = model.grid_params.kDim
    z = Scythe.getGridpoints(patch)[1:kDim, end]
    column = Scythe.reference_column(patch, model.grid_params)
    return Main.Springsteel.exact_pressure_reference_state(model.ref_state_file, z, column)
end

function minima_and_rain(seg)
    files = filter(f -> endswith(f, ".nc") && tryparse(Float64, f[1:end-3]) !== nothing, readdir(seg))
    sort!(files; by = f -> parse(Float64, f[1:end-3]))
    isempty(files) && error("no NetCDF snapshots in $seg")
    mins = Dict("rho_v" => Inf, "rho_c" => Inf, "rho_r" => Inf, "rho_ice" => Inf)
    precip_max = 0.0; nonfinite = String[]
    core = ("p", "rho_d", "E_t", "u", "w", "rho_v", "rho_c", "rho_r")
    for f in files
        NCDatasets.NCDataset(joinpath(seg, f)) do ds
            fld(nm) = haskey(ds, nm) ? Float64.(coalesce.(ds[nm][:], NaN)) : nothing
            for nme in core
                a = fld(nme)
                a === nothing && continue
                all(isfinite, a) || push!(nonfinite, "$nme@$f")
            end
            for k in keys(mins)
                a = fld(k)
                a === nothing || (mins[k] = min(mins[k], minimum(a)))
            end
            pr = fld("precip_rate")
            pr === nothing || (precip_max = max(precip_max, maximum(pr)))
        end
    end
    return (mins = mins, precip_max = precip_max, nonfinite = nonfinite, n = length(files))
end

function evaluate(m, dir, out, wall, code, o)
    row = Dict{String,Any}("name" => m.name, "wall" => wall, "status" => "ok", "msgs" => String[])
    seg = joinpath(out, "seg_01")
    logp = joinpath(seg, "scythe_out.log")
    if code != 0 || !isfile(logp)
        row["status"] = "FAIL"; push!(row["msgs"], "run exit code $code or no log ($(logp))")
        return row
    end
    try
        row["transport"] = any(l -> occursin("FV water transport", l), eachline(logp)) ? "dg" : "spline"
        wb = water_budget(logp)
        row["water"] = wb.rel; row["water_worst"] = wb.rel_worst; row["nrep"] = wb.n
        mr = minima_and_rain(seg)
        merge!(row, Dict("mins" => mr.mins, "precip_max" => mr.precip_max))
        isempty(mr.nonfinite) || (row["status"] = "FAIL";
                                  push!(row["msgs"], "non-finite: " * join(mr.nonfinite[1:min(end, 4)], ",")))
        cfg = Scythe.load_config(joinpath(out, "scythe_config.toml"))
        model = Scythe.build_model(cfg)
        ref = gate_reference(model)
        t_end = string(round(model.integration_time; digits = 2))
        i0 = integrals(model, ref, "0.0", m.geometry)
        i1 = integrals(model, ref, t_end, m.geometry)
        # quadrature check: the census's own domain-mean water anchor (its geometry weights) at
        # its last report time against this gate's quadrature of rho_t - rho_d at that time
        ic = integrals(model, ref, string(round(wb.tlast; digits = 2)), m.geometry)
        row["quad_check"] = abs(ic.water_mean - wb.wfinal) / abs(wb.wfinal)
        row["dry"] = (i1.dry - i0.dry) / abs(i0.dry)
        row["mass"] = (i1.mass - i0.mass) / abs(i0.mass)
        row["energy_drift"] = (i1.energy - i0.energy) / abs(i0.energy)
        row["energy"] = row["energy_drift"]; row["energy_kind"] = "drift"
        if m.geometry === :slice
            d = Base.invokelatest(Main.owb_diagnostics, model)
            row["energy"] = d["energy_residual_pct"] / 100.0
            row["energy_kind"] = "resid"
            row["owb_rain_mm"] = d["accum_rainfall_mm"]
        end
        for k in ("water", "dry", "energy", "water_worst")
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
    println("relative: dry = (M1-M0)/M0, water = sum of interval budgets / final water, ",
            "energy = x-z: budget residual after surface input, others: drift incl. surface input")
    hdr = @sprintf("%-12s %-6s %7s %-5s %11s %11s %11s %11s %11s %11s %11s  %-8s",
                   "member", "wall_s", "trans", "rain", "dry_mass", "water_bud", "energy",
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
        @printf("%-12s %-6.0f %7s %-5s %11s %11s %11s %11s %11s %11s %11s  %-8s\n",
                r["name"], r["wall"], r["transport"], rain, f(r["dry"]), f(r["water"]),
                (r["energy_kind"] == "drift" ? "d" : "r") * f(r["energy"]),
                f(mn["rho_v"]), f(mn["rho_c"]), f(mn["rho_r"]), f(mn["rho_ice"]), st)
    end
    println("\nunits: minima in kg m-3 (regular-grid NetCDF); 'rain' = surface precip_rate > 0 in any ",
            "snapshot; energy 'r' = residual (x-z), 'd' = drift")
    for r in rows
        haskey(r, "precip_max") || continue
        @printf("  %-12s rain at surface: %s (max precip_rate %.3e), water-budget reports %d, worst interval rel %.2e, quadrature check vs census water anchor %.1e%s\n",
                r["name"], r["precip_max"] > 1e-12 ? "YES" : "no", r["precip_max"], r["nrep"], r["water_worst"], get(r, "quad_check", NaN),
                haskey(r, "owb_rain_mm") ? @sprintf(", accumulated rain %.4f mm", r["owb_rain_mm"]) : "")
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
    # the shared quadrature helpers (a checkout is needed for them)
    Core.eval(Main, :(using Springsteel))
    Base.include(Main, joinpath(REPO, "benchmarks", "common", "diagnostics.jl"))
    Base.include(Main, joinpath(REPO, "benchmarks", "common", "warm_bubble_diagnostics.jl"))
    any(m -> m.geometry === :slice, members) &&
        Base.include(Main, joinpath(REPO, "benchmarks", "ocean_warm_bubble.jl"))
    rows = Dict{String,Any}[]
    for m in members
        println("== gate member $(m.name): $(m.note)"); flush(stdout)
        dir, out, wall, code = run_member(m, root, o)
        println("   run finished: exit $(code), wall $(round(wall; digits = 1)) s"); flush(stdout)
        push!(rows, Base.invokelatest(evaluate, m, dir, out, wall, code, o))
    end
    exceeded = print_table(rows, members, o["strict"])
    failed = any(r -> r["status"] != "ok", rows)
    return failed ? 1 : (exceeded && o["strict"] ? 3 : 0)
end

exit(main(ARGS))
