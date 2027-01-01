# test/test_nest_border_relax.jl -- the opt-in relaxed child border of nested patches
# (options[:nest_border_relax], numerics.nest_border_relax = a in [0, 1); src/nest_border_relax.jl).
#
# At every child refit, on every R3X side, slot and vertical block:
#     border trio <- (1 - a) * parent payload + a * (trio of the child's own FREE fit of this step's B)
# the free fit being the same spline with the R3X side replaced by R0. a = 0 (the default) is the
# per-step reset, the model before the option, bit for bit. Measured basis:
# reference/session_2026-11_psd_aerosol/nest_interface_stage0/interface_error/RESULTS.txt PART 2-3.
#
#   A. in process: the config key (default 0, written only when on, refused outside [0, 1), on
#      one patch, on RL, under exact_si), the start-up notices, the record in a checkpoint, and
#      the blend's algebra: after the blended payload is applied the refit's border trio IS
#      (1 - a) P + a F to rounding, per slot and block, on the axisymmetric, the x-z and the R child.
#   B. worker runs: a = 0 is the model before the option (legacy pin); the live trio after a run;
#      interface noise at a = 0.9 vs 0 on an axisymmetric nest, a sub-cycled one and an x-z nest;
#      a tiled child = the untiled one; a = 0.9 + nest_mass_refit = profile closes the whole-nest
#      budget per step; restart; and (optional, SCYTHE_RELAX_HOOK = path of the study's hook
#      ie_p2_relax.jl) the source option reproduces the hook.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using SharedArrays

const NBR_CB = Springsteel.CubicBSpline
const NBR_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const NBR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")

# The shipped axisymmetric TC shrunk to a 2-patch nest (child [0, 40 km] 8 cells, parent
# [40, 80 km] 4 cells, 10 k-cells to 15 km; radiation, ice, boundary layer, surface fluxes off): test_nest_mass_refit.jl's nmr_tiny,
# identical keys, so its a = 0 legacy pin applies here.
# Full vapor refit (the case ships "limited"): the stored pins are the full refit's, and so is B2's
# identity (the limiter rewrites the vapor's B after the blend read it).
nbr_tiny(root, T, seg; extra = String[], cells = "[8,4]", bounds = "[0.0,40.0e3,80.0e3]",
         out = T / 2) =
    load_config(NBR_TC; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$(out)", "output.restart_interval=$(T / 2)",
        "grid.boundaries=$(bounds)", "grid.num_cells=$(cells)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=spline", "timestep.ts=0.5",
        "numerics.vapor_refit=full"], extra))

# The x-z warm bubble on a 2-patch nest (child [0, 40 km] 8 cells with a wall at x = 0, parent
# [40, 80 km] 4 cells), the bubble centred on the child side of the interface so its outflow
# crosses it; radiation, ice, boundary layer and surface fluxes off (warm rain on).
nbr_xz(root, T; extra = String[], out = T / 2) =
    load_config(NBR_OWB; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
        "output.interval=$(out)", "output.restart_interval=$(T)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "initial_conditions.temperature_bubble.xc=30.0e3",
        "initial_conditions.temperature_bubble.xr=10.0e3",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "numerics.water_transport=spline", "timestep.ts=0.5"], extra))

# The hook's free spline (ie_p2_relax.jl, rx_setup): rebuilt here from the listed keyword
# arguments, independently of the source's field-by-field copy.
function nbr_hook_free(sp; left::Bool, right::Bool)
    p = sp.params
    q = NBR_CB.SplineParameters(xmin = p.xmin, xmax = p.xmax, num_cells = p.num_cells, mubar = p.mubar,
                                quadrature = p.quadrature, l_q = p.l_q, weight = p.weight,
                                BCL = left ? NBR_CB.R0 : p.BCL, BCR = right ? NBR_CB.R0 : p.BCR)
    return NBR_CB.Spline1D(q)
end

# the trio indices of a side in a coefficient vector of length bI
nbr_trio(side, bI) = side === :left ? (1:3) : ((bI - 2):bI)

# A smooth, slot- and block-dependent B-array for a child grid (what the dynamics leave)
function nbr_fill_B!(grid)
    pts = getGridpoints(grid)
    for v in axes(grid.physical, 2)
        grid.physical[:, v, 1] .= [(1.0 + 0.1v) * (1.0 + 0.3 * sin(p[1] / (7.0e3 + 300v)) +
                                    (size(pts, 2) > 1 ? 0.2 * cos(p[end] / 3.0e3) : 0.0)) for p in eachrow(pts)]
    end
    spectralTransform!(grid)
    return copy(grid.spectral)
end

@testset "nest border relaxation" begin

@testset "A. config, validation, notices (in process)" begin
    tmp = mktempdir()
    # the default: 0, not written, no options key
    cfg0 = load_config(NBR_TC; set = ["output.dir=$(tmp)"])
    @test cfg0.numerics.nest_border_relax == 0.0
    @test Scythe.Numerics().nest_border_relax == 0.0
    @test !haskey(Scythe.build_physics(cfg0)[1], :nest_border_relax)
    @test !occursin("nest_border_relax", Scythe.canonical_toml(cfg0))
    models0, topo0 = build_nest(build_model(cfg0))
    @test !haskey(models0[1].options, :nest_border_relax)
    @test Scythe.nest_border_relax(models0[1].options) == 0.0
    @test isempty(Scythe.nest_border_relax_notice(models0))
    # an explicit 0 is the default (no key, canonical text unchanged)
    c00 = load_config(NBR_TC; set = ["output.dir=$(tmp)", "numerics.nest_border_relax=0.0"])
    @test !haskey(Scythe.build_physics(c00)[1], :nest_border_relax)
    @test Scythe.canonical_toml(c00) == Scythe.canonical_toml(cfg0)
    # on: written, and the library reads it
    c9 = load_config(NBR_TC; set = ["output.dir=$(tmp)", "numerics.nest_border_relax=0.9"])
    Scythe.validate(c9)
    @test Scythe.build_physics(c9)[1][:nest_border_relax] == 0.9
    @test occursin("nest_border_relax = 0.9", Scythe.canonical_toml(c9))
    m9 = first(build_nest(build_model(c9)))
    @test Scythe.nest_border_relax(m9[1].options) == 0.9
    @test Scythe.nest_border_relax_efold(0.9, 0.5) ≈ 5.0
    # refused: a >= 1, a < 0, non-finite; one patch; exact SI (RLR: test_nest_border_relax_rlr.jl)
    for bad in ("1.0", "1.5", "-0.1", "nan")
        @test_throws Exception Scythe.validate(load_config(NBR_TC; set = ["output.dir=$(tmp)", "numerics.nest_border_relax=$(bad)"]))
    end
    @test_throws ErrorException Scythe.validate(load_config(NBR_TC; set = ["output.dir=$(tmp)",
        "numerics.nest_border_relax=0.9", "grid.boundaries=[0.0,100.0e3]", "grid.num_cells=[10]"]))
    rlr = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
    Scythe.validate(load_config(NBR_TC, rlr; set = ["output.dir=$(tmp)"]))      # the default on RLR: fine
    @test_throws ErrorException Scythe.validate(load_config(NBR_TC; set = ["output.dir=$(tmp)",
        "numerics.exact_si=true", "numerics.state_dependent_si=false", "numerics.vapor_refit=full",
        "numerics.nest_border_relax=0.9"]))
    # the library refuses the same at build_nest
    for (val, opts) in ((1.0, ()), (-0.2, ()), (NaN, ()), (0.9, (:exact_si => true,)))
        nm = build_model(cfg0)
        nm.base.options[:nest_border_relax] = val
        for kv in opts
            nm.base.options[kv.first] = kv.second
        end
        @test_throws ArgumentError build_nest(nm)
    end
    # notices: the setting; an ADVISORY above 0.95; a NOTE when nest_mass_refit is off
    l9 = Scythe.nest_border_relax_notice(m9)
    @test length(l9) == 2 && occursin("nest_border_relax = 0.9", l9[1]) && occursin("NOTE", l9[2])
    @test !any(occursin("ADVISORY", l) for l in l9)
    m97 = first(build_nest(build_model(load_config(NBR_TC; set = ["output.dir=$(tmp)",
        "numerics.nest_border_relax=0.97", "numerics.nest_mass_refit=profile"]))))
    l97 = Scythe.nest_border_relax_notice(m97)
    @test any(occursin("ADVISORY", l) && occursin("0.99", l) && occursin("UNSTABLE", l) for l in l97)
    @test !any(occursin("NOTE", l) for l in l97)
    @test all(!occursin('\n', l) for l in l97)
    # the record in a checkpoint and the restart note
    g = createGrid(m9[1].grid_params)
    mk(o) = ModelParameters(output_dir = joinpath(tmp, "ck$(hash(o))"), grid_params = m9[1].grid_params, options = o)
    mr = mk(Dict{Symbol,Any}(:nest_border_relax => 0.9))
    Scythe.write_restart(g, mr, 10.0)
    p9 = checkpoint_path(mr.output_dir, 10.0)
    @test Scythe.nest_border_relax_archive(p9) == 0.9
    @test Scythe.nest_border_relax_restart_note(p9, 0.9, 1) === nothing
    @test occursin("written under nest_border_relax = 0.9", Scythe.nest_border_relax_restart_note(p9, 0.0, 1))
    m0 = mk(Dict{Symbol,Any}())
    Scythe.write_restart(g, m0, 10.0)
    p0 = checkpoint_path(m0.output_dir, 10.0)
    @test !haskey(Scythe.JLD2.load(p0), "nest_border_relax")         # unchanged file without the key
    @test Scythe.nest_border_relax_archive(p0) == 0.0
    @test Scythe.nest_border_relax_restart_note(p0, 0.0, 2) === nothing
    @test occursin("applies 0.9", Scythe.nest_border_relax_restart_note(p0, 0.9, 2))
end

# THE BLEND. On a child patch built by build_nest: B from a smooth field, the parent's payload a
# random trio per slot and block. The source forms F on its free spline and the blended payload;
# applied with Springsteel's apply_interface_payload!, the child's own refit (SA with its ahat)
# must return a border trio equal to (1 - a) P + a F_hook, F_hook from the hook's construction and
# arithmetic (SAtransform(free, b, 0)), to rounding -- per slot and block.
@testset "A. the blend is (1 - a) P + a F per slot and block" begin
    tmp = mktempdir()
    # the 1-D R nest of test_nest_mass_refit.jl (LinearAdvection1D, child [0, 40 km] 8 cells)
    rnest = NestedModelParameters(boundaries = [0.0, 40.0e3, 120.0e3], num_cells = [8, 8],
        ts = [1.0, 1.0], workers_per_patch = [1, 1],
        base = ModelParameters(ts = 1.0, integration_time = 10.0, output_interval = 10.0,
            equation_set = "LinearAdvection1D", initial_conditions = joinpath(tmp, "adv_ics.csv"),
            output_dir = joinpath(tmp, "out"),
            grid_params = GridParameters(geometry = "R", num_cells = 10, iMin = 0.0, iMax = 10.0,
                                         BCL = Dict("u" => NeumannBC()), BCR = Dict("u" => NeumannBC()),
                                         vars = Dict("u" => 1)),
            physical_params = Dict(:c_0 => 0.0, :K => 0.0), options = Dict{Symbol,Any}()))
    cases = Any[("axisymmetric", build_model(nbr_tiny(tmp, 8.0, 0.0))),
                ("x-z", build_model(nbr_xz(tmp, 8.0))),
                ("R", rnest)]
    for (label, nm) in cases
        models, topo = build_nest(nm)
        meta = topo.interfaces[1].meta
        @test meta.secondary_side === :right && meta.scheme === :per_mode
        child = createGrid(models[1].grid_params)
        B = nbr_fill_B!(child)
        nz, nv = size(child.ibasis.data)
        bI = length(child.ibasis.data[1, 1].b)
        P = Springsteel._allocate_payload(meta)
        P.border .= [0.9 + 0.01j + 0.003l - 0.02v for j in 1:3, l in 1:nz, v in 1:nv]
        for a in (0.0, 0.5, 0.9)
            nbr = Scythe.nest_border_relax_build(child, a, [meta])
            Scythe.nest_border_relax_free!(nbr, B)
            out = Scythe.nest_border_relax_blend!(nbr.out[1], P, nbr, 1)
            apply_interface_payload!(meta, child, out)
            maxerr = 0.0; maxpin = 0.0; maxF = 0.0
            for v in 1:nv
                fh = nbr_hook_free(child.ibasis.data[1, v]; left = false, right = true)
                for l in 1:nz
                    b = Vector(B[((l - 1) * bI + 1):(l * bI), v])
                    Fh = NBR_CB.SAtransform(fh, b, zeros(bI))[nbr_trio(:right, bI)]
                    sp = child.ibasis.data[l, v]
                    arefit = NBR_CB.SAtransform(sp, b)          # the child's refit, honouring ahat
                    want = (1 - a) .* P.border[:, l, v] .+ a .* Fh
                    scale = maximum(abs, Fh) + maximum(abs, P.border[:, l, v])
                    maxerr = max(maxerr, maximum(abs, arefit[nbr_trio(:right, bI)] .- want) / scale)
                    maxpin = max(maxpin, maximum(abs, sp.ahat[nbr_trio(:right, bI)] .- out.border[:, l, v]))
                    maxF = max(maxF, maximum(abs, nbr.trio[:, l, v, 1] .- Fh) / maximum(abs, Fh))
                end
            end
            println("nest border relax, blend ($(label), a = $(a)): max |refit trio - ((1-a)P + aF)| / scale = $(maxerr), " *
                    "max |F_src - F_hook| / |F| = $(maxF)")
            @test maxerr <= 1e-13
            @test maxpin == 0.0                       # the payload IS the ahat trio
            @test maxF <= 1e-13                       # the source's free fit = the hook's
            a == 0 && @test out.border == P.border    # a = 0: the parent's trio exactly
            # allocation-free per step
            @test (@allocated Scythe.nest_border_relax_free!(nbr, B)) == 0
            @test (@allocated Scythe.nest_border_relax_blend!(nbr.out[1], P, nbr, 1)) == 0
        end
        # the free spline differs from the child's only in the freed side
        fs = Scythe.nest_border_free_spline(child.ibasis.data[1, 1], false, true).params
        cp = child.ibasis.data[1, 1].params
        @test fs.BCR == NBR_CB.R0 && fs.BCL == cp.BCL
        @test all(getfield(fs, f) == getfield(cp, f) for f in fieldnames(typeof(cp)) if !(f in (:BCL, :BCR)))
        # a slot whose side is not R3X is refused (the parent patch has no R3X side)
        parent = createGrid(models[2].grid_params)
        @test_throws ErrorException Scythe.nest_border_relax_build(parent, 0.9, [meta])
    end
end

# ── B: worker runs ────────────────────────────────────────────────────────────────────────────

# JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
# version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
NBR_PIN_OFF = [(-1.8734870168090385e15, 2.0334570304780102e15),
                     (-3.47488338561182e14, 8.40740841615785e14)]   # test_nest_mass_refit.jl legacy pin

function nbr_run!(cfg; wpp = [1, 1])
    root = cfg.output.dir
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
    initialize_case!(cfg, build_model(cfg; segment = seg1))
    exec = ExecutionEnv(workers_per_patch = wpp, worker_threads = 1)
    for s in plan
        Scythe._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
    end
    return root
end
nbr_final(root, k, T) = [Scythe.JLD2.load(checkpoint_path(d, T)) for d in Scythe.segment_patch_dirs(root, k, 2)]
# the latest checkpoint of a patch directory (a later segment names its checkpoints by its own time)
nbr_lastckp(d) = (fs = filter(f -> endswith(f, ".jld2") && !occursin("_state", f), readdir(d; join = true));
                  fs[argmax([parse(Float64, replace(basename(f), ".jld2" => "")) for f in fs])])
nbr_bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))

# Interface noise of a run at every output time: over the band of the last NB child cells and the
# first NB parent cells (NetCDF regular grid), rms of w and rms of the second x-difference of w
# and rho_d (the 2-dx structure). Returns (times, rms_w, rms_d2w, rms_d2rho).
function nbr_interface_noise(root; k = 1, NB = 3)
    dirs = Scythe.segment_patch_dirs(root, k, 2)
    files(d) = sort(filter(f -> endswith(f, ".nc") &&
                                basename(f) != basename(Scythe.census_netcdf_path(d)),
                           readdir(d; join = true)),
                    by = f -> Scythe.NCDatasets.NCDataset(ds -> ds["time"][1], f))
    fc, fp = files(dirs[1]), files(dirs[2])
    @assert length(fc) == length(fp)
    T = Float64[]; W = Float64[]; D2W = Float64[]; D2R = Float64[]
    for (a, b) in zip(fc, fp)
        xs = Vector{Float64}[]; ws = Matrix{Float64}[]; rs = Matrix{Float64}[]
        t = 0.0
        for (f, side) in ((a, :child), (b, :parent))
            Scythe.NCDatasets.NCDataset(f) do ds
                t = ds["time"][1]
                x = Vector{Float64}(ds["x"][:])
                w = Array{Float64}(ds["w"][:, :, :])[1, :, :]
                r = Array{Float64}(ds["rho_d"][:, :, :])[1, :, :]
                dx = x[2] - x[1]
                sel = side === :child ? findall(>=(x[end] - NB * 5.0e3 - 1.0), x) : findall(<=(x[1] + NB * 10.0e3 + 1.0), x)
                push!(xs, x[sel]); push!(ws, w[sel, :]); push!(rs, r[sel, :])
            end
        end
        wb = vcat(ws...); rb = vcat(rs...)
        d2(F) = F[1:end-2, :] .- 2 .* F[2:end-1, :] .+ F[3:end, :]
        push!(T, t); push!(W, sqrt(sum(abs2, wb) / length(wb)))
        push!(D2W, sqrt(sum(abs2, vcat(d2(ws[1]), d2(ws[2]))) / (length(ws[1]) + length(ws[2]))))
        push!(D2R, sqrt(sum(abs2, vcat(d2(rs[1]), d2(rs[2]))) / (length(rs[1]) + length(rs[2]))))
    end
    return T, W, D2W, D2R
end

# per-step whole-nest integral of a slot from the patches' nest_mass traces (aligned on the parent's times)
function nbr_nest_series(dirs, slot)
    trs = [Scythe.read_nest_mass_trace(d) for d in dirs]
    tc = trs[end].time
    tot = zeros(length(tc))
    for tr in trs
        idx = [findfirst(t -> isapprox(t, tt; atol = 1e-9), tr.time) for tt in tc]
        tot .+= tr.slots[slot].Fa_new[idx]
        tot .+= parse(Float64, tr.hdr["refcol_$(slot)"]) * parse(Float64, tr.hdr["nominal_area"])
    end
    return tc, tot
end

# evaluate an expression in Main of worker w (the group master's globals `patch`, `model`)
nbr_eval(w, ex) = remotecall_fetch(Core.eval, w, Main, ex)

added = addprocs(3; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe

try

@testset "B1. a = 0 is the model before the option (bit for bit)" begin
    T = 8.0
    r_def = nbr_run!(nbr_tiny(mktempdir(), T, 0.0))
    r_0 = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_border_relax=0.0"]))
    pin(r) = [(sum(b["spectral"]), sum(abs, b["spectral"])) for b in nbr_final(r, 1, T)]
    @test pin(r_def) == NBR_PIN_OFF
    @test pin(r_0) == NBR_PIN_OFF
    for d in Scythe.segment_patch_dirs(r_0, 1, 2)
        @test !haskey(Scythe.JLD2.load(checkpoint_path(d, T)), "nest_border_relax")
    end
    r_9 = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_border_relax=0.9"]))
    @test pin(r_9) != NBR_PIN_OFF
    for d in Scythe.segment_patch_dirs(r_9, 1, 2)
        @test Scythe.nest_border_relax_archive(checkpoint_path(d, T)) == 0.9
        a = [Scythe.NCDatasets.NCDataset(ds -> ds.attrib["nest_border_relax"], f)
             for f in filter(f -> endswith(f, ".nc") &&
                                 basename(f) != basename(Scythe.census_netcdf_path(d)),
                             readdir(d; join = true))]
        @test !isempty(a) && all(==(0.9), a)
    end
end

# The live trio: after a run the child's group master still holds its patch, whose ahat is the
# last refit's trio. It must equal (1 - a) P + a F, P the parent's final payload (n_sub = 1: the
# child's last step pinned to the parent's last payload) and F the hook-constructed free fit of
# the child's final B (nest_mass_refit off: the B the blend saw).
# Under the limited vapor refit (the TC case) the same holds for every slot but the vapor, whose B
# the limiter rewrites after the blend.
@testset "B2. the live trio after a run is (1 - a) P + a F ($(refit) vapor refit)" for refit in ("full", "limited")
    T = 8.0; a = 0.9
    cfg = nbr_tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_border_relax=$(a)", "numerics.vapor_refit=$(refit)"])
    nbr_run!(cfg)
    owners = Dict{String,Int}()
    for w in added
        od = nbr_eval(w, :(isdefined(Main, :model) ? model.output_dir : ""))
        isempty(od) || (owners[basename(od)] = w)
    end
    wc, wp = owners["nest1"], owners["nest2"]
    models, topo = build_nest(build_model(cfg))
    meta = topo.interfaces[1].meta
    P = nbr_eval(wp, :(Springsteel.compute_interface_payload($(meta), patch)))
    Bc = nbr_eval(wc, :(copy(patch.spectral)))
    ah = nbr_eval(wc, :([d.ahat for d in patch.ibasis.data]))
    child = createGrid(models[1].grid_params)
    nz, nv = size(child.ibasis.data); bI = length(child.ibasis.data[1, 1].b)
    worst = 0.0
    skip = refit == "limited" ? models[1].grid_params.vars["nu_v"] : 0
    for v in 1:nv
        v == skip && continue
        fh = nbr_hook_free(child.ibasis.data[1, v]; left = false, right = true)
        for l in 1:nz
            Fh = NBR_CB.SAtransform(fh, Vector(Bc[((l - 1) * bI + 1):(l * bI), v]), zeros(bI))[nbr_trio(:right, bI)]
            want = (1 - a) .* P.border[:, l, v] .+ a .* Fh
            worst = max(worst, maximum(abs, ah[l, v][nbr_trio(:right, bI)] .- want) /
                               (maximum(abs, want) + eps()))
        end
    end
    println("nest border relax, live trio after the run ($(refit)): max relative |ahat - ((1-a)P + aF)| = $(worst)")
    @test worst <= 1e-12
end

@testset "B3. interface noise at a = 0.9 vs 0 (axisymmetric, sub-cycled, x-z)" begin
    T = 300.0; out = 15.0
    runs = Dict{String,String}()
    runs["axi 0"] = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; out = out))
    runs["axi 0.9"] = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; out = out, extra = ["numerics.nest_border_relax=0.9"]))
    sub = ["timestep.ts_per_patch=[0.25,0.5]"]
    runs["sub 0"] = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; out = out, extra = sub))
    runs["sub 0.9"] = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; out = out, extra = vcat(sub, ["numerics.nest_border_relax=0.9"])))
    runs["xz 0"] = nbr_run!(nbr_xz(mktempdir(), T; out = out))
    runs["xz 0.9"] = nbr_run!(nbr_xz(mktempdir(), T; out = out, extra = ["numerics.nest_border_relax=0.9"]))
    for case in ("axi", "sub", "xz")
        t, w0, d2w0, d2r0 = nbr_interface_noise(runs["$(case) 0"])
        _, w9, d2w9, d2r9 = nbr_interface_noise(runs["$(case) 0.9"])
        rw = w9 ./ w0; rd = d2w9 ./ d2w0; rr = d2r9 ./ d2r0
        h = length(t) ÷ 2
        println("nest border relax, $(case): a = 0.9 / a = 0 over $(length(t)) outputs to $(t[end]) s: " *
                "rms w max $(round(maximum(rw[2:end]); digits = 3)) last $(round(rw[end]; digits = 3)); " *
                "rms d2w max $(round(maximum(rd[2:end]); digits = 3)) last $(round(rd[end]; digits = 3)); " *
                "rms d2rho max $(round(maximum(rr[2:end]); digits = 3)) last $(round(rr[end]; digits = 3)); " *
                "a = 0.9 d2w second half / first half $(round(maximum(d2w9[h+1:end]) / maximum(d2w9[2:h]); digits = 3)) " *
                "(a = 0: $(round(maximum(d2w0[h+1:end]) / maximum(d2w0[2:h]); digits = 3)))")
        @test all(isfinite, w9) && all(isfinite, d2w9) && all(isfinite, d2r9)
        # no growth of interface noise relative to the reset. Measured (this test's band, 30 min
        # runs, nest_border_relax_build/RESULTS.txt): the ratio a = 0.9 / a = 0 of the band's
        # 2-dx noise is 1.0-1.75 and does not trend up (x-z: 1.75 in the first 5 min, 1.15 in the
        # last); a = 0.97 grows (x-z 3 -> 7.8 in 30 min) and a = 0.99 blows up. So: within 2x of
        # the reset at every output, and the ratio over the last third of the run no larger than
        # 1.25x its value over the first third.
        third(x) = (n = length(x) ÷ 3; (sum(x[2:n+1]) / n, sum(x[end-n+1:end]) / n))
        for (lab, r) in (("rms w", rw), ("rms d2w", rd), ("rms d2rho", rr))
            first3, last3 = third(r)
            @test maximum(r[2:end]) <= 2.0
            @test last3 <= 1.25 * first3
        end
        @test !nbr_bits(nbr_final(runs["$(case) 0"], 1, T)[1]["spectral"], nbr_final(runs["$(case) 0.9"], 1, T)[1]["spectral"])
    end
end

@testset "B4. a tiled child = the untiled one (to rounding)" begin
    T = 8.0
    wide(extra) = nbr_tiny(mktempdir(), T, 0.0; cells = "[8,8]", bounds = "[0.0,40.0e3,120.0e3]", extra = extra)
    r1 = nbr_run!(wide(["numerics.nest_border_relax=0.9"]))
    r2 = nbr_run!(wide(["numerics.nest_border_relax=0.9"]); wpp = [2, 1])
    r0 = nbr_run!(wide(String[]))
    A = nbr_final(r1, 1, T); Bt = nbr_final(r2, 1, T); O = nbr_final(r0, 1, T)
    for i in eachindex(A)
        dtile = maximum(abs, A[i]["spectral"] .- Bt[i]["spectral"])
        dmode = maximum(abs, A[i]["spectral"] .- O[i]["spectral"])
        println("nest border relax, tiling: patch $i max |2-tile child - untiled| = $(dtile), |a 0.9 - a 0| = $(dmode)")
        @test dmode > 0
        @test dtile <= 1e-6 * dmode
    end
end

# Conservation with a = 0.9. The whole-nest change per step splits exactly into the dynamics'
# part D = sum_p target_p(t) - Fa_new_p(t-1) (the end state's change from the previous refit) and
# the refit part R = sum_p (Fa_new_p(t) - target_p(t)). `profile` takes R to rounding on every
# patch. MEASURED (nest_border_relax_build/RESULTS.txt): at a = 0 the dynamics conserve the nest
# to rounding, so reset + profile closes; with the relaxed border D is NOT rounding (axi
# ~1.6e-10, x-z ~2e-9 of the nest per step: the child's border no longer equals the parent's
# field at the interface, so the two patches' interface fluxes no longer cancel), and a = 0.9 +
# profile leaves exactly D -- 100-300x less than a = 0.9 alone, not rounding.
@testset "B5. a = 0.9 + nest_mass_refit = profile: the refit closes per step; what remains is the dynamics'" begin
    T = 60.0
    trace = ["extra.options.nest_mass_trace=10"]
    r_p = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = vcat(trace, ["numerics.nest_border_relax=0.9", "numerics.nest_mass_refit=profile"])))
    r_o = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = vcat(trace, ["numerics.nest_border_relax=0.9"])))
    r_0p = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = vcat(trace, ["numerics.nest_mass_refit=profile"])))
    function split(r, slot)
        trs = [Scythe.read_nest_mass_trace(d) for d in Scythe.segment_patch_dirs(r, 1, 2)]
        n = minimum(length(tr.time) for tr in trs)
        tgt = sum(tr.slots[slot].target[1:n] for tr in trs); Fn = sum(tr.slots[slot].Fa_new[1:n] for tr in trs)
        M = abs(Fn[1]) + sum(parse(Float64, tr.hdr["refcol_$(slot)"]) * parse(Float64, tr.hdr["nominal_area"]) for tr in trs)
        patch = maximum(maximum(abs, tr.slots[slot].Fa_new[1:n] .- tr.slots[slot].target[1:n]) for tr in trs) / M
        return (tot = maximum(abs, diff(Fn)) / M, dyn = maximum(abs, tgt[2:end] .- Fn[1:end-1]) / M,
                ref = maximum(abs, Fn[2:end] .- tgt[2:end]) / M, patch = patch)
    end
    for slot in ("rho_d", "E_t")
        p = split(r_p, slot); o = split(r_o, slot); z = split(r_0p, slot)
        println("nest border relax, whole-nest $(slot) per step (max |.|/M): a 0.9 + profile total $(p.tot) " *
                "dynamics $(p.dyn) refit $(p.ref) (per patch $(p.patch)); a 0.9 alone total $(o.tot) " *
                "dynamics $(o.dyn); reset + profile total $(z.tot) dynamics $(z.dyn)")
        @test p.patch <= 1.0e-15                 # the constraint closes every patch's refit
        @test p.ref <= 1.0e-15                   # ... and the nest's refit part
        @test abs(p.tot - p.dyn) <= 1.0e-15      # what remains is the dynamics' part
        @test z.tot <= 1.0e-14                   # the reset: the dynamics conserve, the nest closes
        @test p.dyn > 1.0e-13                    # the relaxed border: the dynamics do not (measured)
        @test p.tot <= 0.02 * o.tot              # still 50x+ below the relaxation alone
        @test o.ref > 1.0e-12                    # the relaxation alone does not conserve
    end
end

# Restart: the relaxation carries no state; a chained run's first segment is bit for bit the
# first half of the uninterrupted one, the restart blends at t = 0 (the checkpointed B's free
# fit with the parent's payload), and the end-state jump of a chained vs uninterrupted run at
# a = 0.9 is of the order of the warm restart's own jump at a = 0.
@testset "B6. restart" begin
    T = 40.0
    full(a) = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_border_relax=$(a)"]))
    chain(a) = nbr_run!(nbr_tiny(mktempdir(), T, T / 2; extra = ["numerics.nest_border_relax=$(a)"]))
    rel = Dict{Float64,Float64}()
    for a in (0.0, 0.9)
        rf = full(a); rc = chain(a)
        h = nbr_final(rc, 1, T / 2); hf = [Scythe.JLD2.load(checkpoint_path(d, T / 2)) for d in Scythe.segment_patch_dirs(rf, 1, 2)]
        @test all(nbr_bits(h[i]["spectral"], hf[i]["spectral"]) for i in 1:2)
        e = [Scythe.JLD2.load(nbr_lastckp(d)) for d in Scythe.segment_patch_dirs(rc, 2, 2)]; ef = nbr_final(rf, 1, T)
        for d in Scythe.segment_patch_dirs(rc, 2, 2)
            @test Scythe.nest_border_relax_archive(nbr_lastckp(d)) == a
        end
        rel[a] = maximum(maximum(abs, e[i]["spectral"] .- ef[i]["spectral"]) / maximum(abs, ef[i]["spectral"]) for i in 1:2)
        log = read(joinpath(Scythe.segment_patch_dirs(rc, 2, 2)[1], "scythe_out.log"), String)
        a > 0 && @test occursin("restart: the t = 0 trio is blended", log)
    end
    println("nest border relax, restart: max relative |chained - uninterrupted| at the end: a = 0 $(rel[0.0]), a = 0.9 $(rel[0.9])")
    @test rel[0.9] <= 10 * rel[0.0]
end

# ── optional: the source option reproduces the study's hook ─────────────────────────────────
# SCYTHE_RELAX_HOOK = the path of ie_p2_relax.jl (untracked, in the main checkout's
# tools/hydrometeor_transport_proto/nest_interface/). The hook is included read-only, last, in
# this file's workers (it @eval-overrides a Scythe method there) and runs with nest_mass_refit =
# off + the trace, 1 worker per patch (the hook blends the master's ahat only); the source option
# and the reset run before it, same config. Same initial state, 120 steps.
@testset "B7. the source option reproduces the hook (optional)" begin
    hook = get(ENV, "SCYTHE_RELAX_HOOK", "")
    if isempty(hook) || !isfile(hook)
        @info "B7 skipped: set SCYTHE_RELAX_HOOK to the path of ie_p2_relax.jl to run it"
        @test_skip false
    else
        T = 60.0
        trace = ["extra.options.nest_mass_trace=10"]
        # the source option and the reset first; then the hook goes into this file's workers
        # (it @eval-overrides Scythe.nest_mass_refit! there for good: this is the file's last use
        # of them) and runs with the option off
        r_src = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = vcat(trace, ["numerics.nest_border_relax=0.9"])))
        r_off = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = trace))
        outd = mktempdir()
        Distributed.remotecall_eval(Main, added, :(global P2_OUT = $(outd)))
        Distributed.remotecall_eval(Main, added, :(ENV["P2_ALPHA"] = "0.9"))
        Distributed.remotecall_eval(Main, added, :(include($(hook))))
        r_hook = nbr_run!(nbr_tiny(mktempdir(), T, 0.0; extra = trace))
        @test isfile(joinpath(outd, "relax_nest1.txt"))           # the hook ran on the child
        H = nbr_final(r_hook, 1, T); S = nbr_final(r_src, 1, T); O = nbr_final(r_off, 1, T)
        for i in 1:2
            dsh = maximum(abs, S[i]["spectral"] .- H[i]["spectral"]) / maximum(abs, H[i]["spectral"])
            dho = maximum(abs, H[i]["spectral"] .- O[i]["spectral"]) / maximum(abs, H[i]["spectral"])
            println("nest border relax vs hook, patch $i after $(Int(T / 0.5)) steps: max relative |src - hook| = $(dsh), " *
                    "|hook - reset| = $(dho)")
            @test dho > 1e-10
            @test dsh <= 1e-6 * dho
        end
    end
end


finally
    rmprocs(added)
end

end
