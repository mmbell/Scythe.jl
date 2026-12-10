# test/test_nest_mass_refit.jl -- the opt-in mass-constrained refit of nested patches
# (options[:nest_mass_refit], numerics.nest_mass_refit; src/nest_mass_refit.jl).
#
# The per-step l_q-filtered refit conserves a patch's integral only when its BCs admit the
# constant. In a nest the parent's refit moves mass between its nominal area and the collar the
# child overwrites, and the child's R3X pin changes its integral by the trio mismatch
# (reference/session_2026-11_psd_aerosol/nest_interface_stage0/rootcause/RESULTS.txt). The
# constraint holds each refit to the integral of the patch's own end state (a child: its whole
# patch; a parent: its nominal area), per slot and vertical block, by a B-space correction along a
# fixed direction (:patch the fit-metric representer of the mass functional, :local one direction
# per interface confined to the coefficients next to it).
#
#   A. the algebra, in process: the solve-free functionals equal Springsteel's SA; the corrected
#      refit meets the target to rounding (both forms); :local moves only its zone; :off leaves
#      the state bit for bit; the collar share is the vertical load spectralTransform forms;
#      zero allocations.
#   B. a 2-patch Cartesian R nest AT REST (LinearAdvection1D, c = K = 0, l_q = 2 filter on): the
#      whole-nest integral drifts 1e-10..1e-8 per step with the constraint off and stays at
#      rounding with either form -- 1 worker per patch, a tiled parent (2 workers), a subcycled
#      child.
#   C. the moist-compressible axisymmetric 2-patch nest (tc_axisym shrunk, sources off): per-step
#      whole-nest budget of rho_d and E_t, :off = bitwise the run without the key, the trace
#      read-only, and a restart with the option on keeps the nest integral continuous (nested
#      restarts are warm in the model itself, so bit-for-bit restart is not available there).

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using SharedArrays

const NMR_CB = Springsteel.CubicBSpline

# ── A. algebra ── (the R nest is Cartesian: LinearAdvection1D refuses the radial fit weight;
# the in-process algebra below re-builds its grids with the radial weight, and part C runs the
# radially weighted axisymmetric nest)

# A 2-patch R nest (child [0, 40 km] 5 km cells, parent [40, 120 km] 10 km cells; the
# parent carries a one-cell collar into the child), built through build_nest.
function nmr_r_nest(tmp; mode = :off, trace = 0, wpp = [1, 1], ts = [1.0, 1.0], nsteps = 40,
                    c0 = 0.0)
    T = nsteps * maximum(ts)
    base = ModelParameters(
        ts = maximum(ts), integration_time = T, output_interval = T,
        equation_set = "LinearAdvection1D",
        initial_conditions = joinpath(tmp, "adv_ics.csv"),
        output_dir = joinpath(tmp, "out"),
        grid_params = GridParameters(geometry = "R", num_cells = 10, iMin = 0.0, iMax = 10.0,
                                     BCL = Dict("u" => NeumannBC()), BCR = Dict("u" => NeumannBC()),
                                     vars = Dict("u" => 1)),
        physical_params = Dict(:c_0 => c0, :K => 0.0),
        options = Dict{Symbol,Any}(:nest_mass_refit => mode, :nest_mass_trace => trace,
                                   :nest_mass_refit_vars => ["u"]))
    return NestedModelParameters(boundaries = [0.0, 40.0e3, 120.0e3], num_cells = [8, 8],
                                 ts = ts, workers_per_patch = wpp, base = base)
end

nmr_field(x) = 1.0 + 0.3 * exp(-((x - 40.0e3) / 15.0e3)^2) + 0.1 * cos(2pi * x / 33.0e3)

# patch spline objects and interface sides for the in-process algebra
function nmr_inprocess(models)
    radial(gp) = SpringsteelGridParameters(; (f => (f === :i_weight ? :radial : getfield(gp, f))
                                              for f in fieldnames(SpringsteelGridParameters))...)
    child = createGrid(radial(models[1].grid_params))
    parent = createGrid(radial(models[2].grid_params))
    # child: R3X right side; parent: collar = its first cell (mish columns 1:3)
    sides_c = [Scythe.NMRSide(:pin, :right, 40.0e3, Int[])]
    sides_p = [Scythe.NMRSide(:collar, :left, 40.0e3, collect(1:3))]
    return child, parent, sides_c, sides_p
end

function nmr_load(grid)
    x = vec(getGridpoints(grid))
    grid.physical[:, 1, 1] .= nmr_field.(x)
    sp = grid.ibasis.data[1, 1]
    return NMR_CB.SBtransform(sp.params, grid.physical[:, 1, 1])
end

@testset "nest mass-constrained refit" begin

@testset "A. algebra (in process)" begin
    tmp = mktempdir()
    models, topo = build_nest(nmr_r_nest(tmp))
    child, parent, sides_c, sides_p = nmr_inprocess(models)
    W(g) = vec(sum(g.ibasis.data[1, 1]._sb_matrix; dims = 1))     # i-quadrature weights
    for (grid, model, sides, ahat) in ((child, models[1], sides_c, [0.0, 0.0, 0.0, 1.31, 0.97, 1.12]),
                                       (parent, models[2], sides_p, Float64[]))
        sp = grid.ibasis.data[1, 1]
        bI = length(sp.b)
        if !isempty(ahat)
            sp.ahat[end-2:end] .= ahat[4:6]      # a pinned trio (the parent's, roughly)
        end
        B0 = nmr_load(grid)
        x = vec(getGridpoints(grid))
        col = isempty(sides[1].cols) ? 0.0 : sum(W(grid)[sides[1].cols] .* grid.physical[sides[1].cols, 1, 1])
        Inom = NMR_CB.SBtransform(sp.params, Float64.([!(i in sides[1].cols) for i in eachindex(x)]))
        target = sum(B0) - col
        a0 = NMR_CB.SAtransform(sp, B0)
        for mode in (:off, :patch, :local)
            nmr = Scythe.nest_mass_refit_build(grid, model, sides; mode = mode)
            nmr.colshare[1, 1, 1] = col
            Bm = reshape(copy(B0), :, 1)
            Scythe.nest_mass_refit!(nmr, Bm, grid, 1)
            B = vec(Bm)
            # the solve-free unconstrained integral and the target
            @test isapprox(nmr.err[1, 1] + nmr.target[1, 1], dot(Inom, a0); rtol = 1e-13)
            @test nmr.target[1, 1] ≈ target rtol = 1e-14
            a = NMR_CB.SAtransform(sp, B)
            if mode === :off
                @test B == B0                            # bit for bit
                @test abs(dot(Inom, a0) - target) > 1e-9 * abs(target)   # the defect exists
            else
                @test abs(dot(Inom, a) - target) <= 5e-15 * abs(target)
            end
            if mode === :local
                Z = Scythe.nest_mass_local_zone(sp.params.num_cells, sides[1].side, sides[1].kind)
                da = a .- a0
                outside = setdiff(1:bI, Z)
                @test maximum(abs, da[outside]) <= 1e-13 * maximum(abs, a0)     # rounding
                @test maximum(abs, da[Z]) > 1e-6 * maximum(abs, a0)
                @test length(Z) == Scythe.NEST_MASS_LOCAL_COEFFS
            end
            if mode === :patch
                # the correction is the minimum-norm one: a multiple of SA(I_nom, 0)
                g = NMR_CB.SAtransform(sp, Inom, zeros(bI))
                da = a .- a0
                @test norm(da .- (dot(da, g) / dot(g, g)) .* g) <= 1e-10 * norm(da)
            end
            # zero allocations per step (SharedArray, as in the model)
            S = SharedArray{Float64}(length(B0), 1); S[:, 1] .= B0
            Scythe.nest_mass_refit!(nmr, S, grid, 2)
            @test (@allocated Scythe.nest_mass_refit!(nmr, S, grid, 3)) == 0
        end
    end

    @testset "collar share = the vertical load spectralTransform forms (RiRk)" begin
        gp = Springsteel.compute_derived_params(SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 60.0e3, num_cells = 6,
                                       kMin = 0.0, kMax = 10.0e3, num_cells_k = 5,
                                       vars = Dict("rho_d" => 1, "E_t" => 2), i_weight = :radial,
                                       BCL = Dict("default" => NeumannBC()), BCR = Dict("default" => NaturalBC()),
                                       BCB = Dict("default" => NaturalBC()), BCT = Dict("default" => NaturalBC())))
        g = createGrid(gp)
        pts = getGridpoints(g)
        kD = gp.kDim
        for v in 1:2
            g.physical[:, v, 1] .= [1.0 + 0.1v * sin(p[1] / 7.0e3) * cos(p[2] / 3.0e3) for p in eachrow(pts)]
        end
        cols = [1, 2, 3]
        w = vec(sum(g.ibasis.data[1, 1]._sb_matrix; dims = 1))
        out = zeros(gp.b_kDim, 2)
        Scythe.nest_collar_share!(out, g, [1, 2], cols, w[cols])
        @test (@allocated Scythe.nest_collar_share!(out, g, [1, 2], cols, w[cols])) <= 160  # the w[cols] copy only
        fill!(out, 0.0)
        wc = w[cols]; sl = [1, 2]
        Scythe.nest_collar_share!(out, g, sl, cols, wc)
        @test (@allocated Scythe.nest_collar_share!(out, g, sl, cols, wc)) == 0
        fill!(out, 0.0); Scythe.nest_collar_share!(out, g, sl, cols, wc)
        # reference: the B of the field zeroed outside the collar columns, summed over the i-leg
        h = createGrid(gp)
        h.physical .= 0.0
        for c in cols, v in 1:2
            h.physical[((c - 1) * kD + 1):(c * kD), v, 1] .= g.physical[((c - 1) * kD + 1):(c * kD), v, 1]
        end
        spectralTransform!(h)
        bI = gp.b_iDim
        for v in 1:2, z in 1:gp.b_kDim
            @test out[z, v] ≈ sum(h.spectral[((z - 1) * bI + 1):(z * bI), v]) rtol = 1e-13 atol = 1e-12 * maximum(abs, out)
        end
    end

    @testset "validation" begin
        @test_throws ArgumentError build_nest(nmr_r_nest(tmp; mode = :sideways))
        nest = nmr_r_nest(tmp; mode = :patch)
        bad = NestedModelParameters(boundaries = nest.boundaries, num_cells = nest.num_cells,
            ts = nest.ts, workers_per_patch = nest.workers_per_patch,
            base = ModelParameters(; (f => (f === :options ? Dict{Symbol,Any}(:nest_mass_refit => :patch) :
                                            getfield(nest.base, f)) for f in fieldnames(ModelParameters))...))
        @test_throws ArgumentError build_nest(bad)          # no default conserved slot for this set
        # the config: one patch, or a geometry other than RiRk, is refused
        src = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        @test_throws ErrorException Scythe.validate(load_config(src; set = ["numerics.nest_mass_refit=local",
            "grid.boundaries=[0.0,100.0e3]", "grid.num_cells=[10]"]))
        cfg = load_config(src; set = ["numerics.nest_mass_refit=local"])
        @test Scythe.build_physics(cfg)[1][:nest_mass_refit] === :local
        cfg0 = load_config(src)
        @test !haskey(Scythe.build_physics(cfg0)[1], :nest_mass_refit)
        @test !occursin("nest_mass_refit", Scythe.canonical_toml(cfg0))
        @test occursin("nest_mass_refit = \"local\"", Scythe.canonical_toml(cfg))
    end
end

# ── B and C need worker processes ─────────────────────────────────────────────────────────

function nmr_write_r_ics(models)
    for m in models
        g = createGrid(m.grid_params)
        open(m.initial_conditions, "w") do io
            println(io, "u")
            for x in vec(getGridpoints(g))
                println(io, nmr_field(x))
            end
        end
    end
end

# whole-nest integral per step from the patches' traces (aligned on the coarsest patch's times)
function nmr_nest_series(dirs, slot; refmass = false)
    trs = [Scythe.read_nest_mass_trace(d) for d in dirs]
    tc = trs[end].time
    tot = zeros(length(tc))
    for tr in trs
        idx = [findfirst(t -> isapprox(t, tt; atol = 1e-9), tr.time) for tt in tc]
        tot .+= tr.slots[slot].Fa_new[idx]
        refmass && (tot .+= parse(Float64, tr.hdr["refcol_$(slot)"]) * parse(Float64, tr.hdr["nominal_area"]))
    end
    return tc, tot, trs
end

added = addprocs(3; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe

try

@testset "B. R nest at rest, filter on" begin
    results = Dict{Any,Float64}()
    for (label, kw) in (("1+1 workers", (wpp = [1, 1],)), ("tiled parent", (wpp = [1, 2],)),
                        ("subcycled child", (wpp = [1, 1], ts = [0.5, 1.0])))
        for mode in (:off, :patch, :local)
            tmp = mktempdir()
            nest = nmr_r_nest(tmp; mode = mode, trace = 5, kw...)
            models, _ = build_nest(nest)
            nmr_write_r_ics(models)
            integrate_nested_model(nest)
            _, M, trs = nmr_nest_series([m.output_dir for m in models], "u")
            dM = maximum(abs, diff(M)) / abs(M[1])
            results[(label, mode)] = dM
            println("nest mass refit, R at rest, $(label), :$(mode): max per-step |dM|/M = $(dM)")
            if mode === :off
                @test dM > 1.0e-12            # the refit's defect (fails today, the point of the option)
                @test all(iszero, trs[1].slots["u"].corr)
            else
                @test dM < 2.0e-15            # rounding
            end
        end
    end
end

@testset "C. moist-compressible axisymmetric 2-patch nest" begin
    src = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
    tiny(root, T, seg; extra = String[]) = load_config(src; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$(T / 2)", "output.restart_interval=$(T / 2)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=spline", "timestep.ts=0.5"], extra))
    exec = ExecutionEnv(workers_per_patch = [1, 1], worker_threads = 1)
    function run!(cfg)
        root = cfg.output.dir
        plan = Scythe.segment_plan(cfg)
        mkpath(root)
        seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
        initialize_case!(cfg, build_model(cfg; segment = seg1))
        for s in plan
            Scythe._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
        end
        return root
    end
    final_b(root, k, T) = [Scythe.JLD2.load(checkpoint_path(d, T))
                           for d in Scythe.segment_patch_dirs(root, k, 2)]
    bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
    same_state(A, B) = all(bits(A[i]["spectral"], B[i]["spectral"]) for i in eachindex(A))
    T = 8.0                               # 16 steps
    r_off = run!(tiny(mktempdir(), T, 0.0))
    r_offtr = run!(tiny(mktempdir(), T, 0.0; extra = ["extra.options.nest_mass_trace=4"]))
    r_loc = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=local", "extra.options.nest_mass_trace=4"]))
    r_pat = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=patch", "extra.options.nest_mass_trace=4"]))
    r_locseg = run!(tiny(mktempdir(), T, T / 2; extra = ["numerics.nest_mass_refit=local", "extra.options.nest_mass_trace=4"]))

    @testset ":off is the model without the key, bit for bit (the trace only reads)" begin
        @test same_state(final_b(r_off, 1, T), final_b(r_offtr, 1, T))
        @test !same_state(final_b(r_off, 1, T), final_b(r_loc, 1, T))
    end
    # A nested restart is WARM in the model without the option (run_nested_patch carries no
    # restart state: AB3 histories restart with an Euler step, logged as "WARM, NOT bitwise"), so
    # a restarted nest is not bit for bit the uninterrupted one with or without the constraint.
    # What the constraint must guarantee is that it carries no state of its own: the checkpoint
    # holds the constrained B, and the first refit after the restart meets the constraint on it,
    # so the whole-nest integral is continuous across the segment boundary to rounding.
    @testset "restart: the constraint carries no state (the nest integral is continuous)" begin
        for slot in ("rho_d", "E_t")
            _, M1, _ = nmr_nest_series(Scythe.segment_patch_dirs(r_locseg, 1, 2), slot; refmass = true)
            _, M2, _ = nmr_nest_series(Scythe.segment_patch_dirs(r_locseg, 2, 2), slot; refmass = true)
            M = vcat(M1, M2)
            @test maximum(abs, diff(M)) / abs(M[1]) < 1.0e-14
            # and segment 1 is bit for bit the first half of the uninterrupted run
            @test bits(M1, nmr_nest_series(Scythe.segment_patch_dirs(r_loc, 1, 2), slot; refmass = true)[2][1:length(M1)])
        end
    end
    @testset "per-step whole-nest budget" begin
        dirs(r) = Scythe.segment_patch_dirs(r, 1, 2)
        for slot in ("rho_d", "E_t")
            rel = Dict{String,Float64}()
            for (lab, r) in (("off", r_offtr), ("local", r_loc), ("patch", r_pat))
                _, M, _ = nmr_nest_series(dirs(r), slot; refmass = true)
                rel[lab] = maximum(abs, diff(M)) / abs(M[1])
            end
            println("nest mass refit, axisym 2-patch, $(slot): max per-step |dM|/M = $(rel)")
            @test rel["off"] > 1.0e-13
            @test rel["local"] < 1.0e-14
            @test rel["patch"] < 1.0e-14
        end
    end
end

finally
    rmprocs(added)
end

end
