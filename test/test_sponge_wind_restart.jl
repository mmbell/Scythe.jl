# test/test_sponge_wind_restart.jl -- the sponge toward the initial wind profile
# (physics.sponge.wind_target = "initial", src/sponge_wind.jl) through the segment driver:
#
#   A. a run continued from its checkpoint is bit for bit the uninterrupted one (x-z slice, 3-D box),
#      and relaxes toward the INITIAL wind, not the wind at the restart;
#   B. checkpoints written with and without the option, read with and without it;
#   C. two workers, shared and remote spectral transport, against one;
#   D. a nest: each patch's own target, kept across its (warm) restart.
#
# The operator, the energy and the census are test_sponge_wind_target.jl.

using Test
using Printf
using Distributed
using Scythe
using Springsteel
using Scythe: CSV, DataFrame

const SWR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const SWR_SEG = 6.5          # 13 steps at ts = 0.5 s
const SWR_L = 48.0e3
const SWR_LY = 24.0e3

swr_U(z) = 4.0 + 8.0 * cos(pi * z / 25.0e3)
swr_V(z) = -5.0 * cos(pi * z / 25.0e3)

function swr_cfg(root, geo; segmented, target = "initial")
    set = ["output.dir=$root", "grid.z_top=25000.0", "grid.num_cells_k=50", "timestep.ts=0.5",
           "run.integration_time=$(2 * SWR_SEG)", "run.segment_length=$(segmented ? SWR_SEG : 0.0)",
           "output.interval=$(SWR_SEG)", "output.restart_interval=$(SWR_SEG)",
           "initial_conditions.temperature_bubble.xr=8.0e3",
           "physics.sponge.wind_target=$target", "physics.sponge.alpha=0.05",
           "physics.sponge.z_damp=12000.0",
           "physics.microphysics.ice=none", "physics.radiation.scheme=none",
           "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false"]
    append!(set, geo === :nest ?
        ["grid.boundaries=[0.0,$(SWR_L),$(1.5 * SWR_L)]", "grid.num_cells=[12,3]",
         "initial_conditions.temperature_bubble.xc=24.0e3"] :
        ["grid.boundaries=[0.0,$(SWR_L)]", "grid.num_cells=[6]",
         "initial_conditions.temperature_bubble.xc=24.0e3"])
    geo === :rrr && append!(set, ["run.equation_set=moist_compressible_RRR", "grid.geometry=RRR",
         "grid.boundaries_j=[0.0,$(SWR_LY)]", "grid.num_cells_j=[3]",
         "initial_conditions.temperature_bubble.yc=12.0e3"])
    return load_config(SWR_OWB; set)
end

# A sheared wind with an overturning flow (its u'w' moves the mean wind, so the wind at the restart
# is not the initial one), and its kinetic energy.
function swr_seed!(root, paths)
    ref = [parse.(Float64, split(l)) for l in eachline(joinpath(root, "reference.ref"))]
    for path in paths
        df = CSV.read(path, DataFrame)
        for g in 1:size(df, 1)
            x = df[g, "r"]; z = df[g, "z"]; r = ref[mod1(g, length(ref))]
            y = "l" in names(df) ? df[g, "l"] : 0.0
            u = swr_U(z) * sin(pi * x / SWR_L)^2 + 3.0 * sin(2pi * x / SWR_L) * cos(4pi * z / 25.0e3)
            v = "v" in names(df) ? swr_V(z) * sin(pi * y / SWR_LY)^2 : 0.0
            w = 2.0 * sin(2pi * x / SWR_L) * sin(pi * z / 25.0e3)
            df[g, "u"] += u; df[g, "w"] += w
            "v" in names(df) && (df[g, "v"] += v)
            df[g, "E_t"] += 0.5 * (r[3] + r[4]) * (u^2 + v^2 + w^2)
        end
        CSV.write(path, df)
    end
end

# `integrate_model` on this process as the only worker (test_bitwise_restart.jl)
function swr_inprocess(model)
    w = [myid()]
    redirect_stdout(devnull) do
        patch = initialize_model(model, w)
        wait(Scythe.save_at(w[1], :patch, patch))
        ctx = Scythe.netcdf_output_context(patch, model)
        run_model(patch, model, w; ctx = ctx)
        finalize_model(patch, model; ctx = ctx, workerids = w)
    end
    return nothing
end

function swr_run(root, geo; segmented = false, target = "initial", integrate = swr_inprocess,
                 exec = ExecutionEnv())
    cfg = swr_cfg(root, geo; segmented, target)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    n = geo === :nest ? 2 : 1
    ics = Scythe.initial_ics_paths(cfg, root, n)
    redirect_stdout(devnull) do
        initialize_case!(cfg, build_model(cfg; segment = merge(plan[1], (initial_conditions = ics,))))
    end
    swr_seed!(root, ics)
    for s in plan
        redirect_stdout(devnull) do
            Scythe._run_segment(cfg, s.index, exec; integrate)
        end
    end
    return cfg
end

swr_cp(root, k, t; nest = "") =
    Scythe.checkpoint_path(joinpath(root, Scythe.segment_dirname(k), nest), t)
swr_same(a, b) = a.z == b.z && a.U == b.U && a.V == b.V

# the mean wind a checkpoint's state holds
function swr_mean(cp, cfg)
    model = build_model(cfg)
    g = load_grid(cp)
    pts = Scythe.getGridpoints(g)
    return Scythe.sponge_wind_mean(model, g, pts, Float64.(pts[1:model.grid_params.kDim, end]))
end

@testset "sponge wind target: restarts, workers, nests" begin
    tmp = mktempdir()

    @testset "A. restart chain, $(geo)" for geo in (:xz, :rrr)
        ca = joinpath(tmp, "a_$(geo)"); cb = joinpath(tmp, "b_$(geo)")
        cfg = swr_run(ca, geo)
        swr_run(cb, geo; segmented = true)
        a = swr_cp(ca, 1, 2 * SWR_SEG); b = swr_cp(cb, 2, SWR_SEG); mid = swr_cp(cb, 1, SWR_SEG)
        ga = load_grid(a); gb = load_grid(b)
        @test ga.spectral == gb.spectral
        @test isequal(ga.physical, gb.physical)
        sa = Scythe.restart_state_load(Scythe.restart_state_path(a))
        sb = Scythe.restart_state_load(Scythe.restart_state_path(b))
        @test sa["step"] == sb["step"] == 26
        @test all(k -> isequal(sa["tiles"][1][k], sb["tiles"][1][k]), union(keys(sa["tiles"][1]), keys(sb["tiles"][1])))
        # the census row with the target's share is carried with its history
        @test size(sa["tiles"][1]["mtile.ebudget.esrc_nm1"], 1) == Scythe.ECEN_NAB + 1
        # one target throughout, the initial wind's mean, and not the wind at the restart
        t = [Scythe.sponge_wind_archive(p) for p in (a, mid, b)]
        @test swr_same(t[1], t[2]) && swr_same(t[2], t[3])
        z = t[1].z
        shape = 0.5             # the mean of sin^2
        @test maximum(abs, t[1].U .- shape .* swr_U.(z)) < 0.05
        geo === :rrr && @test maximum(abs, t[1].V .- shape .* swr_V.(z)) < 0.2
        m = swr_mean(mid, cfg)
        d = maximum(abs, (m.U .- t[1].U)[z .> 12000.0])
        @printf("  %s: max |mean u at the restart - target| in the sponge %.2e m/s\n", geo, d)
        @test d > 1.0e-3
    end

    @testset "B. checkpoints and the option" begin
        on = swr_cp(joinpath(tmp, "b_xz"), 1, SWR_SEG)
        cz = swr_run(joinpath(tmp, "zero"), :xz; segmented = true, target = "zero")
        off = swr_cp(joinpath(tmp, "zero"), 1, SWR_SEG)
        @test Scythe.sponge_wind_archive(off) === nothing
        @test !any(k -> startswith(k, "sponge"), Scythe.JLD2.jldopen(f -> collect(keys(f)), off, "r"))
        ci = swr_cfg(joinpath(tmp, "x"), :xz; segmented = true)
        mk(cfg, cp) = build_model(cfg; segment = merge(Scythe.segment_plan(cfg)[2], (initial_conditions = [cp],)))
        function setup(cfg, cp)
            model = mk(cfg, cp)
            pt = Scythe.box_grid(model.grid_params)
            Scythe.load_initial_conditions!(pt, model)
            return Scythe.sponge_wind_target_setup!(model, pt), model
        end
        # without the option: either checkpoint, no target
        for cp in (on, off)
            t, m = setup(cz, cp)
            @test t === nothing && Scythe.sponge_wind_profile(m) === nothing
        end
        # with it: the checkpoint's own target, or a refusal that says why
        t, m = setup(ci, on)
        @test swr_same(t, Scythe.sponge_wind_archive(on))
        err = try setup(ci, off); "" catch e; sprint(showerror, e) end
        @test occursin("carries no target wind profile", err)
        # a target is captured afresh for each run of a model, never left over
        m.options[:sponge_wind_target] = :zero
        patch = Scythe.box_grid(m.grid_params); Scythe.load_initial_conditions!(patch, m)
        @test Scythe.sponge_wind_target_setup!(m, patch) === nothing
        @test !haskey(m.options, :sponge_wind_profile)
    end

    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        w2 = added[1:2]
        @testset "C. two workers, $(geo)" for geo in (:xz, :rrr)
            root(n) = joinpath(tmp, "$(n)_$(geo)")
            swr_run(root("sh"), geo; integrate = m -> integrate_model(m; workerids = w2))
            swr_run(root("rm"), geo; integrate = m -> integrate_model(m; workerids = w2, spectral_transport = :remote))
            g1 = load_grid(swr_cp(root("a"), 1, 2 * SWR_SEG))
            gs = load_grid(swr_cp(root("sh"), 1, 2 * SWR_SEG))
            gr = load_grid(swr_cp(root("rm"), 1, 2 * SWR_SEG))
            # remote is shared, bit for bit; two tiles are one to the rounding of the halo sums
            @test gr.spectral == gs.spectral && isequal(gr.physical, gs.physical)
            d = maximum(maximum(abs, gs.physical[:, v, 1] .- g1.physical[:, v, 1]) /
                        max(maximum(abs, g1.physical[:, v, 1]), 1.0e-10) for v in (g1.params.vars[n] for n in ("u", "w", "E_t")))
            @printf("  %s: 2 workers against 1, scaled max difference of u, w, E_t %.1e\n", geo, d)
            @test d <= 1.0e-10
            log = read(joinpath(root("rm"), "seg_01", "scythe_out.log"), String)
            @test occursin("the sponge relaxes u, v toward the initial wind profile", log)
            @test occursin("of which on the wind target", log)
            swr = Scythe.sponge_wind_archive(swr_cp(root("rm"), 1, 2 * SWR_SEG))
            @test swr_same(swr, Scythe.sponge_wind_archive(swr_cp(root("a"), 1, 2 * SWR_SEG)))
        end

        @testset "D. nest [2, 1]" begin
            r = joinpath(tmp, "nest")
            swr_run(r, :nest; segmented = true, integrate = integrate_nested_model,
                    exec = ExecutionEnv(workers_per_patch = [2, 1], worker_threads = 1))
            t = [Scythe.sponge_wind_archive(swr_cp(r, k, SWR_SEG; nest = "nest$(i)")) for k in 1:2, i in 1:2]
            @test all(!isnothing, t)
            @test swr_same(t[1, 1], t[2, 1]) && swr_same(t[1, 2], t[2, 2])
            @test t[1, 1].U != t[1, 2].U              # each patch the mean over itself
            for i in 1:2
                @test all(isfinite, load_grid(swr_cp(r, 2, SWR_SEG; nest = "nest$(i)")).spectral)
                c = Scythe.read_census(joinpath(r, "seg_02", "nest$(i)"))
                @test maximum(abs, c.sponge_wind_forcing) > 0.0
            end
        end
    finally
        rmprocs(added)
    end
end
