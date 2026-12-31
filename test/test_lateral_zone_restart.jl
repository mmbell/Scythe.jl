# test/test_lateral_zone_restart.jl -- the absorbing lateral zone ([boundary_conditions.lateral_zone],
# src/lateral_zone.jl) through the segment driver:
#
#   A. a run continued from its checkpoint is bit for bit the uninterrupted one, and relaxes toward
#      the INITIAL state, not the state at the restart;
#   B. checkpoints written with and without the option, read with and without it;
#   C. two workers, shared and remote spectral transport, against one;
#   D. under the horizontal semi-implicit solve (the zone is explicit).
#
# The operator, the energy and the census are test_lateral_zone.jl.

using Test
using Printf
using Distributed
using Scythe
using Springsteel
using Scythe: CSV, DataFrame

const LZR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const LZR_SEG = 6.5          # 13 steps at ts = 0.5 s
const LZR_L = 48.0e3
const LZR_LY = 48.0e3
const LZR_CASES = ((:xz, "walls", "none"), (:xz, "periodic", "all"),
                   (:rrr, "walls", "vapor"), (:rrr, "periodic", "all"))

function lzr_cfg(root, geo, lateral, water; segmented, zone = true, width = 17.0e3, extra = String[])
    set = ["output.dir=$root", "grid.z_top=25000.0", "grid.num_cells_k=50", "timestep.ts=0.5",
           "run.integration_time=$(2 * LZR_SEG)", "run.segment_length=$(segmented ? LZR_SEG : 0.0)",
           "output.interval=$(LZR_SEG)", "output.restart_interval=$(LZR_SEG)",
           "boundary_conditions.lateral=$lateral",
           "initial_conditions.temperature_bubble.xr=16.0e3", "initial_conditions.temperature_bubble.xc=10.0e3",
           "physics.microphysics.ice=none", "physics.radiation.scheme=none",
           "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
           "grid.boundaries=[0.0,$(LZR_L)]", "grid.num_cells=[6]"]
    zone && append!(set, ["boundary_conditions.lateral_zone.width=$width",
                          "boundary_conditions.lateral_zone.timescale=20.0",
                          "boundary_conditions.lateral_zone.water=$water"])
    geo === :rrr && append!(set, ["run.equation_set=moist_compressible_RRR", "grid.geometry=RRR",
         "grid.boundaries_j=[0.0,$(LZR_LY)]", "grid.num_cells_j=[6]",
         "initial_conditions.temperature_bubble.yc=12.0e3"])
    return load_config(LZR_OWB; set = vcat(set, extra))
end

# An overturning flow, cloud and rain over the whole domain (the zones included), with their energy.
function lzr_seed!(root, paths)
    ref = [parse.(Float64, split(l)) for l in eachline(joinpath(root, "reference.ref"))]
    for path in paths
        df = CSV.read(path, DataFrame)
        for g in 1:size(df, 1)
            x = df[g, "r"]; z = df[g, "z"]; r = ref[mod1(g, length(ref))]
            u = 3.0 * sin(2pi * x / LZR_L) * cos(4pi * z / 25.0e3)
            w = 2.0 * sin(2pi * x / LZR_L) * sin(pi * z / 25.0e3)
            df[g, "u"] += u; df[g, "w"] += w
            df[g, "E_t"] += 0.5 * (r[3] + r[4]) * (u^2 + w^2)
            if z < 8.0e3
                q = 1.0e-3 * sin(pi * z / 8.0e3)^2 * (1.0 + 0.5 * cos(2pi * x / LZR_L))
                T = r[2] / (r[3] * Scythe.Rd + r[4] * Scythe.Rv)
                e = Scythe.Cpv * T - Scythe.L_v(T) + Scythe.gravity * z
                for n in ("rho_c", "rho_r"); n in names(df) && (df[g, n] += q; df[g, "E_t"] += q * e); end
                "n_r" in names(df) && (df[g, "n_r"] += q / 1.0e-7)
            end
        end
        CSV.write(path, df)
    end
end

# `integrate_model` on this process as the only worker (test_bitwise_restart.jl)
function lzr_inprocess(model)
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

function lzr_run(root, case; segmented = false, zone = true, integrate = lzr_inprocess, extra = String[])
    cfg = lzr_cfg(root, case...; segmented, zone, extra)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    ics = Scythe.initial_ics_paths(cfg, root, 1)
    redirect_stdout(devnull) do
        initialize_case!(cfg, build_model(cfg; segment = merge(plan[1], (initial_conditions = ics,))))
    end
    lzr_seed!(root, ics)
    for s in plan
        redirect_stdout(devnull) do
            Scythe._run_segment(cfg, s.index, ExecutionEnv(); integrate)
        end
    end
    return cfg
end

lzr_cp(root, k, t) = Scythe.checkpoint_path(joinpath(root, Scythe.segment_dirname(k)), t)
lzr_same(a, b) = all(q -> isequal(getfield(a, q), getfield(b, q)), fieldnames(typeof(a)))
lzr_root(tmp, n, case) = joinpath(tmp, join((n, case...), "_"))

@testset "lateral zone: restarts and workers" begin
    tmp = mktempdir()

    @testset "A. restart chain, $(join(case, " "))" for case in LZR_CASES
        ra = lzr_root(tmp, "a", case); rb = lzr_root(tmp, "b", case)
        lzr_run(ra, case); lzr_run(rb, case; segmented = true)
        a = lzr_cp(ra, 1, 2 * LZR_SEG); b = lzr_cp(rb, 2, LZR_SEG); mid = lzr_cp(rb, 1, LZR_SEG)
        ga = load_grid(a); gb = load_grid(b)
        @test ga.spectral == gb.spectral
        @test isequal(ga.physical, gb.physical)
        sa = Scythe.restart_state_load(Scythe.restart_state_path(a))
        sb = Scythe.restart_state_load(Scythe.restart_state_path(b))
        @test sa["step"] == sb["step"] == 26
        @test all(k -> isequal(sa["tiles"][1][k], sb["tiles"][1][k]), union(keys(sa["tiles"][1]), keys(sb["tiles"][1])))
        @test size(sa["tiles"][1]["mtile.ebudget.esrc_nm1"], 1) == Scythe.ECEN_NAB + Scythe.LZ_NAB
        t = [Scythe.lateral_zone_archive(p) for p in (a, mid, b)]
        @test lzr_same(t[1], t[2]) && lzr_same(t[2], t[3])
        # the target is the initial state, not the one at the restart
        g = load_grid(mid); K = length(t[1].z); pts = Scythe.getGridpoints(g)
        d = maximum(abs, g.physical[1:K, g.params.vars["u"], 1] .- t[1].u[:, 1])
        @printf("  %s: max |u at the restart - target| in the first column %.2e m/s\n", join(case, " "), d)
        @test d > 1.0e-4
        c = Scythe.read_census(joinpath(ra, "seg_01"))
        @test maximum(abs, c.src_lateral_zone) > 0.0
        @test maximum(abs.(c.E_budget ./ c.E_int)) < 1.0e-11
        @test maximum(abs.(c.rho_w_budget ./ c.rho_w_int)) < 1.0e-10
        @test maximum(abs.(c.rho_d_budget ./ c.rho_d_int)) < 1.0e-12
    end

    @testset "B. checkpoints and the option" begin
        case = LZR_CASES[1]
        on = lzr_cp(lzr_root(tmp, "b", case), 1, LZR_SEG)
        r0 = joinpath(tmp, "nozone")
        c0 = lzr_run(r0, case; segmented = true, zone = false)
        off = lzr_cp(r0, 1, LZR_SEG)
        @test Scythe.lateral_zone_archive(off) === nothing && !Scythe.lateral_zone_archived(off)
        @test !any(k -> startswith(k, "lateral_zone"), Scythe.JLD2.jldopen(f -> collect(keys(f)), off, "r"))
        function setup(cp; kw...)
            cfg = lzr_cfg(joinpath(tmp, "x"), case...; segmented = true, kw...)
            model = build_model(cfg; segment = merge(Scythe.segment_plan(cfg)[2], (initial_conditions = [cp],)))
            pt = Scythe.box_grid(model.grid_params)
            Scythe.load_initial_conditions!(pt, model)
            return Scythe.lateral_zone_setup!(model, pt), model
        end
        err(f) = try f(); "" catch e; sprint(showerror, e) end
        for cp in (on, off)          # without the option: either checkpoint, no zone
            t, m = setup(cp; zone = false)
            @test t === nothing && Scythe.lateral_zone_target(m) === nothing
        end
        arch = Scythe.lateral_zone_archive(on)
        t, m = setup(on)
        @test lzr_same(t, arch)
        # a narrower zone takes its part of the checkpoint's columns, with its own rates
        t, m = setup(on; width = 9.0e3)
        js = [findfirst(==(x), arch.x) for x in t.x]
        @test 0 < length(js) < length(arch.x)
        @test t.T == arch.T[:, js] && all(t.sigma .< arch.sigma[js] .+ 1e-15)
        # a wider one is not covered; a checkpoint without the target is refused
        @test occursin("does not cover", err(() -> setup(on; width = 23.0e3)))
        @test occursin("carries no lateral zone target", err(() -> setup(off)))
    end

    @testset "D. $(name)" for (name, extra) in (
            ("horizontal_semiimplicit", ["numerics.horizontal_semiimplicit=true"]),)
        case = (:xz, "walls", "vapor"); w = Float64[]
        for zone in (false, true)
            root = joinpath(tmp, "si_$(name)_$(zone)")
            lzr_run(root, case; zone, extra = vcat(extra, "numerics.water_transport=spline"))
            c = Scythe.read_census(joinpath(root, "seg_01"))
            @test maximum(abs.(c.E_budget ./ c.E_int)) < 1.0e-13
            @test maximum(abs.(c.rho_w_budget ./ c.rho_w_int)) < 1.0e-13
            @test maximum(abs.(c.rho_d_budget ./ c.rho_d_int)) < 1.0e-13
            zone && @test maximum(abs, c.src_lateral_zone) > 0.0
            g = load_grid(lzr_cp(root, 1, 2 * LZR_SEG))
            @test all(isfinite, g.physical[:, :, 1])
            push!(w, maximum(abs, g.physical[:, g.params.vars["w"], 1]))
        end
        @test w[2] < 1.1 * w[1]
    end

    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        w2 = added[1:2]
        @testset "C. two workers, $(join(case, " "))" for case in LZR_CASES
            root(n) = lzr_root(tmp, n, case)
            lzr_run(root("sh"), case; integrate = m -> integrate_model(m; workerids = w2))
            lzr_run(root("rm"), case; integrate = m -> integrate_model(m; workerids = w2, spectral_transport = :remote))
            g1 = load_grid(lzr_cp(root("a"), 1, 2 * LZR_SEG))
            gs = load_grid(lzr_cp(root("sh"), 1, 2 * LZR_SEG))
            gr = load_grid(lzr_cp(root("rm"), 1, 2 * LZR_SEG))
            # remote is shared, bit for bit; two tiles are one to the rounding of the halo sums
            @test gr.spectral == gs.spectral && isequal(gr.physical, gs.physical)
            d = maximum(maximum(abs, gs.physical[:, v, 1] .- g1.physical[:, v, 1]) /
                        max(maximum(abs, g1.physical[:, v, 1]), 1.0e-10)
                        for v in (g1.params.vars[n] for n in ("p", "u", "w", "E_t", "rho_c", "rho_r")))
            @printf("  %s: 2 workers against 1, scaled max difference %.1e\n", join(case, " "), d)
            @test d <= 1.0e-10
            # each tile holds its own part of the target; so does each worker's model, but for the
            # first's, which writes the checkpoints and has all of it
            n = [remotecall_fetch(Core.eval, w, Main, :(length(mtile.lzone.tgt.x))) for w in w2]
            nm = [remotecall_fetch(Core.eval, w, Main, :(length(Scythe.lateral_zone_target(model).x))) for w in w2]
            t = Scythe.lateral_zone_archive(lzr_cp(root("rm"), 1, 2 * LZR_SEG))
            @test sum(n) == length(t.x) && all(n .> 0) && nm == [length(t.x), n[2]]
            @test lzr_same(t, Scythe.lateral_zone_archive(lzr_cp(root("a"), 1, 2 * LZR_SEG)))
            log = read(joinpath(root("rm"), "seg_01", "scythe_out.log"), String)
            @test occursin("absorbing lateral zone", log) && occursin("lateral_zone=", log)
        end
    finally
        rmprocs(added)
    end
end
