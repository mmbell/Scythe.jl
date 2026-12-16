# test/test_wt_substeps.jl -- sub-cycling of the FV/DG condensate transport
# (`options[:wt_substeps]`, config `numerics.wt_substeps`; default 1 = one SSP-RK3 step per model
# step, the code without it).
#
# With `wt_substeps = m > 1` the patch transport step takes m SSP-RK3 steps of Δt/m inside one
# model step: the dry-air mass flux of the closure is held over the whole step (it is the step
# mean), the dry density runs linearly through the sub-steps, the fall speeds and the carried
# specific energies stay the ones captured at state n, and the surface/energy ledger uses the
# mean of the sub-steps' sedimentation fluxes. `:auto` chooses m every step: the smallest m whose
# sub-step outflow Courant number is at or below `wt_substeps_courant` (m = 1: the unsplit step,
# bitwise), capped by `wt_substeps_max`. The microphysics is NOT sub-stepped.
#
# What is tested: the readers, registry and config plumbing; m = 1 and auto-below-target are
# bitwise the default; on the x-z slice, the axisymmetric set and the 3-D box (RRR), at m = 2 and
# under auto with m forced above 1: a constant mixing ratio stays constant to rounding, the
# per-step condensate budget and the sedimentation energy ledger close to rounding, nothing is
# made negative, and every sub-step meets the target; the all-water (:dg) total closes against
# the surface flux; the cap stops the run with the Courant number, m and the sub-cell; tiled ==
# untiled and the thread split is bitwise (fixed m and auto); the step allocates nothing; spline
# water says once that the option is inert. (Bitwise restarts: test_bitwise_restart.jl.)

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Distributed
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

const WTS_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")

# the per-step condensate budget (mass moments, against the ground ledger) and the energy
# ledger, on the FV volumes of any geometry (the mish weights are the sub-cell volumes; the
# ground outflow is Σ_c A_c Fsed[1, c])
function wts_budget_recorder(model, patch)
    hx = fvm_weights(model, patch)
    kDim = model.grid_params.kDim
    res = (b = Ref(0.0), e = Ref(0.0))
    rec = function (t, shared, fp)
        g = fp.work.grid
        dm = 0.0; out = 0.0; eout = 0.0; scale = 0.0
        for m in 1:fp.nmom
            Scythe._fvw_is_mass(fp.names[m]) || continue
            dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
            scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
            if fp.ecol[m] > 0
                e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                out += model.ts * sum(Scythe._wt_colw(g, c) * fp.work.Fsed[m][1, c] for c in 1:g.ncol)
                eout += model.ts * sum(Scythe._wt_colw(g, c) * e[1, c] * fp.work.Fsed[m][1, c] for c in 1:g.ncol)
            end
        end
        dm += fp.floor_mass_step
        res.b[] = max(res.b[], abs(dm + out) / scale)
        dE = sum(hx .* view(fp.sh.out, :, 1))
        gross = sum(hx .* abs.(view(fp.sh.out, :, 1)))
        gross > 0 && (res.e[] = max(res.e[], abs(dE + eout) / gross))
    end
    return rec, res
end

# the geometry keywords of the fixtures
const WTS_GEOMS = (("x-z", (;)), ("axisymmetric", (; axisym = true)), ("RRR", (; rrr = true)))
const WTS_RRR_OK = hasmethod(Springsteel.tileTransform!,
    Tuple{SharedArray{Float64}, Scythe.RRR_Grid, Array{Float64}, Array{Float64}})

# the largest step outflow Courant number of a default run: the scale against which the auto
# tests force their target
function wts_courant(tmp, tag; kw...)
    seedkw = (; (k => v for (k, v) in pairs(kw) if k in (:axisym, :rrr, :rlr))...)
    model, patch, pts, col = fvm_model(tmp, tag; mode = :dg_condensate, kw...)
    raw = fvm_seed!(patch, pts, model, col; seedkw...)
    _, fp, _ = fvm_run(model, patch, 1, 10; raw = raw)
    return fp.courant_max
end

@testset "water transport sub-cycling (options[:wt_substeps])" begin
    tmp = mktempdir()
    sub(m; kw...) = Dict{Symbol,Any}(:wt_substeps => m, kw...)

    @testset "readers, registry, defaults and refusals" begin
        @test Scythe.KNOWN_OPTION_KEYS[:wt_substeps][1] === Union{Int,Symbol}
        @test Scythe.OWNED_OPTION_KEYS[:wt_substeps] == "numerics.wt_substeps"
        @test Scythe.OWNED_OPTION_KEYS[:wt_substeps_max] == "numerics.wt_substeps_max"
        @test Scythe.OWNED_OPTION_KEYS[:wt_substeps_courant] == "numerics.wt_substeps_courant"
        @test Scythe.wt_substeps(Dict{Symbol,Any}()) == 1
        @test Scythe.wt_substeps(sub(1)) == 1
        @test Scythe.wt_substeps(sub(2)) == 2
        @test Scythe.wt_substeps(sub(4.0)) == 4            # a TOML/ENV float that is an integer
        @test Scythe.wt_substeps(sub(:auto)) === :auto
        @test Scythe.wt_substeps(sub("auto")) === :auto
        @test_throws Exception Scythe.wt_substeps(sub(0))
        @test_throws Exception Scythe.wt_substeps(sub(-1))
        @test_throws Exception Scythe.wt_substeps(sub(1.5))
        @test_throws Exception Scythe.wt_substeps(sub(:fast))
        @test Scythe.wt_substeps_max(Dict{Symbol,Any}()) == 8
        @test Scythe.wt_substeps_courant(Dict{Symbol,Any}()) == 0.4
        @test_throws Exception Scythe.wt_substeps_max(Dict{Symbol,Any}(:wt_substeps_max => 0))
        @test_throws Exception Scythe.wt_substeps_courant(Dict{Symbol,Any}(:wt_substeps_courant => 0.6))
        @test_throws Exception Scythe.wt_substeps_courant(Dict{Symbol,Any}(:wt_substeps_courant => 0.0))
    end

    @testset "config: [numerics] keys; default auto; 1 writes no option" begin
        cf(xs...) = load_config(WTS_OWB; set = ["output.dir=$(joinpath(tmp, "cfg"))", xs...])
        # the filter-defaults flip: the config default is "auto", always written to the
        # canonical text (an omitted 1 would read back as auto) and to the options
        cdef = cf()
        @test cdef.numerics.wt_substeps === :auto
        @test occursin("wt_substeps = \"auto\"", Scythe.canonical_toml(cdef))
        @test build_model(cdef).options[:wt_substeps] === :auto
        # 1 (the behaviour before the flip): no option key; the tuning keys only away from
        # their defaults
        c0 = cf("numerics.wt_substeps=1")
        t0 = Scythe.canonical_toml(c0)
        @test occursin("wt_substeps = 1", t0) && !occursin("wt_substeps_max", t0) &&
              !occursin("wt_substeps_courant", t0)
        m0 = build_model(c0)
        @test !any(k -> haskey(m0.options, k), (:wt_substeps, :wt_substeps_max, :wt_substeps_courant))
        p0 = joinpath(tmp, "c0.toml"); write_config(c0, p0)
        @test load_config(p0).numerics.wt_substeps == 1
        ca = cf("numerics.wt_substeps=auto", "numerics.wt_substeps_max=12", "numerics.wt_substeps_courant=0.3")
        @test ca.numerics.wt_substeps === :auto
        ma = build_model(ca)
        @test ma.options[:wt_substeps] === :auto && ma.options[:wt_substeps_max] == 12 &&
              ma.options[:wt_substeps_courant] == 0.3
        p = joinpath(tmp, "ca.toml"); write_config(ca, p)
        @test load_config(p) == ca
        @test build_model(cf("numerics.wt_substeps=3")).options[:wt_substeps] == 3
        for bad in ("numerics.wt_substeps=0", "numerics.wt_substeps=fast",
                    "numerics.wt_substeps_max=0", "numerics.wt_substeps_courant=0.6")
            @test_throws Exception build_model(cf(bad))
        end
        @test_throws Exception cf("extra.options.wt_substeps=2")       # the typed key owns it
    end

    @testset "m = 1 and auto below the target are bitwise the default (warm and ice, :dg_condensate)" begin
        for ice in (false, true)
            ts = ice ? 0.25 : 0.5
            m1, p1, pts1, c1 = fvm_model(tmp, "d$(ice)"; mode = :dg_condensate, ice, ts)
            r1 = fvm_seed!(p1, pts1, m1, c1)
            o1, f1, _ = fvm_run(m1, p1, 1, 10; raw = r1)
            for (tag, ex) in (("one", sub(1)), ("auto", sub(:auto)))
                m2, p2, pts2, c2 = fvm_model(tmp, "e$(ice)$(tag)"; mode = :dg_condensate, ice, ts, extra = ex)
                r2 = fvm_seed!(p2, pts2, m2, c2)
                o2, f2, _ = fvm_run(m2, p2, 1, 10; raw = r2)
                @test o1.physical == o2.physical
                @test f1.sh.state == f2.sh.state && f1.sfc_mass == f2.sfc_mass &&
                      f1.courant_max == f2.courant_max && f1.sh.out == f2.sh.out
                tag == "auto" && @test f2.nsub_peak == 1 && f1.courant_max <= 0.4
                tag == "one" && @test isempty(f2.sub_acc)
            end
        end
    end

    @testset "$(gname): constant mixing ratio stays constant at m = 2 and under auto (no physics)" for (gname, gkw) in WTS_GEOMS
        (haskey(gkw, :rrr) && !WTS_RRR_OK) && continue
        q0 = 1.0e-3
        cmax = wts_courant(tmp, "q0c$(gname)"; condensation = false, precipitation = false, gkw...)
        for (tag, ex) in (("m2", sub(2)), ("auto", sub(:auto; wt_substeps_courant = cmax / 2.5, wt_substeps_max = 16)))
            model, patch, pts, col = fvm_model(tmp, "q0s$(gname)$(tag)"; condensation = false,
                                               precipitation = false, mode = :dg_condensate, extra = ex, gkw...)
            raw = fvm_seed!(patch, pts, model, col; qconst = q0, gkw...)
            V = model.grid_params.vars
            kDim = model.grid_params.kDim
            hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
            mt0 = createModelTile(patch, patch, model, hrm)
            rdbar = collect(view(Scythe.ref_rho_d(mt0.ref_state), :, 1))
            rc_i = Scythe.mc_slot(V, "rho_c")
            for g in 1:size(raw, 1)
                raw[g, rc_i, 1] = q0 * rdbar[mod1(g, kDim)]
            end
            dpre = Ref(0.0)
            rec = function (t, shared, fp)
                rc = reshape(view(fp.sh.state, :, 1), kDim, :)
                dpre[] = max(dpre[], maximum(abs.(rc ./ (q0 .* fp.rhod_prev) .- 1)))
            end
            out, fp, _ = fvm_run(model, patch, 1, 30; record = rec, raw = raw)
            @printf("  %s %s, q = const over 30 steps: vs the pre-refit rho_d %.2e; max m %d; sub-step Courant %.4f\n",
                    gname, tag, dpre[], fp.nsub_peak, fp.courant_max)
            @test dpre[] < 1e-10
            @test fp.nsub_peak >= 2
        end
    end

    @testset "$(gname): positivity, exact condensate budget and energy ledger at m = 2 and under auto" for (gname, gkw) in WTS_GEOMS
        (haskey(gkw, :rrr) && !WTS_RRR_OK) && continue
        seedkw = haskey(gkw, :axisym) ? (; gkw..., xr = 2000.0) : gkw
        res = Dict{String,Any}()
        cmax = wts_courant(tmp, "bc$(gname)"; gkw...)
        tgt = cmax / 2.5
        for (tag, ex) in (("m1", sub(1)), ("m2", sub(2)),
                          ("auto", sub(:auto; wt_substeps_courant = tgt, wt_substeps_max = 16)))
            model, patch, pts, col = fvm_model(tmp, "b$(gname)$(tag)"; mode = :dg_condensate, extra = ex, gkw...)
            raw = fvm_seed!(patch, pts, model, col; seedkw...)
            rec, r = wts_budget_recorder(model, patch)
            out, fp, _ = fvm_run(model, patch, 1, 24; raw = raw, record = rec)
            @printf("  %s %s: per-step condensate budget %.1e; energy ledger %.1e; max m %d; Courant %.4f; surface water %.6e\n",
                    gname, tag, r.b[], r.e[], fp.nsub_peak, fp.courant_max, fp.sfc_mass)
            @test fp.trans_new_neg == 0 && r.b[] < 1e-12 && r.e[] < 1e-12
            res[tag] = (state = copy(fp.sh.state), c = fp.courant_max, sfc = fp.sfc_mass, peak = fp.nsub_peak,
                        line = Scythe.fvw_census_line(fp))
        end
        # the sub-step's Courant number is reported: half the step's at m = 2 (to the drift of
        # the flow), at or below the target under auto, which took m > 1
        @test 0.4 * res["m1"].c < res["m2"].c < 0.6 * res["m1"].c
        @test res["auto"].c <= tgt * (1 + 1e-12) && res["auto"].peak >= 3
        # different integrations (not no-ops), nearby ones
        @test res["m1"].state != res["m2"].state && res["m1"].state != res["auto"].state
        @test abs(res["m2"].sfc - res["m1"].sfc) < 0.05 * abs(res["m1"].sfc)
        @test abs(res["auto"].sfc - res["m1"].sfc) < 0.05 * abs(res["m1"].sfc)
        # the census reports the sub-steps (and says nothing of them at m = 1)
        @test !occursin("sub-steps", res["m1"].line)
        @test occursin("transport sub-steps 2, max m this run 2", res["m2"].line)
        @test occursin("transport sub-steps auto", res["auto"].line) &&
              occursin("max m this run $(res["auto"].peak)", res["auto"].line)
    end

    @testset "ice, :dg_condensate, auto (x-z): budgets close, every moment non-negative" begin
        cmax = wts_courant(tmp, "icec"; ice = true, ts = 0.25)
        model, patch, pts, col = fvm_model(tmp, "iceauto"; mode = :dg_condensate, ice = true, ts = 0.25,
                                           extra = sub(:auto; wt_substeps_courant = cmax / 2.5, wt_substeps_max = 16))
        raw = fvm_seed!(patch, pts, model, col)
        rec, r = wts_budget_recorder(model, patch)
        out, fp, _ = fvm_run(model, patch, 1, 16; raw = raw, record = rec)
        @printf("  ice auto: budget %.1e, energy %.1e, max m %d\n", r.b[], r.e[], fp.nsub_peak)
        @test fp.trans_new_neg == 0 && r.b[] < 1e-12 && r.e[] < 1e-12 && fp.nsub_peak >= 2
    end

    @testset "m = 2, all water on :dg (ice): the total closes against the surface flux" begin
        model, patch, pts, col = fvm_model(tmp, "wtots"; mode = :dg, ice = true, ts = 0.25, extra = sub(2))
        raw = fvm_seed!(patch, pts, model, col)
        w = fvm_weights(model, patch)
        Wprev = Ref(NaN); worst = Ref(0.0)
        rec = function (t, shared, fp)
            Wt = fvm_total_water(fp, w)
            g = fp.work.grid
            o = sum(model.ts * sum(g.ax.h .* fp.work.Fsed[m][1, :]) for m in fvm_mass_moments(fp))
            isnan(Wprev[]) || (worst[] = max(worst[], abs(Wt - Wprev[] + o) / Wt))
            Wprev[] = Wt
        end
        out, fp, mts = fvm_run(model, patch, 1, 20; raw = raw, record = rec)
        @printf("  m = 2 :dg ice: worst per-step total-water residual %.1e (relative)\n", worst[])
        @test worst[] < 1e-13 && abs(fp.water - fp.water0 + fp.sfc_mass) / fp.water0 < 1e-12
        @test fp.trans_new_neg == 0
    end

    @testset "auto: above the cap the run stops, naming the Courant number, m and the sub-cell" begin
        cmax = wts_courant(tmp, "capc")
        model, patch, pts, col = fvm_model(tmp, "cap"; mode = :dg_condensate,
                                           extra = sub(:auto; wt_substeps_courant = cmax / 10, wt_substeps_max = 2))
        raw = fvm_seed!(patch, pts, model, col)
        err = try
            fvm_run(model, patch, 1, 10; raw = raw); nothing
        catch e
            e
        end
        @test err !== nothing
        msg = sprint(showerror, err)
        @test occursin("outflow Courant number", msg) && occursin("wt_substeps_max = 2", msg) &&
              occursin("needs m = ", msg) && occursin("sub-cell k = ", msg)
    end

    @testset "auto on the RLR cylinder: above the cap the run stops with the same Courant error" begin
        # the ring grid's own `_fvw_courant_argmax` locates the sub-cell (no MethodError)
        cmax = wts_courant(tmp, "capcr"; rlr = true)
        model, patch, pts, col = fvm_model(tmp, "capr"; mode = :dg_condensate, rlr = true,
                                           extra = sub(:auto; wt_substeps_courant = cmax / 10, wt_substeps_max = 2))
        raw = fvm_seed!(patch, pts, model, col; rlr = true)
        err = try
            fvm_run(model, patch, 1, 10; raw = raw); nothing
        catch e
            e
        end
        @test err !== nothing
        msg = sprint(showerror, err)
        @test !(err isa MethodError)
        @test occursin("outflow Courant number", msg) && occursin("wt_substeps_max = 2", msg) &&
              occursin("needs m = ", msg) && occursin("sub-cell k = ", msg)
    end

    @testset "tiled == untiled, and the thread split is bitwise the serial step (m = 2 and auto)" begin
        cmax = wts_courant(tmp, "tc")
        cice = wts_courant(tmp, "tci"; ice = true, ts = 0.25)
        for (tag, ex, exi) in (("m2", sub(2), sub(2)),
                               ("auto", sub(:auto; wt_substeps_courant = cmax / 2.5, wt_substeps_max = 16),
                                        sub(:auto; wt_substeps_courant = cice / 2.5, wt_substeps_max = 16)))
            model, patch, pts, col = fvm_model(tmp, "t1$(tag)"; extra = ex)
            raw = fvm_seed!(patch, pts, model, col)
            p2 = deepcopy(patch)
            o1, f1, _ = fvm_run(model, patch, 1, 10; raw = raw)
            o2, f2, _ = fvm_run(model, p2, 2, 10; raw = raw)
            d = maximum(abs.(f1.sh.state .- f2.sh.state)) / maximum(abs.(f1.sh.state))
            @printf("  %s, tiled vs untiled after 10 steps: FV state rel %.1e (max m %d / %d)\n",
                    tag, d, f1.nsub_peak, f2.nsub_peak)
            @test d < 1e-10
            @test f1.nsub_peak >= 2
            # one patch, one m: the tiles publish into the one patch problem, which chooses it
            @test f1.nsub_peak == f2.nsub_peak
            # `nchunk` splits the one-thread suite process into column ranges with the threaded
            # run's partition logic (test_water_transport_model.jl)
            res = Dict{Int,Any}()
            for nch in (0, 3)
                m3, p3, pts3, c3 = fvm_model(tmp, "t3$(nch)$(tag)"; mode = :fv_condensate, ice = true, ts = 0.25, extra = exi)
                raw3 = fvm_seed!(p3, pts3, m3, c3)
                setup = fp -> (fp.threaded = nch > 0; fp.work.nchunk[] = nch)
                o3, f3, _ = fvm_run(m3, p3, 1, 6; raw = raw3, setup = setup)
                res[nch] = (copy(f3.sh.state), copy(f3.sh.out), f3.sfc_mass, f3.nsub_peak)
            end
            @test all(res[3][j] == res[0][j] for j in 1:4)
            @test res[0][4] >= 2
        end
    end

    @testset "the sub-stepped step allocates nothing (m = 2 and auto)" begin
        meas(fp, ts) = @allocations Scythe.fvw_transport!(fp, ts)
        cmax = wts_courant(tmp, "ac"; ice = true, ts = 0.25)
        for (tag, ex) in (("m2", sub(2)), ("auto", sub(:auto; wt_substeps_courant = cmax / 2.5, wt_substeps_max = 16)))
            model, patch, pts, col = fvm_model(tmp, "alloc$(tag)"; ice = true, ts = 0.25, extra = ex)
            raw = fvm_seed!(patch, pts, model, col)
            out, fp, mts = fvm_run(model, patch, 1, 3; raw = raw)
            @test length(fp.sub_acc) == fp.nmom
            # THE SERIAL PATCH STEP is what is measured: with more than one thread `fvw_patch` sets
            # `fp.threaded`, and every `Threads.@threads` region allocates its task objects (a
            # fixed count per phase, independent of the grid). The gate protects the kernels and
            # the per-step arrays, which are the same code on both paths; the threaded split is
            # held to the serial result bitwise by "the patch step split over threads".
            fp.threaded = false
            meas(fp, model.ts)              # (a change of m from the last step prints once)
            a = meas(fp, model.ts)
            @printf("  %s: transport allocations %d (m this step %d)\n", tag, a, fp.nsub_last)
            @test a == 0 && fp.nsub_last >= 2
        end
    end

    @testset "spline water: the option is inert and says so once" begin
        root = joinpath(tmp, "spl")
        cfg = load_config(WTS_OWB; set = ["output.dir=$root", "grid.boundaries=[0.0,48000.0]",
            "grid.num_cells=[6]", "grid.z_top=25000.0", "grid.num_cells_k=50", "timestep.ts=0.5",
            "run.integration_time=1.0", "output.interval=1.0", "output.restart_interval=1.0",
            "physics.microphysics.ice=none", "physics.radiation.scheme=none",
            "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
            "numerics.water_transport=spline", "numerics.wt_substeps=auto"])
        plan = Scythe.segment_plan(cfg)
        mkpath(root)
        seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 1),))
        model = build_model(cfg; segment = seg1)
        initialize_case!(cfg, model)
        logf = joinpath(tmp, "spl.log")
        open(logf, "w") do io
            redirect_stdout(io) do
                w = [myid()]
                patch = initialize_model(model, w)
                wait(Scythe.save_at(w[1], :patch, patch))
                run_model(patch, model, w)
            end
        end
        txt = read(logf, String)
        @test count("numerics.wt_substeps = auto (options[:wt_substeps]) is INERT", txt) == 1
    end
end
