# test/test_wt_substeps.jl -- EXPERIMENTAL sub-cycling of the FV/DG condensate transport
# (`options[:wt_substeps]`, default 1 = one SSP-RK3 step per model step, the code without it).
#
# With `wt_substeps = m > 1` the patch transport step takes m SSP-RK3 steps of Δt/m inside one
# model step: the dry-air mass flux of the closure is held over the whole step (it is the step
# mean), the dry density runs linearly through the sub-steps, the fall speeds and the carried
# specific energies stay the ones captured at state n, and the surface/energy ledger uses the
# mean of the sub-steps' sedimentation fluxes. This is the transport half of a split time step
# (dynamics long, physics + transport short); the microphysics is NOT sub-stepped by it.
#
# What is tested: the registry; m = 1 is bitwise the default; at m = 2 a constant mixing ratio
# stays constant to rounding (tracer/dry-mass consistency), the per-step condensate budget and
# the sedimentation energy ledger close to rounding, the all-water (:dg) total closes against
# the surface flux, nothing is made negative, and the sub-step Courant number is the halved one.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

@testset "water transport sub-cycling (options[:wt_substeps], experimental)" begin
    tmp = mktempdir()
    sub(m) = Dict{Symbol,Any}(:wt_substeps => m)

    @testset "registry, default and refusals" begin
        @test haskey(Scythe.KNOWN_OPTION_KEYS, :wt_substeps)
        @test Scythe.wt_substeps(Dict{Symbol,Any}()) == 1
        @test Scythe.wt_substeps(sub(1)) == 1
        @test Scythe.wt_substeps(sub(2)) == 2
        @test Scythe.wt_substeps(sub(4.0)) == 4            # a TOML/ENV float that is an integer
        @test_throws Exception Scythe.wt_substeps(sub(0))
        @test_throws Exception Scythe.wt_substeps(sub(-1))
        @test_throws Exception Scythe.wt_substeps(sub(1.5))
    end

    @testset "m = 1 is bitwise the default (warm and ice, :dg_condensate)" begin
        for ice in (false, true)
            ts = ice ? 0.25 : 0.5
            m1, p1, pts1, c1 = fvm_model(tmp, "d$(ice)"; mode = :dg_condensate, ice, ts)
            m2, p2, pts2, c2 = fvm_model(tmp, "e$(ice)"; mode = :dg_condensate, ice, ts, extra = sub(1))
            r1 = fvm_seed!(p1, pts1, m1, c1)
            r2 = fvm_seed!(p2, pts2, m2, c2)
            o1, f1, _ = fvm_run(m1, p1, 1, 10; raw = r1)
            o2, f2, _ = fvm_run(m2, p2, 1, 10; raw = r2)
            @test o1.physical == o2.physical
            @test f1.sh.state == f2.sh.state && f1.sfc_mass == f2.sfc_mass &&
                  f1.courant_max == f2.courant_max
        end
    end

    @testset "m = 2: constant mixing ratio stays constant (no physics)" begin
        q0 = 1.0e-3
        model, patch, pts, col = fvm_model(tmp, "q0s"; condensation = false, precipitation = false,
                                           mode = :dg_condensate, extra = sub(2))
        raw = fvm_seed!(patch, pts, model, col; qconst = q0)
        V = model.grid_params.vars
        kDim = model.grid_params.kDim
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        mt0 = createModelTile(patch, patch, model, hrm)
        rdbar = collect(view(Scythe.ref_rho_d(mt0.ref_state), :, 1))
        rc_i = Scythe.mc_slot(V, "rho_c")
        for g in 1:size(raw, 1)
            raw[g, rc_i, 1] = q0 * rdbar[mod1(g, kDim)]
        end
        dpre = 0.0
        rec = function (t, shared, fp)
            rc = reshape(view(fp.sh.state, :, 1), kDim, :)
            dpre = max(dpre, maximum(abs.(rc ./ (q0 .* fp.rhod_prev) .- 1)))
        end
        out, fp, _ = fvm_run(model, patch, 1, 40; record = rec, raw = raw)
        @printf("  m = 2, q = const over 40 steps: vs the pre-refit rho_d the closure tracked %.2e; max|eps| %.1e /s\n",
                dpre, fp.eps_max)
        @test dpre < 1e-10
    end

    @testset "m = 2: positivity, exact condensate budget, energy ledger; the halved Courant number" begin
        res = Dict{Int,Any}()
        for m in (1, 2)
            model, patch, pts, col = fvm_model(tmp, "warm$(m)"; extra = sub(m))
            raw = fvm_seed!(patch, pts, model, col)
            hx = fvm_weights(model, patch)
            kDim = model.grid_params.kDim
            bres = 0.0; eres = 0.0
            rec = function (t, shared, fp)
                g = fp.work.grid
                dm = 0.0; out = 0.0; eout = 0.0; scale = 0.0
                for mm in 1:fp.nmom
                    fp.ecol[mm] == 0 && mm != 1 && continue          # mass moments: cloud + rain
                    dm += sum(hx .* (view(fp.sh.state, :, mm) .- view(fp.sh.post, :, mm)))
                    scale += sum(hx .* abs.(view(fp.sh.state, :, mm)))
                    if fp.ecol[mm] > 0
                        e = reshape(view(fp.sh.cap, :, fp.ecol[mm]), kDim, :)
                        out += model.ts * sum(g.ax.h .* fp.work.Fsed[mm][1, :])
                        eout += model.ts * sum(g.ax.h .* e[1, :] .* fp.work.Fsed[mm][1, :])
                    end
                end
                bres = max(bres, abs(dm + out) / scale)
                dE = sum(hx .* view(fp.sh.out, :, 1))
                eres = max(eres, abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
            end
            out, fp, _ = fvm_run(model, patch, 1, 40; raw = raw, record = rec)
            @printf("  m = %d: per-step condensate budget residual %.1e; energy ledger closure %.1e; Courant %.4f; surface water %.6e\n",
                    m, bres, eres, fp.courant_max, fp.sfc_mass)
            @test fp.trans_new_neg == 0 && bres < 1e-12 && eres < 1e-12
            res[m] = (state = copy(fp.sh.state), c = fp.courant_max, sfc = fp.sfc_mass)
        end
        # the sub-step's Courant number is reported (half the step's, to the drift of the flow)
        @test 0.4 * res[1].c < res[2].c < 0.6 * res[1].c
        # it is a different integration (not a no-op), and a nearby one
        @test res[1].state != res[2].state
        @test abs(res[2].sfc - res[1].sfc) < 0.05 * abs(res[1].sfc)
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

    @testset "m = 2: tiled == untiled, and the thread split is bitwise the serial step" begin
        model, patch, pts, col = fvm_model(tmp, "t1"; extra = sub(2))
        raw = fvm_seed!(patch, pts, model, col)
        p2 = deepcopy(patch)
        o1, f1, _ = fvm_run(model, patch, 1, 10; raw = raw)
        o2, f2, _ = fvm_run(model, p2, 2, 10; raw = raw)
        d = maximum(abs.(f1.sh.state .- f2.sh.state)) / maximum(abs.(f1.sh.state))
        @printf("  m = 2, tiled vs untiled after 10 steps: FV state rel %.1e\n", d)
        @test d < 1e-10
        # `nchunk` splits the one-thread suite process into column ranges with the threaded
        # run's partition logic (test_water_transport_model.jl)
        res = Dict{Int,Any}()
        for nch in (0, 3)
            m3, p3, pts3, c3 = fvm_model(tmp, "t3$(nch)"; mode = :fv_condensate, ice = true, ts = 0.25, extra = sub(2))
            raw3 = fvm_seed!(p3, pts3, m3, c3)
            setup = fp -> (fp.threaded = nch > 0; fp.work.nchunk[] = nch)
            o3, f3, _ = fvm_run(m3, p3, 1, 6; raw = raw3, setup = setup)
            res[nch] = (copy(f3.sh.state), copy(f3.sh.out), f3.sfc_mass)
        end
        @test all(res[3][j] == res[0][j] for j in 1:3)
    end
end
