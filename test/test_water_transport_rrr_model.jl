# test_water_transport_rrr_model.jl -- the FV/DG condensate transport coupled to the 3-D
# Cartesian box (moist_compressible_RRR, the RRR grid): the sibling of
# test_water_transport_model.jl. Stepped in one process with the phase sequence of
# `model_loop` (tiles, the shared spectral B-sum, phase A / patch transport / phase B).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

# the step's ground outflow of moment m and its energy, Σ_c A_c Fsed[1, c] (and × e)
w3m_out(fp, m) = sum(Scythe._wt_colw(fp.work.grid, c) * fp.work.Fsed[m][1, c] for c in 1:fp.work.grid.ncol)

const W3M_RRR_OK = hasmethod(Springsteel.tileTransform!,
    Tuple{SharedArray{Float64}, Scythe.RRR_Grid, Array{Float64}, Array{Float64}})

W3M_RRR_OK && @testset "water transport coupled to the 3-D box (RRR)" begin
    tmp = mktempdir()

    @testset "refusals: RRR is admitted at the tile (RLR too since its ring transport, opt-in)" begin
        o = Dict{Symbol,Any}(:water_transport => :fv_condensate, :condensate_transform => :none,
                             :rain_transform => :none)
        @test isempty(Scythe.fvw_option_refusals("moist_compressible_RRR", o, Dict{Symbol,Float64}()))
        # RLR: the explicit condensate modes are admitted (test_water_transport_rlr_model.jl);
        # the default there stays the spline water
        @test isempty(Scythe.fvw_option_refusals("moist_compressible_RLR", o, Dict{Symbol,Float64}()))
        @test Scythe.water_transport_default("moist_compressible_RLR", "RLR", 1).mode === :spline
    end

    @testset "constant mixing ratio stays constant (no physics)" begin
        q0 = 1.0e-3
        model, patch, pts, col = fvm_model(tmp, "q0"; rrr = true, condensation = false, precipitation = false)
        raw = fvm_seed!(patch, pts, model, col; qconst = q0, rrr = true)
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
        out, fp, _ = fvm_run(model, patch, 1, 30; record = rec, raw = raw)
        @test fp.work.grid.threeD && fp.work.grid.ny == 3 * FVM_NCELL_J
        @printf("  RRR q = const over 30 steps vs pre-refit rho_d %.2e; max|eps| %.1e /s; Courant %.3f\n",
                dpre, fp.eps_max, fp.courant_max)
        @test dpre < 1e-10
    end

    # per-step condensate budget (mass moments) against the ground ledger, and the energy ledger
    function budget_recorder(model, patch)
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
                    out += model.ts * w3m_out(fp, m)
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

    @testset "$(mode) $(ice ? "ice" : "warm")$(mynn ? " + MYNN" : ""): positivity, exact condensate budget, energy ledger" for (mode, ice, mynn) in
            ((:fv_condensate, false, false), (:dg_condensate, false, false), (:fv_condensate, true, false),
             (:dg_condensate, true, false), (:fv_condensate, false, true))
        model, patch, pts, col = fvm_model(tmp, "b$(mode)$(ice)$(mynn)"; rrr = true, mode, ice, mynn,
                                           ts = ice ? 0.25 : 0.5)
        raw = fvm_seed!(patch, pts, model, col; rrr = true)
        rec, res = budget_recorder(model, patch)
        out, fp, _ = fvm_run(model, patch, 1, ice ? 16 : 24; raw = raw, record = rec)
        println("  ", Scythe.fvw_census_line(fp))
        @printf("  RRR %s %s%s: per-step condensate budget %.1e, energy ledger %.1e\n", mode,
                ice ? "ice" : "warm", mynn ? " + MYNN" : "", res.b[], res.e[])
        @test fp.trans_new_neg == 0
        @test fp.courant_max < 0.5
        @test res.b[] < 1e-12
        @test res.e[] < 1e-12
        @test w3m_out(fp, 2) >= 0.0
        @test sum(fp.carried_neg_pts) == 0
    end

    @testset "two x tiles reproduce one tile ($(mode))" for mode in (:fv_condensate, :dg_condensate)
        model, patch, pts, col = fvm_model(tmp, "tile$(mode)"; rrr = true, mode)
        raw = fvm_seed!(patch, pts, model, col; rrr = true)
        o1, f1, _ = fvm_run(model, patch, 1, 12; raw = raw)
        model2, patch2, pts2, col2 = fvm_model(tmp, "tile2$(mode)"; rrr = true, mode)
        raw2 = fvm_seed!(patch2, pts2, model2, col2; rrr = true)
        o2, f2, mts = fvm_run(model2, patch2, 2, 12; raw = raw2)
        @test length(mts) == 2
        d = maximum(abs.(f1.sh.state .- f2.sh.state)) / maximum(abs, f1.sh.state)
        dd = maximum(abs.(o1.physical .- o2.physical)) / maximum(abs, o1.physical)
        @printf("  RRR %s 2 tiles vs 1: FV state %.1e, whole state %.1e (relative max)\n", mode, d, dd)
        # The dynamics are not bitwise across tilings (the tiles' spectral B-sums add in another
        # order; XZ the same, ~1e-14). FV is continuous in its inputs and keeps that. DG's MOOD
        # fallback is a BINARY per-cell switch, so a rounding-level input difference flips
        # cells near its threshold: measured on the XZ slice too (27 cell-stage flags in 12
        # steps, FV state 2.9e-9, whole state 1.6e-5), a property of the limiter, not of the box.
        @test d < (mode === :dg_condensate ? 1e-6 : 1e-12)
    end

    @testset "a y-uniform box reproduces the x-z slice ($(mode))" for mode in (:fv_condensate, :dg_condensate)
        mx, px, ptx, cx = fvm_model(tmp, "slab_xz$(mode)"; mode)
        rx = fvm_seed!(px, ptx, mx, cx)
        ox, fx, _ = fvm_run(mx, px, 1, 16; raw = rx)
        m3, p3, pt3, c3 = fvm_model(tmp, "slab_3d$(mode)"; mode, rrr = true)
        r3 = fvm_seed!(p3, pt3, m3, c3; rrr = true, ymod = y -> 1.0, vamp = 0.0)
        o3, f3, _ = fvm_run(m3, p3, 1, 16; raw = r3)
        kD = mx.grid_params.kDim; ny = f3.work.grid.ny
        S2 = reshape(fx.sh.state, kD, :, fx.nmom)
        S3 = reshape(f3.sh.state, kD, ny, :, f3.nmom)
        d = 0.0
        for m in 1:fx.nmom, j in 1:ny
            d = max(d, maximum(abs.(S3[:, j, :, m] .- S2[:, :, m])) / max(maximum(abs, S2[:, :, m]), 1e-300))
        end
        @printf("  RRR y-uniform box vs XZ slice (%s), 16 steps: max FV-state difference %.1e (relative per moment)\n", mode, d)
        # FV: rounding; DG: the binary fallback flips on rounding-level input differences (the
        # box's spline dynamics equal the slice's to ~1e-14, not bitwise), as across tilings
        @test d < (mode === :dg_condensate ? 1e-6 : 1e-12)
    end
end
