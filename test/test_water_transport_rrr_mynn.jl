# test_water_transport_rrr_mynn.jl -- the DG (and FV) condensate on the 3-D box with the MYNN
# boundary layer AND the surface fluxes: the intended 3-D bubble configuration. The MYNN eddy
# diffusivity mixes the condensate by the implicit vertical diffusion inside the patch
# transport step; the condensate's MYNN spline legs are off. Fixture of
# test_water_transport_rrr_model.jl (an 8 x 3 x 20-cell box), stepped in one process.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

const W3Y_RRR_OK = hasmethod(Springsteel.tileTransform!,
    Tuple{SharedArray{Float64}, Scythe.RRR_Grid, Array{Float64}, Array{Float64}})

W3Y_RRR_OK && @testset "MYNN + surface fluxes + DG/FV condensate on the 3-D box (RRR)" begin
    tmp = mktempdir()

    @testset "$(mode) $(ice ? "ice" : "warm"): condensate budget, energy ledger, diffusion active" for (mode, ice) in
            ((:dg_condensate, false), (:dg_condensate, true), (:fv_condensate, true))
        model, patch, pts, col = fvm_model(tmp, "my$(mode)$(ice)"; rrr = true, mode, ice,
                                           mynn = true, sfc = true, ts = ice ? 0.25 : 0.5)
        @test isempty(Scythe.fvw_option_refusals(model.equation_set, model.options, model.physical_params))
        raw = fvm_seed!(patch, pts, model, col; rrr = true)
        hx = fvm_weights(model, patch)
        kDim = model.grid_params.kDim
        bres = Ref(0.0); eres = Ref(0.0); kmax = Ref(0.0); dmax = Ref(0.0)
        rec = function (t, shared, fp)
            g = fp.work.grid
            dm = 0.0; out = 0.0; eout = 0.0; scale = 0.0
            for m in 1:fp.nmom
                Scythe._fvw_is_mass(fp.names[m]) || continue
                dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                if fp.ecol[m] > 0
                    e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                    for c in 1:g.ncol
                        a = Scythe._wt_colw(g, c)
                        out += model.ts * a * fp.work.Fsed[m][1, c]
                        eout += model.ts * a * e[1, c] * fp.work.Fsed[m][1, c]
                    end
                end
            end
            dm += fp.floor_mass_step
            bres[] = max(bres[], abs(dm + out) / scale)
            dE = sum(hx .* view(fp.sh.out, :, 1))
            gross = sum(hx .* abs.(view(fp.sh.out, :, 1)))
            gross > 0 && (eres[] = max(eres[], abs(dE + eout) / gross))
            kmax[] = max(kmax[], maximum(fp.K))
            dmax[] = max(dmax[], maximum(abs, fp.work.Fdif[1]))
        end
        out, fp, mts = fvm_run(model, patch, 1, ice ? 16 : 24; raw = raw, record = rec)
        println("  ", Scythe.fvw_census_line(fp))
        sd = mts[1].surface
        @printf("  RRR MYNN+sfc %s %s: condensate budget %.1e, energy ledger %.1e, max K_h %.2f m2/s, max diffusive cloud flux %.2e, surface F_q max %.2e\n",
                mode, ice ? "ice" : "warm", bres[], eres[], kmax[], dmax[], maximum(sd.F_q))
        @test fp.diffuse && kmax[] > 0.0 && dmax[] > 0.0      # the condensate IS mixed
        @test sd.active && maximum(abs, sd.F_q) > 0.0          # the surface layer runs
        @test fp.trans_new_neg == 0 && sum(fp.carried_neg_pts) == 0
        @test bres[] < 1e-12 && eres[] < 1e-12
    end

    @testset "a y-uniform box reproduces the x-z slice ($(mode))" for mode in (:fv_condensate, :dg_condensate)
        mx, px, ptx, cx = fvm_model(tmp, "myxz$(mode)"; mode, mynn = true, sfc = true)
        rx = fvm_seed!(px, ptx, mx, cx)
        ox, fx, _ = fvm_run(mx, px, 1, 16; raw = rx)
        m3, p3, pt3, c3 = fvm_model(tmp, "my3d$(mode)"; mode, mynn = true, sfc = true, rrr = true)
        r3 = fvm_seed!(p3, pt3, m3, c3; rrr = true, ymod = y -> 1.0, vamp = 0.0)
        o3, f3, _ = fvm_run(m3, p3, 1, 16; raw = r3)
        kD = mx.grid_params.kDim; ny = f3.work.grid.ny
        S2 = reshape(fx.sh.state, kD, :, fx.nmom); S3 = reshape(f3.sh.state, kD, ny, :, f3.nmom)
        d = 0.0
        for m in 1:fx.nmom, j in 1:ny
            d = max(d, maximum(abs.(S3[:, j, :, m] .- S2[:, :, m])) / max(maximum(abs, S2[:, :, m]), 1e-300))
        end
        # the whole state too (the MYNN and surface-layer columns are the slice's)
        V = mx.grid_params.vars; V3 = m3.grid_params.vars
        dd = 0.0
        P2 = reshape(ox.physical[:, :, 1], kD, :, size(ox.physical, 2))
        P3 = reshape(o3.physical[:, :, 1], kD, ny, :, size(o3.physical, 2))
        for (nm, v) in V, j in 1:ny
            sc = max(maximum(abs, P2[:, :, v]), 1e-300)
            dd = max(dd, maximum(abs.(P3[:, j, :, V3[nm]] .- P2[:, :, v])) / sc)
        end
        @printf("  RRR MYNN+sfc y-uniform box vs XZ (%s), 16 steps: FV state %.1e, whole state %.1e\n", mode, d, dd)
        @test d < (mode === :dg_condensate ? 1e-6 : 1e-12)
        @test dd < (mode === :dg_condensate ? 1e-4 : 1e-10)
    end
end
