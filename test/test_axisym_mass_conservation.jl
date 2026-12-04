# test_axisym_mass_conservation.jl -- the per-step spline refit conserves the model's own mass
# functional, on the axisymmetric r-z cylinder as on the Cartesian x-z slice.
#
# THE DEFECT (measured 2026-12, tools/mass_refit_measure.jl). The refit is the regularised
# Galerkin projection of the carried state onto the BC-constrained cubic B-spline space S_Γ;
# its normal equations conserve Σ_g W_g ψ_g f_g for every test function ψ ∈ S_Γ that the
# third-derivative filter annihilates. The Cartesian mass needs ψ = 1, which every scalar BC in
# use admits (R0, R1T1, R1T2, periodic): the x-z refit conserves Σ W ρ_d to 1e-19 of the total.
# The cylindrical mass Σ W r ρ_d needs ψ = r, which the zero-gradient (Neumann/R1T1) axis and
# outer wall remove from S_Γ: the unweighted refit changed Σ W r ρ_d by −3e-9 .. −1.3e-8 of the
# total per step (radial leg only; the vertical leg conserved), and Σ W r E_t likewise. THE FIX:
# the radial fit is the r-weighted Galerkin projection (Springsteel `i_weight = :radial`), whose
# conserved functional with ψ = 1 is Σ W r f; `ModelParameters` installs it for the axisymmetric
# set.
#
# Fixture: test/fvw_model_fixtures.jl, every water slot a spline slot, no phase change, no
# precipitation, the reference-coefficient vertical SI (its slaved fluxes conserve to rounding;
# the state-dependent SI's quadrature defect, ~2e-12/step under cloud, is a separate item).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")

# quadrature weights of the mish (i outer, k inner); `cyl` multiplies by the mish radius
function amc_weights(patch; cyl)
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    wi = [Scythe.WT_GAUSS_W[mod1(i, 3)] * isb.params.DX * (cyl ? isb.mishPoints[i] : 1.0)
          for i in 1:length(isb.mishPoints)]
    wk = [Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX for k in 1:length(ksb.mishPoints)]
    return vec([wk[k] * wi[i] for k in eachindex(wk), i in eachindex(wi)])
end

# One tile, the model loop (tileTransform!, columns, calcTendency, B-sum, splineTransform!),
# recording per step the change of Σ W f' across the dynamics (post-refit n -> var_np1) and
# across the refit (var_np1 -> post-refit n+1), for each slot in `names`.
function amc_run(model, patch, nsteps, names; cyl)
    V = model.grid_params.vars
    W = amc_weights(patch; cyl)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    dyn = Dict(n => zeros(nsteps) for n in names); fit = Dict(n => zeros(nsteps) for n in names)
    m0 = Dict{String,Float64}(); pre = Dict{String,Vector{Float64}}()
    for t in 1:(nsteps + 1)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        for n in names
            post = view(mt.tile.physical, :, V[n], 1)
            t == 1 && (m0[n] = sum(W .* post))
            t > 1 && (fit[n][t-1] = sum(W .* (post .- pre[n])))
        end
        t == nsteps + 1 && break
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        for n in names
            pre[n] = copy(view(mt.var_np1, :, V[n]))
            dyn[n][t] = sum(W .* (pre[n] .- view(mt.tile.physical, :, V[n], 1)))
        end
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    rdbar = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 1))
    kDim = model.grid_params.kDim
    Md = sum(W .* [rdbar[mod1(g, kDim)] for g in eachindex(W)])
    return (; dyn, fit, Md, mt, W)
end

@testset "axisymmetric mass conservation of the refit" begin
    tmp = mktempdir()

    @testset "the axisymmetric set fits radially weighted; x-z is untouched" begin
        m, p, pts, col = fvm_model(tmp, "amc_grid_cyl"; fv = false, axisym = true)
        @test m.grid_params.i_weight === :radial
        @test all(s.params.weight === :radial for s in p.ibasis.data)
        @test all(s.params.weight === :none for s in p.kbasis.data)
        mx, px, _, _ = fvm_model(tmp, "amc_grid_xz"; fv = false)
        @test mx.grid_params.i_weight === :none
        @test all(s.params.weight === :none for s in px.ibasis.data)
        # a model tile refuses a grid whose radial fit is not the one its equation set needs
        hrm = sparse(Int64[], Int64[], Float64[], size(px.spectral, 1), size(px.spectral, 2))
        @test_throws ErrorException createModelTile(px, px, m, hrm)
    end

    # (label, axisym, periodic): the cylinder, the walled slice, the periodic slice
    for (label, axisym, periodic) in (("axisymmetric r-z", true, false),
                                       ("x-z walls", false, false),
                                       ("x-z periodic", false, true))
        @testset "$label: rho_d and E_t conserved per step and over 300 steps" begin
            model, patch, pts, col = fvm_model(tmp, "amc_$(axisym)_$(periodic)"; fv = false,
                                               condensation = false, precipitation = false,
                                               axisym, periodic)
            fvm_seed!(patch, pts, model, col; axisym, periodic)
            names = ["rho_d", "E_t", "rho_v"]
            r = amc_run(model, patch, 300, names; cyl = axisym)
            # ρ_d: relative to the total dry mass; the refit and the whole step
            fit_d = maximum(abs, r.fit["rho_d"]) / r.Md
            step_d = maximum(abs, r.fit["rho_d"] .+ r.dyn["rho_d"]) / r.Md
            drift_d = abs(sum(r.fit["rho_d"]) + sum(r.dyn["rho_d"])) / r.Md
            # E_t and the vapor: the refit, relative to the integral of the perturbation's size
            Wabs(n) = sum(r.W .* abs.(view(r.mt.tile.physical, :, model.grid_params.vars[n], 1)))
            fit_e = maximum(abs, r.fit["E_t"]) / Wabs("E_t")
            fit_v = maximum(abs, r.fit["rho_v"]) / Wabs("rho_v")
            @printf("  %s: refit rho_d %.1e, step rho_d %.1e, 300-step rho_d drift %.1e (of the total); refit E_t %.1e, rho_v %.1e (of sum W|f'|)\n",
                    label, fit_d, step_d, drift_d, fit_e, fit_v)
            @test fit_d < 1e-17
            # The whole step: the x-z dynamics conserve Σ W ρ_d to rounding (the advective
            # continuity's quadrature Σ W (ρ u)_x is exact: (ρu)_x is a degree-5 polynomial per
            # cell and Gauss-3 is exact to degree 5). The cylinder's Σ W r ρ_d is not: it is
            # Σ W (r ρ' u)_r, degree 6 per cell, so the DYNAMICS carry an O(Δr⁶) quadrature defect
            # (measured 2.8e-14 of the total per step here, correlation 0.996 with
            # −Δt Σ W (r ρ' u)_r; tools/mass_refit_measure.jl `cyl`), five orders below the refit
            # defect this file is about. Bounded, not claimed to rounding.
            @test step_d < (axisym ? 1e-13 : 1e-14)
            @test drift_d < (axisym ? 3e-12 : 1e-13)
            @test fit_e < 1e-14
            @test fit_v < 1e-11
        end
    end
end
