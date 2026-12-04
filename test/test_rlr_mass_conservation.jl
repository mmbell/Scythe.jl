# test_rlr_mass_conservation.jl -- the per-step spline refit conserves the model's own mass
# functional on the 3-D cylinder (moist_compressible_RLR: spline r x Fourier λ x spline z).
#
# THE DEFECT is the axisymmetric one (test_axisym_mass_conservation.jl) in the azimuthal
# wavenumber 0. The cylinder's mass M[f] = Σ_g W_z W_r r (2π/N_r) f_g (ring r carries
# N_r = 4 + 4 r_i points) sees only the ring means, i.e. the wavenumber-0 radial fit, and that
# fit conserves Σ W r f only if ψ = r is in its BC-constrained space -- which the Neumann axis
# and outer wall remove. Measured before the fix (tools/mass_refit_measure_rlr.jl, 20 steps):
# the refit changed the dry mass by -1.1e-8 of the total per step (max 1.3e-8) and E_t by
# 3e-5 of Σ W|E_t'|. THE FIX: every radial spline -- wavenumber 0 and the cosine and sine parts
# of every k -- fits in the cylindrical metric (Springsteel `i_weight = :radial`, installed by
# `ModelParameters` for the set). Wavenumber 0 alone would conserve M; the weight on k ≥ 1 makes
# the refit one projection, self-adjoint in the cylindrical metric (Springsteel
# test/radial_weight.jl), and keeps the RLR wavenumber-0 fit identical to the axisymmetric
# set's (test_moist_compressible.jl, test_3d_timestepping.jl).
#
# Fixture: test/fvw_model_fixtures.jl with `rlr = true` (the axisymmetric seed times an
# azimuthal modulation of wavenumbers 1-3, plus a tangential wind), no phase change, no
# precipitation, the reference-coefficient vertical SI.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")

# the cylindrical quadrature weight of every RLR mish point (r, λ, z rows, z fastest)
function rmc_weights(patch, pts)
    gp = patch.params
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    _, qwi = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    rm = isb.mishPoints
    W = zeros(size(pts, 1))
    for g in eachindex(W)
        i = findfirst(==(pts[g, 1]), rm)
        k = mod1(g, gp.kDim)
        W[g] = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * pts[g, 1] *
               (2π / (4 + 4 * (i + gp.patchOffsetL))) *
               qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
    end
    return W
end

# One tile, the model loop; per step the change of M across the dynamics and across the refit
function rmc_run(model, patch, pts, nsteps, names)
    V = model.grid_params.vars
    W = rmc_weights(patch, pts)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    dyn = Dict(n => zeros(nsteps) for n in names); fit = Dict(n => zeros(nsteps) for n in names)
    pre = Dict{String,Vector{Float64}}()
    for t in 1:(nsteps + 1)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        for n in names
            t > 1 && (fit[n][t-1] = sum(W .* (view(mt.tile.physical, :, V[n], 1) .- pre[n])))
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

@testset "RLR mass conservation of the refit" begin
    tmp = mktempdir()

    @testset "the RLR set fits radially weighted on every wavenumber; patch, tiles, nests" begin
        m, p, pts, col = fvm_model(tmp, "rmc_grid"; fv = false, rlr = true)
        @test m.grid_params.i_weight === :radial
        @test Scythe.radial_fit_weight("moist_compressible_RLR") === :radial
        @test all(s.params.weight === :radial for s in p.ibasis.data)
        @test all(s.params.weight === :none for s in p.kbasis.data)
        tiles = calcTileSizes(p, 2)
        @test all(all(s.params.weight === :radial for s in t.ibasis.data) for t in tiles)
        # a model tile refuses an RLR grid whose radial fit is the unweighted one
        gpn = SpringsteelGridParameters(; (f => (f === :i_weight ? :none : getfield(m.grid_params, f))
                                                  for f in fieldnames(SpringsteelGridParameters))...)
        pn = createGrid(gpn)
        hrm = sparse(Int64[], Int64[], Float64[], size(pn.spectral, 1), size(pn.spectral, 2))
        @test_throws ErrorException createModelTile(pn, pn, m, hrm)
        # a radial nest: every patch (the R3X child included) carries the weight
        nest = NestedModelParameters(boundaries = [0.0, 12.0e3, FVM_SPAN], num_cells = [8, 4],
                                     ts = [0.5, 0.5], workers_per_patch = [1, 1], base = m)
        models, _ = build_nest(nest)
        for mi in models
            @test mi.grid_params.i_weight === :radial
            @test all(s.params.weight === :radial for s in createGrid(mi.grid_params).ibasis.data)
        end
    end

    @testset "RLR: rho_d, E_t and the vapor conserved by the refit" begin
        model, patch, pts, col = fvm_model(tmp, "rmc_run"; fv = false, condensation = false,
                                           precipitation = false, rlr = true)
        fvm_seed!(patch, pts, model, col; rlr = true)
        names = ["rho_d", "E_t", "rho_v"]
        r = rmc_run(model, patch, pts, 10, names)
        fit_d = maximum(abs, r.fit["rho_d"]) / r.Md
        Wabs(n) = sum(r.W .* abs.(view(r.mt.tile.physical, :, model.grid_params.vars[n], 1)))
        fit_e = maximum(abs, r.fit["E_t"]) / Wabs("E_t")
        fit_v = maximum(abs, r.fit["rho_v"]) / Wabs("rho_v")
        step_d = maximum(abs, r.fit["rho_d"] .+ r.dyn["rho_d"]) / r.Md
        @printf("  RLR: refit rho_d %.1e (of the total); refit E_t %.1e, rho_v %.1e (of sum W|f'|); whole step rho_d %.1e\n",
                fit_d, fit_e, fit_v, step_d)
        @test fit_d < 1e-17
        @test fit_e < 1e-14
        @test fit_v < 1e-11
    end
end
