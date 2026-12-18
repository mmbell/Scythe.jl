# test_twoway_radial_weight.jl -- the r-weighted radial fit (Springsteel `i_weight = :radial`)
# on the RL shallow-water set Twoway_PV_mixing.
#
# Twoway_PV_mixing is a shallow-water layer over a slab boundary layer on the RL cylinder. Its
# mass is M = ∫∫ (Hfree + h) r dr dλ, which on the model's own quadrature is
# Σ_g W_r r_g (2π/N_ring) (Hfree + h_g). The unweighted radial refit (i_weight = :none, the set's
# default) conserves Σ W ψ f only for ψ in the BC-constrained spline space, and ψ = r is not in it
# under the zero-slope axis of h; the r-weighted fit conserves Σ W r f with ψ = 1 (see
# `radial_fit_weight`, src/mc_geometry.jl). The set does not REQUIRE the weight
# (`radial_fit_weight` stays :none, so every existing run is unchanged), but a caller who sets it
# on the RL grid gets it: `check_radial_fit_weight` refuses only a grid that LACKS the weight its
# set needs, or a weight on a grid whose i coordinate is not a cylindrical radius by construction
# (R / RZ / RiRk, which also carry the Cartesian x of the x-z sets).
#
# What is measured per step on one tile (the model loop's order): the change of
# Σ W r (2π/N) h across the dynamics (var_np1 - state: the h tendency, whose integral carries
# the outer-wall flux and, with S1 > 0, the mass sink) and across the refit (the tile's
# spectral round trip of var_np1). The refit's change is the numerical non-conservation the
# weight removes; it is tested to rounding with the mass sink off (S1 = 0).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

const TWR_VARS = ["h", "u", "v", "ub", "vb", "wb"]

function twr_model(; i_weight = :none, S1 = 0.0, num_cells = 16, notch = true)
    CB = Springsteel.CubicBSpline
    extra = notch ? (; fourier_filter = Dict("default" => Springsteel.SpectralFilter(notch = [1]))) :
                    (;)
    gp = SpringsteelGridParameters(; geometry = "RL", iMin = 0.0, iMax = 3.0e5,
        num_cells = num_cells, i_weight = i_weight,
        BCL = Dict("h" => CB.R1T1, "u" => CB.R1T0, "v" => CB.R1T0, "ub" => CB.R1T0,
                   "vb" => CB.R1T0, "wb" => CB.R1T1),
        BCR = Dict("h" => CB.R0, "u" => CB.R1T1, "v" => CB.R0, "ub" => CB.R1T1,
                   "vb" => CB.R0, "wb" => CB.R0),
        vars = Dict(v => i for (i, v) in enumerate(TWR_VARS)), extra...)
    pp = Dict(:g => 9.81, :Ls_free => 500.0, :Ls_bl => 2000.0, :K_min_free => 0.0,
              :K_min_bl => 1000.0, :Cd => 2.4e-3, :Hfree => 2000.0, :Hb => 1000.0,
              :f => 5.0e-5, :S1 => S1)
    return ModelParameters(ts = 3.0, integration_time = 30.0, output_interval = 30.0,
        equation_set = "Twoway_PV_mixing", initial_conditions = "", grid_params = gp,
        physical_params = pp,
        options = Dict{Symbol,Any}(:semiimplicit => false, :exact_reference_state => false))
end

# A convergent vortex with azimuthal wavenumbers 1-3 in h and the winds
function twr_patch(model)
    patch = createGrid(model.grid_params)
    pts = getGridpoints(patch)
    V = model.grid_params.vars
    for g in 1:size(pts, 1)
        r = pts[g, 1]; l = pts[g, 2]
        vt = 30.0 * (r / 50.0e3) * exp(1.0 - r / 50.0e3)
        az = 1.0 + 0.10 * cos(l) + 0.08 * sin(2l + 0.3) + 0.05 * cos(3l - 1.0)
        patch.physical[g, V["h"], 1] = -60.0 * exp(-(r / 80.0e3)^2) * az
        patch.physical[g, V["u"], 1] = -0.05 * vt * az
        patch.physical[g, V["v"], 1] = vt * az
        patch.physical[g, V["ub"], 1] = -0.15 * vt * az
        patch.physical[g, V["vb"], 1] = 0.8 * vt * az
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return patch, pts
end

# The model's own cylindrical quadrature weight of every RL mish point (rings in order, the
# ring's azimuths fastest): W_r r (2π / N_ring)
function twr_weights(patch)
    isb = patch.ibasis.data[1, 1]
    _, qw = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    rm = isb.mishPoints
    W = Float64[]
    for i in eachindex(rm)
        n = patch.jbasis.data[i, 1].params.yDim
        append!(W, fill(qw[mod1(i, isb.params.mubar)] * isb.params.DX * rm[i] * (2π / n), n))
    end
    return W
end

# One tile, the model loop's order; per step the change of Σ W h across the dynamics and the refit
function twr_run(model, patch, nsteps)
    ih = model.grid_params.vars["h"]
    W = twr_weights(patch)
    length(W) == size(patch.physical, 1) || error("weights do not cover the mish")
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    dyn = zeros(nsteps); fit = zeros(nsteps); pre = Float64[]
    for t in 1:(nsteps + 1)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        t > 1 && (fit[t-1] = sum(W .* (view(mt.tile.physical, :, ih, 1) .- pre)))
        t == nsteps + 1 && break
        Scythe.advance_column(mt, -1, t)
        pre = copy(view(mt.var_np1, :, ih))
        dyn[t] = sum(W .* (pre .- view(mt.tile.physical, :, ih, 1)))
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    M = sum(W .* (model.physical_params[:Hfree] .+ view(mt.tile.physical, :, ih, 1)))
    return (; dyn, fit, M, mt)
end

@testset "Twoway_PV_mixing: the r-weighted radial fit on RL" begin

    @testset "the set does not require the weight; a caller's weight is kept" begin
        @test Scythe.radial_fit_weight("Twoway_PV_mixing") === :none
        @test twr_model().grid_params.i_weight === :none
        m = twr_model(i_weight = :radial)
        @test m.grid_params.i_weight === :radial
        p = createGrid(m.grid_params)
        @test all(s.params.weight === :radial for s in p.ibasis.data)
    end

    @testset "the refusals: a needed weight missing, a weight on a non-radial i coordinate" begin
        # an RL grid WITH the weight is accepted for the set that does not need one
        pr = createGrid(twr_model(i_weight = :radial).grid_params)
        @test Scythe.check_radial_fit_weight(pr, "Twoway_PV_mixing", "test") === nothing
        # ...and refused for nothing else: the cylindrical sets need the weight, and an RL grid
        # without it is refused for them (as before)
        pn = createGrid(twr_model().grid_params)
        @test Scythe.check_radial_fit_weight(pn, "Twoway_PV_mixing", "test") === nothing
        @test_throws ErrorException Scythe.check_radial_fit_weight(pn, "moist_compressible_RLR", "test")
        @test Scythe.check_radial_fit_weight(pr, "moist_compressible_RLR", "test") === nothing
        # a weighted spline-i grid whose i is not a radius by construction (R: the x of the x-z
        # sets as well as the radius of the axisymmetric ones) stays refused for a set that does
        # not need the weight
        gr = SpringsteelGridParameters(geometry = "R", iMin = 0.0, iMax = 1.0e5, num_cells = 8,
                                       i_weight = :radial, BCL = Dict("h" => CubicBSpline.R0),
                                       BCR = Dict("h" => CubicBSpline.R0), vars = Dict("h" => 1))
        g1 = createGrid(gr)
        @test_throws ErrorException Scythe.check_radial_fit_weight(g1, "moist_compressible_XZ", "test")
        @test_throws ErrorException Scythe.check_radial_fit_weight(g1, "LinearShallowWater1D", "test")
        @test Scythe.check_radial_fit_weight(g1, "moist_compressible_axisym", "test") === nothing
    end

    @testset "createModelTile accepts the weighted RL grid; the refit conserves the mass" begin
        nsteps = 12
        res = Dict{Symbol,Any}()
        for w in (:radial, :none)
            m = twr_model(i_weight = w, S1 = 0.0)
            patch, _ = twr_patch(m)
            r = twr_run(m, patch, nsteps)
            @test all(isfinite, r.mt.tile.physical)
            res[w] = r
            @printf("  Twoway RL i_weight %-7s: refit |dM|/M max %.2e, dynamics |dM|/M max %.2e (S1 = 0)\n",
                    repr(w), maximum(abs, r.fit) / r.M, maximum(abs, r.dyn) / r.M)
        end
        rad = res[:radial]; non = res[:none]
        # the weighted refit conserves Σ W r h to rounding (M ~ 5.7e14 m^3; eps(M)/M ~ 2e-16)
        @test maximum(abs, rad.fit) / rad.M < 1e-14
        # the unweighted refit does not: the defect the weight removes
        @test maximum(abs, non.fit) / non.M > 100 * maximum(abs, rad.fit) / rad.M
    end

    @testset "with the mass sink on, the weighted refit still conserves; the sink is in the dynamics" begin
        m = twr_model(i_weight = :radial, S1 = 1.0e-5)
        patch, _ = twr_patch(m)
        r = twr_run(m, patch, 6)
        @test maximum(abs, r.fit) / r.M < 1e-14
    end

    @testset "without the notch filter (wavenumber 1 carried)" begin
        m = twr_model(i_weight = :radial, S1 = 0.0, notch = false)
        patch, _ = twr_patch(m)
        r = twr_run(m, patch, 6)
        @test all(isfinite, r.mt.tile.physical)
        @test maximum(abs, r.fit) / r.M < 1e-14
    end
end
