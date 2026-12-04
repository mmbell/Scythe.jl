# test_si_flux_conservation.jl -- the slaved fluxes of the state-dependent vertical
# semi-implicit solve are exactly conservative: across one dynamics step the quadrature
# integral of the dry density, of the total energy and (under the water slaving) of the total
# water changes only by rounding, with a cloud present (Cartesian walls and periodic).
#
# The slaved increments are δρ_d = −Δτ ∂z(c_d φ) and δE_t = −Δτ ∂z(c_e φ) (and δν_k =
# −Δτ ∂z(c_k φ) for the slaved water slots) with φ = ρ_t w, Dirichlet at the ground and the lid.
# Their column integral is the boundary value of c φ, zero. On the mish (three Gauss points per
# cell) that holds exactly only if ∂z(c φ) is a piecewise polynomial of degree ≤ 5; the
# coefficient c = ρ_d/ρ_t is a ratio of splines, so the pointwise product rule leaves a
# quadrature defect that grows with the condensate (measured 2.2e-12 of the dry mass per step
# under a 1 g/m^3 cloud; tools/si_flux_conservation_measure.jl).
#
# Everything that can move the totals physically is off: no precipitation, no surface fluxes,
# no diffusion, no sponge in the domain. The condensation is on (phase change moves water
# between slots and conserves both totals).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays

include("fvw_model_fixtures.jl")

# The fixture's slice with the production vertical family (every scalar natural, w Dirichlet
# at the ground and the lid; the water slaving refuses a mixed family).
# `refcloud > 0` rewrites the reference with a cloud sheet of that peak density (2-5 km, the
# kinked profile of `vt_kink`), so the reference coefficients carry the cloud's kinks; `rh` is
# the reference relative humidity (0: a dry reference).
function sfc_model(tmp, tag; periodic, slots, sd = true, ts = 0.5, refcloud = 0.0,
                   rh = z -> 0.7)
    extra = Dict{Symbol,Any}(:state_dependent_si => sd, :si_water_slots => slots)
    # a cloudy reference is not a saturated partition of this sounding, so the reference Q_ss
    # is not re-derived from one (`consistent_qss_reference` would refuse it)
    refcloud > 0.0 && (extra[:consistent_qss_reference] = false)
    model, patch, pts, col = fvm_model(tmp, tag; fv = false, periodic, ts, condensation = true,
                                       precipitation = false, rh, extra)
    if refcloud > 0.0
        z = pts[1:model.grid_params.kDim, end]
        rc = [VTF.vt_kink(zz; zb = 2000.0, zt = 5000.0, amp = refcloud) for zz in z]
        Scythe.write_exact_ref_mc(model.ref_state_file, z, col.p_Pa, col.rho_d, col.rho_v, rc)
    end
    gp0 = model.grid_params
    tb = Dict{String,Any}(v => NaturalBC() for v in keys(gp0.vars)); tb["w"] = DirichletBC()
    gp = GridParameters(geometry = "RiRk", iMin = gp0.iMin, iMax = gp0.iMax,
        num_cells_i = gp0.num_cells_i, kMin = gp0.kMin, kMax = gp0.kMax,
        num_cells_k = gp0.num_cells_k, BCL = gp0.BCL, BCR = gp0.BCR, BCB = tb, BCT = tb,
        vars = gp0.vars)
    model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
        equation_set = model.equation_set, ref_state_file = model.ref_state_file,
        grid_params = gp, physical_params = model.physical_params, options = model.options,
        output_dir = tmp, initial_conditions = "ics.csv")
    patch = createGrid(model.grid_params)
    pts = Scythe.getGridpoints(patch)
    fvm_seed!(patch, pts, model, col; periodic, amp = 1.0e-3, ramp = 0.0)
    return model, patch
end

# Per step: the relative change of sum_g W_g f_g across the dynamics (post-refit state n ->
# pre-refit var_np1) for rho_d and E_t (totals: reference + perturbation) and the water sum of
# the density slots. Returns a nsteps x 3 matrix.
function sfc_dynamics_budget(model, patch, nsteps)
    V = model.grid_params.vars
    W = fvm_weights(model, patch)
    kDim = model.grid_params.kDim
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, calcTileSizes(patch, 1)[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    lev(g) = mod1(g, kDim)
    rdb = Scythe.ref_rho_d(mt.ref_state); etb = Scythe.ref_total_energy(mt.ref_state)
    nvb = Scythe.mc_nu_vbar(mt); rcb = Springsteel.ref_rho_c(mt.ref_state)
    wsl = [V[n] for n in ("rho_v", "rho_c", "rho_r")]
    tot = (sum(W[g] * rdb[lev(g), 1] for g in eachindex(W)),
           sum(W[g] * etb[lev(g), 1] for g in eachindex(W)),
           sum(W[g] * (nvb[lev(g)] + rcb[lev(g), 1]) for g in eachindex(W)))
    # a dry reference has no reference water: the water change is then relative to the dry mass
    tot[3] == 0.0 && (tot = (tot[1], tot[2], tot[1]))
    mass(A, s) = sum(W .* view(A, :, s))
    budget(A) = (mass(A, V["rho_d"]), mass(A, V["E_t"]), sum(mass(A, s) for s in wsl))
    out = zeros(nsteps, 3)
    for t in 1:nsteps
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        before = budget(view(mt.tile.physical, :, :, 1))
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        after = budget(mt.var_np1)
        out[t, :] .= (after .- before) ./ tot
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    return out
end

@testset "state-dependent SI slaved fluxes conserve dry mass, energy and water" begin
    tmp = mktempdir()
    # Rounding: each increment is ~1e-3 of its total per step, so the quadrature sum of the
    # increments carries ~1e-19 relative rounding; 1e-16 is three decades above that and four
    # below the defect the product-rule form leaves under this cloud.
    tol = 1.0e-16
    nsteps = 6      # the AM2 first step, the AB2 second, and AB3/AI2* thereafter
    for (label, periodic, slots) in (("walls, water slots :none", false, :none),
                                     ("walls, water slots :mass", false, :mass),
                                     ("periodic, water slots :mass", true, :mass))
        @testset "$label" begin
            model, patch = sfc_model(tmp, replace(label, r"[^A-Za-z]" => ""); periodic, slots)
            b = sfc_dynamics_budget(model, patch, nsteps)
            @test maximum(abs, b[:, 1]) < tol          # dry mass
            @test maximum(abs, b[:, 2]) < tol          # total energy
            @test maximum(abs, b[:, 3]) < tol          # total water (density slots)
        end
    end
end

# The REFERENCE-coefficient path (`state_dependent_si = false`, the library default the O01
# benchmark runs): the slaved coefficients are z-only reference profiles, c_d = ρ̄_d/ρ̄_t,
# c_e = (Ē_t + p̄)/ρ̄_t, c_k = s_k(1 − c_d). Pointwise they leave the same quadrature defect
# (a ratio of splines; and under the hydrostatic reference p̄_z = −g ρ̄_t is not the derivative
# of the p̄ column, so c_e φ_z + c_{e,z} φ is not an exact derivative at all: ~1e-8 of the
# energy per step). With the reference coefficients' spline projections every leg conserves
# to rounding, with a cloudy reference too.
@testset "reference-coefficient SI slaved fluxes conserve dry mass, energy and water" begin
    tmp = mktempdir()
    tol = 1.0e-16
    nsteps = 6
    for (label, periodic, slots, refcloud, rh) in (
            ("ref path, walls, :none, cloudy reference", false, :none, 5.0e-4, z -> 0.7),
            ("ref path, walls, :mass, cloudy reference", false, :mass, 5.0e-4, z -> 0.7),
            ("ref path, periodic, :mass, cloudy reference", true, :mass, 5.0e-4, z -> 0.7),
            ("ref path, walls, :none, clean reference", false, :none, 0.0, z -> 0.7),
            ("ref path, walls, :none, dry reference", false, :none, 0.0, z -> 0.0))
        @testset "$label" begin
            model, patch = sfc_model(tmp, "ref" * replace(label, r"[^A-Za-z]" => "");
                                     periodic, slots, sd = false, refcloud, rh)
            b = sfc_dynamics_budget(model, patch, nsteps)
            @test maximum(abs, b[:, 1]) < tol          # dry mass
            @test maximum(abs, b[:, 2]) < tol          # total energy
            @test maximum(abs, b[:, 3]) < tol          # total water (density slots)
        end
    end
end
