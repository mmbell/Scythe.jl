# tools/rlr_dynamics_mass_probe.jl -- the dry-mass residual of ONE RLR dynamics step
#
# Measures, on the 3-D cylinder (moist_compressible_RLR: spline r x Fourier λ x spline z, ring
# ri carries 4 + 4 ri points and wavenumbers k <= min(K, ri)), the change of the cylindrical
# quadrature functional
#
#     M[ρ_d] = Σ_g W_z(k) W_r(i) r_i (2π / N_i) ρ_d,g
#
# across the dynamics of each of 6 steps (post-refit state n -> pre-refit var_np1; the refit
# conserves M separately), and decomposes the tendency integral of the state each step reads
# into its terms, off the same grid slots the driver reads (advective product-rule form,
# ρ = ρ̄_d(z) + ρ_d'):
#
#     I_r = Σ W [-(u ∂_r ρ + ρ ∂_r u + ρ u / r)]      (radial,   = -(1/r) ∂_r (r ρ u) pointwise)
#     I_λ = Σ W [-(v ∂_λ ρ + ρ ∂_λ v) / r]             (azimuthal)
#     I_z = Σ W [-(w ∂_z ρ + ρ ∂_z w)]                 (vertical)
#
# and I_r^all-k, the radial term evaluated from the SAME spline coefficients with every
# wavenumber at every radius (regularGridTransform at the mish radii and heights, 64 equispaced
# azimuths): no ring truncation k <= min(K, ri).
#
# RESULT (2026-12-04): I_λ and I_z vanish to 1e-22; I_r^all-k is at the axisymmetric Gauss-3
# level (1e-14); I_r carries the whole residual (5e-12 .. 2.5e-11 per step) and it is
# 2π Σ_k Σ_{i: κ_i < k} W_i (r ρ̂_k û_k^*)'(r_i): the products of wavenumbers a ring cannot
# carry, missing from a partial-cell Gauss sum, so the radial divergence does not telescope.
# Gone for K = 1 (no ring truncates) and for an exactly wavenumber-0 state (bitwise the
# axisymmetric numbers); ~eps^2 in the asymmetry; ~Δr^2; per unit time independent of dt.
#
# The state is cloud-free (no condensate, no phase change, no precipitation), so the
# state-dependent SI slaved-flux quadrature defect (fixed on another branch) does not enter;
# the vertical SI runs on its reference coefficients.
#
#   julia --project=. tools/rlr_dynamics_mass_probe.jl
using Scythe, Springsteel, SparseArrays, SharedArrays, Printf, LinearAlgebra
using Springsteel.CubicBSpline
using Springsteel: NeumannBC, DirichletBC, NaturalBC
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "test", "vapor_transform_fixtures.jl"))
const VTF = VaporTransformFixtures
import Springsteel.Thermodynamics: Rd, Cvd, gravity

const SPAN = 24.0e3
const ZTOP = 10.0e3

function probe_model(tmp, tag; geometry = "RLR", nci = 8, nck = 20, nwave = 3, ts = 0.5,
                     outer_u = :wall, si = true)
    opts = Dict{Symbol,Any}(:semiimplicit => si, :exact_reference_state => true,
                            :consistent_qss_reference => true, :hydrostatic_reference => true,
                            :precipitation => false, :vertical_mixing => false,
                            :condensate_transform => :none, :rain_transform => :none,
                            :condensation => false)
    varnames = Scythe.mc_var_names(opts; cyl = true)
    vars = Dict(v => i for (i, v) in enumerate(varnames))
    scalar = Dict{String,Any}(v => NeumannBC() for v in varnames)
    outer = outer_u === :wall ? merge(scalar, Dict{String,Any}("u" => DirichletBC())) : scalar
    axis = merge(scalar, Dict{String,Any}("u" => DirichletBC(), "v" => DirichletBC()))
    tb = merge(scalar, Dict{String,Any}("w" => DirichletBC(), "rho_r" => NaturalBC()))
    gp = GridParameters(; geometry = geometry,
        iMin = 0.0, iMax = SPAN, num_cells_i = nci,
        kMin = 0.0, kMax = ZTOP, num_cells_k = nck,
        (geometry == "RLR" ? (; max_wavenumber = Dict(v => nwave for v in varnames)) : (;))...,
        BCL = axis, BCR = outer, BCB = tb, BCT = tb, vars = vars)
    ref_file = joinpath(tmp, "probe_$(tag).ref")
    pp = Dict{Symbol,Float64}(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                              :Kvdiff_water => 0.0, :Kv_mudiff => 0.0, :tau_qss => 10.0,
                              :alpha => 0.0, :z_damp => 20.0e3, :f => 0.0, :N_r => 1.0e-3)
    model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
        equation_set = geometry == "RLR" ? "moist_compressible_RLR" : "moist_compressible_axisym",
        ref_state_file = ref_file, grid_params = gp, physical_params = pp, options = opts,
        output_dir = tmp, initial_conditions = "ics.csv")
    gp = model.grid_params
    patch = createGrid(gp)
    pts = Scythe.getGridpoints(patch)
    z = pts[1:gp.kDim, end]
    col = VTF.vt_column(z, z -> 0.7)
    Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
    return model, patch, pts, col
end

# Cloud-free seed. a(λ) = 1 + eps (cos λ + 0.67 sin 2λ + 0.33 cos(3λ - 0.4)) modulates u, w, v
# (kseed > 3: a = 1 + eps Σ_{k=1}^{kseed} cos(kλ + 0.3k)/k)
# and a dry-density perturbation ρ_d' = drho * exp(-((r - r0)/3 km)^2 - ((z - 3 km)/1.5 km)^2)
# a(λ) (with p' = R_d T ρ_d' and E_t' = (C_vd T + g z) ρ_d', i.e. at fixed T). eps = 0 is an
# exactly wavenumber-0 state. On the RiRk grid (axisymmetric set) λ is absent (a = 1).
function probe_seed!(patch, pts, model, col; eps = 0.3, drho = 1.0e-3, r0 = 9000.0,
                     uamp = 3.0, wamp = 2.0, vamp = 2.0, kseed = 3)
    V = model.grid_params.vars
    kDim = model.grid_params.kDim
    rlr = model.grid_params.geometry == "RLR"
    patch.physical .= 0.0
    for g in 1:size(patch.physical, 1)
        r = pts[g, 1]; z = pts[g, end]; k = mod1(g, kDim)
        λ = rlr ? pts[g, 2] : 0.0
        a = !rlr ? 1.0 : kseed <= 3 ? 1.0 + eps * (cos(λ) + 0.67 * sin(2λ) + 0.33 * cos(3λ - 0.4)) :
            1.0 + eps * sum(cos(k * λ + 0.3 * k) / k for k in 1:kseed)
        T = col.Tk[k]
        rd = drho * exp(-((r - r0) / 3000.0)^2 - ((z - 3000.0) / 1500.0)^2) * a
        patch.physical[g, V["rho_d"], 1] = rd
        patch.physical[g, V["p"], 1] = Rd * T * rd
        patch.physical[g, V["E_t"], 1] = (Cvd * T + gravity * z) * rd
        patch.physical[g, V["u"], 1] = uamp * sin(pi * r / SPAN) * cos(pi * z / ZTOP) * a
        patch.physical[g, V["w"], 1] = wamp * cos(pi * r / SPAN) * sin(pi * z / ZTOP) * a
        patch.physical[g, V["v"], 1] = vamp * sin(pi * r / SPAN) * cos(pi * z / ZTOP) *
                                       (rlr ? (1.0 + eps * sin(λ + 0.7)) : 1.0)
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return patch
end

function probe_weights(patch, pts)
    gp = patch.params
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    _, qwi = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    rm = isb.mishPoints
    rlr = gp.geometry == "RLR"
    W = zeros(size(pts, 1))
    for g in eachindex(W)
        i = findfirst(==(pts[g, 1]), rm)
        k = mod1(g, gp.kDim)
        W[g] = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * pts[g, 1] *
               (rlr ? 2π / (4 + 4 * (i + gp.patchOffsetL)) : 1.0) *
               qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
    end
    return W
end

# Term integrals of the continuity tendency on the state `P` (physical slots of an RLR or RiRk
# grid), ρ = ρ̄_d + ρ_d'. Returns (I_r, I_λ, I_z) / Md.
function probe_term_integrals(gp, P, pts, W, rdbar, rbz, Md)
    V = gp.vars; kDim = gp.kDim
    rlr = gp.geometry == "RLR"
    zs = rlr ? 6 : 4
    rd = V["rho_d"]; iu = V["u"]; iw = V["w"]; iv = V["v"]
    r = pts[:, 1]
    rb = [rdbar[mod1(g, kDim)] for g in 1:size(P, 1)]
    rbzg = [rbz[mod1(g, kDim)] for g in 1:size(P, 1)]
    rho = rb .+ P[:, rd, 1]
    Ir = sum(W .* (-(P[:, iu, 1] .* P[:, rd, 2] .+ rho .* P[:, iu, 2] .+ rho .* P[:, iu, 1] ./ r)))
    Il = rlr ? sum(W .* (-(P[:, iv, 1] .* P[:, rd, 4] .+ rho .* P[:, iv, 4]) ./ r)) : 0.0
    Iz = sum(W .* (-(P[:, iw, 1] .* (P[:, rd, zs] .+ rbzg) .+ rho .* P[:, iw, zs])))
    return (Ir / Md, Il / Md, Iz / Md)
end

# The radial term with every wavenumber at every mish radius (64 azimuths per ring), from the
# B-coefficients `spec` of a patch-shaped RLR grid `g`.
function probe_radial_full(g, spec, rdbar, Md)
    gp = g.params; V = gp.vars; kDim = gp.kDim
    g.spectral .= spec
    rd = V["rho_d"]; iu = V["u"]
    rm = collect(g.ibasis.data[1, 1].mishPoints)
    zm = collect(g.kbasis.data[1].mishPoints)
    nl = 64
    lam = [2π * (j - 1) / nl for j in 1:nl]
    Q = regularGridTransform(g, rm, lam, zm)
    isb = g.ibasis.data[1, 1]; ksb = g.kbasis.data[1]
    _, qwi = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    I = 0.0; q = 1
    for i in eachindex(rm), j in 1:nl, k in 1:kDim
        wq = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * rm[i] * (2π / nl) *
             qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
        ρ = rdbar[k] + Q[q, rd, 1]
        I += wq * (-(Q[q, iu, 1] * Q[q, rd, 2] + ρ * Q[q, iu, 2] + ρ * Q[q, iu, 1] / rm[i]))
        q += 1
    end
    return I / Md
end

# nsteps of the single-tile model loop: per step the dynamics change of M[ρ_d] / M[ρ̄_d], and
# the term integrals of the state the step reads
function probe_run(model, patch, pts, nsteps)
    gp = model.grid_params
    V = gp.vars
    W = probe_weights(patch, pts)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    kDim = gp.kDim
    rdbar = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 1))
    rbz = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 2))
    Md = sum(W .* [rdbar[mod1(g, kDim)] for g in eachindex(W)])
    g = gp.geometry == "RLR" ? createGrid(gp) : nothing
    dynE = zeros(nsteps); dyn = zeros(nsteps); terms = Vector{NTuple{4,Float64}}(undef, nsteps)
    for t in 1:nsteps
        spec = copy(shared)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        Ir, Il, Iz = probe_term_integrals(gp, mt.tile.physical, pts, W, rdbar, rbz, Md)
        Irf = g === nothing ? Ir : probe_radial_full(g, spec, rdbar, Md)
        terms[t] = (Ir, Irf, Il, Iz)
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        dyn[t] = sum(W .* (view(mt.var_np1, :, V["rho_d"]) .-
                           view(mt.tile.physical, :, V["rho_d"], 1))) / Md
        dynE[t] = sum(W .* (view(mt.var_np1, :, V["E_t"]) .-
                            view(mt.tile.physical, :, V["E_t"], 1))) /
                  sum(W .* abs.(view(mt.tile.physical, :, V["E_t"], 1)))
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    return (; dyn, dynE, terms, Md, mt, rdbar)
end

function probe_case(tmp, label; geometry = "RLR", nsteps = 6, mk = (;), seed = (;))
    model, patch, pts, col = probe_model(tmp, label; geometry, mk...)
    probe_seed!(patch, pts, model, col; seed...)
    res = probe_run(model, patch, pts, nsteps)
    ts = model.ts
    println("== ", label)
    for t in 1:nsteps
        Ir, Irf, Il, Iz = res.terms[t]
        @printf("   step %d  ΔM/M %+.2e | dt*: I_r %+.2e  I_r^all-k %+.2e  I_λ %+.2e  I_z %+.2e | ΔΣWE_t/ΣW|E_t'| %+.2e\n",
                t, res.dyn[t], ts * Ir, ts * Irf, ts * Il, ts * Iz, res.dynE[t])
    end
    flush(stdout)
    return res
end

tmp = mktempdir()
println("RLR one-step dry-mass residual ΔM/M (dynamics only, no refit), cloud-free, step 1 and")
println("per step; dt x the tendency integral term by term on the state each step reads (same units);")
println("and the E_t change across the dynamics relative to Σ W|E_t'|. (The explicit acoustic mode")
println("was removed from the moist sets, so SI on/off is not a variable.)")
probe_case(tmp, "base RLR K=3 eps=0.3 ncell=8")
probe_case(tmp, "axisym (RiRk) same seed"; geometry = "RiRk")
probe_case(tmp, "RLR exactly WN0 (eps=0)"; seed = (; eps = 0.0))
probe_case(tmp, "RLR eps=0.03"; seed = (; eps = 0.03))
probe_case(tmp, "RLR eps=0.3 drho=0 (ρ_d' = 0)"; seed = (; drho = 0.0))
probe_case(tmp, "RLR eps=0.3 ρ_d' at axis (r0=0)"; seed = (; r0 = 0.0))
probe_case(tmp, "RLR K=1"; mk = (; nwave = 1))
probe_case(tmp, "RLR K=2"; mk = (; nwave = 2))
probe_case(tmp, "RLR K=4"; mk = (; nwave = 4))
probe_case(tmp, "RLR ncell_r=16"; mk = (; nci = 16))
probe_case(tmp, "RLR ncell_z=40"; mk = (; nck = 40))
probe_case(tmp, "RLR ts=0.25"; mk = (; ts = 0.25))
probe_case(tmp, "RLR ragged K=-1 (production), seed k<=3"; mk = (; nwave = -1))
probe_case(tmp, "RLR ragged K=-1, seed k<=8"; mk = (; nwave = -1), seed = (; kseed = 8))
probe_case(tmp, "RLR K=8, seed k<=8"; mk = (; nwave = 8), seed = (; kseed = 8))
probe_case(tmp, "RLR u Neumann outer (open)"; mk = (; outer_u = :open))
