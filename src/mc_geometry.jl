# Geometry traits and geometry-specific terms for the total-energy moist
# compressible equation set (`mc_driver!` in moist_compressible.jl).
#
# The equation set is one geometry-generic kernel: everything thermodynamic,
# microphysical and vertical (retrieval, condensation, sedimentation, the
# semi-implicit acoustic solve, the implicit vertical diffusion) is column-wise
# and identical across geometries. What varies is the horizontal structure —
# which derivative slots hold what, the metric terms on the divergence and
# Laplacians, the curvature/Coriolis terms, and the extra tangential-wind
# prognostic — and all of that lives here, dispatched on a singleton
# `MCGeometry` trait so the geometry choice is compile-time and the Cartesian
# path lowers to exactly the pre-refactor code (bit-for-bit).
#
# Bitwise rule for this file: the `MCCartesianXZ` method bodies are the
# original statements of moist_compressible_XZ VERBATIM — same expression, same
# `@turbo` vs plain `@.`, whole statements only (broadcast fusion boundaries
# are statements, so moving a full statement into an @inline method with the
# same argument types preserves the generated code). Geometry-only terms exist
# solely in the cylindrical methods; there is no multiply-by-zero metric trick
# (an unconditional `+ 0.0` term could flip -0.0 tendencies — see the sponge
# comment in moist_compressible.jl).
#
# Springsteel cylindrical transforms return the RAW angular derivatives
# (slot 4 = ∂f/∂λ, slot 5 = ∂²f/∂λ²): every 1/r metric factor is applied here,
# written `f_l / r` and `f_ll / (r * r)` exactly like the shallow-water sets.
# `/r` is unguarded on purpose: the radial B-spline mish (Gaussian quadrature)
# points never sit at r = 0, and the u/v Dirichlet axis BC is enforced at the
# domain edge, not at a mish point.

abstract type MCGeometry end

"2D Cartesian x–z slice (RiRk/RZ geometry), 9 prognostic vars — the original XZ set."
struct MCCartesianXZ <: MCGeometry end

"2D axisymmetric r–z cylinder on the same RiRk/RZ grid (x reinterpreted as r), 10 vars."
struct MCAxisymRZ <: MCGeometry end

"3D r–λ–z cylinder on the RLR grid (spline-r, Fourier-λ, spline-z), 10 vars."
struct MCCylindricalRLR <: MCGeometry end

"3D Cartesian x–y–z box on the RRR grid (spline in all three directions), 10 vars."
struct MCCartesianRRR <: MCGeometry end

"""
3D spherical θ–λ–z shell on the SLR grid (spline-colatitude, Fourier-longitude,
spline-z), 10 vars. Gridpoint column 1 is the colatitude θ [rad]; the transforms
return the raw ∂/∂θ and ∂/∂λ, so every 1/a and 1/(a sinθ) metric factor is
applied here (shallow-atmosphere: the metric radius is the constant
`physical_params[:sphere_radius]`). u is the θ-ward wind, v the zonal wind, and
rotation is the full 2Ω cosθ Coriolis from `physical_params[:Omega]`.
"""
struct MCSphericalSLR <: MCGeometry end

const MCCylinder = Union{MCAxisymRZ, MCCylindricalRLR}
# Every geometry that carries the second horizontal wind v (tangential on the
# cylinders, the y-wind on the 3D box, zonal on the sphere). The v machinery —
# views, sponge, vertical diffusion, ke — is identical across them; only the
# metric/curvature terms differ, and those dispatch on the concrete trait.
const MCWithV = Union{MCCylinder, MCCartesianRRR, MCSphericalSLR}

# Canonical slot order for the 10-var variants (cylindrical and 3D Cartesian).
# Both rho_c (index 9) and v (index 10) are APPENDED, not inserted next to their
# relatives: semiimplicit_adjustment_p and diffusion_timestep_mc index variables
# by name, but the RHS kernel's view slots, expdot/impdot indices and
# scratch_column keys are hardcoded literals 1–8 — appending keeps every one
# valid and the XZ layout untouched. rho_c precedes v so that slots 1–9 are
# common to ALL geometries and v stays last, exactly as before.
#
# rho_v (the prognostic vapor) is SLOT 3, as on the XZ slice (Stage 4 of the rho_t
# retirement deleted the prognostic total density there; see the comment on `MC_VARS`), so
# slots 1-9 are common to every geometry and v stays at 10.
const MC_VARS_CYL = ["p", "rho_d", "rho_v", "u", "w", "E_t", "Q_ss", "rho_r",
                     "rho_c", "v"]

"""
    radial_fit_weight(equation_set) -> Symbol

The metric weight of the i-direction spline fit an equation set needs (Springsteel
`SpringsteelGridParameters.i_weight`): `:radial` for the cylindrical sets (`EQUATION_SETS[...].cyl`:
the axisymmetric r-z cylinder and the 3-D RLR cylinder), `:none` for every other set.

WHY. The per-step refit is the regularised Galerkin projection of the carried state onto the
BC-constrained cubic B-spline space S_Γ; its normal equations conserve Σ_g W_g ψ_g f_g for every
test function ψ ∈ S_Γ that the l_q third-derivative filter annihilates. The x-z mass Σ W ρ_d needs
ψ = 1, which every scalar BC in use admits. The cylinder's mass Σ W r ρ_d needs ψ = r, which the
zero-gradient (Neumann) axis and outer wall remove from S_Γ: the unweighted radial refit lost
−3e-9 .. −1.3e-8 of the dry mass per step (and E_t and the water likewise), measured by
tools/mass_refit_measure.jl. The r-weighted projection (minimise Σ W r (u − f)² + ε_q ∫ r (u‴)²)
conserves Σ W r f with ψ = 1, under the same BCs. Applied to every variable, so mass, energy and
water are conserved in the one functional, ∫∫ f r dr dz.

The 3-D cylinder (RLR: spline r × Fourier λ × spline z) has the same defect in its azimuthal
wavenumber 0, the only one its mass Σ W r (2π/N_r) f sees: the unweighted refit lost −1.1e-8 of
the dry mass per step (tools/mass_refit_measure_rlr.jl). Springsteel weights EVERY radial spline
of the RLR grid -- wavenumber 0 and the cosine and sine parts of every k: by ring Parseval the
fit in the cylindrical metric decouples into one radial fit per wavenumber and part with the same
weight, so the refit is one projection, self-adjoint in ∫∫∫ f g r dr dλ dz; and the RLR
wavenumber-0 fit stays identical to the axisymmetric set's.
"""
radial_fit_weight(equation_set::AbstractString) =
    (haskey(EQUATION_SETS, equation_set) && EQUATION_SETS[equation_set].cyl) ? :radial : :none

"""
    with_radial_fit_weight(gp, equation_set) -> SpringsteelGridParameters

`gp` with `i_weight` set to what `equation_set` needs ([`radial_fit_weight`](@ref)); `gp` itself
when it already is, or when the set needs no weight (a weight the caller set is left alone).
Copies every other field by name, so a field Springsteel adds later is carried.
"""
function with_radial_fit_weight(gp::SpringsteelGridParameters, equation_set::AbstractString)
    w = radial_fit_weight(equation_set)
    (w === :none || gp.i_weight === w) && return gp
    return SpringsteelGridParameters(; (f => (f === :i_weight ? w : getfield(gp, f))
                                        for f in fieldnames(SpringsteelGridParameters))...)
end

"Grids whose i coordinate is a cylindrical radius by construction (the Fourier-azimuth cylinders)."
const RADIAL_I_GEOMETRIES = ("RL", "RLZ", "RLR")

"""
    check_radial_fit_weight(grid, equation_set, what)

Refuse a grid whose i splines do not carry the fit weight `equation_set` needs: a grid built
from parameters that bypassed [`ModelParameters`](@ref) (or a constructor that dropped
`i_weight`) would silently run the non-conservative fit.

A set that needs no weight ([`radial_fit_weight`](@ref) `:none`) also runs a grid the CALLER
gave `:radial`, when the grid's i coordinate is a radius by construction
([`RADIAL_I_GEOMETRIES`](@ref): RL, RLZ, RLR) -- e.g. the RL shallow-water set
`Twoway_PV_mixing`, whose mass ∫∫ (H + h) r dr dλ the weighted refit conserves. On the
spline-i grids R / RZ / RiRk the i coordinate is the radius of the axisymmetric sets but the
x of the x-z sets, so there a weight the set does not need stays refused.
"""
function check_radial_fit_weight(grid, equation_set::AbstractString, what::AbstractString)
    hasproperty(grid, :ibasis) || return nothing
    data = grid.ibasis.data
    (data isa AbstractArray && !isempty(data) && first(data) isa CubicBSpline.Spline1D) ||
        return nothing
    w = radial_fit_weight(equation_set)
    optional = w === :none && grid.params.geometry in RADIAL_I_GEOMETRIES
    for s in data
        ws = s.params.weight
        (ws === w || (optional && ws === :radial)) || error(
            "$what: its i splines fit with weight $(repr(ws)), but " *
            "$(equation_set) needs $(repr(w)) (radial_fit_weight)" *
            (w === :none ? " on a $(grid.params.geometry) grid (an optional :radial is " *
                           "accepted only on $(join(RADIAL_I_GEOMETRIES, ", ")))" : "") *
            ". Build the grid from model.grid_params (ModelParameters installs the weight).")
    end
    return nothing
end

# ── Axis treatment of the Fourier-azimuth cylinders (Springsteel ≥ 1.4.0, OPT-IN) ────────────
#
# Ring i of an RL/RLZ/RLR grid carries the azimuthal wavenumbers k ≤ min(max_wavenumber, i) (with
# a ring cap, k ≤ min(max_wavenumber, i, N_cap/4 - 1): the ring's own `params.kmax`), and
# each wavenumber has its own radial spline fit. Two Springsteel grid keys change those fits; the
# model opts in through `numerics.wavenumber_cut` / `numerics.axis_regularity` (config) or by
# setting them on the `GridParameters` directly. Left unset every transform is bitwise the one
# before them.
#
#   wavenumber_cut = Dict("default" => :ring_zeros)
#       wavenumber k's radial spline vanishes (to rounding) at the rings that cannot carry it, so
#       the ring-summed radial flux divergence of a product telescopes. It does so EXACTLY only
#       when the quadrature integrates it exactly (mubar ≥ 4); at the model's mubar = 3 the
#       Gauss-3 defect remains, so the per-step dry-mass residual is REDUCED (28-66x measured),
#       not removed.
#   axis_regularity = Dict(var => :scalar | :vector)
#       the regularity table at r = 0 per wavenumber instead of one left BC for all of them: a
#       scalar behaves as r^|m| (m = 0 zero slope, m = 1 zero value, |m| ≥ 2 zero value and
#       slope); a polar vector component as r^(|m|-1) (m = 0 zero value, |m| = 1 zero slope and a
#       free value: flow across the axis, |m| ≥ 2 zero value). Wavenumber 0 keeps exactly the
#       model's axis BCs (scalars Neumann, u and v Dirichlet).

"Grid geometries that carry the axis keys (a Fourier azimuth whose ring i carries k ≤ i)."
const AXIS_KEY_GEOMETRIES = ("RL", "RLZ", "RLR")

# ── The ring rule (Springsteel capped-rings branch, OPT-IN) ──────────────────────────────────
#
# Ring i (global index from the axis, i = r + patchOffsetL) has N = 4 + 4i points and carries
# k ≤ i; with `max_ring_points = N_cap > 0` it has N = min(4 + 4i, N_cap) points and carries
# k ≤ N/4 - 1 (then ≤ max_wavenumber). Model code never computes N or k_max itself: it reads
# the ring's own `params.yDim` / `params.kmax` from the grid's `jbasis`. These two accessors
# read the cap from grid parameters, 0 / the default layout on a Springsteel without the keys.

"The ring cap of grid parameters `gp` (`max_ring_points`; 0 = the present rule, or a Springsteel without it)."
ring_cap(gp) = hasproperty(gp, :max_ring_points) ? Int(gp.max_ring_points) : 0

"The capped-ring layout of grid parameters `gp` (`capped_ring_layout`; `:cell_stagger` without the key)."
ring_cap_layout(gp) = hasproperty(gp, :capped_ring_layout) ? gp.capped_ring_layout : :cell_stagger

"The largest wavenumber a ring of `gp` can carry under its cap (`typemax(Int)` without one): N_cap/4 - 1."
ring_cap_capacity(gp) = (c = ring_cap(gp); c > 0 ? c ÷ 4 - 1 : typemax(Int))

"""
    AXIS_VECTOR_SLOTS

The slots that are POLAR VECTOR COMPONENTS on the cylinder: the radial wind `u` and the
azimuthal wind `v` (`MC_VARS_CYL`). Every other prognostic -- `w` included, which is invariant
under a rotation about the vertical axis -- is a scalar at the axis.
"""
const AXIS_VECTOR_SLOTS = ("u", "v")

"""
    axis_regularity_table(vars; vector = AXIS_VECTOR_SLOTS) -> Dict{String,Symbol}

The Springsteel `axis_regularity` dict of a cylinder carrying the slots `vars` (names, or a
name => index map): `:vector` for the polar vector components in `vector`, `:scalar` for every
other slot. One entry per slot, no `"default"`.
"""
function axis_regularity_table(vars; vector = AXIS_VECTOR_SLOTS)
    names = vars isa AbstractDict ? collect(keys(vars)) : collect(vars)
    return Dict{String,Symbol}(String(v) => (v in vector ? :vector : :scalar) for v in names)
end

"""
    wavenumber_cut_table(mode::Symbol) -> Dict{String,Symbol}

The Springsteel `wavenumber_cut` dict for `numerics.wavenumber_cut`: `Dict("default" =>
:ring_zeros)` for `:ring_zeros` (every slot), empty for `:none` (the grid's own default, so
the parameters -- and their hash -- are exactly those of a grid built without the key).
"""
wavenumber_cut_table(mode::Symbol) =
    mode === :none ? Dict{String,Symbol}() :
    mode === :ring_zeros ? Dict{String,Symbol}("default" => :ring_zeros) :
    error("wavenumber_cut_table: $(repr(mode)) is not one of (:none, :ring_zeros)")

_axis_lookup(d::AbstractDict, key, default) = get(d, key, get(d, "default", default))

"""
    axis_treatment(gp) -> Dict{String,NamedTuple}

The resolved axis treatment of every slot of `gp`: `var => (cut = wavenumber_cut, reg =
axis_regularity, bclw = BCL_wavenumber or nothing)` after the `"default"` fallback. Equal for two parameter sets exactly when
their per-wavenumber radial fits are the same: what a restart compares (the archive's B-vectors
are refit under the run's own treatment, so a mismatch would silently change the run).
"""
function axis_treatment(gp)
    out = Dict{String,NamedTuple}()
    for v in keys(gp.vars)
        bw = _axis_lookup(gp.BCL_wavenumber, v, nothing)
        out[v] = (cut = _axis_lookup(gp.wavenumber_cut, v, :none),
                  reg = _axis_lookup(gp.axis_regularity, v, :none),
                  bclw = (bw === nothing || isempty(bw)) ? nothing : bw)
    end
    return out
end

"`true` when any slot of `gp` sets a non-default axis key (`wavenumber_cut`, `axis_regularity`, `BCL_wavenumber`)."
axis_keys_active(gp) = any(t -> t.cut !== :none || t.reg !== :none || t.bclw !== nothing,
                           values(axis_treatment(gp)))

"""
    check_ring_zeros_interface(gp, what) -> nothing

Preflight of `wavenumber_cut = :ring_zeros` on a patch whose RIGHT edge is a nest interface
(an inhomogeneous R3X BC: the child side of a junction). Springsteel constrains wavenumber
k's spline to vanish at the first `k - 1 - patchOffsetL` rings and refuses when those rings
reach the last three cells, whose coefficients carry the interface payload. Under the ragged
truncation (`max_wavenumber = -1`: ring i carries k ≤ i) the highest wavenumber's constrained
rings span the whole patch, so it is refused whenever the patch is a child at its right edge;
a capped `max_wavenumber` K needs `cld(K - 1 - patchOffsetL, mubar) + 3 < num_cells + 1`. The
rule is Springsteel's (`CubicBSpline._point_constrained_factor`), raised here with the model's
names before any grid is built.
"""
function check_ring_zeros_interface(gp, what::AbstractString)
    gp.geometry in AXIS_KEY_GEOMETRIES || return nothing
    cut(v) = _axis_lookup(gp.wavenumber_cut, v, :none) === :ring_zeros
    any(cut, keys(gp.vars)) || return nothing
    inhom(v) = (d = Springsteel._get_spline_bc(gp.BCR, v); haskey(d, "R3X") || haskey(d, "X1"))
    any(v -> cut(v) && inhom(v), keys(gp.vars)) || return nothing
    iDim = gp.num_cells * gp.mubar
    # the largest wavenumber a ring of this patch carries: RL keeps one ring set per slot;
    # RLZ / RLR share one across the slots, built from the last slot's max_wavenumber in
    # `keys(vars)` order (Springsteel's own loop, reproduced)
    caps = if gp.geometry == "RL"
        [_axis_lookup(gp.max_wavenumber, v, -1) for v in keys(gp.vars) if cut(v) && inhom(v)]
    else
        k = get(gp.max_wavenumber, "default", -1)
        for v in keys(gp.vars)
            k = get(gp.max_wavenumber, v, k)
        end
        [k]
    end
    for K in caps
        # a capped ring rule carries at most N_cap/4 - 1 on any ring (Springsteel installs no
        # constraint above the rings' capacity: every ring holds zeros there)
        kcap = min(K < 0 ? iDim + gp.patchOffsetL : min(K, iDim + gp.patchOffsetL),
                   ring_cap_capacity(gp))
        L = clamp(kcap - 1 - gp.patchOffsetL, 0, iDim)
        if cld(L, gp.mubar) + 3 >= gp.num_cells + 1
            trunc = K < 0 ? "the ragged truncation (max_wavenumber = -1: ring i carries k ≤ i)" :
                            "max_wavenumber = $K"
            kok = (gp.num_cells - 3) * gp.mubar + 1 + gp.patchOffsetL
            error("$what: wavenumber_cut = :ring_zeros (numerics.wavenumber_cut in a config) " *
                  "cannot run on this patch: its right edge is a nest interface (R3X), and " *
                  "under $trunc the rings where the highest wavenumber is constrained to " *
                  "vanish ($L of its $iDim) reach the last three cells, whose coefficients " *
                  "carry the interface payload. Cap max_wavenumber" *
                  (kok >= 1 ? " at $kok or less" : " (this patch is too narrow for any cap)") *
                  ", make the axis patch the coarser (parent) side of its junction, or leave " *
                  "wavenumber_cut = :none")
        end
    end
    return nothing
end

@inline has_v(::MCCartesianXZ) = false
@inline has_v(::MCWithV) = true
@inline has_lambda(::MCCylindricalRLR) = true
@inline has_lambda(::MCGeometry) = false

# Where the vertical derivative slots and the z gridpoint column live: 2D grids
# put ∂z/∂zz in slots 4/5 (z is gridpoint column 2); the 3D grids put the second
# horizontal pair in 4/5 (raw azimuthal ∂λ/∂λλ on RLR/SLR, ∂y/∂yy on RRR) and
# ∂z/∂zz in 6/7 (z is gridpoint column 3).
@inline zslot(::Union{MCCartesianXZ, MCAxisymRZ}) = 4
@inline zslot(::Union{MCCylindricalRLR, MCCartesianRRR, MCSphericalSLR}) = 6
@inline zcoord(::Union{MCCartesianXZ, MCAxisymRZ}) = 2
@inline zcoord(::Union{MCCylindricalRLR, MCCartesianRRR, MCSphericalSLR}) = 3

"""
    mc_slot_views(grid, colstart, colend, var, geom) -> (f, f_x, f_xx, f_z, f_zz, f_l, f_ll)

The seven derivative views of one prognostic slot, geometry-mapped: `f_x`/`f_xx` are
the first horizontal pair (∂x on XZ, ∂r on the cylinders), `f_z`/`f_zz` sit at
`zslot(geom)`, and `f_l`/`f_ll` are the raw azimuthal pair (slots 4/5) on the 3D
grid, `nothing` on the 2D grids. The NamedTuple is concrete per trait, so the
kernel specializes cleanly.
"""
@inline function mc_slot_views(grid, colstart::Int64, colend::Int64, var::Int, geom::MCGeometry)
    zs = zslot(geom)
    return (f    = view(grid.physical, colstart:colend, var, 1),
            f_x  = view(grid.physical, colstart:colend, var, 2),
            f_xx = view(grid.physical, colstart:colend, var, 3),
            f_z  = view(grid.physical, colstart:colend, var, zs),
            f_zz = view(grid.physical, colstart:colend, var, zs + 1),
            f_l  = mc_lambda_view(geom, grid, colstart, colend, var, 4),
            f_ll = mc_lambda_view(geom, grid, colstart, colend, var, 5))
end

@inline mc_lambda_view(::MCGeometry, grid, colstart, colend, var, slot) = nothing
@inline mc_lambda_view(::Union{MCCylindricalRLR, MCCartesianRRR, MCSphericalSLR},
                       grid, colstart, colend, var, slot) =
    view(grid.physical, colstart:colend, var, slot)

"""
    mc_v_views(geom, grid, colstart, colend)

Derivative views of the second horizontal wind v (var 10, reference vbar ≡ 0 so the
totals are the perturbation views), or `nothing` on the Cartesian slice.
"""
@inline mc_v_views(::MCCartesianXZ, grid, colstart, colend) = nothing
@inline mc_v_views(geom::MCWithV, grid, colstart, colend) =
    mc_slot_views(grid, colstart, colend, 10, geom)

"""
    mc_metric(geom, model, gridpoints, colstart, colend)

Geometry metric handle passed to the term functions as `r`: `nothing` on the
Cartesian geometries, the radius view (gridpoint column 1) on the cylinders,
and a `(theta, a, Omega)` NamedTuple on the sphere — the colatitude view, the
shallow-atmosphere metric radius `physical_params[:sphere_radius]` (default
Earth, 6.371e6 m), and the rotation rate `physical_params[:Omega]` (default 0;
Earth is 7.292e-5 s⁻¹). The spherical set reads its rotation from `Omega`
(f = 2Ω cosθ), NOT from the f-plane `:f` the cylinders use.
"""
@inline mc_metric(::Union{MCCartesianXZ, MCCartesianRRR}, model, gridpoints, colstart, colend) = nothing
@inline mc_metric(::MCCylinder, model, gridpoints, colstart, colend) =
    view(gridpoints, colstart:colend, 1)
@inline mc_metric(::MCSphericalSLR, model, gridpoints, colstart, colend) =
    (theta = view(gridpoints, colstart:colend, 1),
     a = get(model.physical_params, :sphere_radius, 6.371e6),
     Omega = get(model.physical_params, :Omega, 0.0))

# ── Geometry-specific terms of mc_driver! ─────────────────────────────────────
# Argument convention: scratch destination first, then geom, then the operands.
# `uv`/`wv`/`vv` are the slot-view NamedTuples of u, w, v (vv === nothing on XZ).

"Kinetic energy per unit mass."
@inline function mc_ke!(ke, ::MCCartesianXZ, u, w, vv)
    @. ke = 0.5 * ((u * u) + (w * w))
    return nothing
end
@inline function mc_ke!(ke, ::MCWithV, u, w, vv)
    v = vv.f
    @. ke = 0.5 * ((u * u) + (v * v) + (w * w))
    return nothing
end

"Velocity divergence ∇·v (cylindrical: (1/r)∂(ru)/∂r + (1/r)∂v/∂λ + ∂w/∂z)."
@inline function mc_divergence!(div, ::MCCartesianXZ, u, u_x, w_z, vv, r)
    @. div = u_x + w_z
    return nothing
end
@inline function mc_divergence!(div, ::MCAxisymRZ, u, u_x, w_z, vv, r)
    @. div = u_x + (u / r) + w_z
    return nothing
end
@inline function mc_divergence!(div, ::MCCylindricalRLR, u, u_x, w_z, vv, r)
    v_l = vv.f_l
    @. div = u_x + (u / r) + (v_l / r) + w_z
    return nothing
end

"""
Reference-LINEAR horizontal velocity divergence — the horizontal part of ∇·v
linearized about the resting reference, whose product with the z-only reference
coefficients forms the horizontal acoustic legs of the semi-implicit split
(remainder subtraction and history staging in `mc_driver!`, implicit integration
in `horizontal_si_correct!`; also the divergence load of the exact unsplit 2-D
solve, `exact_si.jl`). XZ: ∂u/∂x. Axisym: the cylindrical radial divergence
∂u/∂r + u/r = (1/r)∂(ru)/∂r — the v/λ azimuthal term is absent because vbar ≡ 0
and the reference has no λ structure. RLR: ∂u/∂r + u/r + (1/r)∂v/∂λ. RRR (the 3-D
box): ∂u/∂x + ∂v/∂y. The sphere (SLR) has no method and errors.
"""
@inline function mc_linear_div!(ldiv, ::MCCartesianXZ, uv, vv, r)
    @. ldiv = uv.f_x
    return nothing
end
@inline function mc_linear_div!(ldiv, ::MCAxisymRZ, uv, vv, r)
    @. ldiv = uv.f_x + (uv.f / r)
    return nothing
end
@inline function mc_linear_div!(ldiv, ::MCCylindricalRLR, uv, vv, r)
    @. ldiv = uv.f_x + (uv.f / r) + (vv.f_l / r)
    return nothing
end
@inline function mc_linear_div!(ldiv, ::MCCartesianRRR, uv, vv, r)
    @. ldiv = uv.f_x + vv.f_l
    return nothing
end
@inline mc_linear_div!(ldiv, geom::MCGeometry, uv, vv, r) =
    error("mc_linear_div! (reference-linear horizontal divergence) is not " *
          "implemented for $(typeof(geom))")

"Scalar advection -v·∇f (the 3D cylinder adds the azimuthal -(v/r)∂f/∂λ)."
@inline function mc_advect!(ADV, ::Union{MCCartesianXZ, MCAxisymRZ}, u, w, vv, r, f_x, f_z, f_l)
    @turbo ADV .= @. (-u * f_x) + (-w * f_z)
    return nothing
end
@inline function mc_advect!(ADV, ::MCCylindricalRLR, u, w, vv, r, f_x, f_z, f_l)
    v = vv.f
    @turbo ADV .= @. (-u * f_x) + (-(v * f_l) / r) + (-w * f_z)
    return nothing
end

"""
Horizontal Laplacian of the dry-exact entropy s_d = C_vd·ln p − C_pd·ln ρ_d by chain
rule on the p/ρ_d derivative slots (see dry_entropy_pd). The cylindrical scalar
Laplacian adds (1/r)∂s/∂r (and (1/r²)∂²s/∂λ² on the 3D grid), each by the same
chain rule.
"""
@inline function mc_sd_lap!(sd_xx, ::MCCartesianXZ, p, rho_d, pv, rdv, r)
    pp_x = pv.f_x; pp_xx = pv.f_xx
    rho_dp_x = rdv.f_x; rho_dp_xx = rdv.f_xx
    @. sd_xx = (Cvd * ((pp_xx / p) - (pp_x * pp_x / (p * p)))) -
               (Cpd * ((rho_dp_xx / rho_d) - (rho_dp_x * rho_dp_x / (rho_d * rho_d))))
    return nothing
end
@inline function mc_sd_lap!(sd_xx, ::MCAxisymRZ, p, rho_d, pv, rdv, r)
    pp_x = pv.f_x; pp_xx = pv.f_xx
    rho_dp_x = rdv.f_x; rho_dp_xx = rdv.f_xx
    @. sd_xx = (Cvd * ((pp_xx / p) - (pp_x * pp_x / (p * p)))) -
               (Cpd * ((rho_dp_xx / rho_d) - (rho_dp_x * rho_dp_x / (rho_d * rho_d)))) +
               (((Cvd * (pp_x / p)) - (Cpd * (rho_dp_x / rho_d))) / r)
    return nothing
end
@inline function mc_sd_lap!(sd_xx, ::MCCylindricalRLR, p, rho_d, pv, rdv, r)
    pp_x = pv.f_x; pp_xx = pv.f_xx; pp_l = pv.f_l; pp_ll = pv.f_ll
    rho_dp_x = rdv.f_x; rho_dp_xx = rdv.f_xx; rho_dp_l = rdv.f_l; rho_dp_ll = rdv.f_ll
    @. sd_xx = (Cvd * ((pp_xx / p) - (pp_x * pp_x / (p * p)))) -
               (Cpd * ((rho_dp_xx / rho_d) - (rho_dp_x * rho_dp_x / (rho_d * rho_d)))) +
               (((Cvd * (pp_x / p)) - (Cpd * (rho_dp_x / rho_d))) / r) +
               (((Cvd * ((pp_ll / p) - (pp_l * pp_l / (p * p)))) -
                 (Cpd * ((rho_dp_ll / rho_d) - (rho_dp_l * rho_dp_l / (rho_d * rho_d))))) /
                (r * r))
    return nothing
end

"""
Horizontal frictional resolved-KE tendency ρ_t·K_h·(u·Lu + v·Lv + w·Lw) added to
E_t (see the FRIC_KE comment in mc_driver!). The cylindrical operators are the SAME
vector-Laplacian components as mc_u_kdiff!/mc_v_kdiff!/mc_w_kdiff! — E_t must follow
the resolved KE with identical operators or the energy budget drifts.
"""
@inline function mc_fric_ke!(FRIC_KE, ::MCCartesianXZ, rho_t, Khdiff, uv, wv, vv, r)
    u = uv.f; u_xx = uv.f_xx
    w = wv.f; w_xx = wv.f_xx
    @. FRIC_KE = rho_t * Khdiff * ((u * u_xx) + (w * w_xx))
    return nothing
end
@inline function mc_fric_ke!(FRIC_KE, ::MCAxisymRZ, rho_t, Khdiff, uv, wv, vv, r)
    u = uv.f; u_x = uv.f_x; u_xx = uv.f_xx
    w = wv.f; w_x = wv.f_x; w_xx = wv.f_xx
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx
    @. FRIC_KE = rho_t * Khdiff *
        ((u * ((u_x / r) + u_xx - (u / (r * r)))) +
         (v * ((v_x / r) + v_xx - (v / (r * r)))) +
         (w * ((w_x / r) + w_xx)))
    return nothing
end
@inline function mc_fric_ke!(FRIC_KE, ::MCCylindricalRLR, rho_t, Khdiff, uv, wv, vv, r)
    u = uv.f; u_x = uv.f_x; u_xx = uv.f_xx; u_l = uv.f_l; u_ll = uv.f_ll
    w = wv.f; w_x = wv.f_x; w_xx = wv.f_xx; w_ll = wv.f_ll
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx; v_l = vv.f_l; v_ll = vv.f_ll
    @. FRIC_KE = rho_t * Khdiff *
        ((u * ((u_x / r) + u_xx - (u / (r * r)) + (u_ll / (r * r)) - ((2.0 * v_l) / (r * r)))) +
         (v * ((v_x / r) + v_xx - (v / (r * r)) + (v_ll / (r * r)) + ((2.0 * u_l) / (r * r)))) +
         (w * ((w_x / r) + w_xx + (w_ll / (r * r)))))
    return nothing
end

"u-momentum (radial) forcing: PGF plus the cylindrical Coriolis + curvature (f + v/r)·v."
@inline function mc_u_forcing!(FORCING, ::MCCartesianXZ, pp_x, rho_t, vv, r, fcor)
    @turbo FORCING .= @. -pp_x / rho_t
    return nothing
end
@inline function mc_u_forcing!(FORCING, ::MCCylinder, pp_x, rho_t, vv, r, fcor)
    v = vv.f
    @turbo FORCING .= @. (-pp_x / rho_t) + ((fcor + (v / r)) * v)
    return nothing
end

"""
Horizontal momentum diffusion of u: bare ∂xx on the slice, the r-component of the
cylindrical vector Laplacian on the cylinders (Batchelor 1967 / Shapiro 1983
curvature corrections, as in the shallow-water sets).
"""
@inline function mc_u_kdiff!(KDIFF, ::MCCartesianXZ, Khdiff, uv, vv, r)
    u_xx = uv.f_xx
    @turbo KDIFF .= @. Khdiff * u_xx
    return nothing
end
@inline function mc_u_kdiff!(KDIFF, ::MCAxisymRZ, Khdiff, uv, vv, r)
    u = uv.f; u_x = uv.f_x; u_xx = uv.f_xx
    @turbo KDIFF .= @. Khdiff * ((u_x / r) + u_xx - (u / (r * r)))
    return nothing
end
@inline function mc_u_kdiff!(KDIFF, ::MCCylindricalRLR, Khdiff, uv, vv, r)
    u = uv.f; u_x = uv.f_x; u_xx = uv.f_xx; u_ll = uv.f_ll
    v_l = vv.f_l
    @turbo KDIFF .= @. Khdiff * ((u_x / r) + u_xx - (u / (r * r)) +
                                 (u_ll / (r * r)) - ((2.0 * v_l) / (r * r)))
    return nothing
end

"Horizontal momentum diffusion of w (scalar Laplacian — w has no curvature terms)."
@inline function mc_w_kdiff!(KDIFF, ::MCCartesianXZ, Khdiff, wv, r)
    w_xx = wv.f_xx
    @turbo KDIFF .= @. Khdiff * w_xx
    return nothing
end
@inline function mc_w_kdiff!(KDIFF, ::MCAxisymRZ, Khdiff, wv, r)
    w_x = wv.f_x; w_xx = wv.f_xx
    @turbo KDIFF .= @. Khdiff * ((w_x / r) + w_xx)
    return nothing
end
@inline function mc_w_kdiff!(KDIFF, ::MCCylindricalRLR, Khdiff, wv, r)
    w_x = wv.f_x; w_xx = wv.f_xx; w_ll = wv.f_ll
    @turbo KDIFF .= @. Khdiff * ((w_x / r) + w_xx + (w_ll / (r * r)))
    return nothing
end

"E_t flux/pressure-work forcing (the 3D cylinder adds the azimuthal -(v/r)∂p'/∂λ work)."
@inline function mc_et_work!(FORCING, ::Union{MCCartesianXZ, MCAxisymRZ},
                             E_t, p, div, u, pp_x, w, p_z, E_sed_z, pv, vv, r)
    @turbo FORCING .= @. (-(E_t + p) * div) - (u * pp_x) - (w * p_z) - E_sed_z
    return nothing
end
@inline function mc_et_work!(FORCING, ::MCCylindricalRLR,
                             E_t, p, div, u, pp_x, w, p_z, E_sed_z, pv, vv, r)
    v = vv.f; pp_l = pv.f_l
    @turbo FORCING .= @. (-(E_t + p) * div) - (u * pp_x) - ((v * pp_l) / r) -
                         (w * p_z) - E_sed_z
    return nothing
end

"""
Smagorinsky-type horizontal eddy viscosity from the HORIZONTAL-PLANE strain tensor,
`K = max(Ls² √(2 S_ij S_ij), K_min)`, i, j over the horizontal plane only — the same
closure as Twoway_PV_mixing (shallowWaterModels.jl). The cylindrical strain components
are `S_rr = ∂u/∂r`, `S_λλ = (1/r)∂v/∂λ + u/r`, `S_rλ = ½((1/r)∂u/∂λ + ∂v/∂r − v/r)`.

On the XZ slice the horizontal plane has ONE direction, so the tensor has one component,
`S_xx = ∂u/∂x`, and `2 S_ij S_ij = 2 (∂u/∂x)²`: `K = max(Ls² √2 |∂u/∂x|, K_min)`. This is
the axisymmetric closure with the curvature (`u/r`) and rotation (`v`) terms gone, which is
what the slice is. Nothing else in the 2-D deformation belongs here: `∂w/∂x` and `∂u/∂z`
are the vertical shear, which the boundary-layer scheme owns on this anisotropic grid
(Δz ≪ Δx — a horizontal K built from them would mix horizontally at the rate set by
vertical shear), and `∂w/∂z = −∂u/∂x` to the anelastic order of the slice, so adding the
`S_zz` term would count the same convergence twice.

`Ls` arrives already resolved (absolute, or `C_s·Δx` per patch, `C_s·√(Δx Δy)` on the box: `smagorinsky_length`); this
function does not know which.
"""
@inline function mc_smag_k!(K, ::MCCartesianXZ, uv, vv, r, Ls, K_min)
    u_x = uv.f_x
    # sqrt(2 S_xx S_xx), written as the tensor norm rather than as sqrt(2)*abs(u_x) so the
    # three geometries read as one closure term for term.
    @. K = max(Ls * Ls * sqrt(2.0 * (u_x * u_x)), K_min)
    return nothing
end
@inline function mc_smag_k!(K, ::MCAxisymRZ, uv, vv, r, Ls, K_min)
    u = uv.f; u_x = uv.f_x
    v = vv.f; v_x = vv.f_x
    @. K = max(Ls * Ls * sqrt(2.0 * ((u_x * u_x) + ((u / r) * (u / r)) +
                                     (2.0 * (0.5 * (v_x - (v / r)))^2))), K_min)
    return nothing
end
@inline function mc_smag_k!(K, ::MCCylindricalRLR, uv, vv, r, Ls, K_min)
    u = uv.f; u_x = uv.f_x; u_l = uv.f_l
    v = vv.f; v_x = vv.f_x; v_l = vv.f_l
    @. K = max(Ls * Ls * sqrt(2.0 * ((u_x * u_x) +
                                     (((v_l / r) + (u / r))^2) +
                                     (2.0 * (0.5 * (((u_l / r) + v_x) - (v / r)))^2))),
               K_min)
    return nothing
end
# The 3-D box: the RLR closure with every 1/r term gone and the raw azimuthal
# derivative replaced by ∂/∂y (slots 4/5 hold the full ∂y/∂yy): S_xx = ∂u/∂x,
# S_yy = ∂v/∂y, S_xy = ½(∂u/∂y + ∂v/∂x). A y-invariant state with v = 0 reduces it to
# the XZ closure term for term.
@inline function mc_smag_k!(K, ::MCCartesianRRR, uv, vv, r, Ls, K_min)
    u_x = uv.f_x; u_y = uv.f_l
    v_x = vv.f_x; v_y = vv.f_l
    @. K = max(Ls * Ls * sqrt(2.0 * ((u_x * u_x) +
                                     (v_y * v_y) +
                                     (2.0 * (0.5 * (u_y + v_x))^2))),
               K_min)
    return nothing
end
mc_smag_k!(K, geom::MCGeometry, uv, vv, r, Ls, K_min) =
    error("Smagorinsky horizontal diffusion is implemented for the XZ slice, the " *
          "cylindrical geometries (axisym, RLR) and the 3-D box (RRR); got $(typeof(geom))")

"""
Tangential (v) momentum tendency, slot 10 — explicit-only (no impdot; vertical
diffusion is handled by diffusion_timestep_mc like u/w). Advection, azimuthal PGF
(3D only; pbar has no λ-dependence), Coriolis + curvature -u(f + v/r), and the
λ-component of the cylindrical vector Laplacian. Reuses the S.ADV/FORCING/KDIFF
accumulators after slot 9, like every other slot.
"""
@inline mc_v_tendency!(expdot, ::MCCartesianXZ, colstart, colend, S,
                       u, w, uv, vv, pv, rho_t, r, fcor, Khdiff) = nothing
@inline function mc_v_tendency!(expdot, ::MCAxisymRZ, colstart, colend, S,
                                u, w, uv, vv, pv, rho_t, r, fcor, Khdiff)
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx; v_z = vv.f_z
    ADV = S.ADV
    FORCING = S.FORCING
    KDIFF = S.KDIFF
    @turbo ADV .= @. (-u * v_x) + (-w * v_z)
    @turbo FORCING .= @. -u * (fcor + (v / r))
    @turbo KDIFF .= @. Khdiff * ((v_x / r) + v_xx - (v / (r * r)))
    @turbo expdot[colstart:colend, 10] .= @. ADV + FORCING + KDIFF
    return nothing
end
@inline function mc_v_tendency!(expdot, ::MCCylindricalRLR, colstart, colend, S,
                                u, w, uv, vv, pv, rho_t, r, fcor, Khdiff)
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx; v_z = vv.f_z; v_l = vv.f_l; v_ll = vv.f_ll
    u_l = uv.f_l
    pp_l = pv.f_l
    ADV = S.ADV
    FORCING = S.FORCING
    KDIFF = S.KDIFF
    @turbo ADV .= @. (-u * v_x) + (-(v * v_l) / r) + (-w * v_z)
    @turbo FORCING .= @. (-(pp_l / r) / rho_t) + (-u * (fcor + (v / r)))
    @turbo KDIFF .= @. Khdiff * ((v_x / r) + v_xx - (v / (r * r)) +
                                 (v_ll / (r * r)) + ((2.0 * u_l) / (r * r)))
    @turbo expdot[colstart:colend, 10] .= @. ADV + FORCING + KDIFF
    return nothing
end

"""
Rayleigh sponge (momentum-only, see the comment at the call site in mc_driver!):
u, w (and v on the cylinders) relax toward the resting base with coefficient ray(z),
and E_t follows the resolved KE down exactly (dE = 2·ρ_t·ray·ke, with ke already
including v on the cylinders so the invariant holds unchanged). Toward the initial
wind profile instead of rest (options[:sponge_wind_target]): `mc_sponge_target!`,
src/sponge_wind.jl.
"""
@inline function mc_sponge!(expdot, ::MCCartesianXZ, colstart, alpha, z_damp, z,
                            u, w, vv, rho_t, ke)
    if alpha > 0.0
        z_top = z[end]
        @inbounds for i in eachindex(z)
            ray = Rayleigh_damping(alpha, z[i], z_damp, z_top)
            j = colstart + i - 1
            expdot[j,4] += ray * u[i]
            expdot[j,5] += ray * w[i]
            expdot[j,6] += 2.0 * rho_t[i] * ray * ke[i]
        end
    end
    return nothing
end
@inline function mc_sponge!(expdot, ::MCWithV, colstart, alpha, z_damp, z,
                            u, w, vv, rho_t, ke)
    if alpha > 0.0
        v = vv.f
        z_top = z[end]
        @inbounds for i in eachindex(z)
            ray = Rayleigh_damping(alpha, z[i], z_damp, z_top)
            j = colstart + i - 1
            expdot[j,4] += ray * u[i]
            expdot[j,5] += ray * w[i]
            expdot[j,10] += ray * v[i]
            expdot[j,6] += 2.0 * rho_t[i] * ray * ke[i]
        end
    end
    return nothing
end

"""
Reference-linear azimuthal-PGF staging for the v leg under the exact unsplit
acoustic SI (RLR only): (i) cancel the reference-linear azimuthal PGF
−(1/(ρ̄_t r))∂λ p′ out of v's AB3 remainder so the patch-level solve integrates it
IMPLICITLY (the azimuthal acoustic mode — the leg whose elimination produces the
+n²/r² operator term, exact_si_rlr.jl); and (ii) stage the FRESH AI2* explicit
history level `L_v = −(1/(ρ̄_t r))∂λ p′` into hacdot[:,10], so v carries the same
explicit acoustic history the pressure azimuthal-divergence leg does (LDIV's
v_l/r term) — the SYMMETRIC AI2* treatment of the two halves of the azimuthal
acoustic (without it the p leg has a history and v does not: unstable). Called
AFTER `mc_v_tendency!` sets expdot[:,10]. No-op on every geometry whose v carries
no azimuthal PGF (axisym: vbar ≡ 0 and no λ; XZ: no v).
"""
@inline mc_stage_v_acoustic!(expdot, ::MCGeometry, colstart, colend, pv, rho_tbar, r) = nothing
@inline function mc_stage_v_acoustic!(expdot, ::MCCylindricalRLR, colstart, colend, pv, rho_tbar, r)
    pp_l = pv.f_l
    @. expdot[colstart:colend, 10] += (pp_l / r) / rho_tbar
    return nothing
end

"Explicit vertical-diffusion staging of v (AI2* history channel), slot 10."
@inline mc_v_diffdot!(diffdot, ::MCCartesianXZ, colstart, colend, Kvdiff, vv) = nothing
@inline function mc_v_diffdot!(diffdot, ::MCWithV, colstart, colend, Kvdiff, vv)
    v_zz = vv.f_zz
    @turbo diffdot[colstart:colend, 10] .= @. Kvdiff * v_zz
    return nothing
end

# ── 3D Cartesian (RRR) term methods ───────────────────────────────────────────
# Slots 4/5 hold the full ∂y/∂yy (no metric factor), v is the y-wind, rotation is
# a plain f-plane (+f v, -f u; no curvature), and every Laplacian is the flat
# ∂xx + ∂yy. The `r` argument is `nothing` and never read.

@inline function mc_divergence!(div, ::MCCartesianRRR, u, u_x, w_z, vv, r)
    v_y = vv.f_l
    @. div = u_x + v_y + w_z
    return nothing
end

@inline function mc_advect!(ADV, ::MCCartesianRRR, u, w, vv, r, f_x, f_z, f_l)
    v = vv.f
    @turbo ADV .= @. (-u * f_x) + (-v * f_l) + (-w * f_z)
    return nothing
end

@inline function mc_sd_lap!(sd_xx, ::MCCartesianRRR, p, rho_d, pv, rdv, r)
    pp_x = pv.f_x; pp_xx = pv.f_xx; pp_y = pv.f_l; pp_yy = pv.f_ll
    rho_dp_x = rdv.f_x; rho_dp_xx = rdv.f_xx; rho_dp_y = rdv.f_l; rho_dp_yy = rdv.f_ll
    @. sd_xx = (Cvd * ((pp_xx / p) - (pp_x * pp_x / (p * p)))) -
               (Cpd * ((rho_dp_xx / rho_d) - (rho_dp_x * rho_dp_x / (rho_d * rho_d)))) +
               (Cvd * ((pp_yy / p) - (pp_y * pp_y / (p * p)))) -
               (Cpd * ((rho_dp_yy / rho_d) - (rho_dp_y * rho_dp_y / (rho_d * rho_d))))
    return nothing
end

@inline function mc_fric_ke!(FRIC_KE, ::MCCartesianRRR, rho_t, Khdiff, uv, wv, vv, r)
    u = uv.f; u_xx = uv.f_xx; u_yy = uv.f_ll
    w = wv.f; w_xx = wv.f_xx; w_yy = wv.f_ll
    v = vv.f; v_xx = vv.f_xx; v_yy = vv.f_ll
    @. FRIC_KE = rho_t * Khdiff *
        ((u * (u_xx + u_yy)) + (v * (v_xx + v_yy)) + (w * (w_xx + w_yy)))
    return nothing
end

@inline function mc_u_forcing!(FORCING, ::MCCartesianRRR, pp_x, rho_t, vv, r, fcor)
    v = vv.f
    @turbo FORCING .= @. (-pp_x / rho_t) + (fcor * v)
    return nothing
end

@inline function mc_u_kdiff!(KDIFF, ::MCCartesianRRR, Khdiff, uv, vv, r)
    u_xx = uv.f_xx; u_yy = uv.f_ll
    @turbo KDIFF .= @. Khdiff * (u_xx + u_yy)
    return nothing
end

@inline function mc_w_kdiff!(KDIFF, ::MCCartesianRRR, Khdiff, wv, r)
    w_xx = wv.f_xx; w_yy = wv.f_ll
    @turbo KDIFF .= @. Khdiff * (w_xx + w_yy)
    return nothing
end

@inline function mc_et_work!(FORCING, ::MCCartesianRRR,
                             E_t, p, div, u, pp_x, w, p_z, E_sed_z, pv, vv, r)
    v = vv.f; pp_y = pv.f_l
    @turbo FORCING .= @. (-(E_t + p) * div) - (u * pp_x) - (v * pp_y) -
                         (w * p_z) - E_sed_z
    return nothing
end

@inline function mc_v_tendency!(expdot, ::MCCartesianRRR, colstart, colend, S,
                                u, w, uv, vv, pv, rho_t, r, fcor, Khdiff)
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx; v_z = vv.f_z; v_y = vv.f_l; v_yy = vv.f_ll
    pp_y = pv.f_l
    ADV = S.ADV
    FORCING = S.FORCING
    KDIFF = S.KDIFF
    @turbo ADV .= @. (-u * v_x) + (-v * v_y) + (-w * v_z)
    @turbo FORCING .= @. (-pp_y / rho_t) + (-fcor * u)
    @turbo KDIFF .= @. Khdiff * (v_xx + v_yy)
    @turbo expdot[colstart:colend, 10] .= @. ADV + FORCING + KDIFF
    return nothing
end

# ── 3D spherical (SLR) term methods ───────────────────────────────────────────
# Shallow-atmosphere spherical shell: gridpoint column 1 is the colatitude θ, the
# transforms return raw ∂θ/∂λ, and the metric handle `r` is (theta, a, Omega).
# Physical gradients are ∂θ/a and ∂λ/(a sinθ); the curvature terms are the
# spherical analogs of the cylindrical ones with 1/r → cotθ/a, and rotation is
# the full latitude-dependent Coriolis f = 2Ω cosθ. Plain `@.` throughout (the
# broadcasts carry sin/cos of the colatitude view).

@inline function mc_divergence!(div, ::MCSphericalSLR, u, u_x, w_z, vv, r)
    theta = r.theta; a = r.a
    v_l = vv.f_l
    @. div = ((u_x + (u * (cos(theta) / sin(theta)))) / a) +
             (v_l / (a * sin(theta))) + w_z
    return nothing
end

@inline function mc_advect!(ADV, ::MCSphericalSLR, u, w, vv, r, f_x, f_z, f_l)
    theta = r.theta; a = r.a
    v = vv.f
    @. ADV = (-(u * f_x) / a) + (-(v * f_l) / (a * sin(theta))) + (-w * f_z)
    return nothing
end

@inline function mc_sd_lap!(sd_xx, ::MCSphericalSLR, p, rho_d, pv, rdv, r)
    theta = r.theta; a = r.a
    pp_x = pv.f_x; pp_xx = pv.f_xx; pp_l = pv.f_l; pp_ll = pv.f_ll
    rho_dp_x = rdv.f_x; rho_dp_xx = rdv.f_xx; rho_dp_l = rdv.f_l; rho_dp_ll = rdv.f_ll
    @. sd_xx = (((Cvd * ((pp_xx / p) - (pp_x * pp_x / (p * p)))) -
                 (Cpd * ((rho_dp_xx / rho_d) - (rho_dp_x * rho_dp_x / (rho_d * rho_d)))) +
                 (((Cvd * (pp_x / p)) - (Cpd * (rho_dp_x / rho_d))) *
                  (cos(theta) / sin(theta)))) / (a * a)) +
               (((Cvd * ((pp_ll / p) - (pp_l * pp_l / (p * p)))) -
                 (Cpd * ((rho_dp_ll / rho_d) - (rho_dp_l * rho_dp_l / (rho_d * rho_d))))) /
                (a * a * sin(theta) * sin(theta)))
    return nothing
end

@inline function mc_fric_ke!(FRIC_KE, ::MCSphericalSLR, rho_t, Khdiff, uv, wv, vv, r)
    theta = r.theta; a = r.a
    u = uv.f; u_x = uv.f_x; u_xx = uv.f_xx; u_l = uv.f_l; u_ll = uv.f_ll
    w = wv.f; w_x = wv.f_x; w_xx = wv.f_xx; w_ll = wv.f_ll
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx; v_l = vv.f_l; v_ll = vv.f_ll
    @. FRIC_KE = rho_t * Khdiff *
        ((u * (((u_xx + (u_x * (cos(theta) / sin(theta)))) / (a * a)) +
               ((u_ll - u - (2.0 * cos(theta) * v_l)) /
                (a * a * sin(theta) * sin(theta))))) +
         (v * (((v_xx + (v_x * (cos(theta) / sin(theta)))) / (a * a)) +
               ((v_ll - v + (2.0 * cos(theta) * u_l)) /
                (a * a * sin(theta) * sin(theta))))) +
         (w * (((w_xx + (w_x * (cos(theta) / sin(theta)))) / (a * a)) +
               (w_ll / (a * a * sin(theta) * sin(theta))))))
    return nothing
end

@inline function mc_u_forcing!(FORCING, ::MCSphericalSLR, pp_x, rho_t, vv, r, fcor)
    theta = r.theta; a = r.a; Omega = r.Omega
    v = vv.f
    @. FORCING = (-pp_x / (a * rho_t)) +
                 ((((2.0 * Omega) * cos(theta)) +
                   ((v * cos(theta)) / (a * sin(theta)))) * v)
    return nothing
end

@inline function mc_u_kdiff!(KDIFF, ::MCSphericalSLR, Khdiff, uv, vv, r)
    theta = r.theta; a = r.a
    u = uv.f; u_x = uv.f_x; u_xx = uv.f_xx; u_ll = uv.f_ll
    v_l = vv.f_l
    @. KDIFF = Khdiff * (((u_xx + (u_x * (cos(theta) / sin(theta)))) / (a * a)) +
                         ((u_ll - u - (2.0 * cos(theta) * v_l)) /
                          (a * a * sin(theta) * sin(theta))))
    return nothing
end

@inline function mc_w_kdiff!(KDIFF, ::MCSphericalSLR, Khdiff, wv, r)
    theta = r.theta; a = r.a
    w_x = wv.f_x; w_xx = wv.f_xx; w_ll = wv.f_ll
    @. KDIFF = Khdiff * (((w_xx + (w_x * (cos(theta) / sin(theta)))) / (a * a)) +
                         (w_ll / (a * a * sin(theta) * sin(theta))))
    return nothing
end

@inline function mc_et_work!(FORCING, ::MCSphericalSLR,
                             E_t, p, div, u, pp_x, w, p_z, E_sed_z, pv, vv, r)
    theta = r.theta; a = r.a
    v = vv.f; pp_l = pv.f_l
    @. FORCING = (-(E_t + p) * div) - ((u * pp_x) / a) -
                 ((v * pp_l) / (a * sin(theta))) - (w * p_z) - E_sed_z
    return nothing
end

@inline function mc_v_tendency!(expdot, ::MCSphericalSLR, colstart, colend, S,
                                u, w, uv, vv, pv, rho_t, r, fcor, Khdiff)
    theta = r.theta; a = r.a; Omega = r.Omega
    v = vv.f; v_x = vv.f_x; v_xx = vv.f_xx; v_z = vv.f_z; v_l = vv.f_l; v_ll = vv.f_ll
    u_l = uv.f_l
    pp_l = pv.f_l
    ADV = S.ADV
    FORCING = S.FORCING
    KDIFF = S.KDIFF
    @. ADV = (-(u * v_x) / a) + (-(v * v_l) / (a * sin(theta))) + (-w * v_z)
    @. FORCING = (-(pp_l / (a * sin(theta))) / rho_t) +
                 (-u * (((2.0 * Omega) * cos(theta)) +
                        ((v * cos(theta)) / (a * sin(theta)))))
    @. KDIFF = Khdiff * (((v_xx + (v_x * (cos(theta) / sin(theta)))) / (a * a)) +
                         ((v_ll - v + (2.0 * cos(theta) * u_l)) /
                          (a * a * sin(theta) * sin(theta))))
    @turbo expdot[colstart:colend, 10] .= @. ADV + FORCING + KDIFF
    return nothing
end

# ── Tangential-wind machinery for diffusion_timestep_mc ───────────────────────

"View of the tangential-wind slot of var_np1 (name-keyed), or nothing on the slice."
@inline mc_v_np1_view(::MCCartesianXZ, vnp1, colstart, colend, vars) = nothing
@inline mc_v_np1_view(::MCWithV, vnp1, colstart, colend, vars) =
    view(vnp1, colstart:colend, vars["v"])

"Star-state copy of v (mutated by the solve below, so a copy — not a view), or nothing."
@inline mc_v_star!(::MCCartesianXZ, S, v_v) = nothing
@inline function mc_v_star!(::MCWithV, S, v_v)
    v_star = S.df_v_star
    copyto!(v_star, v_v)
    return v_star
end

"Star-state kinetic energy (v included on the cylinders)."
@inline function mc_ke_star!(ke_star, ::MCCartesianXZ, u_star, w_star, v_star)
    @. ke_star = 0.5 * ((u_star * u_star) + (w_star * w_star))
    return nothing
end
@inline function mc_ke_star!(ke_star, ::MCWithV, u_star, w_star, v_star)
    @. ke_star = 0.5 * ((u_star * u_star) + (v_star * v_star) + (w_star * w_star))
    return nothing
end

"""
Implicit vertical momentum diffusion of v (AM2/AI2* staging + Helmholtz solve on
the `mats.v` factorization), mirroring the u/w solves of diffusion_timestep_mc.
Returns the diffused column (S.df_v_np1), or nothing on the Cartesian slice.
"""
@inline mc_v_diffusion_solve!(::MCCartesianXZ, S, mtile, col, mats, ts, t,
                              colstart, colend, v_star) = nothing
@inline function mc_v_diffusion_solve!(::MCWithV, S, mtile, col, mats, ts, t,
                                       colstart, colend, v_star)
    v_index = mtile.model.grid_params.vars["v"]
    vdot_n = view(mtile.diffdot_n, colstart:colend, v_index)
    vdot_nm1 = view(mtile.diffdot_nm1, colstart:colend, v_index)
    v_nstar = S.df_v_nstar
    if (t == 1)
        @. v_nstar = v_star + (ts * 0.5 * vdot_n)
    else
        @. v_nstar = v_star - (ts * vdot_n) + (ts * 0.75 * vdot_nm1)
    end
    vdot_nm1 .= vdot_n

    h_v = (t == 1) ? mats.v_first : mats.v
    v_np1 = S.df_v_np1
    _vertical_solve!(col, h_v, v_nstar, mtile)
    copyto!(v_np1, Itransform!(col))
    return v_np1
end

"Post-solve resolved-KE increment (v included on the cylinders)."
@inline function mc_dke!(dke, ::MCCartesianXZ, u_np1, w_np1, u_star, w_star, v_np1, v_star)
    @. dke = 0.5 * (((u_np1 * u_np1) + (w_np1 * w_np1)) -
                    ((u_star * u_star) + (w_star * w_star)))
    return nothing
end
@inline function mc_dke!(dke, ::MCWithV, u_np1, w_np1, u_star, w_star, v_np1, v_star)
    @. dke = 0.5 * (((u_np1 * u_np1) + (v_np1 * v_np1) + (w_np1 * w_np1)) -
                    ((u_star * u_star) + (v_star * v_star) + (w_star * w_star)))
    return nothing
end

"Write the diffused v back to var_np1 (no-op on the slice)."
@inline mc_assign_v!(::MCCartesianXZ, v_v, v_np1) = nothing
@inline function mc_assign_v!(::MCWithV, v_v, v_np1)
    v_v .= v_np1
    return nothing
end
