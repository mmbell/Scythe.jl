# ── Horizontal mixing in WEAK (integrated-by-parts) form, applied in spectral space ──────────
#
# The spline horizontal mixing legs of `mc_driver!` evaluate `K ∇²φ` pointwise at the mish and
# hand it to the AB3 multistep. With a variable `K` (Smagorinsky) that is not a flux divergence:
# the domain integral of the mixed quantity moves by `−∫ ∇K·∇φ` (test_horizontal_mixing_budget.jl
# measured −8e-2 of the gross for the vapor and −0.30 for the heat). This file holds the
# replacement for the spline legs (variable K first, constant K since Stage CK), the WEAK FORM
# of the flux divergence on the Galerkin
# B-vector the per-step refit is built from:
#
#     b_i  +=  Δt · ( − Σ_q W_q ∂_x B_i(x_q) F_x(x_q)  −  Σ_q W_q ∂_y B_i(x_q) F_y(x_q) )
#
# with `F = K ∂φ` the pointwise flux at the mish points of state n (on the cylinder the fit
# weight carries the radius, `W_q = Δr w_q r_q`, Springsteel's `weight = :radial`, so the same
# sum is the weak form of (1/r)∂r(r F)), tensored with the unchanged vertical B-sum. The
# Galerkin solve that follows (the patch A-solve, BC fold and `l_q` filter included) then
# reproduces the flux divergence, and `Σ_i b_i = 0` exactly wherever the constant is in the
# BC-reduced test space (periodic, Neumann R1T1, R0, R1T2 — every scalar wall the model uses),
# so the domain integral of the mixed slot is conserved to rounding for ANY `K`. No boundary
# term is needed: the scalars' walls are zero-gradient, so the flux vanishes there.
#
# WHERE AND WHEN. Scythe never transforms a tendency: the column step advances the state
# pointwise (AB3 + the vertical semi-implicit solve + the implicit vertical diffusion) into
# `var_np1`, and `calcTendency` fits it (`spectralTransform!`, the B-sum). The weak increment is
# added to the tile's B-vector right THERE, after the fit and before the halo extraction, so it
# rides the existing tile exchange (the halo rows of a tile's B-vector are partial integrals that
# the patch sums) and every path that calls `calcTendency` (single patch, nested, the exact-SI
# phase B) gets it. The time level is FORWARD EULER from state n (the author's decision): no
# spectral history and no restart arrays — the fluxes are recomputed by the columns every step.
#
# The energy and pressure partners. Water carries its energy into `E_t` as a second weak flux,
# `F_E = Σ_k e_k α_k F_k` (`e_v = C_vv T + geo`, `e_l = C_pv T − L_v + geo`, `e_i = C_pv T − L_s
# + geo`, `geo = ke + g z`: the MYNN carry, `_mynn_nu_legs!`), so `∫E_t` is conserved to rounding
# as well. The pressure and `Q_ss` partners are WEAK too (2026-12-09): `δp = γ δE_t + Σ_k a_k δν_k
# + Σ_k q_k δρ_k` is what keeps the equation-of-state temperature and the energy retrieval
# together, each term the weak form of `coefficient × divergence`, `−Σ W (B_i c)′ F`, from first
# derivatives only, the recovered densities' `δρ_k` through the recovered-density flux
# `K ∂ρ_k` (zero where `:bhyp` clips); `Q_ss` the linearization of `ρ_v − ρ_vs(T, p)`
# (`_hmix_weak_fill!`, where they are derived). Their derivative fluxes go to `PFx`/`PFy` (the
# derivative B-sum), their coefficient-gradient parts to `P` (the value B-sum).
#
# THE HEAT LEG (Stage C, `Khdiff_heat < 0`) rides the same channel: its energy flux is the moist
# entropy flux at FIXED COMPOSITION, `F_E = (K/Pr_t)(ρ_d C_vt T_x − (p/ρ_d) ρ_d,x)`, added to the
# `E_t` field's flux (weak). Its `p`/`Q_ss` partners `γ ∇·F_E`, `β ∇·F_E` are weak as well,
# `−Σ W (B_i γ)′ F_E`, from first derivatives only (`_hmix_weak_heat_fill!`, where the identities
# are derived). It moves no latent energy: that is the water leg's.
#
# THE MOMENTUM LEG (Stage 2, the Smagorinsky scheme itself) mixes the velocity components in
# DENSITY-WEIGHTED weak form, `−Σ W (B_i/ρ)′ ρ K ∂φ` (the momentum `∫ρ u` conserved to rounding
# where `ρ` is in the component's space), the cylinder's tangential wind in the
# angular-momentum form `−Σ W (B_i/ψ)′ ρ r² K ∂r(v/r)` (`ψ` the spline of `ρ r`), and returns the
# kinetic energy it removes as DIRECT dissipative heating of p and Q_ss with E_t untouched
# (`_hmix_weak_mom_fill!`, where the forms are derived). Its fluxes are `MFx`/`MFy`/`MV`. On
# the cylinders and the RRR box (since 2026-12-24) the horizontal stress is the deviatoric `2ρK D`
# (on the slice, u_x its only strain, that is `ρK u_x`; on RLR u's radial row tested against B/ρ, v's
# angular-momentum row against B/ψ, ψ the Greville spline of ρ r built by the tile pre-pass
# `hmix_weak_prepass!`).
#
# Every leg takes this path on the RiRk slice / cylinder and the RRR box: the Smagorinsky
# scheme (momentum) and its sentinels (`Khdiff_water < 0`, `Khdiff_heat < 0`), and since Stage
# CK (2026-12) a CONSTANT K as well (`Khdiff > 0` without the scheme, `Khdiff_heat > 0`,
# `Khdiff_water > 0`), with the same flux forms, partners, density weighting and direct
# dissipative heating, K simply constant (`kwc`, `khc`, `kmc`). THE RLR CYLINDER (2026-12, kind
# 4) takes every leg through a ring Fourier channel (`_hm_bsum_rlr!`: the test functions are
# spline(r) × Fourier(λ) × spline(z), the azimuthal flux F_λ tested against (1/r)∂λ); see "The
# RLR cylinder" below. A Chebyshev vertical (the RZ grid, slice or cylinder; Stage R3) takes
# every leg too, its vertical projection the column's own Chebyshev transform (`_hm_cheb_bmatrix`).
# Each leg is ONE forward-Euler application per step, explicit: `_hmix_weak_guard` refuses a
# step above `HMIX_EULER_LIMIT` (the largest of K/Sc_t, K/Pr_t and the momentum's K, variable
# or constant).
#
using SparseArrays

# A LEAF in the include order (before semiimplicit.jl, because `ModelTile` carries the state
# concretely); the functions it calls from moist_compressible.jl resolve at call time.

"""
    HMixWeak

The tile's weak-form horizontal mixing state. Mutable so it crosses into `mc_driver!`'s
`@noinline` helper as ONE pointer (the `mc_water_mixing!` compile-cost rule). Inactive and
empty (`EMPTY_HMIX_WEAK`) unless a mixing leg (variable or constant K) runs on a supported grid.

- `water`: the water leg is weak (`Khdiff_water ≠ 0` on RiRk/RRR: the Smagorinsky sentinel or
  a constant).
- `heat`: the heat leg is weak (`Khdiff_heat ≠ 0` on RiRk/RRR, `:Khdiff` its default; the
  sentinel or a constant; `_hmix_weak_heat_fill!`).
- `kind`: 1 the Cartesian slice, 2 the axisymmetric cylinder, 3 the RRR box, 4 the RLR
  cylinder (whose second direction is λ: `Fy`, `PFy`, `MFy` hold the PHYSICAL azimuthal
  component, the raw ∂λ layer over r).
- `slots`, `alpha`, `ecls`, `tr`, `mu`, `ref`: per mixed field (the water slots in order, then
  `E_t` last): the slot, the anchor weight (0 for numbers and habit moments), the energy class
  (0 none, 1 vapor, 2 liquid, 3 ice), the slot's transform and width, and its reference
  column (1 the vapor's `ν̄_v`, 2 the cloud's `ν̄_c`, 0 none).
- `Fx`, `Fy`: the pointwise fluxes of state n, `(npts, nf)` (`Fy` only on the box).
- `P`: the partners' coefficient-gradient parts, applied with the VALUE B-sum (`Si ⊗ Sj ⊗
  Sk`), `(npts, 2)`: column 1 the pressure, 2 `Q_ss` (the water leg's (2)/(3) of
  `_hmix_weak_fill!`; the heat leg adds `−(γ_x F_E,x + γ_y F_E,y)` and `β`'s).
- `PFx`, `PFy`: the partners' weak fluxes, applied with the DERIVATIVE B-sum like a field's
  flux, `(npts, 2)`: pressure and `Q_ss` (the water leg's `PF_p`, `PF_Q`; the heat leg adds
  `γ F_E`, `β F_E`, `γ = D/C_t`, `β = −(ρ_vs,T/D + ρ_vs,p) γ`, `_hm_ct`; `PFy` on the box
  only). Per-step work: restart scratch.
- `valpha`: the vapor's anchor weight (1 untransformed, 2 transformed).
- `cslots`, `calpha`, `ccap`, `ctr`, `cmu`, `cref`: the spline-carried condensate MASS slots
  (cloud, rain, the three ice masses; not the FV/DG ones), their anchor weight, heat capacity
  (`C_l`, `C_i`), transform, width and reference column — the composition part of the heat
  capacity's gradient in `γ_x` (`_hm_pcoef`).
- `kfac`, `kdx2`, `klim`, `dt`, `where`: the explicit-stability guard (`_hmix_weak_guard`):
  the largest `1/Pr_t`, `1/Sc_t`, 1 of the VARIABLE-K legs that run (0 when every leg is
  constant), `1/Δx² (+ 1/Δy²)`, the limit `HMIX_EULER_LIMIT`, the step and the patch's
  description for the error.
- `kwc`, `khc`, `kmc`: the CONSTANT diffusivity of the water, heat and momentum legs (Stage CK;
  `Khdiff_water`, `Khdiff_heat`, `Khdiff` when > 0, the momentum's only without the Smagorinsky
  scheme), 0.0 where the leg is off or takes the Smagorinsky `K_smag`. A fill reads `K = kc`
  where `kc > 0` and the column's `K_smag` otherwise; the guard counts the largest.
- `mom`, `nm`, `mslot`, `mtyp`: the momentum leg (`_hmix_weak_mom_fill!`): its components'
  slots (u, w on the slice; u, v, w on the cylinders and the box) and their form (1 the
  density-weighted Laplacian (the slice's u, w's row everywhere); 2 the cylinder's radial wind, the deviatoric stress's radial row
  (wavenumber 0 of 4, since 2026-12-10; the vector Laplacian's r-component before); 3 the
  cylinder's tangential wind, the angular-momentum form; 4 and 5 the RLR cylinder's u and v,
  the deviatoric stress's radial row and its angular-momentum row; 6 and 7 the box's u and v,
  its x and y rows, since 2026-12-24 (1 before, `rrr_momentum_laplacian`)).
- `MFx`, `MFy`, `MV`: the momentum fluxes of state n, `(npts, nm)`: the derivative B-sum's
  (`MFy` on the box) and the value B-sum's. Per-step work: restart scratch.
- `rslots`, `ralpha`, `rref`: the density the momentum leg weights with, `ρ_d + Σ α_k ν_k` over
  the spline water-mass slots (the derived anchor without an FV/DG condensate).
- `hx`, `x0`, `mubar`: the tile's horizontal cell width, origin and quadrature points per cell
  (the cylinder's local spline of `ρ r`).
- `ready`: the columns filled this step's fluxes (cleared by the apply).
"""
mutable struct HMixWeak
    const active::Bool
    const water::Bool
    const heat::Bool
    const kind::Int
    const iDim::Int; const jDim::Int; const kDim::Int
    const b_iDim::Int; const b_jDim::Int; const b_kDim::Int
    const nf::Int
    const slots::Vector{Int}
    const alpha::Vector{Float64}
    const ecls::Vector{Int}
    const tr::Vector{Symbol}
    const mu::Vector{Float64}
    const ref::Vector{Int}
    const nu_vbar::Vector{Float64}
    const nu_cbar::Vector{Float64}
    const iv::Int                       # the v slot (0 = none)
    const irv::Int                      # the vapor slot (its gradient enters T_x)
    const ip::Int; const ird::Int; const iu::Int; const iw::Int   # p, ρ_d, u, w (by name)
    const iqss::Int                     # Q_ss (the partner's target)
    const vtr::Symbol; const vmu::Float64
    const Fx::Matrix{Float64}
    const Fy::Matrix{Float64}
    const P::Matrix{Float64}
    const PFx::Matrix{Float64}
    const PFy::Matrix{Float64}
    # The B-sum operators of this tile: value and first-derivative basis, quadrature-weighted
    # (`_wq`, so the radial weight is included on the cylinder), `(b_dim, mish_dim)`.
    const Sk::SparseMatrixCSC{Float64,Int}
    const Si::SparseMatrixCSC{Float64,Int}
    const Sid::SparseMatrixCSC{Float64,Int}
    const Sj::SparseMatrixCSC{Float64,Int}
    const Sjd::SparseMatrixCSC{Float64,Int}
    const T1::Array{Float64,3}          # (b_kDim, jDim, iDim) work
    const T2::Array{Float64,3}          # (b_kDim, b_jDim, iDim) work
    const valpha::Float64               # the vapor's anchor weight (1 :none, 2 transformed)
    const cslots::Vector{Int}
    const calpha::Vector{Float64}
    const ccap::Vector{Float64}
    const ctr::Vector{Symbol}
    const cmu::Vector{Float64}
    const cref::Vector{Int}
    const kfac::Float64
    const kdx2::Float64
    const klim::Float64
    const dt::Float64
    const where::String
    # the momentum leg (Stage 2, `_hmix_weak_mom_fill!`)
    const mom::Bool
    const nm::Int
    const mslot::Vector{Int}            # the component slots
    const mtyp::Vector{Int}             # 1 density-weighted Laplacian, 2 the cylinder's u, 3 its v, 4/5 RLR's, 6/7 the box's
    const MFx::Matrix{Float64}
    const MFy::Matrix{Float64}
    const MV::Matrix{Float64}
    const rslots::Vector{Int}           # the density's spline water-mass slots
    const ralpha::Vector{Float64}
    const rref::Vector{Int}
    const hx::Float64                   # the tile's horizontal cell width, origin and mubar
    const x0::Float64
    const mubar::Int
    # CONSTANT K (Stage CK): each leg's constant diffusivity, 0.0 where the leg is off or its K
    # is the Smagorinsky `K_smag` (variable)
    const kwc::Float64                  # water (`Khdiff_water > 0`, already K/Sc_t)
    const khc::Float64                  # heat (`Khdiff_heat > 0`, already K/Pr_t)
    const kmc::Float64                  # momentum (`Khdiff > 0` without the Smagorinsky scheme)
    # THE RLR CYLINDER (kind 4): the azimuthal (ring Fourier) channel of the apply
    # (`_hm_bsum_rlr!`). Empty on every other kind.
    const Sir::SparseMatrixCSC{Float64,Int}           # W_q B_i(r_q)/r_q (the azimuthal flux's)
    const rings::Vector{Springsteel.Fourier.Fourier1D} # the tile's own ring of each radius
    const rnpts::Vector{Int}            # N_q points on ring q (4 + 4 r_i, or the ring cap)
    const rkmax::Vector{Int}            # the wavenumbers ring q carries, k ≤ rkmax[q]
    const nwn::Int                      # the tile's wavenumber blocks (iDim + patchOffsetL)
    const RT::Matrix{Float64}           # (b_kDim, max N_q) work: one ring's z B-sums
    # the RLR MOMENTUM leg (kind 4): ψ, the Greville spline of ρ r in v's space, from the tile
    # pre-pass (`hmix_weak_prepass!`, `_hm_rlr_psi!`), and the guard's momentum factor
    const PSI::Matrix{Float64}          # (npts, 3): ψ′, ∂_r ψ′, ∂_λ ψ′ (raw) of the slots' density
    const gre::Vector{Float64}          # the Greville abscissae ξ_m of the tile's radial basis
    const RB::Matrix{Float64}           # (max N_q, b_kDim) work: one ring's values per z mode
    const RS::Vector{Float64}           # (iDim) work: one radial evaluation
    const mfac::Float64                 # momentum Λ / scalar Λ (the guard; 1.0 but on the cylinders, measured on the box)
    ready::Bool
    psi_ok::Bool                        # the pre-pass filled `PSI` for this step (RLR momentum)
end

const _HM_E0 = spzeros(Float64, 0, 0)

"The inactive weak-mixing state every other configuration carries."
const EMPTY_HMIX_WEAK = HMixWeak(false, false, false, 0, 0, 0, 0, 0, 0, 0, 0, Int[], Float64[], Int[],
                                 Symbol[], Float64[], Int[], Float64[], Float64[], 0, 0, 0, 0, 0, 0, 0, :none, 0.0,
                                 zeros(0, 0), zeros(0, 0), zeros(0, 2), zeros(0, 2), zeros(0, 2), _HM_E0, _HM_E0,
                                 _HM_E0, _HM_E0, _HM_E0, zeros(0, 0, 0), zeros(0, 0, 0),
                                 0.0, Int[], Float64[], Float64[], Symbol[], Float64[], Int[],
                                 0.0, 0.0, 0.0,
                                 0.0, "", false, 0, Int[], Int[], zeros(0, 0), zeros(0, 0),
                                 zeros(0, 0), Int[], Float64[], Int[], 0.0, 0.0, 0, 0.0, 0.0, 0.0,
                                 _HM_E0, Springsteel.Fourier.Fourier1D[], Int[], Int[], 0,
                                 zeros(0, 0), zeros(0, 3), Float64[], zeros(0, 0), Float64[], 1.0,
                                 false, false)

"""
    hmix_weak_bmatrix(sp, d) -> SparseMatrixCSC

The quadrature-weighted B-sum operator of one spline, `S[m, q] = W_q ∂^d B_m(x_q)`
(`W_q = _wq(sp, w_q, x_q)`, the radius included under `weight = :radial`), `(num_cells + 3,
mish)`. `d = 0` is Springsteel's own `_sb_matrix` (the projection the fit uses); `d = 1` the
derivative basis of the weak form.
"""
function hmix_weak_bmatrix(sp, d::Int)
    CB = Springsteel.CubicBSpline
    qpts, qwts = CB._quadrature_rule(sp.mubar, sp.quadrature)
    Mdim = sp.num_cells + 3
    rows = Int[]; cols = Int[]; vals = Float64[]
    for mi in 1:Mdim
        m = mi - 2
        for mc in 0:(sp.num_cells - 1)
            ((mc < (m - 2)) || (mc > (m + 1))) && continue
            for mu in 1:sp.mubar
                i = mu + (sp.mubar * mc)
                x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                v = CB._wq(sp, qwts[mu], x) * CB.basis(sp, m, x, d)
                if v != 0.0
                    push!(rows, mi); push!(cols, i); push!(vals, v)
                end
            end
        end
    end
    return sparse(rows, cols, vals, Mdim, sp.num_cells * sp.mubar)
end

"""
    hmix_weak_kind(model, tile) -> Int

Which weak-form geometry `model` runs on `tile`: 1 the Cartesian slice and 2 the axisymmetric
cylinder (both on the RiRk grid), 3 the RRR box, 4 the RLR cylinder (2026-12), 0 where the weak
form is not available (every other set) and the strong form is kept. The slice and the
axisymmetric cylinder take kinds 1 and 2 on the B-spline (RiRk) and the Chebyshev (RZ) vertical alike.
"""
function hmix_weak_kind(model, tile)
    es = model.equation_set
    if tile isa RiRk_Grid || tile isa RZ_Grid
        es == "moist_compressible_XZ" && return 1
        es == "moist_compressible_axisym" && return 2
    elseif tile isa RRR_Grid
        es == "moist_compressible_RRR" && return 3
    elseif tile isa RLR_Grid
        es == "moist_compressible_RLR" && return 4
    end
    return 0
end

"""
    hmix_weak_water_on(model) -> Bool

The water leg runs on the weak path: `physical_params[:Khdiff_water] ≠ 0`, the Smagorinsky
sentinel (`< 0`, `K_smag/Sc_t`) or a constant diffusivity (`> 0`, already `K/Sc_t`; Stage CK).
"""
hmix_weak_water_on(model) = get(model.physical_params, :Khdiff_water, 0.0) != 0.0

"""
    hmix_heat_k(model) -> Float64

The heat diffusivity parameter as the driver reads it (`_mc_driver_params`):
`physical_params[:Khdiff_heat]`, defaulting to the momentum's `:Khdiff`. `< 0` is the
Smagorinsky sentinel (`K_smag/Pr_t`), `> 0` a constant, `0` off.
"""
hmix_heat_k(model) = get(model.physical_params, :Khdiff_heat,
                         get(model.physical_params, :Khdiff, 0.0))

"""
    hmix_weak_heat_on(model) -> Bool

The heat leg runs on the weak path: `hmix_heat_k(model) ≠ 0`, the Smagorinsky sentinel or a
constant (Stage CK).
"""
hmix_weak_heat_on(model) = hmix_heat_k(model) != 0.0

"""
    hmix_weak_mom_on(model) -> Bool

The momentum leg runs on the weak path: the Smagorinsky scheme is on (`smagorinsky_length >
0`: `:Ls > 0`, or `:C_s > 0`), or a constant `:Khdiff > 0` (Stage CK; the scheme, when on,
replaces it, as in the strong legs).
"""
hmix_weak_mom_on(model) = smagorinsky_length(model) > 0.0 ||
                          get(model.physical_params, :Khdiff, 0.0) > 0.0

"""
    HMIX_EULER_LIMIT

The explicit (forward-Euler) stability limit of the weak spline diffusion, `K Δt Σ_d 1/Δ_d² ≤
HMIX_EULER_LIMIT`, with `Δ_d` the spline cell width in each horizontal direction (the box adds
x and y: the eigenvalues of a separable operator add). MEASURED (2026-12) as the spectral radius
of the weak operator after the patch solve, 1-D, constant K: 0.200 periodic and walled
(R1T1), 0.1894 (24, 48, 96 cells) and 0.1867 (8 cells) on the cylinder (`weight = :radial`), all
with the `l_q` filter OFF; the filter only raises it (0.50 / 0.45 at `l_q` 1.75, 0.65 / 0.58 at
2.0, Cartesian / cylinder). 0.18 is the filter-off bound with margin for every geometry, so it
holds for any `l_q` a patch applies without reading it.

ON THE RLR CYLINDER the azimuthal term is not separable from the radial one near the axis, so
`Σ_d 1/Δ_d²` is replaced by `Λ/10`, `Λ` the spectral radius of the filter-off weak scalar
operator per unit K computed for the tile at setup over every wavenumber (`_hm_rlr_lambda`; 10
is the 1-D Cartesian `Λ Δx²` the 0.200 above was measured as, so the margin is the same).
Measured: `Λ Δr² = 28.4` on an axis patch (wavenumber 1 at the innermost ring; the limit is
then `K Δt/Δr² ≤ 0.063`, 2.8× tighter than the axisymmetric set's), 15.3 with
`axis_regularity`, 17.0 on an outer nest patch.
"""
const HMIX_EULER_LIMIT = 0.18

"""
    mc_hmix_weak(model, tile, eb, fvw) -> HMixWeak

Setup path. The tile's weak-mixing state, or `EMPTY_HMIX_WEAK` (no leg on, or a grid without
the weak form). Each leg's K is the Smagorinsky `K_smag` (sentinel/scheme) or a constant
(`kwc`, `khc`, `kmc`; Stage CK). With the heat leg alone the only field is `E_t`. The water leg mixes the vapor
and, when they are spline-carried (not `fvw` slots), the cloud, rain, rain number and the twelve
ice slots — every slot the strong leg mixed except `Q_ss`, which takes the chain-rule partner
instead. `eb` (the tile's `EnergyBudget`) supplies the transforms and reference columns.
"""
function mc_hmix_weak(model, tile, eb, fvw)
    uses_pressure_reference(model.equation_set) || return EMPTY_HMIX_WEAK
    water = hmix_weak_water_on(model)
    heat = hmix_weak_heat_on(model)
    kind = hmix_weak_kind(model, tile)
    kind == 0 && return EMPTY_HMIX_WEAK
    mom = hmix_weak_mom_on(model)
    (water || heat || mom) || return EMPTY_HMIX_WEAK
    isempty(eb.nu_vbar) && return EMPTY_HMIX_WEAK
    IS = mc_slots(model)
    V = model.grid_params.vars
    fvs = fvw.active ? fvw.slots : Int[]
    slots = Int[]; alpha = Float64[]; ecls = Int[]; tr = Symbol[]; mu = Float64[]; ref = Int[]
    add!(s, a, e, t, m, rf) = (s in fvs) ||
        (push!(slots, s); push!(alpha, a); push!(ecls, e); push!(tr, t); push!(mu, m); push!(ref, rf))
    al(t) = t === :none ? 1.0 : 2.0
    if water
        add!(IS.rho_v, al(eb.vtr), 1, eb.vtr, eb.vmu, 1)
        add!(mc_slot(V, "rho_c"), al(eb.ctr), 2, eb.ctr, eb.cmu, 2)
        add!(mc_slot(V, "rho_r"), al(eb.rtr), 2, eb.rtr, eb.rmu, 0)
        IS.n_r > 0 && add!(IS.n_r, 0.0, 0, :none, 0.0, 0)
        if IS.i1_q > 0
            for (q, n, a, c) in ((IS.i1_q, IS.i1_n, IS.i1_a, IS.i1_c), (IS.i2_q, IS.i2_n, IS.i2_a, IS.i2_c),
                                 (IS.i3_q, IS.i3_n, IS.i3_a, IS.i3_c))
                add!(q, al(eb.itr), 3, eb.itr, eb.imu, 0)
                add!(n, 0.0, 0, :none, 0.0, 0); add!(a, 0.0, 0, :none, 0.0, 0)
                add!(c, 0.0, 0, :none, 0.0, 0)
            end
        end
    end
    # The heat leg's composition gradient: the spline-carried condensate MASSES (an FV/DG
    # slot has no spline derivative; see `_hmix_weak_heat_fill!` for what that drops)
    cslots = Int[]; calpha = Float64[]; ccap = Float64[]; ctr = Symbol[]; cmu = Float64[]
    cref = Int[]
    cadd!(s, c, t, m, rf) = (s > 0 && !(s in fvs)) &&
        (push!(cslots, s); push!(calpha, al(t)); push!(ccap, c); push!(ctr, t); push!(cmu, m);
         push!(cref, rf))
    if heat || water
        haskey(V, "rho_c") && cadd!(mc_slot(V, "rho_c"), Cl, eb.ctr, eb.cmu, 2)
        haskey(V, "rho_r") && cadd!(mc_slot(V, "rho_r"), Cl, eb.rtr, eb.rmu, 0)
        if IS.i1_q > 0
            for q in (IS.i1_q, IS.i2_q, IS.i3_q)
                cadd!(q, Ci, eb.itr, eb.imu, 0)
            end
        end
    end
    # the momentum leg: its components and the density's spline water-mass members (the
    # derived anchor's, `water_anchor_set`, less the FV/DG ones)
    mslot = Int[]; mtyp = Int[]
    rslots = Int[]; ralpha = Float64[]; rref = Int[]
    if mom
        if kind == 1
            append!(mslot, (V["u"], V["w"])); append!(mtyp, (1, 1))
        elseif kind == 2
            append!(mslot, (V["u"], V["v"], V["w"])); append!(mtyp, (2, 3, 1))
        elseif kind == 4
            # RLR: the deviatoric stress's radial row (4), the angular-momentum form of v (5)
            append!(mslot, (V["u"], V["v"], V["w"])); append!(mtyp, (4, 5, 1))
        elseif rrr_momentum_laplacian(model)
            append!(mslot, (V["u"], V["v"], V["w"])); append!(mtyp, (1, 1, 1))
        else
            # RRR: the deviatoric stress's x row (6) and y row (7)
            append!(mslot, (V["u"], V["v"], V["w"])); append!(mtyp, (6, 7, 1))
        end
        radd!(s, a, rf) = (s > 0 && !(s in fvs)) && (push!(rslots, s); push!(ralpha, a); push!(rref, rf))
        radd!(IS.rho_v, al(eb.vtr), 1)
        haskey(V, "rho_c") && radd!(mc_slot(V, "rho_c"), al(eb.ctr), 2)
        haskey(V, "rho_r") && radd!(mc_slot(V, "rho_r"), al(eb.rtr), 0)
        if IS.i1_q > 0
            for q in (IS.i1_q, IS.i2_q, IS.i3_q)
                radd!(q, al(eb.itr), 0)
            end
        end
    end
    nm = length(mslot)
    # E_t last: the energy flux
    push!(slots, V["E_t"]); push!(alpha, 0.0); push!(ecls, 0); push!(tr, :none); push!(mu, 0.0); push!(ref, 0)
    nf = length(slots)
    gp = tile.params
    npts = size(tile.physical, 1)
    if kind == 3
        isp = tile.ibasis.data[1, 1, 1].params; jsp = tile.jbasis.data[1, 1, 1].params
        ksp = tile.kbasis.data[1, 1, 1]
        Sj = hmix_weak_bmatrix(jsp, 0); Sjd = hmix_weak_bmatrix(jsp, 1)
        jDim = gp.jDim; b_jDim = gp.b_jDim
    elseif kind == 4
        # the RLR cylinder: radial splines (wavenumber 0's; every wavenumber's B-sum is the
        # same operator, only the solve's BC differs) and the rings of the tile
        isp = tile.ibasis.data[1, 1].params
        ksp = tile.kbasis.data[1]
        Sj = _HM_E0; Sjd = _HM_E0
        jDim = 1; b_jDim = 1
    else
        isp = tile.ibasis.data[1, 1].params
        ksp = tile.kbasis.data[1]
        Sj = _HM_E0; Sjd = _HM_E0
        jDim = 1; b_jDim = 1
    end
    Si = hmix_weak_bmatrix(isp, 0); Sid = hmix_weak_bmatrix(isp, 1)
    # the vertical projection of one column: the spline B-sum, or on a CHEBYSHEV vertical (the
    # RZ grid) its forward transform (`_hm_cheb_bmatrix`)
    Sk = ksp isa Springsteel.CubicBSpline.Spline1D ? SparseMatrixCSC{Float64,Int}(ksp._sb_matrix) :
         _hm_cheb_bmatrix(ksp)
    iDim = gp.iDim; kDim = gp.kDim; b_iDim = gp.b_iDim; b_kDim = gp.b_kDim
    size(Si) == (b_iDim, iDim) || error("mc_hmix_weak: the i B-sum is $(size(Si)), the tile's " *
                                        "spectral layout ($(b_iDim), $(iDim))")
    size(Sk) == (b_kDim, kDim) || error("mc_hmix_weak: the k B-sum is $(size(Sk)), not " *
                                        "($(b_kDim), $(kDim))")
    nu_vbar = copy(eb.nu_vbar)
    nu_cbar = copy(eb.nu_cbar)
    iv = haskey(V, "v") ? V["v"] : 0
    # each leg's CONSTANT K (Stage CK; 0.0 = off or the Smagorinsky K_smag), and the stability
    # guard: the largest diffusivity factor of the VARIABLE-K legs that run, and the inverse
    # squared cell widths (x, and y on the box)
    pp = model.physical_params
    kwc = water ? max(get(pp, :Khdiff_water, 0.0), 0.0) : 0.0
    khc = heat ? max(hmix_heat_k(model), 0.0) : 0.0
    kmc = (mom && !(smagorinsky_length(model) > 0.0)) ? get(pp, :Khdiff, 0.0) : 0.0
    kdx2 = 1.0 / (isp.DX * isp.DX)
    mg = model.grid_params
    where = "the patch i ∈ [$(mg.iMin), $(mg.iMax)] m (Δx = $(isp.DX) m)"
    if kind == 3
        kdx2 += 1.0 / (jsp.DX * jsp.DX)
        where *= ", j ∈ [$(mg.jMin), $(mg.jMax)] m (Δy = $(jsp.DX) m)"
    end
    # the RLR cylinder's ring channel and its guard: the measured spectral radius Λ of the weak
    # operator per unit K (azimuthal term included, every wavenumber with its own solve), as
    # the 1-D Cartesian equivalent Λ/10 (`_hm_rlr_lambda`)
    Sir = _HM_E0
    rings = Springsteel.Fourier.Fourier1D[]; rnpts = Int[]; rkmax = Int[]; nwn = 0
    RT = zeros(0, 0)
    PSI = zeros(0, 3); gre = Float64[]; RB = zeros(0, 0); RS = Float64[]
    mfac = 1.0
    if kind == 4
        rq = tile.ibasis.data[1, 1].mishPoints
        Sir = Si * spdiagm(0 => 1.0 ./ rq)
        rings = [tile.jbasis.data[q, 1] for q in 1:iDim]
        rnpts = [rg.params.yDim for rg in rings]
        rkmax = [rg.params.kmax for rg in rings]
        nwn = iDim + gp.patchOffsetL
        sum(rnpts) * kDim == npts || error("mc_hmix_weak: the RLR rings hold $(sum(rnpts)) " *
                                           "columns, the tile $(div(npts, kDim))")
        size(tile.spectral, 1) == b_kDim * b_iDim * (1 + 2 * nwn) ||
            error("mc_hmix_weak: the RLR spectral layout is not b_kDim × (1 + 2·$(nwn)) × b_iDim")
        RT = zeros(b_kDim, maximum(rnpts))
        lam = _hm_rlr_lambda(tile, V["E_t"], Si, Sid)
        kdx2 = lam / 10.0
        where *= " (RLR: the weak operator's spectral radius Λ = $(lam * isp.DX^2)/Δr² with " *
                 "the azimuthal term, the guard reads Λ/10 as Σ1/Δ²)"
        if mom
            PSI = zeros(npts, 3)
            gre = [isp.xmin + ((mi - 2) * isp.DX) for mi in 1:b_iDim]
            RB = zeros(maximum(rnpts), b_kDim); RS = zeros(iDim)
            lmom = _hm_rlr_lambda_mom(tile, V["u"], V["v"], Si, Sid)
            mfac = max(lmom / lam, 1.0)
            where *= "; the momentum leg's deviatoric stress Λ_m = $(mfac)·Λ"
        end
    elseif kind == 2 && mom
        # the axisymmetric cylinder's momentum rows (the deviatoric u row, the angular-momentum
        # v row) against the scalar's, both measured on this tile (`_hm_cyl_lambda_mom`)
        mfac = max(_hm_cyl_lambda_mom(tile, V["u"], V["v"], Si, Sid) /
                   _hm_cyl_lambda(tile, V["E_t"], Sid), 1.0)
        where *= " (the momentum leg's u/v rows: Λ_m = $(mfac)·Λ of the scalar)"
    elseif kind == 3 && mom && !rrr_momentum_laplacian(model)
        # the box's deviatoric rows (they couple u and v) against the scalar's Laplacian
        mfac = max(_hm_box_lambda_mom(tile, V["u"], V["v"], Si, Sid, Sj, Sjd) /
                   _hm_box_lambda(tile, V["E_t"], Sid, Sjd), 1.0)
        mfac > 1.0 && (where *= " (the momentum leg's u/v rows: Λ_m = $(mfac)·Λ of the scalar)")
    end
    kfac = max((water && kwc == 0.0) ? 1.0 / get(pp, :Sc_t, 1.0) : 0.0,
               (heat && khc == 0.0) ? 1.0 / get(pp, :Pr_t, 1.0) : 0.0,
               (mom && kmc == 0.0) ? mfac : 0.0)
    return HMixWeak(true, water, heat, kind, iDim, jDim, kDim, b_iDim, b_jDim, b_kDim, nf, slots,
                    alpha, ecls, tr, mu, ref, nu_vbar, nu_cbar, iv, IS.rho_v, V["p"], V["rho_d"], V["u"], V["w"], V["Q_ss"], eb.vtr, eb.vmu,
                    zeros(npts, nf), kind >= 3 ? zeros(npts, nf) : zeros(0, 0),
                    zeros(npts, 2), zeros(npts, 2), kind >= 3 ? zeros(npts, 2) : zeros(0, 2),
                    Sk, Si, Sid, Sj, Sjd,
                    zeros(b_kDim, jDim, iDim), zeros(b_kDim, b_jDim, iDim),
                    al(eb.vtr), cslots, calpha, ccap, ctr, cmu, cref, kfac, kdx2, HMIX_EULER_LIMIT, Float64(model.ts),
                    where, mom, nm, mslot, mtyp, zeros(npts, nm),
                    kind >= 3 ? zeros(npts, nm) : zeros(0, 0), zeros(npts, nm), rslots, ralpha,
                    rref, isp.DX, isp.xmin, isp.mubar, kwc, khc, kmc,
                    Sir, rings, rnpts, rkmax, nwn, RT, PSI, gre, RB, RS, mfac, false, false)
end

"""
    _hm_cheb_bmatrix(col) -> SparseMatrixCSC

Setup path. The vertical projection of a CHEBYSHEV column (the RZ grid) as a matrix, `(bDim,
zDim)`: column `z` is Springsteel's own forward transform (`CBtransform`: the scaled DCT and the
column's filter/truncation) of the unit vector at Gauss–Lobatto point `z`, so `Sk F` is exactly
what `spectralTransform!` puts in the spectral array for a column of values `F`. The weak apply
then adds the horizontal weak divergence per Chebyshev mode; the vertical stays collocation.

CONSERVATION. Every mode's radial B-vector increment sums to zero against the constant (the
radial telescoping), so each mode's radial integral is unchanged by the solve, and so is every
linear combination of modes the vertical BC correction (`CAtransform`'s `γ`) forms: the
domain integral of a mixed slot is conserved to rounding at every level, as on the spline
vertical. A DENSITY-weighted integral (the momentum) is conserved only to the vertical filter:
its pointwise telescoping needs `Σ_m T_m(z_j) C_mk = δ_jk` (interpolation), which the
Eresman filter (`exp(−36 (m/N)^36)`) or a truncation breaks for the top modes.
"""
function _hm_cheb_bmatrix(col)
    n = length(col.mishPoints)
    M = zeros(length(col.b), n)
    e = zeros(n)
    for z in 1:n
        fill!(e, 0.0); e[z] = 1.0
        M[:, z] .= Springsteel.Chebyshev.CBtransform(col, e)
    end
    return sparse(M)
end

"""
    _hm_rlr_lambda(tile, v, Si, Sid) -> Λ [1/m²]

Setup path. The forward-Euler bound of the weak SCALAR diffusion on an RLR tile: the largest
spectral radius, per unit K, of the weak operator after the solve, over every azimuthal
wavenumber `k` the tile carries,

    b ↦ −[ Σ_{q∈R_k} W_q B_i′(r_q) a_r(r_q) + k² Σ_{q∈R_k} (W_q/r_q²) B_i(r_q) a(r_q) ],
    a = SA_k(b),

`SA_k` wavenumber k's own radial solve (its BCs, `ring_zeros` and axis regularity included) with
the `l_q` filter OFF (the most restrictive; the filter only lowers it), `R_k` the rings that
carry `k`. With a variable K ≤ K_max (in r and λ) the operator is bounded by K_max times this
one (the weak form is a sum of K-weighted PSD terms, Loewner), so `K_max Δt Λ ≤ 2` is
sufficient. MEASURED (tools/hydrometeor_transport_proto/rlr_weak_stability.jl, 2026-12):
`Λ Δr² = 28.4` on an axis patch (wavenumber 1 at the innermost ring binds; 10.7 for k = 0, the
axisymmetric value), 15.3 with `axis_regularity` (k = 1 then vanishes at the axis), 17.0 on an
outer nest patch (the high wavenumbers of the outer rings, `k/r ≤ 3/Δr`). Built from variable
`v`'s splines (a scalar slot).
"""
function _hm_rlr_lambda(tile, v::Int, Si, Sid)
    CB = Springsteel.CubicBSpline
    isp = tile.ibasis.data[1, v]
    rq = isp.mishPoints
    nq = length(rq); nb = size(Si, 1)
    kq = [tile.jbasis.data[q, 1].params.kmax for q in 1:nq]
    lam = 0.0
    A = zeros(nb, nb); f = zeros(nq); fr = zeros(nq)
    for k in 0:maximum(kq)
        sp = (k == 0 ? isp : Springsteel._wn_spline(tile.ibasis, 2, v, k)).params
        spl = CB.Spline1D(CB.SplineParameters(; (fn => (fn === :l_q ? 0.0 : getfield(sp, fn))
                                                  for fn in fieldnames(CB.SplineParameters))...))
        for j in 1:nb
            spl.b .= 0.0; spl.b[j] = 1.0
            CB.SAtransform!(spl)
            CB.SItransform(spl, f); CB.SIxtransform(spl, fr)
            for q in 1:nq
                c = kq[q] >= k
                fr[q] = c ? fr[q] : 0.0
                f[q] = c ? (k * k) * f[q] / (rq[q] * rq[q]) : 0.0
            end
            A[:, j] .= .-(Sid * fr) .- (Si * f)
        end
        lam = max(lam, maximum(abs, eigvals(A)))
    end
    return lam
end

"""
    _hm_rlr_lambda_mom(tile, iu, iv, Si, Sid) -> Λ_m [1/m²]

Setup path. `_hm_rlr_lambda` for the RLR MOMENTUM leg (constant ρ and K): the deviatoric
stress couples u and v, wavenumber by wavenumber. With `u = U(r) cos kλ`, `v = V(r) sin kλ` (the
other parity mirrors it), `d1 = U′ − U/r − k V/r`, `d2 = −k U/r + V′ − V/r` (the strain's
`D1 = d1 cos kλ`, `D2 = d2 sin kλ`) and `ψ = ρ r` exactly,

    b_u,i = −Σ W [B_i′ K d1 − k (B_i/r) K d2 − (B_i/r) K d1],
    b_v,i = −Σ W [B_i′ K d2 − k (B_i/r) K d1 − (B_i/r) K d2],

U and V from the u and v slots' own wavenumber-k solves (filter off), on the rings carrying k;
`Λ_m` the largest spectral radius of the 2 × 2 block operator over k. MEASURED
(tools/hydrometeor_transport_proto/rlr_weak_mom_stability.jl, 2026-12; Λ_m Δr²/Λ Δr²): 48.3/28.4
on an axis patch with the default axis rules (u, v Dirichlet on every wavenumber; k = 2 binds),
22.5/17.0 on an outer nest patch, 107.7/15.3 under `axis_regularity` (wavenumber 1's u and v
each keep a free axis value, so a component pair with U(0) ≠ −V(0), which no regular field has,
carries a strain ~1/r at the innermost ring: the factor 7 is the regularity table's, which
constrains the components one by one). Every eigenvalue is ≤ 0 (dissipative).
"""
function _hm_rlr_lambda_mom(tile, iu::Int, iv::Int, Si, Sid)
    CB = Springsteel.CubicBSpline
    rq = tile.ibasis.data[1, iu].mishPoints
    nq = length(rq); nb = size(Si, 1)
    kq = [tile.jbasis.data[q, 1].params.kmax for q in 1:nq]
    function off(v, k)
        sp = (k == 0 ? tile.ibasis.data[1, v] : Springsteel._wn_spline(tile.ibasis, 2, v, k)).params
        return CB.Spline1D(CB.SplineParameters(; (fn => (fn === :l_q ? 0.0 : getfield(sp, fn))
                                                  for fn in fieldnames(CB.SplineParameters))...))
    end
    lam = 0.0
    A = zeros(2 * nb, 2 * nb)
    U = zeros(nq); Ur = zeros(nq); W = zeros(nq); Wr = zeros(nq); d1 = zeros(nq); d2 = zeros(nq)
    for k in 0:maximum(kq)
        su = off(iu, k); sv = off(iv, k)
        for j in 1:(2 * nb)
            su.b .= 0.0; sv.b .= 0.0
            j <= nb ? (su.b[j] = 1.0) : (sv.b[j - nb] = 1.0)
            CB.SAtransform!(su); CB.SAtransform!(sv)
            CB.SItransform(su, U); CB.SIxtransform(su, Ur)
            CB.SItransform(sv, W); CB.SIxtransform(sv, Wr)
            for q in 1:nq
                c = kq[q] >= k ? 1.0 : 0.0
                d1[q] = c * ((Ur[q] - U[q] / rq[q]) - (k * W[q]) / rq[q])
                d2[q] = c * ((Wr[q] - W[q] / rq[q]) - (k * U[q]) / rq[q])
            end
            A[1:nb, j] .= .-(Sid * d1) .+ (Si * ((k .* d2 .+ d1) ./ rq))
            A[(nb + 1):end, j] .= .-(Sid * d2) .+ (Si * ((k .* d1 .+ d2) ./ rq))
        end
        lam = max(lam, maximum(abs, eigvals(A)))
    end
    return lam
end

"""
    _hm_cyl_lambda(tile, v, Sid) -> Λ [1/m²]
    _hm_cyl_lambda_mom(tile, iu, iv, Si, Sid) -> Λ_m [1/m²]

Setup path, the AXISYMMETRIC cylinder (kind 2; the RiRk and the RZ grid share the radial
basis). The largest spectral radius, per unit K at constant ρ, of the filter-off weak operator
after each slot's own radial solve (its BCs), `_hm_rlr_lambda` and `_hm_rlr_lambda_mom` at
wavenumber 0: the scalar's `b ↦ −Σ W B_i′ a_r` (variable `v`'s splines), and the momentum rows'

    u (deviatoric):        b_i = −Σ W (B_i′ − B_i/r) K (u_r − u/r),
    v (angular momentum):  b_i = −Σ W (B_i′ − B_i/r) K (v_r − v/r)      (ψ = ρ r),

the same quadratic form ∫ K (φ_r − φ/r)² r dr on each component's own BCs (u and v decouple at
wavenumber 0). The guard's `mfac = max(Λ_m/Λ, 1)`. MEASURED (2026-12-10; Λ Δr²): the scalar
10.0 (10.7 on 8 cells); on an axis patch u 14.9 (u Dirichlet at the axis and the wall; 15.9 on
8 cells), v 14.9 (15.3), so `mfac` ≈ 1.49; on an annulus with Neumann sides 10.01-10.07; an outer
annulus with a u-Dirichlet wall 14.9. The vector-Laplacian u row the set carried before
(`−Σ W [B_i′ K u_r + B_i K u/r²]`) measured 29.8 on an axis patch, guarded at factor 1.
"""
function _hm_cyl_lambda(tile, v::Int, Sid)
    return _hm_cyl_lambda_row(tile, v, _HM_E0, Sid, false)
end

function _hm_cyl_lambda_mom(tile, iu::Int, iv::Int, Si, Sid)
    return max(_hm_cyl_lambda_row(tile, iu, Si, Sid, true), _hm_cyl_lambda_row(tile, iv, Si, Sid, true))
end

function _hm_cyl_lambda_row(tile, v::Int, Si, Sid, dev::Bool)
    CB = Springsteel.CubicBSpline
    isp = tile.ibasis.data[1, v]
    rq = isp.mishPoints
    sp = isp.params
    spl = CB.Spline1D(CB.SplineParameters(; (fn => (fn === :l_q ? 0.0 : getfield(sp, fn))
                                              for fn in fieldnames(CB.SplineParameters))...))
    nq = length(rq); nb = size(Sid, 1)
    A = zeros(nb, nb); f = zeros(nq); fr = zeros(nq)
    for j in 1:nb
        spl.b .= 0.0; spl.b[j] = 1.0
        CB.SAtransform!(spl)
        CB.SItransform(spl, f); CB.SIxtransform(spl, fr)
        if dev
            fr .-= f ./ rq
            A[:, j] .= .-(Sid * fr) .+ (Si * (fr ./ rq))
        else
            A[:, j] .= .-(Sid * fr)
        end
    end
    return maximum(abs, eigvals(A))
end

"""
    _hm_box_lambda(tile, v, Sid, Sjd) -> Λ [1/m²]
    _hm_box_lambda_mom(tile, iu, iv, Si, Sid, Sj, Sjd) -> Λ_m [1/m²]

Setup path, the BOX (kind 3). The largest spectral radius, per unit K at constant ρ, of the
filter-off weak operator after each slot's own x and y solves. The scalar's Laplacian is
separable (`Λ = Λ_x + Λ_y`, two 1-D eigenvalue problems). The momentum's deviatoric rows

    b_u = −Σ W [B_i′ C_j D1 + B_i C_j′ D2],   b_v = −Σ W [B_i′ C_j D2 − B_i C_j′ D1],
    D1 = u_x − v_y,   D2 = u_y + v_x,

couple u and v, so `Λ_m` is the maximum of their Rayleigh quotient `Σ W (D1² + D2²)/Σ W (u² +
v²)` (the operator is symmetric in that inner product), by power iteration from a fixed
broadband start. `D1² + D2² = |∇u|² + |∇v|² − 2 (u_x v_y − u_y v_x)`, and the last bracket is a
null Lagrangian: it integrates to zero on periodic faces and on free-slip walls, where `Λ_m`
is therefore the larger of the u and v component Laplacians' (the form before 2026-12-24 has the
same one). On periodic faces that is the scalar's; on a wall the DIRICHLET component (u on the x
faces, v on the y faces) has the larger one, 14.9/Δx² against 10/Δx² in one direction (the
axisymmetric wall's value). MEASURED Λ_m/Λ: 1.000 periodic; walled 1.25 (20 × 20 cells), 1.33 (5
× 5), 1.49 (8 × 3).
"""
_hm_box_lambda(tile, v::Int, Sid, Sjd) =
    _hm_line_lambda(tile.ibasis.data[1, 1, v], Sid) + _hm_line_lambda(tile.jbasis.data[1, 1, v], Sjd)

# the solve of one spline (its BCs, filter off) as matrices: values and derivatives at the mish
# from the B-vector
function _hm_line_solve(spl0)
    CB = Springsteel.CubicBSpline
    spl = CB.Spline1D(CB.SplineParameters(; (fn => (fn === :l_q ? 0.0 : getfield(spl0.params, fn))
                                              for fn in fieldnames(CB.SplineParameters))...))
    nb = spl.params.num_cells + 3; nq = length(spl.mishPoints)
    E = zeros(nq, nb); D = zeros(nq, nb); f = zeros(nq)
    for j in 1:nb
        spl.b .= 0.0; spl.b[j] = 1.0
        CB.SAtransform!(spl)
        CB.SItransform(spl, f); E[:, j] .= f
        CB.SIxtransform(spl, f); D[:, j] .= f
    end
    return E, D
end

function _hm_line_lambda(spl0, Sd)
    _, D = _hm_line_solve(spl0)
    return maximum(abs, eigvals(Matrix(Sd * D)))
end

function _hm_box_lambda_mom(tile, iu::Int, iv::Int, Si, Sid, Sj, Sjd; iters = 400, tol = 1.0e-7)
    Eui, Dui = _hm_line_solve(tile.ibasis.data[1, 1, iu]); Euj, Duj = _hm_line_solve(tile.jbasis.data[1, 1, iu])
    Evi, Dvi = _hm_line_solve(tile.ibasis.data[1, 1, iv]); Evj, Dvj = _hm_line_solve(tile.jbasis.data[1, 1, iv])
    # the quadrature weights (the basis is a partition of unity)
    W = vec(sum(Si; dims = 1)) * vec(sum(Sj; dims = 1))'
    nbi = size(Si, 1); nbj = size(Sj, 1)
    bu = [sin(1.7 * i * i + 2.3 * j * j + 0.4) for i in 1:nbi, j in 1:nbj]
    bv = [cos(2.1 * i * i + 1.3 * j * j + 0.9) for i in 1:nbi, j in 1:nbj]
    lam = 0.0
    for it in 1:iters
        U = (Eui * bu) * Euj'; V = (Evi * bv) * Evj'
        D1 = ((Dui * bu) * Euj') .- ((Evi * bv) * Dvj')
        D2 = ((Eui * bu) * Duj') .+ ((Dvi * bv) * Evj')
        l = sum(W .* (D1 .^ 2 .+ D2 .^ 2)) / sum(W .* (U .^ 2 .+ V .^ 2))
        (it > 20 && abs(l - lam) <= tol * l) && return max(l, lam)
        lam = l
        bu = (Sid * D1) * Sj' .+ (Si * D2) * Sjd'
        bv = (Sid * D2) * Sj' .- (Si * D1) * Sjd'
        n = sqrt(sum(abs2, bu) + sum(abs2, bv))
        bu ./= n; bv ./= n
    end
    return lam
end

"""
    rrr_momentum_laplacian(model) -> Bool

The INTERNAL switch of the box's momentum mixing, `options[:rrr_momentum_mixing]`:
`:deviatoric` (default since 2026-12-24, the stress `2ρK D` the cylinders carry, the Smagorinsky
length on `√(Δx Δy)`) or `:laplacian` (the form before it: `∇·(ρK ∇u)`, `∇·(ρK ∇v)`, the length
on the x cell), kept for comparisons only. The other geometries do not read it.
"""
function rrr_momentum_laplacian(model)
    f = get(model.options, :rrr_momentum_mixing, :deviatoric)::Symbol
    f in (:deviatoric, :laplacian) ||
        error("options[:rrr_momentum_mixing] = $(repr(f)): use :deviatoric or :laplacian")
    return f === :laplacian
end

"""
    hmix_weak_prepass!(mtile)

The tile's whole-tile work for the weak legs at state n, after `tileTransform!` and before the
column loop (single-threaded, beside `radiation_prepass!`). A no-op on every configuration
that has none.
"""
function hmix_weak_prepass!(mtile)
    hm = mtile.hmix
    (hm.kind == 4 && hm.mom) || return nothing
    _hm_rlr_psi!(hm, mtile.tile)
    return nothing
end

"""
    _hm_rlr_psi!(hm, tile)

The RLR momentum leg's ψ at state n (the pre-pass): the spline of `ρ r` in v's space whose
coefficients are `ρ`'s times the Greville abscissae, `ψ = Σ_m ξ_m a_m B_m(r)` per wavenumber and
vertical mode (`ξ_m = r_min + m Δr`, the centre of `B_m`; `Σ_m ξ_m B_m = r` exactly, so `ψ = r ρ +
O(Δr² ρ_r)`), for the SLOTS' part of `ρ = ρ_d + Σ α_k ν_k` (`hm.rslots`, `hm.ralpha`): every
member's radial A-coefficients (what the tile's spectral array holds when the columns run:
`splineTransform!`'s patch solve, every wavenumber with its own BCs and R3X borders) are
multiplied by `ξ` and evaluated at the rings (value and
∂_r), synthesized on each ring (value and ∂_λ: the ring's own Fourier inverse) and in the
vertical (the member's own column). `PSI` gets `ψ′`, `∂_r ψ′`, `∂_λ ψ′` (raw); the reference
`ρ̄(z)` adds `r ρ̄` and `ρ̄` in the fill (`Σ_m ξ_m B_m = r`). Whole-tile work: the axisymmetric
fill's local formula `ψ = r ρ + (h²/3) ρ_r − (h⁴/6) t²(1−t)² ρ_rrr` needs `ρ_rrr` from the
other mish columns of the cell at the SAME λ, which the rings' own λ points do not give (each
ring carries its own points and its own wavenumbers), and `∂_λ ψ` a mixed `ρ_rλ` no derivative
layer holds. Uses the tile's basis objects as scratch (single-threaded, between transforms).
"""
# the columns of `PSI`: ψ′, ∂_r ψ′, ∂_λ ψ′ (raw)
const _HM_PSI_V = 1
const _HM_PSI_R = 2
const _HM_PSI_L = 3

function _hm_rlr_psi!(hm::HMixWeak, tile)
    fill!(hm.PSI, 0.0)
    _hm_rlr_psi_var!(hm, tile, hm.ird, 1.0)
    for j in eachindex(hm.rslots)
        _hm_rlr_psi_var!(hm, tile, hm.rslots[j], hm.ralpha[j])
    end
    hm.psi_ok = true
    return nothing
end

function _hm_rlr_psi_var!(hm::HMixWeak, tile, v::Int, alpha::Float64)
    CB = Springsteel.CubicBSpline; FR = Springsteel.Fourier
    iDim = hm.iDim; kDim = hm.kDim; b_iDim = hm.b_iDim; b_kDim = hm.b_kDim
    nwn = hm.nwn; nblk = 1 + 2 * nwn
    off = tile.params.patchOffsetL
    spec = tile.spectral; ib = tile.ibasis; kspl = tile.kbasis.data[v]
    gre = hm.gre; RB = hm.RB; RS = hm.RS; PSI = hm.PSI
    for d in 0:1                       # 0: ψ and ∂_λ ψ; 1: ∂_r ψ
        for z in 1:b_kDim
            r1 = (z - 1) * nblk * b_iDim
            for part in 0:(2 * nwn)
                k = part == 0 ? 0 : (part + 1) ÷ 2
                sp = part == 0 ? ib.data[1, v] : Springsteel._wn_spline(ib, isodd(part) ? 2 : 3, v, k)
                # the tile's spectral array holds the radial A-coefficients here (the
                # patch solve, `splineTransform!`, its R3X borders included)
                @inbounds for m in 1:b_iDim
                    sp.a[m] = gre[m] * spec[r1 + (part * b_iDim) + m, v]
                end
                d == 0 ? CB.SItransform(sp, RS) : CB.SIxtransform(sp, RS)
                @inbounds for q in 1:iDim
                    # the wavenumbers ring q carries (its own k_max: r_i under the present
                    # rule, N_cap/4 - 1 beyond a ring cap; slots above it are never read)
                    k <= hm.rkmax[q] || continue
                    jr = tile.jbasis.data[q, z]
                    bD = length(jr.b)
                    idx = part == 0 ? 1 : isodd(part) ? k + 1 : bD - k + 1
                    jr.b[idx] = RS[q]
                end
            end
            for q in 1:iDim
                FR.FAtransform!(tile.jbasis.data[q, z])
            end
        end
        g0 = 0
        for q in 1:iDim
            N = hm.rnpts[q]
            for dl in 0:(d == 0 ? 1 : 0)
                col = d == 1 ? _HM_PSI_R : (dl == 0 ? _HM_PSI_V : _HM_PSI_L)
                for z in 1:b_kDim
                    jr = tile.jbasis.data[q, z]
                    dl == 0 ? FR.FItransform!(jr) : FR.FIxtransform(jr, jr.uMish)
                    @inbounds for l in 1:N
                        RB[l, z] = jr.uMish[l]
                    end
                end
                for l in 1:N
                    @inbounds for z in 1:b_kDim
                        kspl.b[z] = RB[l, z]
                    end
                    CB.SAtransform!(kspl)
                    CB.SItransform!(kspl)
                    base = g0 + (l - 1) * kDim
                    @inbounds for kk in 1:kDim
                        PSI[base + kk, col] += alpha * kspl.uMish[kk]
                    end
                end
            end
            g0 += N * kDim
        end
    end
    return nothing
end

# ── The spectral apply ────────────────────────────────────────────────────────────────────

"""
    _hm_bsum!(spec, col, F, f, c, Sk, Sj, Si, hm)

`spec[:, col] += c · (Si ⊗ Sj ⊗ Sk) F[:, f]` in the tile's spectral layout (the k B-sum per
horizontal point, then j on the box, then i), with `F[:, f]` in the physical layout (k
fastest). Allocation-free; the work arrays are `hm.T1`/`hm.T2`.
"""
function _hm_bsum!(spec::AbstractMatrix{Float64}, col::Int, F::AbstractMatrix{Float64}, f::Int,
                   c::Float64, Sk::SparseMatrixCSC{Float64,Int}, Sj::SparseMatrixCSC{Float64,Int},
                   Si::SparseMatrixCSC{Float64,Int}, hm::HMixWeak)
    iDim = hm.iDim; jDim = hm.jDim; kDim = hm.kDim
    b_iDim = hm.b_iDim; b_jDim = hm.b_jDim; b_kDim = hm.b_kDim
    T1 = hm.T1; T2 = hm.T2
    fill!(T1, 0.0)
    kr = rowvals(Sk); kv = nonzeros(Sk)
    @inbounds for r in 1:iDim, l in 1:jDim
        g0 = ((r - 1) * jDim + (l - 1)) * kDim
        for k in 1:kDim
            fv = F[g0 + k, f]
            fv == 0.0 && continue
            for idx in nzrange(Sk, k)
                T1[kr[idx], l, r] += kv[idx] * fv
            end
        end
    end
    T = T1
    if hm.kind == 3
        fill!(T2, 0.0)
        jr = rowvals(Sj); jv = nonzeros(Sj)
        @inbounds for r in 1:iDim, l in 1:jDim, idx in nzrange(Sj, l)
            lb = jr[idx]; s = jv[idx]
            for z in 1:b_kDim
                T2[z, lb, r] += s * T1[z, l, r]
            end
        end
        T = T2
    end
    ir = rowvals(Si); iv = nonzeros(Si)
    nl = hm.kind == 3 ? b_jDim : 1
    @inbounds for r in 1:iDim, idx in nzrange(Si, r)
        mi = ir[idx]; s = c * iv[idx]
        for z in 1:b_kDim, lb in 1:nl
            spec[((z - 1) * nl + (lb - 1)) * b_iDim + mi, col] += s * T[z, lb, r]
        end
    end
    return nothing
end

"""
    hmix_weak_apply!(hm, spectral, dt)

Add this step's weak mixing increments to the tile's B-vector (`calcTendency`, after the fit):
every field's `−Δt (∂B_x-sum F_x + ∂B_y-sum F_y)` into its slot and the partners' `−Δt
∂B-sum` (`PFx`, `PFy`) into `p` and `Q_ss` (with the water or heat leg), the partners' value
`Δt B-sum` (`P`, the momentum leg's heating included) into `p` and `Q_ss`, and every momentum
component's `−Δt ∂B-sum` of `MFx` (`MFy`) and `Δt B-sum` of `MV` into its slot. A no-op unless the columns filled the fluxes
this step (`hm.ready`), which it then clears.
"""
function hmix_weak_apply!(hm::HMixWeak, spec::AbstractMatrix{Float64}, dt::Float64)
    hm.ready || return nothing
    hm.kind == 4 && return _hmix_weak_apply_rlr!(hm, spec, dt)
    if hm.water || hm.heat
        for f in 1:hm.nf
            s = hm.slots[f]
            _hm_bsum!(spec, s, hm.Fx, f, -dt, hm.Sk, hm.Sj, hm.Sid, hm)
            hm.kind == 3 && _hm_bsum!(spec, s, hm.Fy, f, -dt, hm.Sk, hm.Sjd, hm.Si, hm)
        end
        for (c, s) in ((1, hm.ip), (2, hm.iqss))
            _hm_bsum!(spec, s, hm.PFx, c, -dt, hm.Sk, hm.Sj, hm.Sid, hm)
            hm.kind == 3 && _hm_bsum!(spec, s, hm.PFy, c, -dt, hm.Sk, hm.Sjd, hm.Si, hm)
        end
    end
    _hm_bsum!(spec, hm.ip, hm.P, 1, dt, hm.Sk, hm.Sj, hm.Si, hm)
    _hm_bsum!(spec, hm.iqss, hm.P, 2, dt, hm.Sk, hm.Sj, hm.Si, hm)
    # the momentum leg: −Δt Σ W B_i′ MF (x, and y on the box) + Δt Σ W B_i MV
    for m in 1:hm.nm
        s = hm.mslot[m]
        _hm_bsum!(spec, s, hm.MFx, m, -dt, hm.Sk, hm.Sj, hm.Sid, hm)
        hm.kind == 3 && _hm_bsum!(spec, s, hm.MFy, m, -dt, hm.Sk, hm.Sjd, hm.Si, hm)
        _hm_bsum!(spec, s, hm.MV, m, dt, hm.Sk, hm.Sj, hm.Si, hm)
    end
    hm.ready = false
    return nothing
end

# ── The RLR cylinder: the ring Fourier channel ─────────────────────────────────────────────
#
# THE TEST FUNCTIONS. The RLR forward transform (Springsteel transforms_cylindrical.jl) is, per
# variable, the vertical B-sum of every column, then on every ring q (N_q points: 4 + 4 r_i, or
# min(4 + 4 r_i, N_cap) under a ring cap; at
# λ_l = λ_0,q + 2π(l−1)/N_q) the scaled, phase-rotated real DFT, then per azimuthal wavenumber
# part the radial B-sum. The spectral entry of (vertical mode z_b, wavenumber part, radial
# B_i) is therefore Σ_q W_q B_i(r_q) (1/N_q) Σ_l e(λ_l) Σ_z W_z B_zb(z) f, with
#
#     e = 1 (k = 0),   e = cos kλ (the cosine block),   e = −sin kλ (the sine block),
#
# λ absolute (`FBtransform!` rotates by the ring's own offset), ring q contributing only to the
# wavenumbers it carries (k ≤ `rkmax[q]`). That is the projection onto φ = B_i(r) e(λ) B_zb(z)
# against the cylinder's quadrature (W_q carries r, `weight = :radial`; (2π/N_q) Σ_l the ring's
# trapezoid rule, the 2π dropped on both sides). THE WEAK FLUX DIVERGENCE against the same φ:
#
#     ∫ φ ∇·F = −∫ [∂_r φ F_r + (1/r) ∂_λ φ F_λ]          (F_λ the PHYSICAL azimuthal component)
#
# so the increment is b += −Δt Σ_q W_q B_i′(r_q) ê(ZB F_r) − Δt Σ_q (W_q/r_q) B_i(r_q) ê′(ZB F_λ),
# ê the ring transform (`FBtransform!` on the tile's own ring, its normalization and phase) and
# ê′ the transform against ∂_λ e: since ∂_λ cos kλ = k (−sin kλ) and ∂_λ(−sin kλ) = −k cos kλ,
#
#     ê′_cos = k ê_sin,   ê′_sin = −k ê_cos,   ê′_0 = 0.
#
# A value term (the partners' `P`, the momentum's `MV`) is Σ_q W_q B_i(r_q) ê(ZB V). The (1/r)
# of the azimuthal term rides `Sir = W_q B_i(r_q)/r_q`, finite at every mish point (none sits
# on the axis).
#
# QUADRATURE AND ALIASING. The ring sums are the exact discrete inner products the transform
# itself uses: the flux is a pointwise product (K times a gradient) whose spectrum reaches past
# the ring's k ≤ r_i, and the projection keeps only the carried wavenumbers — the Galerkin
# truncation of the product, not an error of the scheme. Every conservation statement below is
# a statement about these discrete sums. In particular WAVENUMBER 0 never sees the azimuthal
# flux (ê′_0 = 0, the discrete Σ_l ∂_λ(1) = 0), and its radial part is the axisymmetric set's B-sum
# of the ring mean, so the cylinder's mass Σ W (2π/N_q) f (wavenumber 0 alone) is conserved to
# rounding for any K(r, λ), exactly as on the axisymmetric set. The quadratic form of the scalar
# leg, Σ_{q,l} W K ∇φ·∇ψ, is symmetric and ≥ 0 for K ≥ 0 whatever the aliasing, so the operator
# is dissipative in the discrete norm (`_hm_rlr_lambda` measures its spectral radius).

"""
    _hmix_weak_apply_rlr!(hm, spec, dt)

`hmix_weak_apply!` on the RLR cylinder: the same increments, each through the ring Fourier
channel (`_hm_bsum_rlr!`): a field's radial flux `Fx` against `B_i′`, its azimuthal flux `Fy`
(the physical component) against `(B_i/r) ∂_λ e`, the partners' `PFx`/`PFy` likewise, the value
columns `P` (and the momentum's `MV`) against `B_i e`.
"""
function _hmix_weak_apply_rlr!(hm::HMixWeak, spec::AbstractMatrix{Float64}, dt::Float64)
    if hm.water || hm.heat
        for f in 1:hm.nf
            s = hm.slots[f]
            _hm_bsum_rlr!(spec, s, hm.Fx, f, -dt, false, hm.Sid, hm)
            _hm_bsum_rlr!(spec, s, hm.Fy, f, -dt, true, hm.Sir, hm)
        end
        for (c, s) in ((1, hm.ip), (2, hm.iqss))
            _hm_bsum_rlr!(spec, s, hm.PFx, c, -dt, false, hm.Sid, hm)
            _hm_bsum_rlr!(spec, s, hm.PFy, c, -dt, true, hm.Sir, hm)
        end
    end
    _hm_bsum_rlr!(spec, hm.ip, hm.P, 1, dt, false, hm.Si, hm)
    _hm_bsum_rlr!(spec, hm.iqss, hm.P, 2, dt, false, hm.Si, hm)
    for m in 1:hm.nm
        s = hm.mslot[m]
        _hm_bsum_rlr!(spec, s, hm.MFx, m, -dt, false, hm.Sid, hm)
        _hm_bsum_rlr!(spec, s, hm.MFy, m, -dt, true, hm.Sir, hm)
        _hm_bsum_rlr!(spec, s, hm.MV, m, dt, false, hm.Si, hm)
    end
    hm.ready = false
    hm.psi_ok = false                   # the next step's ψ comes from its own pre-pass
    return nothing
end

"""
    _hm_bsum_rlr!(spec, col, F, f, c, dl, Sr, hm)

`spec[:, col] += c · (Sr ⊗ ê ⊗ Sk) F[:, f]` on the RLR spectral layout (per vertical mode
`z_b`, `1 + 2 nwn` radial blocks: wavenumber 0, then the cosine and sine blocks of each k),
`F[:, f]` in the physical layout (ring by ring, λ then z fastest). `ê` is the ring transform
(`FBtransform!` on the tile's ring: `(1/N_q)` and the phase rotation, so the blocks are exactly
the forward transform's), or with `dl = true` its azimuthal-derivative test `ê′` (cosine ← k ·
sine, sine ← −k · cosine, wavenumber 0 none). `Sr` the radial operator (`Si`, `Sid` or `Sir`).
Allocation-free (the tile's rings and `hm.RT`).
"""
function _hm_bsum_rlr!(spec::AbstractMatrix{Float64}, col::Int, F::AbstractMatrix{Float64},
                       f::Int, c::Float64, dl::Bool, Sr::SparseMatrixCSC{Float64,Int},
                       hm::HMixWeak)
    kDim = hm.kDim; b_iDim = hm.b_iDim; b_kDim = hm.b_kDim
    nblk = 1 + 2 * hm.nwn
    Sk = hm.Sk; kr = rowvals(Sk); kv = nonzeros(Sk)
    rr = rowvals(Sr); rv = nonzeros(Sr)
    RT = hm.RT
    g0 = 0
    @inbounds for q in 1:hm.iDim
        ring = hm.rings[q]; N = hm.rnpts[q]; km = hm.rkmax[q]
        bD = length(ring.b)
        any0 = false
        for l in 1:N, z in 1:b_kDim
            RT[z, l] = 0.0
        end
        for l in 1:N
            base = g0 + (l - 1) * kDim
            for k in 1:kDim
                fv = F[base + k, f]
                fv == 0.0 && continue
                any0 = true
                for idx in nzrange(Sk, k)
                    RT[kr[idx], l] += kv[idx] * fv
                end
            end
        end
        g0 += N * kDim
        (any0 && !(dl && km == 0)) || continue
        u = ring.uMish; b = ring.b
        for z in 1:b_kDim
            for l in 1:N
                u[l] = RT[z, l]
            end
            Springsteel.Fourier.FBtransform!(ring)
            zb = (z - 1) * nblk * b_iDim
            for idx in nzrange(Sr, q)
                mi = rr[idx]; s = c * rv[idx]
                if dl
                    for k in 1:km
                        bc = b[k + 1]; bs = b[bD - k + 1]
                        spec[zb + ((2 * k - 1) * b_iDim) + mi, col] += (s * k) * bs
                        spec[zb + ((2 * k) * b_iDim) + mi, col] -= (s * k) * bc
                    end
                else
                    spec[zb + mi, col] += s * b[1]
                    for k in 1:km
                        spec[zb + ((2 * k - 1) * b_iDim) + mi, col] += s * b[k + 1]
                        spec[zb + ((2 * k) * b_iDim) + mi, col] += s * b[bD - k + 1]
                    end
                end
            end
        end
    end
    return nothing
end

# ── The column fill (called from `mc_driver!`) ──────────────────────────────────────────────

# The derivative layers of `tile.physical[:, slot, layer]` on the RiRk and RRR grids: the value,
# the first horizontal pair (∂x, ∂xx) and, on the box, the second (∂y, ∂yy).
const _HM_V = 1
const _HM_X = 2
const _HM_XX = 3
const _HM_Y = 4
const _HM_YY = 5

"""
    _hmix_weak_fill!(hm, phys, gridpoints, colstart, Kc, Sc_t,
                     Tk, rho_d, p, rho_v, C_vt, rho_t, rho_liq, rho_ice, drvs_dT, drvs_dp, Lv, ke)

One column of the weak water leg, state n: the pointwise flux `F_k = (K/Sc_t) ∂ν_k` of every
mixed slot (`K/Sc_t` the column's `Kc/Sc_t`, or the constant `hm.kwc` where it is > 0) into `hm.Fx` (`hm.Fy` on the box), the energy flux `F_E = Σ_k (e_k + geo) α_k F_k`
into the `E_t` field, and the pressure and `Q_ss` partners in WEAK form: their derivative
fluxes into `hm.PFx` (`hm.PFy`) and their coefficient-gradient parts into the value columns
`hm.P` (the apply, `hmix_weak_apply!`, makes `−Δt Σ W B_i′ PF + Δt Σ W B_i P` of them).

THE PARTNER (2026-12-09). The temperature the state implies two ways must move together: the
equation of state `T_eos = p/D`, `D = ρ_d R_d + ρ_v R_v` (recovered vapor), and the energy
retrieval `T_energy = (M + ρ_liq Λ_l + ρ_ice Λ_i)/C_den` (`retrieve_temperature`: `M = p + E_t −
ρ_t (ke + gz)`, `ρ_t = ρ_d + Σ α_k ν_k` the anchor, `ρ_liq`, `ρ_ice` recovered). Holding
`δT_eos = δT_energy` for increments `δE_t`, `δν_k` (and the recovered `δρ_k` they imply) gives,
with `C_t = C_den − D` (`_hm_ct`: `ρ_d C_vt` plus `C_pv` times the anchor's gap to the recovered
partition) and `γ = D/C_t` (`= R_m/C_vt` where the gap is zero),

    δp = γ δE_t + Σ_k a_k δν_k + Σ_k q_k δρ_k,
    a_k = −γ α_k (geo + C_pv T),                                                        (1)
    q_v = (1 + γ) R_v T,   q_l = γ L_v(T),   q_i = γ L_s(T),

`geo = ke + g z`. Each term is applied in the weak form of `coefficient × divergence`,
`−Δt Σ_q W_q (B_i c)′ F = −Δt Σ W [B_i′ c F + B_i c_x F]`, with the SAME test functions as
`E_t` and the slots, so with constant coefficients `δp` is the combination (1) of the
increments to rounding. The recovered-density increments `δρ_k` are the weak divergence of
the RECOVERED-DENSITY flux `F^ρ_k = K ∂ρ_k = K ν_k,x / J_k` (`_hm_drho`: the Jacobian of the
transform, and exactly 0 where `:bhyp` clips, `ν_k ≤ 0`): a clipped point moves no partial
pressure and no latent heat. Inside the knee `F^ρ` is continuous and `1/J` is never
differentiated (its derivative, `ρ_x/μ` there, is the delta-like sample that crashed the heat
leg's old partner, crash_diag 2026-12-08); `div F^ρ` differs from `(1/J) div F` by `F·∇(1/J)`,
concentrated on the knee: that is the one approximation, an O(1) fraction of the local flux,
never a spike. `E_t`'s own carry and `a_k` share the `geo` and `C_pv T` parts, which cancel
algebraically, so the fluxes written are

    PF_p = Σ_k [−γ α_k Λ_k F_k + q_k F^ρ_k],          Λ_v = R_v T, Λ_l = L_v, Λ_i = L_s,
    P_p  = Σ_k [(γ_x α_k Λ_k + γ α_k (ke_x + C_pv T_x)) F_k − q_k,x F^ρ_k],             (2)

(the box adds y). Without a transform (`α = 1`, `F^ρ = F`) the vapor part is `PF = R_v T F`,
`P = (γ ke_x + γ C_vv T_x − R_v T_x) F` and the liquid part `P = γ (ke_x + C_l T_x) F`: the old
pointwise `dp = γ qdot_w + R_v T δρ_v` term for term, now from first derivatives only. In a
clipped lobe `p` takes `−γ α_k Λ_k δν_k`, the one change that keeps `T_eos = T_energy` when `E_t`
carries the energy of anchor water the recovery does not see.

`Q_ss = ρ_v − ρ_vs(T, p)` with `δT = δT_eos = (δp − T R_v δρ_v)/D`:

    δQ_ss = η δp + κ δρ_v,   η = −(ρ_vs,T/D + ρ_vs,p),   κ = 1 + ρ_vs,T T R_v/D,
    PF_Q = η PF_p + κ F^ρ_v,   P_Q = η P_p − η_x PF_p − κ_x F^ρ_v,                     (3)

(`η γ = β`, the heat leg's coefficient). Every gradient is FIRST order: `T_x = (p_x − T D_x)/D`,
`γ_x = (D_x − γ ∂x(ρ_d C_vt))/(ρ_d C_vt)`, `∂x(ρ_d C_vt) = C_vd ρ_d,x + C_vv ρ_v,x + Σ c_k ρ_k,x`
over the spline condensate masses, `ρ_vs,·,x` by the chain rule (`_hm_dsat`). No second
derivative, no `K_x`, no realized rate. Before 2026-12-09 the partner was pointwise, from
`K ν_xx + K_x ν_x` and the realized vapor rate (the MYNN vertical leg's form).

`@noinline` on plain arrays and one mutable struct: the `mc_water_mixing!` compile-cost rule.
"""
@noinline function _hmix_weak_fill!(hm::HMixWeak, phys::Array{Float64,3},
                                    gridpoints::Matrix{Float64}, colstart::Int,
                                    Kc::Vector{Float64}, Sc_t::Float64, Tk::Vector{Float64},
                                    rho_d::Vector{Float64}, p::Vector{Float64},
                                    rho_v::Vector{Float64}, C_vt::Vector{Float64},
                                    rho_t::Vector{Float64}, rho_liq::Vector{Float64},
                                    rho_ice::Vector{Float64}, drvs_dT::Vector{Float64},
                                    drvs_dp::Vector{Float64}, Lv::Vector{Float64},
                                    ke::Vector{Float64})
    # `box`: a second horizontal direction (the RRR box's y, the RLR cylinder's λ); its
    # derivative layer is ∂y on the box and the RAW ∂λ on RLR, so the physical gradient is the
    # layer times `my` (1 on the box: an exact 1.0, bitwise; 1/r on RLR)
    kind = hm.kind; box = kind >= 3; rlr = kind == 4
    nf = hm.nf; iv = hm.iv; irv = hm.irv
    ip = hm.ip; ird = hm.ird; iu = hm.iu; iw = hm.iw
    Fx = hm.Fx; Fy = hm.Fy; P = hm.P; PFx = hm.PFx; PFy = hm.PFy
    zc = size(gridpoints, 2)
    kc = hm.kwc
    @inbounds for i in eachindex(Tk)
        g = colstart + i - 1
        T = Tk[i]; rd = rho_d[i]; rv = rho_v[i]
        K = kc > 0.0 ? kc : Kc[i] / Sc_t
        my = rlr ? 1.0 / gridpoints[g, 1] : 1.0
        geo = ke[i] + (gravity * gridpoints[g, zc])
        D = (rd * Rd) + (rv * Rv)
        Ct = _hm_ct(rd, C_vt[i], rho_t[i], rv, rho_liq[i], rho_ice[i])
        gam = D / Ct
        fs = drvs_dT[i]; hs = drvs_dp[i]
        eta = -((fs / D) + hs)
        kap = 1.0 + ((fs * T * Rv) / D)
        Lvi = Lv[i]; Lsi = L_s(T)
        fT, fp, gT, gp = _hm_dsat(T, p[i])
        nuv = phys[g, irv, _HM_V] + hm.nu_vbar[i]
        # x: the coefficients' gradients, first order (`_hm_pcoef`)
        Tx, gx, etax, kapx = _hm_pcoef(hm, phys, g, i, _HM_X, nuv, T, D, Ct, gam, fs, hs,
                                       fT, fp, gT, gp)
        ke_x = (phys[g, iu, _HM_V] * phys[g, iu, _HM_X]) + (phys[g, iw, _HM_V] * phys[g, iw, _HM_X])
        iv > 0 && (ke_x += phys[g, iv, _HM_V] * phys[g, iv, _HM_X])
        Ty = 0.0; gy = 0.0; etay = 0.0; kapy = 0.0; ke_y = 0.0
        if box
            Ty, gy, etay, kapy = _hm_pcoef(hm, phys, g, i, _HM_Y, nuv, T, D, Ct, gam, fs, hs,
                                           fT, fp, gT, gp)
            Ty *= my; gy *= my; etay *= my; kapy *= my
            ke_y = (((phys[g, iu, _HM_V] * phys[g, iu, _HM_Y]) +
                     (phys[g, iw, _HM_V] * phys[g, iw, _HM_Y])) +
                    (phys[g, iv, _HM_V] * phys[g, iv, _HM_Y])) * my
        end
        FEx = 0.0; FEy = 0.0
        PFp = 0.0; PFpy = 0.0; Pp = 0.0; Frv = 0.0; Frvy = 0.0
        for f in 1:(nf - 1)
            s = hm.slots[f]
            phx = phys[g, s, _HM_X]
            F = K * phx
            Fx[g, f] = F
            Fyv = 0.0
            if box
                Fyv = K * (phys[g, s, _HM_Y] * my)
                Fy[g, f] = Fyv
            end
            a = hm.alpha[f]
            a == 0.0 && continue
            rf = hm.ref[f]
            nu = phys[g, s, _HM_V] + (rf == 1 ? hm.nu_vbar[i] : rf == 2 ? hm.nu_cbar[i] : 0.0)
            tr = hm.tr[f]; mu = hm.mu[f]
            # the recovered-density flux (0 where :bhyp clips)
            Fr = K * _hm_drho(nu, phx, tr, mu)
            ec = hm.ecls[f]
            if ec == 1
                eint = Cvv * T; Lam = Rv * T
                q = (1.0 + gam) * (Rv * T)
                qx = Rv * ((gx * T) + ((1.0 + gam) * Tx))
                qy = Rv * ((gy * T) + ((1.0 + gam) * Ty))
                Frv += Fr
            elseif ec == 2
                eint = (Cpv * T) - Lvi; Lam = Lvi
                q = gam * Lvi
                qx = (gx * Lvi) + (gam * ((Cpv - Cl) * Tx))
                qy = (gy * Lvi) + (gam * ((Cpv - Cl) * Ty))
            else
                eint = (Cpv * T) - Lsi; Lam = Lsi
                q = gam * Lsi
                qx = (gx * Lsi) + (gam * ((Cpv - Ci) * Tx))
                qy = (gy * Lsi) + (gam * ((Cpv - Ci) * Ty))
            end
            aF = a * F
            FEx += (eint + geo) * aF
            PFp += (q * Fr) - ((gam * Lam) * aF)
            Pp += ((((gx * Lam) + (gam * (ke_x + (Cpv * Tx)))) * aF) - (qx * Fr))
            if box
                Fry = K * _hm_drho(nu, phys[g, s, _HM_Y] * my, tr, mu)
                aFy = a * Fyv
                FEy += (eint + geo) * aFy
                PFpy += (q * Fry) - ((gam * Lam) * aFy)
                Pp += ((((gy * Lam) + (gam * (ke_y + (Cpv * Ty)))) * aFy) - (qy * Fry))
                ec == 1 && (Frvy += Fry)
            end
        end
        Fx[g, nf] = FEx
        PFx[g, 1] = PFp
        PFx[g, 2] = (eta * PFp) + (kap * Frv)
        Pq = ((eta * Pp) - (etax * PFp)) - (kapx * Frv)
        if box
            Fy[g, nf] = FEy
            PFy[g, 1] = PFpy
            PFy[g, 2] = (eta * PFpy) + (kap * Frvy)
            Pq -= (etay * PFpy) + (kapy * Frvy)
        end
        P[g, 1] = Pp
        P[g, 2] = Pq
    end
    hm.ready = true
    return nothing
end

"""
    _hm_pcoef(hm, phys, g, i, L, nuv, T, D, Ct, gam, fs, hs, fT, fp, gT, gp)
        -> (T_x, γ_x, η_x, κ_x)

The first-order horizontal gradients (derivative layer `L`: `_HM_X` or `_HM_Y`) of the
partner coefficients at row `g`: `T_x = (p_x − T D_x)/D` (the EOS temperature, with the
RECOVERED vapor's gradient, `_hm_drho`), `γ_x = (D_x − γ C_t,x)/C_t` (`γ = D/C_t`, see
`_hm_ct`), with `C_t,x = C_vd ρ_d,x + Σ_k [c_k ρ_k,x + C_pv (α_k ν_k,x − ρ_k,x)]` over the vapor
(`c = C_vv`) and the spline condensate masses (`hm.cslots`; an FV/DG slot has no spline
derivative and is dropped — it is a density, so it adds nothing to the anchor gap), and the
`Q_ss` coefficients' `η_x`, `κ_x` from `ρ_vs,T,x = f_T T_x + f_p p_x`, `ρ_vs,p,x = g_T T_x +
g_p p_x` (`_hm_dsat`). Shared by the water leg and the heat leg, so the two cannot diverge.
"""
@inline function _hm_pcoef(hm::HMixWeak, phys::Array{Float64,3}, g::Int, i::Int, L::Int,
                           nuv::Float64, T::Float64, D::Float64, Ct::Float64, gam::Float64,
                           fs::Float64, hs::Float64, fT::Float64, fp::Float64, gT::Float64,
                           gp::Float64)
    @inbounds begin
        rdx = phys[g, hm.ird, L]; px = phys[g, hm.ip, L]
        nvx = phys[g, hm.irv, L]
        rvx = _hm_drho(nuv, nvx, hm.vtr, hm.vmu)
        Dx = (Rd * rdx) + (Rv * rvx)
        Tx = (px - (T * Dx)) / D
        Cmx = (Cvd * rdx) + (Cvv * rvx)
        gpx = (hm.valpha * nvx) - rvx
        for c in eachindex(hm.cslots)
            s = hm.cslots[c]
            nu = phys[g, s, _HM_V] + (hm.cref[c] == 2 ? hm.nu_cbar[i] : 0.0)
            ncx = phys[g, s, L]
            rcx = _hm_drho(nu, ncx, hm.ctr[c], hm.cmu[c])
            Cmx += hm.ccap[c] * rcx
            gpx += (hm.calpha[c] * ncx) - rcx
        end
        Ctx = Cmx + (Cpv * gpx)
        gx = (Dx - (gam * Ctx)) / Ct
        fsx = (fT * Tx) + (fp * px)
        hsx = (gT * Tx) + (gp * px)
        etax = -(((fsx / D) - ((fs * Dx) / (D * D))) + hsx)
        kapx = Rv * ((((fsx * T) + (fs * Tx)) / D) - ((fs * T * Dx) / (D * D)))
        return Tx, gx, etax, kapx
    end
end

"""
    _hm_ct(rd, C_vt, rho_t, rho_v, rho_liq, rho_ice) -> C_t

The heat capacity the energy retrieval's own pressure sensitivity reads: `C_t = C_den − D`,
`C_den = ρ_d C_pd + (ρ_t − ρ_d) C_pv − ρ_liq (C_pv − C_l) − ρ_ice (C_pv − C_i)` the denominator
of `retrieve_temperature` (with the DERIVED anchor `ρ_t = ρ_d + Σ α_k ν_k` and the condensate as
the retrieval reads it), `D = ρ_d R_d + ρ_v R_v`:

    C_t = ρ_d C_vt + C_pv (ρ_t − ρ_d − ρ_v − ρ_liq − ρ_ice),

`ρ_d C_vt` plus the anchor's gap to the recovered partition (zero on the affine branch of every
transform; the lobe and knee water). `γ = D/C_t` is `R_m/C_vt` wherever the gap is zero, and
keeps `δT_eos = δT_energy` exactly where it is not.
"""
@inline _hm_ct(rd, C_vt, rho_t, rho_v, rho_liq, rho_ice) =
    (rd * C_vt) + (Cpv * ((((rho_t - rd) - rho_v) - rho_liq) - rho_ice))

# ── The heat leg (Stage C) ─────────────────────────────────────────────────────────────────

"""
    _hm_drho(nu, nu_x, tr, mu) -> ∂x ρ

The horizontal gradient of the density a transformed water slot stands for — the VAPOR and the
condensates alike (one rule, so the heat leg, the water leg's `T_x` and the composition
gradient cannot diverge): `ν_x` under `:none`, else `ν_x / bhyp'(ρ)` at the recovered
`ρ = recover_total(ν)`, and `0` where `:bhyp` clips (`ν ≤ 0`: the recovered `ρ ≡ 0` there is
flat, whatever the control variable does). `ν` is the slot plus its reference (`ν̄_v`, `ν̄_c`).
Only a FIRST derivative: the transform's curvature `μ²ρ_x²/(ρ+μ)³` (`1/μ` at the clip) is a
pointwise sample no weak `E_t` ever sees, and no weak leg reads it (crash_diag, 2026-12-08).
"""
@inline function _hm_drho(nu::Float64, nu_x::Float64, tr::Symbol, mu::Float64)
    tr === :none && return nu_x
    (tr === :bhyp && nu <= 0.0) && return 0.0
    return nu_x / dbhyp(recover_total(nu, tr, mu), mu)
end

"""
    _hm_dsat(T, p) -> (∂T ρ_vs,T, ∂p ρ_vs,T, ∂T ρ_vs,p, ∂p ρ_vs,p)

The state partials of the saturation coefficients the `Q_ss` partners use (`drho_vsat_dT`,
`drho_vsat_dp` at `(T, p/100 hPa)`, the driver's `drvs_dT`, `drvs_dp`; `p` in Pa, the
p-partials per Pa). ANALYTIC (2026-12-09; it was eight centred-difference calls, sixteen
exponentials): with Buck's `e = f_w(T, p) e_w(T)`, `f_w = 1 + A + p_h (B + C T_c²)` (linear in
`p`, so `∂p ρ_vs,p = 0`), `e_w = a exp(φ)`, `φ = (b − T_c/d) T_c/(T_c + c)`,

    ρ_vs,T  = 100 e_T/(R_v T) − ρ_vs/T,         ρ_vs,p = e_w (B + C T_c²)/(R_v T),
    ∂T ρ_vs,T = 100 [e_TT − 2 e_T/T + 2 e/T²]/(R_v T),
    ∂p ρ_vs,T = [e_w′ (B + C T_c²) + 2 C T_c e_w − e_w (B + C T_c²)/T]/(R_v T) = ∂T ρ_vs,p,

`e_w′ = e_w φ′`, `e_w″ = e_w (φ′² + φ″)`, `φ″ = −2(1/d + φ′)/(T_c + c)`. With `T_x`, `p_x` they
give `∂x ρ_vs,T`, `∂x ρ_vs,p` by the chain rule — first spatial derivatives only.
"""
@inline function _hm_dsat(T::Float64, p::Float64)
    ph = 0.01 * p
    Tc = T - 273.15
    A = 7.2e-4; B = 3.20e-6; C = 5.9e-10
    a = 6.1121; b = 18.729; c = 257.87; d = 227.3
    M = Tc + c
    phi = ((b - (Tc / d)) * Tc) / M
    phi1 = ((b - ((2.0 * Tc) / d)) * M - ((b - (Tc / d)) * Tc)) / (M * M)
    phi2 = -2.0 * ((1.0 / d) + phi1) / M
    ew = a * exp(phi)
    ew1 = ew * phi1
    ew2 = ew * ((phi1 * phi1) + phi2)
    BC = B + (C * Tc * Tc)
    fw = 1.0 + A + (ph * BC)
    fw1 = 2.0 * ph * C * Tc
    fw2 = 2.0 * ph * C
    e = fw * ew
    eT = (fw1 * ew) + (fw * ew1)
    eTT = ((fw2 * ew) + (2.0 * fw1 * ew1)) + (fw * ew2)
    RT = Rv * T
    fT = 100.0 * ((eTT - ((2.0 * eT) / T)) + ((2.0 * e) / (T * T))) / RT
    gT = (((ew1 * BC) + (2.0 * C * Tc * ew)) - ((ew * BC) / T)) / RT
    return fT, gT, gT, 0.0
end

"""
    _hmix_weak_heat_fill!(hm, phys, gridpoints, colstart, Kc, Pr_t,
                          Tk, rho_d, p, rho_v, C_vt, rho_t, rho_liq, rho_ice, drvs_dT, drvs_dp)

One column of the weak HEAT leg, state n (`Khdiff_heat < 0`: `K/Pr_t` the column's
`Kc/Pr_t`; `Khdiff_heat > 0`: the constant `hm.khc`, Stage CK). The energy flux is the moist
entropy flux AT FIXED COMPOSITION,

    F_E = ρ_d T (K/Pr_t) (∂s_t − Σ_k ŝ_k ∂q_k),   ŝ_k = ∂s_t/∂q_k |_{T, ρ_d},

which never moves latent energy: the water leg carries the energy of the water it moves
(`Σ e_k α_k F_k`), so the literal `ρ_d T K ∂s_t` counted the vapor's `T s_v − R_v T ≈ L_v`
twice (+2.44e6 J per kg of vapor convergence at uniform T, measured). With the model's entropy
(`moist_entropy_total`: `s_t = (C_vd + q_v C_vv + q_l C_l + q_i C_i) ln(T/T₀) − R_d ln(ρ_d/ρ_d0)
− q_v R_v ln(q_v ρ_d/ρ_v0) + q_v L_v0/T₀`), holding every `q_k` fixed,

    ∂s_t|_q = C_vt T_x/T − (R_d + q_v R_v) ρ_d,x/ρ_d,

and with the equation of state `p = T (ρ_d R_d + ρ_v R_v) = ρ_d R_m T`

    F_E = (K/Pr_t) (ρ_d C_vt T_x − (p/ρ_d) ρ_d,x),   T_x = (p_x − T D_x)/D,           (1)

`D = ρ_d R_d + ρ_v R_v` (`C_vt` the local moist heat capacity per unit dry mass, condensate
included). In the dry limit (`q ≡ 0`) it is the dry leg's `ρ_d T K ∂x s_d`, `s_d = C_vd ln p −
C_pd ln ρ_d`. Both identities are checked in test/test_horizontal_mixing_weak.jl. A vapor
gradient at uniform `T` and `ρ_d` gives `F_E = 0` exactly: no heat, which is the point.

`E_t` receives the WEAK divergence of `F_E` (the field `nf`, the same channel as the water
leg's energy flux), so `∫E_t` is conserved to rounding for any `K`. The pressure and `Q_ss`
take the heating `Q = ∇·F_E` through `dp = γ Q`, `dQ_ss = β Q`,

    γ = D/C_t,   β = −(ρ_vs,T/D + ρ_vs,p) γ

(`C_t = ρ_d C_vt` plus the anchor's gap, `_hm_ct`: `γ = R_m/C_vt` and these are the `QDOT_TH`
route's partners wherever the gap is zero; with the gap, `δp = γ δE_t` is what keeps `T_eos =
T_energy`, 2026-12-09), ALSO in weak form, tested against the same `B_i` as `E_t`:

    b_p,i = −Δt Σ_q W_q (B_i γ)′ F_E = −Δt Σ_q W_q [B_i′ γ + B_i γ_x] F_E          (2)

(and `β` for `Q_ss`; the box adds y). On the cylinder the weight `W_q` already carries `r`:
the weak form of `γ (1/r)∂r(r F)` against `B_i` with weight `r` is `−∫ r (γ B_i)′ F dr` (the
axis term vanishes with `r`, the wall's with `F`), so (2) needs no `1/r` term. `γ F_E` goes to
the derivative B-sum (`PFx`, `PFy`) and `−γ_x F_E` to the value B-sum (`P`), with

    γ_x = (D_x − γ C_t,x)/C_t,   β_x = γ_x η + γ η_x,   η = −(ρ_vs,T/D + ρ_vs,p)

(`_hm_pcoef`, shared with the water leg),

`ρ_vs,·,x` by the chain rule from `T_x`, `p_x` (`_hm_dsat`). Only FIRST derivatives: no
`T_xx`, `ρ_xx`, `ρ_v,xx` and no `K_x` (so the box no longer drops a `∇K` term). With constant
`γ` (no water), `δp = γ δE_t` to rounding. Every water density gradient goes through
`_hm_drho` (the recovered density: zero where the bhyp vapor or condensate clips). Before
2026-12-08 the partner was the pointwise `γ ∂x F_E` from second derivatives, whose vapor
curvature `ρ_v,x²/μ` at the clip was a false cooling that crashed the 2-D RCE.

The DG/FV condensate has no spline derivative, so its `c_k ρ_k,x` is DROPPED from
`∂x(ρ_d C_vt)`: that error is confined to the partners' `γ_x`, `β_x` (it enters `F_E` only
through `C_vt`, exactly), never to `E_t`.

The fluxes ADD to what the water leg wrote this step (it runs first) and assign when it is off.
`@noinline` on plain arrays and one mutable struct (the compile-cost rule).
"""
@noinline function _hmix_weak_heat_fill!(hm::HMixWeak, phys::Array{Float64,3},
                                         gridpoints::Matrix{Float64}, colstart::Int,
                                         Kc::Vector{Float64}, Pr_t::Float64,
                                         Tk::Vector{Float64},
                                         rho_d::Vector{Float64}, p::Vector{Float64},
                                         rho_v::Vector{Float64}, C_vt::Vector{Float64},
                                         rho_t::Vector{Float64}, rho_liq::Vector{Float64},
                                         rho_ice::Vector{Float64}, drvs_dT::Vector{Float64},
                                         drvs_dp::Vector{Float64})
    box = hm.kind >= 3; rlr = hm.kind == 4      # the second direction: y, or λ (× 1/r)
    nf = hm.nf; irv = hm.irv
    ip = hm.ip; ird = hm.ird
    Fx = hm.Fx; Fy = hm.Fy; P = hm.P; PFx = hm.PFx; PFy = hm.PFy
    add = hm.water
    kc = hm.khc
    @inbounds for i in eachindex(Tk)
        g = colstart + i - 1
        T = Tk[i]; rd = rho_d[i]; rv = rho_v[i]; pr = p[i]
        K = kc > 0.0 ? kc : Kc[i] / Pr_t
        D = (rd * Rd) + (rv * Rv)
        Cm = rd * C_vt[i]
        pod = pr / rd
        Ct = _hm_ct(rd, C_vt[i], rho_t[i], rv, rho_liq[i], rho_ice[i])
        gam = D / Ct
        fs = drvs_dT[i]; hs = drvs_dp[i]
        eta = -((fs / D) + hs)
        bet = gam * eta
        fT, fp, gT, gp = _hm_dsat(T, pr)
        nuv = phys[g, irv, _HM_V] + hm.nu_vbar[i]
        # x
        Tx, gx, etax, _ = _hm_pcoef(hm, phys, g, i, _HM_X, nuv, T, D, Ct, gam, fs, hs,
                                    fT, fp, gT, gp)
        FE = K * ((Cm * Tx) - (pod * phys[g, ird, _HM_X]))
        bx = (gx * eta) + (gam * etax)
        Fx[g, nf] = add ? Fx[g, nf] + FE : FE
        PFx[g, 1] = add ? PFx[g, 1] + (gam * FE) : gam * FE
        PFx[g, 2] = add ? PFx[g, 2] + (bet * FE) : bet * FE
        vp = -(gx * FE); vq = -(bx * FE)
        if box
            Ty, gy, etay, _ = _hm_pcoef(hm, phys, g, i, _HM_Y, nuv, T, D, Ct, gam, fs, hs,
                                        fT, fp, gT, gp)
            my = rlr ? 1.0 / gridpoints[g, 1] : 1.0
            Ty *= my; gy *= my; etay *= my
            FEy = K * ((Cm * Ty) - (pod * (phys[g, ird, _HM_Y] * my)))
            by = (gy * eta) + (gam * etay)
            Fy[g, nf] = add ? Fy[g, nf] + FEy : FEy
            PFy[g, 1] = add ? PFy[g, 1] + (gam * FEy) : gam * FEy
            PFy[g, 2] = add ? PFy[g, 2] + (bet * FEy) : bet * FEy
            vp -= gy * FEy; vq -= by * FEy
        end
        P[g, 1] = add ? P[g, 1] + vp : vp
        P[g, 2] = add ? P[g, 2] + vq : vq
    end
    hm.ready = true
    return nothing
end

# ── The momentum leg (Stage 2) ─────────────────────────────────────────────────────────────

"""
    _hm_rho(hm, phys, g, i, rd, L) -> ρ, or one of its derivative layers

The spline-carried total density the momentum leg weights with, `ρ = ρ_d + Σ_k α_k ν_k` over
the spline water-mass slots (`hm.rslots`: the derived anchor's members the splines carry; an
FV/DG condensate has no spline derivative and is left out), at row `g` (level `i`): its value
(`L = _HM_V`, `rd` the total dry density, the references added) or a derivative layer (the
references carry no horizontal derivative).
"""
@inline function _hm_rho(hm::HMixWeak, phys::Array{Float64,3}, g::Int, i::Int, rd::Float64,
                         L::Int)
    @inbounds begin
        if L == _HM_V
            r = rd
            for j in eachindex(hm.rslots)
                rf = hm.rref[j]
                r += hm.ralpha[j] * (phys[g, hm.rslots[j], _HM_V] +
                                     (rf == 1 ? hm.nu_vbar[i] : rf == 2 ? hm.nu_cbar[i] : 0.0))
            end
            return r
        end
        r = phys[g, hm.ird, L]
        for j in eachindex(hm.rslots)
            r += hm.ralpha[j] * phys[g, hm.rslots[j], L]
        end
        return r
    end
end

"""
    _hmix_weak_mom_fill!(hm, phys, gridpoints, colstart, Kc, Tk, rho_d, rho_v, C_vt, rho_t,
                         rho_liq, rho_ice, drvs_dT, drvs_dp)

One column of the weak MOMENTUM leg (Smagorinsky, `K = Kc`, Stage 2, 2026-12-09; or the
constant `K = hm.kmc`, Stage CK), state n. The velocity
components mix in DENSITY-WEIGHTED weak form, `ρ φ̇ = ∇·(ρ K ∇φ)` (`ρ` the spline-carried total
density, `_hm_rho`: the derived `ρ_t` without an FV/DG condensate — the inertial density of the
momentum equations), tested against `B_i/ρ`:

    b_i = −Δt Σ_q W_q (B_i/ρ)′ ρ K φ_x = −Δt Σ_q W_q [B_i′ − B_i ρ_x/ρ] K φ_x          (1)

(`MFx = K φ_x` to the derivative B-sum, `MV = (ρ_x/ρ) K φ_x` to the value B-sum; the box adds
y), so `Σ_q W_q ρ φ̇` vanishes to rounding wherever `ρ` lies in the component's spline space:
the momentum `∫ρ u` of the slice's u and w, the box's w and the cylinder's w (radial weight).
THE BOX's u and v (since 2026-12-24; typ 6, 7) take the deviatoric stress of the cylinders with
no curvature terms, `D1 = u_x − v_y`, `D2 = u_y + v_x`, `τ_xx = −τ_yy = ρK D1`, `τ_xy = ρK D2`,

    ρ u̇ = ∂_x τ_xx + ∂_y τ_xy:   MFx = K D1,  MFy =  K D2,  MV = (ρ_x K D1 + ρ_y K D2)/ρ,
    ρ v̇ = ∂_x τ_xy + ∂_y τ_yy:   MFx = K D2,  MFy = −K D1,  MV = (ρ_x K D2 − ρ_y K D1)/ρ,

tested against `B/ρ`, so `∫ρ u`, `∫ρ v` vanish to rounding as before. At constant `ρK` the
divergence is `ρK(∇²u, ∇²v)` for EVERY flow (the cross derivatives cancel, no non-divergence
needed); a y-invariant state gives the slice's rows, `∂_x(ρK u_x)`, `∂_x(ρK v_x)`. The Laplacian
rows they replaced (`∇·(ρK ∇u)`) are the stress `ρK ∇u`, not symmetric: a rigid rotation then
feels a torque wherever `ρK` varies, and is heated at `2ρK Ω²`.
The plain weak `∂x(K φ_x)` would not conserve it (1.1e-2 of the gross offline). On the CYLINDER
the radial wind takes the radial row of the DEVIATORIC stress `τ = 2ρK D` (since 2026-12-10;
wavenumber 0 of the RLR set's, see "THE RLR CYLINDER" below), `D1 = u_r − u/r`, `τ_rr = −τ_λλ =
ρK D1`, `ρ u̇ = (1/r)∂r(r τ_rr) + τ_rr/r`, tested against `B_i/ρ`: `MFx = K D1`, `MV = (ρ_r/ρ) K D1
+ K D1/r` (radial momentum has no conservation law); with constant `ρK` it is the vector
Laplacian's r-component, the row the set carried before. The TANGENTIAL wind takes the
angular-momentum (stress) form,

    ρ r² v̇ = ∂r(ρ r³ K S),   S = ∂r(v/r),
    b_i = −Δt Σ_q W_q (B_i/ψ)′ G/r,   G = ρ r³ K S,                                       (2)

(`MFx = G/(r ψ)`, `MV = ψ_r G/(r ψ²)`; with constant `ρ`, `K` both reduce to the strong forms'
`K(u_rr + u_r/r − u/r²)`, `K(v_rr + v_r/r − v/r²)`, `K(w_rr + w_r/r)`). `ψ` is the spline of `ρ r`
in v's own space whose coefficients are `ρ`'s times the Greville abscissae, `ψ = Σ_j ξ_j a_j B_j`,
which is LOCAL in the layers the column carries (an identity of the uniform cubic B-spline):

    ψ   = r ρ + (h²/3) ρ_r − (h⁴/6) t²(1 − t)² ρ_rrr,
    ψ_r = ρ + r ρ_r + (h²/3) ρ_rr − (h³/3) t(1 − t)(1 − 2t) ρ_rrr,

`t` the position in the cell, `ρ_rrr` the cell's constant third derivative from the curvature
layer at its first and last mish columns (`ψ − r ρ = O(h² ρ_r)`). `Σ_q W_q ψ v̇`, the angular
momentum `∫ r ψ v dr ≈ ∫ ρ r² v dr`, then vanishes to rounding wherever `ψ` is in v's space
(the axis: `ψ(0) = (h²/3) ρ_r(0) = 0` under the scalars' zero-gradient axis rule); at a wall it
is the wall torque.

ENERGY. `E_t` (total energy, the kinetic included) is untouched: the kinetic energy the leg
removes is returned as DIRECT heating of the internal energy, the positive-definite dissipation

    Φ = ρ K |∇φ|²      (slice u_x² + w_x²; box D1² + D2² + w_x² + w_y²; cylinder
                        (u_r − u/r)² + (v_r − v/r)² + w_r², the deviatoric D1² + D2²),

through the pressure and `Q_ss`, `P += γ Φ`, `β Φ` (`γ = D/C_t`, `_hm_ct`, `β = η γ`), the value
B-sum. First derivatives only (the cylinder's `ψ` reads the density's curvature layer, a smooth
spline quantity). It replaces the strong `K∇²u` in the AB3 tendency and the `FRIC_KE` sink of
`E_t` (the resolved KE handed to a subgrid reservoir the model does not carry).

THE RLR CYLINDER (kind 4, 2026-12). The horizontal stress is the DEVIATORIC one, `τ = 2ρK D`,
`D` the traceless part of the horizontal-plane strain:

    D1 = u_r − u/r − v_λ/r = 2 D_rr = −2 D_λλ,   D2 = u_λ/r + v_r − v/r = 2 D_rλ,
    τ_rr = −τ_λλ = ρK D1,   τ_rλ = τ_λr = ρK D2.

It is the ONLY stress linear in ∇u that is symmetric (so it exerts no torque: angular momentum
is conserved) and isotropic (frame-indifferent) whose divergence at constant ρK is the vector
Laplacian the strong form mixes, K(∇²u − u/r² − (2/r²)v_λ, ∇²v − v/r² + (2/r²)u_λ) — the family
`∇u + α(∇uᵀ − (∇·u) I)` all have that divergence (the second term is divergence-free at constant
coefficients) and is symmetric only at α = 1. Its dissipation is a sum of squares with every
cylindrical gradient term, `Φ = τ:∇u = ρK (D1² + D2²) ≥ 0`, zero exactly for the rigid motions
(rotation `v = Ωr`, translation across the axis) and the isotropic expansion. The rows, weak:

    u (typ 4):  ρ u̇ = (1/r)∂_r(r τ_rr) + (1/r)∂_λ τ_rλ + τ_rr/r,   tested against B/ρ:
        MFx = K D1,  MFy = K D2,  MV = (ρ_r/ρ) K D1 + (ρ_λ/(rρ)) K D2 + K D1/r;
    v (typ 5):  ρ r² v̇ = ∂_r(r² τ_rλ) + r ∂_λ τ_λλ,   tested against B/ψ:
        MFx = r τ_rλ/ψ,  MFy = r τ_λλ/ψ,  MV = (ψ_r r τ_rλ + ψ_λ τ_λλ)/ψ²,

(ρ_λ, ψ_λ the raw ∂λ; `MFy` is the azimuthal channel's, tested against (B/r) ∂_λ e), w (typ 1)
the density-weighted scalar Laplacian with the azimuthal flux `K w_λ/r`. `ψ` is the Greville
spline of `ρ r` from the tile pre-pass (`_hm_rlr_psi!`), so `Σ W ψ v̇` (the angular momentum,
wavenumber 0 of ψ v) vanishes to rounding where ψ is in v's space. At constant ρ, K the rows are
the strong vector Laplacian (checked term by term). AT WAVENUMBER 0 every row is the
axisymmetric set's (typ 2, 3, 1) and so is the heating ρK(D1² + D2²): since 2026-12-10 the
axisymmetric u row (typ 2) is this one, `MFx = K D1`, `MV = (ρ_r/ρ) K D1 + K D1/r`, `D1 = u_r −
u/r`. The vector-Laplacian row it replaced, `(1/r)∂_r(r ρK u_r) − ρK u/r²` (heating ρK(u_r² +
u²/r²)), differs by `−(ρK)_r u/r` (zero at constant ρK) and is the wavenumber-0 row of no
stress `a·2S + b(∇·u)I` with local scalar coefficients: v's row fixes `a = ρK`; the u row is
then `2[(1/r)∂_r(r a u_r) − a u/r²] + ∂_r(bθ)`, `θ = u_r + u/r`, and matching the old row for
every u needs `b = −a` from the u_rr terms, after which `−a_r u/r` is left over (the old row is
the stress `ρK diag(u_r, u/r)`, i.e. ρK times the strain's diagonal, not 2ρK D's). The
deviatoric row's heating is positive for every state; zero for rigid rotation and the isotropic
expansion `u = c r` (D1 = 0), which the old row heated at ρK·2c².

`@noinline` on plain arrays and one mutable struct (the compile-cost rule). It ADDS to the
partners the water and heat legs wrote this step (they run first) and assigns when they are off.
"""
@noinline function _hmix_weak_mom_fill!(hm::HMixWeak, phys::Array{Float64,3},
                                        gridpoints::Matrix{Float64}, colstart::Int,
                                        Kc::Vector{Float64}, Tk::Vector{Float64},
                                        rho_d::Vector{Float64}, rho_v::Vector{Float64},
                                        C_vt::Vector{Float64}, rho_t::Vector{Float64},
                                        rho_liq::Vector{Float64}, rho_ice::Vector{Float64},
                                        drvs_dT::Vector{Float64}, drvs_dp::Vector{Float64})
    # `box`: a second horizontal direction (y, or RLR's λ: the raw ∂λ layer times 1/r)
    box = hm.kind >= 3; cyl = hm.kind == 2; rlr = hm.kind == 4
    dev = hm.kind == 3 && hm.mtyp[1] == 6       # the box's deviatoric stress
    rlr && (hm.psi_ok || _hm_no_prepass())
    MFx = hm.MFx; MFy = hm.MFy; MV = hm.MV; P = hm.P; PSI = hm.PSI
    iu = hm.iu; iv = hm.iv
    add = hm.water || hm.heat
    kD = length(Tk)
    h = hm.hx; mub = hm.mubar
    # the cell of this column (tile rows: k fastest) and its first and last mish columns
    cell = div(div(colstart - 1, kD), mub)
    g1c = (cell * mub) * kD; g3c = ((cell * mub) + (mub - 1)) * kD
    xc = hm.x0 + (cell * h)
    kc = hm.kmc
    @inbounds for i in eachindex(Tk)
        g = colstart + i - 1
        rd = rho_d[i]; rv = rho_v[i]
        K = kc > 0.0 ? kc : Kc[i]
        rho = _hm_rho(hm, phys, g, i, rd, _HM_V)
        rx = _hm_rho(hm, phys, g, i, rd, _HM_X)
        my = rlr ? 1.0 / gridpoints[g, 1] : 1.0
        ry = box ? _hm_rho(hm, phys, g, i, rd, _HM_Y) * my : 0.0
        Phi = 0.0
        # RLR: the deviatoric strain, D1 = u_r − u/r − v_λ/r (= 2D_rr), D2 = u_λ/r + v_r − v/r
        # (= 2D_rλ), shared by the u and v rows
        D1 = 0.0; D2 = 0.0
        if rlr
            r = gridpoints[g, 1]
            u = phys[g, iu, _HM_V]; v = phys[g, iv, _HM_V]
            D1 = ((phys[g, iu, _HM_X] - (u / r)) - (phys[g, iv, _HM_Y] / r))
            D2 = (((phys[g, iu, _HM_Y] / r) + phys[g, iv, _HM_X]) - (v / r))
        elseif dev
            # the box: D1 = u_x − v_y (= 2D_xx = −2D_yy), D2 = u_y + v_x (= 2D_xy)
            D1 = phys[g, iu, _HM_X] - phys[g, iv, _HM_Y]
            D2 = phys[g, iu, _HM_Y] + phys[g, iv, _HM_X]
        end
        for m in 1:hm.nm
            s = hm.mslot[m]; typ = hm.mtyp[m]
            fx = phys[g, s, _HM_X]
            if typ == 4
                # RLR u: the radial row of τ = 2ρK D, tested against B/ρ (τ_rr = ρK D1 =
                # −τ_λλ, τ_rλ = ρK D2): MFx = τ_rr/ρ, MFy = τ_rλ/ρ, MV = ρ_r τ_rr/ρ² +
                # (ρ_λ/r) τ_rλ/ρ² + τ_rr/(ρ r); the dissipation ρK(D1² + D2²), counted here once
                r = gridpoints[g, 1]
                F1 = K * D1; F2 = K * D2
                MFx[g, m] = F1
                MFy[g, m] = F2
                MV[g, m] = (((rx / rho) * F1) + ((ry / rho) * F2)) + (F1 / r)
                Phi += rho * ((F1 * D1) + (F2 * D2))
            elseif typ == 5
                # RLR v: the angular-momentum form, ρ r² v̇ = ∂_r(r² τ_rλ) + r ∂_λ τ_λλ tested
                # against B/ψ: MFx = r τ_rλ/ψ, MFy = r τ_λλ/ψ, MV = ψ_r r τ_rλ/ψ² + ψ_λ τ_λλ/ψ²
                # (ψ_λ raw); ψ from the pre-pass plus the reference's r ρ̄
                r = gridpoints[g, 1]
                rbar = _hm_rho_ref(hm, i, rd - phys[g, hm.ird, _HM_V])
                psi = PSI[g, _HM_PSI_V] + (r * rbar)
                psir = PSI[g, _HM_PSI_R] + rbar
                psil = PSI[g, _HM_PSI_L]
                trl = rho * (K * D2)                  # τ_rλ
                tll = -(rho * (K * D1))               # τ_λλ
                MFx[g, m] = (r * trl) / psi
                MFy[g, m] = (r * tll) / psi
                MV[g, m] = ((psir * (r * trl)) + (psil * tll)) / (psi * psi)
            elseif typ == 3
                # the cylinder's v: the angular-momentum form with the local spline ψ of ρ r
                r = gridpoints[g, 1]
                v = phys[g, s, _HM_V]
                rxx = _hm_rho(hm, phys, g, i, rd, _HM_XX)
                g1 = g1c + i; g3 = g3c + i
                rxxx = (_hm_rho(hm, phys, g3, i, rd, _HM_XX) - _hm_rho(hm, phys, g1, i, rd, _HM_XX)) /
                       (gridpoints[g3, 1] - gridpoints[g1, 1])
                t = (r - xc) / h
                omt = 1.0 - t
                psi = ((r * rho) + (((h * h) / 3.0) * rx)) - ((((h * h) * (h * h)) / 6.0) * ((t * t) * (omt * omt)) * rxxx)
                psir = ((rho + (r * rx)) + (((h * h) / 3.0) * rxx)) -
                       ((((h * h) * h) / 3.0) * ((t * omt) * (1.0 - (2.0 * t))) * rxxx)
                sv = fx - (v / r)                       # r S = v_r − v/r
                Gr = (rho * r) * (K * sv)               # G/r = ρ r² K S
                MFx[g, m] = Gr / psi
                MV[g, m] = (psir * Gr) / (psi * psi)
                Phi += rho * K * (sv * sv)
            elseif typ == 2
                # the axisymmetric cylinder's u: wavenumber 0 of the RLR row (typ 4), the
                # deviatoric stress's radial row with D1 = u_r − u/r (τ_rr = −τ_λλ = ρK D1),
                # ρ u̇ = (1/r)∂_r(r τ_rr) + τ_rr/r tested against B/ρ; heating ρK D1² (the v
                # row adds ρK D2², D2 = v_r − v/r)
                r = gridpoints[g, 1]
                d1 = fx - (phys[g, s, _HM_V] / r)
                F1 = K * d1
                MFx[g, m] = F1
                MV[g, m] = ((rx / rho) * F1) + (F1 / r)
                Phi += rho * (F1 * d1)
            elseif typ == 6
                # the box's u: the x row of τ = 2ρK D tested against B/ρ (τ_xx = ρK D1 = −τ_yy,
                # τ_xy = ρK D2); the dissipation ρK(D1² + D2²), counted here once
                F1 = K * D1; F2 = K * D2
                MFx[g, m] = F1
                MFy[g, m] = F2
                MV[g, m] = ((rx / rho) * F1) + ((ry / rho) * F2)
                Phi += rho * ((F1 * D1) + (F2 * D2))
            elseif typ == 7
                # the box's v: the y row, ρ v̇ = ∂_x τ_xy + ∂_y τ_yy tested against B/ρ
                F1 = K * D1; F2 = K * D2
                MFx[g, m] = F2
                MFy[g, m] = -F1
                MV[g, m] = ((rx / rho) * F2) - ((ry / rho) * F1)
            else
                F = K * fx
                MFx[g, m] = F
                mv = (rx / rho) * F
                Phi += rho * (F * fx)
                if box
                    fy = phys[g, s, _HM_Y] * my
                    Fy = K * fy
                    MFy[g, m] = Fy
                    mv += (ry / rho) * Fy
                    Phi += rho * (Fy * fy)
                end
                MV[g, m] = mv
            end
        end
        # the dissipation heats the internal energy at fixed E_t: dp = γ Φ, dQ_ss = β Φ
        D = (rd * Rd) + (rv * Rv)
        gam = D / _hm_ct(rd, C_vt[i], rho_t[i], rv, rho_liq[i], rho_ice[i])
        bet = -((drvs_dT[i] / D) + drvs_dp[i]) * gam
        P[g, 1] = add ? P[g, 1] + (gam * Phi) : gam * Phi
        P[g, 2] = add ? P[g, 2] + (bet * Phi) : bet * Phi
    end
    hm.ready = true
    return nothing
end

"The ψ pre-pass did not run this step (`hmix_weak_prepass!`)."
@noinline _hm_no_prepass() =
    error("the RLR weak momentum leg needs `hmix_weak_prepass!(mtile)` after the tile " *
          "transform and before the column loop (it builds ψ, the spline of ρ r): not run " *
          "this step")

"""
    _hm_rho_ref(hm, i, rbar_d) -> ρ̄

The reference (z-only) part of the momentum density at level `i`: `ρ̄_d` (`rbar_d`) plus the
water slots' references `Σ α_k ν̄_k` (`ν̄_v`, `ν̄_c`): what `_hm_rho` adds to the slots' values.
Its Greville spline is `r ρ̄` exactly (`Σ_m ξ_m B_m = r`), so the RLR ψ is the pre-pass's slot
part plus `r ρ̄` (and `∂_r ψ` plus `ρ̄`).
"""
@inline function _hm_rho_ref(hm::HMixWeak, i::Int, rbar_d::Float64)
    r = rbar_d
    @inbounds for j in eachindex(hm.rslots)
        rf = hm.rref[j]
        rf == 0 && continue
        r += hm.ralpha[j] * (rf == 1 ? hm.nu_vbar[i] : hm.nu_cbar[i])
    end
    return r
end

"""
    _hmix_weak_guard(hm, Kc)

The explicit-stability guard of the weak legs, every one of them ONE forward-Euler application
in spectral space per step (water, heat and momentum): the largest effective diffusivity of
the legs that run, `K_eff = max(kfac · max K_smag, kwc, khc, mfac · kmc)` (`kfac` the largest
of `1/Pr_t`, `1/Sc_t` and the momentum's `mfac` among the VARIABLE-K legs, the column's `K_smag`
read only when one runs; `kwc`, `khc`, `kmc` the constant legs' K, Stage CK; `mfac` 1 except on
the cylinders, where it is the deviatoric momentum operator's measured spectral radius over the
scalar's, `_hm_rlr_lambda_mom` on RLR and `_hm_cyl_lambda_mom` on the axisymmetric set, and on
the box, `_hm_box_lambda_mom`, 1 with periodic faces, 1.25-1.5 between walls), and an
error if `K_eff
Δt (1/Δx² [+ 1/Δy²]) > HMIX_EULER_LIMIT`. Never caps K and never touches the state: an
unstable explicit step is a configuration error (smaller `ts`, a coarser `Ls` or a smaller
constant K), not something to be smoothed over.
"""
@inline function _hmix_weak_guard(hm::HMixWeak, Kc::Vector{Float64})
    km = 0.0
    if hm.kfac > 0.0
        @inbounds for i in eachindex(Kc)
            km = max(km, Kc[i])
        end
    end
    ke = max(hm.kfac * km, max(hm.kwc, max(hm.khc, hm.kmc * hm.mfac)))
    c = (ke * hm.dt) * hm.kdx2
    c > hm.klim && _hmix_weak_unstable(hm, ke, c)
    return nothing
end

@noinline function _hmix_weak_unstable(hm::HMixWeak, ke::Float64, c::Float64)
    src = ke == max(hm.kwc, max(hm.khc, hm.kmc * hm.mfac)) ?
          "the constant K (water $(hm.kwc), heat $(hm.khc), momentum $(hm.kmc) m²/s" *
          (hm.mfac == 1.0 ? ")" : " × $(hm.mfac), the momentum leg's factor)") :
          "the Smagorinsky K × $(hm.kfac) (for Pr_t/Sc_t" *
          (hm.mfac == 1.0 ? ")" : ", or the momentum leg's factor $(hm.mfac))")
    error("weak-form horizontal mixing is explicitly UNSTABLE on $(hm.where): K = $(ke) m²/s " *
          "($(src)) at ts = $(hm.dt) s gives K·Δt·Σ1/Δ² = $(c), above the forward-Euler " *
          "limit $(hm.klim) (src/horizontal_mixing_weak.jl, HMIX_EULER_LIMIT). K is never " *
          "capped: reduce ts, the length scale or the constant K.")
end
