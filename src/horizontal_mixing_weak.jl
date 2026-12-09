# ── Horizontal mixing in WEAK (integrated-by-parts) form, applied in spectral space ──────────
#
# The spline horizontal mixing legs of `mc_driver!` evaluate `K ∇²φ` pointwise at the mish and
# hand it to the AB3 multistep. With a variable `K` (Smagorinsky) that is not a flux divergence:
# the domain integral of the mixed quantity moves by `−∫ ∇K·∇φ` (test_horizontal_mixing_budget.jl
# measured −8e-2 of the gross for the vapor and −0.30 for the heat). This file holds the
# replacement for the VARIABLE-K legs, the WEAK FORM of the flux divergence on the Galerkin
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
# as well. The pressure and `Q_ss` partners need POINT values (they are nonlinear in the state):
# the pointwise analytic flux form `∂x F` (`K φ_xx + K_x φ_x [+ K φ_x / r]`) gives the thermal
# remainder of the carry, `qdot_w = Σ_k α_k F_k ∂x e_k + Σ_k e_k^int (α_k ν̇_k − real_k)`, and
# `dp = (R_m/C_vt) qdot_w + R_v T real_v`, `dQ_ss = real_v − ρ_vs,T dT − ρ_vs,p dp` (the MYNN
# vertical vapor leg's partners, `mc_mynn_bl.jl`). Those are B-summed (strong) and added at the
# same Euler time level. Where `∇K` is not available pointwise (the 3-D box: the strain's
# cross derivatives are not carried) the partners drop the `∇K·∇φ` term.
#
# THE HEAT LEG (Stage C, `Khdiff_heat < 0`) rides the same channel: its energy flux is the moist
# entropy flux at FIXED COMPOSITION, `F_E = (K/Pr_t)(ρ_d C_vt T_x − (p/ρ_d) ρ_d,x)`, added to the
# `E_t` field's flux (weak). Its `p`/`Q_ss` partners `γ ∇·F_E`, `β ∇·F_E` are weak as well,
# `−Σ W (B_i γ)′ F_E`, from first derivatives only (`_hmix_weak_heat_fill!`, where the identities
# are derived). It moves no latent energy: that is the water leg's.
#
# Constant K stays on the strong AB3 path (bitwise every constant-K reference); only the
# Smagorinsky sentinels (`Khdiff_water < 0`, `Khdiff_heat < 0`) take this one, on the RiRk
# slice / cylinder and the RRR box. The RLR cylinder keeps the strong form (its azimuthal flux
# would need a Fourier channel), as does a Chebyshev vertical. Forward Euler is explicit:
# `_hmix_weak_guard` refuses a step above `HMIX_EULER_LIMIT`.
#
using SparseArrays

# A LEAF in the include order (before semiimplicit.jl, because `ModelTile` carries the state
# concretely); the functions it calls from moist_compressible.jl resolve at call time.

"""
    HMixWeak

The tile's weak-form horizontal mixing state. Mutable so it crosses into `mc_driver!`'s
`@noinline` helper as ONE pointer (the `mc_water_mixing!` compile-cost rule). Inactive and
empty (`EMPTY_HMIX_WEAK`) unless a variable-K leg runs on a supported grid.

- `water`: the water leg is weak (`Khdiff_water < 0` on RiRk/RRR).
- `heat`: the heat leg is weak (`Khdiff_heat < 0` on RiRk/RRR; `_hmix_weak_heat_fill!`).
- `kind`: 1 the Cartesian slice, 2 the axisymmetric cylinder, 3 the RRR box.
- `slots`, `alpha`, `ecls`, `tr`, `mu`, `ref`: per mixed field (the water slots in order, then
  `E_t` last): the slot, the anchor weight (0 for numbers and habit moments), the energy class
  (0 none, 1 vapor, 2 liquid, 3 ice), the slot's transform and width, and its reference
  column (1 the vapor's `ν̄_v`, 2 the cloud's `ν̄_c`, 0 none).
- `Fx`, `Fy`: the pointwise fluxes of state n, `(npts, nf)` (`Fy` only on the box).
- `P`: the partner rates applied with the VALUE B-sum (`Si ⊗ Sj ⊗ Sk`), `(npts, 2)`: column 1
  the pressure, 2 `Q_ss`. The water leg writes its pointwise partners here; the heat leg adds
  the coefficient-gradient part of its weak partner, `−(γ_x F_E,x + γ_y F_E,y)` (and `β`).
- `PFx`, `PFy`: the heat leg's weak partner fluxes, applied with the DERIVATIVE B-sum like a
  field's flux, `(npts, 2)`: `γ F_E` (pressure) and `β F_E` (`Q_ss`), `γ = R_m/C_vt`,
  `β = −(ρ_vs,T/(ρ_d C_vt) + ρ_vs,p γ)` (`_hmix_weak_heat_fill!`; `PFy` on the box only, both
  empty without the heat leg). Per-step work: restart scratch.
- `cslots`, `ccap`, `ctr`, `cmu`, `cref`: the heat leg's spline-carried condensate MASS slots
  (cloud, rain, the three ice masses; not the FV/DG ones), their heat capacity (`C_l`, `C_i`),
  transform, width and reference column — the composition part of `∂x(ρ_d C_vt)`.
- `kfac`, `kdx2`, `klim`, `dt`, `where`: the explicit-stability guard (`_hmix_weak_guard`):
  the largest `1/Pr_t`, `1/Sc_t` of the legs that run, `1/Δx² (+ 1/Δy²)`, the limit
  `HMIX_EULER_LIMIT`, the step and the patch's description for the error.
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
    const cslots::Vector{Int}
    const ccap::Vector{Float64}
    const ctr::Vector{Symbol}
    const cmu::Vector{Float64}
    const cref::Vector{Int}
    const kfac::Float64
    const kdx2::Float64
    const klim::Float64
    const dt::Float64
    const where::String
    ready::Bool
end

const _HM_E0 = spzeros(Float64, 0, 0)

"The inactive weak-mixing state every other configuration carries."
const EMPTY_HMIX_WEAK = HMixWeak(false, false, false, 0, 0, 0, 0, 0, 0, 0, 0, Int[], Float64[], Int[],
                                 Symbol[], Float64[], Int[], Float64[], Float64[], 0, 0, 0, 0, 0, 0, 0, :none, 0.0,
                                 zeros(0, 0), zeros(0, 0), zeros(0, 2), zeros(0, 2), zeros(0, 2), _HM_E0, _HM_E0,
                                 _HM_E0, _HM_E0, _HM_E0, zeros(0, 0, 0), zeros(0, 0, 0),
                                 Int[], Float64[], Symbol[], Float64[], Int[], 0.0, 0.0, 0.0,
                                 0.0, "", false)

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
cylinder (both on the RiRk grid), 3 the RRR box, 0 where the weak form is not available (the
RLR cylinder, a Chebyshev vertical, every other set) and the strong form is kept.
"""
function hmix_weak_kind(model, tile)
    es = model.equation_set
    if tile isa RiRk_Grid
        es == "moist_compressible_XZ" && return 1
        es == "moist_compressible_axisym" && return 2
    elseif tile isa RRR_Grid
        es == "moist_compressible_RRR" && return 3
    end
    return 0
end

"""
    hmix_weak_water_on(model) -> Bool

The water leg's VARIABLE-K selector: the Smagorinsky sentinel `physical_params[:Khdiff_water] <
0`. A constant diffusivity (> 0) stays on the strong AB3 path.
"""
hmix_weak_water_on(model) = get(model.physical_params, :Khdiff_water, 0.0) < 0.0

"""
    hmix_weak_heat_on(model) -> Bool

The heat leg's VARIABLE-K selector: the Smagorinsky sentinel `physical_params[:Khdiff_heat] <
0`. A constant heat diffusivity (≥ 0) stays on the strong `ρ_d T K ∇²s_d` AB3 path.
"""
hmix_weak_heat_on(model) = get(model.physical_params, :Khdiff_heat, 0.0) < 0.0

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
"""
const HMIX_EULER_LIMIT = 0.18

"""
    mc_hmix_weak(model, tile, eb, fvw) -> HMixWeak

Setup path. The tile's weak-mixing state, or `EMPTY_HMIX_WEAK` (neither leg variable-K, or a
grid without the weak form). With the heat leg alone the only field is `E_t`. The water leg mixes the vapor
and, when they are spline-carried (not `fvw` slots), the cloud, rain, rain number and the twelve
ice slots — every slot the strong leg mixed except `Q_ss`, which takes the chain-rule partner
instead. `eb` (the tile's `EnergyBudget`) supplies the transforms and reference columns.
"""
function mc_hmix_weak(model, tile, eb, fvw)
    uses_pressure_reference(model.equation_set) || return EMPTY_HMIX_WEAK
    water = hmix_weak_water_on(model)
    heat = hmix_weak_heat_on(model)
    (water || heat) || return EMPTY_HMIX_WEAK
    kind = hmix_weak_kind(model, tile)
    kind == 0 && return EMPTY_HMIX_WEAK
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
    cslots = Int[]; ccap = Float64[]; ctr = Symbol[]; cmu = Float64[]; cref = Int[]
    cadd!(s, c, t, m, rf) = (s > 0 && !(s in fvs)) &&
        (push!(cslots, s); push!(ccap, c); push!(ctr, t); push!(cmu, m); push!(cref, rf))
    if heat
        haskey(V, "rho_c") && cadd!(mc_slot(V, "rho_c"), Cl, eb.ctr, eb.cmu, 2)
        haskey(V, "rho_r") && cadd!(mc_slot(V, "rho_r"), Cl, eb.rtr, eb.rmu, 0)
        if IS.i1_q > 0
            for q in (IS.i1_q, IS.i2_q, IS.i3_q)
                cadd!(q, Ci, eb.itr, eb.imu, 0)
            end
        end
    end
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
    else
        isp = tile.ibasis.data[1, 1].params
        ksp = tile.kbasis.data[1]
        Sj = _HM_E0; Sjd = _HM_E0
        jDim = 1; b_jDim = 1
    end
    Si = hmix_weak_bmatrix(isp, 0); Sid = hmix_weak_bmatrix(isp, 1)
    Sk = SparseMatrixCSC{Float64,Int}(ksp._sb_matrix)
    iDim = gp.iDim; kDim = gp.kDim; b_iDim = gp.b_iDim; b_kDim = gp.b_kDim
    size(Si) == (b_iDim, iDim) || error("mc_hmix_weak: the i B-sum is $(size(Si)), the tile's " *
                                        "spectral layout ($(b_iDim), $(iDim))")
    size(Sk) == (b_kDim, kDim) || error("mc_hmix_weak: the k B-sum is $(size(Sk)), not " *
                                        "($(b_kDim), $(kDim))")
    nu_vbar = copy(eb.nu_vbar)
    nu_cbar = copy(eb.nu_cbar)
    iv = haskey(V, "v") ? V["v"] : 0
    # the stability guard: the largest diffusivity factor of the legs that run, and the
    # inverse squared cell widths (x, and y on the box)
    pp = model.physical_params
    kfac = max(water ? 1.0 / get(pp, :Sc_t, 1.0) : 0.0, heat ? 1.0 / get(pp, :Pr_t, 1.0) : 0.0)
    kdx2 = 1.0 / (isp.DX * isp.DX)
    mg = model.grid_params
    where = "the patch i ∈ [$(mg.iMin), $(mg.iMax)] m (Δx = $(isp.DX) m)"
    if kind == 3
        kdx2 += 1.0 / (jsp.DX * jsp.DX)
        where *= ", j ∈ [$(mg.jMin), $(mg.jMax)] m (Δy = $(jsp.DX) m)"
    end
    return HMixWeak(true, water, heat, kind, iDim, jDim, kDim, b_iDim, b_jDim, b_kDim, nf, slots,
                    alpha, ecls, tr, mu, ref, nu_vbar, nu_cbar, iv, IS.rho_v, V["p"], V["rho_d"], V["u"], V["w"], V["Q_ss"], eb.vtr, eb.vmu,
                    zeros(npts, nf), kind == 3 ? zeros(npts, nf) : zeros(0, 0),
                    zeros(npts, 2), heat ? zeros(npts, 2) : zeros(0, 2),
                    (heat && kind == 3) ? zeros(npts, 2) : zeros(0, 2), Sk, Si, Sid, Sj, Sjd,
                    zeros(b_kDim, jDim, iDim), zeros(b_kDim, b_jDim, iDim),
                    cslots, ccap, ctr, cmu, cref, kfac, kdx2, HMIX_EULER_LIMIT, Float64(model.ts),
                    where, false)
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
every field's `−Δt (∂B_x-sum F_x + ∂B_y-sum F_y)` into its slot, the partners' value
`Δt B-sum` (`P`) into `p` and `Q_ss`, and with the heat leg its weak partner fluxes' `−Δt
∂B-sum` (`PFx`, `PFy`) into the same two. A no-op unless the columns filled the fluxes
this step (`hm.ready`), which it then clears.
"""
function hmix_weak_apply!(hm::HMixWeak, spec::AbstractMatrix{Float64}, dt::Float64)
    hm.ready || return nothing
    for f in 1:hm.nf
        s = hm.slots[f]
        _hm_bsum!(spec, s, hm.Fx, f, -dt, hm.Sk, hm.Sj, hm.Sid, hm)
        hm.kind == 3 && _hm_bsum!(spec, s, hm.Fy, f, -dt, hm.Sk, hm.Sjd, hm.Si, hm)
    end
    _hm_bsum!(spec, hm.ip, hm.P, 1, dt, hm.Sk, hm.Sj, hm.Si, hm)
    _hm_bsum!(spec, hm.iqss, hm.P, 2, dt, hm.Sk, hm.Sj, hm.Si, hm)
    if hm.heat
        for (c, s) in ((1, hm.ip), (2, hm.iqss))
            _hm_bsum!(spec, s, hm.PFx, c, -dt, hm.Sk, hm.Sj, hm.Sid, hm)
            hm.kind == 3 && _hm_bsum!(spec, s, hm.PFy, c, -dt, hm.Sk, hm.Sjd, hm.Si, hm)
        end
    end
    hm.ready = false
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
    _hm_kgrad(kind, phys, g, Ls, K_min, r) -> ∂K_smag/∂x

The horizontal derivative of the Smagorinsky `K = max(Ls² √Q, K_min)` (`mc_smag_k!`) at row
`g`, from the carried u (and v) derivative slots: on the slice `Q = 2 u_x²`, on the cylinder
`Q = 2u_r² + 2(u/r)² + (v_r − v/r)²`. Zero on the floor and where `Q = 0`. The box returns 0:
its strain needs the cross derivatives `u_xy`, `v_xy`, which the grid does not carry, so its
pointwise partners drop the `∇K·∇φ` term.
"""
@inline function _hm_kgrad(kind::Int, phys::Array{Float64,3}, g::Int, Ls::Float64,
                           K_min::Float64, r::Float64, iu::Int, iv::Int)
    @inbounds begin
        kind == 3 && return 0.0
        u_x = phys[g, iu, _HM_X]; u_xx = phys[g, iu, _HM_XX]
        if kind == 1
            Q = 2.0 * (u_x * u_x)
            Q_x = 4.0 * (u_x * u_xx)
        else
            u = phys[g, iu, _HM_V]
            v = phys[g, iv, _HM_V]; v_x = phys[g, iv, _HM_X]; v_xx = phys[g, iv, _HM_XX]
            a = u / r; a_x = (u_x / r) - (u / (r * r))
            b = v_x - (v / r); b_x = (v_xx - (v_x / r)) + (v / (r * r))
            Q = (2.0 * (u_x * u_x)) + (2.0 * (a * a)) + (b * b)
            Q_x = (4.0 * (u_x * u_xx)) + (4.0 * (a * a_x)) + (2.0 * (b * b_x))
        end
        (Q <= 0.0 || (Ls * Ls * sqrt(Q)) <= K_min) && return 0.0
        return Ls * Ls * Q_x / (2.0 * sqrt(Q))
    end
end

"""
    _hmix_weak_fill!(hm, phys, gridpoints, colstart, Kc, Sc_t, Ls, K_min, ts,
                     Tk, rho_d, p, rho_v, C_vt, R_m, drvs_dT, drvs_dp, Lv, ke)

One column of the weak water leg, state n: the pointwise flux `F = (K/Sc_t) ∂φ` of every mixed
slot into `hm.Fx` (`hm.Fy` on the box), the energy flux `Σ_k e_k α_k F_k` into the `E_t` field,
and the pointwise pressure and `Q_ss` partner rates into `hm.P` (see the file header). The
apply (`hmix_weak_apply!`, in `calcTendency`) turns them into the spectral increments.

`@noinline` on plain arrays and one mutable struct: the `mc_water_mixing!` compile-cost rule.
"""
@noinline function _hmix_weak_fill!(hm::HMixWeak, phys::Array{Float64,3},
                                    gridpoints::Matrix{Float64}, colstart::Int,
                                    Kc::Vector{Float64}, Sc_t::Float64, Ls::Float64,
                                    K_min::Float64, ts::Float64, Tk::Vector{Float64},
                                    rho_d::Vector{Float64}, p::Vector{Float64},
                                    rho_v::Vector{Float64}, C_vt::Vector{Float64},
                                    R_m::Vector{Float64}, drvs_dT::Vector{Float64},
                                    drvs_dp::Vector{Float64}, Lv::Vector{Float64},
                                    ke::Vector{Float64})
    kind = hm.kind; box = kind == 3; cyl = kind == 2
    nf = hm.nf; iv = hm.iv; irv = hm.irv
    ip = hm.ip; ird = hm.ird; iu = hm.iu; iw = hm.iw
    Fx = hm.Fx; Fy = hm.Fy; P = hm.P
    zc = size(gridpoints, 2)
    @inbounds for i in eachindex(Tk)
        g = colstart + i - 1
        T = Tk[i]; rd = rho_d[i]; rv = rho_v[i]
        r = cyl ? gridpoints[g, 1] : 1.0
        K = Kc[i] / Sc_t
        Kx = _hm_kgrad(kind, phys, g, Ls, K_min, r, iu, iv) / Sc_t
        geo = ke[i] + (gravity * gridpoints[g, zc])
        # T_x from the equation of state T = p/(ρ_d R_d + ρ_v R_v) (the model temperature under
        # the default `temperature = :eos`), with the RECOVERED vapor's gradient (`_hm_drho`:
        # ν_x/J, and 0 where the bhyp vapor clips)
        Rgas = (rd * Rd) + (rv * Rv)
        nuv = phys[g, irv, _HM_V] + hm.nu_vbar[i]
        T_x = (phys[g, ip, _HM_X] - (T * ((Rd * phys[g, ird, _HM_X]) +
                                          (Rv * _hm_drho(nuv, phys[g, irv, _HM_X], hm.vtr, hm.vmu))))) / Rgas
        ke_x = (phys[g, iu, _HM_V] * phys[g, iu, _HM_X]) + (phys[g, iw, _HM_V] * phys[g, iw, _HM_X])
        iv > 0 && (ke_x += phys[g, iv, _HM_V] * phys[g, iv, _HM_X])
        T_y = 0.0; ke_y = 0.0
        if box
            T_y = (phys[g, ip, _HM_Y] - (T * ((Rd * phys[g, ird, _HM_Y]) +
                                              (Rv * _hm_drho(nuv, phys[g, irv, _HM_Y], hm.vtr, hm.vmu))))) / Rgas
            ke_y = ((phys[g, iu, _HM_V] * phys[g, iu, _HM_Y]) +
                    (phys[g, iw, _HM_V] * phys[g, iw, _HM_Y])) +
                   (phys[g, iv, _HM_V] * phys[g, iv, _HM_Y])
        end
        FEx = 0.0; FEy = 0.0; qdot = 0.0; real_v = 0.0
        for f in 1:(nf - 1)
            s = hm.slots[f]
            phx = phys[g, s, _HM_X]
            F = K * phx
            Fx[g, f] = F
            nud = (K * phys[g, s, _HM_XX]) + (Kx * phx)
            cyl && (nud += F / r)
            Fyv = 0.0
            if box
                Fyv = K * phys[g, s, _HM_Y]
                Fy[g, f] = Fyv
                nud += K * phys[g, s, _HM_YY]
            end
            a = hm.alpha[f]
            a == 0.0 && continue
            rf = hm.ref[f]
            nu = phys[g, s, _HM_V] + (rf == 1 ? hm.nu_vbar[i] : rf == 2 ? hm.nu_cbar[i] : 0.0)
            real = _mynn_realized_rate(nu, nud, nud, ts, hm.tr[f], hm.mu[f])
            ec = hm.ecls[f]
            if ec == 1
                eint = Cvv * T; cx = Cvv
                real_v += real
            elseif ec == 2
                eint = (Cpv * T) - Lv[i]; cx = Cl
            else
                eint = (Cpv * T) - L_s(T); cx = Ci
            end
            FEx += (eint + geo) * (a * F)
            qdot += ((a * F) * ((cx * T_x) + ke_x)) + (eint * ((a * nud) - real))
            if box
                FEy += (eint + geo) * (a * Fyv)
                qdot += (a * Fyv) * ((cx * T_y) + ke_y)
            end
        end
        Fx[g, nf] = FEx
        box && (Fy[g, nf] = FEy)
        dT = qdot / (rd * C_vt[i])
        dp = ((R_m[i] / C_vt[i]) * qdot) + ((Rv * T) * real_v)
        P[g, 1] = dp
        P[g, 2] = real_v - ((drvs_dT[i] * dT) + (drvs_dp[i] * dp))
    end
    hm.ready = true
    return nothing
end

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

The state partials of the saturation coefficients the `Q_ss` partner uses
(`drho_vsat_dT`, `drho_vsat_dp` at `(T, p/100 hPa)`, the driver's `drvs_dT`, `drvs_dp`), by
centred differences in the STATE (1e-3 K, 1 hPa; the Buck enhancement factor is linear in p,
so the p partials are exact). With `T_x`, `p_x` they give `∂x ρ_vs,T`, `∂x ρ_vs,p` by the
chain rule — first spatial derivatives only.
"""
@inline function _hm_dsat(T::Float64, p::Float64)
    ph = 0.01 * p
    hT = 1.0e-3; hP = 1.0
    fT = (drho_vsat_dT(T + hT, ph) - drho_vsat_dT(T - hT, ph)) / (2.0 * hT)
    fp = (drho_vsat_dT(T, ph + hP) - drho_vsat_dT(T, ph - hP)) / (200.0 * hP)
    gT = (drho_vsat_dp(T + hT, ph) - drho_vsat_dp(T - hT, ph)) / (2.0 * hT)
    gp = (drho_vsat_dp(T, ph + hP) - drho_vsat_dp(T, ph - hP)) / (200.0 * hP)
    return fT, fp, gT, gp
end

"""
    _hmix_weak_heat_fill!(hm, phys, gridpoints, colstart, Kc, Pr_t,
                          Tk, rho_d, p, rho_v, C_vt, R_m, drvs_dT, drvs_dp)

One column of the weak HEAT leg, state n (`Khdiff_heat < 0`). The energy flux is the moist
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

    γ = R_m/C_vt = D/(ρ_d C_vt),   β = −(ρ_vs,T/(ρ_d C_vt) + ρ_vs,p γ)

(the `QDOT_TH` route's partners), ALSO in weak form, tested against the same `B_i` as `E_t`:

    b_p,i = −Δt Σ_q W_q (B_i γ)′ F_E = −Δt Σ_q W_q [B_i′ γ + B_i γ_x] F_E          (2)

(and `β` for `Q_ss`; the box adds y). On the cylinder the weight `W_q` already carries `r`:
the weak form of `γ (1/r)∂r(r F)` against `B_i` with weight `r` is `−∫ r (γ B_i)′ F dr` (the
axis term vanishes with `r`, the wall's with `F`), so (2) needs no `1/r` term. `γ F_E` goes to
the derivative B-sum (`PFx`, `PFy`) and `−γ_x F_E` to the value B-sum (`P`), with

    γ_x = (D_x − γ ∂x(ρ_d C_vt))/(ρ_d C_vt),
    β_x = −(ρ_vs,T,x/(ρ_d C_vt) − ρ_vs,T ∂x(ρ_d C_vt)/(ρ_d C_vt)² + ρ_vs,p,x γ + ρ_vs,p γ_x),
    ∂x(ρ_d C_vt) = C_vd ρ_d,x + C_vv ρ_v,x + Σ_spline k c_k ρ_k,x,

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
                                         R_m::Vector{Float64}, drvs_dT::Vector{Float64},
                                         drvs_dp::Vector{Float64})
    box = hm.kind == 3
    nf = hm.nf; irv = hm.irv
    ip = hm.ip; ird = hm.ird
    Fx = hm.Fx; Fy = hm.Fy; P = hm.P; PFx = hm.PFx; PFy = hm.PFy
    add = hm.water
    vmu = hm.vmu; vtr = hm.vtr
    nc = length(hm.cslots)
    @inbounds for i in eachindex(Tk)
        g = colstart + i - 1
        T = Tk[i]; rd = rho_d[i]; rv = rho_v[i]; pr = p[i]
        K = Kc[i] / Pr_t
        D = (rd * Rd) + (rv * Rv)
        Cm = rd * C_vt[i]
        pod = pr / rd
        gam = R_m[i] / C_vt[i]
        fs = drvs_dT[i]; hs = drvs_dp[i]
        bet = -((fs / Cm) + (hs * gam))
        fT, fp, gT, gp = _hm_dsat(T, pr)
        nuv = phys[g, irv, _HM_V] + hm.nu_vbar[i]
        # x
        rdx = phys[g, ird, _HM_X]; px = phys[g, ip, _HM_X]
        rvx = _hm_drho(nuv, phys[g, irv, _HM_X], vtr, vmu)
        Dx = (Rd * rdx) + (Rv * rvx)
        Tx = (px - (T * Dx)) / D
        Cmx = (Cvd * rdx) + (Cvv * rvx)
        for c in 1:nc
            s = hm.cslots[c]
            nu = phys[g, s, _HM_V] + (hm.cref[c] == 2 ? hm.nu_cbar[i] : 0.0)
            Cmx += hm.ccap[c] * _hm_drho(nu, phys[g, s, _HM_X], hm.ctr[c], hm.cmu[c])
        end
        FE = K * ((Cm * Tx) - (pod * rdx))
        gx = (Dx - (gam * Cmx)) / Cm
        bx = -(((((fT * Tx) + (fp * px)) / Cm) - ((fs * Cmx) / (Cm * Cm))) +
               ((((gT * Tx) + (gp * px)) * gam) + (hs * gx)))
        Fx[g, nf] = add ? Fx[g, nf] + FE : FE
        PFx[g, 1] = gam * FE
        PFx[g, 2] = bet * FE
        vp = -(gx * FE); vq = -(bx * FE)
        if box
            rdy = phys[g, ird, _HM_Y]; py = phys[g, ip, _HM_Y]
            rvy = _hm_drho(nuv, phys[g, irv, _HM_Y], vtr, vmu)
            Dy = (Rd * rdy) + (Rv * rvy)
            Ty = (py - (T * Dy)) / D
            Cmy = (Cvd * rdy) + (Cvv * rvy)
            for c in 1:nc
                s = hm.cslots[c]
                nu = phys[g, s, _HM_V] + (hm.cref[c] == 2 ? hm.nu_cbar[i] : 0.0)
                Cmy += hm.ccap[c] * _hm_drho(nu, phys[g, s, _HM_Y], hm.ctr[c], hm.cmu[c])
            end
            FEy = K * ((Cm * Ty) - (pod * rdy))
            gy = (Dy - (gam * Cmy)) / Cm
            by = -(((((fT * Ty) + (fp * py)) / Cm) - ((fs * Cmy) / (Cm * Cm))) +
                   ((((gT * Ty) + (gp * py)) * gam) + (hs * gy)))
            Fy[g, nf] = add ? Fy[g, nf] + FEy : FEy
            PFy[g, 1] = gam * FEy
            PFy[g, 2] = bet * FEy
            vp -= gy * FEy; vq -= by * FEy
        end
        P[g, 1] = add ? P[g, 1] + vp : vp
        P[g, 2] = add ? P[g, 2] + vq : vq
    end
    hm.ready = true
    return nothing
end

"""
    _hmix_weak_guard(hm, Kc)

The explicit-stability guard of the weak legs (forward Euler in spectral space): with
`K_eff = kfac · max K` over the column (`kfac` the largest `1/Pr_t`, `1/Sc_t` of the legs that
run), an error if `K_eff Δt (1/Δx² [+ 1/Δy²]) > HMIX_EULER_LIMIT`. Never caps K and never
touches the state: an unstable explicit step is a configuration error (smaller `ts`, or a
coarser `Ls`), not something to be smoothed over.
"""
@inline function _hmix_weak_guard(hm::HMixWeak, Kc::Vector{Float64})
    km = 0.0
    @inbounds for i in eachindex(Kc)
        km = max(km, Kc[i])
    end
    c = ((hm.kfac * km) * hm.dt) * hm.kdx2
    c > hm.klim && _hmix_weak_unstable(hm, km, c)
    return nothing
end

@noinline function _hmix_weak_unstable(hm::HMixWeak, km::Float64, c::Float64)
    error("weak-form horizontal mixing is explicitly UNSTABLE on $(hm.where): the Smagorinsky " *
          "K = $(km) m²/s (× $(hm.kfac) for Pr_t/Sc_t) at ts = $(hm.dt) s gives K·Δt·Σ1/Δ² = " *
          "$(c), above the forward-Euler limit $(hm.klim) (src/horizontal_mixing_weak.jl, " *
          "HMIX_EULER_LIMIT). K is never capped: reduce ts or the length scale.")
end
