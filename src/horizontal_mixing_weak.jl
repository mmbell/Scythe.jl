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
# Constant K stays on the strong AB3 path (bitwise every constant-K reference); only the
# Smagorinsky sentinels (`Khdiff_water < 0`) take this one, on the RiRk slice / cylinder and the
# RRR box. The RLR cylinder keeps the strong form (its azimuthal flux would need a Fourier
# channel), as does a Chebyshev vertical.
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
- `kind`: 1 the Cartesian slice, 2 the axisymmetric cylinder, 3 the RRR box.
- `slots`, `alpha`, `ecls`, `tr`, `mu`, `ref`: per mixed field (the water slots in order, then
  `E_t` last): the slot, the anchor weight (0 for numbers and habit moments), the energy class
  (0 none, 1 vapor, 2 liquid, 3 ice), the slot's transform and width, and its reference
  column (1 the vapor's `ν̄_v`, 2 the cloud's `ν̄_c`, 0 none).
- `Fx`, `Fy`: the pointwise fluxes of state n, `(npts, nf)` (`Fy` only on the box).
- `P`: the pointwise partner rates, `(npts, 2)`: column 1 the pressure, 2 `Q_ss`.
- `ready`: the columns filled this step's fluxes (cleared by the apply).
"""
mutable struct HMixWeak
    const active::Bool
    const water::Bool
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
    # The B-sum operators of this tile: value and first-derivative basis, quadrature-weighted
    # (`_wq`, so the radial weight is included on the cylinder), `(b_dim, mish_dim)`.
    const Sk::SparseMatrixCSC{Float64,Int}
    const Si::SparseMatrixCSC{Float64,Int}
    const Sid::SparseMatrixCSC{Float64,Int}
    const Sj::SparseMatrixCSC{Float64,Int}
    const Sjd::SparseMatrixCSC{Float64,Int}
    const T1::Array{Float64,3}          # (b_kDim, jDim, iDim) work
    const T2::Array{Float64,3}          # (b_kDim, b_jDim, iDim) work
    ready::Bool
end

const _HM_E0 = spzeros(Float64, 0, 0)

"The inactive weak-mixing state every other configuration carries."
const EMPTY_HMIX_WEAK = HMixWeak(false, false, 0, 0, 0, 0, 0, 0, 0, 0, Int[], Float64[], Int[],
                                 Symbol[], Float64[], Int[], Float64[], Float64[], 0, 0, 0, 0, 0, 0, 0, :none, 0.0,
                                 zeros(0, 0), zeros(0, 0), zeros(0, 2), _HM_E0, _HM_E0,
                                 _HM_E0, _HM_E0, _HM_E0, zeros(0, 0, 0), zeros(0, 0, 0), false)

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
    mc_hmix_weak(model, tile, eb, fvw) -> HMixWeak

Setup path. The tile's weak-mixing state, or `EMPTY_HMIX_WEAK`. The water leg mixes the vapor
and, when they are spline-carried (not `fvw` slots), the cloud, rain, rain number and the twelve
ice slots — every slot the strong leg mixed except `Q_ss`, which takes the chain-rule partner
instead. `eb` (the tile's `EnergyBudget`) supplies the transforms and reference columns.
"""
function mc_hmix_weak(model, tile, eb, fvw)
    uses_pressure_reference(model.equation_set) || return EMPTY_HMIX_WEAK
    water = hmix_weak_water_on(model)
    water || return EMPTY_HMIX_WEAK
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
    return HMixWeak(true, water, kind, iDim, jDim, kDim, b_iDim, b_jDim, b_kDim, nf, slots,
                    alpha, ecls, tr, mu, ref, nu_vbar, nu_cbar, iv, IS.rho_v, V["p"], V["rho_d"], V["u"], V["w"], V["Q_ss"], eb.vtr, eb.vmu,
                    zeros(npts, nf), kind == 3 ? zeros(npts, nf) : zeros(0, 0),
                    zeros(npts, 2), Sk, Si, Sid, Sj, Sjd,
                    zeros(b_kDim, jDim, iDim), zeros(b_kDim, b_jDim, iDim), false)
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
every field's `−Δt (∂B_x-sum F_x + ∂B_y-sum F_y)` into its slot and the pointwise partners'
`Δt B-sum` into `p` and `Q_ss`. A no-op unless the columns filled the fluxes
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
        # the default `temperature = :eos`), with the vapor density gradient ν_x/J
        Rgas = (rd * Rd) + (rv * Rv)
        Jv = hm.vtr === :none ? 1.0 : dbhyp(max(rv, 0.0), hm.vmu)
        T_x = (phys[g, ip, _HM_X] - (T * ((Rd * phys[g, ird, _HM_X]) +
                                          (Rv * (phys[g, irv, _HM_X] / Jv))))) / Rgas
        ke_x = (phys[g, iu, _HM_V] * phys[g, iu, _HM_X]) + (phys[g, iw, _HM_V] * phys[g, iw, _HM_X])
        iv > 0 && (ke_x += phys[g, iv, _HM_V] * phys[g, iv, _HM_X])
        T_y = 0.0; ke_y = 0.0
        if box
            T_y = (phys[g, ip, _HM_Y] - (T * ((Rd * phys[g, ird, _HM_Y]) +
                                              (Rv * (phys[g, irv, _HM_Y] / Jv))))) / Rgas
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
