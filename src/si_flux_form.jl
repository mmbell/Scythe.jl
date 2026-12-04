# ─────────────────────────────────────────────────────────────────────────────
# THE STATE-DEPENDENT SI's SLAVED FLUXES IN EXACTLY CONSERVATIVE FORM
# (`options[:state_dependent_si]`; the vertical acoustic solve, `semiimplicit_adjustment_p`, and
# its AI2* history staging).
#
# The solve slaves every density-like slot q (ρ_d, E_t, and under `options[:si_water_slots]` the
# water slots ν_k) to the one implicit mass flux φ = ρ_t w,
#
#     Δq' = −Δτ ∂z(c_q φ),   c_d = ρ_d/ρ_t,  c_e = (E_t + p)/ρ_t,  c_k = ν_k/ρ_t,
#
# with the coefficients frozen at the start of the step. φ is the Helmholtz solution, a cubic
# spline in w's basis, zero at the ground and the lid. The continuous column integral of
# ∂z(c_q φ) is the boundary value [c_q φ] = 0, so the slaved legs move nothing into or out of a
# column. The discrete integral is the mish quadrature ⟨f⟩ = Σ_g W_g f_g (three Gauss points per
# cell, exact for a piecewise polynomial of degree ≤ 5).
#
# WHAT WAS WRONG. The increment used to be formed pointwise by the product rule,
# c_q φ_z + c_{q,z} φ, with c_q and c_{q,z} the exact ratio and its quotient-rule derivative.
# That is the exact derivative of c_q φ, but c_q is a RATIO of splines, not a polynomial on a
# cell, so ⟨∂z(c_q φ)⟩ ≠ [c_q φ]: the quadrature leaves a defect that grows with the departure of
# c_q from a cell-wise polynomial, i.e. with the condensate (measured 2.2e-12 of the dry mass and
# ~1e-8 of the total energy per step under a 1 g m^-3 cloud; tools/si_flux_conservation_measure.jl).
#
# THE FORM USED NOW. Each coefficient is replaced by its cubic B-spline projection c̃_q on the
# vertical grid (natural at both walls, no filter), and the increment is the exact derivative
# of c̃_q φ:
#
#     Δq' = −Δτ (c̃_q φ_z + c̃_{q,z} φ).
#
# c̃_q φ is a product of two cubic splines on the same knots, a polynomial of degree 6 on each
# cell, so its derivative is of degree 5 and the three-point Gauss sum integrates it exactly:
# ⟨∂z(c̃_q φ)⟩ = [c̃_q φ]_0^{top} = 0 because φ = 0 at both walls. Every slaved leg is therefore
# conservative to rounding, column by column, so on every geometry whose vertical is this basis
# (XZ, the axisymmetric r–z set, RLR, RRR): the horizontal quadrature weight (including r on the
# cylinder) is constant along a column.
#
# Consistency is kept where it matters:
#   * the projection is LINEAR and reproduces constants (1 is in the natural basis), so under
#     the water slaving c̃_d is formed as 1 − Σ_k α_k c̃_k (= proj(c_d) exactly in exact
#     arithmetic) and the derived total still advances by −Δτ ∂z φ, the flux the pressure
#     equation and w see, to the rounding of the pointwise form;
#   * the AI2* histories (`_sdsi_stage!`) and the solve (`_sdsi_slave!`) fit the SAME
#     coefficients from the same frozen state, so every AI2* level sees one discrete operator
#     (the operator-consistency condition of reference/SI_VERTICAL_CEILING.md);
#   * the Helmholtz problem for (p', φ), the w and p' recoveries and the acoustic ceiling are
#     untouched: the slaved slots do not enter the implicit system.
# Accuracy: c̃_q − c_q = O(Δz^4) and c̃_{q,z} − c_{q,z} = O(Δz^3) for a smooth coefficient, so the
# slaved divergence keeps the O(Δz^3) of the spline derivative φ_z it already carried.
#
# The explicit add-backs (slot 2's `ρ_d w_z + ρ_{d,z} w`, slot 6's `(E_t + p) w_z + (E_t + p)_z w`,
# the water slots' `_siw_addback!`) are unchanged: with φⁿ = ρ_t w they are products of splines,
# already exactly conservative, and they cancel the explicit transport they were added to.
#
# THE REFERENCE-COEFFICIENT PATH (`state_dependent_si = false`, the library default; the
# resting-reference vertical solve, also under the horizontal ADI sweep) slaves the same legs
# to φ = ρ̄_t w with z-only coefficients
#
#     c_d = ρ̄_d/ρ̄_t,   c_e = (Ē_t + p̄)/ρ̄_t,   c_k = s_k (1 − c_d),  s_k = ν̄_k/ρ̄_w,
#
# (ρ̄_t the derived ρ̄_t^w). They are not cell-wise polynomials either (a ratio of splines),
# and under the discretely hydrostatic reference the stored p̄_z = −g ρ̄_t is not the derivative
# of the p̄ column (2% apart at 500 m cells), so the pointwise c_e φ_z + c_{e,z} φ was not the
# derivative of anything: ~3e-8 of the total energy per step per m/s of w
# (tools/si_flux_reference_measure.jl). The same projection applies, from the coefficient
# VALUES only: c̃_k = proj(s_k (1 − c_d)), c̃_d = 1 − Σ_k α_k c̃_k under the water slaving (else
# 1 − proj((ρ̄_t − ρ̄_d)/ρ̄_t)), c̃_e = proj((Ē_t + p̄)/ρ̄_t). The coefficients are time-invariant,
# so they are fitted ONCE per tile ([`si_ref_coef_fill!`](@ref), at `createModelTile`: a run,
# a restart and every nest patch build their tile, and with it the fit, from the reference
# they read), and both the AI2* histories (`_refsi_stage!`) and the solve (`_refsi_slave!`)
# read that one table. The explicit add-backs `ρ̄_d w_z + ρ̄_{d,z} w` and
# `(Ē_t + p̄) w_z + (Ē_t + p̄)_z w` are unchanged: they cancel the reference part of the
# explicit transport (the same p̄_z appears in both), leaving a perturbation remainder that is a
# product of splines.
#
# The exact 2-D solve (`options[:exact_si]`) keeps the pointwise form: its slaved planes are
# c_q·δρ_t − Δτ c_{q,z} φ^{n+1}, with δρ_t = δp/Pξ̄ the weak solve's pointwise p-recovery
# identity rather than an exact divergence, so a projected coefficient alone would not make
# them conservative (reference/exact_si_documentation.tex). Its `exact_si_zero_x` test lever
# runs the vertical solve and takes the fitted form, as the vertical-only path does.
# ─────────────────────────────────────────────────────────────────────────────

"""
    si_coef_column(mtile) -> Spline1D

The calling thread's slaved-flux coefficient fit column: the vertical grid of the tile with
natural (R0) conditions at both walls and no filter (`l_q = 0`), so the fit is the plain L2
projection onto the full cubic B-spline space (constants included). Same ownership rule as
[`scratch_column`](@ref).
"""
@inline si_coef_column(mtile::ModelTile) = @inbounds mtile.si_coef_columns[Threads.threadid()]

"""
    _si_coef_fit!(col, cz)

Project the coefficient held in `col.uMish` onto `col`'s basis: on return `col.uMish` holds the
projection c̃ at the mish points and `cz` its derivative c̃_z.
"""
@noinline function _si_coef_fit!(col, cz::AbstractVector{Float64})
    Btransform!(col)
    Atransform!(col)
    Itransform!(col)
    Ixtransform(col, cz)
    return nothing
end

# The state-dependent coefficient of slaved leg `leg` into `c` (pointwise, unfitted):
#   leg = -1: E_t, c_e = (E_t + p)/ρ_t
#   leg =  0: ρ_d without the water slaving: its water share 1 − c_d = (ρ_t − ρ_d)/ρ_t
#             (under the slaving c̃_d comes from the water legs and this is not called)
#   leg =  j ≥ 1: water member j, c_j = ν_j/ρ̂^w
# The denominators are the ones the pointwise form used on each path (`_siw_sd_cd!`,
# `_siw_coef`), so the projection is the only change.
@noinline function _sdsi_coef!(c::AbstractVector{Float64}, leg::Int, S, phys::Array{Float64,3},
                               colstart::Int, zs::Int, ws::SIWaterSet, nvb, nvbz, rcb, rcbz)
    @inbounds for i in eachindex(c)
        if leg == -1
            c[i] = (S.E_t[i] + S.p[i]) / S.rho_t[i]
        elseif !ws.on
            # the WATER share 1 − c_d = (ρ_t − ρ_d)/ρ_t; `_sdsi_leg_coef!` forms c̃_d = 1 − its fit
            c[i] = (S.rho_t[i] - S.rho_d[i]) / S.rho_t[i]
        else
            g = colstart + i - 1
            W, _ = _siw_W(phys, g, zs, i, ws, nvb, nvbz, rcb, rcbz)
            rh = S.rho_d[i] + W
            if leg == 0
                c[i] = S.rho_d[i] / rh
            else
                v, _ = _siw_nu(phys, g, zs, ws.slot[leg], ws.ref[leg], i, ws.ctrans, ws.cmu,
                               nvb, nvbz, rcb, rcbz)
                c[i] = v / rh
            end
        end
    end
    return nothing
end

# Fit leg `leg`'s coefficient on `col` (projection in `col.uMish`, derivative in `cz`).
@inline function _sdsi_fit_leg!(col, cz, leg::Int, S, phys, colstart, zs, ws, nvb, nvbz,
                                rcb, rcbz)
    _sdsi_coef!(col.uMish, leg, S, phys, colstart, zs, ws, nvb, nvbz, rcb, rcbz)
    _si_coef_fit!(col, cz)
    return nothing
end

# The fitted coefficient pair (c̃, c̃_z) of leg `leg` at the mish points, into (`cf`, `cz`):
# the water members and E_t by their own projections; ρ_d, under the water slaving, as
# c̃_d = 1 − Σ_k α_k c̃_k from the running sums `A`, `Az` the water legs accumulated (so the
# legs are visited water first). That is the projection of c_d = 1 − Σ α c_k itself (the fit is
# linear and reproduces constants), still a spline, so still exactly conservative — and it makes
# c̃_d + Σ_k α_k c̃_k = 1 hold to the rounding of one subtraction rather than of a solve, so the
# derived total's increment is −Δτ ∂z φ as tightly as the pointwise form had it.
@inline function _sdsi_leg_coef!(col, cz, A, Az, leg::Int, S, phys, colstart, zs, ws, nvb,
                                 nvbz, rcb, rcbz)
    if leg == 0 && ws.on
        @inbounds for i in eachindex(A)
            col.uMish[i] = 1.0 - A[i]
            cz[i] = -Az[i]
        end
        return nothing
    end
    _sdsi_fit_leg!(col, cz, leg, S, phys, colstart, zs, ws, nvb, nvbz, rcb, rcbz)
    if leg == 0
        # no water slaving: the fit is of the water share, c̃_d = 1 − proj((ρ_t − ρ_d)/ρ_t) —
        # the same function, formed so that a dry column gets c̃_d = 1, c̃_{d,z} = −0 exactly
        # (bitwise the slaved run's 1 − Σ α c̃_k, and the pointwise form's c_d = 1)
        cf = col.uMish
        @inbounds for i in eachindex(cf)
            cf[i] = 1.0 - cf[i]
            cz[i] = -cz[i]
        end
        return nothing
    end
    if leg >= 1
        a = @inbounds ws.alpha[leg]
        cf = col.uMish
        if a != 0.0
            @inbounds for i in eachindex(A)
                A[i] += a * cf[i]
                Az[i] += a * cz[i]
            end
        end
    end
    return nothing
end

# Visit order: the water members (1:16), then ρ_d (0), then E_t (−1).
@inline _sdsi_leg(n::Int) = n <= 16 ? n : (n == 17 ? 0 : -1)

"""
    _sdsi_stage!(mtile, colstart, colend)

The AI2* history of every slaved leg on the state-dependent path, in the conservative form:
`impdot[q] = −(c̃_q φⁿ_z + c̃_{q,z} φⁿ)` for ρ_d, E_t and the slaved water slots, from the SAME
`imp_phi_z` / φⁿ fit (`scratch_column(mtile, w).uMish`) the driver staged. Overwrites the
pointwise product-rule levels `mc_driver!` wrote into the ρ_d and E_t slots (left in the driver
for the compile-cliff reason `_siw_stage!` gives). Called from `explicit_timestep`.
"""
@noinline function _sdsi_stage!(mtile::ModelTile, colstart::Int, colend::Int)
    model = mtile.model
    tid = Threads.threadid()
    S = @inbounds mtile.mc_scratch[tid]
    phys = mtile.tile.physical
    zs = siw_zslot(phys)
    ws = si_water_set(model.options, model.physical_params, mtile.mc_slots)
    nvb = mc_nu_vbar(mtile); nvbz = mc_nu_vbar_z(mtile)
    rc = Springsteel.ref_rho_c(mtile.ref_state)
    rcb = view(rc, :, 1); rcbz = view(rc, :, 2)
    phi = scratch_column(mtile, model.grid_params.vars["w"]).uMish
    phi_z = S.imp_phi_z
    col = si_coef_column(mtile)
    cz = view(mtile.si_coef_cz, :, 3 * tid - 2)
    A = view(mtile.si_coef_cz, :, 3 * tid - 1); A .= 0.0
    Az = view(mtile.si_coef_cz, :, 3 * tid); Az .= 0.0
    impdot = mtile.impdot_n
    rhod_index = model.grid_params.vars["rho_d"]
    et_index = model.grid_params.vars["E_t"]
    for n in 1:18
        leg = _sdsi_leg(n)
        if leg >= 1
            _siw_active(ws, leg, true) || continue
        end
        slot = leg == -1 ? et_index : leg == 0 ? rhod_index : (@inbounds ws.slot[leg])
        _sdsi_leg_coef!(col, cz, A, Az, leg, S, phys, colstart, zs, ws, nvb, nvbz, rcb, rcbz)
        cf = col.uMish
        @inbounds for i in eachindex(cf)
            impdot[colstart + i - 1, slot] = -((cf[i] * phi_z[i]) + (cz[i] * phi[i]))
        end
    end
    return nothing
end

"""
    _sdsi_slave!(mtile, colstart, ts_term, phi, phi_z, rhod_nstar, et_nstar, rhod_index, et_index)

The slaved increments of the state-dependent vertical solve, in the conservative form, from
the solve's own φ and φ_z: `ρ_d' = ρ_d'* − Δτ (c̃_d φ_z + c̃_{d,z} φ)`, the same for E_t from its
predictor, and `ν_k' −= Δτ (c̃_k φ_z + c̃_{k,z} φ)` for the slaved water slots (skipped where the
increment is 0, so a dry column is bitwise untouched). The coefficients are fitted exactly as
`_sdsi_stage!` fitted them. The water slots' AI2* histories are applied before this
(`_siw_solve!`).
"""
@noinline function _sdsi_slave!(mtile::ModelTile, colstart::Int, ts_term::Float64,
                                phi::AbstractVector{Float64}, phi_z::AbstractVector{Float64},
                                rhod_nstar::AbstractVector{Float64},
                                et_nstar::AbstractVector{Float64}, rhod_index::Int,
                                et_index::Int)
    model = mtile.model
    tid = Threads.threadid()
    S = @inbounds mtile.mc_scratch[tid]
    phys = mtile.tile.physical
    zs = siw_zslot(phys)
    ws = si_water_set(model.options, model.physical_params, mtile.mc_slots)
    nvb = mc_nu_vbar(mtile); nvbz = mc_nu_vbar_z(mtile)
    rc = Springsteel.ref_rho_c(mtile.ref_state)
    rcb = view(rc, :, 1); rcbz = view(rc, :, 2)
    col = si_coef_column(mtile)
    cz = view(mtile.si_coef_cz, :, 3 * tid - 2)
    A = view(mtile.si_coef_cz, :, 3 * tid - 1); A .= 0.0
    Az = view(mtile.si_coef_cz, :, 3 * tid); Az .= 0.0
    vnp1 = mtile.var_np1
    for n in 1:18
        leg = _sdsi_leg(n)
        if leg >= 1
            _siw_active(ws, leg, true) || continue
        end
        _sdsi_leg_coef!(col, cz, A, Az, leg, S, phys, colstart, zs, ws, nvb, nvbz, rcb, rcbz)
        cf = col.uMish
        if leg <= 0
            idx = leg == -1 ? et_index : rhod_index
            nstar = leg == -1 ? et_nstar : rhod_nstar
            @inbounds for i in eachindex(cf)
                vnp1[colstart + i - 1, idx] =
                    nstar[i] - (ts_term * ((cf[i] * phi_z[i]) + (cz[i] * phi[i])))
            end
        else
            s = @inbounds ws.slot[leg]
            @inbounds for i in eachindex(cf)
                d = ts_term * ((cf[i] * phi_z[i]) + (cz[i] * phi[i]))
                d != 0.0 && (vnp1[colstart + i - 1, s] -= d)
            end
        end
    end
    return nothing
end

"Whether the conservative slaved-flux form runs: the state-dependent SI on a B-spline vertical."
@noinline _sdsi_enabled(mtile::ModelTile) =
    get(mtile.model.options, :state_dependent_si, false)::Bool &&
    !isempty(mtile.si_coef_columns)

# ── The reference-coefficient path ───────────────────────────────────────────

# Column of leg `leg` (water member j ≥ 1, ρ_d 0, E_t −1) in `si_ref_coef`: c̃ there, c̃_z next.
@inline _siref_col(leg::Int) = leg >= 1 ? 2 * leg - 1 : (leg == 0 ? 33 : 35)

"""
    _allocate_si_ref_coef(model, si_coef_columns) -> Matrix{Float64}

The `si_ref_coef` table (kDim × 36) where the reference-coefficient vertical solve runs its
slaved legs in the flux form: a moist-compressible set on a B-spline vertical (the fit
columns exist), not the state-dependent SI, and not the exact 2-D solve (whose planes keep the
pointwise form; its `exact_si_zero_x` lever runs the vertical solve and does get the table).
Empty otherwise.
"""
function _allocate_si_ref_coef(model::ModelParameters, cols)
    o = model.options
    on = uses_pressure_reference(model.equation_set) && !isempty(cols) &&
         !(get(o, :state_dependent_si, false) === true) &&
         !(get(o, :exact_si, false) === true && !(get(o, :exact_si_zero_x, false) === true))
    on || return zeros(Float64, 0, 0)
    return zeros(Float64, length(first(cols).mishPoints), 36)
end

"Whether the reference-coefficient path's slaved legs run in the flux form (`si_ref_coef` set)."
@inline _refsi_enabled(mtile::ModelTile) = !isempty(mtile.si_ref_coef)

"""
    si_ref_coef_fill!(mtile)

Fit the reference-coefficient SI's slaved-leg coefficients once, from the tile's reference:
for every referenced water member (under `options[:si_water_slots]`) c̃_k = proj(s_k (1 − c_d))
with `c_d = ρ̄_d/ρ̄_t` and `s_k = ν̄_k/ρ̄_w` (`_siw_share`, 0 on a dry level), accumulated as
A = Σ_k α_k c̃_k in the members' fixed order; c̃_d = 1 − A (without the water slaving,
1 − proj((ρ̄_t − ρ̄_d)/ρ̄_t), so a dry reference gets c̃_d = 1, c̃_{d,z} = −0 exactly); and
c̃_e = proj((Ē_t + p̄)/ρ̄_t). Values only: no stored derivative column enters, so the hydrostatic
reference's p̄_z (which is −g ρ̄_t, not ∂z p̄) cannot. Each fit is the natural, unfiltered
projection of `si_coef_column` (`_si_coef_fit!`). Called by `createModelTile`; a no-op where
the table is empty.
"""
function si_ref_coef_fill!(mtile::ModelTile)
    _refsi_enabled(mtile) || return nothing
    C = mtile.si_ref_coef
    model = mtile.model
    col = first(mtile.si_coef_columns)
    cz = zeros(Float64, size(C, 1))
    rs = mtile.ref_state
    rdb = ref_rho_d(rs); rtb = mc_rho_tbar_ref(mtile)
    etb = ref_total_energy(rs); pb = ref_pressure(rs)
    ws = si_water_set(model.options, model.physical_params, mtile.mc_slots)
    nvb = mc_nu_vbar(mtile); nvbz = mc_nu_vbar_z(mtile)
    rc = Springsteel.ref_rho_c(rs)
    rcb = view(rc, :, 1); rcbz = view(rc, :, 2)
    kDim = size(C, 1)
    A = zeros(Float64, kDim); Az = zeros(Float64, kDim)
    C .= 0.0
    for j in 1:16
        _siw_active(ws, j, false) || continue
        @inbounds for i in 1:kDim
            Wb, Wbz = _siw_Wbar(i, ws, nvb, nvbz, rcb, rcbz)
            s, _ = _siw_share(ws.ref[j], i, ws, Wb, Wbz, nvb, nvbz, rcb, rcbz)
            col.uMish[i] = s * (1.0 - (rdb[i, 1] / rtb[i, 1]))
        end
        _si_coef_fit!(col, cz)
        c0 = _siref_col(j)
        @inbounds for i in 1:kDim
            C[i, c0] = col.uMish[i]; C[i, c0 + 1] = cz[i]
        end
        a = @inbounds ws.alpha[j]
        if a != 0.0
            @inbounds for i in 1:kDim
                A[i] += a * C[i, c0]; Az[i] += a * C[i, c0 + 1]
            end
        end
    end
    c0 = _siref_col(0)
    if ws.on
        @inbounds for i in 1:kDim
            C[i, c0] = 1.0 - A[i]; C[i, c0 + 1] = -Az[i]
        end
    else
        @inbounds for i in 1:kDim
            col.uMish[i] = (rtb[i, 1] - rdb[i, 1]) / rtb[i, 1]
        end
        _si_coef_fit!(col, cz)
        @inbounds for i in 1:kDim
            C[i, c0] = 1.0 - col.uMish[i]; C[i, c0 + 1] = -cz[i]
        end
    end
    @inbounds for i in 1:kDim
        col.uMish[i] = (etb[i, 1] + pb[i, 1]) / rtb[i, 1]
    end
    _si_coef_fit!(col, cz)
    c0 = _siref_col(-1)
    @inbounds for i in 1:kDim
        C[i, c0] = col.uMish[i]; C[i, c0 + 1] = cz[i]
    end
    return nothing
end

"""
    si_ref_coef_legs(mtile) -> Dict{String,Tuple{Vector{Float64},Vector{Float64}}}

The fitted reference coefficients (c̃, c̃_z) by leg name (`"rho_d"`, `"E_t"`,
`"water member j"`), for measurement (tools/si_flux_reference_measure.jl). Empty when the
table is.
"""
function si_ref_coef_legs(mtile::ModelTile)
    out = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    _refsi_enabled(mtile) || return out
    C = mtile.si_ref_coef
    out["rho_d"] = (C[:, 33], C[:, 34]); out["E_t"] = (C[:, 35], C[:, 36])
    ws = si_water_set(mtile.model.options, mtile.model.physical_params, mtile.mc_slots)
    for j in 1:16
        _siw_active(ws, j, false) || continue
        out["water member $j"] = (C[:, 2j - 1], C[:, 2j])
    end
    return out
end

"""
    _refsi_stage!(mtile, colstart, colend)

The AI2* history of every slaved leg on the reference-coefficient path, in the conservative
form: `impdot[q] = −(c̃_q φⁿ_z + c̃_{q,z} φⁿ)` for ρ_d, E_t and the referenced slaved water slots,
from the fitted table and the SAME `imp_phi_z` / φⁿ = ρ̄_t wⁿ fit the driver staged.
Overwrites the pointwise ρ_d and E_t levels `mc_driver!` wrote (left there for the
compile-cliff reason `_siw_stage!` gives); the water levels are staged here instead of by
`_siw_stage_impdot!`. Called from `explicit_timestep`.
"""
@noinline function _refsi_stage!(mtile::ModelTile, colstart::Int, colend::Int)
    model = mtile.model
    S = @inbounds mtile.mc_scratch[Threads.threadid()]
    phi = scratch_column(mtile, model.grid_params.vars["w"]).uMish
    phi_z = S.imp_phi_z
    C = mtile.si_ref_coef
    impdot = mtile.impdot_n
    ws = si_water_set(model.options, model.physical_params, mtile.mc_slots)
    rhod_index = model.grid_params.vars["rho_d"]
    et_index = model.grid_params.vars["E_t"]
    for leg in -1:16
        if leg >= 1
            _siw_active(ws, leg, false) || continue
        end
        slot = leg == -1 ? et_index : leg == 0 ? rhod_index : (@inbounds ws.slot[leg])
        c0 = _siref_col(leg)
        @inbounds for i in eachindex(phi)
            impdot[colstart + i - 1, slot] = -((C[i, c0] * phi_z[i]) + (C[i, c0 + 1] * phi[i]))
        end
    end
    return nothing
end

"""
    _refsi_slave!(mtile, colstart, ts_term, phi, phi_z, rhod_nstar, et_nstar, rhod_index, et_index)

The slaved increments of the reference-coefficient vertical solve, in the conservative form,
from the solve's own φ and φ_z and the fitted table: `ρ_d' = ρ_d'* − Δτ (c̃_d φ_z + c̃_{d,z} φ)`,
the same for E_t from its predictor, and `ν_k' −= Δτ (c̃_k φ_z + c̃_{k,z} φ)` for the referenced
slaved water slots (skipped where the increment is 0). The water slots' AI2* histories are
applied before this (`_siw_solve!`).
"""
@noinline function _refsi_slave!(mtile::ModelTile, colstart::Int, ts_term::Float64,
                                 phi::AbstractVector{Float64}, phi_z::AbstractVector{Float64},
                                 rhod_nstar::AbstractVector{Float64},
                                 et_nstar::AbstractVector{Float64}, rhod_index::Int,
                                 et_index::Int)
    model = mtile.model
    C = mtile.si_ref_coef
    vnp1 = mtile.var_np1
    ws = si_water_set(model.options, model.physical_params, mtile.mc_slots)
    for leg in -1:16
        if leg >= 1
            _siw_active(ws, leg, false) || continue
        end
        c0 = _siref_col(leg)
        if leg <= 0
            idx = leg == -1 ? et_index : rhod_index
            nstar = leg == -1 ? et_nstar : rhod_nstar
            @inbounds for i in eachindex(phi)
                vnp1[colstart + i - 1, idx] =
                    nstar[i] - (ts_term * ((C[i, c0] * phi_z[i]) + (C[i, c0 + 1] * phi[i])))
            end
        else
            s = @inbounds ws.slot[leg]
            @inbounds for i in eachindex(phi)
                d = ts_term * ((C[i, c0] * phi_z[i]) + (C[i, c0 + 1] * phi[i]))
                d != 0.0 && (vnp1[colstart + i - 1, s] -= d)
            end
        end
    end
    return nothing
end
