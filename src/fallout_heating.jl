# ── The heat of the fallout (options[:fallout_heating], physics.microphysics.fallout_heating) ─
# On wherever the condensate is on the FV/DG transport; `false` is the model without it, bitwise.
#
# Condensate that falls relative to the air arrives in a parcel with the energy of the level
# ABOVE it. With F_k the upward-positive sedimentation flux of species k (F_k <= 0 for falling
# water), the total energy loses the divergence of the flux F_k e_k,
#     e_k = C_pv T - L_k(T) + v^2/2 + g z        (L_k = L_v for rain, L_s for ice),
# while the mass it brings is worth e_k at the parcel's own state. The difference is a heating
# of the air (DERIVATION_fallout_heating.tex):
#     Qdot_fall = - sum_k F_k d/dz ( C_k T + g z + v^2/2 )      [W/m^3]
# (d(C_pv T - L_k)/dz = C_k dT/dz by Kirchhoff): the condensate is warmed to the temperature it
# falls through (a cooling of the air), and the work of its weight against the drag is
# dissipated (a heating). It enters where every Qdot_ext enters: p through R_m/C_vt and Q_ss
# through the saturation chain rule. E_t has it already (the ledger of `_fvw_k_store!` and
# `fvw_store!`), so E_t is NOT touched here. The kinetic part is there because the model has no
# momentum exchange F_k dv/dz with the falling water; it closes E_t against (p, rho) without it.
#
# DISCRETE FORM. The ledger gives cell k the energy dt (P_{k+1/2} e_{k+1} - P_{k-1/2} e_k)/h_k,
# P = -F >= 0 the DG transport's own step-mean face flux, and the mass dt (P_{k+1/2} -
# P_{k-1/2})/h_k, worth e_k. What is left,
#     dQ_k = dt P_{k+1/2} (e_{k+1} - e_k) / h_k,
# is formed from the SAME fluxes and the SAME captured energies, so the ledger and the pair
# (mass, heat) agree to rounding in every cell of every grid, tile and nest patch. The lowest
# cell's own fall-out leaves at e_1 and makes no heat.
#
# THE SWITCH is the width of the published `out` array of the patch (`FVWShared.out`): 3 columns
# with it, 2 without. Off, no statement of the step differs (bitwise).
#
# CHECKPOINTS record that the term was on (key "fallout_heating"). It is an increment of the
# state n+1 and enters no tendency history, so a restart that turns it on or off keeps its kind
# (bitwise restoration or warm) and needs no conversion; what follows is a different model from
# the archived run's, and `fallout_note_loaded` says so on load.

"""
    fallout_heating_on(options) -> Bool

Whether the heat of the falling condensate enters `p` and `Q_ss` (`options[:fallout_heating]`,
src/fallout_heating.jl). Absent: on wherever the condensate is on the FV/DG transport, off on
spline water, whose fluxes the heat cannot be formed from; `true` is refused there.
"""
function fallout_heating_on(options)::Bool
    fv = water_transport_fv(options)
    haskey(options, :fallout_heating) || return fv
    on = options[:fallout_heating]::Bool
    (on && !fv) && error(
        "options[:fallout_heating] = true needs the FV/DG condensate " *
        "(options[:water_transport] = :dg_condensate): the heat is formed from its " *
        "sedimentation fluxes; the spline water has none")
    return on
end

"The columns of the patch's `out` array: 3 (the heat, column `FVW_OUT_HEAT`) with the option on, else 2."
fvw_nout(options) = fallout_heating_on(options) ? 3 : 2

const FVW_OUT_HEAT = 3

"""
    _fallout_heat_col!(out, cap, F, ce, r0, i, hz, kD, dt)

Adds the heat [J m⁻³] of one falling mass moment to `out[r0+1:r0+kD, FVW_OUT_HEAT]`: column `i`
of its downward-positive step-mean face flux `F` (kD+1 faces, face k the bottom of cell k) and
the capture column `ce` of its specific energy.
"""
@inline function _fallout_heat_col!(out, cap, F, ce::Int, r0::Int, i::Int, hz, kD::Int, dt::Float64)
    @inbounds for k in 1:(kD-1)
        out[r0+k, FVW_OUT_HEAT] += dt * F[k+1, i] * (cap[r0+k+1, ce] - cap[r0+k, ce]) / hz[k]
    end
    return nothing
end

"""
    fallout_partner(Q, p, rho_d, rho_v, rho_liq, rho_ice) -> (dp, dq)

A heat `Q` [J m⁻³] at fixed densities: `dT = Q/(ρ_d C_vt)`, `dp = (R_m/C_vt) Q`,
`dQ_ss = −(∂ρ_v*/∂T dT + ∂ρ_v*/∂p dp)`, the coefficients of every other external heating.
"""
@inline function fallout_partner(Q, p, rho_d, rho_v, rho_liq, rho_ice)
    T = eos_temperature(p, rho_d, rho_v)
    cv = (rho_d * Cvd) + (rho_v * Cvv) + (rho_liq * Cl) + (rho_ice * Ci)
    dT = Q / cv
    dp = ((rho_d * Rd) + (rho_v * Rv)) * dT
    ph = p / 100.0
    dq = -((drho_vsat_dT(T, ph) * dT) + (drho_vsat_dp(T, ph) * dp))
    return dp, dq
end

"""
    fallout_store!(mtile, out, r0)

Phase B, after the transported condensate is in `var_np1`: the heat of the step (column
`FVW_OUT_HEAT` of `out`, rows `r0 .+ (1:n)`) into `p` and `Q_ss` of the tile.
"""
function fallout_store!(mtile, out, r0::Int)
    size(out, 2) >= FVW_OUT_HEAT || return nothing
    fv = mtile.fvw
    vars = mtile.model.grid_params.vars
    _fallout_store_points!(mtile.var_np1, out, r0, mtile.model.grid_params.kDim,
                           vars["p"], vars["rho_d"], vars["Q_ss"], mtile.mc_slots.rho_v,
                           fv.slots, fv.phase, ref_pressure(mtile.ref_state),
                           ref_rho_d(mtile.ref_state), mc_nu_vbar(mtile),
                           vapor_transform_mode(mtile.model.options),
                           vapor_mu(mtile.model.physical_params))
    return nothing
end

"1 for a liquid mass moment, 2 for an ice mass moment, 0 otherwise (numbers, volume moments, the vapor)."
_fallout_kind(name::AbstractString) =
    (name == "rho_v" || !_fvw_is_mass(name)) ? 0 : startswith(name, "i") ? 2 : 1

# (`pbar`, `rdbar`: reference profile matrices, values in column 1)
@noinline function _fallout_store_points!(vn::AbstractMatrix{Float64}, out, r0::Int, kD::Int,
                                          ip::Int, id::Int, iq::Int, iv::Int,
                                          slots::Vector{Int}, phase::Vector{Int},
                                          pbar, rdbar, nvbar, vtr::Symbol, vmu::Float64)
    @inbounds for g in 1:size(vn, 1)
        Q = out[r0+g, FVW_OUT_HEAT]
        Q == 0.0 && continue
        k = mod1(g, kD)
        rl = 0.0; ri = 0.0
        for m in eachindex(slots)
            phase[m] == 1 && (rl += vn[g, slots[m]])
            phase[m] == 2 && (ri += vn[g, slots[m]])
        end
        dp, dq = fallout_partner(Q, vn[g, ip] + pbar[k, 1], vn[g, id] + rdbar[k, 1],
                                 recover_rho_v(vn[g, iv], nvbar[k], vtr, vmu), rl, ri)
        vn[g, ip] += dp
        vn[g, iq] += dq
    end
    return nothing
end

# ── Checkpoints ──────────────────────────────────────────────────────────────────────────

"Record in a checkpoint just written that its run had the heat of the fallout (nothing with it off)."
function fallout_record!(path::AbstractString, model)
    (uses_pressure_reference(model.equation_set) && fallout_heating_on(model.options)) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["fallout_heating"] = true
    end
    return nothing
end

"""
    fallout_note_loaded(model) -> Bool

On loading a `.jld2` checkpoint: one log line where the run that wrote it and this run differ in
`fallout_heating`. Returns whether they do.
"""
function fallout_note_loaded(model)
    uses_pressure_reference(model.equation_set) || return false
    was = JLD2.jldopen(f -> haskey(f, "fallout_heating") && f["fallout_heating"]::Bool,
                       model.initial_conditions, "r")
    now = fallout_heating_on(model.options)
    was == now && return false
    println("Scythe: checkpoint $(model.initial_conditions) " *
            (was ? "was written with the heat of the fallout (fallout_heating) on; this run has it off" :
             "does not record the heat of the fallout (fallout_heating off, or a Scythe before the key); " *
             "this run has it on") *
            ". The state is loaded as it is, but the forecast from here is NOT a continuation of the " *
            "archived run. To continue that run, set physics.microphysics.fallout_heating = " *
            "\"$(was ? "on" : "off")\"")
    return true
end
