# condensate_energy_carry.jl -- options[:condensate_energy_carry] (config
# numerics.condensate_energy_carry): the condensate-proportional part of the total energy
# travels with the FV/DG condensate instead of being carried by the splines.
#
# E_t contains Σ_k (C_pv T − L_k + ke + gz) ρ_k over the condensed masses. Under the FV/DG
# condensate the ρ_k are not spline fields: every per-step refit F of the E_t slot moved
# (F − 1) Σ_k (C_pv T − L_k) ρ_k across a cloud edge that the ρ_k themselves did not move
# across. With the carriage on the slot named "E_t" holds
#
#     Ẽ' = E_t' − Σ_k c_k ρ_k,     c_l = C_pv T_0 − L_v(T_0),   c_i = C_pv T_0 − L_s(T_0),
#
# (c_l for cloud and rain, c_i for the three ice masses) and E_t is recovered by adding
# Σ_k c_k ρ_k of the carried FV/DG state. The c_k are CONSTANTS: only then is c_k ρ_k itself
# conserved by the fluxes that move ρ_k, on any grid and across any face. What stays on the
# splines per kilogram of condensate is C_l (T − T_0) + ke + gz (C_i for ice).
#
# WHERE IT ENTERS. Each path that moves condensate does to the slot what it does to E_t less
# c_k times what it does to ρ_k:
#   * advection by the FV/DG transport: nothing (the slot's own flux form advects Ẽ);
#   * sedimentation, vertical and horizontal mixing, the nest exchange of the mixing: their
#     energy ledgers carry e_k − c_k (`_fvw_capture_stage!` writes that into the capture), so
#     every ledger is the slot's; the census's ground flux adds c_k back (`_fvw_k_store!`);
#   * phase change and the microphysical sources leave E_t alone, so the slot takes −c_k Δρ_k of
#     the REALIZED increments (`_fvw_euler_sources!`, `_fvw_carry_etd!`).
# Readers of the TOTAL energy (the census, the energy budget, the `:energy` retrieval, every
# output) add Σ_k c_k ρ_k. The slot's own equation (advection and work, SI coefficients
# (Ẽ + p)/ρ_t, the interface bookings) reads the slot.
#
# CHECKPOINTS hold the slot and record the constants it was formed with
# (`cec_record!`, key "condensate_energy_carry"); a checkpoint without the key holds E_t.
# `cec_convert_loaded!` brings either into this run's convention.

"C_pv T_0 − L_v(T_0) [J/kg]: the specific energy the liquid condensate carries under the carriage."
const CEC_LIQUID = (Cpv * T_0) - L_v(T_0)
"C_pv T_0 − L_s(T_0) [J/kg]: likewise the ice masses."
const CEC_ICE = (Cpv * T_0) - L_s(T_0)

"""
    condensate_energy_carry(options) -> Bool

Whether the slot `"E_t"` holds `E_t − Σ_k c_k ρ_k` (`options[:condensate_energy_carry]`). Absent:
on wherever the condensate is on the FV/DG transport and the model temperature is `:eos` (E_t is
then passive, so the forecast does not depend on it); off elsewhere. `true` without an FV/DG
transport is refused: the spline condensate goes through the same refit as E_t.
"""
function condensate_energy_carry(options)::Bool
    fv = water_transport_fv(options)
    haskey(options, :condensate_energy_carry) ||
        return fv && temperature_mode(options) === :eos
    on = options[:condensate_energy_carry]::Bool
    (on && !fv) && error(
        "options[:condensate_energy_carry] = true needs the condensate on the FV/DG transport " *
        "(options[:water_transport] = :$(water_transport_mode(options)) carries it on the splines, " *
        "through the same refit as E_t)")
    return on
end

"`(c_l, c_i)` of the run's `\"E_t\"` slot [J/kg]; `(0.0, 0.0)` with the carriage off."
cec_constants(options) = condensate_energy_carry(options) ? (CEC_LIQUID, CEC_ICE) : (0.0, 0.0)

# c_k of the FV moment named `name` (`FVWTile.names`): the condensed masses only
_cec_moment(name::AbstractString, cl::Float64, ci::Float64) =
    (name == "rho_c" || name == "rho_r") ? cl :
    (startswith(name, "i") && endswith(name, "_q")) ? ci : 0.0

# (slot, c) of every condensed mass in the variable map `vars`
function _cec_slots(vars, cl::Float64, ci::Float64)
    s = Tuple{Int,Float64}[(mc_slot(vars, "rho_c"), cl), (mc_slot(vars, "rho_r"), cl)]
    ice = mc_ice_slot_indices(vars)
    for j in (1, 5, 9)
        ice[j] > 0 && push!(s, (ice[j], ci))
    end
    return s
end

# A[:, E_t, ...] .+= sgn Σ_k c_k A[:, k, ...], on the spectral matrix, or on the derivative slots
# `ders` of a physical array. A column without condensate is left bit for bit.
function _cec_add!(A::AbstractArray, vars, cl::Float64, ci::Float64; ders = ndims(A) == 3 ? axes(A, 3) : (1:1))
    (cl == 0.0 && ci == 0.0) && return A
    ie = vars["E_t"]
    for (s, c) in _cec_slots(vars, cl, ci), d in ders
        @inbounds for g in axes(A, 1)
            x = ndims(A) == 3 ? A[g, s, d] : A[g, s]
            x == 0.0 && continue
            ndims(A) == 3 ? (A[g, ie, d] += c * x) : (A[g, ie] += c * x)
        end
    end
    return A
end

"""
    cec_total!(physical, model) -> physical

The value column of the `"E_t"` slot of `physical` (rows × slots × derivatives, the condensate
columns the carried FV/DG state) turned into the total-energy perturbation `E_t − Ē_t`. A no-op
with the carriage off.
"""
cec_total!(A::AbstractArray, model) =
    _cec_add!(A, model.grid_params.vars, cec_constants(model.options)...; ders = 1:1)

"""
    cec_slot!(physical, model) -> physical

The inverse of [`cec_total!`](@ref): total energy (an initial-condition file's) into the slot.
"""
function cec_slot!(A::AbstractArray, model)
    cl, ci = cec_constants(model.options)
    return _cec_add!(A, model.grid_params.vars, -cl, -ci; ders = 1:1)
end

"""
    cec_with_total(f, grid, model)

Run `f()` with the `"E_t"` slot of `grid` (spectral, value and derivatives) holding the total
energy, and restore it bit for bit: the writers that dump the prognostic slots as they are.
"""
function cec_with_total(f, grid, model)
    (uses_pressure_reference(model.equation_set) && condensate_energy_carry(model.options)) || return f()
    vars = model.grid_params.vars
    ie = vars["E_t"]
    sp = grid.spectral[:, ie]; ph = grid.physical[:, ie, :]
    try
        cl, ci = cec_constants(model.options)
        _cec_add!(grid.spectral, vars, cl, ci)
        _cec_add!(grid.physical, vars, cl, ci)
        return f()
    finally
        grid.spectral[:, ie] .= sp
        grid.physical[:, ie, :] .= ph
    end
end

"""
    _fvw_carry_etd!(vnp1, fv, colstart, dr, dc, ice, di1, di2, di3) -> nothing

Column stage, after the exponential integrator's increments landed: the slot's share
`−Σ_k c_k Δρ_k` of the phase change (E_t itself is unchanged by it).
"""
@noinline function _fvw_carry_etd!(vnp1::AbstractMatrix, fv, colstart::Int, dr::Vector{Float64},
                                   dc::Vector{Float64}, ice::Bool, di1::Vector{Float64},
                                   di2::Vector{Float64}, di3::Vector{Float64})
    cl = fv.cl; ci = fv.ci; ie = fv.iE
    @inbounds for i in eachindex(dc)
        d = cl * (dc[i] + dr[i])
        ice && (d += ci * ((di1[i] + di2[i]) + di3[i]))
        d == 0.0 || (vnp1[colstart + i - 1, ie] -= d)
    end
    return nothing
end

# ── Checkpoints ──────────────────────────────────────────────────────────────────────────

"Record the constants of the slot in a checkpoint just written (nothing with the carriage off: it holds E_t)."
function cec_record!(path::AbstractString, model)
    (uses_pressure_reference(model.equation_set) && condensate_energy_carry(model.options)) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["condensate_energy_carry"] = collect(cec_constants(model.options))
    end
    return nothing
end

# the constants a loaded or opened JLD2 file was written with; zeros without the key
_cec_archived(f) = haskey(f, "condensate_energy_carry") ?
    (v = f["condensate_energy_carry"]; (Float64(v[1]), Float64(v[2]))) : (0.0, 0.0)
cec_archive(path::AbstractString) = JLD2.jldopen(_cec_archived, path, "r")

"""
    cec_convert_loaded!(patch, model) -> Bool

After a `.jld2` checkpoint's B-vectors were copied into `patch.spectral`: the `"E_t"` slot in this
run's convention, whatever the file's (`Ẽ_B = E_B − Σ_k c_k (ρ_k)_B`, or its inverse, or between
two sets of constants). Linear and exact on the B-vectors: the domain integral of E_t is the
file's. Returns whether anything was converted.
"""
function cec_convert_loaded!(patch, model)
    uses_pressure_reference(model.equation_set) || return false
    al, ai = cec_archive(model.initial_conditions)
    cl, ci = cec_constants(model.options)
    (al == cl && ai == ci) && return false
    _cec_add!(patch.spectral, model.grid_params.vars, al - cl, ai - ci)
    println("Scythe: checkpoint $(model.initial_conditions) holds " *
            (al == 0.0 && ai == 0.0 ? "the total energy in E_t" :
             "E_t less the condensate energy (c = $(al), $(ai) J/kg)") * "; converted to " *
            (cl == 0.0 && ci == 0.0 ? "the total energy" :
             "E_t less the condensate energy (c = $(cl), $(ci) J/kg)") *
            " on load (numerics.condensate_energy_carry)")
    return true
end

# the energy content Σ_m c_m Σ h M of a register matrix (k, [segment,] moment): the condensate
# energy that travels with the register's water; exactly 0.0 with the carriage off
function _cec_register_energy(fp, M::AbstractArray)
    hz = fp.work.grid.az.h
    s = 0.0
    @inbounds for m in axes(M, ndims(M))
        c = fp.ecar[m]
        c == 0.0 && continue
        for I in CartesianIndices(axes(M)[1:(end-1)])
            s += c * hz[I[1]] * M[I, m]
        end
    end
    return s
end

# the mixing's energy in transit of a restart sidecar `d` (`nest_mix_eout`, booked with the
# archive's e_k − c_k) in this run's convention: eout + Σ_m (c_m^archive − c_m) mout_m
function _cec_convert_eout!(eout::AbstractArray, mout::AbstractArray, fp, d)
    al, ai = _cec_archived(d)
    @inbounds for m in axes(mout, ndims(mout))
        dc = _cec_moment(fp.names[m], al, ai) - fp.ecar[m]
        dc == 0.0 && continue
        for I in CartesianIndices(eout)
            eout[I] += dc * mout[I, m]
        end
    end
    return eout
end

# the key as keywords of a `jldsave`: the FV sidecar's (the patch's own constants) and the restart
# state's; none with the carriage off
_cec_record(model) = condensate_energy_carry(model.options) ?
    (; condensate_energy_carry = collect(cec_constants(model.options))) : (;)
function _cec_sidecar(fp)
    all(iszero, fp.ecar) && return (;)
    return (; condensate_energy_carry = [CEC_LIQUID, CEC_ICE])
end
