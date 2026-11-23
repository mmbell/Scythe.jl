# Zero-buoyancy entraining-plume sounding: an analytic tropical sounding with finite CAPE
# set by entrainment, as an alternative to a tabulated (Dunion) sounding file.
#
# SOURCES (equation numbers are the papers' own; every formula below was checked against
# these texts, 2026-11-23):
#
#   [SO13]  Singh, M. S., and P. A. O'Gorman, 2013: Influence of entrainment on the thermal
#           stratification in simulations of radiative-convective equilibrium. GRL, 40,
#           4398-4403. Main text eqs. (1)-(4); Supporting Information S2, eqs. (1)-(2), the
#           moist-static-energy definition, the fallout step and the zero-buoyancy closure.
#   [R21]   Romps, D. M., 2021: Ascending columns, WTG, and convective aggregation. JAS, 78,
#           497-508. Appendix eqs. (A5)-(A10), (A28), (A29), (A33): the zero-buoyancy RCE
#           relative humidity of Romps (2014, J. Climate, 27, 7432-7449), restated by its
#           author. (Romps 2014 itself could not be retrieved; its equation numbers are not
#           cited here.)
#
# TEMPERATURE. A bulk plume of moist static energy `h` and total water `q_t` (both per unit
# TOTAL mass) entrains environmental air at the fractional rate ε [1/m] ([SO13] S2 eqs. 1-2):
#
#     dh/dz   = -ε (h   - h_e)                                   [SO13 S2 eq. (1)]
#     dq_t/dz = -ε (q_t - q_ve)                                  [SO13 S2 eq. (2)]
#
#     h = (1-q_t) c_pd (T-T₀) + q_v [c_pv (T-T₀) + L_v0] + q_l c_l (T-T₀) + g z
#
# ([SO13] S2, liquid only; the Springsteel constants, so h_v - h_l = L_v(T) exactly). With
# `fallout = :pseudo` ([SO13]'s default) the condensate is removed after every step and h
# recomputed at constant (p, T); `:reversible` keeps it. The environment is the
# temperature at which its DENSITY equals the plume's ("zero buoyancy", [SO13] S2 last
# paragraph): T_e [R_d(1-q_e) + R_v q_e] = T_p [R_d(1-q_t) + R_v q_v] (condensate volume
# neglected), at the environment's own humidity q_e = RH q*(T_e, p).
#
# RELATIVE HUMIDITY. Above the cloud base the environmental RH is the analytic RCE value of
# the zero-buoyancy bulk plume with entrainment ε and detrainment δ and a precipitation
# efficiency of one (every condensate falls out without evaporating in the environment),
# [R21] (A33) with (A28), (A29):
#
#     RH = [A + δ - sqrt((A + δ)² - 4 B δ)] / (2B)                    [R21 (A33)]
#     A  = L/(R_v T²) · [g (1 + q* L/(R_a T)) + q* L ε] / [c_p + q* L²/(R_v T²)] - g/(R_a T)
#     B  = L/(R_v T²) ·  q* L ε                         / [c_p + q* L²/(R_v T²)]
#
# evaluated locally (T, p, ε(z), δ(z)) with L = L_v(T), c_p = c_pd and q* the model's own
# (Buck, over liquid) saturation specific humidity. It is coded in the algebraically equal,
# cancellation-free form RH = 2δ / [A + δ + sqrt((A + δ)² - 4Bδ)], which is the B → 0
# (ε → 0) limit RH = δ/(δ + A) of [R21] (A6) with γ = A ([R21] (A11)) without a 0/0.
#
# Saturation is over LIQUID everywhere (Buck 1981 with the enhancement factor: the curve the
# model's own saturation adjustment uses, `rho_v_sat`); the plume carries no ice and no latent
# heat of fusion. Above the freezing level the environment is additionally capped at
# `ice_saturation_cap` times ice saturation so the initial state cannot nucleate ice.

# (`PLUME_ENTRAINMENT_PROFILES` and `PLUME_FALLOUT_MODES` are defined in src/config.jl.)

# Integration step of the plume [m]. [SO13] used forward differences at 50 m; 5 m makes the
# first-order splitting error negligible (halving it moves T by < 2e-4 K below 14 km).
const PLUME_DZ = 5.0

# --- thermodynamic helpers (Springsteel constants; specific humidities per TOTAL mass) ---

_ps_esl(T, p_Pa) = 100.0 * sat_pressure_liquid_buck(T, p_Pa / 100.0)          # [Pa]
_ps_esi(T, p_Pa) = 100.0 * sat_pressure_ice_buck(T, p_Pa / 100.0)              # [Pa]
"Saturation specific humidity over liquid [kg/kg of moist air] (Buck, the model's curve)."
_ps_qsat(T, p_Pa) = (e = _ps_esl(T, p_Pa); Eps * e / (p_Pa - (1.0 - Eps) * e))
_ps_q_from_e(e, p_Pa) = Eps * e / (p_Pa - (1.0 - Eps) * e)
_ps_e_from_q(q, p_Pa) = q * p_Pa / (Eps + (1.0 - Eps) * q)

"Moist static energy per unit total mass ([SO13] S2), liquid water only."
function _ps_mse(T, q_t, q_v, z)
    q_l = q_t - q_v
    dT = T - T_0
    return (1.0 - q_t) * Cpd * dT + q_v * (Cpv * dT + L_v0) + q_l * Cl * dT + gravity * z
end

"Density gas constant × T: ρ = p / _ps_RT(...) (condensate carries mass, no volume)."
_ps_RT(T, q_t, q_v) = T * (Rd * (1.0 - q_t) + Rv * q_v)

"Plume temperature and vapor from (h, q_t, p, z): saturation adjustment over liquid."
function _ps_plume_T(h, q_t, p_Pa, z, Tguess)
    function f(T)
        qv = min(q_t, _ps_qsat(T, p_Pa))
        return _ps_mse(T, q_t, qv, z) - h
    end
    T = Tguess
    for _ in 1:60
        F = f(T)
        dF = (f(T + 1.0e-4) - F) / 1.0e-4
        dT = -F / dF
        T += dT
        abs(dT) < 1.0e-10 && break
    end
    return T, min(q_t, _ps_qsat(T, p_Pa))
end

"""
    romps_coefficients(T, p_Pa, ε) -> (A, B)

[R21] appendix eqs. (A28) and (A29), so that γ = -∂ln q*/∂z = A - B·RH ([R21] (A11)), with
`L = L_v(T)`, `c_p = c_pd`, `R_a = R_d` and q* the Buck saturation specific humidity over
liquid at (`T`, `p_Pa`); ε is the fractional entrainment rate [1/m].
"""
function romps_coefficients(T::Real, p_Pa::Real, ε::Real)
    qs = _ps_qsat(T, p_Pa)
    L = L_v(T)
    den = Cpd + qs * L^2 / (Rv * T^2)
    A = L / (Rv * T^2) * (gravity * (1.0 + qs * L / (Rd * T)) + qs * L * ε) / den -
        gravity / (Rd * T)                                                      # (A28)
    B = L / (Rv * T^2) * (qs * L * ε) / den                                    # (A29)
    return A, B
end

"""
    romps_relative_humidity(T, p_Pa, ε, δ) -> RH

The zero-buoyancy RCE relative humidity of Romps (2014) as restated in Romps (2021, JAS,
78, 497-508) appendix eq. (A33) with (A28)-(A29), at temperature `T` [K], pressure `p_Pa`
[Pa], fractional entrainment `ε` and detrainment `δ` rates [1/m]. Precipitation efficiency
one. `L = L_v(T)`, `c_p = c_pd`, `R_a = R_d`, and q* the Buck saturation specific humidity
over liquid. Coded in the cancellation-free form `2δ/(A + δ + √((A+δ)² - 4Bδ))`, the
smaller root of B RH² - (A + δ) RH + δ = 0, i.e. RH = δ/(δ + γ) ([R21] (A6), r = 1).
"""
function romps_relative_humidity(T::Real, p_Pa::Real, ε::Real, δ::Real)
    A, B = romps_coefficients(T, p_Pa, ε)
    disc = (A + δ)^2 - 4.0 * B * δ
    disc < 0.0 && error("romps_relative_humidity: (A + δ)² < 4Bδ at T = $T, p = $p_Pa")
    return 2.0 * δ / (A + δ + sqrt(disc))                                       # (A33)
end

"""
    romps_lapse_rate(T, p_Pa, ε, RH) -> Γ [K/m]

[R21] eq. (A10): the zero-buoyancy lapse rate at the given environmental RH (diagnostic only;
the sounding integrates the full plume, this is the linearized check).
"""
function romps_lapse_rate(T::Real, p_Pa::Real, ε::Real, RH::Real)
    qs = _ps_qsat(T, p_Pa)
    L = L_v(T)
    return (gravity * (1.0 + qs * L / (Rd * T)) + qs * L * ε * (1.0 - RH)) /
           (Cpd + qs * L^2 / (Rv * T^2))
end

"""
    plume_entrainment_rate(prm, z, z_lcl) -> ε [1/m]

`:constant` → `prm.entrainment_rate` above the lifting condensation level `z_lcl`;
`:inverse_height` → `prm.entrainment_coefficient / z` there ([SO13] §3.1, ε = ε̂/z).
Zero below `z_lcl` in both ([SO13]: entrainment acts only above the cloud base).
"""
function plume_entrainment_rate(prm, z::Real, z_lcl::Real)
    z < z_lcl && return 0.0
    return prm.entrainment_profile === :constant ? prm.entrainment_rate :
           prm.entrainment_coefficient / max(z, 1.0)
end

"""
    plume_environment_rh(prm, T, p_Pa, z, ε, rh_bl, z_bl) -> (RH, RH_romps)

The environmental relative humidity (over liquid) at a level above the mixed layer: the
Romps value, blended linearly from the mixed-layer-top value `rh_bl` over
`prm.transition_depth` above `z_bl`, then capped at `prm.ice_saturation_cap` × ice
saturation where `T < 273.15 K`. Also returns the unblended, uncapped Romps value.
"""
function plume_environment_rh(prm, T, p_Pa, z, ε, rh_bl, z_bl)
    rr = romps_relative_humidity(T, p_Pa, ε, prm.detrainment_rate)
    w = prm.transition_depth > 0.0 ? clamp((z - z_bl) / prm.transition_depth, 0.0, 1.0) : 1.0
    rh = (1.0 - w) * rh_bl + w * rr
    if T < 273.15
        rh = min(rh, prm.ice_saturation_cap * _ps_esi(T, p_Pa) / _ps_esl(T, p_Pa))
    end
    return rh, rr
end

# Environment temperature and vapor at zero buoyancy against a plume whose density is set
# by RT_p = T_p [R_d(1-q_t) + R_v q_v]. `rhfun(T)` gives the environmental RH at T.
function _ps_environment(RT_p, p_Pa, rhfun, Tguess)
    T = Tguess
    qe = 0.0; rh = 0.0
    for _ in 1:100
        rh = rhfun(T)
        qe = rh * _ps_qsat(T, p_Pa)
        Tn = RT_p / (Rd * (1.0 - qe) + Rv * qe)
        abs(Tn - T) < 1.0e-11 && (T = Tn; break)
        T = Tn
    end
    rh = rhfun(T); qe = rh * _ps_qsat(T, p_Pa)
    return T, qe, rh
end

"""
    plume_sounding(prm; z_top = 40.0e3, dz = PLUME_DZ) -> NamedTuple

Integrate the zero-buoyancy entraining plume of `prm` (an [`EntrainingPlumeSounding`](@ref))
from the surface to `z_top` and return the environment and plume on the integration levels:

`z, p` [Pa], `T`, `q_v` (specific), `r_v` (mixing ratio), `rh` (over liquid), `rh_romps`
(the unblended analytic value; `NaN` in the mixed layer and stratosphere), `rho` (moist
density), `T_plume`, `q_t_plume`, `q_v_plume`, `rho_plume`, `eps`, `delta` [1/m], and the
scalars `z_bl`, `z_lcl`, `z_tropopause`.

Layers: a well-mixed boundary layer (constant h and q_t, the plume IS the environment) to
`boundary_layer_depth`; above it the environment is at zero buoyancy with the plume, which
rises without entrainment to its lifting condensation level and entrains above it; when the
environment cools to `tropopause_temperature` it becomes isothermal at that temperature
with the vapor mixing ratio held at its tropopause value. Every level is hydrostatic,
dp/dz = -g ρ (trapezoidal in the density, predictor-corrector).
"""
function plume_sounding(prm; z_top::Real = 40.0e3, dz::Real = PLUME_DZ)
    prm.entrainment_profile in PLUME_ENTRAINMENT_PROFILES ||
        error("plume_sounding: entrainment_profile = $(prm.entrainment_profile)")
    prm.fallout in PLUME_FALLOUT_MODES || error("plume_sounding: fallout = $(prm.fallout)")
    0.0 < prm.surface_relative_humidity < 1.0 ||
        error("plume_sounding: surface_relative_humidity must be in (0, 1)")
    pseudo = prm.fallout === :pseudo

    # Surface state (environment = plume in the mixed layer).
    p0 = prm.surface_pressure
    T0s = prm.surface_temperature
    q0s = prm.surface_relative_humidity * _ps_qsat(T0s, p0)
    h = _ps_mse(T0s, q0s, q0s, 0.0)
    qt = q0s

    # Lifting condensation level of the surface air (the dry plume conserves h and q_t).
    z_lcl = _ps_find_lcl(h, qt, p0, T0s)
    z_bl = prm.boundary_layer_depth
    z_bl < z_lcl || error("plume_sounding: boundary_layer_depth = $(z_bl) m is not below " *
                          "the lifting condensation level $(round(z_lcl, digits = 1)) m of " *
                          "the surface air; the mixed layer would be saturated")

    n = Int(floor(z_top / dz)) + 1
    zz = collect(range(0.0, step = dz, length = n))
    out = (z = zz, p = zeros(n), T = zeros(n), q_v = zeros(n), r_v = zeros(n), rh = zeros(n),
           rh_romps = fill(NaN, n), rho = zeros(n), T_plume = zeros(n), q_t_plume = zeros(n),
           q_v_plume = zeros(n), rho_plume = zeros(n), eps = zeros(n), delta = zeros(n))

    T, qv = T0s, q0s
    Te, qe = T0s, q0s
    p = p0
    rh_bl = NaN
    strat = false
    z_tp = NaN
    q_strat = 0.0
    for k in 1:n
        z = zz[k]
        if k > 1
            zprev = zz[k-1]
            ε_prev = out.eps[k-1]
            # explicit entrainment over the step, with the level-k-1 environment
            hpre = h - ε_prev * (h - _ps_mse(out.T[k-1], out.q_v[k-1], out.q_v[k-1], zprev)) * dz
            qtpre = qt - ε_prev * (qt - out.q_v[k-1]) * dz
            RTprev = _ps_RT(out.T[k-1], out.q_v[k-1], out.q_v[k-1])
            pk = out.p[k-1] * exp(-gravity * dz / RTprev)      # predictor
            local st
            for _ in 1:3                                         # corrector sweeps
                st = _ps_level(prm, pseudo, hpre, qtpre, pk, z, T, Te, z_bl, z_lcl, rh_bl,
                               strat, out.T[k-1], q_strat)
                RTk = _ps_RT(st.Te, st.qe, st.qe)
                pk = out.p[k-1] * exp(-gravity * dz * 0.5 * (1.0 / RTprev + 1.0 / RTk))
            end
            st = _ps_level(prm, pseudo, hpre, qtpre, pk, z, T, Te, z_bl, z_lcl, rh_bl,
                           strat, out.T[k-1], q_strat)
            p = pk
            h, qt, T, qv, Te, qe = st.h, st.qt, st.T, st.qv, st.Te, st.qe
            out.rh_romps[k] = st.rr
            if !strat && Te <= prm.tropopause_temperature
                strat = true
                z_tp = z
                Te = prm.tropopause_temperature
                q_strat = qe
                out.rh_romps[k] = NaN
                # this level's pressure, with the clamped temperature
                p = out.p[k-1] * exp(-gravity * dz * 0.5 *
                                     (1.0 / RTprev + 1.0 / _ps_RT(Te, qe, qe)))
            end
        end
        if z <= z_bl
            rh_bl = qv / _ps_qsat(T, p)
        end
        ε = strat ? 0.0 : plume_entrainment_rate(prm, z, z_lcl)
        out.p[k] = p; out.T[k] = Te; out.q_v[k] = qe; out.r_v[k] = qe / (1.0 - qe)
        out.rh[k] = qe / _ps_qsat(Te, p)
        out.rho[k] = p / _ps_RT(Te, qe, qe)
        out.T_plume[k] = T; out.q_t_plume[k] = qt; out.q_v_plume[k] = qv
        out.rho_plume[k] = p / _ps_RT(T, pseudo ? qv : qt, qv)
        out.eps[k] = ε
        out.delta[k] = strat ? 0.0 : prm.detrainment_rate
    end
    return merge(out, (z_bl = z_bl, z_lcl = z_lcl, z_tropopause = z_tp))
end

# One level: plume saturation adjustment (+ fallout) and the zero-buoyancy environment.
function _ps_level(prm, pseudo, hpre, qtpre, p, z, Tg, Teg, z_bl, z_lcl, rh_bl, strat,
                   Tprev_env, q_strat)
    T, qv = _ps_plume_T(hpre, qtpre, p, z, Tg)
    h, qt = hpre, qtpre
    if pseudo && qt > qv
        qt = qv
        h = _ps_mse(T, qt, qv, z)
    end
    rr = NaN
    if strat
        Te = prm.tropopause_temperature
        qe = q_strat
    elseif z <= z_bl
        Te, qe = T, qv                     # the mixed layer is the plume
    else
        RTp = _ps_RT(T, pseudo ? qv : qt, qv)
        ε = plume_entrainment_rate(prm, z, z_lcl)
        rhf = Tt -> plume_environment_rh(prm, Tt, p, z, ε, rh_bl, z_bl)[1]
        Te, qe, _ = _ps_environment(RTp, p, rhf, Teg)
        rr = romps_relative_humidity(Te, p, ε, prm.detrainment_rate)
    end
    return (h = h, qt = qt, T = T, qv = qv, Te = Te, qe = qe, rr = rr)
end

# LCL of a dry plume conserving h and q_t hydrostatically in its own density (no
# entrainment below the cloud base), by marching at PLUME_DZ and interpolating.
function _ps_find_lcl(h, qt, p0, T0)
    z, p, T = 0.0, p0, T0
    s_prev = qt - _ps_qsat(T, p)
    for _ in 1:2_000_000
        RT = _ps_RT(T, qt, qt)
        z += PLUME_DZ
        p *= exp(-gravity * PLUME_DZ / RT)
        T = (h - gravity * z) / ((1.0 - qt) * Cpd + qt * Cpv) + T_0 -
            qt * L_v0 / ((1.0 - qt) * Cpd + qt * Cpv)              # unsaturated, exact
        s = qt - _ps_qsat(T, p)
        if s >= 0.0
            return z - PLUME_DZ * s / (s - s_prev)
        end
        s_prev = s
    end
    error("plume_sounding: no lifting condensation level below 10000 km")
end

"""
    write_plume_sounding(path, prm; z_top = 40.0e3, dz_out = 50.0) -> path

Write the plume sounding of `prm` in the WRF `input_sounding` / Dunion `.ref` format that
`reference_state.sounding` reads (`Springsteel.calculate_pressure_reference_state`): a
surface line `p_sfc[hPa] θ_sfc[K] r_v,sfc[g/kg]`, then `z[m] θ[K] r_v[g/kg] u v` every
`dz_out` metres to `z_top` (u = v = 0: the idealized cases start at rest). θ uses the
Springsteel convention T (p₀/p)^(R_d/c_pd); r_v is the vapor MIXING ratio. `z_top` must
lie above the model lid.
"""
function write_plume_sounding(path::AbstractString, prm; z_top::Real = 40.0e3,
                              dz_out::Real = 50.0)
    s = plume_sounding(prm; z_top = z_top)
    stride = max(1, round(Int, dz_out / PLUME_DZ))
    θ(k) = s.T[k] * (p_0 / (s.p[k] / 100.0))^(Rd / Cpd)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        r(x, d) = string(round(x, digits = d))
        println(io, join((r(s.p[1] / 100.0, 4), r(θ(1), 5), r(1000.0 * s.r_v[1], 6)), "  "))
        for k in (1 + stride):stride:length(s.z)
            println(io, join((r(s.z[k], 3), r(θ(k), 5), r(1000.0 * s.r_v[k], 9), "0.0", "0.0"),
                             "  "))
        end
    end
    return path
end

"""
    read_sounding_profile(path; dz = PLUME_DZ, z_top = nothing) -> NamedTuple

A `.ref` sounding read and integrated exactly as the model reads it (piecewise-linear θ and
r_v in height, as `Springsteel._interp_to_levels`; hydrostatic dp/dz = -g ρ_d (1 + r_v)
from the file's surface pressure, θ = T (p₀/p)^(R_d/c_pd)), on a uniform `dz` grid to
`z_top` (default: the file's top level). Returns `(z, p [Pa], T, r_v, q_v, rh)`.
"""
function read_sounding_profile(path::AbstractString; dz::Real = PLUME_DZ,
                               z_top::Union{Nothing,Real} = nothing)
    alt = Float64[]; th = Float64[]; rv = Float64[]
    psfc = 0.0
    open(path) do io
        sfc = split(readline(io))
        psfc = parse(Float64, sfc[1]) * 100.0
        push!(alt, 0.0); push!(th, parse(Float64, sfc[2])); push!(rv, parse(Float64, sfc[begin + 2]))
        for line in eachline(io)
            isempty(strip(line)) && break
            f = split(line)
            push!(alt, parse(Float64, f[1])); push!(th, parse(Float64, f[2]))
            push!(rv, parse(Float64, f[begin + 2]))
        end
    end
    rv .*= 1.0e-3
    ztop = z_top === nothing ? alt[end] : Float64(z_top)
    zz = collect(0.0:dz:ztop)
    interp(v, z) = (j = searchsortedlast(alt, z); j >= length(alt) ? v[end] :
                    v[j] + (z - alt[j]) * (v[j+1] - v[j]) / (alt[j+1] - alt[j]))
    θz = [interp(th, z) for z in zz]
    rz = [interp(rv, z) for z in zz]
    n = length(zz)
    p = zeros(n); T = zeros(n)
    Tof(θ, pp) = θ * (pp / (100.0 * p_0))^(Rd / Cpd)
    RTof(Tk, r) = Tk * (Rd + Rv * r) / (1.0 + r)          # p = ρ_t RT, ρ_t = ρ_d (1 + r)
    p[1] = psfc; T[1] = Tof(θz[1], psfc)
    for k in 2:n
        RTa = RTof(T[k-1], rz[k-1])
        pk = p[k-1] * exp(-gravity * dz / RTa)
        for _ in 1:3
            Tk = Tof(θz[k], pk)
            pk = p[k-1] * exp(-gravity * dz * 0.5 * (1.0 / RTa + 1.0 / RTof(Tk, rz[k])))
        end
        p[k] = pk; T[k] = Tof(θz[k], pk)
    end
    q = rz ./ (1.0 .+ rz)
    rh = [q[k] / _ps_qsat(T[k], p[k]) for k in 1:n]
    return (z = zz, p = p, T = T, r_v = rz, q_v = q, rh = rh)
end

"""
    parcel_cape(z, p, T, q_v; mixed_layer_depth = 0.0, fallout = :pseudo)
        -> (cape, cin, z_lcl, z_lfc, z_el)

CAPE and CIN [J/kg] of an UNDILUTE parcel lifted from the surface through the environment
`(z, p [Pa], T, q_v specific)`, liquid only (the model's saturation), pseudo-adiabatic by
default (condensate removed, [SO13] S2's fallout step with ε = 0). With
`mixed_layer_depth > 0` the parcel starts with the mean T-at-surface-pressure (via mean θ)
and mean q_v of the lowest `mixed_layer_depth` metres. Buoyancy uses the density
temperatures, b = g (T_ρ,parcel - T_ρ,env) / T_ρ,env. CAPE integrates b > 0 from the level
of free convection to the equilibrium level; CIN integrates b < 0 below the LFC.
"""
function parcel_cape(z::AbstractVector, p::AbstractVector, T::AbstractVector,
                     q_v::AbstractVector; mixed_layer_depth::Real = 0.0,
                     fallout::Symbol = :pseudo)
    n = length(z)
    if mixed_layer_depth > 0.0
        m = findall(<=(mixed_layer_depth), z)
        κ = Rd / Cpd
        θm = sum(T[k] * (p[1] / p[k])^κ for k in m) / length(m)
        q0 = sum(q_v[k] for k in m) / length(m)
        T0 = θm
    else
        q0 = q_v[1]; T0 = T[1]
    end
    h = _ps_mse(T0, q0, q0, z[1])
    qt = q0
    Tp = T0
    b = zeros(n)
    zl = NaN
    for k in 1:n
        Tp, qv = _ps_plume_T(h, qt, p[k], z[k], Tp)
        isnan(zl) && qv < qt && (zl = z[k])
        qtd = qt
        if fallout === :pseudo && qt > qv
            qt = qv; h = _ps_mse(Tp, qt, qv, z[k]); qtd = qt
        end
        b[k] = gravity * (_ps_RT(Tp, qtd, qv) - _ps_RT(T[k], q_v[k], q_v[k])) /
               _ps_RT(T[k], q_v[k], q_v[k])
    end
    # LFC: first level above the LCL from which b stays positive for >= 100 m.
    klcl = isnan(zl) ? n : searchsortedfirst(z, zl)
    klfc = 0
    for k in klcl:n-1
        if b[k] > 0.0
            kk = min(n, k + max(1, round(Int, 100.0 / (z[2] - z[1]))))
            all(>(0.0), view(b, k:kk)) && (klfc = k; break)
        end
    end
    klfc == 0 && return (cape = 0.0, cin = NaN, z_lcl = zl, z_lfc = NaN, z_el = NaN)
    kel = klfc
    while kel < n && b[kel+1] > 0.0
        kel += 1
    end
    trap(f, a, c) = sum(0.5 * (f(k) + f(k + 1)) * (z[k+1] - z[k]) for k in a:c-1; init = 0.0)
    cape = trap(k -> max(b[k], 0.0), klfc, kel)
    cin = trap(k -> min(b[k], 0.0), 1, klfc)
    return (cape = cape, cin = cin, z_lcl = zl, z_lfc = z[klfc], z_el = z[kel])
end
