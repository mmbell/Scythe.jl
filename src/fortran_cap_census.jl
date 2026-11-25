# ══════════════════════════════════════════════════════════════════════════════
# THE FORTRAN-ERA CAP CENSUS — where the state would have hit a limit the port does not apply
# ══════════════════════════════════════════════════════════════════════════════
#
# The port removed ISHMAEL's state caps and write-backs on principle (TeX §Departures (b),
# reference/Scythe_moist_compressible.tex:1348-1349): a cap that bites hides a process rate
# that is wrong. This census keeps the information a cap carried without the cap: at every
# output time it counts the points where the state is past one of the Fortran's limits,
# reports the worst value and where it is, writes that to the snapshot's global attributes
# (`cap_<name>_count`, `_worst`, `_x`, `_z`) and, unless `options[:fortran_cap_warnings] =
# false`, prints one census line and warns once per cap per run. It reads the derived fields
# the writer already has; it changes nothing, so the model state is bitwise the same with it
# on or off.
#
# Not here, because they are rates and not states: the reservoir/Δt caps (sublimation and
# melting ≥ −q_i/Δt, Fortran 1270, 1517, 1526; Bigg ≤ q_r/Δt, n_r/Δt, 1572-1573; autoconversion
# number ≤ n_c/Δt, 1705; homogeneous freezing of the whole reservoir in one step, 1545-1553;
# aggregation's ratioagg, 4400-4426). The port realizes those draws with the J₀ donor factors,
# and the donor census (`MC_DONOR_*`, `options[:stiffness_trace]`) already reports where a draw
# would have exceeded one reservoir per step. Also not here, because the port still applies
# them as clamps: the ice fall speed cap 25 m/s (2366-2369), the rain fall speed cap 9.1 m/s
# (2219-2220), the DeMott existing-ice ceiling (1591-1596, `ISHMAEL_IN_CEILING`), and the
# var_check density/size limits as READ by the rates (`_ice_effective`; the carried state is
# not rewritten, which is what the `var_check_*` rows below measure).

"""
    FORTRAN_CAPS

The table of Fortran-era state limits the census checks, one row per limit. Each row is
`(name, fortran, port, units, check)`: `check(p)` takes the per-point context
[`_cap_point`](@ref) builds and returns the value to report where the limit is exceeded and
`NaN` where it is not; the census ranks exceedances by that value (largest is worst). Adding
a limit is adding a row.
"""
const FORTRAN_CAPS = (
    (name = :ice1_number_1000L, fortran = "module_mp_jensen_ishmael.F:2198-2201 ni <= 1000/L",
     port = "not applied (ishmael_ni_cap unused)", units = "m^-3",
     check = p -> p.n[1] > 1.0e6 ? p.n[1] : NaN),
    (name = :ice2_number_1000L, fortran = "module_mp_jensen_ishmael.F:2198-2201 ni <= 1000/L",
     port = "not applied (ishmael_ni_cap unused)", units = "m^-3",
     check = p -> p.n[2] > 1.0e6 ? p.n[2] : NaN),
    (name = :ice3_number_1000L, fortran = "module_mp_jensen_ishmael.F:2198-2201 ni <= 1000/L",
     port = "not applied (ishmael_ni_cap unused)", units = "m^-3",
     check = p -> p.n[begin + 2] > 1.0e6 ? p.n[begin + 2] : NaN),
    (name = :ice1_number_floor, fortran = "module_mp_jensen_ishmael.F:1017 ni = max(ni,QNSMALL)",
     port = "population gate: mass with no number (dead mass)", units = "kg m^-3",
     check = p -> p.dead[1] ? p.m[1] : NaN),
    (name = :ice2_number_floor, fortran = "module_mp_jensen_ishmael.F:1017 ni = max(ni,QNSMALL)",
     port = "population gate: mass with no number (dead mass)", units = "kg m^-3",
     check = p -> p.dead[2] ? p.m[2] : NaN),
    (name = :ice3_number_floor, fortran = "module_mp_jensen_ishmael.F:1017 ni = max(ni,QNSMALL)",
     port = "population gate: mass with no number (dead mass)", units = "kg m^-3",
     check = p -> p.dead[begin + 2] ? p.m[begin + 2] : NaN),
    (name = :ice_var_check_number_down, fortran = "module_mp_jensen_ishmael.F:3101-3196 var_check (small-ice/density limits)",
     port = "rates read the limited number; carried number relaxed on tau_vc", units = "n_carried/n_eff",
     check = p -> p.vc_down > 1.0 + 1.0e-6 ? p.vc_down : NaN),
    (name = :ice_var_check_number_up, fortran = "module_mp_jensen_ishmael.F:3171-3193 var_check (large-ice limit 1 mm)",
     port = "rates read the limited number; carried number relaxed on tau_vc", units = "n_eff/n_carried",
     check = p -> p.vc_up > 1.0 + 1.0e-6 ? p.vc_up : NaN),
    (name = :ice3_size_0p5mm, fortran = "module_mp_jensen_ishmael.F:2604-2612 aggregate a_n <= 0.5 mm",
     port = "not applied (ishmael_agg_size_cap unused)", units = "m",
     check = p -> p.ani3 > 0.5e-3 ? p.ani3 : NaN),
    (name = :rain_slope_min, fortran = "module_mp_jensen_ishmael.F:2208-2211 lamr >= LAMMINR",
     port = "DSD readers clamp; carried n_r not rewritten", units = "LAMMINR/lamr",
     check = p -> p.lam > 0.0 && p.lam < ISHMAEL_LAMMINR ? ISHMAEL_LAMMINR / p.lam : NaN),
    (name = :rain_slope_max, fortran = "module_mp_jensen_ishmael.F:2212-2215 lamr <= LAMMAXR",
     port = "DSD readers clamp; carried n_r not rewritten", units = "lamr/LAMMAXR",
     check = p -> p.lam > ISHMAEL_LAMMAXR ? p.lam / ISHMAEL_LAMMAXR : NaN),
    (name = :rain_number_floor, fortran = "module_mp_jensen_ishmael.F:2205 nr = max(nr,QNSMALL)",
     port = "rain mass with no number (rain population source)", units = "kg m^-3",
     check = p -> p.rdead ? p.qr_rho : NaN),
)

"""
    _cap_point(rho_d, rho_r, n_r, ice, I; mass_axes) -> NamedTuple

Everything [`FORTRAN_CAPS`](@ref) reads at one output point `I`, formed once: the three ice
species' recovered number [m⁻³] and mass [kg m⁻³], whether each is DEAD (mass past the
population gate's threshold with no carried number), the var_check number ratios over the
live species (worst of the three, `n_carried/n_eff` and its inverse, from
[`_ice_effective`](@ref) at the run's `mass_axes`), the aggregate's effective characteristic
a-axis, and the rain slope `(π ρ_w n_r/q_r)^{1/3}` of the carried pair (0 where the rain has
no carried number or no mass). `n_r`/`ice` are `nothing` when the run does not carry them.
"""
function _cap_point(rho_d, rho_r, n_r, ice, I; mass_axes::Bool = true)
    ra = rho_d[I]
    n = (0.0, 0.0, 0.0); m = (0.0, 0.0, 0.0); dead = (false, false, false)
    vc_down = 0.0; vc_up = 0.0; ani3 = 0.0
    if ice !== nothing
        m = ntuple(k -> max(ice[4k - 3][I], 0.0), 3)
        n = ntuple(k -> max(ice[4k - 2][I], 0.0), 3)
        dead = ntuple(k -> m[k] > ISHMAEL_QSMALL * ra && n[k] <= 0.0, 3)
        for k in 1:3
            (m[k] > ISHMAEL_QSMALL * ra && n[k] > 0.0) || continue
            e = _ice_effective(m[k] / ra, n[k] / ra, max(ice[4k - 1][I], 0.0) / ra,
                               max(ice[4k][I], 0.0) / ra, k; mass_axes = mass_axes)
            r = (n[k] / ra) / e.ni
            vc_down = max(vc_down, r); vc_up = max(vc_up, 1.0 / r)
            k == 3 && (ani3 = e.ani)
        end
    end
    qr_rho = max(rho_r[I], 0.0)
    nr = n_r === nothing ? NaN : n_r[I]
    rain = qr_rho > ISHMAEL_QSMALL * ra
    rdead = rain && n_r !== nothing && !(nr > 0.0)
    lam = (rain && n_r !== nothing && nr > 0.0) ? (ISHMAEL_PI * ISHMAEL_RHOW * nr / qr_rho)^(1 / 3) : 0.0
    return (; n, m, dead, vc_down, vc_up, ani3, lam, rdead, qr_rho)
end

"""
    fortran_cap_census(rho_d, rho_r, n_r, ice, x, z; mass_axes = true) -> Vector{NamedTuple}

One snapshot's census over the regular output points (`rho_d` etc. are `(n_col, n_k)`
arrays; `ice` the twelve recovered ice moments or `nothing`; `n_r` or `nothing`; `x` the
column coordinate per column, `z` the levels). Returns, per [`FORTRAN_CAPS`](@ref) row in
order, `(name, count, worst, x, z)`: the number of points past the limit, the worst
reported value and where it is (`NaN` location when `count == 0`). Pure: reads only.
"""
function fortran_cap_census(rho_d, rho_r, n_r, ice, x::AbstractVector, z::AbstractVector;
                            mass_axes::Bool = true)
    nc = length(FORTRAN_CAPS)
    cnt = zeros(Int, nc); worst = fill(-Inf, nc); wi = fill(0, nc); wk = fill(0, nc)
    for I in CartesianIndices(rho_d)
        p = _cap_point(rho_d, rho_r, n_r, ice, I; mass_axes)
        for (j, c) in enumerate(FORTRAN_CAPS)
            v = c.check(p)
            isnan(v) && continue
            cnt[j] += 1
            if v > worst[j]
                worst[j] = v; wi[j] = I[1]; wk[j] = I[2]
            end
        end
    end
    return [(name = c.name, count = cnt[j], worst = cnt[j] > 0 ? worst[j] : 0.0,
             x = cnt[j] > 0 ? Float64(x[wi[j]]) : NaN, z = cnt[j] > 0 ? Float64(z[wk[j]]) : NaN)
            for (j, c) in enumerate(FORTRAN_CAPS)]
end

"""
    fortran_cap_attributes(census) -> Vector{Pair{String,Any}}

The census as NetCDF global attributes, `cap_<name>_count`, `cap_<name>_worst`,
`cap_<name>_x`, `cap_<name>_z` for every row (zeros and `NaN` locations where nothing was
hit), so a run's files carry it whether or not anything was printed.
"""
function fortran_cap_attributes(census)
    out = Pair{String,Any}[]
    for c in census
        s = "cap_" * String(c.name)
        push!(out, s * "_count" => c.count, s * "_worst" => c.worst, s * "_x" => c.x,
              s * "_z" => c.z)
    end
    return out
end

"""
    fortran_cap_report(census, t; warn = true) -> String

The census line for the run's log (`""` when no limit was passed) and, when `warn`, one
`@warn` per limit the FIRST time it is passed in the run (`maxlog = 1` per limit), naming the
limit, the Fortran line that applied it, what the port does instead, the count and the worst
value with its location. Later outputs report through the census line only. Returns the line.
"""
function fortran_cap_report(census, t; warn::Bool = true)
    hits = filter(c -> c.count > 0, census)
    isempty(hits) && return ""
    line = "Scythe: Fortran-cap census t=$(t) s (state past a limit the port does not apply; " *
           "nothing is limited): " *
           join(["$(c.name) n=$(c.count) worst=$(round(c.worst; sigdigits = 3)) at " *
                 "x=$(round(c.x; digits = 1)) z=$(round(c.z; digits = 1))" for c in hits], "; ")
    if warn
        for c in hits
            row = FORTRAN_CAPS[findfirst(r -> r.name === c.name, FORTRAN_CAPS)]
            @warn "Fortran-era limit passed: $(c.name) at $(c.count) output points (t = $(t) s); " *
                  "worst $(round(c.worst; sigdigits = 3)) $(row.units) at x = $(round(c.x; digits = 1)) m, " *
                  "z = $(round(c.z; digits = 1)) m. The Fortran applies $(row.fortran); the port: $(row.port). " *
                  "Diagnostic only: nothing is capped. Later outputs report in the census line; " *
                  "options[:fortran_cap_warnings] = false silences both." _id = c.name maxlog = 1
        end
    end
    return line
end
