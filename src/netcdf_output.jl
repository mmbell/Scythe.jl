# ── Comprehensive NetCDF analysis output (Stage N1) ────────────────────────────
#
# One file per output time per patch directory, `<tag>.nc`, written DIRECTLY by the model
# at `output_interval` and holding everything a reader of a moist-compressible run wants:
# the prognostic primes, the totals with the reference added back, the recovered
# hydrometeor densities, the retrieved thermodynamics, the radar/precipitation products,
# the column integrals, and the 1-D reference profiles the totals were built from.
#
# This SUBSUMES `tc/tc_postprocess.jl`. That script existed only because the raw
# Springsteel writer emits the PROGNOSTIC control variables and nothing else, so every
# consumer had to rebuild the reference state from the run's `.ref` file, guess the
# control-variable transforms out of `scythe_out.log`, and redo the retrieval. All of that
# is known exactly HERE, inside the model, at zero reconstruction risk: the reference is
# the object `createModelTile` built, the transforms are `model.options`, and the temperature
# is the one the column driver reads (`options[:temperature]`: `eos_temperature` or
# `retrieve_temperature`), written beside the other one and their split.
#
# THREE LAYERS, deliberately separated:
#
#   1. A PURE ARRAY layer (`mc_derived_fields`, `regular_reference_profiles`, the regrid
#      helpers, `reflectivity_dBZ`) that knows nothing about `ModelTile`, workers or
#      NCDatasets. Everything physical is testable here on hand-built matrices.
#   2. A MASTER-SIDE context + writer (`netcdf_output_context`,
#      `write_netcdf_comprehensive`) that runs on the patch the master already holds.
#      `patch.physical`/`patch.spectral` and `model` are all it reads -- no `mtile`, which
#      lives only on the workers.
#   3. `write_output` (src/io.jl) dispatching on `options[:output_formats]`.
#
# PHYSICS GROUPS (BL / radiation / surface) are LAYER 2b, added in stage N2: the master
# gathers each worker's held MYNN / radiation / surface diagnostics at output steps only
# (`physics_snapshot` -> `gather_physics` -> `assemble_physics`) and the writer resamples
# them from their own mishes onto this file's regular grid. The global attribute
# `physics_groups` names the groups a file actually carries. Nothing is added to the
# per-step path; the only per-step cost anywhere is the gated store `surface_record!`
# (src/mc_surface_layer.jl) at the two boundary-layer call sites.
#
# `import`, not `using`, for NCDatasets -- the same narrower-blast-radius choice
# radiation_io.jl and mynn_io.jl make. Included in src/Scythe.jl right after mynn_io.jl.
import NCDatasets

# ══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — pure arrays
# ══════════════════════════════════════════════════════════════════════════════

# ── Separable linear regridding (mish → regular) ──────────────────────────────
# Moved VERBATIM from tc/tc_postprocess.jl, which now calls these instead of carrying its
# own copies. Stage N2 needs them to fold the physics sidecars (radiation, MYNN), whose
# fields live on their own mishes, into this file; they are here in N1 so there is exactly
# ONE implementation from the start and the postprocessor and the model can never drift.

"""
    interp_weights(xs, xt) -> (i0, i1, w0)

Linear-interpolation weights from ascending source nodes `xs` onto targets `xt`: the
bracketing indices and the weight on the left one. Targets outside `xs` clamp to the edge.
"""
function interp_weights(xs::AbstractVector{<:Real}, xt::AbstractVector{<:Real})
    n = length(xs)
    i0 = Vector{Int}(undef, length(xt)); i1 = similar(i0)
    w0 = Vector{Float64}(undef, length(xt))
    for (j, x) in enumerate(xt)
        if n == 1 || x <= xs[1]
            i0[j] = 1; i1[j] = 1; w0[j] = 1.0
        elseif x >= xs[n]
            i0[j] = n; i1[j] = n; w0[j] = 1.0
        else
            k = clamp(searchsortedlast(xs, x), 1, n - 1)
            i0[j] = k; i1[j] = k + 1
            w0[j] = (xs[k + 1] - x) / (xs[k + 1] - xs[k])
        end
    end
    return (i0, i1, w0)
end

"""
    regrid2d(A, wx, wz) -> Matrix{Float64}

Separable linear resample of the (x, z) matrix `A` using [`interp_weights`](@ref) in each
axis.
"""
function regrid2d(A::AbstractMatrix, wx, wz)
    (ix0, ix1, wx0) = wx; (iz0, iz1, wz0) = wz
    B = Matrix{Float64}(undef, length(ix0), length(iz0))
    @inbounds for j in eachindex(iz0), i in eachindex(ix0)
        a = wx0[i] * A[ix0[i], iz0[j]] + (1 - wx0[i]) * A[ix1[i], iz0[j]]
        b = wx0[i] * A[ix0[i], iz1[j]] + (1 - wx0[i]) * A[ix1[i], iz1[j]]
        B[i, j] = wz0[j] * a + (1 - wz0[j]) * b
    end
    return B
end

"""
    regrid1d(v, wx) -> Vector{Float64}

Linear resample of a per-column (x-only) vector.
"""
function regrid1d(v::AbstractVector, wx)
    (ix0, ix1, wx0) = wx
    return [wx0[i] * v[ix0[i]] + (1 - wx0[i]) * v[ix1[i]] for i in eachindex(ix0)]
end

# ── S-band Rayleigh reflectivity ──────────────────────────────────────────────
# Moved VERBATIM from tc/tc_postprocess.jl (which now calls this one).
#
# Equivalent reflectivity factor Z = ∫ N(D) D^6 dD, converted to mm^6/m^3, then
# dBZ = 10 log10(Z). Rain: exponential DSD n(D)=N0 exp(-λD) with the model's slope
# λ = (π ρ_l N0 / ρ_r)^(1/4) (`mp_slope`), giving Z_r = 720 N0 / λ^7. Cloud: N_c identical
# droplets of diameter D_c set by the mass, Z_c = N_c D_c^6. Cloud is negligible in dBZ but
# included for completeness. Below the floor → NaN (no echo), so a plot shows blank sky
# rather than a -200 dBZ background. With two-moment rain the file also carries
# `reflectivity_2m` (`reflectivity_dBZ_2m`): the same Z_r = 720 n0rr/λ^7 at the (λ, n0rr) of
# the run's own (ρ_r, n_r) DSD instead of a fixed N0, the cloud term shared. With ice on,
# `reflectivity_2m` is the model's TOTAL reflectivity: that rain and cloud plus the Rayleigh
# (mass-squared) ice term of the three ISHMAEL species (`ice_reflectivity_Z`), summed in
# linear Z, and the ice term alone is written as `reflectivity_ice`. The fixed-N0
# `reflectivity` stays rain + cloud only.

"Reflectivity floor [dBZ]; below it `reflectivity_dBZ` returns `NaN` (no echo)."
const REFL_FLOOR_DBZ = -30.0

"""
    reflectivity_dBZ(rho_c, rho_r, N0, Nc_m3) -> Float64

S-band (Rayleigh) equivalent radar reflectivity [dBZ] from the cloud and rain densities
[kg/m³], the rain-DSD intercept `N0` [m⁻⁴] and the cloud droplet number `Nc_m3` [m⁻³].
`NaN` below [`REFL_FLOOR_DBZ`](@ref).
"""
function reflectivity_dBZ(rho_c, rho_r, N0, Nc_m3)
    Z = 0.0                                                   # [m^6/m^3]
    if rho_r > 1.0e-8
        λ = (π * rho_l * N0 / rho_r)^0.25                     # [1/m]
        Z += 720.0 * N0 / λ^7
    end
    Z += _cloud_reflectivity_Z(rho_c, Nc_m3)
    return _dBZ_floored(Z)
end

"The cloud's Rayleigh `Z_c = N_c D_c^6` [m^6/m^3] (monodisperse, `D_c` from the mass); `0.0` at or below 1e-8 kg/m³."
@inline function _cloud_reflectivity_Z(rho_c, Nc_m3)
    rho_c > 1.0e-8 || return 0.0
    Dc = (6.0 * rho_c / (π * rho_l * Nc_m3))^(1.0 / 3.0)      # [m]
    return Nc_m3 * Dc^6
end

"`Z` [m^6/m^3] → dBZ, `NaN` below [`REFL_FLOOR_DBZ`](@ref)."
@inline function _dBZ_floored(Z)
    Z *= 1.0e18                                               # m^6/m^3 → mm^6/m^3
    dBZ = 10.0 * log10(Z)
    return dBZ < REFL_FLOOR_DBZ ? NaN : dBZ
end

"""
    reflectivity_dBZ_2m(rho_c, rho_r, n_r, rho_d, Nc_m3) -> Float64

S-band (Rayleigh) equivalent reflectivity [dBZ] of TWO-MOMENT rain: the sixth moment of the
model's own exponential rain DSD, `Z_r = Γ(7) n0rr / λ^7 = 720 n0rr / λ^7`, with `(λ, n0rr)`
from [`rain_dsd_2m`](@ref)`(rho_r, n_r, rho_d)` — the closure (and its `LAMMINR`/`LAMMAXR`
clamp) every two-moment process rate reads — wherever [`rain_population_present`](@ref)
holds (the rates' own `q_r ≥ RAIN_2M_Q_MIN` gate; no rain term elsewhere). It is the
ISHMAEL Fortran's own rain reflectivity, `dbzr = ρ_air n_r 720/λ⁶` (cm1r21.1
module_mp_jensen_ishmael.F line 2220; `n0rr = n_r λ`). `n_r` [m⁻³] is the number those rates
read: the carried number, or under `options[:rain_population_source]` (default on with
two-moment rain) the diagnosed
population at the n0 points ([`_rain_population_diag!`](@ref)). At a number-less point with
the device off it is therefore the 2800 μm clamp's DSD — what a two-moment radar simulator
sees of the run.

The cloud enters exactly as in [`reflectivity_dBZ`](@ref) (same droplet number, same gate);
`NaN` below [`REFL_FLOOR_DBZ`](@ref).
"""
function reflectivity_dBZ_2m(rho_c, rho_r, n_r, rho_d, Nc_m3)
    Z = 0.0                                                   # [m^6/m^3]
    if rain_population_present(rho_r, rho_d)
        dsd = rain_dsd_2m(rho_r, n_r, rho_d)
        Z += 720.0 * dsd.n0rr / dsd.lamr^7
    end
    Z += _cloud_reflectivity_Z(rho_c, Nc_m3)
    return _dBZ_floored(Z)
end

"""
    reflectivity_dBZ_2m(rho_c, rho_r, n_r, rho_d, Nc_m3, Z_ice) -> Float64

The model's TOTAL reflectivity [dBZ] with ice on: the two-moment rain and cloud terms of the
five-argument form plus the ice term `Z_ice` [m⁶ m⁻³] ([`ice_reflectivity_Z`](@ref)), summed
in LINEAR Z before the conversion to dBZ (`NaN` below [`REFL_FLOOR_DBZ`](@ref)). At
`Z_ice = 0.0` it is the five-argument form bitwise.
"""
function reflectivity_dBZ_2m(rho_c, rho_r, n_r, rho_d, Nc_m3, Z_ice)
    Z = 0.0                                                   # [m^6/m^3]
    if rain_population_present(rho_r, rho_d)
        dsd = rain_dsd_2m(rho_r, n_r, rho_d)
        Z += 720.0 * dsd.n0rr / dsd.lamr^7
    end
    Z += _cloud_reflectivity_Z(rho_c, Nc_m3)
    Z += Z_ice
    return _dBZ_floored(Z)
end

# ── Ice: Rayleigh equivalent reflectivity of the ISHMAEL species ─────────────────

"Dielectric factor `|K_i|²` of solid ice (Smith 1984, at `ρ_i` = [`REFL_RHO_ICE`](@ref)); the ISHMAEL Fortran's `0.176`."
const REFL_K2_ICE = 0.176
"Dielectric factor `|K_w|²` of liquid water that defines the EQUIVALENT reflectivity; the ISHMAEL Fortran's `0.93`."
const REFL_K2_WATER = 0.93
"""
Solid-ice density [kg m⁻³] at which [`REFL_K2_ICE`](@ref) is defined, the `ρ_i` of the
mass-squared form (Smith 1984; Harpoon's `RHO_ICE`). Not the scheme's density ceiling
`ISHMAEL_RHOI = 920` (a 0.03 dB difference) nor the Fortran's `900` in the same place
(0.16 dB).
"""
const REFL_RHO_ICE = 917.0

"""
    ice_species_reflectivity_Z(rho_ik, n_ik, a_ik, c_ik, rho_d, k; mass_axes = true) -> Float64

S-band Rayleigh EQUIVALENT reflectivity factor `Z_e` [m⁶ m⁻³] of one ISHMAEL ice species
from its carried densities — mass `ρ_{i,k}` [kg m⁻³], number `n_{i,k}` [m⁻³] and the two
axis-volume moments `a_{i,k}`, `c_{i,k}` [m³ m⁻³] — at dry-air density `rho_d` [kg m⁻³];
`k` is the species index (1 planar, 2 columnar, 3 aggregates).

# The population

The one the microphysics reads, gate and all ([`mc_ice_sources!`](@ref)): the densities
are floored at zero and divided by `ρ_d` into the mixing ratios the scheme takes, the
species has a POPULATION only where `q > ISHMAEL_QSMALL` and the carried number is
positive (the population gate: mass with no number is not a population, and no echo is
invented for it — `0.0` exactly), and the population is [`_ice_effective`](@ref)'s tuple
(`var_check` and the host loop's floors, the 2 μm axis floor band of
[`ishmael_above_axis_floor`](@ref), the small-ice and 1 mm limits that re-derive the number,
and under `mass_axes` — `options[:ice_axis_mass_consistent]`, default true — the
mass-holding spheres at the floor). Its number `n` (re-derived where a limit fired), scale
`a_n`, habit `δ*` and bulk density `ρ̄` define the distribution of spheroids with semi-axes
`a` and `c = α^* a^{δ*}`, `α^* = a_o^{1−δ*}` (TeX Eq. ice_moments),

    N(a) = n a^{ν−1} e^{−a/a_n} / (Γ(ν) a_n^ν),   ν = 4,
    m(a) = ρ̄ (4/3)π a² c = ρ̄ α_v a^{β},   α_v = (4/3)π α^*,   β = 2 + δ*.

# The closed form

The mass-squared Rayleigh form for ice (Smith 1984): each particle reflects as the
solid-ice sphere of its mass, `D_s = (6m/(π ρ_i))^{1/3}`, at the solid-ice dielectric factor,

    Z_e = (|K_i|²/|K_w|²) (6/(π ρ_i))² ∫ m(a)² N(a) da
        = (|K_i|²/|K_w|²) (6/(π ρ_i))² n (ρ̄ α_v)² a_n^{2β} Γ(ν + 2β)/Γ(ν),

the second line from `∫ a^{2β+ν−1} e^{−a/a_n} da = a_n^{2β+ν} Γ(ν+2β)`. With the species
mass `ρ_{i,k} = n ρ̄ α_v a_n^β Γ(ν+β)/Γ(ν)` it is equivalently
`(|K_i|²/|K_w|²)(6/(πρ_i))² (ρ_{i,k}²/n) Γ(ν)Γ(ν+2β)/Γ(ν+β)²`. For solid spheres
(`δ* = 1`, `ρ̄ = ρ_i`) it reduces to `(|K_i|²/|K_w|²) ∫ N D⁶ dD`, `D = 2a`. It is the
ISHMAEL Fortran's own `vtrzi1` (module_mp_jensen_ishmael.F line 2796) with `ρ_i = 917` in
place of its 900. `|K_i|² = 0.176` ([`REFL_K2_ICE`](@ref)), `|K_w|² = 0.93`
([`REFL_K2_WATER`](@ref)), `ρ_i = 917 kg m⁻³` ([`REFL_RHO_ICE`](@ref)). `α_v` is the
scheme's own (its single-precision `PI`), so `m(a)` is the mass relation the rates hold.

# What it is not

Rayleigh only: no Mie/T-matrix or aggregate (SSRGA) scattering, no habit or orientation
dependence beyond the mass, and no melting-layer (bright-band) enhancement — ice above
`T_0` is read as dry ice. `|K_i|²` is held at 0.176; its temperature dependence (about
±0.1 dB over the troposphere) is not modeled. A forward operator (Harpoon) handles the
scattering; this is its long-wavelength limit.
"""
@inline function ice_species_reflectivity_Z(rho_ik::Float64, n_ik::Float64, a_ik::Float64,
                                            c_ik::Float64, rho_d::Float64, k::Int;
                                            mass_axes::Bool = true)
    rho_d > 0.0 || return 0.0
    q = max(rho_ik, 0.0) / rho_d
    n = max(n_ik, 0.0) / rho_d
    # THE POPULATION GATE of mc_ice_sources! (`live_k`): exactly the rates' test.
    (q > ISHMAEL_QSMALL && n > 0.0) || return 0.0
    eff = _ice_effective(q, n, max(a_ik, 0.0) / rho_d, max(c_ik, 0.0) / rho_d, k;
                         mass_axes)
    b = eff.betam
    mn = eff.rhobar * eff.alphv * eff.ani^b                   # m(a_n) [kg]
    return (REFL_K2_ICE / REFL_K2_WATER) * (6.0 / (π * REFL_RHO_ICE))^2 *
           (eff.ni * rho_d) * mn^2 * (gamma(ISHMAEL_NU + 2.0 * b) / ISHMAEL_GAMMNU)
end

"""
    ice_reflectivity_Z(rho_i1, n_i1, a_i1, c_i1, rho_i2, …, c_i3, rho_d; mass_axes = true) -> Float64

The ice term of the model's reflectivity [m⁶ m⁻³]: the sum, in linear `Z`, of the three
species' [`ice_species_reflectivity_Z`](@ref), the twelve densities in
[`MC_ICE_VARS`](@ref) order.
"""
@inline function ice_reflectivity_Z(q1, n1, a1, c1, q2, n2, a2, c2, q3, n3, a3, c3, rho_d;
                                    mass_axes::Bool = true)
    return (ice_species_reflectivity_Z(q1, n1, a1, c1, rho_d, 1; mass_axes) +
            ice_species_reflectivity_Z(q2, n2, a2, c2, rho_d, 2; mass_axes)) +
           ice_species_reflectivity_Z(q3, n3, a3, c3, rho_d, 3; mass_axes)
end

"""
    rain_population_regular(rho_r, n_r, rho_d, seed, N0) -> Matrix{Float64}

The DIAGNOSED rain number of `options[:rain_population_source]` on the regular output grid:
the driver's own [`_rain_population_diag!`](@ref) applied to each `(n_i, n_k)` row — one
output column, the vertical index running along it, as the `:local` seed's neighbour walk
needs — of the recovered total rain mass `rho_r`, carried number `n_r` and dry density
`rho_d` [per m³]. The carried number bit for bit off the n0 points; at an n0 point the
population `seed` diagnoses with intercept `N0` ([`rain_population_number`](@ref)). Read by
the derived rain rate and `reflectivity_2m` so the file's rain diagnostics see the
population the run's fall speed reads (on the regular grid's resampled state, not the mish).
"""
function rain_population_regular(rho_r::AbstractMatrix, n_r::AbstractMatrix,
                                 rho_d::AbstractMatrix, seed::Symbol, N0::Float64)
    n_dsd = similar(n_r, Float64)
    for i in axes(n_r, 1)
        @views _rain_population_diag!(n_dsd[i, :], rho_r[i, :], n_r[i, :], rho_d[i, :],
                                      seed, N0)
    end
    return n_dsd
end

# ── Derived-field configuration ───────────────────────────────────────────────

"""
    DerivedConfig

Everything [`mc_derived_fields`](@ref) needs to know about a run that a slot MATRIX cannot
carry: which control variable each water slot holds and with what width, how many rain
moments, whether ice is on, whether the geometry carries `v`, the reflectivity DSD
parameters, and whether the thermodynamic interface reads a floored condensate.

Resolved ONCE per run by [`derived_config`](@ref) (a `ModelParameters` read, so it must not
appear per output time, let alone per gridpoint) and carried in the
[`NetCDFOutputContext`](@ref).

The transform modes come from the same accessors the equation set uses
(`condensate_transform_mode`, `rain_transform_mode`, `rain_number_transform_mode`,
`ice_transform_mode`), so the file can never disagree with the run about what its slots
hold -- the disagreement `tc/tc_postprocess.jl` had to guess its way out of by parsing
`scythe_out.log`.
"""
struct DerivedConfig
    ctrans::Symbol            # condensate (slot 9) control variable
    cmu::Float64
    rtrans::Symbol            # rain density (slot 8) control variable
    rmu::Float64
    nrtrans::Symbol           # rain number (n_r) control variable
    nrmu::Float64
    itrans::Symbol            # the twelve ice moments (one family key)
    imu::NTuple{4,Float64}    # ice widths by moment kind: mass, number, a, c
    rain_moments::Int
    ice::Bool
    has_v::Bool
    N0::Float64               # rain DSD intercept used for reflectivity [m^-4]
    Nc_cm3::Float64           # cloud droplet number for reflectivity [cm^-3]
    N0_source::String         # provenance of N0, written as a global attribute
    cond_floor::Bool          # options[:condensate_floor] === :diagnostic
    temperature::Symbol       # options[:temperature]: which temperature `T` is (`temperature_mode`)
    vtrans::Symbol            # options[:vapor_transform]: the vapor slot's control variable
    vmu::Float64              # physical_params[:vapor_mu]
    etrans::Symbol            # options[:tke_transform]: the MYNN TKE slot's control variable
    emu::Float64              # physical_params[:tke_mu]
    rpop::Bool                # options[:rain_population_source] (two-moment rain only)
    rpop_seed::Symbol         # options[:rain_population_seed]
    ice_axis_mc::Bool         # options[:ice_axis_mass_consistent]: the ice population the rates read
end
# (The total density is the derived ρ_d + Σ_k α_k ν_k; Stage 3's `water_anchor` field went with
# the `:slot` anchor at Stage 4.)

# The pre-vapor-transform 16-field form (the vapor slot is the density perturbation).
DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice, has_v,
              N0, Nc_cm3, N0_source, cond_floor, temperature) =
    DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice,
                  has_v, N0, Nc_cm3, N0_source, cond_floor, temperature, :none,
                  VAPOR_MU_DEFAULT)
# The pre-TKE-transform 18-field form (the TKE slot is the density).
DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice, has_v,
              N0, Nc_cm3, N0_source, cond_floor, temperature, vtrans, vmu) =
    DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice,
                  has_v, N0, Nc_cm3, N0_source, cond_floor, temperature, vtrans, vmu, :none,
                  TKE_MU_DEFAULT)
# The pre-rain-population 20-field form (the diagnostics read the carried rain number).
DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice, has_v,
              N0, Nc_cm3, N0_source, cond_floor, temperature, vtrans, vmu, etrans, emu) =
    DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice,
                  has_v, N0, Nc_cm3, N0_source, cond_floor, temperature, vtrans, vmu, etrans,
                  emu, false, :mp)
# The pre-ice-reflectivity 22-field form: the ice population at the model's default,
# `options[:ice_axis_mass_consistent] = true`.
DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice, has_v,
              N0, Nc_cm3, N0_source, cond_floor, temperature, vtrans, vmu, etrans, emu, rpop,
              rpop_seed) =
    DerivedConfig(ctrans, cmu, rtrans, rmu, nrtrans, nrmu, itrans, imu, rain_moments, ice,
                  has_v, N0, Nc_cm3, N0_source, cond_floor, temperature, vtrans, vmu, etrans,
                  emu, rpop, rpop_seed, true)

"Default Marshall-Palmer rain intercept [m^-4] when the run declares none."
const REFL_N0_DEFAULT = 8.0e6

"""
    rain_mp_intercept(physical_params) -> N0 [m^-4]

The Marshall-Palmer intercept of the run's single-moment rain and of its reflectivity output:
`physical_params[:N_0]` when positive, else [`REFL_N0_DEFAULT`](@ref). One rule, read by
[`derived_config`](@ref) (the saved `reflectivity`) and by the `:mp` seed of the rain
population reconciliation ([`rain_population_number`](@ref)), so an n0 rain point diagnosed
with `:mp` is the rain the reflectivity output already assumes.
"""
function rain_mp_intercept(pp)
    n0 = get(pp, :N_0, 0.0)
    return n0 > 0.0 ? n0 : REFL_N0_DEFAULT
end

"""
    derived_config(model::ModelParameters) -> DerivedConfig

Resolve the run's water representation, ice configuration and reflectivity DSD parameters
into the [`DerivedConfig`](@ref) the derived-field layer consumes.

`options[:rain_population_source]` (two-moment rain only; resolved by
[`rain_population_source`](@ref), default on with two-moment rain) and `options[:rain_population_seed]`
are carried so the rain diagnostics read the population the run's fall speed reads
([`rain_population_regular`](@ref)), and `options[:ice_axis_mass_consistent]` so the ice
reflectivity reads the ice population the rates read ([`ice_species_reflectivity_Z`](@ref)).

`physical_params[:N_0]` is the run's OWN Marshall-Palmer intercept; `0.0` (the default)
means the single-moment closure used the monodisperse `:N_r` path instead and there is no
run-declared exponential intercept, in which case the reflectivity falls back to
[`REFL_N0_DEFAULT`](@ref) -- the value `tc/tc_postprocess.jl` used for every TC run to date,
so the products are continuous across this change. Which of the two was used is recorded in
the file (`reflectivity_source`), because a reflectivity is only as meaningful as its
assumed DSD.
"""
function derived_config(model::ModelParameters)
    opts = model.options
    pp = model.physical_params
    n0 = get(pp, :N_0, 0.0)
    n0_on = n0 > 0.0
    ice = ice_microphysics(opts) === :ishmael
    nmom = rain_moments(opts)
    return DerivedConfig(
        condensate_transform_mode(opts), get(pp, :condensate_mu, 1.0e-7),
        rain_transform_mode(opts), get(pp, :rain_mu, 1.0e-7),
        nmom == 2 ? rain_number_transform_mode(opts) : :none, get(pp, :mu_rain_n, 1.0),
        ice ? ice_transform_mode(opts) : :none, ntuple(j -> ice_mu(pp, j), 4),
        nmom, ice,
        haskey(model.grid_params.vars, "v"),
        rain_mp_intercept(pp),
        get(pp, :max_N_c, 100.0),
        n0_on ? "physical_params[:N_0]" : "default $(REFL_N0_DEFAULT)",
        condensate_floor_mode(opts),
        temperature_mode(opts),
        vapor_transform_mode(opts), vapor_mu(pp),
        get(opts, :mynn, false) === true ? tke_transform_mode(opts) : :none, tke_mu(pp),
        rain_population_source(opts),
        get(opts, :rain_population_seed, :mp)::Symbol,
        get(opts, :ice_axis_mass_consistent, true)::Bool)
end

# ── Reference profiles on the regular output grid ─────────────────────────────

"""
    RegularReferenceProfiles

The run's OWN hydrostatic reference profiles, evaluated on the regular output `z`. Each
field is the model's reference spline for that quantity -- the natural-column B-spline fit
of the mish values that `createModelTile` built and every column of the run integrates
against -- sampled at the output levels. NOT an ad-hoc interpolation of the stored profile,
and NOT re-derived from a sounding: the same spline, evaluated somewhere else.

All eight are STORED profiles of `Springsteel.PressureReferenceState`
(`pbar, rho_dbar, rho_vbar, rho_cbar, rho_tbar, Tbar, E_tbar, Q_ssbar`), so none of them is
reconstructed here and `consistent_qss_reference`'s rebuilt `Q̄_ss`/`ρ̄_c`/`ρ̄_v` come
through as the run actually carries them. That was the single largest correctness trap in
`tc/tc_postprocess.jl`, which had to re-derive `Q̄_ss` from a sounding and gate it on a
`--legacy-qss` flag the user had to remember.
"""
struct RegularReferenceProfiles
    z::Vector{Float64}
    pbar::Vector{Float64}
    rho_dbar::Vector{Float64}
    rho_vbar::Vector{Float64}
    rho_cbar::Vector{Float64}
    rho_tbar::Vector{Float64}
    E_tbar::Vector{Float64}
    Q_ssbar::Vector{Float64}
    Tbar::Vector{Float64}
end

"""
    eval_reference_profile!(col, vals_mish, z_reg, buf) -> Vector{Float64}

Fit `vals_mish` (in reference-column mish order) to the vertical basis column `col` and
evaluate the resulting spline at `z_reg`, writing into `buf` and returning it.

This is `tc/tc_postprocess.jl`'s `eval_ref`, moved: `Btransform!`/`Atransform!` are the
same pair `transform_reference_state!` uses to build the reference's derivative columns, so
the curve sampled here IS the model's reference profile.

`col` is MUTATED (its `uMish`/`b`/`a` are overwritten), which is why the caller passes a
column it owns -- `netcdf_output_context` builds a fresh `reference_column`.
"""
function eval_reference_profile!(col, vals_mish::AbstractVector{Float64},
                                 z_reg::Vector{Float64}, buf::Vector{Float64})
    col.uMish .= vals_mish
    Springsteel.Btransform!(col)
    Springsteel.Atransform!(col)
    return Springsteel.SItransform(col, z_reg, buf)
end

"""
    regular_reference_profiles(ref, col, z_reg) -> RegularReferenceProfiles

Evaluate each STORED profile of the run's `PressureReferenceState` at the regular output
levels `z_reg`, through the reference column `col`.

Nothing is re-derived: `Tbar`, `E_tbar` and `Q_ssbar` are fields of the reference object
(see [`RegularReferenceProfiles`](@ref)), so a run with `:consistent_qss_reference` or
`:hydrostatic_reference` on gets exactly the profiles it integrated against.
"""
function regular_reference_profiles(ref::Springsteel.PressureReferenceState, col,
                                    z_reg::Vector{Float64})
    ev(prof) = eval_reference_profile!(col, view(prof, :, 1), z_reg,
                                       zeros(Float64, length(z_reg)))
    return RegularReferenceProfiles(
        copy(z_reg),
        ev(Springsteel.ref_pressure(ref)),
        ev(Springsteel.ref_rho_d(ref)),
        ev(Springsteel.ref_rho_v(ref)),
        ev(Springsteel.ref_rho_c(ref)),
        ev(Springsteel.ref_rho_t(ref)),
        ev(Springsteel.ref_total_energy(ref)),
        ev(Springsteel.ref_qss(ref)),
        ev(ref.Tbar))
end

# ── Derived fields ────────────────────────────────────────────────────────────

"""
    _column_integral(A, z) -> Vector{Float64}

Trapezoid integral of the (x, z) matrix `A` over `z`, one value per column. Exact for a
constant profile, which is what the column-water tests pin.
"""
function _column_integral(A::AbstractMatrix, z::AbstractVector)
    n_i, n_k = size(A)
    out = zeros(Float64, n_i)
    @inbounds for k in 1:(n_k - 1)
        dz = z[k + 1] - z[k]
        for i in 1:n_i
            out[i] += 0.5 * (A[i, k] + A[i, k + 1]) * dz
        end
    end
    return out
end

"""
    mc_derived_fields(z, slots, ref, cfg) -> NamedTuple

The whole derived-product set of a moist-compressible snapshot, from the RAW slot matrices
on the regular grid.

`z` is the regular output level vector; `slots` is a `NamedTuple` of `(n_i, n_k)` matrices
keyed by ROLE, not by slot name -- `p, rho_d, E_t, Q_ss, u, w, rain, cloud, rho_v`
are required (the reference-relative ones hold PRIMES, `u`/`w`/`rain`/`cloud` hold whatever
control variable the run declares), and `v`, `n_r`, `ice` (an `NTuple{12,Matrix}` in
[`MC_ICE_VARS`](@ref) order) and `rho_e` are supplied when the configuration has them.

The order is the model's own:

 1. **recover** the transformed species -- `rho_r` and the rain number are TOTALS
    ([`recover_total`](@ref)), the cloud is a PERTURBATION off `ρ̄_c`
    ([`recover_rho_c`](@ref)), the twelve ice moments are totals with the width of their
    moment KIND ([`ice_mu`](@ref));
 2. **add the reference back** for the four reference-relative controls, and for the vapor,
    whose reference is the DERIVED `ρ̄_t − ρ̄_d − ρ̄_c` of [`vapor_slot`](@ref) rather than
    `ref_rho_v` -- the same expression `mc_driver!` adds back; the total density is the
    DERIVED `ρ_d + ρ_w`, `ρ_w = Σ_k α_k ν_k` (the driver's `_anchor_stage!`), against the
    derived reference `ρ̄_t^w` (`rho_tbar_w`, written as `rho_tbar`);
 3. **the temperature**, BOTH ways: `T_energy` = [`retrieve_temperature`](@ref) from the
    available enthalpy `M = p + E_t − ρ_t(ke + gz)`, reading the FLOORED condensate exactly
    where `cfg.cond_floor` says the run's thermodynamics reads it
    (`options[:condensate_floor]`), and `T_eos` = [`eos_temperature`](@ref)`(p, ρ_d, ρ_v)`
    with the raw vapor. `T` is the one the run's thermodynamics reads (`cfg.temperature`,
    `options[:temperature]`), and two diagnostics measure their disagreement whatever the
    mode: `T_split = T_energy − T_eos` and `E_residual = E_t − E_implied`, the prognostic
    total energy minus the one the state implies at `T_eos` ([`implied_total_energy`](@ref):
    `(ρ_d, ρ_v, ρ_liq, ρ_ice)` as the retrieval reads them, the derived `ρ_t` in the
    mechanical term), with its column integral `column_E_residual` [J/m²] beside the
    column `E_t`, `column_E_t`;
 4. saturation, potential temperature, mixing ratios, entropy and θ_e;
 5. reflectivity (fixed-N0 Marshall-Palmer, whatever the rain closure), the rain fall
    speed of the run's OWN closure (two-moment when `rain_moments == 2`, read at the rain
    population the run's fall speed reads — the carried number, or the diagnosed population
    at the n0 points under `options[:rain_population_source]`), the sedimentation rain rate
    and its surface value, and with two-moment rain `reflectivity_2m`
    ([`reflectivity_dBZ_2m`](@ref)), the sixth moment of that same population plus cloud
    and, with ice on, plus the ice term — the model's total reflectivity — and with ice on
    `reflectivity_ice` alone ([`ice_reflectivity_Z`](@ref): Rayleigh, mass-squared, at the
    population the ice rates read);
 6. trapezoid column integrals.

Every quantity here is a DIAGNOSTIC read of the state; nothing is written back and no
tolerance or clamp is applied to the state itself. The `max(·, 0)` calls in the entropy and
θ_e arguments guard `log` of a negative mixing ratio at an under-resolved point (negative
water is a resolution diagnostic in this model, never a state to repair -- see
reference/FINDINGS_NEGATIVE_WATER_ATTRIBUTION.md); `q_v`, `q_c`, `q_r` and the densities
themselves are reported RAW so that diagnostic stays visible. `RH`/`RH_ice` read
`max(ρ_v, 0)` — the floor radiation applies at its own interface — and the negativity they no
longer show is carried by two fields of its own: `rho_w_deficit = min(ρ_w, 0)` and
`condensate_lobe`, the transformed condensate slots' clipped negative lobe under
[`ahyp_signed`](@ref).
"""
function mc_derived_fields(z::AbstractVector{Float64}, slots::NamedTuple,
                           ref::RegularReferenceProfiles, cfg::DerivedConfig)

    n_i, n_k = size(slots.p)
    length(z) == n_k || error("mc_derived_fields: z has $(length(z)) levels but the slot " *
                              "matrices have $n_k")
    length(ref.pbar) == n_k || error("mc_derived_fields: the reference profiles have " *
                                     "$(length(ref.pbar)) levels but the slot matrices " *
                                     "have $n_k")
    col(a) = reshape(a, 1, n_k)          # a z-profile broadcast across x

    # ── (1) Species recovery ────────────────────────────────────────────────
    rho_r = recover_rho_r.(slots.rain, cfg.rtrans, cfg.rmu)
    rho_c = recover_rho_c.(slots.cloud, col(ref.rho_cbar), cfg.ctrans, cfg.cmu)
    n_r = haskey(slots, :n_r) ? recover_n_r.(slots.n_r, cfg.nrtrans, cfg.nrmu) : nothing
    # The twelve ice moments, each with the width of its moment KIND (mass, number, a, c
    # cycle with period 4 through MC_ICE_VARS -- see MC_ICE_MU_KEYS).
    ice = if cfg.ice && haskey(slots, :ice)
        ntuple(j -> recover_total.(slots.ice[j], cfg.itrans, cfg.imu[((j - 1) % 4) + 1]), 12)
    else
        nothing
    end

    # ── (2) Totals ──────────────────────────────────────────────────────────
    p     = slots.p     .+ col(ref.pbar)
    rho_d = slots.rho_d .+ col(ref.rho_dbar)
    E_t   = slots.E_t   .+ col(ref.E_tbar)
    Q_ss  = slots.Q_ss  .+ col(ref.Q_ssbar)
    # The vapor slot is the control variable `ν_v'` under the vapor transform: the reader sees
    # the recovered `ahyp(ν_v' + bhyp(ρ̄_v)) ≥ 0` (`recover_rho_v`), as the driver does.
    rho_vbar_d = ref.rho_tbar .- ref.rho_dbar .- ref.rho_cbar
    rho_v = cfg.vtrans === :none ? slots.rho_v .+ col(rho_vbar_d) :
            recover_rho_v.(slots.rho_v, col(bhyp.(rho_vbar_d, cfg.vmu)), cfg.vtrans, cfg.vmu)
    # THE DERIVED WATER ANCHOR: the total density the run reads is `ρ_d + ρ_w`,
    # `ρ_w = Σ_k α_k ν_k` over the water-mass slots (the driver's `_anchor_stage!`, member
    # order vapor, cloud, rain, ice masses), against the derived reference `ρ̄_t^w`.
    av = cfg.vtrans === :none ? 1.0 : 2.0
    ac = cfg.ctrans === :none ? 1.0 : 2.0
    ar = cfg.rtrans === :none ? 1.0 : 2.0
    ai = cfg.itrans === :none ? 1.0 : 2.0
    nvb = cfg.vtrans === :none ? rho_vbar_d : bhyp.(rho_vbar_d, cfg.vmu)
    ncb = cfg.ctrans === :none ? ref.rho_cbar : bhyp.(ref.rho_cbar, cfg.cmu)
    rho_tbar_w = ref.rho_dbar .+ ((av .* nvb) .+ (ac .* ncb))
    rho_w = (av .* (slots.rho_v .+ col(nvb))) .+ (ac .* (slots.cloud .+ col(ncb)))
    rho_w = rho_w .+ (ar .* slots.rain)
    if cfg.ice && haskey(slots, :ice)
        rho_w = ((rho_w .+ (ai .* slots.ice[1])) .+ (ai .* slots.ice[5])) .+
                (ai .* slots.ice[9])
    end
    rho_t = rho_d .+ rho_w

    # ── (3) Retrieval ───────────────────────────────────────────────────────
    u = slots.u; w = slots.w
    v = cfg.has_v && haskey(slots, :v) ? slots.v : nothing
    ke = v === nothing ? 0.5 .* (u .^ 2 .+ w .^ 2) :
                         0.5 .* (u .^ 2 .+ v .^ 2 .+ w .^ 2)
    M = p .+ E_t .- rho_t .* (ke .+ (gravity .* col(z)))
    rho_liq = rho_c .+ rho_r
    rho_liq_t = cfg.cond_floor ? max.(rho_c, 0.0) .+ max.(rho_r, 0.0) : rho_liq
    rho_ice = ice === nothing ? zeros(Float64, n_i, n_k) : (ice[1] .+ ice[5]) .+ ice[9]
    rho_ice_t = if ice === nothing
        rho_ice
    elseif cfg.cond_floor
        (max.(ice[1], 0.0) .+ max.(ice[5], 0.0)) .+ max.(ice[9], 0.0)
    else
        rho_ice
    end
    T_energy = retrieve_temperature.(M, rho_d, rho_t, rho_liq_t, rho_ice_t)
    T_eos = eos_temperature.(p, rho_d, rho_v)
    T = cfg.temperature === :eos ? T_eos : T_energy
    # The two measures of the split (see the docstring). Mode-INDEPENDENT definitions: both
    # are what they are whichever temperature the run reads, so an :energy run and an :eos
    # run can be compared on the same numbers.
    T_split = T_energy .- T_eos
    E_residual = E_t .- implied_total_energy.(T_eos, rho_d, rho_v, rho_liq_t, rho_ice_t, rho_t,
                                              ke .+ (gravity .* col(z)))

    # ── (4) Saturation and the thermodynamic diagnostics ────────────────────
    p_hPa = p ./ 100.0
    # Liquid saturation at ALL temperatures: that is what Q_ss saturates against in this
    # equation set (`rho_vs = rho_v_sat(Tk, p_hPa)` in mc_driver!), so an RH built on the
    # ice curve below freezing would not be the model's own supersaturation.
    # The humidities read max(ρ_v, 0): a floor at a DIAGNOSTIC interface, the same one the
    # radiation applies to the vapor it hands RRTMGP (radiation_state.jl). A negative vapor is
    # a resolution diagnostic and is never repaired in the state, but a negative humidity is
    # not a humidity, and every plot or profile mean built on one inherited it. The state's
    # own sign stays visible where it belongs: `rho_v`, `q_v` and `PW` are written RAW, and
    # `rho_w_deficit` / `condensate_lobe` below say where and why the water went negative.
    rho_v_pos = max.(rho_v, 0.0)
    RH = rho_v_pos ./ Springsteel.Thermodynamics.rho_v_sat.(T, p_hPa)
    RH_ice = cfg.ice ? rho_v_pos ./ Springsteel.Thermodynamics.rho_i_sat.(T, p_hPa) : nothing
    # theta from the TRUE temperature (the closed-form EOS retrieval above), not from
    # `potential_temperature(p, rho_d)`: that two-argument form sets T := p/(R_d rho_d), the
    # dry-air equation of state, which over-reads T by the factor (1 + R_v/R_d q_v) -- about
    # 3 % (~9 K) at 18 g/kg -- and was what this file carried through 2026-09-16. Found by
    # the RCE sounding round trip (benchmarks/rce_sounding.jl): a sounding written from that
    # theta rebuilt rho_d 3 % low and p 4 % off.
    theta = T .* (100.0 * Springsteel.Thermodynamics.p_0 ./ p) .^
            (Springsteel.Thermodynamics.Rd / Springsteel.Thermodynamics.Cpd)   # p in Pa
    q_v = rho_v ./ rho_d
    q_c = rho_c ./ rho_d
    q_r = rho_r ./ rho_d
    q_i = ice === nothing ? nothing : rho_ice_t ./ rho_d
    s = Springsteel.Thermodynamics.entropy.(T, rho_d, max.(q_v, 0.0))
    # theta_e from the model's OWN p and T (`reversible_theta_e_pT`), not Springsteel's
    # (s, rho_d, q_v) form, which rebuilds p as the ideal-gas pressure of the entropy state:
    # in a convective burst that was 1077 hPa against the model's 1013 hPa and theta_e read
    # 5-7 K low at RH 0.2-0.3 (2026-10-14). On the EOS the two agree to roundoff.
    theta_e = reversible_theta_e_pT.(p_hPa, T, max.(q_v, 0.0), max.(q_c, 0.0))

    # ── (5) Radar and precipitation ─────────────────────────────────────────
    reflectivity = reflectivity_dBZ.(rho_c, rho_r, cfg.N0, cfg.Nc_cm3 * 1.0e6)
    rain_2m = cfg.rain_moments == 2 && n_r !== nothing
    # The rain number the run's two-moment DSD consumers read (`n_dsd` in the driver): the
    # carried `n_r` itself, unless `options[:rain_population_source]` is on, when it is the
    # driver's own diagnosis (`_rain_population_diag!`) of each regular column — the carried
    # number except at the n0 points, where it is the diagnosed population.
    n_dsd = rain_2m && cfg.rpop ? rain_population_regular(rho_r, n_r, rho_d, cfg.rpop_seed,
                                                          cfg.N0) : n_r
    # The fall speed of the run's OWN rain closure: the two-moment (ρ_r, n_dsd) exponential
    # DSD when the run carries a rain number, Ooyama's single-moment power law otherwise.
    # Reading the wrong one is a factor-of-two error in the rain rate wherever the drop
    # size differs from the single-moment closure's implied one.
    Vt = if rain_2m
        first.(rain_fall_speeds_2m.(rho_r, n_dsd, rho_d))
    else
        rain_terminal_velocity.(rho_r, rho_d, T)
    end
    # The sedimentation flux F = max(ρ_r, 0)·V_t of the driver, as a rate: identical to it,
    # since V_t = 0 wherever ρ_r < 0 (both fall speeds vanish below the closure's mass gate).
    rain_rate = .-rho_r .* Vt .* 3600.0          # [mm/hr] (ρ_l = 1000 kg/m³)
    precip_rate = rain_rate[:, 1]                # surface value, one per column
    # The ice term: the Rayleigh (mass-squared) Z of the three ISHMAEL species at the
    # population the ice rates read (`ice_species_reflectivity_Z`), in linear Z [m^6/m^3].
    Z_ice = ice === nothing ? nothing :
        ice_reflectivity_Z.(ice..., rho_d; mass_axes = cfg.ice_axis_mc)
    reflectivity_ice = Z_ice === nothing ? nothing : _dBZ_floored.(Z_ice)
    # The model's reflectivity with two-moment rain: the sixth moment of the rain population
    # above, plus cloud, plus (with ice on) the ice term, summed in linear Z. With ice off it
    # is the five-argument form, so the field is bitwise what it was.
    reflectivity_2m = !rain_2m ? nothing :
        Z_ice === nothing ?
            reflectivity_dBZ_2m.(rho_c, rho_r, n_dsd, rho_d, cfg.Nc_cm3 * 1.0e6) :
            reflectivity_dBZ_2m.(rho_c, rho_r, n_dsd, rho_d, cfg.Nc_cm3 * 1.0e6, Z_ice)

    # ── (5b) Negative-water diagnostics ─────────────────────────────────────
    # The TOTAL-WATER deficit min(ρ_w, 0): where the water anchor itself holds less than no
    # water — the control variables' negative lobes outweigh the rest of the column's water.
    rho_w_deficit = min.(rho_w, 0.0)
    # The CLIPPED LOBE: Σ over the TRANSFORMED cloud, rain and ice-MASS slots of the slot's
    # negative part under the attribution continuation [`ahyp_signed`](@ref) — the water the
    # linear ρ_t carries as a transported condensate's negative lobe while the recovered
    # densities above read 0 there (the column the retired `options[:water_lobe_attribution]`
    # handed back to the condensate); under `:none` nothing is clipped and it is an exact
    # zero field. Number and habit moments carry no water and never enter.
    neg_part(nu, mu) = nu < 0.0 ? ahyp_signed(nu, mu) : 0.0
    condensate_lobe = zeros(Float64, n_i, n_k)
    cfg.ctrans === :none ||
        (condensate_lobe .+= neg_part.(slots.cloud .+ bhyp.(col(ref.rho_cbar), cfg.cmu),
                                       cfg.cmu))
    cfg.rtrans === :none || (condensate_lobe .+= neg_part.(slots.rain, cfg.rmu))
    if ice !== nothing && cfg.itrans !== :none
        condensate_lobe .+= (neg_part.(slots.ice[1], cfg.imu[1]) .+
                             neg_part.(slots.ice[5], cfg.imu[1])) .+
                            neg_part.(slots.ice[9], cfg.imu[1])
    end
    # The VAPOR's clipped lobe under the vapor control variable (`vapor_transform = :bhyp`):
    # the same continuation of the vapor slot where ν_v < 0 (the recovered `rho_v` reads 0
    # there). The partition gap holds it beside the condensate lobe; kept as its own field so
    # `condensate_lobe` keeps its name's meaning. An exact zero field under `:none`.
    vapor_lobe = cfg.vtrans === :none ? zeros(Float64, n_i, n_k) :
        neg_part.(slots.rho_v .+ col(bhyp.(rho_vbar_d, cfg.vmu)), cfg.vmu)
    # THE LOBE POOL Λ of the partition gap, X = ρ_w − Σ_k ρ_k = B + Λ (TeX Eq. X_gap), per point:
    # Λ = Σ_k α_k min(ν_k, 0) over the TRANSFORMED water-mass slots (α_k = 2; a density slot
    # contributes nothing), the water the transforms clip and the dynamics still carry in
    # ρ_w — the census's `MC_XGAP_POOL` before its column integral. An exact zero field
    # with no transform declared.
    lobe_pool = zeros(Float64, n_i, n_k)
    cfg.vtrans === :none || (lobe_pool .+= av .* min.(slots.rho_v .+ col(nvb), 0.0))
    cfg.ctrans === :none || (lobe_pool .+= ac .* min.(slots.cloud .+ col(ncb), 0.0))
    cfg.rtrans === :none || (lobe_pool .+= ar .* min.(slots.rain, 0.0))
    if cfg.ice && haskey(slots, :ice) && cfg.itrans !== :none
        lobe_pool .+= ai .* ((min.(slots.ice[1], 0.0) .+ min.(slots.ice[5], 0.0)) .+
                             min.(slots.ice[9], 0.0))
    end

    # ── (6) Column integrals ────────────────────────────────────────────────
    PW = _column_integral(rho_v, z)
    column_cloud_water = _column_integral(rho_c, z)
    column_rain_water = _column_integral(rho_r, z)
    column_ice_water = ice === nothing ? nothing : _column_integral(rho_ice_t, z)

    out = (; p, rho_d, rho_t, E_t, Q_ss, rho_v, rho_c, rho_r, rho_liq, rho_ice,
             u, w, ke, M, T, theta, theta_e, s, RH, q_v, q_c, q_r,
             reflectivity, Vt, rain_rate, precip_rate, rho_w_deficit, condensate_lobe,
             vapor_lobe, rho_w, lobe_pool, column_lobe_pool = _column_integral(lobe_pool, z),
             PW, column_cloud_water, column_rain_water)
    v === nothing || (out = merge(out, (; v)))
    n_r === nothing || (out = merge(out, (; n_r)))
    reflectivity_2m === nothing || (out = merge(out, (; reflectivity_2m)))
    if ice !== nothing
        out = merge(out, (; ice, q_i, RH_ice, column_ice_water, reflectivity_ice))
    end
    if haskey(slots, :rho_e)
        # The TKE density the run's readers take: the slot under `:none`, the recovered
        # `ahyp(nu_e) >= 0` under the TKE control variable (`recover_rho_e`), and
        # `rho_e_deficit`, the slot's negative lobe -- min(rho_e, 0) of the density, or the
        # odd continuation `ahyp_signed(nu_e)` of a negative control variable (the TKE the
        # transported density would have carried there; the recovered rho_e reads 0) -- the
        # TKE density's counterpart of `rho_w_deficit`.
        rho_e = cfg.etrans === :none ? slots.rho_e :
                recover_rho_e.(slots.rho_e, cfg.etrans, cfg.emu)
        rho_e_deficit = cfg.etrans === :none ? min.(slots.rho_e, 0.0) :
                        neg_part.(slots.rho_e, cfg.emu)
        out = merge(out, (; rho_e, e = rho_e ./ rho_t, rho_e_deficit))
    end
    out = merge(out, (; T_energy, T_eos, T_split, E_residual,
                        column_E_residual = _column_integral(E_residual, z),
                        column_E_t = _column_integral(E_t, z)))
    out = merge(out, (; rho_tbar_w))
    return out
end

# ══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — master-side context and writer
# ══════════════════════════════════════════════════════════════════════════════

# ── Option validation ─────────────────────────────────────────────────────────
# The `MYNN_OPTION_KEYS` pattern (src/mynn_state.jl): a closed key set, a prefix scan that
# refuses an unknown `:netcdf_*` key, and errors that spell out the fix. An output option
# is exactly the kind of thing a typo hides in -- `:netcdf_derivative` silently doing
# nothing costs a rerun, and `:output_formats => :csv` (a bare Symbol) used to iterate the
# CHARACTERS of the symbol and fail somewhere unrecognizable.

"The `:netcdf_*` option keys `write_output` understands. Anything else with that prefix is a typo."
const NETCDF_OPTION_KEYS = Set{Symbol}((:netcdf_grid, :netcdf_subcells, :netcdf_derivatives))

"The analysis formats `options[:output_formats]` may list."
const OUTPUT_FORMAT_SYMBOLS = (:csv, :netcdf, :netcdf_raw)

"""
    validate_output_options(model::ModelParameters) -> Nothing

Check `options[:output_formats]` and the `:netcdf_*` keys LOUDLY, and return nothing.

Called once from [`initialize_model`](@ref) before any worker is set up -- a run whose
output configuration is wrong must die at setup, not after the first output interval -- and
again (cheaply) at the top of [`write_output`](@ref), so an in-process or REPL call that
never touches `initialize_model` is checked too.

Errors:
- `:output_formats` that is not a `Vector{Symbol}` (a bare `Symbol`, a `Vector{String}`);
- an entry outside `(:csv, :netcdf, :netcdf_raw)`, with `:jld2` keeping its own message
  pointing at `restart_interval`;
- `options[:netcdf_grid]` other than `:regular` (`:mish` is reserved, not implemented);
- `options[:netcdf_subcells]` that is not a Bool, or `true` without an FV/DG
  `options[:water_transport]` (spline water has no sub-cells) or without `:netcdf` in the formats;
- an unrecognized `:netcdf_*` key.

`:netcdf_derivatives` applies to `:netcdf_raw` ONLY: the comprehensive file's variables are
derived quantities with no spline derivative slots at all, so a derivative knob on it would
be a promise the layout cannot keep.
"""
function validate_output_options(model::ModelParameters)
    opts = model.options

    if haskey(opts, :output_formats)
        formats = opts[:output_formats]
        isa(formats, AbstractVector) || error(
            "options[:output_formats] must be a Vector{Symbol}, got $(repr(formats)). " *
            "Write it as a LIST even for one format: [:netcdf], not :netcdf.")
        all(f -> isa(f, Symbol), formats) || error(
            "options[:output_formats] must hold Symbols, got $(repr(formats)). " *
            "Write [:csv], not [\"csv\"].")
        for fmt in formats
            fmt === :jld2 && error(
                "`:jld2` is not an analysis output format — it is the restart " *
                "format, written at model.restart_interval by write_restart. " *
                "Set restart_interval (e.g. = output_interval) instead of listing " *
                ":jld2 in options[:output_formats].")
            (fmt in OUTPUT_FORMAT_SYMBOLS) || error(
                "Unknown output format :$(fmt) in options[:output_formats]; supported: " *
                join(string.(":", OUTPUT_FORMAT_SYMBOLS), ", ") *
                " (:netcdf is the comprehensive <t>.nc, :netcdf_raw the legacy " *
                "prognostic-only <t>_raw.nc)")
        end
    end

    grid_mode = get(opts, :netcdf_grid, :regular)
    if grid_mode !== :regular
        grid_mode === :mish && error(
            "options[:netcdf_grid] = :mish is RESERVED and not implemented: the " *
            "comprehensive file is written on the regular output grid " *
            "(i_regular_out x k_regular_out). Use :regular (the default); " *
            "options[:netcdf_subcells] = true adds the transport's own sub-cells of the " *
            "FV/DG water.")
        error("options[:netcdf_grid] = $(repr(grid_mode)) is not recognized; use " *
              ":regular (the default; :mish is reserved and not implemented)")
    end

    if haskey(opts, :netcdf_subcells)
        opts[:netcdf_subcells] isa Bool || error(
            "options[:netcdf_subcells] must be a Bool, got $(repr(opts[:netcdf_subcells])).")
        if opts[:netcdf_subcells]
            water_transport_fv(opts) || error(
                "options[:netcdf_subcells] = true writes the sub-cells of the FV/DG water " *
                "transport, but options[:water_transport] is $(repr(water_transport_mode(opts))): " *
                "spline water has none. Drop the option, or carry the condensate by " *
                ":dg_condensate / :fv_condensate.")
            :netcdf in get(opts, :output_formats, [:netcdf]) || error(
                "options[:netcdf_subcells] = true adds a group to the :netcdf file, which " *
                "options[:output_formats] = $(repr(opts[:output_formats])) does not list.")
        end
    end

    haskey(opts, :netcdf_derivatives) &&
        (opts[:netcdf_derivatives] isa Bool || error(
            "options[:netcdf_derivatives] must be a Bool, got " *
            "$(repr(opts[:netcdf_derivatives])). It applies to :netcdf_raw only — the " *
            "comprehensive :netcdf file carries derived products, which have no spline " *
            "derivative slots."))

    for key in keys(opts)
        (startswith(String(key), "netcdf_") && !(key in NETCDF_OPTION_KEYS)) && error(
            "options[:$key] is not a recognized NetCDF output option. The NetCDF keys " *
            "are " * join(string.(":", sort!(collect(NETCDF_OPTION_KEYS); by = String)),
                          ", ") * " (the format list itself is :output_formats)")
    end
    return nothing
end

# ── Output context ────────────────────────────────────────────────────────────

"""
    NetCDFOutputContext

Everything the comprehensive writer needs that does not change between output times: the
regular output coordinates, the reference profiles evaluated on them, the resolved
[`DerivedConfig`](@ref), and the static global attributes.

Built ONCE per patch (`netcdf_output_context`) and threaded through `run_model` /
`model_loop` / `finalize_model` / `run_nested_patch`, because building it means
constructing the reference state — reading and fitting the run's `.ref` file — which must
not happen every output interval.

`active` is false for a run whose formats do not include `:netcdf`, and for an equation set
that is not a pressure-reference (`moist_compressible`) one: there is no reference state to
add back and no water partition to recover, so those runs get the prognostic file instead.

`physics_weights` caches the interpolation weights that map each physics group's own mish
onto this grid (`interp_weights`, above), keyed by group name. The mishes are fixed for the
life of a run, so the weights are built on the first output time that carries a group and
reused for every one after. `nothing` until then.

`water_map` is the FV/DG water's conservative map from the sub-cells to the output grid
([`FVWOutputMap`](@ref)), built at the first output (`nothing` until then, and with spline
water). `vapor_sub` is the reference vapor at the mish levels, which the map needs where the
vapor is an FV slot.
"""
mutable struct NetCDFOutputContext
    active::Bool
    x_reg::Vector{Float64}
    z_reg::Vector{Float64}
    ref::Union{Nothing,RegularReferenceProfiles}
    cfg::DerivedConfig
    static_attrs::Dict{String,Any}
    physics_weights::Any
    water_map::Union{Nothing,FVWOutputMap}
    vapor_sub::Vector{Float64}
end

"""
    comprehensive_netcdf_eligible(grid, model) -> Bool

True when [`write_netcdf_comprehensive`](@ref) can write this grid: a pressure-reference
(moist-compressible) equation set with a reference state to add back, on a 2-D k-active
grid (RiRk / RZ — the XZ slice and the axisymmetric cylinder) or on one of the two 3-D
grids the writer lays out (Stream C2/R2d): the RRR box, written on `(time, x, y, z)`, and
the RLR cylinder, on `(time, radius, azimuth, height)`.

The spherical shell (SLR) is NOT eligible and falls through to the prognostic writer.
"""
function comprehensive_netcdf_eligible(grid::AbstractGrid, model::ModelParameters)
    uses_pressure_reference(model.equation_set) || return false
    isempty(model.ref_state_file) && return false
    grid.kbasis isa Springsteel.NoBasisArray && return false
    grid.jbasis isa Springsteel.NoBasisArray && return true
    return _comprehensive_3d_names(grid) !== nothing
end

"""
    _comprehensive_3d_names(grid) -> Union{Nothing,NTuple{3,String}}

The (i, j, k) dimension names of the comprehensive file on a 3-D grid -- `("x", "y", "z")`
on the RRR box, `("radius", "azimuth", "height")` on the RLR cylinder (Springsteel's own
prognostic-file names) -- or `nothing` for a grid the 3-D layout does not cover (2-D grids,
the sphere).
"""
function _comprehensive_3d_names(grid::AbstractGrid)
    grid.jbasis isa Springsteel.NoBasisArray && return nothing
    g = grid.params.geometry
    g == "RRR" && return ("x", "y", "z")
    g == "RLR" && return ("radius", "azimuth", "height")
    return nothing
end

"The j coordinate of the 3-D comprehensive file: y [m] on RRR, azimuth [degrees] on RLR."
function _comprehensive_j_coords(grid::AbstractGrid)
    gp = grid.params
    n_j = gp.j_regular_out
    gp.geometry == "RRR" && return collect(LinRange(gp.jMin, gp.jMax, n_j))
    # the same values Springsteel's write_netcdf gives the cylinder (getRegularGridpoints
    # samples lambda = 2 pi (j - 1) / n_j)
    return [360.0 * (j - 1) / n_j for j in 1:n_j]
end

"(n_i*n_j, n_k) in Springsteel's flat regular order (x outer, j inner) -> (n_i, n_j, n_k)."
function _to_ijk(data::AbstractMatrix, n_i::Int, n_j::Int)
    n_k = size(data, 2)
    out = Array{Float64}(undef, n_i, n_j, n_k)
    @inbounds for k in 1:n_k, i in 1:n_i, j in 1:n_j
        out[i, j, k] = data[(i - 1) * n_j + j, k]
    end
    return out
end
"(n_i*n_j,) in the flat column order -> (n_i, n_j)."
function _to_ij(data::AbstractVector, n_i::Int, n_j::Int)
    out = Matrix{Float64}(undef, n_i, n_j)
    @inbounds for i in 1:n_i, j in 1:n_j
        out[i, j] = data[(i - 1) * n_j + j]
    end
    return out
end

"Cylindrical (r, z) rather than Cartesian (x, z): the coordinate long_name follows."
_mc_is_cylindrical(equation_set::AbstractString) =
    endswith(equation_set, "_axisym") || endswith(equation_set, "_RLR")

"""
    netcdf_output_context(grid, model) -> NetCDFOutputContext

Build the per-patch comprehensive-output context: the regular coordinates, the run's own
reference state evaluated on them, the resolved derived-field configuration and the static
global attributes.

The regular grid is constructed EXACTLY as Springsteel's own `write_netcdf` builds it
(`LinRange(iMin, iMax, i_regular_out)` and the matching `k`), and the values come from the
same `getRegularGridpoints`/`regularGridTransform` pair, so a variable that appears in both
the comprehensive file and the legacy `:netcdf_raw` one carries bit-identical numbers.

The reference state is built through [`build_reference_state`](@ref) — the same function
`createModelTile` calls, with the same arguments — so the profiles here are the ones the
run integrates against, including every opt-in (`:hydrostatic_reference`,
`:consistent_qss_reference`, `:exact_reference_state`).
"""
function netcdf_output_context(grid::AbstractGrid, model::ModelParameters)
    gp = grid.params
    cfg = derived_config(model)
    # A run that never asks for :netcdf must not pay for a reference-state construction
    # here -- `integrate_model` builds this context unconditionally, before it knows or
    # cares which formats the run wants.
    formats = get(model.options, :output_formats, [:netcdf])
    wants_netcdf = any(f -> f === :netcdf, formats)
    active = wants_netcdf && comprehensive_netcdf_eligible(grid, model)
    x_reg = collect(LinRange(gp.iMin, gp.iMax, gp.i_regular_out))
    z_reg = active ? collect(LinRange(gp.kMin, gp.kMax, gp.k_regular_out)) : Float64[]

    ref_profiles = nothing
    vapor_sub = Float64[]
    if active
        z_values = getGridpoints(grid)[1:gp.kDim, end]
        ref_column = reference_column(grid, gp)
        ref_state = build_reference_state(model, z_values, ref_column)
        ref_state isa Springsteel.PressureReferenceState || error(
            "netcdf_output_context: equation_set \"$(model.equation_set)\" is a " *
            "pressure-reference set but build_reference_state returned a " *
            "$(typeof(ref_state)); the comprehensive NetCDF writer needs the stored " *
            "p/rho/E_t/Q_ss profiles")
        ref_profiles = regular_reference_profiles(ref_state, ref_column, z_reg)
        vapor_sub = Springsteel.ref_rho_t(ref_state)[:, 1] .- Springsteel.ref_rho_d(ref_state)[:, 1] .-
                    Springsteel.ref_rho_c(ref_state)[:, 1]
    end

    attrs = Dict{String,Any}(
        "Conventions" => "CF-1.12",
        "title" => "Scythe.jl moist-compressible comprehensive output",
        "source" => "Scythe.jl",
        "scythe_file_kind" => "comprehensive",
        "netcdf_grid" => "regular",
        "equation_set" => model.equation_set,
        "geometry" => gp.geometry,
        "ts" => model.ts,
        "output_interval" => model.output_interval,
        "integration_time" => model.integration_time,
        "ref_state_file" => model.ref_state_file,
        "exact_reference_state" => Int(get(model.options, :exact_reference_state, false) === true),
        "consistent_qss_reference" => Int(get(model.options, :consistent_qss_reference, false) === true),
        "hydrostatic_reference" => Int(get(model.options, :hydrostatic_reference, false) === true),
        # the boundary layer's heat-flux form (`bl_heat_flux_form`), "none" without a closure
        "bl_heat_flux_form" => _rs_bl_heat_flux_form(model),
        # the E_t slot carried without the condensate energy (the file's E_t is the total)
        "condensate_energy_carry" => Int(condensate_energy_carry(model.options)),
        # the heat of the falling condensate in p and Q_ss (src/fallout_heating.jl)
        "fallout_heating" => Int(fallout_heating_on(model.options)),
        "condensate_transform" => String(cfg.ctrans),
        "condensate_mu" => cfg.cmu,
        "rain_transform" => String(cfg.rtrans),
        "rain_mu" => cfg.rmu,
        "rain_number_transform" => String(cfg.nrtrans),
        "rain_number_mu" => cfg.nrmu,
        "rain_moments" => cfg.rain_moments,
        "ice_microphysics" => cfg.ice ? "ishmael" : "none",
        "ice_transform" => String(cfg.itrans),
        "ice_mu_mass" => cfg.imu[1],
        "ice_mu_number" => cfg.imu[2],
        "ice_mu_a" => cfg.imu[3],
        "ice_mu_c" => cfg.imu[4],
        "reflectivity_N0_m4" => cfg.N0,
        "reflectivity_Nc_cm3" => cfg.Nc_cm3,
        "reflectivity_source" => cfg.N0_source,
        "rain_population_source" => Int(cfg.rpop),
        "rain_population_seed" => String(cfg.rpop_seed),
        "temperature_retrieval" => (cfg.temperature === :eos ?
            "eos: T = p / (rho_d*Rd + rho_v*Rv) with the prognostic (unfloored) vapor " *
            "(options[:temperature] = :eos); T_energy is the total-energy retrieval below. " :
            "energy (options[:temperature] = :energy): T = T_energy; T_eos = p / " *
            "(rho_d*Rd + rho_v*Rv). ") *
            "T_energy = (M + rho_liq*(L_v0 - (Cpv-Cl)T_0) + rho_ice*(L_s0 - (Cpv-Ci)T_0)) / " *
            "((rho_d*Cpd + (rho_t-rho_d)*Cpv) - rho_liq*(Cpv-Cl) - rho_ice*(Cpv-Ci)), " *
            "M = p + E_t - rho_t*(ke + g z); condensate read " *
            (cfg.cond_floor ? "FLOORED at zero per species (options[:condensate_floor] " *
                              "= :diagnostic), state left raw" :
                              "RAW (options[:condensate_floor] = :none)"),
        "temperature" => String(cfg.temperature),
        "condensate_floor" => cfg.cond_floor ? "diagnostic" : "none")
    # a nest patch's mass-constrained refit mode (`run_nested_patch` writes it into the
    # options; default off); no attribute where the options do not carry the
    # key, so a single-patch file is unchanged
    haskey(model.options, :nest_mass_refit) &&
        (attrs["nest_mass_refit"] = String(model.options[:nest_mass_refit]::Symbol))
    # the relaxed child border's weight a (options[:nest_border_relax]); no attribute at a = 0
    haskey(model.options, :nest_border_relax) &&
        (attrs["nest_border_relax"] = nest_border_relax(model.options))
    # the nest vapor constraint (options[:nest_water_refit]); no attribute when off (no key)
    haskey(model.options, :nest_water_refit) &&
        (attrs["nest_water_refit"] = String(model.options[:nest_water_refit]::Symbol))
    # the vapor slot's refit (options[:vapor_refit]); no attribute under the default (no key)
    haskey(model.options, :vapor_refit) &&
        (attrs["vapor_refit"] = String(vapor_refit_mode(model.options)))
    # the wind the sponge relaxes toward (options[:sponge_wind_target]); no attribute without the key
    haskey(model.options, :sponge_wind_target) &&
        (attrs["sponge_wind_target"] = String(sponge_wind_target_mode(model.options)))
    # the absorbing lateral zone (options[:lateral_zone]); no attribute without it
    let lz = lateral_zone(model.options)
        lz === nothing || (attrs["lateral_zone"] =
            "width $(lz.width) m, timescale $(lz.timescale) s, water $(lz.water)")
    end
    # the RLR ring cap (`grid.max_ring_points`, opt-in): the grid the fields were carried on;
    # no attribute without a cap, so an uncapped file is unchanged
    if ring_cap(gp) > 0
        attrs["max_ring_points"] = ring_cap(gp)
        attrs["capped_ring_layout"] = String(ring_cap_layout(gp))
    end
    # the conservative interface bookings (options[:nest_interface_bookings]); none when off
    haskey(model.options, :nest_interface_bookings) &&
        (attrs["nest_interface_bookings"] = String(model.options[:nest_interface_bookings]::Symbol))

    # how the FV/DG water is on this grid (src/water_transport_output.jl); absent with spline water
    water_transport_fv(model.options) &&
        (attrs["fv_water_on_grid"] = "cell means of the transport's sub-cells")

    return NetCDFOutputContext(active, x_reg, z_reg, ref_profiles, cfg, attrs, nothing, nothing,
                               vapor_sub)
end

# ══════════════════════════════════════════════════════════════════════════════
# LAYER 2b — physics groups (stage N2)
# ══════════════════════════════════════════════════════════════════════════════
#
# The BL (MYNN), radiation and surface diagnostics live on the WORKERS, in
# `mtile.mynn` / `mtile.radiation` / `mtile.surface`, on each tile's own mish. The
# comprehensive file is written by the MASTER, which holds the patch and no `ModelTile` at
# all. So at an output step -- and ONLY at an output step; nothing here touches the
# per-step path -- the master asks every worker for a snapshot of its held physics
# (`gather_physics`), stitches the tiles back into one patch-wide set (`assemble_physics`)
# and hands it to the writer, which regrids it onto the regular output grid with the same
# separable linear interpolation `tc/tc_postprocess.jl` used to merge the sidecars.
#
# TIMING. The held physics a worker returns at output step `t` is what that step's column
# loop last wrote, which is the same alignment the sidecars have (see `radiation_write!`'s
# docstring): the schemes hold their forcing between calls, so the snapshot tagged `t` is
# the forcing the state at `t` was advanced with.
#
# OMITTED, NEVER ZERO-FILLED. A group is `nothing` when its scheme is off OR has not run
# yet, and a `nothing` group writes no variables at all. A file with a `K_h` of all zeros
# would be indistinguishable from a run whose boundary layer genuinely did nothing; a file
# with no `K_h` cannot be misread.

"""
    surface_diagnostics(mtile::ModelTile) -> NamedTuple

The tile's held per-column surface exchange ([`SurfaceDiag`](@ref)) as plain arrays: `x`
(the tile's own horizontal mish coordinate, the radiation/MYNN convention), the ten
per-column fields of [`SURFACE_FIELDS_1D`](@ref), and `attrs`/`sum_attrs`.

The attributes record which layer produced them: `boundary_layer` (`"louis"`/`"mynn"`),
`surface_fluxes`, and the two knobs that decide the formulas
([`surface_layer_params`](@ref)) -- `sfc_z0` and `sfc_stability`. A flux is only
interpretable against the closure that made it, and this run's is not recoverable from
the numbers.
"""
function surface_diagnostics(mtile::ModelTile)
    sd = mtile.surface
    ncol = length(sd.F_sh)
    kDim = ncol > 0 ? div(size(mtile.tile.physical, 1), ncol) : 0
    x = Vector{Float64}(undef, ncol)
    @inbounds for c in 1:ncol
        x[c] = mtile.tilepoints[(c - 1) * kDim + 1, 1]
    end
    opts = mtile.model.options
    attrs = Dict{String,Any}(
        "boundary_layer" => get(opts, :mynn, false) === true ? "mynn" :
                            get(opts, :louis_bl, false) === true ? "louis" : "none",
        "surface_fluxes" => Int(get(opts, :surface_fluxes, false) === true),
        "sfc_z0" => string(get(opts, :sfc_z0, :komori)),
        "sfc_stability" => Int(get(opts, :sfc_stability, false) === true))
    return (; x, F_sh = copy(sd.F_sh), F_q = copy(sd.F_q),
              tau_u = copy(sd.tau_u), tau_v = copy(sd.tau_v),
              ust = copy(sd.ust), inv_L = copy(sd.inv_L), U10 = copy(sd.U10),
              Cd = copy(sd.Cd), Ch = copy(sd.Ch), z0m = copy(sd.z0m),
              attrs = attrs, sum_attrs = String[])
end

"""
    SURFACE_FIELDS_1D

The `(name, units, long_name)` of every per-column surface-exchange diagnostic, written
under these exact names. `ust` and `inv_L` are the SURFACE LAYER's own, straight out of
[`surface_exchange`](@ref); MYNN's copies of the same two quantities are written
alongside as `mynn_ust`/`mynn_inv_L`.
"""
const SURFACE_FIELDS_1D = (
    ("F_sh", "W m-2", "surface sensible heat flux"),
    ("F_q", "kg m-2 s-1", "surface moisture flux"),
    ("tau_u", "Pa", "surface stress, u component"),
    ("tau_v", "Pa", "surface stress, v component"),
    ("ust", "m s-1", "friction velocity"),
    ("inv_L", "m-1", "inverse Obukhov length, 1/L"),
    ("U10", "m s-1", "10 m wind speed of the roughness fit (the exchange wind on :komori)"),
    ("Cd", "1", "surface drag coefficient"),
    ("Ch", "1", "surface enthalpy/moisture exchange coefficient"),
    ("z0m", "m", "momentum roughness length (0 on :komori, which forms none)"))

"""
    physics_snapshot(mtile::ModelTile) -> NamedTuple

One tile's physics groups, for the master to assemble. Evaluated ON THE WORKER (through
[`gather_physics`](@ref)); the return value is plain arrays and `Dict`s, so it serializes.

`(; offset, ncol, kDim, mynn, radiation, surface)`. `offset` is
`mtile.tile.params.patchOffsetL`, the left-edge gridpoint offset of this tile within its
patch — the same quantity the sidecar filenames carry and the key the tiles are sorted by.

Each group is [`mynn_diagnostics`](@ref) / [`radiation_diagnostics`](@ref) /
[`surface_diagnostics`](@ref), or `nothing` when that scheme is off OR HAS NOT RUN YET.
The three "has run" witnesses are the states' own:

- MYNN: some column has `last_update_step != typemin(Int)` (its cold-start sentinel);
- radiation: `rs.last_call_step != typemin(Int)` (the same sentinel, per tile);
- surface: `sd.n_calls[1] > 0`.

The distinction matters at `t = 0`: `run_model` writes an output file BEFORE the first
timestep, and at that point every held field is an allocation-time zero rather than a
computed one. Writing them would put a physically meaningless `K_h = 0`, `pblh = 0`,
`F_sh = 0` field in the file under the same names a spun-up snapshot uses.
"""
function physics_snapshot(mtile::ModelTile)
    MY = mtile.mynn
    rs = mtile.radiation
    sd = mtile.surface
    kDim = mtile.model.grid_params.kDim
    ncol = kDim > 0 ? div(size(mtile.tile.physical, 1), kDim) : 0
    mynn = (MY.active && any(!=(typemin(Int)), MY.last_update_step)) ?
           mynn_diagnostics(mtile) : nothing
    radiation = (rs.active && rs.last_call_step != typemin(Int)) ?
                radiation_diagnostics(mtile) : nothing
    surface = (sd.active && sd.n_calls[1] > 0) ? surface_diagnostics(mtile) : nothing
    return (; offset = mtile.tile.params.patchOffsetL, ncol, kDim,
              mynn, radiation, surface)
end

"""
    gather_physics(workerids) -> Vector

Ask every worker in `workerids` for its [`physics_snapshot`](@ref). Master-side; the
`get_val_from` pattern `run_model` uses for the reference profiles.

Called once per output time per patch, from [`write_output`](@ref)'s `:netcdf` branch.
"""
gather_physics(workerids::Vector{Int64}) =
    [get_val_from(w, :(Scythe.physics_snapshot(mtile))) for w in workerids]

"The physics group names, in the order [`write_netcdf_comprehensive`](@ref) writes them."
const PHYSICS_GROUPS = (:mynn, :radiation, :surface)

"""
    assemble_physics(snaps) -> Union{Nothing,NamedTuple}

Stitch per-tile [`physics_snapshot`](@ref)s into one patch-wide set, or `nothing` when no
group is present on any tile.

Tiles are sorted by `offset` and every array is concatenated along `x` (dimension 1 of the
`(x, z)` matrices, the whole of the per-column vectors) — the domain decomposition is in
`x` only, so this is the same reassembly `read_mynn`/`read_radiation` do from the sidecar
files, done in memory instead of through the filesystem. `z` is taken from the first tile
(every tile of a patch shares the vertical mish) and CHECKED against the rest.

A group must be present on EVERY tile or on NONE: the schemes are configured per MODEL,
not per tile, so a mixed answer means a tile failed to run one and the file would silently
carry a partial domain. That is an error, loudly.

Attributes come from the first tile — they are the resolved configuration, identical on
every tile by construction — EXCEPT each group's `sum_attrs` (the clamp/plume counters),
which are SUMMED across tiles to give the domain-wide census, exactly as `read_mynn` sums
them.
"""
function assemble_physics(snaps::AbstractVector)
    isempty(snaps) && return nothing
    order = sortperm([s.offset for s in snaps])
    ss = snaps[order]

    out = Dict{Symbol,Any}()
    for g in PHYSICS_GROUPS
        parts = [getfield(s, g) for s in ss]
        present = count(p -> p !== nothing, parts)
        if present == 0
            out[g] = nothing
            continue
        end
        present == length(parts) || error(
            "assemble_physics: the :$g group is present on $present of $(length(parts)) " *
            "tiles. A physics scheme is configured per MODEL, so it must be held by every " *
            "tile of a patch or by none; a partial answer would write a file covering " *
            "only part of the domain under full-domain variable names. Offsets with the " *
            "group: $([s.offset for (s, p) in zip(ss, parts) if p !== nothing]).")
        out[g] = _concat_group(g, parts)
    end
    all(g -> out[g] === nothing, PHYSICS_GROUPS) && return nothing
    return (; mynn = out[:mynn], radiation = out[:radiation], surface = out[:surface])
end

"Concatenate one group's per-tile diagnostics along `x`; see [`assemble_physics`](@ref)."
function _concat_group(g::Symbol, parts::Vector)
    a1 = parts[1]
    length(parts) == 1 && return a1
    for (n, p) in enumerate(parts[2:end])
        keys(p) == keys(a1) || error(
            "assemble_physics: tile $(n + 1)'s :$g group has fields $(keys(p)), the " *
            "first tile's has $(keys(a1)) — the tiles disagree about the diagnostic set")
    end
    vals = map(keys(a1)) do k
        v1 = getfield(a1, k)
        if k === :attrs
            merged = copy(v1)
            for nm in a1.sum_attrs
                merged[nm] = sum(getfield(p, :attrs)[nm] for p in parts)
            end
            merged
        elseif k === :sum_attrs
            v1
        elseif k === :z || k === :zf || k === :q_lw_ref || k === :q_sw_ref
            # Per-LAYER (or per-face) profiles shared by every column of the patch, not
            # per-column fields: concatenating them would multiply the vertical.
            for p in parts
                getfield(p, k) == v1 || error(
                    "assemble_physics: the :$g group's `$k` differs between tiles of the " *
                    "same patch; every tile shares the patch's vertical mish")
            end
            v1
        elseif v1 isa AbstractArray
            vcat((getfield(p, k) for p in parts)...)
        else
            v1
        end
    end
    return NamedTuple{keys(a1)}(vals)
end

# ── Writers ───────────────────────────────────────────────────────────────────

"Reshape the flat regular-transform array to (n_i, n_k) for one variable's VALUE slot."
function _reshape_regular(reg_phys, var_idx::Int, n_i::Int, n_k::Int)
    data = Matrix{Float64}(undef, n_i, n_k)
    @inbounds for i in 1:n_i, k in 1:n_k
        data[i, k] = reg_phys[(i - 1) * n_k + k, var_idx, 1]
    end
    return data
end

"The regridding note both physics groups carry, so a reader of either knows the fields
were computed somewhere else and linearly resampled here."
const PHYSICS_REGRID_NOTE =
    "These fields were computed on the scheme's OWN mish and are resampled onto this " *
    "file's regular (x, z) grid by separable LINEAR interpolation, x then z, with edge " *
    "clamping outside the mish hull (the outermost Gauss points lie inside the " *
    "first/last cell, so the wall and the model top are outside it by up to half a cell " *
    "and hold the edge value)."

"""
    _physics_weights!(ctx, key, xs, zs) -> (wx, wz)

The interpolation weights from a physics group's mish (`xs`, `zs`) onto the context's
regular grid, built on first use and CACHED on `ctx.physics_weights` under `key`.

The mish does not move for the life of a run, so the weights are computed once per group
per patch however many output times the run writes. `zs === nothing` (the surface group,
which is per-column only) gives `wz === nothing`.
"""
function _physics_weights!(ctx::NetCDFOutputContext, key::Symbol,
                           xs::AbstractVector, zs::Union{Nothing,AbstractVector})
    ctx.physics_weights === nothing && (ctx.physics_weights = Dict{Symbol,Any}())
    W = ctx.physics_weights::Dict{Symbol,Any}
    return get!(W, key) do
        (interp_weights(xs, ctx.x_reg),
         zs === nothing ? nothing : interp_weights(zs, ctx.z_reg))
    end
end

"""
    _write_group_attrs!(ds, prefix, attrs) -> Nothing

Write one physics group's global attributes under `prefix`, leaving alone any name that
already carries it (`mynn_interval_s`, `radiation_interval_s`) so the result is
`mynn_interval_s` and not `mynn_mynn_interval_s`. Sorted, so the file's attribute order is
reproducible rather than `Dict`-iteration order.
"""
function _write_group_attrs!(ds, prefix::String, attrs::AbstractDict)
    for k in sort!(collect(keys(attrs)))
        name = (isempty(prefix) || startswith(k, prefix)) ? k : prefix * k
        ds.attrib[name] = netcdf_attr_value(attrs[k])
    end
    return nothing
end


"""
    temperature_split_summary(d, x, z) -> NamedTuple

Domain summary of the temperature split and the energy residual of one snapshot's derived
fields `d` ([`mc_derived_fields`](@ref)) on the regular grid `(x, z)`: `max_abs` = max|T_split|
[K] with its signed value `at_max` and location `x_max`/`z_max`, `mean_abs` = the domain mean
of |T_split| (unweighted over the regular points), `lid_mean` = the mean T_split on the top
output level, `colres_mean` = the domain mean of `column_E_residual` [J/m²] and `colres_frac`
that divided by the domain mean column `E_t`. Printed at every output time by
[`write_netcdf_comprehensive`](@ref) and written to the file's global attributes
(`T_split_<name>`), so the drift is in the log and the file of every run.
"""
function temperature_split_summary(d, x::AbstractVector, z::AbstractVector)
    sp = d.T_split
    m, idx = findmax(abs.(sp))
    i, k = Tuple(CartesianIndices(sp)[idx])
    cres = sum(d.column_E_residual) / length(d.column_E_residual)
    cet = sum(d.column_E_t) / length(d.column_E_t)
    return (; max_abs = m, at_max = sp[i, k], x_max = Float64(x[i]), z_max = Float64(z[k]),
              mean_abs = sum(abs, sp) / length(sp),
              lid_mean = sum(view(sp, :, size(sp, 2))) / size(sp, 1),
              colres_mean = cres, colres_frac = cres / cet)
end

"""
    write_netcdf_comprehensive(path, grid, model, t, ctx, physics = nothing) -> Nothing

Write ONE comprehensive `<tag>.nc` snapshot: prognostic primes, raw transformed control
variables where a transform is on, the reconstructed totals, the recovered hydrometeors,
the retrieved thermodynamics, the radar/precipitation products, the column integrals and
the 1-D reference profiles, all on the regular (x, z) output grid.

`ctx` is the [`NetCDFOutputContext`](@ref) built once per patch. `physics` is the
patch-wide physics-group set [`assemble_physics`](@ref) built from the workers' snapshots:
the BL (MYNN), radiation and surface groups, each on its own mish and each resampled here
onto the regular output grid. `nothing` — a run with no physics, or one whose schemes have
not run yet — writes no physics variables and records that in `physics_groups`.

!!! note "3-D grids (Stream C2/R2d)"
    On the RRR box and the RLR cylinder the regular grid is `n_i × n_j × n_k`. The same
    [`mc_derived_fields`](@ref) runs on its `n_i·n_j` columns, taken in Springsteel's flat
    regular order (i outer, j inner, k fastest), and every field is reshaped to
    `(n_i, n_j, n_k)` on dims `(time, x, y, z)` (box) or `(time, radius, azimuth, height)`
    (cylinder; azimuth in degrees); column fields go on `(time, i, j)`. The physics groups
    are NOT written on a 3-D grid yet (`physics_groups` says so); the per-tile sidecars
    carry them. The sphere (SLR) falls through to [`write_netcdf_prognostic`](@ref);
    `comprehensive_netcdf_eligible` is the gate.
"""
function write_netcdf_comprehensive(path::String, grid::AbstractGrid,
                                    model::ModelParameters, t::Float64,
                                    ctx::NetCDFOutputContext,
                                    physics::Union{Nothing,NamedTuple} = nothing)

    ref = ctx.ref
    ref === nothing && error("write_netcdf_comprehensive: the output context carries no " *
                             "reference profiles; call netcdf_output_context first")
    cfg = ctx.cfg
    gp = grid.params
    vars = gp.vars
    n_i = length(ctx.x_reg); n_k = length(ctx.z_reg)
    # 3-D: the n_i*n_j regular columns in Springsteel's flat order (i outer, j inner);
    # every derived field is computed per column exactly as on a 2-D grid and reshaped to
    # (n_i, n_j, ...) only at the write. 2-D: n_j = 1, the original n_i columns.
    names3 = _comprehensive_3d_names(grid)
    three_d = names3 !== nothing
    n_j = three_d ? gp.j_regular_out : 1
    n_col = n_i * n_j

    reg_pts = Springsteel.getRegularGridpoints(grid)
    reg_phys = Springsteel.regularGridTransform(grid, reg_pts)
    # FV water (options[:water_transport] != :spline): the FV slots' values are the means of the
    # carried sub-cells over the output cells, not the spline copy (src/water_transport_output.jl).
    fv_water = water_transport_fv(model.options)
    vapor_ref = (; sub = ctx.vapor_sub, reg = (ref.rho_tbar .- ref.rho_dbar .- ref.rho_cbar))
    if fv_water
        ctx.water_map === nothing && (ctx.water_map = fvw_output_map(grid, model))
        fvw_regular_overwrite!(reg_phys, grid, model; map = ctx.water_map, vapor_ref)
    end
    # E_t is the total energy in every file: the condensate energy the slot is less by comes back
    # with the FV state just written
    cec_total!(reg_phys, model)
    slot(idx::Int) = _reshape_regular(reg_phys, idx, n_col, n_k)

    # ── Slot roles. Resolved BY NAME through `mc_slot`/`mc_optional_slot`, so a
    # transformed run's `nu_c`/`nu_r`/`nu_i*` columns are found under their own names and
    # a configuration that never registered a slot returns 0 rather than throwing.
    rain_i = mc_slot(vars, "rho_r")
    cloud_i = mc_slot(vars, "rho_c")
    nr_i = mc_optional_slot(vars, "n_r")
    ice_idx = mc_ice_slot_indices(vars)
    v_i = get(vars, "v", 0)
    rho_e_i = mc_optional_slot(vars, "rho_e")

    p_p = slot(vars["p"]); rho_d_p = slot(vars["rho_d"])
    E_t_p = slot(vars["E_t"]); Q_ss_p = slot(vars["Q_ss"]); rho_v_p = slot(mc_slot(vars, "rho_v"))
    u = slot(vars["u"]); w = slot(vars["w"])
    rain_raw = slot(rain_i); cloud_raw = slot(cloud_i)

    slots = (; p = p_p, rho_d = rho_d_p, E_t = E_t_p, Q_ss = Q_ss_p,
               rho_v = rho_v_p, u = u, w = w, rain = rain_raw, cloud = cloud_raw)
    v_i > 0 && (slots = merge(slots, (; v = slot(v_i))))
    nr_i > 0 && (slots = merge(slots, (; n_r = slot(nr_i))))
    ice_on = cfg.ice && all(>(0), ice_idx)
    ice_raw = ice_on ? ntuple(j -> slot(ice_idx[j]), 12) : nothing
    ice_on && (slots = merge(slots, (; ice = ice_raw)))
    rho_e_i > 0 && (slots = merge(slots, (; rho_e = slot(rho_e_i))))

    d = mc_derived_fields(ctx.z_reg, slots, ref, cfg)
    # the column's x (radius) on a 3-D grid, where the column index runs over (i, j)
    tdiag = temperature_split_summary(d, three_d ? repeat(ctx.x_reg; inner = n_j) : ctx.x_reg,
                                      ctx.z_reg)
    # At the OUTPUT cadence, into the run's (segment) log: the temperature split and the energy
    # residual are the measurements the `options[:temperature]` decision rests on, so every run
    # records them whether or not anyone opens the file. One line, master side, no worker cost.
    println("Scythe: T/E split t=$(t) s [T=$(cfg.temperature)]: " *
            "max|T_split|=$(round(tdiag.max_abs; sigdigits=4)) K " *
            "(T_split=$(round(tdiag.at_max; sigdigits=4)) at x=$(round(tdiag.x_max; digits=1)) " *
            "z=$(round(tdiag.z_max; digits=1))), mean|T_split|=$(round(tdiag.mean_abs; sigdigits=4)) K, " *
            "lid mean T_split=$(round(tdiag.lid_mean; sigdigits=4)) K; " *
            "column E_t-E_implied=$(round(tdiag.colres_mean; sigdigits=6)) J/m2 " *
            "(domain mean; $(round(tdiag.colres_frac; sigdigits=4)) of column E_t)")

    cyl = _mc_is_cylindrical(model.equation_set)

    # THE FORTRAN-ERA CAP CENSUS (`fortran_cap_census`): where the state is past a limit the
    # Fortran applies and the port does not. Read-only, at the output cadence, master side;
    # the line and the once-per-limit warning are silenced by
    # `options[:fortran_cap_warnings] = false`, the global attributes are written either way.
    capc = fortran_cap_census(d.rho_d, d.rho_r, get(d, :n_r, nothing), get(d, :ice, nothing),
                              three_d ? repeat(ctx.x_reg; inner = n_j) : ctx.x_reg, ctx.z_reg;
                              mass_axes = cfg.ice_axis_mc)
    if get(model.options, :fortran_cap_warnings, true)::Bool
        capline = fortran_cap_report(capc, t)
        isempty(capline) || println(capline)
    end

    NCDatasets.NCDataset(path, "c") do ds
        for (k, v) in ctx.static_attrs
            ds.attrib[k] = v
        end
        for (k, v) in fortran_cap_attributes(capc)
            ds.attrib[k] = v
        end
        # `Libc.strftime` rather than `Dates.format`: Dates is not a Scythe dependency
        # (it is a test-only extra), and a timestamp is not worth adding one for.
        for (k, v) in pairs(tdiag)
            ds.attrib["T_split_" * String(k)] = v
        end
        ds.attrib["history"] = "Created " *
            Libc.strftime("%Y-%m-%d %H:%M:%S", time()) * " by Scythe.write_output"

        # Dimension names: (x, z) on the 2-D grids; (x, y, z) on the box and (radius,
        # azimuth, height) on the cylinder.
        iname, jname, kname = three_d ? names3 : ("x", "", "z")
        NCDatasets.defDim(ds, "time", 1)
        NCDatasets.defDim(ds, iname, n_i)
        three_d && NCDatasets.defDim(ds, jname, n_j)
        NCDatasets.defDim(ds, kname, n_k)

        tv = NCDatasets.defVar(ds, "time", Float64, ("time",))
        tv.attrib["units"] = "seconds"
        tv.attrib["long_name"] = "simulation time"
        tv[1] = t

        xv = NCDatasets.defVar(ds, iname, Float64, (iname,))
        xv.attrib["units"] = "m"
        xv.attrib["long_name"] = cyl ? "radius" : "horizontal coordinate"
        xv[:] = ctx.x_reg

        if three_d
            yv = NCDatasets.defVar(ds, jname, Float64, (jname,))
            yv.attrib["units"] = cyl ? "degrees" : "m"
            yv.attrib["long_name"] = cyl ? "azimuth angle" : "second horizontal coordinate"
            yv[:] = _comprehensive_j_coords(grid)
        end

        zv = NCDatasets.defVar(ds, kname, Float64, (kname,))
        zv.attrib["units"] = "m"
        zv.attrib["long_name"] = "height"
        zv[:] = ctx.z_reg

        dims2 = three_d ? ("time", iname, jname, kname) : ("time", "x", "z")
        dims1 = three_d ? ("time", iname, jname) : ("time", "x")
        wr(name, data, units, long) = begin
            dv = NCDatasets.defVar(ds, name, Float64, dims2;
                                   deflatelevel = 4, fillvalue = NaN)
            dv.attrib["units"] = units; dv.attrib["long_name"] = long
            if three_d
                dv[1, :, :, :] = _to_ijk(data, n_i, n_j)
            else
                dv[1, :, :] = data
            end
        end
        wrx(name, data, units, long) = begin
            dv = NCDatasets.defVar(ds, name, Float64, dims1;
                                   deflatelevel = 4, fillvalue = NaN)
            dv.attrib["units"] = units; dv.attrib["long_name"] = long
            if three_d
                dv[1, :, :] = _to_ij(data, n_i, n_j)
            else
                dv[1, :] = data
            end
        end
        wrz(name, data, units, long) = begin
            dv = NCDatasets.defVar(ds, name, Float64, (kname,); fillvalue = NaN)
            dv.attrib["units"] = units; dv.attrib["long_name"] = long
            dv[:] = data
        end

        # ── Prognostic perturbations off the hydrostatic reference ──
        wr("p_prime",     p_p,     "Pa",     "pressure perturbation")
        wr("rho_d_prime", rho_d_p, "kg m-3", "dry-air density perturbation")
        wr("E_t_prime",   E_t_p,   "J m-3",  "total energy density perturbation")
        wr("Q_ss_prime",  Q_ss_p,  "kg m-3", "supersaturation density perturbation")
        if cfg.vtrans === :none
            wr("rho_v_prime", rho_v_p, "kg m-3",
               "vapor density perturbation off rho_tbar - rho_dbar - rho_cbar")
        else
            # the raw vapor control-variable deviation, under its own slot name
            wr(vapor_var_name(model.options), rho_v_p, "1",
               "vapor control variable deviation nu_v' = bhyp(rho_v) - bhyp(rho_vbar) " *
               "(Ooyama biased hyperbolic, mu = $(cfg.vmu) kg m-3)")
        end

        # ── Raw transformed control variables, under their OWN slot names, and only
        # where a transform is actually on. Under :none the slot IS the density and is
        # already written as a total below; a duplicate column named `rho_c` would be a
        # second copy of the same numbers.
        cfg.ctrans === :none ||
            wr(condensate_var_name(model.options), cloud_raw, "1",
               "cloud control variable ($(cfg.ctrans), mu = $(cfg.cmu))")
        cfg.rtrans === :none ||
            wr(rain_var_name(model.options), rain_raw, "1",
               "rain control variable ($(cfg.rtrans), mu = $(cfg.rmu))")
        if nr_i > 0 && cfg.nrtrans !== :none
            wr(rain_number_var_name(model.options), slots.n_r, "1",
               "rain number control variable ($(cfg.nrtrans), mu = $(cfg.nrmu))")
        end
        if ice_on && cfg.itrans !== :none
            inames = ice_var_names(model.options)
            for j in 1:12
                wr(inames[j], ice_raw[j], "1",
                   "ice control variable for $(MC_ICE_VARS[j]) ($(cfg.itrans))")
            end
        end

        # ── Totals ──
        wr("p",     d.p,     "Pa",     "total pressure")
        wr("rho_d", d.rho_d, "kg m-3", "total dry-air density")
        wr("rho_t", d.rho_t, "kg m-3",
           "total density, the derived rho_d + sum_k alpha_k nu_k (the water anchor)")
        wr("E_t",   d.E_t,   "J m-3",  "total energy density")
        wr("Q_ss",  d.Q_ss,  "kg m-3", "supersaturation density")
        wr("rho_v", d.rho_v, "kg m-3", "water vapor density")
        wr("rho_c", d.rho_c, "kg m-3", "cloud water density")
        wr("rho_r", d.rho_r, "kg m-3", "rain water density")
        nr_i > 0 && wr("n_r", d.n_r, "m-3", "rain number density")

        # ── Winds ──
        wr("u", u, "m s-1", cyl ? "radial velocity" : "horizontal velocity")
        wr("w", w, "m s-1", "vertical velocity")
        v_i > 0 && wr("v", d.v, "m s-1", cyl ? "tangential velocity" : "y velocity")

        # ── Ice moments ──
        if ice_on
            for (j, nm) in enumerate(MC_ICE_VARS)
                units = j % 4 == 1 ? "kg m-3" : j % 4 == 2 ? "m-3" : "m3 m-3"
                wr(nm, d.ice[j], units, "ISHMAEL ice moment $nm")
            end
            wr("rho_ice", d.rho_ice, "kg m-3", "total ice density, sum over species")
        end

        # ── Retrieved thermodynamics ──
        wr("T", d.T, "K", cfg.temperature === :eos ?
           "temperature, equation of state p / (rho_d Rd + rho_v Rv) (the model temperature)" :
           "temperature, closed-form total-energy retrieval (the model temperature)")
        wr("T_energy", d.T_energy, "K",
           "closed-form total-energy retrieval of the temperature (condensate as the run's " *
           "thermodynamics reads it)")
        wr("T_eos", d.T_eos, "K", "equation-of-state temperature p / (rho_d Rd + rho_v Rv)")
        wr("T_split", d.T_split, "K", "T_energy - T_eos")
        wr("E_residual", d.E_residual, "J m-3",
           "E_t - E_implied: prognostic total energy minus the BF02 total energy of " *
           "(rho_d, rho_v, rho_liq, rho_ice) at T_eos plus rho_t (ke + g z)")
        wrx("column_E_residual", d.column_E_residual, "J m-2",
            "column integral of E_residual")
        wrx("column_E_t", d.column_E_t, "J m-2", "column integral of E_t")
        wr("theta", d.theta, "K", "potential temperature")
        wr("theta_e", d.theta_e, "K", "reversible equivalent potential temperature")
        # Floored at this diagnostic interface (max(rho_v, 0), as radiation reads it); the
        # vapor's own sign is in rho_v / q_v and the two deficit fields below.
        wr("RH", d.RH, "1",
           "relative humidity over liquid water, max(rho_v, 0) / rho_v_sat(T, p); negative " *
           "vapor reads 0 here and stays visible in rho_v, q_v, rho_w_deficit and " *
           "condensate_lobe")
        ice_on && wr("RH_ice", d.RH_ice, "1",
                     "relative humidity over ice, max(rho_v, 0) / rho_i_sat(T, p)")
        wr("q_v", d.q_v, "kg kg-1", "vapor mixing ratio, rho_v / rho_d")
        wr("q_c", d.q_c, "kg kg-1", "cloud mixing ratio, rho_c / rho_d")
        wr("q_r", d.q_r, "kg kg-1", "rain mixing ratio, rho_r / rho_d")
        ice_on && wr("q_i", d.q_i, "kg kg-1", "ice mixing ratio, rho_ice / rho_d")
        # theta_e's definition, including WHICH pressure it reads (see mc_derived_fields).
        ds["theta_e"].attrib["definition"] =
            "Emanuel (1994) eq. 4.5.11 reversible theta_e, q_t = q_v + q_c (rain and ice " *
            "excluded), H over liquid (Buck), from the model pressure p and temperature T " *
            "(not an ideal-gas pressure rebuilt from entropy)"

        # ── MYNN TKE, when the run carries the rho_e slot ──
        if rho_e_i > 0
            # the raw TKE control variable, under its own slot name, only when it is one
            cfg.etrans === :none ||
                wr(tke_var_name(model.options), slots.rho_e, "J m-3",
                   "TKE control variable nu_e = bhyp(rho_e) (Ooyama biased hyperbolic, " *
                   "mu = $(cfg.emu) J m-3)")
            wr("rho_e", d.rho_e, "J m-3", cfg.etrans === :none ?
               "turbulence kinetic energy density" :
               "turbulence kinetic energy density, recovered ahyp(nu_e) >= 0")
            wr("e", d.e, "m2 s-2", "mass-specific turbulence kinetic energy, rho_e / rho_t")
            wr("rho_e_deficit", d.rho_e_deficit, "J m-3", cfg.etrans === :none ?
               "negative lobe of the TKE density slot, min(rho_e, 0) (the closure reads " *
               "max(e, 0) there: K_m = 0 and no dissipation)" :
               "negative lobe of the TKE control variable, ahyp_signed(nu_e) where nu_e < 0 " *
               "(the recovered rho_e reads 0 there)")
        end

        # ── Negative-water diagnostics: the negativity the humidity floor no longer shows ──
        wr("rho_w_deficit", d.rho_w_deficit, "kg m-3",
           "total-water deficit, min(rho_w, 0), rho_w = sum_k alpha_k nu_k")
        # The SIGNED water anchor and the lobe pool it carries: what the dynamics read
        # (rho_t = rho_d + rho_w) against what the physics reads (the recovered species).
        wr("rho_w", d.rho_w, "kg m-3",
           "total water, the derived anchor rho_w = sum_k alpha_k nu_k (signed; rho_t - rho_d)")
        wr("lobe_pool", d.lobe_pool, "kg m-3",
           "lobe pool Lambda = sum_k alpha_k min(nu_k, 0) over the transformed water-mass " *
           "slots: the clipped water rho_w carries and the recovered densities do not " *
           "(X = rho_w - sum_k rho_k = B + Lambda); 0 where no transform is declared")
        wrx("column_lobe_pool", d.column_lobe_pool, "kg m-2",
            "column integral of lobe_pool")
        wr("condensate_lobe", d.condensate_lobe, "kg m-3",
           "clipped negative lobe of the transformed cloud, rain and ice-mass control " *
           "variables, sum of ahyp_signed(nu) over slots with nu < 0 (the recovered " *
           "densities read 0 there); 0 where no transform is declared")
        cfg.vtrans === :none || wr("vapor_lobe", d.vapor_lobe, "kg m-3",
           "clipped negative lobe of the vapor control variable nu_v (vapor_transform = " *
           "bhyp), ahyp_signed(nu_v) where nu_v < 0 (rho_v reads 0 there); 0 under :none")

        # ── Radar and precipitation ──
        wr("reflectivity", d.reflectivity, "dBZ", "S-band equivalent radar reflectivity")
        haskey(d, :reflectivity_2m) && wr("reflectivity_2m", d.reflectivity_2m, "dBZ",
            haskey(d, :reflectivity_ice) ?
            "S-band equivalent radar reflectivity, the model's total: two-moment rain DSD " *
            "(sixth moment of the population the rain process rates read) plus cloud plus " *
            "ice (Rayleigh, mass-squared, reflectivity_ice), summed in linear Z" :
            "S-band equivalent radar reflectivity of the two-moment rain DSD (sixth moment " *
            "of the population the rain process rates read) plus cloud")
        haskey(d, :reflectivity_ice) && wr("reflectivity_ice", d.reflectivity_ice, "dBZ",
            "S-band equivalent radar reflectivity of the ISHMAEL ice species alone: Rayleigh, " *
            "mass-squared form (|K_i|^2/|K_w|^2)(6/(pi rho_i))^2 int m^2 N, |K_i|^2 = 0.176, " *
            "|K_w|^2 = 0.93, rho_i = 917 kg m-3, over each species' gamma distribution at " *
            "the population the ice rates read; no Mie, no melting-layer enhancement")
        wr("rain_rate", d.rain_rate, "mm hr-1", "rain rate from the sedimentation flux")
        wrx("precip_rate", d.precip_rate, "mm hr-1", "surface rain rate")

        # ── Column integrals ──
        wrx("PW", d.PW, "kg m-2", "precipitable water, column integral of rho_v")
        wrx("column_cloud_water", d.column_cloud_water, "kg m-2",
            "column integral of rho_c")
        wrx("column_rain_water", d.column_rain_water, "kg m-2", "column integral of rho_r")
        ice_on && wrx("column_ice_water", d.column_ice_water, "kg m-2",
                      "column integral of rho_ice")

        # ── Physics groups (N2): BL, radiation, surface ──
        # Each group lives on its OWN mish and is resampled onto this file's regular
        # (x, z) grid by separable LINEAR interpolation, x then z, edge-clamped outside
        # the mish hull (the outermost Gauss points lie inside the first/last cell, so
        # the wall and the model top are outside it by up to half a cell and hold the
        # edge value). That is the convention `tc/tc_postprocess.jl` established when it
        # merged the sidecars, kept here verbatim so the two files agree.
        groups = String[]
        # 3-D: the groups are not regridded onto (i, j, k) yet (Stream C2/R2d deferred
        # them); the per-tile sidecars carry them.
        if physics !== nothing && !three_d
            mynn = physics.mynn
            if mynn !== nothing
                push!(groups, "mynn")
                wxm, wzm = _physics_weights!(ctx, :mynn, mynn.x, mynn.z)
                for (nm, units, long) in MYNN_FIELDS_2D
                    # `K_m`/`K_h` keep their bare names -- an exchange coefficient is
                    # unambiguous and the prefix would only make every downstream reader
                    # spell it out again -- everything else is prefixed.
                    out = nm in ("K_m", "K_h") ? nm : "mynn_" * nm
                    lbl = nm in ("K_m", "K_h") ? "MYNN " * long : long
                    wr(out, regrid2d(getfield(mynn, Symbol(nm)), wxm, wzm), units, lbl)
                end
                for (nm, units, long) in MYNN_FIELDS_1D
                    wrx("mynn_" * nm, regrid1d(getfield(mynn, Symbol(nm)), wxm),
                        units, long)
                end
                _write_group_attrs!(ds, "mynn_", mynn.attrs)
                ds.attrib["mynn_regridding"] = PHYSICS_REGRID_NOTE
            end

            rad = physics.radiation
            if rad !== nothing
                push!(groups, "radiation")
                wxr, wzr = _physics_weights!(ctx, :radiation, rad.x, rad.z)
                for (nm, units, long) in RADIATION_FIELDS_2D
                    wr(nm, regrid2d(getfield(rad, Symbol(nm)), wxr, wzr), units, long)
                end
                # The rate a column actually felt, formed on the mish and regridded once
                # (not from the two regridded fields, which would interpolate twice).
                wr("dT_net", regrid2d(rad.dT_lw .+ rad.sw_scale .* rad.dT_sw, wxr, wzr),
                   "K day-1",
                   "net radiative heating at constant pressure, dT_lw + sw_scale*dT_sw")
                for (nm, units, long) in RADIATION_FIELDS_1D
                    lbl = nm == "cloudy" ?
                        "cloudy-column indicator, linearly interpolated off the mish: " *
                        "0 or 1 at a mish column, fractional between two" : long
                    wrx(nm, regrid1d(getfield(rad, Symbol(nm)), wxr), units, lbl)
                end
                _write_group_attrs!(ds, "radiation_", rad.attrs)
                # The snapshot's own model time, the name `tc/tc_postprocess.jl` gave it.
                ds.attrib["radiation_time"] = t
                ds.attrib["radiation_regridding"] = PHYSICS_REGRID_NOTE * " " *
                    "The face-based flux profiles (flux_lw_*, flux_sw_*, on zf, which " *
                    "runs to the top of the stratospheric extension) are NOT written: " *
                    "they have no counterpart on this regular z grid and remain in the " *
                    "radiation sidecar (options[:radiation_output]). The per-column " *
                    "boundary values derived from them (olr, olr_model_top, " *
                    "sw_sfc_dn, sw_toa_dn, lw_sfc_dn, ...) are here."
            end

            sfc = physics.surface
            if sfc !== nothing
                push!(groups, "surface")
                wxs, _ = _physics_weights!(ctx, :surface, sfc.x, nothing)
                for (nm, units, long) in SURFACE_FIELDS_1D
                    wrx(nm, regrid1d(getfield(sfc, Symbol(nm)), wxs), units, long)
                end
                _write_group_attrs!(ds, "", sfc.attrs)
            end
        end
        ds.attrib["physics_groups"] =
            three_d ? "none (physics groups are not yet written on 3-D grids; use the sidecars)" :
            isempty(groups) ? "none (schemes not yet run)" : join(groups, ",")

        # ── FV/DG water: the output cells' volumes, the transport's content and extremes, and
        # on request the sub-cells themselves ──
        if fv_water
            write_netcdf_water_cells!(ds, ctx.water_map, grid, model,
                                      three_d ? (iname, jname) : ("x",), kname, n_i, n_j; vapor_ref)
            get(model.options, :netcdf_subcells, false)::Bool &&
                write_netcdf_subcells(ds, ctx.water_map, grid, model; vapor_ref)
        end

        # ── 1-D reference profiles the totals were built from ──
        for (nm, prof, units) in (("pbar", ref.pbar, "Pa"),
                                  ("rho_dbar", ref.rho_dbar, "kg m-3"),
                                  ("rho_vbar", ref.rho_vbar, "kg m-3"),
                                  ("rho_cbar", ref.rho_cbar, "kg m-3"),
                                  ("rho_tbar", d.rho_tbar_w, "kg m-3"),
                                  ("E_tbar", ref.E_tbar, "J m-3"),
                                  ("Q_ssbar", ref.Q_ssbar, "kg m-3"),
                                  ("Tbar", ref.Tbar, "K"))
            wrz(nm, prof, units, "reference-state $nm")
        end
    end
    return nothing
end

"""
    write_netcdf_prognostic(path, grid, model, t) -> Nothing

Prognostic-only NetCDF for a grid the comprehensive writer does not cover: every equation
set that is not a pressure-reference one, and the 3-D moist-compressible grids.

This is Springsteel's `write_netcdf` with real coordinate units attached (it defaults every
coordinate to `"1"`) and a `scythe_file_kind = "prognostic"` marker so a reader can tell at
a glance which layout it has, without inspecting the variable list.
"""
function write_netcdf_prognostic(path::String, grid::AbstractGrid,
                                 model::ModelParameters, t::Float64)
    include_derivs = get(model.options, :netcdf_derivatives, false)::Bool
    coord_attrs = Dict{String,Dict{String,Any}}(
        "x" => Dict{String,Any}("units" => "m"),
        "y" => Dict{String,Any}("units" => "m"),
        "z" => Dict{String,Any}("units" => "m"),
        "radius" => Dict{String,Any}("units" => "m"),
        "height" => Dict{String,Any}("units" => "m"),
        "azimuth" => Dict{String,Any}("units" => "degrees"),
        "latitude" => Dict{String,Any}("units" => "degrees_north"),
        "longitude" => Dict{String,Any}("units" => "degrees_east"))
    global_attrs = Dict{String,Any}(
        "source" => "Scythe.jl",
        "scythe_file_kind" => "prognostic",
        "equation_set" => model.equation_set,
        "geometry" => grid.params.geometry,
        "ts" => model.ts,
        "output_interval" => model.output_interval,
        "integration_time" => model.integration_time,
        "physics_groups" => "none (prognostic layout)")
    Springsteel.write_netcdf(path, grid; include_derivatives = include_derivs, time = t,
                             coordinate_attributes = coord_attrs,
                             global_attributes = global_attrs)
    return nothing
end
