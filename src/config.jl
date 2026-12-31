# ── Consolidated run configuration: typed structs, TOML front end, key registries ──
#
# A moist-compressible run used to be assembled from four unrelated mechanisms: the
# `ModelParameters` Dicts, ~90 `get(options, :key, default)` reads scattered through
# `src/`, three driver scripts that each translated their own environment variables into
# those Dicts, and driver logic interleaved with model configuration. A typo in any
# options key outside the three closed sets (MYNN, radiation, NetCDF) was silently
# ignored, and the three drivers each carried their own copy of the physics expansion.
#
# This file is the FRONT HALF of the replacement: a typed `RunConfig` that describes WHAT
# is run, never HOW (workers, threads and the scheduler are launcher concerns -- two
# configs that differ only in launcher must produce identical output, so nothing about
# execution may live here). It knows nothing about grids, tiles or `ModelParameters`;
# `build_model` (src/config_build.jl) is the single place that turns a `RunConfig` into
# the `options`/`physical_params` Dicts the model reads.
#
# THREE LAYERS:
#
#   1. The section structs (`Base.@kwdef`, every field typed and defaulted) composed into
#      `RunConfig`. Their defaults ARE the preferred production moist-compressible physics
#      (ice + full microphysics, MYNN :scythe without EDMF, surface fluxes with stability,
#      both reference-state fixes, the DK83 sponge, diurnal RRTMGP) on a generic
#      single-patch periodic XZ domain; a case file states only what differs.
#   2. The TOML front end: `load_config` (parse, deep-merge files, `--set`, typed
#      conversion with path resolution) and `write_config` (the full resolved TOML,
#      defaults included, so an output directory records exactly what ran).
#   3. The key registries `KNOWN_OPTION_KEYS` / `KNOWN_PHYSICAL_KEYS`: every key `src/`
#      reads from `options`/`physical_params`, with the type its read site expects. They
#      validate the `[extra.*]` escape hatch, and test/test_config.jl greps `src/` so a
#      new `get(options, :key, ...)` cannot land without a registry line.
#
# VALIDATION LIVES IN THE `RunConfig` CONSTRUCTOR, not in the loader, so a config built in
# Julia (`RunConfig(physics = Physics(radiation = Radiation(method = :allskyy)))`) is held
# to the same rules as one read from TOML: enum values, the equation-set/geometry pairing,
# and the `[extra.*]` keys. Cross-SECTION physics rules (ice with Louis, exact_si with
# state_dependent_si, ...) are `validate(cfg)`'s job in src/config_build.jl, because they
# are about what a build can do, not about whether the file is well formed.
#
# PATHS ARE ABSOLUTE IN THE STRUCT. A relative path means "relative to the file that set
# it" in TOML, "relative to the working directory" for `--set` and for Julia construction,
# and `@scythe/` means the package root. Resolving once, at the boundary, is what makes
# `load_config(write_config(cfg)) == cfg` hold and what lets `<root>/scythe_config.toml` be
# re-read from any directory by `--resume`.

using TOML
using SHA

export RunConfig, load_config, write_config

"Supertype of `RunConfig` and every section struct: gives them field-wise `==`/`hash` and the generic TOML conversion."
abstract type AbstractConfigSection end

# ── Allowed values for the enum fields whose set is new here ──────────────────────
#
# The enum fields whose value set `src/` already defines reuse that tuple (see
# `ENUM_FIELDS` below) so a scheme added to, say, `RADIATION_METHODS` is accepted by the
# config with no edit here. Only the sets that are born with the config live here.

"Allowed `boundary_conditions.lateral` values: walls (cylindrical sets always take axis + outer wall) or periodic (XZ and RRR; refused for the cylindrical sets at build)."
const LATERAL_BCS = (:walls, :periodic)
"Allowed `boundary_conditions.vertical_scalars` (ground) and `boundary_conditions.vertical_scalars_lid` (lid) values: the BC of every variable except `w` (and the sedimenting slots at the ground)."
const VERTICAL_SCALAR_BCS = (:d2, :natural, :r1t1x, :neumann)
"Allowed `boundary_conditions.sedimentation_lid` values: the lid BC of the rain/number/ice SLOTS (the sedimentation FLUX fit always has a zero-flux lid on a B-spline vertical)."
const SEDIMENTATION_LID_BCS = (:natural, :wall)
"Sides a `boundary_conditions.override` entry may name: `inner`/`outer` (cylindrical: axis/outer wall; XZ and RRR: the x faces), `bottom`/`top`, and `down`/`up` (RRR only: the y = jMin / jMax faces, Springsteel's BCD / BCU)."
const BC_OVERRIDE_SIDES = ("inner", "outer", "bottom", "top", "down", "up")
"Values a `boundary_conditions.override` entry may take: Springsteel's BC vocabulary (`r1t1x` = `CubicBSpline.R1T1X`, the inhomogeneous-Neumann pressure wall)."
const BC_OVERRIDE_VALUES = ("natural", "dirichlet", "neumann", "second_derivative", "periodic", "r1t1x")
"Allowed `initial_conditions.method` values."
const IC_METHODS = (:balanced_vortex, :temperature_noise, :temperature_bubble, :file)
"Where `[reference_state]` takes its sounding from."
const REFERENCE_SOURCES = (:file, :entraining_plume)
"`[reference_state.entraining_plume]` entrainment profiles and plume fallout modes (src/plume_sounding.jl)."
const PLUME_ENTRAINMENT_PROFILES = (:constant, :inverse_height)
const PLUME_FALLOUT_MODES = (:pseudo, :reversible)
"Allowed `initial_conditions.balanced_vortex.profile` values (the `vortex_profile` keyword of `balanced_vortex_native!`)."
const VORTEX_PROFILES = (:re87, :rankine)
"Allowed `initial_conditions.balanced_vortex.moist_profile` values."
const VORTEX_MOIST_PROFILES = (:vortex, :gaussian)
"Allowed `physics.microphysics.ice` values (`options[:ice_microphysics]`)."
const ICE_SCHEMES = (:ishmael, :none)
"Allowed `physics.microphysics.rain_moments` values; 0 = auto (2 under ice, else 1), resolved at build."
const RAIN_MOMENT_CHOICES = (0, 1, 2)
"Control-variable transforms the four `*_transform_mode` accessors accept (src/moist_compressible.jl)."
const WATER_TRANSFORMS = (:none, :bhyp, :bhyp_smooth)
"""
Allowed values of the four FV-carried slots' `physics.microphysics.*_transform` keys: the
library's [`WATER_TRANSFORMS`](@ref) plus `auto` (the default since v2.0.0), resolved at build
with the condensate transport: `none` under FV/DG (the slot IS the density), `bhyp` under the
spline (`resolve_water_transport`, src/config_build.jl).
"""
const WATER_TRANSFORM_CHOICES = (:auto, WATER_TRANSFORMS...)
"Allowed `physics.microphysics.vapor_transform` values (`vapor_transform_mode` in src/moist_compressible.jl)."
const VAPOR_TRANSFORMS = (:none, :bhyp)
"Allowed `physics.boundary_layer.tke_transform` values (`tke_transform_mode` in src/moist_compressible.jl)."
const TKE_TRANSFORMS = (:none, :bhyp)
"Allowed `physics.boundary_layer.scheme` values."
const BL_SCHEMES = (:mynn, :louis, :none)
"Allowed `physics.horizontal_mixing.scheme` values."
const HMIX_SCHEMES = (:smagorinsky, :constant, :none)
"Allowed `numerics.positivity` values: `auto` applies the positivity rule at build, `off` never does."
const POSITIVITY_MODES = (:auto, :off)
"Allowed `numerics.water_transport` values (`water_transport_mode` in src/water_transport_model.jl)."
const WATER_TRANSPORT_MODES = (:spline, :fv_condensate, :dg_condensate, :fv, :dg)
"`numerics.water_transport` values: `auto` (the default since v2.0.0, resolved at build by `resolve_water_transport` / `water_transport_default`) or one of [`WATER_TRANSPORT_MODES`](@ref)."
const WATER_TRANSPORT_CHOICES = (:auto, WATER_TRANSPORT_MODES...)
"`numerics.si_water_slots` values: `auto` (the default since v2.0.0: `none` under an FV/DG condensate transport, `mass` under the spline) or one of `SI_WATER_SLOT_MODES` (src/si_water_slaving.jl)."
const SI_WATER_SLOT_CHOICES = (:auto, :none, :mass, :all)
"`numerics.si_constrained_galerkin` values: `auto` (the default since v2.0.0: on wherever it applies, the row-replacement solve elsewhere), `on` (refused where it cannot apply) or `off` (the row-replacement solve)."
const SI_CONSTRAINED_CHOICES = (:auto, :on, :off)
"`numerics.condensate_energy_carry` values: `auto` (the default: on wherever the condensate is on the FV/DG transport and `temperature = \"eos\"`), `on` (refused on spline water) or `off`."
const CONDENSATE_ENERGY_CARRY_CHOICES = (:auto, :on, :off)
"`physics.microphysics.fallout_heating` values: `auto` (the default: on wherever the condensate is on the FV/DG transport), `on` (refused on spline water) or `off`."
const FALLOUT_HEATING_CHOICES = (:auto, :on, :off)
"`numerics.vapor_refit` values: `full` (the default) or `limited` (`VAPOR_REFIT_MODES`, src/vapor_refit.jl)."
const VAPOR_REFIT_CHOICES = (:full, :limited)
"`physics.sponge.wind_target` values: `zero` (the default) or `initial` (`SPONGE_WIND_TARGETS`, src/sponge_wind.jl)."
const SPONGE_WIND_CHOICES = (:zero, :initial)
"`numerics.dg_limiter` values: `WT_DG_LIMITERS` (src/water_transport.jl; the default is `WT_DG_LIMITER_DEFAULT` there)."
const DG_LIMITER_CHOICES = WT_DG_LIMITERS
"`numerics.wt_ratio_reconstruction` values: `WT_RATIO_SCHEMES` (src/water_transport.jl; the default is `WT_RATIO_DEFAULT` there)."
const WT_RATIO_CHOICES = WT_RATIO_SCHEMES
"`boundary_conditions.lateral_zone.water` values (`LATERAL_ZONE_WATER`, src/lateral_zone.jl)."
const LATERAL_ZONE_WATER_CHOICES = (:none, :vapor, :all)
"Allowed `numerics.wavenumber_cut` values (Springsteel `wavenumber_cut`; `wavenumber_cut_table` in src/mc_geometry.jl)."
const WAVENUMBER_CUT_MODES = (:none, :ring_zeros)
"Allowed `grid.capped_ring_layout` values (Springsteel `capped_ring_layout`: where the first point of a capped ring sits)."
const CAPPED_RING_LAYOUTS = (:cell_stagger, :aligned, :ring_stagger)
"Allowed `numerics.nest_mass_refit` values (`NEST_MASS_REFIT_MODES` in src/nest_mass_refit.jl)."
const NEST_MASS_REFIT_CHOICES = (:off, :patch, :local, :profile)
"Allowed `numerics.nest_water_refit` values (`NEST_WATER_REFIT_MODES` in src/nest_mass_refit.jl)."
const NEST_WATER_REFIT_CHOICES = (:off, :profile)
"Allowed `numerics.nest_interface_bookings` values (`NEST_INTERFACE_BOOKINGS_MODES` in src/nest_interface_bookings.jl)."
const NEST_INTERFACE_BOOKINGS_CHOICES = (:off, :conservative)
"Allowed `numerics.temperature` values (`options[:temperature]`; `TEMPERATURE_MODES` in src/moist_compressible.jl)."
const TEMPERATURE_CHOICES = (:eos, :energy)
"Allowed `output.netcdf_grid` values (`:mish` is reserved in `validate_output_options` and refused)."
const NETCDF_GRIDS = (:regular,)

"""
    EQUATION_SETS

Canonical Scythe equation-set name → `(geometries, cyl, zcol)`: the Springsteel geometry
names `grid.geometry` may take with that set, whether the set is cylindrical (axis + outer
wall, Coriolis as `f` on the radial/azimuthal winds), and the column index of the vertical
coordinate in the patch's gridpoint layout. Both names pass through `build_model`
unchanged, so no new monikers are introduced.
"""
const EQUATION_SETS = Dict{String,NamedTuple{(:geometries, :cyl, :zcol),Tuple{Tuple{Vararg{String}},Bool,Int}}}(
    "moist_compressible_axisym" => (geometries = ("RiRk", "RZ"), cyl = true,  zcol = 2),
    "moist_compressible_XZ"     => (geometries = ("RiRk", "RZ"), cyl = false, zcol = 2),
    "moist_compressible_RLR"    => (geometries = ("RLR",),       cyl = true,  zcol = 3),
    "moist_compressible_RRR"    => (geometries = ("RRR",),       cyl = false, zcol = 3))

# ── Section structs ───────────────────────────────────────────────────────────────
#
# Field order is the order `write_config` prints, so it follows the §2.1 listing: what a
# user touches most comes first. Defaults are the production physics; see the header.

"""
    RunSection

`[run]` — what is being run and for how long.

- `name::String` — run label, used in log lines and output naming.
- `equation_set::String` — canonical Scythe equation set, a key of `EQUATION_SETS`.
- `integration_time::Float64` — total simulated time [s].
- `segment_length::Float64` — restart granularity [s]; each segment is one process; 0 = one segment.
"""
Base.@kwdef struct RunSection <: AbstractConfigSection
    name::String = "scythe_run"
    equation_set::String = "moist_compressible_XZ"
    integration_time::Float64 = 432000.0
    segment_length::Float64 = 0.0
end

"""
    OutputSection

`[output]` — where and how often the run writes.

- `dir::String` — output root; relative to the file that set it; absolute in the struct.
- `interval::Float64` — analysis-output cadence [s].
- `restart_interval::Float64` — JLD2 checkpoint cadence [s]; must be > 0 when `run.segment_length > 0`.
- `formats::Vector{Symbol}` — analysis formats, from `OUTPUT_FORMAT_SYMBOLS` (`netcdf`, `csv`, `netcdf_raw`).
- `sidecars::Bool` — also write the per-tile MYNN and radiation NetCDF sidecars.
- `netcdf_grid::Symbol` — grid the NetCDF output is written on (`regular`).
- `netcdf_subcells::Bool` — with an FV/DG `numerics.water_transport` (refused without one): also write every transport sub-cell of the condensate (the group `subcells` of `<t>.nc`). The regular grid holds their cell means either way. Written only when set.
- `netcdf_derivatives::Bool` — `netcdf_raw` also writes derivative slots.
"""
Base.@kwdef struct OutputSection <: AbstractConfigSection
    dir::String = "output"
    interval::Float64 = 3600.0
    restart_interval::Float64 = 21600.0
    formats::Vector{Symbol} = [:netcdf]
    sidecars::Bool = false
    netcdf_grid::Symbol = :regular
    netcdf_subcells::Bool = false
    netcdf_derivatives::Bool = false
end

"""
    GridSection

`[grid]` — the patches and the vertical axis.

- `geometry::String` — Springsteel geometry name (`RiRk`, `RZ`, `RLR`, `RRR`); must suit `run.equation_set`.
- `boundaries::Vector{Float64}` — patch edges [m], outermost last; length 2 = single patch.
- `num_cells::Vector{Int}` — horizontal B-spline cells per patch; length `length(boundaries) - 1`.
- `boundaries_j::Vector{Float64}` — RRR only (required there, refused elsewhere): the y edges [m] of the 3-D box, length 2 (one patch); empty = no second horizontal direction. Written only when set.
- `num_cells_j::Vector{Int}` — RRR only (required there, refused elsewhere): y B-spline cells, length 1. Written only when set.
- `z_top::Float64` — model lid [m].
- `num_cells_k::Int` — vertical B-spline cells.
- `max_ring_points::Int` — RLR only (refused elsewhere): the CAP on the azimuthal points of a ring (Springsteel `max_ring_points`). `0` (default) = the present rule, ring i (global index from the axis) has `N = 4 + 4i` points and carries the wavenumbers `k ≤ i`. A cap `N_cap` (a multiple of 4, at least 8) gives ring i `N = min(4 + 4i, N_cap)` points and `k ≤ N/4 - 1` (the cubic-dealiased bound the present rule keeps): beyond the cap radius (ring `N_cap/4 - 1`) every ring has `N_cap` points and carries `k ≤ N_cap/4 - 1`. The spectral array keeps its shape (the wavenumbers above a ring's capacity hold zeros). Nests: every patch caps its OWN global ring index (`patchOffsetL` counts that patch's cells), so at 2:1 the cap radius of the finer patch is half the coarser one's. Written only when set.
- `capped_ring_layout::Symbol` — RLR with a cap only (refused without one): where the first point of each capped ring sits (Springsteel `capped_ring_layout`): `cell_stagger` (default; the three rings of a radial spline cell aligned, alternate cells half a sector apart), `aligned` (every capped ring on the same azimuths) or `ring_stagger` (the present rule's half-spacing advance per ring). Written only when `max_ring_points` is set.
- `max_wavenumber::Int` — RLR only (refused elsewhere): the highest azimuthal wavenumber any ring carries (Springsteel `max_wavenumber`, every slot); `-1` (default) = each ring's own capacity (the ragged truncation every RLR run carried). Written only when set.
"""
Base.@kwdef struct GridSection <: AbstractConfigSection
    geometry::String = "RiRk"
    boundaries::Vector{Float64} = [0.0, 300.0e3]
    num_cells::Vector{Int} = [50]
    boundaries_j::Vector{Float64} = Float64[]
    num_cells_j::Vector{Int} = Int[]
    z_top::Float64 = 25.0e3
    num_cells_k::Int = 50
    max_ring_points::Int = 0
    capped_ring_layout::Symbol = :cell_stagger
    max_wavenumber::Int = -1
end

"""
    LateralZoneSection

`[boundary_conditions.lateral_zone]` — an absorbing layer beside the lateral boundary, in which the flow relaxes toward the state the run started from, so that gravity waves leaving the interior do not return (src/lateral_zone.jl). ABSENT by default: without the table the model is bitwise the one without it, and nothing is written to the canonical config. With `lateral = "walls"` a zone at each wall; with `lateral = "periodic"` one zone of twice the width straddling the seam. On the box (RRR) the zone is at all four faces, and the masks of the two axes combine as `1 - (1 - S_x)(1 - S_y)`. The rate is `sin^2(pi q/2)/timescale`, q the depth into the zone (0 at its inner edge, 1 at the boundary); each zone column relaxes u, v and the potential temperature (a heating at fixed densities) toward its OWN initial state and w toward zero. The dry density is not relaxed. The initial state is captured once at the start and carried by every checkpoint; a restart needs a checkpoint written with the zone on. The energy and water the zone puts in or takes out are the census's `lateral_zone` rows. x-z slice and box, single patch: refused on the cylinders and in nests. A hydrostatic wave of phase speed c is absorbed on its way in and out by the factor exp(-width/(c timescale)).

- `width::Float64` — width of the zone at each end of an axis [m]; less than half the domain (in y too on the box).
- `timescale::Float64` — relaxation time at the boundary [s]; at least 2.8 time steps.
- `water::Symbol` — what is done with the water in the zone: `none` (the default), `vapor` (relaxed toward its initial value at the same rate) or `all` (the vapor, and an exponential sink of every condensate moment, `q <- q exp(-sigma dt)`, sigma the local rate, which keeps the ratios of a species' moments; needs the FV/DG condensate). A periodic boundary requires `all`: what is not removed in the zone re-enters. The water and its energy are booked in the domain census.
"""
Base.@kwdef struct LateralZoneSection <: AbstractConfigSection
    width::Float64 = 40.0e3
    timescale::Float64 = 100.0
    water::Symbol = :none
end

"""
    BoundaryConditionsSection

`[boundary_conditions]` — the boundary condition of every prognostic variable, set by four family rules plus per-variable overrides. The resolved per-variable table is written to `<output.dir>/boundary_conditions.toml` and printed at startup.

- `lateral::Symbol` — `walls` or `periodic` (XZ and RRR). XZ walls are FREE-SLIP: every variable Neumann (zero gradient) on both sides, `w` included, except `u` Dirichlet (zero). RRR (the 3-D box): `lateral` governs all four faces; walls are FREE-SLIP = `u` Dirichlet on the x faces (`inner`/`outer`) and `v` Dirichlet on the y faces (`down`/`up`), `w` and every other variable Neumann (w held on both face pairs makes the box edges unstable at ts 0.5 s); periodic = all four faces. Cylindrical sets (always walls): axis = Neumann except `u`, `v` Dirichlet; outer wall = Neumann except `u` Dirichlet (`v` and `w` are Neumann there). periodic: `PeriodicBC` on every variable. Nest interfaces are set by the nesting, not here.
- `vertical_scalars::Symbol` — GROUND BC of every variable except `w` (always Dirichlet zero) and the sedimenting slots (always natural at the ground): `d2` second derivative zero, `natural` unconstrained, `neumann` zero gradient, `r1t1x` = `d2` except `rho_d`, `E_t`, `Q_ss` Neumann and `p` the rigid-wall pressure condition (`dp'/dz = -g rho_t'`, rho_t' the derived total, installed before every fit). Natural by default: a surface layer is logarithmic, and `d2` forces the velocity and scalar gradients constant there. The whole family must share one condition (freeing `p` or `rho_t` alone blows up); with all of it natural the resting-column SI ceiling is 0.875-0.9375 s (0.9375-1.0 s under `d2`) and the 12 h no-physics TC hold is indistinguishable from `d2` (1.78% vs 1.73% of the deficit filled). Never `neumann`: on `p` at the ground it drains the pressure field.
- `vertical_scalars_lid::Symbol` — LID BC of the same family (every variable except `w`, always Dirichlet zero), same values as `vertical_scalars`. Natural by default: `d2` at a rigid lid over-constrains the perturbation fields and drifts warm over days (multi-day 2D RCE: lid T anomaly 0.5 K at 48 h, crash at 277 h; restarted with a natural lid the anomaly decays). Clean at ts = 0.75 s on the RCE case; ts = 1.0 s showed a transient adjustment that `d2` did not.
- `sedimentation_lid::Symbol` — lid BC of the sedimenting slots (rain, two-moment rain number, the twelve ice slots): `natural` (unconstrained) or `wall` (left on `vertical_scalars_lid`). Only the slot VALUES: on a B-spline vertical every sedimentation FLUX is fitted with a zero-flux lid either way, so no hydrometeor enters through the top.
- `override::Dict{String,Dict{String,String}}` — expert per-variable overrides applied after the family rules: `{<variable> = {<side> = <bc>}}` with side `inner`/`outer`/`bottom`/`top` (plus `down`/`up`, the y = jMin / jMax faces, on RRR only) and bc `natural`, `dirichlet`, `neumann`, `second_derivative`, `periodic` or `r1t1x`; `inner`/`outer` act on the domain's own edges (a nest interface is always the nesting's), refused under periodic.
- `lateral_zone::Union{Nothing,LateralZoneSection}` — `[boundary_conditions.lateral_zone]`: the opt-in absorbing layer beside the lateral boundary (below); absent (the default) = none.
"""
Base.@kwdef struct BoundaryConditionsSection <: AbstractConfigSection
    lateral::Symbol = :periodic
    vertical_scalars::Symbol = :natural
    vertical_scalars_lid::Symbol = :natural
    sedimentation_lid::Symbol = :natural
    override::Dict{String,Dict{String,String}} = Dict{String,Dict{String,String}}()
    lateral_zone::Union{Nothing,LateralZoneSection} = nothing
end

"""
    TimestepSection

`[timestep]` — the time step of every patch.

- `ts::Float64` — root (coarsest) patch time step [s].
- `ts_per_patch::Vector{Float64}` — per-patch steps [s]; empty = every patch at `ts`.
- `scale::Float64` — multiplies `ts` and every `ts_per_patch` entry.
"""
Base.@kwdef struct TimestepSection <: AbstractConfigSection
    ts::Float64 = 0.5
    ts_per_patch::Vector{Float64} = Float64[]
    scale::Float64 = 1.0
end

"""
    EntrainingPlumeSounding

`[reference_state.entraining_plume]` — an analytic tropical sounding from a zero-buoyancy entraining plume (`plume_sounding`, src/plume_sounding.jl): the temperature is the environment at which an entraining plume (Singh & O'Gorman 2013, GRL, SI eqs. 1-2) is neutrally buoyant, the relative humidity above the cloud base is the zero-buoyancy RCE value of Romps (2014) (Romps 2021, JAS, eq. A33). CAPE is finite and rises with the entrainment rate. Read only when `reference_state.source = "entraining_plume"`; written only then.

- `surface_pressure::Float64` — surface pressure [Pa] (default: the Dunion moist-tropical sounding's 1014.8 hPa).
- `surface_temperature::Float64` — surface AIR temperature [K]; 300.0 K sits 2.65 K below the default `environment.sst` (302.65 K), as the Dunion sounding's 300.06 K does.
- `surface_relative_humidity::Float64` — relative humidity (over liquid) of the well-mixed boundary layer at the surface; 0.83 is the Dunion sounding's surface value (its lifting condensation level is then ~400 m).
- `boundary_layer_depth::Float64` — depth of the well-mixed (constant moist static energy and water) boundary layer [m]; must lie below the lifting condensation level of the surface air (an error otherwise), so the reference state is nowhere saturated. Specifying it does not change the cloud base: that is the surface air's lifting condensation level.
- `entrainment_profile::Symbol` — `constant` (ε = `entrainment_rate`, Romps 2014) or `inverse_height` (ε = `entrainment_coefficient`/z, Singh & O'Gorman 2013 §3.1); zero below the cloud base in both.
- `entrainment_rate::Float64` — fractional entrainment rate ε [1/m] for `entrainment_profile = "constant"`. CAPE is close to linear in ε: with the other defaults 0.05/0.1/0.2 km⁻¹ give a surface-parcel pseudo-adiabatic CAPE of about 590/1180/2370 J/kg (the Dunion hum90 sounding: ~2460) and ε → 0 gives the moist adiabat (CAPE → 0). The default is calibrated to that CAPE, not taken from a paper.
- `entrainment_coefficient::Float64` — ε̂ (dimensionless) for `entrainment_profile = "inverse_height"`; Singh & O'Gorman use 0.75 with fallout.
- `detrainment_rate::Float64` — fractional detrainment rate δ [1/m] in the Romps relative humidity (constant with height; δ mostly sets the RH, ε mostly sets the CAPE). 0.75 km⁻¹ gives RH ≈ 0.82/0.75/0.63/0.49 at 2/5/8/11 km, close to the Dunion sounding's 0.91/0.77/0.47/0.38.
- `fallout::Symbol` — `pseudo` (all condensate falls out of the plume, Singh & O'Gorman's default) or `reversible`.
- `transition_depth::Float64` — depth above the boundary layer over which the relative humidity blends linearly from its mixed-layer-top value to the Romps value [m].
- `tropopause_temperature::Float64` — the environment becomes isothermal at this temperature (vapor mixing ratio held at its tropopause value) [K]; 198 K is the Dunion sounding's 16.6 km cold point (198.7 K). The plume reaches it lower, at ~14.8 km with the defaults: below 12 km its environment is 3-5 K warmer than Dunion's, above that it cools faster.
- `ice_saturation_cap::Float64` — upper bound on the environmental relative humidity over ICE below 273.15 K (1 = never ice-supersaturated, so the initial state cannot nucleate ice).
"""
Base.@kwdef struct EntrainingPlumeSounding <: AbstractConfigSection
    surface_pressure::Float64 = 101480.0
    surface_temperature::Float64 = 300.0
    surface_relative_humidity::Float64 = 0.83
    boundary_layer_depth::Float64 = 300.0
    entrainment_profile::Symbol = :constant
    entrainment_rate::Float64 = 0.1e-3
    entrainment_coefficient::Float64 = 0.75
    detrainment_rate::Float64 = 0.75e-3
    fallout::Symbol = :pseudo
    transition_depth::Float64 = 1000.0
    tropopause_temperature::Float64 = 198.0
    ice_saturation_cap::Float64 = 1.0
end

"""
    ReferenceStateSection

`[reference_state]` — the sounding and the reference-state construction.

- `source::Symbol` — where the sounding comes from: `file` (the `sounding` file) or `entraining_plume` (generated from `[reference_state.entraining_plume]` and written to `<output.dir>/entraining_plume.ref`, which a case can then pin as its `sounding`; `julia --project=. tools/write_plume_sounding.jl OUT.ref [field=value ...]` writes one directly). Written only when not `file`, so every file-sourced config keeps its canonical text.
- `sounding::String` — Dunion-format sounding; `@scythe/` = package root; absolute in the struct.
- `exact::Bool` — pre-balance the reference state on the model grid (`:exact_reference_state`).
- `consistent_qss::Bool` — reference `Q_ss` consistent with the discrete retrieval (`:consistent_qss_reference`).
- `hydrostatic::Bool` — discretely hydrostatic reference (`:hydrostatic_reference`).
- `entraining_plume::EntrainingPlumeSounding` — parameters for `source = "entraining_plume"`.
"""
Base.@kwdef struct ReferenceStateSection <: AbstractConfigSection
    source::Symbol = :file
    sounding::String = "@scythe/benchmarks/reference_data/o01_rainfall/dunion_MT_hum90.ref"
    exact::Bool = true
    consistent_qss::Bool = true
    hydrostatic::Bool = true
    entraining_plume::EntrainingPlumeSounding = EntrainingPlumeSounding()
end

"""
    VortexIC

`[initial_conditions.balanced_vortex]` — the balanced axisymmetric vortex (`balanced_vortex_native!`).

- `profile::Symbol` — tangential-wind profile: `re87` (Rotunno & Emanuel 1987) or `rankine`.
- `v_m::Float64` — maximum tangential wind [m/s].
- `r_m::Float64` — radius of maximum wind [m].
- `r_0::Float64` — outer radius where the wind vanishes [m].
- `v_top::Float64` — height at which the wind has decayed to zero [m].
- `z_barotropic::Float64` — depth of the barotropic (height-invariant) layer [m].
- `rh_core::Float64` — relative humidity in the moist core.
- `rh_bl::Float64` — relative humidity in the boundary layer.
- `z_bl::Float64` — boundary-layer depth for `rh_bl` [m].
- `r_moist::Float64` — radius of the moist core [m].
- `z_moist::Float64` — depth of the moist core [m].
- `rh_max::Float64` — relative-humidity cap.
- `moist_profile::Symbol` — moist-core weighting: `vortex` (surface wind) or `gaussian`.
"""
Base.@kwdef struct VortexIC <: AbstractConfigSection
    profile::Symbol = :re87
    v_m::Float64 = 15.0
    r_m::Float64 = 82.5e3
    r_0::Float64 = 800.0e3
    v_top::Float64 = 15.0e3
    z_barotropic::Float64 = 0.0
    rh_core::Float64 = 0.95
    rh_bl::Float64 = 0.90
    z_bl::Float64 = 1.5e3
    r_moist::Float64 = 150.0e3
    z_moist::Float64 = 10.0e3
    rh_max::Float64 = 0.98
    moist_profile::Symbol = :vortex
end

"""
    NoiseIC

`[initial_conditions.temperature_noise]` — seeded, RH-preserving low-level noise (`moist_temperature_noise_mc!`).

- `z_max::Float64` — top of the perturbed layer [m].
- `dT_max::Float64` — noise amplitude [K].
- `seed::Int` — RNG seed.
"""
Base.@kwdef struct NoiseIC <: AbstractConfigSection
    z_max::Float64 = 1000.0
    dT_max::Float64 = 0.1
    seed::Int = 2026
end

"""
    BubbleIC

`[initial_conditions.temperature_bubble]` — a warm ellipsoidal bubble (`moist_temperature_bubble_mc!`).

- `xc::Float64` — bubble centre, horizontal [m].
- `yc::Union{Nothing,Float64}` — RRR only (required there with this method, refused elsewhere): bubble centre in y [m]; the bubble is then round in the horizontal (`xr` in both x and y). Unset = the 2-D bubble. Written only when set.
- `xr::Float64` — horizontal radius [m].
- `zc::Float64` — bubble centre, vertical [m].
- `zr::Float64` — vertical radius [m].
- `dT_max::Float64` — peak temperature perturbation [K].
"""
Base.@kwdef struct BubbleIC <: AbstractConfigSection
    xc::Float64 = 150.0e3
    yc::Union{Nothing,Float64} = nothing
    xr::Float64 = 30.0e3
    zc::Float64 = 500.0
    zr::Float64 = 3000.0
    dT_max::Float64 = 3.0
end

"""
    FileIC

`[initial_conditions.file]` — initial conditions read from files.

- `paths::Vector{String}` — one per patch, `.csv` or `.jld2`; relative to the file that set them; absolute in the struct.
"""
Base.@kwdef struct FileIC <: AbstractConfigSection
    paths::Vector{String} = String[]
end

"""
    InitialConditions

`[initial_conditions]` — which initial condition, and the parameters of all four.
All four sub-tables are always held so a later file or `--set` can switch `method`; only the active
one is written back by `write_config`.

- `method::Symbol` — `balanced_vortex`, `temperature_noise`, `temperature_bubble` or `file`.
- `balanced_vortex::VortexIC` — parameters for `method = balanced_vortex`.
- `temperature_noise::NoiseIC` — parameters for `method = temperature_noise`.
- `temperature_bubble::BubbleIC` — parameters for `method = temperature_bubble`.
- `file::FileIC` — parameters for `method = file`.
"""
Base.@kwdef struct InitialConditions <: AbstractConfigSection
    method::Symbol = :temperature_noise
    balanced_vortex::VortexIC = VortexIC()
    temperature_noise::NoiseIC = NoiseIC()
    temperature_bubble::BubbleIC = BubbleIC()
    file::FileIC = FileIC()
end

"""
    Environment

`[environment]` — the fixed external environment.

- `f_latitude::Float64` — latitude of the f-plane [deg]; `f = 2Ω sin φ` is computed at build.
- `sst::Float64` — sea-surface temperature [K].
"""
Base.@kwdef struct Environment <: AbstractConfigSection
    f_latitude::Float64 = 15.0
    sst::Float64 = 302.65
end

"""
    Microphysics

`[physics.microphysics]` — warm rain, ice and the water control variables.

- `ice::Symbol` — ice microphysics: `ishmael` or `none`.
- `rain_moments::Int` — 1 or 2; 0 = auto (2 under ice, else 1), resolved at build.
- `precipitation::Bool` — rain production and sedimentation.
- `condensation::Bool` — phase change (QSS condensation and the ice transfers).
- `condensate_transform::Symbol` — cloud-slot control variable: `auto`, `none`, `bhyp`, `bhyp_smooth`. `auto` (default since v2.0.0) follows the condensate transport (`numerics.water_transport`): `none` under FV/DG, where the slot IS the density, `bhyp` under the spline.
- `rain_transform::Symbol` — rain-slot control variable: `auto`, `none`, `bhyp`, `bhyp_smooth`. `auto` (default since v2.0.0) follows the condensate transport (`numerics.water_transport`): `none` under FV/DG, where the slot IS the density, `bhyp` under the spline.
- `rain_number_transform::Symbol` — rain-number-slot control variable (two-moment rain): `auto`, `none`, `bhyp`, `bhyp_smooth`. `auto` (default since v2.0.0) follows the condensate transport (`numerics.water_transport`): `none` under FV/DG, where the slot IS the density, `bhyp` under the spline.
- `ice_transform::Symbol` — control variable of the twelve ice slots: `auto`, `none`, `bhyp`, `bhyp_smooth`. `auto` (default since v2.0.0) follows the condensate transport (`numerics.water_transport`): `none` under FV/DG, where the slot IS the density, `bhyp` under the spline.
- `vapor_transform::Symbol` — prognostic-vapor-slot control variable: `bhyp` (default since Stage 1 of the rho_t retirement: the slot is `nu_v' = bhyp(rho_v) - bhyp(rho_vbar)` and every reader sees `ahyp(nu_v) >= 0`) or `none` (the density perturbation).
- `condensate_mu::Float64` — bhyp width for cloud [kg/m³].
- `rain_mu::Float64` — bhyp width for rain [kg/m³].
- `vapor_mu::Float64` — bhyp width for the vapor [kg/m³]; must be <= 1e-2 of the driest reference vapor.
- `N_0::Float64` — rain DSD intercept [m⁻⁴].
- `N_r::Float64` — single-moment rain number parameter.
- `tau_qss::Float64` — QSS relaxation timescale [s].
- `ice_freezing_crystal_mass::Float64` — homogeneous-freezing crystal mass [kg]: a frozen cloud
  droplet becomes one crystal of its own mass, never lighter than this (`physical_params[:ice_freezing_crystal_mass]`,
  `ice_freezing_crystal_mass`). `0` (default) = the reader's floor crystal `ISHMAEL_M_FLOOR`
  (3.70e-12 kg), not written; a value below the floor is refused.
- `ice_prandtl_cp::Bool` — ISHMAEL heat ventilation: form the Prandtl number as `mu c_p / k_a` (about 0.72; moist-air `c_p`) instead of the original scheme's `mu / (rho_a k_a)` (no heat capacity, about 9e-4), which holds the heat ventilation coefficient near 1.4-1.8 where the same fit gives 6-10. Changes the melting rate's conduction term and the wet-growth limit of riming. `true` (default: a correction of the original scheme); `false` is the original scheme bit for bit (`options[:ice_prandtl_cp]`, written only when off). A bitwise restart under the other value is refused.
- `ice_melt_capacitance::Bool` — ISHMAEL melting geometry: the size factor of the melting rate is `4 pi n C` on the distribution-mean capacitance the deposition rate uses (Lamb & Verlinde Eq. 8.85), instead of the original scheme's `2 pi n nu max(a_n, c_n)` (half of it for spheres). `true` (default: a correction of the original scheme); `false` is the original scheme bit for bit (`options[:ice_melt_capacitance]`, written only when off). A bitwise restart under the other value is refused.
- `fallout_heating::Symbol` — the heat of the condensate falling relative to the air, `-sum_k F_k d/dz(C_k T + g z + v^2/2)` with `F_k` the upward-positive sedimentation flux (`options[:fallout_heating]`, src/fallout_heating.jl): the falling water is warmed by the air it falls through (a cooling of the air) and the work of its weight against the drag is dissipated (a heating). It enters `p` and `Q_ss`; `E_t` has always carried it. `auto` (DEFAULT): on wherever the condensate is on the FV/DG transport, off on spline water; `on`: refused on spline water; `off`: the model without the term, bit for bit. A restart from a checkpoint written with the other setting is allowed and logged.
"""
Base.@kwdef struct Microphysics <: AbstractConfigSection
    ice::Symbol = :ishmael
    rain_moments::Int = 0
    precipitation::Bool = true
    condensation::Bool = true
    condensate_transform::Symbol = :auto
    rain_transform::Symbol = :auto
    rain_number_transform::Symbol = :auto
    ice_transform::Symbol = :auto
    vapor_transform::Symbol = :bhyp
    condensate_mu::Float64 = 1.0e-7
    rain_mu::Float64 = 1.0e-7
    vapor_mu::Float64 = 1.0e-9
    N_0::Float64 = 8.0e6
    N_r::Float64 = 1.0e-3
    tau_qss::Float64 = 10.0
    ice_freezing_crystal_mass::Float64 = 0.0
    ice_prandtl_cp::Bool = ICE_PRANDTL_CP_DEFAULT
    ice_melt_capacitance::Bool = ICE_MELT_CAPACITANCE_DEFAULT
    fallout_heating::Symbol = :auto
end

"""
    BoundaryLayer

`[physics.boundary_layer]` — vertical mixing and the surface layer underneath it.

- `scheme::Symbol` — `mynn`, `louis` or `none`.
- `mynn_interval::Float64` — MYNN call cadence [s]; must be ≥ the patch time step.
- `mynn_edmf::Bool` — MYNN eddy-diffusivity mass flux (becomes `:mynn_edmf` 0/1 at build).
- `mynn_fidelity::String` — `scythe`, `fortran`, or a comma list of deviations (`parse_mynn_fidelity`).
- `mynn_init::Symbol` — TKE initialisation: `taper` or `zero`.
- `K_max::Float64` — counted safety cap on the MYNN exchange coefficient [m²/s]; `inf` = none.
- `l_inf::Float64` — Louis asymptotic mixing length [m] (louis only).
- `tke_transform::Symbol` — the MYNN TKE slot's control variable (read under `scheme = "mynn"` only): `bhyp` (default since the 2026-10 close-out, Stream D: the slot is `nu_e = bhyp(rho_e)`, renamed, every reader sees `ahyp(nu_e) >= 0`; the measured density slot rang negative at 70-90 % of the points above the mixing top) or `none` (the density `rho_e`, the library default).
- `tke_mu::Float64` — bhyp width for the TKE [J/m³]; refused above 1e-2 of the closure floor `rho_t QKEMIN/2` below 6 km.
- `heat_flux_form::Symbol` — the vertical eddy heat flux of both closures (MYNN and Louis; `bl_heat_flux_form` in src/mc_boundary_layer.jl): `fixed_composition` (the default since 2026-12-09: `rho_d T K (dz s_t - sum_k s_hat_k dz q_k)'` = `K (rho_d C_vt dz T - (p/rho_d) dz rho_d)` less the reference's: zero for a vapor or cloud gradient at uniform T and rho_d, the dry leg in the dry limit; the latent energy of the mixed water moves only with the water legs' `e_k`) or `total_entropy` (the form built since S5 and the default until 2026-12-09, bitwise the old model: `rho_d T K dz(s_t')` on the TOTAL moist entropy, which also carries `T s_hat_k` per kilogram of every water species mixed, the energy the water legs already carry with `e_k`: about 2.7e6 J per kg of vapor at 300 K, a redistribution inside the column). A bitwise restart refuses an archive written under the other form. With `mynn_edmf = true` the plume heat flux takes the same form: the total-entropy excess `rho_d T Sigma_aw (s_t,up - s_t)` (at equal rho_d), or the plume's excess at its own composition and the environment's pressure (where MYNN's plumes are) `rho_d T Sigma_aw (C_pt,up ln(T_up/T) + R_m,up ln(R_m,up/R_m))`: dry, MYNN's own theta flux; R_v T per kg of plume vapour, not its latent energy.
"""
Base.@kwdef struct BoundaryLayer <: AbstractConfigSection
    scheme::Symbol = :mynn
    mynn_interval::Float64 = 20.0
    mynn_edmf::Bool = false
    mynn_fidelity::String = "scythe"
    mynn_init::Symbol = :taper
    K_max::Float64 = Inf
    l_inf::Float64 = 80.0
    tke_transform::Symbol = :bhyp
    tke_mu::Float64 = 1.0e-7
    heat_flux_form::Symbol = :fixed_composition
end

"""
    Surface

`[physics.surface]` — air–sea exchange.

- `fluxes::Bool` — surface momentum, heat and moisture fluxes.
- `roughness::Symbol` — neutral roughness model: `komori`, `gfdl_v7` or `charnock` (`SFC_Z0_MODES`).
- `stability::Bool` — Monin–Obukhov stability correction of the exchange coefficients.
- `Cd::Float64` — drag coefficient; negative = Komori wind-dependent drag.
- `Ck::Float64` — enthalpy/moisture exchange coefficient (when not stability-derived).
- `U_min::Float64` — gustiness floor on the surface wind speed [m/s].
"""
Base.@kwdef struct Surface <: AbstractConfigSection
    fluxes::Bool = true
    roughness::Symbol = :komori
    stability::Bool = true
    Cd::Float64 = -1.0
    Ck::Float64 = 1.0e-3
    U_min::Float64 = 2.0
end

"""
    Radiation

`[physics.radiation]` — radiative transfer.

- `scheme::Symbol` — `rrtmgp`, `prescribed` or `none` (`RADIATION_SCHEMES`).
- `method::Symbol` — `gray`, `clearsky`, `allsky` or `allsky_clear` (`RADIATION_METHODS`).
- `solar::Symbol` — shortwave forcing: `none`, `fixed` or `diurnal` (`RADIATION_SOLAR_MODES`).
- `forcing::Symbol` — `full` or `anomaly` (horizontal mean removed) (`RADIATION_FORCINGS`).
- `interval::Float64` — radiation call cadence [s].
- `z_max::Float64` — top of the radiative heating taper [m]; 0 = `physics.sponge.z_damp`, resolved at build.
- `latitude::Float64` — latitude for the solar geometry [deg].
- `start_doy::Float64` — day of year at t = 0.
- `start_hour::Float64` — UTC hour at t = 0 (advanced per segment by the driver).
- `albedo::Float64` — surface albedo.
- `emissivity::Float64` — surface emissivity.
"""
Base.@kwdef struct Radiation <: AbstractConfigSection
    scheme::Symbol = :rrtmgp
    method::Symbol = :allsky
    solar::Symbol = :diurnal
    forcing::Symbol = :full
    interval::Float64 = 300.0
    z_max::Float64 = 0.0
    latitude::Float64 = 20.0
    start_doy::Float64 = 240.0
    start_hour::Float64 = 0.0
    albedo::Float64 = 0.06
    emissivity::Float64 = 0.98
end

"""
    HorizontalMixing

`[physics.horizontal_mixing]` — HORIZONTAL eddy mixing only; vertical mixing belongs to `boundary_layer`.

- `scheme::Symbol` — `smagorinsky` (horizontal-plane strain, every geometry), `constant` or `none`. The momentum: Smagorinsky and constant K on XZ/axisym/RRR/RLR are the density-weighted weak form (momentum and the cylinders' angular momentum conserved; the kinetic energy it removes heats p and Q_ss, E_t untouched; on RLR the deviatoric stress 2ρK D, whose wavenumber-0 radial row differs from the axisymmetric set's by −(ρK)_r u/r); on the Chebyshev `RZ` vertical the same weak form, the vertical projection the Chebyshev transform (mass and E_t conserved per level, the density-weighted sums to the vertical filter).
- `Ls::Float64` — Smagorinsky length scale [m]; 0 (the default) = `C_s` × each patch's horizontal cell width, on any geometry; > 0 = that absolute length, the same on every patch.
- `C_s::Float64` — Smagorinsky constant; read ONLY when `Ls = 0`, then the length scale is `C_s·Δx` per patch (Δx = that patch's i-cell width; `√(Δx·Δy)` on RRR).
- `K_min::Float64` — Smagorinsky viscosity floor [m²/s].
- `K::Float64` — constant momentum viscosity [m²/s] (`constant` only).
- `heat::Bool` — also mix entropy/heat with K/Pr_t (Smagorinsky and constant K on every geometry, XZ/axisym (RiRk and the Chebyshev RZ)/RRR/RLR: the weak-form fixed-composition entropy flux, energy conserving).
- `water::Bool` — also mix every water species with K/Sc_t: total water, vapor, cloud, rain (+ number) and, with ice, every ice mass and moment, all with the one K (Smagorinsky and constant K on XZ/axisym (RiRk and RZ)/RRR/RLR: weak form, its energy carried into E_t and p).
- `Pr_t::Float64` — turbulent Prandtl number.
- `Sc_t::Float64` — turbulent Schmidt number.

THE LENGTH SCALE RULE is one rule on every geometry: `Ls > 0` is an absolute length used
unchanged on every patch (and `C_s` is not read); `Ls = 0` makes it `C_s·Δx`, with Δx the
patch's own horizontal cell width `(iMax − iMin)/num_cells_i` (the same Δx the MYNN
scale-aware taper uses; on the RRR box, whose horizontal cell has two sides, `√(Δx·Δy)`), so it
refines with a nest. The default is `Ls = 0`: the grid-scaled
length is the closure's own definition and the only one that is resolution-general, so every
geometry gets it unless a configuration says otherwise. Every shipped case runs it, the
axisymmetric TC included: `simulations/tc_axisym/scythe_config.toml` sets no `Ls`, so each of its
nests takes `C_s·Δx` of its own cells (C_s 0.2 by default; the absolute `Ls = 500` m the TC was
first tuned with was retired in 2026-12). A configuration that wants an absolute length must set
`Ls > 0` itself.

The stress: the horizontal momentum mixing is the divergence of the deviatoric `τ = 2ρK D` on every
geometry (`D` the traceless horizontal strain rate; on the XZ slice that is `ρK ∂u/∂x`; on RRR since
2026-12-24, a density-weighted Laplacian before), `w` mixing as a scalar, and the kinetic energy
removed heats the air at fixed total energy (src/horizontal_mixing_weak.jl).

What "strain" means: the HORIZONTAL-PLANE deformation only, `K = max(L² √(2 S_ij S_ij), K_min)`
over i, j in the horizontal plane. On the cylinders `S_rr = ∂u/∂r`, `S_λλ = (1/r)∂v/∂λ + u/r`,
`S_rλ`; on the RRR box `S_xx = ∂u/∂x`, `S_yy = ∂v/∂y`, `S_xy`; on the XZ slice the plane has one direction and the one component is `S_xx = ∂u/∂x`,
so `K = max(L² √2 |∂u/∂x|, K_min)`. `∂w/∂x` and `∂u/∂z` are vertical shear and belong to the
boundary-layer scheme; `∂w/∂z` is `−∂u/∂x` by continuity and would count the same
deformation twice.
"""
Base.@kwdef struct HorizontalMixing <: AbstractConfigSection
    scheme::Symbol = :none
    Ls::Float64 = 0.0
    C_s::Float64 = 0.2
    K_min::Float64 = 25.0
    K::Float64 = 0.0
    heat::Bool = true
    water::Bool = false
    Pr_t::Float64 = 1.0
    Sc_t::Float64 = 1.0
end

"""
    Sponge

`[physics.sponge]` — the Durran & Klemp (1983) Rayleigh sponge.

- `alpha::Float64` — damping coefficient [s⁻¹].
- `z_damp::Float64` — bottom of the sponge [m].
- `wind_target::Symbol` — what the horizontal wind relaxes toward (`options[:sponge_wind_target]`, src/sponge_wind.jl): `zero` (DEFAULT, not written to the canonical config; bitwise the model without the key) or `initial`, the horizontal mean of the run's initial u and v at each level, captured once at the start and carried by every checkpoint. For a sheared environment, whose wind the `zero` sponge removes above `z_damp`; w relaxes to zero under both. The work the sponge does on the target wind is the census's `sponge_wind_forcing`, part of its `sponge` row. x-z slice and RRR box only: refused on the cylindrical sets, where the ring mean is the vortex. A restart needs a checkpoint written with `initial`.
"""
Base.@kwdef struct Sponge <: AbstractConfigSection
    alpha::Float64 = 0.02
    z_damp::Float64 = 17.0e3
    wind_target::Symbol = :zero
end

"""
    Physics

`[physics]` — container for the physics sections (TOML `[physics.<section>]`).

- `microphysics::Microphysics` — warm rain, ice, water transforms.
- `boundary_layer::BoundaryLayer` — vertical mixing scheme.
- `surface::Surface` — air–sea fluxes.
- `radiation::Radiation` — radiative transfer.
- `horizontal_mixing::HorizontalMixing` — horizontal eddy mixing.
- `sponge::Sponge` — upper-level Rayleigh damping.
"""
Base.@kwdef struct Physics <: AbstractConfigSection
    microphysics::Microphysics = Microphysics()
    boundary_layer::BoundaryLayer = BoundaryLayer()
    surface::Surface = Surface()
    radiation::Radiation = Radiation()
    horizontal_mixing::HorizontalMixing = HorizontalMixing()
    sponge::Sponge = Sponge()
end

"""
    Numerics

`[numerics]` — solver choices; leave alone unless you know why (boundary conditions live in `[boundary_conditions]`).

- `positivity::Symbol` — `auto` (untransformed rain on k, plus i with walls) or `off`.
- `state_dependent_si::Bool` — vertical SI coefficients from the current column state.
- `exact_si::Bool` — exact coupled SI solve; incompatible with `state_dependent_si`.
- `horizontal_semiimplicit::Bool` — horizontal semi-implicit acoustic terms (XZ RiRk only).
- `wall_bc_tau::Float64` — relaxation timescale [s] of the `p` lid/ground condition under `boundary_conditions.vertical_scalars` or `vertical_scalars_lid` = `r1t1x`; `inf` = none.
- `l_q::Float64` — B-spline spectral filter length, every variable, every direction not overridden below; in cell widths. Default 1.75, held PER UNIT TIME at `l_q_reference_ts = 1.0` s (the filter-defaults flip, 2026-12; applied `l_q = 1.75 (ts/1 s)^(1/6)` on each patch). `l_q = 2.0` with `l_q_reference_ts = 0` ("off") is the filter before the flip, bitwise.
- `l_q_horizontal::Float64` — filter length of the horizontal B-spline (x / r); 0 = inherit `l_q`.
- `l_q_vertical::Float64` — filter length of the vertical B-spline (z); 0 = inherit `l_q`; refused on `RZ` (Chebyshev vertical).
- `l_q_slot::Dict{String,Float64}` — EXPERIMENT switch (2026-11-21, the n_r = 0 diagnosis): per-slot filter lengths for the NUMBER and HABIT moments only — the rain number and the nine ice number/habit slots, by their slot names (`nu_nr`, `nu_ni1`, `nu_ai2`, …; `n_r`, `n_i1`, … untransformed). `<slot> = l` sets that slot's horizontal filter, `<slot>_k = l` its vertical one (`<slot>_j` the RRR second horizontal); an unset direction keeps the run's own value; `0` is a zero filter length (an interpolating fit), not "inherit". Empty (the default) is the grid every run had. Mass, dynamic and thermodynamic slots are refused (the vertical filter is load-bearing for the semi-implicit solve).
- `cfl_interval::Float64` — CFL report cadence [s]; 0 = `output.interval`, resolved at build.
- `si_water_slots::Symbol` — which water slots the acoustic semi-implicit solve slaves to its mass flux (Stage 2 of the rho_t retirement, `src/si_water_slaving.jl`): `auto` (default since v2.0.0: `none` under an FV/DG condensate transport, which carries the full vertical flux of its slots, and `mass` under the spline), `mass` (vapor, cloud, rain and the three ice masses take their vertical acoustic flux implicitly, `dnu_k' = -dtau (c_k phi_z + c_k,z phi)`, so the water moves with the dry air under the one AI2* integrator and `rho_d' + sum alpha_k nu_k'` advances exactly as `rho_t'` does), `all` (`mass` plus the rain number and the nine ice number/habit moments) or `none` (every water species takes its acoustic compression explicitly, as before 2026-10-20). Refused with a mixed vertical wall family across the slaved slots (the `d2`/`r1t1x` families leave the sedimenting slots natural at the ground; `[extra.options] si_water_mixed_walls = true` runs it to measure).
- (`water_anchor` is retired: Stage 4 of the rho_t retirement deleted the prognostic rho_t slot, so the total density every reader takes is always the derived `rho_t = rho_d + sum_k alpha_k nu_k` over the water-mass slots, alpha = 2 transformed / 1 density, against `rho_tbar_w = rho_dbar + sum alpha_k nu_kbar`; a config that sets `numerics.water_anchor` is refused. `physical_params` `Kvdiff_water > 0` is refused.)
- `water_transport::Symbol` — how the condensate is carried (`options[:water_transport]`, src/water_transport_model.jl): `auto` (DEFAULT since v2.0.0, the author's decision of 2026-12-06) resolves at build to `dg_condensate` wherever that transport is implemented -- moist_compressible_XZ or moist_compressible_axisym on RiRk (one patch, or a nest: the condensate crosses the nest interfaces through the nest condensate register, src/water_transport_nest.jl), moist_compressible_RLR on RLR (the ring-wise transport, src/water_transport_rlr.jl; one patch, or a nest through the ring register, src/water_transport_rlr_nest_model.jl), or moist_compressible_RRR on the RRR box (one patch), horizontal water mixing (across the interfaces too) included -- and nothing else in the config is refused with it; otherwise to `spline`, with one printed warning naming every reason (the Chebyshev `RZ` vertical, or an explicitly chosen option the FV/DG path refuses). One RLR patch was the spline water under `auto` until 2026-12-22: a restart from a checkpoint of such a run is refused unless the config says `spline`. The spline water is not for realistic simulations: that fallback is a stopgap. `spline` (every water slot a spline slot with the per-step refit; kept for tests and controls), `fv_condensate` (cloud, rain mass and number and the twelve ice moments carried by sub-cell finite volume with SSP-RK3, the vapor a spline slot), `dg_condensate` (the same with DG-P2 sub-cell fluxes and an a posteriori FV fallback; limiter `:mood_outflow`, ratio reconstruction `:limited`), or the EXPERIMENTAL all-water `fv` / `dg`. An explicit FV/DG request where it is not built is refused. FV/DG needs the FV-carried slots untransformed and unslaved: `physics.microphysics.condensate_transform`, `rain_transform`, `rain_number_transform` and `ice_transform` and `numerics.si_water_slots` at `auto` (they follow the transport) or `none` (and `vapor_transform = none` under `fv`/`dg`); an explicit `bhyp`/`mass` is refused with an explicit FV/DG and makes `auto` fall back to the spline. An explicit value is never overridden, so the config stays the record of what ran.
- `si_constrained_galerkin::Symbol` — the vertical semi-implicit Helmholtz solve (`options[:si_constrained_galerkin]`, src/semiimplicit.jl): `auto` (default since v2.0.0) = ON wherever it applies (a cubic B-spline vertical, i.e. RiRk/RLR/RRR, every patch of a nest; not under `exact_si`), and the old solve without an error where it cannot (`exact_si`, the Chebyshev `RZ` vertical); `on` = the same but refused where it cannot apply; `off` = the old wall-row replacement, bitwise the solve before the option. ON, trial and test functions are taken from the Dirichlet subspace of the spline (both vanish at the walls), so the weak form's dropped boundary term is zero and the eliminated p'-w pair is the Galerkin form of the continuous one. The row replacement kept the rows of the two other basis functions nonzero at each wall without that term, leaving a wall-trapped 2-dz acoustic mode growing at about 0.15 1/s independently of ts, held down only by the vertical l_q >= 1.5 refit (reference/session_2026-11_psd_aerosol/si_wall/RESULTS.txt). A restart refuses a checkpoint written with the other resolved value.
- `wavenumber_cut::Symbol` — OPT-IN axis treatment of the Fourier-azimuth cylinder (`RLR` only; refused on every other geometry): `none` (default, the transform as before) or `ring_zeros` (Springsteel `wavenumber_cut`: each azimuthal wavenumber k's radial spline is constrained to vanish at the inner rings that cannot carry k, so the ring-summed radial flux divergence nearly telescopes). At the model's mubar = 3 it REDUCES the RLR per-step dry-mass residual (cloud-free 6-step probe: 1.25e-11 → 3.7e-13 with 3 wavenumbers, 34x; 2.6e-11 → 3.9e-13 ragged, 66x; test_axis_keys.jl fixture 28x); it is not exact (exact only at mubar = 4). Within the first cells of each k ≥ 3 the spline lags its data. Nested: given to patch 1 only (the axis patch), and refused when patch 1's right edge is an interface (R3X) under the ragged truncation every config RLR run carries.
- `axis_regularity::Bool` — OPT-IN (`RLR` only): `true` replaces the one axis BC per slot with the regularity table at r = 0 per wavenumber (Springsteel `axis_regularity`): `:vector` for the polar wind components `u`, `v` (m = 0 zero value, |m| = 1 zero slope with a free value, |m| ≥ 2 zero value), `:scalar` for every other slot, `w` included (m = 0 zero slope, m = 1 zero value, |m| ≥ 2 zero value and slope). Wavenumber 0 keeps today's axis BCs. Lets a uniform flow cross the axis (the default Dirichlet `u`, `v` on every wavenumber blocks it). Combined with `ring_zeros` the scalar |m| ≥ 2 conditions plus the ring zeros over-constrain the first cell and degrade `w` near the axis. Refuses a `boundary_conditions.override.<var>.inner`.
- `l_q_reference_ts::Float64` — the spline filter defined PER UNIT TIME (`options[:l_q_reference_ts]`, src/config_build.jl `l_q_per_time`): `0` / `"off"` applies every `l_q` per step as given, bitwise the model without the key (the behaviour before the filter-defaults flip; the library default of an absent option key); `T_ref > 0` [s] (default `1.0`) is the time step at which the configured filter lengths hold, and every filter length a patch applies (`l_q`, `l_q_horizontal`, `l_q_vertical`, `l_q_slot`, in every direction) is multiplied by `(ts/T_ref)^(1/6)` with `ts` that patch's own time step (a nest's children their own), so `eps_q = (l_q dx/2pi)^6` per step scales as `ts/T_ref` and the once-per-step refit filters the same amount per unit time at any `ts` (0 stays 0). The scaled values are the grid's: the per-step refit, the load of the initial condition into the model grid, the native-vortex balance, the SI column operators and every basis copied from the patch's take them; fits built with their own `l_q = 0` and the reference-state column (Springsteel's own default filter) are untouched. Logged per patch at start-up; a restart from an archive whose grid applied other filter lengths is allowed and logged.
- `wt_substeps::Union{Int,Symbol}` — FV/DG condensate transport sub-steps (`options[:wt_substeps]`, src/water_transport_model.jl): `"auto"` (default since the filter-defaults flip, 2026-12; see below); `1` one SSP-RK3 step per model step, bitwise the model without the key (the behaviour before the flip; the library default of an absent option key); an integer `m > 1` takes `m` steps of `ts/m` on the step's one dry-air mass flux (the microphysics is not sub-stepped); `"auto"` takes, every step, the smallest `m` whose sub-step outflow Courant number is at or below `wt_substeps_courant` (`m = 1` is the unsplit step, bitwise), logged when it changes, its largest reported in the FV census. Inert (said once) where the water is spline water (an explicit `spline`, or a fallback). On a nest every patch chooses its own `m` (each runs its own transport); the register's books are time integrals, so they hold for any `m`.
- `wt_substeps_max::Int` — the cap on the `auto` sub-steps (default 8); a step that needs more stops with the transport's Courant error.
- `wt_substeps_courant::Float64` — the target sub-step outflow Courant number of `auto`, in (0, 0.5] (default 0.4; 0.5 is the positivity bound every sub-step is held to).
- `nest_mass_refit::Symbol` — OPT-IN mass-constrained refit of nested patches (`options[:nest_mass_refit]`, src/nest_mass_refit.jl): `off` (DEFAULT on every run, bitwise the model without the option), `patch`, `local` or `profile`. (From 2026-12-10 to 2026-12-11 the default was an `auto` that ran `patch` on RiRk nests; reverted by the author's decision: the patch form's per-vertical-block correction accumulates banded local changes, up to ~1 K/h in the inner TC nest, so nothing is on by default until the per-patch target and the correction shape are resolved. `auto` is no longer a value.) The per-step l_q-filtered refit conserves a patch's integral only when its BCs admit the constant; across a nest interface the parent's refit moves mass between its nominal area and the collar the child then overwrites, and the child's R3X pin changes its integral by the trio mismatch (whole nest +5e-4/day dry mass, +2.7e-3/day E_t on the coarse TC, reference/session_2026-11_psd_aerosol/nest_interface_stage0/rootcause/RESULTS.txt). ON, each patch's refit of `rho_d` and `E_t` (the linear conserved slots; the bhyp water slots are not linear in mass and are left alone) is held to the integral of its own end state (per vertical block for `patch`/`local`, summed over the blocks for `profile`): a child over its whole patch, a parent over its nominal area (the collar absorbs the difference and is overwritten next step); all three forms take the whole-nest exchange+refit error to rounding. `patch` corrects along the fit-metric representer of the mass functional (a nearly uniform shift over the patch), one multiplier per vertical block (these alternate in sign between 1-3 km layers and accumulate into banded local changes, up to ~1.2 K/h max in the inner TC nest, nest_interface_stage0/patch_local/RESULTS.txt); `profile` holds the same per-patch target for the patch's 2-D integral (the sum over the blocks) with ONE multiplier per slot per patch along the slot's reference profile (rho_dbar, E_tbar), a near-uniform relative shift of the reference column with no vertical structure of its own (0.13 K/h max in the inner TC nest over the first hour, nest_interface_stage0/patch_target/RESULTS.txt, candidate B; per-block closure, not a conservation law, is given up; refused for a slot without a positive reference profile); `local` corrects each interface's own error (the parent's collar transfer, the child's pin) with the minimum-norm correction confined to the 4 free coefficients next to that interface (11-22 % more interface noise; constrained_refit/RESULTS.txt). Nests only (refused on one patch), RiRk only (RLR refused: not built); `local` is refused for a patch that is a child on both sides. Under `exact_si` the nested child step is not itself conservative at its interface, and the constraint keeps that loss (constrained_refit/RESULTS.txt). Every nest prints its mode at start-up and records it in each patch's NetCDF attributes (`nest_mass_refit`) and checkpoints; a restart from a checkpoint written under another mode (an archive without the key ran off) is allowed and logged: nested restarts are warm, and the constraint carries no state. The collar update stays an overwrite.
- `nest_water_refit::Symbol` — OPT-IN vapor constraint of nested patches (`options[:nest_water_refit]`, src/nest_mass_refit.jl): `off` (DEFAULT, not written to the canonical config; bitwise the model without the option) or `profile`. A BOOKKEEPING constraint, not a cure: the nested water residual is the same interface refit error `nest_mass_refit` removes from `rho_d` and `E_t` (the parent's refit moving vapor between its nominal area and the collar the child then overwrites, and the child's R3X pin), acting on the vapor slot, whose interface structure relative to its integral is ~25x the dry air's (reference/session_2026-11_psd_aerosol/nest_vapor_rootcause/RESULTS.txt, sections 1-2). ON, each patch's refit of the prognostic vapor slot (`nu_v` under the vapor transform, `rho_v` without; the water anchor is linear in it, alpha = 2 / 1) is held to the nominal 2-D integral of its own end state (a child: its whole patch; a parent: its nominal area) with ONE multiplier per patch along the slot's reference profile (`nu_vbar`): the `profile` form of `nest_mass_refit` applied to the vapor, a near-uniform relative shift of the reference vapor column over the patch. It closes the nested water budget to rounding (the storm crossing an x-z interface: 3.6e-3 -> 1.3e-12 over the hour, with no loss of accuracy against a single fine run) by spreading the error made at the border uniformly over the patch (there: -0.2 g/kg at the surface per hour; tiny x-z nest -0.27 g/kg in 10 min); the local excess stays where the border made it. Independent of `nest_mass_refit` (each constrains its own slots; `profile` + `profile` closes dry air, energy and water together). The condensate is not touched: under the FV/DG condensate (the default on nests) it crosses the interfaces through the nest condensate register, which is conservative already; under an explicit spline water the spline condensate slots stay unconstrained (their own refit error, ~1e-6 of the domain water on the tiny nests, remains). With `nest_border_relax > 0` the refits still close, but the relaxed border's dynamics no longer cancel across the interface, which no refit constraint removes. Negative water is never clamped and no state is capped: the correction is one linear B-space increment. Nests only, RiRk only (refused on one patch and on RLR, as `nest_mass_refit`); the slot must carry no i-direction positivity bound. Recorded in each patch's NetCDF attributes and checkpoints (`nest_water_refit`) when on; a restart from a checkpoint written under the other value (an archive without the key ran off) is allowed and logged, one line per patch, as for `nest_mass_refit`; with `extra.options.nest_mass_trace = n` its per-step trace is written to `nest_water_trace.{txt,bin}` (read with `read_nest_mass_trace(dir; prefix = "nest_water")`).
- `nest_border_relax::Float64` — OPT-IN relaxed child border of nested patches (`options[:nest_border_relax]`, src/nest_border_relax.jl): the child's own weight per refit `a`, in [0, 1). `0` (DEFAULT, not written to the canonical config) is the per-step RESET of the child's R3X border trio to the parent's payload, bitwise the model without the option. With `a > 0`, at every child refit, on every R3X side, slot and vertical block: border trio <- (1 - a) * parent payload + a * the trio of the child's own FREE fit of this step's B (the same spline with the R3X side replaced by R0); the parent payload is the exact R3X basis conversion of the parent's border coefficients, time-interpolated as before when the child sub-cycles; the collar overwrite child -> parent is unchanged. Given per refit, not as a time scale: the border relaxes toward the parent with an e-folding of 1/(1 - a) refits, i.e. tau = ts_child / (1 - a) (ts 0.5 s: a 0.9 -> 5 s, 0.97 -> 17 s); the measured benefit tracked refits per e-folding better than tau. Measured on the coarse TC nest (reference/session_2026-11_psd_aerosol/nest_interface_stage0/interface_error/RESULTS.txt PART 2-3, distance to a moved-interface reference / the reset's, 120-170 km, 0.25-3 h): a = 0.5 0.96, 0.9 0.80 (nest-1 interior 0.51), 0.97 0.73 (3-5x the interface wave noise), 0.99 UNSTABLE; a = 0.9 on the 5|10|20 km nest 0.78. Not conservative on its own (it trades the child's pin error for the parent's collar transfer); with `nest_mass_refit = "profile"` every patch's refit closes to rounding and the benefit is unchanged, but the relaxed border also makes the dynamics' interface fluxes stop cancelling (measured on the 2-patch test nests: 1.6e-10 axisymmetric, 2e-9 x-z of the nest per step at a = 0.9, rounding at a = 0), which `profile` does not remove (reference/session_2026-11_psd_aerosol/nest_border_relax_build/RESULTS.txt). On RLR the same per azimuthal wavenumber up to the ring-coupling cap; above it the border stays pinned to zero (src/nest_border_relax_rlr.jl). Refused: a >= 1, a < 0, one patch, `exact_si` (not verified). A one-time ADVISORY above 0.95 and a NOTE when `nest_mass_refit` is off are printed at start-up. Carries no state: a restart from a checkpoint blends at t = 0 too (the free fit of the checkpointed B); a cold start pins at t = 0 as before. Recorded in each patch's checkpoints and NetCDF attributes (`nest_border_relax`).
- `nest_interface_bookings::Symbol` — OPT-IN conservative interface bookings of nested patches (`options[:nest_interface_bookings]`, src/nest_interface_bookings.jl): `off` (DEFAULT, not written to the canonical config; bitwise the model without the option) or `conservative`. Each patch's spline dynamics integrate the face flux of its own spline at the junction; the per-step reset of the child's border makes the two patches' fluxes cancel, the relaxed border (`nest_border_relax > 0`) does not, and both refits make an error at the interface (the child's pin error, the parent's collar transfer). ON, the child is left untouched (its border is the plain relaxed blend, or the reset at a = 0), and every parent, on its own interface zone (the 4 free coefficients next to the interface, the `local` shape of `nest_mass_refit`): removes its collar transfer where it is made, and books its child's face flux (summed over the child's sub-steps) and pin error ONE WINDOW LATE in place of its own face contribution of that step, for `rho_d`, `E_t`, the vapor slot and (with MYNN) the TKE slot; the bookings carry the partner in `p` and `Q_ss` that holds `R = E_t - E_implied` (the model's equation of state and vapor transform; a density booked at unchanged pressure would move the temperature). What is in transit is added to the domain census, so the books close per step to rounding (reference/session_2026-11_psd_aerosol/nest_conservative_relax_build/RESULTS.txt; the study is nest_conservative_relax_study, variant K5p). The Ooyama/DeMaria coupling is kept: the child's border from the parent, the parent's collar from the child, the parent's border never written; nothing is spread over a patch; no clamping, no caps. On RLR the same per azimuthal wavenumber up to the ring-coupling cap (src/nest_interface_bookings_rlr.jl). Refused: one patch, `exact_si`, a patch that is a child on both sides, spline water (the spline condensate is not booked; the FV/DG condensate, the default on nests, crosses through the conservative register), and `nest_mass_refit` or `nest_water_refit` not off (they would correct the same errors a second time; the bookings make them unnecessary). Measured with `nest_border_relax` 0.5-0.95 (keep a <= 0.9) and at a = 0. Recorded in each patch's NetCDF attributes and checkpoints; a checkpoint carries the bookings in transit, so the books close across a restart.
- `condensate_energy_carry::Symbol` — what the slot `E_t` holds under an FV/DG condensate (`options[:condensate_energy_carry]`, src/condensate_energy_carry.jl): `auto` (DEFAULT, not written to the canonical config) = on wherever the condensate is on the FV/DG transport and `temperature = "eos"`, on every geometry, one patch or a nest; `on` (refused on spline water) or `off`. On: the slot holds `E_t - c_l (rho_c + rho_r) - c_i rho_i` with the constants `c_l = C_pv T_0 - L_v(T_0)`, `c_i = C_pv T_0 - L_s(T_0)`, and that energy moves with the condensate, so the per-step spline refit no longer moves latent energy across a cloud edge the condensate did not cross. The forecast does not depend on it (`E_t` is passive under `eos`); every output, the census and the energy retrieval read the total. A checkpoint records which it holds and is converted on load either way (the restart is then warm); `off` is the model without the option, bitwise.
- `vapor_refit::Symbol` — the per-step refit of the prognostic vapor slot (`options[:vapor_refit]`, src/vapor_refit.jl): `full` (DEFAULT, not written to the canonical config; bitwise the model without the option) applies the l_q filter to the whole carried vapor every step, as to every slot; at a steady sharp edge that digs negative vapor beside it. `limited` applies the same filter as a conservative flux between neighbouring spline coefficients, each flux scaled per direction by the Zalesak (1979) factor so that the FILTER makes no new extremum: the bounds are the neighbouring values of the full vapor itself (slot plus reference profile), never zero or any floor, and negative vapor is not clipped. Where the filter makes no new extremum the result is the full refit. Every other slot keeps the full refit. x-z, axisymmetric (one patch or a nest, with the interface bookings, the relaxed border and the vapor constraint), RRR, and RLR (one patch or a nest, with the bookings and the relaxed border). On RLR the limiter is not a factor per face: the applied change is the conservative one nearest to the filter's own that keeps every ring point, with the wavenumbers its ring carries, inside the range of its neighbours (src/vapor_refit_rlr.jl). Refused by name with `exact_si`, with `horizontal_semiimplicit` and, on RLR, with `wavenumber_cut` / `axis_regularity`. It carries no state: restarts are bitwise and a checkpoint of either mode starts the other.
- `dg_limiter::Symbol` — the limiter of the DG condensate transport (`options[:dg_limiter]`, src/water_transport.jl), the same default on every grid and with nests or tiles; only read under `water_transport = "dg_condensate"` (or `"dg"`), and written to the canonical config only when not the default: `mood_outflow` (DEFAULT) runs a whole 3x3 element on its FV fallback when a sub-cell of it would lose more than it holds (on or off); `subcell` scales the DG - FV correction by one continuous factor per sub-cell, the sub-cell the water leaves (Zalesak 1979, positivity bound only); `mood` is `mood_outflow` with an a priori smoothness test that flags most cells; `zhangshu` (positivity scaling of the element polynomial, the x-z slice only) and `none` (unlimited, may go negative) are for measurement. A restart from a checkpoint written under another limiter says so and applies this run's.
- `wt_ratio_reconstruction::Symbol` — the face ratio of a family's non-lead moments (rain number; ice number and the a/c volume moments) in the FV/DG condensate transport (`options[:wt_ratio_reconstruction]`, src/water_transport.jl), whose flux is that ratio times the flux of the family's mass; the same default on every grid, with nests or tiles, under every limiter; not read under `water_transport = "spline"`: `limited` (DEFAULT) is a second-order ratio (a minmod slope, clamped between donor and receiver) with one factor per donor that keeps its remaining ratio inside its neighbours' range and its outflow within its content; a neighbour with any mass, 1e-24 kg/kg too, counts in full and an empty one not at all, so the number flux of a full cell jumps by a finite amount when a trace arrives next to it. `continuous` is the same scheme with a neighbour that holds less than 1 % of the cell's own mixing ratio counted in proportion to it, which removes that jump and keeps every bound; it was the cause of a lost ring symmetry on RLR. `upwind` is the donor cell's ratio (first order). Always written to the canonical config, and recorded in each checkpoint; a restart from a checkpoint written under another one says so and applies this run's.
- `temperature::Symbol` — the model temperature every consumer reads (microphysics, radiation, surface layer, boundary layer, output): `eos` = `p/(rho_d R_d + rho_v R_v)` from the prognostic pressure and vapor (default since 2026-10-14), `energy` = the closed-form total-energy retrieval, which reads the clipped condensate and warms by ~2.5 K per 1e-3 kg/m3 of clipped lobe. `E_t` stays prognostic either way; the output's `T_split` and `E_residual` measure the disagreement.

The filter lengths are separate because the two directions do different jobs: the
vertical `l_q` is load-bearing for the semi-implicit acoustic solve (its column operators
are built on the filtered vertical basis, reference/SI_VERTICAL_CEILING.md), while the
horizontal one only sets how hard the grid scale is damped along the slice. An azimuthal
(Fourier) axis has no filter length, so on `RLR` `l_q_horizontal` is the radial filter.
0 means "inherit" for both, so to filter one direction with `l_q = 0` (an interpolating
fit) set `l_q = 0` and give the OTHER direction its own value.

`wavenumber_cut` and `axis_regularity` are two independent, default-off switches of the RLR
cylinder's axis (Springsteel 1.4.0 grid keys; with both off every transform is bitwise the
one before them). `ring_zeros` makes the off-grid evaluation agree with the grid at every ring
and cuts the RLR per-step dry-mass residual 28-66x at the model's mubar = 3 (6-step cloud-free
probe, reference/session_2026-11_psd_aerosol/axis_wavenumbers/scythe_rlr/, and the
test_axis_keys.jl fixture); the residual is
reduced, not removed -- the Gauss-3 quadrature defect remains (the cut is exact only at
mubar = 4) -- and near the axis each wavenumber k ≥ 3 lags its data. `axis_regularity`
reproduces a uniform flow across the axis (blocked today by the Dirichlet `u`, `v` on every
wavenumber) at no cost to wavenumber 0; combined with `ring_zeros` it degrades `w` within the
first cell. Both change only the radial SA solve: same B-vectors, same step cost (measured).
"""
Base.@kwdef struct Numerics <: AbstractConfigSection
    positivity::Symbol = :auto
    state_dependent_si::Bool = true
    exact_si::Bool = false
    horizontal_semiimplicit::Bool = false
    wall_bc_tau::Float64 = 300.0
    l_q::Float64 = 1.75
    l_q_horizontal::Float64 = 0.0
    l_q_vertical::Float64 = 0.0
    l_q_slot::Dict{String,Float64} = Dict{String,Float64}()
    cfl_interval::Float64 = 0.0
    temperature::Symbol = :eos
    si_water_slots::Symbol = :auto
    water_transport::Symbol = :auto
    si_constrained_galerkin::Symbol = :auto
    wavenumber_cut::Symbol = :none
    axis_regularity::Bool = false
    l_q_reference_ts::Float64 = 1.0
    wt_substeps::Union{Int,Symbol} = :auto
    wt_substeps_max::Int = 8
    wt_substeps_courant::Float64 = 0.4
    nest_mass_refit::Symbol = :off
    nest_water_refit::Symbol = :off
    nest_border_relax::Float64 = 0.0
    nest_interface_bookings::Symbol = :off
    condensate_energy_carry::Symbol = :auto
    vapor_refit::Symbol = :full
    dg_limiter::Symbol = WT_DG_LIMITER_DEFAULT
    wt_ratio_reconstruction::Symbol = WT_RATIO_DEFAULT
end

"""
    TimestepAdvisory

`[diagnostics.timestep_advisory]` — inputs to the WARN-ONLY startup timestep report; they change nothing in the run.

- `u_max::Float64` — expected peak horizontal wind [m/s] for the advective Courant lines.
- `w_max::Float64` — expected peak vertical wind [m/s].
- `bl_K_ref::Float64` — reference BL eddy diffusivity [m²/s] for the explicit-diffusion line.
- `state_deviation::Float64` — convective-ceiling target δ; that line is omitted when `state_dependent_si`.
"""
Base.@kwdef struct TimestepAdvisory <: AbstractConfigSection
    u_max::Float64 = 90.0
    w_max::Float64 = 25.0
    bl_K_ref::Float64 = 3000.0
    state_deviation::Float64 = 0.25
end

"""
    Diagnostics

`[diagnostics]` — run-time traces printed to the log.

- `state_minima_trace::Int` — state-minima print interval [steps]; 0 = off.
- `water_budget_trace::Int` — water-budget print interval [steps]; 0 = off (refused with ice).
- `stiffness_trace::Int` — stiffness-census print interval [steps]; 0 = off.
- `mynn_trace::Bool` — MYNN per-call summary line.
- `radiation_trace::Bool` — radiation per-call summary line.
- `radiation_trace_sw::Bool` — shortwave detail in the radiation trace.
- `timestep_advisory::TimestepAdvisory` — inputs to the startup timestep report.
"""
Base.@kwdef struct Diagnostics <: AbstractConfigSection
    state_minima_trace::Int = 0
    water_budget_trace::Int = 0
    stiffness_trace::Int = 0
    mynn_trace::Bool = true
    radiation_trace::Bool = true
    radiation_trace_sw::Bool = false
    timestep_advisory::TimestepAdvisory = TimestepAdvisory()
end

"""
    Extra

`[extra]` — the escape hatch for keys no typed section owns.

- `options::Dict{Symbol,Any}` — merged into `options`; keys from `KNOWN_OPTION_KEYS`, not `OWNED_OPTION_KEYS`; values coerced to the registered type.
- `physical_params::Dict{Symbol,Float64}` — merged into `physical_params`; numbers only; keys from `KNOWN_PHYSICAL_KEYS`, not `OWNED_PHYSICAL_KEYS`.
"""
Base.@kwdef struct Extra <: AbstractConfigSection
    options::Dict{Symbol,Any} = Dict{Symbol,Any}()
    physical_params::Dict{Symbol,Float64} = Dict{Symbol,Float64}()
end

"""
    RunConfig

The complete, typed description of a moist-compressible run: WHAT is run, never how
(workers, threads and the scheduler belong to the launcher). Build it in Julia with
keywords (`RunConfig(run = RunSection(name = "x"), physics = Physics(...))`) or from TOML
with [`load_config`](@ref); write it with [`write_config`](@ref). The constructor checks
enum values, the equation-set/geometry pairing and the `[extra.*]` keys, and makes every
path absolute (relative paths resolve against the working directory; `@scythe/` against
the package root).

- `run::RunSection` — `[run]`: name, equation set, length, segmenting.
- `output::OutputSection` — `[output]`: directory, cadences, formats.
- `grid::GridSection` — `[grid]`: geometry, patches, vertical axis.
- `boundary_conditions::BoundaryConditionsSection` — `[boundary_conditions]`: lateral, vertical and sedimentation BC families, per-variable overrides.
- `timestep::TimestepSection` — `[timestep]`: root and per-patch steps.
- `reference_state::ReferenceStateSection` — `[reference_state]`: sounding and reference fixes.
- `initial_conditions::InitialConditions` — `[initial_conditions]`: method and its parameters.
- `environment::Environment` — `[environment]`: f-plane latitude, SST.
- `physics::Physics` — `[physics.*]`: microphysics, boundary layer, surface, radiation, horizontal mixing, sponge.
- `numerics::Numerics` — `[numerics]`: solver choices.
- `diagnostics::Diagnostics` — `[diagnostics]`: log traces and the timestep advisory.
- `extra::Extra` — `[extra]`: validated escape hatch into `options`/`physical_params`.
"""
Base.@kwdef struct RunConfig <: AbstractConfigSection
    run::RunSection = RunSection()
    output::OutputSection = OutputSection()
    grid::GridSection = GridSection()
    boundary_conditions::BoundaryConditionsSection = BoundaryConditionsSection()
    timestep::TimestepSection = TimestepSection()
    reference_state::ReferenceStateSection = ReferenceStateSection()
    initial_conditions::InitialConditions = InitialConditions()
    environment::Environment = Environment()
    physics::Physics = Physics()
    numerics::Numerics = Numerics()
    diagnostics::Diagnostics = Diagnostics()
    extra::Extra = Extra()

    function RunConfig(run, output, grid, boundary_conditions, timestep, reference_state, initial_conditions,
                       environment, physics, numerics, diagnostics, extra)
        # Paths first (the checks below never look at them), then the checks, then the
        # coerced extra. A config that got this far is well formed; whether it is
        # BUILDABLE is `validate`'s question (src/config_build.jl).
        base = pwd()
        output = _with(output; dir = _resolve_config_path(output.dir, base))
        reference_state = _with(reference_state;
            sounding = _resolve_config_path(reference_state.sounding, base))
        ic_file = initial_conditions.file
        initial_conditions = _with(initial_conditions; file = _with(ic_file;
            paths = String[_resolve_config_path(p, base) for p in ic_file.paths]))
        cfg = new(run, output, grid, boundary_conditions, timestep, reference_state, initial_conditions,
                  environment, physics, numerics, diagnostics, _checked_extra(extra))
        _check_enums(cfg, "")
        _check_equation_set(cfg)
        _check_bc_override(cfg.boundary_conditions.override)
        return cfg
    end
end

# ── Field-wise equality and hashing ───────────────────────────────────────────────
#
# The default `==` of an immutable struct falls back to `===`, which compares Vector
# fields by IDENTITY: two configs loaded from the same file would compare unequal. The
# round-trip test and `--resume`'s "is this the same run" check both need VALUE equality.

function Base.:(==)(a::T, b::T) where {T<:AbstractConfigSection}
    for f in fieldnames(T)
        getfield(a, f) == getfield(b, f) || return false
    end
    return true
end

function Base.hash(x::T, h::UInt) where {T<:AbstractConfigSection}
    h = hash(T, h)
    for f in fieldnames(T)
        h = hash(getfield(x, f), h)
    end
    return h
end

"Copy of section `x` with the given fields replaced (the structs are immutable)."
_with(x::T; kw...) where {T<:AbstractConfigSection} =
    T(; (f => (haskey(kw, f) ? kw[f] : getfield(x, f)) for f in fieldnames(T))...)

# ── Enum checks ───────────────────────────────────────────────────────────────────
#
# (section type, field) → allowed values. Where `src/` already defines the set, the SAME
# tuple is referenced, so the config and the model can never disagree about what a valid
# `:sfc_z0` is. Vector-valued fields (`output.formats`) are checked element by element.

"`(section type, field) => allowed values` for every enum-valued config field."
const ENUM_FIELDS = Dict{Tuple{DataType,Symbol},Tuple}(
    (OutputSection, :formats)                  => OUTPUT_FORMAT_SYMBOLS,
    (OutputSection, :netcdf_grid)              => NETCDF_GRIDS,
    (BoundaryConditionsSection, :lateral)          => LATERAL_BCS,
    (BoundaryConditionsSection, :vertical_scalars) => VERTICAL_SCALAR_BCS,
    (BoundaryConditionsSection, :vertical_scalars_lid) => VERTICAL_SCALAR_BCS,
    (BoundaryConditionsSection, :sedimentation_lid) => SEDIMENTATION_LID_BCS,
    (InitialConditions, :method)               => IC_METHODS,
    (ReferenceStateSection, :source)           => REFERENCE_SOURCES,
    (EntrainingPlumeSounding, :entrainment_profile) => PLUME_ENTRAINMENT_PROFILES,
    (EntrainingPlumeSounding, :fallout)        => PLUME_FALLOUT_MODES,
    (VortexIC, :profile)                       => VORTEX_PROFILES,
    (VortexIC, :moist_profile)                 => VORTEX_MOIST_PROFILES,
    (Microphysics, :ice)                       => ICE_SCHEMES,
    (Microphysics, :rain_moments)              => RAIN_MOMENT_CHOICES,
    (Microphysics, :condensate_transform)      => WATER_TRANSFORM_CHOICES,
    (Microphysics, :rain_transform)            => WATER_TRANSFORM_CHOICES,
    (Microphysics, :rain_number_transform)     => WATER_TRANSFORM_CHOICES,
    (Microphysics, :ice_transform)             => WATER_TRANSFORM_CHOICES,
    (Microphysics, :vapor_transform)           => VAPOR_TRANSFORMS,
    (BoundaryLayer, :scheme)                   => BL_SCHEMES,
    (BoundaryLayer, :mynn_init)                => MYNN_INIT_MODES,
    (BoundaryLayer, :tke_transform)            => TKE_TRANSFORMS,
    (BoundaryLayer, :heat_flux_form)           => BL_HEAT_FLUX_FORMS,
    (Surface, :roughness)                      => SFC_Z0_MODES,
    (Radiation, :scheme)                       => RADIATION_SCHEMES,
    (Radiation, :method)                       => RADIATION_METHODS,
    (Radiation, :solar)                        => RADIATION_SOLAR_MODES,
    (Radiation, :forcing)                      => RADIATION_FORCINGS,
    (HorizontalMixing, :scheme)                => HMIX_SCHEMES,
    (Numerics, :positivity)                    => POSITIVITY_MODES,
    (Numerics, :temperature)                   => TEMPERATURE_CHOICES,
    (Numerics, :si_water_slots)                => SI_WATER_SLOT_CHOICES,
    (Numerics, :water_transport)               => WATER_TRANSPORT_CHOICES,
    (Numerics, :si_constrained_galerkin)       => SI_CONSTRAINED_CHOICES,
    (Numerics, :wavenumber_cut)                => WAVENUMBER_CUT_MODES,
    (GridSection, :capped_ring_layout)         => CAPPED_RING_LAYOUTS,
    (Numerics, :nest_mass_refit)               => NEST_MASS_REFIT_CHOICES,
    (Numerics, :nest_water_refit)              => NEST_WATER_REFIT_CHOICES,
    (Numerics, :nest_interface_bookings)       => NEST_INTERFACE_BOOKINGS_CHOICES,
    (Numerics, :condensate_energy_carry)       => CONDENSATE_ENERGY_CARRY_CHOICES,
    (Microphysics, :fallout_heating)           => FALLOUT_HEATING_CHOICES,
    (Numerics, :vapor_refit)                   => VAPOR_REFIT_CHOICES,
    (Sponge, :wind_target)                     => SPONGE_WIND_CHOICES,
    (Numerics, :dg_limiter)                    => DG_LIMITER_CHOICES,
    (Numerics, :wt_ratio_reconstruction)       => WT_RATIO_CHOICES,
    (LateralZoneSection, :water)               => LATERAL_ZONE_WATER_CHOICES)

_join_path(path::AbstractString, f) = isempty(path) ? string(f) : string(path, ".", f)

function _check_enums(x::T, path::AbstractString) where {T<:AbstractConfigSection}
    for f in fieldnames(T)
        v = getfield(x, f)
        p = _join_path(path, f)
        if v isa AbstractConfigSection
            _check_enums(v, p)
        elseif haskey(ENUM_FIELDS, (T, f))
            allowed = ENUM_FIELDS[(T, f)]
            for e in (v isa AbstractVector ? v : (v,))
                e in allowed || error("config: $p = $(repr(e)) is not recognized; use " *
                                      join(repr.(allowed), ", ", " or "))
            end
        end
    end
    T === BoundaryLayer && _check_mynn_fidelity(x.mynn_fidelity, path)
    return nothing
end

# `mynn_fidelity` is a String in the struct (it may be a comma list), parsed into a Symbol
# or a Vector{Symbol} by the same `parse_mynn_fidelity` the NetCDF reader uses. Checking
# the parsed members here means a misspelled deviation dies at load, not at the first
# MYNN call.
function _check_mynn_fidelity(s::AbstractString, path::AbstractString)
    parsed = parse_mynn_fidelity(s)
    allowed = (MYNN_FIDELITIES..., MYNN_DEVIATIONS...)
    for e in (parsed isa AbstractVector ? parsed : (parsed,))
        e in allowed || error("config: $(_join_path(path, :mynn_fidelity)) = $(repr(s)): " *
                              "$(repr(e)) is not recognized; use " *
                              join(repr.(allowed), ", ", " or ") * " (comma-separated)")
    end
    return nothing
end

# The side and value of every override entry are checked here (the file is malformed
# otherwise); whether the VARIABLE exists depends on the physics, so that is
# `build_boundary_conditions`'s check, made against the run's own variable list.
function _check_bc_override(ov::AbstractDict)
    for (var, sides) in ov, (side, val) in sides
        where = "boundary_conditions.override.$var.$side"
        side in BC_OVERRIDE_SIDES || error("config: $where: side $(repr(side)) is not " *
            "recognized; use " * join(repr.(BC_OVERRIDE_SIDES), ", ", " or "))
        val in BC_OVERRIDE_VALUES || error("config: $where = $(repr(val)) is not " *
            "recognized; use " * join(repr.(BC_OVERRIDE_VALUES), ", ", " or "))
    end
    return nothing
end

function _check_equation_set(cfg::RunConfig)
    es = cfg.run.equation_set
    haskey(EQUATION_SETS, es) || error("config: run.equation_set = $(repr(es)) is not " *
        "recognized; use " * join(repr.(sort(collect(keys(EQUATION_SETS)))), ", ", " or "))
    geoms = EQUATION_SETS[es].geometries
    cfg.grid.geometry in geoms || error("config: grid.geometry = $(repr(cfg.grid.geometry)) " *
        "is not a geometry of run.equation_set = $(repr(es)); use " *
        join(repr.(geoms), ", ", " or "))
    return nothing
end

# ── Key registries ────────────────────────────────────────────────────────────────
#
# Every key `src/` reads from `options` / `physical_params`, with the type its read site
# expects and where it is read. NO DEFAULTS: the same key defaults differently per
# equation set (`:precipitation` is true in primitive_equations.jl and false in
# moist_compressible.jl), so a registry default would be wrong for someone. The registry
# answers only "is this a real key, and what type does the code expect".
#
# test/test_config.jl greps `src/*.jl` for `get(…options, :key` / `get(…physical_params,
# :key` (and the `opts`/`pp` aliases) and fails on any key missing here, so a new read
# cannot land without a line in this table. The `OWNED_*` tables name the keys a typed
# section produces; those are refused in `[extra.*]` so there is exactly one way to set
# each of them.

"""
    KNOWN_OPTION_KEYS

Every `options` key read in `src/`: key → `(expected type, one-line description with the
reading file)`. No defaults (they differ per equation set).
"""
const KNOWN_OPTION_KEYS = Dict{Symbol,Tuple{Type,String}}(
    # ── solver / reference state
    :semiimplicit             => (Bool, "legacy equation sets: semi-implicit time stepping on/off; always on for moist_compressible (primitive_equations.jl, semiimplicit.jl)"),
    :exact_reference_state    => (Bool, "read the pre-balanced exact reference-state file (semiimplicit.jl)"),
    :consistent_qss_reference => (Bool, "reference Q_ss rebuilt consistently with the discrete retrieval (semiimplicit.jl, moist_compressible.jl)"),
    :hydrostatic_reference    => (Bool, "discretely hydrostatic reference state (semiimplicit.jl)"),
    :state_dependent_si       => (Bool, "vertical SI implicit coefficients from the current column state (moist_compressible.jl)"),
    :exact_si                 => (Bool, "exact coupled semi-implicit acoustic solve, variant 1 (exact_si.jl, moist_compressible.jl)"),
    :si_constrained_galerkin  => (Bool, "vertical SI Helmholtz solved in the Dirichlet subspace of the B-spline (trial and test functions vanish at the walls) instead of wall-row replacement. Absent (the default since v2.0.0): on wherever it applies (moist-compressible set, cubic B-spline vertical, no exact_si), the row-replacement solve elsewhere; true where it cannot apply is refused; false = the row-replacement solve (semiimplicit.jl `_si_constrained`, moist_compressible.jl)"),
    :si_water_slots           => (Symbol, "water slots slaved to the acoustic mass flux: :none (library default), :mass (vapor, cloud, rain, ice masses) or :all (plus the number/habit moments) (si_water_slaving.jl, moist_compressible.jl, horizontal_si.jl, exact_si.jl)"),
    :water_anchor             => (Symbol, "RETIRED (Stage 4 of the rho_t retirement): the derived anchor rho_t = rho_d + sum_k alpha_k nu_k is the only behaviour; :derived is accepted, :slot refused (si_water_slaving.jl)"),
    :si_water_mixed_walls     => (Bool, "run si_water_slots with a mixed vertical wall family across the slaved water slots, to measure it (refused otherwise) (si_water_slaving.jl)"),
    :temperature              => (Symbol, "model temperature: :eos = p/(rho_d R_d + rho_v R_v) (default) or :energy = the closed-form total-energy retrieval (moist_compressible.jl, radiation.jl, semiimplicit.jl, netcdf_output.jl)"),
    :rrr_momentum_mixing      => (Symbol, "RRR horizontal momentum mixing, INTERNAL comparison switch: :deviatoric (the stress 2 rho K D of the cylinders, Smagorinsky length on sqrt(dx dy); the only shipped form since 2026-12-24) or :laplacian (the density-weighted Laplacian and the x-cell length before it) (horizontal_mixing_weak.jl, moist_compressible.jl)"),
    :exact_si_ax0             => (Bool, "exact_si axisym: experimental axis-row treatment of the radial operator (exact_si.jl)"),
    :exact_si_zero_x          => (Bool, "exact_si diagnostic: zero the horizontal increments (exact_si.jl)"),
    :xsi_lid_rows             => (String, "exact_si lid boundary rows: \"strong\" or weak (exact_si.jl, exact_si_rlr.jl)"),
    :xsi_u_history            => (String, "exact_si u-leg history: \"stored\" or \"none\" (exact_si.jl)"),
    :xsi_rlr_experimental     => (Bool, "allow the WIP exact_si RLR path at wavenumber >= 1 (exact_si.jl, exact_si_rlr.jl)"),
    :xsi_rlr_axis_dirichlet   => (Bool, "exact_si RLR: Dirichlet axis rows in the per-wavenumber solve (exact_si_rlr.jl)"),
    :xsi_rlr_no_v             => (Bool, "exact_si RLR isolation lever: drop the p-v azimuthal coupling (exact_si_rlr.jl)"),
    :horizontal_semiimplicit  => (Bool, "horizontal semi-implicit acoustic terms, XZ RiRk only (horizontal_si.jl, exact_si.jl)"),
    :hsi_scheme               => (String, "horizontal SI weights: \"ai2s\" or \"am2\" (horizontal_si.jl)"),
    :hsi_u_history            => (String, "horizontal SI u history: \"none\" or \"stored\" (horizontal_si.jl)"),
    :hsi_x_history            => (String, "horizontal SI x history: \"fresh\" or lagged (horizontal_si.jl, moist_compressible.jl)"),
    :hsi_cross_comp           => (Bool, "horizontal SI factorization cross-term compensation, low-Courant experiments only (horizontal_si.jl)"),
    :wall_bc_tau              => (Float64, "relaxation timescale [s] of the R1T1X wall BC; Inf = none (semiimplicit.jl)"),
    :cfl_interval             => (Float64, "CFL report cadence [s]; default output_interval (semiimplicit.jl, nesting.jl)"),
    :vertical_mixing          => (Bool, "legacy primitive equations: vertical mixing on/off (primitive_equations.jl)"),
    :noise_seed               => (Int, "Twoway_PV_mixing stochastic forcing seed (shallowWaterModels.jl)"),
    # ── microphysics and water
    :precipitation            => (Bool, "rain production and sedimentation (moist_compressible.jl, primitive_equations.jl)"),
    :condensation             => (Bool, "phase change on/off: QSS condensation and the ice transfers (moist_compressible.jl)"),
    :rain_moments             => (Int, "1 = single-moment rain, 2 = prognostic rain number n_r (moist_compressible.jl)"),
    :condensate_transform     => (Symbol, "cloud-slot control variable: :none, :bhyp, :bhyp_smooth (moist_compressible.jl)"),
    :rain_transform           => (Symbol, "rain-slot control variable: :none, :bhyp, :bhyp_smooth (moist_compressible.jl)"),
    :vapor_transform          => (Symbol, "prognostic-vapor-slot control variable: :none (library default, the density perturbation) or :bhyp (nu_v' = bhyp(rho_v) - bhyp(rho_vbar), recovered with ahyp; moist_compressible.jl, radiation.jl, netcdf_output.jl, semiimplicit.jl)"),
    :rain_number_transform    => (Symbol, "rain-number-slot control variable: :none, :bhyp, :bhyp_smooth (moist_compressible.jl)"),
    :ice_transform            => (Symbol, "control variable of the twelve ice slots: :none, :bhyp, :bhyp_smooth (moist_compressible.jl)"),
    :condensate_floor         => (Symbol, "cloud flooring at the thermodynamic interface: :none or :diagnostic (moist_compressible.jl)"),
    :clamp_water              => (Bool, "RETIRED with the rho_t slot its floor balanced against (Stage 4): true is refused; clamp_water! still measures (moist_compressible.jl, si_water_slaving.jl)"),
    :water_warn_dT            => (Float64, "temperature-mismatch warning threshold [K] of the water reconciliation (moist_compressible.jl)"),
    :rain_evap_realization    => (Bool, "per-donor realization bound on rain evaporation (moist_compressible.jl)"),
    :cloud_evap_realization   => (Bool, "cloud donor realization: evaporation, autoconversion/collection and the ice legs on the cloud each realized at rate*J0(kappa_tot*dt), kappa_tot the cloud reservoir's total conductance, so their sum never exceeds the cloud present; default true, false restores the unrealized draw (moist_compressible.jl)"),
    :rain_population_gate     => (Bool, "skip two-moment rain sinks where the carried rain number is not a population (moist_compressible.jl)"),
    :rain_population_source   => (Bool, "rain population reconciliation (Stage 2 of the n_r = 0 fix, reference/session_2026-11_psd_aerosol/nr_zero/FINDINGS.md): where two-moment rain carries mass (q_r >= RAIN_2M_Q_MIN) and its recovered carried number is not positive (an n0 point), the warm DSD consumers (the evaporation conductance and both fall speeds) read a diagnosed population n_fb (options[:rain_population_seed]) instead of the LAMMINR 2800 um clamp, and a number source n_fb/physical_params[:tau_rain_population] returns the carried number toward it; number only (no mass, latent heat or energy); self-collection, the evaporation number loss, the number flux and the ice kernels (Bigg, riming) keep reading the carried number; census MC_RPOP_*, budget row pop; DEFAULT: on when rain_moments = 2, off for single-moment rain (rain_population_source(options)); explicit false is bitwise the code without it, on is bitwise in a column with no n0 point; explicit true requires rain_moments = 2 (moist_compressible.jl, mc_driver_stages.jl)"),
    :rain_population_seed     => (Symbol, "the diagnosed rain population at an n0 point: :mp (default; fixed-intercept Marshall-Palmer n = N0/lambda at the reflectivity's N0, physical_params[:N_0] else 8e6), :local (the mean drop mass of the nearest live rain point of the column, clamped to the closure's admissible range, else :mp) or :embryo (one 25 um drop per RAIN_2M_M_AUTO) (moist_compressible.jl, microphysics.jl)"),
    :water_lobe_attribution   => (Bool, "RETIRED with the rho_t slot whose vapor residual it fed (Stage 4): true is refused (si_water_slaving.jl)"),
    :exchange_realization     => (Bool, "the ETD phase-change exchange of every transformed water-mass slot (cloud, rain, the three ice masses) is booked on what every reading RECEIVED: the gap between the recovered changes ahyp(nu*+d) - ahyp(nu*) (the vapor's, under its nu-space closure, included) and the requested dt*qdot goes into p and Q_ss through recovered_change_partner; the vapor slot is not written (it holds the closure); default true, false keeps the requested-mass booking (moist_compressible.jl)"),
    :refit_partner            => (Bool, "the per-step spline refit's change in each transformed water-mass slot's RECOVERED density (cloud, rain, the three ice masses) departs from the linear water anchor (the affine defect [recover(nu+) - recover(nu-)] - 2(nu+ - nu-), the vapor's included) and that departure is booked in ENERGY only, through recovered_change_partner into p and Q_ss (lambda_l, lambda_i, kappa); no nu moves, so rho_w is invariant across the refit; default true, false leaves the refit's change of E_t - E_implied unbooked (moist_compressible.jl, si_water_slaving.jl)"),
    :refit_partner_form       => (Symbol, "what the refit partner books: :defect (default, the affine defect recover(nu) - 2nu of every transformed water-mass slot, the vapor's included) or :recovered (forensics, the energy bisection's arm E-a: the full recovered change) (moist_compressible.jl, si_water_slaving.jl)"),
    :refit_partner_vapor      => (Bool, "under refit_partner_form = :defect, book the vapor's own affine defect (kappa Delta_v); default true, false is the energy bisection's arm E-b (si_water_slaving.jl)"),
    :energy_budget_functional => (Symbol, "the R functional energy_budget books: :model (default) or :derived; both are the derived rho_d + sum alpha nu since Stage 4 (energy_budget.jl)"),
    :vapor_nudge_partner      => (Bool, "RETIRED with the vapor reconciliation nudge (Stage 4): true is refused (si_water_slaving.jl)"),
    :lobe_relaxation          => (Bool, "relax a transformed water-mass slot's (cloud, rain, the three ice masses) refit lobe nu < 0 toward 0 on physical_params[:tau_lobe] where that species' channel is closed (recovered density 0, every process term of the slot exactly 0); moves no recovered condensate; PAIRED with the vapor (the vapor pays the lobe's nu, kappa partner, no latent heat), default OFF and to stay off (2026-10-22: ON dried the 1.5-4.5 km layer after the convective burst, mean rho_v 9.0 -> 6.7 g/m3 at 33 h vs 9.05 off; 2026-10-28 diagnosis: the pump is real, ~2 kg/m2/h of vapor into the lobes, but >98 % of it returns before the burst, the drying is the stronger burst itself, and no same-species pairing covers the lobes, 5-32 % within 2 levels); off, the lobe mass stays in rho_w, so the dynamics (rho_t = rho_d + rho_w: buoyancy, pressure gradient, acoustic solve) carry the pool the physics reads as 0, written per point as netCDF lobe_pool and rho_w; a pragmatic device, not physics (Stage L, reference/RHO_T_RETIREMENT_DESIGN.md) (moist_compressible.jl)"),
    :water_lobe_transport     => (Bool, "below nu = 0 the continuity terms of each transformed water-mass slot (cloud, rain, ice masses) read the odd continuation ahyp_signed and its Jacobian, so the slots are transported consistently with the linear water anchor rho_w = sum_k alpha_k nu_k; default true, false restores the clipped-point forms (J = 1, rho = 0) for forensics (moist_compressible.jl)"),
    :number_lobe_transport    => (Bool, "the water_lobe_transport continuation for the NUMBER and HABIT moments: below nu = 0 the continuity terms of the rain number, the three ice numbers and the six ice volume moments (a, c) read ahyp_signed and its Jacobian with each slot's own mu, so a fitted flux divergence moves a lobe point by the nu-image of the positive side's (J -> 1/2) and the lobe compresses with -J rho_s div u; every rate, fall speed and flux still reads the recovered, non-negative moment; default false (2026-11-21, Stage 1 of the n_r = 0 fix, reference/session_2026-11_psd_aerosol/nr_zero/FINDINGS.md; default-on awaits the acceptance runs), false is bitwise the code without it (moist_compressible.jl)"),
    :fortran_cap_warnings     => (Bool, "print the Fortran-era cap census line at every output and warn once per limit the first time the state passes one of the ISHMAEL limits the port does not apply (FORTRAN_CAPS: ice number 1000/L, the number floors, var_check rewrites, the aggregate size cap, the rain slope limits); diagnostic only, nothing is capped, and the cap_* global attributes of every snapshot are written either way; default true (fortran_cap_census.jl, netcdf_output.jl)"),
    :rain_number_budget       => (Int, "rain-number process budget print interval [steps]; 0 = off (the default, bitwise inert): gridpoint sums of the nu_nr tendency by process (advection, compression, autoconversion, self-collection/breakup, evaporation, sedimentation, the ice back-reaction) over the nu_nr < 0 and nu_nr >= 0 points, and the residual against the change of sum min(nu_nr, 0) and sum max(nu_nr, 0); requires rain_moments = 2 (moist_compressible.jl)"),
    :sedimentation_flux_lid   => (Symbol, "lid of every sedimentation-flux fit: :dirichlet (default, F = 0 at the lid) or :natural (forensics: the slot's own lid BC, lets hydrometeors fall in from above) (moist_compressible.jl)"),
    :ice_microphysics         => (Symbol, "ice scheme: :ishmael or :none (moist_compressible.jl, radiation_state.jl, mc_mynn_bl.jl)"),
    :ice_agg_caps             => (Bool, "ISHMAEL aggregation caps on the unit pass (moist_compressible.jl)"),
    :ice_anchor_floor         => (Bool, "RETIRED (Stage 5): the ice-anchor reader cap was deleted with the other three legs (inert under the derived water anchor); true is refused (si_water_slaving.jl)"),
    :ice_anchor_flux          => (Bool, "RETIRED (Stage 5): the ice-anchor sedimentation share was deleted with the other three legs (inert under the derived water anchor); true is refused (si_water_slaving.jl)"),
    :ice_anchor_rates         => (Bool, "RETIRED (Stage 5): the ice-anchor rate share was deleted with the other three legs (inert under the derived water anchor); true is refused (si_water_slaving.jl)"),
    :ice_anchor_source        => (Bool, "RETIRED (Stage 5): the ice-anchor removal source and its MC_ANCHOR_* census were deleted with the other three legs (inert under the derived water anchor); true is refused (si_water_slaving.jl)"),
    :ice_attr_census          => (Bool, "ice attribution census in the log (moist_compressible.jl)"),
    :ice_number_realization   => (Bool, "per-donor realization bound on the ice-number sinks (moist_compressible.jl)"),
    :ice_population_seed      => (Symbol, "crystal seeding of number-less ice below T_0: :local or :large (moist_compressible.jl)"),
    :ice_population_source    => (Bool, "ice population source for number-less ice (moist_compressible.jl)"),
    :ice_shed_above_t0        => (Bool, "shed riming to rain above T_0 (moist_compressible.jl)"),
    :ice_prandtl_cp           => (Bool, "ISHMAEL heat ventilation: Prandtl number mu c_p/k_a (moist-air c_p) instead of the original scheme's mu/(rho_a k_a); moves the melting conduction term and the wet-growth limit; absent = true (the default); false = the original scheme bitwise (ishmael.jl ice_prandtl_cp, moist_compressible.jl)"),
    :ice_melt_capacitance     => (Bool, "ISHMAEL melting geometry: size factor 4 pi n C on the distribution-mean capacitance instead of the original scheme's 2 pi n nu max(a_n, c_n); absent = true (the default); false = the original scheme bitwise (ishmael.jl ice_melt_capacitance, moist_compressible.jl)"),
    :ice_var_check            => (Bool, "ISHMAEL var_check write-back as a relaxation source (moist_compressible.jl)"),
    :ice_axis_mass_consistent => (Bool, "at the 2 um ice axis floor (volume moments too small to define a shape, measured 99.9-100 % at refit lobes of the carried a, c: GitHub issue #8) _ice_effective returns spheres at the density var_check assigns, holding the species mass, instead of the verbatim port's 2 um axes that hold (r_n/2 um)^3 too little; every consumer of the axes (fall speeds, deposition, melting, aggregation, riming increments, the var_check consistency source and the :local population seed) and the cloud optics read it; default true, false is the verbatim port bitwise (moist_compressible.jl, radiation_cloud_optics.jl)"),
    # ── boundary layer and surface
    :louis_bl                 => (Bool, "Louis first-order vertical mixing (moist_compressible.jl, mc_surface_layer.jl)"),
    :mynn                     => (Bool, "MYNN-EDMF boundary layer (mynn_state.jl, mc_surface_layer.jl, netcdf_output.jl)"),
    :mynn_interval            => (Float64, "MYNN call cadence [s] (mynn_state.jl)"),
    :mynn_edmf                => (Int, "MYNN mass flux: 0 off, 1 on (mynn_state.jl)"),
    :mynn_edmf_mom            => (Bool, "EDMF momentum transport (mynn_state.jl)"),
    :mynn_closure             => (Float64, "MYNN closure level; only 2.5 is ported (mynn_state.jl)"),
    :mynn_scale_aware         => (Bool, "MYNN scale-aware mixing length (mynn_state.jl)"),
    :mynn_init                => (Symbol, "MYNN TKE initialisation: :taper or :zero (mynn_state.jl)"),
    :mynn_fidelity            => (Union{Symbol,Vector{Symbol}}, "MYNN closure fidelity: :scythe, :fortran or a Vector of deviations (mynn_state.jl)"),
    :bl_heat_flux_form        => (Symbol, "boundary-layer vertical heat flux, MYNN and Louis: :fixed_composition (absent = the default since 2026-12-09, rho_d T K (dz s_t - sum_k s_hat_k dz q_k)'; the EDMF plume leg at the environment's pressure rho_d T Sigma_aw (C_pt,up ln(T_up/T) + R_m,up ln(R_m,up/R_m))) or :total_entropy (the legacy rho_d T K dz s_t', bitwise the model before the flip) (mc_boundary_layer.jl, mc_mynn_bl.jl, restart_state.jl)"),
    :mynn_water_carry         => (Symbol, "MYNN water carry: :flux or :fixed_T (mynn_state.jl)"),
    :mynn_exchange_realization => (Bool, "RETIRED with the :slot anchor (Stage 4): the derived anchor's MYNN legs are nu legs realized on their own recovered rates; true is refused (si_water_slaving.jl)"),
    :mynn_water_closure       => (Bool, "RETIRED with the :slot anchor (Stage 4): the derived anchor's MYNN total-water leg is the pointwise sum of the species' nu legs; true is refused (si_water_slaving.jl)"),
    :mynn_mix_numbers         => (Bool, "MYNN also mixes the number densities (mynn_state.jl)"),
    :tke_transform            => (Symbol, "MYNN TKE-slot control variable: :none (library default, the density rho_e) or :bhyp (nu_e = bhyp(rho_e), recovered with ahyp >= 0; refused without :mynn; moist_compressible.jl, mc_mynn_bl.jl, netcdf_output.jl)"),
    :mynn_output              => (Bool, "per-tile MYNN NetCDF sidecar (mynn_state.jl)"),
    :mynn_trace               => (Bool, "MYNN per-call summary line (mynn_state.jl)"),
    :mynn_check_values        => (Bool, "MYNN finite-value checks every call (mynn_state.jl)"),
    :surface_fluxes           => (Bool, "surface momentum/heat/moisture fluxes (moist_compressible.jl, mc_surface_layer.jl)"),
    :sfc_z0                   => (Symbol, "neutral roughness model: :komori, :gfdl_v7, :charnock (mc_surface_layer.jl)"),
    :sfc_stability            => (Bool, "Monin-Obukhov stability correction (mc_surface_layer.jl, mynn_state.jl)"),
    :sfc_stability_iterations => (Int, "fixed-point iterations of the stability solve, >= 1 (mc_surface_layer.jl)"),
    # ── radiation
    :radiation                => (Symbol, "radiation scheme: :none, :prescribed, :rrtmgp (radiation.jl, radiation_state.jl)"),
    :radiation_method         => (Symbol, "RRTMGP method: :gray, :clearsky, :allsky, :allsky_clear (radiation_state.jl)"),
    :radiation_forcing        => (Symbol, "heating applied: :full or :anomaly (radiation_state.jl)"),
    :radiation_interval       => (Float64, "radiation call cadence [s] (radiation_state.jl, radiation.jl)"),
    :radiation_z_max          => (Float64, "top of the radiative heating taper [m]; Inf = no taper (radiation_state.jl)"),
    :radiation_sw_rescale     => (Bool, "rescale held SW heating by the current cos(zenith) between calls (radiation_state.jl)"),
    :radiation_level_interp   => (Symbol, "interface-level construction: :hydrostatic or :bestfit (radiation_state.jl)"),
    :radiation_extension      => (Symbol, "above-lid profile extension: :tropical, :midlatitude_summer, :none (radiation_state.jl)"),
    :radiation_extension_layers => (Int, "number of above-lid extension layers (radiation_state.jl)"),
    :radiation_layer_stride   => (Int, "model gridpoints per radiation layer (radiation_state.jl, radiation.jl)"),
    :radiation_rain_in_cloud  => (Bool, "rain counted in the cloud optics (radiation_state.jl, radiation_cloud_optics.jl)"),
    :radiation_gases          => (Dict{String,Float64}, "override of the well-mixed gas volume mixing ratios (radiation.jl)"),
    :radiation_output         => (Bool, "per-tile radiation NetCDF sidecar (radiation_state.jl)"),
    :radiation_check_values   => (Bool, "radiation finite-value checks every call (radiation_state.jl)"),
    :radiation_trace          => (Bool, "radiation per-call summary line (radiation.jl)"),
    :radiation_trace_sw       => (Bool, "shortwave detail in the radiation trace (radiation.jl)"),
    :solar                    => (Symbol, "shortwave forcing: :none, :fixed, :diurnal (radiation_state.jl)"),
    # ── output
    :output_formats           => (Vector{Symbol}, "analysis formats: :netcdf, :csv, :netcdf_raw (io.jl, netcdf_output.jl)"),
    :netcdf_grid              => (Symbol, "NetCDF output grid: :regular (netcdf_output.jl)"),
    :netcdf_subcells          => (Bool, "also write every FV/DG transport sub-cell of the condensate, group `subcells` of <t>.nc (water_transport_output.jl)"),
    :netcdf_derivatives       => (Bool, ":netcdf_raw also writes derivative slots (io.jl, netcdf_output.jl)"),
    # ── diagnostics and the timestep advisory
    :restart_poison_scratch   => (Bool, "test diagnostic: a bitwise restart fills the per-step work space it does not carry (RESTART_SCRATCH) with NaN instead of leaving it, so a read-before-write breaks the bitwise test (restart_state.jl)"),
    :step_offset              => (Int, "internal: the global step a bitwise restart continues from, set by initialize_model from the checkpoint's _state.jld2 sidecar, never by a config (restart_state.jl, semiimplicit.jl)"),
    :sponge_wind_target       => (Symbol, "what the Rayleigh sponge relaxes u and v toward: :zero (absent key, the default, bitwise) or :initial, the horizontal mean of the initial wind at each level; XZ and RRR (sponge_wind.jl)"),
    :sponge_wind_profile      => (Any, "internal: the target profile of :sponge_wind_target = :initial, set by initialize_model from the initial state or the checkpoint, never by a config (sponge_wind.jl)"),
    :lateral_zone             => (Any, "the absorbing lateral zone, (; width [m], timescale [s], water); absent = none, bitwise (lateral_zone.jl)"),
    :lateral_zone_target      => (Any, "internal: the state the lateral zone relaxes toward, set by initialize_model from the initial state or the checkpoint, never by a config (lateral_zone.jl)"),
    :state_minima_trace       => (Int, "state-minima print interval [steps]; 0 = off (semiimplicit.jl)"),
    :column_state_guard       => (Bool, "located error when p, rho_d, rho_t or T is not positive/finite after the retrieval; default true, false is forensics only (moist_compressible.jl)"),
    :dg_limiter               => (Symbol, "the limiter of the DG water transport under options[:water_transport] = :dg_condensate/:dg (absent = WT_DG_LIMITER_DEFAULT, on every grid): :subcell (one continuous factor per sub-cell on the DG - FV correction that takes water from it; nests: the face of the cut carries the FV flux), :mood_outflow (a 3x3 cell runs its FV fallback when the a posteriori outflow test flags it), :mood (adds the a priori smoothness indicator), :zhangshu (Zhang-Shu positivity scaling of every moment's element polynomial, no fallback; the Cartesian slice only) or :none (unlimited, for measurement) (water_transport.jl)"),
    :wt_ratio_reconstruction  => (Symbol, "FV/DG water transport: the face ratio of a family's non-lead moments (rain number; ice number and the a/c volume moments) in the shared advective flux F_m = r_f F_q (absent = WT_RATIO_DEFAULT, on every grid): :limited (second-order, bounded -- a minmod ratio slope clamped between donor and receiver ratios and one limiter factor per donor keeping its remaining ratio in its neighbourhood range and its outflow within its content), :continuous (the same, a neighbour holding less than 1 % of the cell's lead mixing ratio counted in proportion to it, so a trace arriving in an empty neighbour does not move the number flux by a finite amount) or :upwind (the donor's cell ratio, first order: the behaviour before Stage 4) (water_transport.jl)"),
    :wt_ring_mixing           => (Symbol, "RLR ring-wise condensate transport with horizontal water mixing (Khdiff_water): the two-point flux across a radial mortar segment: :linear (default; variant L, each side's value interpolated linearly along its own ring to the segment midpoint -- azimuthally consistent, conservative, an M-matrix checked at setup and per step, failing sides fall back to :sector and are counted in the census) or :sector (variant P, the two sector means: the stage-2 form, an O(1) azimuthal inconsistency) (water_transport_rlr.jl)"),
    :wt_azimuthal             => (Symbol, "RLR ring-wise condensate transport (moist_compressible_RLR with water_transport = dg_condensate/fv_condensate): the azimuthal scheme on each ring: :wenoz (default; flux-form WENO-Z, 5th order, Zhang-Shu edge scaling and the outflow net), :up7 (linear 7th-order upwind with the same positivity devices; the option for high-wavenumber experiments: overshoots of 9-14 % on sharp patches, measured offline) or :plm (the production bounded minmod) (water_transport_rlr.jl)"),
    :condensate_energy_carry  => (Bool, "FV/DG condensate: the E_t slot holds E_t - sum_k c_k rho_k (c_l = C_pv T_0 - L_v(T_0), c_i = C_pv T_0 - L_s(T_0)) and the condensate-proportional energy travels with the FV/DG condensate; outputs, census and retrievals read the total. Absent: on under an FV/DG transport with temperature = :eos, off elsewhere; true on spline water is refused; false = the slot holds E_t (condensate_energy_carry.jl)"),
    :vapor_refit              => (Symbol, "the per-step refit of the prognostic vapor slot: :full (absent key, the default, bitwise: the l_q filter acts on the whole carried state every step, as on every slot) or :limited (the filter's flux between neighbouring spline coefficients is scaled per face and direction by the Zalesak (1979) factor so that it makes no new extremum of the full vapor; conservative; equal to the full refit where it would make none). RiRk, RRR and RLR; refused by name with exact_si, with horizontal_semiimplicit and, on RLR, with a radial spline per wavenumber (vapor_refit.jl, vapor_refit_rlr.jl)"),
    :fallout_heating          => (Bool, "FV/DG water transport: the heat of the condensate falling relative to the air, -sum_k F_k d/dz(C_k T + g z + v^2/2) (F_k the upward-positive sedimentation flux: the falling water is warmed by the air it falls through, the work of its weight is dissipated), into p through R_m/C_vt and into Q_ss through the saturation chain rule, from the transport's own step-mean fluxes and captured energies; E_t already carries it. Absent: on under an FV/DG transport, off on spline water, where true is refused; false = the model without it, bitwise (fallout_heating.jl)"),
    :wt_trace_floor           => (Bool, "FV/DG water transport: the NUMERICAL trace floor (default true). At the end of the patch transport step every condensate family whose lead mass is below the rounding unit of the air it is carried in, |rho_lead| < eps(Float64) * rho_d, has all its moments (mass, number, habit) set to zero together; symmetric in sign, negatives at or above the threshold are left as unclamped diagnostics, the vapor is never floored; the removed water is dropped and booked in the FV census (`trace floor`). false = the transport bitwise as before the floor (water_transport.jl `wt_trace_floor!`, water_transport_model.jl)"),
    :nest_mass_refit          => (Symbol, "nested runs: the mass-constrained refit of each patch's linear conserved slots (rho_d, E_t) to the integral of its own end state (a child's whole patch, a parent's nominal area): :off (absent key, the default, bitwise), :patch (fit-metric representer of the mass functional, per block), :local (each interface's own error, corrected within NEST_MASS_LOCAL_COEFFS coefficients of it, per block) or :profile (the per-patch 2-D integral, one multiplier per slot along its reference profile) (nest_mass_refit.jl, nesting.jl)"),
    :nest_mass_trace          => (Int, "nested runs: per-step trace of the nominal integrals, the per-interface refit errors and the constraint's multipliers to <nest dir>/nest_mass_trace.{txt,bin} (and every n-th step's per-block multipliers to nest_mass_lambda.bin); 0 (absent) = off; read with read_nest_mass_trace. Works with nest_mass_refit = :off (measurement only, the state untouched) (nest_mass_refit.jl)"),
    :nest_water_refit         => (Symbol, "nested runs: the vapor constraint, each patch's refit of the prognostic vapor slot held to the nominal 2-D integral of its own end state with one multiplier per patch along the slot's reference profile (the :profile form on the vapor; bookkeeping, it spreads the border-made error over the patch): :off (absent key, the default, bitwise) or :profile; independent of nest_mass_refit; the condensate is not touched (nest_mass_refit.jl, nesting.jl)"),
    :nest_border_relax        => (Float64, "nested runs: the relaxed child border, the child's own weight per refit a in [0, 1): border trio <- (1 - a) parent payload + a (the child's free-fit trio of this step's B), per R3X side, slot and block; e-folding ts_child/(1 - a); absent = 0, the per-step reset, bitwise (nest_border_relax.jl, nesting.jl)"),
    :nest_interface_bookings  => (Symbol, "nested runs: the conservative interface bookings: every parent removes its collar transfer on its interface zone and books its child's face flux and pin error one window late (rho_d, E_t, the vapor and the MYNN TKE slot), with the partner in p and Q_ss that holds R = E_t - E_implied; the census adds what is in transit: :off (absent key, the default, bitwise) or :conservative (nest_interface_bookings.jl, nesting.jl)"),
    :nest_mass_refit_vars     => (Vector{String}, "nested runs: the slots the mass-constrained refit acts on; absent = [rho_d, E_t] on the moist-compressible sets (library and test use; a slot with an i-leg positivity bound is refused) (nest_mass_refit.jl)"),
    :wt_substeps              => (Union{Int,Symbol}, "FV/DG water transport: the number m of SSP-RK3 steps the condensate transport takes inside one model step: 1 (absent key) = one step, the code without the option, bitwise (the config default numerics.wt_substeps is :auto); an integer m > 1 = m steps of ts/m on the one dry-air mass flux the closure diagnoses for the whole step (the dry density linear through the sub-steps, the fall speeds held at state n, the surface and energy ledgers on the mean of the sub-steps' sedimentation fluxes): the transport half of a split time step; :auto = every step the smallest m whose sub-step outflow Courant number is at or below wt_substeps_courant (m = 1 is the unsplit step, bitwise), capped by wt_substeps_max. The microphysics is NOT sub-stepped; inert (said once) on spline water (water_transport_model.jl `_fvw_nsub`, `_fvw_substeps!`)"),
    :wt_substeps_max          => (Int, "FV/DG water transport, wt_substeps = :auto: the largest m a step may take (default 8); a step that needs more stops with the Courant error naming the number, the m and the sub-cell (water_transport_model.jl `_fvw_nsub`)"),
    :wt_substeps_courant      => (Float64, "FV/DG water transport, wt_substeps = :auto: the target outflow Courant number of one sub-step, in (0, 0.5] (default 0.4; 0.5 is the positivity bound wt_ssprk3! enforces on every sub-step) (water_transport_model.jl `_fvw_nsub`)"),
    :l_q_reference_ts         => (Float64, "the spline filter defined PER UNIT TIME: T_ref [s] > 0 scales every filter length of a patch by (ts/T_ref)^(1/6), ts that patch's own time step, so eps_q = (l_q dx/2pi)^6 per step is eps_q(T_ref) * ts/T_ref (the per-step refit then filters the same amount per unit time at any ts); absent / 0 = l_q applied per step as configured (the config default numerics.l_q_reference_ts is 1.0) (config_build.jl `l_q_per_time`, nesting.jl `build_nest`)"),
    :fv_nonfinite_trap        => (Bool, "diagnostic: under options[:water_transport] != :spline, stop at the first non-finite value after the columns, the FV transport or the FV store, naming the stage, slot and point (water_transport_model.jl)"),
    :water_transport          => (Symbol, "water transport: :spline (default; every water slot is a spline slot with the per-step refit), :fv_condensate (THE WORKING FV CONFIGURATION: cloud, rain and ice moments carried by sub-cell finite volume with SSP-RK3, dry-mass-consistent fluxes and shared moment limiting, the vapor a spline slot with Q_ss; moist_compressible_XZ / _axisym on RiRk or moist_compressible_RRR on RRR, condensate transforms :none), :dg_condensate (the same with DG-P2 sub-cell fluxes and an a posteriori FV fallback), or the EXPERIMENTAL all-water :fv / :dg (vapor on FV/DG as well; the spline Q_ss decouples from the FV vapor, measured 2-4e-3 kg/m3 against 1e-4) (water_transport.jl, water_transport_model.jl)"),
    :water_budget_trace       => (Int, "water-budget print interval [steps]; 0 = off (moist_compressible.jl)"),
    :stiffness_trace          => (Int, "stiffness-census print interval [steps]; 0 = off (moist_compressible.jl)"),
    :energy_budget            => (Bool, "per-operator budget of R = E_t - E_implied and of the partition gap X = rho_w - sum_k recovered rho_k (rho_t the derived rho_d + rho_w): each stage of the column step booked as a finite difference of the column integral, written per output time to energy_budget.csv beside the NetCDF output with a closure row (sum of stages = actual change); default false, which never calls the hooks; refused with exact_si (energy_budget.jl, moist_compressible.jl)"),
    :u_max                    => (Float64, "timestep advisory: expected peak horizontal wind [m/s] (reference_state.jl)"),
    :w_max                    => (Float64, "timestep advisory: expected peak vertical wind [m/s] (reference_state.jl)"),
    :bl_K_ref                 => (Float64, "timestep advisory: reference BL eddy diffusivity [m^2/s] (reference_state.jl)"),
    :state_deviation          => (Float64, "timestep advisory: convective-ceiling target delta (reference_state.jl)"))

"""
    RETIRED_OPTION_KEYS

Option keys `src/` still looks for only to refuse them (tombstones): key → why. Refused in
`[extra.options]` with the reason, and allow-listed by the registry grep test.
"""
const RETIRED_OPTION_KEYS = Dict{Symbol,String}(
    :vapor_retrieval => "retired: rho_v is prognostic (moist_compressible.jl tombstone)")

"""
    KNOWN_PHYSICAL_KEYS

Every `physical_params` key read in `src/`: key → `(expected type, one-line description
with the reading file)`. `physical_params` is a `Dict{Symbol,Float64}`, so every settable
key is a number. No defaults (they differ per equation set).
"""
const KNOWN_PHYSICAL_KEYS = Dict{Symbol,Tuple{Type,String}}(
    # ── mixing
    :Khdiff        => (Float64, "horizontal momentum eddy viscosity [m^2/s]; required key (moist_compressible.jl, primitive_equations.jl)"),
    :Kvdiff        => (Float64, "vertical momentum eddy viscosity [m^2/s]; required key (moist_compressible.jl, exact_si.jl)"),
    :Khdiff_heat   => (Float64, "horizontal heat diffusivity [m^2/s]; < 0 = Smagorinsky K/Pr_t (moist_compressible.jl)"),
    :Kvdiff_heat   => (Float64, "vertical heat diffusivity [m^2/s]; default Kvdiff (moist_compressible.jl, exact_si.jl)"),
    :Khdiff_water  => (Float64, "horizontal water diffusivity [m^2/s], every water species and ice moment; < 0 = Smagorinsky K/Sc_t (moist_compressible.jl)"),
    :Kvdiff_water  => (Float64, "RETIRED (Stage 4): the implicit water diffusion solved the deleted rho_t slot as the total water; > 0 is refused (si_water_slaving.jl)"),
    :Pr_t          => (Float64, "turbulent Prandtl number for Smagorinsky heat mixing (moist_compressible.jl)"),
    :Sc_t          => (Float64, "turbulent Schmidt number for Smagorinsky water mixing (moist_compressible.jl)"),
    :Ls            => (Float64, "Smagorinsky length scale [m]; > 0 = this absolute length on every patch, 0 = C_s * each patch's cell width (moist_compressible.jl)"),
    :C_s           => (Float64, "Smagorinsky constant; read only when Ls is 0 or absent, then > 0 turns Smagorinsky on with length C_s * (patch i-cell width) (moist_compressible.jl)"),
    :K_min         => (Float64, "Smagorinsky viscosity floor [m^2/s] (moist_compressible.jl)"),
    :l_inf         => (Float64, "Louis asymptotic mixing length [m] (moist_compressible.jl)"),
    :mynn_K_max    => (Float64, "counted safety cap on the MYNN exchange coefficient [m^2/s] (mynn_state.jl)"),
    # ── sponge, rotation, geometry
    :alpha         => (Float64, "Rayleigh sponge coefficient [1/s] (moist_compressible.jl, primitive_equations.jl)"),
    :z_damp        => (Float64, "bottom of the Rayleigh sponge [m] (moist_compressible.jl, primitive_equations.jl)"),
    :f             => (Float64, "Coriolis parameter [1/s] (moist_compressible.jl, primitive_equations.jl)"),
    :Omega         => (Float64, "rotation rate [1/s] for the RRR spherical-shell Coriolis (mc_geometry.jl)"),
    :sphere_radius => (Float64, "shallow-atmosphere metric radius [m] (mc_geometry.jl)"),
    # ── surface
    :SST           => (Float64, "sea-surface temperature [K] (moist_compressible.jl, mc_surface_layer.jl)"),
    :Cd            => (Float64, "drag coefficient; negative = Komori wind-dependent drag (mc_surface_layer.jl, primitive_equations.jl)"),
    :Ck            => (Float64, "enthalpy/moisture exchange coefficient (mc_surface_layer.jl, primitive_equations.jl)"),
    :U_min         => (Float64, "gustiness floor on the surface wind speed [m/s] (mc_surface_layer.jl)"),
    :sfc_wind_factor => (Float64, "multiplier from the lowest-level wind to the 10 m wind (mc_surface_layer.jl)"),
    # ── microphysics
    :tau_qss       => (Float64, "QSS relaxation timescale [s] (moist_compressible.jl)"),
    :tau_rho_v_rec => (Float64, "RETIRED with the vapor reconciliation nudge (Stage 4): the key is refused (si_water_slaving.jl)"),
    :N_0           => (Float64, "rain DSD intercept [1/m^4] (moist_compressible.jl, netcdf_output.jl)"),
    :N_r           => (Float64, "single-moment rain number parameter (moist_compressible.jl)"),
    :condensate_mu => (Float64, "bhyp width for cloud [kg/m^3] (moist_compressible.jl, netcdf_output.jl)"),
    :rain_mu       => (Float64, "bhyp width for rain [kg/m^3] (moist_compressible.jl, netcdf_output.jl)"),
    :vapor_mu      => (Float64, "bhyp width for the vapor [kg/m^3], default 1e-9; refused above 1e-2 of the driest reference vapor (moist_compressible.jl, netcdf_output.jl)"),
    :tke_mu        => (Float64, "bhyp width for the MYNN TKE [J/m^3] under options[:tke_transform] = :bhyp, default 1e-7; refused above 1e-2 of the closure floor rho_t*QKEMIN/2 below 6 km (moist_compressible.jl)"),
    :mu_rain_n     => (Float64, "bhyp width for rain number [1/m^3] (moist_compressible.jl, netcdf_output.jl)"),
    :max_N_c       => (Float64, "cloud droplet number [1/cm^3] for ISHMAEL autoconversion (moist_compressible.jl, netcdf_output.jl)"),
    :tau_activation   => (Float64, "ice activation timescale [s] (moist_compressible.jl)"),
    :tau_homogeneous  => (Float64, "homogeneous freezing timescale [s] (moist_compressible.jl)"),
    :ice_freezing_crystal_mass => (Float64, "homogeneous-freezing crystal mass [kg]: a frozen cloud droplet becomes one crystal of its own mass, never lighter than this; default the reader's floor crystal ISHMAEL_M_FLOOR = 3.70e-12; refused below it (moist_compressible.jl)"),
    :tau_varcheck     => (Float64, "ISHMAEL var_check relaxation timescale [s] (moist_compressible.jl)"),
    :tau_ice_anchor   => (Float64, "RETIRED with the ice-anchor removal source (Stage 5): the key is refused (si_water_slaving.jl)"),
    :tau_lobe         => (Float64, "lobe relaxation timescale [s] of options[:lobe_relaxation]; default 10 (moist_compressible.jl)"),
    :tau_ice_population => (Float64, "ice population source timescale [s] (moist_compressible.jl)"),
    :tau_rain_population => (Float64, "rain population source timescale [s] of options[:rain_population_source]; default tau_ice_population (10 s); Inf = the diagnosed population without the source (moist_compressible.jl)"),
    :ishmael_tables_path => (String, "ISHMAEL collection tables file; NOT settable: physical_params is Dict{Symbol,Float64} (semiimplicit.jl)"),
    # ── radiation
    :latitude      => (Float64, "latitude for the solar geometry [deg] (radiation_state.jl, radiation.jl)"),
    :longitude     => (Float64, "longitude for the solar geometry [deg] (radiation_state.jl)"),
    :start_doy     => (Float64, "day of year at t = 0 (radiation_state.jl)"),
    :start_hour    => (Float64, "UTC hour at t = 0 (radiation_state.jl)"),
    :solar_constant => (Float64, "solar constant [W/m^2] (radiation_state.jl)"),
    :cos_zenith    => (Float64, "fixed-sun cosine of the zenith angle (radiation_state.jl)"),
    :sw_toa_flux   => (Float64, "fixed-sun TOA shortwave flux [W/m^2] (radiation_state.jl)"),
    :sfc_albedo    => (Float64, "surface albedo (radiation_state.jl, radiation.jl)"),
    :sfc_emissivity => (Float64, "surface emissivity (radiation_state.jl, radiation.jl)"),
    :T_sfc         => (Float64, "radiative surface temperature [K]; default the SST (radiation.jl)"),
    :radiation_prescribed_rate => (Float64, "prescribed radiative heating [K/day], negative = cooling (radiation.jl)"),
    :radiation_q_min => (Float64, "cloud-optics mixing-ratio threshold [kg/kg] (radiation_cloud_optics.jl)"),
    :cloud_k_factor  => (Float64, "Martin et al. effective-radius k factor (radiation_cloud_optics.jl)"),
    :co2_ppm       => (Float64, "CO2 volume mixing ratio [ppm] (radiation_rrtmgp.jl)"),
    :ch4_ppb       => (Float64, "CH4 volume mixing ratio [ppb] (radiation_rrtmgp.jl)"),
    :n2o_ppb       => (Float64, "N2O volume mixing ratio [ppb] (radiation_rrtmgp.jl)"),
    :o2_vmr        => (Float64, "O2 volume mixing ratio (radiation_rrtmgp.jl)"),
    :n2_vmr        => (Float64, "N2 volume mixing ratio (radiation_rrtmgp.jl)"),
    :cfc11_ppt     => (Float64, "CFC-11 volume mixing ratio [ppt] (radiation_rrtmgp.jl)"),
    :cfc12_ppt     => (Float64, "CFC-12 volume mixing ratio [ppt] (radiation_rrtmgp.jl)"),
    # ── legacy equation sets (shallow water, TC boundary layer, primitive equations, test models)
    :c_0           => (Float64, "linear advection speed [m/s] (testModels.jl)"),
    :g             => (Float64, "gravity [m/s^2] (shallowWaterModels.jl, primitive_equations.jl)"),
    :h             => (Float64, "slab boundary-layer depth [m] (tcblModels.jl)"),
    :H             => (Float64, "shallow-water mean depth [m] (shallowWaterModels.jl)"),
    :Hb            => (Float64, "two-way model boundary-layer depth [m] (shallowWaterModels.jl)"),
    :Hfree         => (Float64, "two-way model free-atmosphere depth [m] (shallowWaterModels.jl)"),
    :K             => (Float64, "shallow-water eddy viscosity [m^2/s] (shallowWaterModels.jl)"),
    :Kh            => (Float64, "legacy horizontal diffusivity [m^2/s] (shallowWaterModels.jl, tcblModels.jl, primitive_equations.jl)"),
    :Kv_mudiff     => (Float64, "primitive equations: vertical mu diffusivity (primitive_equations.jl)"),
    :K_min_bl      => (Float64, "PV-mixing model: boundary-layer viscosity floor [m^2/s] (shallowWaterModels.jl)"),
    :K_min_free    => (Float64, "PV-mixing model: free-atmosphere viscosity floor [m^2/s] (shallowWaterModels.jl)"),
    :Ls_bl         => (Float64, "PV-mixing model: boundary-layer mixing length [m] (shallowWaterModels.jl)"),
    :Ls_free       => (Float64, "PV-mixing model: free-atmosphere mixing length [m] (shallowWaterModels.jl)"),
    :S1            => (Float64, "two-way model heating amplitude (shallowWaterModels.jl)"),
    :S1_sigma      => (Float64, "PV-mixing model: stochastic heating amplitude (shallowWaterModels.jl)"),
    :sponge_width  => (Float64, "PV-mixing model: outer sponge width [m]; 0/absent = off (shallowWaterModels.jl)"),
    :sponge_tau    => (Float64, "PV-mixing model: outer sponge time scale [s] (shallowWaterModels.jl)"),
    :sponge_radius => (Float64, "PV-mixing model: outer edge of the sponge zone [m] (shallowWaterModels.jl)"),
    :sponge_S1_taper => (Float64, "PV-mixing model: mass sink tapered by 1 - s(r) in the sponge, 1 (default) or 0 (shallowWaterModels.jl)"),
    :sst           => (Float64, "primitive equations: sea-surface temperature [K] (primitive_equations.jl)"),
    :Um            => (Float64, "translation speed, x [m/s] (shallowWaterModels.jl, primitive_equations.jl)"),
    :Vm            => (Float64, "translation speed, y [m/s] (shallowWaterModels.jl, primitive_equations.jl)"),
    :z_ref_level   => (Float64, "primitive equations: surface-layer reference height [m] (primitive_equations.jl)"))

"""
    OWNED_OPTION_KEYS

`options` keys a typed section produces at build: key → the config field that owns it.
Refused in `[extra.options]`, so there is exactly one way to set each.
"""
const OWNED_OPTION_KEYS = Dict{Symbol,String}(
    :semiimplicit              => "(always on for moist_compressible)",
    :step_offset               => "(set at restart from the checkpoint's restart state, src/restart_state.jl)",
    :exact_reference_state     => "reference_state.exact",
    :consistent_qss_reference  => "reference_state.consistent_qss",
    :hydrostatic_reference     => "reference_state.hydrostatic",
    :ice_microphysics          => "physics.microphysics.ice",
    :rain_moments              => "physics.microphysics.rain_moments",
    :precipitation             => "physics.microphysics.precipitation",
    :condensation              => "physics.microphysics.condensation",
    :ice_prandtl_cp            => "physics.microphysics.ice_prandtl_cp",
    :ice_melt_capacitance      => "physics.microphysics.ice_melt_capacitance",
    :fallout_heating           => "physics.microphysics.fallout_heating",
    :condensate_transform      => "physics.microphysics.condensate_transform",
    :rain_transform            => "physics.microphysics.rain_transform",
    :vapor_transform           => "physics.microphysics.vapor_transform",
    :rain_number_transform     => "physics.microphysics.rain_number_transform",
    :ice_transform             => "physics.microphysics.ice_transform",
    :mynn                      => "physics.boundary_layer.scheme",
    :louis_bl                  => "physics.boundary_layer.scheme",
    :vertical_mixing           => "physics.boundary_layer.scheme",
    :mynn_interval             => "physics.boundary_layer.mynn_interval",
    :mynn_edmf                 => "physics.boundary_layer.mynn_edmf",
    :mynn_fidelity             => "physics.boundary_layer.mynn_fidelity",
    :mynn_init                 => "physics.boundary_layer.mynn_init",
    :tke_transform             => "physics.boundary_layer.tke_transform",
    :bl_heat_flux_form         => "physics.boundary_layer.heat_flux_form",
    :surface_fluxes            => "physics.surface.fluxes",
    :sfc_z0                    => "physics.surface.roughness",
    :sfc_stability             => "physics.surface.stability",
    :radiation                 => "physics.radiation.scheme",
    :radiation_method          => "physics.radiation.method",
    :radiation_forcing         => "physics.radiation.forcing",
    :radiation_interval        => "physics.radiation.interval",
    :radiation_z_max           => "physics.radiation.z_max",
    :solar                     => "physics.radiation.solar",
    :state_dependent_si        => "numerics.state_dependent_si",
    :exact_si                  => "numerics.exact_si",
    :horizontal_semiimplicit   => "numerics.horizontal_semiimplicit",
    :wall_bc_tau               => "numerics.wall_bc_tau",
    :cfl_interval              => "numerics.cfl_interval",
    :temperature               => "numerics.temperature",
    :si_water_slots            => "numerics.si_water_slots",
    :water_transport           => "numerics.water_transport",
    :si_constrained_galerkin   => "numerics.si_constrained_galerkin",
    :nest_mass_refit           => "numerics.nest_mass_refit",
    :nest_water_refit          => "numerics.nest_water_refit",
    :nest_border_relax         => "numerics.nest_border_relax",
    :nest_interface_bookings   => "numerics.nest_interface_bookings",
    :condensate_energy_carry   => "numerics.condensate_energy_carry",
    :vapor_refit               => "numerics.vapor_refit",
    :sponge_wind_target        => "physics.sponge.wind_target",
    :sponge_wind_profile       => "(captured by initialize_model for physics.sponge.wind_target, src/sponge_wind.jl)",
    :dg_limiter                => "numerics.dg_limiter",
    :wt_ratio_reconstruction   => "numerics.wt_ratio_reconstruction",
    :lateral_zone              => "boundary_conditions.lateral_zone",
    :lateral_zone_target       => "(captured by initialize_model for [boundary_conditions.lateral_zone], src/lateral_zone.jl)",
    :wt_substeps               => "numerics.wt_substeps",
    :wt_substeps_max           => "numerics.wt_substeps_max",
    :wt_substeps_courant       => "numerics.wt_substeps_courant",
    :l_q_reference_ts          => "numerics.l_q_reference_ts",
    :output_formats            => "output.formats",
    :netcdf_grid               => "output.netcdf_grid",
    :netcdf_subcells           => "output.netcdf_subcells",
    :netcdf_derivatives        => "output.netcdf_derivatives",
    :mynn_output               => "output.sidecars",
    :radiation_output          => "output.sidecars",
    :state_minima_trace        => "diagnostics.state_minima_trace",
    :water_budget_trace        => "diagnostics.water_budget_trace",
    :stiffness_trace           => "diagnostics.stiffness_trace",
    :mynn_trace                => "diagnostics.mynn_trace",
    :radiation_trace           => "diagnostics.radiation_trace",
    :radiation_trace_sw        => "diagnostics.radiation_trace_sw",
    :u_max                     => "diagnostics.timestep_advisory.u_max",
    :w_max                     => "diagnostics.timestep_advisory.w_max",
    :bl_K_ref                  => "diagnostics.timestep_advisory.bl_K_ref",
    :state_deviation           => "diagnostics.timestep_advisory.state_deviation")

"""
    OWNED_PHYSICAL_KEYS

`physical_params` keys a typed section produces at build: key → the config field that owns
it. Refused in `[extra.physical_params]`. `:Kvdiff`, `:Kvdiff_heat` and `:Kvdiff_water` are
deliberately NOT owned: the build writes them as 0.0 (vertical mixing belongs to the BL
scheme) and `[extra.physical_params]` is the documented way to override them.
"""
const OWNED_PHYSICAL_KEYS = Dict{Symbol,String}(
    :Khdiff         => "physics.horizontal_mixing.K",
    :Khdiff_heat    => "physics.horizontal_mixing.heat",
    :Khdiff_water   => "physics.horizontal_mixing.water",
    :Pr_t           => "physics.horizontal_mixing.Pr_t",
    :Sc_t           => "physics.horizontal_mixing.Sc_t",
    :Ls             => "physics.horizontal_mixing.Ls",
    :C_s            => "physics.horizontal_mixing.C_s",
    :K_min         => "physics.horizontal_mixing.K_min",
    :l_inf          => "physics.boundary_layer.l_inf",
    :mynn_K_max     => "physics.boundary_layer.K_max",
    :alpha          => "physics.sponge.alpha",
    :z_damp         => "physics.sponge.z_damp",
    :f              => "environment.f_latitude",
    :SST            => "environment.sst",
    :Cd             => "physics.surface.Cd",
    :Ck             => "physics.surface.Ck",
    :U_min          => "physics.surface.U_min",
    :tau_qss        => "physics.microphysics.tau_qss",
    :ice_freezing_crystal_mass => "physics.microphysics.ice_freezing_crystal_mass",
    :N_r            => "physics.microphysics.N_r",
    :N_0            => "physics.microphysics.N_0",
    :condensate_mu  => "physics.microphysics.condensate_mu",
    :rain_mu        => "physics.microphysics.rain_mu",
    :vapor_mu       => "physics.microphysics.vapor_mu",
    :tke_mu         => "physics.boundary_layer.tke_mu",
    :latitude       => "physics.radiation.latitude",
    :start_doy      => "physics.radiation.start_doy",
    :start_hour     => "physics.radiation.start_hour",
    :sfc_albedo     => "physics.radiation.albedo",
    :sfc_emissivity => "physics.radiation.emissivity")

# ── Value coercion ────────────────────────────────────────────────────────────────
#
# TOML has no Symbol, writes `inf` for Inf, and cannot tell a caller's `300` from `300.0`.
# `_coerce(T, v, where)` turns a parsed TOML value into the Julia type the struct field or
# registry entry wants, and errors naming the full key (`physics.radiation.interval`)
# otherwise. `Bool <: Integer` in Julia, so every numeric branch excludes it explicitly:
# `alpha = true` must be an error, not 1.0.

_is_number(v) = v isa Real && !(v isa Bool)

function _parse_inf(v::AbstractString)
    s = lowercase(strip(v))
    s in ("inf", "+inf") && return Inf
    s == "-inf" && return -Inf
    return nothing
end

_type_error(where, v, what) =
    error("config: $where = $(repr(v)) has the wrong type; expected $what")

function _coerce(::Type{Float64}, v, where)
    _is_number(v) && return Float64(v)
    if v isa AbstractString
        x = _parse_inf(v)
        x === nothing || return x
    end
    _type_error(where, v, "a number (\"inf\" allowed)")
end
_coerce(::Type{Int}, v, where) =
    (v isa Integer && !(v isa Bool)) ? Int(v) : _type_error(where, v, "an integer")
_coerce(::Type{Bool}, v, where) = v isa Bool ? v : _type_error(where, v, "true or false")
_coerce(::Type{String}, v, where) =
    (v isa AbstractString || v isa Symbol) ? String(string(v)) : _type_error(where, v, "a string")
_coerce(::Type{Symbol}, v, where) =
    (v isa AbstractString || v isa Symbol) ? Symbol(v) : _type_error(where, v, "a string")
function _coerce(::Type{Vector{T}}, v, where) where {T}
    v isa AbstractVector || _type_error(where, v, "an array")
    return T[_coerce(T, e, "$where[$i]") for (i, e) in enumerate(v)]
end
function _coerce(::Type{Dict{String,Dict{String,String}}}, v, where)
    v isa AbstractDict || _type_error(where, v, "a table of {side = \"bc\"} tables")
    out = Dict{String,Dict{String,String}}()
    for (var, sides) in v
        sides isa AbstractDict || _type_error("$where.$var", sides, "a table {side = \"bc\"}")
        out[string(var)] = Dict{String,String}(string(k) => _coerce(String, x, "$where.$var.$k")
                                               for (k, x) in sides)
    end
    return out
end
function _coerce(::Type{Dict{String,Float64}}, v, where)
    v isa AbstractDict || _type_error(where, v, "a table of numbers")
    return Dict{String,Float64}(string(k) => _coerce(Float64, x, "$where.$k") for (k, x) in v)
end
_coerce(::Type{Union{Nothing,Float64}}, v, where) = _coerce(Float64, v, where)
# an integer or a keyword (`numerics.wt_substeps`: m >= 1 or "auto"; the value is checked by
# `validate`, the reader `wt_substeps` refuses anything else)
_coerce(::Type{Union{Int,Symbol}}, v, where) =
    (v isa Integer && !(v isa Bool)) ? Int(v) :
    (v isa AbstractString || v isa Symbol) ? Symbol(v) :
    _type_error(where, v, "an integer or a keyword string")
_coerce(::Type{Union{Symbol,Vector{Symbol}}}, v, where) =
    v isa AbstractVector ? _coerce(Vector{Symbol}, v, where) : _coerce(Symbol, v, where)
_coerce(::Type{Union{Nothing,LateralZoneSection}}, v, where) = _coerce(LateralZoneSection, v, where)
_coerce(::Type{T}, v, where) where {T<:AbstractConfigSection} =
    v isa AbstractDict ? from_dict(T, v, where) : _type_error(where, v, "a table [$where]")

# ── Extra: the validated escape hatch ─────────────────────────────────────────────

function _checked_extra(extra::Extra)
    opts = Dict{Symbol,Any}()
    for (k, v) in extra.options
        where = "extra.options.$k"
        haskey(RETIRED_OPTION_KEYS, k) &&
            error("config: $where is refused: $(RETIRED_OPTION_KEYS[k])")
        haskey(KNOWN_OPTION_KEYS, k) || error("config: $where is not an options key " *
            "Scythe reads (KNOWN_OPTION_KEYS); check the spelling")
        haskey(OWNED_OPTION_KEYS, k) && error("config: $where is set by the typed config " *
            "($(OWNED_OPTION_KEYS[k])); set it there, not in [extra.options]")
        opts[k] = _coerce(KNOWN_OPTION_KEYS[k][1], v, where)
    end
    for k in keys(extra.physical_params)
        where = "extra.physical_params.$k"
        haskey(KNOWN_PHYSICAL_KEYS, k) || error("config: $where is not a physical_params " *
            "key Scythe reads (KNOWN_PHYSICAL_KEYS); check the spelling")
        haskey(OWNED_PHYSICAL_KEYS, k) && error("config: $where is set by the typed config " *
            "($(OWNED_PHYSICAL_KEYS[k])); set it there, not in [extra.physical_params]")
    end
    return Extra(options = opts, physical_params = copy(extra.physical_params))
end

# ── Dict → struct ─────────────────────────────────────────────────────────────────

"""
    MOVED_KEYS

Config keys that moved to another section: old full key → new full key. `load_config`
refuses the old spelling with a pointer to the new one instead of a bare unknown-key error
(plus the `MOVED_KEY_NOTES` entry, if any).
"""
const MOVED_KEYS = Dict{String,String}(
    "grid.lateral"                  => "boundary_conditions.lateral",
    "numerics.wall_bc"              => "boundary_conditions.vertical_scalars",
    "numerics.sedimentation_top_bc" => "boundary_conditions.sedimentation_lid")

"""
    RETIRED_CONFIG_KEYS

Config keys that no longer exist: full key → why. `load_config` refuses them with the reason
instead of a bare unknown-key error.
"""
const RETIRED_CONFIG_KEYS = Dict{String,String}(
    "numerics.water_anchor" => "Stage 4 of the rho_t retirement deleted the prognostic rho_t " *
        "slot: the total density every reader takes is always the derived rho_d + " *
        "sum_k alpha_k nu_k (the :slot lineage is in git history, Stage 3, development " *
        "bf577b2). Remove the key")

"What a `MOVED_KEYS` refusal adds when the new key does not carry the old meaning alone."
const MOVED_KEY_NOTES = Dict{String,String}(
    "numerics.wall_bc" => "; it set the ground AND the lid, `vertical_scalars` is the ground " *
        "only: set `boundary_conditions.vertical_scalars_lid` to the same value for the old " *
        "behaviour (the lid default is natural)")

"""
    from_dict(T, d, path = "") -> T

Convert a parsed TOML table into config section `T` (or `RunConfig`). Unknown keys are
errors naming the section; values are coerced to the field types (Int → Float64, String →
Symbol, `"inf"` → `Inf`); absent keys keep their defaults. Path fields must already be
absolute or are resolved against the working directory (`load_config` resolves them
against their source file first).
"""
function from_dict(::Type{T}, d::AbstractDict, path::AbstractString = "") where {T<:AbstractConfigSection}
    names = fieldnames(T)
    kw = Dict{Symbol,Any}()
    for (k, v) in d
        s = Symbol(k)
        full = _join_path(path, k)
        haskey(MOVED_KEYS, full) && error("config: `$full` has moved to " *
            "`$(MOVED_KEYS[full])` (same values); set it there" * get(MOVED_KEY_NOTES, full, ""))
        haskey(RETIRED_CONFIG_KEYS, full) &&
            error("config: `$full` is retired: $(RETIRED_CONFIG_KEYS[full])")
        s in names || error("config: unknown key `$k` in [$(isempty(path) ? "top level" : path)]; " *
                            "valid keys: " * join(string.(names), ", "))
        # `numerics.l_q_reference_ts = "off"` is 0 (the filter per step, as before the defaults flip)
        (T === Numerics && s === :l_q_reference_ts && v isa AbstractString &&
         lowercase(v) == "off") && (v = 0.0)
        kw[s] = _coerce(fieldtype(T, s), v, _join_path(path, k))
    end
    return T(; kw...)
end

function from_dict(::Type{Extra}, d::AbstractDict, path::AbstractString = "extra")
    opts = Dict{Symbol,Any}()
    phys = Dict{Symbol,Float64}()
    for (k, v) in d
        where = _join_path(path, k)
        v isa AbstractDict || _type_error(where, v, "a table [$where]")
        if k == "options"
            for (ok, ov) in v
                opts[Symbol(ok)] = ov      # typed by `_checked_extra` against the registry
            end
        elseif k == "physical_params"
            for (pk, pv) in v
                w = "$where.$pk"
                x = _is_number(pv) ? Float64(pv) :
                    pv isa AbstractString ? _parse_inf(pv) : nothing
                x === nothing && error("config: $w = $(repr(pv)) is not a number; " *
                                       "physical_params holds numbers only")
                phys[Symbol(pk)] = x
            end
        else
            error("config: unknown key `$k` in [$path]; valid keys: options, physical_params")
        end
    end
    return Extra(options = opts, physical_params = phys)
end

# ── Paths ─────────────────────────────────────────────────────────────────────────
#
# The three path-valued fields, as TOML key paths. `load_config` resolves them in each
# parsed file against THAT file's directory before merging, which is the same as tracking
# the source file of every key through the merge but cannot get out of step with it.

const PATH_FIELDS = (("output", "dir"), ("reference_state", "sounding"),
                     ("initial_conditions", "file", "paths"))

"""
    _resolve_config_path(p, base) -> String

`""` stays `""` (no file); `@scythe/…` expands to `pkgdir(Scythe)`; `~` expands; anything
else relative is joined to `base`. The result is normalized and absolute.
"""
function _resolve_config_path(p::AbstractString, base::AbstractString)
    isempty(p) && return ""
    q = startswith(p, "@scythe/") ? joinpath(pkgdir(Scythe), p[length("@scythe/")+1:end]) :
        expanduser(p)
    return normpath(isabspath(q) ? q : joinpath(base, q))
end

function _resolve_path_fields!(d::AbstractDict, base::AbstractString)
    for keypath in PATH_FIELDS
        t = d
        for k in keypath[1:end-1]
            t = get(t, k, nothing)
            t isa AbstractDict || break
        end
        t isa AbstractDict || continue
        leaf = keypath[end]
        haskey(t, leaf) || continue
        v = t[leaf]
        if v isa AbstractString
            t[leaf] = _resolve_config_path(v, base)
        elseif v isa AbstractVector && all(e -> e isa AbstractString, v)
            t[leaf] = String[_resolve_config_path(e, base) for e in v]
        end   # a wrong type is left for from_dict to refuse with the key named
    end
    return d
end

# ── TOML front end ────────────────────────────────────────────────────────────────

"Merge `b` into `a`: tables merge recursively, scalars and arrays replace."
function _deep_merge!(a::AbstractDict, b::AbstractDict)
    for (k, v) in b
        if v isa AbstractDict && get(a, k, nothing) isa AbstractDict
            _deep_merge!(a[k], v)
        else
            a[k] = deepcopy(v)
        end
    end
    return a
end

"""
    parse_set(s) -> Dict{String,Any}

One `--set a.b.c=rhs` string as a nested table. `rhs` is parsed as a TOML value
(`TOML.parse("v = " * rhs)`) and falls back to the bare string, so `scheme=louis`,
`ts=0.25`, `num_cells=[15,15,15]` and `K_max=inf` all work unquoted.
"""
function parse_set(s::AbstractString)
    i = findfirst('=', s)
    i === nothing && error("config: --set $(repr(s)) is not of the form key.path=value")
    key = strip(s[1:prevind(s, i)])
    rhs = strip(s[nextind(s, i):end])
    parts = split(key, '.')
    (isempty(key) || any(isempty, parts)) && error("config: --set $(repr(s)) has an empty key")
    value = try
        TOML.parse("v = " * rhs)["v"]
    catch
        String(rhs)
    end
    d = Dict{String,Any}(String(parts[end]) => value)
    for p in reverse(parts[1:end-1])
        d = Dict{String,Any}(String(p) => d)
    end
    return d
end

"""
    PROMOTED_EXTRA_OPTIONS

Option keys that were set in `[extra.options]` before they had a typed key, and the key they have now:
[`load_config`](@ref) moves the old spelling there, so an older case or run tree still loads.
"""
const PROMOTED_EXTRA_OPTIONS = Dict("dg_limiter" => ("numerics", "dg_limiter"),
                                    "wt_ratio_reconstruction" => ("numerics", "wt_ratio_reconstruction"))

"Move the [`PROMOTED_EXTRA_OPTIONS`](@ref) of a merged config; both spellings with two values are refused."
function _promote_extra_options!(d::AbstractDict)
    opts = get(get(d, "extra", Dict()), "options", nothing)
    opts isa AbstractDict || return d
    for (k, (sec, f)) in PROMOTED_EXTRA_OPTIONS
        haskey(opts, k) || continue
        v = pop!(opts, k)
        t = get!(() -> Dict{String,Any}(), d, sec)
        (t isa AbstractDict && haskey(t, f) && t[f] != v) && error("config: extra.options.$k = " *
            "$(repr(v)) and $sec.$f = $(repr(t[f])) are the same setting; keep $sec.$f")
        t isa AbstractDict && (t[f] = v)
    end
    return d
end

"""
    load_config(paths...; set = String[]) -> RunConfig

Read one or more TOML files, later files overlaying earlier ones (tables merge
recursively, scalars and arrays replace), then apply each `set` string (`"a.b.c=value"`,
see [`parse_set`](@ref)) in order, and convert to a validated [`RunConfig`](@ref). Keys
absent everywhere take the struct defaults. Path fields resolve against the directory of
the file that set them; `set` paths against the working directory; `@scythe/` against the
package root.

The launcher (`simulations/<case>/run.jl`, [`parse_launcher_args`](@ref)) takes ONE file:
a run is one config file, written out resolved into its root as `scythe_config.toml`.
Several `paths` are for programmatic use (the equivalence tests stack legacy-pin files).
"""
function load_config(paths::AbstractString...; set::AbstractVector{<:AbstractString} = String[])
    merged = Dict{String,Any}()
    for p in paths
        ap = abspath(p)
        isfile(ap) || error("config: file not found: $ap")
        d = TOML.parsefile(ap)
        _resolve_path_fields!(d, dirname(ap))
        _deep_merge!(merged, d)
    end
    for s in set
        _deep_merge!(merged, _resolve_path_fields!(parse_set(s), pwd()))
    end
    _promote_extra_options!(merged)
    return from_dict(RunConfig, merged, "")
end

# ── Struct → TOML ─────────────────────────────────────────────────────────────────

_toml_value(v::Symbol) = string(v)
_toml_value(v::AbstractVector{Symbol}) = String[string(e) for e in v]
_toml_value(v::AbstractConfigSection) = to_dict(v)
_toml_value(v::AbstractDict) = Dict{String,Any}(string(k) => _toml_value(x) for (k, x) in v)
_toml_value(v) = v

"""
    to_dict(cfg) -> Dict{String,Any}

The TOML-ready table of a config or section: every field including defaults, Symbols as
strings, `Inf` kept as a Float64 (the stdlib printer writes `inf`). Of the four initial-
condition sub-tables only the active `method`'s is included.
"""
to_dict(x::T) where {T<:AbstractConfigSection} =
    Dict{String,Any}(string(f) => _toml_value(getfield(x, f)) for f in fieldnames(T)
                     if !_unset_optional(x, f))

# The RRR-only keys (`grid.boundaries_j`, `grid.num_cells_j`, `temperature_bubble.yc`) are
# written only when set, so the canonical text -- and `config_hash` -- of every config that
# does not use them is exactly what it was before they existed.
_unset_optional(x::AbstractConfigSection, f::Symbol) = false
# The ring keys of the RLR cylinder (`max_ring_points`, `capped_ring_layout`,
# `max_wavenumber`) likewise: written only away from the present ring rule, the layout only
# with a cap (it is refused without one).
_unset_optional(x::GridSection, f::Symbol) =
    ((f === :boundaries_j || f === :num_cells_j) && isempty(getfield(x, f))) ||
    (f === :max_ring_points && x.max_ring_points == 0) ||
    (f === :capped_ring_layout && x.max_ring_points == 0 && x.capped_ring_layout === :cell_stagger) ||
    (f === :max_wavenumber && x.max_wavenumber == -1)
_unset_optional(x::BubbleIC, f::Symbol) = f === :yc && x.yc === nothing
# (The two ISHMAEL melting-coefficient keys, `ice_prandtl_cp` and `ice_melt_capacitance`, were
# written only when on while their default was off. Since the default is on they are always
# written, like every other key: the record of a run states its melting formulation, and the
# `config_hash` of every config changed with the physics.)
# `physics.sponge.wind_target` is written only when not "zero", its default: a config that does not
# use it keeps the canonical text (and `config_hash`) it had before the key.
_unset_optional(x::Sponge, f::Symbol) = f === :wind_target && x.wind_target === :zero
# `[boundary_conditions.lateral_zone]` is written only when set, likewise.
_unset_optional(x::BoundaryConditionsSection, f::Symbol) = f === :lateral_zone && x.lateral_zone === nothing
# `netcdf_subcells` (the native sub-cells of the FV/DG water) is written only when on.
_unset_optional(x::OutputSection, f::Symbol) = f === :netcdf_subcells && !x.netcdf_subcells
# `source` and the plume table are written only for a plume-sourced reference, so every
# file-sourced config keeps the canonical text (and `config_hash`) it had before they existed.
_unset_optional(x::ReferenceStateSection, f::Symbol) =
    (f === :source || f === :entraining_plume) && x.source === :file

# The cylinder axis keys (Springsteel 1.4.0, opt-in) and the transport sub-step tuning keys
# are written only when set (away from their defaults), so every config that does not use
# them keeps its canonical text and `config_hash`. (`l_q_reference_ts` and `wt_substeps` were
# written only when on while their default was off. Since the filter-defaults flip they are
# always written, like `l_q` itself: the record of a run states its filter and its transport
# sub-stepping, and omitting the old values would read back as the new defaults.
# `nest_mass_refit` and `nest_water_refit` are written only when not "off", their default, and
# `nest_border_relax` only when not 0, `nest_interface_bookings` only when not "off": a config
# that does not turn them on keeps the canonical text it had before them. `dg_limiter` is written
# only when not the default; a restart names a checkpoint written under another limiter.
# `wt_ratio_reconstruction` is always written, like `wt_substeps`: its default was changed.)
_unset_optional(x::Numerics, f::Symbol) =
    (f === :wavenumber_cut && x.wavenumber_cut === :none) ||
    (f === :axis_regularity && !x.axis_regularity) ||
    (f === :wt_substeps_max && x.wt_substeps_max == 8) ||
    (f === :wt_substeps_courant && x.wt_substeps_courant == 0.4) ||
    (f === :nest_mass_refit && x.nest_mass_refit === :off) ||
    (f === :nest_water_refit && x.nest_water_refit === :off) ||
    (f === :nest_border_relax && x.nest_border_relax == 0.0) ||
    (f === :nest_interface_bookings && x.nest_interface_bookings === :off) ||
    (f === :condensate_energy_carry && x.condensate_energy_carry === :auto) ||
    (f === :vapor_refit && x.vapor_refit === :full) ||
    (f === :dg_limiter && x.dg_limiter === WT_DG_LIMITER_DEFAULT)

function to_dict(ic::InitialConditions)
    return Dict{String,Any}("method" => string(ic.method),
                            string(ic.method) => to_dict(getfield(ic, ic.method)))
end

# Print keys in struct-field order, not alphabetically, so the written file reads like the
# §2.1 listing. `TOML.print`'s `by` sees only a key, not its table, and the sections reuse
# names (`interval`, `method`, `scheme`, `z_max`), so one global rank cannot order every
# table. Each top-level section -- and each `[physics.*]` subsection -- is printed on its
# own, with a rank built from THAT section's fields (depth-first, so a nested table such
# as `[diagnostics.timestep_advisory]` ranks its own keys). Keys not in the structs (the
# `[extra.*]` contents) sort after, by name. Deterministic, so the text is canonical and
# `config_hash` is stable.
function _field_rank!(rank::Dict{String,Int}, x::AbstractConfigSection)
    for f in fieldnames(typeof(x))
        # Only the active initial-condition table is printed; ranking the other three would
        # let their shared names (`dT_max`) jump the active table's order.
        (x isa InitialConditions && f !== :method && f !== x.method) && continue
        haskey(rank, string(f)) || (rank[string(f)] = length(rank) + 1)
        v = getfield(x, f)
        v isa AbstractConfigSection && _field_rank!(rank, v)
    end
    return rank
end

function _print_table(io::IO, keypath::Vector{String}, x::AbstractConfigSection)
    rank = _field_rank!(Dict{String,Int}(), x)
    t = Dict{String,Any}(keypath[end] => to_dict(x))
    for k in reverse(keypath[1:end-1])
        t = Dict{String,Any}(k => t)
    end
    TOML.print(io, t; sorted = true,
               by = k -> (get(rank, string(k), typemax(Int)), string(k)))
    return nothing
end

"The canonical TOML text of `cfg` (no header): what `write_config` writes and `config_hash` hashes."
function canonical_toml(cfg::RunConfig)
    # The printer ends a nested table with a blank line of its own; collapse the doubles.
    text = sprint() do io
        first = true
        for f in fieldnames(RunConfig)
            sec = getfield(cfg, f)
            subs = sec isa Physics ?
                [([string(f), string(g)], getfield(sec, g)) for g in fieldnames(Physics)] :
                [([string(f)], sec)]
            for (kp, x) in subs
                first || println(io)
                first = false
                _print_table(io, kp, x)
            end
        end
    end
    return replace(text, r"\n{3,}" => "\n\n")
end

"""
    write_config(cfg, path; header = "") -> path

Write the full resolved TOML of `cfg` (every field, defaults included; absolute paths;
`inf` for `Inf`; only the active initial-condition sub-table) to `path`, with each line
of `header` written first as a `#` comment. `load_config(path) == cfg` holds whenever the
inactive initial-condition sub-tables are at their defaults.
"""
function write_config(cfg::RunConfig, path::AbstractString; header::AbstractString = "")
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        if !isempty(header)
            for line in split(chomp(header), '\n')
                println(io, isempty(line) ? "#" : "# " * line)
            end
            println(io)
        end
        print(io, canonical_toml(cfg))
    end
    return path
end

"SHA-256 (hex) of the canonical TOML text of `cfg`: equal configs hash equal, whatever file they came from."
config_hash(cfg::RunConfig) = bytes2hex(sha256(canonical_toml(cfg)))
