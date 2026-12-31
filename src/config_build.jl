# ── RunConfig → ModelParameters: the single home of the physics expansion ─────────
#
# `build_model(cfg)` is the BACK HALF of the consolidated configuration (src/config.jl is
# the front half). It replaces three copies of the same expansion -- tc/tc_init.jl
# `make_base`/`tc_boundary_conditions`, benchmarks/ocean_rce.jl `rce_model`,
# benchmarks/ocean_warm_bubble.jl `owb_model` -- each of which turned its own environment
# variables into `options`/`physical_params`, the variable list, the four BC dicts and the
# positivity rule.
#
# WHAT IS EMITTED. For each physics key the rule is "exactly what the legacy drivers emitted
# for the same physics", which test/test_config_equivalence.jl checks key by key against the
# Stage-0 golden fingerprints (test/reference_data/legacy_models/). Where the legacy drivers
# disagreed about whether to write a key whose value equals the library `get` default
# (e.g. `:state_dependent_si => false`, `:Pr_t => 1.0`), the key is written UNIFORMLY here
# and the test lists it in `IMPLICIT_DEFAULTS`: writing a library default changes nothing
# the model reads. Keys whose library default differs from a sensible config value, or that
# only mean something when a scheme is on, are written only then (radiation keys only with
# radiation; `:sfc_z0` only when not komori; the timestep-advisory keys only when not the
# library default; `:f` only where the geometry rotates).
#
# ORDER. The physics is resolved FIRST because it decides the variable list
# (`mc_var_names`: transforms rename slots 8/9, two-moment rain and ice append slots, MYNN
# appends `rho_e`), and every name-keyed dict (BCs, positivity, max_wavenumber) is then
# built from that list -- never from literals, so a transform can never leave a stale
# `rho_r` key behind (see `check_mc_var_names`).

"""
    validate(cfg::RunConfig) -> nothing

Cross-section rules a well-formed `RunConfig` must still satisfy to be BUILDABLE (the
constructor has already checked enums and the equation-set/geometry pairing). Errors name
the config keys involved.
"""
function validate(cfg::RunConfig)
    es = EQUATION_SETS[cfg.run.equation_set]
    g = cfg.grid
    mp = cfg.physics.microphysics
    bl = cfg.physics.boundary_layer
    rad = cfg.physics.radiation
    hm = cfg.physics.horizontal_mixing
    num = cfg.numerics
    ice = mp.ice === :ishmael

    # ── grid / timestep shape
    n = length(g.num_cells)
    _validate_rrr(cfg, n)
    _validate_ring_rule(cfg)
    n >= 1 || error("config: grid.num_cells must have at least one entry")
    length(g.boundaries) == n + 1 || error(
        "config: grid.boundaries has $(length(g.boundaries)) entries but grid.num_cells has " *
        "$n; boundaries must have length(num_cells) + 1 (the patch edges)")
    all(diff(g.boundaries) .> 0.0) || error(
        "config: grid.boundaries = $(g.boundaries) must be strictly increasing")
    all(>(0), g.num_cells) || error("config: grid.num_cells must all be positive")
    g.num_cells_k > 0 || error("config: grid.num_cells_k must be positive")
    g.z_top > 0.0 || error("config: grid.z_top must be positive")
    ts = cfg.timestep
    (ts.ts > 0.0 && ts.scale > 0.0) || error(
        "config: timestep.ts and timestep.scale must be positive")
    isempty(ts.ts_per_patch) || length(ts.ts_per_patch) == n || error(
        "config: timestep.ts_per_patch has $(length(ts.ts_per_patch)) entries for $n " *
        "patch(es) (grid.num_cells); give one per patch or leave it empty")
    all(>(0.0), ts.ts_per_patch) || error("config: timestep.ts_per_patch must all be positive")
    bc = cfg.boundary_conditions
    bc.lateral === :periodic && es.cyl && error(
        "config: boundary_conditions.lateral = \"periodic\" is refused for the cylindrical " *
        "equation set run.equation_set = \"$(cfg.run.equation_set)\" (axis + outer wall)")
    bc.lateral === :periodic && n > 1 && error(
        "config: boundary_conditions.lateral = \"periodic\" with $n patches: nesting is not periodic")
    if bc.lateral === :periodic
        for (var, sides) in bc.override, side in ("inner", "outer", "down", "up")
            haskey(sides, side) && error("config: boundary_conditions.override.$var.$side is " *
                "refused under boundary_conditions.lateral = \"periodic\" (a periodic pair " *
                "cannot be overridden on one side)")
        end
    end

    (bc.lateral_zone !== nothing && n > 1) && error(LATERAL_ZONE_NO_NEST)

    # ── run / output
    cfg.run.integration_time > 0.0 || error("config: run.integration_time must be positive")
    cfg.run.segment_length >= 0.0 || error("config: run.segment_length must be >= 0")
    (cfg.run.segment_length > 0.0 && cfg.output.restart_interval <= 0.0) && error(
        "config: run.segment_length = $(cfg.run.segment_length) needs " *
        "output.restart_interval > 0: each segment restarts from the previous one's final " *
        "checkpoint, which finalize_model writes only when restart_interval > 0")
    cfg.output.interval > 0.0 || error("config: output.interval must be positive")

    # ── spline filter lengths (0 = inherit numerics.l_q, so negatives are the only typo)
    for (key, v) in (("l_q", num.l_q), ("l_q_horizontal", num.l_q_horizontal),
                     ("l_q_vertical", num.l_q_vertical))
        (isfinite(v) && v >= 0.0) || error(
            "config: numerics.$key = $v must be finite and >= 0" *
            (key == "l_q" ? "" : " (0 = inherit numerics.l_q)"))
    end
    # the filter per unit time (0 = off) and the FV/DG transport sub-steps
    (isfinite(num.l_q_reference_ts) && num.l_q_reference_ts >= 0.0) || error(
        "config: numerics.l_q_reference_ts = $(num.l_q_reference_ts) must be finite and >= 0 " *
        "(seconds; 0 or \"off\" = the filter applied per step as configured)")
    let m = num.wt_substeps
        (m === :auto || (m isa Int && m >= 1)) || error(
            "config: numerics.wt_substeps = $(repr(m)) must be an integer >= 1 or \"auto\"")
    end
    num.wt_substeps_max >= 1 || error(
        "config: numerics.wt_substeps_max = $(num.wt_substeps_max) must be >= 1")
    (0.0 < num.wt_substeps_courant <= 0.5) || error(
        "config: numerics.wt_substeps_courant = $(num.wt_substeps_courant) must be in (0, 0.5] " *
        "(0.5 is the positivity bound every sub-step is held to)")
    # the nest mass-constrained refit (src/nest_mass_refit.jl): patch/local/profile need a nest on
    # RiRk; "off" (the default) is accepted anywhere
    if num.nest_mass_refit !== :off
        n > 1 || error(
            "config: numerics.nest_mass_refit = \"$(num.nest_mass_refit)\" needs a nest " *
            "(grid.num_cells has one patch): it constrains the refit at nest interfaces")
        g.geometry == "RiRk" || error(
            "config: numerics.nest_mass_refit = \"$(num.nest_mass_refit)\" is built for " *
            "grid.geometry = \"RiRk\" (XZ, axisymmetric) only, got \"$(g.geometry)\" (on RLR " *
            "only azimuthal wavenumber 0 carries the integral; that constraint is not built)")
    end
    # the nest vapor constraint (src/nest_mass_refit.jl): profile needs a nest on RiRk (as
    # nest_mass_refit); "off" (the default) is accepted anywhere
    if num.nest_water_refit !== :off
        n > 1 || error(
            "config: numerics.nest_water_refit = \"$(num.nest_water_refit)\" needs a nest " *
            "(grid.num_cells has one patch): it constrains the vapor refit at nest interfaces")
        g.geometry == "RiRk" || error(
            "config: numerics.nest_water_refit = \"$(num.nest_water_refit)\" is built for " *
            "grid.geometry = \"RiRk\" (XZ, axisymmetric) only, got \"$(g.geometry)\" (on RLR " *
            "only azimuthal wavenumber 0 carries the integral; that constraint is not built)")
    end
    # the conservative interface bookings (src/nest_interface_bookings.jl): a nest on RiRk or RLR
    # without exact_si, the FV/DG condensate, and neither refit constraint; "off" (the default) anywhere
    if num.nest_interface_bookings !== :off
        nm = "numerics.nest_interface_bookings = \"$(num.nest_interface_bookings)\""
        n > 1 || error("config: $(nm) needs a nest (grid.num_cells has one patch): it books the " *
                       "exchange at nest interfaces")
        g.geometry in ("RiRk", "RLR") || error("config: $(nm) is built for grid.geometry = \"RiRk\" (XZ, " *
                                               "axisymmetric) and \"RLR\" only, got \"$(g.geometry)\"")
        num.exact_si && error("config: $(nm) is not verified with numerics.exact_si = true")
        num.nest_mass_refit === :off || error("config: $(nm) with numerics.nest_mass_refit = " *
            "\"$(num.nest_mass_refit)\": the bookings remove the collar transfer and book the pin " *
            "error themselves; set nest_mass_refit = \"off\"")
        num.nest_water_refit === :off || error("config: $(nm) with numerics.nest_water_refit = " *
            "\"$(num.nest_water_refit)\": the bookings carry the vapor's interface terms themselves; " *
            "set nest_water_refit = \"off\"")
        let wt = resolve_water_transport(cfg).water_transport
            wt in (:fv_condensate, :dg_condensate) || error("config: $(nm) with water transport " *
                "\"$(wt)\": the spline condensate's interface exchange is not booked; use the FV/DG " *
                "condensate (dg_condensate, the default on nests)")
        end
    end
    # the relaxed child border (src/nest_border_relax.jl): a in [0, 1); a > 0 needs a nest on
    # RiRk or RLR without exact_si; 0 (the default) is accepted anywhere
    let a = num.nest_border_relax
        (isfinite(a) && 0.0 <= a < 1.0) || error(
            "config: numerics.nest_border_relax = $(a) must be in [0, 1) (the child's own weight per " *
            "refit; 0 = the per-step reset). a = 1 decouples the child's border from the parent; " *
            "a = 0.99 was measured UNSTABLE on the coarse TC nest (interface_error/RESULTS.txt PART 3)")
        if a > 0.0
            n > 1 || error(
                "config: numerics.nest_border_relax = $(a) needs a nest (grid.num_cells has one " *
                "patch): it relaxes a child's border toward its parent")
            g.geometry in ("RiRk", "RLR") || error(
                "config: numerics.nest_border_relax = $(a) is built for grid.geometry = \"RiRk\" " *
                "(XZ, axisymmetric) and \"RLR\", got \"$(g.geometry)\"")
            num.exact_si && error(
                "config: numerics.nest_border_relax = $(a) is not verified with numerics.exact_si = " *
                "true (the nested exact-SI interface condition assumes the pinned trio)")
        end
    end
    (g.geometry == "RZ" && num.l_q_vertical != 0.0) && error(
        "config: numerics.l_q_vertical = $(num.l_q_vertical) is refused on grid.geometry = " *
        "\"RZ\": its vertical is a Chebyshev basis, which has no filter length. Leave " *
        "l_q_vertical = 0 (numerics.l_q then filters the horizontal spline only)")

    # ── the cylinder axis keys (Springsteel 1.4.0, opt-in): Fourier-azimuth cylinders only
    axis_on = num.wavenumber_cut !== :none || num.axis_regularity
    if axis_on
        set = join(filter(!isempty, [num.wavenumber_cut !== :none ?
                                     "numerics.wavenumber_cut = \"$(num.wavenumber_cut)\"" : "",
                                     num.axis_regularity ? "numerics.axis_regularity = true" : ""]),
                   " and ")
        g.geometry in AXIS_KEY_GEOMETRIES || error(
            "config: $set is refused on grid.geometry = \"$(g.geometry)\": these keys treat " *
            "the azimuthal wavenumbers of a Fourier-azimuth cylinder (RLR), and this grid has " *
            "none (the axisymmetric r-z set on RiRk/RZ is wavenumber 0 only). Leave them at " *
            "their defaults (wavenumber_cut = \"none\", axis_regularity = false)")
        num.exact_si && error(
            "config: $set is refused with numerics.exact_si = true: the RLR exact solve builds " *
            "its per-wavenumber radial operators on the shared radial spline, not on the " *
            "per-wavenumber splines these keys install")
        if num.axis_regularity
            inner = sort([v for (v, sides) in bc.override if haskey(sides, "inner")])
            isempty(inner) || error(
                "config: numerics.axis_regularity = true sets the axis BC of every slot per " *
                "wavenumber, so boundary_conditions.override.<var>.inner would be ignored; " *
                "remove it for " * join(inner, ", ") * " (or set axis_regularity = false)")
        end
    end

    # ── physics pairings
    # (`tke_transform` is read under scheme = "mynn" only, like the other mynn_* keys: a
    # Louis or no-BL run carries no TKE slot and the key is not written.)
    (isfinite(bl.tke_mu) && bl.tke_mu > 0.0) || error(
        "config: physics.boundary_layer.tke_mu = $(bl.tke_mu) must be positive and finite " *
        "(1e-7 J/m^3 is the measured width)")
    (ice && bl.scheme === :louis) && error(
        "config: physics.microphysics.ice = \"ishmael\" with physics.boundary_layer.scheme = " *
        "\"louis\" is refused: Louis infers the vapour tendency as rho_dot_w - rho_dot_c, " *
        "which attributes the ice flux to vapour. Use scheme = \"mynn\" (or \"none\")")
    (ice && mp.rain_moments == 1) && error(
        "config: physics.microphysics.ice = \"ishmael\" requires two-moment rain; set " *
        "physics.microphysics.rain_moments = 2 (or 0 = auto)")
    # physics.horizontal_mixing.water = true with ISHMAEL is allowed: the leg mixes all twelve
    # ice slots (mass, number and both volume moments) with the one K the vapor and liquid
    # take (`mc_water_mixing!`). It is still NOT energy consistent, ice or no ice.
    (ice && cfg.diagnostics.water_budget_trace > 0) && error(
        "config: diagnostics.water_budget_trace > 0 is refused with " *
        "physics.microphysics.ice = \"ishmael\" (the budget probe is warm-rain only)")
    # The constrained-Galerkin vertical SI: "auto" resolves to off where it cannot apply, an
    # explicit "on" there is refused (src/semiimplicit.jl `validate_si_constrained_galerkin`).
    if num.si_constrained_galerkin === :on
        num.exact_si && error(
            "config: numerics.si_constrained_galerkin = \"on\" is refused with " *
            "numerics.exact_si = true: the exact 2-D solve bypasses the per-column vertical " *
            "solve it changes. Use \"auto\" (off under exact_si) or \"off\"")
        g.geometry == "RZ" && error(
            "config: numerics.si_constrained_galerkin = \"on\" is refused on grid.geometry = " *
            "\"RZ\": it needs a cubic B-spline vertical, and RZ's is Chebyshev. Use \"auto\" " *
            "(off on RZ) or \"off\"")
    end
    (num.exact_si && num.state_dependent_si) && error(
        "config: numerics.exact_si and numerics.state_dependent_si are structurally " *
        "incompatible; set one of them to false")
    if hm.scheme === :smagorinsky
        # One length-scale rule on every geometry (the HorizontalMixing docstring): Ls > 0
        # absolute, Ls = 0 -> C_s * the patch's cell width. Both zero would leave the scheme
        # selected and doing nothing, which is a configuration mistake, not a choice.
        (hm.Ls >= 0.0 && hm.C_s >= 0.0 && hm.K_min >= 0.0) || error(
            "config: physics.horizontal_mixing.Ls, C_s and K_min must be >= 0 (got Ls = " *
            "$(hm.Ls), C_s = $(hm.C_s), K_min = $(hm.K_min))")
        (hm.Ls > 0.0 || hm.C_s > 0.0) || error(
            "config: physics.horizontal_mixing.scheme = \"smagorinsky\" with Ls = 0 and " *
            "C_s = 0 has no length scale; set Ls > 0 (an absolute length on every patch) " *
            "or leave Ls = 0 and set C_s > 0 (C_s times each patch's cell width)")
    end
    (rad.solar === :diurnal && !(-90.0 <= rad.latitude <= 90.0)) && error(
        "config: physics.radiation.solar = \"diurnal\" needs physics.radiation.latitude in " *
        "[-90, 90], got $(rad.latitude)")
    (cfg.physics.surface.fluxes && bl.scheme === :none) && error(
        "config: physics.surface.fluxes = true needs a boundary-layer closure " *
        "(physics.boundary_layer.scheme = \"mynn\" or \"louis\"): the fluxes enter as the " *
        "bottom nodes of that scheme's flux columns. Set physics.surface.fluxes = false " *
        "for a run with no boundary layer")
    if bl.scheme === :mynn
        tmax = maximum(_patch_ts_requested(cfg))
        bl.mynn_interval < tmax && error(
            "config: physics.boundary_layer.mynn_interval = $(bl.mynn_interval) s is shorter " *
            "than the time step ($(tmax) s after timestep.scale); it must be >= ts")
    end
    return nothing
end

"""
    _validate_ring_rule(cfg)

The ring keys of the RLR cylinder (`grid.max_ring_points`, `grid.capped_ring_layout`,
`grid.max_wavenumber`; Springsteel's `max_ring_points`, `capped_ring_layout`,
`max_wavenumber`): RLR only, a cap a multiple of 4 that is at least 8 (ring 1 has 8 points,
and a capped ring keeps `k_max = N/4 - 1` exactly), a layout only with a cap, a truncation
`-1` (each ring's capacity) or `>= 0`. The exact unsplit solve (experimental on RLR) is
refused on a capped grid: it has not been verified there.
"""
function _validate_ring_rule(cfg::RunConfig)
    g = cfg.grid
    cap, lay, mw = g.max_ring_points, g.capped_ring_layout, g.max_wavenumber
    set = join(filter(!isempty, [cap != 0 ? "grid.max_ring_points = $cap" : "",
                                 lay !== :cell_stagger ? "grid.capped_ring_layout = \"$lay\"" : "",
                                 mw != -1 ? "grid.max_wavenumber = $mw" : ""]), " and ")
    isempty(set) && return nothing
    g.geometry == "RLR" || error(
        "config: $set is refused on grid.geometry = \"$(g.geometry)\": these keys set the " *
        "azimuthal rings of the Fourier-azimuth cylinder (RLR), and this grid has none. " *
        "Remove them")
    (cap == 0 || (cap >= 8 && cap % 4 == 0)) || error(
        "config: grid.max_ring_points = $cap must be 0 (no cap: ring i has 4 + 4i points) " *
        "or a multiple of 4 that is at least 8 (ring 1 has 8 points; a capped ring keeps " *
        "k_max = N/4 - 1)")
    (cap == 0 && lay !== :cell_stagger) && error(
        "config: grid.capped_ring_layout = \"$lay\" needs grid.max_ring_points > 0: the " *
        "layout places the points of the CAPPED rings, and without a cap there are none")
    mw >= -1 || error(
        "config: grid.max_wavenumber = $mw must be -1 (each ring's own capacity) or >= 0")
    (cap != 0 && cfg.numerics.exact_si) && error(
        "config: grid.max_ring_points = $cap is refused with numerics.exact_si = true: the " *
        "exact unsplit solve on RLR (experimental) has not been verified on capped rings")
    return nothing
end

"""
    _validate_rrr(cfg, n)

The rules of the 3-D Cartesian box (`grid.geometry = "RRR"`, Stream C2/R2a) and of its keys
everywhere else. On RRR: `grid.boundaries_j` (2 increasing edges) and `grid.num_cells_j` (one
positive count) are required; one patch only (`build_nest` is radial/x-only); no horizontal
semi-implicit sweep and no exact unsplit solve (neither has an RRR operator); a
`temperature_bubble` needs its y centre `yc`. Off RRR the three keys and the `down`/`up`
override sides are refused, so a 2-D config cannot carry a value that nothing reads.
"""
function _validate_rrr(cfg::RunConfig, n::Int)
    g = cfg.grid
    rrr = g.geometry == "RRR"
    bb = cfg.initial_conditions.temperature_bubble
    if !rrr
        (isempty(g.boundaries_j) && isempty(g.num_cells_j)) || error(
            "config: grid.boundaries_j / grid.num_cells_j are the y axis of the 3-D box and " *
            "are refused on grid.geometry = $(repr(g.geometry)); they are read on " *
            "geometry = \"RRR\" only. Remove them")
        bb.yc === nothing || error(
            "config: initial_conditions.temperature_bubble.yc is the bubble's y centre on " *
            "the 3-D box and is refused on grid.geometry = $(repr(g.geometry)) (RRR only)")
        for (var, sides) in cfg.boundary_conditions.override, side in ("down", "up")
            haskey(sides, side) && error(
                "config: boundary_conditions.override.$var.$side: the `down`/`up` sides are " *
                "the y faces of the 3-D box (RRR only); grid.geometry = $(repr(g.geometry)) " *
                "has inner/outer/bottom/top")
        end
        return nothing
    end
    (length(g.boundaries_j) == 2 && length(g.num_cells_j) == 1) || error(
        "config: grid.geometry = \"RRR\" needs grid.boundaries_j = [y_min, y_max] (2 " *
        "entries, got $(length(g.boundaries_j))) and grid.num_cells_j = [cells] (1 entry, " *
        "got $(length(g.num_cells_j))): the y axis of the box is one patch")
    g.boundaries_j[2] > g.boundaries_j[1] || error(
        "config: grid.boundaries_j = $(g.boundaries_j) must be strictly increasing")
    g.num_cells_j[1] > 0 || error("config: grid.num_cells_j must be positive")
    n == 1 || error(
        "config: grid.geometry = \"RRR\" with $n patches (grid.num_cells): the 3-D box is " *
        "not nested (build_nest nests in x/r only); use one patch")
    num = cfg.numerics
    num.exact_si && error(
        "config: numerics.exact_si = true is refused on grid.geometry = \"RRR\": the exact " *
        "unsplit acoustic solve has no 3-D Cartesian operator (RiRk and the RLR WIP only)")
    num.horizontal_semiimplicit && error(
        "config: numerics.horizontal_semiimplicit = true is refused on grid.geometry = " *
        "\"RRR\": the horizontal semi-implicit sweep has no y leg")
    (cfg.initial_conditions.method === :temperature_bubble && bb.yc === nothing) && error(
        "config: initial_conditions.temperature_bubble.yc is required on grid.geometry = " *
        "\"RRR\" (the bubble's y centre [m]; xr is its radius in x and y)")
    return nothing
end

"Requested per-patch time steps after `timestep.scale` (before `build_nest`'s integer subdivision)."
function _patch_ts_requested(cfg::RunConfig)
    t = cfg.timestep
    n = length(cfg.grid.num_cells)
    return isempty(t.ts_per_patch) ? fill(t.ts * t.scale, n) : t.ts_per_patch .* t.scale
end

"Resolved `rain_moments`: 0 = auto (2 under ice, else 1)."
_resolved_rain_moments(mp::Microphysics) =
    mp.rain_moments != 0 ? mp.rain_moments : (mp.ice === :ishmael ? 2 : 1)

"Resolved radiative-heating taper top: 0 = the sponge onset."
_resolved_radiation_z_max(cfg::RunConfig) =
    cfg.physics.radiation.z_max != 0.0 ? cfg.physics.radiation.z_max : cfg.physics.sponge.z_damp

"""
    resolve_water_transport(cfg) -> NamedTuple

The condensate transport of `cfg` and the five keys that follow it, with every `auto`
resolved (v2.0.0 defaults; `numerics.water_transport`, `numerics.si_water_slots` and the four
FV-carried slots' `physics.microphysics.*_transform`):

- `water_transport`: an explicit value as given; `auto` -> [`water_transport_default`](@ref)
  of the equation set, geometry, patch count and the options the config builds with the
  transport at `:dg_condensate` (so an explicitly chosen option the FV/DG path refuses --
  Louis, exact or horizontal SI, the MYNN plumes, an explicit `bhyp`
  transform or slaved slots -- makes `auto` fall back rather than fail);
- `condensate_transform`, `rain_transform`, `rain_number_transform`, `ice_transform`: an
  explicit value as given; `auto` -> `:none` under FV/DG (the slot IS the density), `:bhyp`
  under the spline;
- `si_water_slots`: an explicit value as given; `auto` -> `:none` under FV/DG (the transport
  carries the full vertical flux), `:mass` under the spline;
- `fallback`: true when `auto` resolved to the spline, `reasons` naming why (empty otherwise).

`build_model` prints one warning for a fallback. An explicit FV/DG request that cannot run is
NOT resolved away: `validate_water_transport` refuses it.
"""
function resolve_water_transport(cfg::RunConfig)
    num, mp = cfg.numerics, cfg.physics.microphysics
    pick(v, fv::Bool, fvval, spval) = v === :auto ? (fv ? fvval : spval) : v
    function at(mode)
        fv = mode !== :spline
        return (water_transport = mode,
                condensate_transform = pick(mp.condensate_transform, fv, :none, :bhyp),
                rain_transform = pick(mp.rain_transform, fv, :none, :bhyp),
                rain_number_transform = pick(mp.rain_number_transform, fv, :none, :bhyp),
                ice_transform = pick(mp.ice_transform, fv, :none, :bhyp),
                si_water_slots = pick(num.si_water_slots, fv, :none, :mass))
    end
    num.water_transport === :auto ||
        return merge(at(num.water_transport), (fallback = false, reasons = String[]))
    trial = at(:dg_condensate)
    o, p = _build_physics(cfg, cfg.physics.radiation.start_hour, trial)
    keyname(k) = haskey(OWNED_OPTION_KEYS, k) ? OWNED_OPTION_KEYS[k] :
                 haskey(OWNED_PHYSICAL_KEYS, k) ? OWNED_PHYSICAL_KEYS[k] : "extra.options.$(k)"
    d = water_transport_default(cfg.run.equation_set, cfg.grid.geometry,
                                length(cfg.grid.num_cells), o, p; keyname)
    return merge(at(d.mode), (fallback = d.mode === :spline, reasons = d.reasons))
end

"""
    water_transport_startup_line(cfg) -> Union{String,Nothing}

The one start-up line naming what `numerics.water_transport = "auto"` resolved to
([`resolve_water_transport`](@ref)); `nothing` for an explicit choice (the config is then the
record). The spline fallback is named as such (`build_model` also warns, with the reasons).
Printed once per run by the orchestrator (`run_simulation`); reads the config only.
"""
function water_transport_startup_line(cfg::RunConfig)
    cfg.numerics.water_transport === :auto || return nothing
    wt = resolve_water_transport(cfg)
    return "Scythe: numerics.water_transport = \"auto\" resolved to \"$(wt.water_transport)\"" *
           (wt.fallback ? " (the spline fallback; the config warning gives the reasons)" : "")
end

"""
    build_physics(cfg; start_hour = cfg.physics.radiation.start_hour) -> (options, physical_params)

The physics sections of `cfg` as the `options::Dict{Symbol,Any}` and
`physical_params::Dict{Symbol,Float64}` the moist-compressible model reads, with
`[extra.*]` merged last. See the file header for which keys are emitted when. Every `auto` of
the condensate transport and the keys that follow it is resolved first
([`resolve_water_transport`](@ref)).
"""
build_physics(cfg::RunConfig; start_hour::Float64 = cfg.physics.radiation.start_hour) =
    _build_physics(cfg, start_hour, resolve_water_transport(cfg))

function _build_physics(cfg::RunConfig, start_hour::Float64, wt::NamedTuple)
    o = Dict{Symbol,Any}()
    p = Dict{Symbol,Float64}()
    ph = cfg.physics
    mp, bl, sfc, rad, hm, sp = ph.microphysics, ph.boundary_layer, ph.surface,
                               ph.radiation, ph.horizontal_mixing, ph.sponge
    num, diag, out = cfg.numerics, cfg.diagnostics, cfg.output

    # ── solver and reference state
    o[:semiimplicit] = true
    o[:exact_reference_state] = cfg.reference_state.exact
    o[:consistent_qss_reference] = cfg.reference_state.consistent_qss
    o[:hydrostatic_reference] = cfg.reference_state.hydrostatic
    o[:state_dependent_si] = num.state_dependent_si
    o[:exact_si] = num.exact_si
    # "auto" writes no key: the library default resolves it identically (on wherever it
    # applies, `_si_constrained`); "on"/"off" are written as the Bool.
    num.si_constrained_galerkin === :auto ||
        (o[:si_constrained_galerkin] = num.si_constrained_galerkin === :on)
    num.horizontal_semiimplicit && (o[:horizontal_semiimplicit] = true)
    o[:wall_bc_tau] = num.wall_bc_tau
    num.cfl_interval > 0.0 && (o[:cfl_interval] = num.cfl_interval)
    # the filter per unit time and the transport sub-steps: written only away from the
    # LIBRARY defaults (absent = off / 1), so a config that pins the old values
    # (`l_q_reference_ts = "off"`, `wt_substeps = 1`) has exactly the options it had before
    # the keys; the CONFIG defaults (1.0 s / "auto", the filter-defaults flip) write both
    num.l_q_reference_ts > 0.0 && (o[:l_q_reference_ts] = num.l_q_reference_ts)
    num.wt_substeps == 1 || (o[:wt_substeps] = num.wt_substeps)
    num.wt_substeps_max == 8 || (o[:wt_substeps_max] = num.wt_substeps_max)
    num.wt_substeps_courant == 0.4 || (o[:wt_substeps_courant] = num.wt_substeps_courant)
    # the nest mass-constrained refit: written only when on (absent = :off, bitwise)
    num.nest_mass_refit === :off || (o[:nest_mass_refit] = num.nest_mass_refit)
    # the nest vapor constraint: written only when on (absent = :off, bitwise)
    num.nest_water_refit === :off || (o[:nest_water_refit] = num.nest_water_refit)
    # the conservative interface bookings: written only when on (absent = :off, bitwise)
    num.nest_interface_bookings === :off || (o[:nest_interface_bookings] = num.nest_interface_bookings)
    # the relaxed child border: written only when on (absent = 0, the reset, bitwise)
    num.nest_border_relax == 0.0 || (o[:nest_border_relax] = num.nest_border_relax)
    # "auto" writes no key: the library default resolves it (`condensate_energy_carry`)
    num.condensate_energy_carry === :auto ||
        (o[:condensate_energy_carry] = num.condensate_energy_carry === :on)
    # the vapor slot's refit: written only when limited (absent = :full, bitwise)
    if num.vapor_refit === :limited
        cfg.grid.geometry in VAPOR_REFIT_GEOMETRIES || error(
            "config: numerics.vapor_refit = \"limited\" is not built for grid.geometry = " *
            "\"$(cfg.grid.geometry)\" (built: $(join(VAPOR_REFIT_GEOMETRIES, ", "))). Use \"full\"")
        (num.exact_si || num.horizontal_semiimplicit) && error(
            "config: numerics.vapor_refit = \"limited\" is not verified with numerics.exact_si or " *
            "numerics.horizontal_semiimplicit. Use the vertical semi-implicit step")
        o[:vapor_refit] = :limited
    end
    # the DG limiter: written only away from the library default (absent = WT_DG_LIMITER_DEFAULT)
    num.dg_limiter === WT_DG_LIMITER_DEFAULT || (o[:dg_limiter] = num.dg_limiter)
    # ... and the face ratio of the non-lead moments (absent = WT_RATIO_DEFAULT)
    num.wt_ratio_reconstruction === WT_RATIO_DEFAULT ||
        (o[:wt_ratio_reconstruction] = num.wt_ratio_reconstruction)
    (num.condensate_energy_carry === :on && wt.water_transport === :spline) && error(
        "config: numerics.condensate_energy_carry = \"on\" is refused with numerics.water_transport " *
        "resolved to \"spline\": the condensate then goes through the same spline refit as E_t. " *
        "Use \"auto\" (off there) or \"off\"")
    o[:temperature] = num.temperature
    o[:si_water_slots] = wt.si_water_slots
    # The water transport (resolved, `resolve_water_transport`): written only when it is not
    # the library default `:spline`, so a spline build has exactly the options it had before
    # the key.
    wt.water_transport === :spline || (o[:water_transport] = wt.water_transport)
    o[:vertical_mixing] = false      # legacy primitive-equation switch; the BL owns vertical mixing

    # ── microphysics
    ice = mp.ice === :ishmael
    nmom = _resolved_rain_moments(mp)
    o[:ice_microphysics] = mp.ice
    o[:rain_moments] = nmom
    o[:precipitation] = mp.precipitation
    o[:condensation] = mp.condensation
    o[:condensate_transform] = wt.condensate_transform
    o[:rain_transform] = wt.rain_transform
    o[:vapor_transform] = mp.vapor_transform
    nmom == 2 && (o[:rain_number_transform] = wt.rain_number_transform)
    ice && (o[:ice_transform] = wt.ice_transform)
    p[:N_0] = mp.N_0
    p[:N_r] = mp.N_r
    p[:tau_qss] = mp.tau_qss
    # the homogeneous-freezing crystal: written only when set (0 = the reader's floor, bitwise)
    mp.ice_freezing_crystal_mass != 0.0 && (p[:ice_freezing_crystal_mass] = mp.ice_freezing_crystal_mass)
    # the two ISHMAEL melting-coefficient corrections: on is the library default (no key, like
    # numerics.si_constrained_galerkin = "auto"); off writes an explicit false = the original
    # scheme, bitwise (src/ishmael.jl `ice_prandtl_cp`, `ice_melt_capacitance`)
    mp.ice_prandtl_cp || (o[:ice_prandtl_cp] = false)
    mp.ice_melt_capacitance || (o[:ice_melt_capacitance] = false)
    # "auto" writes no key: the library default resolves it (`fallout_heating_on`)
    mp.fallout_heating === :auto || (o[:fallout_heating] = mp.fallout_heating === :on)
    (mp.fallout_heating === :on && wt.water_transport === :spline) && error(
        "config: physics.microphysics.fallout_heating = \"on\" is refused with numerics.water_transport " *
        "resolved to \"spline\": the heat is formed from the FV/DG sedimentation fluxes. Use \"auto\" " *
        "(off there) or \"off\"")
    # The bhyp widths: the library default (1e-7, moist_compressible.jl) is what every
    # legacy driver ran with and never wrote; write only a deliberate change.
    mp.condensate_mu != 1.0e-7 && (p[:condensate_mu] = mp.condensate_mu)
    mp.rain_mu != 1.0e-7 && (p[:rain_mu] = mp.rain_mu)
    mp.vapor_mu != VAPOR_MU_DEFAULT && (p[:vapor_mu] = mp.vapor_mu)

    # ── boundary layer + surface layer
    if bl.scheme === :mynn
        o[:mynn] = true
        o[:mynn_interval] = bl.mynn_interval
        o[:mynn_edmf] = bl.mynn_edmf ? 1 : 0
        o[:mynn_fidelity] = parse_mynn_fidelity(bl.mynn_fidelity)
        o[:mynn_init] = bl.mynn_init
        isfinite(bl.K_max) && (p[:mynn_K_max] = bl.K_max)
        # The TKE control variable: written only when it differs from the library default
        # (`:none`, `TKE_MU_DEFAULT`), so a run that does not ask for it builds exactly the
        # options it built before the key existed.
        bl.tke_transform === :none || (o[:tke_transform] = bl.tke_transform)
        bl.tke_mu != TKE_MU_DEFAULT && (p[:tke_mu] = bl.tke_mu)
    elseif bl.scheme === :louis
        o[:louis_bl] = true
    end
    # The heat-flux form of whichever closure runs: written only when it is not the default
    # (`:fixed_composition` since 2026-12-09, the absent key), so `"total_entropy"` -- the
    # legacy flux -- is the one value that writes it.
    (bl.scheme !== :none && bl.heat_flux_form !== :fixed_composition) &&
        (o[:bl_heat_flux_form] = bl.heat_flux_form)
    p[:l_inf] = bl.l_inf
    o[:surface_fluxes] = sfc.fluxes
    sfc.roughness === :komori || (o[:sfc_z0] = sfc.roughness)
    sfc.stability && (o[:sfc_stability] = true)
    p[:Cd] = sfc.Cd
    p[:Ck] = sfc.Ck
    p[:U_min] = sfc.U_min

    # ── radiation (no keys at all when off: mc_radiation_state is then EMPTY_RADIATION)
    if rad.scheme !== :none
        o[:radiation] = rad.scheme
        o[:radiation_method] = rad.method
        o[:solar] = rad.solar
        o[:radiation_forcing] = rad.forcing
        o[:radiation_interval] = rad.interval
        o[:radiation_z_max] = _resolved_radiation_z_max(cfg)
        if rad.solar === :diurnal
            p[:latitude] = rad.latitude
            p[:start_doy] = rad.start_doy
            p[:start_hour] = start_hour
        end
        p[:sfc_albedo] = rad.albedo
        p[:sfc_emissivity] = rad.emissivity
    end

    # ── horizontal mixing (vertical mixing belongs to the BL; the Kvdiff* are required keys)
    if hm.scheme === :smagorinsky
        p[:Ls] = hm.Ls
        # :C_s only when it is the rule in force (Ls = 0): the driver ignores it beside a
        # positive Ls, and an absolute-Ls configuration (the TC) then emits exactly the
        # keys it always did.
        hm.Ls == 0.0 && (p[:C_s] = hm.C_s)
        p[:K_min] = hm.K_min
        p[:Khdiff] = 0.0
        p[:Khdiff_heat] = hm.heat ? -1.0 : 0.0      # < 0 sentinel: Smagorinsky K/Pr_t
        p[:Khdiff_water] = hm.water ? -1.0 : 0.0    # < 0 sentinel: Smagorinsky K/Sc_t
    elseif hm.scheme === :constant
        p[:Khdiff] = hm.K
        p[:Khdiff_heat] = hm.heat ? hm.K / hm.Pr_t : 0.0
        p[:Khdiff_water] = hm.water ? hm.K / hm.Sc_t : 0.0
    else
        p[:Khdiff] = 0.0
        p[:Khdiff_heat] = 0.0
        p[:Khdiff_water] = 0.0
    end
    p[:Pr_t] = hm.Pr_t
    p[:Sc_t] = hm.Sc_t
    p[:Kvdiff] = 0.0
    p[:Kvdiff_heat] = 0.0
    p[:Kvdiff_water] = 0.0

    # ── sponge, environment
    p[:alpha] = sp.alpha
    p[:z_damp] = sp.z_damp
    # the wind the sponge relaxes toward: written only when not zero (absent = :zero, bitwise)
    if sp.wind_target !== :zero
        cfg.run.equation_set in SPONGE_WIND_SETS || error(
            "config: physics.sponge.wind_target = \"$(sp.wind_target)\" is refused for " *
            "run.equation_set = \"$(cfg.run.equation_set)\" (built for " *
            "$(join(SPONGE_WIND_SETS, ", "))): on a cylinder the mean of the initial wind is the " *
            "vortex itself, and the sponge would hold it. Use \"zero\"")
        o[:sponge_wind_target] = sp.wind_target
    end
    # the absorbing lateral zone: written only when the table is there (absent = none, bitwise);
    # `_validate_patch` checks it against the built model
    let lz = cfg.boundary_conditions.lateral_zone
        lz === nothing || (o[:lateral_zone] = (; width = lz.width, timescale = lz.timescale,
                                                 water = lz.water))
    end
    # Exactly the legacy F_COR expression (tc_params.jl), so f matches bit for bit. The
    # Cartesian slice carries no rotation and never reads :f (moist_compressible.jl).
    cfg.run.equation_set == "moist_compressible_XZ" ||
        (p[:f] = 2.0 * 7.292e-5 * sind(cfg.environment.f_latitude))
    p[:SST] = cfg.environment.sst

    # ── output
    o[:output_formats] = copy(out.formats)
    out.netcdf_grid === :regular || (o[:netcdf_grid] = out.netcdf_grid)
    out.netcdf_subcells && (o[:netcdf_subcells] = true)
    out.netcdf_derivatives && (o[:netcdf_derivatives] = true)
    o[:mynn_output] = out.sidecars
    o[:radiation_output] = out.sidecars

    # ── diagnostics: only what differs from the library default (warn/print-only keys)
    diag.state_minima_trace > 0 && (o[:state_minima_trace] = diag.state_minima_trace)
    diag.water_budget_trace > 0 && (o[:water_budget_trace] = diag.water_budget_trace)
    diag.stiffness_trace > 0 && (o[:stiffness_trace] = diag.stiffness_trace)
    diag.mynn_trace || (o[:mynn_trace] = false)
    diag.radiation_trace || (o[:radiation_trace] = false)
    diag.radiation_trace_sw && (o[:radiation_trace_sw] = true)
    adv = diag.timestep_advisory     # library defaults: reference_state.jl warn_timestep_stability
    adv.u_max != 90.0 && (o[:u_max] = adv.u_max)
    adv.w_max != 25.0 && (o[:w_max] = adv.w_max)
    adv.bl_K_ref != 3000.0 && (o[:bl_K_ref] = adv.bl_K_ref)
    adv.state_deviation != 0.25 && (o[:state_deviation] = adv.state_deviation)

    # ── the escape hatch, last (already validated and typed by the RunConfig constructor)
    merge!(o, cfg.extra.options)
    merge!(p, cfg.extra.physical_params)
    return o, p
end

"""
    build_boundary_conditions(cfg, options, vars) -> (BCL, BCR, BCB, BCT, BCD, BCU)

The BC dicts for the base patch (`BCL`/`BCR` = the `inner`/`outer` sides, `BCB`/`BCT`
= `bottom`/`top`, and on the 3-D box `BCD`/`BCU` = the y faces `down`/`up`, Springsteel's
j-direction pair; `nothing` on every other geometry, which has no j spline), from the four
`[boundary_conditions]` family rules, then the per-variable `override`:

- `lateral`, cylindrical (axisym, RLR): axis = Neumann on every variable except `u`, `v`
  Dirichlet; outer wall = Neumann except `u` Dirichlet (nest junctions are set by
  `build_nest`, which replaces the inner side of every patch but the first and the outer
  side of every patch but the last).
- `lateral = walls`, XZ: FREE-SLIP, both sides -- `u` Dirichlet, `w` and every other variable
  Neumann, the outer-wall rule of the cylinders and the x faces of the box (`w` was Dirichlet,
  no-slip, until 2026-12-24; `override.w = {inner = "dirichlet", outer = "dirichlet"}` is that).
- `lateral = periodic`, XZ: `PeriodicBC` on every variable.
- `lateral = walls`, RRR: FREE-SLIP -- `u` Dirichlet on the x faces, `v` Dirichlet on the y
  faces, `w` and every other variable Neumann. `lateral = periodic`, RRR: `PeriodicBC` on
  all four faces.
- `vertical_scalars` (ground) and `vertical_scalars_lid` (lid) of every variable: `d2`
  SecondDerivativeBC, `natural` NaturalBC, `neumann` NeumannBC, `r1t1x` d2 with the acoustic
  set (`rho_d, E_t, Q_ss`) Neumann and `p` on `CubicBSpline.R1T1X`; then `w`
  Dirichlet at both ends.
- sedimentation: rain (+ rain number, + the twelve ice slots) NaturalBC at the ground so
  they can fall out; at the lid too when `sedimentation_lid = natural`, left on the
  `vertical_scalars_lid` condition when `wall`. That is the lid BC of the SLOT VALUES only:
  on a B-spline vertical every sedimentation FLUX is fitted on `flux_column`, the slot's
  basis with a zero-flux (Dirichlet) lid, so no hydrometeor enters through the top
  whichever is chosen.
- `override`: each `{variable = {side = bc}}` entry replaces that one entry. A variable not
  in `vars` is an error listing `vars`.
"""
function build_boundary_conditions(cfg::RunConfig, options, vars::Vector{String})
    es = EQUATION_SETS[cfg.run.equation_set]
    bc = cfg.boundary_conditions
    if es.cyl
        scalar = Dict{String,Any}(v => NeumannBC() for v in vars)
        bcl = merge(scalar, Dict{String,Any}("u" => DirichletBC(), "v" => DirichletBC()))
        bcr = merge(scalar, Dict{String,Any}("u" => DirichletBC()))
    elseif bc.lateral === :periodic
        bcl = Dict{String,Any}(v => PeriodicBC() for v in vars)
        bcr = bcl
    else
        # The Cartesian walls (the slice's two sides, the 3-D box's x faces) are FREE-SLIP: only
        # the wall-normal velocity is held (u here, v on the box's y faces below); w, tangential
        # to a vertical wall, is Neumann, as on the cylinders' outer wall. Holding w too is a
        # lateral w projection the per-column acoustic solve does not see; on both face pairs of
        # the box it made the vertical edges unstable at ts 0.5 s (close-out Stream C2,
        # r2_rrr/STATUS.md). Author's decisions: the box 2026-10-29, the slice 2026-12-24.
        scalar = Dict{String,Any}(v => NeumannBC() for v in vars)
        bcl = merge(scalar, Dict{String,Any}("u" => DirichletBC()))
        bcr = bcl
    end
    # The y faces of the 3-D box (Springsteel BCD = jMin, BCU = jMax); none elsewhere.
    bcd = bcu = nothing
    if cfg.grid.geometry == "RRR"
        if bc.lateral === :periodic
            bcd = Dict{String,Any}(v => PeriodicBC() for v in vars)
        else
            bcd = merge(Dict{String,Any}(v => NeumannBC() for v in vars),
                        Dict{String,Any}("v" => DirichletBC()))
        end
        bcu = bcd
    end

    # One vertical scalar-family dict per mode; the ground and the lid each take their own.
    function family(mode)
        if mode === :d2
            Dict{String,Any}(v => SecondDerivativeBC() for v in vars)
        elseif mode === :natural
            Dict{String,Any}(v => NaturalBC() for v in vars)
        elseif mode === :neumann
            Dict{String,Any}(v => NeumannBC() for v in vars)
        else # :r1t1x
            d = Dict{String,Any}(v => SecondDerivativeBC() for v in vars)
            for v in ("rho_d", "E_t", "Q_ss")
                d[v] = NeumannBC()
            end
            d["p"] = Springsteel.CubicBSpline.R1T1X
            d
        end
    end

    bcb = merge(family(bc.vertical_scalars), Dict{String,Any}("w" => DirichletBC()))
    bct = merge(family(bc.vertical_scalars_lid), Dict{String,Any}("w" => DirichletBC()))
    for v in sedimenting_var_names(options)
        bcb[v] = NaturalBC()
        bc.sedimentation_lid === :natural && (bct[v] = NaturalBC())
    end

    if !isempty(bc.override)
        # Copy before writing: under XZ the two lateral dicts are one object (and so are
        # the two y-face dicts of RRR).
        bcl, bcr = copy(bcl), copy(bcr)
        dicts = Dict("inner" => bcl, "outer" => bcr, "bottom" => bcb, "top" => bct)
        if bcd !== nothing
            bcd, bcu = copy(bcd), copy(bcu)
            dicts["down"] = bcd
            dicts["up"] = bcu
        end
        for var in sort(collect(keys(bc.override)))
            var in vars || error("config: boundary_conditions.override.$var: this run has no " *
                "variable $(repr(var)); its variables are " * join(vars, ", "))
            for (side, name) in bc.override[var]
                dicts[side][var] = bc_from_name(name)
            end
        end
    end
    return bcl, bcr, bcb, bct, bcd, bcu
end

"""
    sedimenting_var_names(options) -> Vector{String}

The slots that sediment under `options`: the rain slot, the rain number under two-moment
rain, and the twelve ice slots under ISHMAEL. These get the NaturalBC ground (and the
`sedimentation_lid` lid) in [`build_boundary_conditions`](@ref).
"""
function sedimenting_var_names(options)
    sediment = [rain_var_name(options)]
    rain_moments(options) == 2 && push!(sediment, rain_number_var_name(options))
    ice_microphysics(options) === :ishmael && append!(sediment, ice_var_names(options))
    return sediment
end

# ── BC names: the vocabulary of `override`, of boundary_conditions.toml and of the log ──

"The BC an `override` value names (`BC_OVERRIDE_VALUES`)."
function bc_from_name(name::AbstractString)
    name == "natural" && return NaturalBC()
    name == "dirichlet" && return DirichletBC()
    name == "neumann" && return NeumannBC()
    name == "second_derivative" && return SecondDerivativeBC()
    name == "periodic" && return PeriodicBC()
    name == "r1t1x" && return Springsteel.CubicBSpline.R1T1X
    error("config: boundary condition $(repr(name)) is not recognized; use " *
          join(repr.(BC_OVERRIDE_VALUES), ", ", " or "))
end

"""
    bc_name(bc) -> String

The name of a boundary condition in the `override` vocabulary: `natural`, `dirichlet`,
`neumann`, `second_derivative`, `periodic`, `r1t1x`, plus `r3x` for a nest interface
(`FixedBC()`, its border trio pinned to the parent at run time). A non-zero value is
appended (`dirichlet(1.0)`); anything else is `repr`'d.
"""
function bc_name(bc::BoundaryConditions)
    bc.periodic && return "periodic"
    bc.robin === nothing || return "robin$(bc.robin)"
    set = [(k, x) for (k, x) in (("dirichlet", bc.u), ("neumann", bc.du),
                                 ("second_derivative", bc.d2u)) if x !== nothing]
    isempty(set) && return "natural"
    all(isnan(x) for (_, x) in set) && length(set) == 3 && return "r3x"
    length(set) == 1 && return set[1][2] == 0.0 ? set[1][1] : "$(set[1][1])($(set[1][2]))"
    return join(("$k($x)" for (k, x) in set), "+")
end
function bc_name(bc::AbstractDict)
    bc == Springsteel.CubicBSpline.R1T1X && return "r1t1x"
    for s in (:R0, :R1T0, :R1T1, :R1T2, :R2T10, :R2T20, :R3, :R3X, :PERIODIC)
        bc == getfield(Springsteel.CubicBSpline, s) && return lowercase(string(s))
    end
    return repr(bc)
end
bc_name(bc) = repr(bc)

"""
    boundary_condition_table(model_or_nest, cfg) -> Vector{NamedTuple}

The boundary condition every prognostic variable ACTUALLY has, read back from the built
grid parameters (for a nest: from `build_nest`'s per-patch grids, collars and interfaces
included). One row per variable per patch, patches in order, variables in slot order:
`(patch, variable, inner, outer, bottom, top, down, up, note)`, the BCs as
[`bc_name`](@ref)s. `inner`/`outer` are the axis/outer wall on the cylinders, left/right
(the x faces) on XZ and RRR; `down`/`up` are the y faces of the 3-D box (RRR) and `""`
on every other geometry, where the file and the print leave them out.

`note` says what the name alone does not: `sedimenting: flux fit F=0 at lid` (the
sedimentation flux is fitted with a zero-flux lid whatever the slot's own lid BC;
`sedimenting: flux fit on the slot's own lid BC` when it is not, i.e. under
`options[:sedimentation_flux_lid] = :natural` or on a Chebyshev vertical), `inner|outer =
nest interface: R3X (child)` where `build_nest` pins this patch's border to its parent,
`inner|outer = collar: natural (parent)` where this patch is the parent and extends one
cell into the child with a free termination, `p lid/ground: dp'/dz = -g rho_t' each fit`
under `r1t1x`, and `override: <sides>` for the `[boundary_conditions.override]` entries.
"""
function boundary_condition_table(m, cfg::RunConfig)
    models = m isa NestedModelParameters ? first(build_nest(m)) : [m]
    n = length(models)
    opts = models[1].options
    sed = Set(sedimenting_var_names(opts))
    bspline_k = models[1].grid_params.geometry != "RZ"
    flux_lid_f0 = bspline_k && sedimentation_flux_lid_dirichlet(opts)
    ov = cfg.boundary_conditions.override
    rows = NamedTuple{(:patch, :variable, :inner, :outer, :bottom, :top, :down, :up, :note),
                      Tuple{Int,String,String,String,String,String,String,String,String}}[]
    for (i, mm) in enumerate(models)
        gp = mm.grid_params
        vars = sort(collect(keys(gp.vars)); by = v -> gp.vars[v])
        for v in vars
            inner, outer = bc_name(gp.BCL[v]), bc_name(gp.BCR[v])
            bottom, top = bc_name(gp.BCB[v]), bc_name(gp.BCT[v])
            down, up = gp.geometry == "RRR" ? (bc_name(gp.BCD[v]), bc_name(gp.BCU[v])) : ("", "")
            notes = String[]
            for (side, name, interior) in (("inner", inner, i > 1), ("outer", outer, i < n))
                interior || continue
                push!(notes, name == "r3x" ? "$side = nest interface: R3X (child)" :
                                             "$side = collar: $name (parent)")
            end
            v in sed && push!(notes, flux_lid_f0 ? "sedimenting: flux fit F=0 at lid" :
                                                   "sedimenting: flux fit on the slot's own lid BC")
            (v == "p" && "r1t1x" in (bottom, top)) &&
                push!(notes, "r1t1x: dp'/dz = -g rho_t' installed before every fit")
            if haskey(ov, v)
                sides = [s for s in BC_OVERRIDE_SIDES if haskey(ov[v], s) &&
                         !(s == "inner" && i > 1) && !(s == "outer" && i < n)]
                isempty(sides) || push!(notes, "override: " * join(sides, ", "))
            end
            push!(rows, (patch = i, variable = v, inner = inner, outer = outer,
                         bottom = bottom, top = top, down = down, up = up,
                         note = join(notes, "; ")))
        end
    end
    return rows
end

"Name of the resolved boundary-condition table in a run root."
const BC_TABLE_NAME = "boundary_conditions.toml"

"""
    write_boundary_conditions(path, table; header = "") -> path

Write a [`boundary_condition_table`](@ref) as TOML: one `[[patch]]` per patch (`index`),
each holding one `[[patch.variable]]` per variable (`name, inner, outer, bottom, top`, the
y faces `down, up` on RRR, and `note` when non-empty), in the table's order. `header` lines are written first as `#`
comments. Deterministic, so identical tables give identical files.
"""
function write_boundary_conditions(path::AbstractString, table; header::AbstractString = "")
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        for line in split(chomp(header), '\n')
            isempty(header) && break
            println(io, isempty(line) ? "#" : "# " * line)
        end
        isempty(header) || println(io)
        for p in sort(unique(r.patch for r in table))
            println(io, "[[patch]]")
            println(io, "index = ", p)
            for r in table
                r.patch == p || continue
                println(io, "\n    [[patch.variable]]")
                for k in (:variable, :inner, :outer, :bottom, :top, :down, :up, :note)
                    x = getfield(r, k)
                    (k in (:note, :down, :up) && isempty(x)) && continue
                    key = k === :variable ? "name" : string(k)
                    println(io, "    ", rpad(key, 6), " = \"", escape_string(x), "\"")
                end
            end
            println(io)
        end
    end
    return path
end

"""
    print_boundary_conditions(io, table)

The compact form of a [`boundary_condition_table`](@ref): one line per variable. The
lateral sides are shown `inner|outer` per patch, side by side; when every patch has the
same entries for a variable they are shown once. `bottom`/`top` are shared by every patch
in a build and shown once (as `a/b/c` per patch if they ever differ). Nest-interface and
collar notes are given once per patch in the legend line, not repeated per variable.
"""
function print_boundary_conditions(io::IO, table)
    patches = sort(unique(r.patch for r in table))
    np = length(patches)
    vars = String[r.variable for r in table if r.patch == patches[1]]
    row(p, v) = table[findfirst(r -> r.patch == p && r.variable == v, table)]
    # The 3-D box adds its y faces after the x faces: `x-faces ; y: down|up`.
    latx(r) = r.inner == r.outer ? r.inner : "$(r.inner)|$(r.outer)"
    laty(r) = r.down == r.up ? r.down : "$(r.down)|$(r.up)"
    lat(r) = isempty(r.down) ? latx(r) : "$(latx(r)) ; y: $(laty(r))"
    iface(note) = join([x for x in split(note, "; ") if occursin(" = ", x)], ", ")
    lines = Vector{Vector{String}}()
    for v in vars
        rs = [row(p, v) for p in patches]
        cols = String[v]
        if all(lat(r) == lat(rs[1]) for r in rs)
            push!(cols, np == 1 ? lat(rs[1]) : "all: " * lat(rs[1]))
        else
            wl = maximum(length(lat(row(p, u))) for p in patches for u in vars)
            push!(cols, join(("p$(r.patch) " * rpad(lat(r), wl) for r in rs), "  "))
        end
        b = unique(r.bottom for r in rs); t = unique(r.top for r in rs)
        push!(cols, join(b, "/"), join(t, "/"))
        other = unique(filter(!isempty, [join([x for x in split(r.note, "; ")
                                               if !occursin(" = ", x)], "; ") for r in rs]))
        push!(cols, join(other, " | "))
        push!(lines, cols)
    end
    rrr = any(r -> !isempty(r.down), table)
    hdr = ["variable", np == 1 ? (rrr ? "lateral (inner|outer ; y: down|up)" : "lateral (inner|outer)") :
                                 "lateral per patch (inner|outer)",
           "bottom", "top", "note"]
    w = [maximum(length, [hdr[j]; [l[j] for l in lines]]) for j in 1:4]
    fmt(c) = rstrip(join((rpad(c[j], w[j]) for j in 1:4), "  ") * "  " * c[5])
    println(io, "Scythe: boundary conditions ($np patch$(np == 1 ? "" : "es"); " *
                "a single name = both lateral sides):")
    for p in patches
        f = iface(row(p, vars[1]).note)
        isempty(f) || println(io, "  patch $p: $f")
    end
    println(io, "  ", fmt(hdr))
    for l in lines
        println(io, "  ", fmt(l))
    end
    return nothing
end

"""
    build_positivity(cfg, options) -> Dict

`numerics.positivity = auto`: the untransformed rain slot (`rho_r`) is bounded on `:k`,
and on `:i` too when the lateral boundaries are walls (Springsteel refuses an `:i` bound
under a periodic BC; a cylindrical axis + wall counts as walls). A transformed rain slot
is non-negative by construction and gets no bound, and neither does an FV-carried one
(`numerics.water_transport` ≠ `spline`: the slot is the projected copy of the FV state).
`off`: no bounds.
"""
function build_positivity(cfg::RunConfig, options)
    pos = Dict{String,Any}()
    cfg.numerics.positivity === :off && return pos
    name = rain_var_name(options)
    name == "rho_r" || return pos
    # Under the FV water transport the rain slot is the PROJECTED COPY of the FV-carried
    # density (src/water_transport_model.jl): its value is overwritten by the FV state after
    # every transform, which is non-negative by construction of the transport, and only its
    # derivatives are read. A coefficient bound would reshape those derivatives for nothing.
    water_transport_fv(options) && return pos
    # Springsteel's RRR constructor installs no positivity bound (only the RiRk one applies
    # `gp.positivity`), and Scythe's reference-aware bound installer indexes the 2-D basis
    # layout: a bound here would be dropped silently. Refused until both carry it.
    cfg.grid.geometry == "RRR" && error(
        "config: numerics.positivity = \"auto\" would bound the untransformed rain slot " *
        "rho_r, and the RRR box carries no positivity bounds yet (Springsteel's RRR grid " *
        "constructor drops gp.positivity). Use a transformed rain slot " *
        "(physics.microphysics.rain_transform, the default) or numerics.positivity = \"off\"")
    walls = EQUATION_SETS[cfg.run.equation_set].cyl || cfg.boundary_conditions.lateral === :walls
    pos[name] = walls ? Dict(:i => 0.0, :k => 0.0) : Dict(:k => 0.0)
    return pos
end

"""
    validate_water_transport(cfg, options, physical_params) -> nothing

`numerics.water_transport` ≠ `spline`: every reason the FV water path cannot run this
configuration, raised HERE, on the master at config build, before a worker is spawned (the
same reasons `mc_fvw_tile` refuses on the workers: one list, [`fvw_option_refusals`](@ref)),
each named by the config field that owns it, all at once. Plus what only the config knows:
the grid geometry (RiRk, or RRR for the 3-D box) and, for a nest, what the nest condensate register
does not build (`nest_fvw_refusals`).

The condensate transforms are NOT switched off for you. Under FV the condensate slots ARE
densities, and the config is the record of what ran: a `physics.microphysics.*_transform =
"bhyp"` that the build silently overrode would make the written config say something the run
did not do. So the config must say `none` itself, and this error lists the lines to change.
"""
function validate_water_transport(cfg::RunConfig, options, physical)
    water_transport_fv(options) || return nothing
    where_(k) = haskey(OWNED_OPTION_KEYS, k) ? OWNED_OPTION_KEYS[k] :
                haskey(OWNED_PHYSICAL_KEYS, k) ? OWNED_PHYSICAL_KEYS[k] : "extra.options.$(k)"
    want = Dict(:condensate_transform => "\"none\"", :rain_transform => "\"none\"",
                :rain_number_transform => "\"none\"", :ice_transform => "\"none\"",
                :vapor_transform => "\"none\"", :si_water_slots => "\"none\"",
                :horizontal_semiimplicit => "false", :exact_si => "false",
                :Khdiff_water => "false", :water_budget_trace => "0",
                :louis_bl => "\"mynn\" or \"none\"", :mynn => "\"none\"",
                :mynn_edmf => "false", :mynn_mix_numbers => "true",
                :mynn_water_carry => "\"flux\"")
    msgs = String[]
    for (k, why) in fvw_option_refusals(cfg.run.equation_set, options, physical)
        k === :water_transport && continue          # the equation set, said below
        w = where_(k)
        push!(msgs, haskey(want, k) ? "$(w) = $(want[k]) ($(why))" : "$(w): $(why)")
    end
    (cfg.run.equation_set == "moist_compressible_XZ" || fvw_cylindrical(cfg.run.equation_set) ||
     fvw_threeD(cfg.run.equation_set) || fvw_rings(cfg.run.equation_set)) ||
        push!(msgs, "run.equation_set = \"$(cfg.run.equation_set)\": only moist_compressible_XZ, " *
              "moist_compressible_axisym, moist_compressible_RRR and moist_compressible_RLR are " *
              "supported")
    (cfg.grid.geometry == "RiRk" || (cfg.grid.geometry == "RRR" && fvw_threeD(cfg.run.equation_set)) ||
     (cfg.grid.geometry == "RLR" && fvw_rings(cfg.run.equation_set))) ||
        push!(msgs, "grid.geometry = \"$(cfg.grid.geometry)\": only RiRk (the slice and the " *
              "cylinder), RRR (the 3-D box) and RLR (the 3-D cylinder, its ring-wise sub-cells) " *
              "are supported")
    # nests: the nest condensate register (src/water_transport_nest.jl) and what it does not build
    if length(cfg.grid.num_cells) > 1
        for (k, why) in nest_fvw_refusals(cfg.run.equation_set, cfg.grid.geometry, options, physical)
            push!(msgs, "grid.num_cells has $(length(cfg.grid.num_cells)) patches" *
                  (k === :water_transport ? "" : ", $(where_(k))") * ": $(why)")
        end
    end
    isempty(msgs) && return nothing
    error("config: numerics.water_transport = \"$(water_transport_mode(options))\" cannot run " *
          "this configuration; change:\n  " * join(msgs, "\n  "))
end

"""
    build_l_q(cfg, vars) -> Dict{String,Float64}

The `l_q` dict of the `GridParameters`: the B-spline filter length per variable and per
direction, from `numerics.l_q` / `l_q_horizontal` / `l_q_vertical` (0 = inherit `l_q`).

Springsteel resolves a variable's HORIZONTAL (i) filter as `l_q[var]`, falling back to
`l_q["default"]`, and its VERTICAL (k) filter as `l_q["<var>_k"]`, falling back to that
variable's horizontal value (src/factory.jl, the RiRk / RLR / RRR constructors; a `_j` key
does the same for the second horizontal direction of RRR, which then inherits the
horizontal value here as it should). There is no `"default_k"`, so a split is written as
`"default" => horizontal` plus one `"<var>_k" => vertical` per prognostic slot, the slot
names coming from the same `mc_var_names` list as every other name-keyed dict
(`check_mc_var_names` accepts exactly those `_k` keys).

When the two directions resolve to the same value the dict is `Dict("default" => l_q)` —
the one-entry dict every configuration had before the split existed — so an unsplit run
builds the identical grid, not merely an equivalent one.
"""
function build_l_q(cfg::RunConfig, vars::AbstractVector{<:AbstractString})
    num = cfg.numerics
    lh = num.l_q_horizontal > 0.0 ? num.l_q_horizontal : num.l_q
    lv = num.l_q_vertical > 0.0 ? num.l_q_vertical : num.l_q
    lq = Dict{String,Float64}("default" => lh)
    if lv != lh
        for v in vars
            lq[string(v, "_k")] = lv
        end
    end
    isempty(num.l_q_slot) || _apply_l_q_slot!(lq, num.l_q_slot, vars, lv)
    return lq
end

"""
    l_q_reference_ts(options) -> Float64

`options[:l_q_reference_ts]` (config `numerics.l_q_reference_ts`): the time step `T_ref` [s] at
which the configured filter lengths hold when the filter is defined PER UNIT TIME; `0.0`
(absent, the default) = off, every `l_q` applied per step as given. Refused: negative,
non-finite, non-numeric.
"""
function l_q_reference_ts(options)
    v = get(options, :l_q_reference_ts, 0.0)
    (v isa Real && !(v isa Bool) && isfinite(v) && v >= 0.0) || error(
        "options[:l_q_reference_ts] must be a finite number of seconds >= 0 (0 = off), got $(repr(v))")
    return Float64(v)
end

"""
    l_q_per_time(lq, ts, T_ref) -> Dict{String,Float64}

THE SPLINE FILTER PER UNIT TIME. The refit filter (Ooyama 2002; `eps_q = (l_q dx/2pi)^6`) is
applied once per step, so what it removes per unit time goes as `l_q^6/ts`. With `T_ref > 0`
every filter length of the `l_q` dict (the default, every per-direction `_k`/`_j` key and every
per-slot entry, `build_l_q`) is multiplied by `(ts/T_ref)^(1/6)`, so `eps_q` per step is the
`T_ref` value times `ts/T_ref`: the same filter per unit time at any `ts`. One factor for every
entry, so entries that were equal stay equal (the SI water slaving's same-filter rule,
`validate_si_water_slots`), and a zero stays zero. `ts == T_ref` returns the values unchanged
(the factor is exactly 1). `T_ref == 0` (off) returns `lq` itself.

Which uses scale: the dict becomes the patch's `GridParameters.l_q`, so EVERYTHING built on the
patch's spline bases takes the applied value -- the per-step refit, the SI column operators
(built from the vertical basis' own parameters), the derived per-slot lid/wall flux columns,
the load of the initial condition into the model grid (the first application of the model's
own fit) and the native-vortex working grid (it deconvolves against the model's own fit, so
it must be the applied one). Untouched: fits that set their own `l_q = 0` (the interpolating
initialisation fits, the SI coefficient and flux fits) and the reference-state column
(Springsteel `reference_column`, which builds its natural-BC vertical spline with
Springsteel's own default filter length, not the configured one, with or without this key).
"""
function l_q_per_time(lq::AbstractDict{String,Float64}, ts::Real, tref::Real)
    tref == 0.0 && return lq
    (isfinite(ts) && ts > 0.0) || error("l_q_per_time: the time step must be positive, got $ts")
    ts == tref && return Dict{String,Float64}(lq)
    f = (Float64(ts) / Float64(tref))^(1 / 6)
    return Dict{String,Float64}(k => v * f for (k, v) in lq)
end

"""
    l_q_log_line(model) -> String

The start-up log line of the spline filter a patch applies: per step as configured, or per
unit time (`numerics.l_q_reference_ts`) with the reference, the patch's step, the factor and the
applied lengths.
"""
function l_q_log_line(model)
    lq = model.grid_params.l_q
    fmt(d) = join(("$(k)=$(d[k])" for k in sort!(collect(keys(d)))), ", ")
    tref = l_q_reference_ts(model.options)
    tref == 0.0 && return "Scythe: spline filter l_q applied per step as configured " *
                          "(numerics.l_q_reference_ts off): $(fmt(lq))"
    f = (model.ts / tref)^(1 / 6)
    ref = Dict{String,Float64}(k => (model.ts == tref ? v : v / f) for (k, v) in lq)
    return "Scythe: spline filter per unit time: l_q_reference_ts = $(tref) s, this patch's " *
           "ts = $(model.ts) s, l_q factor (ts/T_ref)^(1/6) = $(f) (eps_q x $(model.ts / tref)); " *
           "configured (at T_ref): $(fmt(ref)); applied: $(fmt(lq))"
end

"""
The slot names `numerics.l_q_slot` may filter: the rain number and the nine ice number/habit
moments, in both spellings (density and control variable). Mass, dynamic and thermodynamic
slots are not in it.
"""
const L_Q_SLOT_NAMES = let names = String["n_r", MC_NU_ALIAS["n_r"]]
    for (j, nm) in enumerate(MC_ICE_VARS)
        mod(j - 1, 4) == 0 && continue          # rho_i1, rho_i2, rho_i3: the ice masses
        push!(names, nm, MC_NU_ALIAS[nm])
    end
    Tuple(names)
end

"""
    _apply_l_q_slot!(lq, slots, vars, lv)

`numerics.l_q_slot` (an EXPERIMENT switch, default empty): per-slot filter lengths of the
number/habit moments ([`L_Q_SLOT_NAMES`](@ref)) on top of [`build_l_q`](@ref)'s dict. A key
`"<slot>"` is that slot's horizontal filter, `"<slot>_k"` its vertical (`"<slot>_j"` RRR's
second horizontal) — Springsteel's own per-variable keys. A horizontal override with no `_k`
of its own pins the slot's vertical to the run's vertical value `lv`, because Springsteel
would otherwise inherit the NEW horizontal value there. Refused: a slot this configuration
does not carry, a slot outside the number/habit set, a negative or non-finite length. `0` is a
filter length of zero (an interpolating fit), not "inherit".
"""
function _apply_l_q_slot!(lq::Dict{String,Float64}, slots::AbstractDict, vars, lv::Float64)
    for (key, v) in slots
        sfx = (endswith(key, "_k") || endswith(key, "_j")) ? key[end-1:end] : ""
        base = key[1:end-length(sfx)]
        (isfinite(v) && v >= 0.0) ||
            error("config: numerics.l_q_slot.$key = $v must be finite and >= 0")
        base in L_Q_SLOT_NAMES || error(
            "config: numerics.l_q_slot.$key: \"$base\" is not a number or habit moment; " *
            "the per-slot filter length is an experiment switch for " *
            join(L_Q_SLOT_NAMES, ", ") * " only (mass and dynamic slots keep numerics.l_q*)")
        base in vars || error(
            "config: numerics.l_q_slot.$key: this configuration carries no slot \"$base\" " *
            "(its slots: $(join(vars, ", ")))")
    end
    for (key, v) in slots
        lq[key] = v
    end
    for key in keys(slots)
        (endswith(key, "_k") || endswith(key, "_j")) && continue
        haskey(slots, key * "_k") || (lq[key * "_k"] = lv)
    end
    return lq
end

"""
    build_model(cfg::RunConfig; segment = nothing) -> ModelParameters | NestedModelParameters

Turn a validated `RunConfig` into the model description: a `ModelParameters` for one patch
(`length(grid.num_cells) == 1`), a `NestedModelParameters` otherwise (with
`workers_per_patch` all ones -- the driver overrides it from the execution environment).

Paths live under `root = cfg.output.dir`: `reference.ref`, `ics.csv` (nests: `build_nest`
derives `nest{i}_ics.csv`), and output in `seg_01/` (nests: `seg_01/nest{i}/`).
`integration_time` is `min(run.segment_length, run.integration_time)` when segmented.

`segment`, a NamedTuple `(index, t_offset, integration_time, initial_conditions::Vector{String})`,
overrides the output directory (`seg_<index, 2 digits>`), the integration time, the initial
conditions (single patch: the one path; nests: one per patch) and the solar clock
(`physical_params[:start_hour] = radiation.start_hour + t_offset/3600`).

Every patch is validated up front with its own actual time step (`validate_mynn_options`,
`validate_radiation_options`, `validate_output_options`, `validate_exact_si_options`,
`surface_layer_params`, `ice_microphysics`, `check_mc_var_names`) so a bad configuration
dies here, not on a worker at the first step.
"""
function build_model(cfg::RunConfig; segment::Union{Nothing,NamedTuple} = nothing)
    validate(cfg)
    es = EQUATION_SETS[cfg.run.equation_set]
    g = cfg.grid
    n = length(g.num_cells)

    start_hour = cfg.physics.radiation.start_hour +
                 (segment === nothing ? 0.0 : Float64(segment.t_offset) / 3600.0)
    wt = resolve_water_transport(cfg)
    wt.fallback && @warn(
        "config: numerics.water_transport = \"auto\" resolves to the SPLINE water here, NOT the " *
        "v2.0.0 default dg_condensate, because:\n  " * join(wt.reasons, "\n  ") *
        "\nThe spline water is not meant for realistic simulations; this fallback is a stopgap. Set " *
        "numerics.water_transport = \"spline\" to choose it explicitly (and silence this).")
    options, physical = _build_physics(cfg, start_hour, wt)
    validate_water_transport(cfg, options, physical)

    # `cyl` here means "carries the second horizontal wind v at slot 10": the cylinders
    # and the 3-D box (where v is the y wind).
    rrr = g.geometry == "RRR"
    vars = mc_var_names(options; cyl = es.cyl || rrr)
    bcl, bcr, bcb, bct, bcd, bcu = build_boundary_conditions(cfg, options, vars)
    positivity = build_positivity(cfg, options)

    # max_wavenumber: RLR carries the ring-native ragged truncation (-1 = per-ring support)
    # on every variable. The other geometries have no azimuthal/Fourier axis; the TC driver
    # passed an explicit empty Dict for axisym and the XZ drivers left the Springsteel
    # default, reproduced here so the grids fingerprint identically.
    mw = if g.geometry == "RLR"
        (; max_wavenumber = Dict{String,Int}(v => g.max_wavenumber for v in vars))
    elseif es.cyl
        (; max_wavenumber = Dict{String,Int}())
    else
        (;)
    end
    # The B-spline vertical is sized by cells; a Chebyshev (RZ) vertical by gridpoints.
    vsize = g.geometry == "RZ" ? (; kDim = 3 * g.num_cells_k) : (; num_cells_k = g.num_cells_k)
    # The y axis of the 3-D box; nothing is passed on any other geometry, so a 2-D grid
    # keeps Springsteel's defaults (and its fingerprint).
    jaxis = rrr ? (; jMin = g.boundaries_j[1], jMax = g.boundaries_j[2],
                     num_cells_j = g.num_cells_j[1], BCD = bcd, BCU = bcu) : (;)

    # The filter lengths: a single patch applies them at its own time step
    # (`numerics.l_q_reference_ts`, `l_q_per_time`; off = the configured dict itself). A nest's
    # base keeps the CONFIGURED dict and `build_nest` scales each patch at its actual step.
    ts_patch = _patch_ts_requested(cfg)
    lq = build_l_q(cfg, vars)
    n == 1 && (lq = l_q_per_time(lq, ts_patch[1], l_q_reference_ts(options)))

    grid_params = GridParameters(;
        geometry = g.geometry,
        iMin = g.boundaries[1], iMax = g.boundaries[end],
        num_cells_i = sum(g.num_cells),          # nests: per-patch grids come from build_nest
        kMin = 0.0, kMax = g.z_top,
        vsize...,
        jaxis...,
        l_q = lq,
        positivity = positivity,
        mw...,
        ring_rule_keys(cfg)...,
        axis_keys(cfg, vars)...,
        BCL = bcl, BCR = bcr, BCB = bcb, BCT = bct,
        vars = Dict(v => i for (i, v) in enumerate(vars)))

    root = cfg.output.dir
    seg_index = segment === nothing ? 1 : Int(segment.index)
    output_dir = joinpath(root, "seg_$(lpad(seg_index, 2, '0'))")
    integration_time = segment !== nothing ? Float64(segment.integration_time) :
        cfg.run.segment_length > 0.0 ? min(cfg.run.segment_length, cfg.run.integration_time) :
                                       cfg.run.integration_time
    ics = joinpath(root, "ics.csv")
    seg_ics = segment === nothing ? String[] : String.(collect(segment.initial_conditions))
    if segment === nothing && cfg.initial_conditions.method === :file
        # A `file` run reads the user's files in place (a .jld2 keeps its extension, which
        # load_initial_conditions! dispatches on); the driver passes the same paths per segment.
        seg_ics = abspath.(cfg.initial_conditions.file.paths)
        length(seg_ics) == n || error("build_model: initial_conditions.file.paths has " *
            "$(length(seg_ics)) path(s) for $n patch(es)")
    end
    if !isempty(seg_ics)
        length(seg_ics) == n || error("build_model: segment.initial_conditions has " *
            "$(length(seg_ics)) path(s) for $n patch(es)")
        n == 1 && (ics = seg_ics[1])
    end

    base = ModelParameters(
        ts = n == 1 ? ts_patch[1] : maximum(ts_patch),
        integration_time = integration_time,
        output_interval = cfg.output.interval,
        restart_interval = cfg.output.restart_interval,
        equation_set = cfg.run.equation_set,
        initial_conditions = ics,
        output_dir = output_dir,
        ref_state_file = joinpath(root, "reference.ref"),
        grid_params = grid_params,
        physical_params = physical,
        options = options)

    if n == 1
        _validate_patch(base)
        return base
    end
    nest = NestedModelParameters(
        boundaries = copy(g.boundaries),
        num_cells = copy(g.num_cells),
        ts = ts_patch,
        workers_per_patch = ones(Int, n),
        base = base,
        initial_conditions = n > 1 ? seg_ics : String[])
    models, _ = build_nest(nest)
    foreach(_validate_patch, models)
    return nest
end

"""
    axis_keys(cfg, vars) -> NamedTuple

The Springsteel axis keys of the grid from `numerics.wavenumber_cut` and
`numerics.axis_regularity` (src/mc_geometry.jl): `wavenumber_cut = Dict("default" =>
:ring_zeros)` and `axis_regularity = axis_regularity_table(vars)` (`:vector` for `u`, `v`,
`:scalar` for every other slot), each passed ONLY when on, so a run that leaves them off
builds exactly the grid parameters (and hash) it built before they existed. Nests: forwarded
to patch 1 only by `build_nest`.
"""
function axis_keys(cfg::RunConfig, vars)
    num = cfg.numerics
    return (; (num.wavenumber_cut === :none ? (;) :
                 (; wavenumber_cut = wavenumber_cut_table(num.wavenumber_cut)))...,
              (num.axis_regularity ? (; axis_regularity = axis_regularity_table(vars)) : (;))...)
end

"""
    ring_rule_keys(cfg) -> NamedTuple

The Springsteel ring-cap keys of the grid from `grid.max_ring_points` and
`grid.capped_ring_layout`, passed ONLY with a cap, so a run without one builds exactly the
grid parameters it built before the keys existed (and runs on a Springsteel without them).
Nests: `build_nest` gives them to every patch.
"""
ring_rule_keys(cfg::RunConfig) =
    cfg.grid.max_ring_points == 0 ? (;) :
    (; max_ring_points = cfg.grid.max_ring_points,
       capped_ring_layout = cfg.grid.capped_ring_layout)

"Front-loaded per-patch validation, with the patch's own actual time step."
function _validate_patch(m::ModelParameters)
    o, pp = m.options, m.physical_params
    kDim = m.grid_params.kDim
    validate_mynn_options(o, pp, m.equation_set, m.ts, kDim)
    validate_radiation_options(o, pp, m.equation_set, m.ts, kDim)
    validate_output_options(m)
    validate_exact_si_options(m)
    validate_si_constrained_galerkin(m)
    validate_lateral_zone(m)
    surface_layer_params(pp, o; surface_fluxes = get(o, :surface_fluxes, false)::Bool)
    ice_microphysics(o)
    check_mc_var_names(m)
    return nothing
end
