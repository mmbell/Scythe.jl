# Mass-constrained refit for nested patches (OPT-IN: `options[:nest_mass_refit]`,
# `numerics.nest_mass_refit` = off | patch | local | profile). DEFAULT `:off` on every run (the author's
# decision of 2026-12-11, reverting the `auto` -> patch default of 2026-12-10: the patch form's
# per-vertical-block correction accumulates banded local changes, up to ~1 K/h in the inner TC
# nest, so nothing is on by default until the per-patch target and the correction shape are
# resolved). `:off` is the model before the option, bitwise. A single-patch run never reaches it.
#
# WHY (reference/session_2026-11_psd_aerosol/nest_interface_stage0/rootcause/RESULTS.txt).
# The per-step refit of a patch (the l_q-filtered, radially weighted projection of the
# dynamics' end state onto the spline) conserves the quadrature integral of the WHOLE patch
# exactly when its BCs admit the constant, but it moves mass of order 1e-9..1e-8 of the patch
# across every face, every step. The nest cuts the domain at each interface x_I and treats the
# two sides differently:
#   PARENT  its refit includes the collar (R0 end), so it moves mass across x_I between its
#           nominal area and its collar; the collar is then OVERWRITTEN from the child, which never
#           lost that mass ("T", 80 % of the whole-nest dry-mass gain on the coarse TC).
#   CHILD   its refit pins the border trio to the parent's (R3X); the pinned fit is not orthogonal
#           to the constant, so the child's integral changes by the trio mismatch's projection
#           ("Pin", 20 %).
# Together: whole-nest dry mass +5e-4/day, E_t +2.7e-3/day, while the dynamics conserve the nest
# to ~1e-14 per step.
#
# THE CONSTRAINT. One linear constraint per refit, per conserved linear slot and per stored
# vertical block z (a k-mode of RiRk; the single block of R):
#     child (no collar):  I_tot . a_z = sum_m B_z,m                (its whole patch)
#     parent:             I_nom . a_z = sum_m B_z,m - c_z           (its nominal area)
# with B_z the B-vector the refit solves (the dynamics' end state, weak-form increments
# included: those are derivative B-sums and add nothing to sum_m B_z,m), I the quadrature
# functional I_m = sum_i W_i phi_m(x_i) (Springsteel's own weights, the radial r included on the
# cylinder) over the whole patch or over its nominal cells, and c_z = sum_{i in collar} W_i b_z(x_i)
# the collar's share of the end state (b_z(x_i) the vertical load of mish column i, from the tile
# that owns the collar after calcTendency, the same arithmetic as the B it formed). sum_m phi_m = 1,
# so sum_m B_z,m is the end state's integral over the whole patch. Per block z the constraint holds
# separately, so the horizontal integral of every vertical load is kept (and with it the 2-D
# integral, which is their sum when the vertical leg conserves column integrals, true for the
# constant-admitting vertical BCs of the conserved slots).
#
# THE CORRECTION is made in B-space, so every consumer of the stored state (the workers' refit,
# gridTransform!, the trio payload, the collar evaluation, the checkpoint) sees one consistent
# state: B_z <- B_z + lambda D with D a fixed direction. The refit is linear, a = Gamma'(PQ \
# Gamma(B - pq ahat)) + ahat, so the coefficients move by lambda g, g = SA(D, ahat = 0).
#   :patch  D = I (I_nom for a parent, I_tot for a child): g is the fit-metric representer of the
#           mass functional over the free coefficients -- the minimum-norm correction, a nearly
#           uniform density shift over the whole patch (collar included).
#   :local  one direction per interface side s, D_s = pq da_s with da_s = (pq_ZZ \ I_Z) on the
#           NEST_MASS_LOCAL_COEFFS free coefficients Z nearest the interface whose support reaches
#           the nominal area (the minimum-norm correction in the fit metric confined to Z), so
#           g_s = da_s exactly: the correction lives within NEST_MASS_LOCAL_COEFFS + 3 own cells of
#           the interface. Each side corrects its own error:
#             collar side c:  E_c   = c_z - I_col,c . a_z  (what the refit moved out of the collar
#                                      into the nominal area, the "T" of that interface)
#             R3X side:       E_pin = I_tot . a_z - sum_m B_z,m (the pinned fit's whole-patch
#                                      change, the "Pin" of that interface)
#           and I_nom . a_z - target = E_pin + sum_c E_c exactly; lambda_s = -E_s / (I_nom . g_s).
#           A patch with no R3X side books E_pin (rounding there) on its first collar side. A patch
#           with TWO R3X sides is refused under :local (the pin error would need a split between
#           the sides; not built).
#   :profile  the SAME per-patch target as :patch, but held for the patch's 2-D nominal integral
#           (the sum over the blocks z) with ONE multiplier theta per slot per patch, along
#           D_z = w_z I_nom, w_z the k-load of the slot's reference profile (w = SB_k(ref), normalized
#           to sum 1): the B of the field theta' ref(z) chi_nom(x), i.e. a near-uniform RELATIVE shift
#           of the reference column over the patch. theta = -sum_z err_z / sum_z w_z Fg_z.
#           Candidate "B" of nest_interface_stage0/patch_target/RESULTS.txt: :patch's per-block
#           multipliers alternate in sign between 1-3 km layers step after step (the per-block errors
#           are a vertical redistribution near the interface that nearly cancels in the column) and
#           accumulate into banded local changes (~1 K/h max in the inner TC nest); one multiplier per
#           slot has no vertical structure of its own (2dz share 0, max 0.13 K/h). It gives up
#           per-block closure, which is not a conservation law (vertical fluxes move mass between
#           blocks). The reference profiles are rho_dbar and E_tbar of the pressure-reference sets,
#           taken from the patch's own reference state; they are strictly positive, the k-loads of a
#           positive profile are positive (B-spline values x Gauss weights), and Fg_z = I_nom . SA(I_nom, 0)
#           > 0 (the fit metric is positive definite), so sum_z w_z Fg_z > 0 and is never small relative
#           to the Fg_z: there is no degenerate patch. A slot without a positive reference profile has
#           no relative shift to make and is REFUSED (a slot list naming another slot on RiRk; a
#           non-positive profile), never regularized. On R (one block) w = [1] and :profile is :patch.
# Every F . a is evaluated without a solve: F . a = g_F . B + (F - pq g_F) . ahat (PQ symmetric),
# with g_F = SA(F, 0) precomputed, checked against the real SA at setup.
#
# WHERE: `nest_mass_refit!` runs on the group master inside `run_nested_patch`, after the halo
# accumulation and the parent-trio payload (the ahat the refit honours) and before the workers'
# splineTransform!, on the shared B. Explicit and exact-SI paths alike (both end in calcTendency +
# halo accumulation). Tiles: the collar share is gathered from whichever worker owns the collar
# columns (`nest_mass_collar_share`). Restarts: the constraint holds no state (targets come from the
# step's own B and end state), and the checkpoint stores the corrected B.
#
# SLOTS: the linear, unbounded conserved slots -- `rho_d` and `E_t` on the moist-compressible sets
# (perturbation slots; the reference is horizontally uniform, so its nominal integral is
# constant). NOT the water slots: they are bhyp-transformed (nu), so a linear constraint on nu does
# not conserve water mass, and parents carry an i-leg positivity bound (a nonlinear fit). Not p,
# Q_ss, u, w, v (not conserved densities). `options[:nest_mass_refit_vars]` overrides the list
# (library / test use, e.g. the LinearAdvection1D `u`); a slot with an i-leg positivity bound is
# refused.
#
# GEOMETRY: R and RiRk (XZ and axisymmetric). RL/RLR are refused: there only azimuthal wavenumber 0
# carries the integral and the constraint would apply to its block alone; not built.
#
# THE VAPOR CONSTRAINT (OPT-IN: `options[:nest_water_refit]`, `numerics.nest_water_refit` = off |
# profile; DEFAULT off, the model without it bitwise). A second, independent instance of the same
# machinery on the prognostic vapor slot (`nu_v` under the vapor transform, `rho_v` without), in
# the `:profile` form: each patch's refit of the vapor slot is held to the nominal 2-D integral of
# its own end state with ONE multiplier per patch along the slot's reference profile (`nu_vbar`,
# `mc_nu_vbar`). Why this is legitimate although the water slots are "not linear in mass" (SLOTS
# below): the census's water anchor is LINEAR in the slot (rho_d + sum_k alpha_k nu_k, alpha = 2
# for a bhyp slot, 1 for a density), so holding the slot's integral holds the anchor's vapor part;
# what is not linear is the recovered vapor density, which the constraint does not claim
# (reference/session_2026-11_psd_aerosol/nest_vapor_rootcause/RESULTS.txt: the nested water
# residual is the T/Pin refit error on the vapor slot; profile on it closes the water budget to
# 1.3e-12 in a storm crossing an interface). It is BOOKKEEPING, NOT A CURE: the error is made at
# the border and the correction spreads it uniformly (in relative terms) over the patch. The
# condensate is not touched (the FV/DG condensate crosses nests through the conservative register;
# an explicit spline condensate keeps its own refit error). No clamping, no caps: one linear
# B-space increment. Its trace (`nest_mass_trace` > 0) goes to `nest_water_trace.{txt,bin}`.

"The values of `options[:nest_mass_refit]` (absent = `:off`)."
const NEST_MASS_REFIT_MODES = (:off, :patch, :local, :profile)

"""
    NEST_MASS_LOCAL_COEFFS

Width of the `:local` correction zone of [`nest_mass_refit!`](@ref): the number of free spline
coefficients next to each interface that the correction may move (those nearest the interface
whose support reaches the nominal area; a child's pinned trio and a parent's collar-only
coefficient excluded). Counted in the patch's own coefficients, so the zone is the same number of
own cells at every resolution and nest depth: the correction field lies within
`NEST_MASS_LOCAL_COEFFS + 3` own cells of the interface (7 child cells next to an R3X side; the
collar plus 4 nominal cells of a parent).
"""
const NEST_MASS_LOCAL_COEFFS = 4

"""
    nest_mass_refit_mode(options) -> Symbol

The mode a nest patch runs: `options[:nest_mass_refit]`, `:off` when the key is absent (the
default). `integrate_nested_model` reads it once for the whole nest and `run_nested_patch`
writes it into its group master's copy of the options, so the NetCDF attributes and the
checkpoints of every nest patch record it.
"""
nest_mass_refit_mode(o::AbstractDict) = get(o, :nest_mass_refit, :off)::Symbol

"""
    nest_mass_refit_notice(models) -> String

The one start-up line of a nested run naming its mode (printed by `integrate_nested_model`):
`numerics.nest_mass_refit = off (the default)` for a nest without the key, else the explicit
value.
"""
function nest_mass_refit_notice(models)
    o = models[1].options
    mode = nest_mass_refit_mode(o)
    return "Scythe: numerics.nest_mass_refit = $(mode)" *
           (haskey(o, :nest_mass_refit) ? " (explicit)" : " (the default)")
end

"""
    nest_mass_refit_archive_mode(checkpoint) -> Symbol

The mode recorded in a nest patch's `.jld2` checkpoint (`write_restart` records the key
`nest_mass_refit` wherever the model's options carry it, i.e. on every nest patch run by
`integrate_nested_model`). A checkpoint without the key was written without the constraint
(every nested run before the mode was recorded, whose default was off): `:off`.
"""
function nest_mass_refit_archive_mode(path::AbstractString)
    JLD2.jldopen(path, "r") do f
        haskey(f, "nest_mass_refit") ? Symbol(f["nest_mass_refit"]::String) : :off
    end
end

"""
    nest_mass_refit_restart_note(checkpoint, mode, patch; bookings = :off) -> Union{String,Nothing}

A restart of nest patch `patch` from `checkpoint` under `mode`: `nothing` when the
archive was written under the same mode (or the initial condition is not a `.jld2` checkpoint),
else the one line `integrate_nested_model` prints. The change is ALLOWED, not refused: a nested
restart is warm in any case (`run_nested_patch` carries no restart state, so it is never bit for
bit), and the constraint holds no state of its own (its targets are the step's own end state),
so turning it on at a restart conserves the nest integrals from the first step on, and turning
it off returns the old exchange error. Logged so the record of a chained run says where its
numerics changed. `bookings` is the run's `nest_interface_bookings` mode: the bookings refuse
both refit constraints, so under them the closing advice names both settings to change.
"""
function nest_mass_refit_restart_note(path::AbstractString, mode::Symbol, patch::Int;
                                     bookings::Symbol = :off)
    (endswith(path, ".jld2") && isfile(path)) || return nothing
    was = nest_mass_refit_archive_mode(path)
    was === mode && return nothing
    return "Scythe: nest $(patch) restarts from $(path), written under nest_mass_refit = " *
           "$(was)" * (was === :off ? " (or before the mode was recorded)" : "") *
           "; this run applies $(mode) from its first step. Allowed: a nested restart is warm " *
           "(not bit for bit) either way and the constraint carries no state. " *
           _nest_refit_continue_advice("nest_mass_refit", was, bookings)
end

# The closing sentence of a refit restart note: the settings that continue as the archive ran.
# The conservative interface bookings refuse either refit constraint, so under them a constraint
# that was on can only be restored with the bookings turned off.
_nest_refit_continue_advice(key::AbstractString, was::Symbol, bookings::Symbol) =
    (bookings === :off || was === :off) ?
        "Set numerics.$(key) = \"$(was)\" to continue as the archive ran." :
        "To continue as the archive ran, set numerics.nest_interface_bookings = \"off\" and " *
        "numerics.$(key) = \"$(was)\" (the bookings refuse $(key) != off)."

"Record the run mode in a checkpoint `write_restart` just wrote (only where the options carry it)."
function nest_mass_refit_record!(path::AbstractString, o::AbstractDict)
    haskey(o, :nest_mass_refit) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["nest_mass_refit"] = String(o[:nest_mass_refit]::Symbol)
    end
    return nothing
end

"The values of `options[:nest_water_refit]` (absent = `:off`): the vapor constraint's forms."
const NEST_WATER_REFIT_MODES = (:off, :profile)

"""
    nest_water_refit_mode(options) -> Symbol

The vapor constraint a nest patch runs: `options[:nest_water_refit]`, `:off` when the key is
absent (the default; the model without the option, bitwise).
"""
nest_water_refit_mode(o::AbstractDict) = get(o, :nest_water_refit, :off)::Symbol

"""
    nest_water_refit_vars(model) -> Vector{String}

The slot the vapor constraint acts on: the prognostic vapor (`vapor_var_name`: `nu_v` under the
vapor transform, `rho_v` without) on the pressure-reference (moist-compressible) sets; none
elsewhere (refused there).
"""
nest_water_refit_vars(model) =
    uses_pressure_reference(model.equation_set) ? [vapor_var_name(model.options)] : String[]

"Record the vapor constraint's mode in a checkpoint `write_restart` just wrote (only where the options carry the key, i.e. when on)."
function nest_water_refit_record!(path::AbstractString, o::AbstractDict)
    haskey(o, :nest_water_refit) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["nest_water_refit"] = String(o[:nest_water_refit]::Symbol)
    end
    return nothing
end

"""
    nest_water_refit_archive_mode(checkpoint) -> Symbol

The vapor-constraint mode recorded in a nest patch's `.jld2` checkpoint
(`nest_water_refit_record!` writes the key only when the constraint is on). A checkpoint
without the key ran with it off: `:off`.
"""
function nest_water_refit_archive_mode(path::AbstractString)
    JLD2.jldopen(path, "r") do f
        haskey(f, "nest_water_refit") ? Symbol(f["nest_water_refit"]::String) : :off
    end
end

"""
    nest_water_refit_restart_note(checkpoint, mode, patch; bookings = :off) -> Union{String,Nothing}

A restart of nest patch `patch` from `checkpoint` under the vapor-constraint `mode`: `nothing`
when the archive was written under the same mode (or the initial condition is not a `.jld2`
checkpoint), else the one line `integrate_nested_model` prints. ALLOWED, as for
[`nest_mass_refit_restart_note`](@ref): a nested restart is warm either way and the
constraint carries no state (its target is the step's own end state), so turning it on
closes the nest water budget from the first step on and turning it off returns the border
error. Logged so the record of a chained run says where its numerics changed. `bookings` as
for the mass note (the bookings refuse `nest_water_refit != off`).
"""
function nest_water_refit_restart_note(path::AbstractString, mode::Symbol, patch::Int;
                                      bookings::Symbol = :off)
    (endswith(path, ".jld2") && isfile(path)) || return nothing
    was = nest_water_refit_archive_mode(path)
    was === mode && return nothing
    return "Scythe: nest $(patch) restarts from $(path), written under nest_water_refit = " *
           "$(was)" * (was === :off ? " (or before the mode was recorded)" : "") *
           "; this run applies $(mode) from its first step. Allowed: a nested restart is warm " *
           "(not bit for bit) either way and the constraint carries no state. " *
           _nest_refit_continue_advice("nest_water_refit", was, bookings)
end

"""
    validate_nest_water_refit(models)

Refuse an unsupported vapor-constraint request at `build_nest`: an unknown mode (only `:off` and
`:profile` are built), a geometry other than RiRk (on RLR only wavenumber 0 carries the
integral, as for `nest_mass_refit`), an equation set without a vapor slot and a pressure
reference, a vapor slot with an i-direction positivity bound (a nonlinear fit), and the
experimental all-water FV/DG transport (the vapor is no spline slot there). Inert when off.
"""
function validate_nest_water_refit(models)
    o = models[1].options
    mode = get(o, :nest_water_refit, :off)
    mode isa Symbol && mode in NEST_WATER_REFIT_MODES || throw(ArgumentError(
        "options[:nest_water_refit] = $(repr(mode)): must be one of $(NEST_WATER_REFIT_MODES) " *
        "(the vapor constraint is built in the :profile form only)"))
    mode === :off && return nothing
    geom = models[1].grid_params.geometry
    geom == "RiRk" || throw(ArgumentError(
        "options[:nest_water_refit] = :$(mode) is built for RiRk (XZ, axisymmetric) nests only, " *
        "got geometry \"$(geom)\" (on RL/RLR only azimuthal wavenumber 0 carries the integral; " *
        "that per-wavenumber constraint is not built)"))
    for (i, m) in enumerate(models)
        names = nest_water_refit_vars(m)
        isempty(names) && throw(ArgumentError(
            "options[:nest_water_refit]: equation set $(m.equation_set) on patch $i has no " *
            "prognostic vapor and pressure reference; there is no vapor slot to constrain"))
        wm = water_transport_mode(m.options)
        (wm === :fv || wm === :dg) && throw(ArgumentError(
            "options[:nest_water_refit]: water_transport = :$(wm) carries the vapor on FV/DG, " *
            "not as a spline slot; the refit constraint has nothing to act on"))
        for n in names
            haskey(m.grid_params.vars, n) || throw(ArgumentError(
                "options[:nest_water_refit]: slot \"$(n)\" is not a variable of patch $i"))
            spec = get(m.grid_params.positivity, n, nothing)
            (spec !== nothing && haskey(spec, :i)) && throw(ArgumentError(
                "options[:nest_water_refit]: slot \"$(n)\" carries an i-direction positivity " *
                "bound on patch $i (a nonlinear fit); the linear constraint cannot act on it"))
        end
    end
    return nothing
end

"""
    nest_water_refit_notice(models) -> Union{String,Nothing}

The start-up line of a nested run with the vapor constraint on; `nothing` when off (the log of a
run without it is unchanged).
"""
function nest_water_refit_notice(models)
    mode = nest_water_refit_mode(models[1].options)
    mode === :off && return nothing
    return "Scythe: numerics.nest_water_refit = $(mode) (explicit): the vapor slot " *
           "$(join(nest_water_refit_vars(models[1]), ", ")) of every patch held to its own end " *
           "state's nominal integral along its reference profile (bookkeeping: the border-made " *
           "error is spread over the patch)"
end

"`options[:nest_mass_trace]`: 0 (default) = off; `n > 0` writes the per-step trace and every n-th step's per-mode multipliers."
nest_mass_trace_stride(o::AbstractDict) = get(o, :nest_mass_trace, 0)::Int

"""
    nest_mass_profile_has_ref(model, name) -> Bool

Does slot `name` have the reference profile `:profile` shapes its correction by: `rho_d`
(`ref_rho_d`) and `E_t` (`ref_total_energy`) on the pressure-reference (moist-compressible) sets.
"""
nest_mass_profile_has_ref(model, name::AbstractString) =
    uses_pressure_reference(model.equation_set) && name in ("rho_d", "E_t")

"""
    nest_mass_refit_vars(model) -> Vector{String}

The slots the constraint acts on: `options[:nest_mass_refit_vars]` when given, else
`["rho_d", "E_t"]` on the pressure-reference (moist-compressible) sets, else none.
"""
function nest_mass_refit_vars(model)
    o = model.options
    haskey(o, :nest_mass_refit_vars) && return String.(o[:nest_mass_refit_vars])
    uses_pressure_reference(model.equation_set) && return ["rho_d", "E_t"]
    return String[]
end

"""
    validate_nest_mass_refit(models, r3x_sides)

Refuse an unsupported request at `build_nest`: unknown mode, a geometry other than R/RiRk, no
(or unknown) slots, a slot with an i-direction positivity bound, `:local` on a patch with two
R3X sides, and `:profile` on RiRk for a slot without a reference profile
([`nest_mass_profile_has_ref`](@ref)). `r3x_sides[i]` is the number of child (R3X) sides of patch `i`. Inert when the mode is
`:off` (the default) and the trace is off.
"""
function validate_nest_mass_refit(models, r3x_sides::Vector{Int})
    o = models[1].options
    mode = get(o, :nest_mass_refit, :off)
    mode isa Symbol && mode in NEST_MASS_REFIT_MODES || throw(ArgumentError(
        "options[:nest_mass_refit] = $(repr(mode)): must be one of $(NEST_MASS_REFIT_MODES)"))
    stride = get(o, :nest_mass_trace, 0)
    (stride isa Int && stride >= 0) || throw(ArgumentError(
        "options[:nest_mass_trace] = $(repr(stride)): must be an integer >= 0 (0 = off)"))
    (mode === :off && stride == 0) && return nothing
    geom = models[1].grid_params.geometry
    geom in ("R", "RiRk") || throw(ArgumentError(
        "options[:nest_mass_refit] = :$(mode) (or :nest_mass_trace) is built for the R and RiRk " *
        "(XZ, axisymmetric) nests only, got geometry \"$(geom)\". On RL/RLR only azimuthal " *
        "wavenumber 0 carries the integral; that per-wavenumber constraint is not built"))
    for (i, m) in enumerate(models)
        names = nest_mass_refit_vars(m)
        isempty(names) && throw(ArgumentError(
            "options[:nest_mass_refit]: equation set $(m.equation_set) has no default conserved " *
            "slot; give options[:nest_mass_refit_vars]"))
        for n in names
            haskey(m.grid_params.vars, n) || throw(ArgumentError(
                "options[:nest_mass_refit]: slot \"$(n)\" is not a variable of patch $i"))
            spec = get(m.grid_params.positivity, n, nothing)
            (spec !== nothing && haskey(spec, :i)) && throw(ArgumentError(
                "options[:nest_mass_refit]: slot \"$(n)\" carries an i-direction positivity " *
                "bound on patch $i (a nonlinear fit); the linear constraint cannot act on it"))
        end
        if mode === :profile && geom == "RiRk"
            for n in names
                nest_mass_profile_has_ref(m, n) || throw(ArgumentError(
                    "options[:nest_mass_refit] = :profile: slot \"$(n)\" of patch $i has no reference " *
                    "profile (rho_d and E_t of the pressure-reference sets have one); the correction " *
                    "is a relative shift of that profile and is not defined without it. Use :patch"))
            end
        end
        (mode === :local && r3x_sides[i] > 1) && throw(ArgumentError(
            "options[:nest_mass_refit] = :local: patch $i is a child on both sides (two R3X " *
            "sides); splitting its pin error between the two interfaces is not built. Use :patch"))
    end
    return nothing
end

"""One interface side of a patch, as the constraint sees it."""
struct NMRSide
    kind::Symbol              # :pin (child, R3X) or :collar (parent)
    side::Symbol              # :left / :right edge of this patch
    x_interface::Float64      # nominal junction position
    cols::Vector{Int}         # :collar: the patch mish columns of the collar (empty for :pin)
end

"""
    NestMassRefit

Per-patch data of the mass-constrained refit, built once on the group master by
[`nest_mass_refit_setup`](@ref). Arrays are indexed `[m, fun, z, s]` (coefficient, functional,
vertical block, slot): functional 1 = I_nom, 2 = I_tot, 2 + c = collar c's I_col. `G` holds
g_F = SA(F, 0), `H` holds F - pq g_F, `D` the correction directions (`:patch`/`:profile` one,
`:local` one per side) and `Fg[d, z, s]` = I_nom . SA(D_d, 0). `:profile` only: `W[z, s]` the
normalized k-load of the slot's reference profile and `den[s]` = sum_z W[z, s] Fg[1, z, s].
"""
mutable struct NestMassRefit
    mode::Symbol
    slots::Vector{Int}
    names::Vector{String}
    bI::Int
    nz::Int
    sides::Vector{NMRSide}
    collar_idx::Vector{Int}           # indices into `sides` of the collar sides, in functional order
    pin_idx::Int                      # index into `sides` of the R3X side (0 = none)
    hasahat::Vector{Bool}             # per slot: does the refit carry ahat (R3X)
    G::Array{Float64,4}
    H::Array{Float64,4}
    D::Array{Float64,4}
    Fg::Array{Float64,3}
    dir_side::Vector{Int}             # :local: the side each direction corrects (`:patch`: [0])
    W::Matrix{Float64}                # :profile: [z, s] normalized reference k-load (else empty)
    den::Vector{Float64}              # :profile: [s] sum_z W Fg (else empty)
    colshare::Array{Float64,3}        # [z, s, c]: this step's collar share of the end state
    gain::Matrix{Float64}             # [z, s]: already in B, entered across the R3X face (vapor_refit.jl)
    share_jobs::Vector{Tuple{Int,Int,Vector{Int},Vector{Float64}}}  # (worker, collar c, tile cols, weights)
    # per-step results (also the trace record)
    target::Matrix{Float64}           # [z, s]
    sumB::Matrix{Float64}             # [z, s]  sum_m B before the correction (the end state)
    err::Matrix{Float64}              # [z, s]  I_nom . a - target before the correction
    Eside::Array{Float64,3}           # [z, s, side]
    lam::Array{Float64,3}             # [z, s, dir]  (:profile: theta W[z, s], the block's share)
    # trace
    stride::Int
    io_s::Union{Nothing,IOStream}
    io_l::Union{Nothing,IOStream}
    rec::Vector{Float64}
    ts::Float64
end

# a = SA(b, ahat = 0) for any BC set (the 3-argument form takes the given ahat)
_nmr_sa0(sp, b::Vector{Float64}) = CubicBSpline.SAtransform(sp, b, zeros(length(b)))

"""
    nest_mass_local_zone(N, side, kind; n = NEST_MASS_LOCAL_COEFFS) -> UnitRange{Int}

The 1-based coefficient indices (`m + 2`, m = -1..N+1) of the `:local` correction zone of a side
of a patch with `N` cells: the `n` free coefficients nearest the interface whose support reaches
the nominal area. R3X (child) side: inside the pinned trio; collar (parent) side: from the first
coefficient whose support crosses the interface (the collar-only coefficient excluded).
"""
function nest_mass_local_zone(N::Int, side::Symbol, kind::Symbol; n::Int = NEST_MASS_LOCAL_COEFFS)
    if kind === :pin
        return side === :right ? ((N - n - 1):(N - 2)) .+ 2 : (2:(n + 1)) .+ 2
    else
        return side === :left ? (0:(n - 1)) .+ 2 : ((N - n + 1):N) .+ 2
    end
end

"""
    nest_mass_refit_build(patch, model, sides; mode, names = nest_mass_refit_vars(model), stride = 0,
                          outdir = "", prefix = "nest_mass", refcol = Dict(), refprof = Dict())

Precompute everything the per-step constraint needs on `patch` (the group master's patch, whose
`ibasis.data[z, v]` splines the refit uses) for the interface `sides` ([`NMRSide`](@ref)). Checks
the fast functional evaluation and the `:local` zones against Springsteel's own SA. `refcol` maps a
slot name to the column integral of its reference profile (trace header only). `refprof` maps a
slot name to its reference profile on the patch's vertical mish (`:profile` with more than one
vertical block: required and strictly positive for every slot, else an error). `names` are the
slots (the vapor constraint passes `nest_water_refit_vars`), `prefix` the trace files' stem.
"""
function nest_mass_refit_build(patch, model, sides::Vector{NMRSide}; mode::Symbol,
                               names::Vector{String} = nest_mass_refit_vars(model),
                               directions::Symbol = mode,
                               stride::Int = 0, outdir::AbstractString = "",
                               prefix::AbstractString = "nest_mass",
                               refcol::AbstractDict = Dict{String,Float64}(),
                               refprof::AbstractDict = Dict{String,Vector{Float64}}())
    gp = model.grid_params
    slots = [gp.vars[n] for n in names]
    data = patch.ibasis.data
    nz = size(data, 1)
    bI = length(data[1, slots[1]].b)
    N = data[1, slots[1]].params.num_cells
    ns = length(slots)
    collar_idx = [k for (k, s) in enumerate(sides) if s.kind === :collar]
    pins = [k for (k, s) in enumerate(sides) if s.kind === :pin]
    length(pins) <= 1 || directions !== :local || error("nest_mass_refit_build: two R3X sides under :local")
    pin_idx = isempty(pins) ? 0 : pins[1]
    nc = length(collar_idx)
    nfun = 2 + nc
    ndir = directions === :local ? length(sides) : 1
    G = zeros(bI, nfun, nz, ns); H = zeros(bI, nfun, nz, ns)
    D = zeros(bI, ndir, nz, ns); Fg = zeros(ndir, nz, ns)
    hasahat = falses(ns)
    iD = length(data[1, slots[1]].mishPoints)
    colmask = falses(iD)
    for c in collar_idx
        colmask[sides[c].cols] .= true
    end
    for (si, v) in enumerate(slots), z in 1:nz
        sp = data[z, v]
        isempty(sp.lower) || error("nest_mass_refit: slot $(names[si]) has an i-leg positivity bound")
        hasahat[si] = CubicBSpline._has_ahat(sp)
        p = sp.params
        Itot = CubicBSpline.SBtransform(p, ones(iD))
        Inom = CubicBSpline.SBtransform(p, Float64.(.!colmask))
        funs = Vector{Vector{Float64}}([Inom, Itot])
        for c in collar_idx
            m = zeros(iD); m[sides[c].cols] .= 1.0
            push!(funs, CubicBSpline.SBtransform(p, m))
        end
        pq = Matrix(sp.pq)
        for (f, F) in enumerate(funs)
            g = _nmr_sa0(sp, F)
            G[:, f, z, si] .= g
            H[:, f, z, si] .= F .- pq * g
        end
        # self-check of the solve-free evaluation F . a = g . B + (F - pq g) . ahat
        let Bt = [sin(0.7m) + 0.1m for m in 1:bI], aht = zeros(bI)
            if hasahat[si]
                aht[1:3] .= _r3x_side_left(gp) ? [0.3, -0.2, 0.1] : 0.0
                aht[end-2:end] .= _r3x_side_right(gp) ? [0.2, 0.1, -0.4] : 0.0
            end
            a = CubicBSpline.SAtransform(sp, Bt, aht)
            for (f, F) in enumerate(funs)
                ex = dot(F, a)
                fast = dot(view(G, :, f, z, si), Bt) + dot(view(H, :, f, z, si), aht)
                abs(ex - fast) <= 1e-10 * (abs(ex) + norm(F) * norm(Bt)) || error(
                    "nest_mass_refit: solve-free functional check failed (slot $(names[si]), " *
                    "block $z, functional $f: $ex vs $fast)")
            end
        end
        if directions === :local
            for (d, s) in enumerate(sides)
                Z = nest_mass_local_zone(N, s.side, s.kind)
                (first(Z) >= 1 && last(Z) <= bI) || error("nest_mass_refit: :local zone out of range")
                da = zeros(bI)
                da[Z] .= pq[Z, Z] \ Inom[Z]
                Dd = pq * da
                g = _nmr_sa0(sp, Dd)
                norm(g .- da) <= 1e-9 * norm(da) || error(
                    "nest_mass_refit: the :local zone of the $(s.side) side of this patch " *
                    "($(N) cells) touches a boundary-folded or pinned coefficient; the patch is " *
                    "too narrow for NEST_MASS_LOCAL_COEFFS = $(NEST_MASS_LOCAL_COEFFS)")
                D[:, d, z, si] .= Dd
                Fg[d, z, si] = dot(Inom, g)
            end
        else
            D[:, 1, z, si] .= Inom
            Fg[1, z, si] = dot(Inom, G[:, 1, z, si])
        end
    end
    if directions === :local
        zs = [Set(nest_mass_local_zone(N, s.side, s.kind)) for s in sides]
        for a in eachindex(zs), b in (a + 1):length(zs)
            isempty(intersect(zs[a], zs[b])) || error(
                "nest_mass_refit: the :local zones of the two interfaces of this patch overlap " *
                "($(N) cells); widen the patch")
        end
    end
    dir_side = directions === :local ? collect(eachindex(sides)) : [0]
    W, den = mode === :profile ? _nmr_profile_weights(patch, names, slots, nz, Fg, refprof) :
                                 (zeros(0, 0), Float64[])
    nsd = length(sides)
    reclen = 1 + ns * (6 + nsd)
    nmr = NestMassRefit(mode, slots, names, bI, nz, sides, collar_idx, pin_idx, collect(hasahat),
                        G, H, D, Fg, dir_side, W, den, zeros(nz, ns, max(nc, 1)), zeros(nz, ns),
                        Tuple{Int,Int,Vector{Int},Vector{Float64}}[],
                        zeros(nz, ns), zeros(nz, ns), zeros(nz, ns), zeros(nz, ns, nsd),
                        zeros(nz, ns, ndir),
                        stride, nothing, nothing, zeros(reclen), model.ts)
    if stride > 0
        mkpath(outdir)
        _nmr_write_header(nmr, patch, model, outdir, refcol, prefix)
        nmr.io_s = open(joinpath(outdir, "$(prefix)_trace.bin"), "w")
        nmr.io_l = open(joinpath(outdir, "$(prefix)_lambda.bin"), "w")
    end
    return nmr
end

"""
    _nmr_profile_weights(patch, names, slots, nz, Fg, refprof) -> (W, den)

`:profile`'s direction weights: `W[z, s]` the k-load of slot s's reference profile
(`kbasis._sb_matrix * ref`, the B of the profile in k) normalized to sum 1, and
`den[s] = sum_z W[z, s] Fg[1, z, s]`, the nominal integral of the correction per unit theta. One
vertical block (R): `W = 1`. A missing or not strictly positive profile is refused (the
correction is a relative shift of the reference column; see the file header).
"""
function _nmr_profile_weights(patch, names, slots, nz, Fg, refprof)
    ns = length(slots)
    W = zeros(nz, ns); den = zeros(ns)
    for (si, v) in enumerate(slots)
        if nz == 1
            W[1, si] = 1.0
        else
            haskey(refprof, names[si]) || error(
                "nest_mass_refit = :profile: slot $(names[si]) has no reference profile on this " *
                "patch; the correction is a relative shift of the slot's reference column")
            prof = Vector{Float64}(refprof[names[si]])
            sb = patch.kbasis.data[v]._sb_matrix
            length(prof) == size(sb, 2) || error(
                "nest_mass_refit = :profile: the reference profile of $(names[si]) has " *
                "$(length(prof)) points, the patch's vertical mish $(size(sb, 2))")
            all(>(0.0), prof) || error(
                "nest_mass_refit = :profile: the reference profile of $(names[si]) is not strictly " *
                "positive (min $(minimum(prof))); a relative shift of it is not a density shift")
            w = Vector(sb * prof)
            all(>(0.0), w) || error("nest_mass_refit = :profile: a k-load of $(names[si])'s reference is not positive")
            w ./= sum(w)
            W[:, si] .= w
        end
        d = 0.0
        for z in 1:nz
            d += W[z, si] * Fg[1, z, si]
        end
        den[si] = d
    end
    return W, den
end

_r3x_side_left(gp) = _r3x_side(gp.BCL, gp.vars)
_r3x_side_right(gp) = _r3x_side(gp.BCR, gp.vars)

function _nmr_write_header(nmr::NestMassRefit, patch, model, outdir, refcol, prefix = "nest_mass")
    sp = patch.ibasis.data[1, nmr.slots[1]]
    p = sp.params
    open(joinpath(outdir, "$(prefix)_trace.txt"), "w") do io
        println(io, "# nest_mass_refit trace (src/nest_mass_refit.jl). Records Float64, little endian.")
        println(io, "# nest_mass_trace.bin, one record per step: [time_s, then per slot: sumB, target, Fa_fit, Fa_new, corr, lam_l1, E_side...]")
        println(io, "#   sums over the vertical blocks z of: sumB = sum_m B (whole patch end state), target (nominal end state),")
        println(io, "#   Fa_fit = I_nom.a of the unconstrained refit, Fa_new = I_nom.a after the correction (= Fa_fit when off),")
        println(io, "#   corr = sum lambda (I_nom.g) (= Fa_new - Fa_fit up to rounding), lam_l1 = sum_z sum_dir |lambda|, E_side per side (pin: I_tot.a - sumB; collar: c - I_col.a)")
        println(io, "# nest_mass_lambda.bin, every stride-th step: [time_s, then per slot, per direction: lambda_z for z = 1..nz]")
        println(io, "mode=$(nmr.mode)")
        println(io, "stride=$(nmr.stride)")
        println(io, "slots=" * join(nmr.names, ","))
        println(io, "nz=$(nmr.nz)")
        println(io, "bI=$(nmr.bI)")
        println(io, "ndir=$(size(nmr.D, 2))")
        println(io, "ts=$(model.ts)")
        println(io, "reclen=$(length(nmr.rec))")
        println(io, "sides=" * join(["$(s.kind):$(s.side):$(s.x_interface)" for s in nmr.sides], ","))
        println(io, "dir_side=" * join(nmr.dir_side, ","))
        println(io, "num_cells=$(p.num_cells)")
        println(io, "xmin=$(p.xmin)")
        println(io, "xmax=$(p.xmax)")
        println(io, "l_q=$(p.l_q)")
        println(io, "weight=$(p.weight)")
        println(io, "mubar=$(p.mubar)")
        colm = falses(length(sp.mishPoints))
        for s in nmr.sides
            colm[s.cols] .= true
        end
        println(io, "nominal_area=$(sum(CubicBSpline.SBtransform(p, Float64.(.!colm))))")
        if nmr.mode === :profile
            println(io, "# :profile: theta_<slot> per step = corr / den_<slot> (corr from nest_mass_trace.bin); the")
            println(io, "#   correction of block z is theta W_z D_1 (W_<slot> below, normalized reference k-load)")
            for (si, n) in enumerate(nmr.names)
                println(io, "den_$(n)=$(nmr.den[si])")
                println(io, "W_$(n)=" * join(view(nmr.W, :, si), ","))
            end
        end
        for (si, n) in enumerate(nmr.names)
            println(io, "refcol_$(n)=$(get(refcol, n, 0.0))")
            for d in 1:size(nmr.D, 2)
                println(io, "D_$(n)_$(d)=" * join(view(nmr.D, :, d, 1, si), ","))
                println(io, "g_$(n)_$(d)=" * join(_nmr_sa0(patch.ibasis.data[1, nmr.slots[si]], collect(view(nmr.D, :, d, 1, si))), ","))
            end
        end
    end
    return nothing
end

"""
    nest_collar_share!(out, tile, slots, cols, wts)

Add this tile's collar share of the end state to `out[z, s]`: `sum_q wts[q] b_z(x_cols[q])` per
slot, `b_z` the vertical load of the tile's mish column (the tile's own k-spline projection, the
arithmetic `spectralTransform` used on the same `tile.physical` after `calcTendency`). `cols` are
tile-local mish columns, `wts` their i-quadrature weights. On R the load is the value.
Allocation-free.
"""
function nest_collar_share!(out::AbstractMatrix{Float64}, tile, slots::AbstractVector{Int},
                            cols::AbstractVector{Int}, wts::AbstractVector{Float64})
    ph = tile.physical
    if tile.params.geometry == "R"
        @inbounds for (si, v) in enumerate(slots)
            s = 0.0
            for (q, c) in enumerate(cols)
                s += wts[q] * ph[c, v, 1]
            end
            out[1, si] += s
        end
        return out
    end
    kD = tile.params.kDim
    @inbounds for (si, v) in enumerate(slots)
        M = tile.kbasis.data[v]._sb_matrix
        rv = rowvals(M); nzv = nonzeros(M)
        for (q, c) in enumerate(cols)
            r0 = (c - 1) * kD
            w = wts[q]
            for j in 1:kD
                x = w * ph[r0 + j, v, 1]
                for p in nzrange(M, j)
                    out[rv[p], si] += nzv[p] * x
                end
            end
        end
    end
    return out
end

"Worker entry: this tile's collar share (`nz x nslots`), for the master's gather."
function nest_mass_collar_share(mtile, slots::Vector{Int}, cols::Vector{Int},
                                wts::Vector{Float64}, nz::Int)
    out = zeros(nz, length(slots))
    nest_collar_share!(out, mtile.tile, slots, cols, wts)
    return out
end

"""
    nest_mass_refit_setup(patch, model, parent_links, child_links, inj_maps, workerids; kind = :mass) -> NestMassRefit or nothing

Build the constraint for one nest patch inside `run_nested_patch` (on the group master), or
`nothing` when the mode is `:off` and the trace is off (the model without the option, bitwise).
`kind = :mass` is `nest_mass_refit` (rho_d, E_t); `kind = :water` the vapor constraint
(`nest_water_refit`, its own slot list, reference profile and trace files; `nothing` whenever it
is off, trace or not).
"""
function nest_mass_refit_setup(patch, model, parent_links, child_links, inj_maps, workerids;
                               kind::Symbol = :mass)
    o = model.options
    water = kind === :water
    # `kind = :books`: the side errors and the `:local` shapes of the conservative interface
    # bookings (src/nest_interface_bookings.jl): mode :off (nothing corrected here), no trace
    books = kind === :books
    mode = water ? nest_water_refit_mode(o) : books ? :off : nest_mass_refit_mode(o)
    stride = books ? 0 : nest_mass_trace_stride(o)
    (water && mode === :off) && return nothing
    (!books && mode === :off && stride == 0) && return nothing
    gp = model.grid_params
    kDe = gp.geometry == "R" ? 1 : gp.kDim
    dx = (gp.iMax - gp.iMin) / gp.num_cells
    sides = NMRSide[]
    _r3x_side_left(gp) && push!(sides, NMRSide(:pin, :left, gp.iMin, Int[]))
    _r3x_side_right(gp) && push!(sides, NMRSide(:pin, :right, gp.iMax, Int[]))
    iD = gp.iDim
    for cl in child_links
        cols = sort(unique([(r - 1) ÷ kDe + 1 for r in cl.collar_rows]))
        left = first(cols) == 1
        push!(sides, NMRSide(:collar, left ? :left : :right,
                             left ? gp.iMin + dx : gp.iMax - dx, cols))
    end
    isempty(sides) && return nothing
    names = water ? nest_water_refit_vars(model) : books ? nest_books_names(model) : nest_mass_refit_vars(model)
    refcol = Dict{String,Float64}()
    refprof = Dict{String,Vector{Float64}}()
    if !books && uses_pressure_reference(model.equation_set) && gp.geometry == "RiRk"
        for n in names
            prof = water ? get_val_from(workerids[1], :(collect(Float64, Scythe.mc_nu_vbar(mtile)))) :
                   n == "rho_d" ? get_val_from(workerids[1], :(collect(view(Scythe.ref_rho_d(mtile.ref_state), :, 1)))) :
                   n == "E_t" ? get_val_from(workerids[1], :(collect(view(Scythe.ref_total_energy(mtile.ref_state), :, 1)))) :
                   nothing
            prof === nothing && continue
            refcol[n] = sum(patch.kbasis.data[gp.vars[n]]._sb_matrix * prof)
            refprof[n] = prof
        end
    end
    nmr = nest_mass_refit_build(patch, model, sides; mode = mode, names = names, stride = stride,
                                directions = books ? :local : mode,
                                outdir = model.output_dir, prefix = water ? "nest_water" : "nest_mass",
                                refcol = refcol, refprof = refprof)
    # who owns which collar columns (tile-local), with the patch-level i-quadrature weights
    W = vec(sum(patch.ibasis.data[1, nmr.slots[1]]._sb_matrix; dims = 1))
    for (ci, c) in enumerate(nmr.collar_idx)
        s = sides[c]
        li = findfirst(cl -> sort(unique([(r - 1) ÷ kDe + 1 for r in cl.collar_rows])) == s.cols, child_links)
        for (w, sel, local_rows) in inj_maps[li]
            pcols = [(child_links[li].collar_rows[q] - 1) ÷ kDe + 1 for q in sel]
            lcols = [(r - 1) ÷ kDe + 1 for r in local_rows]
            keep = unique(i -> lcols[i], eachindex(lcols))
            push!(nmr.share_jobs, (w, ci, lcols[keep], W[pcols[keep]]))
        end
    end
    println("$(water ? "nest_water_refit" : books ? "nest_interface_bookings (side errors)" : "nest_mass_refit"): mode $(mode), slots $(join(names, ", ")), sides " *
            join(["$(s.kind)@$(s.side) x=$(s.x_interface)" for s in sides], ", ") *
            (stride > 0 ? ", trace every step (multipliers every $(stride))" : ""))
    return nmr
end

"""
    nest_mass_gather!(nmr)

Collect this step's collar share of the end state from the workers that own the collar columns
(after the tiles' advance, i.e. after `calcTendency`), in a fixed order.
"""
function nest_mass_gather!(nmr::NestMassRefit)
    fill!(nmr.colshare, 0.0)
    nz = nmr.nz
    for (w, ci, lcols, wts) in nmr.share_jobs
        out = fetch(get_from(w, :(Scythe.nest_mass_collar_share(mtile, $(nmr.slots), $(lcols), $(wts), $(nz)))))
        out isa Exception && throw(out)
        @views nmr.colshare[:, :, ci] .+= out
    end
    return nmr
end

"""
    nest_mass_refit!(nmr, shared, patch, t)

The per-step constraint on the shared B (see the file header): targets, the unconstrained
refit's nominal integral and the per-side errors per slot and vertical block, and (unless the mode
is `:off`) the B-space correction. Writes the trace record when the trace is on. Allocation-free
apart from the trace I/O.
"""
function nest_mass_refit!(nmr::NestMassRefit, shared::AbstractMatrix{Float64}, patch, t::Int)
    bI = nmr.bI
    G, H, D, Fg = nmr.G, nmr.H, nmr.D, nmr.Fg
    nc = length(nmr.collar_idx)
    data = patch.ibasis.data
    ndir = size(D, 2)
    @inbounds for (si, v) in enumerate(nmr.slots)
        for z in 1:nmr.nz
            r0 = (z - 1) * bI
            sumB = 0.0; Fa = 0.0; Ia = 0.0
            for m in 1:bI
                B = shared[r0 + m, v]
                sumB += B
                Fa += G[m, 1, z, si] * B
                Ia += G[m, 2, z, si] * B
            end
            ah = data[z, v].ahat
            if nmr.hasahat[si]
                for m in 1:bI
                    Fa += H[m, 1, z, si] * ah[m]
                    Ia += H[m, 2, z, si] * ah[m]
                end
            end
            sumB -= nmr.gain[z, si]              # (zero but under the limited vapor refit)
            target = sumB
            Epin = Ia - sumB
            for s in eachindex(nmr.sides)
                nmr.Eside[z, si, s] = 0.0
            end
            nmr.pin_idx > 0 && (nmr.Eside[z, si, nmr.pin_idx] = Epin)
            for ci in 1:nc
                col = nmr.colshare[z, si, ci]
                target -= col
                Ica = 0.0
                for m in 1:bI
                    Ica += G[m, 2 + ci, z, si] * shared[r0 + m, v]
                end
                if nmr.hasahat[si]
                    for m in 1:bI
                        Ica += H[m, 2 + ci, z, si] * ah[m]
                    end
                end
                nmr.Eside[z, si, nmr.collar_idx[ci]] = col - Ica
            end
            # no R3X side: the (rounding) whole-patch residual goes with the first collar side
            (nmr.pin_idx == 0 && nc > 0) && (nmr.Eside[z, si, nmr.collar_idx[1]] += Epin)
            err = Fa - target
            nmr.target[z, si] = target
            nmr.sumB[z, si] = sumB
            nmr.err[z, si] = err
            for d in 1:ndir
                nmr.lam[z, si, d] = 0.0
            end
            (nmr.mode === :off || nmr.mode === :profile) && continue
            if nmr.mode === :patch
                lam = -err / Fg[1, z, si]
                nmr.lam[z, si, 1] = lam
                for m in 1:bI
                    shared[r0 + m, v] += lam * D[m, 1, z, si]
                end
            else
                for d in 1:ndir
                    lam = -nmr.Eside[z, si, nmr.dir_side[d]] / Fg[d, z, si]
                    nmr.lam[z, si, d] = lam
                    for m in 1:bI
                        shared[r0 + m, v] += lam * D[m, d, z, si]
                    end
                end
            end
        end
        # :profile: one multiplier for the slot, once every block's error is known
        nmr.mode === :profile && _nmr_profile_apply!(shared, nmr.err, nmr.W, nmr.den, D, nmr.lam, si, v, bI, nmr.nz)
    end
    nmr.io_s === nothing || _nmr_trace!(nmr, shared, patch, t)
    return nothing
end

"""
    _nmr_profile_apply!(shared, err, W, den, D, lam, si, v, bI, nz)

`:profile`'s correction of slot `si` (state column `v`): theta = -sum_z err[z, si] / den[si], and
B_z += theta W[z, si] D[:, 1, z, si] for every block z (`lam[z, si, 1]` = theta W[z, si]). Plain
arrays, kept out of line (the nested driver's compile path takes no new specializations).
Allocation-free.
"""
@noinline function _nmr_profile_apply!(shared::AbstractMatrix{Float64}, err::Matrix{Float64},
                                       W::Matrix{Float64}, den::Vector{Float64},
                                       D::Array{Float64,4}, lam::Array{Float64,3},
                                       si::Int, v::Int, bI::Int, nz::Int)
    E = 0.0
    @inbounds for z in 1:nz
        E += err[z, si]
    end
    theta = -E / den[si]
    @inbounds for z in 1:nz
        c = theta * W[z, si]
        lam[z, si, 1] = c
        r0 = (z - 1) * bI
        for m in 1:bI
            shared[r0 + m, v] += c * D[m, 1, z, si]
        end
    end
    return nothing
end

function _nmr_trace!(nmr::NestMassRefit, shared, patch, t::Int)
    rec = nmr.rec
    bI = nmr.bI
    data = patch.ibasis.data
    nsd = length(nmr.sides)
    k = 1
    rec[k] = t * nmr.ts
    @inbounds for (si, v) in enumerate(nmr.slots)
        sumB = 0.0; tgt = 0.0; Ffit = 0.0; Fnew = 0.0; corr = 0.0; l1 = 0.0
        for z in 1:nmr.nz
            r0 = (z - 1) * bI
            f = 0.0
            for m in 1:bI
                f += nmr.G[m, 1, z, si] * shared[r0 + m, v]
            end
            if nmr.hasahat[si]
                ah = data[z, v].ahat
                for m in 1:bI
                    f += nmr.H[m, 1, z, si] * ah[m]
                end
            end
            Fnew += f
            tgt += nmr.target[z, si]
            Ffit += nmr.err[z, si] + nmr.target[z, si]
            c = 0.0
            for d in 1:size(nmr.D, 2)
                c += nmr.lam[z, si, d] * nmr.Fg[d, z, si]
                l1 += abs(nmr.lam[z, si, d])
            end
            corr += c
            sumB += nmr.sumB[z, si]
        end
        rec[k + 1] = sumB; rec[k + 2] = tgt; rec[k + 3] = Ffit; rec[k + 4] = Fnew
        rec[k + 5] = corr; rec[k + 6] = l1
        for s in 1:nsd
            e = 0.0
            for z in 1:nmr.nz
                e += nmr.Eside[z, si, s]
            end
            rec[k + 6 + s] = e
        end
        k += 6 + nsd
    end
    write(nmr.io_s, rec)
    if t % nmr.stride == 0
        write(nmr.io_l, t * nmr.ts)
        write(nmr.io_l, nmr.lam)
    end
    t % 200 == 0 && (flush(nmr.io_s); flush(nmr.io_l))
    return nothing
end

"Close the trace files (end of `run_nested_patch`)."
function nest_mass_refit_close!(nmr)
    nmr === nothing && return nothing
    nmr.io_s === nothing || close(nmr.io_s)
    nmr.io_l === nothing || close(nmr.io_l)
    return nothing
end

"""
    read_nest_mass_trace(dir; prefix = "nest_mass") -> NamedTuple

Read a patch's trace (`<prefix>_trace.{txt,bin}` and `<prefix>_lambda.bin` in its output
directory; `prefix = "nest_water"` reads the vapor constraint's): `hdr` (Dict), `time` (steps), and per slot name a NamedTuple of per-step vectors
`sumB, target, Fa_fit, Fa_new, corr, lam_l1` and `E` (steps x sides); `lambda` (time,
array `[z, slot, dir, record]`).
"""
function read_nest_mass_trace(dir::AbstractString; prefix::AbstractString = "nest_mass")
    hdr = Dict{String,String}()
    for ln in eachline(joinpath(dir, "$(prefix)_trace.txt"))
        startswith(ln, "#") && continue
        i = findfirst('=', ln); i === nothing && continue
        hdr[ln[1:i-1]] = ln[i+1:end]
    end
    L = parse(Int, hdr["reclen"])
    names = split(hdr["slots"], ",")
    nsd = length(split(hdr["sides"], ","))
    raw = reinterpret(Float64, read(joinpath(dir, "$(prefix)_trace.bin")))
    n = length(raw) ÷ L
    R = reshape(collect(raw[1:n*L]), L, n)
    out = Dict{String,Any}()
    k = 1
    for nm in names
        out[nm] = (sumB = R[k+1, :], target = R[k+2, :], Fa_fit = R[k+3, :], Fa_new = R[k+4, :],
                   corr = R[k+5, :], lam_l1 = R[k+6, :], E = permutedims(R[k+7:k+6+nsd, :]))
        k += 6 + nsd
    end
    nz = parse(Int, hdr["nz"]); ndir = parse(Int, hdr["ndir"])
    lraw = reinterpret(Float64, read(joinpath(dir, "$(prefix)_lambda.bin")))
    ll = 1 + nz * length(names) * ndir
    nl = length(lraw) ÷ ll
    LR = reshape(collect(lraw[1:nl*ll]), ll, nl)
    lam = reshape(LR[2:end, :], nz, length(names), ndir, nl)
    return (hdr = hdr, time = R[1, :], slots = out, lambda_time = LR[1, :], lambda = lam)
end
