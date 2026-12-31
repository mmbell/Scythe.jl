# Grid nesting: N abutting patches of 2:1-refined resolution with per-patch
# timesteps, coupled per DeMaria et al. (1992, MWR) / Ooyama (2001, JAS):
#
# - Coarse→fine: the fine (child) patch carries a rank-3 inhomogeneous (R3X)
#   BC at each interface; its border trio comes from the parent's amplitudes
#   at the interface node, linearly interpolated in time across the parent's
#   step while the child subcycles.
# - Fine→coarse: NOT a BC. Each parent patch extends exactly one parent cell
#   past the nominal interface into the child's domain (the "collar"); the
#   parent's physical values and derivative slices at the collar mish points
#   are overwritten from the child's representation before every parent
#   tendency step, so the parent's Galerkin loads there integrate child data.
# - Fourier-ring cylinders (RL, RLR): both directions couple only the azimuthal
#   wavenumbers k ≤ k_c, the smallest ring capacity over the parent's collar
#   (`NestInterface.couple_kmax`, the ring-coupling cap; see the exchange notes
#   above `NestParentLink`).
#
# Terminology: Scythe "patch" = one full grid, "tile" = a worker slice of a
# patch. Nest members are called "nest patches" and are indexed 1..N from the
# left; parent = the coarser side of a junction, child = the finer side.

using SparseArrays

export NestedModelParameters, build_nest, NestTopology, NestInterface
export integrate_nested_model, collar_cadence_check

"""
    NestedModelParameters

Configuration for an N-patch nested run. The nest is a 1-D horizontal chain
of abutting patches sharing the vertical grid, variables, physics, and outer
BCs of `base`; each junction must have an exact 2:1 cell-width ratio (parent
= coarser side).

# Fields
- `boundaries::Vector{Float64}` — N+1 nominal patch edges, strictly increasing.
  Patch `i` nominally spans `[boundaries[i], boundaries[i+1]]`; parents are
  extended one parent cell past each junction internally (the collar).
- `num_cells::Vector{Int}` — nominal cell count per patch (collar cells are
  added internally).
- `ts::Vector{Float64}` — requested timestep per patch. Parentless (coarsest)
  patches keep their requested ts (which must agree); every child runs
  `n_sub = ceil(ts_parent/ts_requested)` substeps of exactly `ts_parent/n_sub`
  per parent step, so a float ratio like 1.8 is honored by rounding the
  child's ts *down* to the nearest integer division.
- `workers_per_patch::Vector{Int}` — distributed worker group sizes
  (used by `integrate_nested_model`).
- `base::ModelParameters` — template: equation set, physics, options,
  integration/output times, vertical axis, vars, outer BCs, output dir.
  `base.grid_params.iMin/iMax/num_cells` are ignored.
- `initial_conditions::Vector{String}` — optional explicit per-patch
  initial-condition (or restart) paths, default empty. When empty, patch `i`
  reads `nest\$(i)_<basename>` beside `base.initial_conditions` (or nothing
  when that is empty); when non-empty it must have one entry per patch and
  patch `i` reads `initial_conditions[i]` verbatim (the segment driver uses
  this to chain each patch from its own `nest{i}/<t>.jld2` checkpoint).
"""
Base.@kwdef struct NestedModelParameters
    boundaries::Vector{Float64}
    num_cells::Vector{Int}
    ts::Vector{Float64}
    workers_per_patch::Vector{Int}
    base::ModelParameters
    initial_conditions::Vector{String} = String[]
end

"""
    collar_cadence_check(nest; c_sound=340.0, u_max=90.0, verbose=true)

Per-junction check that the two-way collar is wide enough for the exchange
cadence. Fresh parent boundary data reaches a child once per PARENT step
(the parent-payload trio is time-interpolated between parent steps), so any
signal must not cross the collar — one parent cell per junction, the
`build_nest` rule — within `ts_parent` or the interface itself becomes the
stability/accuracy limit regardless of how each patch integrates its interior.

Returns a `Vector` of per-junction NamedTuples with the collar width, the
acoustic (`c_sound·ts_parent`) and advective (`u_max·ts_parent`) crossing
distances, and their margins `collar/(distance)` (comfortable ≳ 2; < 1 means
the signal outruns the exchange). Works for any nest configuration; `c_sound`
and `u_max` should reflect the application (e.g. peak in-storm wind for TC).
"""
function collar_cadence_check(nest::NestedModelParameters;
                              c_sound::Float64=340.0, u_max::Float64=90.0,
                              verbose::Bool=true)
    b, n, ts = nest.boundaries, nest.num_cells, nest.ts
    rows = NamedTuple[]
    for i in 1:length(n)-1                       # junction between patch i and parent i+1
        dx_parent = (b[i+2] - b[i+1]) / n[i+1]
        collar = dx_parent                       # one parent cell past the junction
        dt_ex = ts[i+1]                          # exchange refresh = parent step
        acoustic = c_sound * dt_ex
        advective = u_max * dt_ex
        row = (junction_km = b[i+1] / 1000.0, collar_m = collar,
               ts_parent = dt_ex, c_dt_m = acoustic, u_dt_m = advective,
               acoustic_margin = collar / acoustic,
               advective_margin = collar / advective)
        push!(rows, row)
        if verbose
            println("junction $(row.junction_km) km: collar $(round(collar)) m, " *
                    "exchange every $(dt_ex) s → c·Δt $(round(acoustic)) m " *
                    "(margin $(round(row.acoustic_margin; digits=1))×), " *
                    "u·Δt $(round(advective)) m " *
                    "(margin $(round(row.advective_margin; digits=1))×)")
        end
    end
    return rows
end

"""
    NestInterface

One directed parent→child junction of a nest, carrying everything both ends
need: the Springsteel interface metadata (for the R3X trio payload) and the
parent-side collar description (for the fine→coarse injection).

On the Fourier-ring cylinders (RL, RLR) `collar_kmax` holds each collar point's
RING capacity (the parent's own ring table) and `couple_kmax` the ring-coupling
cap k_c = `minimum(collar_kmax)`: the coupled wavenumbers are k ≤ k_c in both
directions (the collar evaluation, [`nest_collar_eval_kmax`](@ref); the child's
border trio, [`nest_ring_couple_cap!`](@ref)). Springsteel's own coupled range
`meta.kDim_couple` (the parent's OUTERMOST ring index) is wider; the cap narrows
it to what the parent represents at the junction. `couple_kmax = -1` on the
tensor-product geometries, which have no ring truncation and are not capped.
"""
struct NestInterface
    parent::Int
    child::Int
    parent_side::Symbol          # side of the PARENT facing the child
    child_side::Symbol
    interface_x::Float64         # nominal junction position
    meta::PatchInterfaceMetadata
    collar_rows::Vector{Int}     # parent `physical` rows inside the collar
    collar_x::Vector{Float64}    # unique i-coordinates of the collar columns
    nslices::Int                 # derivative slices carried by `physical`
    # RL/RLR (ragged-ring) collars: explicit (r, λ) evaluation points — one per
    # collar physical row on RL, one per collar COLUMN on RLR — plus the target
    # ring's supported max wavenumber (empty for tensor-product geometries,
    # which use collar_x).
    collar_pts::Matrix{Float64}
    collar_kmax::Vector{Int}
    # RLR only: the shared vertical mish, cached so the per-step injection
    # does not rebuild the child's gridpoints (empty for 2D geometries).
    collar_z::Vector{Float64}
    # RL/RLR only: the RING-COUPLING CAP k_c = minimum(collar_kmax), the largest wavenumber
    # EVERY ring of the parent's collar carries. Only k <= k_c is coupled, in both directions:
    # the collar evaluation is truncated at k_c (`nest_collar_eval_kmax`) and the child zeroes
    # every trio slot above k_c when it takes the parent's payload (`nest_ring_couple_cap!`).
    # -1 on the tensor-product geometries (no ring truncation: every mode is coupled).
    couple_kmax::Int
end

"""
    nest_collar_eval_kmax(ni::NestInterface) -> Vector{Int}

The wavenumber truncation of the collar evaluation (child → parent) at interface `ni`, one per
collar point: the point's ring capacity `ni.collar_kmax` capped at the ring-coupling cap
`ni.couple_kmax`, i.e. `ni.couple_kmax` everywhere on RL/RLR. Empty on the tensor-product
geometries, which evaluate at `collar_x` without a truncation.
"""
nest_collar_eval_kmax(ni::NestInterface) =
    isempty(ni.collar_kmax) ? Int[] : min.(ni.collar_kmax, ni.couple_kmax)

"""
    nest_payload_wavenumber_slots(meta, k) -> Vector{Int}

The columns of an `InterfacePayload.border` (`(3, n_slots, nvars)`) that carry azimuthal
wavenumber `k` on the Fourier-ring cylinders (Springsteel's payload layout):

  * `:reused_2d` (RL): payload column = registry slot + 1; `k = 0` → columns 1, 2 (the second
    is the unused k = 0 sine slot), `k ≥ 1` → `2k + 1` (cos), `2k + 2` (sin);
  * `:reused_3d` (RLR): per vertical block `zb` of `1 + 2 kDim_s` columns starting at
    `zs = (zb - 1)(1 + 2 kDim_s)`: `k = 0` → `zs + 1`, `k ≥ 1` → `zs + 2k` (cos), `zs + 2k + 1`
    (sin).

`0 ≤ k ≤ meta.kDim_s`. Refused on `:per_mode` (no wavenumber layout).
"""
function nest_payload_wavenumber_slots(meta::PatchInterfaceMetadata, k::Integer)
    0 <= k <= meta.kDim_s || throw(ArgumentError(
        "wavenumber $k outside 0:$(meta.kDim_s) of this interface's payload"))
    if meta.scheme === :reused_2d
        return k == 0 ? [1, 2] : [2k + 1, 2k + 2]
    elseif meta.scheme === :reused_3d
        spz = 1 + 2 * meta.kDim_s
        out = Int[]
        for zb in 1:meta.b_kDim
            zs = (zb - 1) * spz
            k == 0 ? push!(out, zs + 1) : append!(out, (zs + 2k, zs + 2k + 1))
        end
        return out
    end
    throw(ArgumentError("payload scheme :$(meta.scheme) has no azimuthal wavenumber slots"))
end

"""
    nest_ring_couple_cap!(payload, meta, kc) -> payload

THE RING-COUPLING CAP, child side: zero every border-trio slot of wavenumber `k > kc` in a parent
payload (`kc` = the interface's `couple_kmax`), so the child's R3X border carries only the
wavenumbers the parent's whole collar represents; the slots `k ≤ kc` are left bitwise as sent.
A no-op on the `:per_mode` payloads of the tensor-product geometries (`kc = -1` there).

Why: a wavenumber some collar rings carry and others cannot is supplied to the parent's collar
fit on part of the collar only, and the parent's fit of it returned as the child's pinned trio
closes a loop with a gain above one (a standing mode at the middle collar ring's capacity;
reference/session_2026-11_psd_aerosol/rl_nest_2to1_bisect/RESULTS.txt). Above the cap the child
meets a homogeneous rank-3 border (value, slope, curvature 0): what the parent represents there.
"""
function nest_ring_couple_cap!(payload::InterfacePayload, meta::PatchInterfaceMetadata, kc::Int)
    meta.scheme === :per_mode && return payload
    kc >= 0 || throw(ArgumentError("ring-coupling cap $kc on a :$(meta.scheme) payload"))
    (payload.scheme === meta.scheme && payload.n_slots == meta.n_slots) || throw(ArgumentError(
        "payload (:$(payload.scheme), $(payload.n_slots) slots) is not this interface's " *
        "(:$(meta.scheme), $(meta.n_slots) slots)"))
    border = payload.border
    nb = meta.scheme === :reused_3d ? meta.b_kDim : 1
    spz = 1 + 2 * meta.kDim_s
    @inbounds for zb in 1:nb, k in (kc + 1):meta.kDim_s
        # the cos and sin columns of k (`nest_payload_wavenumber_slots`), without allocating
        c1 = meta.scheme === :reused_2d ? 2k + 1 : (zb - 1) * spz + 2k
        for c in (c1, c1 + 1), v in axes(border, 3), m in axes(border, 1)
            border[m, c, v] = 0.0
        end
    end
    return payload
end

"""
    NestTopology

Derived structure of a nest: directed interfaces plus per-patch scheduling.
`n_sub[i]` is the number of steps patch `i` takes per step of its parent(s)
(1 for parentless patches); `ts_actual[i]` is the constant per-patch
timestep after integer-subdivision rounding.
"""
struct NestTopology
    interfaces::Vector{NestInterface}
    parent_ifaces::Vector{Vector{Int}}   # per patch: interface idxs where it is the child
    child_ifaces::Vector{Vector{Int}}    # per patch: interface idxs where it is the parent
    n_sub::Vector{Int}
    ts_actual::Vector{Float64}
end

_nest_dx(nest::NestedModelParameters, i::Int) =
    (nest.boundaries[i + 1] - nest.boundaries[i]) / nest.num_cells[i]

function _physical_nslices(geometry::String)
    if geometry == "R"
        return 3                       # value, ∂i, ∂²i
    elseif geometry == "RiRk"
        return 5                       # value, ∂i, ∂²i, ∂k, ∂²k
    elseif geometry == "RL"
        return 5                       # value, ∂r, ∂²r, ∂λ, ∂²λ
    elseif geometry == "RLR"
        return 7                       # value, ∂r, ∂²r, ∂λ, ∂²λ, ∂z, ∂²z
    else
        throw(ArgumentError(
            "Nesting currently supports geometries \"R\", \"RiRk\", \"RL\", and " *
            "\"RLR\", got \"$geometry\""))
    end
end

"""
    build_nest(nest::NestedModelParameters; strict_intervals::Bool = false) -> (models, topo)

Validate the nest configuration and construct the per-patch
`ModelParameters` (with collar-extended grids, interface BCs, derived
timesteps, and per-patch output directories `nest1/ … nestN/`) plus the
`NestTopology` used by the integration drivers.

`output_interval` and `restart_interval` (when > 0) should be whole multiples
of every patch's derived timestep `ts_actual` (relative tolerance 1e-9).
By default a mismatch is a warning (snapshot/checkpoint times will not align
across patches); with `strict_intervals = true` it is an `ArgumentError`,
which the segment driver uses so every patch writes its chaining checkpoint
at the same model time.
"""
function build_nest(nest::NestedModelParameters; strict_intervals::Bool = false)
    n = length(nest.num_cells)
    length(nest.boundaries) == n + 1 || throw(ArgumentError(
        "boundaries must have length $(n + 1) (one more than num_cells), got $(length(nest.boundaries))"))
    length(nest.ts) == n || throw(ArgumentError("ts must have length $n"))
    length(nest.workers_per_patch) == n || throw(ArgumentError(
        "workers_per_patch must have length $n"))
    isempty(nest.initial_conditions) || length(nest.initial_conditions) == n ||
        throw(ArgumentError(
            "initial_conditions must be empty or have one path per patch ($n), " *
            "got $(length(nest.initial_conditions))"))
    all(diff(nest.boundaries) .> 0) || throw(ArgumentError(
        "boundaries must be strictly increasing"))
    all(nest.num_cells .> 0) || throw(ArgumentError("num_cells must be positive"))
    all(nest.ts .> 0) || throw(ArgumentError("ts must be positive"))
    # The nested loop (`run_nested_patch`) does not run the horizontal-SI patch
    # sweep yet; letting the flag through would stage the acoustic remainder in
    # mc_driver! with nothing integrating the linear horizontal terms.
    get(nest.base.options, :horizontal_semiimplicit, false) === true && throw(ArgumentError(
        "options[:horizontal_semiimplicit] is not supported in nested runs yet " *
        "(single-patch only; nesting is a later phase of the horizontal SI plan)"))
    # exact_si in nested runs: the axisym/XZ radial solve and the RLR
    # per-wavenumber Fourier solve are both wired per patch (two-phase master
    # solve inside run_nested_patch, R3X freeze-parent δu = 0 at interfaces).
    # The RLR solve takes the WHOLE patch's rows from row 1 (`xsi_rowstart = 1` on every
    # worker), so an RL/RLR nest patch under exact_si stays on one worker.
    if get(nest.base.options, :exact_si, false) === true &&
            nest.base.grid_params.geometry in ("RL", "RLR") && any(>(1), nest.workers_per_patch)
        throw(ArgumentError(
            "options[:exact_si] on a nested $(nest.base.grid_params.geometry) patch takes one " *
            "worker per patch (its patch solve covers the whole ragged patch from row 1); got " *
            "workers_per_patch = $(nest.workers_per_patch)"))
    end

    base = nest.base
    geometry = base.grid_params.geometry
    nslices = _physical_nslices(geometry)

    dx = [_nest_dx(nest, i) for i in 1:n]

    # ── Junction parent/child determination (exact 2:1 or 1:1) ──────────────
    # 1:1 junctions (same-resolution domain decomposition through the nesting
    # machinery, identity coupling matrix) take the LEFT patch as parent by
    # convention — either choice is valid.
    junction_parent = zeros(Int, n - 1)   # patch index of the parent at junction j
    for j in 1:(n - 1)
        ratio = dx[j] / dx[j + 1]
        if isapprox(ratio, 2.0; rtol=1e-10) || isapprox(ratio, 1.0; rtol=1e-10)
            junction_parent[j] = j            # left patch coarser (or equal)
        elseif isapprox(ratio, 0.5; rtol=1e-10)
            junction_parent[j] = j + 1        # right patch is coarser
        else
            throw(ArgumentError(
                "Junction $j at x=$(nest.boundaries[j + 1]): cell-width ratio " *
                "$(ratio):1 — nesting requires exactly 2:1 or 1:1 (parent the coarser side)"))
        end
    end

    # Collar feasibility: every collar (one parent cell = two child cells)
    # must fit inside the child, and a child's two collars must not overlap.
    for i in 1:n
        collar_in = 0.0
        j_left = i - 1                       # junction on the patch's left
        j_right = i                          # junction on the patch's right
        if j_left >= 1 && junction_parent[j_left] != i
            collar_in += dx[junction_parent[j_left]]
        end
        if j_right <= n - 1 && junction_parent[j_right] != i
            collar_in += dx[junction_parent[j_right]]
        end
        width = nest.boundaries[i + 1] - nest.boundaries[i]
        collar_in < width - 1e-12 || throw(ArgumentError(
            "Patch $i (width $width) is too narrow for its parents' collars " *
            "($collar_in) — widen the patch or reduce refinement depth"))
    end

    # ── Per-patch timestep derivation ────────────────────────────────────────
    parent_ids = [Int[] for _ in 1:n]
    for j in 1:(n - 1)
        p = junction_parent[j]
        c = (p == j) ? j + 1 : j
        push!(parent_ids[c], p)
    end
    ts_actual = fill(NaN, n)
    n_sub = ones(Int, n)
    # Parentless (coarsest) patches: requested ts, must agree
    roots = [i for i in 1:n if isempty(parent_ids[i])]
    isempty(roots) && throw(ArgumentError("Nest has no coarsest (parentless) patch"))
    ts_root = nest.ts[roots[1]]
    for i in roots
        isapprox(nest.ts[i], ts_root; rtol=1e-12) || throw(ArgumentError(
            "All parentless (coarsest) patches must share one ts: patch $(roots[1]) " *
            "has $(ts_root), patch $i has $(nest.ts[i])"))
        ts_actual[i] = nest.ts[i]
    end
    # Children in refinement order until resolved
    for _ in 1:n
        for i in 1:n
            isnan(ts_actual[i]) || continue
            all(p -> !isnan(ts_actual[p]), parent_ids[i]) || continue
            tps = unique(round.(ts_actual[parent_ids[i]], sigdigits=14))
            length(tps) == 1 || throw(ArgumentError(
                "Patch $i has parents with different timesteps $(ts_actual[parent_ids[i]]) — " *
                "both parents of a child must run in lockstep"))
            tp = ts_actual[parent_ids[i][1]]
            n_sub[i] = ceil(Int, tp / nest.ts[i] - 1e-12)
            ts_actual[i] = tp / n_sub[i]
        end
    end
    any(isnan, ts_actual) && throw(ArgumentError(
        "Could not resolve per-patch timesteps — is the refinement graph a valid chain?"))

    # Whole-step guard: every patch must land exactly on each output /
    # restart time. Warning by default (legacy behaviour); an error under
    # `strict_intervals` (segment driver).
    for i in 1:n
        for (name, interval) in (("output_interval", base.output_interval),
                                 ("restart_interval", base.restart_interval))
            (name == "restart_interval" && interval <= 0) && continue
            ratio = interval / ts_actual[i]
            isapprox(ratio, round(ratio); rtol=1e-9) && continue
            msg = "$name $(interval) is not an integer multiple of patch $i's " *
                  "actual ts $(ts_actual[i]) — " *
                  (name == "output_interval" ? "snapshot" : "checkpoint") *
                  " times will not align"
            strict_intervals ? throw(ArgumentError(msg)) : @warn msg
        end
    end

    # ── Per-patch grid parameters and ModelParameters ────────────────────────
    all_vars = collect(keys(base.grid_params.vars))
    fixed_bc() = Dict{String,Any}(v => FixedBC() for v in all_vars)
    natural_bc() = Dict{String,Any}(v => NaturalBC() for v in all_vars)

    # Species whose i-leg bound had to be dropped on a child patch (reported once below).
    stripped_i = String[]
    # A child's i-direction BC is R3X: its border coefficient trio is pinned to the parent's
    # donated `ahat`, so a box constraint on the free coefficients does not imply the bound on
    # the reconstruction and `set_lower_bound!` rejects the BC outright (Springsteel
    # `_bound_safe`). Children therefore get a K-ONLY copy of the declared positivity; the
    # k-direction BCs (BCB/BCT) are shared with the base patch, so the vertical bound behaves
    # identically on every nest. The caller's dict is never mutated.
    function child_positivity(pos)
        out = Dict{String,Dict{Symbol,Float64}}()
        for (name, spec) in pos
            haskey(spec, :i) && push!(stripped_i, name)
            out[name] = Dict{Symbol,Float64}(d => b for (d, b) in spec if d !== :i)
        end
        return out
    end

    models = Vector{ModelParameters}(undef, n)
    gps = Vector{SpringsteelGridParameters}(undef, n)
    for i in 1:n
        iMin = nest.boundaries[i]
        iMax = nest.boundaries[i + 1]
        cells = nest.num_cells[i]
        # Collar extensions where this patch is the parent
        bcl = (i == 1) ? base.grid_params.BCL : nothing
        bcr = (i == n) ? base.grid_params.BCR : nothing
        is_child = false
        if i >= 2   # left junction j = i-1
            if junction_parent[i - 1] == i
                iMin -= dx[i]; cells += 1      # parent: collar into the left child
                bcl = natural_bc()             # free collar termination
            else
                bcl = fixed_bc()               # child: R3X receives parent trio
                is_child = true
            end
        end
        if i <= n - 1   # right junction j = i
            if junction_parent[i] == i
                iMax += dx[i]; cells += 1
                bcr = natural_bc()
            else
                bcr = fixed_bc()
                is_child = true
            end
        end

        bgp = base.grid_params
        # RL annulus patches carry the GLOBAL ring numbering through an
        # explicit patchOffsetL (ring point counts and wavenumber support are
        # tied to the global ring index), while spectralIndexL stays 1 — the
        # patch is its own spectral frame. The (collar-extended) inner edge
        # must sit on a whole number of this patch's own cells from the global
        # origin for the offset to be well-defined.
        ring_offset = 0
        if geometry in ("RL", "RLR")
            dxi = (iMax - iMin) / cells
            cells_inside = (iMin - nest.boundaries[1]) / dxi
            isapprox(cells_inside, round(cells_inside); atol=1e-8) || throw(ArgumentError(
                "Patch $i: inner edge $(iMin) is not a whole number of its own " *
                "cells ($(dxi)) from the origin $(nest.boundaries[1]) — required " *
                "for the RL global ring numbering"))
            ring_offset = round(Int, cells_inside) * bgp.mubar
        end
        gps[i] = SpringsteelGridParameters(;
            geometry = geometry,
            iMin = iMin, iMax = iMax,
            num_cells = cells, num_cells_i = cells,
            mubar = bgp.mubar, quadrature = bgp.quadrature,
            # the spline filter at THIS patch's actual step (`numerics.l_q_reference_ts`,
            # `l_q_per_time`; off = the base's dict): `base.grid_params.l_q` is the configured
            # dict, and each patch, whose step may be its own, applies it per unit time
            l_q = l_q_per_time(bgp.l_q, ts_actual[i], l_q_reference_ts(base.options)),
            BCL = bcl, BCR = bcr,
            jMin = bgp.jMin, jMax = bgp.jMax,
            max_wavenumber = bgp.max_wavenumber,
            kMin = bgp.kMin, kMax = bgp.kMax,
            num_cells_k = bgp.num_cells_k, kDim = bgp.kDim, b_kDim = bgp.b_kDim,
            BCB = bgp.BCB, BCT = bgp.BCT,
            vars = bgp.vars,
            fourier_filter = bgp.fourier_filter,
            chebyshev_filter = bgp.chebyshev_filter,
            spline_filter = bgp.spline_filter,
            # Water positivity carries to every nest, VERTICALLY. Parent patches (whose
            # i-BCs are the base patch's own or a free collar termination) take the declared
            # bound unchanged; child patches take the k-only copy built by
            # `child_positivity` above, because their R3X i-BC cannot carry a bound.
            positivity = is_child ? child_positivity(bgp.positivity) : bgp.positivity,
            patchOffsetL = ring_offset,
            i_weight = bgp.i_weight,
            # The axis treatment of the Fourier cylinders (Springsteel ≥ 1.4.0, opt-in;
            # src/mc_geometry.jl) belongs to patch 1 only: it is the one patch that contains
            # the axis, and every other patch's left edge is an interface (R3X) or a free
            # collar, which these keys refuse or do not apply to.
            # The ring cap (Springsteel capped rings, opt-in) goes to EVERY patch, which caps
            # its own GLOBAL ring index (patchOffsetL counts this patch's cells), so the cap
            # radius differs between nests (at 2:1 the finer patch caps at half the radius);
            # passed only when set, so an uncapped nest builds the parameters it always did.
            (ring_cap(bgp) > 0 ? (; max_ring_points = ring_cap(bgp),
                                    capped_ring_layout = ring_cap_layout(bgp)) : (;))...,
            wavenumber_cut = i == 1 ? bgp.wavenumber_cut : empty(bgp.wavenumber_cut),
            BCL_wavenumber = i == 1 ? bgp.BCL_wavenumber : empty(bgp.BCL_wavenumber),
            axis_regularity = i == 1 ? bgp.axis_regularity : empty(bgp.axis_regularity),
        )
        # :ring_zeros on a patch whose right edge is the child side of a junction (R3X):
        # refused here with the model's names, before Springsteel's own error at createGrid.
        i == 1 && check_ring_zeros_interface(gps[i], "build_nest, patch 1")

        ics = !isempty(nest.initial_conditions) ? nest.initial_conditions[i] :
              isempty(base.initial_conditions) ? "" :
              joinpath(dirname(base.initial_conditions),
                       "nest$(i)_" * basename(base.initial_conditions))
        models[i] = ModelParameters(
            ts = ts_actual[i],
            integration_time = base.integration_time,
            output_interval = base.output_interval,
            restart_interval = base.restart_interval,
            equation_set = base.equation_set,
            initial_conditions = ics,
            output_dir = joinpath(base.output_dir, "nest$i"),
            ref_state_file = base.ref_state_file,
            grid_params = gps[i],
            physical_params = base.physical_params,
            options = base.options,
        )
    end
    # Every nest carries the SAME slot semantics: the exchange interpolates slot by index, so
    # a TKE slot holding nu_e on one patch and rho_e on another (or two widths) would mix two
    # different fields. The patches share `base.options`/`physical_params` today, so this is
    # true by construction; it is checked so a future per-patch override cannot break it
    # silently. (The water transforms are the same story; the TKE's is the newest.)
    etr0 = uses_pressure_reference(base.equation_set) ? tke_transform_mode(base.options) : :none
    for i in 1:n
        uses_pressure_reference(base.equation_set) || break
        (tke_transform_mode(models[i].options) === etr0 &&
         tke_mu(models[i].physical_params) == tke_mu(base.physical_params) &&
         models[i].grid_params.vars == base.grid_params.vars) || throw(ArgumentError(
            "Nest: patch $i's TKE slot ($(tke_transform_mode(models[i].options)), mu = " *
            "$(tke_mu(models[i].physical_params))) or its vars differ from the base " *
            "patch's (:$(etr0)): every nest must carry the same control variable"))
    end

    if !isempty(stripped_i)
        @warn "Nest: dropped the i-direction positivity bound on the child patches for " *
              "$(join(sort(unique(stripped_i)), ", ")) — a child's i-BC is R3X (border trio " *
              "pinned to the parent's donated ahat), which set_lower_bound! rejects. The " *
              "children are bounded on the k-leg only, which is conservative WITHIN a " *
              "column but cannot fix a column whose total mass is already negative: such a " *
              "column is recorded as a `bound_shortfall` deficit (mass created by the " *
              "limiter) instead. Monitor bound_shortfall on the nests."
    end

    # ── Interface metadata + collar geometry (throwaway driver-side grids) ──
    grids = [createGrid(models[i].grid_params) for i in 1:n]
    interfaces = NestInterface[]
    for j in 1:(n - 1)
        p = junction_parent[j]
        c = (p == j) ? j + 1 : j
        parent_side = (p == j) ? :right : :left
        child_side = (p == j) ? :left : :right
        x_int = nest.boundaries[j + 1]

        iface = PatchInterface(grids[p], grids[c], parent_side, child_side, :i;
                               is_stacked=true)

        # Parent collar description (mish points past the nominal junction,
        # toward the child)
        ppts = getGridpoints(grids[p])
        collar_x = Float64[]
        collar_rows = Int[]
        collar_pts = zeros(Float64, 0, 2)
        collar_kmax = Int[]
        collar_z = Float64[]
        couple_kmax = -1
        if geometry in ("RL", "RLR")
            # Ragged rings: the collar is one parent cell = mubar rings. Rows
            # follow the cumulative ring point counts (× kDim z-fastest columns
            # on RLR); each ring point records its ring's wavenumber capacity
            # (`collar_kmax`). Both are the parent ring's OWN: its
            # points `params.yDim` and its capacity `(params.bDim - 1) ÷ 2` (the
            # bound before max_wavenumber, which the evaluated slots apply
            # themselves): 4 + 4 ri and ri under the present rule, the capped
            # count and N_cap/4 - 1 under `max_ring_points`. The evaluation itself
            # is truncated at the MINIMUM of these over the collar (`couple_kmax`,
            # the ring-coupling cap; `nest_collar_eval_kmax`), not per ring.
            pgp = models[p].grid_params
            kz = geometry == "RLR" ? pgp.kDim : 1
            row = 0
            col = 0
            pt_rows = Int[]
            for r in 1:pgp.iDim
                rp = grids[p].jbasis.data[r, 1].params
                lpoints = rp.yDim
                rrad = ppts[row + 1, 1]
                in_collar = parent_side == :right ? (rrad > x_int + 1e-9) :
                                                    (rrad < x_int - 1e-9)
                if in_collar
                    append!(collar_rows, (row + 1):(row + (lpoints * kz)))
                    append!(pt_rows, ((col + l - 1) * kz + 1 for l in 1:lpoints))
                    append!(collar_kmax, fill((rp.bDim - 1) ÷ 2, lpoints))
                end
                row += lpoints * kz
                col += lpoints
            end
            collar_pts = ppts[pt_rows, 1:2]
            if geometry == "RLR"
                collar_z = ppts[1:pgp.kDim, 3]     # shared vertical mish
            end
            # The ring-coupling cap: the smallest capacity over the collar rings (the innermost
            # collar ring's on the present rule when the parent is outside the child, the
            # outermost when inside; any ring under a cap), read from the ring tables above.
            isempty(collar_kmax) && throw(ArgumentError(
                "Junction $j at x=$(x_int): the parent's collar holds no ring"))
            couple_kmax = minimum(collar_kmax)
        else
            xcol = geometry == "R" ? vec(ppts) : ppts[1:models[p].grid_params.kDim:end, 1]
            if parent_side == :right
                cols = findall(x -> x > x_int + 1e-9, xcol)
            else
                cols = findall(x -> x < x_int - 1e-9, xcol)
            end
            collar_x = xcol[cols]
            if geometry == "R"
                collar_rows = cols
            else
                kDim = models[p].grid_params.kDim
                for q in cols
                    append!(collar_rows, ((q - 1) * kDim + 1):(q * kDim))
                end
            end
        end

        push!(interfaces, NestInterface(p, c, parent_side, child_side, x_int,
                                        iface.metadata, collar_rows, collar_x,
                                        nslices, collar_pts, collar_kmax,
                                        collar_z, couple_kmax))
    end

    parent_ifaces = [Int[] for _ in 1:n]
    child_ifaces = [Int[] for _ in 1:n]
    for (k, ni) in enumerate(interfaces)
        push!(child_ifaces[ni.parent], k)
        push!(parent_ifaces[ni.child], k)
    end

    # The opt-in mass-constrained refit (src/nest_mass_refit.jl): refuse what it does not build.
    validate_nest_mass_refit(models, [length(parent_ifaces[i]) for i in 1:n])
    # The opt-in vapor constraint (src/nest_mass_refit.jl, nest_water_refit): likewise.
    validate_nest_water_refit(models)
    # The opt-in limited vapor refit (src/vapor_refit.jl): refuse what it does not build.
    foreach(validate_vapor_refit, models)
    # The opt-in relaxed child border (src/nest_border_relax.jl): refuse what it does not build.
    validate_nest_border_relax(models, [ni.meta for ni in interfaces])
    # The opt-in conservative interface bookings (src/nest_interface_bookings.jl): likewise.
    validate_nest_interface_bookings(models, [length(parent_ifaces[i]) for i in 1:n])

    topo = NestTopology(interfaces, parent_ifaces, child_ifaces, n_sub, ts_actual)
    return models, topo
end

"""
    inject_collar!(parent_physical, child_grid, ni::NestInterface)

Fine→coarse feedback: evaluate the child's representation at the parent's
collar mish points and overwrite the parent's `physical` rows there (all
variables, all derivative slices). Must run after the parent's physical
state is current for the time level and before its tendency computation.
On RL/RLR the evaluation carries the azimuthal wavenumbers `k ≤ ni.couple_kmax`
only (the ring-coupling cap, [`nest_collar_eval_kmax`](@ref)).
"""
function inject_collar!(parent_physical::AbstractArray{Float64,3},
                        child_grid, ni::NestInterface)
    vals = if isempty(ni.collar_pts)
        evaluate_grid_ipoints(child_grid, ni.collar_x)
    elseif !isempty(ni.collar_z)
        # RLR: column evaluation on the shared vertical mish (z-fastest rows,
        # matching the collar_rows layout)
        evaluate_grid_points(child_grid, ni.collar_pts, ni.collar_z;
                             kmax = nest_collar_eval_kmax(ni))
    else
        evaluate_grid_points(child_grid, ni.collar_pts; kmax = nest_collar_eval_kmax(ni))
    end
    nvars = size(parent_physical, 2)
    @inbounds for s in 1:ni.nslices, v in 1:nvars
        for (r, row) in enumerate(ni.collar_rows)
            parent_physical[row, v, s] = vals[r, v, s]
        end
    end
    return parent_physical
end

# ────────────────────────────────────────────────────────────────────────────
# Distributed nested integration
# ────────────────────────────────────────────────────────────────────────────
#
# Each nest patch owns a disjoint worker group running the existing tile
# machinery (initialize_model / advanceTimestep / splineTransform!), driven by
# run_nested_patch on the group's master worker. Groups exchange over
# RemoteChannels:
#   down (parent master → child master): the parent's R3X trio payload, one
#       per parent step; the child brackets consecutive payloads and applies
#       lerp_payload!-interpolated trios at each of its substeps.
#   up (child master → parent master): the child's collar evaluation
#       (evaluate_grid_ipoints at the parent's collar mish points), one per
#       parent step; the parent injects it into its border tiles' physical
#       arrays before each tendency step.
# On the Fourier-ring cylinders (RL, RLR) both directions couple only the
# azimuthal wavenumbers k <= couple_kmax (the RING-COUPLING CAP: the smallest
# ring capacity over the parent's collar): the collar evaluation is truncated
# there and the child zeroes the payload's trio slots above it on take
# (`take_parent_payload!`). A wavenumber only part of the collar rings carry
# would otherwise reach the parent's collar fit on some rings only and come
# back as the child's pinned trio: a closed loop with a gain above one at the
# middle collar ring's capacity (a 2:1 junction mode, growth ~1.5e-3 /s in
# shallow water at rest). A 1:1 junction carries no such band (its collar
# rings carry what the child's do), and the cap applies there all the same.
#
# Schedule per parent step t (sequential-consistent, DeMaria et al. 1992):
#   parent: take collar(t-1) → advance → send payload(t) →
#   child:  subcycles n_sub steps with lerp(payload(t-1), payload(t)) →
#           sends collar(t) → parent step t+1 takes it.
# The initial exchange (state at t=0) primes both channel directions so the
# blocking takes are uniform; the chain order (roots send first) makes it
# deadlock-free.

"""Per-interface link data for a patch acting as the CHILD."""
struct NestParentLink
    meta::PatchInterfaceMetadata
    down::RemoteChannel                  # take parent trio payloads
    up::RemoteChannel                    # send my collar evaluation
    parent_collar_x::Vector{Float64}     # where the parent needs my values
    # RL/RLR: explicit (r, λ) points + per-ring wavenumber truncation (empty
    # for tensor-product geometries, which use parent_collar_x)
    # (the per-point truncation is `nest_collar_eval_kmax` of the interface: the ring-coupling
    # cap, not each ring's own capacity)
    parent_collar_pts::Matrix{Float64}
    parent_collar_kmax::Vector{Int}
    # RLR: the shared vertical mish for the column evaluation (empty on 2D)
    parent_collar_z::Vector{Float64}
    # the interface's ring-coupling cap (`NestInterface.couple_kmax`; -1 on tensor-product
    # geometries): the parent's payload slots above it are zeroed on take
    couple_kmax::Int
end

"""
    nest_parent_link(ni::NestInterface, down, up) -> NestParentLink

The child's link of interface `ni` (its channels `down`, `up`): the parent's collar points and
the ring-coupling cap from the interface, the collar truncation `nest_collar_eval_kmax(ni)`.
"""
nest_parent_link(ni::NestInterface, down::RemoteChannel, up::RemoteChannel) =
    NestParentLink(ni.meta, down, up, ni.collar_x, ni.collar_pts, nest_collar_eval_kmax(ni),
                   ni.collar_z, ni.couple_kmax)

"""
    take_parent_payload!(pl::NestParentLink) -> InterfacePayload

The child takes its parent's next trio payload from `pl.down`, with the ring-coupling cap
applied ([`nest_ring_couple_cap!`](@ref): every wavenumber above `pl.couple_kmax` zeroed; a
no-op off the ring cylinders). Every take of a parent payload in `run_nested_patch` goes
through here, so the t = 0 trio, both brackets and their time interpolation are capped.
"""
take_parent_payload!(pl::NestParentLink) =
    nest_ring_couple_cap!(take!(pl.down), pl.meta, pl.couple_kmax)

"""Evaluate this patch's representation at the parent's collar points (on RL/RLR to the
ring-coupling cap: `pl.parent_collar_kmax` is `nest_collar_eval_kmax` of the interface). On
RL/RLR only the slots the evaluation reads are solved ([`nest_collar_evaluation`](@ref), bitwise
Springsteel's `evaluate_grid_points`; the full one under `NEST_POST_FULL_TRANSFORM[]`)."""
function _collar_evaluation(patch, pl::NestParentLink)
    if isempty(pl.parent_collar_pts)
        NEST_POST_FULL_TRANSFORM[] && return evaluate_grid_ipoints(patch, pl.parent_collar_x)
        return nest_collar_evaluation(patch, pl.parent_collar_x)
    elseif !isempty(pl.parent_collar_z)
        NEST_POST_FULL_TRANSFORM[] && return evaluate_grid_points(patch, pl.parent_collar_pts,
                                                                  pl.parent_collar_z;
                                                                  kmax = pl.parent_collar_kmax)
        return nest_collar_evaluation(patch, pl.parent_collar_pts, pl.parent_collar_z,
                                      pl.parent_collar_kmax)
    end
    NEST_POST_FULL_TRANSFORM[] && return evaluate_grid_points(patch, pl.parent_collar_pts;
                                                              kmax = pl.parent_collar_kmax)
    return nest_collar_evaluation(patch, pl.parent_collar_pts, pl.parent_collar_kmax)
end

"""Per-interface link data for a patch acting as the PARENT."""
struct NestChildLink
    meta::PatchInterfaceMetadata
    down::RemoteChannel                  # send my trio payload
    up::RemoteChannel                    # take child collar values
    collar_rows::Vector{Int}             # my patch-global physical rows
    nslices::Int
    # the interface's ring-coupling cap (`NestInterface.couple_kmax`; -1 on the tensor-product
    # geometries): the child keeps only the payload slots k <= it, so only those are solved
    couple_kmax::Int
end

"""
    _child_payload(cl::NestChildLink, patch) -> InterfacePayload

This patch's trio payload for the child of link `cl`: on RL/RLR only the wavenumbers the child
keeps (k <= the ring-coupling cap, [`nest_interface_payload`](@ref); the full Springsteel
payload under `NEST_POST_FULL_TRANSFORM[]`), Springsteel's `compute_interface_payload` on the
tensor-product geometries (it reads the mode splines' A, [`nest_payload_prepare!`](@ref)).
"""
_child_payload(cl::NestChildLink, patch) = NEST_POST_FULL_TRANSFORM[] ?
    compute_interface_payload(cl.meta, patch) : nest_interface_payload(cl.meta, patch, cl.couple_kmax)

"""
    NestFVLink

One interface of a nested patch under the FV/DG condensate transport (the nest condensate
register; src/water_transport_nest.jl, `FVWNest`): this patch's `role` there (`:child` for its
parent links, `:parent` for its child links, in that order), the `side` of this patch the
interface is on, the OTHER patch's grid (`other = (; xmin, xmax, num_cells)`, its collar
included; on RLR also its rings `N`, `org`, [`nest_fv_other`](@ref)), and the register's two channels: `down` carries the parent's window
([`FVWNestDown`](@ref)), `up` the child's delivery and restriction ([`FVWNestUp`](@ref)).
"""
struct NestFVLink
    role::Symbol
    side::Symbol
    other::NamedTuple
    down::RemoteChannel
    up::RemoteChannel
end

"""
    NEST_EXCHANGE_ZONE_CELLS

How many of a CHILD patch's own cells, inward from each R3X (interface) side, the
coupling-zone exchange is taken to write: the support of the pinned border trio. The trio
is the basis functions `m = −1, 0, 1` (Springsteel `_border_matrix`), the last of which is
nonzero out to `x_edge + 3Δx`; every mish point closer to the interface than that reads a
coefficient the parent sets.
"""
const NEST_EXCHANGE_ZONE_CELLS = 3

"""
    refit_reference_after_exchange!(mtile, injections, t)

THE REFIT PARTNER UNDER NESTING: re-take the partner's "before" reference AFTER the nest
exchange, on the points the exchange writes, so the refit partner
([`_refit_partner_defect!`](@ref)) measures the refit's own change in recovered water and never
the exchange's.

The partner compares the slots `mc_driver!` loads at the top of a step (the refit state in
`tile.physical`) with the pre-refit `var_np1` the previous step wrote. On a nest patch two
things stand between those, not one:

  * PARENT, the collar injection (`advance_nested_timestep`, just above the call to this
    function): after `tileTransform!` the collar rows of `physical` are OVERWRITTEN with the
    child's evaluation, every variable and derivative slice. The parent's refit there is
    discarded unseen; the change from `var_np1` is the child−parent difference of the whole
    state (`E_t` and `p` jump with the water), not a phase change.
  * CHILD, the R3X payload (`run_nested_patch`, after `calcTendency`): the parent's trio is
    written into the border `ahat` and the b→a solve of `splineTransform!` honours it, so in
    the child's coupling zone the refit IS the exchange — there is no post-refit, pre-exchange
    state to compare against, on any ordering.

Booked by the partner, either would put the parent−child mismatch of the water into `p` and
`Q_ss` with latent heat, while the same exchange moved `E_t` by its own mismatch. So on those
points the reference is taken after the exchange: the transformed mass slots of `var_np1` are
set to what `physical` now holds, and the partner there is an exact zero. The parent's collar rows are exactly the injected rows (`injections`). The child's
zone is every point within [`NEST_EXCHANGE_ZONE_CELLS`](@ref) cells of an R3X side — the
support of the pinned trio. Beyond it the pinned coefficients still reach the free ones
through the banded Gram solve, at a geometrically decaying weight, and that remainder IS read
as refit: measured on a 1-D R3X spline (`l_q = 2`), a unit jump of the parent's interface
value moves the refit field by at most 1.0, 0.63, 0.22 in cells 1-3 and 0.070, 0.022, 0.006
in cells 4-6 — a factor ~3 per cell.

WHAT IS LEFT UNPAIRED, stated: in the zone the exchange changes `R = E_t − E_implied` by the
difference of the two patches' own `R` there, as it changes every other field — the exchange
is a coupling of states, each carrying its own books, not a process this patch can partner.

The partner ([`_refit_partner_defect!`](@ref), the derived water anchor's) books the vapor's own
defect `κ Δ_v` from the same two states; with `vapor_transform ≠ :none` the vapor slot is
re-taken beside the condensates (so a parent→child vapor jump books nothing either), and it
counts as a transformed slot for the early return below.

Inert (returns at once) at `t == 1` (`var_np1` holds no fitted state and the partner does not
run), off the moist sets, with `options[:refit_partner] = false`, and with no transformed
mass slot (the vapor included); then nothing is written, so all of those are bitwise. `var_np1` is otherwise only
written by `explicit_timestep` before it is next read, so the rows written here affect
nothing but the partner.
"""
function refit_reference_after_exchange!(mtile::ModelTile,
                                         injections::Vector{Tuple{Vector{Int}, Array{Float64,3}}},
                                         t::Int64)
    t > 1 || return nothing
    model = mtile.model
    uses_pressure_reference(model.equation_set) || return nothing
    opts = model.options
    get(opts, :refit_partner, REFIT_PARTNER_DEFAULT)::Bool || return nothing
    IS = mtile.mc_slots
    sc = condensate_transform_mode(opts) !== :none ? 9 : 0
    sr = rain_transform_mode(opts) !== :none ? 8 : 0
    ion = ice_registered(IS) && ice_transform_mode(opts) !== :none
    # The partner (`_refit_partner_defect!`) also books the VAPOR's defect from
    # `var_np1[:, rho_v]` (its gate includes the vapor transform), so the vapor is re-taken too.
    sv = vapor_transform_mode(opts) !== :none ? IS.rho_v : 0
    slots = (sc, sr, ion ? IS.i1_q : 0, ion ? IS.i2_q : 0, ion ? IS.i3_q : 0, sv)
    all(iszero, slots) && return nothing
    vn = mtile.var_np1
    ph = mtile.tile.physical
    @inbounds for (rows, _) in injections, row in rows, s in slots
        s > 0 && (vn[row, s] = ph[row, s, 1])
    end
    gp = model.grid_params
    dx = (gp.iMax - gp.iMin) / gp.num_cells
    lo = _r3x_side(gp.BCL, gp.vars) ? gp.iMin + (NEST_EXCHANGE_ZONE_CELLS * dx) : -Inf
    hi = _r3x_side(gp.BCR, gp.vars) ? gp.iMax - (NEST_EXCHANGE_ZONE_CELLS * dx) : Inf
    (lo == -Inf && hi == Inf) && return nothing
    x = mtile.tilepoints
    @inbounds for row in axes(vn, 1)
        xi = x[row, 1]
        (xi < lo || xi > hi) || continue
        for s in slots
            s > 0 && (vn[row, s] = ph[row, s, 1])
        end
    end
    return nothing
end

"""
    _r3x_side(bc, vars) -> Bool

Whether a patch side is a nest interface the parent's payload writes: `build_nest` gives a
child's interface side `FixedBC()` (NaN sentinels, the R3X path) for every variable.
"""
function _r3x_side(bc, vars)
    _isr3x(b) = b isa Springsteel.BoundaryConditions && b.u isa Float64 && isnan(b.u)
    bc isa AbstractDict || return _isr3x(bc)
    for name in keys(vars)
        _isr3x(get(bc, name, nothing)) && return true
    end
    return false
end

"""
    advance_nested_timestep(mtile, sharedSpectral, haloSend, haloReceive, t, injections)

`advanceTimestep` with fine→coarse collar injection: after the tile transform
and before the tendency computation, overwrite the tile's physical rows given
by each `(tile_local_rows, values)` pair with the child-grid evaluation, so
the Galerkin loads near the interface integrate child data.
"""
function advance_nested_timestep(mtile::ModelTile, sharedSpectral::SharedArray{Float64},
        haloSend::RemoteChannel, haloReceive::RemoteChannel, t::Int64,
        injections::Vector{Tuple{Vector{Int}, Array{Float64,3}}})
    _advance_nested_columns!(mtile, sharedSpectral, t, injections, nothing, 0)
    calcTendency(mtile)
    put!(haloSend, extract_halo_values(mtile.tile))
    write_tile_to_shared!(sharedSpectral, mtile.tile, mtile.patch_b_iDim)
    mtile.haloReceiveBuffer .= take!(haloReceive)
    accumulate_at_map!(sharedSpectral, mtile.haloReceiveMap, mtile.haloReceiveBuffer)

    return nothing
end

"""
    advance_nested_timestepA_fvw(mtile, sharedSpectral, sh, rowstart, t, injections)

Phase A of a nested tile's step under the FV/DG condensate transport (the nest condensate
register): `advance_nested_timestep`'s transform, collar injection and columns, with the carried
FV state loaded AFTER the injection (`fvw_load!`: on a parent's collar rows the carried state is
the child's water restricted onto them, `fvw_nest_write_collar!`), then the publication of the
post-physics water and the winds (`fvw_publish!`). The patch transport runs on the group master
between it and phase B, which is the single patch's `advanceTimestepB_fvw`.
"""
function advance_nested_timestepA_fvw(mtile::ModelTile, sharedSpectral::SharedArray{Float64},
        sh::FVWShared, rowstart::Int64, t::Int64,
        injections::Vector{Tuple{Vector{Int}, Array{Float64,3}}})
    _advance_nested_columns!(mtile, sharedSpectral, t, injections, sh, rowstart)
    fvw_publish!(mtile, sh, rowstart)
    return nothing
end

# The tile transform, the collar injection, (the FV state load,) the refit partner's reference,
# the traces, the pre-passes and every column of a nested tile's step.
function _advance_nested_columns!(mtile::ModelTile, sharedSpectral::SharedArray{Float64},
        t::Int64, injections::Vector{Tuple{Vector{Int}, Array{Float64,3}}}, sh, rowstart::Int)

    # Transform to local physical tile
    tileTransform!(sharedSpectral, mtile.tile, mtile.tile.physical, mtile.tile.spectral)

    # Fine→coarse feedback: inject child values (all vars, all derivative
    # slices) at the collar mish points owned by this tile
    for (rows, vals) in injections
        nsl = size(vals, 3)
        nv = size(vals, 2)
        @inbounds for s in 1:nsl, v in 1:nv
            for (r, row) in enumerate(rows)
                mtile.tile.physical[row, v, s] = vals[r, v, s]
            end
        end
    end
    # FV/DG condensate: the carried state replaces the spline value of its slots (the projected
    # copy's derivative slices stay, the child's injected ones on a collar row)
    sh === nothing || fvw_load!(mtile, sh, rowstart)
    # The refit partner's reference, re-taken after the exchange on the points it wrote
    # (the injected collar rows; a child's R3X zone): see `refit_reference_after_exchange!`.
    refit_reference_after_exchange!(mtile, injections, t)

    checkCFL(mtile.tile; t=t, ts=mtile.model.ts, where="worker tile")
    state_minima_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && water_negativity_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && water_budget_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && mc_stiffness_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && energy_census_trace(mtile, t)

    # Radiative heating pre-pass: recompute (on the radiation cadence) or simply hold the
    # tile's `q_lw`/`q_sw` field, which every column then folds into `QDOT_TH`. HERE, and
    # not inside the column loop, because a radiative transfer is a whole-tile operation
    # that threads over columns itself — nesting it inside `Threads.@threads :static` would
    # oversubscribe the machine and break the `threadid()` ownership rule the scratch
    # columns depend on. A no-op when radiation is off. See `radiation_prepass!`.
    radiation_prepass!(mtile, t)

    # The weak horizontal mixing's whole-tile work at state n (the RLR momentum leg's ψ, the
    # Greville spline of ρ r; src/horizontal_mixing_weak.jl). A no-op everywhere else.
    hmix_weak_prepass!(mtile)

    # MYNN-EDMF sidecar output (S9): a no-op unless the closure is on and its
    # own output is enabled, and gated on the SAME output cadence as `radiation_write!`
    # -- see `mynn_write!` (src/mynn_io.jl) for why it fires HERE, alongside the
    # radiation pre-pass, rather than inside the column loop.
    mynn_write!(mtile, t)

    if num_columns(mtile.tile) > 0
        Threads.@threads :static for c in 1:num_columns(mtile.tile)
            advance_column(mtile, c, t)
        end
    else
        advance_column(mtile, -1, t)
    end
    return nothing
end

"""
    advance_nested_timestepA(mtile, sharedSpectral, t, xstar, hfields, rowstart, injections)

Exact-SI phase A for a nested tile: `advanceTimestepA` (predictor stage + publish
`(u, w, p′)*` to the patch-level solve) with the fine→coarse collar injection
spliced in after the tile transform and before the columns advance — so the
predictor's Galerkin loads near the interface already integrate child data, exactly
as `advance_nested_timestep` does for the explicit path. Phase B is the geometry-
agnostic [`advanceTimestepB`](@ref) (no collar; increments + end-of-step comm).
"""
function advance_nested_timestepA(mtile::ModelTile, sharedSpectral::SharedArray{Float64},
        t::Int64, xstar::AbstractMatrix{Float64}, hfields::AbstractMatrix{Float64},
        rowstart::Int64, injections::Vector{Tuple{Vector{Int}, Array{Float64,3}}})

    tileTransform!(sharedSpectral, mtile.tile, mtile.tile.physical, mtile.tile.spectral)

    # Fine→coarse feedback: inject child values at the collar mish points owned by
    # this tile (all vars, all derivative slices), as in advance_nested_timestep.
    for (rows, vals) in injections
        nsl = size(vals, 3)
        nv = size(vals, 2)
        @inbounds for s in 1:nsl, v in 1:nv
            for (r, row) in enumerate(rows)
                mtile.tile.physical[row, v, s] = vals[r, v, s]
            end
        end
    end
    # The refit partner's reference, re-taken after the exchange on the points it wrote
    # (the injected collar rows; a child's R3X zone): see `refit_reference_after_exchange!`.
    refit_reference_after_exchange!(mtile, injections, t)

    checkCFL(mtile.tile; t=t, ts=mtile.model.ts, where="worker tile")
    state_minima_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && water_negativity_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && water_budget_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && mc_stiffness_trace(mtile, t)
    uses_pressure_reference(mtile.model.equation_set) && energy_census_trace(mtile, t)
    if t > 1
        exact_si_load_history!(mtile, hfields, t, rowstart)
    end

    # Radiative heating pre-pass: recompute (on the radiation cadence) or simply hold the
    # tile's `q_lw`/`q_sw` field, which every column then folds into `QDOT_TH`. HERE, and
    # not inside the column loop, because a radiative transfer is a whole-tile operation
    # that threads over columns itself — nesting it inside `Threads.@threads :static` would
    # oversubscribe the machine and break the `threadid()` ownership rule the scratch
    # columns depend on. A no-op when radiation is off. See `radiation_prepass!`.
    radiation_prepass!(mtile, t)

    # The weak horizontal mixing's whole-tile work at state n (the RLR momentum leg's ψ, the
    # Greville spline of ρ r; src/horizontal_mixing_weak.jl). A no-op everywhere else.
    hmix_weak_prepass!(mtile)

    # MYNN-EDMF sidecar output (S9): a no-op unless the closure is on and its
    # own output is enabled, and gated on the SAME output cadence as `radiation_write!`
    # -- see `mynn_write!` (src/mynn_io.jl) for why it fires HERE, alongside the
    # radiation pre-pass, rather than inside the column loop.
    mynn_write!(mtile, t)

    if num_columns(mtile.tile) > 0
        Threads.@threads :static for c in 1:num_columns(mtile.tile)
            advance_column(mtile, c, t)
        end
    else
        advance_column(mtile, -1, t)
    end

    vars = mtile.model.grid_params.vars
    n = size(mtile.var_np1, 1)
    rows = rowstart:(rowstart + n - 1)
    xstar[rows, 1] .= view(mtile.var_np1, :, vars["u"])
    xstar[rows, 2] .= view(mtile.var_np1, :, vars["w"])
    xstar[rows, 3] .= view(mtile.var_np1, :, vars["p"])
    return nothing
end

"""
    nest_take_parents!(p1, parent_links, fvw, fv_links)

The messages of the parents at the start of a cycle: the bracketing payload of each and, under the
condensate register, the parent's window (its decided face mass flux, its outflow as a rate, its
adjacent cell); this patch's books of the window start at zero. Waits for the parents' step.
"""
function nest_take_parents!(p1, parent_links, fvw, fv_links)
    for (li, pl) in enumerate(parent_links)
        p1[li] = take_parent_payload!(pl)
    end
    if fvw !== nothing
        for (li, l) in enumerate(fv_links)
            l.role === :child && fvw_nest_take_down!(fvw, li, take!(l.down))
        end
        fvw_nest_reset!(fvw, :child)
    end
    return nothing
end

"""
    NEST_TAKE_PARENTS_FIRST

Test switch (`Ref{Bool}`, default `false`): `true` makes a child wait for its parents before its
columns, as before 2026-12 (its columns then never overlap the parents' step). Bitwise the same.
"""
const NEST_TAKE_PARENTS_FIRST = Ref(false)

"""
    run_nested_patch(patch, model, workerids, n_sub, parent_links, child_links)

Time-integrate one nest patch on its worker group (runs on the group master).
Mirrors `run_model`/`model_loop` — group halo ring, shared spectral array,
per-step tile advance — plus the nest coupling: parent-payload application at
every substep (time-interpolated), child-payload emission and child-collar
injection at every own step, and collar evaluation upstream at every cycle
end. On RL/RLR every parent payload is taken through [`take_parent_payload!`](@ref)
and every collar evaluation is truncated at the interface's ring-coupling cap
(`couple_kmax`), so both directions couple the same wavenumbers k ≤ k_c. The cap acts on
the group master (the payload taken, the collar evaluated on the master's patch), so it is the
same whatever the tiling. A patch may be tiled over several workers on every nest geometry; on
RL/RLR a tile is a range of whole rings and the collar injection maps each collar row to the
owning tile's rows by [`nest_ring_tile_rowstart`](@ref).
"""
function run_nested_patch(patch::AbstractGrid, model::ModelParameters,
                          workerids::Vector{Int64}, n_sub::Int,
                          parent_links::Vector{NestParentLink},
                          child_links::Vector{NestChildLink};
                          nest_mass_refit::Union{Nothing,Symbol} = nothing,
                          fv_links::Union{Nothing,Vector{NestFVLink}} = nothing,
                          book_links = nothing,
                          spectral_transport::Symbol = :shared)

    # The mass-constrained refit mode of this nest (`nest_mass_refit_mode`, read once for the
    # whole nest by `integrate_nested_model`; default off), written into this group master's copy
    # of the options before anything reads them: `nest_mass_refit_setup` runs it, and the NetCDF
    # attributes and the checkpoints record it (`nest_mass_refit_record!`). The workers' tiles
    # never read the key.
    nest_mass_refit === nothing || (model.options[:nest_mass_refit] = nest_mass_refit)

    num_workers = length(workerids)
    println("Nest patch starting up with $(num_workers) workers...")
    check_spectral_transport_model(model, spectral_transport)

    # ── Group halo ring (as in run_model, but robust to non-contiguous ids) ─
    haloInit = RemoteChannel(()->Channel{Array{Float64}}(1), workerids[1])
    wait(save_at(workerids[1], :haloReceive, :($(haloInit))))
    for (a, b) in zip(workerids[1:end-1], workerids[2:end])
        wait(save_at(a, :haloSend, :(RemoteChannel(()->Channel{Array{Float64}}(1), $(b)))))
        receiver = get_val_from(a, :haloSend)
        wait(save_at(b, :haloReceive, :($(receiver))))
    end
    wait(save_at(last(workerids), :haloSend,
            :(RemoteChannel(()->Channel{Array{Float64}}(1), $(workerids[1])))))
    haloReceive = get_val_from(last(workerids), :haloSend)
    haloInitBuffer = zeros(Float64, 1)
    haloReceiveMap = get_val_from(last(workerids), :(mtile.haloSendMap))
    haloReceiveBuffer = zeros(Float64, nnz(haloReceiveMap))

    # ── Per-worker collar injection maps ─────────────────────────────────────
    # A collar row (patch-global) belongs to the worker whose tile covers its
    # mish column; precompute (worker → selection into collar values, tile-local rows).
    inj_maps = Vector{Vector{Tuple{Int, Vector{Int}, Vector{Int}}}}(undef, length(child_links))
    if model.grid_params.geometry in ("RL", "RLR")
        # Ragged rings: a tile is a range of whole rings, its rows start after kz x the point
        # counts of the rings before it (`nest_ring_tile_rowstart`, the `fvw_tile_rowstart`
        # rule); the tensor-product row arithmetic below does not apply.
        kz = model.grid_params.geometry == "RLR" ? model.grid_params.kDim : 1
        ppts = getGridpoints(patch)
        tile_rows = Dict{Int, UnitRange{Int}}()
        for w in workerids
            x1, n = get_val_from(w, :((mtile.tilepoints[1, 1], size(mtile.tile.physical, 1))))
            rs = nest_ring_tile_rowstart(patch, x1, kz)
            tile_rows[w] = rs:(rs + n - 1)
        end
        for (li, cl) in enumerate(child_links)
            inj_maps[li] = Tuple{Int, Vector{Int}, Vector{Int}}[]
            for w in workerids
                rows = tile_rows[w]
                sel = findall(r -> r in rows, cl.collar_rows)
                isempty(sel) && continue
                local_rows = [cl.collar_rows[s] - first(rows) + 1 for s in sel]
                # the tile's own coordinates at those rows are the patch's (a wrong row map would
                # inject the child's values at other points)
                tp = get_val_from(w, :(mtile.tilepoints[$(local_rows), :]))
                pp = ppts[cl.collar_rows[sel], 1:size(tp, 2)]
                maximum(abs.(tp .- pp) ./ max.(1.0, abs.(pp)); init = 0.0) <= 1.0e-9 || throw(ErrorException(
                    "nest collar injection: worker $(w)'s tile rows do not match the patch rows " *
                    "of the collar (ring tile row map)"))
                push!(inj_maps[li], (w, sel, local_rows))
            end
            sum(length(m[2]) for m in inj_maps[li]; init = 0) == length(cl.collar_rows) ||
                throw(ErrorException("nest collar injection: the tiles do not cover the collar rows"))
        end
    else
        kDim_eff = model.grid_params.geometry == "R" ? 1 : model.grid_params.kDim
        for (li, cl) in enumerate(child_links)
            inj_maps[li] = Tuple{Int, Vector{Int}, Vector{Int}}[]
            for w in workerids
                offL, iDim = get_val_from(w, :((mtile.tile.params.patchOffsetL, mtile.tile.params.iDim)))
                lo = offL * kDim_eff
                hi = (offL + iDim) * kDim_eff
                sel = findall(r -> lo < r <= hi, cl.collar_rows)
                isempty(sel) && continue
                local_rows = [cl.collar_rows[s] - lo for s in sel]
                push!(inj_maps[li], (w, sel, local_rows))
            end
        end
    end

    # ── The census's nominal region: a parent's collar columns leave its dry-mass and
    # total-energy rows (the child overwrites them), so the patches' rows add up to the
    # whole domain (`census_exclude_columns!`, src/energy_budget.jl). Read only.
    if !isempty(child_links)
        ppts = getGridpoints(patch)
        cx = unique(Float64[ppts[r, 1] for cl in child_links for r in cl.collar_rows])
        map(wait, [get_from(w, :(Scythe.census_exclude_columns!(mtile, $(cx)))) for w in workerids])
    end

    # ── Initial exchange (state at t = 0) ────────────────────────────────────
    # Take parent payloads first (roots have none, so the chain resolves
    # outermost-in); refresh the local fit with the correct ahat before
    # donating to children — the ICs' spectral b is unchanged by ahat.
    p0 = Vector{InterfacePayload}(undef, length(parent_links))
    p1 = Vector{InterfacePayload}(undef, length(parent_links))
    pj = Vector{InterfacePayload}(undef, length(parent_links))
    # The relaxed child border (options[:nest_border_relax], src/nest_border_relax.jl): `nothing`
    # at a = 0 (the default) or on a patch that is no child -- the reset below, unchanged. A
    # restart from a checkpoint blends at t = 0 as well (the checkpointed B's free fit); a cold
    # start pins the trio to the parent's here, as without the option.
    nbr = nest_border_relax_setup(patch, model, parent_links)
    nbr_t0 = nbr !== nothing && nest_border_relax_is_restart(model)
    nbr_t0 && println("nest_border_relax restart: the t = 0 trio is blended (free fit of the checkpointed B)")
    for (li, pl) in enumerate(parent_links)
        p0[li] = take_parent_payload!(pl)
        pa = p0[li]
        if nbr_t0
            li == 1 && nest_border_relax_free!(nbr, patch.spectral)
            pa = nest_border_relax_blend!(nbr.out[li], p0[li], nbr, li)
        end
        map(wait, [get_from(w, :(Springsteel.apply_interface_payload!($(pl.meta), patch, $(pa)))) for w in workerids])
    end
    if !isempty(parent_links)
        gridTransform!(patch)
    end
    for (li, pl) in enumerate(parent_links)
        # Interpolation buffer sized from the metadata — NOT computed from this
        # (child) grid: the parent-side metadata's spectral block sizes belong
        # to the parent's grid and generally differ from the child's.
        pj[li] = Springsteel._allocate_payload(pl.meta)
    end
    for cl in child_links
        put!(cl.down, _child_payload(cl, patch))
    end
    for pl in parent_links
        put!(pl.up, _collar_evaluation(patch, pl))
    end

    # ── Shared spectral seed + t = 0 output (as in run_model) ───────────────
    # (the remote transport: src/spectral_transport.jl, as in run_model)
    xt = nothing
    if spectral_transport === :shared
        sharedSpectral = SharedArray{Float64,2}((size(patch.spectral, 1), size(patch.spectral, 2)))
    else
        sharedSpectral = xt_local_shared(size(patch.spectral, 1), size(patch.spectral, 2))
        xt = spectral_transport_setup(patch, model, workerids, spectral_transport)
    end
    sharedSpectral[:] .= patch.spectral[:]
    if xt === nothing
        for w in workerids
            save_at(w, :sharedSpectral, sharedSpectral)
        end
        map(wait, [get_from(w, :(Scythe.patch_solve!(sharedSpectral, patch, mtile.tile))) for w in workerids])
    else
        spectral_transport_distribute!(xt, sharedSpectral, patch)
    end
    patch.spectral .= sharedSpectral
    gridTransform!(patch)
    # This patch's comprehensive-NetCDF output context, built ONCE here for the same
    # reason `run_model` builds one (it constructs the reference state) and threaded into
    # both writes below. Every nest has its OWN vertical extent and therefore its own
    # regular z and its own reference profiles, so this cannot be shared between patches.
    nc_ctx = netcdf_output_context(patch, model)

    # ── FV/DG condensate across the interfaces: the nest condensate register ─────────────────
    # (src/water_transport_nest.jl). The patch problem with its cut (a parent's collar frozen, a
    # child's ghost cell frozen), each tile's patch row window, and the register's start: every
    # child sends its state restricted onto its parent's collar (and, on a restart, the delivery
    # its checkpoint left in transit), every parent its cell next to the interface, the child's
    # ghost source. `nothing` (spline water): the loop below is the model without it.
    fvw = nothing
    if fv_links !== nothing
        fvt = get_val_from(workerids[1], :(mtile.fvw))
        fvw = fvw_patch(patch, model, fvt; shared = true,
                        nest = [(; role = l.role, side = l.side, other = l.other) for l in fv_links])
        fvw_init_state!(fvw, patch.physical, model)
        rowstarts = Int[]
        for w in workerids
            x1 = get_val_from(w, :(mtile.tilepoints[1, 1]))
            push!(rowstarts, fvw_tile_rowstart(patch, model, x1))
            if xt === nothing
                save_at(w, :fvw_rowstart, rowstarts[end])
                save_at(w, :fvw_shared, fvw.sh)
            end
        end
        xt === nothing || spectral_transport_fv_setup!(xt, fvw, rowstarts)
        rdbar = get_val_from(workerids[1], :(collect(view(Scythe.ref_rho_d(mtile.ref_state), :, 1))))
        fvw_nest_load_state!(fvw, patch.physical, rdbar, model.grid_params.vars["rho_d"])
        pending = fvw_nest_pending(model, fvw)
        pendmix = fvw_nest_mix_pending(model, fvw)
        for (li, l) in enumerate(fv_links)
            if l.role === :child
                put!(l.up, fvw_nest_up_msg(fvw, li; mout = pending[li], mix = pendmix[li]))
            else
                put!(l.down, fvw_nest_down_msg(fvw, li, model.ts; initial = true))
            end
        end
        for (li, l) in enumerate(fv_links)
            l.role === :child && fvw_nest_take_down!(fvw, li, take!(l.down); initial = true)
        end
        fvw_patch_physical!(patch.physical, fvw)
        xt === nothing || spectral_transport_fv_push!(xt, fvw, XT_FV_ALL)
        println("nest register: FV/DG condensate across $(length(fv_links)) interface(s) " *
                "(" * join(["$(l.role) on the $(l.side)" for l in fv_links], ", ") * ")")
    end

    write_output(patch, model, 0.0; ctx = nc_ctx, workerids = workerids)
    flush(stdout)
    checkCFL(patch)

    # ── Exact (unsplit) 2-D acoustic semi-implicit setup (options[:exact_si]) ──
    # Per-patch analogue of the single-patch setup in run_model: build the
    # patch-level solve data (the master runs on workerids[1]), the shared
    # predictor-publication and solve-feed arrays, and each tile's patch row
    # window. The R3X interface BCs (FixedBC/NaturalBC) are handled inside
    # create_exact_si_data as homogeneous-natural rows (freeze-parent δu = 0).
    xsi = get(model.options, :exact_si, false) === true
    esd = nothing
    xsi_xstar = nothing
    xsi_h = nothing
    if xsi
        w1 = workerids[1]
        Pxi_prof = get_val_from(w1, :(mtile.mc_ref_diag.Pxi_prof))
        rho_t2 = get_val_from(w1, :(collect(view(Scythe.mc_rho_tbar_ref(mtile), :, 1:2))))
        rho_d2 = get_val_from(w1, :(collect(view(Scythe.ref_rho_d(mtile.ref_state), :, 1:2))))
        etp2 = get_val_from(w1, :(collect(
            view(Scythe.ref_total_energy(mtile.ref_state), :, 1:2) .+
            view(Scythe.ref_pressure(mtile.ref_state), :, 1:2))))
        if exact_si_is_rlr(model)
            # RLR: per-wavenumber Fourier solve on the full ragged patch (one
            # worker per patch: `build_nest` refuses exact_si on a tiled RL/RLR nest
            # patch, every worker's rows start at 1), predictors (u,w,v,p),
            # XSI_RLR_NPLANES increment planes.
            esd = create_exact_si_data_rlr(patch, model, Pxi_prof, rho_t2, rho_d2, etp2)
            npts = size(patch.physical, 1)
            xsi_xstar = SharedArray{Float64,2}((npts, 4))
            xsi_h = SharedArray{Float64,2}((npts, XSI_RLR_NPLANES))
            for w in workerids
                save_at(w, :xsi_rowstart, 1)
                save_at(w, :xsi_xstar, xsi_xstar)
                save_at(w, :xsi_h, xsi_h)
            end
        else
            esd = create_exact_si_data(patch, model, Pxi_prof, rho_t2, rho_d2, etp2)
            npts = patch.params.iDim * patch.params.kDim
            xsi_xstar = SharedArray{Float64,2}((npts, 3))
            xsi_h = SharedArray{Float64,2}((npts, XSI_NPLANES))
            xpatch = patch.ibasis.data[1, 1].mishPoints
            kDim = model.grid_params.kDim
            for w in workerids
                x1 = get_val_from(w, :(mtile.tilepoints[1, 1]))
                i1 = argmin(abs.(xpatch .- x1))
                save_at(w, :xsi_rowstart, (i1 - 1) * kDim + 1)
                save_at(w, :xsi_xstar, xsi_xstar)
                save_at(w, :xsi_h, xsi_h)
            end
        end
    end

    # ── Mass-constrained refit (options[:nest_mass_refit], src/nest_mass_refit.jl) ──
    # `nothing` with the mode :off and the trace off: the loop below is then the model without it.
    nmr = nest_mass_refit_setup(patch, model, parent_links, child_links, inj_maps, workerids)
    # ... and the vapor constraint (options[:nest_water_refit]): its own instance on the vapor
    # slot, independent of the one above (disjoint slots); `nothing` when off
    nwr = nest_mass_refit_setup(patch, model, parent_links, child_links, inj_maps, workerids;
                                kind = :water)
    # ... and the conservative interface bookings (options[:nest_interface_bookings],
    # src/nest_interface_bookings.jl): `nothing` when off (no channel exists then). The flux
    # history starts from the state at t = 0; a child sends its window in transit (zero on a cold
    # start, the checkpoint's on a restart) before the first step.
    nb = book_links === nothing ? nothing :
         nest_books_setup(patch, model, parent_links, child_links, inj_maps, workerids)
    if nb !== nothing
        # write_restart (in the loop and the final one of finalize_model) records its transit
        NEST_BOOKS_LIVE[model.output_dir] = nb
        nest_books_init!(nb, patch, sharedSpectral)
        for li in eachindex(parent_links)
            put!(book_links.up[li], nest_books_initial_msg(nb, li))
        end
    end

    # ── Main loop ────────────────────────────────────────────────────────────
    num_ts = round(Int, model.integration_time / model.ts)
    output_int = round(Int, model.output_interval / model.ts)
    restart_int = model.restart_interval > 0 ? round(Int, model.restart_interval / model.ts) : 0
    cfl_int = max(1, round(Int, get(model.options, :cfl_interval, model.output_interval) / model.ts))
    println("Integrating $(model.ts) sec increments for $(num_ts) timesteps ($(n_sub) per parent step)")
    cfl_diag_on = haskey(model.grid_params.vars, "w")
    dz_min = dx_min = c_bar = 0.0
    if cfl_diag_on
        dz_min, dx_min = grid_spacing_minima(patch, model)
        c_bar = sqrt(max(0.0, get_val_from(workerids[1], :(Scythe.sound_speed_sq(mtile.ref_state)))))
    end

    # the limited refit of the vapor slot (options[:vapor_refit]); `nothing` by default
    vr = vapor_refit_setup(patch, model, workerids; child_links = child_links)

    nest_label = basename(model.output_dir)
    # wall-clock split of the step on the group master (nest_step_timing_line)
    tn_in = tn_adv = tn_mid = tn_solve = tn_post = 0.0
    tn0 = time()
    for t = 1:num_ts
        j = isempty(parent_links) ? 1 : mod1(t, n_sub)

        # Per-step progress so each nest's log tracks where it is (and where a
        # crash occurred), mirroring the non-nested model_loop print. Each nest's
        # stdout is redirected to its own scythe_out.log, so prefix with the label.
        println("$(nest_label) ts $(t)/$(num_ts): $(round(t * model.ts; digits=3)) s")

        # The parents' messages of a cycle's first step (`nest_take_parents!`) are waited for where
        # they are first read: before the register's transport, or before the trio is applied. The
        # columns of this step read neither, so they run while the parents finish the window.
        take_parents = !isempty(parent_links) && j == 1
        if take_parents && NEST_TAKE_PARENTS_FIRST[]
            nest_take_parents!(p1, parent_links, fvw, fv_links); take_parents = false
        end

        # Child collar values for this step (child state at my time t-1)
        inj_vals = [take!(cl.up) for cl in child_links]
        # the bookings: each child's last window (face flux and pin error, booked by this step);
        # what this patch is about to book for it and for its own last face contribution is in
        # transit at my time t - 1 (the census adds it)
        if nb !== nothing
            for li in eachindex(child_links)
                nest_books_take!(nb, li, take!(book_links.down[li]))
            end
            (!isempty(child_links) && mod(t - 1, output_int) == 0) &&
                nest_books_transit!(model.output_dir, (t - 1) * model.ts, nest_books_transit(nb))
            nest_books_step_start!(nb, t)
        end
        # the register: each child's outflow of its last window (delivered over this step) and
        # its state restricted onto my collar; the content in transit to this patch is part of
        # the domain water at my time t - 1 (the census adds it)
        if fvw !== nothing
            tr = 0.0; tre = 0.0             # water; the energy the mixing's part carries
            for (li, l) in enumerate(fv_links)
                l.role === :parent || continue
                msg = take!(l.up)
                tr += fvw_nest_take_up!(fvw, li, msg, model.ts)
                tre += fvw_nest_up_energy(fvw, msg)
            end
            fvw.nest.transit = tr
            mod(t - 1, output_int) == 0 && nest_register_transit!(model.output_dir, (t - 1) * model.ts, tr, tre)
            fvw_nest_write_collar!(fvw)
            fvw_nest_reset!(fvw, :parent)
            fvw.nest.theta = (j - 1) / n_sub
        end

        # Advance all tiles (with collar injection on the owning workers). Build
        # each worker's collar-injection payload once; reused by both exact-SI
        # phase A and the explicit single-phase advance.
        tn_in += time() - tn0; tn0 = time()
        vapor_refit_start!(vr, sharedSpectral, patch)
        @turbo sharedSpectral .= 0.0
        put!(haloInit, haloInitBuffer)
        w_injs = Dict{Int, Vector{Tuple{Vector{Int}, Array{Float64,3}}}}()
        for w in workerids
            w_inj = Tuple{Vector{Int}, Array{Float64,3}}[]
            for (li, _) in enumerate(child_links)
                for (mw, sel, local_rows) in inj_maps[li]
                    mw == w || continue
                    push!(w_inj, (local_rows, inj_vals[li][sel, :, :]))
                end
            end
            w_injs[w] = w_inj
        end
        if xsi
            # Two-phase exact-SI: publish predictors (with collar injection),
            # the master runs the unsplit patch solve, then apply increments and
            # do the end-of-step communication (advanceTimestepB, geometry-agnostic).
            map(wait, [get_from(w, :(Scythe.advance_nested_timestepA(mtile,
                sharedSpectral, $(t), xsi_xstar, xsi_h, xsi_rowstart,
                $(w_injs[w])))) for w in workerids])
            if esd isa ExactSIDataRLR
                exact_si_solve_rlr!(xsi_h, esd, patch, model, t, xsi_xstar)
            else
                exact_si_solve!(xsi_h, esd, patch, model, t, xsi_xstar)
            end
            map(wait, [get_from(w, :(Scythe.advanceTimestepB(mtile, sharedSpectral,
                haloSend, haloReceive, $(t), xsi_h, xsi_rowstart))) for w in workerids])
        elseif fvw !== nothing
            # FV/DG condensate: the columns (phase A), the patch transport through the register,
            # then the store and the spectral exchange (phase B), as `model_loop`
            # remote: the carried state the register wrote this step (a parent's collar) first
            xt === nothing || spectral_transport_fv_push!(xt, fvw, (:state,))
            map(wait, [get_from(w, :(Scythe.advance_nested_timestepA_fvw(mtile, sharedSpectral,
                fvw_shared, fvw_rowstart, $(t), $(w_injs[w])))) for w in workerids])
            if take_parents
                tw = time()
                nest_take_parents!(p1, parent_links, fvw, fv_links); take_parents = false
                tw = time() - tw; tn_in += tw; tn0 += tw      # a wait on another patch, not this one's work
            end
            xt === nothing || spectral_transport_fv_pull!(xt, fvw)
            fvw_transport!(fvw, model.ts)
            fvw_trap_on(model) && fvw_trap_state(fvw, model)
            xt === nothing || spectral_transport_fv_push!(xt, fvw, (:state, :out))
            map(wait, [get_from(w, :(Scythe.advanceTimestepB_fvw(mtile, sharedSpectral, haloSend,
                haloReceive, fvw_shared, fvw_rowstart, $(t)))) for w in workerids])
        else
            futures = Future[]
            for w in workerids
                push!(futures, get_from(w, :(Scythe.advance_nested_timestep(mtile, sharedSpectral, haloSend, haloReceive, $(t), $(w_injs[w])))))
            end
            map(wait, futures)
        end
        tn_adv += time() - tn0; tn0 = time()
        # remote: every tile's rows into the group master's copy
        xt === nothing || spectral_transport_gather!(xt, sharedSpectral)
        haloReceiveBuffer .= take!(haloReceive)
        accumulate_at_map!(sharedSpectral, haloReceiveMap, haloReceiveBuffer)

        # Mass-constrained refit: this step's collar share of the end state (parents), from the
        # workers owning the collar columns (their tile.physical holds the end state after
        # calcTendency, on both the explicit and the exact-SI path)
        nmr === nothing || isempty(nmr.share_jobs) || nest_mass_gather!(nmr)
        nwr === nothing || isempty(nwr.share_jobs) || nest_mass_gather!(nwr)
        nb === nothing || nest_books_gather!(nb)

        # Apply the time-interpolated parent trio for this substep on every
        # group worker (the b→a solve honoring ahat runs per worker in the
        # 3-arg splineTransform!)
        # With the relaxed border (a > 0) the trio applied is (1 - a) * that parent trio + a * the
        # free-fit trio of this step's B (the merged B, before the mass constraint below); the
        # blended payload goes to every group worker through the same apply.
        if take_parents
            tw = time()
            nest_take_parents!(p1, parent_links, fvw, fv_links); take_parents = false
            tw = time() - tw; tn_in += tw; tn0 += tw
        end
        if !isempty(parent_links)
            θ = j / n_sub
            nbr === nothing || nest_border_relax_free!(nbr, sharedSpectral)
            for (li, pl) in enumerate(parent_links)
                lerp_payload!(pj[li], p0[li], p1[li], θ)
                pa = nbr === nothing ? pj[li] : nest_border_relax_blend!(nbr.out[li], pj[li], nbr, li)
                map(wait, [get_from(w, :(Springsteel.apply_interface_payload!($(pl.meta), patch, $(pa)))) for w in workerids])
            end
        end

        # The limited refit of the vapor slot, on the merged B under the trio just applied; its part
        # of the interface books goes to the side errors read below
        vapor_refit_apply!(vr, sharedSpectral, patch)
        if vr !== nothing
            vapor_refit_book!(nmr, vr); vapor_refit_book!(nwr, vr)
            vapor_refit_book!(nb, vr)
        end

        # Mass-constrained refit: the per-slot, per-block constraint on the merged B, after the
        # parent trio (the ahat the refit honours) and before every worker's refit reads it
        nmr === nothing || nest_mass_refit!(nmr, sharedSpectral, patch, t)
        nwr === nothing || nest_mass_refit!(nwr, sharedSpectral, patch, t)
        # the conservative interface bookings (a parent's collar transfer removed, its children's
        # last windows booked, the partner in p and Q_ss), on the merged B
        nb === nothing || nest_books_apply!(nb, sharedSpectral, patch, t)

        # Reset tiles from the merged spectral state
        tn_mid += time() - tn0; tn0 = time()
        if xt === nothing
            map(wait, [get_from(w, :(Scythe.patch_solve!(sharedSpectral, patch, mtile.tile))) for w in workerids])
        else
            spectral_transport_distribute!(xt, sharedSpectral, patch)
        end
        tn_solve += time() - tn0; tn0 = time()
        # the bookings: the step's face contribution and pin error into the window (a child), the
        # own face contribution kept (a parent), the face flux of the new state into the history
        nb === nothing || nest_books_after_refit!(nb, patch, sharedSpectral)

        if any(!isfinite, sharedSpectral)
            error("Non-finite spectral coefficient at t=$(round(t*model.ts; digits=3)) s ! CFL condition likely violated")
        end

        # Materialize the master patch when anything downstream needs it
        is_cfl_step = cfl_diag_on && mod(t, cfl_int) == 0
        is_output_step = mod(t, output_int) == 0
        is_restart_step = restart_int > 0 && mod(t, restart_int) == 0
        cycle_end = !isempty(parent_links) && j == n_sub
        if !isempty(child_links) || cycle_end || is_cfl_step || is_output_step || is_restart_step
            patch.spectral .= sharedSpectral
        end
        # `patch.physical` is read by the output, CFL and restart writes (their steps) and, on its
        # zone columns, by the bookings partner on RiRk (every step, `nest_books_zone_values!`); the
        # children's payloads read only the mode splines' A
        # (per-mode grids, `nest_payload_prepare!`) or the spectral (RL/RLR): no full transform
        # for them (src/nest_post_solve.jl). `NEST_POST_FULL_TRANSFORM[]`: the transform every step.
        if is_cfl_step || is_output_step || is_restart_step ||
                (!isempty(child_links) && NEST_POST_FULL_TRANSFORM[])
            gridTransform!(patch)
            fvw === nothing || fvw_patch_physical!(patch.physical, fvw)
        elseif !isempty(child_links)
            nest_payload_prepare!(patch)
            nb === nothing || nest_books_zone_values!(patch, nb)
        end

        # Donate my trio payload to each child (they subcycle against it)
        for cl in child_links
            put!(cl.down, _child_payload(cl, patch))
        end
        # ... and the register's window
        if fvw !== nothing
            for (li, l) in enumerate(fv_links)
                l.role === :parent && put!(l.down, fvw_nest_down_msg(fvw, li, model.ts))
            end
        end

        # Cycle end: send my collar evaluation upstream, roll the brackets
        if cycle_end
            for pl in parent_links
                put!(pl.up, _collar_evaluation(patch, pl))
            end
            # the bookings: my window's face flux and pin error
            if nb !== nothing
                for li in eachindex(parent_links)
                    put!(book_links.up[li], nest_books_up_msg!(nb, li))
                end
            end
            # the register: my outflow of the window and my state restricted onto the collar
            if fvw !== nothing
                for (li, l) in enumerate(fv_links)
                    l.role === :child && put!(l.up, fvw_nest_up_msg(fvw, li))
                end
            end
            for li in eachindex(parent_links)
                p0[li] = p1[li]
            end
        end

        if is_cfl_step
            cfl_diagnostics(patch, model, t, dz_min, dx_min, c_bar)
        end
        if is_output_step
            write_output(patch, model, t * model.ts; ctx = nc_ctx, workerids = workerids)
            checkCFL(patch; t=t, ts=model.ts, where="output")
        end
        if is_restart_step
            write_restart(patch, model, t * model.ts)   # each patch → nest$i/<t>.jld2
            # the FV sidecar, with a child's delivery in transit (its last window's outflow)
            fvw === nothing || fvw_write_restart(model, t * model.ts, fvw)
        end
        (fvw !== nothing && is_output_step) && println(fvw_census_line(fvw))
        flush(stdout)
        tn_post += time() - tn0; tn0 = time()
        # the first step compiles: left out of the timing line when there are others
        (t == 1 && num_ts > 1) && (tn_in = tn_adv = tn_mid = tn_solve = tn_post = 0.0)
    end
    println(nest_step_timing_line(max(num_ts - 1, 1), tn_in, tn_adv, tn_mid, tn_solve, tn_post))
    xt === nothing || println(spectral_transport_summary(xt))

    # Final radiation sidecar (S5), the nested-run analogue of the hook at the end of
    # src/semiimplicit.jl's `model_loop`: `radiation_write!`'s periodic cadence never
    # lands on this patch's own final time (see its docstring), so it is written once
    # here. `radiation_write_final!` is a no-op per worker when that worker's
    # `mtile.radiation` is inactive.
    map(wait, [get_from(w, :(Scythe.radiation_write_final!(mtile, $(num_ts * model.ts))))
               for w in workerids])
    # ...and the MYNN-EDMF boundary-layer census (S5), on the same hook and for the same
    # reason: the clamp/cap/diffusion-number counters accumulate per column all run and
    # are only meaningful once, at the end. `mynn_write_final!` is a no-op per worker
    # when that worker's `mtile.mynn` is inactive.
    map(wait, [get_from(w, :(Scythe.mynn_write_final!(mtile))) for w in workerids])

    # The domain census's record of the FINAL state (no step start records it), reported by
    # `finalize_model`'s `write_output`. What is in transit to this patch at the final time is
    # what its next step would take: the children's last messages, read (`fetch`) and left in
    # their channels, as the loop's step start books them at an output time.
    if uses_pressure_reference(model.equation_set) && num_ts > 0
        tf = num_ts * model.ts
        if nb !== nothing && !isempty(child_links)
            nest_books_transit!(model.output_dir, tf, nest_books_transit_of(nb, [fetch(c) for c in book_links.down]))
        end
        if fvw !== nothing
            tr = 0.0; tre = 0.0
            for l in fv_links
                l.role === :parent || continue
                msg = fetch(l.up)
                tr += fvw_nest_up_content(fvw, msg)
                tre += fvw_nest_up_energy(fvw, msg)
            end
            nest_register_transit!(model.output_dir, tf, tr, tre)
        end
        map(wait, [get_from(w, fvw === nothing ?
                       :(Scythe.census_final_record!(mtile, sharedSpectral, $(tf))) :
                       :(Scythe.census_final_record!(mtile, sharedSpectral, $(tf), fvw_shared, fvw_rowstart)))
                   for w in workerids])
    end

    vapor_refit_summary(vr)
    nest_mass_refit_close!(nmr)
    nest_mass_refit_close!(nwr)
    nest_books_close!(nb)
    patch.spectral .= sharedSpectral
    gridTransform!(patch)
    if fvw !== nothing
        fvw_patch_physical!(patch.physical, fvw)
        println(fvw_census_line(fvw))
    end
    println("Nest patch done with time integration")
    return true
end

"""
    integrate_nested_model(nest::NestedModelParameters; spectral_transport = :auto)

Main entry point for a nested run. Builds the per-patch models and topology,
partitions the available workers into per-patch groups, initializes each
group with the existing `initialize_model`, wires the inter-group payload
channels, and runs all patches concurrently via `run_nested_patch`.

Per-patch output (including logs) goes to `base.output_dir/nest\$i/`.
Requires `sum(workers_per_patch)` worker processes. `spectral_transport`
(`ExecutionEnv.spectral_transport`) is resolved per patch group from the hosts of its workers
([`check_patch_group_hosts`](@ref)).
"""
function integrate_nested_model(nest::NestedModelParameters; spectral_transport::Symbol = :auto)

    models, topo = build_nest(nest)
    n = length(models)
    # The FV/DG condensate across the interfaces: the nest condensate register
    # (src/water_transport_nest.jl). Refuse what it does not build (`nest_fvw_refusals`).
    fv = any(m -> uses_pressure_reference(m.equation_set) && water_transport_fv(m.options), models)
    if fv
        rs = nest_fvw_refusals(models[1].equation_set, models[1].grid_params.geometry,
                               models[1].options, models[1].physical_params)
        isempty(rs) || error("options[:water_transport] = $(water_transport_mode(models[1].options)) " *
                             "with nesting: " * join(last.(rs), "; "))
    end

    any(m -> lateral_zone_on(m.options), models) && error(LATERAL_ZONE_NO_NEST)

    ws = workers()
    needed = sum(nest.workers_per_patch)
    (ws[1] != 1 && length(ws) >= needed) || throw(ErrorException(
        "Need at least $needed worker processes for this nest, have $(ws[1] == 1 ? 0 : length(ws))"))

    groups = Vector{Vector{Int64}}(undef, n)
    off = 0
    for i in 1:n
        groups[i] = ws[(off + 1):(off + nest.workers_per_patch[i])]
        off += nest.workers_per_patch[i]
    end

    println("Starting nested model: $n patches on worker groups $(groups)...")
    # each group's spectral transport, from the hosts of its workers (src/spectral_transport.jl)
    transports = check_patch_group_hosts(worker_hosts(ws[1:needed]), nest.workers_per_patch;
                                         spectral_transport)
    for i in 1:n
        check_spectral_transport_model(models[i], transports[i])
    end
    println("Spectral transport per patch: " * join(string.(transports), ", "))
    # The mass-constrained refit (src/nest_mass_refit.jl): read ONCE for the whole nest (default
    # off; patch/local by name), one line; and one line per patch whose restart checkpoint was
    # written under another mode (allowed: nested restarts are warm and the constraint carries
    # no state).
    nmr_mode = nest_mass_refit_mode(models[1].options)
    nib_mode = nest_interface_bookings_mode(models[1].options)
    println(nest_mass_refit_notice(models))
    for i in 1:n
        note = nest_mass_refit_restart_note(models[i].initial_conditions, nmr_mode, i;
                                            bookings = nib_mode)
        note === nothing || println(note)
    end
    # The relaxed child border (src/nest_border_relax.jl): nothing printed at a = 0 (the
    # default); else the setting, the advisory above NEST_BORDER_RELAX_ADVISORY and the note on
    # conservation, once per run; and one line per patch restarting under another a.
    foreach(println, nest_border_relax_notice(models))
    let line = nest_water_refit_notice(models)
        line === nothing || println(line)
    end
    # and one line per patch whose checkpoint was written under another vapor-constraint
    # mode (allowed, as for nest_mass_refit)
    let wmode = nest_water_refit_mode(models[1].options)
        for i in 1:n
            note = nest_water_refit_restart_note(models[i].initial_conditions, wmode, i;
                                                 bookings = nib_mode)
            note === nothing || println(note)
        end
    end
    let line = nest_interface_bookings_notice(models)
        line === nothing || println(line)
    end
    let a = nest_border_relax(models[1].options)
        for i in 1:n
            note = nest_border_relax_restart_note(models[i].initial_conditions, a, i)
            note === nothing || println(note)
        end
    end
    for i in 1:n
        warn_timestep_stability(models[i].grid_params, models[i].ts;
                                equation_set=models[i].equation_set,
                                options=models[i].options,
                                convective_ceiling=!(get(models[i].options,
                                                         :state_dependent_si, false) === true))
        mkpath(models[i].output_dir)
    end

    # Redirect each group master's output to its nest's log files
    for i in 1:n
        gm = groups[i][1]
        outfile = joinpath(models[i].output_dir, "scythe_out.log")
        errfile = joinpath(models[i].output_dir, "scythe_err.log")
        wait(save_at(gm, :out, :(open($(outfile), "w"))))
        wait(save_at(gm, :err, :(open($(errfile), "w"))))
        wait(get_from(gm, :(redirect_stdout(out))))
        wait(get_from(gm, :(redirect_stderr(err))))
    end

    # Initialize every group's patch (concurrently; each group master builds
    # its grid, reads its ICs, and constructs the group's ModelTiles)
    map(wait, [save_at(groups[i][1], :patch,
                       :(initialize_model($(models[i]), $(groups[i]); restart_state = false))) for i in 1:n])

    # Inter-group channels: down hosted on the child's master, up on the parent's
    down = Vector{RemoteChannel}(undef, length(topo.interfaces))
    up = Vector{RemoteChannel}(undef, length(topo.interfaces))
    for (k, ni) in enumerate(topo.interfaces)
        down[k] = RemoteChannel(() -> Channel{InterfacePayload}(2), groups[ni.child][1])
        up[k] = RemoteChannel(() -> Channel{Array{Float64,3}}(2), groups[ni.parent][1])
    end
    # ... and the register's (FV/DG condensate only)
    fvdown = Vector{RemoteChannel}(undef, fv ? length(topo.interfaces) : 0)
    fvup = Vector{RemoteChannel}(undef, fv ? length(topo.interfaces) : 0)
    if fv
        for (k, ni) in enumerate(topo.interfaces)
            if fvw_rings(models[1].equation_set)
                fvdown[k] = RemoteChannel(() -> Channel{FVWRingNestDown}(2), groups[ni.child][1])
                fvup[k] = RemoteChannel(() -> Channel{FVWRingNestUp}(2), groups[ni.parent][1])
            else
                fvdown[k] = RemoteChannel(() -> Channel{FVWNestDown}(2), groups[ni.child][1])
                fvup[k] = RemoteChannel(() -> Channel{FVWNestUp}(2), groups[ni.parent][1])
            end
        end
    end
    # ... and the conservative interface bookings' (child -> parent: the window's face flux and pin
    # error), only when on
    nib = nest_interface_bookings_mode(models[1].options) !== :off
    bkup = [RemoteChannel(() -> Channel{Array{Float64,3}}(2), groups[ni.parent][1]) for ni in (nib ? topo.interfaces : [])]
    # the register's description of each patch for its neighbours; on RLR with the rings the patch
    # really has, read from its grid on its group master
    gridof = [nest_fv_other(models[i], fv && fvw_rings(models[i].equation_set) ?
                  get_val_from(groups[i][1], :(Scythe.nest_ring_table(patch))) : nothing) for i in 1:n]

    # Per-patch link bundles
    futures = Vector{Future}(undef, n)
    for i in 1:n
        plinks = NestParentLink[]
        for k in topo.parent_ifaces[i]
            ni = topo.interfaces[k]
            # The parent's collar coordinates are carried on the interface
            # (collar_x for tensor-product geometries, (r, λ) points + the
            # ring-coupling cap for RL/RLR).
            push!(plinks, nest_parent_link(ni, down[k], up[k]))
        end
        clinks = NestChildLink[]
        for k in topo.child_ifaces[i]
            ni = topo.interfaces[k]
            push!(clinks, NestChildLink(ni.meta, down[k], up[k], ni.collar_rows, ni.nslices,
                                          ni.couple_kmax))
        end
        # the register's links, in the order parent links (this patch the child), child links
        flinks = nothing
        if fv
            flinks = NestFVLink[]
            for k in topo.parent_ifaces[i]
                ni = topo.interfaces[k]
                push!(flinks, NestFVLink(:child, ni.child_side, gridof[ni.parent], fvdown[k], fvup[k]))
            end
            for k in topo.child_ifaces[i]
                ni = topo.interfaces[k]
                push!(flinks, NestFVLink(:parent, ni.parent_side, gridof[ni.child], fvdown[k], fvup[k]))
            end
        end
        # the bookings' links: `up` per parent link (this patch the child puts), `down` per child
        # link (this patch the parent takes)
        blinks = nib ? (; up = [bkup[k] for k in topo.parent_ifaces[i]],
                          down = [bkup[k] for k in topo.child_ifaces[i]]) : nothing
        futures[i] = get_from(groups[i][1],
            :(Scythe.run_nested_patch(patch, model, $(groups[i]), $(topo.n_sub[i]),
                                      $(plinks), $(clinks); nest_mass_refit = $(QuoteNode(nmr_mode)),
                                      fv_links = $(flinks), book_links = $(blinks),
                                      spectral_transport = $(QuoteNode(transports[i])))))
    end
    # Poll every patch future so an exception on ANY group master surfaces
    # promptly. A plain in-order wait blocks on patch 1 while a failed
    # neighbor's exception sits unobserved — the neighbors then deadlock on
    # the dead patch's channels and the failure looks like a silent hang.
    done = falses(n)
    while !all(done)
        for i in 1:n
            if !done[i] && isready(futures[i])
                fetch(futures[i])       # rethrows the group's exception
                done[i] = true
            end
        end
        all(done) || sleep(0.25)
    end

    # Finalize each patch and close the log files
    for i in 1:n
        gm = groups[i][1]
        # `workerids` so the FINAL comprehensive file carries the physics groups too:
        # `finalize_model` -> `write_output` gathers them from this patch's own worker
        # group, the same group `run_nested_patch` wrote the periodic files from.
        wait(get_from(gm, :(finalize_model(patch, model; workerids = $(groups[i])))))
        wait(get_from(gm, :(close(out))))
        wait(get_from(gm, :(close(err))))
    end
    println("Nested integration complete!")
    return models, topo, groups
end
