# ── Bitwise restart state ────────────────────────────────────────────────────────────────
#
# A `<t>.jld2` checkpoint holds the grid (the spectral coefficients); on its own it restarts a
# run WARM: the integrator's tendency histories, the step counter that selects the Euler/AB2
# start-up and every held-state cadence, the held physics (radiative heating, the MYNN
# closure, the surface diagnostics), the R1T1X wall data and the tile's previous physical
# state live in the per-worker `ModelTile`s and on the master, not in the grid. This file
# writes all of it beside the checkpoint, as `<t>_state.jld2`, and restores it, so that a
# chain of segments is bit for bit the uninterrupted run.
#
# WHAT IS SAVED. Not a hand-kept list: every numeric array (and every non-const numeric field
# of a mutable struct) reachable from the `ModelTile` through Scythe's own structs and Base
# containers, minus the fields named in `RESTART_TILE_SKIP` (configuration and factorized
# operators that are rebuilt identically from the model). Foreign objects (Springsteel grids
# and spline columns, RRTMGP solvers, factorizations) are not walked; the tile grid's
# `physical`, `spectral` and `kbasis.wall_du` are saved explicitly. A field added to any of
# Scythe's per-tile structs is therefore carried by the restart without anyone remembering to
# add it -- the test (test/test_bitwise_restart.jl) is what catches state held anywhere else.
# Per-step work space is NOT saved: the array leaves named in `RESTART_SCRATCH` (every step
# writes them before anything reads them) are skipped by the walk on save and left as the
# restarted process built them on restore, so the restart does not rely on scratch contents.
# That is checked, not assumed: with `options[:restart_poison_scratch] = true` the restore
# NaN-fills those leaves (test/test_bitwise_restart.jl runs its chains that way), so a change
# that reads one before writing it breaks the bitwise test. Every other numeric leaf of the
# walk -- scratch-like or not -- is carried. The master side: the FV patch problem (walked the
# same way, with the same scratch exclusions), the horizontal / exact SI shared arrays, the
# patch's own wall data, the global step and the radiation clock origin.
#
# THE STEP COUNTER. A restarted run continues the global step: `model.options[:step_offset]`
# is the step of the restart state, and every step index handed to the physics is
# `step_offset + local step`, so the start-up branches (`t == 1`, `t == 2`) are not re-run,
# the radiation / MYNN cadences keep their phase, and the solar clock is
# `(t - 1) * ts` from the ORIGINAL run's `start_hour` (restored from the sidecar: the segment
# driver's advanced `start_hour` would put the sun at `origin + offset` computed in a
# different floating-point order). Output, CFL and checkpoint cadences follow the global step
# too; file names stay the time since the segment started.
#
# FALLBACK. A checkpoint without the sidecar, or with one written for a different tiling,
# time step or layout, restarts exactly as before (warm, step 1), with a log line saying the
# restart is not bitwise and why. Nested runs restart warm (logged): their per-patch loop does
# not carry the restart state yet.

"""
Format version of `<t>_state.jld2`; bumped when the layout of the file changes. 1: one file,
every tile's state gathered on the loop master. 2: `<t>_state.jld2` holds the metadata and the
master's objects, and tile `n`'s state is `<t>_state_tile<n>.jld2`, written and read by the
worker that owns the tile. Version 1 files still restart bitwise.
"""
const RESTART_STATE_VERSION = 2

"""
    restart_state_path(checkpoint) -> String

The restart-state sidecar of a checkpoint: `<checkpoint without .jld2>_state.jld2`.
"""
restart_state_path(cp::AbstractString) =
    (endswith(cp, ".jld2") ? cp[1:end-5] : cp) * "_state.jld2"

"`ModelTile` fields NOT carried: configuration, constant operators, foreign objects."
const RESTART_TILE_SKIP = (:model, :tile, :tilepoints, :ref_state, :patchMap, :haloSendMap,
                           :haloReceiveMap, :patch_b_iDim, :h_matrix, :diffusion_matrix,
                           :mc_diffusion_matrices, :scratch_columns, :flux_columns,
                           :solve_data, :mc_slots, :mc_ref_diag, :ishmael_tables,
                           :si_coef_columns, :si_ref_coef, :wall_flux_columns, :lzone)

"""
Fields of Scythe structs never carried, anywhere in the walk: execution configuration of the
restarted process (`threaded`, `nchunk`: the master's thread split of the FV step, bitwise
the serial step; `floored`, `ismass`: the FV trace floor's per-moment masks, built from the
names), wall-clock timers (`seconds`) and the FV transport's sub-step log state (`nsub_last`,
`nsub_peak`: the m of the latest step, so a change is logged, and the largest m of this run; a
restarted segment logs its first m and reports its own largest; `options[:wt_substeps]` chooses
every step's m from that step's state alone, so nothing of it is carried).
"""
const RESTART_FIELD_SKIP = (:threaded, :nchunk, :seconds, :floored, :ismass, :nsub_last, :nsub_peak, :ecar)

"""
Leaves that are pure per-step WORK SPACE -- every step writes them before anything reads them
-- and so are not carried (they keep the values the restarted process built). Paths as the walk
names them (a prefix matches the leaf and everything under it). Measured, not assumed: with
`options[:restart_poison_scratch] = true` a restart fills every one of them with NaN (integers:
`typemin ÷ 2`) instead, and test/test_bitwise_restart.jl runs its chains that way, so a change
that starts reading one of these before writing it breaks the bitwise test rather than
silently breaking restarts. Everything not listed is carried, scratch or not.

- tile: the per-thread broadcast temporaries (`mc_scratch`, `sw_scratch`), the vertical-solve
  work vectors, the halo receive buffer, the per-step explicit increment `expdot_incr` and the
  state-dependent SI's coefficient-fit work columns `si_coef_cz` (src/si_flux_form.jl; their
  fit columns `si_coef_columns` are foreign spline objects, in `RESTART_TILE_SKIP`);
- master, FV water: the transport's stage arrays (`fvw.work` fluxes, stage states, slopes and
  ratio work, the DG fallback's ledgers, flags and element-face fluxes, the box's y-direction
  arrays and the closure's Poisson right side and potential, the column and dry-density work),
  the face winds `fvw.U`/`fvw.W`, its scratch,
  the closure's work, the trace floor's per-column partials `fvw.fl_*`, the sub-step flux
  accumulator `fvw.sub_acc` (`options[:wt_substeps]`), the horizontal water mixing's diffusivity
  `fvw.KH` and its face-flux work space `fvw.hd` (conductances, flux scratch and the step's face
  ledgers, every one rewritten by `wt_horizontal_diffusion!` before it is read; NOT its face
  geometry), and the per-step publications `fvw.sh.post/aux/cap/out` (phase A
  writes them, the transport and phase B read them, every step). NOT `fvw.work.grid`,
  `families` (configuration), the DG maps (diagnostics carried between checkpoints) nor
  `fvw.sh.state`, `fvw.rhod_prev` (the carried state, which the FV sidecar holds:
  `RESTART_SIDECAR`).
- tile, weak horizontal mixing: the partners' weak fluxes `hmix.PFx`/`hmix.PFy` and the
  momentum leg's `hmix.MFx`/`hmix.MFy`/`hmix.MV` (src/horizontal_mixing_weak.jl), written by
  every column before the apply reads them, and the RLR apply's ring work `hmix.RT` (zeroed
  ring by ring before it is summed into).
"""
const RESTART_SCRATCH = (
    "mtile.mc_scratch", "mtile.sw_scratch", "mtile.solve_rhs", "mtile.solve_load",
    "mtile.haloReceiveBuffer", "mtile.expdot_incr", "mtile.si_coef_cz",
    "fvw.U", "fvw.W", "fvw.tmp", "fvw.gzw", "fvw.K", "fvw.cn", "fvw.cm", "fvw.cn2", "fvw.cm2",
    "fvw.cc", "fvw.ct", "fvw.sh.post", "fvw.sh.aux", "fvw.sh.cap", "fvw.sh.out",
    ("fvw.work." * n for n in ("Fdif", "Fs", "Fsed", "Fx", "Fz", "Gx", "Gx0", "Gz", "R",
        "colM", "colMt", "colRg", "colU", "colU0", "dA", "dB", "dC", "dG", "dKf", "q",
        "rhod_a", "rhod_end", "rhod_s", "rlam", "rr", "rsx", "rsz", "u0", "u1", "red_bad",
        "red_c", "dqx", "dqz",
        # the DG fallback ledgers, its flags and element-face fluxes; the box's y direction
        "FxL", "FyL", "FzL", "Fex", "Fey", "Fez", "theta", "thetan",
        "Gy", "Gy0", "dqy", "Fy", "rsy", "colV0", "colV", "pz.r", "pz.t", "pz.phi",
        # the DG sweeps' bookkeeping and the rings' line buffers (one entry per thread)
        "live", "red_fam", "rbuf"))...,
    "fvw.tmpy",
    "fvw.fl_cm", "fvw.fl_cn", "fvw.fl_cneg", "fvw.sub_acc",
    "fvw.KH", ("fvw.hd." * n for n in ("Cx", "Cy", "Sx", "Sy", "Fx", "Fy", "red_c"))...,
    "mtile.hmix.PFx", "mtile.hmix.PFy", "mtile.hmix.MFx", "mtile.hmix.MFy", "mtile.hmix.MV",
    "mtile.hmix.RT")

"""
Leaves the restart state does not repeat because the checkpoint's FV sidecar
(`<t>_fvw.jld2`, `fvw_write_restart`) holds the same values and `fvw_init_state!` loads them
from it on every restart, warm or bitwise. Not work space: never poisoned.
"""
const RESTART_SIDECAR = ("fvw.sh.state", "fvw.rhod_prev")

"A leaf the restart state does not hold (an older file may: its copy is ignored)."
_rs_not_carried(path::AbstractString) = _rs_scratch(path) || _rs_listed(path, RESTART_SIDECAR)

_rs_scratch(path::AbstractString) = _rs_listed(path, RESTART_SCRATCH)

function _rs_listed(path::AbstractString, list)
    for p in list
        startswith(path, p) || continue
        (length(path) == length(p) || path[length(p)+1] in ('.', '[')) && return true
    end
    return false
end

function _rs_poison!(x::AbstractArray)
    T = eltype(x)
    T <: AbstractFloat ? fill!(x, T(NaN)) :
        (T <: Integer && !(T <: Bool)) ? fill!(x, typemin(T) ÷ 2) : x
    return x
end

function _rs_ours(T::DataType)
    m = parentmodule(T)
    while true
        m === Scythe && return true
        p = parentmodule(m)
        p === m && return false
        m = p
    end
end
_rs_ours(::Any) = false

_rs_leaf(x) = x isa AbstractArray && (eltype(x) <: Union{Real,Bool}) && isbitstype(eltype(x))

# Walk `x` at `path`. `f(kind, path, x, owner, field)` is called on every leaf:
# kind = :array (x the array), :field (a non-const numeric field `field` of mutable `owner`),
# :ref (a `Base.RefValue` of a number). `seen` guards aliasing and cycles; the traversal order
# is deterministic so the save and the restore visit the same paths.
function _rs_walk(f, x, path::String, seen::IdDict{Any,Nothing})
    if _rs_leaf(x)
        haskey(seen, x) && return nothing
        seen[x] = nothing
        f(:array, path, x, nothing, nothing)
    elseif x isa Base.RefValue
        v = x[]
        if v isa Union{Real,Bool}
            f(:ref, path, x, nothing, nothing)
        else
            _rs_walk(f, v, path * "[]", seen)
        end
    elseif x isa AbstractArray
        eltype(x) <: Union{Number,AbstractString,Symbol,Nothing} && return nothing
        haskey(seen, x) && return nothing
        seen[x] = nothing
        for i in eachindex(x)
            isassigned(x, i) || continue
            _rs_walk(f, x[i], string(path, "[", i, "]"), seen)
        end
    elseif x isa Union{Tuple,NamedTuple}
        for (i, v) in enumerate(x)
            nm = x isa NamedTuple ? string(keys(x)[i]) : string(i)
            _rs_walk(f, v, string(path, ".", nm), seen)
        end
    elseif _rs_ours(typeof(x)) && isstructtype(typeof(x)) && fieldcount(typeof(x)) > 0
        T = typeof(x)
        if ismutable(x)
            haskey(seen, x) && return nothing
            seen[x] = nothing
        end
        for (i, fn) in enumerate(fieldnames(T))
            fn in RESTART_FIELD_SKIP && continue
            isdefined(x, fn) || continue
            v = getfield(x, fn)
            p = string(path, ".", fn)
            if v isa Union{Real,Bool}
                (ismutable(x) && !isconst(T, fn)) && f(:field, p, v, x, fn)
            else
                _rs_walk(f, v, p, seen)
            end
        end
    end
    return nothing
end

function _rs_collect!(out::Dict{String,Any}, x, path::String; skip = (), copy::Bool = true)
    seen = IdDict{Any,Nothing}()
    collect_leaf = function (kind, p, v, owner, fn)
        (kind === :array && _rs_not_carried(p)) && return nothing
        out[p] = kind === :array ? ((copy || !(v isa Array)) ? collect(v) : v) :
                 kind === :ref ? v[] : v
        return nothing
    end
    if !isempty(skip)
        for fn in fieldnames(typeof(x))
            fn in skip && continue
            fn in RESTART_FIELD_SKIP && continue
            v = getfield(x, fn)
            p = string(path, ".", fn)
            if v isa Union{Real,Bool}
                (ismutable(x) && !isconst(typeof(x), fn)) && (out[p] = v)
            else
                _rs_walk(collect_leaf, v, p, seen)
            end
        end
    else
        _rs_walk(collect_leaf, x, path, seen)
    end
    return out
end

# Restore `x` at `path` from `d`; appends a description of every leaf that could not be
# restored (absent from the file, or of another shape) to `problems`, and every restored key
# to `used`.
function _rs_restore!(d::AbstractDict, x, path::String, problems::Vector{String},
                      used::Set{String}; skip = (), poison::Bool = false)
    seen = IdDict{Any,Nothing}()
    restore_leaf = function (kind, p, v, owner, fn)
        if kind === :array && _rs_not_carried(p)
            (poison && _rs_scratch(p)) && _rs_poison!(v)
            return nothing
        end
        if !haskey(d, p)
            push!(problems, "$p: not in the restart state")
            return nothing
        end
        src = d[p]
        push!(used, p)
        if kind === :array
            if src isa AbstractArray && size(src) == size(v) && eltype(src) == eltype(v)
                copyto!(v, src)
            else
                push!(problems, "$p: shape $(src isa AbstractArray ? size(src) : typeof(src)) " *
                                "in the restart state, $(size(v)) here")
            end
        elseif kind === :ref
            src isa typeof(v[]) ? (v[] = src) :
                push!(problems, "$p: $(typeof(src)) in the restart state, $(typeof(v[])) here")
        else
            src isa typeof(v) ? setfield!(owner, fn, src) :
                push!(problems, "$p: $(typeof(src)) in the restart state, $(typeof(v)) here")
        end
        return nothing
    end
    if !isempty(skip)
        for fn in fieldnames(typeof(x))
            fn in skip && continue
            fn in RESTART_FIELD_SKIP && continue
            v = getfield(x, fn)
            p = string(path, ".", fn)
            if v isa Union{Real,Bool}
                (ismutable(x) && !isconst(typeof(x), fn)) && restore_leaf(:field, p, v, x, fn)
            else
                _rs_walk(restore_leaf, v, p, seen)
            end
        end
    else
        _rs_walk(restore_leaf, x, path, seen)
    end
    return nothing
end

_rs_has_wall(grid) = hasproperty(grid.kbasis, :wall_du)

# `get_val_from`, but a remote error is thrown, not returned as a value (a call to the
# process itself hands back the `RemoteException`).
_rs_fetch(w, ex) = _rs_check(get_val_from(w, ex))
_rs_check(v) = v isa Exception ? throw(v) : v

"Tile `n`'s file of a version-2 restart state `path` (`<t>_state.jld2`)."
restart_state_tile_path(path::AbstractString, n::Int) = path[1:end-5] * "_tile$(n).jld2"

# The tile files' compression: fast (a tile's arrays are a few GB), and lossless.
const RESTART_TILE_FILTER = JLD2.ZstdFilter()

"""
    restart_state_tile_write(mtile, path, n, step) -> nothing

Write tile `n`'s [`restart_state_tile_snapshot`](@ref) to its own file beside `path`. Runs on
the worker that owns `mtile`, so no other process holds the tile's state.
"""
function restart_state_tile_write(mtile::ModelTile, path::AbstractString, n::Int, step::Int)
    JLD2.jldsave(restart_state_tile_path(path, n), RESTART_TILE_FILTER; step = step,
                 state = restart_state_tile_snapshot(mtile; copy = false))
    return nothing
end

# Tile `n`'s state from the restart state `path`, either layout.
function _rs_load_tile(path::AbstractString, n::Int)
    JLD2.jldopen(path, "r") do f
        f["version"] == 1 && return f["tiles"][n]
        d = JLD2.load(restart_state_tile_path(path, n))
        d["step"] == f["step"] || error("restart state: $(restart_state_tile_path(path, n)) is " *
            "of step $(d["step"]), $(path) of step $(f["step"])")
        return d["state"]
    end
end

"""
    restart_state_load(path) -> Dict{String,Any}

The whole restart state `path` in one Dict (either layout): the metadata, `"master"` and
`"tiles"`, the vector of the tiles' Dicts. For inspection and tests; a run never holds it.
"""
function restart_state_load(path::AbstractString)
    d = JLD2.load(path)
    haskey(d, "tiles") || (d["tiles"] = [_rs_load_tile(path, n) for n in 1:length(d["tile_sigs"])])
    return d
end

"""
    restart_tile_signature(tile) -> NamedTuple

What a tile's restart state is only valid for: its extent in the patch and its array shapes.
"""
restart_tile_signature(tile::AbstractGrid) = restart_tile_signature(TileShape(tile))
restart_tile_signature(tile::TileShape) =
    (iMin = Float64(tile.params.iMin), iMax = Float64(tile.params.iMax),
     spectralIndexL = Int(tile.params.spectralIndexL),
     spectral = tile.spectral, physical = tile.physical)

"""
    restart_state_tile_snapshot(mtile; copy = true) -> Dict{String,Any}

The tile's carried state (see the file header): the `ModelTile` walk, the tile grid's
`physical` and wall data, keyed by path. Runs on the worker that owns `mtile`. `copy = false`
puts the tile's own arrays in the Dict (for a writer that is done with it before the next step).
"""
function restart_state_tile_snapshot(mtile::ModelTile; copy::Bool = true)
    own(a) = copy ? Base.copy(a) : a
    d = Dict{String,Any}()
    _rs_collect!(d, mtile, "mtile"; skip = RESTART_TILE_SKIP, copy)
    # The tile grid: its physical state (the wall condition and the MYNN output read the
    # previous step's from it before the next transform) and its R1T1X wall data. Not its
    # spectral coefficients: `run_model` regenerates them from the checkpoint exactly as the
    # step before regenerated them from the shared array.
    tile = mtile.tile
    d["tile.physical"] = own(tile.physical)
    _rs_has_wall(tile) && (d["tile.wall_du"] = own(tile.kbasis.wall_du))
    return d
end

"""
    restart_state_tile_restore!(mtile, d) -> Vector{String}

Restore what [`restart_state_tile_snapshot`](@ref) saved; returns the leaves that could not be
restored (empty: the tile is bit for bit the saved one). Runs on the worker that owns `mtile`.
"""
function restart_state_tile_restore!(mtile::ModelTile, d::AbstractDict)
    problems = String[]
    used = Set{String}()
    _rs_restore!(d, mtile, "mtile", problems, used; skip = RESTART_TILE_SKIP,
                 poison = restart_poison_scratch(mtile.model))
    tile = mtile.tile
    for (key, arr) in (("tile.physical", tile.physical),
                       ("tile.wall_du", _rs_has_wall(tile) ? tile.kbasis.wall_du : nothing))
        arr === nothing && continue
        push!(used, key)
        if haskey(d, key) && size(d[key]) == size(arr)
            copyto!(arr, d[key])
        else
            push!(problems, "$key: missing or of another shape in the restart state")
        end
    end
    for k in keys(d)
        (k in used || _rs_not_carried(k)) || push!(problems, "$k: in the restart state, not in this tile")
    end
    return problems
end

# The master's carried objects, by name (each `nothing` when the configuration has none).
function _rs_master_objects(patch, fvw, hsd, hsi_u_incr, esd, xsi_xstar, xsi_h)
    objs = Pair{String,Any}[]
    fvw === nothing || push!(objs, "fvw" => fvw)
    hsd === nothing || push!(objs, "hsd" => hsd)
    hsi_u_incr === nothing || push!(objs, "hsi_u_incr" => hsi_u_incr)
    esd === nothing || push!(objs, "esd" => esd)
    xsi_xstar === nothing || push!(objs, "xsi_xstar" => xsi_xstar)
    xsi_h === nothing || push!(objs, "xsi_h" => xsi_h)
    _rs_has_wall(patch) && push!(objs, "patch.wall_du" => patch.kbasis.wall_du)
    return objs
end

"""
    write_restart_state(model, t_label, step, workerids, patch; fvw, hsd, hsi_u_incr, esd,
                        xsi_xstar, xsi_h) -> path

Write `<t_label>_state.jld2` beside `write_restart`'s checkpoint: the global step `step` of
the state, the radiation clock origin, the tiling it is valid for and the master's carried
objects; and, by each worker for its own tile (`workerids`' order), `<t_label>_state_tile<n>.jld2`
([`restart_state_tile_write`](@ref)). `<t_label>_state.jld2` is written last: without it the
tile files are no restart state.
"""
function write_restart_state(model::ModelParameters, t_label::Float64, step::Int,
                             workerids::Vector{Int64}, patch::AbstractGrid;
                             fvw = nothing, hsd = nothing, hsi_u_incr = nothing,
                             esd = nothing, xsi_xstar = nothing, xsi_h = nothing)
    isdir(model.output_dir) || mkpath(model.output_dir)
    path = restart_state_path(checkpoint_path(model.output_dir, t_label))
    rm(path; force = true)      # a checkpoint of the same label being rewritten
    foreach(_rs_check, map(fetch, [get_from(w, :(Scythe.restart_state_tile_write(mtile, $path, $n, $step)))
                                   for (n, w) in enumerate(workerids)]))
    sigs = [_rs_fetch(w, :(Scythe.restart_tile_signature(mtile.tile))) for w in workerids]
    master = Dict{String,Any}()
    for (name, obj) in _rs_master_objects(patch, fvw, hsd, hsi_u_incr, esd, xsi_xstar, xsi_h)
        _rs_leaf(obj) ? (master[name] = collect(obj)) : _rs_collect!(master, obj, name)
    end
    JLD2.jldsave(path; version = RESTART_STATE_VERSION, step = step, ts = model.ts,
                 equation_set = model.equation_set,
                 start_hour = Float64(get(model.physical_params, :start_hour, NaN)),
                 si_constrained_galerkin = _si_constrained(model),
                 ice_prandtl_cp = _rs_ice_melt(model).ice_prandtl_cp,
                 ice_melt_capacitance = _rs_ice_melt(model).ice_melt_capacitance,
                 bl_heat_flux_form = _rs_bl_heat_flux_form(model),
                 _cec_record(model)...,
                 tile_sigs = [Dict{String,Any}(String(k) => v for (k, v) in pairs(s)) for s in sigs],
                 master = master)
    return path
end

"""
    _rs_ice_melt(model) -> (; ice_prandtl_cp, ice_melt_capacitance)

The RESOLVED ISHMAEL melting formulation of `model`, as the restart state records it: the two
options (`ice_prandtl_cp`, `ice_melt_capacitance`, src/ishmael.jl; default true) where the ice
scheme runs, and `false` for both where it does not (no ice: nothing reads them, so an ice-free
archive never mismatches).
"""
function _rs_ice_melt(model::ModelParameters)
    ice = ice_microphysics(model.options) === :ishmael
    return (ice_prandtl_cp = ice && ice_prandtl_cp(model.options),
            ice_melt_capacitance = ice && ice_melt_capacitance(model.options))
end

"""
    _rs_bl_heat_flux_form(model) -> String

The RESOLVED boundary-layer heat-flux form of `model` ([`bl_heat_flux_form`](@ref)), as the
restart state and the comprehensive NetCDF file record it: `"fixed_composition"` or
`"total_entropy"` where a closure runs (`options[:mynn]` or `options[:louis_bl]`), `"none"`
where none does (nothing reads it: a closure-free archive never mismatches).
"""
function _rs_bl_heat_flux_form(model::ModelParameters)
    o = model.options
    bl = (get(o, :mynn, false) === true) || (get(o, :louis_bl, false) === true)
    return bl ? String(bl_heat_flux_form(o)) : "none"
end

"""
    restart_state_probe(model, tiles) -> NamedTuple | nothing

Whether the `.jld2` initial condition of `model` restarts bitwise on the tiling `tiles`
(`tile_shapes`' or `calcTileSizes`' result): its `_state.jld2` sidecar exists, is of this format version, and
was written for the same time step, equation set and tiling. Logs one line either way (none
for a CSV initial condition). Returns the sidecar's `(path, step, start_hour)` or `nothing`
(the warm restart of old).
"""
function restart_state_probe(model::ModelParameters, tiles)
    endswith(model.initial_conditions, ".jld2") || return nothing
    path = restart_state_path(model.initial_conditions)
    warm(why) = (println("Scythe: restart from $(model.initial_conditions) is WARM, NOT " *
                         "bitwise: $why. The run restarts at step 1 (Euler start-up, fresh " *
                         "tendency histories and held physics), as before bitwise restarts.");
                 nothing)
    isfile(path) || return warm("no restart-state sidecar $(path) (a checkpoint written " *
                                "before bitwise restarts, or by a nested run)")
    meta = JLD2.jldopen(path, "r") do f
        (version = f["version"], step = f["step"], ts = f["ts"],
         equation_set = f["equation_set"], start_hour = f["start_hour"],
         tile_sigs = f["tile_sigs"],
         # (a sidecar from before the key was written by the row-replacement solve, the only
         # vertical SI solve there was)
         si_cg = haskey(f, "si_constrained_galerkin") ? f["si_constrained_galerkin"]::Bool : false,
         # (a sidecar from before these keys counts as the original ISHMAEL melting
         # coefficients, the default until the keys were recorded)
         ice_pr = haskey(f, "ice_prandtl_cp") ? f["ice_prandtl_cp"]::Bool : false,
         ice_cap = haskey(f, "ice_melt_capacitance") ? f["ice_melt_capacitance"]::Bool : false,
         # (a sidecar from before the key was written under the total-entropy heat leg, the
         # only default there was; "none" for a closure-free run is never compared)
         hff = haskey(f, "bl_heat_flux_form") ? f["bl_heat_flux_form"]::String : "total_entropy",
         # (without the key: E_t held the total energy)
         cec = _cec_archived(f))
    end
    meta.version in 1:RESTART_STATE_VERSION ||
        return warm("$(path) is format version $(meta.version), this Scythe reads 1 to $(RESTART_STATE_VERSION)")
    # The vertical SI solve (`options[:si_constrained_galerkin]`, config
    # `numerics.si_constrained_galerkin`): the carried tendency histories were made by the
    # archive's solve, so a restart under the other one would silently change the run. Refused,
    # like a mismatched cylinder axis treatment (`axis_treatment`, semiimplicit.jl).
    let here = _si_constrained(model)
        meta.si_cg == here || error(
            "restart state $(path) was written with the vertical SI solve " *
            "si_constrained_galerkin = $(meta.si_cg) " *
            "($(meta.si_cg ? "constrained Galerkin" : "wall-row replacement")), this run resolves " *
            "it to $(here). Restart with the archive's numerics.si_constrained_galerkin = " *
            "\"$(meta.si_cg ? "on" : "off")\" (options[:si_constrained_galerkin] = $(meta.si_cg)), " *
            "or from the physical state (a CSV initial condition).")
    end
    # The ISHMAEL melting coefficients (`options[:ice_prandtl_cp]`,
    # `options[:ice_melt_capacitance]`; config `physics.microphysics.*`): the carried tendency
    # histories hold the archive's melting rates, and a run continued under another melting
    # formulation is not a continuation. Refused, like the vertical SI solve above.
    let here = _rs_ice_melt(model)
        for (key, was) in ((:ice_prandtl_cp, meta.ice_pr), (:ice_melt_capacitance, meta.ice_cap))
            now = getfield(here, key)
            was == now || error(
                "restart state $(path) was written with the ISHMAEL melting coefficient " *
                "$(key) = $(was), this run resolves it to $(now). Restart with the archive's " *
                "physics.microphysics.$(key) = $(was) (options[:$(key)] = $(was)), or from " *
                "the physical state (a CSV initial condition).")
        end
    end
    # The boundary-layer heat-flux form (`options[:bl_heat_flux_form]`, config
    # `physics.boundary_layer.heat_flux_form`; the default flipped to fixed_composition on
    # 2026-12-09): the carried tendency histories hold the archive's heat leg, so a run
    # continued under the other form is not a continuation, and an archive written before the
    # flip would otherwise change form SILENTLY under the new default. Refused, like the
    # melting coefficients above; compared only where this run has a closure (and the
    # archive's was recorded with one).
    let here = _rs_bl_heat_flux_form(model)
        (here == "none" || meta.hff == "none" || meta.hff == here) || error(
            "restart state $(path) was written with the boundary-layer heat-flux form " *
            "$(meta.hff), this run resolves it to $(here)" *
            (meta.hff == "total_entropy" && here == "fixed_composition" ?
             " (the default since 2026-12-09; an archive without the key was written under " *
             "total_entropy)" : "") * ". Restart with the archive's " *
            "physics.boundary_layer.heat_flux_form = \"$(meta.hff)\" " *
            "(options[:bl_heat_flux_form] = :$(meta.hff)), or from the physical state (a CSV " *
            "initial condition).")
    end
    # The condensate energy carriage: the E_t slot's tendency histories are the archive's. The
    # checkpoint's own E_t is converted on load (`cec_convert_loaded!`), its histories cannot be.
    meta.cec == cec_constants(model.options) ||
        return warm("$(path) carries the E_t slot with the condensate energy constants $(meta.cec) " *
                    "J/kg, this run with $(cec_constants(model.options)) " *
                    "(numerics.condensate_energy_carry; the values are converted, the tendency " *
                    "histories cannot be)")
    meta.ts == model.ts ||
        return warm("$(path) was written at ts = $(meta.ts) s, this run has ts = $(model.ts) s")
    meta.equation_set == model.equation_set ||
        return warm("$(path) was written by $(meta.equation_set), this run is $(model.equation_set)")
    sigs = [Dict{String,Any}(String(k) => v for (k, v) in pairs(restart_tile_signature(t)))
            for t in tiles]
    length(sigs) == length(meta.tile_sigs) ||
        return warm("$(path) holds $(length(meta.tile_sigs)) tile(s), this run has " *
                    "$(length(sigs)) worker(s); the tile-local state cannot be mapped")
    all(sigs[n] == meta.tile_sigs[n] for n in eachindex(sigs)) ||
        return warm("$(path) was written for another tiling of the patch")
    if meta.version > 1
        gone = [p for p in (restart_state_tile_path(path, n) for n in eachindex(meta.tile_sigs)) if !isfile(p)]
        isempty(gone) || return warm("the tile state file(s) $(join(gone, ", ")) are missing")
    end
    println("Scythe: BITWISE restart from $(model.initial_conditions): step $(meta.step), " *
            "restart state $(path)")
    return (path = path, step = Int(meta.step), start_hour = Float64(meta.start_hour))
end

"""
    restart_state_apply_clock!(model, probe)

Set the global step offset and the radiation clock origin of a bitwise restart, BEFORE the
model is sent to the workers. A configured `start_hour` that disagrees with the restart's
clock (origin + step·ts) is overridden, with a log line: the run continues the checkpoint's
clock.
"""
function restart_state_apply_clock!(model::ModelParameters, probe)
    model.options[:step_offset] = probe.step
    pp = model.physical_params
    if haskey(pp, :start_hour) && isfinite(probe.start_hour)
        cont = probe.start_hour + probe.step * model.ts / 3600.0
        abs(pp[:start_hour] - cont) > 1.0e-6 &&
            println("Scythe: bitwise restart: the configured start_hour $(pp[:start_hour]) is " *
                    "not the checkpoint's clock ($(probe.start_hour) + step $(probe.step) x " *
                    "ts = $(cont) h); the run continues the checkpoint's clock")
        pp[:start_hour] = probe.start_hour
    end
    return model
end

"The global step offset of a bitwise restart (0 for every other run)."
restart_step_offset(model) = get(model.options, :step_offset, 0)::Int

"`options[:restart_poison_scratch]` (test diagnostic): a restart NaN-fills `RESTART_SCRATCH`."
restart_poison_scratch(model) = get(model.options, :restart_poison_scratch, false)::Bool

"True for a run restarted bitwise (its restart state applied by `initialize_model`)."
restart_bitwise(model) = haskey(model.options, :step_offset)

"""
    restart_state_restore_workers!(path, workerids)

Restore every tile from the restart state `path` (`<t>_state.jld2`): `workerids[n]` reads and
restores tile `n` itself. Leaves that could not be restored are logged (the restart
is then not guaranteed bitwise); returns their count.
"""
function restart_state_restore_workers!(path::AbstractString, workerids::Vector{Int64})
    nprob = 0
    futs = [get_from(w, :(Scythe.restart_state_tile_restore!(mtile, Scythe._rs_load_tile($path, $n))))
            for (n, w) in enumerate(workerids)]
    for n in eachindex(workerids)
        probs = _rs_check(fetch(futs[n]))
        if !isempty(probs)
            nprob += length(probs)
            println("Scythe: restart state, tile $n: $(length(probs)) leaf/leaves NOT restored " *
                    "(the restart is not guaranteed bitwise): " * join(first(probs, 10), "; ") *
                    (length(probs) > 10 ? "; ..." : ""))
        end
    end
    return nprob
end

"""
    restart_state_restore_master!(path, patch; fvw, hsd, hsi_u_incr, esd, xsi_xstar, xsi_h)

Restore the master's carried objects from the restart state `path`; logs and counts what could
not be restored.
"""
function restart_state_restore_master!(path::AbstractString, patch::AbstractGrid; fvw = nothing, hsd = nothing,
                                       hsi_u_incr = nothing, esd = nothing,
                                       xsi_xstar = nothing, xsi_h = nothing,
                                       poison::Bool = false)
    m = JLD2.load(path, "master")
    problems = String[]
    used = Set{String}()
    for (name, obj) in _rs_master_objects(patch, fvw, hsd, hsi_u_incr, esd, xsi_xstar, xsi_h)
        if _rs_leaf(obj)
            push!(used, name)
            (haskey(m, name) && size(m[name]) == size(obj)) ? copyto!(obj, m[name]) :
                push!(problems, "$name: missing or of another shape in the restart state")
        else
            _rs_restore!(m, obj, name, problems, used; poison)
        end
    end
    for k in keys(m)
        (k in used || _rs_not_carried(k)) || push!(problems, "$k: in the restart state, not in this run")
    end
    isempty(problems) || println("Scythe: restart state, master: $(length(problems)) " *
        "leaf/leaves NOT restored (the restart is not guaranteed bitwise): " *
        join(first(problems, 10), "; ") * (length(problems) > 10 ? "; ..." : ""))
    return length(problems)
end
