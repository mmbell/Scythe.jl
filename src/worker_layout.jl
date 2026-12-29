# The load-balanced worker layout of a nest: `--workers-per-patch auto:N` asks for N workers
# in all and splits them over the patches in proportion to each patch's cost. The layout is
# part of the execution environment (never the configuration): it is computed from the config
# by the launcher before any worker is started, and the segment children get the explicit list.

"""
    split_workers(weights, total; caps = fill(total, length(weights))) -> Vector{Int}

`total` workers over `length(weights)` patches in proportion to the positive integer
`weights`, patch `i` getting at least 1 and at most `caps[i]`. The quota of a patch is
`total * w_i / sum(w)`; a patch whose quota is below 1 or above its cap is held there and the
rest is split again among the others; each patch then gets the whole part of its quota and
the workers left over go one each to the largest remainders (a tie to the earlier patch).
Integer arithmetic throughout, so the result is the same on every machine. Throws
`ArgumentError` when `total` is below the number of patches or above `sum(caps)`.
"""
function split_workers(weights::AbstractVector{<:Integer}, total::Integer;
                       caps::AbstractVector{<:Integer} = fill(total, length(weights)))
    n = length(weights)
    n >= 1 || throw(ArgumentError("split_workers: no patches"))
    length(caps) == n || throw(ArgumentError("split_workers: $n weights, $(length(caps)) caps"))
    all(>(0), weights) || throw(ArgumentError("split_workers: weights must be positive, got $weights"))
    all(>=(1), caps) || throw(ArgumentError("split_workers: caps must be >= 1, got $caps"))
    total >= n || throw(ArgumentError("split_workers: $total worker(s) for $n patches: every " *
                                      "patch needs at least one (ask for at least $n)"))
    total <= sum(caps) || throw(ArgumentError("split_workers: $total workers, but the patches " *
        "can be cut into at most $(join(caps, ", ")) tiles ($(sum(caps)) workers in all)"))
    out = zeros(Int, n)
    free = collect(1:n)
    left = Int(total)
    while !isempty(free)
        W = sum(Int(weights[i]) for i in free)
        # caps first: holding a patch at its cap only raises the others' quotas
        held = filter(i -> left * weights[i] > caps[i] * W, free)
        if !isempty(held)
            out[held] .= caps[held]
        else
            held = filter(i -> left * weights[i] < W, free)
            isempty(held) && break
            out[held] .= 1
        end
        left -= sum(out[held])
        setdiff!(free, held)
    end
    isempty(free) && return out
    W = sum(Int(weights[i]) for i in free)
    rem = Int[]
    for i in free
        q, r = divrem(left * Int(weights[i]), W)
        out[i] = q
        push!(rem, r)
    end
    spare = left - sum(out[free])
    for j in sortperm(rem; rev = true, alg = MergeSort)[1:spare]     # stable: ties in patch order
        out[free[j]] += 1
    end
    return out
end

# Can a patch be cut into `m` tiles? Springsteel's own splitting, plus its 3-cell minimum
# checked on every tile (the Cartesian splitter rounds tile by tile, so the last tile can be
# left short: a DomainError or an ArgumentError from the tile grid, or no error at all).
function _tiles_fit(patch::AbstractGrid, m::Int)
    shapes = try
        tile_shapes(patch, m)
    catch e
        e isa Union{DomainError,ArgumentError} || rethrow()
        return false
    end
    cells = [s.params.num_cells for s in shapes]
    return all(>=(3), cells) && sum(cells) == patch.params.num_cells
end

# The most workers (up to `most`) a patch takes: every tile count from 1 to it splits.
function _max_tiles(patch::AbstractGrid, most::Int)
    m = 1
    while m < most && 3 * (m + 1) <= patch.params.num_cells && _tiles_fit(patch, m + 1)
        m += 1
    end
    return m
end

"""
    nest_worker_costs(cfg::RunConfig, total::Integer) -> (; columns, substeps, weights, caps)

Per patch of a nest, from the grids `build_nest` would build (no workers needed):

- `columns` — the physical (mish) columns the patch advances, its collar included: radial
  points on an x-z or axisymmetric patch, the sum over the rings of each ring's azimuthal
  points on RL/RLR;
- `substeps` — its time steps per step of the coarsest patch (1 unless `ts_per_patch` differs);
- `weights` — `columns .* substeps`, the cost per coarse step that [`split_workers`](@ref)
  splits by;
- `caps` — the most tiles (workers) the patch can be cut into, looked for up to `total`:
  tiles are at least 3 radial cells (on RL/RLR, whole rings); one under `exact_si` on RL/RLR.
"""
function nest_worker_costs(cfg::RunConfig, total::Integer)
    nest = build_model(cfg)
    nest isa NestedModelParameters || throw(ArgumentError("nest_worker_costs: one patch"))
    models, topo = build_nest(nest)
    geometry = nest.base.grid_params.geometry
    ringed = geometry in ("RL", "RLR")
    one_tile = ringed && get(nest.base.options, :exact_si, false) === true
    columns = Int[]
    caps = Int[]
    for m in models
        patch = createGrid(m.grid_params)
        kz = geometry in ("R", "RL") ? 1 : m.grid_params.kDim
        push!(columns, size(getGridpoints(patch), 1) ÷ kz)
        push!(caps, one_tile ? 1 : _max_tiles(patch, Int(total)))
    end
    substeps = [round(Int, maximum(topo.ts_actual) / ts) for ts in topo.ts_actual]
    return (; columns, substeps, weights = columns .* substeps, caps)
end

"""
    resolve_worker_layout(cfg::RunConfig, exec::ExecutionEnv) -> (exec, note::String)

Turn `exec.workers_total` (`--workers-per-patch auto:N`) into `exec.workers_per_patch` for the
grid of `cfg`, with the line describing the choice for the run header. An explicit layout, or
one already resolved, is returned as it is with an empty note. One patch takes all N.
"""
function resolve_worker_layout(cfg::RunConfig, exec::ExecutionEnv)
    (exec.workers_total > 0 && isempty(exec.workers_per_patch)) || return (exec, "")
    N = exec.workers_total
    if npatches(cfg) == 1
        return (with_workers(exec, [N]), "workers per patch: auto:$N -> $N (one patch)")
    end
    c = nest_worker_costs(cfg, N)
    wpp = split_workers(c.weights, N; caps = c.caps)
    by = all(==(1), c.substeps) ? "columns $(join(c.columns, ", "))" :
         "columns x substeps $(join(c.columns, ", ")) x $(join(c.substeps, ", "))"
    note = "workers per patch: auto:$N -> $(join(wpp, ",")) (cost weights $(join(c.weights, ", ")) " *
           "= $by; most tiles per patch looked for up to $N: $(join(c.caps, ", ")))"
    return (with_workers(exec, wpp), note)
end
