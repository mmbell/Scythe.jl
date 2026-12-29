# The spectral transport of a tiled patch: how the tile workers of one patch group exchange the
# patch spectral state every step (`ExecutionEnv.spectral_transport`, src/run_driver.jl).
#
# :shared  -- the patch B-array is ONE SharedArray mapped into every tile worker (one host). Each
#             tile writes its rows and adds its left neighbour's halo into it; the loop master
#             adds the last halo; every worker then solves the whole patch (Springsteel's 3-arg
#             `splineTransform!(shared, patch, tile)`) and keeps its tile's window.
# :remote  -- the same model, bitwise, across hosts. Every worker keeps its own process-local
#             SharedArray (Springsteel's methods take a SharedArray), the loop master gathers
#             each tile's rows into its own copy by remote calls, and then
#               reference (B1, `:remote_reference`): ships the merged B-array to every worker,
#                   which solves it exactly as under :shared;
#               lean (B2, `:remote`): solves the patch ONCE and ships each worker only its tile's
#                   window of the A-coefficients ([`tile_window_rows`](@ref)). Falls back to the
#                   reference transport where the window is not built for the geometry or a
#                   reference-offset positivity bound is in force
#                   ([`spectral_transport_lean_refusal`](@ref)).
#             The patch-level FV water arrays (`FVWShared`) move the same way: each worker holds
#             its tile's window (rows 1:n, `fvw_rowstart = 1`), the loop master the patch.

"""
    check_spectral_transport_model(model, transport)

Refuse a resolved spectral transport the model cannot run under (called by `run_model`,
`run_nested_patch`, `integrate_model` and `integrate_nested_model` before anything is set up).
"""
function check_spectral_transport_model(model, transport::Symbol)
    transport in (:shared, :remote, :remote_reference) || throw(ArgumentError(
        "spectral transport :$(transport) is not a resolved transport (:shared, :remote or " *
        ":remote_reference; :auto is resolved by integrate_model from the worker hosts)"))
    transport === :shared && return nothing
    for (key, what) in ((:horizontal_semiimplicit, "the horizontal semi-implicit sweep"),
                        (:exact_si, "the exact (unsplit) semi-implicit solve"))
        get(model.options, key, false) === true && error(
            "options[:$(key)] ($(what)) cannot run under the remote spectral transport: its " *
            "patch-level arrays are SharedArrays every tile worker reads, which map only " *
            "within one host. Put each patch's workers on one node (--spectral-transport " *
            "auto/shared), or run without options[:$(key)].")
    end
    return nothing
end

"""
    spectral_transport_preflight(model, exec)

Before any worker is spawned (the run driver): refuse an EXPLICIT remote transport
(`exec.spectral_transport` `:remote`/`:remote_reference`) for a model that cannot run under
it ([`check_spectral_transport_model`](@ref); a nest is checked on its base model). `:auto`
and `:shared` pass here: `:auto` is resolved per patch group from the worker hosts, and checked
again then, by `integrate_model` / `integrate_nested_model`.
"""
function spectral_transport_preflight(model, exec)
    tr = exec.spectral_transport
    tr in (:remote, :remote_reference) || return nothing
    m = hasproperty(model, :base) ? model.base : model
    check_spectral_transport_model(m, tr)
    return nothing
end

"""
    SpectralTransport

The loop master's record of a remote spectral transport for one patch group: the mode
(`:lean` or `:reference`), the workers, each worker's patch B rows (`owned`, what its tile writes
and the halo it adds), the lean windows (`prows`, the patch A rows of each worker's tile window,
in the worker's tile row order), each worker's FV water window, and the measured traffic.
Bytes count only what crosses a process boundary (the loop master's own tile moves no bytes).
"""
mutable struct SpectralTransport
    mode::Symbol
    reason::String
    workerids::Vector{Int}
    owned::Vector{Vector{UnitRange{Int}}}
    prows::Vector{Vector{Int}}
    fv_rows::Vector{UnitRange{Int}}
    nsteps::Int
    bytes_gather::Int
    bytes_dist::Int
    bytes_fv::Int
    t_gather::Float64
    t_dist::Float64
    t_fv::Float64
    # the tile-local FV/DG condensate step (src/water_transport_tile_run.jl), or `nothing` (the
    # master FV path: the patch arrays' windows pulled and pushed every step)
    ftiles::Any
end

# ── Worker side (remote calls; the tile, the patch replica and the arrays are Main globals) ──

"A process-local SharedArray (mapped into this process only): the B-array of one worker."
xt_local_shared(nr::Int, nc::Int) = SharedArray{Float64,2}((nr, nc); pids = [myid()])

# Contiguous runs of a sorted row list.
function _row_ranges(rows::AbstractVector{Int})
    out = UnitRange{Int}[]
    isempty(rows) && return out
    a = b = rows[1]
    for r in Iterators.drop(rows, 1)
        if r == b + 1
            b = r
        else
            push!(out, a:b); a = b = r
        end
    end
    push!(out, a:b)
    return out
end

"""
    tile_owned_rows(mtile, nrows, ncols) -> Vector{UnitRange{Int}}

ON A WORKER: the patch B rows this tile writes in `_advance_tile_exchange!` -- its inner rows
(`write_tile_to_shared!`) and the left halo it adds (`haloReceiveMap`) -- found by running
`write_tile_to_shared!` itself on a NaN-filled probe, so it holds for every geometry the tiled
loop runs. Errors when a row is written in some columns only, or when the halo lands outside
the written rows (the transport moves whole rows of the tile's own).
"""
function tile_owned_rows(mtile, nrows::Int, ncols::Int)
    probe = xt_local_shared(nrows, ncols)
    fill!(probe, NaN)
    saved = copy(mtile.tile.spectral)
    fill!(mtile.tile.spectral, 0.0)
    try
        write_tile_to_shared!(probe, mtile.tile, mtile.patch_b_iDim)
    finally
        copyto!(mtile.tile.spectral, saved)
    end
    written = Int[]
    for r in 1:nrows
        nw = count(c -> !isnan(probe[r, c]), 1:ncols)
        nw == 0 && continue
        nw == ncols || error("tile_owned_rows: patch row $r is written in $nw of $ncols columns")
        push!(written, r)
    end
    hrows = unique(first.(Tuple.(sparse_indices(mtile.haloReceiveMap))))
    ws = Set(written)
    all(in(ws), hrows) || error("tile_owned_rows: the received halo lands outside the tile's " *
                                "own rows; the remote transport cannot move it")
    return _row_ranges(written)
end

"ON A WORKER: the rows `ranges` of its process-local B-array, stacked (the gather)."
function xt_take_rows(ranges::Vector{UnitRange{Int}})
    S = sdata(Main.sharedSpectral)
    out = Matrix{Float64}(undef, sum(length, ranges; init = 0), size(S, 2))
    return _xt_take!(out, S, ranges)
end

# The copy loops of the exchange, behind function barriers: the arrays come from Main globals or a
# `fetch`, whose types are known only inside a call.
function _xt_take!(M::Matrix{Float64}, S::Matrix{Float64}, ranges::Vector{UnitRange{Int}})
    for c in axes(S, 2)
        pos = 0
        @inbounds for r in ranges
            for (k, i) in enumerate(r)
                M[pos + k, c] = S[i, c]
            end
            pos += length(r)
        end
    end
    return M
end
function _xt_scatter!(S::Matrix{Float64}, M::Matrix{Float64}, ranges::Vector{UnitRange{Int}})
    for c in axes(S, 2)
        pos = 0
        @inbounds for r in ranges
            for (k, i) in enumerate(r)
                S[i, c] = M[pos + k, c]
            end
            pos += length(r)
        end
    end
    return nothing
end
function _xt_load_rows!(spec::AbstractMatrix{Float64}, rows::Vector{Int}, W::AbstractMatrix{Float64})
    @inbounds for c in axes(W, 2), (k, r) in enumerate(rows)
        spec[r, c] = W[k, c]
    end
    return nothing
end

"ON A WORKER: load the merged B-array and solve it exactly as the shared transport (B1)."
function xt_load_solve!(B::AbstractMatrix{Float64})
    S = Main.sharedSpectral
    copyto!(S, B)
    patch_solve!(S, Main.patch, Main.mtile.tile)
    return nothing
end

"ON A WORKER: load the tile's window of the patch A-coefficients (B2) at its rows `xt_trows`."
function xt_load_window!(W::AbstractMatrix{Float64})
    return _xt_load_rows!(Main.mtile.tile.spectral, Main.xt_trows, W)
end

"ON A WORKER: a tile-sized `FVWShared` of plain matrices (its window of the patch FV arrays)."
xt_fv_local(n::Int, cols::NTuple{5,Int}) = FVWShared((zeros(n, c) for c in cols)...)

"ON A WORKER: copies of the named fields of its FV window."
xt_fv_take(fields::Tuple) = map(f -> copy(getfield(Main.fvw_shared, f)), fields)

"ON A WORKER: the named fields of its FV window from the loop master."
function xt_fv_put!(fields::Tuple, mats::Tuple)
    for (f, M) in zip(fields, mats)
        copyto!(getfield(Main.fvw_shared, f), M)
    end
    return nothing
end

# ── Geometry: a tile's window of the patch A-coefficients ──────────────────────────────────

"""
    tile_window_rows(patch, tile) -> (prows, trows) or nothing

The rows Springsteel's 3-arg `splineTransform!(shared, patch, tile)` copies from the solved
patch A-coefficients into the tile: `tile.spectral[trows[k], :] = patch.spectral[prows[k], :]`.
Mirrors the copy loops of those methods per geometry (1-D spline, RZ/RiRk, RRR, RL/SL,
RLZ/RLR/SLZ/SLR); `nothing` for a geometry it does not cover (the lean transport then falls
back to the reference one). Rows of `tile.spectral` not listed are left untouched there too.
"""
function tile_window_rows(patch::AbstractGrid, tile::AbstractGrid)
    g = tile.params.geometry
    bt = tile.params.b_iDim
    bp = patch.params.b_iDim
    siL = tile.params.spectralIndexL
    prows = Int[]; trows = Int[]
    blk!(tp1, pp1) = (append!(trows, tp1:tp1+bt-1); append!(prows, pp1+siL-1:pp1+siL+bt-2))
    if g == "R"
        blk!(1, 1)
    elseif g in ("RZ", "RiRk")
        for z in 1:tile.params.b_kDim
            blk!((z - 1) * bt + 1, (z - 1) * bp + 1)
        end
    elseif g == "RRR"
        for q in 1:(tile.params.b_jDim * tile.params.b_kDim)
            blk!((q - 1) * bt + 1, (q - 1) * bp + 1)
        end
    elseif g in ("RL", "SL")
        kDim = tile.params.iDim + tile.params.patchOffsetL
        blk!(1, 1)
        for k in 1:kDim
            p = 2k
            blk!((p - 1) * bt + 1, (p - 1) * bp + 1)
            blk!(p * bt + 1, p * bp + 1)
        end
    elseif g in ("RLZ", "RLR", "SLZ", "SLR")
        kDim_wn = tile.params.iDim + tile.params.patchOffsetL
        patch_kDim = patch.params.iDim + patch.params.patchOffsetL
        nb = 1 + 2kDim_wn
        nbp = 1 + 2patch_kDim
        for z_b in 1:tile.params.b_kDim
            tr = (z_b - 1) * bt * nb
            pr = (z_b - 1) * bp * nbp
            blk!(tr + 1, pr + 1)
            for k in 1:kDim_wn
                p = (k - 1) * 2
                tp1 = tr + bt + p * bt + 1
                pp1 = pr + bp + p * bp + 1
                blk!(tp1, pp1)
                blk!(tp1 + bt, pp1 + bp)
            end
        end
    else
        return nothing
    end
    return (prows, trows)
end

"""
    reference_offset_bound_active(ref_state, model) -> Bool

Whether a positivity bound in force is reference-offset (a bounded perturbation whose
reference is not identically zero; [`install_positivity_bounds!`](@ref)). Such a bound is
installed on the workers' patch replicas but not on the loop master's patch (built without a
reference state), so the lean transport, which solves on the master's patch, would not
reproduce it; the remote transport then runs the reference form.
"""
function reference_offset_bound_active(ref_state, model)
    pos = model.grid_params.positivity
    isempty(pos) && return false
    for (name, _) in model.grid_params.vars
        Springsteel._resolve_spline_filter(pos, name, :k) === nothing &&
            Springsteel._resolve_spline_filter(pos, name, :i) === nothing && continue
        prof = positivity_reference_profile(name, ref_state)
        (prof === nothing || all(iszero, prof)) && continue
        return true
    end
    return false
end

"""
    spectral_transport_lean_refusal(patch, model, workerids) -> Union{Nothing,String}

Why the lean transport cannot run this patch (the reference transport runs instead), or
`nothing`.
"""
function spectral_transport_lean_refusal(patch, model, workerids)
    (patch.params.spectralIndexL == 1 && patch.params.patchOffsetL == 0) ||
        return "the loop master's patch is not a whole patch (spectralIndexL/patchOffsetL)"
    tile_window_rows(patch, patch) === nothing &&
        return "no tile window for geometry $(patch.params.geometry)"
    get_val_from(workerids[1], :(Scythe.reference_offset_bound_active(mtile.ref_state, model))) &&
        return "a reference-offset positivity bound is in force (the master's patch does not carry it)"
    return nothing
end

# ── Loop master ────────────────────────────────────────────────────────────────────────────

"""
    spectral_transport_setup(patch, model, workerids, transport) -> SpectralTransport

ON THE LOOP MASTER, after `initialize_model`: every worker's process-local B-array
(`sharedSpectral`), its owned rows, and (lean) its tile window. `transport` is `:remote` (lean,
or the reference fallback) or `:remote_reference`.
"""
function spectral_transport_setup(patch, model, workerids::Vector{Int}, transport::Symbol)
    nr, nc = size(patch.spectral)
    for w in workerids
        wait(save_at(w, :sharedSpectral, :(Scythe.xt_local_shared($nr, $nc))))
    end
    owned = [get_val_from(w, :(Scythe.tile_owned_rows(mtile, $nr, $nc))) for w in workerids]
    # the tiles' rows are disjoint (each B row has one writer)
    let seen = falses(nr)
        for rs in owned, r in rs, i in r
            seen[i] && error("spectral transport: patch row $i is written by two tiles")
            seen[i] = true
        end
    end
    reason = transport === :remote_reference ? "forced (--spectral-transport remote_reference)" :
             something(spectral_transport_lean_refusal(patch, model, workerids), "")
    mode = (transport === :remote && isempty(reason)) ? :lean : :reference
    prows = Vector{Int}[]
    if mode === :lean
        for w in workerids
            pr, tr = get_val_from(w, :(Scythe.tile_window_rows(patch, mtile.tile)))
            wait(save_at(w, :xt_trows, tr))
            push!(prows, pr)
        end
    end
    println("Spectral transport: remote, " *
            (mode === :lean ? "lean (the loop master solves the patch once and sends each " *
                              "worker its tile's window)" :
                              "reference (every worker solves the merged patch; $(reason))"))
    return SpectralTransport(mode, reason, copy(workerids), owned, prows, UnitRange{Int}[],
                             0, 0, 0, 0, 0.0, 0.0, 0.0, nothing)
end

"""
    spectral_transport_gather!(xt, S)

ON THE LOOP MASTER, after every tile has written its rows: each worker's rows of its local
B-array into the master's `S` (the rows nobody writes stay as the master left them, zero; the
master then adds the last halo exactly as under :shared).
"""
function spectral_transport_gather!(xt::SpectralTransport, S)
    t0 = time()
    futs = [get_from(w, :(Scythe.xt_take_rows($(xt.owned[i])))) for (i, w) in enumerate(xt.workerids)]
    me = myid()
    for (i, w) in enumerate(xt.workerids)
        M = fetch(futs[i])
        M isa Exception && throw(M)
        w == me || (xt.bytes_gather += sizeof(M))
        _xt_scatter!(sdata(S), M, xt.owned[i])
    end
    xt.t_gather += time() - t0
    return nothing
end

"""
    spectral_transport_distribute!(xt, S, patch)

ON THE LOOP MASTER, with the merged B-array in `S`: every tile's A-coefficient window.
Reference: `S` to every worker, each solving it on its patch replica (3-arg `splineTransform!`).
Lean: the patch solved once here (3-arg with the patch as its own tile), each worker sent its
window ([`tile_window_rows`](@ref)).
"""
function spectral_transport_distribute!(xt::SpectralTransport, S, patch)
    t0 = time()
    me = myid()
    if xt.mode === :reference
        B = sdata(S)
        futs = [remotecall(xt_load_solve!, w, B) for w in xt.workerids]
        foreach(wait, futs)
        xt.bytes_dist += sizeof(B) * count(!=(me), xt.workerids)
    else
        # the whole patch, once, by the same 3-arg method with the patch as its own tile
        patch_solve!(S, patch, patch)
        futs = Future[]
        Ws = Vector{Matrix{Float64}}(undef, length(xt.workerids))
        Threads.@threads for i in eachindex(Ws)
            Ws[i] = patch.spectral[xt.prows[i], :]
        end
        for (i, w) in enumerate(xt.workerids)
            W = Ws[i]
            w == me || (xt.bytes_dist += sizeof(W))
            push!(futs, remotecall(xt_load_window!, w, W))
        end
        foreach(wait, futs)
    end
    xt.t_dist += time() - t0
    xt.nsteps += 1
    return nothing
end

# ── FV water windows ──────────────────────────────────────────────────────────────────────

"""
    spectral_transport_fv_setup!(xt, fvw, rowstarts)

Each worker's FV window: a tile-sized `FVWShared` of plain matrices as its `fvw_shared` (rows
1:n, so `fvw_rowstart = 1`), and its patch rows `rowstart:rowstart+n-1` on the master.
"""
function spectral_transport_fv_setup!(xt::SpectralTransport, fvw, rowstarts::Vector{Int};
                                      tiles::Bool = false)
    sh = fvw.sh
    cols = (size(sh.state, 2), size(sh.post, 2), size(sh.aux, 2), size(sh.cap, 2),
            size(sh.out, 2))
    empty!(xt.fv_rows)
    for (i, w) in enumerate(xt.workerids)
        n = get_val_from(w, :(size(mtile.tile.physical, 1)))
        wait(save_at(w, :fvw_shared, :(Scythe.xt_fv_local($n, $cols))))
        wait(save_at(w, :fvw_rowstart, 1))
        push!(xt.fv_rows, rowstarts[i]:(rowstarts[i] + n - 1))
    end
    # the tile-local step where it is built (the tensor grids, one patch)
    if tiles
        why = fvw_tiles_eligible(fvw)
        if why === nothing
            xt.ftiles = fvw_tiles_setup(fvw, xt.workerids, rowstarts)
            hw = fvw_halo_widths(fvw)
            println("FV water: tile-local on $(length(xt.workerids)) workers (halo sub-columns: " *
                    "moments $(join(hw.stage, ",")), dry density and wind at most $(maximum(hw.aux)), " *
                    "fall speeds at most $(maximum(hw.cap; init = 0)))")
        else
            println("FV water: on the loop master ($(why))")
        end
    end
    return nothing
end

const XT_FV_ALL = (:state, :post, :aux, :cap, :out)

"ON THE LOOP MASTER: the named FV fields' windows to every worker."
function spectral_transport_fv_push!(xt::SpectralTransport, fvw, fields::Tuple)
    t0 = time()
    me = myid()
    futs = Future[]
    for (i, w) in enumerate(xt.workerids)
        mats = map(f -> getfield(fvw.sh, f)[xt.fv_rows[i], :], fields)
        w == me || (xt.bytes_fv += sum(sizeof, mats))
        push!(futs, remotecall(xt_fv_put!, w, fields, mats))
    end
    foreach(wait, futs)
    xt.t_fv += time() - t0
    return nothing
end

"ON THE LOOP MASTER: the phase-A publications (post, aux, cap) of every worker's window."
function spectral_transport_fv_pull!(xt::SpectralTransport, fvw, fields::Tuple = (:post, :aux, :cap))
    t0 = time()
    me = myid()
    futs = [remotecall(xt_fv_take, w, fields) for w in xt.workerids]
    for (i, w) in enumerate(xt.workerids)
        mats = fetch(futs[i])
        mats isa Exception && throw(mats)
        w == me || (xt.bytes_fv += sum(sizeof, mats))
        for (f, M) in zip(fields, mats)
            getfield(fvw.sh, f)[xt.fv_rows[i], :] .= M
        end
    end
    xt.t_fv += time() - t0
    return nothing
end

"One log line: the transport's mode and its measured traffic per step."
function spectral_transport_summary(xt::SpectralTransport)
    n = max(xt.nsteps, 1)
    mb(b) = round(b / n / 2^20; digits = 2)
    return "Spectral transport (remote, $(xt.mode)): $(xt.nsteps) exchanges; per exchange " *
           "$(mb(xt.bytes_gather)) MiB gathered, $(mb(xt.bytes_dist)) MiB distributed, " *
           "$(mb(xt.bytes_fv)) MiB FV water (across process boundaries); " *
           "$(round(xt.t_gather / n; sigdigits = 3)) s gather, " *
           "$(round(xt.t_dist / n; sigdigits = 3)) s distribute, " *
           "$(round(xt.t_fv / n; sigdigits = 3)) s FV per exchange"
end

"""
    nest_step_timing_line(nsteps, t_in, t_adv, t_mid, t_solve, t_post) -> String

One log line of `run_nested_patch`: where the group master's wall clock went, summed over the
run, as fractions and seconds per step. `in` = the step's intake (parent payloads, child collar
values, the register's and the bookings' messages: mostly WAITING on the other patches),
`advance` = the tiled step on the group's workers (the only part tiling across workers
shortens), `merge` = the B-array merge, the mass gathers, the parent trio applied on every
worker and the refits, `solve` = the B -> A solve and its distribution to the tiles, `post` =
the group master's serial work after the solve (the patch materialization, the child payloads,
the collar evaluation, output).
"""
function nest_step_timing_line(nsteps::Int, t_in, t_adv, t_mid, t_solve, t_post)
    tot = t_in + t_adv + t_mid + t_solve + t_post
    n = max(nsteps, 1)
    f(x) = "$(round(100x / max(tot, eps()); digits = 1))% ($(round(x / n; sigdigits = 3)) s/step)"
    return "nest step timing over $(nsteps) steps, $(round(tot; digits = 1)) s: in $(f(t_in)), " *
           "advance $(f(t_adv)), merge $(f(t_mid)), solve $(f(t_solve)), post $(f(t_post))"
end
