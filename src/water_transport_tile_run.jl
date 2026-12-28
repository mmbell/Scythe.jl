# The FV/DG condensate step run as tiles on the workers (the remote spectral transport,
# src/spectral_transport.jl): `fvw_transport!` of a tensor-grid patch, each worker transporting
# its own x range on its extended grid (src/water_transport_tile.jl), the loop master only
# orchestrating and keeping the census. The patch FV arrays never cross the network: each worker
# reads its own window of post/aux/cap (phase A wrote them there) plus a 9-column halo PULLED from
# its neighbours, and writes the new state and E_t/surface increments into its own window (phase B
# reads them there). What crosses: the halos (neighbour to neighbour), the closure's column
# scalars, the DG fallback's edge flags, per-column census values (to the master).
#
# Bitwise `fvw_transport!` for the same tiling: the identical per-column kernels
# (`_fvw_k_load!`, `_fvw_k_floor!`, `_fvw_k_store!`, the vertical diffusion) on the extended grid,
# the split closure, the tiled SSP-RK3 (same stage pieces as `wt_tiles_ssprk3!`), and every census
# total formed on the master by the patch loop over the gathered per-column values in patch column
# order (the flat sums that cross columns -- the first step's water total, the every-400-steps P1
# diagnostic -- by a running sum passed through the tiles in column order).
#
# NOT on this path (the master FV path of B1 runs them, bitwise too): the RLR rings, a nested
# patch (the register), horizontal water mixing (`Khdiff_water`), the :zhangshu and
# :subcell DG limiters.

"""
    fvw_tiles_refusal(model, fvt, nest = nothing) -> Union{Nothing,String}

[`fvw_tiles_eligible`](@ref) from the model and a tile's record, before the patch problem is built.
"""
function fvw_tiles_refusal(model, fvt, nest = nothing)
    fvw_rings(model.equation_set) && return "the RLR ring-wise transport"
    nest === nothing || return "a nested patch (the condensate register)"
    fvt.khcol > 0 && return "horizontal water mixing of the condensate (Khdiff_water)"
    (water_transport_mode(model.options) in (:dg, :dg_condensate) &&
     Symbol(get(model.options, :dg_limiter, :mood_outflow)) === :zhangshu) &&
        return "the Zhang-Shu DG limiter"
    (water_transport_mode(model.options) in (:dg, :dg_condensate) &&
     Symbol(get(model.options, :dg_limiter, :mood_outflow)) === :subcell) &&
        return "the :subcell DG limiter"
    return nothing
end

"""
    fvw_tiles_eligible(fvw) -> Union{Nothing,String}

Why the FV/DG condensate of this patch cannot run as tiles (the master path runs it), or
`nothing`.
"""
function fvw_tiles_eligible(fvw)
    fvw.work isa WTWork || return "the RLR ring-wise transport"
    fvw.nest === nothing || return "a nested patch (the condensate register)"
    fvw.hd === nothing || return "horizontal water mixing of the condensate (Khdiff_water)"
    (fvw.work.reconstruction === :dg && fvw.work.dg_limiter === :zhangshu) &&
        return "the :zhangshu DG limiter"
    (fvw.work.reconstruction === :dg && fvw.work.dg_limiter === :subcell) &&
        return "the :subcell DG limiter"
    return nothing
end

# ── WORKER ────────────────────────────────────────────────────────────────────────────────

"""
    FVWTileRun

ON A WORKER: its FV tile -- an `FVWPatch` on its extended grid (its `sh` the extended
post/aux/cap/state/out buffers), its map, the halo sources (`src[t]`: pid of tile t), the input
halo plan (9 columns), the stage halo plan (6), the DG edge-element plan, and its tile index.
"""
mutable struct FVWTileRun
    fp::FVWPatch
    m::WTTileMap
    me::Int
    pids::Vector{Int}
    hin::Vector{Tuple{Int,UnitRange{Int},UnitRange{Int}}}
    hst::Vector{Tuple{Int,UnitRange{Int},UnitRange{Int}}}
    epl::Vector{NTuple{3,Int}}
    ownrows::UnitRange{Int}       # extended-buffer rows of the own columns
    nsub::Int
    bytes::Int                    # bytes this worker pulled from OTHER processes (its halos, flags)
end

# the patch-level settings a tile needs (from the master's FVWPatch)
function fvw_tile_config(fp::FVWPatch)
    w = fp.work
    return (; ref = fp.ref, nmom = fp.nmom, slots = fp.slots, names = fp.names, wcol = fp.wcol,
            ecol = fp.ecol, kDim = fp.kDim, fams = [f.moments for f in w.families],
            recon = w.reconstruction, lim = w.dg_limiter, rat = w.ratio_recon,
            diffuse = fp.diffuse, dcol = fp.dcol, floor = fp.floor, floored = fp.floored,
            ismass = fp.ismass, substeps = fp.substeps, substeps_max = fp.substeps_max,
            substeps_target = fp.substeps_target, naux = size(fp.sh.aux, 2),
            ncap = size(fp.sh.cap, 2), nout = size(fp.sh.out, 2), grid = w.grid, ecar = fp.ecar)
end

# an FVWPatch on an extended tile grid (the constructor call of `fvw_patch`, single patch, no
# horizontal mixing): every per-column kernel then runs on it unchanged
function _fvw_tile_patch(cfg, g::WTGrid)
    kDim = cfg.kDim; nmom = cfg.nmom; iDim = g.ncol
    work = WTWork(g, nmom, [WTFamily(f) for f in cfg.fams]; reconstruction = cfg.recon,
                  dg_limiter = cfg.lim, ratio_reconstruction = cfg.rat,
                  vertical_diffusion = cfg.diffuse)
    npts = kDim * iDim
    sh = FVWShared(zeros(npts, nmom), zeros(npts, nmom), zeros(npts, cfg.naux),
                   zeros(npts, cfg.ncap), zeros(npts, cfg.nout))
    U = [zeros(kDim, iDim) for _ in 1:nmom]
    W = Union{Nothing,Matrix{Float64}}[cfg.wcol[m] > 0 ? zeros(kDim, iDim) : nothing for m in 1:nmom]
    sub_acc = cfg.substeps == 1 ? Matrix{Float64}[] : [zeros(size(F)) for F in work.Fsed]
    return FVWPatch(sh, copy(cfg.ref), work, nmom, copy(cfg.slots), copy(cfg.names), copy(cfg.wcol),
                    copy(cfg.ecol), kDim, iDim, U, W, zeros(kDim, iDim), zeros(kDim, iDim),
                    false, 0.0, 0.0, 0.0, 0, 0.0, 0, zeros(nmom), 0, 0.0, zeros(Int, nmom), zeros(nmom), NaN, NaN, 0.0,
                    zeros(kDim + 1, iDim), Threads.nthreads() > 1,
                    zeros(Int, nmom, iDim), zeros(nmom, iDim), zeros(Int, nmom, iDim),
                    zeros(nmom, iDim), zeros(iDim), zeros(Int, iDim),
                    cfg.diffuse, cfg.diffuse ? zeros(kDim, iDim) : zeros(0, 0), copy(cfg.dcol),
                    cfg.floor, copy(cfg.floored), copy(cfg.ismass),
                    0.0, 0.0, 0, 0, zeros(Int, nmom), zeros(iDim), zeros(Int, nmom, iDim),
                    zeros(Int, iDim), g.threeD ? zeros(kDim, iDim) : zeros(0, 0),
                    cfg.substeps, cfg.substeps_max, cfg.substeps_target, sub_acc, 0, 0,
                    nothing, zeros(0, 0), 0, iDim, nothing, copy(cfg.ecar))
end

"""
    xtf_build(cfg, maps, pids, me) -> nothing

ON A WORKER: its `FVWTileRun` as the Main global `fvw_tile` (tile `me` of `maps`, the workers
`pids` in tile order).
"""
function xtf_build(cfg, maps::Vector{WTTileMap}, pids::Vector{Int}, me::Int)
    m = maps[me]
    g = wt_tile_grid(cfg.grid, m)
    fp = _fvw_tile_patch(cfg, g)
    hin = wt_halo_plan(maps, WT_TILE_HALO).recv[me]
    hst = wt_halo_plan(maps, WT_TILE_STAGE_HALO).recv[me]
    epl = wt_element_plan(maps)[me]
    oc = _wt_tile_owncols(m)
    rows = ((first(oc) - 1) * cfg.kDim + 1):(last(oc) * cfg.kDim)
    Core.eval(Main, :(fvw_tile = $(FVWTileRun(fp, m, me, pids, hin, hst, epl, rows, 1, 0))))
    return nothing
end

_xtf() = Main.fvw_tile::FVWTileRun

# The values a neighbour pulls: its own local columns `cols` of the phase-A publications (read
# from its WINDOW, which phase A completed before any pull), or columns of a stage array.
function xtf_get_rows(cols::UnitRange{Int})
    tr = _xtf(); win = Main.fvw_shared; kD = tr.fp.kDim
    o = first(_wt_tile_owncols(tr.m))
    rows = ((first(cols) - o) * kD + 1):((last(cols) - o + 1) * kD)
    return (win.post[rows, :], win.aux[rows, :], win.cap[rows, :])
end
function xtf_get_cols(which::Symbol, cols::UnitRange{Int})
    tr = _xtf()
    A = which === :U ? tr.fp.U : tr.fp.work.u1
    return [a[:, cols] for a in A]
end
function xtf_get_eflags(lead::Int, se::Int)
    tr = _xtf()
    th = tr.fp.work.theta[lead]
    ncy = _wt_dg_ncy(tr.fp.work.grid)
    return th[:, ((se - 1) * ncy + 1):(se * ncy)]
end

"WORKER: the own rows of the input buffers from its window, then the 9-column halo from its neighbours."
function xtf_inputs!()
    tr = _xtf(); sh = tr.fp.sh; win = Main.fvw_shared
    r = tr.ownrows
    copyto!(view(sh.post, r, :), win.post); copyto!(view(sh.aux, r, :), win.aux)
    copyto!(view(sh.cap, r, :), win.cap)
    kD = tr.fp.kDim
    futs = [(remotecall(xtf_get_rows, tr.pids[st], sc), dc) for (st, sc, dc) in tr.hin]
    for (f, dc) in futs
        p, a, c = fetch(f)
        f.where == myid() || (tr.bytes += sizeof(p) + sizeof(a) + sizeof(c))
        dr = ((first(dc) - 1) * kD + 1):(last(dc) * kD)
        copyto!(view(sh.post, dr, :), p); copyto!(view(sh.aux, dr, :), a); copyto!(view(sh.cap, dr, :), c)
    end
    return nothing
end

"WORKER: the 6-column halo of a stage array (`:U` the moments, `:u1` the stage store) from its neighbours."
function xtf_halo!(which::Symbol)
    tr = _xtf()
    A = which === :U ? tr.fp.U : tr.fp.work.u1
    futs = [(remotecall(xtf_get_cols, tr.pids[st], which, sc), dc) for (st, sc, dc) in tr.hst]
    for (f, dc) in futs
        vals = fetch(f)
        f.where == myid() || (tr.bytes += sum(sizeof, vals))
        for (a, v) in zip(A, vals)
            copyto!(view(a, :, dc), v)
        end
    end
    return nothing
end

"WORKER: the DG edge-element flags of family lead `lead` from its neighbours."
function xtf_eflags!(lead::Int)
    tr = _xtf()
    th = tr.fp.work.theta[lead]
    ncy = _wt_dg_ncy(tr.fp.work.grid)
    for (st, se, de) in tr.epl
        v = remotecall_fetch(xtf_get_eflags, tr.pids[st], lead, se)
        tr.pids[st] == myid() || (tr.bytes += sizeof(v))
        copyto!(view(th, :, ((de - 1) * ncy + 1):(de * ncy)), v)
    end
    return nothing
end

"""
    xtf_load!() -> (cn, cm, off, Rg, Mt)

WORKER, step start (`fvw_transport!` to the closure's sums): the step's inputs on every local
column, the first guess, the closure's column sums. Returns the own columns' post-physics
negative census and refit offsets, and the sums.
"""
function xtf_load!()
    tr = _xtf(); fp = tr.fp; work = fp.work
    kD = fp.kDim; iD = fp.iDim; thr = fp.threaded
    _wt_par!(_fvw_k_load!, work, iD, thr, fp)
    _fvw_first_guess!(work, fp, thr)
    oc = _wt_tile_owncols(tr.m)
    R(v) = reshape(v, kD, iD)
    rd0 = R(view(fp.sh.aux, :, FVW_RD0)); rd1 = R(view(fp.sh.aux, :, FVW_RD1))
    ra = fp.started ? fp.rhod_prev : rd0
    copyto!(fp.tmp, ra)
    Rg, Mt = wt_tile_closure_sums!(work, tr.m, fp.tmp, rd1)
    return (; cn = fp.cn[:, oc], cm = fp.cm[:, oc], off = fp.cc[oc], Rg, Mt)
end

"WORKER: the closure's column rates and first-guess column fluxes of the own columns/faces."
function xtf_rates!(dt::Float64, ε::Float64)
    tr = _xtf(); fp = tr.fp
    rd1 = reshape(view(fp.sh.aux, :, FVW_RD1), fp.kDim, fp.iDim)
    return wt_tile_closure_rates!(fp.work, tr.m, rd1, dt, ε)
end

"""
    xtf_apply!(colU, colU0, colV, colV0, dt, ε, auto) -> c

WORKER: the patch column fluxes (local layout) spread and swept; under `:auto` sub-stepping the
own columns' whole-step Courant number (`_fvw_nsub`'s measure), else 0.
"""
function xtf_apply!(colU, colU0, colV, colV0, dt::Float64, ε::Float64, auto::Bool)
    tr = _xtf(); fp = tr.fp; work = fp.work
    rd1 = reshape(view(fp.sh.aux, :, FVW_RD1), fp.kDim, fp.iDim)
    wt_tile_closure_apply!(work, tr.m, colU, colU0, colV, colV0, rd1, dt, ε)
    auto || return 0.0
    _wt_par!(_wt_ph_rhoend!, work, work.grid.ncol, fp.threaded, dt)
    return _wt_tile_courant(work, tr.m, fp.W, dt, fp.threaded)
end

"WORKER: a (sub-)step's start (`wt_tile_prepare!`): the own Courant number."
xtf_prepare!(h::Float64) = (tr = _xtf(); wt_tile_prepare!(tr.fp.work, tr.m, tr.fp.U, tr.fp.W, h;
                                                         threaded = tr.fp.threaded))

# the stage's input and dry density
function _xtf_stage_io(tr::FVWTileRun, stage::Int)
    w = tr.fp.work
    return stage == 1 ? tr.fp.U : w.u1, stage == 1 ? w.rhod_a : stage == 2 ? w.rhod_end : w.rhod_s
end

"WORKER: one FV stage (`_wt_stage_grid!` on the extended grid); stage 3 forms the mean density first."
function xtf_stage_fv!(stage::Int, h::Float64)
    tr = _xtf(); w = tr.fp.work
    stage == 3 && _wt_par!(_wt_ph_rhomean!, w, w.grid.ncol, tr.fp.threaded)
    Uin, rh = _xtf_stage_io(tr, stage)
    _wt_stage_grid!(w, Uin, rh, tr.fp.W, tr.fp.U, stage, h, tr.fp.threaded)
    return nothing
end

"WORKER: a DG stage up to the a posteriori sweeps, every family."
function xtf_stage_dg_pre!(stage::Int)
    tr = _xtf(); w = tr.fp.work
    stage == 3 && _wt_par!(_wt_ph_rhomean!, w, w.grid.ncol, tr.fp.threaded)
    Uin, rh = _xtf_stage_io(tr, stage)
    fams = w.families
    # by family, threaded as `_wt_stage_all!` threads the patch's DG stage (families share only
    # read-only inputs; each family's arithmetic is the same at any split)
    if tr.fp.threaded
        Threads.@threads :static for f in eachindex(fams)
            _wt_tile_dg_pre!(w, fams[f], Uin, rh, tr.fp.W)
        end
    else
        for fam in fams
            _wt_tile_dg_pre!(w, fam, Uin, rh, tr.fp.W)
        end
    end
    return nothing
end

"""
    xtf_sweep!(stage, h, fis, inplace) -> BitVector

WORKER: one a posteriori sweep of the families `fis` (indices) over the own elements, after taking
the neighbours' edge flags; per family, whether a flag falls. The falls are decided only
(`xtf_fall!` applies them once every tile has decided, so no tile reads a flag of this sweep);
`inplace` applies them at once (`WT_DG_SWEEP_IN_PLACE`: the tiles must then run one by one).
"""
function xtf_sweep!(stage::Int, h::Float64, fis::Vector{Int}, inplace::Bool)
    tr = _xtf(); w = tr.fp.work
    Uin, _ = _xtf_stage_io(tr, stage)
    ce = _wt_tile_owneles(tr.m)
    ch = falses(length(fis))
    for (n, f) in enumerate(fis)
        fam = w.families[f]
        lead = fam.moments[1]
        xtf_eflags!(lead)
        ch[n] = _wt_dg_sweep!(w, fam, Uin, h, ce, inplace ? w.theta[lead] : w.thetan[lead])
    end
    return ch
end

"WORKER: apply the falls `xtf_sweep!` decided for the families `fis`."
function xtf_fall!(fis::Vector{Int})
    tr = _xtf(); w = tr.fp.work
    ce = _wt_tile_owneles(tr.m)
    foreach(f -> _wt_dg_fall!(w, w.families[f], ce), fis)
    return nothing
end

"WORKER: a DG stage after the sweeps: the final edge flags, the blended ledgers, the update."
function xtf_stage_dg_post!(stage::Int, h::Float64)
    tr = _xtf(); w = tr.fp.work
    Uin, _ = _xtf_stage_io(tr, stage)
    mood = !(w.dg_limiter === :zhangshu || w.dg_limiter === :none)
    ce = _wt_tile_owneles(tr.m)
    fams = w.families
    # the final edge flags first (remote reads), then the families threaded
    mood && foreach(fam -> xtf_eflags!(fam.moments[1]), fams)
    if tr.fp.threaded
        Threads.@threads :static for f in eachindex(fams)
            _wt_tile_dg_post!(w, fams[f], Uin, tr.fp.W, h, ce)
            _wt_tile_family_update!(w, fams[f], tr.fp.U, stage, h)
        end
    else
        for fam in fams
            _wt_tile_dg_post!(w, fam, Uin, tr.fp.W, h, ce)
            _wt_tile_family_update!(w, fam, tr.fp.U, stage, h)
        end
    end
    return nothing
end

"WORKER: the end of sub-step `j` of `nsub` (`_fvw_substeps!`'s accumulator and density carry)."
function xtf_substep_end!(j::Int, nsub::Int)
    tr = _xtf(); fp = tr.fp; work = fp.work
    nsub == 1 && return nothing
    acc = fp.sub_acc
    for m in eachindex(acc)
        j == 1 ? copyto!(acc[m], work.Fsed[m]) : (acc[m] .+= work.Fsed[m])
    end
    j < nsub && copyto!(work.rhod_a, work.rhod_end)
    if j == nsub
        for m in eachindex(acc)
            work.Fsed[m] .= acc[m] ./ nsub
        end
    end
    return nothing
end

"""
    xtf_finish!(dt) -> census

WORKER, after the SSP-RK3 step(s): the vertical diffusion, the trace floor, the store (the new
state and the E_t/surface increments of the own columns into its window), the next step's
previous density. Returns the own columns' census values.
"""
function xtf_finish!(dt::Float64)
    tr = _xtf(); fp = tr.fp; work = fp.work
    kD = fp.kDim; iD = fp.iDim; thr = fp.threaded
    oc = _wt_tile_owncols(tr.m)
    rd1 = reshape(view(fp.sh.aux, :, FVW_RD1), kD, iD)
    fp.diffuse && wt_vertical_diffusion!(fp.U, work, fp.K, dt; threaded = thr)
    fl = nothing
    if fp.floor
        _wt_par!(_fvw_k_floor!, work, iD, thr, fp, rd1)
        fl = (fp.fl_cm[oc], fp.fl_cn[:, oc], fp.fl_cneg[oc])
    end
    _wt_par!(_fvw_k_store!, work, iD, thr, fp, dt)
    win = Main.fvw_shared
    copyto!(win.state, view(fp.sh.state, tr.ownrows, :))
    copyto!(win.out, view(fp.sh.out, tr.ownrows, :))
    copyto!(fp.rhod_prev, rd1)
    fp.started = true
    sed = [fp.ecol[m] == 0 ? Float64[] : work.Fsed[m][1, oc] for m in 1:fp.nmom]
    return (; fl, cn = fp.cn[:, oc], cn2 = fp.cn2[:, oc], cm2 = fp.cm2[:, oc], cc = fp.cc[oc], sed)
end

"WORKER: the flat water total of moment `m`'s post-physics state over the own columns, continuing `s`."
function xtf_total_chain(m::Int, s::Float64)
    tr = _xtf(); fp = tr.fp; g = fp.work.grid
    u = reshape(view(fp.sh.post, :, m), fp.kDim, fp.iDim)
    @inbounds for c in _wt_tile_owncols(tr.m), k in 1:g.nz
        s += _wt_vol(g, k, c) * u[k, c]
    end
    return s
end

"WORKER: the P1 diagnostic's sums (`fvw_transport!`, every 400 steps) over the own columns, continuing (num, den)."
function xtf_p1_chain(num::Float64, den::Float64)
    tr = _xtf(); fp = tr.fp; work = fp.work
    kD = fp.kDim; iD = fp.iDim
    R(v) = reshape(v, kD, iD)
    rd0 = R(view(fp.sh.aux, :, FVW_RD0)); rd1 = R(view(fp.sh.aux, :, FVW_RD1))
    w0 = R(view(fp.sh.aux, :, FVW_W0)); w1 = R(view(fp.sh.aux, :, FVW_W1))
    tmp = fp.tmp
    @inbounds for i in 1:iD, k in 1:kD
        tmp[k, i] = 0.5 * (rd0[k, i] * w0[k, i] + rd1[k, i] * w1[k, i])
    end
    Fw = fp.gzw
    wt_face_values_z!(Fw, tmp, work.grid)
    @inbounds for i in _wt_tile_owncols(tr.m), f in 2:kD
        num += (work.Gz[f, i] - Fw[f, i])^2; den += Fw[f, i]^2
    end
    return num, den
end

"""
WORKER: its DG fallback census (counts since the run started) and the fallback map of its own x
elements (patch x element indices alongside).
"""
function xtf_get_dg()
    tr = _xtf(); w = tr.fp.work
    w.reconstruction === :dg || return nothing
    ncy = _wt_dg_ncy(w.grid)
    ce = _wt_tile_owneles(tr.m)
    gce = [(tr.m.gidx[WT_NQ * c] - 1) ÷ WT_NQ + 1 for c in ce]
    maps = [mp[:, ((first(ce) - 1) * ncy + 1):(last(ce) * ncy)] for mp in w.dg_map]
    return (copy(w.dg_fallback), copy(w.dg_cells), gce, maps)
end

"WORKER: the bytes it pulled from other processes so far."
xtf_bytes() = _xtf().bytes

"WORKER: clear its DG fallback map (the FV checkpoint wrote and cleared the patch's)."
xtf_clear_dg_map!() = (foreach(m -> fill!(m, 0.0), _xtf().fp.work.dg_map); nothing)

"WORKER: the own columns' previous dry density (a restart checkpoint) / its extended columns (a restore)."
xtf_get_rhod_prev() = (tr = _xtf(); tr.fp.rhod_prev[:, _wt_tile_owncols(tr.m)])
function xtf_set_rhod_prev!(v::AbstractMatrix, started::Bool)
    tr = _xtf()
    copyto!(tr.fp.rhod_prev, v)
    tr.fp.started = started
    return nothing
end

# ── LOOP MASTER ───────────────────────────────────────────────────────────────────────────

"""
    FVWTiles

The loop master's record of the tiled FV step: the workers in tile order, their maps, the
patch-column ranges they own (for the gathers), and the DG fallback census the run started from
(the restart's; zero on a fresh start), which the tiles' own counts are added to.
"""
struct FVWTiles
    pids::Vector{Int}
    maps::Vector{WTTileMap}
    cols::Vector{UnitRange{Int}}
    steps::Base.RefValue{Int}
    bytes_master::Base.RefValue{Int}    # closure scalars and census values to/from the loop master
    dg_fallback0::Vector{Int}           # the census at the run's start (`fvw_tiles_restore!`)
    dg_cells0::Vector{Int}
end

"""
    fvw_tiles_setup(fvw, workerids, rowstarts) -> FVWTiles

The tiles of the patch FV problem `fvw` on the workers (in their x order), each worker's tile
built from its window (`rowstarts`, the FV windows of `spectral_transport_fv_setup!`).
"""
function fvw_tiles_setup(fvw::FVWPatch, workerids::Vector{Int}, rowstarts::Vector{Int})
    g = fvw.work.grid
    kD = fvw.kDim; ny = g.ny
    ord = sortperm(rowstarts)
    pids = workerids[ord]
    starts = rowstarts[ord]
    nrows = [get_val_from(w, :(size(fvw_shared.state, 1))) for w in pids]
    maps = WTTileMap[]; cols = UnitRange{Int}[]
    for (s, n) in zip(starts, nrows)
        c1 = (s - 1) ÷ kD + 1; c2 = c1 + n ÷ kD - 1
        a = (c1 - 1) ÷ ny + 1; b = c2 ÷ ny
        push!(maps, wt_tile_map(a, b, g.nx, ny, g.nz, g.ax.periodic))
        push!(cols, c1:c2)
    end
    cfg = fvw_tile_config(fvw)
    map(wait, [remotecall(xtf_build, w, cfg, maps, pids, t) for (t, w) in enumerate(pids)])
    return FVWTiles(pids, maps, cols, Ref(0), Ref(0),
                    zero(fvw.work.dg_fallback), zero(fvw.work.dg_cells))
end

_xtf_all(ft::FVWTiles, f, args...) = [remotecall(f, w, args...) for w in ft.pids]
_xtf_wait(futs) = map(fetch, futs)

"""
    fvw_tiles_transport!(ft, fp, dt)

LOOP MASTER: `fvw_transport!` of the patch run as its tiles (see the file header). `fp` (the
patch problem) keeps the census, the counters and the step flags; its arrays are not touched.
"""
function fvw_tiles_transport!(ft::FVWTiles, fp::FVWPatch, dt::Float64)
    t0 = time_ns()
    g = fp.work.grid
    nt = length(ft.pids)
    _xtf_wait(_xtf_all(ft, xtf_inputs!))
    lo = _xtf_wait(_xtf_all(ft, xtf_load!))
    # the post-physics negative census and the refit offset (fvw_transport!'s loops)
    @inbounds for m in 1:fp.nmom
        nn = 0; mn = 0.0
        for t in 1:nt, i in axes(lo[t].cn, 2)
            nn += lo[t].cn[m, i]; mn = min(mn, lo[t].cm[m, i])
        end
        if nn > 0
            fp.phys_neg_pts += nn
            fp.phys_neg_min[m] = min(fp.phys_neg_min[m], mn)
        end
    end
    fp.started && (fp.refit_offset_max = max(fp.refit_offset_max, maximum(maximum(l.off) for l in lo)))
    # the closure
    ε = wt_closure_eps(g, reduce(vcat, [l.Rg for l in lo]), reduce(vcat, [l.Mt for l in lo]), dt)
    rt = _xtf_wait(_xtf_all(ft, xtf_rates!, dt, ε))
    colU, colV = wt_closure_sweep!(fp.work, reduce(vcat, [first(r) for r in rt]),
                                   reduce(vcat, [getindex(r, 2) for r in rt]),
                                   reduce(vcat, [last(r) for r in rt]))
    auto = fp.substeps == 0
    cs = _xtf_wait([remotecall(xtf_apply!, w, wt_tile_colfx(colU, ft.maps[t]),
                               wt_tile_colfx(fp.work.colU0, ft.maps[t]),
                               g.threeD ? wt_tile_colfy(colV, ft.maps[t]) : Float64[],
                               g.threeD ? wt_tile_colfy(fp.work.colV0, ft.maps[t]) : Float64[],
                               dt, ε, auto) for (t, w) in enumerate(ft.pids)])
    # the sub-step count (`_fvw_nsub`)
    nsub = fp.substeps == 1 ? 1 : _xtf_nsub!(fp, dt, maximum(cs))
    h = dt / nsub
    c = 0.0
    dg = fp.work.reconstruction === :dg
    mood = dg && !(fp.work.dg_limiter === :none)
    nf = length(fp.work.families)
    for j in 1:nsub
        cj = maximum(_xtf_wait(_xtf_all(ft, xtf_prepare!, h)))
        cj <= 0.5 || error("water transport: outflow Courant number $(cj) exceeds 0.5; " *
                           "the step is outside the positivity bound (reduce ts)")
        c = max(c, cj)
        for stage in 1:3
            if !dg
                _xtf_wait(_xtf_all(ft, xtf_stage_fv!, stage, h))
            else
                _xtf_wait(_xtf_all(ft, xtf_stage_dg_pre!, stage))
                if mood
                    # the a posteriori sweeps, until no tile drops a flag of a family (each
                    # family stops at its own fixed point): all tiles decide, then all apply
                    live = collect(1:nf)
                    inplace = WT_DG_SWEEP_IN_PLACE[]
                    while !isempty(live)
                        ch = falses(length(live))
                        if inplace      # the superseded sweep: one tile after another in x order
                            for w in ft.pids
                                ch .|= remotecall_fetch(xtf_sweep!, w, stage, h, live, true)
                            end
                        else
                            for c in _xtf_wait(_xtf_all(ft, xtf_sweep!, stage, h, live, false))
                                ch .|= c
                            end
                        end
                        live = live[ch]
                        (inplace || isempty(live)) || _xtf_wait(_xtf_all(ft, xtf_fall!, live))
                    end
                end
                _xtf_wait(_xtf_all(ft, xtf_stage_dg_post!, stage, h))
            end
            _xtf_wait(_xtf_all(ft, xtf_halo!, stage < 3 ? :u1 : :U))
        end
        _xtf_wait(_xtf_all(ft, xtf_substep_end!, j, nsub))
    end
    fs = _xtf_wait(_xtf_all(ft, xtf_finish!, dt))
    # the trace floor's census (`_fvw_step_core!`), in patch column order
    fp.floor_mass_step = 0.0
    if fp.floor
        ms = 0.0
        @inbounds for t in 1:nt
            fcm, fcn, fcneg = fs[t].fl
            for i in eachindex(fcm)
                ms += fcm[i]
                fp.floor_neg_pts += fcneg[i]
                for f in fp.work.families
                    l = f.moments[1]
                    n = fcn[l, i]
                    fp.floor_pts += n
                    fp.floor_fam_pts[l] += n
                end
            end
        end
        fp.floor_mass_step = ms
        fp.floor_mass += ms
    end
    fp.started = true
    @inbounds for m in 1:fp.nmom
        nneg = 0; mneg = 0.0
        for t in 1:nt, i in axes(fs[t].cn, 2)
            fp.trans_new_neg += fs[t].cn[m, i]
            nneg += fs[t].cn2[m, i]; mneg += fs[t].cm2[m, i]
        end
        fp.carried_neg_pts[m] = nneg; fp.carried_neg[m] = mneg
    end
    @inbounds for m in 1:fp.nmom
        fp.ecol[m] == 0 && continue
        for t in 1:nt
            F1 = fs[t].sed[m]
            for (n, i) in enumerate(ft.cols[t])
                fp.sfc_mass += dt * _wt_colw(g, i) * F1[n]
            end
        end
    end
    if isnan(fp.water0)
        w0 = 0.0
        for m in 1:fp.nmom
            _fvw_is_mass(fp.names[m]) || continue
            s = 0.0
            for w in ft.pids
                s = remotecall_fetch(xtf_total_chain, w, m, s)
            end
            w0 += s
        end
        fp.water0 = w0
    end
    wn = 0.0
    @inbounds for t in 1:nt, x in fs[t].cc
        wn += x
    end
    fp.water = wn
    if fp.steps % 400 == 0
        num = 0.0; den = 0.0
        for w in ft.pids
            num, den = remotecall_fetch(xtf_p1_chain, w, num, den)
        end
        den > 0.0 && (fp.gz_rel_max = max(fp.gz_rel_max, sqrt(num / den)))
    end
    fp.eps_max = max(fp.eps_max, abs(ε))
    fp.courant_max = max(fp.courant_max, c)
    fp.steps += 1
    fp.seconds += (time_ns() - t0) * 1e-9
    # the traffic through the loop master (other processes' results and what it sent them)
    me = myid()
    for (t, w) in enumerate(ft.pids)
        w == me && continue
        ft.bytes_master[] += sum(x -> x isa AbstractArray ? sizeof(x) : 8, lo[t]) +
                             sum(x -> x isa AbstractArray ? sizeof(x) : 8, rt[t]) +
                             8 * (length(wt_tile_colfx(colU, ft.maps[t])) * 2) +
                             sizeof(fs[t].cn) + sizeof(fs[t].cn2) + sizeof(fs[t].cm2) +
                             sizeof(fs[t].cc) + sum(sizeof, fs[t].sed) +
                             (fs[t].fl === nothing ? 0 : sum(sizeof, fs[t].fl))
    end
    ft.steps[] += 1
    return nothing
end

"One log line: the tiled FV step's traffic per step (the halo bytes every worker pulled, summed)."
function fvw_tiles_summary(ft::FVWTiles)
    n = max(ft.steps[], 1)
    hb = sum(remotecall_fetch(xtf_bytes, w) for w in ft.pids)
    mb(b) = round(b / n / 2^20; digits = 2)
    return "FV water tiles: $(ft.steps[]) steps; per step $(mb(hb)) MiB of halos and fallback " *
           "flags pulled between workers (all workers), $(mb(ft.bytes_master[])) MiB closure " *
           "scalars and census values through the loop master"
end

# `_fvw_nsub` from the patch's whole-step Courant number `c` (the max over the tiles)
function _xtf_nsub!(fp::FVWPatch, dt::Float64, c::Float64)
    m = fp.substeps
    if m == 0
        tgt = fp.substeps_target
        if !(c <= tgt)
            m = isfinite(c) ? max(2, ceil(Int, min(c / tgt, 1.0e9))) : typemax(Int)
            while isfinite(c) && c / m > tgt
                m += 1
            end
            m > fp.substeps_max &&
                error("water transport: outflow Courant number $(c) of the step (ts = $(dt) s) " *
                      "needs m = $(isfinite(c) ? m : "∞") transport sub-steps for the sub-step " *
                      "target $(tgt), more than numerics.wt_substeps_max = $(fp.substeps_max); " *
                      "the step is outside the positivity bound (reduce ts or raise wt_substeps_max)")
        else
            m = 1
        end
    end
    if m != fp.nsub_last
        println("Scythe: FV water transport: $(m) sub-step(s) per model step" *
                (fp.substeps == 0 ? " (auto, step $(fp.steps + 1))" : ""))
        fp.nsub_last = m
    end
    fp.nsub_peak = max(fp.nsub_peak, m)
    return m
end

"LOOP MASTER: the patch's carried FV state (and previous dry density) from the tiles' windows (output, restart steps)."
function fvw_tiles_gather!(ft::FVWTiles, fp::FVWPatch, xt; rhod_prev::Bool = false)
    spectral_transport_fv_pull!(xt, fp, (:state,))
    # the DG fallback census: the tiles' counts (integers, since the run started) summed onto
    # the totals the run started from, their maps placed
    dgs = _xtf_wait(_xtf_all(ft, xtf_get_dg))
    if dgs[1] !== nothing
        w = fp.work
        ncy = _wt_dg_ncy(w.grid)
        copyto!(w.dg_fallback, ft.dg_fallback0); copyto!(w.dg_cells, ft.dg_cells0)
        for (fb, nc, gce, mps) in dgs
            w.dg_fallback .+= fb; w.dg_cells .+= nc
            for (m, mp) in enumerate(mps)
                isempty(w.dg_map[m]) && continue
                for (n, gc) in enumerate(gce)
                    copyto!(view(w.dg_map[m], :, ((gc - 1) * ncy + 1):(gc * ncy)),
                            view(mp, :, ((n - 1) * ncy + 1):(n * ncy)))
                end
            end
        end
    end
    if rhod_prev
        vals = _xtf_wait(_xtf_all(ft, xtf_get_rhod_prev))
        for (t, v) in enumerate(vals)
            copyto!(view(fp.rhod_prev, :, ft.cols[t]), v)
        end
    end
    return nothing
end

"LOOP MASTER: after the FV checkpoint cleared the patch's DG fallback map, the tiles' too."
fvw_tiles_clear_dg_map!(ft::FVWTiles) = (_xtf_wait(_xtf_all(ft, xtf_clear_dg_map!)); nothing)

"""
LOOP MASTER, before the first step: every tile's previous dry density (its extended columns) from
the patch's (a restart's restore), and the patch's DG fallback census as the start of this run's.
"""
function fvw_tiles_restore!(ft::FVWTiles, fp::FVWPatch)
    copyto!(ft.dg_fallback0, fp.work.dg_fallback); copyto!(ft.dg_cells0, fp.work.dg_cells)
    map(wait, [remotecall(xtf_set_rhod_prev!, w,
                          wt_tile_cols!(zeros(fp.kDim, length(ft.maps[t].gidx) * ft.maps[t].ny),
                                        fp.rhod_prev, ft.maps[t]), fp.started)
               for (t, w) in enumerate(ft.pids)])
    return nothing
end
