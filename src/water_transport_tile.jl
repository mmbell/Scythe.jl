# Tile-local FV/DG water transport on the tensor grids (the x-z slice and the 3-D box) under
# the remote spectral transport (src/spectral_transport.jl): every tile worker transports its own
# x range of sub-columns on an EXTENDED grid (its range plus `WT_TILE_HALO` sub-columns on each
# side that a wall does not cut), the halo refreshed from the neighbouring tiles at every stage,
# so the patch-level FV arrays never cross the network. Bitwise the patch-level transport
# (`fvw_transport!`) for the same tiling: every owned sub-cell is formed by the identical
# expressions from identical inputs.
#
# WHAT MAKES IT BITWISE
#   * GEOMETRY. The extended grid's x axis is SLICED from the patch axis (`wt_axis_slice`): the
#     same widths, volumes and face factors, and the centroid gaps and donor offsets the
#     reconstruction uses (`WTAxis.dm/dp/dof/dob`), formed once on the patch axis -- across a
#     periodic seam too, where an unwrapped coordinate could not reproduce the rounding of
#     `x_i - x_n + L`.
#   * HALO. `WT_TILE_HALO` = 9 sub-columns (3 DG elements). A stage update of an owned sub-cell c
#     reads q, r of c-3..c+3 (PLM slope -> face flux -> ratio limiter of the donor -> final flux);
#     DG adds the neighbour element's interior sub-face fluxes, whose element-face flux reads the
#     element beyond (so the stage input is refreshed on 6 sub-columns, two elements); the stage
#     dry density of those reads the closure's fluxes on both faces of the outermost refreshed
#     column, i.e. one more column of inputs (9 keeps the grid whole elements). The run on workers
#     sends less, field by field: `fvw_halo_widths` (src/water_transport_tile_run.jl).
#   * THE DG FALLBACK. A sweep of the a posteriori test decides every element from the flags of
#     the previous iterate (`_wt_dg_sweep!`), so the tiles need no order: each takes its
#     neighbours' edge flags, all decide (concurrently on the workers), all apply their falls,
#     and the sweeps end when no tile dropped a flag. (Under the internal switch
#     `WT_DG_SWEEP_IN_PLACE` the superseded order-dependent sweep is reproduced instead: the
#     tiles one after another in x order, each first taking its neighbours' CURRENT flags.)
#   * THE SUB-CELL BLEND (`dg_limiter = :subcell`) has no sweep: each tile forms the factors of its
#     halo element from the stage halo it already holds; no flag and no factor is exchanged.
#   * REDUCTIONS. Courant numbers (maxima) per tile; every float sum is formed on the loop master
#     over per-column values in patch column order, never as tile partial sums.

"""
The x sub-columns of halo on each side of a transport tile (three DG elements).
"""
const WT_TILE_HALO = 3 * WT_NQ

"""
The sub-columns of each tile's stage input refreshed from the neighbours after every stage (two
DG elements: the outer element of the halo is only an input to the closure's dry density).
"""
const WT_TILE_STAGE_HALO = 2 * WT_NQ

"""
    wt_axis_slice(ax, idx) -> WTAxis

The non-periodic axis of the sub-cells `idx` of `ax` (in order; a periodic `ax` may wrap):
every per-cell and per-face quantity copied from `ax`, so a kernel forms the identical value at
every sub-cell whose stencil lies inside `idx`.
"""
function wt_axis_slice(ax::WTAxis, idx::AbstractVector{Int})
    n = length(idx)
    faces = [p <= n ? idx[p] : idx[n] + 1 for p in 1:(n+1)]
    lf = isempty(ax.lf) ? zeros(0, 0) : ax.lf[:, faces]
    return WTAxis(n, ax.h[idx], ax.xf[faces], ax.xc[idx], ax.xg[idx], false, ax.L, ax.cylindrical,
                  ax.a[faces], ax.v[idx], lf, ax.dm[idx], ax.dp[idx], ax.dof[faces], ax.dob[faces])
end

"""
    WTTileMap

Where a transport tile sits in its patch: `gidx` the patch x sub-cells of its extended grid in
local order, `own` the local x sub-cells it owns, the patch x size `nxg`, `ny` (1 on the slice),
`nz`, and whether the patch axis is periodic.
"""
struct WTTileMap
    gidx::Vector{Int}
    own::UnitRange{Int}
    nxg::Int
    ny::Int
    nz::Int
    periodic::Bool
end

"""
    wt_tile_map(a, b, nxg, ny, nz, periodic; halo = WT_TILE_HALO) -> WTTileMap

The extended range of the tile owning patch x sub-cells `a:b` (whole spline cells).
"""
function wt_tile_map(a::Int, b::Int, nxg::Int, ny::Int, nz::Int, periodic::Bool;
                     halo::Int = WT_TILE_HALO)
    (mod(a - 1, WT_NQ) == 0 && mod(b, WT_NQ) == 0 && 1 <= a <= b <= nxg) ||
        throw(ArgumentError("wt_tile_map: $(a):$(b) is not a range of whole spline cells of 1:$(nxg)"))
    if periodic
        # (a patch narrower than the tile plus its halos wraps onto itself: a sub-cell may then
        # appear twice, the halo copy refreshed from its owner like any other)
        lo = a - halo; hi = b + halo
        gidx = [mod1(i, nxg) for i in lo:hi]
        own = (halo + 1):(halo + b - a + 1)
    else
        lo = max(1, a - halo); hi = min(nxg, b + halo)
        gidx = collect(lo:hi)
        own = (a - lo + 1):(b - lo + 1)
    end
    return WTTileMap(gidx, own, nxg, ny, nz, periodic)
end

# patch column of local column c of a tile (the layout of `WTGrid`: c = (i-1)·ny + j)
@inline function _wt_tile_gcol(m::WTTileMap, c::Int)
    i = (c - 1) ÷ m.ny + 1
    return (m.gidx[i] - 1) * m.ny + (c - (i - 1) * m.ny)
end
# patch x face of local x face f (row j), and patch y face of local slab i
@inline _wt_tile_gfx(m::WTTileMap, f::Int, j::Int) =
    ((f <= length(m.gidx) ? m.gidx[f] : m.gidx[end] + 1) - 1) * m.ny + j
@inline _wt_tile_gfy(m::WTTileMap, i::Int, f::Int) = (m.gidx[i] - 1) * (m.ny + 1) + f

"local columns of the owned sub-columns (contiguous)"
_wt_tile_owncols(m::WTTileMap) = ((first(m.own) - 1) * m.ny + 1):(last(m.own) * m.ny)

"""
    wt_tile_grid(g, m) -> WTGrid

The extended grid of tile `m` of the patch grid `g` (the slice or the box).
"""
function wt_tile_grid(g::WTGrid, m::WTTileMap)
    ax = wt_axis_slice(g.ax, m.gidx)
    return g.threeD ? WTGrid(ax, g.ay, g.az) : WTGrid(ax, g.az)
end

"""
    wt_tile_work(work, m) -> WTWork

A transport work space on tile `m`'s extended grid with the patch work's settings.
"""
function wt_tile_work(w::WTWork, m::WTTileMap)
    return WTWork(wt_tile_grid(w.grid, m), w.nmom, w.families; reconstruction = w.reconstruction,
                  dg_limiter = w.dg_limiter, ratio_reconstruction = w.ratio_recon,
                  vertical_diffusion = !isempty(w.Fdif))
end

# ── Copies between the patch layout and a tile's (tests, the loop master's gathers) ──────────

"Columns of a patch (nz', ncol) field into a tile's local layout."
function wt_tile_cols!(dst::AbstractMatrix, src::AbstractMatrix, m::WTTileMap)
    @inbounds for c in axes(dst, 2)
        gc = _wt_tile_gcol(m, c)
        for k in axes(dst, 1)
            dst[k, c] = src[k, gc]
        end
    end
    return dst
end

"x faces of a patch (nz, nfx) ledger into a tile's local layout."
function wt_tile_fx!(dst::AbstractMatrix, src::AbstractMatrix, m::WTTileMap)
    nfl = length(m.gidx) + 1
    @inbounds for f in 1:nfl, j in 1:m.ny
        lf = (f - 1) * m.ny + j
        gf = _wt_tile_gfx(m, f, j)
        for k in axes(dst, 1)
            dst[k, lf] = src[k, gf]
        end
    end
    return dst
end

"y faces of a patch (nz, nfy) ledger into a tile's local layout (the box)."
function wt_tile_fy!(dst::AbstractMatrix, src::AbstractMatrix, m::WTTileMap)
    nl = length(m.gidx)
    @inbounds for i in 1:nl, f in 1:(m.ny+1)
        lf = (i - 1) * (m.ny + 1) + f
        gf = _wt_tile_gfy(m, i, f)
        for k in axes(dst, 1)
            dst[k, lf] = src[k, gf]
        end
    end
    return dst
end

# ── The halo plan: which owned columns of which tile fill each halo column ──────────────────

"""
    WTHaloPlan

For each tile `t`, the halo columns it receives: `recv[t]` a list of `(src_tile, src_local_cols,
dst_local_cols)` (contiguous column runs of one source tile), restricted to the halo sub-columns
within `width` of the tile's own range.
"""
struct WTHaloPlan
    recv::Vector{Vector{Tuple{Int,UnitRange{Int},UnitRange{Int}}}}
end

function wt_halo_plan(maps::Vector{WTTileMap}, width::Int)
    owner = Dict{Int,Tuple{Int,Int}}()            # patch x sub-cell -> (tile, local x sub-cell)
    for (t, m) in enumerate(maps), il in m.own
        owner[m.gidx[il]] = (t, il)
    end
    recv = Vector{Vector{Tuple{Int,UnitRange{Int},UnitRange{Int}}}}(undef, length(maps))
    for (t, m) in enumerate(maps)
        lst = Tuple{Int,UnitRange{Int},UnitRange{Int}}[]
        a = first(m.own); b = last(m.own)
        for il in eachindex(m.gidx)
            (a <= il <= b) && continue
            (il < a - width || il > b + width) && continue
            st, sil = owner[m.gidx[il]]
            dcols = ((il - 1) * m.ny + 1):(il * m.ny)
            scols = ((sil - 1) * m.ny + 1):(sil * m.ny)
            pst, psc, pdc = isempty(lst) ? (0, 1:0, 1:0) : lst[end]
            if pst == st && last(pdc) + 1 == first(dcols) && last(psc) + 1 == first(scols)
                lst[end] = (st, first(psc):last(scols), first(pdc):last(dcols))
            else
                push!(lst, (st, scols, dcols))
            end
        end
        recv[t] = lst
    end
    return WTHaloPlan(recv)
end

"In process: refresh the halo of `arrs[t]` (per tile, a vector of per-moment matrices) from the owners."
function wt_halo_exchange!(arrs::Vector, plan::WTHaloPlan)
    for t in eachindex(arrs), (st, sc, dc) in plan.recv[t], m in eachindex(arrs[t])
        copyto!(view(arrs[t][m], :, dc), view(arrs[st][m], :, sc))
    end
    return nothing
end

# ── One SSP-RK3 step of a set of tiles (in process; the distributed driver runs the same
#    pieces on the workers) ──────────────────────────────────────────────────────────────────

"""
    wt_tile_prepare!(work, m, U, W, dt) -> courant

A tile's step start, as `wt_ssprk3!`'s: the end dry density on every local column, the
outflow Courant number of its OWNED columns (the patch's is the maximum over the tiles; a
non-positive dry density there is an error), the stage-0 copy.
"""
function wt_tile_prepare!(work::WTWork, m::WTTileMap, U, W, dt::Float64; threaded::Bool = false)
    g = work.grid
    (work.reconstruction === :dg && work.dg_limiter === :zhangshu) &&
        error("water transport: the :zhangshu DG limiter (a measurement option) is not built for " *
              "the tiled transport")
    _wt_par!(_wt_ph_rhoend!, work, g.ncol, threaded, dt)
    c = _wt_tile_courant(work, m, W, dt, threaded)
    _wt_par!(_wt_ph_copy0!, work, g.ncol, threaded, U)
    return c
end

# `wt_courant` on the tile's OWNED columns (the halo's end density is not formed exactly at the
# outermost column, and is no tile's to check)
function _wt_tile_courant(work::WTWork, m::WTTileMap, W, dt::Float64, threaded::Bool)
    oc = _wt_tile_owncols(m)
    fill!(work.red_c, 0.0); fill!(work.red_bad, 0)
    _wt_par!(_wt_ph_courant!, work, work.grid.ncol, threaded, W, dt, first(oc), last(oc))
    for c in eachindex(work.red_bad)
        b = work.red_bad[c]
        b == 0 && continue
        k = mod1(b, work.grid.nz); i = (b - 1) ÷ work.grid.nz + 1
        rd = min(work.rhod_a[k, i], work.rhod_end[k, i])
        error("water transport: non-positive dry density $(rd) at sub-cell ($(k), patch column " *
              "$(_wt_tile_gcol(m, i)))")
    end
    return maximum(work.red_c)
end

# ── DG: a tile's stage is the patch's (`_wt_stage_dg!`), split around the a posteriori sweeps ──
#
# `_wt_dg_pre!` and `_wt_dg_post!` on the extended grid. The sweeps couple the tiles inside a stage
# (`_wt_dg_flags`); the sub-cell blend does not: the 6-column stage halo already gives every tile the
# exact fluxes of the halo element next to its range, so each tile forms θ there itself and nothing
# more crosses the network. The fallback census counts the tile's OWN elements (the patch's is the
# sum over the tiles: integers).

# ── The tiled step in process (the tests; the distributed driver runs the same pieces) ──────

"""
    WTTileSet

A patch's transport tiles in x order: their work spaces, maps, the stage-halo plan and the DG
element plan (`eplan[t]`: per halo element column of tile t within one element of its own
range, `(src_tile, src_local_element, dst_local_element)`).
"""
struct WTTileSet
    works::Vector{WTWork}
    maps::Vector{WTTileMap}
    plan::WTHaloPlan
    eplan::Vector{Vector{NTuple{3,Int}}}
end

function WTTileSet(works::Vector{WTWork}, maps::Vector{WTTileMap})
    return WTTileSet(works, maps, wt_halo_plan(maps, WT_TILE_STAGE_HALO), wt_element_plan(maps))
end

"own x elements of a tile, local"
_wt_tile_owneles(m::WTTileMap) = ((first(m.own) - 1) ÷ WT_NQ + 1):(last(m.own) ÷ WT_NQ)

"""
    wt_element_plan(maps) -> per tile, the halo x elements adjacent to its own range, with their owner

The flags the a posteriori test reads across a tile edge: the one element column on each side.
"""
function wt_element_plan(maps::Vector{WTTileMap})
    owner = Dict{Int,Tuple{Int,Int}}()            # patch x element -> (tile, local element)
    for (t, m) in enumerate(maps), ce in _wt_tile_owneles(m)
        owner[(m.gidx[WT_NQ * ce] - 1) ÷ WT_NQ + 1] = (t, ce)
    end
    plan = Vector{Vector{NTuple{3,Int}}}(undef, length(maps))
    for (t, m) in enumerate(maps)
        ce = _wt_tile_owneles(m)
        nle = length(m.gidx) ÷ WT_NQ
        lst = NTuple{3,Int}[]
        for le in (first(ce) - 1, last(ce) + 1)
            1 <= le <= nle || continue
            st, sle = owner[(m.gidx[WT_NQ * le] - 1) ÷ WT_NQ + 1]
            push!(lst, (st, sle, le))
        end
        plan[t] = lst
    end
    return plan
end

# copy element column flags (all z elements, all y elements) of x element `se` of `src` into
# element `de` of `dst`
function _wt_copy_eflags!(dst::AbstractMatrix, de::Int, src::AbstractMatrix, se::Int, ncy::Int)
    @inbounds for cy in 1:ncy, cj in axes(dst, 1)
        dst[cj, (de - 1) * ncy + cy] = src[cj, (se - 1) * ncy + cy]
    end
    return nothing
end

"""
    wt_tiles_ssprk3!(ts, Us, Ws, dt; threaded = false) -> courant

`wt_ssprk3!` of a whole patch as its tiles (in process): every tile's input `Us[t]` (per moment,
its local layout) holds the patch state on its own AND halo columns, `Ws[t]` its fall speeds,
`ts.works[t]` the step's mass fluxes and start dry density on its extended grid. On return the
own columns of `Us[t]` and of `works[t].Fsed` are the patch step's, bitwise.
"""
function wt_tiles_ssprk3!(ts::WTTileSet, Us::Vector, Ws::Vector, dt::Float64;
                          courant_max::Float64 = 0.5, threaded::Bool = false)
    nt = length(ts.works)
    c = 0.0
    for t in 1:nt
        c = max(c, wt_tile_prepare!(ts.works[t], ts.maps[t], Us[t], Ws[t], dt; threaded))
    end
    c <= courant_max || error("water transport: outflow Courant number $(c) exceeds $(courant_max); " *
                              "the step is outside the positivity bound (reduce ts)")
    for stage in 1:3
        if stage == 3
            for w in ts.works
                _wt_par!(_wt_ph_rhomean!, w, w.grid.ncol, threaded)
            end
        end
        Uin = [stage == 1 ? Us[t] : ts.works[t].u1 for t in 1:nt]
        rh = [stage == 1 ? w.rhod_a : stage == 2 ? w.rhod_end : w.rhod_s for w in ts.works]
        wt_tiles_stage!(ts, Uin, rh, Ws, Us, stage, dt; threaded)
        wt_halo_exchange!(stage < 3 ? [w.u1 for w in ts.works] : Us, ts.plan)
    end
    return c
end

"""
    wt_tiles_stage!(ts, Uin, rh, Ws, Us, stage, dt; threaded = false)

One stage of every tile: FV (`:plm`, `:upwind`) as `_wt_stage_grid!` on each extended grid; DG
as `_wt_stage_dg!`, its a posteriori sweeps over all tiles together (see the file header).
"""
function wt_tiles_stage!(ts::WTTileSet, Uin::Vector, rh::Vector, Ws::Vector, Us::Vector,
                         stage::Int, dt::Float64; threaded::Bool = false)
    nt = length(ts.works)
    if ts.works[1].reconstruction !== :dg
        for t in 1:nt
            _wt_stage_grid!(ts.works[t], Uin[t], rh[t], Ws[t], Us[t], stage, dt, threaded)
        end
        return nothing
    end
    fams = ts.works[1].families
    for t in 1:nt
        _wt_dg_pre!(ts.works[t], Uin[t], rh[t], Ws[t], threaded)
    end
    if _wt_dg_flags(ts.works[1])
        for fam in fams
            wt_tiles_dg_sweeps!(ts, fam, Uin, dt)
        end
    end
    for t in 1:nt
        _wt_dg_post!(ts.works[t], Uin[t], Ws[t], Us[t], stage, dt, _wt_tile_owneles(ts.maps[t]), threaded)
    end
    return nothing
end

# the a posteriori sweeps of one family over the tiles, in process: every tile takes its
# neighbours' edge flags and decides, then every tile applies; at the end every halo flag is final
function wt_tiles_dg_sweeps!(ts::WTTileSet, fam::WTFamily, Uin::Vector, dt::Float64)
    lead = fam.moments[1]
    nt = length(ts.works)
    ncy = _wt_dg_ncy(ts.works[1].grid)
    pull!(t) = for (st, se, de) in ts.eplan[t]
        _wt_copy_eflags!(ts.works[t].theta[lead], de, ts.works[st].theta[lead], se, ncy)
    end
    own(t) = _wt_tile_owneles(ts.maps[t])
    inplace = WT_DG_SWEEP_IN_PLACE[]
    while true
        changed = false
        for t in 1:nt
            pull!(t)
            w = ts.works[t]
            changed |= _wt_dg_sweep!(w, fam, Uin[t], dt, own(t), inplace ? w.theta[lead] : w.thetan[lead])
        end
        changed || break
        inplace && continue
        for t in 1:nt
            _wt_dg_fall!(ts.works[t], fam, own(t))
        end
    end
    for t in 1:nt
        pull!(t)
    end
    return nothing
end

# ── The dry-air mass closure, split: column scalars on the tiles, the sweep on the master ────
#
# `wt_mass_closure!` in three parts. (1) TILES: the column sums of the global residual on their
# own columns. (2) MASTER: eps from them in patch column order. (1') TILES: the column rates and
# the first-guess column fluxes of their own columns and faces. (2') MASTER: the horizontal sweep
# on the column scalars (the slice's cumulative sum, the box's Poisson correction), in the patch
# work space, by the identical loops. (3) TILES: the correction spread down every local face and
# the vertical sweep of every local column. The scalars are ncol / nfx / nfy numbers: the only
# closure data that crosses the network.

# own x faces of a tile (the left face of each own sub-column; the last tile of a walled patch
# also the right wall, which the closure zeroes anyway) as local face indices
_wt_tile_ownfx(m::WTTileMap) = ((first(m.own) - 1) * m.ny + 1):(last(m.own) * m.ny)
# own y faces (every y face of the own slabs)
_wt_tile_ownfy(m::WTTileMap) = ((first(m.own) - 1) * (m.ny + 1) + 1):(last(m.own) * (m.ny + 1))

"""
    wt_tile_closure_sums!(work, m, rhod_a, rhod_b) -> (Rg, Mt)

TILE, closure part (1): the start dry density into the work space and the column sums of the
residual and of the mass on the own columns (vectors, own column order).
"""
function wt_tile_closure_sums!(work::WTWork, m::WTTileMap, rhod_a::AbstractMatrix, rhod_b)
    copyto!(work.rhod_a, rhod_a)
    oc = _wt_tile_owncols(m)
    _wt_cl_colsums!(work, first(oc), last(oc), rhod_b)
    return work.colRg[oc], work.colMt[oc]
end

"""
    wt_closure_eps(g, Rg, Mt, dt) -> ε

MASTER, closure part (2): the relative residual rate from the patch's per-column sums (patch
column order), the loops of `wt_mass_closure!` / `_wt_mass_closure3!`.
"""
function wt_closure_eps(g::WTGrid, Rg::AbstractVector, Mt::AbstractVector, dt::Float64)
    a = 0.0; b = 0.0
    if g.threeD
        vx = g.ax.v; vy = g.ay.v
        @inbounds for i in 1:g.nx, j in 1:g.ny
            c = _wt_c(g, i, j)
            w = vx[i] * vy[j]
            a += w * Rg[c]
            b += w * Mt[c]
        end
    else
        vx = g.ax.v
        @inbounds for i in 1:g.nx
            a += vx[i] * Rg[i]
            b += vx[i] * Mt[i]
        end
    end
    return (a / dt) / b
end

"""
    wt_tile_closure_rates!(work, m, rhod_b, dt, ε) -> (M, U0, V0)

TILE, closure part (1'): the column rates of the own columns, the first-guess column fluxes of
the own x faces and (the box) of the own slabs' y faces. `work.Gx0` (and `Gy0`) must hold the
first guess on every local face (`_fvw_first_guess!` on the extended grid).
"""
function wt_tile_closure_rates!(work::WTWork, m::WTTileMap, rhod_b, dt::Float64, ε::Float64)
    g = work.grid
    if g.threeD
        _wt_cl3_colrate!(work, first(m.own), last(m.own), rhod_b, dt, ε)
        return work.colM[_wt_tile_owncols(m)], work.colU0[_wt_tile_ownfx(m)],
               work.colV0[_wt_tile_ownfy(m)]
    end
    _wt_cl_colrate!(work, first(m.own), last(m.own), rhod_b, dt, ε)
    return work.colM[_wt_tile_owncols(m)], work.colU0[_wt_tile_ownfx(m)], Float64[]
end

"""
    wt_closure_sweep!(pw, M, U0, V0) -> (colU, colV)

MASTER, closure part (2'): in the patch work space `pw` (its grid, its Poisson data), from the
patch's column rates `M` and first-guess column fluxes `U0` (x faces 1:nx; face nx+1 is never
read), `V0` (the box): the horizontal sweep of `wt_mass_closure!` / `_wt_mass_closure3!`, by the
identical loops. Returns `pw.colU`, `pw.colV`.
"""
function wt_closure_sweep!(pw::WTWork, M::AbstractVector, U0::AbstractVector, V0::AbstractVector)
    g = pw.grid
    nx, ny = g.nx, g.ny
    vx = g.ax.v
    copyto!(view(pw.colM, eachindex(M)), M)
    copyto!(view(pw.colU0, eachindex(U0)), U0)
    # the right end face is no tile's own: on a periodic axis its first guess is the left end
    # face's, bitwise (the periodic face values of both are the same two cells' formula); on a
    # wall it is never read
    @inbounds for j in 1:ny
        pw.colU0[_wt_fx(g, nx + 1, j)] = g.ax.periodic ? pw.colU0[_wt_fx(g, 1, j)] : 0.0
    end
    if !g.threeD
        U0 = pw.colU0; U = pw.colU; M = pw.colM
        U[1] = 0.0
        @inbounds for i in 1:nx
            U[i+1] = U[i] - vx[i] * M[i]
        end
        if g.ax.periodic
            c = 0.0
            @inbounds for f in 1:nx
                c += U0[f] - U[f]
            end
            c /= nx
            @inbounds for f in 1:(nx+1)
                U[f] += c
            end
        else
            U[nx+1] = 0.0
        end
        return pw.colU, pw.colV
    end
    copyto!(view(pw.colV0, eachindex(V0)), V0)
    vy = g.ay.v
    perx = g.ax.periodic; pery = g.ay.periodic
    U = pw.colU; V = pw.colV; U0 = pw.colU0; V0 = pw.colV0; M = pw.colM
    pz = pw.pz; r = pz.r
    @inbounds for j in 1:ny, f in 1:(nx+1)
        fx = _wt_fx(g, f, j)
        U[fx] = (!perx && (f == 1 || f == nx + 1)) ? 0.0 : U0[fx]
    end
    @inbounds for i in 1:nx, f in 1:(ny+1)
        fy = _wt_fy(g, i, f)
        V[fy] = (!pery && (f == 1 || f == ny + 1)) ? 0.0 : V0[fy]
    end
    for pass in 1:2
        @inbounds for j in 1:ny, i in 1:nx
            div = vy[j] * (U[_wt_fx(g, i + 1, j)] - U[_wt_fx(g, i, j)]) +
                  vx[i] * (V[_wt_fy(g, i, j + 1)] - V[_wt_fy(g, i, j)])
            r[i, j] = -(vx[i] * vy[j]) * M[_wt_c(g, i, j)] - div
        end
        φ = _wt_poisson_solve!(pz)
        @inbounds for j in 1:ny, f in 1:(nx+1)
            (!perx && (f == 1 || f == nx + 1)) && continue
            il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
            U[_wt_fx(g, f, j)] -= φ[ir, j] - φ[il, j]
        end
        @inbounds for i in 1:nx, f in 1:(ny+1)
            (!pery && (f == 1 || f == ny + 1)) && continue
            jl = f == 1 ? ny : f - 1; jr = f == ny + 1 ? 1 : f
            V[_wt_fy(g, i, f)] -= φ[i, jr] - φ[i, jl]
        end
    end
    return pw.colU, pw.colV
end

"""
    wt_tile_closure_apply!(work, m, colU, colU0, colV, colV0, rhod_b, dt, ε)

TILE, closure part (3): the patch's column fluxes and first guesses on the tile's local faces
(local layout), the correction spread down every local face, the y seam copy on a periodic box,
the vertical sweep of every local column. The outermost local faces are the extended grid's
ends (zero), so only the outermost local columns' fluxes differ from the patch's -- inside the
halo, never read by an own sub-cell.
"""
function wt_tile_closure_apply!(work::WTWork, m::WTTileMap, colU, colU0, colV, colV0, rhod_b,
                                dt::Float64, ε::Float64)
    g = work.grid
    copyto!(work.colU, colU); copyto!(work.colU0, colU0)
    if g.threeD
        copyto!(work.colV, colV); copyto!(work.colV0, colV0)
        _wt_cl3_spread!(work, 1, g.nx + 1)
        if g.ay.periodic
            Gy = work.Gy; ny = g.ny
            @inbounds for i in 1:g.nx, k in 1:g.nz
                Gy[k, _wt_fy(g, i, ny + 1)] = Gy[k, _wt_fy(g, i, 1)]
            end
        end
        _wt_cl3_vertical!(work, 1, g.ncol, rhod_b, dt, ε)
    else
        _wt_cl_spread!(work, 1, g.nx + 1)
        _wt_cl_vertical!(work, 1, g.nx, rhod_b, dt, ε)
    end
    return nothing
end

"local-layout copy of a patch column-flux vector (x faces or y faces) for tile `m`"
function wt_tile_colfx(v::AbstractVector, m::WTTileMap)
    nfl = (length(m.gidx) + 1) * m.ny
    out = Vector{Float64}(undef, nfl)
    @inbounds for f in 1:(length(m.gidx) + 1), j in 1:m.ny
        out[(f - 1) * m.ny + j] = v[_wt_tile_gfx(m, f, j)]
    end
    return out
end
function wt_tile_colfy(v::AbstractVector, m::WTTileMap)
    nl = length(m.gidx)
    out = Vector{Float64}(undef, nl * (m.ny + 1))
    @inbounds for i in 1:nl, f in 1:(m.ny + 1)
        out[(i - 1) * (m.ny + 1) + f] = v[_wt_tile_gfy(m, i, f)]
    end
    return out
end
