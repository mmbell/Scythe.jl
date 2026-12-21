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
#     column, i.e. one more column of inputs (9 keeps the grid whole elements).
#   * THE DG FALLBACK. The a posteriori test of `_wt_dg_lead!` sweeps the patch's elements in
#     place in (x element, y element, z element) order until nothing changes, so its fixed point
#     depends on that order. The tiles reproduce it exactly: each sweep runs the tiles one after
#     another in x order, each tile first taking its neighbours' CURRENT edge flags (the left one
#     already swept in this sweep, the right one still at the previous sweep -- except across a
#     periodic seam, as in the patch loop), and the sweeps end when no tile changed a flag.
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
            if !isempty(lst) && lst[end][1] == st && last(lst[end][3]) + 1 == first(dcols) &&
               last(lst[end][2]) + 1 == first(scols)
                lst[end] = (st, first(lst[end][2]):last(scols), first(lst[end][3]):last(dcols))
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

# ── DG: `_wt_family_fluxes!` split around the a posteriori sweep ─────────────────────────────

# The lead's mixing ratios, PLM and FV (fallback) ledgers, the sedimentation fluxes, the DG
# ledgers and the a priori flags: `_wt_family_fluxes!` and `_wt_dg_lead!` up to the sweep (no
# nest cut on a tile).
function _wt_tile_dg_pre!(work::WTWork, fam::WTFamily, U, rhod::AbstractMatrix, W)
    g = work.grid
    nz, nx, ny, ncol = g.nz, g.nx, g.ny, g.ncol
    t3 = g.threeD
    recon = work.reconstruction
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    for m in fam.moments
        q = work.q[m]; u = U[m]
        @inbounds for i in 1:ncol, k in 1:nz
            q[k, i] = u[k, i] / rhod[k, i]
        end
    end
    let m = fam.moments[1]
        _wt_plm_x!(work.dqx[m], work.q[m], g, recon)
        t3 && _wt_plm_y!(work.dqy[m], work.q[m], g, recon)
        _wt_plm_z!(work.dqz[m], work.q[m], g, recon)
    end
    lead = fam.moments[1]
    ql = work.q[lead]; dxl = work.dqx[lead]; dyl = work.dqy[lead]; dzl = work.dqz[lead]
    Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]
    @inbounds for f in 1:(nx+1), j in 1:ny
        fx = _wt_fx(g, f, j)
        if !perx && (f == 1 || f == nx + 1)
            for k in 1:nz
                Fxl[k, fx] = 0.0
            end
            continue
        end
        il = _wt_c(g, f == 1 ? nx : f - 1, j)
        ir = _wt_c(g, f == nx + 1 ? 1 : f, j)
        for k in 1:nz
            G = Gx[k, fx]
            Fxl[k, fx] = G >= 0.0 ? G * _wt_face(ql[k, il], dxl[k, il]) :
                                    G * _wt_face(ql[k, ir], -dxl[k, ir])
        end
    end
    t3 && @inbounds for i in 1:nx, f in 1:(ny+1)
        fy = _wt_fy(g, i, f)
        if !pery && (f == 1 || f == ny + 1)
            for k in 1:nz
                Fyl[k, fy] = 0.0
            end
            continue
        end
        jl = _wt_c(g, i, f == 1 ? ny : f - 1)
        jr = _wt_c(g, i, f == ny + 1 ? 1 : f)
        for k in 1:nz
            G = Gy[k, fy]
            Fyl[k, fy] = G >= 0.0 ? G * _wt_face(ql[k, jl], dyl[k, jl]) :
                                    G * _wt_face(ql[k, jr], -dyl[k, jr])
        end
    end
    @inbounds for i in 1:ncol
        for f in 1:(nz+1)
            if !perz && (f == 1 || f == nz + 1)
                Fzl[f, i] = 0.0
                continue
            end
            kl = f == 1 ? nz : f - 1
            kr = f == nz + 1 ? 1 : f
            G = Gz[f, i]
            Fzl[f, i] = G >= 0.0 ? G * _wt_face(ql[kl, i], dzl[kl, i]) :
                                   G * _wt_face(ql[kr, i], -dzl[kr, i])
        end
    end
    _wt_sed_fluxes!(work, fam, rhod, W)
    # `_wt_dg_lead!` up to the a posteriori sweep
    NQ = WT_NQ
    ncx = nx ÷ NQ; ncz = nz ÷ NQ; ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g)
    FxL = work.FxL[lead]; FzL = work.FzL[lead]
    FxH = work.Fx[lead]; FzH = work.Fz[lead]
    FyL = t3 ? work.FyL[lead] : FxL; FyH = t3 ? work.Fy[lead] : FxH
    th = work.theta[lead]
    copyto!(FxL, FxH); copyto!(FzL, FzH)
    t3 && copyto!(FyL, FyH)
    Fex = work.Fex[lead]; Fez = work.Fez[lead]
    nfx = size(FxH, 2); nex = size(Fex, 2)
    @inbounds for k in 1:nz, jy in 1:ny
        _wt_dg_line!(view(FxH, k, jy:ny:nfx), view(Fex, k, jy:ny:nex), view(ql, k, jy:ny:ncol),
                     view(work.Gx, k, jy:ny:nfx), ncx, perx)
    end
    if t3
        Fey = work.Fey[lead]
        @inbounds for k in 1:nz, i in 1:nx
            _wt_dg_line!(view(FyH, k, ((i-1)*(ny+1)+1):(i*(ny+1))),
                         view(Fey, k, ((i-1)*(ncy+1)+1):(i*(ncy+1))),
                         view(ql, k, ((i-1)*ny+1):(i*ny)),
                         view(work.Gy, k, ((i-1)*(ny+1)+1):(i*(ny+1))), ncy, pery)
        end
    end
    @inbounds for i in 1:ncol
        _wt_dg_line!(view(FzH, :, i), view(Fez, :, i), view(ql, :, i), view(work.Gz, :, i),
                     ncz, perz)
    end
    (work.dg_limiter === :zhangshu || work.dg_limiter === :none) && (fill!(th, 1.0); return nothing)
    work.dg_limiter === :mood_outflow && fill!(th, 1.0)
    work.dg_limiter === :mood && @inbounds for ci in 1:ncx, cy in 1:ncy, cj in 1:ncz
        i0 = NQ * (ci - 1); k0 = NQ * (cj - 1); y0 = nqy * (cy - 1)
        bad = false
        for dy in 1:nqy, d in 1:NQ
            j = y0 + dy
            bad |= _wt_dg_troubled(ql[k0+d, _wt_c(g, i0 + 1, j)], ql[k0+d, _wt_c(g, i0 + 2, j)],
                                   ql[k0+d, _wt_c(g, i0 + NQ, j)])
            c = _wt_c(g, i0 + d, j)
            bad |= _wt_dg_troubled(ql[k0+1, c], ql[k0+2, c], ql[k0+NQ, c])
        end
        if t3
            for dk in 1:NQ, d in 1:NQ
                bad |= _wt_dg_troubled(ql[k0+dk, _wt_c(g, i0 + d, y0 + 1)],
                                       ql[k0+dk, _wt_c(g, i0 + d, y0 + 2)],
                                       ql[k0+dk, _wt_c(g, i0 + d, y0 + NQ)])
            end
        end
        th[cj, (ci - 1) * ncy + cy] = bad ? 0.0 : 1.0
    end
    return nothing
end

"""
    _wt_tile_dg_sweep!(work, fam, U, dt, cis) -> Bool

One a posteriori sweep of `_wt_dg_lead!` over the x elements `cis` (the tile's own, in order):
the identical test, reading the halo elements' flags as they stand. Returns whether a flag fell.
"""
function _wt_tile_dg_sweep!(work::WTWork, fam::WTFamily, U, dt::Float64, cis::UnitRange{Int})
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    NQ = WT_NQ
    ncx = nx ÷ NQ; ncz = nz ÷ NQ; ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g)
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    lead = fam.moments[1]
    ul = U[lead]
    FxL = work.FxL[lead]; FzL = work.FzL[lead]
    FxH = work.Fx[lead]; FzH = work.Fz[lead]
    FyL = t3 ? work.FyL[lead] : FxL; FyH = t3 ? work.Fy[lead] : FxH
    Fs = work.Fs[lead]
    th = work.theta[lead]
    vx = g.ax.v; vy = g.ay.v; hz = g.az.h
    tiny = floatmin(Float64)
    changed = false
    @inbounds for ci in cis, cy in 1:ncy, cj in 1:ncz
        cc = (ci - 1) * ncy + cy
        th[cj, cc] == 0.0 && continue
        i0 = NQ * (ci - 1); k0 = NQ * (cj - 1); y0 = nqy * (cy - 1)
        cl = _wt_left(ci, ncx, perx); cr = _wt_right(ci, ncx, perx)
        cb = _wt_left(cj, ncz, perz); ct = _wt_right(cj, ncz, perz)
        ccl = cl == 0 ? 0 : (cl - 1) * ncy + cy; ccr = cr == 0 ? 0 : (cr - 1) * ncy + cy
        bad = false
        for di in 1:NQ, dy in 1:nqy, dk in 1:NQ
            i = i0 + di; k = k0 + dk; j = y0 + dy
            c = _wt_c(g, i, j)
            fxl = _wt_blend(FxL, FxH, _wt_tface(th, cj, cc, cj, di == 1 ? ccl : 0), k, _wt_fx(g, i, j))
            fxr = _wt_blend(FxL, FxH, _wt_tface(th, cj, cc, cj, di == NQ ? ccr : 0), k, _wt_fx(g, i + 1, j))
            fzb = _wt_blend(FzL, FzH, _wt_tface(th, cj, cc, dk == 1 ? cb : 0, cc), k, c)
            fzt = _wt_blend(FzL, FzH, _wt_tface(th, cj, cc, dk == NQ ? ct : 0, cc), k + 1, c)
            if t3
                cd = _wt_left(cy, ncy, pery); cu = _wt_right(cy, ncy, pery)
                ccd = cd == 0 ? 0 : (ci - 1) * ncy + cd; ccu = cu == 0 ? 0 : (ci - 1) * ncy + cu
                fyd = _wt_blend(FyL, FyH, _wt_tface(th, cj, cc, cj, dy == 1 ? ccd : 0), k, _wt_fy(g, i, j))
                fyu = _wt_blend(FyL, FyH, _wt_tface(th, cj, cc, cj, dy == nqy ? ccu : 0), k, _wt_fy(g, i, j + 1))
                adv = (max(fxr, 0.0) + max(-fxl, 0.0)) / vx[i] +
                      (max(fyu, 0.0) + max(-fyd, 0.0)) / vy[j] +
                      (max(fzt, 0.0) + max(-fzb, 0.0)) / hz[k]
            else
                adv = (max(fxr, 0.0) + max(-fxl, 0.0)) / vx[i] +
                      (max(fzt, 0.0) + max(-fzb, 0.0)) / hz[k]
            end
            u = ul[k, c]
            if u < tiny
                if adv + Fs[k, c] > 0.0
                    bad = true
                    break
                end
                continue
            end
            sfr = Fs[k, c] / (hz[k] * u)
            for mi in 2:length(fam.moments)
                mm = fam.moments[mi]
                um = U[mm][k, c]
                um >= tiny && (sfr = max(sfr, work.Fs[mm][k, c] / (hz[k] * um)))
            end
            if dt * (adv / u + sfr) > 1.0
                bad = true
                break
            end
        end
        if bad
            th[cj, cc] = 0.0
            changed = true
        end
    end
    return changed
end

# After the sweeps: the blended ledgers on every local face, the fallback census of the OWN
# elements `cis`, then the rest of `_wt_family_fluxes!` (non-lead fluxes, sedimentation).
function _wt_tile_dg_post!(work::WTWork, fam::WTFamily, U, W, dt::Float64, cis::UnitRange{Int})
    g = work.grid
    nz, nx, ny, ncol = g.nz, g.nx, g.ny, g.ncol
    t3 = g.threeD
    NQ = WT_NQ
    ncx = nx ÷ NQ; ncz = nz ÷ NQ; ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g)
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    lead = fam.moments[1]
    FxL = work.FxL[lead]; FzL = work.FzL[lead]
    FxH = work.Fx[lead]; FzH = work.Fz[lead]
    FyL = t3 ? work.FyL[lead] : FxL; FyH = t3 ? work.Fy[lead] : FxH
    th = work.theta[lead]
    if !(work.dg_limiter === :zhangshu || work.dg_limiter === :none)
        @inbounds for f in 1:(nx+1), jy in 1:ny, k in 1:nz
            ci = min((f - 1) ÷ NQ + 1, ncx); cy = (jy - 1) ÷ nqy + 1; cj = (k - 1) ÷ NQ + 1
            cc = (ci - 1) * ncy + cy
            left = mod1(f, NQ) == 1 && f <= nx; right = f == nx + 1
            cn = left ? _wt_left(ci, ncx, perx) : right ? _wt_right(ci, ncx, perx) : 0
            fx = _wt_fx(g, f, jy)
            FxH[k, fx] = _wt_blend(FxL, FxH, _wt_tface(th, cj, cc, cj, cn == 0 ? 0 : (cn - 1) * ncy + cy), k, fx)
        end
        if t3
            @inbounds for i in 1:nx, f in 1:(ny+1), k in 1:nz
                ci = (i - 1) ÷ NQ + 1; cy = min((f - 1) ÷ NQ + 1, ncy); cj = (k - 1) ÷ NQ + 1
                cc = (ci - 1) * ncy + cy
                left = mod1(f, NQ) == 1 && f <= ny; right = f == ny + 1
                cn = left ? _wt_left(cy, ncy, pery) : right ? _wt_right(cy, ncy, pery) : 0
                fy = _wt_fy(g, i, f)
                FyH[k, fy] = _wt_blend(FyL, FyH, _wt_tface(th, cj, cc, cj, cn == 0 ? 0 : (ci - 1) * ncy + cn), k, fy)
            end
        end
        @inbounds for c in 1:ncol, k in 1:(nz+1)
            i, jy = _wt_ij(g, c)
            ci = (i - 1) ÷ NQ + 1; cy = (jy - 1) ÷ nqy + 1; cj = min((k - 1) ÷ NQ + 1, ncz)
            cc = (ci - 1) * ncy + cy
            bottom = mod1(k, NQ) == 1 && k <= nz; top = k == nz + 1
            cn = bottom ? _wt_left(cj, ncz, perz) : top ? _wt_right(cj, ncz, perz) : 0
            FzH[k, c] = _wt_blend(FzL, FzH, _wt_tface(th, cj, cc, cn, cc), k, c)
        end
    end
    # the census of the own elements (the patch's is the sum over the tiles: integers)
    nfb = 0; nc = 0
    mp = work.dg_map[lead]
    @inbounds for ci in cis, cy in 1:ncy, cj in 1:ncz
        cc = (ci - 1) * ncy + cy
        nc += 1
        th[cj, cc] == 0.0 && (nfb += 1; mp[cj, cc] += 1.0)
    end
    if work.dg_limiter === :zhangshu || work.dg_limiter === :none
        nfb = 0
    end
    work.dg_fallback[lead] += nfb
    work.dg_cells[lead] += nc
    # the rest of `_wt_family_fluxes!` (recon === :dg)
    if work.ratio_recon === :limited && length(fam.moments) > 1
        _wt_ratio_fluxes!(work, fam, U, dt, true)
    else
        Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]; ul = U[lead]
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            Fxm = work.Fx[m]; Fym = work.Fy[m]; Fzm = work.Fz[m]; um = U[m]
            @inbounds for f in 1:(nx+1), j in 1:ny
                fx = _wt_fx(g, f, j)
                if !perx && (f == 1 || f == nx + 1)
                    for k in 1:nz
                        Fxm[k, fx] = 0.0
                    end
                    continue
                end
                il = _wt_c(g, f == 1 ? nx : f - 1, j)
                ir = _wt_c(g, f == nx + 1 ? 1 : f, j)
                for k in 1:nz
                    iu = Fxl[k, fx] >= 0.0 ? il : ir
                    Fxm[k, fx] = _wt_shared_flux(Fxl[k, fx], ul[k, iu], um[k, iu])
                end
            end
            t3 && @inbounds for i in 1:nx, f in 1:(ny+1)
                fy = _wt_fy(g, i, f)
                if !pery && (f == 1 || f == ny + 1)
                    for k in 1:nz
                        Fym[k, fy] = 0.0
                    end
                    continue
                end
                jl = _wt_c(g, i, f == 1 ? ny : f - 1)
                jr = _wt_c(g, i, f == ny + 1 ? 1 : f)
                for k in 1:nz
                    ju = Fyl[k, fy] >= 0.0 ? jl : jr
                    Fym[k, fy] = _wt_shared_flux(Fyl[k, fy], ul[k, ju], um[k, ju])
                end
            end
            @inbounds for i in 1:ncol
                for f in 1:(nz+1)
                    if !perz && (f == 1 || f == nz + 1)
                        Fzm[f, i] = 0.0
                        continue
                    end
                    kl = f == 1 ? nz : f - 1
                    kr = f == nz + 1 ? 1 : f
                    ku = Fzl[f, i] >= 0.0 ? kl : kr
                    Fzm[f, i] = _wt_shared_flux(Fzl[f, i], ul[ku, i], um[ku, i])
                end
            end
        end
    end
    # sedimentation (formed before the DG ledgers): the net upward vertical flux
    for m in fam.moments
        W[m] === nothing && continue
        Fs = work.Fs[m]; Fz = work.Fz[m]
        @inbounds for i in 1:ncol, f in 1:nz
            Fz[f, i] -= Fs[f, i]
        end
    end
    return nothing
end

# the stage update of a family's moments on every local column (`_wt_family_stage!` after its
# fluxes; no Zhang-Shu, no nest cut on a tile)
function _wt_tile_family_update!(work::WTWork, fam::WTFamily, U, stage::Int, dt::Float64)
    g = work.grid
    for m in fam.moments
        if g.threeD
            wt_divergence!(work.R[m], work.Fx[m], work.Fy[m], work.Fz[m], g)
        else
            wt_divergence!(work.R[m], work.Fx[m], work.Fz[m], g)
        end
        _wt_stage_update!(work, m, U, stage, dt, 1, g.ncol)
    end
    return nothing
end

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
by family, its a posteriori sweeps pipelined over the tiles in x order (see the file header).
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
    for t in 1:nt, fam in fams
        _wt_tile_dg_pre!(ts.works[t], fam, Uin[t], rh[t], Ws[t])
    end
    mood = !(ts.works[1].dg_limiter === :zhangshu || ts.works[1].dg_limiter === :none)
    if mood
        for fam in fams
            wt_tiles_dg_sweeps!(ts, fam, Uin, dt)
        end
    end
    for t in 1:nt, fam in fams
        _wt_tile_dg_post!(ts.works[t], fam, Uin[t], Ws[t], dt, _wt_tile_owneles(ts.maps[t]))
        _wt_tile_family_update!(ts.works[t], fam, Us[t], stage, dt)
    end
    return nothing
end

# the a posteriori sweeps of one family over the tiles, in process: each sweep runs the tiles in
# x order, each first taking its neighbours' current edge flags; then every halo flag is final
function wt_tiles_dg_sweeps!(ts::WTTileSet, fam::WTFamily, Uin::Vector, dt::Float64)
    lead = fam.moments[1]
    nt = length(ts.works)
    ncy = _wt_dg_ncy(ts.works[1].grid)
    pull!(t) = for (st, se, de) in ts.eplan[t]
        _wt_copy_eflags!(ts.works[t].theta[lead], de, ts.works[st].theta[lead], se, ncy)
    end
    while true
        changed = false
        for t in 1:nt
            pull!(t)
            changed |= _wt_tile_dg_sweep!(ts.works[t], fam, Uin[t], dt, _wt_tile_owneles(ts.maps[t]))
        end
        changed || break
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
