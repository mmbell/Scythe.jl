# water_transport_rlr_nest_model.jl -- the model side of the nest condensate register on the RLR
# cylinder: how a nested ring patch runs the register of src/water_transport_rlr.jl ("The nest register
# on rings"; the rules are there and in src/water_transport_nest.jl). The driver (src/nesting.jl) calls
# the functions of src/water_transport_model.jl; those take this path when the patch's `nest` is an
# `FVWRingNest`.
#
# TWO GRIDS. On the slice a patch's sub-columns are its mish columns. On rings they are not at a
# junction: the mortar both patches book on needs the two rings that meet there, one of each patch,
# so the FV grid's frozen cell carries the OTHER patch's ring, while a parent's mish has its own collar
# rings at those radii. The patch rows (the shared arrays, the physics, the projected copy, output,
# restart) are the mish; the transport runs on the active rings plus the frozen cells:
#
#   active FV column i  <->  patch column i - col0
#   frozen FV column    :  no patch column (filled from the messages, never read back)
#   a parent's collar columns: no FV column; the child sends its state restricted onto them too
#                          (`mcoll`), the transport leaves them alone (no increment, no census)
#
# The parent's first guess of the junction mass flux needs ρ_d u on its own rings either side of the
# face, collar rings included: `_fvw_ring_nest_guess!`.

"""
    nest_ring_table(patch) -> (N, org)

The point count and first azimuth of every ring of an RLR patch, collar included, read from its grid.
"""
function nest_ring_table(patch)
    nr = length(first(patch.ibasis.data).mishPoints)
    return ([Int(patch.jbasis.data[i, 1].params.yDim) for i in 1:nr],
            [Float64(patch.jbasis.data[i, 1].params.ymin) for i in 1:nr])
end

"""
    nest_fv_other(model, rings) -> NamedTuple

How a patch is described to its neighbours for the register: its extent and cells (collar
included), and with `rings = nest_ring_table(patch)` its rings.
"""
function nest_fv_other(model::ModelParameters, rings)
    gp = model.grid_params
    base = (; xmin = gp.iMin, xmax = gp.iMax, num_cells = gp.num_cells)
    rings === nothing && return base
    return merge(base, (; N = first(rings), org = last(rings)))
end

"""
    FVWRingNestDown

[`FVWNestDown`](@ref) per mortar segment: the junction's decided dry-air mass flux `G` (nz, nseg), the
parent's booked outflow as a rate (nz, nseg, nmom), and its cell next to the junction at the step's end.
"""
struct FVWRingNestDown
    G::Matrix{Float64}
    rate::Array{Float64,3}
    blk::Array{Float64,3}
    mix::Union{Nothing,FVWRingNestDownMix}  # the horizontal water mixing's (`nothing` when off)
end

"""
    FVWRingNestUp

[`FVWNestUp`](@ref) per mortar segment: the child's booked outflow of the window (nz, nseg, nmom), and
its state restricted onto the parent's frozen row (`coll`) and own collar rings (`mcoll`).
"""
struct FVWRingNestUp
    mout::Array{Float64,3}
    coll::Array{Float64,3}
    mcoll::Array{Float64,3}
    mix::Union{Nothing,FVWRingNestUpMix}    # the horizontal water mixing's (`nothing` when off)
end

# ── Setup ────────────────────────────────────────────────────────────────────────────────────

_fvw_has_link(links, side, role) = any(l -> l.side === side && l.role === role, links)

# the ring of the other patch that meets this one at link `l`: a child's end ring, a parent's first
# ring beyond its collar
function _fvw_ring_neighbour_row(l)
    hasproperty(l.other, :N) || error("nest register: the RLR link carries no ring table of the other patch")
    n = length(l.other.N)
    return l.role === :parent ? (l.side === :left ? n : 1) : (l.side === :left ? n - WT_NQ : WT_NQ + 1)
end
_fvw_ring_neighbour(l) = (i = _fvw_ring_neighbour_row(l); (l.other.N[i], l.other.org[i]))

"""
    _fvw_ring_nest_grid(gm, links) -> WTRingGrid

The grid a nested ring patch transports on, from its mish grid `gm` (collar included) and its
interfaces: the active rings, and at each junction one frozen cell on the neighbour's ring
([`wt_ring_nest_grid`](@ref)).
"""
function _fvw_ring_nest_grid(gm::WTRingGrid, links)
    NQ = WT_NQ
    length(links) <= 2 && allunique([l.side for l in links]) ||
        error("nest register: at most one interface per side of a ring patch")
    cl = _fvw_has_link(links, :left, :parent) ? NQ : 0
    cr = _fvw_has_link(links, :right, :parent) ? NQ : 0
    rows = (cl + 1):(gm.nr - cr)
    length(rows) >= NQ || error("nest register: a ring patch needs an active cell besides its collar")
    ring(side) = (i = findfirst(l -> l.side === side, links); i === nothing ? nothing : _fvw_ring_neighbour(links[i]))
    return wt_ring_nest_grid(gm.ar.xf[first(rows)], gm.ar.xf[last(rows)+1], length(rows) ÷ NQ,
                             gm.N[rows], gm.org[rows], gm.az; inner = ring(:left), outer = ring(:right))
end

"""
    _fvw_ring_nest_build(gm, g, nmom, links, names; mixing = nothing) -> FVWRingNest

The register state of a nested ring patch (mish grid `gm`, transport grid `g`). A child builds the
remaps of both directions from the parent's rings next to the junction and checks that the two
patches' mortars are one ([`wt_ring_face_check`](@ref)). `mixing`: the ring mortar flux of the horizontal
water mixing (`:linear`, `:sector`), whose exchange each junction then carries; `nothing` with it off.
"""
function _fvw_ring_nest_build(gm::WTRingGrid, g::WTRingGrid, nmom::Int, links, names;
                              mixing::Union{Nothing,Symbol} = nothing)
    NQ = WT_NQ; nz = g.nz
    has(side) = any(l -> l.side === side, links)
    free(side) = _fvw_has_link(links, side, :parent)
    op = WTRingOpen(g; left = has(:left) ? NQ : 0, right = has(:right) ? NQ : 0,
                    left_free = free(:left), right_free = free(:right), nmom)
    rowcols(gg, rows) = (gg.off[first(rows)]+1):(gg.off[last(rows)]+gg.N[last(rows)])
    e3 = zeros(0, 0, 0)
    out = map(links) do l
        sd = l.side === :left ? -1 : 1
        face = op.faces[findfirst(f -> f.side == sd, op.faces)]
        fcols = rowcols(g, sd == 1 ? (face.face:face.face) : ((face.face-1):(face.face-1)))
        mix = mixing === nothing ? nothing : _fvw_ring_nest_mix_build(g, face, l, nmom, mixing)
        if l.role === :parent
            mrows = sd == 1 ? ((gm.nr-NQ+1):gm.nr) : (1:NQ)
            grows = sd == 1 ? ((gm.nr-2NQ+1):gm.nr) : (1:2NQ)
            arows = sd == 1 ? ((op.ib-NQ+1):op.ib) : (op.ia:(op.ia+NQ-1))
            gcols = rowcols(gm, grows); mcols = rowcols(gm, mrows)
            fw = wt_ring_face_weights(g, face, gm.N[grows], gm.org[grows], NQ)
            return FVWRingNestLink(l.role, l.side, face, e3, e3, e3, nothing, nothing, nothing, fcols,
                                   zeros(nz, length(fcols), nmom + 1), mcols, zeros(nz, length(mcols), nmom + 1),
                                   rowcols(g, arows), fw, gcols, zeros(nz, length(gcols)), 0.0, 0.0, 0.0, mix)
        end
        # the parent's two cells at the junction (its collar and its first active one): on its own
        # rings, and as its transport grid has them (the collar cell on this patch's end ring)
        oth = l.other; Δp = (oth.xmax - oth.xmin) / oth.num_cells; n = length(oth.N)
        rf = g.ar.xf[face.face]
        endring = (r = sd == 1 ? op.ib : op.ia; (g.N[r], g.org[r]))
        if sd == 1
            two = 1:2NQ; act = (NQ+1):2NQ
            gown = WTRingGrid(rf - Δp, rf + Δp, 2, oth.N[two], oth.org[two], g.az)
            gp = wt_ring_nest_grid(rf, rf + Δp, 1, oth.N[act], oth.org[act], g.az; inner = endring)
            opp = WTRingOpen(gp; left = NQ); crows = 1:NQ
        else
            two = (n-2NQ+1):n; act = (n-2NQ+1):(n-NQ)
            gown = WTRingGrid(rf - Δp, rf + Δp, 2, oth.N[two], oth.org[two], g.az)
            gp = wt_ring_nest_grid(rf - Δp, rf, 1, oth.N[act], oth.org[act], g.az; outer = endring)
            opp = WTRingOpen(gp; right = NQ); crows = (NQ+1):2NQ
        end
        fp = only(opp.faces)
        sd == 1 ? wt_ring_face_check(g, face, gp, fp) : wt_ring_face_check(gp, fp, g, face)
        ovr, _ = wt_ring_nest_overlap(g, op, gp, fp)
        prows = opp.ia:opp.ib
        ovg = wt_ring_overlap(gp, prows, g, (sd == 1 ? face.face : face.face - 1):(sd == 1 ? face.face : face.face - 1);
                              local_src = true)
        cov = _fvw_ring_cover(g, op, gown, crows)
        ovm = wt_ring_overlap(g, cov, gown, crows)
        blk() = zeros(nz, length(rowcols(gp, prows)), nmom + 1)
        return FVWRingNestLink(l.role, l.side, face, blk(), blk(), blk(), ovg, ovr, ovm, fcols,
                               zeros(nz, length(ovr.dst), nmom + 1), 1:0, zeros(nz, length(ovm.dst), nmom + 1),
                               1:0, nothing, 1:0, zeros(0, 0), 0.0, 0.0, 0.0, mix)
    end
    mcol0 = _fvw_has_link(links, :left, :parent) ? gm.off[NQ+1] : 0
    # the exchanges in the order of the cut's faces (the links are in the driver's)
    mixes = mixing === nothing ? WTRingNestMix[] :
            WTRingNestMix[only(l.mix.x for l in out if l.face === f) for f in op.faces]
    return FVWRingNest(op, collect(FVWRingNestLink, out), op.ca - 1 - mcol0, zeros(nz, g.ncol), zeros(nz, g.ncol),
                       0.0, 0.0, Bool[_fvw_is_mass(nm) for nm in names], 0.0, 0.0, 0.0, mixes)
end

# the active rows of `g` that overlap rows `drows` of `gd`
function _fvw_ring_cover(g::WTRingGrid, op::WTRingOpen, gd::WTRingGrid, drows)
    a = gd.ar.xf[first(drows)]; b = gd.ar.xf[last(drows)+1]; tol = 1e-9 * (b - a)
    return [i for i in op.ia:op.ib if min(b, g.ar.xf[i+1]) - max(a, g.ar.xf[i]) > tol]
end

# ── The step ─────────────────────────────────────────────────────────────────────────────────

# the junction's first guess on a parent: ρ_d u (the step mean, as `_fvw_k_load!` forms it) on its
# own two cells of rings around the face
function _fvw_ring_nest_guess!(work::WTRingWork, fp::FVWPatch, nst::FVWRingNest)
    aux = fp.sh.aux; kD = fp.kDim
    for l in nst.links
        l.fw === nothing && continue
        @inbounds for (j, pc) in enumerate(l.gcols)
            r0 = (pc - 1) * kD
            for k in 1:kD
                g = r0 + k
                l.rhou[k, j] = 0.5 * (aux[g, FVW_RD0] * aux[g, FVW_U0] + aux[g, FVW_RD1] * aux[g, FVW_U1])
            end
        end
        wt_ring_face_guess!(work, l.face, l.fw, l.rhou)
    end
    return nothing
end

# `_fvw_nest_prepare!` on rings: the active columns' dry densities; every frozen row from the
# messages; nothing falls, diffuses or is counted in a frozen column
function _fvw_ring_nest_prepare!(fp::FVWPatch, nst::FVWRingNest, rd0, rd1)
    kD = fp.kDim; c0 = nst.col0; op = nst.op; g = fp.work.grid
    raf = nst.raf; rbf = nst.rbf
    @inbounds for i in op.ca:op.cb, k in 1:kD
        raf[k, i] = fp.started ? fp.rhod_prev[k, i] : rd0[k, i-c0]
        rbf[k, i] = rd1[k, i-c0]
    end
    for l in nst.links
        if l.role === :parent
            wt_nest_unpack!(fp.U, raf, l.fcols, l.coll)
        else
            wt_nest_ghost!(fp.U, raf, l.blk0, l.blk1, nst.theta, l.ovg, l.scr)
        end
    end
    wt_ring_fill_frozen!(fp.U, raf, g, op)
    for r in (1:(op.ca-1), (op.cb+1):g.ncol), c in r
        @inbounds for k in 1:kD
            rbf[k, c] = raf[k, c]
        end
        @inbounds for m in 1:fp.nmom
            Wm = fp.W[m]
            Wm === nothing || (for k in 1:kD; Wm[k, c] = 0.0; end)
        end
        fp.diffuse && (@inbounds for k in 1:kD; fp.K[k, c] = 0.0; end)
    end
    return nothing
end

# the content (kg) of a register array (nz, nseg, nmom)
function _fvw_nest_content(fp::FVWPatch, M::AbstractArray{Float64,3})
    im = fp.nest.ismass
    s = 0.0
    @inbounds for m in axes(M, ndims(M))
        im[m] || continue
        for j in axes(M, 2)
            for k in axes(M, 1)
                s += fp.work.grid.az.h[k] * M[k, j, m]
            end
        end
    end
    return s
end

# ── Start-up, messages, collar ───────────────────────────────────────────────────────────────

function _fvw_ring_nest_load!(fp::FVWPatch, nst::FVWRingNest, physical, rdbar, rd_slot::Int)
    kD = fp.kDim
    @inbounds for i in nst.op.ca:nst.op.cb
        r0 = (i - nst.col0 - 1) * kD
        for m in 1:fp.nmom, k in 1:kD
            fp.U[m][k, i] = fp.sh.state[r0+k, m]
        end
        for k in 1:kD
            nst.rbf[k, i] = physical[r0+k, rd_slot, 1] + rdbar[k]
        end
    end
    return nothing
end

function _fvw_ring_nest_down(fp::FVWPatch, nst::FVWRingNest, li::Int, dt::Float64, initial::Bool)
    l = nst.links[li]
    l.role === :parent || error("nest register: link $(li) is not a parent link")
    f = l.face
    blk = zeros(fp.kDim, length(l.adj), fp.nmom + 1)
    wt_nest_pack!(blk, fp.U, nst.rbf, l.adj)
    initial && return FVWRingNestDown(zeros(size(f.G)), zeros(size(f.mout)), blk, nothing)
    c = _fvw_nest_content(fp, f.mout)
    l.sent += c; l.lastsent = c
    return FVWRingNestDown(copy(f.G), f.mout ./ dt, blk, _fvw_nest_mix_down(fp, l, dt))
end

function _fvw_ring_nest_up(fp::FVWPatch, nst::FVWRingNest, li::Int, mout, mix)
    l = nst.links[li]
    l.role === :child || error("nest register: link $(li) is not a child link")
    coll = zeros(size(l.coll)); mcoll = zeros(size(l.mcoll))
    wt_nest_restrict!(coll, fp.U, nst.rbf, l.ovr)
    wt_nest_restrict!(mcoll, fp.U, nst.rbf, l.ovm)
    M = mout === nothing ? copy(l.face.mout) : copy(mout)
    c = _fvw_nest_content(fp, M)
    l.lastsent = c
    if mout === nothing
        l.sent += c
        l.received += _fvw_nest_content(fp, l.face.min)
    end
    return FVWRingNestUp(M, coll, mcoll, _fvw_nest_mix_up(fp, l, mix))
end

function fvw_nest_take_down!(fp::FVWPatch, li::Int, msg::FVWRingNestDown; initial::Bool = false)
    l = fp.nest.links[li]
    l.role === :child || error("nest register: link $(li) is not a child link")
    size(msg.blk) == size(l.blk1) && size(msg.G) == size(l.face.G) ||
        error("nest register: the parent's message does not fit this patch's junction")
    initial ? copyto!(l.blk0, msg.blk) : copyto!(l.blk0, l.blk1)
    copyto!(l.blk1, msg.blk)
    copyto!(l.face.G, msg.G)
    copyto!(l.face.rin, msg.rate)
    _fvw_nest_mix_take_down!(l, msg.mix)
    return nothing
end

function fvw_nest_take_up!(fp::FVWPatch, li::Int, msg::FVWRingNestUp, dt::Float64)
    l = fp.nest.links[li]
    l.role === :parent || error("nest register: link $(li) is not a parent link")
    size(msg.coll) == size(l.coll) && size(msg.mcoll) == size(l.mcoll) && size(msg.mout) == size(l.face.rin) ||
        error("nest register: the child's message does not fit this patch's junction")
    copyto!(l.coll, msg.coll); copyto!(l.mcoll, msg.mcoll)
    l.face.rin .= msg.mout ./ dt
    c = _fvw_nest_content(fp, msg.mout)
    l.received += c
    return c + _fvw_nest_mix_take_up!(fp, l, msg.mix, dt)
end

fvw_nest_up_content(fp::FVWPatch, msg::FVWRingNestUp) =
    _fvw_nest_content(fp, msg.mout) + (msg.mix === nothing ? 0.0 : _fvw_nest_content(fp, msg.mix.mout))
fvw_nest_up_energy(fp::FVWPatch, msg::FVWRingNestUp) =
    _cec_register_energy(fp, msg.mout) + (msg.mix === nothing ? 0.0 :
        _fvw_nest_econtent(fp, msg.mix.eout) + _cec_register_energy(fp, msg.mix.mout))

function _fvw_ring_nest_collar!(fp::FVWPatch, nst::FVWRingNest)
    kD = fp.kDim
    for l in nst.links
        l.role === :parent || continue
        @inbounds for (j, pc) in enumerate(l.mcols), m in 1:fp.nmom, k in 1:kD
            fp.sh.state[(pc-1)*kD+k, m] = l.mcoll[k, j, m]
        end
    end
    return nothing
end

# summed by column, as the store sums the patch's water after the step: over the 10^5-10^6 cells of a
# ring patch one running sum differs from it by 1e-13 of the total, which would read as a residual
function wt_total_active(u::AbstractMatrix, g::WTRingGrid, ca::Int, cb::Int)
    s = 0.0
    @inbounds for c in ca:cb
        t = 0.0
        for k in 1:g.nz
            t += _wt_vol(g, k, c) * u[k, c]
        end
        s += t
    end
    return s
end
