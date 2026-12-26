# water_transport_rlr_nest_mix_model.jl -- the model side of the horizontal water mixing across ring
# junctions: how a nested RLR patch runs the exchange of src/water_transport_rlr_nest_mix.jl and what it
# sends, the ring twin of src/water_transport_nest_mix_model.jl (the schedule, the energy and the books
# are described there). Per segment instead of per face; and besides its end ring a patch sends the
# weights with which it interpolates that ring to the segments' midpoints.

# the exchange of one link: `l.other` describes the other patch (its own grid, collar and rings)
function _fvw_ring_nest_mix_build(g::WTRingGrid, face::WTRingOpenFace, l, nmom::Int, mixing::Symbol)
    oth = WTAxis(l.other.xmin, l.other.xmax, l.other.num_cells; cylindrical = true)
    i = _fvw_ring_neighbour_row(l)
    x = WTRingNestMix(g, face, oth.v[i], oth.xg[i], nmom; mixing)
    return FVWRingNestMix(x, fill(NaN, g.nz, l.other.N[i]), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
end

# this patch's end ring at a junction (its columns in the transport grid)
_fvw_ring_end(op::WTRingOpen, side::Int, g::WTRingGrid) =
    (r = side == 1 ? op.ib : op.ia; (g.off[r]+1):(g.off[r]+g.N[r]))

# the parent decides the junction's conductances from its K of the step and the child's latest; a child
# compares with the parent's end ring at the ghost's time level (`l.scr`, `_fvw_ring_nest_prepare!`)
function _fvw_nest_mix_step!(fp::FVWPatch, hd::WTRingHDiff, dt::Float64, threaded::Bool, op::WTRingOpen)
    nst = fp.nest::FVWRingNest
    for l in nst.links
        M = l.mix; M === nothing && continue
        if l.role === :parent
            wt_nest_mix_conductance!(M.x, fp.KH, isnan(first(M.Koth)) ? nothing : M.Koth)
        else
            # the parent's end ring is the block's row next to the junction
            wt_ring_nest_mix_other!(M.x, l.scr, l.side === :right ? 0 : size(l.scr, 2) - size(M.Koth, 2))
        end
    end
    return wt_horizontal_diffusion_open!(fp.U, hd, fp.KH, dt, op, nst.mixes; threaded)
end

# the energy partner inside the patch: the frozen columns are no patch rows, and the ledgers are zero at
# the open segments, their only faces to an active column
function _fvw_nest_hdif_energy_col!(out, cap, fp::FVWPatch, hd::WTRingHDiff, m::Int, ce::Int, i::Int,
                                    dt::Float64)
    nst = fp.nest::FVWRingNest
    kD = fp.kDim; c0 = nst.col0; ca = nst.op.ca; cb = nst.op.cb
    r0 = (i - c0 - 1) * kD
    _wtr_hdif_energy_col!((k, v) -> (@inbounds out[r0+k, 1] += v), hd, m,
                          (k, c) -> ca <= c <= cb ? (@inbounds cap[(c-c0-1)*kD+k, ce]) : 0.0, i, dt)
    return nothing
end

# the energy of the step's exchange at every junction (`_fvw_nest_mix_energy!` per segment): a side's loss
# carries the specific energy of the sector that holds the segment, as inside a patch
function _fvw_ring_nest_mix_energy!(fp::FVWPatch, nst::FVWRingNest, dt::Float64)
    kD = fp.kDim; cap = fp.sh.cap; out = fp.sh.out; g = fp.work.grid
    for l in nst.links
        M = l.mix; M === nothing && continue
        x = M.x
        @inbounds for (j, c) in enumerate(x.own)
            r0 = (c - nst.col0 - 1) * kD; A = g.area[c]
            for k in 1:kD
                e = 0.0
                for m in 1:fp.nmom
                    ce = fp.dcol[m]
                    ce == 0 || (e += cap[r0+k, ce] * x.fout[k, j, m])
                end
                out[r0+k, 1] += dt * (x.ein[k, j] - e) / A
                x.eout[k, j] += dt * e
                x.eind[k, j] += dt * x.ein[k, j]
            end
        end
    end
    return nothing
end

function _fvw_nest_econtent(fp::FVWPatch, e::AbstractMatrix)
    hz = fp.work.grid.az.h
    s = 0.0
    @inbounds for j in axes(e, 2), k in axes(e, 1)
        s += hz[k] * e[k, j]
    end
    return s
end

# ── Messages ─────────────────────────────────────────────────────────────────────────────────

function _fvw_nest_mix_down(fp::FVWPatch, l::FVWRingNestLink, dt::Float64)
    M = l.mix; M === nothing && return nothing
    x = M.x
    M.lastsent = _fvw_nest_content(fp, x.mout); M.sent += M.lastsent
    M.elastsent = _fvw_nest_econtent(fp, x.eout); M.esent += M.elastsent
    return FVWRingNestDownMix(copy(x.C), x.mout ./ dt, x.eout ./ dt,
                              wt_ring_nest_mix_weights!(similar(x.C), fp.hd::WTRingHDiff, x))
end

function _fvw_nest_mix_take_down!(l::FVWRingNestLink, msg)
    M = l.mix; (M === nothing || msg === nothing) && return nothing
    x = M.x
    copyto!(x.C, msg.C); copyto!(x.rin, msg.rate); copyto!(x.ein, msg.erate); copyto!(x.ow, msg.ow)
    return nothing
end

function _fvw_nest_mix_up(fp::FVWPatch, l::FVWRingNestLink, pending)
    M = l.mix; M === nothing && return nothing
    x = M.x
    cols = _fvw_ring_end((fp.nest::FVWRingNest).op, x.side, fp.work.grid)
    u = [fp.U[m][k, c] for k in 1:fp.kDim, c in cols, m in 1:fp.nmom]
    if pending === nothing
        msg = FVWRingNestUpMix(copy(x.mout), copy(x.eout), u, fp.KH[:, cols],
                               wt_ring_nest_mix_weights!(similar(x.C), fp.hd::WTRingHDiff, x))
        M.lastsent = _fvw_nest_content(fp, msg.mout); M.sent += M.lastsent
        M.elastsent = _fvw_nest_econtent(fp, msg.eout); M.esent += M.elastsent
        M.received += _fvw_nest_content(fp, x.min)
        M.ereceived += _fvw_nest_econtent(fp, x.eind)
        return msg
    end
    msg = FVWRingNestUpMix(pending.mout, pending.eout, u, pending.K, pending.ow)
    M.lastsent = _fvw_nest_content(fp, msg.mout); M.elastsent = _fvw_nest_econtent(fp, msg.eout)
    return msg
end

function _fvw_nest_mix_take_up!(fp::FVWPatch, l::FVWRingNestLink, msg, dt::Float64)
    M = l.mix; (M === nothing || msg === nothing) && return 0.0
    x = M.x
    x.rin .= msg.mout ./ dt; x.ein .= msg.eout ./ dt
    copyto!(x.ow, msg.ow); copyto!(M.Koth, msg.K)
    wt_ring_nest_mix_other!(x, msg.u)
    c = _fvw_nest_content(fp, msg.mout)
    M.received += c; M.ereceived += _fvw_nest_econtent(fp, msg.eout)
    return c
end

# ── Restart ──────────────────────────────────────────────────────────────────────────────────

function _fvw_ring_nest_mix_sidecar(fp::FVWPatch, nst::FVWRingNest)
    isempty(nst.mixes) && return NamedTuple()
    ch(f, e) = [l.role === :child ? f(l.mix.x) : e for l in nst.links]
    e2 = zeros(0, 0)
    return (; nest_mix_mout = ch(x -> copy(x.mout), zeros(0, 0, 0)), nest_mix_eout = ch(x -> copy(x.eout), e2),
            nest_mix_K = ch(x -> fp.KH[:, _fvw_ring_end(nst.op, x.side, fp.work.grid)], e2),
            nest_mix_ow = ch(x -> wt_ring_nest_mix_weights!(similar(x.C), fp.hd::WTRingHDiff, x), e2))
end

# `fvw_nest_mix_pending` per link; a cold start's weights are the setup's
function _fvw_ring_nest_mix_pending(model, fp::FVWPatch, nst::FVWRingNest)
    out = map(nst.links) do l
        l.mix === nothing && return nothing
        x = l.mix.x
        n = length(_fvw_ring_end(nst.op, x.side, fp.work.grid))
        return (; mout = zeros(size(x.mout)), eout = zeros(size(x.eout)), K = fill(NaN, fp.kDim, n),
                ow = wt_ring_nest_mix_weights!(similar(x.C), fp.hd::WTRingHDiff, x))
    end
    (isempty(nst.mixes) || !endswith(model.initial_conditions, ".jld2")) && return out
    side = fvw_sidecar_path(model.initial_conditions)
    isfile(side) || return out
    d = JLD2.load(side)                # the interfaces and their segments were checked by `fvw_nest_pending`
    haskey(d, "nest_mix_mout") || return out
    for (i, l) in enumerate(nst.links)
        l.role === :child || continue
        for (k, a) in pairs(out[i])
            s = d["nest_mix_$(k)"][i]
            size(s) == size(a) || error("FV water: the restart sidecar $(side) holds nest_mix_$(k) of shape " *
                                        "$(size(s)) at link $(i), this patch's junction has $(size(a))")
            copyto!(a, s)
        end
        _cec_convert_eout!(out[i].eout, out[i].mout, fp, d)
    end
    return out
end
