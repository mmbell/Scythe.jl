# water_transport_nest_mix_model.jl -- the model side of the horizontal water mixing across nest
# interfaces: how a nested `FVWPatch` runs the exchange of src/water_transport_nest_mix.jl (the
# rules are there) and what it sends. The register's own model side (the advective half) is in
# src/water_transport_model.jl; its functions call the ones here at a link whose `mix` exists.
#
# Per window the parent sends the face's conductance, its loss as a rate and the energy that loss
# carried; the child sends its loss of the window, its energy, its end sub-cell and that sub-cell's
# latest diffusivity (`FVWNestDownMix`, `FVWNestUpMix`).
#
# THE ENERGY is the single patch's donor form (`_fvw_hdif_energy_col!`): the water that crosses a
# face carries the specific energy of the sub-cell it leaves into the E_t increment (`out[:, 1]`).
# At the interface that sub-cell is on the side that books the loss, so that side forms the
# energy, takes it off its own E_t and sends it with the water: one energy flux, two books.

# The exchange of one link (`_fvw_nest_build` builds it with the link's open face). `oth` is the other patch's axis (its own grid, collar included).
function _fvw_nest_mix_build(face::WTOpenFace, g::WTGrid, oth::WTAxis, role::Symbol, side::Symbol, nmom::Int)
    NQ = WT_NQ
    # the other patch's active sub-column at the interface: a parent's first nominal one inside its
    # collar, a child's outermost one
    co = role === :child ? (side === :right ? NQ + 1 : oth.n - NQ) : (side === :right ? 1 : oth.n)
    return FVWNestMix(WTNestMix(face, g.ax, oth, co, nmom), fill(NaN, g.nz), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
end

"""
    _fvw_nest_mix_step!(fp, hd, dt, threaded, op)

A nested patch's horizontal water mixing of one step (in place of `wt_horizontal_diffusion!`):
the parent decides each of its faces' conductance from its K of the step and the child's latest;
a child compares with the parent's end sub-cell at the ghost's time level (`l.scr`, which
`_fvw_nest_prepare!` interpolated for this step).
"""
function _fvw_nest_mix_step!(fp::FVWPatch, hd::WTHDiff, dt::Float64, threaded::Bool, op::WTOpen)
    nst = fp.nest
    for l in nst.links
        M = l.mix; M === nothing && continue
        x = M.x; f = l.face
        if l.role === :parent
            Kown = view(fp.KH, :, f.cell)
            # before the child has formed a K (the first window of a cold start) the parent's
            # own value stands for both
            wt_nest_mix_conductance!(x, Kown, isnan(M.Koth[1]) ? Kown : M.Koth)
        else
            j = l.side === :right ? 1 : size(l.scr, 2)
            @inbounds for m in 1:fp.nmom, k in 1:fp.kDim
                x.other[k, m] = l.scr[k, j, m]
            end
        end
    end
    return wt_horizontal_diffusion_open!(fp.U, hd, fp.KH, dt, op, nst.mixes; threaded)
end

"""
    _fvw_nest_hdif_energy_col!(out, cap, fp, hd, m, ce, i, dt)

`_fvw_hdif_energy_col!` at FV sub-column `i` of a nested patch: the patch row of FV column `i` is
`i − col0`, and the open faces (whose ledger is zero, and whose far side is no row of this patch)
are left to `_fvw_nest_mix_energy!`.
"""
function _fvw_nest_hdif_energy_col!(out, cap, fp::FVWPatch, hd::WTHDiff, m::Int, ce::Int, i::Int,
                                    dt::Float64)
    op = fp.nest.op; kD = fp.kDim; c0 = fp.nest.col0
    v = hd.grid.ax.v[i]; F = hd.Fx[m]
    r0 = (i - c0 - 1) * kD
    @inbounds for k in 1:kD
        r = 0.0
        if i > op.ia
            Fl = F[k, i]
            r += (Fl >= 0.0 ? cap[r0-kD+k, ce] : cap[r0+k, ce]) * Fl
        end
        if i < op.ib
            Fr = F[k, i+1]
            r -= (Fr >= 0.0 ? cap[r0+k, ce] : cap[r0+kD+k, ce]) * Fr
        end
        out[r0+k, 1] += dt * r / v
    end
    return nothing
end

"""
    _fvw_nest_mix_energy!(fp, dt)

The energy of the step's exchange at every open face, into the end sub-cell's E_t increment: this
side's loss carries this sub-cell's specific energy (booked in `eout`), the delivery the energy
the other side booked (`ein`, booked in `eind`). After the store formed `out`.
"""
function _fvw_nest_mix_energy!(fp::FVWPatch, dt::Float64)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_mix_energy!(fp, fp.nest, dt)
    nst = fp.nest; kD = fp.kDim; cap = fp.sh.cap; out = fp.sh.out
    for l in nst.links
        M = l.mix; M === nothing && continue
        x = M.x; c = l.face.cell
        v = fp.work.grid.ax.v[c]; r0 = (c - nst.col0 - 1) * kD
        @inbounds for k in 1:kD
            e = 0.0
            for m in 1:fp.nmom
                ce = fp.dcol[m]
                ce == 0 || (e += cap[r0+k, ce] * x.fout[k, m])
            end
            out[r0+k, 1] += dt * (x.ein[k] - e) / v
            x.eout[k] += dt * e
            x.eind[k] += dt * x.ein[k]
        end
    end
    return nothing
end

# the content Σ_k h_k of a face energy column
_fvw_nest_econtent(fp::FVWPatch, e::AbstractVector) =
    (hz = fp.work.grid.az.h; s = 0.0; @inbounds(for k in eachindex(e); s += hz[k] * e[k]; end); s)

# ── Messages ─────────────────────────────────────────────────────────────────────────────────

# parent to child, after the parent's step: the window's conductance, loss rate and energy rate
function _fvw_nest_mix_down(fp::FVWPatch, l::FVWNestLink, dt::Float64)
    M = l.mix; M === nothing && return nothing
    x = M.x
    M.lastsent = _fvw_nest_content(fp, x.mout); M.sent += M.lastsent
    M.elastsent = _fvw_nest_econtent(fp, x.eout); M.esent += M.elastsent
    return FVWNestDownMix(copy(x.C), x.mout ./ dt, x.eout ./ dt)
end

function _fvw_nest_mix_take_down!(l::FVWNestLink, msg)
    M = l.mix; (M === nothing || msg === nothing) && return nothing
    copyto!(M.x.C, msg.C); copyto!(M.x.rin, msg.rate); copyto!(M.x.ein, msg.erate)
    return nothing
end

# child to parent, at the cycle's end (`pending`: the start of a run, what a checkpoint left in
# transit, or zeros), with the child's end sub-cell now and its latest K
function _fvw_nest_mix_up(fp::FVWPatch, l::FVWNestLink, pending)
    M = l.mix; M === nothing && return nothing
    x = M.x; c = l.face.cell; kD = fp.kDim
    u = [fp.U[m][k, c] for k in 1:kD, m in 1:fp.nmom]
    if pending === nothing
        msg = FVWNestUpMix(copy(x.mout), copy(x.eout), u, fp.KH[:, c])
        M.lastsent = _fvw_nest_content(fp, msg.mout); M.sent += M.lastsent
        M.elastsent = _fvw_nest_econtent(fp, msg.eout); M.esent += M.elastsent
        M.received += _fvw_nest_content(fp, x.min)
        M.ereceived += _fvw_nest_econtent(fp, x.eind)
        return msg
    end
    msg = FVWNestUpMix(pending.mout, pending.eout, u, pending.K)
    M.lastsent = _fvw_nest_content(fp, msg.mout); M.elastsent = _fvw_nest_econtent(fp, msg.eout)
    return msg
end

# the parent takes the child's message for its step of `dt`; returns the water content delivered
function _fvw_nest_mix_take_up!(fp::FVWPatch, l::FVWNestLink, msg, dt::Float64)
    M = l.mix; (M === nothing || msg === nothing) && return 0.0
    x = M.x
    x.rin .= msg.mout ./ dt; x.ein .= msg.eout ./ dt
    copyto!(x.other, msg.u); copyto!(M.Koth, msg.K)
    c = _fvw_nest_content(fp, msg.mout)
    M.received += c; M.ereceived += _fvw_nest_econtent(fp, msg.eout)
    return c
end

"""
The TOTAL energy (J per metre of y, or per radian) a child's message `msg` delivers to its parent:
the mixing's, and under the condensate energy carriage `Σ_m c_m` of all its water (advected or
mixed), which left the child with the water. Without the carriage the advective part books none.
"""
fvw_nest_up_energy(fp::FVWPatch, msg::FVWNestUp) =
    _cec_register_energy(fp, msg.mout) + (msg.mix === nothing ? 0.0 :
        _fvw_nest_econtent(fp, msg.mix.eout) + _cec_register_energy(fp, msg.mix.mout))

# ── Restart and census ───────────────────────────────────────────────────────────────────────

# the restart sidecar's entries of the exchange, per link (empty at parent links): the child's last
# window's loss and its energy, in transit at the checkpoint, and its latest K; none without mixing
function _fvw_nest_mix_sidecar(fp::FVWPatch)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_mix_sidecar(fp, fp.nest)
    nst = fp.nest
    isempty(nst.mixes) && return NamedTuple()
    ch(f, e) = [l.role === :child ? f(l) : e for l in nst.links]
    return (; nest_mix_mout = ch(l -> copy(l.mix.x.mout), zeros(0, 0)),
            nest_mix_eout = ch(l -> copy(l.mix.x.eout), zeros(0)),
            nest_mix_K = ch(l -> fp.KH[:, l.face.cell], zeros(0)))
end

"""
    fvw_nest_mix_pending(model, fp) -> Vector

[`fvw_nest_pending`](@ref) for the diffusive exchange: per link `(; mout, eout, K)` from the
restart sidecar, or a cold start's (nothing in transit, no K yet: NaN). A checkpoint written
without horizontal water mixing starts cold.
"""
function fvw_nest_mix_pending(model, fp::FVWPatch)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_mix_pending(model, fp, fp.nest)
    nst = fp.nest; nz = fp.kDim
    out = [(; mout = zeros(nz, fp.nmom), eout = zeros(nz), K = fill(NaN, nz)) for _ in nst.links]
    (isempty(nst.mixes) || !endswith(model.initial_conditions, ".jld2")) && return out
    side = fvw_sidecar_path(model.initial_conditions)
    isfile(side) || return out
    d = JLD2.load(side)                # the interfaces were checked by `fvw_nest_pending`
    haskey(d, "nest_mix_mout") || return out
    for (i, l) in enumerate(nst.links)
        l.role === :child || continue
        copyto!(out[i].mout, d["nest_mix_mout"][i]); copyto!(out[i].eout, d["nest_mix_eout"][i])
        copyto!(out[i].K, d["nest_mix_K"][i])
        _cec_convert_eout!(out[i].eout, out[i].mout, fp, d)
    end
    return out
end

# the exchange's clause of the census line (empty without it)
function _fvw_nest_mix_line(fp::FVWPatch)
    un = _fvw_unit(fp); ue = replace(un, "kg" => "J")
    s = ""
    for l in fp.nest.links
        M = l.mix; M === nothing && continue
        s *= "; mixing $(l.role) side $(l.side): water sent $(M.sent), delivered $(M.received), latest " *
             "$(M.lastsent) $(un), energy sent $(M.esent), delivered $(M.ereceived), latest $(M.elastsent) $(ue)"
    end
    return s
end
