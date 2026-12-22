# water_transport_rlr_nest_mix.jl -- horizontal water mixing ACROSS a junction of two ring patches
# at the kernel level: the diffusive partner of the ring register (src/water_transport_rlr.jl, "The
# nest register on rings"), the exchange of src/water_transport_nest_mix.jl per mortar segment.
#
# The rules are that file's, segment by segment: the composite grid's two-point flux between the two
# ACTIVE end sectors that meet at the segment, one conductance per segment, level and window decided
# by the parent, each side booking only its own loss, the other taking it as a non-negative rate. What
# the ring's mortar adds:
#
#   * THE TWO VALUES of variant L (`WTRingHDiff`, mixing = :linear) are each side's own ring
#     interpolated to the segment's midpoint, `u_c + w (u_n - u_c)`. A side's value is formed from
#     its own end ring with the weight ITS OWN patch uses: the end ring travels with the weights,
#     so both patches compare the same two numbers. Under :sector every weight is 0.
#   * THE M-MATRIX CHECK. The neighbour's share `C w u_n` of a side's loss has the wrong sign in the
#     sector's row and must be covered by the azimuthal face between the two, as at an interior
#     segment. An open segment is counted in its end sector's groups like any other, with the
#     composite spacing at setup (`wt_ring_nest_hdiff`) and with the agreed conductance at run time
#     (`_wtr_ph_hguard!`); a failing side falls back to the sector mean. Each patch checks its own
#     side. The booked loss lies between 0 and `C (u_c + w (u_n - u_c))+`, the outflow that check and
#     the bound `D_i` (which holds `C (1 - w)`) are formed for, so an application stays a non-negative
#     combination.
#
# The other patch's ring at a junction is the ring of this patch's frozen row (`wt_ring_nest_grid`),
# so the grid's own mortar geometry (`sL`, `sR`, the midpoint offsets) serves both sides; only the
# other row's radial width and mish radius are not the frozen row's.

"""
    WTRingNestMix

[`WTNestMix`](@ref) at an open ring face ([`WTRingOpenFace`](@ref)), per mortar segment. Geometry:
`own` this patch's end-ring column of each segment, `oc`/`on` the other end ring's cell and the ring
neighbour its value is interpolated toward (counted along that ring), `ow0` the geometric weight,
`ad = |seg| 2 r_f²/(v_own + v_other)`, `wk` the other mish point's weight in the interpolation of K.
Exchange (nz, nseg): the agreed conductance `C`, the other side's interpolation weights `ow`, its
midpoint values `other` (.., nmom), the delivered rates `rin` (.., nmom) and `ein`, this side's
step-mean loss `fout` (.., nmom); the books since the last reset `mout`, `min` (.., nmom), `eout`, `eind`.
"""
struct WTRingNestMix
    side::Int
    segs::UnitRange{Int}
    own::Vector{Int}
    oc::Vector{Int}
    on::Vector{Int}
    ow0::Vector{Float64}
    ad::Vector{Float64}
    wk::Vector{Float64}
    C::Matrix{Float64}
    ow::Matrix{Float64}
    other::Array{Float64,3}
    rin::Array{Float64,3}
    ein::Matrix{Float64}
    fout::Array{Float64,3}
    mout::Array{Float64,3}
    min::Array{Float64,3}
    eout::Matrix{Float64}
    eind::Matrix{Float64}
end

"""
    WTRingNestMix(g, o, vo, xo, nmom; mixing = :linear) -> WTRingNestMix

The exchange at open face `o` of ring grid `g`; `vo`, `xo` are the volume width per radian and the
mish radius of the other patch's end row (the frozen row of `g` has its ring, not its width).
"""
function WTRingNestMix(g::WTRingGrid, o::WTRingOpenFace, vo::Real, xo::Real, nmom::Int; mixing::Symbol = :linear)
    f = o.face; out = o.side == 1
    ri, rf = out ? (f - 1, f) : (f, f - 1)                 # this patch's end row, the frozen one
    own = out ? g.sL : g.sR; oth = out ? g.sR : g.sL; xm = out ? g.xR : g.xL
    a = g.ar.a[f]; r = g.ar.xf[f]
    oc = [oth[s] - g.off[rf] for s in o.segs]
    on = [(xm[s] >= 0.0 ? g.nxt[oth[s]] : g.prv[oth[s]]) - g.off[rf] for s in o.segs]
    ow0 = [mixing === :linear ? 0.5 * abs(xm[s]) : 0.0 for s in o.segs]
    ad = [(g.sb[s] - g.sa[s]) * 2.0 * a * a / (g.ar.v[ri] + vo) for s in o.segs]
    w = (r - g.ar.xg[ri]) / (xo - g.ar.xg[ri])
    0.0 < w < 1.0 || error("nest register: the other patch's end row (r = $(xo)) is not across the junction ($(r))")
    nz = g.nz; n = length(o.segs)
    M() = zeros(nz, n); A() = zeros(nz, n, nmom)
    return WTRingNestMix(o.side, o.segs, [own[s] for s in o.segs], oc, on, ow0, ad, fill(w, n),
                         M(), repeat(reshape(ow0, 1, :), nz), A(), A(), M(), A(), A(), A(), M(), M())
end

function wt_nest_mix_reset!(x::WTRingNestMix)
    fill!(x.mout, 0.0); fill!(x.min, 0.0); fill!(x.eout, 0.0); fill!(x.eind, 0.0)
    return x
end

"""
    wt_nest_mix_conductance!(x::WTRingNestMix, K, Kother)

The junction's conductances (the parent's to decide, once per window): `K` this patch's diffusivity
(nz, columns), `Kother` the other's on its end ring (nz, ring), `nothing` when it has none yet (this
patch's own then stands for both).
"""
function wt_nest_mix_conductance!(x::WTRingNestMix, K::AbstractMatrix, Kother::Union{Nothing,AbstractMatrix})
    @inbounds for j in eachindex(x.own), k in axes(x.C, 1)
        ko = K[k, x.own[j]]
        kt = Kother === nothing ? ko : Kother[k, x.oc[j]]
        (ko >= 0.0 && kt >= 0.0 && isfinite(ko) && isfinite(kt)) ||
            error("nest register: the horizontal diffusivity must be finite and ≥ 0, got $(ko), $(kt)")
        x.C[k, j] = x.ad[j] * (ko + x.wk[j] * (kt - ko))
    end
    return x
end

"""
    wt_ring_nest_mix_other!(x, u, j0 = 0)

The other side's midpoint values `x.other` from its end ring `u` (nz, columns, moments; its first
column is `j0 + 1`), with the weights `x.ow` that patch uses.
"""
function wt_ring_nest_mix_other!(x::WTRingNestMix, u::AbstractArray{Float64,3}, j0::Int = 0)
    @inbounds for m in axes(x.other, ndims(x.other)), j in eachindex(x.oc), k in axes(x.C, 1)
        a = u[k, j0+x.oc[j], m]
        x.other[k, j, m] = a + x.ow[k, j] * (u[k, j0+x.on[j], m] - a)
    end
    return x
end

"""
    wt_ring_nest_mix_weights!(w, hd, x)

This patch's own interpolation weights at the junction in its latest application, what the other
patch needs to form this side's values.
"""
function wt_ring_nest_mix_weights!(w::AbstractMatrix, hd::WTRingHDiff, x::WTRingNestMix)
    W = x.side == 1 ? hd.Wl : hd.Wr
    @inbounds for (j, s) in enumerate(x.segs), k in axes(w, 1)
        w[k, j] = W[k, s]
    end
    return w
end

"""
    wt_ring_nest_hdiff(g, nmom, op, mix; mixing = :linear) -> WTRingHDiff

[`WTRingHDiff`](@ref) of a ring patch cut by `op`, one exchange `mix[j]` per open face `op.faces[j]`:
the open segments carry the composite face's factor, and the setup check of `:linear` runs over the
active sectors with them.
"""
function wt_ring_nest_hdiff(g::WTRingGrid, nmom::Int, op::WTRingOpen, mix::Vector{WTRingNestMix};
                            mixing::Symbol = :linear)
    h = WTRingHDiff(g, nmom; mixing, positivity_check = false)
    for x in mix, (j, s) in enumerate(x.segs)
        h.ar[s] = x.ad[j]
    end
    nfb = mixing === :linear ? _wtr_mm_setup!(h.wL, h.wR, g, h.nL, h.nR, h.wL0, h.wR0, h.al, h.ar, op.ca:op.cb) : 0
    # until the first application the weights in use are the setup's
    for s in 1:g.nseg, k in 1:g.nz
        h.Wl[k, s] = h.wL[s]; h.Wr[k, s] = h.wR[s]
    end
    return WTRingHDiff(g, nmom, h.mixing, h.al, h.ar, h.wr, h.nL, h.nR, h.wL0, h.wR0, h.wL, h.wR, nfb, true,
                       h.Cl, h.Cr, h.Wl, h.Wr, h.Sl, h.Sr, h.Fl, h.Fr, h.nsub, h.nchunk, h.nrevert, h.red_c, h.red_n)
end

# a phase over the range `r` of columns or segments
_wtr_ph_shift!(hd::WTRingHDiff, a::Int, b::Int, f::F, o::Int, args::Vararg{Any,N}) where {F,N} =
    f(hd, a + o, b + o, args...)
_wtr_par_range!(f::F, hd::WTRingHDiff, r::UnitRange{Int}, threaded::Bool, args::Vararg{Any,N}) where {F,N} =
    _wt_par!(_wtr_ph_shift!, hd, length(r), threaded, f, first(r) - 1, args...)

"""
    wt_horizontal_diffusion_open!(U, hd::WTRingHDiff, K, dt, op::WTRingOpen, mix; moments, threaded) -> nsub

[`wt_horizontal_diffusion!`](@ref) on a cut ring grid: the active rows mixed as on one patch, plus the
exchange `mix[j]` at each open face `op.faces[j]`: this patch's own loss `C max(v+ - other+, 0)`, `v` its
midpoint value of the segment, formed from the application's input and booked in `mout` (its step
mean in `fout`), and the delivered rate `rin`, booked in `min`. The open segments count in their end
sectors' bound and M-matrix groups. Frozen rows are not touched; the ledger `hd.Fr` is zero at the open
segments.
"""
function wt_horizontal_diffusion_open!(U, hd::WTRingHDiff, K, dt::Float64, op::WTRingOpen,
                                       mix::Vector{WTRingNestMix};
                                       moments = 1:hd.nmom, threaded::Bool = false)
    g = hd.grid; nz = g.nz
    length(mix) == length(op.faces) && all(j -> mix[j].segs == op.faces[j].segs, eachindex(mix)) ||
        error("nest register: one diffusive exchange per open face, in the faces' order")
    (length(U) == hd.nmom && all(m -> size(U[m]) == (nz, g.ncol), moments)) ||
        error("water transport: U must hold $(hd.nmom) ($(nz), $(g.ncol)) moment arrays")
    _wt_hdif_check_K(hd, K)
    cols = op.ca:op.cb
    segs = g.fseg[op.ia+1]:(g.fseg[op.ib+1]-1)              # the segments between two active rows
    _wtr_par_range!(_wtr_ph_hcond_l!, hd, cols, threaded, K)
    _wtr_par_range!(_wtr_ph_hcond_r!, hd, segs, threaded, K)
    delivery = false
    for x in mix
        @inbounds for (j, s) in enumerate(x.segs), k in 1:nz
            hd.Cr[k, s] = x.C[k, j]
        end
        @inbounds for m in moments, j in eachindex(x.own), k in 1:nz
            delivery |= x.rin[k, j, m] != 0.0
        end
        fill!(x.fout, 0.0)
    end
    fill!(hd.red_c, 0.0)
    if hd.mixing === :sector
        _wtr_par_range!(_wtr_ph_hbound!, hd, cols, threaded)
    else
        fill!(hd.red_n, 0)
        _wtr_par_range!(_wtr_ph_hguard!, hd, cols, threaded)
        hd.nrevert[] = sum(hd.red_n)
        _wtr_par_range!(_wtr_ph_hbound_lin!, hd, cols, threaded)
    end
    c = dt * maximum(hd.red_c)
    for m in moments
        fill!(hd.Fl[m], 0.0); fill!(hd.Fr[m], 0.0)
    end
    if !(c > 0.0) && !delivery
        hd.nsub[] = 0
        return 0
    end
    nsub = c <= WT_HDIF_CMAX ? 1 : ceil(Int, c / WT_HDIF_CMAX)
    hd.nsub[] = nsub
    dts = dt / nsub
    wgt = 1.0 / nsub
    for _ in 1:nsub, m in moments
        u = U[m]
        _wtr_par_range!(_wtr_ph_hflux_l!, hd, cols, threaded, u, hd.Fl[m], wgt)
        if hd.mixing === :sector
            _wtr_par_range!(_wtr_ph_hflux_r!, hd, segs, threaded, u, hd.Fr[m], wgt)
        else
            _wtr_par_range!(_wtr_ph_hflux_r_lin!, hd, segs, threaded, u, hd.Fr[m], wgt)
        end
        for x in mix
            _wtr_open_hloss!(hd, x, u, m, dts, wgt)
        end
        _wtr_par_range!(_wtr_ph_hupdate!, hd, cols, threaded, u, dts)
        # the deliveries (a rate, whatever this patch's K), after every flux was formed
        for x in mix
            @inbounds for (j, c) in enumerate(x.own), k in 1:nz
                r = x.rin[k, j, m]
                u[k, c] += dts * (r / g.area[c])
                x.min[k, j, m] += dts * r
            end
        end
    end
    return nsub
end

# this side's losses at an open face of one application, as the segments' fluxes `Sr` (outward in r), booked
function _wtr_open_hloss!(hd::WTRingHDiff, x::WTRingNestMix, u, m::Int, dts::Float64, wgt::Float64)
    out = x.side == 1
    W = out ? hd.Wl : hd.Wr; nb = out ? hd.nL : hd.nR
    @inbounds for (j, s) in enumerate(x.segs)
        c = x.own[j]; n = nb[s]
        for k in axes(x.C, 1)
            v = u[k, c] + W[k, s] * (u[k, n] - u[k, c])
            o = _wt_mix_loss(x.C[k, j], v, x.other[k, j, m])
            hd.Sr[k, s] = x.side * o
            x.fout[k, j, m] += wgt * o
            x.mout[k, j, m] += dts * o
        end
    end
    return nothing
end

# ── What a nested ring patch and its messages hold (src/water_transport_rlr_nest_mix_model.jl) ────

"""
    FVWRingNestMix

[`FVWNestMix`](@ref) at a ring junction: the exchange `x`, the child's latest diffusivity on its end ring
as the parent received it (`Koth`, (nz, ring); NaN before the first), and the junction's water and
energy books since the run started.
"""
mutable struct FVWRingNestMix
    const x::WTRingNestMix
    const Koth::Matrix{Float64}
    sent::Float64
    received::Float64
    lastsent::Float64
    esent::Float64
    ereceived::Float64
    elastsent::Float64
end

"""
Parent to child, per window: the segments' conductances, the parent's loss and its energy as rates, and
the weights with which the parent interpolates its end ring to the segments' midpoints.
"""
struct FVWRingNestDownMix
    C::Matrix{Float64}
    rate::Array{Float64,3}
    erate::Matrix{Float64}
    ow::Matrix{Float64}
end

"""
Child to parent, per window: the child's loss and its energy over the window (contents), its end ring `u`
(nz, ring, nmom) at the window's end, and that ring's latest K and interpolation weights.
"""
struct FVWRingNestUpMix
    mout::Array{Float64,3}
    eout::Matrix{Float64}
    u::Array{Float64,3}
    K::Matrix{Float64}
    ow::Matrix{Float64}
end
