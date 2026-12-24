# water_transport_nest_mix.jl -- horizontal water mixing ACROSS a nest interface at the kernel
# level: the diffusive partner of the nest condensate register (src/water_transport_nest.jl).
#
# Inside each patch the mixing is the single patch's (`wt_horizontal_diffusion!`: explicit
# face-flux diffusion of every moment's density on the sub-cells) on the active sub-columns. The
# interface face carries one diffusive flux through the register, on these rules:
#
#   * THE FACE. The two-point flux of the COMPOSITE grid, between the two active end sub-cells
#     that meet at the interface (not the frozen columns): `C (u_own − u_other)`, with the
#     single-patch conductance `C = a_f K_f / d_f`, `d_f = (v_own + v_other)/(2 a_f)`
#     (`WTHFaces`). At a 1:1 junction this is the face the single patch has there.
#   * THE FACE DIFFUSIVITY is one number per face and window, decided by the parent and imposed
#     on the child, as the face's dry-air mass flux is: the single-patch rule, K linearly
#     interpolated between the two mish points that face each other, from the parent's K of its
#     step and the child's latest K. For a K that jumps at the face the flux-continuous value is
#     the distance-weighted SERIES (harmonic) mean `(d_P + d_C)/(d_P/K_P + d_C/K_C)`, and for the
#     Smagorinsky jump `K ∝ Δ²` with `d ∝ Δ` the two are the same number at every refinement
#     ratio r: `(r²·1 + 1·r)/(1 + r) = r = (1 + r)/(r/r² + 1)` (in units of K_C). So the rule
#     needs neither the ratio nor the closure.
#   * THE DONOR AND THE BOUND. A diffusive flux has no upwind side, so each side books ONLY ITS
#     OWN LOSS, `C max(u_own⁺ − u_other⁺, 0)`: on a level and moment where this side is the richer
#     one it is the donor, otherwise it books nothing and takes what the other side books. The
#     loss is at most `C u_own`, a face of the end sub-cell's outflow net: C enters the explicit
#     bound `D_i` of `wt_horizontal_diffusion!` like any other face, whose internal applications
#     keep every sub-cell's loss below half its content. The receiver takes a non-negative rate.
#     Nothing is clamped, no model step is limited, and the face makes no negative.
#   * THE WINDOW. The register's: the parent's loss is delivered to the child over the same
#     window, the child's loss to the parent over the parent's next step (in transit until then).
#     The parent compares with the child's end sub-cell at the window's start, the child with
#     the parent's, interpolated in time (the ghost's time level).
#   * EVERY MOMENT takes the same C, so a family's ratios stay a mixture of the two sides'.
#
# The rule is per face element: a ring junction's mortar segment is the same exchange with the
# segment's area, spacing and two sub-cells in place of the face's.
# (src/water_transport_rlr_nest_mix.jl)

"""
    WTNestMix

The diffusive exchange of one open face ([`WTOpenFace`](@ref)): the geometry of the composite
face (`ad = a_f/d_f`, and `w` the weight of the OTHER patch's mish point in the linear
interpolation of K; the parent's, which decides the conductance), the agreed conductance `C`
(nz; `a_f K_f/d_f`), the other patch's end sub-cell densities `other` (nz, nmom), the delivered
rates `rin` (nz, nmom; ≥ 0) and `ein` (nz; the energy they carry), this patch's own step-mean loss
rate `fout` (nz, nmom), and the books since the last reset: `mout`, `min` (nz, nmom) the content
lost through and delivered at the face, `eout`, `eind` (nz) the energy they carried.
"""
struct WTNestMix
    ad::Float64
    w::Float64
    C::Vector{Float64}
    other::Matrix{Float64}
    rin::Matrix{Float64}
    ein::Vector{Float64}
    fout::Matrix{Float64}
    mout::Matrix{Float64}
    min::Matrix{Float64}
    eout::Vector{Float64}
    eind::Vector{Float64}
end

"""
    WTNestMix(f::WTOpenFace, ax::WTAxis, oth::WTAxis, c_other::Int, nmom) -> WTNestMix

The exchange of open face `f` of axis `ax` with sub-column `c_other` of the other patch's axis
`oth` (the active sub-column on the other side of the interface). The two sub-cells must meet at
the face.
"""
function WTNestMix(f::WTOpenFace, ax::WTAxis, oth::WTAxis, c_other::Int, nmom::Int)
    xf = ax.xf[f.face]
    # the other sub-cell's edge at the interface: its left edge when it lies to the right
    xo = f.side > 0 ? oth.xf[c_other] : oth.xf[c_other+1]
    abs(xo - xf) <= 1e-9 * (abs(xf) + oth.h[c_other]) ||
        error("nest register: the other patch's sub-column $(c_other) (edge $(xo)) does not meet the interface ($(xf))")
    a = ax.a[f.face]
    ad = 2.0 * a * a / (ax.v[f.cell] + oth.v[c_other])
    w = (xf - ax.xg[f.cell]) / (oth.xg[c_other] - ax.xg[f.cell])
    nz = length(f.G)
    return WTNestMix(ad, w, zeros(nz), zeros(nz, nmom), zeros(nz, nmom), zeros(nz),
                     zeros(nz, nmom), zeros(nz, nmom), zeros(nz, nmom), zeros(nz), zeros(nz))
end

"""
    wt_nest_mix_reset!(x::WTNestMix)

Zero the exchange's books: the start of a window.
"""
function wt_nest_mix_reset!(x::WTNestMix)
    fill!(x.mout, 0.0); fill!(x.min, 0.0); fill!(x.eout, 0.0); fill!(x.eind, 0.0)
    return x
end

"""
    wt_nest_mix_conductance!(x, Kown, Kother)

Decide the face's conductance (the parent's, once per window): `C = ad K_f`, `K_f` the linear
interpolation of the two mish points' K to the face, a convex combination.
"""
function wt_nest_mix_conductance!(x::WTNestMix, Kown::AbstractVector, Kother::AbstractVector)
    @inbounds for k in eachindex(x.C)
        ko = Kown[k]; kt = Kother[k]
        (ko >= 0.0 && kt >= 0.0 && isfinite(ko) && isfinite(kt)) ||
            error("nest register: the horizontal diffusivity must be finite and ≥ 0, got $(ko), $(kt)")
        x.C[k] = x.ad * (ko + x.w * (kt - ko))
    end
    return x
end

# this side's loss rate through the face: C (u_own⁺ − u_other⁺)⁺ ≤ C u_own⁺
@inline _wt_mix_loss(C::Float64, own::Float64, other::Float64) =
    C * max(max(own, 0.0) - max(other, 0.0), 0.0)

# Zero the conductances of the faces the cut takes out of the patch's own mixing: the open faces
# and everything beyond them.
function _wt_open_hcond!(hd::WTHDiff, op::WTOpen)
    fL = op.ia; fR = op.ib + 1
    C = hd.Cx
    @inbounds for f in axes(C, 2)
        (f < fL || f > fR || _wt_open_face_at(op, f) !== nothing) || continue
        for k in axes(C, 1)
            C[k, f] = 0.0
        end
    end
    return nothing
end

"""
    wt_horizontal_diffusion_open!(U, hd, K, dt, op, mix; moments, threaded) -> nsub

[`wt_horizontal_diffusion!`](@ref) on a nest-cut slice: the active sub-columns `op.ia:op.ib`
mixed as on one patch, plus the exchange `mix[j]` at each open face `op.faces[j]`: this patch's
own loss `C max(u⁺ − other⁺, 0)`, formed from the application's input like every other face flux
and booked in `mout` (its step mean in `fout`), and the delivered rate `rin`, booked in `min`.
The exchange's conductance is part of its end sub-cell's `D_i`, so the number of internal
applications bounds the sub-cell's whole loss, the open face's included. Frozen sub-columns are
not touched, and the ledger `hd.Fx` is zero at the open faces.
"""
function wt_horizontal_diffusion_open!(U, hd::WTHDiff, K, dt::Float64, op::WTOpen,
                                       mix::AbstractVector{WTNestMix};
                                       moments = 1:hd.nmom, threaded::Bool = false)
    g = hd.grid
    nz, ncol = g.nz, g.ncol
    g.threeD && error("nest register: the 3-D box is not nested")
    length(mix) == length(op.faces) || error("nest register: one diffusive exchange per open face")
    (length(U) == hd.nmom && all(m -> size(U[m]) == (nz, ncol), moments)) ||
        error("water transport: U must hold $(hd.nmom) ($(nz), $(ncol)) moment arrays")
    _wt_hdif_check_K(hd, K)
    _wt_hdif_cond!(hd, K, threaded)
    _wt_open_hcond!(hd, op)
    D = _wt_hdif_dmax(hd, threaded)
    vx = g.ax.v; Cx = hd.Cx
    delivery = false
    @inbounds for (f, x) in zip(op.faces, mix)
        c = f.cell
        for k in 1:nz
            D = max(D, (Cx[k, c] + Cx[k, c+1] + x.C[k]) / vx[c])
        end
        for m in moments, k in 1:nz
            delivery |= x.rin[k, m] != 0.0
        end
        fill!(x.fout, 0.0)
    end
    for m in moments
        fill!(hd.Fx[m], 0.0)
    end
    c = dt * D
    if !(c > 0.0) && !delivery
        hd.nsub[] = 0
        return 0
    end
    nsub = c <= WT_HDIF_CMAX ? 1 : ceil(Int, c / WT_HDIF_CMAX)
    hd.nsub[] = nsub
    dts = dt / nsub
    wgt = 1.0 / nsub
    nfx = _wt_nfx(g)
    for _ in 1:nsub, m in moments
        u = U[m]
        _wt_par!(_wt_ph_hflux!, hd, nfx, threaded, u, hd.Fx[m], wgt, false)
        # the open faces' own losses, from the same input state (S at an open face is scratch)
        @inbounds for (f, x) in zip(op.faces, mix), k in 1:nz
            hd.Sx[k, f.face] = _wt_mix_loss(x.C[k], u[k, f.cell], x.other[k, m])
        end
        _wt_open_hupdate!(hd, op, mix, u, m, dts, wgt, threaded)
    end
    return nsub
end

function _wt_open_hupdate!(hd::WTHDiff, op::WTOpen, mix, u, m::Int, dts::Float64, wgt::Float64,
                           threaded::Bool)
    g = hd.grid; nz = g.nz; vx = g.ax.v; Sx = hd.Sx
    # book the losses, then clear the scratch: the interior update sees closed faces
    @inbounds for (f, x) in zip(op.faces, mix), k in 1:nz
        o = Sx[k, f.face]
        x.fout[k, m] += wgt * o
        x.mout[k, m] += dts * o
        x.min[k, m] += dts * x.rin[k, m]
        Sx[k, f.face] = 0.0
        # the end sub-cell's exchange; its interior faces follow (their fluxes are formed)
        u[k, f.cell] += dts * ((x.rin[k, m] - o) / vx[f.cell])
    end
    _wt_par!(_wt_ph_hupdate!, hd, g.ncol, threaded, u, dts)
    return nothing
end

# ── What a nested patch and its messages hold (src/water_transport_nest_mix_model.jl) ────────

"""
    FVWNestMix

One link's diffusive exchange `x` in the model: the child's latest diffusivity at its end
sub-column as the parent received it (`Koth`; NaN before the first), and the books since the run
started, as [`FVWNestLink`](@ref)'s: the water content and the energy sent through and delivered
at the face, and the latest message's (a child's: in transit).
"""
mutable struct FVWNestMix
    const x::WTNestMix
    const Koth::Vector{Float64}
    sent::Float64
    received::Float64
    lastsent::Float64
    esent::Float64
    ereceived::Float64
    elastsent::Float64
end

"Parent to child, per window: the face's conductance, the parent's loss and its energy as rates."
struct FVWNestDownMix
    C::Vector{Float64}
    rate::Matrix{Float64}
    erate::Vector{Float64}
end

"""
Child to parent, per window: the child's loss and its energy over the window (contents), its end
sub-cell's densities `u` (nz, nmom) at the window's end and that sub-column's latest K.
"""
struct FVWNestUpMix
    mout::Matrix{Float64}
    eout::Vector{Float64}
    u::Matrix{Float64}
    K::Vector{Float64}
end
