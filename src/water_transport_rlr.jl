# water_transport_rlr.jl -- the physical-space condensate transport on the RLR cylinder
# (spline radius × Fourier azimuth × spline height): the ring-wise sub-cell grid.
#
# Design: reference/Scythe_hydrometeor_transport_implementation.tex, sections sec:rlrct (the
# offline prototype study, tools/hydrometeor_transport_proto/rlr_radial/) and sec:rlrdir.
#
# THE CELLS ARE THE MISH COLUMNS. Ring i (one per radial Gauss point, three per radial spline
# cell) has N_i points at the azimuths λ = o_i + 2π(m−1)/N_i; N_i and the first-point azimuth
# o_i are READ from the Springsteel grid (the present rule is N_i = 4 + 4i with a half-spacing
# origin advance; nothing here assumes it, so capped or stepped ring rules need no change). The
# horizontal cell of column c = off_i + m is the sector [λ − π/N_i, λ + π/N_i] of the radial
# sub-cell row i of the production cylindrical axis (`WTAxis(...; cylindrical = true)`), whose
# volume width per radian is v_i = ω_q Δ r_i, so the cell area is v_i 2π/N_i and every total is
# the model's own census quadrature (the ring Parseval weight 2π/N_i times the radial weight
# ω_q Δ r_i). Each sub-column is one mish column, vertical sub-cells as everywhere else, and
# the patch mish vector reshapes to (nz, Σ N_i) with no copy (RLR order: z fastest, then the
# ring's points, then r).
#
# THE FACES. Azimuthal face c is the east face of cell c (between c and the next point of its
# ring), of area (r_{i+1/2} − r_{i−1/2}) h_z. A radial face between rows i and i+1 is a MORTAR:
# the common refinement of the two rings' partitions, one SEGMENT per overlap of a cell of ring
# i with a cell of ring i+1, of area r_f |segment| h_z; each segment carries ONE flux, so the
# scheme is conservative by construction whatever the two ring counts. The axis (r = 0) has
# no face: ring 1 is N_1 wedges meeting there, and mass crosses the axis through their
# azimuthal faces, with no special case. The outer radius is a wall (no segment).
#
# THE LEDGERS hold area-weighted fluxes (kg s⁻¹ per metre of height for the horizontal ones:
# r_f ∫ρu dλ over a segment, ∫ρv dr over an azimuthal face), the vertical ones flux densities, and
#   ∂ρ/∂t = −(Σ_out Fr − Σ_in Fr + Fl_c − Fl_{c−1})/A_c − (Fz_{k+1} − Fz_k)/h_k .
#
# THE SCHEME (decided by the author, 2026-12-13):
#   * vertical: the production DG-P2 element per column (`_wt_dg_line!`), with its limiter
#     (`:subcell` by default, or the a posteriori FV fallback `:mood_outflow`) and FV sedimentation,
#     exactly as on RiRk; or FV (PLM).
#   * azimuth: flux-form WENO-Z (5th order) per ring and level, Zhang-Shu scaling of the edge
#     values toward the cell mean; `azimuthal = :up7` (linear 7th-order upwind, the option for
#     the high-wavenumber experiment) and `:plm` (the production bounded minmod) are selectable.
#   * radius: FV per ring on the mortar: the donor's face value is q + δ_r + δ_λ, δ_r the
#     limited radial PLM slope (the overlap means of the adjacent rows as the neighbours), δ_λ the
#     PROFILE MORTAR -- the segment mean of the parabola through the donor's azimuthal edge
#     values and its mean -- the sum bounded so the face value lies in [0, 2q]. The radial
#     reconstruction is one function (`_wtr_radial_face`), replaceable by a higher-order one.
#   * positivity: the OUTFLOW NET. After the reconstruction (and, under DG, the fallback) a
#     sub-cell whose lead advective outflow fraction plus the fastest sedimentation fraction of
#     its family would exceed 1 − 10⁻¹² in a forward-Euler stage has every lead outflow flux
#     scaled down to that bound (one flux per face kept: conservative). A lead hole (not a normal
#     positive number) sends nothing. Every stage is then positive, so SSP-RK3 is; nothing is
#     clipped. (With WENO-Z the Zhang-Shu edges keep a stage positive only below a per-face
#     Courant number of 1/12; the net covers the rest. It is inactive for PLM below the
#     production Courant bound.)
#   * families: the production scaled-flux transport (`:upwind` donor ratio, or the `:continuous` /
#     `:limited` second-order bounded face ratio with one λ per donor), on the ring faces.
#   * the dry-air mass flux: the no-Poisson SWEEP closure of the prototype on column integrals
#     (radial from the axis on ring totals, then azimuthal around each ring, the free constant of
#     each ring closest to the first guess), spread down each face by the face dry density, then
#     the production vertical sweep per sub-column; its divergence is the dry density's actual
#     increment, so a constant mixing ratio stays constant to rounding.
#
# Every phase is split over rings, radial segments or columns with one writer per element and
# no sum across a split, so a threaded step is BITWISE the serial one at any thread count (the
# DG fallback is per column here: its flags couple only the vertical faces of one column).
#
# No literal 3 as a trailing index (test/test_slot3_audit.jl): the Gauss count is WT_NQ.

# ── The ring grid ─────────────────────────────────────────────────────────────────────────

# the common refinement of two uniform periodic partitions of M1 and M2 cells, cell m of each
# centred at o + 2π(m−1)/M: (cell of 1, cell of 2, start, end) per segment, the segments in
# angular order (the prototype's, verified there; tools/.../d_core.jl)
_wtr_cellidx(θ, M, o) = mod(round(Int, (θ - o) * M / (2π)), M) + 1
function _wtr_partition(M1::Int, o1::Float64, M2::Int, o2::Float64)
    bp = Float64[0.0]
    for m in 1:M1
        push!(bp, mod(o1 + 2π * (m - 0.5) / M1, 2π))
    end
    for m in 1:M2
        push!(bp, mod(o2 + 2π * (m - 0.5) / M2, 2π))
    end
    sort!(bp)
    u = [bp[1]]
    for b in bp[2:end]
        b - u[end] > 1e-12 && push!(u, b)
    end
    2π - u[end] > 1e-12 ? push!(u, 2π) : (u[end] = 2π)
    segs = Vector{Tuple{Int,Int,Float64,Float64}}()
    for k in 1:(length(u)-1)
        a, b = u[k], u[k+1]
        mid = 0.5 * (a + b)
        p1, p2 = _wtr_cellidx(mid, M1, o1), _wtr_cellidx(mid, M2, o2)
        if !isempty(segs) && segs[end][1] == p1 && segs[end][2] == p2
            segs[end] = (p1, p2, segs[end][begin+2], b)
        else
            push!(segs, (p1, p2, a, b))
        end
    end
    if length(segs) > 1 && segs[1][1] == segs[end][1] && segs[1][2] == segs[end][2]
        last_ = pop!(segs)
        segs[1] = (segs[1][1], segs[1][2], last_[begin+2] - 2π, segs[1][end])
    end
    return segs
end

# Lagrange interpolation of a ring's point values at azimuth λ from its 6 nearest points:
# (the 0-based index of the first stencil point, the 6 weights)
function _wtr_lag6(N::Int, o::Float64, λ::Float64)
    t = mod(λ - o, 2π) / (2π / N)
    m0 = floor(Int, t)
    x = t - m0
    nodes = (-2, -1, 0, 1, 2, 2 + 1)
    w = ntuple(j -> prod((x - nodes[l]) / (nodes[j] - nodes[l]) for l in 1:6 if l != j), 6)
    return m0 - 2, w
end

"""
    WTRingGrid(rmin, rmax, ncells, N, org, az)
    WTRingGrid(rmax, ncells, N, org, az)

The ring-wise sub-cell grid of the RLR cylinder: the radial sub-cell axis of `ncells` uniform
spline cells on `[rmin, rmax]` (`rmin = 0`, the second form, is the disc from the axis;
`rmin > 0` an ANNULUS, whose innermost face, like the outermost, carries no segment: a nest
patch is cut one cell inside its end, at a face that has them, [`WTRingOpen`](@ref)). The axis
is the production cylindrical `WTAxis` (three rows per spline cell,
volume widths `v_i = ω_q Δ r_i` per radian, the faces enclosing them), ring `i` holding `N[i]`
cells centred at `org[i] + 2π(m−1)/N[i]` (read from the Springsteel grid: any ring rule), and
the vertical axis `az`. See the file header for the faces and the ledgers.

Fields: the axes `ar`, `az`; `nr`, `nz`, `ncol`; per ring `N`, `org`, `off` (column offset);
per column `row`, `lam`, `area` (`v_i 2π/N_i`), `nxt`, `prv`; per radial segment `sL` (inner
cell), `sR` (outer cell), `sf` (radial face index, 2..nr), `sa`, `sb` (its angular extent), the
donors' mortar coordinates `xL`, `xR` (the segment midpoint's offset from the cell centre in
half-widths) and `xL2`, `xR2` (the segment mean of ξ² − 1/3); `fseg` (the segments of face f
are `fseg[f]:fseg[f+1]−1`); the CSR lists `outp`/`outs` (segments where a cell is the inner
side) and `inp`/`ins` (the outer side); the first-guess interpolation weights `gr_*` (radial
segments) and `gl_*` (azimuthal faces), CSR over the columns.
"""
struct WTRingGrid <: WTAbstractGrid
    ar::WTAxis
    az::WTAxis
    nr::Int
    nz::Int
    ncol::Int
    N::Vector{Int}
    org::Vector{Float64}
    off::Vector{Int}
    row::Vector{Int}
    lam::Vector{Float64}
    area::Vector{Float64}
    nxt::Vector{Int}
    prv::Vector{Int}
    nseg::Int
    sL::Vector{Int}
    sR::Vector{Int}
    sf::Vector{Int}
    sa::Vector{Float64}
    sb::Vector{Float64}
    xL::Vector{Float64}
    xR::Vector{Float64}
    xL2::Vector{Float64}
    xR2::Vector{Float64}
    fseg::Vector{Int}
    outp::Vector{Int}
    outs::Vector{Int}
    inp::Vector{Int}
    ins::Vector{Int}
    Nmax::Int
    gr_ptr::Vector{Int}
    gr_col::Vector{Int}
    gr_w::Vector{Float64}
    gl_ptr::Vector{Int}
    gl_col::Vector{Int}
    gl_w::Vector{Float64}
end

# the offset of a segment's midpoint from cell c's centre in half-widths, and the segment mean of
# ξ² − 1/3 over it (ξ the cell's half-width coordinate)
function _wtr_segoff(sa, sb, lam, N)
    mid = 0.5 * (sa + sb)
    d = mod(mid - lam + π, 2π) - π
    x = d / (π / N)
    h = 0.5 * (sb - sa) / (π / N)
    a = x - h; b = x + h
    return x, (a * a + a * b + b * b) / 3 - 1 / 3
end

WTRingGrid(rmax::Real, ncells::Integer, N::AbstractVector{<:Integer}, org::AbstractVector{<:Real},
           az::WTAxis) = WTRingGrid(0.0, rmax, ncells, N, org, az)

function WTRingGrid(rmin::Real, rmax::Real, ncells::Integer, N::AbstractVector{<:Integer},
                    org::AbstractVector{<:Real}, az::WTAxis)
    rmax > rmin >= 0 || throw(ArgumentError("the ring grid needs 0 <= rmin < rmax, got [$(rmin), $(rmax)]"))
    ar = WTAxis(rmin, rmax, ncells; cylindrical = true)
    az.cylindrical && throw(ArgumentError("the vertical sub-cell axis cannot be cylindrical"))
    nr = ar.n
    length(N) == nr && length(org) == nr ||
        throw(ArgumentError("the ring grid needs one point count and origin per radial row " *
                            "($(nr)); got $(length(N)) and $(length(org))"))
    all(n -> n >= 6, N) ||
        throw(ArgumentError("every ring needs at least 6 points (the azimuthal stencils); got $(minimum(N))"))
    Nv = collect(Int, N); ov = collect(Float64, org)
    off = zeros(Int, nr)
    for i in 2:nr
        off[i] = off[i-1] + Nv[i-1]
    end
    ncol = off[nr] + Nv[nr]
    row = zeros(Int, ncol); lam = zeros(ncol); area = zeros(ncol)
    nxt = zeros(Int, ncol); prv = zeros(Int, ncol)
    for i in 1:nr, m in 1:Nv[i]
        c = off[i] + m
        row[c] = i
        lam[c] = ov[i] + 2π * (m - 1) / Nv[i]
        area[c] = ar.v[i] * 2π / Nv[i]
        nxt[c] = off[i] + (m == Nv[i] ? 1 : m + 1)
        prv[c] = off[i] + (m == 1 ? Nv[i] : m - 1)
    end
    sL = Int[]; sR = Int[]; sf = Int[]; sa = Float64[]; sb = Float64[]
    fseg = ones(Int, nr + 2)
    for f in 1:(nr+1)
        fseg[f] = length(sL) + 1
        (f == 1 || f == nr + 1) && continue        # the axis (or r_min) and the outer end carry no segment
        for (p1, p2, a, b) in _wtr_partition(Nv[f-1], ov[f-1], Nv[f], ov[f])
            push!(sL, off[f-1] + p1); push!(sR, off[f] + p2); push!(sf, f)
            push!(sa, a); push!(sb, b)
        end
    end
    fseg[nr+2] = length(sL) + 1
    nseg = length(sL)
    xL = zeros(nseg); xR = zeros(nseg); xL2 = zeros(nseg); xR2 = zeros(nseg)
    for s in 1:nseg
        xL[s], xL2[s] = _wtr_segoff(sa[s], sb[s], lam[sL[s]], Nv[row[sL[s]]])
        xR[s], xR2[s] = _wtr_segoff(sa[s], sb[s], lam[sR[s]], Nv[row[sR[s]]])
    end
    cnt_o = zeros(Int, ncol); cnt_i = zeros(Int, ncol)
    for s in 1:nseg
        cnt_o[sL[s]] += 1; cnt_i[sR[s]] += 1
    end
    outp = ones(Int, ncol + 1); inp = ones(Int, ncol + 1)
    for c in 1:ncol
        outp[c+1] = outp[c] + cnt_o[c]; inp[c+1] = inp[c] + cnt_i[c]
    end
    outs = zeros(Int, nseg); ins = zeros(Int, nseg)
    po = outp[1:ncol]; pi_ = inp[1:ncol]
    for s in 1:nseg
        outs[po[sL[s]]] = s; po[sL[s]] += 1
        ins[pi_[sR[s]]] = s; pi_[sR[s]] += 1
    end
    gr_ptr, gr_col, gr_w, gl_ptr, gl_col, gl_w = _wtr_first_guess_weights(ar, Nv, ov, off, row, lam,
                                                                         sf, sa, sb, ncol)
    return WTRingGrid(ar, az, nr, az.n, ncol, Nv, ov, off, row, lam, area, nxt, prv, nseg, sL, sR, sf,
                      sa, sb, xL, xR, xL2, xR2, fseg, outp, outs, inp, ins, maximum(Nv),
                      gr_ptr, gr_col, gr_w, gl_ptr, gl_col, gl_w)
end

# The first-guess interpolation weights (setup). The face values of a mish field are its P2
# Lagrange interpolant in r over the spline cell's three rings (a radial interior sub-face at
# its own radius; a spline-cell face the mean of the two cells' end values -- the production
# rule of `wt_face_values_x!`), each ring's value at an azimuth by 6-point Lagrange
# interpolation of its own points (any N, any origin). A radial segment takes r_f times its
# 2-point Gauss integral over the segment; an azimuthal face the 3-point Gauss integral of the
# radial interpolant over its row (exact for the P2), at the face azimuth.
function _wtr_first_guess_weights(ar::WTAxis, N, org, off, row, lam, sf, sa, sb, ncol)
    NQ = WT_NQ
    nr = ar.n
    Δ = ar.L / (nr ÷ NQ)
    xmin = ar.xf[1]
    # the rings (row indices) and P2 weights of the radial value at face f
    function radial_weights(f)
        out = Tuple{Int,Float64}[]
        j = (f - 1) ÷ NQ + 1                 # the spline cell whose first face is f, or which f is inside
        if mod(f - 1, NQ) != 0               # interior sub-face of cell j
            for p in 1:NQ
                push!(out, (NQ * (j - 1) + p, ar.lf[p, f]))
            end
        else                                  # spline-cell face: the mean of the two extrapolations
            jl = j - 1; jr = j
            both = jl >= 1 && jr <= nr ÷ NQ
            fac = both ? 0.5 : 1.0
            jl >= 1 && for p in 1:NQ
                push!(out, (NQ * (jl - 1) + p, fac * WT_LAG_E1[p]))
            end
            jr <= nr ÷ NQ && for p in 1:NQ
                push!(out, (NQ * (jr - 1) + p, fac * WT_LAG_E0[p]))
            end
        end
        return out
    end
    addw!(d, i, λ, w) = begin
        m0, ws = _wtr_lag6(N[i], org[i], λ)
        for t in 1:6
            c = off[i] + mod(m0 + t - 1, N[i]) + 1
            d[c] = get(d, c, 0.0) + w * ws[t]
        end
    end
    gr_ptr = [1]; gr_col = Int[]; gr_w = Float64[]
    gq = 1 / (2 * sqrt(3.0))
    for s in eachindex(sf)
        f = sf[s]; rf = ar.xf[f]
        d = Dict{Int,Float64}()
        len = sb[s] - sa[s]; mid = 0.5 * (sa[s] + sb[s])
        for (i, wr) in radial_weights(f), λ in (mid - gq * len, mid + gq * len)
            addw!(d, i, λ, rf * 0.5 * len * wr)
        end
        for c in sort!(collect(keys(d)))
            push!(gr_col, c); push!(gr_w, d[c])
        end
        push!(gr_ptr, length(gr_col) + 1)
    end
    gl_ptr = [1]; gl_col = Int[]; gl_w = Float64[]
    for c in 1:ncol
        i = row[c]; j = (i - 1) ÷ NQ + 1
        λf = lam[c] + π / N[i]
        r1 = ar.xf[i]; r2 = ar.xf[i+1]; rL = xmin + (j - 1) * Δ
        d = Dict{Int,Float64}()
        for q in 1:NQ
            r = r1 + WT_GAUSS_ETA[q] * (r2 - r1)
            wq = WT_GAUSS_W[q] * (r2 - r1)
            η = (r - rL) / Δ
            for p in 1:NQ
                addw!(d, NQ * (j - 1) + p, λf, wq * _wt_lag(p, η))
            end
        end
        for cc in sort!(collect(keys(d)))
            push!(gl_col, cc); push!(gl_w, d[cc])
        end
        push!(gl_ptr, length(gl_col) + 1)
    end
    return gr_ptr, gr_col, gr_w, gl_ptr, gl_col, gl_w
end

@inline _wt_vol(g::WTRingGrid, k::Int, c::Int) = @inbounds g.area[c] * g.az.h[k]
@inline _wt_colw(g::WTRingGrid, c::Int) = @inbounds g.area[c]

# ── The azimuthal reconstruction on one ring (the prototype's d_recon.jl, verified there) ──

const WTR_NG = 4                                  # ghost cells each side of the ring buffer
const WTR_UP7 = (-3.0, 25.0, -101.0, 319.0, 214.0, -38.0, 4.0) ./ 420.0
# the end weight of the Gauss-Lobatto rule exact for the scheme's polynomial (the Zhang-Shu
# scaling): 1/12 for degree 4 (WENO), 1/20 for degree 6 (up7)
_wtr_zs_weight(s::Symbol) = s === :wenoz ? 1 / 12 : s === :up7 ? 1 / 20 : 0.0
# a stage's outflow is capped at (1 − 1e-12) of the content: rounding stays non-negative
const WTR_NETCAP = 1.0 - 1.0e-12

@inline function _wtr_weno5z_edge(sm2, sm1, s0, s1, s2)
    eps = 1.0e-6
    p0 = (2sm2 - 7sm1 + 11s0) / 6
    p1 = (-sm1 + 5s0 + 2s1) / 6
    p2 = (2s0 + 5s1 - s2) / 6
    b0 = 13 / 12 * (sm2 - 2sm1 + s0)^2 + 0.25 * (sm2 - 4sm1 + 3s0)^2
    b1 = 13 / 12 * (sm1 - 2s0 + s1)^2 + 0.25 * (sm1 - s1)^2
    b2 = 13 / 12 * (s0 - 2s1 + s2)^2 + 0.25 * (3s0 - 4s1 + s2)^2
    t5 = abs(b0 - b2)
    a0 = 0.1 * (1 + t5 / (b0 + eps)); a1 = 0.6 * (1 + t5 / (b1 + eps)); a2 = 0.3 * (1 + t5 / (b2 + eps))
    return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2)
end

# Zhang-Shu scaling of a cell's edge pair (L, R) toward its mean a (end weight w): a ≤ 0 gives
# both edges 0. Returns (L, R, scaled).
@inline function _wtr_zs_scale(L, R, a, w)
    a > 0.0 || return 0.0, 0.0, false
    qs = (a - w * (L + R)) / (1 - 2w)
    m = min(L, R, qs)
    m >= 0.0 && return L, R, false
    θ = a / (a - m)
    return max(a + θ * (L - a), 0.0), max(a + θ * (R - a), 0.0), true
end

# The edge values (qm: west edge, qp: east edge) of every cell of ring i at level k from the
# mixing ratios q, by `scheme`; `b` is a buffer of length ≥ N + 2 WTR_NG. Returns the number of
# cells the Zhang-Shu scaling changed.
function _wtr_recon_ring!(qm, qp, q, k::Int, off::Int, N::Int, scheme::Symbol, b)
    NG = WTR_NG
    @inbounds for t in (1-NG):(N+NG)
        b[NG+t] = q[k, off+mod1(t, N)]
    end
    if scheme === :plm
        @inbounds for t in 1:N
            a = b[NG+t]
            d = _wt_plm(a, b[NG+t-1], b[NG+t+1], 0.25)
            qp[k, off+t] = a > 0.0 ? a + d : 0.0
            qm[k, off+t] = a > 0.0 ? a - d : 0.0
        end
        return 0
    elseif scheme === :up7
        @inbounds for t in 1:N
            j = NG + t
            R = 0.0; L = 0.0
            for s in 1:7
                R += WTR_UP7[s] * b[j-4+s]; L += WTR_UP7[s] * b[j+4-s]
            end
            qm[k, off+t] = L; qp[k, off+t] = R
        end
    else                                    # :wenoz
        # the smoothness indicators are formed on q / max|q| over the ring (the result does not
        # depend on the units of q and nothing underflows); a ring with max|q| < 1e-250 gets the
        # cell means as its edges
        sc = 0.0
        @inbounds for t in 1:N
            sc = max(sc, abs(b[NG+t]))
        end
        if sc < 1e-250
            @inbounds for t in 1:N
                qp[k, off+t] = b[NG+t]; qm[k, off+t] = b[NG+t]
            end
        else
            isc = 1 / sc
            @inbounds for t in 1:N
                j = NG + t
                qp[k, off+t] = sc * _wtr_weno5z_edge(isc * b[j-2], isc * b[j-1], isc * b[j], isc * b[j+1], isc * b[j+2])
                qm[k, off+t] = sc * _wtr_weno5z_edge(isc * b[j+2], isc * b[j+1], isc * b[j], isc * b[j-1], isc * b[j-2])
            end
        end
    end
    w = _wtr_zs_weight(scheme)
    nz = 0
    @inbounds for t in 1:N
        L, R, s = _wtr_zs_scale(qm[k, off+t], qp[k, off+t], b[NG+t], w)
        s && (nz += 1)
        qm[k, off+t] = L; qp[k, off+t] = R
    end
    return nz
end

# THE RADIAL RECONSTRUCTION (the replaceable piece): the donor's face value on radial segment s
# of a cell with mixing ratio `qc`, radial half-increment `drc` toward the face (+δ_r at its
# outer face, −δ_r at its inner face), azimuthal edges `qmc`, `qpc` and the segment's mortar
# coordinates `x` (midpoint offset) and `x2` (mean of ξ² − 1/3): the profile mortar, the segment
# mean of the parabola through the edges and the mean, a₁ x + a₂ x2 with a₁ = (q₊ − q₋)/2,
# a₂ = 3(q₊ + q₋ − 2q)/4 (exactly the PLM mortar slope when the edges are q ± δ_λ), added to the
# radial slope and bounded so that the face value lies in [0, 2q]; a hole (q ≤ 0) gives 0.
@inline function _wtr_radial_face(qc, drc, qmc, qpc, x, x2)
    a1 = 0.5 * (qpc - qmc)
    a2 = 0.75 * (qpc + qmc - 2 * qc)
    return _wt_face(qc, _wt_bounded_slope(drc + a1 * x + a2 * x2, qc))
end

# ── The work space ────────────────────────────────────────────────────────────────────────

"""
    WTRingWork(grid, nmom, families; reconstruction = :dg, dg_limiter = WT_DG_LIMITER_DEFAULT,
               ratio_reconstruction = WT_RATIO_DEFAULT, azimuthal = :wenoz, vertical_diffusion = false)

Preallocated workspace of one ring-grid transport problem (one RLR patch): `reconstruction`
is the VERTICAL scheme (`:dg`, the DG-P2 element with the a posteriori FV fallback; or `:plm`),
`azimuthal` the ring scheme (`:wenoz`, `:up7`, `:plm`); the radial reconstruction is the limited
PLM with the profile mortar. Field names follow `WTWork` wherever the meaning is the same, so
the column-local operators (the stage update, the vertical diffusion, the trace floor) serve
both. `Gr`/`Gr0` (nz, nseg), `Gl`/`Gl0` (nz, ncol), `Gz` (nz+1, ncol): the step-mean mass
fluxes and their first guesses.
"""
struct WTRingWork <: WTAbstractWork
    grid::WTRingGrid
    nmom::Int
    families::Vector{WTFamily}
    reconstruction::Symbol
    azimuthal::Symbol
    dg_limiter::Symbol
    ratio_recon::Symbol
    Gr::Matrix{Float64}
    Gl::Matrix{Float64}
    Gz::Matrix{Float64}
    Gr0::Matrix{Float64}
    Gl0::Matrix{Float64}
    rhod_a::Matrix{Float64}
    rhod_end::Matrix{Float64}
    rhod_s::Matrix{Float64}
    q::Vector{Matrix{Float64}}
    qm::Vector{Matrix{Float64}}       # leads: azimuthal west-edge values
    qp::Vector{Matrix{Float64}}       # leads: azimuthal east-edge values
    dr::Vector{Matrix{Float64}}       # leads: radial PLM half-increments
    dqz::Vector{Matrix{Float64}}      # leads: vertical PLM half-increments
    Fr::Vector{Matrix{Float64}}       # (nz, nseg) radial segment fluxes
    Fl::Vector{Matrix{Float64}}       # (nz, ncol) azimuthal face fluxes (east face of each cell)
    Fz::Vector{Matrix{Float64}}       # (nz+1, ncol) net upward vertical fluxes
    Fs::Vector{Matrix{Float64}}
    Fsed::Vector{Matrix{Float64}}
    u0::Vector{Matrix{Float64}}
    u1::Vector{Matrix{Float64}}
    R::Vector{Matrix{Float64}}
    hout::Vector{Matrix{Float64}}     # leads: horizontal outflow per unit volume of the stage
    net::Vector{Matrix{Float64}}      # leads: the outflow net's factor θ per sub-cell
    # DG (vertical): the FV fallback ledger of each lead, the element-face fluxes, the flags
    FzL::Vector{Matrix{Float64}}
    Fez::Vector{Matrix{Float64}}
    theta::Vector{Matrix{Float64}}    # (ncz, ncol)
    thetan::Vector{Matrix{Float64}}   # the next iterate of θ inside one fallback sweep
    dg_fallback::Vector{Int}
    dg_cells::Vector{Int}
    dg_map::Vector{Matrix{Float64}}
    # per-column / per-ring counts of the stage (reduced in order after it): DG fallback
    # element-stages, net-scaled cell-stages, Zhang-Shu-scaled cell-stages
    cnt_fb::Matrix{Int}               # (nmom, ncol)
    cnt_net::Matrix{Int}              # (nmom, ncol)
    cnt_zs::Matrix{Int}               # (nmom, nr)
    net_cells::Vector{Int}
    zs_cells::Vector{Int}
    cell_stages::Vector{Int}
    # the limited ratio of the non-lead moments
    rr::Vector{Matrix{Float64}}
    rsr::Vector{Matrix{Float64}}
    rsl::Vector{Matrix{Float64}}
    rsz::Vector{Matrix{Float64}}
    rlam::Vector{Matrix{Float64}}
    # reductions and the closure
    red_c::Vector{Float64}
    red_bad::Vector{Int}
    colRg::Vector{Float64}
    colMt::Vector{Float64}
    colM::Vector{Float64}             # (ncol) column dry-mass rate
    colGr0::Vector{Float64}           # (nseg)
    colGr::Vector{Float64}
    colGl0::Vector{Float64}           # (ncol)
    colGl::Vector{Float64}
    Ur::Vector{Float64}               # (nr+1) radial ring-total fluxes
    nchunk::Base.RefValue{Int}
    # the implicit vertical diffusion (as `WTWork`)
    Fdif::Vector{Matrix{Float64}}
    dKf::Matrix{Float64}
    dA::Matrix{Float64}
    dC::Matrix{Float64}
    dG::Matrix{Float64}
    dB::Matrix{Float64}
    # one ring buffer per thread slot
    rbuf::Vector{Vector{Float64}}
end

function WTRingWork(grid::WTRingGrid, nmom::Int, families::Vector{WTFamily};
                    reconstruction::Symbol = :dg, dg_limiter::Symbol = WT_DG_LIMITER_DEFAULT,
                    ratio_reconstruction::Symbol = WT_RATIO_DEFAULT, azimuthal::Symbol = :wenoz,
                    vertical_diffusion::Bool = false)
    reconstruction in (:plm, :dg) ||
        throw(ArgumentError("the RLR water transport's vertical scheme must be :dg or :plm, got $(reconstruction)"))
    azimuthal in (:wenoz, :up7, :plm) ||
        throw(ArgumentError("the RLR azimuthal scheme must be :wenoz, :up7 or :plm, got $(azimuthal)"))
    ratio_reconstruction in WT_RATIO_SCHEMES ||
        throw(ArgumentError("ratio reconstruction must be one of $(join(repr.(WT_RATIO_SCHEMES), ", ")), got $(repr(ratio_reconstruction))"))
    dg_limiter in (:mood, :mood_outflow, :subcell, :none) ||
        throw(ArgumentError("the RLR DG limiter must be :mood_outflow, :subcell, :mood or :none (the " *
                            ":zhangshu measurement option is the x-z slice's), got $(dg_limiter)"))
    seen = Int[]
    for f in families
        isempty(f.moments) && throw(ArgumentError("empty water-transport family"))
        append!(seen, f.moments)
    end
    sort(seen) == collect(1:nmom) ||
        throw(ArgumentError("water-transport families must partition the moments 1:$(nmom); got $(seen)"))
    nz, ncol, nseg, nr = grid.nz, grid.ncol, grid.nseg, grid.nr
    nz % WT_NQ == 0 || throw(ArgumentError("the vertical axis must hold whole spline cells"))
    ncz = nz ÷ WT_NQ
    dg = reconstruction === :dg
    leads = Set(f.moments[1] for f in families)
    nonleads = Set(m for f in families if length(f.moments) > 1 for m in f.moments[2:end])
    M() = zeros(nz, ncol)
    e0() = zeros(0, 0)
    vm(f) = [f() for _ in 1:nmom]
    vl(f) = [m in leads ? f() : e0() for m in 1:nmom]
    vn(f) = [(ratio_reconstruction !== :upwind && m in nonleads) ? f() : e0() for m in 1:nmom]
    nt = Threads.maxthreadid()
    vd = vertical_diffusion
    return WTRingWork(grid, nmom, families, reconstruction, azimuthal, dg_limiter, ratio_reconstruction,
                      zeros(nz, nseg), M(), zeros(nz + 1, ncol), zeros(nz, nseg), M(),
                      M(), M(), M(),
                      vm(M), vl(M), vl(M), vl(M), vl(M),
                      vm(() -> zeros(nz, nseg)), vm(M), vm(() -> zeros(nz + 1, ncol)),
                      vm(() -> zeros(nz + 1, ncol)), vm(() -> zeros(nz + 1, ncol)),
                      vm(M), vm(M), vm(M), vl(M), vl(M),
                      dg ? vl(() -> zeros(nz + 1, ncol)) : Matrix{Float64}[],
                      dg ? vl(() -> zeros(ncz + 1, ncol)) : Matrix{Float64}[],
                      dg ? vl(() -> ones(ncz, ncol)) : Matrix{Float64}[],
                      dg ? vl(() -> ones(ncz, ncol)) : Matrix{Float64}[],
                      zeros(Int, nmom), zeros(Int, nmom),
                      dg ? vl(() -> zeros(ncz, ncol)) : [e0() for _ in 1:nmom],
                      zeros(Int, nmom, ncol), zeros(Int, nmom, ncol), zeros(Int, nmom, nr),
                      zeros(Int, nmom), zeros(Int, nmom), zeros(Int, nmom),
                      vn(M), vn(M), vn(M), vn(M), vn(M),
                      zeros(nt), zeros(Int, nt), zeros(ncol), zeros(ncol), zeros(ncol),
                      zeros(nseg), zeros(nseg), zeros(ncol), zeros(ncol), zeros(nr + 1), Ref(0),
                      vd ? vm(() -> zeros(nz + 1, ncol)) : Matrix{Float64}[],
                      vd ? zeros(nz + 1, ncol) : zeros(0, 0),
                      vd ? M() : zeros(0, 0), vd ? M() : zeros(0, 0),
                      vd ? M() : zeros(0, 0), vd ? M() : zeros(0, 0),
                      [zeros(grid.Nmax + 2 * WTR_NG) for _ in 1:nt])
end

# ── The cut grid (a nest patch) ───────────────────────────────────────────────────────────

"""
    WTRingOpenFace

One OPEN radial face of a ring grid cut by a nest interface, the ring twin of
[`WTOpenFace`](@ref): `side` (`+1` the outer end of the active rows, `-1` the inner end), the
radial face index `face` (`2..nr`), its mortar segments `segs`, whether this patch's closure
decides its dry-air mass flux (`free`, the parent side) or takes it as given (imposed, the child
side), and `G` (nz, length(segs)) the segments' step-mean mass fluxes `r_f ∫ ρ_d u dλ`, outward
in r positive: the imposed ones, or after a closure the decided ones. The flux is PER SEGMENT; a
uniform rate `ε` absorbs only the ring total of a mismatch, never its azimuthal structure.

The nest register's ledgers (nz, length(segs), nmom), all zero moments without a register: `rin`
the delivered inflow RATE into the active rows (≥ 0, the other patch's booked outflow over its
window's length), `mout` and `min` the time integrals of the advective outflow and inflow since
[`wt_open_reset!`](@ref) (≥ 0). Per segment, in the unit of the radial segment fluxes, so the two
patches of a junction, whose mortar is one ([`wt_ring_nest_grid`](@ref)), book the same numbers.
They hold the ADVECTIVE flux of `wt_ssprk3!` only; the horizontal mixing's flux across the face has
its own ([`WTRingNestMix`](@ref)).
"""
struct WTRingOpenFace
    side::Int
    face::Int
    segs::UnitRange{Int}
    free::Bool
    G::Matrix{Float64}
    rin::Array{Float64,3}
    mout::Array{Float64,3}
    min::Array{Float64,3}
end

"""
    WTRingOpen(g::WTRingGrid; left = 0, right = 0, left_free = true, right_free = true, nmom = 0)

The nest cut of a ring grid: the innermost `left` and outermost `right` rows are FROZEN (whole
spline cells), the rows `ia:ib` between them (columns `ca:cb`) ACTIVE, with an open face at each
cut end. The frozen rows carry no mass flux but the open face's, are not transported and keep the
values the caller gives them (density and dry density) through every stage; they serve the
radial reconstruction of the active end row. An uncut end is the axis or a wall.

`nmom = 0`: no register, the frozen rows are the donor of the face's water where the mass flux
points into the active rows. `nmom > 0` (the work space's moment count): the NEST REGISTER, the
faces' books `rin`, `mout`, `min`: the water that enters is what the other patch booked out, never a
flux formed from the frozen rows (see "The nest register on rings" below).
"""
struct WTRingOpen
    ia::Int
    ib::Int
    ca::Int
    cb::Int
    faces::Vector{WTRingOpenFace}
end

function WTRingOpen(g::WTRingGrid; left::Int = 0, right::Int = 0,
                    left_free::Bool = true, right_free::Bool = true, nmom::Int = 0)
    (left >= 0 && right >= 0 && left % WT_NQ == 0 && right % WT_NQ == 0) ||
        throw(ArgumentError("the frozen rows of a cut ring grid must be whole spline cells, got $(left) and $(right)"))
    ia = left + 1; ib = g.nr - right
    ia <= ib || throw(ArgumentError("a cut ring grid needs active rows: $(left) + $(right) of $(g.nr) are frozen"))
    faces = WTRingOpenFace[]
    for (cut, side, f, free) in ((left > 0, -1, ia, left_free), (right > 0, 1, ib + 1, right_free))
        cut || continue
        sg = g.fseg[f]:(g.fseg[f+1]-1)
        book() = zeros(g.nz, length(sg), nmom)
        push!(faces, WTRingOpenFace(side, f, sg, free, zeros(g.nz, length(sg)), book(), book(), book()))
    end
    return WTRingOpen(ia, ib, g.off[ia] + 1, g.off[ib] + g.N[ib], faces)
end

# the index in `op.faces` of the open face at radial face `f`, 0 when there is none (an index, not
# the face or `nothing`: that union would be boxed, and the step allocates nothing)
function _wtr_open_index(op::WTRingOpen, f::Int)
    for j in eachindex(op.faces)
        op.faces[j].face == f && return j
    end
    return 0
end

# the active columns (rows) of a grid, cut or not
@inline _wtr_cols(g::WTRingGrid, ::Nothing) = 1:g.ncol
@inline _wtr_cols(::WTRingGrid, op::WTRingOpen) = op.ca:op.cb
@inline _wtr_rows(g::WTRingGrid, ::Nothing) = 1:g.nr
@inline _wtr_rows(::WTRingGrid, op::WTRingOpen) = op.ia:op.ib

# a frozen column: its end dry density is its start density
function _wtr_open_rhoend!(work::WTRingWork, op::WTRingOpen)
    ra = work.rhod_a; re = work.rhod_end; g = work.grid
    @inbounds for r in (1:(op.ca-1), (op.cb+1):g.ncol), c in r, k in 1:g.nz
        re[k, c] = ra[k, c]
    end
    return nothing
end

_wt_open_rhoend!(work::WTRingWork, op::WTRingOpen) = _wtr_open_rhoend!(work, op)

# the frozen columns keep the step's input through a stage (the next stage's input after stages
# 1 and 2, the result after the last), and nothing falls out of them
function _wtr_open_freeze!(work::WTRingWork, op::WTRingOpen, U, last_stage::Bool)
    g = work.grid
    for m in 1:work.nmom
        u0 = work.u0[m]; dst = last_stage ? U[m] : work.u1[m]; Fs = work.Fsed[m]
        @inbounds for r in (1:(op.ca-1), (op.cb+1):g.ncol), c in r
            for k in 1:g.nz
                dst[k, c] = u0[k, c]
            end
            for k in 1:(g.nz+1)
                Fs[k, c] = 0.0
            end
        end
    end
    return nothing
end

# ── The first guess and given fluxes ──────────────────────────────────────────────────────

"""
    wt_ring_first_guess!(work, rhou, rhov)

The closure's first guesses from the mish values (nz, ncol) of the radial and azimuthal dry
mass fluxes `ρ_d u`, `ρ_d v`: `work.Gr0` (each radial segment's `r_f ∫ ρ_d u dλ`) and `work.Gl0`
(each azimuthal face's `∫ ρ_d v dr`), by the P2-in-r, 6-point-in-λ interpolation of the grid's
first-guess weights.
"""
function wt_ring_first_guess!(work::WTRingWork, rhou::AbstractMatrix, rhov::AbstractMatrix;
                              threaded::Bool = false)
    _wt_par!(_wtr_ph_fg_seg!, work, work.grid.nseg, threaded, rhou)
    _wt_par!(_wtr_ph_fg_col!, work, work.grid.ncol, threaded, rhov)
    return work
end
function _wtr_ph_fg_seg!(work::WTRingWork, s1::Int, s2::Int, rhou)
    g = work.grid; nz = g.nz; G = work.Gr0
    @inbounds for s in s1:s2
        for k in 1:nz
            v = 0.0
            for t in g.gr_ptr[s]:(g.gr_ptr[s+1]-1)
                v += g.gr_w[t] * rhou[k, g.gr_col[t]]
            end
            G[k, s] = v
        end
    end
    return nothing
end
function _wtr_ph_fg_col!(work::WTRingWork, c1::Int, c2::Int, rhov)
    g = work.grid; nz = g.nz; G = work.Gl0
    @inbounds for c in c1:c2
        for k in 1:nz
            v = 0.0
            for t in g.gl_ptr[c]:(g.gl_ptr[c+1]-1)
                v += g.gl_w[t] * rhov[k, g.gl_col[t]]
            end
            G[k, c] = v
        end
    end
    return nothing
end

"""
    wt_set_fluxes!(work::WTRingWork, Gr, Gl, Gz, rhod_a)

Install given step-mean mass fluxes (no closure): `Gr` (nz, nseg) area-weighted radial segment
fluxes, `Gl` (nz, ncol) azimuthal face fluxes, `Gz` (nz+1, ncol) vertical flux densities.
"""
function wt_set_fluxes!(work::WTRingWork, Gr::AbstractMatrix, Gl::AbstractMatrix,
                        Gz::AbstractMatrix, rhod_a::AbstractMatrix)
    copyto!(work.Gr, Gr); copyto!(work.Gl, Gl); copyto!(work.Gz, Gz)
    copyto!(work.rhod_a, rhod_a)
    return work
end

# ── The dry-air mass closure (the sweep; no Poisson solve) ─────────────────────────────────

"""
    wt_mass_closure!(work::WTRingWork, rhod_a, rhod_b, dt; threaded = false) -> ε

The ring grid's closure: step-mean fluxes `work.Gr`, `work.Gl`, `work.Gz` whose divergence is
`(ρ_d^b − ρ_d^a)/Δt − ε ρ_d^a` on every sub-cell, from the first guesses `work.Gr0`, `work.Gl0`
(`wt_ring_first_guess!`). On column integrals: (1) RADIAL from the axis on ring totals (no flux
at r = 0), the correction of each radial face spread over its segments in proportion to their
arc length; (2) AZIMUTHAL around each ring, a cumulative sum whose free constant is closest in
least squares to the first guess; each column correction spread down its face by the face dry
density; (3) the production vertical sweep per sub-column, the lid set to an exact zero. `ε`,
the domain's relative dry-mass residual rate, is returned (the outer radius is a wall).
A cut grid (`open`, [`WTRingOpen`](@ref)): the same sweep on the active rows, seeded at an end
whose total is known (`_wtr_mass_closure_open!`).
"""
function wt_mass_closure!(work::WTRingWork, rhod_a::AbstractMatrix, rhod_b::AbstractMatrix,
                          dt::Float64; threaded::Bool = false,
                          open::Union{Nothing,WTRingOpen} = nothing)
    g = work.grid
    copyto!(work.rhod_a, rhod_a)
    open === nothing || return _wtr_mass_closure_open!(work, rhod_b, dt, open, threaded)
    _wt_par!(_wt_cl_colsums!, work, g.ncol, threaded, rhod_b)
    Rg = 0.0; Mt = 0.0
    @inbounds for c in 1:g.ncol
        Rg += g.area[c] * work.colRg[c]
        Mt += g.area[c] * work.colMt[c]
    end
    ε = (Rg / dt) / Mt
    _wt_par!(_wtr_cl_colrate!, work, g.ncol, threaded, rhod_b, dt, ε)
    _wt_par!(_wtr_cl_segcol!, work, g.nseg, threaded)
    # (1) the radial sweep on ring totals, from the axis
    U = work.Ur
    U[1] = 0.0
    @inbounds for i in 1:g.nr
        s = 0.0
        for c in (g.off[i]+1):(g.off[i]+g.N[i])
            s += g.area[c] * work.colM[c]
        end
        U[i+1] = U[i] - s
    end
    U[g.nr+1] = 0.0                # the wall; rounding-level by construction of ε
    @inbounds for f in 2:g.nr
        S0 = 0.0; L = 0.0
        for s in g.fseg[f]:(g.fseg[f+1]-1)
            S0 += work.colGr0[s]; L += g.sb[s] - g.sa[s]
        end
        dU = (U[f] - S0) / L
        for s in g.fseg[f]:(g.fseg[f+1]-1)
            work.colGr[s] = work.colGr0[s] + dU * (g.sb[s] - g.sa[s])
        end
    end
    _wt_par!(_wtr_cl_segspread!, work, g.nseg, threaded)
    # (2) the azimuthal sweep, ring by ring
    _wt_par!(_wtr_cl_ring!, work, g.nr, threaded)
    _wt_par!(_wtr_cl_azspread!, work, g.ncol, threaded)
    # (3) the vertical sweep per sub-column
    _wt_par!(_wtr_cl_vertical!, work, g.ncol, threaded, rhod_b, dt, ε)
    return ε
end

# The closure of a cut ring grid (`_wt_mass_closure_open!`'s rules, on ring totals). An end of the
# active rows is KNOWN (the axis or a wall: total 0; an imposed open face: the total of its `G`)
# or FREE. Both known: `ε` closes the global budget; one free: `ε = 0`, the sweep runs from the
# known end and the free face takes the total the active rows' dry-mass change implies; both
# free: `ε = 0`, the constant closest to the two first-guess totals. An imposed face keeps its
# segment fluxes exactly; a free one keeps its first guess's azimuthal structure plus the uniform
# per-length correction of every interior face, written back into its `G`. What an imposed flux
# carries at k ≥ 1 beyond the row's own budget is closed by the azimuthal sweep of the ONE
# adjacent ring. Frozen rows carry no other flux.
function _wtr_mass_closure_open!(work::WTRingWork, rhod_b, dt::Float64, op::WTRingOpen, threaded::Bool)
    g = work.grid; nz = g.nz; hz = g.az.h
    fL = op.ia; fR = op.ib + 1
    jL = _wtr_open_index(op, fL); jR = _wtr_open_index(op, fR)
    impL = jL > 0 && !op.faces[jL].free; impR = jR > 0 && !op.faces[jR].free
    knownL = jL == 0 || impL
    knownR = jR == 0 || impR
    UL = impL ? _wtr_open_total(op.faces[jL], hz) : 0.0
    UR = impR ? _wtr_open_total(op.faces[jR], hz) : 0.0
    _wt_par!(_wt_cl_colsums!, work, g.ncol, threaded, rhod_b)
    Rg = 0.0; Mt = 0.0
    @inbounds for c in op.ca:op.cb
        Rg += g.area[c] * work.colRg[c]
        Mt += g.area[c] * work.colMt[c]
    end
    ε = (knownL && knownR) ? ((UR - UL) + Rg / dt) / Mt : 0.0
    _wt_par!(_wtr_cl_colrate!, work, g.ncol, threaded, rhod_b, dt, ε)
    _wt_par!(_wtr_cl_segcol!, work, g.nseg, threaded)
    U = work.Ur
    # the target's ring totals (one per active row, in colRg, which is free once ε is formed)
    @inbounds for i in op.ia:op.ib
        s = 0.0
        for c in (g.off[i]+1):(g.off[i]+g.N[i])
            s += g.area[c] * work.colM[c]
        end
        work.colRg[i] = s
    end
    @inbounds if knownL
        U[fL] = UL
        for i in op.ia:op.ib
            U[i+1] = U[i] - work.colRg[i]
        end
        knownR && (U[fR] = UR)                  # rounding-level by construction of ε
    elseif knownR
        U[fR] = UR
        for i in op.ib:-1:op.ia
            U[i] = U[i+1] + work.colRg[i]
        end
    else
        S = 0.0
        for i in op.ia:op.ib
            S += work.colRg[i]
        end
        U[fL] = 0.5 * ((_wtr_seg_total(work, op.faces[jL].segs) + _wtr_seg_total(work, op.faces[jR].segs)) + S)
        for i in op.ia:op.ib
            U[i+1] = U[i] - work.colRg[i]
        end
    end
    @inbounds for f in 2:g.nr
        sg = g.fseg[f]:(g.fseg[f+1]-1)
        imposed = (f == fL && impL) ? jL : (f == fR && impR) ? jR : 0
        if f < fL || f > fR
            for s in sg
                work.colGr[s] = 0.0
            end
        elseif imposed > 0
            G = op.faces[imposed].G
            for (j, s) in enumerate(sg)
                u = 0.0
                for k in 1:nz
                    u += hz[k] * G[k, j]
                end
                work.colGr[s] = u
            end
        else
            S0 = 0.0; L = 0.0
            for s in sg
                S0 += work.colGr0[s]; L += g.sb[s] - g.sa[s]
            end
            dU = (U[f] - S0) / L
            for s in sg
                work.colGr[s] = work.colGr0[s] + dU * (g.sb[s] - g.sa[s])
            end
        end
    end
    _wt_par!(_wtr_cl_segspread!, work, g.nseg, threaded)
    Gr = work.Gr
    @inbounds for f in 2:g.nr
        (fL <= f <= fR) && continue
        for s in g.fseg[f]:(g.fseg[f+1]-1), k in 1:nz
            Gr[k, s] = 0.0
        end
    end
    @inbounds for o in op.faces, (j, s) in enumerate(o.segs), k in 1:nz
        o.free ? (o.G[k, j] = Gr[k, s]) : (Gr[k, s] = o.G[k, j])
    end
    _wt_par!(_wtr_cl_ring_open!, work, op.ib - op.ia + 1, threaded, op.ia - 1)
    _wt_par!(_wtr_cl_azspread!, work, g.ncol, threaded)
    _wt_par!(_wtr_cl_vertical!, work, g.ncol, threaded, rhod_b, dt, ε)
    @inbounds for r in (1:(op.ca-1), (op.cb+1):g.ncol), c in r
        for k in 1:nz
            work.Gl[k, c] = 0.0
        end
        for k in 1:(nz+1)
            work.Gz[k, c] = 0.0
        end
    end
    return ε
end

# the column ring total of an open face's given fluxes, and of its first guess
function _wtr_open_total(o::WTRingOpenFace, hz)
    u = 0.0
    @inbounds for j in axes(o.G, 2), k in axes(o.G, 1)
        u += hz[k] * o.G[k, j]
    end
    return u
end
function _wtr_seg_total(work::WTRingWork, segs::UnitRange{Int})
    u = 0.0
    @inbounds for s in segs
        u += work.colGr0[s]
    end
    return u
end
_wtr_cl_ring_open!(work::WTRingWork, r1::Int, r2::Int, i0::Int) = _wtr_cl_ring!(work, i0 + r1, i0 + r2)

function _wt_cl_colsums!(work::WTRingWork, i1::Int, i2::Int, rhod_b)
    hz = work.grid.az.h; ra = work.rhod_a
    @inbounds for i in i1:i2
        s = 0.0; m = 0.0
        for k in 1:work.grid.nz
            s += hz[k] * (rhod_b[k, i] - ra[k, i])
            m += hz[k] * ra[k, i]
        end
        work.colRg[i] = s
        work.colMt[i] = m
    end
    return nothing
end

function _wtr_cl_colrate!(work::WTRingWork, c1::Int, c2::Int, rhod_b, dt::Float64, ε::Float64)
    g = work.grid; nz = g.nz; hz = g.az.h; ra = work.rhod_a; Gl0 = work.Gl0
    @inbounds for c in c1:c2
        s = 0.0; u = 0.0
        for k in 1:nz
            s += hz[k] * ((rhod_b[k, c] - ra[k, c]) / dt - ε * ra[k, c])
            u += hz[k] * Gl0[k, c]
        end
        work.colM[c] = s
        work.colGl0[c] = u
    end
    return nothing
end

function _wtr_cl_segcol!(work::WTRingWork, s1::Int, s2::Int)
    g = work.grid; nz = g.nz; hz = g.az.h; G0 = work.Gr0
    @inbounds for s in s1:s2
        u = 0.0
        for k in 1:nz
            u += hz[k] * G0[k, s]
        end
        work.colGr0[s] = u
    end
    return nothing
end

function _wtr_cl_segspread!(work::WTRingWork, s1::Int, s2::Int)
    g = work.grid; nz = g.nz; hz = g.az.h; ra = work.rhod_a
    @inbounds for s in s1:s2
        _wt_cl_face!(work.Gr, work.Gr0, ra, hz, nz, s, g.sL[s], g.sR[s], work.colGr[s], work.colGr0[s])
    end
    return nothing
end

# rings r1:r2: the column azimuthal fluxes Gl[c] (east face of c) closing every column's budget
# given the radial column fluxes, the constant closest to the first guess
function _wtr_cl_ring!(work::WTRingWork, r1::Int, r2::Int)
    g = work.grid
    G = work.colGl; G0 = work.colGl0; Gr = work.colGr
    @inbounds for i in r1:r2
        o = g.off[i]; N = g.N[i]
        acc = 0.0
        for m in 1:N
            c = o + m
            rin = 0.0
            for t in g.inp[c]:(g.inp[c+1]-1)
                rin += Gr[g.ins[t]]
            end
            for t in g.outp[c]:(g.outp[c+1]-1)
                rin -= Gr[g.outs[t]]
            end
            acc += rin - g.area[c] * work.colM[c]
            G[c] = acc
        end
        K = 0.0
        for m in 1:N
            K += G0[o+m] - G[o+m]
        end
        K /= N
        for m in 1:N
            G[o+m] += K
        end
    end
    return nothing
end

function _wtr_cl_azspread!(work::WTRingWork, c1::Int, c2::Int)
    g = work.grid; nz = g.nz; hz = g.az.h; ra = work.rhod_a
    @inbounds for c in c1:c2
        _wt_cl_face!(work.Gl, work.Gl0, ra, hz, nz, c, c, g.nxt[c], work.colGl[c], work.colGl0[c])
    end
    return nothing
end

# the horizontal net outflow of sub-cell (k, c) per unit volume, from the mass-flux ledgers
@inline function _wtr_hdiv(g::WTRingGrid, Gr, Gl, k::Int, c::Int)
    s = 0.0
    @inbounds begin
        for t in g.outp[c]:(g.outp[c+1]-1)
            s += Gr[k, g.outs[t]]
        end
        for t in g.inp[c]:(g.inp[c+1]-1)
            s -= Gr[k, g.ins[t]]
        end
        s += Gl[k, c] - Gl[k, g.prv[c]]
        return s / g.area[c]
    end
end

function _wtr_cl_vertical!(work::WTRingWork, c1::Int, c2::Int, rhod_b, dt::Float64, ε::Float64)
    g = work.grid; nz = g.nz; hz = g.az.h; ra = work.rhod_a; Gz = work.Gz
    @inbounds for c in c1:c2
        Gz[1, c] = 0.0
        for k in 1:nz
            r = (rhod_b[k, c] - ra[k, c]) / dt - ε * ra[k, c]
            Gz[k+1, c] = Gz[k, c] - hz[k] * (r + _wtr_hdiv(g, work.Gr, work.Gl, k, c))
        end
        Gz[nz+1, c] = 0.0
    end
    return nothing
end

# ── The step ──────────────────────────────────────────────────────────────────────────────

function _wt_ph_rhoend!(work::WTRingWork, c1::Int, c2::Int, dt::Float64)
    g = work.grid; hz = g.az.h
    ra = work.rhod_a; re = work.rhod_end; Gz = work.Gz
    @inbounds for c in c1:c2, k in 1:g.nz
        re[k, c] = ra[k, c] - dt * (_wtr_hdiv(g, work.Gr, work.Gl, k, c) + (Gz[k+1, c] - Gz[k, c]) / hz[k])
    end
    return nothing
end

# the dry-mass outflow of sub-cell (k, c) per unit volume
@inline function _wtr_outflow(g::WTRingGrid, Gr, Gl, Gz, k::Int, c::Int)
    o = 0.0
    @inbounds begin
        for t in g.outp[c]:(g.outp[c+1]-1)
            o += max(Gr[k, g.outs[t]], 0.0)
        end
        for t in g.inp[c]:(g.inp[c+1]-1)
            o += max(-Gr[k, g.ins[t]], 0.0)
        end
        o += max(Gl[k, c], 0.0) + max(-Gl[k, g.prv[c]], 0.0)
        return o / g.area[c] + (max(Gz[k+1, c], 0.0) + max(-Gz[k, c], 0.0)) / g.az.h[k]
    end
end

"""
    wt_courant(work::WTRingWork, W, dt) -> c

The ring grid's outflow Courant number (the `WTWork` measure: the dry-mass outflow over every
face of a sub-cell over its dry density, the lesser of the start and end value, plus the
fastest fall speed over the cell height). On a cut grid (`open`) over the active sub-cells.
"""
function wt_courant(work::WTRingWork, W, dt::Float64; threaded::Bool = false,
                    open::Union{Nothing,WTRingOpen} = nothing)
    fill!(work.red_c, 0.0); fill!(work.red_bad, 0)
    cols = _wtr_cols(work.grid, open)
    _wt_par!(_wtr_ph_courant!, work, length(cols), threaded, W, dt, first(cols) - 1)
    for c in eachindex(work.red_bad)
        b = work.red_bad[c]
        b == 0 && continue
        k = mod1(b, work.grid.nz); i = (b - 1) ÷ work.grid.nz + 1
        rd = min(work.rhod_a[k, i], work.rhod_end[k, i])
        error("water transport: non-positive dry density $(rd) at sub-cell ($(k), column $(i))")
    end
    return maximum(work.red_c)
end

function _wtr_ph_courant!(work::WTRingWork, c1::Int, c2::Int, W, dt::Float64, c0::Int)
    g = work.grid; hz = g.az.h
    slot = Threads.threadid()
    cm = 0.0
    @inbounds for c in (c0+c1):(c0+c2), k in 1:g.nz
        out = _wtr_outflow(g, work.Gr, work.Gl, work.Gz, k, c)
        rd = min(work.rhod_a[k, c], work.rhod_end[k, c])
        if !(rd > 0.0)
            work.red_bad[slot] == 0 && (work.red_bad[slot] = (c - 1) * g.nz + k)
            continue
        end
        cc = dt * out / rd
        ws = 0.0
        for m in 1:work.nmom
            Wm = W[m]
            Wm === nothing && continue
            ws = max(ws, Wm[k, c])
        end
        cm = max(cm, cc + dt * ws / hz[k])
    end
    work.red_c[slot] = max(work.red_c[slot], cm)
    return nothing
end

# the sub-cell of the largest outflow Courant number (the location of `_fvw_nsub`'s cap error),
# among the active ones of a cut grid
function _fvw_courant_argmax(work::WTRingWork, W, dt::Float64, op::Union{Nothing,WTRingOpen} = nothing)
    g = work.grid; hz = g.az.h
    best = -Inf; kb = 0; cb = 0
    @inbounds for c in _wtr_cols(g, op), k in 1:g.nz
        out = _wtr_outflow(g, work.Gr, work.Gl, work.Gz, k, c)
        rd = min(work.rhod_a[k, c], work.rhod_end[k, c])
        ws = 0.0
        for m in 1:work.nmom
            W[m] === nothing || (ws = max(ws, W[m][k, c]))
        end
        cc = rd > 0.0 ? dt * out / rd + dt * ws / hz[k] : Inf
        cc > best && (best = cc; kb = k; cb = c)
    end
    return kb, cb
end

"""
    wt_ssprk3!(U, work::WTRingWork, W, dt; courant_max = 0.5, threaded = false) -> courant

One SSP-RK3 step of the ring grid (the `WTWork` method's contract: the step-mean mass fluxes
held, ρ_d linear in time, `work.Fsed` the step-mean sedimentation ledger, an error above the
outflow Courant bound, nothing clipped). BITWISE the serial result at any thread count. On a cut
grid (`open`, [`WTRingOpen`](@ref)) the frozen rows keep the values they come in with.
"""
function wt_ssprk3!(U, work::WTRingWork, W, dt::Float64; courant_max::Float64 = 0.5,
                    threaded::Bool = false, open::Union{Nothing,WTRingOpen} = nothing)
    g = work.grid
    nz, ncol = g.nz, g.ncol
    (length(U) == work.nmom && all(m -> size(U[m]) == (nz, ncol), 1:work.nmom)) ||
        error("water transport: U must hold $(work.nmom) ($(nz), $(ncol)) moment arrays")
    open === nothing || _wtr_open_check(work, open)
    _wt_par!(_wt_ph_rhoend!, work, ncol, threaded, dt)
    open === nothing || _wtr_open_rhoend!(work, open)
    c = wt_courant(work, W, dt; threaded, open)
    c <= courant_max || error("water transport: outflow Courant number $(c) exceeds $(courant_max); " *
                              "the step is outside the positivity bound (reduce ts)")
    _wt_par!(_wt_ph_copy0!, work, ncol, threaded, U)
    _wtr_stage!(work, U, work.rhod_a, W, U, 1, dt, threaded, open)
    _wtr_stage!(work, work.u1, work.rhod_end, W, U, 2, dt, threaded, open)
    _wt_par!(_wt_ph_rhomean!, work, ncol, threaded)
    _wtr_stage!(work, work.u1, work.rhod_s, W, U, 3, dt, threaded, open)
    return c
end

# One stage, in phases over columns (C), rings (Rg) and radial segments (S); each phase reads
# only what earlier phases finished and writes one element per thread:
#   1 C   q = ρ_m/ρ_d of every moment; the non-lead ratios
#   2 Rg  the leads' azimuthal edge values (one ring and level at a time)
#   3 C   the leads' radial and vertical slopes, every moment's sedimentation flux, the leads'
#         azimuthal and vertical (FV, and the DG line) fluxes; the non-lead ratio slopes
#   4 S   the leads' radial segment fluxes
#   5 C   per column: the horizontal outflow, the DG fallback (flags of the column's vertical
#         elements, iterated to a fixed point) and the blend, then the outflow net θ
#   6 S   θ on the leads' segment fluxes; the non-lead segment fluxes (:upwind) or candidate
#         face ratios (:limited, :continuous; both are meant by `:limited` below)
#   7 C   θ on the leads' azimuthal and vertical fluxes; the non-lead fluxes / candidates there
#   8 C   :limited — every donor's λ
#   9 S   :limited — the final non-lead segment fluxes
#  10 C   :limited — the final non-lead azimuthal and vertical fluxes; F_z − F_s of every
#         sedimenting moment
#         (a nest cut: the open faces' books, `_wtr_open_faces!`)
#  11 C   the divergence and the Shu-Osher update; the sedimentation ledger
function _wtr_stage!(work::WTRingWork, Uin, rhod, W, U, stage::Int, dt::Float64, thr::Bool,
                     op::Union{Nothing,WTRingOpen} = nothing)
    g = work.grid
    lim = _wt_ratio_second(work)
    _wt_par!(_wtr_ph_q!, work, g.ncol, thr, Uin, rhod)
    _wt_par!(_wtr_ph_edges!, work, g.nr, thr)
    _wt_par!(_wtr_ph_cols1!, work, g.ncol, thr, rhod, W)
    _wt_par!(_wtr_ph_segs1!, work, g.nseg, thr)
    _wt_par!(_wtr_ph_net!, work, g.ncol, thr, Uin, dt)
    _wt_par!(_wtr_ph_segs2!, work, g.nseg, thr, Uin)
    _wt_par!(_wtr_ph_cols2!, work, g.ncol, thr, Uin)
    if lim
        _wt_par!(_wtr_ph_lambda!, work, g.ncol, thr, Uin, dt)
        _wt_par!(_wtr_ph_segs3!, work, g.nseg, thr)
    end
    _wt_par!(_wtr_ph_cols3!, work, g.ncol, thr, W)
    op === nothing || _wtr_open_faces!(work, op, stage, dt)
    _wt_par!(_wtr_ph_update!, work, g.ncol, thr, U, stage, dt)
    op === nothing || _wtr_open_freeze!(work, op, U, stage == 3)
    # the stage's counts, reduced in order (the active cells')
    cols = _wtr_cols(g, op); rows = _wtr_rows(g, op)
    for f in work.families
        l = f.moments[1]
        n = 0; z = 0; b = 0
        @inbounds for c in cols
            n += work.cnt_net[l, c]
            b += work.cnt_fb[l, c]
        end
        @inbounds for i in rows
            z += work.cnt_zs[l, i]
        end
        work.net_cells[l] += n; work.zs_cells[l] += z
        work.cell_stages[l] += g.nz * length(cols)
        if work.reconstruction === :dg
            work.dg_fallback[l] += b
            work.dg_cells[l] += (g.nz ÷ WT_NQ) * length(cols)
        end
    end
    return nothing
end

# phase 1
function _wtr_ph_q!(work::WTRingWork, c1::Int, c2::Int, Uin, rhod)
    nz = work.grid.nz
    tiny = floatmin(Float64)
    for fam in work.families
        for m in fam.moments
            q = work.q[m]; u = Uin[m]
            @inbounds for c in c1:c2, k in 1:nz
                q[k, c] = u[k, c] / rhod[k, c]
            end
        end
        if _wt_ratio_second(work) && length(fam.moments) > 1
            ul = Uin[fam.moments[1]]
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                r = work.rr[m]; um = Uin[m]
                @inbounds for c in c1:c2, k in 1:nz
                    r[k, c] = ul[k, c] >= tiny ? max(um[k, c], 0.0) / ul[k, c] : NaN
                end
            end
        end
    end
    return nothing
end

# phase 2: rings r1:r2
function _wtr_ph_edges!(work::WTRingWork, r1::Int, r2::Int)
    g = work.grid
    b = work.rbuf[Threads.threadid()]
    for fam in work.families
        l = fam.moments[1]
        q = work.q[l]; qm = work.qm[l]; qp = work.qp[l]
        @inbounds for i in r1:r2
            n = 0
            for k in 1:g.nz
                n += _wtr_recon_ring!(qm, qp, q, k, g.off[i], g.N[i], work.azimuthal, b)
            end
            work.cnt_zs[l, i] = n
        end
    end
    return nothing
end

# the overlap mean of a column's inner (inner = true) or outer neighbours' values v[k, ·]
# along its radial segments; NaN if any of them is NaN
@inline function _wtr_overlap(g::WTRingGrid, v, k::Int, c::Int, inner::Bool)
    s = 0.0; L = 0.0
    @inbounds if inner
        for t in g.inp[c]:(g.inp[c+1]-1)
            sg = g.ins[t]; len = g.sb[sg] - g.sa[sg]
            s += len * v[k, g.sL[sg]]; L += len
        end
    else
        for t in g.outp[c]:(g.outp[c+1]-1)
            sg = g.outs[t]; len = g.sb[sg] - g.sa[sg]
            s += len * v[k, g.sR[sg]]; L += len
        end
    end
    return s / L
end

# the same mean of a neighbouring ring's RATIOS `r` as cell c sees them (`_wt_ratio_nb`; `q` the lead's
# mixing ratios); under `:limited` the bits of `_wtr_overlap`
@inline function _wtr_overlap_ratio(g::WTRingGrid, r, q, ct::Bool, k::Int, c::Int, inner::Bool)
    ct || return _wtr_overlap(g, r, k, c, inner)
    s = 0.0; L = 0.0
    @inbounds begin
        rc = r[k, c]; qc = q[k, c]
        p = inner ? g.inp : g.outp; ls = inner ? g.ins : g.outs; side = inner ? g.sL : g.sR
        for t in p[c]:(p[c+1]-1)
            sg = ls[t]; n = side[sg]; len = g.sb[sg] - g.sa[sg]
            s += len * _wt_ratio_nb(ct, rc, r[k, n], qc, q[k, n]); L += len
        end
    end
    return s / L
end

# phase 3
function _wtr_ph_cols1!(work::WTRingWork, c1::Int, c2::Int, rhod, W)
    g = work.grid
    nz = g.nz; nr = g.nr; ar = g.ar; az = g.az
    dg = work.reconstruction === :dg
    lim = _wt_ratio_second(work)
    for fam in work.families
        l = fam.moments[1]
        q = work.q[l]; dr = work.dr[l]; dqz = work.dqz[l]
        qm = work.qm[l]; qp = work.qp[l]
        Fl = work.Fl[l]; Fz = work.Fz[l]
        @inbounds for c in c1:c2
            i = g.row[c]
            # radial slope (zero in the first and last rows) and vertical slope
            if i == 1 || i == nr
                for k in 1:nz
                    dr[k, c] = 0.0
                end
            else
                s = _wt_plm_s(ar, i)
                for k in 1:nz
                    dr[k, c] = _wt_plm(q[k, c], _wtr_overlap(g, q, k, c, true),
                                       _wtr_overlap(g, q, k, c, false), s)
                end
            end
            for k in 1:nz
                dqz[k, c] = (k == 1 || k == nz) ? 0.0 :
                            _wt_plm(q[k, c], q[k-1, c], q[k+1, c], _wt_plm_s(az, k))
            end
            # the azimuthal (east) face of c, upwind edge
            n = g.nxt[c]
            for k in 1:nz
                G = work.Gl[k, c]
                Fl[k, c] = G >= 0.0 ? G * qp[k, c] : G * qm[k, n]
            end
            # the vertical faces: FV (PLM), and the DG-P2 line with its FV ledger kept
            Fz[1, c] = 0.0; Fz[nz+1, c] = 0.0
            for f in 2:nz
                G = work.Gz[f, c]
                Fz[f, c] = G >= 0.0 ? G * _wt_face(q[f-1, c], dqz[f-1, c]) :
                                      G * _wt_face(q[f, c], -dqz[f, c])
            end
            if dg
                FzL = work.FzL[l]
                for f in 1:(nz+1)
                    FzL[f, c] = Fz[f, c]
                end
                _wt_dg_line!(view(Fz, :, c), view(work.Fez[l], :, c), view(q, :, c),
                             view(work.Gz, :, c), nz ÷ WT_NQ, false)
            end
        end
        # sedimentation of every moment of the family: its own speed, the lead's face shape
        for m in fam.moments
            Fs = work.Fs[m]; Wm = W[m]
            if Wm === nothing
                @inbounds for c in c1:c2, f in 1:(nz+1)
                    Fs[f, c] = 0.0
                end
                continue
            end
            @inbounds for c in c1:c2
                _wt_sed_col!(Fs, Wm, rhod, work.q[m], q, dqz, m == l, nz, c)
            end
        end
        # the non-lead ratio slopes (azimuthal per radian, radial and vertical per metre)
        if lim && length(fam.moments) > 1
            ct = _wt_ratio_cont(work)
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                r = work.rr[m]; sr = work.rsr[m]; sl = work.rsl[m]; sz = work.rsz[m]
                @inbounds for c in c1:c2
                    i = g.row[c]; h = 2π / g.N[i]
                    for k in 1:nz
                        rc = r[k, c]
                        if isnan(rc)
                            sr[k, c] = 0.0; sl[k, c] = 0.0; sz[k, c] = 0.0
                            continue
                        end
                        qc = q[k, c]; pc = g.prv[c]; nc = g.nxt[c]
                        a = _wt_ratio_nb(ct, rc, r[k, pc], qc, q[k, pc])
                        b = _wt_ratio_nb(ct, rc, r[k, nc], qc, q[k, nc])
                        sl[k, c] = (isnan(a) || isnan(b)) ? 0.0 :
                                   _wt_minmod2((rc - a) / h, (b - rc) / h)
                        sr[k, c] = (i == 1 || i == nr) ? 0.0 :
                                   _wt_rslope(ar, i, rc, _wtr_overlap_ratio(g, r, q, ct, k, c, true),
                                              _wtr_overlap_ratio(g, r, q, ct, k, c, false))
                        sz[k, c] = (k == 1 || k == nz) ? 0.0 :
                                   _wt_rslope(az, k, rc, _wt_ratio_nb(ct, rc, r[k-1, c], qc, q[k-1, c]),
                                              _wt_ratio_nb(ct, rc, r[k+1, c], qc, q[k+1, c]))
                    end
                end
            end
        end
    end
    return nothing
end

@inline _wt_minmod2(x, y) = (x > 0.0 && y > 0.0) ? min(x, y) : (x < 0.0 && y < 0.0) ? max(x, y) : 0.0

# phase 4: the leads' radial segment fluxes
function _wtr_ph_segs1!(work::WTRingWork, s1::Int, s2::Int)
    g = work.grid; nz = g.nz
    for fam in work.families
        l = fam.moments[1]
        q = work.q[l]; dr = work.dr[l]; qm = work.qm[l]; qp = work.qp[l]; Fr = work.Fr[l]
        @inbounds for s in s1:s2
            L = g.sL[s]; R = g.sR[s]
            for k in 1:nz
                G = work.Gr[k, s]
                Fr[k, s] = G >= 0.0 ?
                    G * _wtr_radial_face(q[k, L], dr[k, L], qm[k, L], qp[k, L], g.xL[s], g.xL2[s]) :
                    G * _wtr_radial_face(q[k, R], -dr[k, R], qm[k, R], qp[k, R], g.xR[s], g.xR2[s])
            end
        end
    end
    return nothing
end

# the lead's horizontal outflow of sub-cell (k, c) per unit volume (fluxes Fr, Fl)
@inline function _wtr_hout(g::WTRingGrid, Fr, Fl, k::Int, c::Int)
    o = 0.0
    @inbounds begin
        for t in g.outp[c]:(g.outp[c+1]-1)
            o += max(Fr[k, g.outs[t]], 0.0)
        end
        for t in g.inp[c]:(g.inp[c+1]-1)
            o += max(-Fr[k, g.ins[t]], 0.0)
        end
        o += max(Fl[k, c], 0.0) + max(-Fl[k, g.prv[c]], 0.0)
        return o / g.area[c]
    end
end

# the fastest sedimentation outflow FRACTION of a family at sub-cell (k, c) in a stage of dt (under
# `:subcell` of every positive content, as in `_wt_dg_subcell_blend!`; else of the normal ones)
@inline function _wtr_sedfrac(work::WTRingWork, fam::WTFamily, Uin, k::Int, c::Int, dt::Float64)
    tiny = _wt_subcell(work) ? nextfloat(0.0) : floatmin(Float64)
    hz = work.grid.az.h
    s = 0.0
    @inbounds for m in fam.moments
        um = Uin[m][k, c]
        um >= tiny && (s = max(s, dt * work.Fs[m][k, c] / (hz[k] * um)))
    end
    return s
end

# The SUB-CELL form of the a posteriori fallback (`dg_limiter = :subcell`) on column c of a lead:
# each vertical face carries F_FV + θ_d (F_DG − F_FV), θ_d ∈ [0, 1] the factor of the sub-cell d the
# correction takes water from (`_wt_subcell_theta`). One flux per face, so conservative; every
# sub-cell's outflow fraction in the stage stays within `WTR_NETCAP` wherever the FV ledger's does
# (the outflow net covers the rest); continuous in the state: a hole or a trace sub-cell stops only
# the corrections that would draw on it. Returns the number of elements with a limited sub-cell.
function _wtr_dg_subcell!(work::WTRingWork, fam::WTFamily, Uin, c::Int, dt::Float64)
    g = work.grid; nz = g.nz; hz = g.az.h; NQ = WT_NQ
    l = fam.moments[1]
    ul = Uin[l]; ho = work.hout[l]; Fz = work.Fz[l]; FzL = work.FzL[l]
    th = work.theta[l]; mp = work.dg_map[l]; θ = work.net[l]       # θ: scratch here, the net's after
    nfb = 0
    @inbounds for cj in 1:(nz ÷ NQ)
        t = 1.0
        for k in (NQ*(cj-1)+1):(NQ*cj)
            AL = ho[k, c] + (max(FzL[k+1, c], 0.0) + max(-FzL[k, c], 0.0)) / hz[k]
            P = (max(Fz[k+1, c] - FzL[k+1, c], 0.0) + max(FzL[k, c] - Fz[k, c], 0.0)) / hz[k]
            θ[k, c] = _wt_subcell_theta(ul[k, c], AL, P, _wtr_sedfrac(work, fam, Uin, k, c, dt), dt)
            t = min(t, θ[k, c])
        end
        th[cj, c] = t
        t < 1.0 && (nfb += 1; mp[cj, c] += 1.0)
    end
    @inbounds for f in 2:nz
        D = Fz[f, c] - FzL[f, c]
        Fz[f, c] = FzL[f, c] + θ[D >= 0.0 ? f - 1 : f, c] * D
    end
    return nfb
end

# phase 5: per column, the DG fallback of the leads' vertical elements and the outflow net
function _wtr_ph_net!(work::WTRingWork, c1::Int, c2::Int, Uin, dt::Float64)
    g = work.grid
    nz = g.nz; hz = g.az.h
    NQ = WT_NQ; ncz = nz ÷ NQ
    dg = work.reconstruction === :dg
    tiny = floatmin(Float64)
    inplace = WT_DG_SWEEP_IN_PLACE[]
    for fam in work.families
        l = fam.moments[1]
        ul = Uin[l]; Fr = work.Fr[l]; Fl = work.Fl[l]; Fz = work.Fz[l]
        ho = work.hout[l]; θ = work.net[l]
        @inbounds for c in c1:c2
            for k in 1:nz
                ho[k, c] = _wtr_hout(g, Fr, Fl, k, c)
            end
            nfb = 0
            if dg && work.dg_limiter === :subcell
                nfb = _wtr_dg_subcell!(work, fam, Uin, c, dt)
            elseif dg && work.dg_limiter !== :none
                th = work.theta[l]; FzL = work.FzL[l]
                thn = inplace ? th : work.thetan[l]
                ql = work.q[l]
                for cj in 1:ncz
                    k0 = NQ * (cj - 1)
                    th[cj, c] = (work.dg_limiter === :mood &&
                                 _wt_dg_troubled(ql[k0+1, c], ql[k0+2, c], ql[k0+NQ, c])) ? 0.0 : 1.0
                end
                # the a posteriori outflow test, iterated to its fixed point: flags only fall,
                # so at most ncz + 1 sweeps. Each sweep decides from the previous iterate and
                # then applies (no up/down order; see `_wt_dg_sweep!`).
                for iter in 1:(ncz + 1)
                    changed = false
                    for cj in 1:ncz
                        th[cj, c] == 0.0 && continue
                        k0 = NQ * (cj - 1)
                        bad = false
                        for dk in 1:NQ
                            k = k0 + dk
                            tb = dk == 1 ? (cj > 1 ? min(th[cj, c], th[cj-1, c]) : th[cj, c]) : th[cj, c]
                            tt = dk == NQ ? (cj < ncz ? min(th[cj, c], th[cj+1, c]) : th[cj, c]) : th[cj, c]
                            fzb = FzL[k, c] + tb * (Fz[k, c] - FzL[k, c])
                            fzt = FzL[k+1, c] + tt * (Fz[k+1, c] - FzL[k+1, c])
                            adv = ho[k, c] + (max(fzt, 0.0) + max(-fzb, 0.0)) / hz[k]
                            u = ul[k, c]
                            if u < tiny
                                if adv + work.Fs[l][k, c] > 0.0
                                    bad = true
                                    break
                                end
                                continue
                            end
                            if dt * (adv / u) + _wtr_sedfrac(work, fam, Uin, k, c, dt) > 1.0
                                bad = true
                                break
                            end
                        end
                        thn[cj, c] = bad ? 0.0 : 1.0
                        changed |= bad
                    end
                    changed || break
                    inplace && continue
                    for cj in 1:ncz
                        th[cj, c] == 0.0 || (th[cj, c] = thn[cj, c])
                    end
                end
                # the blended vertical ledger
                for f in 1:(nz+1)
                    cj = min((f - 1) ÷ NQ + 1, ncz)
                    bottom = mod1(f, NQ) == 1 && f <= nz && cj > 1
                    t = bottom ? min(th[cj, c], th[cj-1, c]) : th[cj, c]
                    Fz[f, c] = FzL[f, c] + t * (Fz[f, c] - FzL[f, c])
                end
                mp = work.dg_map[l]
                for cj in 1:ncz
                    th[cj, c] == 0.0 && (nfb += 1; mp[cj, c] += 1.0)
                end
            end
            work.cnt_fb[l, c] = nfb
            # the outflow net
            nn = 0
            for k in 1:nz
                adv = ho[k, c] + (max(Fz[k+1, c], 0.0) + max(-Fz[k, c], 0.0)) / hz[k]
                u = ul[k, c]
                if !(u >= tiny)
                    θ[k, c] = adv > 0.0 ? 0.0 : 1.0
                else
                    fr = dt * adv / u
                    sm = _wtr_sedfrac(work, fam, Uin, k, c, dt)
                    θ[k, c] = fr + sm <= WTR_NETCAP ? 1.0 : max(WTR_NETCAP - sm, 0.0) / fr
                end
                (θ[k, c] < 1.0 && adv > 0.0) && (nn += 1)
            end
            work.cnt_net[l, c] = nn
        end
    end
    return nothing
end

# the donor of a face flux F between cells a (lower / inner / west) and b: a if F ≥ 0
@inline _wtr_don(F, a::Int, b::Int) = F >= 0.0 ? a : b

# phase 6: segments s1:s2
function _wtr_ph_segs2!(work::WTRingWork, s1::Int, s2::Int, Uin)
    g = work.grid; nz = g.nz; ar = g.ar
    lim = _wt_ratio_second(work)
    for fam in work.families
        l = fam.moments[1]
        Fr = work.Fr[l]; θ = work.net[l]; ul = Uin[l]; q = work.q[l]; ct = _wt_ratio_cont(work)
        @inbounds for s in s1:s2
            L = g.sL[s]; R = g.sR[s]
            for k in 1:nz
                F = Fr[k, s]
                Fr[k, s] = F * θ[k, _wtr_don(F, L, R)]
            end
        end
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            Fm = work.Fr[m]; um = Uin[m]
            if lim
                r = work.rr[m]; sr = work.rsr[m]
                @inbounds for s in s1:s2
                    L = g.sL[s]; R = g.sR[s]; f = g.sf[s]
                    for k in 1:nz
                        fwd = Fr[k, s] >= 0.0
                        cu = fwd ? L : R; cd = fwd ? R : L
                        d = ar.xf[f] - ar.xc[g.row[cu]]
                        Fm[k, s] = _wt_rcand(r[k, cu], um[k, cu], sr[k, cu], d, r[k, cd], ct, q[k, cu], q[k, cd])
                    end
                end
            else
                @inbounds for s in s1:s2
                    L = g.sL[s]; R = g.sR[s]
                    for k in 1:nz
                        cu = _wtr_don(Fr[k, s], L, R)
                        Fm[k, s] = _wt_shared_flux(Fr[k, s], ul[k, cu], um[k, cu])
                    end
                end
            end
        end
    end
    return nothing
end

# phase 7: columns c1:c2 (the azimuthal east face and the vertical faces of each column)
function _wtr_ph_cols2!(work::WTRingWork, c1::Int, c2::Int, Uin)
    g = work.grid; nz = g.nz; az = g.az
    lim = _wt_ratio_second(work)
    for fam in work.families
        l = fam.moments[1]
        Fl = work.Fl[l]; Fz = work.Fz[l]; θ = work.net[l]; ul = Uin[l]; q = work.q[l]; ct = _wt_ratio_cont(work)
        @inbounds for c in c1:c2
            n = g.nxt[c]
            for k in 1:nz
                F = Fl[k, c]
                Fl[k, c] = F * θ[k, _wtr_don(F, c, n)]
            end
            for f in 2:nz
                F = Fz[f, c]
                Fz[f, c] = F * θ[F >= 0.0 ? f - 1 : f, c]
            end
        end
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            Flm = work.Fl[m]; Fzm = work.Fz[m]; um = Uin[m]
            if lim
                r = work.rr[m]; sl = work.rsl[m]; sz = work.rsz[m]
                @inbounds for c in c1:c2
                    n = g.nxt[c]; hh = π / g.N[g.row[c]]
                    for k in 1:nz
                        fwd = Fl[k, c] >= 0.0
                        cu = fwd ? c : n; cd = fwd ? n : c
                        Flm[k, c] = _wt_rcand(r[k, cu], um[k, cu], sl[k, cu], fwd ? hh : -hh, r[k, cd],
                                                ct, q[k, cu], q[k, cd])
                    end
                    Fzm[1, c] = 0.0; Fzm[nz+1, c] = 0.0
                    for f in 2:nz
                        fwd = Fz[f, c] >= 0.0
                        ku = fwd ? f - 1 : f; kd = fwd ? f : f - 1
                        Fzm[f, c] = _wt_rcand(r[ku, c], um[ku, c], sz[ku, c],
                                              _wt_doff(az, f, ku, fwd, nz), r[kd, c],
                                              ct, q[ku, c], q[kd, c])
                    end
                end
            else
                @inbounds for c in c1:c2
                    n = g.nxt[c]
                    for k in 1:nz
                        cu = _wtr_don(Fl[k, c], c, n)
                        Flm[k, c] = _wt_shared_flux(Fl[k, c], ul[k, cu], um[k, cu])
                    end
                    Fzm[1, c] = 0.0; Fzm[nz+1, c] = 0.0
                    for f in 2:nz
                        ku = Fz[f, c] >= 0.0 ? f - 1 : f
                        Fzm[f, c] = _wt_shared_flux(Fz[f, c], ul[ku, c], um[ku, c])
                    end
                end
            end
        end
    end
    return nothing
end

# phase 8 (:limited): one λ per donor sub-cell of every non-lead moment
function _wtr_ph_lambda!(work::WTRingWork, c1::Int, c2::Int, Uin, dt::Float64)
    g = work.grid; nz = g.nz; hz = g.az.h
    for fam in work.families
        length(fam.moments) > 1 || continue
        l = fam.moments[1]
        ul = Uin[l]; Frl = work.Fr[l]; Fll = work.Fl[l]; Fzl = work.Fz[l]; q = work.q[l]; ct = _wt_ratio_cont(work)
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            r = work.rr[m]; um = Uin[m]; lam = work.rlam[m]
            Frm = work.Fr[m]; Flm = work.Fl[m]; Fzm = work.Fz[m]; Fs = work.Fs[m]
            @inbounds for c in c1:c2, k in 1:nz
                rc = r[k, c]; qc = q[k, c]
                if isnan(rc) || um[k, c] <= 0.0
                    lam[k, c] = 0.0
                    continue
                end
                ia = 1 / g.area[c]
                A = 0.0; D = 0.0
                lo = rc; hi = rc
                for t in g.outp[c]:(g.outp[c+1]-1)            # c the inner side
                    s = g.outs[t]; Fq = Frl[k, s]
                    if Fq >= 0.0
                        a = dt * Fq * ia; A += a; D += (Frm[k, s] - rc) * a
                    end
                    n = g.sR[s]; v = _wt_ratio_nb(ct, rc, r[k, n], qc, q[k, n])
                    isnan(v) || (lo = min(lo, v); hi = max(hi, v))
                end
                for t in g.inp[c]:(g.inp[c+1]-1)              # c the outer side
                    s = g.ins[t]; Fq = Frl[k, s]
                    if Fq < 0.0
                        a = -dt * Fq * ia; A += a; D += (Frm[k, s] - rc) * a
                    end
                    n = g.sL[s]; v = _wt_ratio_nb(ct, rc, r[k, n], qc, q[k, n])
                    isnan(v) || (lo = min(lo, v); hi = max(hi, v))
                end
                Fq = Fll[k, c]
                if Fq >= 0.0
                    a = dt * Fq * ia; A += a; D += (Flm[k, c] - rc) * a
                end
                p = g.prv[c]; Fq = Fll[k, p]
                if Fq < 0.0
                    a = -dt * Fq * ia; A += a; D += (Flm[k, p] - rc) * a
                end
                for cc in (p, g.nxt[c])
                    v = _wt_ratio_nb(ct, rc, r[k, cc], qc, q[k, cc])
                    isnan(v) || (lo = min(lo, v); hi = max(hi, v))
                end
                if k > 1
                    Fq = Fzl[k, c]
                    if Fq < 0.0
                        a = -dt * Fq / hz[k]; A += a; D += (Fzm[k, c] - rc) * a
                    end
                    v = _wt_ratio_nb(ct, rc, r[k-1, c], qc, q[k-1, c])
                    isnan(v) || (lo = min(lo, v); hi = max(hi, v))
                end
                if k < nz
                    Fq = Fzl[k+1, c]
                    if Fq >= 0.0
                        a = dt * Fq / hz[k]; A += a; D += (Fzm[k+1, c] - rc) * a
                    end
                    v = _wt_ratio_nb(ct, rc, r[k+1, c], qc, q[k+1, c])
                    isnan(v) || (lo = min(lo, v); hi = max(hi, v))
                end
                s_m = dt * Fs[k, c] / (hz[k] * um[k, c])
                lam[k, c] = _wt_lambda(rc, lo, hi, A, D, ul[k, c], s_m, _wt_lambda_margin(work))
            end
        end
    end
    return nothing
end

# phase 9 (:limited): the final non-lead segment fluxes, F_m = (r_c + λ (r_f − r_c)) F_q
function _wtr_ph_segs3!(work::WTRingWork, s1::Int, s2::Int)
    g = work.grid; nz = g.nz
    for fam in work.families
        l = fam.moments[1]; Fr = work.Fr[l]
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            Fm = work.Fr[m]; r = work.rr[m]; lam = work.rlam[m]
            @inbounds for s in s1:s2, k in 1:nz
                rf = Fm[k, s]
                isnan(rf) && (Fm[k, s] = 0.0; continue)
                Fq = Fr[k, s]
                cu = _wtr_don(Fq, g.sL[s], g.sR[s])
                rc = r[k, cu]
                Fm[k, s] = (rc + lam[k, cu] * (rf - rc)) * Fq
            end
        end
    end
    return nothing
end

# phase 10: the final non-lead azimuthal and vertical fluxes (:limited), then F_z − F_s
function _wtr_ph_cols3!(work::WTRingWork, c1::Int, c2::Int, W)
    g = work.grid; nz = g.nz
    lim = _wt_ratio_second(work)
    for fam in work.families
        l = fam.moments[1]; Fl = work.Fl[l]; Fz = work.Fz[l]
        if lim
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                Flm = work.Fl[m]; Fzm = work.Fz[m]; r = work.rr[m]; lam = work.rlam[m]
                @inbounds for c in c1:c2
                    n = g.nxt[c]
                    for k in 1:nz
                        rf = Flm[k, c]
                        isnan(rf) && (Flm[k, c] = 0.0; continue)
                        Fq = Fl[k, c]
                        cu = _wtr_don(Fq, c, n)
                        rc = r[k, cu]
                        Flm[k, c] = (rc + lam[k, cu] * (rf - rc)) * Fq
                    end
                    for f in 2:nz
                        rf = Fzm[f, c]
                        isnan(rf) && (Fzm[f, c] = 0.0; continue)
                        Fq = Fz[f, c]
                        ku = Fq >= 0.0 ? f - 1 : f
                        rc = r[ku, c]
                        Fzm[f, c] = (rc + lam[ku, c] * (rf - rc)) * Fq
                    end
                end
            end
        end
        for m in fam.moments
            W[m] === nothing && continue
            Fs = work.Fs[m]; Fzm = work.Fz[m]
            @inbounds for c in c1:c2, f in 1:nz
                Fzm[f, c] -= Fs[f, c]
            end
        end
    end
    return nothing
end

# the flux divergence of sub-cell (k, c): −∇·F from the radial, azimuthal and vertical ledgers
@inline function _wtr_div(g::WTRingGrid, Fr, Fl, Fz, k::Int, c::Int)
    return -_wtr_hdiv(g, Fr, Fl, k, c) - (Fz[k+1, c] - Fz[k, c]) / g.az.h[k]
end

# phase 11
function _wtr_ph_update!(work::WTRingWork, c1::Int, c2::Int, U, stage::Int, dt::Float64)
    g = work.grid; nz = g.nz
    for m in 1:work.nmom
        Fr = work.Fr[m]; Fl = work.Fl[m]; Fz = work.Fz[m]; R = work.R[m]
        @inbounds for c in c1:c2, k in 1:nz
            R[k, c] = _wtr_div(g, Fr, Fl, Fz, k, c)
        end
        _wt_stage_update!(work, m, U, stage, dt, c1, c2)
    end
    return nothing
end

# ── The nest register on rings ────────────────────────────────────────────────────────────
#
# The condensate register of src/water_transport_nest.jl (its header states the rules: one agreed
# flux per face, the parent's closure decides the dry-air flux, the donor books its bounded water
# flux as outflow, the receiver takes it as an inflow rate, parent to child in the same window,
# child to parent one window late) at a junction of two ring patches, PER SEGMENT:
#
#   * ONE MORTAR. The face's segments are the common refinement of the child's outermost and the
#     parent's innermost ACTIVE ring. A patch builds its mortars from the rings of its own grid, so
#     its frozen row next to the junction carries the OTHER patch's ring (`wt_ring_nest_grid`):
#     both grids then hold the same segments in the same order, and every phase of the step runs on
#     them as on an interior face. The parent's first guess at the junction still needs its own
#     collar rings (`wt_ring_face_weights`): the frozen rows are not its mish.
#   * THE FROZEN ROW next to the junction holds the other patch's state, remapped conservatively over
#     the sectors (`wt_ring_nest_overlap`): the neighbour of the end row's radial slope and ratio
#     bounds. The step reads no other frozen row; the rest of the frozen cell (the axis comes in
#     whole spline cells) repeats it (`wt_ring_fill_frozen!`), so the exchange is one row each way.
#   * THE CLOSURE's rate ε takes the ring total of the two patches' dry-mass mismatch; what the
#     imposed flux carries at k ≥ 1 beyond the child's budget is closed by the azimuthal sweep of its
#     outermost ring.

function _wtr_open_check(work::WTRingWork, op::WTRingOpen)
    for o in op.faces
        n = size(o.mout, ndims(o.mout))
        (n == 0 || n == work.nmom) ||
            error("nest register: the open face books $(n) moments, the work space has $(work.nmom)")
    end
    return nothing
end

# The open faces' books of one stage, after every flux and bound was formed from the patch's own
# state (`_wt_open_faces!` per segment): where the mass flux enters the active rows the segment
# carries the delivered rate; where it leaves, the patch's own flux stays and is booked with the
# stage's weight, a nonzero (lagged) delivery beside it.
function _wtr_open_faces!(work::WTRingWork, op::WTRingOpen, stage::Int, dt::Float64)
    nz = work.grid.nz
    dw = dt * (stage == 3 ? 2.0 / 3.0 : 1.0 / 6.0)
    Gr = work.Gr
    for o in op.faces
        sd = o.side
        rin = o.rin; mout = o.mout; mi = o.min
        for m in axes(mout, ndims(mout))
            F = work.Fr[m]
            @inbounds for (j, s) in enumerate(o.segs), k in 1:nz
                r = rin[k, j, m]
                if sd * Gr[k, s] <= 0.0
                    F[k, s] = -(sd * r)
                else
                    mout[k, j, m] += dw * (sd * F[k, s])
                    r == 0.0 || (F[k, s] -= sd * r)
                end
                mi[k, j, m] += dw * r
            end
        end
    end
    return nothing
end

"""
    wt_open_reset!(o::WTRingOpenFace)

Zero the face's books (`mout`, `min`): the start of a window.
"""
function wt_open_reset!(o::WTRingOpenFace)
    fill!(o.mout, 0.0); fill!(o.min, 0.0)
    return o
end

"""
    wt_open_content(o::WTRingOpenFace, hz, ismass) -> (out, in)

The booked outflow and inflow CONTENT of the mass moments (`ismass[m]`) through the whole ring.
"""
function wt_open_content(o::WTRingOpenFace, hz::AbstractVector, ismass::AbstractVector{Bool})
    a = 0.0; b = 0.0
    @inbounds for m in eachindex(ismass)
        ismass[m] || continue
        for j in axes(o.mout, 2), k in eachindex(hz)
            a += hz[k] * o.mout[k, j, m]
            b += hz[k] * o.min[k, j, m]
        end
    end
    return a, b
end

"""
    wt_ring_nest_grid(rlo, rhi, ncells, N, org, az; inner = nothing, outer = nothing) -> WTRingGrid

The ring grid of one patch of a nest chain, ACTIVE on `[rlo, rhi]` (`ncells` spline cells, whose
rings are `N`, `org`): `inner` / `outer` is the ring `(N, org)` of the NEIGHBOUR patch next to that
end (the child's last active ring / the parent's first), or `nothing` at the axis or the wall. A cut
end gets one more spline cell of the patch's own width, to be frozen (`WTRingOpen(g; left =
WT_NQ, ...)`), all of whose rows carry the neighbour's ring, so the face's segments are the
junction's in both patches.
"""
function wt_ring_nest_grid(rlo::Real, rhi::Real, ncells::Integer, N::AbstractVector{<:Integer},
                           org::AbstractVector{<:Real}, az::WTAxis; inner = nothing, outer = nothing)
    Δ = (rhi - rlo) / ncells
    Nv = collect(Int, N); ov = collect(Float64, org)
    a = Float64(rlo); b = Float64(rhi); n = Int(ncells)
    if inner !== nothing
        Ni, oi = inner
        prepend!(Nv, fill(Ni, WT_NQ)); prepend!(ov, fill(oi, WT_NQ)); a -= Δ; n += 1
    end
    if outer !== nothing
        No, oo = outer
        append!(Nv, fill(No, WT_NQ)); append!(ov, fill(oo, WT_NQ)); b += Δ; n += 1
    end
    return WTRingGrid(a, b, n, Nv, ov, az)
end

"""
    wt_ring_face_check(gc, oc, gp, op)

Refuse a junction whose two open faces (the child's outer end `oc` on `gc`, the parent's inner end
`op` on `gp`) are not one mortar at one radius: a segment's flux would then mean different things
to the two patches.
"""
function wt_ring_face_check(gc::WTRingGrid, oc::WTRingOpenFace, gp::WTRingGrid, op::WTRingOpenFace)
    (oc.side == 1 && op.side == -1) || error("nest register: a ring junction joins an outer and an inner end")
    rc = gc.ar.xf[oc.face]; rp = gp.ar.xf[op.face]
    abs(rc - rp) <= 1e-9 * rp || error("nest register: the open faces are at different radii ($(rc), $(rp))")
    same(a, b) = length(oc.segs) == length(op.segs) &&
                 all(i -> abs(a[oc.segs[i]] - b[op.segs[i]]) <= 1e-12, eachindex(oc.segs))
    (same(gc.sa, gp.sa) && same(gc.sb, gp.sb)) ||
        error("nest register: the two patches' segments differ at r = $(rp) ($(length(oc.segs)) and " *
              "$(length(op.segs))); build the grids with wt_ring_nest_grid")
    gc.az.xf == gp.az.xf || error("nest register: the two patches' vertical axes differ")
    return nothing
end

"""
    WTRingFaceWeights

The first-guess weights of an open face's segments over the columns of the patch's OWN rings
(CSR: `ptr`, `col`, `w`).
"""
struct WTRingFaceWeights
    ptr::Vector{Int}
    col::Vector{Int}
    w::Vector{Float64}
end

"""
    wt_ring_face_weights(g, o, N, org, below) -> WTRingFaceWeights

The production first guess (`wt_ring_first_guess!`'s rule: the mean of the two spline cells' end
values in r, 6-point Lagrange in azimuth, 2-point Gauss per segment) at the open face `o` of `g`,
from rings the patch really has values on: `N`, `org` its own ring table, `below` the index of its
last ring inside the face. The columns are counted along that table.
"""
function wt_ring_face_weights(g::WTRingGrid, o::WTRingOpenFace, N::AbstractVector{<:Integer},
                              org::AbstractVector{<:Real}, below::Int)
    NQ = WT_NQ
    lo = below >= NQ; hi = below + NQ <= length(N)
    (lo || hi) || error("nest register: no spline cell of the patch next to the face")
    off = cumsum(vcat(0, collect(Int, N)))
    fac = lo && hi ? 0.5 : 1.0
    rings = Tuple{Int,Float64}[]
    for p in 1:NQ
        lo && push!(rings, (below - NQ + p, fac * WT_LAG_E1[p]))
        hi && push!(rings, (below + p, fac * WT_LAG_E0[p]))
    end
    rf = g.ar.xf[o.face]; gq = 1 / (2 * sqrt(3.0))
    ptr = [1]; col = Int[]; w = Float64[]
    for s in o.segs
        d = Dict{Int,Float64}()
        len = g.sb[s] - g.sa[s]; mid = 0.5 * (g.sa[s] + g.sb[s])
        for (i, wr) in rings, λ in (mid - gq * len, mid + gq * len)
            m0, ws = _wtr_lag6(Int(N[i]), Float64(org[i]), λ)
            for t in 1:6
                c = off[i] + mod(m0 + t - 1, N[i]) + 1
                d[c] = get(d, c, 0.0) + rf * 0.5 * len * wr * ws[t]
            end
        end
        for c in sort!(collect(keys(d)))
            push!(col, c); push!(w, d[c])
        end
        push!(ptr, length(col) + 1)
    end
    return WTRingFaceWeights(ptr, col, w)
end

"""
    wt_ring_face_guess!(work, o, fw, rhou)

Overwrite the first guess `work.Gr0` on the segments of the open face `o` by `fw` applied to
`rhou` (nz, columns of the ring table `fw` was built on). After `wt_ring_first_guess!`.
"""
function wt_ring_face_guess!(work::WTRingWork, o::WTRingOpenFace, fw::WTRingFaceWeights,
                             rhou::AbstractMatrix)
    G = work.Gr0
    @inbounds for (j, s) in enumerate(o.segs), k in 1:work.grid.nz
        v = 0.0
        for t in fw.ptr[j]:(fw.ptr[j+1]-1)
            v += fw.w[t] * rhou[k, fw.col[t]]
        end
        G[k, s] = v
    end
    return work
end

"""
    wt_ring_overlap(gs, srows, gd, drows; local_src = false) -> WTOverlap

The conservative overlap remap from rows `srows` of ring grid `gs` to rows `drows` of `gd`, over
COLUMNS: `w` is the area of the intersection of two sectors, the radial overlap in `r dr`
(`wt_overlap`) times the angular overlap of the two rings' partitions. Used by `wt_remap!`,
`wt_nest_restrict!` and `wt_nest_ghost!` as the axes' overlaps. `local_src = true` counts the
sources along the concatenated columns of `srows` (a packed block).
"""
function wt_ring_overlap(gs::WTRingGrid, srows, gd::WTRingGrid, drows; local_src::Bool = false)
    ov = wt_overlap(gs.ar, srows, gd.ar, drows; local_src = true)
    rows = collect(Int, srows)
    base = local_src ? cumsum(vcat(0, [gs.N[i] for i in rows])) : [gs.off[i] for i in rows]
    dst = Int[]; src = Vector{Int}[]; w = Vector{Float64}[]; vol = Float64[]
    for (j, d) in enumerate(ov.dst)
        j0 = length(dst)
        for m in 1:gd.N[d]
            push!(dst, gd.off[d] + m); push!(src, Int[]); push!(w, Float64[])
        end
        for (q, p) in enumerate(ov.src[j])
            i = rows[p]
            for (ms, md, a, b) in _wtr_partition(gs.N[i], gs.org[i], gd.N[d], gd.org[d])
                push!(src[j0+md], base[p] + ms); push!(w[j0+md], ov.w[j][q] * (b - a))
            end
        end
        for m in 1:gd.N[d]
            t = sum(w[j0+m]); full = gd.area[gd.off[d]+m]
            abs(t - full) <= 1e-9 * full ||
                error("nest register: destination sector $(m) of row $(d) is not covered ($(t) of $(full))")
            push!(vol, t)
        end
    end
    return WTOverlap(dst, src, w, vol)
end

"""
    wt_ring_nest_overlap(gs, ops, gd, o; local_src = false) -> (WTOverlap, columns)

The remap of a junction onto the frozen row of `gd` next to its open face `o` (the one frozen row
the step reads) from the ACTIVE rows of the other patch (`gs`, cut `ops`) that cover it, and the
range of those rows' columns, the block to send when `local_src = true`. The parent's frozen row
from the child is the restriction, the child's from the parent the prolongation.
"""
function wt_ring_nest_overlap(gs::WTRingGrid, ops::WTRingOpen, gd::WTRingGrid, o::WTRingOpenFace;
                              local_src::Bool = false)
    d = o.side == 1 ? o.face : o.face - 1
    a = gd.ar.xf[d]; b = gd.ar.xf[d+1]; tol = 1e-9 * (b - a)
    rows = [i for i in ops.ia:ops.ib if min(b, gs.ar.xf[i+1]) - max(a, gs.ar.xf[i]) > tol]
    isempty(rows) && error("nest register: no active row of the other patch covers the frozen row")
    ov = wt_ring_overlap(gs, rows, gd, d:d; local_src)
    return ov, (gs.off[first(rows)]+1):(gs.off[last(rows)]+gs.N[last(rows)])
end

"""
    wt_ring_fill_frozen!(U, rd, g, op)

Repeat, at every open face of `op`, the frozen row next to the face over the other rows of its
frozen cell (one ring in all of them, `wt_ring_nest_grid`), for the moments `U[m]` and the dry
density `rd`. The step's result does not depend on them; they must be finite.
"""
function wt_ring_fill_frozen!(U, rd::AbstractMatrix, g::WTRingGrid, op::WTRingOpen)
    for o in op.faces
        d = o.side == 1 ? o.face : o.face - 1
        rows = o.side == 1 ? ((d+1):g.nr) : (1:(d-1))
        for i in rows
            g.N[i] == g.N[d] || error("nest register: the frozen rows do not share one ring")
            for m in 1:(length(U)+1)
                u = m <= length(U) ? U[m] : rd
                @inbounds for c in 1:g.N[d], k in 1:g.nz
                    u[k, g.off[i]+c] = u[k, g.off[d]+c]
                end
            end
        end
    end
    return nothing
end

# ── Explicit horizontal diffusion on the ring grid (the horizontal water-mixing leg) ──────

"""
    WTRingHDiff(grid, nmom; mixing = :linear, positivity_check = true)

The ring grid's work space of [`wt_horizontal_diffusion!`](@ref): the twin of [`WTHDiff`](@ref)
on the ring faces. Per azimuthal face (one per column, the east face) the conductance factor
`hr²/A` (`hr` the row's radial width, the face area factor; `A/hr` the arc between the two
sector centroids at the row's mean radius) and per radial segment `|seg| · 2 r_f²/(v_L + v_R)`
(the production cylinder's spacing in s = r²/2, times the segment's arc), so on an axisymmetric
field the radial leg IS the production axisymmetric one ring by ring. The face K is linear
between the two cells' K (azimuth: the mean; radius: at the face radius between the two ring
radii). `Cl`/`Cr` the conductances `a_f K_f / d_f`, `Sl`/`Sr` one application's fluxes, and the
per-moment step-mean LEDGERS `Fl[m]` (nz, ncol), `Fr[m]` (nz, nseg) for the energy partner.

THE MORTAR FLUX (`mixing`, `options[:wt_ring_mixing]`):
- `:linear` (variant L, the default since 2026-12-14): each side's value is the side's own ring
  interpolated linearly to the segment MIDPOINT, `u_c + w (u_n − u_c)` with `n` the ring
  neighbour on the midpoint's side and `w = |x|/2` (`x` the midpoint's offset from the centre in
  half-widths, `w ≤ 1/2`); one two-point flux per segment between the two interpolated values,
  so the leg stays conservative by construction, a constant field has an exactly zero tendency,
  and an axisymmetric field (equal ring values) is bitwise the `:sector` result. It removes the
  O(1) azimuthal inconsistency of `:sector` (offline study, follow-up B: the projection residual
  on G(r) cos mλ 0.000-0.05 against 0.2-0.4).
- `:sector` (variant P, the stage-2 form): the two sector means; on a field that varies in
  azimuth it also mixes azimuthally across the segment (an M-matrix, but not consistent with
  ∇·(K∇ρ) at O(1) for the azimuthal part).

POSITIVITY of `:linear`. The neighbour's weight enters the cell's row with the wrong sign
(−Cr w), so the row's entry on a ring neighbour is `Cl_face − Σ Cr_s w_s` (the face between the
two, minus every segment side of the cell interpolating toward that neighbour, on both of its
radial faces). SETUP (`positivity_check`): with a uniform K that is `hr²/A ≥ Σ |seg| 2r_f²/(v_L+
v_R) w_s`; a (cell, direction) group that fails falls back to `:sector` for those segment sides
(weight 0), counted in `nfallback` (segment sides; `wL0`/`wR0` the geometric weights, `wL`/`wR`
the ones used; `positivity_check = false` turns off both checks, for the tests only). The present ring rule passes everywhere; equal capped counts far from the axis
(wide sectors, thin rows) do not. RUN TIME: K varies (a Smagorinsky K can vanish on a face), so
every application re-checks each group with the step's conductances and reverts a failing one at
that level to weight 0 (`Wl`/`Wr` the weights used, `nrevert[]` the (level, side) reverts of the
latest call). The stability bound's D_i is formed with the SAME weights (the diagonal
`Cl_c + Cl_{c−1} + Σ Cr_s (1 − w_s)`), so every application is a non-negative combination.
THE ENERGY PARTNER is unchanged: each segment flux carries the specific energy of its donor
CONTAINING cell (sL or sR by the flux's sign), the cell whose water the flux moves -- the
interpolation only sets the flux's size; the neighbour's water does not change by it.
"""
struct WTRingHDiff
    grid::WTRingGrid
    nmom::Int
    mixing::Symbol
    al::Vector{Float64}        # (ncol) azimuthal face factor hr²/A
    ar::Vector{Float64}        # (nseg) radial segment factor |seg| 2 r_f²/(v_L + v_R)
    wr::Vector{Float64}        # (nseg) the radial K interpolation weight
    nL::Vector{Int}            # (nseg) the inner side's ring neighbour toward the midpoint
    nR::Vector{Int}            # (nseg) the outer side's
    wL0::Vector{Float64}       # (nseg) the geometric interpolation weights
    wR0::Vector{Float64}
    wL::Vector{Float64}        # (nseg) the weights after the setup check (0 = fallback)
    wR::Vector{Float64}
    nfallback::Int             # segment sides the setup check reverted to :sector
    check::Bool                # the M-matrix checks on (setup and run time; off only to test them)
    Cl::Matrix{Float64}
    Cr::Matrix{Float64}
    Wl::Matrix{Float64}        # (nz, nseg) the weights of the latest call (run-time guard)
    Wr::Matrix{Float64}
    Sl::Matrix{Float64}
    Sr::Matrix{Float64}
    Fl::Vector{Matrix{Float64}}
    Fr::Vector{Matrix{Float64}}
    nsub::Base.RefValue{Int}
    nchunk::Base.RefValue{Int}
    nrevert::Base.RefValue{Int}
    red_c::Vector{Float64}
    red_n::Vector{Int}
end

# the (cell, direction) groups of the M-matrix condition: Σ over the cell's segment sides that
# interpolate toward ring neighbour `nb` of `a_s w_s`, against the azimuthal factor of the face
# between them (east face of c toward nxt, of prv toward prv)
@inline function _wtr_mm_sum(g::WTRingGrid, nL, nR, wL, wR, a, c::Int, nb::Int)
    s0 = 0.0
    @inbounds begin
        for t in g.outp[c]:(g.outp[c+1]-1)
            s = g.outs[t]
            nL[s] == nb && (s0 += a(s) * wL[s])
        end
        for t in g.inp[c]:(g.inp[c+1]-1)
            s = g.ins[t]
            nR[s] == nb && (s0 += a(s) * wR[s])
        end
    end
    return s0
end

# the setup check of variant L over the columns `cols`: a (cell, direction) group whose interpolation
# share outweighs the azimuthal face's factor goes back to the sector mean (weight 0); returns the
# number of segment sides that did
function _wtr_mm_setup!(wL, wR, g::WTRingGrid, nL, nR, wL0, wR0, al, arr, cols::UnitRange{Int})
    nfb = 0
    for c in cols, (nb, face) in ((g.nxt[c], c), (g.prv[c], g.prv[c]))
        _wtr_mm_sum(g, nL, nR, wL0, wR0, s -> arr[s], c, nb) <= al[face] && continue
        for t in g.outp[c]:(g.outp[c+1]-1)
            s = g.outs[t]
            (nL[s] == nb && wL[s] != 0.0) && (wL[s] = 0.0; nfb += 1)
        end
        for t in g.inp[c]:(g.inp[c+1]-1)
            s = g.ins[t]
            (nR[s] == nb && wR[s] != 0.0) && (wR[s] = 0.0; nfb += 1)
        end
    end
    return nfb
end

function WTRingHDiff(grid::WTRingGrid, nmom::Int; mixing::Symbol = :linear,
                     positivity_check::Bool = true)
    nmom >= 1 || throw(ArgumentError("WTRingHDiff needs at least one moment, got $(nmom)"))
    mixing in (:linear, :sector) ||
        throw(ArgumentError("the RLR ring mixing flux must be :linear or :sector, got $(mixing)"))
    g = grid
    nz, ncol, nseg = g.nz, g.ncol, g.nseg
    ax = g.ar
    al = [(ax.xf[g.row[c]+1] - ax.xf[g.row[c]])^2 / g.area[c] for c in 1:ncol]
    arr = zeros(nseg); wr = zeros(nseg)
    for s in 1:nseg
        f = g.sf[s]
        arr[s] = (g.sb[s] - g.sa[s]) * 2.0 * ax.a[f] * ax.a[f] / (ax.v[f-1] + ax.v[f])
        wr[s] = (ax.xf[f] - ax.xg[f-1]) / (ax.xg[f] - ax.xg[f-1])
    end
    # the midpoint interpolation: the neighbour on the midpoint's side, weight |x|/2 (x in
    # half-widths, the grid's mortar coordinate)
    nL = [g.xL[s] >= 0.0 ? g.nxt[g.sL[s]] : g.prv[g.sL[s]] for s in 1:nseg]
    nR = [g.xR[s] >= 0.0 ? g.nxt[g.sR[s]] : g.prv[g.sR[s]] for s in 1:nseg]
    wL0 = mixing === :linear ? [0.5 * abs(g.xL[s]) for s in 1:nseg] : zeros(nseg)
    wR0 = mixing === :linear ? [0.5 * abs(g.xR[s]) for s in 1:nseg] : zeros(nseg)
    wL = copy(wL0); wR = copy(wR0)
    nfb = mixing === :linear && positivity_check ?
          _wtr_mm_setup!(wL, wR, g, nL, nR, wL0, wR0, al, arr, 1:ncol) : 0
    return WTRingHDiff(g, nmom, mixing, al, arr, wr, nL, nR, wL0, wR0, wL, wR, nfb, positivity_check,
                       zeros(nz, ncol), zeros(nz, nseg), zeros(nz, nseg), zeros(nz, nseg),
                       zeros(nz, ncol), zeros(nz, nseg), [zeros(nz, ncol) for _ in 1:nmom],
                       [zeros(nz, nseg) for _ in 1:nmom], Ref(0), Ref(0), Ref(0),
                       zeros(Threads.maxthreadid()), zeros(Int, Threads.maxthreadid()))
end

"""
    wt_ring_mixing_summary(hd::WTRingHDiff) -> String

The ring mixing flux and its positivity fallbacks, for the start-up and census lines.
"""
function wt_ring_mixing_summary(hd::WTRingHDiff)
    hd.mixing === :sector && return "ring mortar flux sector (variant P)"
    return "ring mortar flux linear (variant L; M-matrix fallbacks to sector at setup: " *
           "$(hd.nfallback) of $(2 * hd.grid.nseg) segment sides; K-guard reverts the latest " *
           "step: $(hd.nrevert[]) level-sides)"
end

function _wt_par!(f::F, hd::WTRingHDiff, n::Int, threaded::Bool, args...) where {F}
    if threaded
        nt = hd.nchunk[] > 0 ? hd.nchunk[] : Threads.nthreads()
        Threads.@threads :static for c in 1:nt
            lo, hi = _wt_chunk(c, nt, n)
            lo <= hi && f(hd, lo, hi, args...)
        end
    else
        f(hd, 1, n, args...)
    end
    return nothing
end

function _wtr_ph_hcond_l!(hd::WTRingHDiff, c1::Int, c2::Int, K)
    g = hd.grid; C = hd.Cl
    @inbounds for c in c1:c2
        n = g.nxt[c]; a = hd.al[c]
        for k in 1:g.nz
            C[k, c] = a * (0.5 * (_wt_hk(K, k, c) + _wt_hk(K, k, n)))
        end
    end
    return nothing
end
function _wtr_ph_hcond_r!(hd::WTRingHDiff, s1::Int, s2::Int, K)
    g = hd.grid; C = hd.Cr
    @inbounds for s in s1:s2
        L = g.sL[s]; R = g.sR[s]; a = hd.ar[s]; w = hd.wr[s]
        for k in 1:g.nz
            kl = _wt_hk(K, k, L)
            C[k, s] = a * (kl + w * (_wt_hk(K, k, R) - kl))
        end
    end
    return nothing
end

# Σ of a column's face conductances per unit volume (the bound's D_i)
function _wtr_ph_hbound!(hd::WTRingHDiff, c1::Int, c2::Int)
    g = hd.grid
    D = 0.0
    @inbounds for c in c1:c2
        for k in 1:g.nz
            d = hd.Cl[k, c] + hd.Cl[k, g.prv[c]]
            for t in g.outp[c]:(g.outp[c+1]-1)
                d += hd.Cr[k, g.outs[t]]
            end
            for t in g.inp[c]:(g.inp[c+1]-1)
                d += hd.Cr[k, g.ins[t]]
            end
            D = max(D, d / g.area[c])
        end
    end
    slot = Threads.threadid()
    hd.red_c[slot] = max(hd.red_c[slot], D)
    return nothing
end

# variant L's run-time M-matrix guard (one writer per segment side: the containing column):
# each (cell, direction) group of segment sides interpolating toward one ring neighbour keeps
# its setup weights at level k while Σ Cr w ≤ the conductance of the face to that neighbour,
# else reverts to 0 (the sector mean) at that level; the reverts are counted per thread slot
function _wtr_ph_hguard!(hd::WTRingHDiff, c1::Int, c2::Int)
    g = hd.grid
    nrev = 0
    @inbounds for c in c1:c2
        nx = g.nxt[c]; p = g.prv[c]
        for k in 1:g.nz
            sn = 0.0; sp = 0.0
            for t in g.outp[c]:(g.outp[c+1]-1)
                s = g.outs[t]; v = hd.Cr[k, s] * hd.wL[s]
                hd.nL[s] == nx ? (sn += v) : (sp += v)
            end
            for t in g.inp[c]:(g.inp[c+1]-1)
                s = g.ins[t]; v = hd.Cr[k, s] * hd.wR[s]
                hd.nR[s] == nx ? (sn += v) : (sp += v)
            end
            okn = !hd.check || sn <= hd.Cl[k, c]; okp = !hd.check || sp <= hd.Cl[k, p]
            for t in g.outp[c]:(g.outp[c+1]-1)
                s = g.outs[t]; w = hd.wL[s]
                ok = hd.nL[s] == nx ? okn : okp
                hd.Wl[k, s] = ok ? w : 0.0
                (!ok && w != 0.0) && (nrev += 1)
            end
            for t in g.inp[c]:(g.inp[c+1]-1)
                s = g.ins[t]; w = hd.wR[s]
                ok = hd.nR[s] == nx ? okn : okp
                hd.Wr[k, s] = ok ? w : 0.0
                (!ok && w != 0.0) && (nrev += 1)
            end
        end
    end
    slot = Threads.threadid()
    hd.red_n[slot] += nrev
    return nothing
end

# variant L's D_i: the row's diagonal with the same weights (a segment side contributes
# Cr (1 − w), the rest of its conductance sits on the ring neighbour's entry)
function _wtr_ph_hbound_lin!(hd::WTRingHDiff, c1::Int, c2::Int)
    g = hd.grid
    D = 0.0
    @inbounds for c in c1:c2
        for k in 1:g.nz
            d = hd.Cl[k, c] + hd.Cl[k, g.prv[c]]
            for t in g.outp[c]:(g.outp[c+1]-1)
                s = g.outs[t]
                d += hd.Cr[k, s] * (1.0 - hd.Wl[k, s])
            end
            for t in g.inp[c]:(g.inp[c+1]-1)
                s = g.ins[t]
                d += hd.Cr[k, s] * (1.0 - hd.Wr[k, s])
            end
            D = max(D, d / g.area[c])
        end
    end
    slot = Threads.threadid()
    hd.red_c[slot] = max(hd.red_c[slot], D)
    return nothing
end

function _wtr_ph_hflux_l!(hd::WTRingHDiff, c1::Int, c2::Int, u, F, wgt::Float64)
    g = hd.grid
    @inbounds for c in c1:c2
        n = g.nxt[c]
        for k in 1:g.nz
            s = _wt_hdif_flux(hd.Cl[k, c], u[k, c], u[k, n])
            hd.Sl[k, c] = s
            F[k, c] += wgt * s
        end
    end
    return nothing
end
function _wtr_ph_hflux_r!(hd::WTRingHDiff, s1::Int, s2::Int, u, F, wgt::Float64)
    g = hd.grid
    @inbounds for s in s1:s2
        L = g.sL[s]; R = g.sR[s]
        for k in 1:g.nz
            f = _wt_hdif_flux(hd.Cr[k, s], u[k, L], u[k, R])
            hd.Sr[k, s] = f
            F[k, s] += wgt * f
        end
    end
    return nothing
end
# variant L: one flux per segment between the two sides' midpoint values
function _wtr_ph_hflux_r_lin!(hd::WTRingHDiff, s1::Int, s2::Int, u, F, wgt::Float64)
    g = hd.grid
    @inbounds for s in s1:s2
        L = g.sL[s]; R = g.sR[s]; nl = hd.nL[s]; nr = hd.nR[s]
        for k in 1:g.nz
            uL = u[k, L]; uR = u[k, R]
            vL = uL + hd.Wl[k, s] * (u[k, nl] - uL)
            vR = uR + hd.Wr[k, s] * (u[k, nr] - uR)
            f = _wt_hdif_flux(hd.Cr[k, s], vL, vR)
            hd.Sr[k, s] = f
            F[k, s] += wgt * f
        end
    end
    return nothing
end
function _wtr_ph_hupdate!(hd::WTRingHDiff, c1::Int, c2::Int, u, dt::Float64)
    g = hd.grid
    @inbounds for c in c1:c2
        p = g.prv[c]
        for k in 1:g.nz
            r = hd.Sl[k, p] - hd.Sl[k, c]
            open = hd.Cl[k, c] != 0.0 || hd.Cl[k, p] != 0.0
            for t in g.outp[c]:(g.outp[c+1]-1)
                s = g.outs[t]
                r -= hd.Sr[k, s]; open |= hd.Cr[k, s] != 0.0
            end
            for t in g.inp[c]:(g.inp[c+1]-1)
                s = g.ins[t]
                r += hd.Sr[k, s]; open |= hd.Cr[k, s] != 0.0
            end
            open || continue
            u[k, c] += dt * (r / g.area[c])
        end
    end
    return nothing
end

function _wt_hdif_check_K(hd::WTRingHDiff, K)
    g = hd.grid
    if K isa AbstractVector
        length(K) == g.ncol ||
            error("water transport: a per-column horizontal K must have $(g.ncol) entries, got $(length(K))")
    else
        size(K) == (g.nz, g.ncol) ||
            error("water transport: the horizontal K must be ($(g.nz), $(g.ncol)), got $(size(K))")
    end
    @inbounds for x in K
        (x >= 0.0 && isfinite(x)) ||
            error("water transport: the horizontal diffusivity must be finite and ≥ 0, got $(x)")
    end
    return nothing
end

function wt_horizontal_diffusion_bound(hd::WTRingHDiff, K, dt::Float64; threaded::Bool = false)
    _wt_hdif_check_K(hd, K)
    _wt_par!(_wtr_ph_hcond_l!, hd, hd.grid.ncol, threaded, K)
    _wt_par!(_wtr_ph_hcond_r!, hd, hd.grid.nseg, threaded, K)
    fill!(hd.red_c, 0.0)
    if hd.mixing === :sector
        _wt_par!(_wtr_ph_hbound!, hd, hd.grid.ncol, threaded)
    else
        fill!(hd.red_n, 0)
        _wt_par!(_wtr_ph_hguard!, hd, hd.grid.ncol, threaded)
        hd.nrevert[] = sum(hd.red_n)
        _wt_par!(_wtr_ph_hbound_lin!, hd, hd.grid.ncol, threaded)
    end
    return dt * maximum(hd.red_c)
end

"""
    wt_horizontal_diffusion!(U, hd::WTRingHDiff, K, dt; moments = 1:hd.nmom, threaded = false) -> nsub

The ring grid's explicit flux-form diffusion of the moment densities: the contract of the
`WTHDiff` method (the density mixed, `nsub = ⌈Δt max D / WT_HDIF_CMAX⌉` forward-Euler
applications so each is a non-negative combination with margin, conservative to rounding, the
step-mean ledgers `hd.Fl`, `hd.Fr` for the energy partner, `K = 0` the identity, bitwise at any
thread split).
"""
function wt_horizontal_diffusion!(U, hd::WTRingHDiff, K, dt::Float64; moments = 1:hd.nmom,
                                  threaded::Bool = false)
    g = hd.grid
    (length(U) == hd.nmom && all(m -> size(U[m]) == (g.nz, g.ncol), moments)) ||
        error("water transport: U must hold $(hd.nmom) ($(g.nz), $(g.ncol)) moment arrays")
    c = wt_horizontal_diffusion_bound(hd, K, dt; threaded)
    for m in moments
        fill!(hd.Fl[m], 0.0); fill!(hd.Fr[m], 0.0)
    end
    if !(c > 0.0)
        hd.nsub[] = 0
        return 0
    end
    nsub = c <= WT_HDIF_CMAX ? 1 : ceil(Int, c / WT_HDIF_CMAX)
    hd.nsub[] = nsub
    dts = dt / nsub
    wgt = 1.0 / nsub
    for _ in 1:nsub
        for m in moments
            u = U[m]
            _wt_par!(_wtr_ph_hflux_l!, hd, g.ncol, threaded, u, hd.Fl[m], wgt)
            if hd.mixing === :sector
                _wt_par!(_wtr_ph_hflux_r!, hd, g.nseg, threaded, u, hd.Fr[m], wgt)
            else
                _wt_par!(_wtr_ph_hflux_r_lin!, hd, g.nseg, threaded, u, hd.Fr[m], wgt)
            end
            _wt_par!(_wtr_ph_hupdate!, hd, g.ncol, threaded, u, dts)
        end
    end
    return nsub
end

# The E_t increment of one column carried by moment m's horizontal diffusion: every face flux of
# the step-mean ledgers carries its DONOR sub-cell's specific energy `e(k, column)` (the
# production rule); `add(k, v)` receives `dt ×` the column's divergence of the energy flux.
# Under the midpoint-interpolated mortar flux (`mixing = :linear`) a segment flux still moves
# water only between its two CONTAINING cells, so its donor is the containing cell on the
# upwind side (sL or sR), never the interpolation neighbour: each cell's energy change is the
# specific energy of the water it actually gains or loses, as on the production faces.
@inline function _wtr_hdif_energy_col!(add!, hd::WTRingHDiff, m::Int, e, c::Int, dt::Float64)
    g = hd.grid
    Fl = hd.Fl[m]; Fr = hd.Fr[m]
    p = g.prv[c]; n = g.nxt[c]
    @inbounds for k in 1:g.nz
        F = Fl[k, p]
        r = F * e(k, F >= 0.0 ? p : c)
        F = Fl[k, c]
        r -= F * e(k, F >= 0.0 ? c : n)
        for t in g.outp[c]:(g.outp[c+1]-1)
            s = g.outs[t]; F = Fr[k, s]
            r -= F * e(k, F >= 0.0 ? c : g.sR[s])
        end
        for t in g.inp[c]:(g.inp[c+1]-1)
            s = g.ins[t]; F = Fr[k, s]
            r += F * e(k, F >= 0.0 ? g.sL[s] : c)
        end
        add!(k, dt * (r / g.area[c]))
    end
    return nothing
end

"""
    wt_horizontal_diffusion_energy_increment!(dE, hd::WTRingHDiff, m, e, dt)

The ring grid's energy partner of the horizontal diffusion (the `WTHDiff` method's contract:
donor-cell specific energy on every face flux of the ledgers, `Σ A h dE = 0` to rounding).
"""
function wt_horizontal_diffusion_energy_increment!(dE::AbstractMatrix, hd::WTRingHDiff, m::Int,
                                                   e::AbstractMatrix, dt::Float64)
    for c in 1:hd.grid.ncol
        _wtr_hdif_energy_col!((k, v) -> (@inbounds dE[k, c] += v), hd, m, (k, cc) -> (@inbounds e[k, cc]), c, dt)
    end
    return dE
end
