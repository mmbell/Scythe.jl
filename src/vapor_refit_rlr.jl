# The limited refit of the vapor slot on rings (RLR: spline r, Fourier azimuth, spline z). The option,
# the safe state and the way the result goes back into B are src/vapor_refit.jl's (read its header
# first); this file holds what the rings change. Derivation:
# reference/session_2026-11_psd_aerosol/limited_vapor_refit_rlr/DERIVATION_limited_refit_rings.tex.
#
# THE PROBLEM. Ring i carries the wavenumbers k <= K_i only. A factor per face and azimuth (Zalesak)
# makes a flux with wavenumbers the ring cannot hold; what the truncation removes is a new small
# extremum, every step. The limiter must know the truncation.
#
# THE LIMITER. One leg at a time (vertical, then radial, as on RiRk). D is the filter's own change of
# the carried state, in the coefficients the model stores: for every wavenumber its free radial and
# vertical coefficients. The change x that is applied is the one
#     nearest to D,  |x - D|^2 = sum over the faces of (flux of k = 0, x minus D)^2 / W
#                               + 2 sum over k >= 1 of (x_k - D_k)' P (x_k - D_k),
#     conservative (no net k = 0 change of a line; through a child's border face what the flux gives),
#     with q* + x inside its box at every ring point, evaluated as the model evaluates it: each ring
#     with its own wavenumbers.
# q* is the safe state's full vapor (slot + reference profile). The box of a point is the range of q*
# over the point and its neighbours in the leg's direction: the two levels beside it (vertical leg), or
# the ring points within one radial cell and one cell (or one ring spacing, if wider) along the ring
# (radial leg). x = 0 is always admissible, so the problem always has its one solution; where D itself
# is admissible x = D, the full refit. Unknown and constraint both live in what the rings carry: there
# is nothing left to truncate. No value but the vapor's own appears in the bounds.
#
# Only k = 0 carries the integral, and its distance is measured in FLUX: a correction is taken from the
# neighbouring cells, not from the whole line. The vertical leg measures each level in units of its own
# box (`_vrr_scale_levels!`).
#
# THE SOLVE. ADMM (operator splitting) between the metric and the boxes. The ring points are an exact
# quadrature for the products of the ring's wavenumbers, so the linear step is one small constant matrix
# per wavenumber. The boxes the sweeps aim at are drawn in by VR_RING_ETA of the level's largest box, so
# that a finite number of sweeps ends inside the true ones; a level stops when it is within VR_RING_TOL,
# or after VR_RING_SWEEPS sweeps. Whatever is then left above VR_RING_NET of the level's largest box is
# removed by scaling the level's change (the whole patch's for the vertical leg, which couples the
# levels): the bound on what one refit can add. The numbers are ratios; none depends on a grid or field.

"ADMM penalty, relative to the metric (sets the speed, not the result)."
const VR_RING_RHO = 10.0
"ADMM over-relaxation."
const VR_RING_ALPHA = 1.6
"Sweeps aim this share of the level's largest box inside the box."
const VR_RING_ETA = 1.0e-6
"A level is done when no point is outside its box by more than this share of the largest."
const VR_RING_TOL = 1.0e-7
"The largest share by which a refit may leave a box (the change is scaled to it)."
const VR_RING_NET = 1.0e-2
"Most sweeps per leg and level."
const VR_RING_SWEEPS = 40

struct VRRing
    rows::UnitRange{Int}        # its points
    E::Matrix{Float64}          # [N, 1 + 2K]: values from the slots (k = 0, then cos and sin parts)
    j0::Int                     # first of the four radial coefficients that reach it
    phi::NTuple{4,Float64}
    w::Float64                  # radial quadrature weight, radius included, over N
end

"The ring limiter of one slot: geometry, constant matrices, work arrays (all built once)."
mutable struct VRRingLimiter
    li::VRLeg; lk::VRLeg
    ns::Int; npt::Int
    rings::Vector{VRRing}
    ptr::Vector{Int}; idx::Vector{Int}                       # radial leg: a point's neighbours
    H::Vector{Matrix{Float64}}; HM::Vector{Matrix{Float64}}  # k >= 1, either leg
    Hr::Matrix{Float64}; HMr::Matrix{Float64}; cr::Vector{Float64}   # k = 0, radial leg; closure
    Hz::Matrix{Float64}; HMz::Matrix{Float64}                        # k = 0, vertical leg; closure
    wz::Vector{Float64}; cz::Vector{Float64}                         # (_vrr_scale_levels!)
    P0i::Matrix{Float64}
    V::Matrix{Float64}; Z::Matrix{Float64}; Y::Matrix{Float64}       # [point, level]
    lo::Matrix{Float64}; hi::Matrix{Float64}; Vf::Matrix{Float64}
    xf::Array{Float64,3}; Lo::Array{Float64,3}                       # [n_i, level, slot]
    x::Array{Float64,3}; D::Array{Float64,3}                         # [m_i, level, slot]
    cb::Vector{Matrix{Float64}}                                      # per ring [1 + 2K, level]
    sweeps::Int; legs::Int; limited::Int; scaled::Int
end

"sum over the faces of flux^2 / (mean weight of its cells), as a matrix on the change of the cells"
function _vrr_flux_metric(W::Vector{Float64}, openL::Bool, openR::Bool)
    m = length(W); M = zeros(m, m)
    for f in 1:m-1
        c = openL ? [j > f ? W[j] : 0.0 for j in 1:m] : [j <= f ? W[j] : 0.0 for j in 1:m]   # from the closed end
        M .+= (c * c') ./ (0.5 * (W[f] + W[f+1]))
    end
    (openL || openR) && (M .+= (W * W') ./ W[openL ? 1 : m])
    return M
end

function VRRingLimiter(patch, v::Int, li::VRLeg, lk::VRLeg)
    gp = patch.params; si = patch.ibasis.data[1, v]
    nr = gp.iDim; n = li.n; m = li.m; Kw = nr + gp.patchOffsetL
    par = [patch.jbasis.data[r, 1].params for r in 1:nr]
    M = zeros(nr, n); e = zeros(n)
    for j in 1:n
        e .= 0.0; e[j] = 1.0
        M[:, j] .= CubicBSpline.SItransform(si.params, e, si.mishPoints)
    end
    SB = Matrix(si._sb_matrix); wr = vec(sum(SB; dims = 1)); rad = si.mishPoints
    rings = VRRing[]; X = Float64[]; Yc = Float64[]; o = 0
    for r in 1:nr
        N = par[r].yDim; K = par[r].kmax
        lam = [par[r].ymin + 2π * (l - 1) / N for l in 1:N]
        j0 = min(findfirst(!iszero, view(M, r, :)), n - 3)
        push!(rings, VRRing(o+1:o+N, _nbr_syn(lam, K), j0, ntuple(q -> M[r, j0+q-1], 4), wr[r] / N))
        append!(X, rad[r] .* cos.(lam)); append!(Yc, rad[r] .* sin.(lam)); o += N
    end
    # neighbours: radially within a cell; along the ring within a cell, or a ring spacing if wider
    dr = (gp.iMax - gp.iMin) / gp.num_cells; arc = [2π * rad[r] / par[r].yDim for r in 1:nr]
    ptr = [1]; idx = Int[]
    for r in 1:nr, p in rings[r].rows
        for q in 1:nr
            abs(rad[q] - rad[r]) <= 1.01dr || continue
            L2 = max(dr, 1.01arc[r], 1.01arc[q])^2
            for t in rings[q].rows
                (X[t] - X[p])^2 + (Yc[t] - Yc[p])^2 - (rad[q] - rad[r])^2 <= L2 && push!(idx, t)
            end
        end
        push!(ptr, length(idx) + 1)
    end
    G = zeros(m, n)
    for q in eachindex(li.Gv)
        G[li.Gi[q], li.Gj[q]] = li.Gv[q]
    end
    sym(A) = Symmetric(0.5 .* (A .+ A'))
    P = Matrix(sym(G * li.P * G')); rho = VR_RING_RHO
    H = Matrix{Float64}[]; HM = Matrix{Float64}[]
    for k in 1:Kw
        Pk = G * (SB * Diagonal([p.kmax >= k ? 1.0 : 0.0 for p in par]) * M) * G'
        h = inv(sym(2.0 .* P .+ 2.0rho .* Pk)); push!(H, h); push!(HM, 2.0 .* h * P)
    end
    open_ = li.pinL || li.pinR
    M0 = _vrr_flux_metric(li.W, li.pinL, li.pinR); Hr = Matrix(inv(sym(M0 .+ rho .* P)))
    cr = Hr * li.W; cr ./= dot(li.W, cr); open_ && (cr .= 0.0)
    ns = 1 + 2Kw; nl = lk.m
    pts() = zeros(o, nl)
    return VRRingLimiter(li, lk, ns, o, rings, ptr, idx, H, HM, Hr, Hr * M0, cr, zeros(nl, nl), zeros(nl, nl), zeros(nl), zeros(nl), Matrix(inv(sym(P))),
                         pts(), pts(), pts(), pts(), pts(), zeros(o, lk.n), zeros(n, nl, ns), zeros(n, nl, ns),
                         zeros(m, nl, ns), zeros(m, nl, ns), [zeros(size(R.E, 2), nl) for R in rings], 0, 0, 0, 0)
end

# V[:, 1:na]: values at the ring points of the radial coefficients xf[n_i, 1:na, slot]
function _vrr_values!(V::Matrix{Float64}, L::VRRingLimiter, xf::Array{Float64,3}, na::Int)
    Threads.@threads for q in eachindex(L.rings)
        R = L.rings[q]; c = L.cb[q]; j = R.j0; f1, f2, f3, f4 = R.phi
        @inbounds for a in 1:na, s in axes(c, 1)
            c[s, a] = f1 * xf[j, a, s] + f2 * xf[j+1, a, s] + f3 * xf[j+2, a, s] + f4 * xf[j+3, a, s]
        end
        mul!(view(V, R.rows, 1:na), R.E, view(c, :, 1:na))
    end
    return V
end

# Lo[:, 1:na, :]: loads of rho Z - Y, sum over the rings of w phi_j E' (.); V is overwritten
function _vrr_loads!(L::VRRingLimiter, na::Int)
    V, Z, Y = L.V, L.Z, L.Y; rho = VR_RING_RHO
    Threads.@threads for q in eachindex(L.rings)
        R = L.rings[q]
        @inbounds for a in 1:na
            @simd for p in R.rows
                V[p, a] = rho * Z[p, a] - Y[p, a]
            end
        end
        mul!(view(L.cb[q], :, 1:na), transpose(R.E), view(V, R.rows, 1:na))
    end
    Lo = L.Lo
    @inbounds for s in 1:L.ns, a in 1:na, i in axes(Lo, 1)
        Lo[i, a, s] = 0.0
    end
    @inbounds for (R, c) in zip(L.rings, L.cb), q in 1:4
        f = R.w * R.phi[q]; j = R.j0 + q - 1
        for a in 1:na
            @simd for s in axes(c, 1)
                Lo[j, a, s] += f * c[s, a]
            end
        end
    end
    return Lo
end

# xf = G' x on the first na levels (the change of a pinned coefficient is zero)
function _vrr_full!(xf::Array{Float64,3}, li::VRLeg, x::Array{Float64,3}, na::Int)
    @inbounds for s in axes(xf, 3), a in 1:na
        for i in axes(xf, 1)
            xf[i, a, s] = 0.0
        end
        for e in eachindex(li.Gv)
            xf[li.Gj[e], a, s] += li.Gv[e] * x[li.Gi[e], a, s]
        end
    end
    return xf
end

"largest distance of V[:, a] outside the box of level z"
function _vrr_outside(V, lo, hi, a::Int, z::Int)
    w = 0.0
    @inbounds @simd for p in axes(V, 1)
        w = max(w, V[p, a] - hi[p, z], lo[p, z] - V[p, a])
    end
    return w
end

"""
The vertical leg in units of each level's own largest box, sig[z] (vapor falls by orders of magnitude
with height; without this the upper levels are the last to converge): d, V, lo, hi divided by it, and
the k = 0 matrices of the scaled line. The levels stay coupled through the flux only.
"""
function _vrr_scale_levels!(L::VRRingLimiter, d::Vector{Float64}, box::Vector{Float64}, sig::Vector{Float64})
    lk = L.lk; nl = lk.m; mib = L.li.m * L.ns; W = lk.W .* sig
    Threads.@threads for z in 1:nl
        f = 1.0 / sig[z]
        @inbounds @simd for p in 1:L.npt
            L.V[p, z] *= f; L.lo[p, z] *= f; L.hi[p, z] *= f
        end
        @inbounds @simd for q in (mib*(z-1)+1):(mib*z)
            d[q] *= f
        end
    end
    box ./= sig
    M = zeros(nl, nl)
    for f in 1:nl-1                                        # flux^2 / (W sig_below sig_above)
        g = 1.0 / (0.5 * (lk.W[f] + lk.W[f+1]) * sig[f] * sig[f+1])
        for b in 1:f, a in 1:f
            M[a, b] += g * W[a] * W[b]
        end
    end
    H = inv(Symmetric(M + VR_RING_RHO * Diagonal(lk.W))); H = 0.5 .* (H .+ H')
    L.Hz .= H; mul!(L.HMz, H, M); L.wz .= W
    c = H * W; L.cz .= c ./ dot(W, c)
    return nothing
end

# the start of a leg's sweeps: Z inside the drawn-in boxes, Y zero, D the levels `act`
function _vrr_begin!(L::VRRingLimiter, d::Vector{Float64}, box::Vector{Float64}, act::Vector{Int}, na::Int)
    lo, hi, V, Z, Y, D = L.lo, L.hi, L.V, L.Z, L.Y, L.D; m = L.li.m; ns = L.ns
    Threads.@threads for a in 1:na
        z = act[a]; e = VR_RING_ETA * box[z]
        @inbounds @simd for p in axes(V, 1)
            h = min(e, 0.5 * (hi[p, z] - lo[p, z]))
            Z[p, a] = clamp(V[p, z], lo[p, z] + h, hi[p, z] - h); Y[p, a] = 0.0
        end
    end
    @inbounds for s in 1:ns, a in 1:na, i in 1:m
        D[i, a, s] = d[i+m*((s-1)+ns*(act[a]-1))]
    end
    return nothing
end

# the linear step: x from D and the loads, one matrix per wavenumber
function _vrr_linear!(L::VRRingLimiter, na::Int, vert::Bool, g::Matrix{Float64}, X0::Matrix{Float64})
    li, lk = L.li, L.lk; x, D, Lo = L.x, L.D, L.Lo
    gs = view(g, :, 1:na); X = view(X0, :, 1:na)
    for s in 1:L.ns
        fill!(gs, 0.0)
        @inbounds for a in 1:na, e in eachindex(li.Gv)
            gs[li.Gi[e], a] += li.Gv[e] * Lo[li.Gj[e], a, s]
        end
        Da = view(D, :, 1:na, s); xa = view(x, :, 1:na, s)
        if s > 1
            k = s ÷ 2
            mul!(xa, L.HM[k], Da); mul!(xa, L.H[k], gs, 1.0, 1.0)
        elseif vert                                        # the columns of the radial coefficients
            mul!(X, L.P0i, gs)
            @inbounds for a in 1:na, i in 1:li.m
                X[i, a] *= lk.W[a]
            end
            mul!(xa, X, transpose(L.Hz)); mul!(xa, Da, transpose(L.HMz), 1.0, 1.0)
            @inbounds for i in 1:li.m
                t = 0.0
                for a in 1:na
                    t += xa[i, a] * L.wz[a]
                end
                for a in 1:na
                    xa[i, a] -= t * L.cz[a]
                end
            end
        else
            mul!(xa, L.HMr, Da); mul!(xa, L.Hr, gs, 1.0, 1.0)
            @inbounds for a in 1:na
                t = 0.0
                for i in 1:li.m
                    t += xa[i, a] * li.W[i]
                end
                for i in 1:li.m
                    xa[i, a] -= t * L.cr[i]
                end
            end
        end
    end
    return nothing
end

# the step in the boxes; out[a]: how far the current change is outside
function _vrr_boxes!(L::VRRingLimiter, box::Vector{Float64}, act::Vector{Int}, na::Int, out::Vector{Float64})
    lo, hi, V, Z, Y = L.lo, L.hi, L.V, L.Z, L.Y; rho = VR_RING_RHO; al = VR_RING_ALPHA
    Threads.@threads for a in 1:na
        z = act[a]; e = VR_RING_ETA * box[z]
        out[a] = _vrr_outside(V, lo, hi, a, z)
        @inbounds @simd for p in axes(V, 1)
            h = al * V[p, a] + (1.0 - al) * Z[p, a]
            b = min(e, 0.5 * (hi[p, z] - lo[p, z]))
            zn = clamp(h + Y[p, a] / rho, lo[p, z] + b, hi[p, z] - b)
            Y[p, a] += rho * (h - zn); Z[p, a] = zn
        end
    end
    return nothing
end

# out of the solver's level a into d's level z, times th
function _vrr_put!(d::Vector{Float64}, L::VRRingLimiter, a::Int, z::Int, th::Float64)
    m = L.li.m; ns = L.ns; x = L.x
    @inbounds for s in 1:ns, i in 1:m
        d[i+m*((s-1)+ns*(z-1))] = th * x[i, a, s]
    end
    return nothing
end

"""
    vapor_refit_ring_limit!(d, L, vert) -> d

The filter's change `d[m_i, slot, level]` of one leg (`vert`: the vertical one) replaced by the
nearest conservative change that the rings carry and that keeps the change at every ring point inside
`L.lo, L.hi` (which contain 0).
"""
function vapor_refit_ring_limit!(d::Vector{Float64}, L::VRRingLimiter, vert::Bool)
    li = L.li; m = li.m; ns = L.ns; nl = L.lk.m; x = L.x
    @inbounds for a in 1:nl, s in 1:ns, i in 1:m
        x[i, a, s] = d[i+m*((s-1)+ns*(a-1))]
    end
    _vrr_values!(L.V, L, _vrr_full!(L.xf, li, x, nl), nl)
    box = zeros(nl); out = zeros(nl)
    @inbounds for z in 1:nl
        b = 0.0
        @simd for p in 1:L.npt
            b = max(b, L.hi[p, z] - L.lo[p, z])
        end
        box[z] = b; out[z] = _vrr_outside(L.V, L.lo, L.hi, z, z)
    end
    L.legs += 1
    act = [z for z in 1:nl if out[z] > VR_RING_TOL * box[z]]
    isempty(act) && return d
    sig = ones(nl)
    if vert                                                # the columns couple the levels
        act = collect(1:nl); sig = max.(box, 1.0e-9 * maximum(box))
        _vrr_scale_levels!(L, d, box, sig)
    end
    na = length(act); L.limited += na
    _vrr_begin!(L, d, box, act, na)
    g = zeros(m, nl); X0 = zeros(m, nl)
    for it in 1:VR_RING_SWEEPS
        _vrr_loads!(L, na); L.sweeps += na
        _vrr_linear!(L, na, vert, g, X0)
        _vrr_values!(L.V, L, _vrr_full!(L.xf, li, x, na), na)
        _vrr_boxes!(L, box, act, na, out)
        last_ = it == VR_RING_SWEEPS
        scale(a, z) = (c = VR_RING_NET * box[z]; out[a] > c ? c / out[a] : 1.0)
        if vert
            all(a -> out[a] <= VR_RING_TOL * box[a], 1:nl) || last_ || continue
            th = minimum(a -> scale(a, a), 1:nl); th < 1.0 && (L.scaled += 1)
            foreach(a -> _vrr_put!(d, L, a, a, th * sig[a]), 1:nl)
            break
        end
        kept = 0
        for a in 1:na
            z = act[a]
            if last_ || out[a] <= VR_RING_TOL * box[z]
                th = scale(a, z); th < 1.0 && (L.scaled += 1)
                _vrr_put!(d, L, a, z, th)
            else                                           # close the ranks
                kept += 1
                if kept < a
                    act[kept] = z
                    @views L.Z[:, kept] .= L.Z[:, a]; @views L.Y[:, kept] .= L.Y[:, a]
                    @views L.D[:, kept, :] .= L.D[:, a, :]
                end
            end
        end
        kept == 0 && break
        na = kept
    end
    return d
end

# ── The boxes, of the change ────────────────────────────────────────────────────────────────

# V[:, 1:m_k]: the safe state's slot at the ring points -> box of the vertical leg. The first and the
# last free level have one neighbour: what the boundary condition makes of the level beyond (linear at a
# natural end) is no value of the field, and an end allowed to move toward it runs away over thousands of
# refits.
function _vrr_box_vertical!(L::VRRingLimiter, bar::Vector{Float64})
    lk = L.lk; n = lk.n; Vf = L.Vf
    fill!(Vf, 0.0)
    @inbounds for e in eachindex(lk.Gv)
        g = lk.Gv[e]; i = lk.Gi[e]; j = lk.Gj[e]
        @simd for p in 1:L.npt
            Vf[p, j] += g * L.V[p, i]
        end
    end
    @inbounds for q in 1:n
        b = bar[q]
        @simd for p in 1:L.npt
            Vf[p, q] += b
        end
    end
    Threads.@threads for j in 1:lk.m
        q = j + lk.rL
        @inbounds for p in 1:L.npt
            c = Vf[p, q]
            l = j > 1 ? Vf[p, q-1] : c; r = j < lk.m ? Vf[p, q+1] : c
            L.lo[p, j] = min(c, l, r) - c; L.hi[p, j] = max(c, l, r) - c
        end
    end
    return nothing
end

# ... of the radial leg (the reference profile is the same on a level and drops out)
function _vrr_box_radial!(L::VRRingLimiter)
    V = L.V
    Threads.@threads for z in 1:L.lk.m
        @inbounds for p in 1:L.npt
            c = V[p, z]; a = c; b = c
            for t in L.ptr[p]:L.ptr[p+1]-1
                x = V[L.idx[t], z]; a = min(a, x); b = max(b, x)
            end
            L.lo[p, z] = a - c; L.hi[p, z] = b - c
        end
    end
    return nothing
end

# ── The patch ───────────────────────────────────────────────────────────────────────────────

"""
    VaporRefitRing

The limited refit of an RLR patch's vapor slot, `VaporRefit`'s ring counterpart: every field has the
azimuthal slot (k = 0, then the cosine and sine parts) as its middle dimension.
"""
mutable struct VaporRefitRing <: AbstractVaporRefit
    slot::Int
    li::VRLeg
    lj::Nothing
    lk::VRLeg
    ns::Int
    Pk::Vector{Matrix{Float64}}     # per slot group k + 1: the mass matrix over the rings that carry k
    Qk::Vector{Matrix{Float64}}     # P + Q minus that one
    lim::VRRingLimiter
    bar::Vector{Float64}
    pinned::Bool
    c::Vector{Float64}
    ah::Vector{Float64}             # the carried trio (n_i, ns, m_k)
    an::Vector{Float64}             # the trio of the new time
    ahz::Vector{Float64}
    T::Vector{Float64}
    x::Vector{Vector{Float64}}
    keep::Bool
    icol::Matrix{Float64}
    vshare::Matrix{Float64}         # [stored block, collar side]
    gain::Vector{Float64}           # [vertical block]: k = 0
    ns_::Int; nstep::Int
end

_vr_nj(r::VaporRefitRing) = r.ns
_vr_mj(r::VaporRefitRing) = r.ns
_vr_time!(r::VaporRefitRing, t0) = (r.ns_ += time_ns() - t0)

"`vapor_refit_build` on RLR; `icols` lists, per collar side of a parent, its rings."
function vapor_refit_ring_build(patch, slot::Int, nubar::Vector{Float64};
                                icols::Vector{Vector{Int}} = Vector{Int}[])
    isempty(patch.ibasis.wn) || throw(ArgumentError(
        "options[:vapor_refit] = :limited on RLR is not built with a radial spline per wavenumber " *
        "(numerics.wavenumber_cut, numerics.axis_regularity)"))
    si = patch.ibasis.data[1, slot]; sk = patch.kbasis.data[slot]
    li = VRLeg(si, "the radial direction of the vapor slot")
    lk = VRLeg(sk, "the vertical direction of the vapor slot")
    (sk._ahat_bc || (si._ahat_bc && !(li.pinL || li.pinR))) && throw(ArgumentError(
        "options[:vapor_refit] = :limited: the vapor slot carries an inhomogeneous wall condition"))
    (li.pinL && li.pinR) && throw(ArgumentError(
        "options[:vapor_refit] = :limited: a patch that is a child on both sides is not built"))
    gp = patch.params; ns = 1 + 2 * (gp.iDim + gp.patchOffsetL)
    size(patch.spectral, 1) == li.n * ns * lk.n || error("vapor_refit: unexpected RLR spectral layout")
    M = zeros(gp.iDim, li.n); e = zeros(li.n)
    for j in 1:li.n
        e .= 0.0; e[j] = 1.0
        M[:, j] .= CubicBSpline.SItransform(si.params, e, si.mishPoints)
    end
    SB = Matrix(si._sb_matrix); kr = [patch.jbasis.data[r, 1].params.kmax for r in 1:gp.iDim]
    Pk = [(A = SB * Diagonal(Float64.(kr .>= k)) * M; 0.5 .* (A .+ A')) for k in 0:(ns ÷ 2)]
    w = vec(sum(SB; dims = 1))
    icol = [sum(w[q] * M[q, j] for q in cols) for j in 1:li.n, cols in icols]
    bar = _vr_bar(sk, lk, nubar)
    pinned = li.pinL || li.pinR; full = li.n * ns * lk.n
    trio() = zeros(pinned ? li.n * ns * lk.m : 0)
    return VaporRefitRing(slot, li, nothing, lk, ns, Pk, [li.PQ .- A for A in Pk], VRRingLimiter(patch, slot, li, lk),
                          bar, pinned, zeros(li.m * ns * lk.m), trio(), trio(), zeros(pinned ? full : 0), zeros(full),
                          [zeros(full) for _ in 1:7], pinned || !isempty(icols), reshape(icol, li.n, length(icols)),
                          zeros(ns * lk.n, length(icols)), zeros(lk.n), 0, 0)
end

function _vr_ahat!(r::VaporRefitRing, patch)
    M = Springsteel._wavenumber_ahat_matrix(patch, r.slot)
    M === nothing && error("vapor_refit: the child patch has no border data")
    copyto!(r.ahz, 1, M, 1, length(r.ahz))
    return r.ahz
end

# y(:, s, a) += or = K[k(s)] x(:, s, a), a banded radial matrix per wavenumber
function _vrr_band!(y::Vector{Float64}, K::Vector{Matrix{Float64}}, x::Vector{Float64}, n::Int, ns::Int,
                    na::Int, add::Bool)
    @inbounds for a in 1:na, s in 1:ns
        o = n * ((s - 1) + ns * (a - 1)); A = K[1+s÷2]
        for i in 1:n
            v = add ? y[o+i] : 0.0
            for j in max(1, i - 3):min(n, i + 3)
                v += A[i, j] * x[o+j]
            end
            y[o+i] = v
        end
    end
    return y
end

function vapor_refit_apply!(r::VaporRefitRing, B, patch; limit::Bool = true)
    t0 = time_ns()
    li, lk, ns, L = r.li, r.lk, r.ns, r.lim
    ni, nk, mi, mk = li.n, lk.n, li.m, lk.m
    full = ni * ns * nk; free = mi * ns * mk; nib = ni * ns; mib = mi * ns
    c, T = r.c, r.T
    s, d, V, y, z, u, w = r.x
    fill!(r.gain, 0.0); fill!(r.vshare, 0.0)

    # the carried state with every coefficient, and T = (PQ_i PQ_k - P_ik P_k) u per wavenumber
    _vr_bc!(u, li, c, 1, ns * mk, true)
    r.pinned && _vr_add!(u, r.ah, nib * mk)
    _vr_bc!(y, lk, u, nib, 1, true); copyto!(u, y)
    _vr_band!(y, lk.Q, u, nib, 1)
    _vr_band!(w, lk.PQ, u, nib, 1)
    _vr_collar!(r, y, ni)
    _vrr_band!(T, r.Pk, y, ni, ns, nk, false)
    _vrr_band!(T, r.Qk, w, ni, ns, nk, true)

    # the safe state
    copyto!(y, 1, view(B, :, r.slot), 1, full)
    _vr_add!(y, T, full)
    r.pinned && _vr_ahat!(r, patch)
    _vr_coefficients!(s, y, r, z, w)
    fill!(V, 0.0)
    if r.pinned
        # V: the vertical filter's change of what the trio adds to the free coefficients (the full refit
        # filters it in the end state's load, not in the border data); limited with the rest below
        _vr_trio!(r.an, r, z, w)
        _vr_band!(y, li.PQ, r.ah, 1, ns * mk); _vr_bc!(d, li, y, 1, ns * mk, false); _vr_solve!(d, li, 1, ns * mk)
        _vr_bc!(y, lk, d, mib, 1, true); _vr_filter!(V, lk, y, z, mib, 1)
        _vr_bc!(y, lk, r.ah, nib, 1, true); _vr_filter!(w, lk, y, z, nib, 1)
        _vr_add!(r.ah, w, nib * mk)
    end
    # the safe state at the ring points, level by level: L.V
    ringstate!() = begin
        _vr_bc!(y, li, s, 1, ns * mk, true); r.pinned && _vr_add!(y, r.an, nib * mk)
        @inbounds for q in 1:ns, a in 1:mk, i in 1:ni
            L.xf[i, a, q] = y[i+ni*((q-1)+ns*(a-1))]
        end
        _vrr_values!(L.V, L, L.xf, mk)
    end
    # the filter of the carried state: vertical, limited
    _vr_bc!(y, lk, c, mib, 1, true); _vr_filter!(d, lk, y, z, mib, 1)
    _vr_add!(d, V, free)
    if limit
        ringstate!(); _vrr_box_vertical!(L, r.bar)
        vapor_refit_ring_limit!(d, L, true)
    end
    _vr_add!(c, d, free); _vr_add!(s, d, free)
    @inbounds @simd for q in 1:free
        c[q] -= V[q]; V[q] = d[q]
    end
    if r.keep
        _vr_bc!(y, li, V, 1, ns * mk, true)
        _vr_toB_jk!(w, z, y, r, ni)
        _vr_collar!(r, w, ni)
    end
    # ... and radial
    _vr_bc!(y, li, c, 1, ns * mk, true); r.pinned && _vr_add!(y, r.ah, nib * mk)
    _vrr_band!(w, r.Qk, y, ni, ns, mk, false)
    _vr_bc!(d, li, w, 1, ns * mk, false); _vr_solve!(d, li, 1, ns * mk)
    @inbounds @simd for q in 1:free
        d[q] = -d[q]
    end
    if limit
        ringstate!(); _vrr_box_radial!(L)
        vapor_refit_ring_limit!(d, L, false)
    end
    if r.pinned                         # k = 0: what entered through the open border face
        g = zeros(mk)
        @inbounds for a in 1:mk, i in 1:mi
            g[a] += li.W[i] * d[i+mib*(a-1)]
        end
        gf = zeros(nk)
        for e in eachindex(lk.Gv)
            gf[lk.Gj[e]] += lk.Gv[e] * g[lk.Gi[e]]
        end
        mul!(r.gain, lk.PQ, gf)
    end
    # back into B
    _vr_add!(V, d, free)
    _vr_bc!(y, li, V, 1, ns * mk, true); _vr_band!(u, li.PQ, y, 1, ns * mk)
    _vr_toB_jk!(w, z, u, r, ni)
    _vr_add!(T, w, full)
    v = r.slot
    @inbounds for q in 1:full
        B[q, v] += T[q]
    end
    r.ns_ += time_ns() - t0; r.nstep += 1
    return nothing
end

# the bookings of the spline grids keep the side errors of src/nest_mass_refit.jl
vapor_refit_book!(nb::NestBooks, r::VaporRefit) = vapor_refit_book!(nb.nmr, r)

"""
    vapor_refit_book!(nb::NestRingBooks, r::VaporRefitRing)

The limited refit's part of the RLR interface books, per vertical block and booked wavenumber. A child's
border: k = 0, what entered through the open face (the merged B already holds it). k >= 1 has no
conserved integral and its pin error is the pinned fit minus the free fit; the load the limiter added
would enter that difference although it crossed no interface, so its part is taken out and the booked
k >= 1 are those of the end state's own load. A parent's collar: the vertical filter's part inside it.
"""
function vapor_refit_book!(nb::NestRingBooks, r::VaporRefitRing)
    si = findfirst(==(r.slot), nb.slots)
    si === nothing && return nothing
    T = reshape(r.T, :, 1); c = 0
    for (d, s) in enumerate(nb.sides)
        if s.kind === :collar
            c = s.link
            @inbounds for z in 1:nb.nz, a in 1:s.nsb
                nb.colshare[(z-1)*s.nsb+a, si, d] += r.vshare[(z-1)*nb.nslz+a, c]
            end
        else
            n = nb.nz * s.nsb; Ia = zeros(1, n); If = zeros(1, n)
            _nbr_apply!(Ia, s.err[si], T, 1, nothing, nb.bI, nb.nz, nb.nslz)
            _nbr_apply!(If, s.free[si], T, 1, nothing, nb.bI, nb.nz, nb.nslz)
            @inbounds for z in 1:nb.nz, a in 1:s.nsb
                q = (z - 1) * s.nsb + a
                nb.gain[q, si, d] = a == 1 ? r.gain[z] : If[1, q] - Ia[1, q]
            end
        end
    end
    return nothing
end

function vapor_refit_summary(r::VaporRefitRing)
    n = max(r.nstep, 1); L = r.lim
    println("vapor_refit cost over $(r.nstep) steps: $(round(r.ns_ / n / 1.0e6; digits = 2)) ms/step on the " *
            "loop master; per step $(round(L.limited / n; digits = 1)) of $(2 * L.lk.m) level-legs limited, " *
            "$(round(L.sweeps / n; digits = 1)) level sweeps, $(round(L.scaled / n; digits = 3)) scaled")
end
