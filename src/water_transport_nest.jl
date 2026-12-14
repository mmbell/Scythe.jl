# water_transport_nest.jl -- the NEST CONDENSATE REGISTER at the kernel level: the FV/DG
# condensate transport (src/water_transport.jl) across a nest interface.
#
# Design (accepted by the author 2026-12-10; implementation note, "M2: the register" and the
# interface-error study of 2026-12-13): the interface face carries ONE agreed flux, booked
# identically on both sides; no post-hoc mass correction near the interface.
#
#   * THE CUT. Each patch's sub-cell grid is cut at the interface: its nominal sub-columns are
#     ACTIVE, the sub-columns beyond the interface are FROZEN (`WTOpen`). A parent's frozen
#     columns are its collar (one parent cell inside the child), holding the child's state
#     RESTRICTED onto them (a conservative overlap average); a child's are one ghost cell of its
#     own resolution outside its edge, holding the parent's state PROLONGED onto them. Frozen
#     columns are never transported: they are the limiter neighbour of the active end sub-column
#     (the "ghost slope") and nothing else, so restriction and prolongation create and destroy
#     nothing (no water is counted in a frozen column).
#   * THE DRY-AIR MASS FLUX at the face is decided by the parent's closure (its `free` face:
#     the face is interior to the parent's grid, so its first guess is the two-sided one) and
#     IMPOSED on the child for every child step of the parent step. A child whose other end is
#     closed (a wall, the axis) or imposed absorbs the mismatch of the two patches' dry-mass
#     books in the closure's uniform rate ε, exactly as one patch does its own.
#   * THE WATER FLUX. On a level where the mass flux leaves a patch, that patch is the donor: it
#     computes the face flux from its own state (bounded PLM; DG falls back to FV at the face so
#     the receiver never gets a DG undershoot) and books it as OUTFLOW (`mout`). The receiver
#     takes the donor's booked outflow as an inflow RATE (`rin`), a face flux in its own update.
#     Parent to child: the parent steps first, so the child receives the parent's step-mean
#     outflow for the same window (no lag). Child to parent: the child's outflow, integrated
#     over its sub-steps of the window, is delivered to the parent as a constant inflow rate over
#     the parent's NEXT step (the register's one-window lag; the mass in transit is the register
#     content). Every donor flux is bounded by its own content, every delivery is non-negative:
#     the register makes no negative.
#
# This file holds the kernel side: the closure of a cut grid, the open faces' ledgers inside the
# SSP-RK3 stages, the conservative overlap remap, and the window bookkeeping that the model
# coupling (src/water_transport_model.jl, src/nesting.jl) and the kernel tests share.

# ── The open faces inside a stage ─────────────────────────────────────────────────────────────

# Whether level k of open face `f` takes the DELIVERED inflow (the mass flux points into the
# active range, or is zero): the donor is the other patch.
@inline _wt_open_in(f::WTOpenFace, G::Float64) = f.side * G <= 0.0

# The open face at x face `q` of `op`, or nothing.
function _wt_open_face_at(op::WTOpen, q::Int)
    for f in op.faces
        f.face == q && return f
    end
    return nothing
end

# Whether spline cell `ci` (x) is frozen.
function _wt_open_cell_frozen(op::WTOpen, ci::Int)
    c = WT_NQ * (ci - 1) + 1
    return !(op.ia <= c <= op.ib)
end

"""
    _wt_open_inward!(work, op, m)

Moment `m`'s ledger at every open face, on the levels where the mass flux points into the active
range: the delivered inflow `−side · rin`. Idempotent.
"""
function _wt_open_inward!(work::WTWork, op::WTOpen, m::Int)
    nz = work.grid.nz
    F = work.Fx[m]; Gx = work.Gx
    for f in op.faces
        q = f.face; s = f.side
        @inbounds for k in 1:nz
            _wt_open_in(f, Gx[k, q]) && (F[k, q] = -(s * f.rin[k, m]))
        end
    end
    return nothing
end

"""
    _wt_open_faces!(work, op, moments, stage, dt)

The open faces' ledgers of one SSP-RK3 stage, after every face flux and bound of the stage was
formed from the patch's own state: on an inward level the face carries the delivered inflow
(`−side · rin`); on an outward level the patch's own (donor) flux stays, is booked into `mout`
with the stage's weight (1/6, 1/6, 2/3, the sedimentation ledger's), and a nonzero `rin` there
(a lagged delivery) is added beside it. `min` books the inflow likewise, so after a step `mout`,
`min` hold the time integrals of the outflow and inflow through the face.
"""
function _wt_open_faces!(work::WTWork, op::WTOpen, moments, stage::Int, dt::Float64)
    nz = work.grid.nz
    w = stage == 3 ? 2.0 / 3.0 : 1.0 / 6.0
    dw = dt * w
    Gx = work.Gx
    for f in op.faces
        q = f.face; s = f.side
        for m in moments
            F = work.Fx[m]
            @inbounds for k in 1:nz
                r = f.rin[k, m]
                if _wt_open_in(f, Gx[k, q])
                    F[k, q] = -(s * r)
                else
                    f.mout[k, m] += dw * (s * F[k, q])
                    r == 0.0 || (F[k, q] -= s * r)
                end
                f.min[k, m] += dw * r
            end
        end
    end
    return nothing
end

"""
    _wt_open_freeze!(work, op, U, stage, moments)

The frozen sub-columns keep their input through every stage (the stage update wrote them): the
next stage's input `u1` (stages 1, 2) or the result `U` (stage 3) is reset to the step's input
`u0` there, and their sedimentation ledger is zero (nothing falls out of a frozen column).
"""
function _wt_open_freeze!(work::WTWork, op::WTOpen, U, stage::Int, moments)
    nz = work.grid.nz
    for f in op.faces, m in moments
        u0 = work.u0[m]
        dst = stage < 3 ? work.u1[m] : U[m]
        Fs = work.Fsed[m]
        @inbounds for c in f.frozen
            for k in 1:nz
                dst[k, c] = u0[k, c]
            end
            for k in 1:(nz+1)
                Fs[k, c] = 0.0
            end
        end
    end
    return nothing
end

# The frozen sub-columns' end-of-step dry density is their start density (they are not
# transported; their mixing ratio, the limiter neighbour, stays the one given).
function _wt_open_rhoend!(work::WTWork, op::WTOpen)
    ra = work.rhod_a; re = work.rhod_end
    for f in op.faces
        @inbounds for c in f.frozen, k in 1:work.grid.nz
            re[k, c] = ra[k, c]
        end
    end
    return nothing
end

# DG: the element faces of the open faces on level k and their prescribed fluxes (the delivered
# inflow on an inward level, NaN = the element's own trace flux).
function _wt_open_dg_fe(op::WTOpen, Gx, k::Int, lead::Int)
    e1 = 0; v1 = NaN; e2 = 0; v2 = NaN
    for (j, f) in enumerate(op.faces)
        e = (f.face - 1) ÷ WT_NQ + 1
        v = @inbounds(_wt_open_in(f, Gx[k, f.face])) ? -(f.side * f.rin[k, lead]) : NaN
        if j == 1
            e1 = e; v1 = v
        else
            e2 = e; v2 = v
        end
    end
    return e1, v1, e2, v2
end

# DG: the frozen cells run the fallback (see `_wt_dg_lead!`).
function _wt_open_frozen_theta!(th::AbstractMatrix, op::WTOpen)
    for f in op.faces, c in f.frozen
        ci = (c - 1) ÷ WT_NQ + 1
        @inbounds for cj in axes(th, 1)
            th[cj, ci] = 0.0
        end
    end
    return nothing
end

"""
    wt_open_check(g::WTGrid, op::WTOpen, nmom::Int) -> op

Refuse a cut the kernel does not build: the 3-D box, a periodic x axis, an active range that is
not a whole number of spline cells, a frozen side without its open face (or a face without
frozen columns), and arrays of the wrong shape.
"""
function wt_open_check(g::WTGrid, op::WTOpen, nmom::Int)
    g.threeD && error("nest register: the 3-D box is not nested (x or r chains only)")
    g.ax.periodic && error("nest register: a periodic x axis cannot be cut by a nest interface")
    nx = g.nx
    (1 <= op.ia <= op.ib <= nx) || error("nest register: active range $(op.ia):$(op.ib) outside 1:$(nx)")
    (mod(op.ia - 1, WT_NQ) == 0 && mod(nx - op.ib, WT_NQ) == 0) ||
        error("nest register: the frozen columns must be whole spline cells ($(op.ia):$(op.ib) of $(nx))")
    length(op.faces) <= 2 || error("nest register: at most two open faces")
    fl = _wt_open_face_at(op, op.ia); fr = _wt_open_face_at(op, op.ib + 1)
    (op.ia > 1) == (fl !== nothing) || error("nest register: the left end needs an open face exactly when it is cut")
    (op.ib < nx) == (fr !== nothing) || error("nest register: the right end needs an open face exactly when it is cut")
    for f in op.faces
        if f.face == op.ia
            (f.side == -1 && f.cell == op.ia && f.frozen == 1:(op.ia - 1)) ||
                error("nest register: inconsistent left open face")
        elseif f.face == op.ib + 1
            (f.side == 1 && f.cell == op.ib && f.frozen == (op.ib + 1):nx) ||
                error("nest register: inconsistent right open face")
        else
            error("nest register: an open face must be an end of the active range")
        end
        (length(f.G) == g.nz && size(f.rin) == (g.nz, nmom) && size(f.mout) == (g.nz, nmom) &&
         size(f.min) == (g.nz, nmom)) || error("nest register: open face arrays of the wrong shape")
    end
    return op
end

"""
    WTOpenFace(g, nmom, side, nfrozen; free) -> WTOpenFace

The open face at the `side` end (`:left` or `:right`) of grid `g` whose outermost `nfrozen`
sub-columns are frozen, with zeroed books.
"""
function WTOpenFace(g::WTGrid, nmom::Int, side::Symbol, nfrozen::Int; free::Bool)
    nx, nz = g.nx, g.nz
    if side === :left
        return WTOpenFace(-1, nfrozen + 1, nfrozen + 1, 1:nfrozen, free, zeros(nz),
                          zeros(nz, nmom), zeros(nz, nmom), zeros(nz, nmom))
    elseif side === :right
        return WTOpenFace(1, nx - nfrozen + 1, nx - nfrozen, (nx - nfrozen + 1):nx, free,
                          zeros(nz), zeros(nz, nmom), zeros(nz, nmom), zeros(nz, nmom))
    end
    error("nest register: side must be :left or :right, got $(side)")
end

"""
    wt_open_reset!(f::WTOpenFace)

Zero the face's books (`mout`, `min`): the start of a window.
"""
function wt_open_reset!(f::WTOpenFace)
    fill!(f.mout, 0.0); fill!(f.min, 0.0)
    return f
end

# ── The closure of a cut grid ─────────────────────────────────────────────────────────────────

"""
    _wt_mass_closure_open!(work, rhod_b, dt, op) -> ε

`wt_mass_closure!` on a nest-cut slice (`op`): the active sub-columns `op.ia:op.ib` only. Each end
of the active range is a WALL or the AXIS (no open face: column flux 0), IMPOSED (an open face
with `free = false`: its mass flux `G` is the face's, the column flux `Σ_k h_k G_k`), or FREE (an
open face with `free = true`: this patch decides it). The column budget is integrated from a
known end:

  * both ends known: the global residual against the two end fluxes is the uniform relative
    rate `ε = (U_R − U_L + Σ v Σ h (ρ_d^b − ρ_d^a)/Δt) / Σ v Σ h ρ_d^a` (walls: the slice's own ε);
  * one end free: from the known end, `ε = 0`, and the free end takes what the active columns'
    dry-mass change implies (exactly consistent);
  * both free: `ε = 0`, the constant of the cumulative sum chosen closest in least squares to the
    two first-guess end fluxes.

The column correction is spread down each active interior face and each FREE face by the face dry
density, as on one patch (the free face's two-sided density uses the frozen column's `ρ_d^a`,
which the caller sets); an imposed face takes `G` exactly; walls, the axis and every face beyond
the active range carry zero. A free face's decided flux is written back into its `G`. The vertical
sweep closes every active sub-cell; frozen columns carry `G_z = 0`.
"""
function _wt_mass_closure_open!(work::WTWork, rhod_b, dt::Float64, op::WTOpen)
    g = work.grid
    g.threeD && error("nest register: the 3-D box is not nested")
    nz, nx = g.nz, g.nx
    vx = g.ax.v; hz = g.az.h
    ra = work.rhod_a
    Gx = work.Gx; Gx0 = work.Gx0; Gz = work.Gz
    ia, ib = op.ia, op.ib
    fL = ia; fR = ib + 1
    oL = _wt_open_face_at(op, fL); oR = _wt_open_face_at(op, fR)
    knownL = oL === nothing || !oL.free
    knownR = oR === nothing || !oR.free
    colG(G) = (s = 0.0; @inbounds(for k in 1:nz; s += hz[k] * G[k]; end); s)
    UL = (oL === nothing || oL.free) ? 0.0 : colG(oL.G)
    UR = (oR === nothing || oR.free) ? 0.0 : colG(oR.G)
    Rg = 0.0; Mt = 0.0
    @inbounds for i in ia:ib
        s = 0.0; m = 0.0
        for k in 1:nz
            s += hz[k] * (rhod_b[k, i] - ra[k, i])
            m += hz[k] * ra[k, i]
        end
        Rg += vx[i] * s
        Mt += vx[i] * m
    end
    ε = (knownL && knownR) ? ((UR - UL) + Rg / dt) / Mt : 0.0
    M = work.colM; U = work.colU; U0 = work.colU0
    @inbounds for i in ia:ib
        s = 0.0
        for k in 1:nz
            s += hz[k] * ((rhod_b[k, i] - ra[k, i]) / dt - ε * ra[k, i])
        end
        M[i] = s
    end
    @inbounds for f in fL:fR
        s = 0.0
        for k in 1:nz
            s += hz[k] * Gx0[k, f]
        end
        U0[f] = s
    end
    @inbounds if knownL
        U[fL] = UL
        for i in ia:ib
            U[i+1] = U[i] - vx[i] * M[i]
        end
        knownR && (U[fR] = UR)
    elseif knownR
        U[fR] = UR
        for i in ib:-1:ia
            U[i] = U[i+1] + vx[i] * M[i]
        end
    else
        S = 0.0
        for i in ia:ib
            S += vx[i] * M[i]
        end
        U[fL] = 0.5 * ((U0[fL] + U0[fR]) + S)
        for i in ia:ib
            U[i+1] = U[i] - vx[i] * M[i]
        end
    end
    @inbounds for f in 1:(nx+1)
        if f < fL || f > fR || (f == fL && oL === nothing) || (f == fR && oR === nothing)
            for k in 1:nz
                Gx[k, f] = 0.0
            end
        elseif f == fL && !oL.free
            for k in 1:nz
                Gx[k, f] = oL.G[k]
            end
        elseif f == fR && !oR.free
            for k in 1:nz
                Gx[k, f] = oR.G[k]
            end
        else
            il = f - 1; ir = f
            den = 0.0
            for k in 1:nz
                den += hz[k] * 0.5 * (ra[k, il] + ra[k, ir])
            end
            dU = (U[f] - U0[f]) / den
            for k in 1:nz
                Gx[k, f] = Gx0[k, f] + dU * 0.5 * (ra[k, il] + ra[k, ir])
            end
        end
    end
    (oL !== nothing && oL.free) && copyto!(oL.G, view(Gx, :, fL))
    (oR !== nothing && oR.free) && copyto!(oR.G, view(Gx, :, fR))
    @inbounds for i in 1:nx
        if i < ia || i > ib
            for k in 1:(nz+1)
                Gz[k, i] = 0.0
            end
            continue
        end
        Gz[1, i] = 0.0
        for k in 1:nz
            r = (rhod_b[k, i] - ra[k, i]) / dt - ε * ra[k, i]
            Gz[k+1, i] = Gz[k, i] - hz[k] * (r + (Gx[k, i+1] - Gx[k, i]) / vx[i])
        end
        Gz[nz+1, i] = 0.0
    end
    return ε
end

# ── Conservative overlap remap between two sub-cell axes ──────────────────────────────────────

"""
    WTOverlap

A conservative remap of sub-cell means from source sub-columns of one axis to destination
sub-columns of another (the two patches of a nest interface): destination `j` (sub-column
`dst[j]`) is `Σ_s w_js u_s / vol_j`, `w_js` the volume of the intersection of the two sub-cells
in the axes' volume coordinate (length on the slice, `∫ r dr = (b² − a²)/2` on the cylinder: the
measure in which `WTAxis` places its sub-faces, so `vol_j` is the destination's own volume
`v_j`), and `vol_j = Σ_s w_js`. Piecewise-constant sub-cell means in, so the destination's content
`vol_j · out_j` is exactly the source content over the same region.
"""
struct WTOverlap
    dst::Vector{Int}
    src::Vector{Vector{Int}}
    w::Vector{Vector{Float64}}
    vol::Vector{Float64}
end

"""
    wt_overlap(sa, scols, da, dcols; local_src = false) -> WTOverlap

The overlap remap from sub-columns `scols` of axis `sa` to sub-columns `dcols` of axis `da` (both
Cartesian or both cylindrical). Every destination sub-cell must be covered by the sources (to
`1e-9` of its volume), or it is an error. `local_src = true` stores each source as its POSITION in
`scols` (to remap from a packed block) instead of its sub-column index.
"""
function wt_overlap(sa::WTAxis, scols, da::WTAxis, dcols; local_src::Bool = false)
    sa.cylindrical == da.cylindrical || error("nest register: overlap of a Cartesian and a cylindrical axis")
    meas(a, b) = sa.cylindrical ? 0.5 * ((b * b) - (a * a)) : b - a
    dst = Int[]; src = Vector{Int}[]; w = Vector{Float64}[]; vol = Float64[]
    for d in dcols
        lo = da.xf[d]; hi = da.xf[d+1]
        ss = Int[]; ww = Float64[]
        for (p, s) in enumerate(scols)
            a = max(lo, sa.xf[s]); b = min(hi, sa.xf[s+1])
            b > a || continue
            push!(ss, local_src ? p : s); push!(ww, meas(a, b))
        end
        tot = sum(ww; init = 0.0)
        full = meas(lo, hi)
        abs(tot - full) <= 1e-9 * abs(full) ||
            error("nest register: destination sub-cell $(d) ($(lo)..$(hi)) is not covered by the " *
                  "source sub-cells (covered $(tot) of $(full))")
        push!(dst, d); push!(src, ss); push!(w, ww); push!(vol, tot)
    end
    return WTOverlap(dst, src, w, vol)
end

"""
    wt_remap!(out, u, ov; offset = 0)

`out[k, offset + j] = Σ_s ov.w[j][s] u[k, ov.src[j][s]] / ov.vol[j]` for every destination `j` and
level `k`: the remap of the (nz, ·) field `u`.
"""
function wt_remap!(out::AbstractMatrix, u::AbstractMatrix, ov::WTOverlap; offset::Int = 0)
    nz = size(u, 1)
    @inbounds for j in eachindex(ov.dst)
        src = ov.src[j]; w = ov.w[j]; v = ov.vol[j]
        for k in 1:nz
            s = 0.0
            for (i, c) in enumerate(src)
                s += w[i] * u[k, c]
            end
            out[k, offset + j] = s / v
        end
    end
    return out
end

# ── The window bookkeeping (shared by the model coupling and the kernel tests) ────────────────
#
# A BLOCK is the state of a few sub-columns of one patch, packed for the other patch:
# (nz, ncols, nmom + 1), moments 1:nmom the densities, nmom + 1 the dry density.

"""
    wt_nest_pack!(blk, U, rd, cols)

Pack sub-columns `cols` of the moments `U[m]` and the dry density `rd` into `blk`.
"""
function wt_nest_pack!(blk::AbstractArray{Float64,3}, U, rd::AbstractMatrix, cols)
    nm = length(U)
    @inbounds for (j, c) in enumerate(cols), k in axes(blk, 1)
        for m in 1:nm
            blk[k, j, m] = U[m][k, c]
        end
        blk[k, j, nm+1] = rd[k, c]
    end
    return blk
end

"""
    wt_nest_unpack!(U, rd, cols, blk)

Write a block into sub-columns `cols` of `U[m]` and of the dry density `rd`.
"""
function wt_nest_unpack!(U, rd::AbstractMatrix, cols, blk::AbstractArray{Float64,3})
    nm = length(U)
    @inbounds for (j, c) in enumerate(cols), k in axes(blk, 1)
        for m in 1:nm
            U[m][k, c] = blk[k, j, m]
        end
        rd[k, c] = blk[k, j, nm+1]
    end
    return nothing
end

"""
    wt_nest_restrict!(blk, U, rd, ov)

The block of the destination sub-columns of `ov` (a parent's collar), remapped conservatively from
this patch's (the child's) moments `U[m]` and dry density `rd`: densities are remapped, so the
destination content is the child's content over it, and the mixing ratio is the mass-weighted one.
"""
function wt_nest_restrict!(blk::AbstractArray{Float64,3}, U, rd::AbstractMatrix, ov::WTOverlap)
    nm = length(U)
    for m in 1:nm
        wt_remap!(view(blk, :, :, m), U[m], ov)
    end
    wt_remap!(view(blk, :, :, nm + 1), rd, ov)
    return blk
end

"""
    wt_nest_ghost!(U, rd, blk0, blk1, θ, ov, scratch)

A child's ghost sub-columns (the destinations of `ov`) at window fraction `θ`: the parent's block
interpolated in time, `(1 − θ) blk0 + θ blk1` (the parent's adjacent cell at the window's start
and end), remapped onto the ghost columns, densities and dry density alike. `scratch` is a block
of `blk0`'s shape.
"""
function wt_nest_ghost!(U, rd::AbstractMatrix, blk0::AbstractArray{Float64,3},
                        blk1::AbstractArray{Float64,3}, θ::Float64, ov::WTOverlap,
                        scratch::AbstractArray{Float64,3})
    @inbounds for i in eachindex(scratch)
        scratch[i] = θ == 0.0 ? blk0[i] : θ == 1.0 ? blk1[i] : (1.0 - θ) * blk0[i] + θ * blk1[i]
    end
    nm = length(U)
    nz = size(scratch, 1)
    for m in 1:(nm+1)
        dst = m <= nm ? U[m] : rd
        src = view(scratch, :, :, m)
        @inbounds for j in eachindex(ov.dst)
            d = ov.dst[j]; w = ov.w[j]; v = ov.vol[j]
            for k in 1:nz
                s = 0.0
                for (i, c) in enumerate(ov.src[j])
                    s += w[i] * src[k, c]
                end
                dst[k, d] = s / v
            end
        end
    end
    return nothing
end

"""
    wt_open_content(f::WTOpenFace, hz, ismass) -> (out, in)

The face's booked outflow and inflow CONTENT of the mass moments (`ismass[m]`), `Σ_k h_k Σ_m`:
per metre of y on the slice, per radian on the cylinder.
"""
function wt_open_content(f::WTOpenFace, hz::AbstractVector, ismass::AbstractVector{Bool})
    o = 0.0; i = 0.0
    @inbounds for m in eachindex(ismass)
        ismass[m] || continue
        for k in eachindex(hz)
            o += hz[k] * f.mout[k, m]
            i += hz[k] * f.min[k, m]
        end
    end
    return o, i
end

"""
    wt_total_active(u, g, ia, ib) -> Σ v h_z u over sub-columns ia:ib
"""
function wt_total_active(u::AbstractMatrix, g::WTGrid, ia::Int, ib::Int)
    s = 0.0
    @inbounds for c in ia:ib, k in 1:g.nz
        s += _wt_vol(g, k, c) * u[k, c]
    end
    return s
end
