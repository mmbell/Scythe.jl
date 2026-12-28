# The limited refit of the vapor slot (OPT-IN: `options[:vapor_refit] = :limited`,
# `numerics.vapor_refit` = full | limited). DEFAULT `:full`, the per-step refit of every slot:
# no key, no code path (`vapor_refit_setup` returns `nothing`), the model before the option, bitwise.
#
# WHY (reference/session_2026-11_psd_aerosol/rce_negative_vapor and incremental_refit, RESULTS.txt).
# The refit  a_{n+1} = A B(f)  fits the step's end state f and applies the l_q filter to the WHOLE
# carried state, every step. At a steady sharp edge (the top of a shallow moist layer) the filter's
# third-derivative penalty makes the same small under- and overshoot every step, and nothing takes it
# back: a pool of negative vapor is dug in the dry air beside the edge. The limited refit keeps the
# filter and cuts only the part of its flux that would make a NEW extremum.
#
# THE FORM (derivation: limited_vapor_refit/DERIVATION_limited_refit.tex, in the notation of
# Scythe_documentation.tex). Per direction P the mass matrix (Springsteel's mish quadrature, the
# radial weight included), Q the penalty, G the BC reduction, A = G'(G(P+Q)G')^-1 G the solve,
# S = A P the filter of a state that is already a spline. With a_n the carried coefficients, f the
# step's end state at the mish points and B(f) its load (the merged B every tile already sends):
#   safe state      a* = a_n + A (B(f) - P a_n) = A (B(f) + Q-part of a_n)
#                   the carried state is not filtered again, the step's change is;
#   filter of a_n   (S - I) a_n, one direction after the other (k, j, i): per direction the
#                   difference of a flux through the faces between neighbouring coefficients
#                   ("cells" of weight W_m = the integral of the reduced basis function m);
#   limiter         each face flux is scaled by C = min(R+, R-), Zalesak (1979): no coefficient of
#                   the FULL vapor (the slot plus its reference profile) leaves the range of the
#                   safe state over itself and its two neighbours of that direction (one at an end).
# Where no factor is below 1 the result is A B(f), the full refit. The bounds are values of the
# field itself: no zero, no floor, no clip; a pool that exists is neither filled nor deepened by it
# except as the filter's own flux allows. Conservative: the flux telescopes, sum_m W_m da_m = 0,
# and sum_m W_m a_m is the mish quadrature the census uses.
#
# WHERE. On the loop master, on the merged B, after the halo accumulation (and, on a nest, after the
# parent's trio) and before any refit or booking reads it. The result goes back into B, so that the
# model's own solve of B returns the limited state: the workers, the output, the payloads and the
# checkpoint need nothing new, whatever the tiling and the transport. The carried state is the
# solve of the B of the step before, so the option has no restart state of its own and a restart is
# bitwise; a checkpoint written under the full refit is a valid start (B = B(f), a = A B).
#
# RLR. Same option, same safe state, another limiter: src/vapor_refit_rlr.jl.
#
# NESTS. A child's outermost face, between its last free coefficient and the pinned trio, carries a
# filter flux as well, and the vertical filter moves mass between the vertical blocks of a parent's
# collar. Both belong to the interface books: `vapor_refit_book!` gives them to the side errors of
# src/nest_mass_refit.jl (the interface bookings, `nest_mass_refit`, `nest_water_refit`).
#
# Nothing here is specific to vapor but the slot and the reference profile. p, rho_d, E_t and every
# other slot keep the full refit: the dynamics are unstable without it.

"The values of `options[:vapor_refit]` (absent = `:full`)."
const VAPOR_REFIT_MODES = (:full, :limited)

"""
    vapor_refit_mode(options) -> Symbol

`options[:vapor_refit]`, `:full` when the key is absent (the default).
"""
vapor_refit_mode(o::AbstractDict) = get(o, :vapor_refit, :full)::Symbol

"The geometries the limited refit is built for."
const VAPOR_REFIT_GEOMETRIES = ("RiRk", "RRR", "RLR")

"""
    validate_vapor_refit(model)

Refuse a request the limited refit does not build, by name. Inert under `:full`.
"""
function validate_vapor_refit(model)
    o = model.options
    mode = get(o, :vapor_refit, :full)
    mode isa Symbol && mode in VAPOR_REFIT_MODES || throw(ArgumentError(
        "options[:vapor_refit] = $(repr(mode)): must be one of $(VAPOR_REFIT_MODES)"))
    mode === :full && return nothing
    uses_pressure_reference(model.equation_set) || throw(ArgumentError(
        "options[:vapor_refit] = :limited: equation set $(model.equation_set) has no vapor slot of " *
        "the moist-compressible sets"))
    geom = model.grid_params.geometry
    geom in VAPOR_REFIT_GEOMETRIES || throw(ArgumentError(
        "options[:vapor_refit] = :limited is built for the grids " *
        "$(join(VAPOR_REFIT_GEOMETRIES, ", ")), got geometry \"$(geom)\". Use \"full\""))
    # (rings: src/vapor_refit_rlr.jl)
    if geom == "RLR"
        gp = model.grid_params
        (any(!=(:none), values(gp.wavenumber_cut)) || any(!=(:none), values(gp.axis_regularity)) ||
         any(!isempty, values(gp.BCL_wavenumber))) && throw(ArgumentError(
            "options[:vapor_refit] = :limited on RLR is not built with a radial spline per wavenumber " *
            "(numerics.wavenumber_cut, numerics.axis_regularity)"))
    end
    for k in (:exact_si, :horizontal_semiimplicit)
        get(o, k, false) === true && throw(ArgumentError(
            "options[:vapor_refit] = :limited is not verified with options[:$(k)] = true " *
            "(it writes the merged B itself). Use the vertical semi-implicit step"))
    end
    vname = vapor_var_name(o)
    for d in (:i, :j, :k)
        Springsteel._resolve_spline_filter(model.grid_params.positivity, vname, d) === nothing ||
            throw(ArgumentError("options[:vapor_refit] = :limited: slot \"$(vname)\" carries a " *
                                "positivity bound in direction $(d), a nonlinear fit the flux form " *
                                "does not describe"))
    end
    return nothing
end

# ── One direction ───────────────────────────────────────────────────────────────────────────
# Fields are plain vectors holding (nb, n, na): nb the product of the dimensions before the
# direction, na after it. The loops run over nb innermost.

struct VRLeg
    n::Int                      # coefficients, the ones the BC eliminates included
    m::Int                      # free coefficients
    rL::Int                     # coefficients before the first free one
    Gi::Vector{Int}; Gj::Vector{Int}; Gv::Vector{Float64}     # the BC reduction G (m x n), by entry
    P::Matrix{Float64}; Q::Matrix{Float64}; PQ::Matrix{Float64}   # bandwidth 3
    L::Matrix{Float64}          # Cholesky factor of G PQ G', lower
    first::Vector{Int}          # first nonzero column of each row of L (its skyline)
    W::Vector{Float64}          # weight of each free coefficient, G P 1
    periodic::Bool
    pinL::Bool; pinR::Bool      # a child's R3X side
end

"The leg of spline `sp`: its operators, checked for what the flux form needs. `what` names it in an error."
function VRLeg(sp, what::AbstractString)
    G = Matrix(sp.gammaBC); m, n = size(G)
    M = zeros(length(sp.mishPoints), n); e = zeros(n)
    for j in 1:n
        e .= 0.0; e[j] = 1.0
        M[:, j] .= CubicBSpline.SItransform(sp.params, e, sp.mishPoints)
    end
    P = Matrix(sp._sb_matrix) * M; P = 0.5 .* (P .+ P')
    PQ = Matrix(sp.pq); Q = PQ .- P
    PQr = G * PQ * G'
    L = Matrix(cholesky(Symmetric(PQr)).L)
    tol = 1.0e-13 * maximum(abs, L)
    first = [something(findfirst(j -> abs(PQr[i, j]) > 0.0, 1:i), i) for i in 1:m]
    for i in 1:m, j in 1:first[i]-1
        abs(L[i, j]) <= tol || error("vapor_refit: factor of $(what) is not in its skyline")
    end
    pinL = haskey(sp.params.BCL, "R3X"); pinR = haskey(sp.params.BCR, "R3X")
    one_ = G' * ones(m)
    lo = pinL ? 4 : 1; hi = pinR ? n - 3 : n
    all(x -> abs(x - 1.0) < 1.0e-12, view(one_, lo:hi)) || throw(ArgumentError(
        "options[:vapor_refit] = :limited: the boundary condition of $(what) does not admit a " *
        "constant, so its refit is not conservative and has no flux form"))
    W = G * (P * ones(n))
    all(>(0.0), W) || throw(ArgumentError(
        "options[:vapor_refit] = :limited: $(what) has a coefficient of non-positive weight"))
    ij = findall(!iszero, G)
    return VRLeg(n, m, sp.gammaBC.rankL, [c[1] for c in ij], [c[2] for c in ij], G[ij], P, Q, PQ, L,
                 first, W, sp.params.BCL == CubicBSpline.PERIODIC, pinL, pinR)
end

"y(b, i, a) = sum_j K[i, j] x(b, j, a), K of bandwidth 3."
function _vr_band!(y::Vector{Float64}, K::Matrix{Float64}, x::Vector{Float64}, nb::Int, na::Int)
    n = size(K, 1)
    @inbounds for a in 1:na, i in 1:n
        oy = nb * ((i - 1) + n * (a - 1))
        for b in 1:nb
            y[oy+b] = 0.0
        end
        for j in max(1, i - 3):min(n, i + 3)
            k = K[i, j]; ox = nb * ((j - 1) + n * (a - 1))
            @simd for b in 1:nb
                y[oy+b] += k * x[ox+b]
            end
        end
    end
    return y
end

"y (free) = G x (full), or with `t` y (full) = G' x (free)."
function _vr_bc!(y::Vector{Float64}, leg::VRLeg, x::Vector{Float64}, nb::Int, na::Int, t::Bool)
    ny, nx = t ? (leg.n, leg.m) : (leg.m, leg.n)
    @inbounds for q in 1:nb*ny*na
        y[q] = 0.0
    end
    @inbounds for a in 1:na, e in eachindex(leg.Gv)
        iy, ix = t ? (leg.Gj[e], leg.Gi[e]) : (leg.Gi[e], leg.Gj[e])
        g = leg.Gv[e]
        oy = nb * ((iy - 1) + ny * (a - 1)); ox = nb * ((ix - 1) + nx * (a - 1))
        @simd for b in 1:nb
            y[oy+b] += g * x[ox+b]
        end
    end
    return y
end

"x (free) <- (G PQ G')^-1 x in place, by the skyline factor."
function _vr_solve!(x::Vector{Float64}, leg::VRLeg, nb::Int, na::Int)
    m = leg.m; L = leg.L
    @inbounds for a in 1:na
        o = nb * m * (a - 1)
        for i in 1:m
            oi = o + nb * (i - 1)
            for j in leg.first[i]:i-1
                l = L[i, j]; oj = o + nb * (j - 1)
                @simd for b in 1:nb
                    x[oi+b] -= l * x[oj+b]
                end
            end
            d = 1.0 / L[i, i]
            @simd for b in 1:nb
                x[oi+b] *= d
            end
        end
        for i in m:-1:1
            oi = o + nb * (i - 1); d = 1.0 / L[i, i]
            @simd for b in 1:nb
                x[oi+b] *= d
            end
            for j in leg.first[i]:i-1
                l = L[i, j]; oj = o + nb * (j - 1)
                @simd for b in 1:nb
                    x[oj+b] -= l * x[oi+b]
                end
            end
        end
    end
    return x
end

"""
    vapor_refit_limit!(D, leg, S, bar, nb, na, wk) -> D

`D(b, m, a)`, the filter's change of the free coefficients along one direction, replaced by its
limited form. `S(b, 1:n, a)` is the safe state with the coefficients the BC eliminates (or the trio
pins) filled in, `bar[1:n]` the reference profile's coefficients along the direction (zeros where the
direction is not the reference's), so `S + bar` is the full field the bounds are taken from. Flux
through the face after coefficient m, positive toward larger m:
`Phi_m = Phi_0 - sum_(j<=m) W_j D_j`, with no flux at a closed end, the pinned fit's own flux at a
child's border face, and zero mean on a periodic line.

The range is that of the coefficient and the neighbours that are values of the field: free
coefficients, the periodic image, the trio of a border. The first and the last free coefficient of any
other end have ONE neighbour. What lies beyond is not data: an extrapolation (which is also what a d2
condition makes of the coefficient it eliminates, and what a Neumann one becomes with a reference
profile added) follows the end coefficient, so that a range which contains it lets the end move out by
as much as its distance to its inner neighbour, every refit, without a bound.
"""
function vapor_refit_limit!(D::Vector{Float64}, leg::VRLeg, S::Vector{Float64}, bar::Vector{Float64},
                            nb::Int, na::Int, wk::Vector{Vector{Float64}})
    m = leg.m; n = leg.n; W = leg.W; rL = leg.rL
    Phi, Rp, Rm = wk                             # Phi: (nb, 0:m); Rp, Rm: (nb, m)
    @inbounds for a in 1:na
        oD = nb * m * (a - 1); oS = nb * n * (a - 1)
        for b in 1:nb
            Phi[b] = 0.0
        end
        if leg.pinL                              # the open face is the left one
            for j in 1:m
                w = W[j]; o = oD + nb * (j - 1)
                @simd for b in 1:nb
                    Phi[b] += w * D[o+b]
                end
            end
        end
        for j in 1:m
            w = W[j]; o = oD + nb * (j - 1); p = nb * (j - 1)
            @simd for b in 1:nb
                Phi[p+nb+b] = Phi[p+b] - w * D[o+b]
            end
        end
        if leg.periodic                          # Phi_0 is the same face as Phi_m
            for b in 1:nb
                s = 0.0
                for j in 1:m
                    s += Phi[nb*j+b]
                end
                s /= m
                for j in 0:m
                    Phi[nb*j+b] -= s
                end
            end
        end
        for j in 1:m
            w = W[j]; q = j + rL
            oc = oS + nb * (q - 1); p = nb * (j - 1)
            bc = bar[q]
            hasl = j > 1 || leg.periodic || leg.pinL; hasr = j < m || leg.periodic || leg.pinR
            for b in 1:nb
                c = S[oc+b] + bc
                l = hasl ? S[oc-nb+b] + bar[q-1] : c
                r = hasr ? S[oc+nb+b] + bar[q+1] : c
                fl = Phi[p+b]; fr = Phi[p+nb+b]
                Pin = max(fl, 0.0) - min(fr, 0.0)
                Pout = max(fr, 0.0) - min(fl, 0.0)
                Rp[p+b] = Pin > 0.0 ? min(1.0, w * (max(c, l, r) - c) / Pin) : 1.0
                Rm[p+b] = Pout > 0.0 ? min(1.0, w * (c - min(c, l, r)) / Pout) : 1.0
            end
        end
        for j in 0:m
            p = nb * j
            jl = j > 0 ? j : (leg.periodic ? m : 0)      # the cell left of the face (0: none)
            jr = j < m ? j + 1 : (leg.periodic ? 1 : 0)
            ol = nb * (jl - 1); or = nb * (jr - 1)
            for b in 1:nb
                f = Phi[p+b]
                C = 1.0
                if jl > 0
                    C = min(C, f > 0.0 ? Rm[ol+b] : Rp[ol+b])
                end
                if jr > 0
                    C = min(C, f > 0.0 ? Rp[or+b] : Rm[or+b])
                end
                Phi[p+b] = C * f
            end
        end
        for j in 1:m
            w = 1.0 / W[j]; o = oD + nb * (j - 1); p = nb * (j - 1)
            @simd for b in 1:nb
                D[o+b] = w * (Phi[p+b] - Phi[p+nb+b])
            end
        end
    end
    return D
end

# ── The patch ───────────────────────────────────────────────────────────────────────────────

"The per-patch data of the limited refit: `VaporRefit` (spline grids) or `VaporRefitRing` (RLR)."
abstract type AbstractVaporRefit end

"""
    VaporRefit

The limited refit of one patch's vapor slot, on its loop master ([`vapor_refit_setup`](@ref)).
Legs are ordered (i, j, k); on RiRk there is no j leg (`nothing`, one coefficient).
"""
mutable struct VaporRefit <: AbstractVaporRefit
    slot::Int
    li::VRLeg
    lj::Union{Nothing,VRLeg}
    lk::VRLeg
    bar::Vector{Float64}        # reference profile's vertical coefficients (n_k)
    pinned::Bool                # the i leg has a child's R3X side
    c::Vector{Float64}          # carried state: free coefficients (m_i, m_j, m_k)
    ah::Vector{Float64}         # its trio (n_i, m_j, m_k); empty unless pinned
    ahz::Vector{Float64}        # the ahat of the splines, block by block (n_i, n_j, n_k)
    T::Vector{Float64}          # increment of B (n_i, n_j, n_k)
    x::Vector{Vector{Float64}}  # scratch fields
    wk::Vector{Vector{Float64}} # limiter lines
    keep::Bool                  # keep what `vapor_refit_book!` reads
    icol::Matrix{Float64}       # [n_i, collar side]: quadrature of each collar on the i coefficients
    vshare::Matrix{Float64}     # [block, collar side]: the vertical filter's part of the collar
    gain::Vector{Float64}       # [block]: what entered through the open border face
    ns::Int; nstep::Int         # cost
end

_vr_nj(r::VaporRefit) = r.lj === nothing ? 1 : r.lj.n
_vr_mj(r::VaporRefit) = r.lj === nothing ? 1 : r.lj.m

# the reference profile's vertical coefficients
_vr_bar(sk, lk::VRLeg, nubar::Vector{Float64}) = lk.P \ (Matrix(sk._sb_matrix) * nubar)

"""
    vapor_refit_build(patch, slot, nubar; icols) -> VaporRefit

The operators of the vapor slot `slot` of `patch`; `nubar` is the slot's reference profile at the
vertical mish points. `icols` lists, per collar side of a parent, its mish columns.
"""
function vapor_refit_build(patch, slot::Int, nubar::Vector{Float64};
                           icols::Vector{Vector{Int}} = Vector{Int}[])
    rrr = patch.params.geometry == "RRR"
    si = rrr ? patch.ibasis.data[1, 1, slot] : patch.ibasis.data[1, slot]
    sk = rrr ? patch.kbasis.data[1, 1, slot] : patch.kbasis.data[slot]
    li = VRLeg(si, "the horizontal (i) direction of the vapor slot")
    lk = VRLeg(sk, "the vertical direction of the vapor slot")
    lj = rrr ? VRLeg(patch.jbasis.data[1, 1, slot], "the j direction of the vapor slot") : nothing
    (sk._ahat_bc || (si._ahat_bc && !(li.pinL || li.pinR))) && throw(ArgumentError(
        "options[:vapor_refit] = :limited: the vapor slot carries an inhomogeneous wall condition"))
    (li.pinL && li.pinR) && throw(ArgumentError(
        "options[:vapor_refit] = :limited: a patch that is a child on both sides is not built"))
    bar = _vr_bar(sk, lk, nubar)
    w = vec(sum(si._sb_matrix; dims = 1)); icol = zeros(li.n, length(icols))
    for (c, cols) in enumerate(icols), j in 1:li.n
        e = zeros(li.n); e[j] = 1.0
        u = CubicBSpline.SItransform(si.params, e, si.mishPoints)
        icol[j, c] = sum(w[q] * u[q] for q in cols)
    end
    nj = lj === nothing ? 1 : lj.n; mj = lj === nothing ? 1 : lj.m
    full = li.n * nj * lk.n
    pinned = li.pinL || li.pinR
    line = maximum((li.n * nj, li.n)) * (maximum((li.n, nj, lk.n)) + 1)
    return VaporRefit(slot, li, lj, lk, bar, pinned, zeros(li.m * mj * lk.m),
                      zeros(pinned ? li.n * mj * lk.m : 0), zeros(pinned ? full : 0), zeros(full),
                      [zeros(full) for _ in 1:7], [zeros(line) for _ in 1:3], pinned || !isempty(icols),
                      icol, zeros(nj * lk.n, length(icols)), zeros(nj * lk.n), 0, 0)
end

"""
    vapor_refit_setup(patch, model, workerids; child_links) -> VaporRefit or nothing

`nothing` under `:full` (the default: the loop is the model without the option).
"""
function vapor_refit_setup(patch, model, workerids; child_links = ())
    vapor_refit_mode(model.options) === :full && return nothing
    validate_vapor_refit(model)
    slot = model.grid_params.vars[vapor_var_name(model.options)]
    nubar = get_val_from(workerids[1], :(collect(Float64, Scythe.mc_nu_vbar(mtile))))
    kD = model.grid_params.kDim
    if model.grid_params.geometry == "RLR"
        row0 = cumsum(vcat(1, [kD * patch.jbasis.data[q, 1].params.yDim for q in 1:patch.params.iDim]))
        rcols = Vector{Int}[sort(unique([searchsortedlast(row0, q) for q in cl.collar_rows])) for cl in child_links]
        r = vapor_refit_ring_build(patch, slot, nubar; icols = rcols)
        println("vapor_refit: limited, slot $(vapor_var_name(model.options)), $(r.li.m) x $(r.ns) x $(r.lk.m) free " *
                "coefficients (radius, azimuthal slots, vertical), $(r.lim.npt) ring points" *
                (r.pinned ? ", pinned border trio" : "") *
                (isempty(rcols) ? "" : ", $(length(rcols)) collar side(s)"))
        return r
    end
    icols = Vector{Int}[sort(unique([(r - 1) ÷ kD + 1 for r in cl.collar_rows])) for cl in child_links]
    r = vapor_refit_build(patch, slot, nubar; icols)
    println("vapor_refit: limited, slot $(vapor_var_name(model.options)), " *
            "$(r.li.m)$(r.lj === nothing ? "" : " x $(r.lj.m)") x $(r.lk.m) free coefficients" *
            (r.pinned ? ", pinned border trio" : "") *
            (isempty(icols) ? "" : ", $(length(icols)) collar side(s)"))
    return r
end

_vr_block(patch, r::VaporRefit, q::Int) = r.lj === nothing ? patch.ibasis.data[q, r.slot] :
    patch.ibasis.data[mod1(q, r.lj.n), (q - 1) ÷ r.lj.n + 1, r.slot]

function _vr_ahat!(r::VaporRefit, patch)
    n = r.li.n
    for q in 1:_vr_nj(r)*r.lk.n
        copyto!(r.ahz, (q - 1) * n + 1, _vr_block(patch, r, q).ahat, 1, n)
    end
    return r.ahz
end

# x (n_i or m_i, n_j, n_k) loads in j and k -> free coefficients in j and k, in place through `y`
function _vr_solve_jk!(x, y, r::AbstractVaporRefit, ni::Int)
    nj = _vr_nj(r)
    _vr_bc!(y, r.lk, x, ni * nj, 1, false); _vr_solve!(y, r.lk, ni * nj, 1)
    r.lj === nothing && return copyto!(x, 1, y, 1, ni * nj * r.lk.m)
    _vr_bc!(x, r.lj, y, ni, r.lk.m, false)
    return _vr_solve!(x, r.lj, ni, r.lk.m)
end

"Free coefficients `c` of the B `b` (n_i, n_j, n_k) as the model's solve gives them, with the trio `ahz`."
function _vr_coefficients!(c, b, r::AbstractVaporRefit, y, z)
    li = r.li; nf = _vr_nj(r) * r.lk.n
    if r.pinned
        _vr_band!(z, li.PQ, r.ahz, 1, nf)
        @inbounds @simd for q in 1:li.n*nf
            z[q] = b[q] - z[q]
        end
        _vr_bc!(y, li, z, 1, nf, false)
    else
        _vr_bc!(y, li, b, 1, nf, false)
    end
    _vr_solve!(y, li, 1, nf)
    _vr_solve_jk!(y, z, r, li.m)
    copyto!(c, 1, y, 1, li.m * _vr_mj(r) * r.lk.m)
    return c
end

"The trio in the free j, k coefficients: `ah` from the splines' block-by-block ahat."
function _vr_trio!(ah, r::AbstractVaporRefit, y, z)
    copyto!(y, r.ahz)
    _vr_solve_jk!(y, z, r, r.li.n)
    copyto!(ah, 1, y, 1, r.li.n * _vr_mj(r) * r.lk.m)
    return ah
end

"y (n_i|m_i, n_j, n_k) = PQ_j G_j' x PQ_k G_k' of x (.., m_j, m_k): coefficients to loads in j and k."
function _vr_toB_jk!(y, z, x, r::AbstractVaporRefit, ni::Int)
    if r.lj !== nothing
        _vr_bc!(z, r.lj, x, ni, r.lk.m, true)
        _vr_band!(y, r.lj.PQ, z, ni, r.lk.m)
        _vr_bc!(z, r.lk, y, ni * r.lj.n, 1, true)
        return _vr_band!(y, r.lk.PQ, z, ni * r.lj.n, 1)
    end
    nb = ni * _vr_nj(r)                 # (the azimuthal slots of RLR are passive here)
    _vr_bc!(z, r.lk, x, nb, 1, true)
    return _vr_band!(y, r.lk.PQ, z, nb, 1)
end

"""
    vapor_refit_start!(r, B, patch)

Start of the step, before the merged B is cleared: the coefficients of the carried state, the
model's own solve of `B` with the border trio the splines hold.
"""
vapor_refit_start!(::Nothing, B, patch) = nothing
function vapor_refit_start!(r::AbstractVaporRefit, B, patch)
    t0 = time_ns()
    b, y, z = r.x
    copyto!(b, 1, view(B, :, r.slot), 1, length(b))
    r.pinned && _vr_ahat!(r, patch)
    _vr_coefficients!(r.c, b, r, y, z)
    r.pinned && _vr_trio!(r.ah, r, y, z)
    _vr_time!(r, t0)
    return nothing
end
_vr_time!(r::VaporRefit, t0) = (r.ns += time_ns() - t0)

# d (free) = -(G PQ G')^-1 G Q x (full), the change the filter of this leg makes to x
function _vr_filter!(d, leg::VRLeg, x, y, nb::Int, na::Int)
    _vr_band!(y, leg.Q, x, nb, na)
    _vr_bc!(d, leg, y, nb, na, false)
    _vr_solve!(d, leg, nb, na)
    @inbounds @simd for q in 1:nb*leg.m*na
        d[q] = -d[q]
    end
    return d
end

_vr_add!(y, x, n::Int) = (@inbounds @simd for q in 1:n; y[q] += x[q]; end; y)

"""
    vapor_refit_apply!(r, B, patch)

End of the step, on the merged B of the end state (the trio of the new time already in the
splines): the limited refit, written back into `B`. `limit = false` leaves every flux whole, which
is the full refit (the identity the tests check on any field).
"""
vapor_refit_apply!(::Nothing, B, patch) = nothing
function vapor_refit_apply!(r::VaporRefit, B, patch; limit::Bool = true)
    t0 = time_ns()
    li, lj, lk = r.li, r.lj, r.lk
    ni, nj, nk = li.n, _vr_nj(r), lk.n
    mi, mj, mk = li.m, _vr_mj(r), lk.m
    full = ni * nj * nk; free = mi * mj * mk
    c, T = r.c, r.T
    s, d, V, y, z, u, w = r.x
    fill!(r.gain, 0.0); fill!(r.vshare, 0.0)

    # The carried state with the coefficients every BC eliminates: u (n_i, n_j, n_k)
    _vr_bc!(u, li, c, 1, mj * mk, true)
    r.pinned && _vr_add!(u, r.ah, ni * mj * mk)
    if lj !== nothing
        _vr_bc!(y, lj, u, ni, mk, true); _vr_bc!(u, lk, y, ni * nj, 1, true)
    else
        _vr_bc!(y, lk, u, ni, 1, true); copyto!(u, y)
    end
    # T = (PQ PQ PQ - P P P) u, telescoped: P_i P_j Q_k + P_i Q_j PQ_k + Q_i PQ_j PQ_k
    _vr_band!(y, lk.Q, u, ni * nj, 1)
    lj === nothing || (_vr_band!(z, lj.P, y, ni, nk); copyto!(y, z))
    _vr_band!(w, lk.PQ, u, ni * nj, 1)
    if lj !== nothing
        _vr_band!(z, lj.Q, w, ni, nk); _vr_add!(y, z, full)
        _vr_band!(z, lj.PQ, w, ni, nk); copyto!(w, z)
    end
    _vr_collar!(r, y, ni)               # the vertical part, on the i coefficients
    _vr_band!(T, li.P, y, 1, nj * nk)
    _vr_band!(z, li.Q, w, 1, nj * nk); _vr_add!(T, z, full)

    # The safe state
    copyto!(y, 1, view(B, :, r.slot), 1, full)
    _vr_add!(y, T, full)
    if r.pinned
        _vr_ahat!(r, patch)
    end
    _vr_coefficients!(s, y, r, z, w)
    fill!(V, 0.0)
    if r.pinned
        # the trio's part of the free coefficients, filtered in j and k as the full refit does (it
        # belongs to the border data, not to the limiter); then the trio itself
        n1 = mj * mk
        _vr_band!(y, li.PQ, r.ah, 1, n1); _vr_bc!(d, li, y, 1, n1, false); _vr_solve!(d, li, 1, n1)
        for (leg, nb, na) in _vr_legs_jk(r, mi)
            _vr_bc!(y, leg, d, nb, na, true); _vr_filter!(w, leg, y, z, nb, na)
            _vr_add!(d, w, free); _vr_add!(V, w, free)
        end
        for (leg, nb, na) in _vr_legs_jk(r, ni)
            _vr_bc!(y, leg, r.ah, nb, na, true); _vr_filter!(w, leg, y, z, nb, na)
            _vr_add!(r.ah, w, ni * mj * mk)
        end
        _vr_add!(s, V, free)
    end
    # The filter of the carried state, limited, in k and j
    for (leg, nb, na) in _vr_legs_jk(r, mi)
        _vr_bc!(y, leg, c, nb, na, true); _vr_filter!(d, leg, y, z, nb, na)
        _vr_bc!(y, leg, s, nb, na, true)
        limit && vapor_refit_limit!(d, leg, y, leg === lk ? r.bar : _vr_zeros(r, leg.n), nb, na, r.wk)
        _vr_add!(c, d, free); _vr_add!(s, d, free); _vr_add!(V, d, free)
    end
    # ... and in i, where a child's open face touches the trio
    n1 = mj * mk
    _vr_bc!(y, li, c, 1, n1, true); r.pinned && _vr_add!(y, r.ah, ni * n1)
    _vr_filter!(d, li, y, z, 1, n1)
    _vr_bc!(y, li, s, 1, n1, true)
    if r.pinned
        _vr_trio!(r.ah, r, z, w)
        _vr_add!(y, r.ah, ni * n1)
    end
    limit && vapor_refit_limit!(d, li, y, _vr_zeros(r, ni), 1, n1, r.wk)

    # Back into B: the model's solve of it returns the limited coefficients
    if r.keep
        _vr_bc!(y, li, V, 1, n1, true)
        _vr_toB_jk!(w, z, y, r, ni)
        _vr_collar!(r, w, ni)
        if r.pinned
            @inbounds for q in 1:n1
                g = 0.0
                for i in 1:mi
                    g += li.W[i] * d[(q-1)*mi+i]
                end
                y[q] = g
            end
            _vr_toB_jk!(w, z, y, r, 1)
            copyto!(r.gain, 1, w, 1, nj * nk)
        end
    end
    _vr_add!(V, d, free)
    _vr_bc!(y, li, V, 1, n1, true); _vr_band!(u, li.PQ, y, 1, n1)
    _vr_toB_jk!(w, z, u, r, ni)
    _vr_add!(T, w, full)
    v = r.slot
    @inbounds for q in 1:full
        B[q, v] += T[q]
    end
    r.ns += time_ns() - t0; r.nstep += 1
    return nothing
end

# the (leg, nb, na) of the vertical and, on RRR, the j direction of a field with ni first
_vr_legs_jk(r::VaporRefit, ni::Int) = r.lj === nothing ? ((r.lk, ni, 1),) :
    ((r.lk, ni * r.lj.m, 1), (r.lj, ni, r.lk.m))

const _VR_ZEROS = Dict{Int,Vector{Float64}}()
_vr_zeros(::VaporRefit, n::Int) = get!(() -> zeros(n), _VR_ZEROS, n)

# add the collar quadrature of y (n_i coefficients, loads in j, k) to vshare
function _vr_collar!(r::AbstractVaporRefit, y, ni::Int)
    @inbounds for c in axes(r.icol, 2), q in axes(r.vshare, 1)
        g = 0.0
        for i in 1:ni
            g += r.icol[i, c] * y[(q-1)*ni+i]
        end
        r.vshare[q, c] += g
    end
    return nothing
end

"""
    vapor_refit_book!(nmr, r)

Give the limited refit's part of the interface books to the side errors `nmr`
(src/nest_mass_refit.jl) of the same patch, after their gather and before `nest_mass_refit!`:
`nmr.gain`, what entered a child through its open border face (the merged B already holds it, so
the pin error `I a - sum B` alone would miss it), and on the collar shares the part of the vertical
filter inside a parent's collar (a move between vertical blocks, no transfer across the interface).
"""
vapor_refit_book!(::Any, ::Nothing) = nothing
vapor_refit_book!(::Nothing, ::Nothing) = nothing
vapor_refit_book!(::Nothing, ::AbstractVaporRefit) = nothing
vapor_refit_book!(::Nothing, ::VaporRefit) = nothing   # else ambiguous with the method below
function vapor_refit_book!(nmr, r::VaporRefit)
    si = findfirst(==(r.slot), nmr.slots)
    si === nothing && return nothing
    @inbounds for z in axes(nmr.gain, 1)
        nmr.gain[z, si] = r.gain[z]
        for ci in axes(r.vshare, 2)
            nmr.colshare[z, si, ci] += r.vshare[z, ci]
        end
    end
    return nothing
end

"The cost line printed at the end of a run."
vapor_refit_summary(::Nothing) = nothing
vapor_refit_summary(r::VaporRefit) = println("vapor_refit cost over $(r.nstep) steps: " *
    "$(round(r.ns / max(r.nstep, 1) / 1.0e6; digits = 2)) ms/step on the loop master")

# ── Records ─────────────────────────────────────────────────────────────────────────────────

"Record the mode in a checkpoint `write_restart` just wrote (only where the options carry the key)."
function vapor_refit_record!(path::AbstractString, o::AbstractDict)
    haskey(o, :vapor_refit) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["vapor_refit"] = String(vapor_refit_mode(o))
    end
    return nothing
end

"The mode a checkpoint was written under; `:full` without the key."
vapor_refit_archive(path::AbstractString) = JLD2.jldopen(path, "r") do f
    haskey(f, "vapor_refit") ? Symbol(f["vapor_refit"]) : :full
end

"""
    vapor_refit_restart_note(checkpoint, options) -> Union{String,Nothing}

The line a restart prints when the checkpoint ran the other mode. Allowed: the carried state is the
solve of the checkpoint's B under either mode, so the first step starts from exactly that state.
"""
function vapor_refit_restart_note(path::AbstractString, o::AbstractDict)
    (endswith(path, ".jld2") && isfile(path)) || return nothing
    was = vapor_refit_archive(path); now = vapor_refit_mode(o)
    was === now && return nothing
    return "Scythe: $(path) was written under vapor_refit = $(was); this run applies $(now) from its " *
           "first step. The vapor starts from the checkpoint's own state (the solve of its B); " *
           "nothing is converted"
end
