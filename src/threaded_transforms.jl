# threaded_transforms.jl -- the two serial spectral transforms of a step, threaded over variables.
#
#   patch_solve!  the b -> a solve of the merged patch (Springsteel's 3-arg `splineTransform!`):
#                 on the loop master under the remote transport, on every worker under :shared
#   tile_fit!     the tile's fit of the new state (Springsteel's `spectralTransform!`), on every
#                 worker, in `calcTendency`
#
# Both are Springsteel's arithmetic in Springsteel's order for each variable, and the variables are
# independent: a variable's splines (`ibasis`/`jbasis`/`kbasis` `data[.., v]`), its spectral column
# and its physical column belong to it alone. So the result is bitwise Springsteel's for every
# number of threads. What the variables share is per CHUNK here (never per `threadid()`): the
# staging arrays and, on RLR, the ring buffers. They are the tile transform's own per-chunk buffers
# (`Springsteel._tile_scratch_pool`, allocated once per tile), used between two tile transforms.
#
# One thread, or a geometry not listed, runs Springsteel's method itself.

using SharedArrays
using LinearAlgebra: mul!, ldiv!

const _TTRiRk = Springsteel._2DCartesianRiRk
const _TTRRR = Springsteel._3DCartesianRRR
const _TTRLR = Springsteel._RLRGrid

# ── the patch solve ────────────────────────────────────────────────────────────────────────

# a = SA b of one spline without allocating: `SAtransform_bounded(sp, b)` on the spline's work
# vectors. `sp.a` and `sp.b` are not touched (as there).
function _tt_solve!(a::AbstractVector{Float64}, sp, b::AbstractVector{Float64}, bounded::Bool)
    g = sp.gammaBC
    if sp._ahat_bc
        bt = sp._scratch_btilde
        mul!(bt, sp.pq, sp.ahat)
        @. bt = b - bt
        mul!(sp._scratch_Min, g, bt)
    else
        mul!(sp._scratch_Min, g, b)
    end
    ldiv!(sp._scratch_Mout, sp.pqFactor, sp._scratch_Min)
    mul!(a, g', sp._scratch_Mout)
    sp._ahat_bc && (@. a += sp.ahat)
    bounded && !isempty(sp.lower) && CubicBSpline._apply_lower_bound_to!(sp, a)
    return nothing
end

# one block: solve patch rows pp1.. of variable v, then the tile's window of them
@inline function _tt_block!(Ap, At, B, sp, v::Int, pp1::Int, bp::Int, tp1::Int, bt::Int, siL::Int,
                            bounded::Bool)
    _tt_solve!(view(Ap, pp1:(pp1 + bp - 1), v), sp, view(B, pp1:(pp1 + bp - 1), v), bounded)
    At === Ap && return nothing      # the patch as its own tile: the window is the block
    @inbounds for i in 0:(bt - 1)
        At[tp1 + i, v] = Ap[pp1 + siL - 1 + i, v]
    end
    return nothing
end

function _tt_solve_var!(B::Matrix{Float64}, patch::_TTRiRk, tile::_TTRiRk, v::Int)
    bt, bp, siL = tile.params.b_iDim, patch.params.b_iDim, tile.params.spectralIndexL
    for z in 1:tile.params.b_kDim
        _tt_block!(patch.spectral, tile.spectral, B, patch.ibasis.data[z, v], v,
                   (z - 1) * bp + 1, bp, (z - 1) * bt + 1, bt, siL, true)
    end
    return nothing
end

function _tt_solve_var!(B::Matrix{Float64}, patch::_TTRRR, tile::_TTRRR, v::Int)
    bt, bp, siL = tile.params.b_iDim, patch.params.b_iDim, tile.params.spectralIndexL
    bj = tile.params.b_jDim
    for z in 1:tile.params.b_kDim, l in 1:bj
        q = (z - 1) * bj + l
        _tt_block!(patch.spectral, tile.spectral, B, patch.ibasis.data[l, z, v], v,
                   (q - 1) * bp + 1, bp, (q - 1) * bt + 1, bt, siL, true)
    end
    return nothing
end

function _tt_solve_var!(B::Matrix{Float64}, patch::_TTRLR, tile::_TTRLR, v::Int)
    bt, bp, siL = tile.params.b_iDim, patch.params.b_iDim, tile.params.spectralIndexL
    kt = tile.params.iDim + tile.params.patchOffsetL       # the tile's wavenumbers
    kp = patch.params.iDim + patch.params.patchOffsetL
    # a nest's border coefficients, per vertical mode and wavenumber: loaded before every solve
    wn = Springsteel._has_wavenumber_ahat(patch)
    for z in 1:tile.params.b_kDim
        tb = (z - 1) * bt * (1 + 2kt)
        pb = (z - 1) * bp * (1 + 2kp)
        slot = (z - 1) * (1 + 2kp)
        for q in 0:(2kt)             # k = 0, then the real and the imaginary part of k = 1, 2, ...
            sp = q == 0 ? patch.ibasis.data[1, v] :
                 Springsteel._wn_spline(patch.ibasis, isodd(q) ? 2 : 3, v, (q + 1) ÷ 2)
            wn && (sp.ahat .= Springsteel._get_wavenumber_ahat(patch, v, slot + q))
            _tt_block!(patch.spectral, tile.spectral, B, sp, v, pb + q * bp + 1, bp,
                       tb + q * bt + 1, bt, siL, false)
        end
    end
    return nothing
end

"""
    patch_solve!(S, patch, tile; nchunks = <threads>)

`splineTransform!(S, patch, tile)` (the merged B-array `S` solved on the patch's splines, the
tile's window of the A-coefficients into `tile.spectral`), threaded over the variables on RiRk,
RRR and RLR; bitwise Springsteel's for every `nchunks`.
"""
patch_solve!(S, patch::AbstractGrid, tile::AbstractGrid; nchunks::Int = 0) =
    splineTransform!(S, patch, tile)

for G in (:_TTRiRk, :_TTRRR, :_TTRLR)
    @eval patch_solve!(S::SharedArray{Float64,2}, patch::$G, tile::$G; nchunks::Int = Threads.nthreads()) =
        _tt_patch_solve!(sdata(S), patch, tile, nchunks)
end

function _tt_patch_solve!(B::Matrix{Float64}, patch, tile, nchunks::Int)
    nv = length(tile.params.vars)
    nch = clamp(nchunks, 1, max(nv, 1))
    if nch == 1
        for v in 1:nv
            _tt_solve_var!(B, patch, tile, v)
        end
    else
        Threads.@threads :dynamic for c in 1:nch
            for v in Springsteel._chunk_range(nv, nch, c)
                _tt_solve_var!(B, patch, tile, v)
            end
        end
    end
    return nothing
end

# ── the tile fit ───────────────────────────────────────────────────────────────────────────

function _tt_fit_vars!(g::_TTRiRk, vs::UnitRange{Int}, s)
    physical, spectral, t = g.physical, g.spectral, s.splineBuffer         # t[r, mode]
    iDim, kDim, bi, bk = g.params.iDim, g.params.kDim, g.params.b_iDim, g.params.b_kDim
    for v in vs
        ksp = g.kbasis.data[v]
        for r in 1:iDim
            @inbounds for z in 1:kDim
                ksp.uMish[z] = physical[(r - 1) * kDim + z, v, 1]
            end
            SBtransform!(ksp)
            @inbounds for k in 1:bk
                t[r, k] = ksp.b[k]
            end
        end
        for k in 1:bk
            isp = g.ibasis.data[k, v]
            @inbounds for r in 1:iDim
                isp.uMish[r] = t[r, k]
            end
            SBtransform!(isp)
            @inbounds for i in 1:bi
                spectral[(k - 1) * bi + i, v] = isp.b[i]
            end
        end
    end
    return nothing
end

# (Springsteel stages the whole column fit, then the whole j fit; here the j fit follows each r's
# columns. Every line's input is the same, and so is its fit.)
function _tt_fit_vars!(g::_TTRRR, vs::UnitRange{Int}, s)
    physical, spectral = g.physical, g.spectral
    tk, tj = s.splineBuffer_l, s.splineBuffer_r            # tk[l, k-mode], tj[r, j-mode, k-mode]
    p = g.params
    iDim, jDim, kDim, bi, bj, bk = p.iDim, p.jDim, p.kDim, p.b_iDim, p.b_jDim, p.b_kDim
    for v in vs
        for r in 1:iDim
            for l in 1:jDim
                ksp = g.kbasis.data[r, l, v]
                q = ((r - 1) * jDim + (l - 1)) * kDim
                @inbounds for z in 1:kDim
                    ksp.uMish[z] = physical[q + z, v, 1]
                end
                SBtransform!(ksp)
                @inbounds for k in 1:bk
                    tk[l, k] = ksp.b[k]
                end
            end
            for k in 1:bk
                jsp = g.jbasis.data[r, k, v]
                @inbounds for l in 1:jDim
                    jsp.uMish[l] = tk[l, k]
                end
                SBtransform!(jsp)
                @inbounds for m in 1:bj
                    tj[r, m, k] = jsp.b[m]
                end
            end
        end
        for k in 1:bk, m in 1:bj
            isp = g.ibasis.data[m, k, v]
            @inbounds for r in 1:iDim
                isp.uMish[r] = tj[r, m, k]
            end
            SBtransform!(isp)
            q = ((k - 1) * bj + (m - 1)) * bi
            @inbounds for i in 1:bi
                spectral[q + i, v] = isp.b[i]
            end
        end
    end
    return nothing
end

# The rings are shared by the variables, so `FBtransform!` runs on the chunk's buffers with the
# ring's own plan and phase filter (as Springsteel's threaded tile transform does for the inverse).
function _tt_fit_vars!(g::_TTRLR, vs::UnitRange{Int}, s)
    physical, spectral = g.physical, g.spectral
    p = g.params
    nwn = p.iDim + p.patchOffsetL
    iDim, kDim, bi, bk = p.iDim, p.kDim, p.b_iDim, p.b_kDim
    t = s.ringBuffer                                        # t[l, k-mode]
    sf = p.spline_filter
    for v in vs
        ksp = g.kbasis.data[v]
        q = 0
        for r in 1:iDim
            np = g.jbasis.data[r, 1].params.yDim
            for l in 1:np
                @inbounds for z in 1:kDim
                    ksp.uMish[z] = physical[q + z, v, 1]
                end
                q += kDim
                SBtransform!(ksp)
                @inbounds for k in 1:bk
                    t[l, k] = ksp.b[k]
                end
            end
            u, f = s.outbuf[r], s.abuf[r]
            for k in 1:bk
                ring = g.jbasis.data[r, k]
                @inbounds for l in 1:np
                    u[l] = t[l, k]
                end
                mul!(f, ring.fftPlan, u)
                scale = 1.0 / ring.params.yDim
                @. f *= scale
                Springsteel.Fourier.apply_phasefilter_forward!(view(s.bstore[r], :, k), f, ring.phasefilter)
            end
        end
        filt = isempty(sf) ? nothing :
            Springsteel._resolve_spline_filter(sf, Springsteel._get_var_name(p.vars, v), :i)
        for k in 1:bk, w in 0:(2nwn)      # k = 0, then the real and the imaginary part of 1, 2, ...
            wn = (w + 1) ÷ 2
            isp = g.ibasis.data[w == 0 ? 1 : isodd(w) ? 2 : 3, v]
            isp.uMish .= 0.0
            @inbounds for r in 1:iDim
                rp = g.jbasis.data[r, k].params
                wn <= rp.kmax || continue
                isp.uMish[r] = s.bstore[r][w == 0 ? 1 : isodd(w) ? wn + 1 : rp.bDim - wn + 1, k]
            end
            filt === nothing || Springsteel._filter_spline_uMish!(isp, filt, s.scratch_i)
            SBtransform!(isp)
            o = ((k - 1) * (1 + 2nwn) + w) * bi
            @inbounds for i in 1:bi
                spectral[o + i, v] = isp.b[i]
            end
        end
    end
    return nothing
end

"""
    tile_fit!(tile; nchunks = <threads>)

`spectralTransform!(tile)`, threaded over the variables on RiRk, RRR and RLR; bitwise
Springsteel's for every `nchunks`.
"""
tile_fit!(tile::AbstractGrid; nchunks::Int = 0) = spectralTransform!(tile)

function tile_fit!(tile::Union{_TTRiRk,_TTRRR,_TTRLR}; nchunks::Int = Threads.nthreads())
    nv = size(tile.spectral, 2)
    nch = clamp(nchunks, 1, max(nv, 1))
    nch == 1 && return spectralTransform!(tile)
    Springsteel._filter_mish!(tile)
    pool = Springsteel._tile_scratch_pool(tile, nch)
    Threads.@threads :dynamic for c in 1:nch
        _tt_fit_vars!(tile, Springsteel._chunk_range(nv, nch, c), pool[c])
    end
    Springsteel.applyFilter!(tile)
    return tile.spectral
end

# ── Row loops of a tile ─────────────────────────────────────────────────────────────────────

"Fewest rows per thread of `_tile_rows!`: below it a copy is cheaper than a task."
const TILE_ROWS_MIN = 4096

"""
    _tile_rows!(f, n, args...; nchunks)

`f(g1, g2, args...)` over the rows `1:n` of a tile in contiguous ranges, one per thread. For loops whose
rows are independent (copies between the tile, the spline values and the FV windows).
"""
function _tile_rows!(f::F, n::Int, args::Vararg{Any,N}; nchunks::Int = min(Threads.nthreads(), n ÷ TILE_ROWS_MIN)) where {F,N}
    nchunks <= 1 && (f(1, n, args...); return nothing)
    Threads.@threads for c in 1:nchunks
        f((c - 1) * n ÷ nchunks + 1, c * n ÷ nchunks, args...)
    end
    return nothing
end

# `y .= x` for y (rows, variables, slices), x (rows, variables)
function _tile_copy_rows!(g1::Int, g2::Int, y::AbstractArray{Float64,3}, x::AbstractMatrix{Float64})
    @inbounds for s in axes(y, 3), v in axes(y, 2)
        @simd for g in g1:g2
            y[g, v, s] = x[g, v]
        end
    end
    return nothing
end
