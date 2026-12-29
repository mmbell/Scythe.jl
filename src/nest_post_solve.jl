# src/nest_post_solve.jl -- the group master's post-solve nest work restricted to what the
# exchange consumes (reference/session_2026-11_psd_aerosol/rlr_nest_parallel/RESULTS.txt, P1).
#
# After the solve of every step `run_nested_patch` builds, on the group master, the trio payload
# for each child and (at a cycle end) the collar evaluation for each parent. Before P1 it ran a
# full-patch `gridTransform!` every step on a patch with a child, for the payload, and the
# collar evaluation solved every azimuthal slot of the patch. What each consumer reads:
#
#   * the trio payload, PER-MODE grids (R, RiRk): the radial A-coefficients (`.a`) of every
#     mode spline, "as left by gridTransform!" (Springsteel `_fill_payload_per_mode!`). The
#     mish evaluation of `gridTransform!` (SI and the whole k-leg) is not read: only its
#     b -> a solves, which `nest_payload_prepare!` repeats with the same calls.
#   * the trio payload, REUSED-spline grids (RL, RLR): `primary.spectral`, each slot solved
#     with its registry ahat restored (`_fill_payload_reused_2d!/3d!`): `gridTransform!` is not
#     read at all. The child zeroes every slot above the ring-coupling cap k_c on take
#     (`take_parent_payload!`), so only k <= k_c is consumed: `nest_interface_payload` solves
#     those slots only (the same calls) and leaves the rest zero, which the cap writes anyway.
#   * the collar evaluation, RL/RLR: the A-coefficients of the slots k <= the evaluation's kmax
#     (= k_c on every collar point): `nest_collar_evaluation` solves those slots only and then
#     evaluates exactly as Springsteel's `evaluate_grid_points` (same terms, same order).
#   * the collar evaluation, RiRk: every mode's A once, not once per derivative order
#     (`nest_collar_evaluation`), the variables threaded.
#   * `patch.physical`: the output, CFL, restart writes (their own steps) and, on RiRk with
#     `nest_interface_bookings`, the bookings partner (`_nb_partner!`) every step, which reads six
#     slots' values on its zone columns: `nest_books_zone_values!` evaluates those. The FV/DG
#     register writes `patch.physical` (`fvw_patch_physical!`) but never reads it.
#
# Every restricted path is the same arithmetic as the full one on what is consumed (bitwise;
# test/test_nest_post_solve.jl). `NEST_POST_FULL_TRANSFORM[] = true` restores the pre-P1 path
# (the test's reference).

"""
    NEST_POST_FULL_TRANSFORM

Test switch (`Ref{Bool}`, default `false`): `true` makes `run_nested_patch` run the full-patch
`gridTransform!` every step on a patch with a child and the full Springsteel payload and collar
evaluation, i.e. the post-solve work as it was before it was restricted to what the exchange
consumes. Set on the group masters' processes. Results are bitwise the same either way.
"""
const NEST_POST_FULL_TRANSFORM = Ref(false)

"""
    nest_payload_prepare!(patch)

The part of `gridTransform!` the trio payload of a per-mode grid reads: every mode spline's
radial b -> a solve, by the same calls `gridTransform!` makes (`SAtransform!` on R,
`SAtransform_bounded!` on RiRk), without the mish evaluation. A no-op on the reused-spline grids
(RL, RLR), whose payload solves from `patch.spectral` itself.
"""
nest_payload_prepare!(patch) = patch

function nest_payload_prepare!(patch::Springsteel._1DCartesianGrid)
    spectral = patch.spectral
    for v in 1:size(spectral, 2)
        spline = patch.ibasis.data[1, v]
        spline.b .= view(spectral, :, v)
        SAtransform!(spline)
    end
    return patch
end

function nest_payload_prepare!(patch::Springsteel._2DCartesianRiRk)
    spectral = patch.spectral
    b_iDim = patch.params.b_iDim
    # a mode spline belongs to one variable: threaded over them
    Threads.@threads for v in 1:size(spectral, 2)
        for z in 1:patch.params.b_kDim
            r1 = (z - 1) * b_iDim + 1
            isp = patch.ibasis.data[z, v]
            copyto!(isp.b, view(spectral, r1:(r1 + b_iDim - 1), v))
            Springsteel.CubicBSpline.SAtransform_bounded!(isp)
        end
    end
    return patch
end

"""
    nest_books_zone_values!(patch, nb)

The part of `gridTransform!` the bookings partner reads on RiRk (`_nb_partner_points!`): the values of
p, rho_d, the vapor and the winds on the zone columns, into `patch.physical`, from the mode splines
[`nest_payload_prepare!`](@ref) just solved. The rest of `patch.physical` stays the last output's.
A no-op for books that read no physical state (RLR: they evaluate their zone's rings).
"""
nest_books_zone_values!(patch, nb) = patch
function nest_books_zone_values!(patch::Springsteel._2DCartesianRiRk, nb::NestBooks)
    isempty(nb.zones) && return patch
    slots = unique(filter(>(0), [nb.vp, nb.vd, nb.vv, nb.vu, nb.vw, nb.vvt]))
    return _nest_column_values!(patch, slots, unique(reduce(vcat, [zn.cols for zn in nb.zones])))
end

# the values (slice 1) of the variables `slots` at the i mish points `cols`, from the modes' A
function _nest_column_values!(patch::Springsteel._2DCartesianRiRk, slots::Vector{Int}, cols::Vector{Int})
    CB = Springsteel.CubicBSpline
    kDim = patch.params.kDim; bk = patch.params.b_kDim
    Threads.@threads for v in slots
        for z in 1:bk
            CB.SItransform!(patch.ibasis.data[z, v])
        end
        ksp = patch.kbasis.data[v]
        wall = patch.kbasis.wall_du
        xL = haskey(ksp.params.BCL, "X1") && !isempty(wall)
        xR = haskey(ksp.params.BCR, "X1") && !isempty(wall)
        for c in cols
            for z in 1:bk
                ksp.b[z] = patch.ibasis.data[z, v].uMish[c]
            end
            xL && CB.set_ahat_neumann!(ksp, wall[c, v, 1, 1], :left)
            xR && CB.set_ahat_neumann!(ksp, wall[c, v, 2, 1], :right)
            CB.SAtransform_bounded!(ksp)
            CB.SItransform!(ksp)
            copyto!(view(patch.physical, ((c - 1) * kDim + 1):(c * kDim), v, 1), ksp.uMish)
        end
    end
    return patch
end

"""
    nest_collar_evaluation(grid, xq) -> Array

`evaluate_grid_ipoints(grid, xq)`; on RiRk with every mode's coefficients solved once instead of once
per derivative order, and the variables threaded. (Inhomogeneous wall data: Springsteel's own.)
"""
nest_collar_evaluation(grid::AbstractGrid, xq::AbstractVector{Float64}) = evaluate_grid_ipoints(grid, xq)
function nest_collar_evaluation(grid::Springsteel._2DCartesianRiRk, xq::AbstractVector{Float64})
    nv = size(grid.spectral, 2)
    any(v -> any(Springsteel._rirk_wall_flags(grid, v)), 1:nv) && return evaluate_grid_ipoints(grid, xq)
    Springsteel._check_ipoints_in_domain(grid, xq)
    CB = Springsteel.CubicBSpline
    nq = length(xq); kDim = grid.params.kDim; bi = grid.params.b_iDim; bk = grid.params.b_kDim
    out = zeros(Float64, nq * kDim, nv, 5)
    Threads.@threads for v in 1:nv
        buf = Matrix{Float64}(undef, nq, bk); s = Vector{Float64}(undef, kDim)
        for z in 1:bk
            isp = grid.ibasis.data[z, v]
            copyto!(isp.b, view(grid.spectral, ((z - 1) * bi + 1):(z * bi), v))
            CB.SAtransform_bounded!(isp)
        end
        ksp = grid.kbasis.data[v]
        for dr in 0:2
            for z in 1:bk
                isp = grid.ibasis.data[z, v]
                CB.SItransform(isp.params, isp.a, xq, view(buf, :, z), dr)
            end
            for q in 1:nq
                for z in 1:bk
                    ksp.b[z] = buf[q, z]
                end
                dr == 0 ? CB.SAtransform_bounded!(ksp) : CB.SAtransform!(ksp)
                CB.SItransform!(ksp)
                rows = ((q - 1) * kDim + 1):(q * kDim)
                copyto!(view(out, rows, v, dr + 1), ksp.uMish)
                if dr == 0
                    CB.SIxtransform(ksp, s); copyto!(view(out, rows, v, 4), s)
                    CB.SIxxtransform(ksp, s); copyto!(view(out, rows, v, 5), s)
                end
            end
        end
    end
    return out
end

"""
    nest_interface_payload(meta, patch, kc) -> InterfacePayload

The parent's trio payload for one child: Springsteel's `compute_interface_payload(meta, patch)`
on the per-mode grids (`kc = -1`), and on the reused-spline grids (RL `:reused_2d`, RLR
`:reused_3d`) the same kernel restricted to the wavenumbers `k <= kc` (the ring-coupling cap)
that the child keeps (`nest_ring_couple_cap!` zeroes the rest on take): every slot `k <= kc`
bitwise Springsteel's, every slot above zero.
"""
function nest_interface_payload(meta::PatchInterfaceMetadata, patch, kc::Int)
    (meta.scheme === :per_mode || kc < 0) && return compute_interface_payload(meta, patch)
    payload = Springsteel._allocate_payload(meta)
    kcap = min(meta.kDim_couple, kc)
    sx = zeros(Float64, 3)
    sb = zeros(Float64, 3)
    if meta.scheme === :reused_2d
        _nest_payload_reused_2d!(payload.border, meta, patch, sx, sb, kcap)
    else
        _nest_payload_reused_3d!(payload.border, meta, patch, sx, sb, kcap)
    end
    return payload
end

# One slot of a reused-spline payload (the body of Springsteel's kernels): b from the spectral
# column, the slot's registry ahat, the solve, the coupling map onto the trio.
@inline function _nest_payload_slot!(border, col::Int, v::Int, spline, spectral, off::Int,
                                     b_iDim::Int, M, slot::Int, meta, sx, sb)
    copyto!(spline.b, 1, spectral, off, b_iDim)
    Springsteel._load_slot_ahat!(spline, M, slot)
    Springsteel.CubicBSpline.SAtransform!(spline)
    Springsteel._extract_primary_coeffs!(sx, spline, meta.primary_node_indices)
    mul!(sb, meta.coupling_matrix, sx)
    @inbounds for m in eachindex(sb)              # the trio: value, slope, curvature coefficients
        border[m, col, v] = sb[m]
    end
    return nothing
end

function _nest_payload_reused_2d!(border, meta, primary, sx, sb, kcap::Int)
    b_iDim_p = meta.b_iDim_p
    spectral = primary.spectral
    spec_stride = size(spectral, 1)
    for v in 1:meta.nvars
        off = (v - 1) * spec_stride
        M = Springsteel._wavenumber_ahat_matrix(primary, v)
        _nest_payload_slot!(border, 1, v, primary.ibasis.data[1, v], spectral, off + 1,
                            b_iDim_p, M, 0, meta, sx, sb)
        for k in 1:kcap
            p = k * 2
            _nest_payload_slot!(border, p + 1, v, Springsteel._wn_spline(primary.ibasis, 2, v, k),
                                spectral, off + (p - 1) * b_iDim_p + 1, b_iDim_p, M, p, meta, sx, sb)
            _nest_payload_slot!(border, p + 2, v, Springsteel._wn_spline(primary.ibasis, 3, v, k),
                                spectral, off + p * b_iDim_p + 1, b_iDim_p, M, p + 1, meta, sx, sb)
        end
    end
    return nothing
end

function _nest_payload_reused_3d!(border, meta, primary, sx, sb, kcap::Int)
    b_iDim_p = meta.b_iDim_p
    kDim_s = meta.kDim_s
    slots_per_z = 1 + 2 * kDim_s
    kDim_p = primary.params.iDim + primary.params.patchOffsetL
    slots_per_z_p = 1 + 2 * kDim_p
    spectral = primary.spectral
    spec_stride = size(spectral, 1)
    for v in 1:meta.nvars
        off = (v - 1) * spec_stride
        M = Springsteel._wavenumber_ahat_matrix(primary, v)
        for z_b in 1:meta.b_kDim
            base_p = (z_b - 1) * b_iDim_p * (1 + kDim_p * 2)
            z_slot_base = (z_b - 1) * slots_per_z
            z_slot_p = (z_b - 1) * slots_per_z_p
            _nest_payload_slot!(border, z_slot_base + 1, v, primary.ibasis.data[1, v], spectral,
                                off + base_p + 1, b_iDim_p, M, z_slot_p, meta, sx, sb)
            r2 = base_p + b_iDim_p
            for k in 1:kcap
                p = (k - 1) * 2
                p1_r = r2 + 1 + p * b_iDim_p
                slot_real = z_slot_base + 1 + p
                _nest_payload_slot!(border, slot_real + 1, v, Springsteel._wn_spline(primary.ibasis, 2, v, k),
                                    spectral, off + p1_r, b_iDim_p, M, z_slot_p + 1 + p, meta, sx, sb)
                _nest_payload_slot!(border, slot_real + 2, v, Springsteel._wn_spline(primary.ibasis, 3, v, k),
                                    spectral, off + p1_r + b_iDim_p, b_iDim_p, M, z_slot_p + 2 + p, meta, sx, sb)
            end
        end
    end
    return nothing
end

# The derivative slices of an evaluation (Springsteel's RL/RLR `physical` layout): value, ∂r,
# ∂²r, ∂λ, ∂²λ (and on RLR ∂z, ∂²z); named, not literal (test/test_slot3_audit.jl).
const _EV_F, _EV_FR, _EV_FRR, _EV_FL, _EV_FLL, _EV_FZ, _EV_FZZ = 1, 2, 3, 4, 5, 6, 7

"""
    nest_collar_evaluation(patch, pts, kmax) -> (N, nvars, 5)             (RL)
    nest_collar_evaluation(patch, pts, zq, kmax) -> (N*nz, nvars, 7)      (RLR)

Springsteel's `evaluate_grid_points(patch, pts[, zq]; kmax)` with the radial A-coefficients
solved only for the azimuthal slots the evaluation reads (`k <= maximum(kmax)`, the ring-coupling
cap on a nest's collar): the same solves (each slot's registry ahat restored), the same radial
evaluations and the same synthesis, in the same order, so the values are bitwise Springsteel's.
"""
function nest_collar_evaluation(grid::Springsteel._RLGrid, pts::AbstractMatrix{Float64},
                                kmax::Vector{Int})
    gp = grid.params
    kDim = gp.iDim + gp.patchOffsetL
    npts = size(pts, 1)
    length(kmax) == npts || throw(ArgumentError("kmax must have one entry per point"))
    size(pts, 2) == 2 || throw(ArgumentError("pts must be (N, 2) [r λ], got $(size(pts))"))
    nvars = length(gp.vars)
    lo, hi = gp.iMin, gp.iMax
    tol = 1e-9 * max(abs(lo), abs(hi), 1.0)
    for n in 1:npts
        (lo - tol <= pts[n, 1] <= hi + tol) || throw(ArgumentError(
            "Evaluation radius $(pts[n, 1]) outside grid domain [$lo, $hi]"))
    end
    kneed = isempty(kmax) ? 0 : min(kDim, maximum(kmax))
    out = zeros(Float64, npts, nvars, 5)
    for v in 1:nvars
        a_cache = _nest_ahat_rl(grid, v, kneed)
        spp = grid.ibasis.data[1, v].params
        @inbounds for n in 1:npts
            r = pts[n, 1]
            W0 = Springsteel._si_weights(spp, r, 0)
            W1 = Springsteel._si_weights(spp, r, 1)
            W2 = Springsteel._si_weights(spp, r, 2)
            λ = pts[n, 2]
            f   = Springsteel._si_apply(a_cache, 1, W0)
            fr  = Springsteel._si_apply(a_cache, 1, W1)
            frr = Springsteel._si_apply(a_cache, 1, W2)
            fl  = 0.0
            fll = 0.0
            kn = min(kDim, kmax[n])
            for k in 1:kn
                ck = cos(k * λ)
                sk = sin(k * λ)
                aR0 = Springsteel._si_apply(a_cache, 2k, W0); aI0 = Springsteel._si_apply(a_cache, 2k + 1, W0)
                f   += 2.0 * (aR0 * ck - aI0 * sk)
                fr  += 2.0 * (Springsteel._si_apply(a_cache, 2k, W1) * ck - Springsteel._si_apply(a_cache, 2k + 1, W1) * sk)
                frr += 2.0 * (Springsteel._si_apply(a_cache, 2k, W2) * ck - Springsteel._si_apply(a_cache, 2k + 1, W2) * sk)
                fl  += 2.0 * k * (-aR0 * sk - aI0 * ck)
                fll -= 2.0 * k * k * (aR0 * ck - aI0 * sk)
            end
            out[n, v, _EV_F] = f
            out[n, v, _EV_FR] = fr
            out[n, v, _EV_FRR] = frr
            out[n, v, _EV_FL] = fl
            out[n, v, _EV_FLL] = fll
        end
    end
    return out
end

# Springsteel `_get_ahat_cache_rl` for the slots of k <= kneed only (no cache: the spectral
# changes every step); the other columns stay zero and are never read.
function _nest_ahat_rl(source, sv::Int, kneed::Int)
    gp = source.params
    b_iDim = gp.b_iDim
    kDim = gp.iDim + gp.patchOffsetL
    has_wn_ahat = Springsteel._has_wavenumber_ahat(source)
    a_cache = zeros(Float64, b_iDim, 1 + 2 * kDim)
    sp0 = source.ibasis.data[1, sv]
    sp0.b .= view(source.spectral, 1:b_iDim, sv)
    has_wn_ahat && (sp0.ahat .= Springsteel._get_wavenumber_ahat(source, sv, 0))
    SAtransform!(sp0)
    a_cache[:, 1] .= sp0.a
    for k in 1:kneed
        p = k * 2
        p1c = (p - 1) * b_iDim + 1;  p2c = p * b_iDim
        p1s = p * b_iDim + 1;        p2s = (p + 1) * b_iDim
        spc = Springsteel._wn_spline(source.ibasis, 2, sv, k)
        spc.b .= view(source.spectral, p1c:p2c, sv)
        has_wn_ahat && (spc.ahat .= Springsteel._get_wavenumber_ahat(source, sv, p))
        SAtransform!(spc)
        a_cache[:, 2k] .= spc.a
        sps = Springsteel._wn_spline(source.ibasis, 3, sv, k)
        sps.b .= view(source.spectral, p1s:p2s, sv)
        has_wn_ahat && (sps.ahat .= Springsteel._get_wavenumber_ahat(source, sv, p + 1))
        SAtransform!(sps)
        a_cache[:, 2k + 1] .= sps.a
    end
    return a_cache
end

function nest_collar_evaluation(grid::Springsteel._RLRGrid, pts::AbstractMatrix{Float64},
                                zq::AbstractVector{Float64}, kmax::Vector{Int})
    gp = grid.params
    kDim_wn = gp.iDim + gp.patchOffsetL
    ncol = size(pts, 1)
    nz = length(zq)
    length(kmax) == ncol || throw(ArgumentError("kmax must have one entry per column"))
    size(pts, 2) == 2 || throw(ArgumentError("pts must be (N, 2) [r λ], got $(size(pts))"))
    nvars = length(gp.vars)
    lo, hi = gp.iMin, gp.iMax
    tol = 1e-9 * max(abs(lo), abs(hi), 1.0)
    for n in 1:ncol
        (lo - tol <= pts[n, 1] <= hi + tol) || throw(ArgumentError(
            "Evaluation radius $(pts[n, 1]) outside grid domain [$lo, $hi]"))
    end
    ztol = 1e-9 * max(abs(gp.kMin), abs(gp.kMax), 1.0)
    for z in zq
        (gp.kMin - ztol <= z <= gp.kMax + ztol) || throw(ArgumentError(
            "Evaluation height $(z) outside grid domain [$(gp.kMin), $(gp.kMax)]"))
    end
    kneed = isempty(kmax) ? 0 : min(kDim_wn, maximum(kmax))

    uradii = unique(view(pts, :, 1))
    ur_of = Dict(r => u for (u, r) in enumerate(uradii))
    col_ur = [ur_of[pts[n, 1]] for n in 1:ncol]

    # a variable's splines and its slice of `out` are its own: threaded over them
    out = zeros(Float64, ncol * nz, nvars, 7)
    nch = clamp(Threads.nthreads(), 1, nvars)
    Threads.@threads for ch in 1:nch
        _nest_collar_rlr_vars!(out, grid, pts, zq, kmax, ch:nch:nvars, kneed, uradii, col_ur)
    end
    return out
end

# the variables `vs` of the RLR collar evaluation into `out`
function _nest_collar_rlr_vars!(out, grid, pts, zq, kmax::Vector{Int}, vs, kneed::Int, uradii, col_ur::Vector{Int})
    gp = grid.params
    b_kDim = gp.b_kDim
    kDim_wn = gp.iDim + gp.patchOffsetL
    ncol = size(pts, 1); nz = length(zq); nur = length(uradii)
    n_kslots = 1 + 2 * kDim_wn
    nslot = 1 + 2 * kneed                                   # the slots read below
    rk0 = zeros(Float64, nur, n_kslots, b_kDim)
    rk1 = zeros(Float64, nur, n_kslots, b_kDim)
    rk2 = zeros(Float64, nur, n_kslots, b_kDim)
    B = Matrix{Float64}(undef, b_kDim, 5)
    cs = Vector{Float64}(undef, kDim_wn)
    sn = Vector{Float64}(undef, kDim_wn)
    A = Matrix{Float64}(undef, 0, 5)
    CB = Springsteel.CubicBSpline

    for v in vs
        a_cache = _nest_ahat_rlr(grid, v, kneed)
        sp0 = grid.ibasis.data[1, v]
        for z_b in 1:b_kDim
            stripe = (z_b - 1) * n_kslots
            for slot in 1:nslot
                a_slice = view(a_cache, :, stripe + slot)
                CB.SItransform(sp0.params, a_slice, uradii, view(rk0, :, slot, z_b), 0)
                CB.SItransform(sp0.params, a_slice, uradii, view(rk1, :, slot, z_b), 1)
                CB.SItransform(sp0.params, a_slice, uradii, view(rk2, :, slot, z_b), 2)
            end
        end
        kspl = grid.kbasis.data[v]
        if size(A, 1) != length(kspl.a)
            A = Matrix{Float64}(undef, length(kspl.a), 5)
        end
        @inbounds for n in 1:ncol
            λ = pts[n, 2]
            u = col_ur[n]
            kn = min(kDim_wn, kmax[n])
            for k in 1:kn
                cs[k] = cos(k * λ)
                sn[k] = sin(k * λ)
            end
            for z_b in 1:b_kDim
                f   = rk0[u, 1, z_b]
                fr  = rk1[u, 1, z_b]
                frr = rk2[u, 1, z_b]
                fl  = 0.0
                fll = 0.0
                for k in 1:kn
                    ck = cs[k]
                    sk = sn[k]
                    aR0 = rk0[u, 2k, z_b]; aI0 = rk0[u, 2k + 1, z_b]
                    f   += 2.0 * (aR0 * ck - aI0 * sk)
                    fr  += 2.0 * (rk1[u, 2k, z_b] * ck - rk1[u, 2k + 1, z_b] * sk)
                    frr += 2.0 * (rk2[u, 2k, z_b] * ck - rk2[u, 2k + 1, z_b] * sk)
                    fl  += 2.0 * k * (-aR0 * sk - aI0 * ck)
                    fll -= 2.0 * k * k * (aR0 * ck - aI0 * sk)
                end
                B[z_b, _EV_F] = f
                B[z_b, _EV_FR] = fr
                B[z_b, _EV_FRR] = frr
                B[z_b, _EV_FL] = fl
                B[z_b, _EV_FLL] = fll
            end
            for fam in 1:5
                kspl.b .= view(B, :, fam)
                SAtransform!(kspl)
                A[:, fam] .= kspl.a
            end
            for (iz, z) in enumerate(zq)
                row = (n - 1) * nz + iz
                for fam in _EV_F:_EV_FLL               # the five horizontal families' values
                    out[row, v, fam] = CB.SItransform(kspl.params, view(A, :, fam), z, 0)
                end
                out[row, v, _EV_FZ] = CB.SItransform(kspl.params, view(A, :, _EV_F), z, 1)
                out[row, v, _EV_FZZ] = CB.SItransform(kspl.params, view(A, :, _EV_F), z, 2)
            end
        end
    end
    return nothing
end

# Springsteel `_get_ahat_cache_rlz` for the slots of k <= kneed of every vertical stripe only.
function _nest_ahat_rlr(source, sv::Int, kneed::Int)
    gp = source.params
    b_iDim = gp.b_iDim
    b_kDim = gp.b_kDim
    kDim_wn = gp.iDim + gp.patchOffsetL
    n_kslots = 1 + 2 * kDim_wn
    a_cache = zeros(Float64, b_iDim, b_kDim * n_kslots)
    has_wn_ahat = Springsteel._has_wavenumber_ahat(source)
    for z_b in 1:b_kDim
        r1_base = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
        r2_base = r1_base + b_iDim - 1
        stripe_offset = (z_b - 1) * n_kslots
        sp0 = source.ibasis.data[1, sv]
        sp0.b .= view(source.spectral, r1_base:r2_base, sv)
        has_wn_ahat && (sp0.ahat .= Springsteel._get_wavenumber_ahat(source, sv, stripe_offset + 0))
        SAtransform!(sp0)
        a_cache[:, stripe_offset + 1] .= sp0.a
        for k in 1:kneed
            p = (k - 1) * 2
            p1 = r2_base + 1 + p * b_iDim;  p2 = p1 + b_iDim - 1
            spc = Springsteel._wn_spline(source.ibasis, 2, sv, k)
            spc.b .= view(source.spectral, p1:p2, sv)
            has_wn_ahat && (spc.ahat .= Springsteel._get_wavenumber_ahat(source, sv, stripe_offset + 1 + p))
            SAtransform!(spc)
            a_cache[:, stripe_offset + 2k] .= spc.a
            p1 = p2 + 1;  p2 = p1 + b_iDim - 1
            sps = Springsteel._wn_spline(source.ibasis, 3, sv, k)
            sps.b .= view(source.spectral, p1:p2, sv)
            has_wn_ahat && (sps.ahat .= Springsteel._get_wavenumber_ahat(source, sv, stripe_offset + 2 + p))
            SAtransform!(sps)
            a_cache[:, stripe_offset + 2k + 1] .= sps.a
        end
    end
    return a_cache
end

"""
    nest_ring_tile_rowstart(patch, x1, kz) -> Int

The patch row of the first row of a tile of an RL/RLR (ragged-ring) patch whose first ring is at
radius `x1`: one plus `kz` times the point counts of the patch's rings before it (`kz` = kDim on
RLR, whose rows run z fastest within each ring point; 1 on RL). A tile is a range of whole rings
(Springsteel's ring tiling), so its rows are a contiguous block of the patch's; the rule is
`fvw_tile_rowstart`'s, for both ring geometries.
"""
function nest_ring_tile_rowstart(patch, x1::Real, kz::Int)
    xpatch = first(patch.ibasis.data).mishPoints
    i1 = argmin(abs.(xpatch .- x1))
    n = 0
    for i in 1:(i1 - 1)
        n += patch.jbasis.data[i, 1].params.yDim
    end
    return kz * n + 1
end
