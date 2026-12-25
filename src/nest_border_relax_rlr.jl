# The relaxed child border on the Fourier-ring cylinder RLR (spline r, Fourier azimuth, spline z). The
# option and the rule are src/nest_border_relax.jl's (read its header first); this file holds what the
# ring geometry changes. Record: reference/session_2026-11_psd_aerosol/rlr_nest_border_relax/RESULTS.txt.
#
# BLOCKS. The B-vector of a slot is stored per vertical block z and azimuthal slot s (s = 1: k = 0; 2k,
# 2k + 1: the cosine and sine of k), and the refit and the parent's payload are linear in each, so
#     ahat_trio(s, z) <- (1 - a) P(s, z) + a F(s, z),
# F the border trio of the child's own fit of B(s, z) with the R3X side(s) replaced by R0, on the spline of
# wavenumber k (its axis BC and `wavenumber_cut` constraints). The spline does not depend on z and its
# matrices are fixed, so F = R' B(s, z) with a constant matrix R (`NBRingFun`, no solve per step).
#
# WHICH k ARE RELAXED: k <= k_c, the ring-coupling cap (`couple_kmax`), the wavenumbers the two patches
# exchange. Above it the parent supplies nothing (P = 0) and the child's border stays the homogeneous
# rank-3 one, as with the reset: there is no exchange to relax. `a` is the same for every k.
#
# The conservative bookings read the relaxed trio through the refit (the registry ahat): the face flux and
# the pin error of src/nest_interface_bookings_rlr.jl are those of the relaxed border.

"""
The relaxed border of one RLR child patch (`NestBorderRelax`'s ring counterpart), built on the group
master by [`nest_border_relax_setup`](@ref).
"""
struct NestRingBorderRelax <: AbstractNestBorderRelax
    a::Float64
    sides::Vector{Symbol}                 # per parent link: the R3X side it writes
    kc::Vector{Int}                       # per link: the ring-coupling cap
    fit::Matrix{NBRingFun}                # [v, link]: the three border coefficients of the free fit, k <= kc
    bI::Int
    nz::Int
    nslz::Int                             # azimuthal slots stored per vertical block
    nv::Int
    trio::Vector{Array{Float64,3}}        # per link [j, (z - 1) (1 + 2 kc) + s, v]: this step's trios
    out::Vector{InterfacePayload}         # per link: the blended payload (zero above kc)
end

function nest_border_relax_build(patch::Springsteel._RLRGrid, a::Float64, metas, kcs::Vector{Int})
    gp = patch.params
    bI = gp.b_iDim; nz = gp.b_kDim; nv = length(gp.vars)
    nslz = 1 + 2 * (gp.iDim + gp.patchOffsetL)
    for (m, kc) in zip(metas, kcs)
        m.scheme === :reused_3d || error("nest_border_relax: payload scheme :$(m.scheme) is not :reused_3d")
        (m.nvars == nv && m.n_slots == nz * nslz && m.kDim_s == (nslz - 1) ÷ 2) || error(
            "nest_border_relax: payload layout ($(m.n_slots) slots x $(m.nvars) vars) is not the " *
            "patch's ($(nz) blocks x $(nslz) azimuthal slots x $(nv) vars)")
        0 <= kc <= m.kDim_couple || error("nest_border_relax: ring-coupling cap $(kc) outside 0:$(m.kDim_couple)")
    end
    sides = Symbol[m.secondary_side for m in metas]
    free = (:left in sides, :right in sides)
    for v in 1:nv
        p = patch.ibasis.data[1, v].params
        (free[1] && !haskey(p.BCL, "R3X")) && error("nest_border_relax: slot $v's left side is not R3X")
        (free[2] && !haskey(p.BCR, "R3X")) && error("nest_border_relax: slot $v's right side is not R3X")
    end
    fit = Matrix{NBRingFun}(undef, nv, length(metas))
    for (li, side) in enumerate(sides)
        E = zeros(bI, 3)                  # the functionals: the three border coefficients of the side
        for j in 1:3
            E[(side === :left ? 0 : bI - 3) + j, j] = 1.0
        end
        for v in 1:nv
            fit[v, li] = _nbr_fun(patch, v, kcs[li], E; free)
        end
    end
    return NestRingBorderRelax(a, sides, collect(kcs), fit, bI, nz, nslz, nv,
                               [zeros(3, nz * (1 + 2kc), nv) for kc in kcs],
                               [Springsteel._allocate_payload(m) for m in metas])
end

nest_border_relax_blocks(nbr::NestRingBorderRelax) =
    "$(nbr.nz) blocks x k <= $(join(nbr.kc, ", "))"

function nest_border_relax_free!(nbr::NestRingBorderRelax, B0::AbstractMatrix{Float64})
    B = _nbr_mat(B0)
    for li in eachindex(nbr.sides), v in 1:nbr.nv
        _nbr_apply!(view(nbr.trio[li], :, :, v), nbr.fit[v, li], B, v, nothing, nbr.bI, nbr.nz, nbr.nslz)
    end
    return nothing
end

function nest_border_relax_blend!(dest::InterfacePayload, src::InterfacePayload,
                                  nbr::NestRingBorderRelax, li::Int)
    a = nbr.a
    D = dest.border; S = src.border; F = nbr.trio[li]
    nsl = 1 + 2 * nbr.kc[li]
    @inbounds for v in 1:nbr.nv, z in 1:nbr.nz, s in 1:nsl
        c = (z - 1) * nbr.nslz + s        # the payload's column = the stored block
        q = (z - 1) * nsl + s
        for j in 1:3
            D[j, c, v] = (1 - a) * S[j, c, v] + a * F[j, q, v]
        end
    end
    return dest
end
