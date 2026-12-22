# test_water_transport_rlr_register.jl -- stage R1 of the RLR nest condensate register: ring patches
# cut at their junctions (a child disc inside its parent annulus, and a chain of three whose middle
# patch is cut at both ends) exchanging condensate through the per-segment register at the kernel
# level (src/water_transport_rlr.jl), sub-cycled, no model. The schedule is the nested driver's
# (test_water_transport_nest_register.jl): the parent steps first and sends its window (its decided
# segment mass fluxes, its booked outflow as a rate, its row next to the junction for the child's
# ghost); the child takes n_sub steps and sends up its booked outflow (delivered to the parent over the
# parent's next step) and its state restricted onto the parent's frozen row.

using Test
using Printf
using Scythe

const WG = Scythe

# the Springsteel ring rule at GLOBAL ring indices, or capped (the junction study's cell-stagger layout)
function rg_ring(i; cap = 0)
    (cap <= 0 || 4 + 4i <= cap) && return 4 + 4i, (i - 1) * π / (4 + 4i)
    c = cap ÷ 4 - 1
    return cap, ((c - 1) + ((i - 1) ÷ WG.WT_NQ - (c - 1) ÷ WG.WT_NQ)) * π / cap
end
rg_rings(is; cap = 0) = (t = [rg_ring(i; cap) for i in is]; ([first(x) for x in t], [last(x) for x in t]))
rg_row(r, d) = WG.WT_NQ * round(Int, r / d)            # global index of the last ring inside radius r

mutable struct RGPatch
    g::WG.WTRingGrid
    work::WG.WTRingWork
    U::Vector{Matrix{Float64}}
    rd::Matrix{Float64}
    op::Union{Nothing,WG.WTRingOpen}
    inner::Union{Nothing,WG.WTRingOpenFace}            # the face to its child (free)
    outer::Union{Nothing,WG.WTRingOpenFace}            # the face to its parent (imposed)
    fw::Union{Nothing,WG.WTRingFaceWeights}            # the first guess at `inner`, from the patch's OWN rings
    ownr::Vector{Float64}                              # the own rings around `inner`: radius, count, origin
    ownN::Vector{Int}
    owno::Vector{Float64}
    Gu::Matrix{Float64}                                # the first guesses at unit amplitude
    Gv::Matrix{Float64}
    # the exchange with the child
    ovr::Union{Nothing,WG.WTOverlap}                   # child active -> this patch's frozen row
    ovg::Union{Nothing,WG.WTOverlap}                   # this patch's packed row -> the child's ghost row
    pack::UnitRange{Int}
    blk0::Array{Float64,3}
    blk::Array{Float64,3}
    scr::Array{Float64,3}
    coll::Array{Float64,3}
    transit::Array{Float64,3}                          # the child's booked outflow, in flight
end

mish(g, F) = [F(g.ar.xg[g.row[c]], g.lam[c], g.az.xg[k]) for k in 1:g.nz, c in 1:g.ncol]

"""
A chain of patches from the axis out: junction radii `rs` (rs[1] = 0), cells `ds` per patch.
"""
function rg_chain(rs, ds, az; cap = 0, nmom = 1, fams = [WG.WTFamily(collect(1:nmom))], recon = :plm,
                  ratio = :limited)
    np = length(ds); NQ = WG.WT_NQ
    P = RGPatch[]
    for i in 1:np
        d = ds[i]
        i0 = rg_row(rs[i], d); i1 = rg_row(rs[i+1], d)
        inner = i > 1 ? rg_ring(rg_row(rs[i], ds[i-1]); cap) : nothing          # the child's last ring
        outer = i < np ? rg_ring(rg_row(rs[i+1], ds[i+1]) + 1; cap) : nothing   # the parent's first ring
        g = WG.wt_ring_nest_grid(rs[i], rs[i+1], (i1 - i0) ÷ NQ, rg_rings((i0+1):i1; cap)..., az; inner, outer)
        op = np == 1 ? nothing :
             WG.WTRingOpen(g; left = i > 1 ? NQ : 0, right = i < np ? NQ : 0, left_free = true,
                           right_free = false, nmom)
        fi = i > 1 ? first(op.faces) : nothing; fo = (i < np) ? last(op.faces) : nothing
        fw = nothing; oN = Int[]; oo = Float64[]; orr = Float64[]
        if i > 1
            oN, oo = rg_rings((i0-NQ+1):(i0+NQ); cap)
            orr = vcat(g.ar.xg[1:NQ], g.ar.xg[(NQ+1):(2NQ)])
            fw = WG.wt_ring_face_weights(g, fi, oN, oo, NQ)
        end
        e = zeros(0, 0, 0)
        push!(P, RGPatch(g, WG.WTRingWork(g, nmom, fams; reconstruction = recon, ratio_reconstruction = ratio),
                         [zeros(g.nz, g.ncol) for _ in 1:nmom], ones(g.nz, g.ncol), op, fi, fo, fw, orr, oN, oo,
                         zeros(g.nz, g.nseg), zeros(g.nz, g.ncol), nothing, nothing, 1:0, e, e, e, e, e))
    end
    for i in 2:np
        p = P[i]; c = P[i-1]
        WG.wt_ring_face_check(c.g, c.outer, p.g, p.inner)
        p.ovr, _ = WG.wt_ring_nest_overlap(c.g, c.op, p.g, p.inner)
        p.ovg, p.pack = WG.wt_ring_nest_overlap(p.g, p.op, c.g, c.outer; local_src = true)
        nz = p.g.nz
        p.blk = zeros(nz, length(p.pack), nmom + 1); p.blk0 = copy(p.blk); p.scr = copy(p.blk)
        p.coll = zeros(nz, length(p.ovr.dst), nmom + 1)
        p.transit = zeros(size(c.outer.mout))
    end
    return P
end

function rg_flow!(P, u, v)
    for p in P
        WG.wt_ring_first_guess!(p.work, mish(p.g, u), mish(p.g, v))
        if p.inner !== nothing
            own = hcat([[u(p.ownr[i], p.owno[i] + 2π * (m - 1) / p.ownN[i], p.g.az.xg[k]) for k in 1:p.g.nz]
                        for i in eachindex(p.ownN) for m in 1:p.ownN[i]]...)
            WG.wt_ring_face_guess!(p.work, p.inner, p.fw, own)
        end
        p.Gu .= p.work.Gr0; p.Gv .= p.work.Gl0
    end
end
rg_cols(p) = p.op === nothing ? (1:p.g.ncol) : (p.op.ca:p.op.cb)
rg_total(p, m = 1) = sum(p.g.area[c] * p.g.az.h[k] * p.U[m][k, c] for c in rg_cols(p), k in 1:p.g.nz)
rg_transit(P, m = 1) = sum((sum(p.g.az.h[k] * p.transit[k, j, m] for k in 1:p.g.nz, j in axes(p.transit, 2))
                            for p in P if p.inner !== nothing); init = 0.0)

# the exchange at rest: the child's restriction up, the parent's row down
function rg_exchange!(P)
    for i in 2:length(P)
        p = P[i]; c = P[i-1]
        WG.wt_nest_restrict!(p.coll, c.U, c.rd, p.ovr)
        WG.wt_nest_pack!(p.blk, p.U, p.rd, p.pack)
        p.blk0 .= p.blk
    end
end

const RGNONE(n) = Union{Nothing,Matrix{Float64}}[nothing for _ in 1:n]
rate(p, s) = s === nothing ? p.rd : p.rd .* (1 .+ s)
# one step of patch i (and the window of everything inside it); `s(r, λ, z)`: a relative dry-density
# change rate (then the density follows the fluxes), or nothing (steady density)
function rg_advance!(P, i, dt, nsub, a; s = nothing, threaded = false, εs = nothing)
    p = P[i]; nm = length(p.U); W = RGNONE(nm)
    if p.inner !== nothing
        WG.wt_nest_unpack!(p.U, p.rd, p.ovr.dst, p.coll)
        WG.wt_ring_fill_frozen!(p.U, p.rd, p.g, p.op)
        p.inner.rin .= p.transit ./ dt
        WG.wt_open_reset!(p.inner)
    end
    p.work.Gr0 .= a .* p.Gu; p.work.Gl0 .= a .* p.Gv
    rb = s === nothing ? p.rd : p.rd .* (1 .+ dt .* mish(p.g, s))
    ε = WG.wt_mass_closure!(p.work, p.rd, rb, dt; open = p.op, threaded)
    εs === nothing || push!(εs[i], ε)
    WG.wt_ssprk3!(p.U, p.work, W, dt; open = p.op, threaded)
    s === nothing || (p.rd .= p.work.rhod_end)
    i == 1 && return
    c = P[i-1]
    p.blk0 .= p.blk
    WG.wt_nest_pack!(p.blk, p.U, p.rd, p.pack)
    c.outer.G .= p.inner.G
    c.outer.rin .= p.inner.mout ./ dt
    WG.wt_open_reset!(c.outer)
    for j in 1:nsub
        WG.wt_nest_ghost!(c.U, c.rd, p.blk0, p.blk, (j - 1) / nsub, p.ovg, p.scr)
        WG.wt_ring_fill_frozen!(c.U, c.rd, c.g, c.op)
        rg_advance!(P, i - 1, dt / nsub, nsub, a; s, threaded, εs)
    end
    p.transit .= c.outer.mout
    WG.wt_nest_restrict!(p.coll, c.U, c.rd, p.ovr)
    return
end
# the register primed as if a window of the uniform state `qs` had run before t = 0
function rg_prime!(P, dt, nsub, a, qs; s = nothing)
    for i in length(P):-1:2
        p = P[i]; c = P[i-1]; h = dt / nsub^(length(P) - i)
        p.work.Gr0 .= a .* p.Gu; p.work.Gl0 .= a .* p.Gv
        rb = s === nothing ? p.rd : p.rd .* (1 .+ h .* mish(p.g, s))
        WG.wt_mass_closure!(p.work, p.rd, rb, h; open = p.op)
        for m in eachindex(qs)
            p.transit[:, :, m] .= h .* max.(p.inner.G, 0.0) .* qs[m]
        end
        c.outer.G .= p.inner.G
    end
end
function rg_run!(P, nst, dt, nsub, amp; s = nothing, threaded = false, each = n -> nothing)
    tot() = sum(rg_total, P) + rg_transit(P)
    t0 = tot(); worst = 0.0; mn = Inf
    for n in 1:nst
        rg_advance!(P, length(P), dt, nsub, amp(n); s, threaded)
        worst = max(worst, abs(tot() / t0 - 1))
        mn = min(mn, minimum(minimum(view(p.U[m], :, rg_cols(p))) for p in P, m in eachindex(first(P).U)))
        each(n)
    end
    return worst, mn
end
# cell means of q(r, λ, z), r-weighted midpoints
function rg_means(g, q)
    [begin
         i = g.row[c]; a2 = g.ar.xf[i]^2; b2 = g.ar.xf[i+1]^2; h = 2π / g.N[i]
         sum(q(sqrt(a2 + (p - 0.5) / 4 * (b2 - a2)), g.lam[c] + ((m - 0.5) / 4 - 0.5) * h,
               g.az.xf[k] + (n - 0.5) / 4 * g.az.h[k]) for p in 1:4, m in 1:4, n in 1:4) / 64
     end for k in 1:g.nz, c in 1:g.ncol]
end
function rg_l1(P, q)
    e = 0.0; w = 0.0
    for p in P
        x = rg_means(p.g, q)
        for c in rg_cols(p), k in 1:p.g.nz
            e += p.g.area[c] * p.g.az.h[k] * abs(p.U[1][k, c] - x[k, c]); w += p.g.area[c] * p.g.az.h[k] * x[k, c]
        end
    end
    return e / w
end

# a divergent asymmetric flow, no flow through R or the ground and lid
const RGH = 9.0e3
rg_u(R) = (r, λ, z) -> 8.0 * sin(π * r / R) * cos(π * z / RGH) + 5.0 * cos(λ - 0.4) * (1 - (r / R)^2) + 2.0 * cos(5λ + r / 9.0e3) * (1 - (r / R)^2)
rg_v(R) = (r, λ, z) -> -5.0 * sin(λ - 0.4) * (1 - (r / R)^2) + 3.0 * r / R

# (junctions, cells, ring cap): 1:1 and 2:1, capped and not, a pair and a chain
const RG_LAYOUTS = [("2:1", [0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], 0), ("1:1", [0.0, 24.0e3, 56.0e3], [4.0e3, 4.0e3], 0),
                    ("2:1 capped", [0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], 32), ("1:1 capped", [0.0, 24.0e3, 56.0e3], [4.0e3, 4.0e3], 32),
                    ("chain 2:1|2:1", [0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], 0),
                    ("chain 2:1|2:1 capped", [0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], 48)]

@testset "RLR nest condensate register (kernel, R1)" begin
    NQ = WG.WT_NQ
    az = WG.WTAxis(0.0, RGH, 2)

    @testset "one mortar shared by both patches: $(nm)" for (nm, rs, ds, cap) in RG_LAYOUTS
        P = rg_chain(rs, ds, az; cap)
        for i in 2:length(P)
            p = P[i]; c = P[i-1]
            @test length(p.inner.segs) == length(c.outer.segs)
            @test c.g.sa[c.outer.segs] == p.g.sa[p.inner.segs] && c.g.sb[c.outer.segs] == p.g.sb[p.inner.segs]
            @test p.inner.free && !c.outer.free
            # the active rows are the patch's own rings
            @test c.g.N[c.op.ib] == first(rg_ring(rg_row(rs[i], ds[i-1]); cap)) && p.g.N[p.op.ia] == first(rg_ring(rg_row(rs[i], ds[i]) + 1; cap))
        end
        @test isapprox(sum(sum(p.g.area[rg_cols(p)]) for p in P), π * rs[end]^2; rtol = 1e-12)
    end

    @testset "a frozen row on its own patch's ring rule is refused" begin
        P = rg_chain([0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], az)
        N, o = rg_rings((rg_row(24.0e3, 8.0e3)-NQ+1):rg_row(56.0e3, 8.0e3))
        g = WG.WTRingGrid(16.0e3, 56.0e3, 5, N, o, az)
        op = WG.WTRingOpen(g; left = NQ, nmom = 1)
        @test_throws ErrorException WG.wt_ring_face_check(P[1].g, P[1].outer, g, first(op.faces))
        @test_throws ArgumentError WG.wt_ring_nest_grid(4.0e3, 24.0e3, 2, rg_rings(1:6)..., az; inner = (8, 0.0))
    end

    @testset "restriction and prolongation: $(nm)" for (nm, rs, ds, cap) in RG_LAYOUTS
        P = rg_chain(rs, ds, az; cap)
        for i in 2:length(P)
            p = P[i]; c = P[i-1]
            u = [0.3 + sin(0.7k + 1.3x) for k in 1:c.g.nz, x in 1:c.g.ncol]
            out = zeros(c.g.nz, length(p.ovr.dst))
            WG.wt_remap!(out, u, p.ovr)
            for k in 1:c.g.nz
                a = sum(p.ovr.w[j][q] * u[k, x] for j in eachindex(p.ovr.dst) for (q, x) in enumerate(p.ovr.src[j]))
                b = sum(p.g.area[d] * out[k, j] for (j, d) in enumerate(p.ovr.dst))
                @test abs(a - b) < 1e-12 * sum(p.g.area[p.ovr.dst])
            end
            # each source cell gives its own area where the frozen row covers it, never more
            got = zeros(c.g.ncol)
            for j in eachindex(p.ovr.dst), (q, x) in enumerate(p.ovr.src[j]); got[x] += p.ovr.w[j][q]; end
            @test all(got .<= c.g.area .* (1 + 1e-9))
            @test isapprox(maximum(got ./ c.g.area), 1.0; rtol = 1e-9)
            WG.wt_remap!(out, fill(0.7, c.g.nz, c.g.ncol), p.ovr)
            @test maximum(abs.(out .- 0.7)) < 1e-14
            # the ghost: from the packed row(s) of the parent
            @test maximum(abs.(p.ovg.vol .- c.g.area[p.ovg.dst])) < 1e-9 * maximum(p.ovg.vol)
            @test all(x -> all(in(1:length(p.pack)), x), p.ovg.src)
            @test length(p.pack) == p.g.N[p.op.ia]     # one row suffices at 1:1 and 2:1
        end
    end

    @testset "the parent's first guess at the junction comes from its own rings" begin
        # at 1:1 the pair's rings are the one-patch disc's, so is the face's first guess
        rs = [0.0, 24.0e3, 56.0e3]
        for cap in (0, 32)
            P = rg_chain(rs, [4.0e3, 4.0e3], az; cap); D = rg_chain([0.0, 56.0e3], [4.0e3], az; cap)
            rg_flow!(P, rg_u(56.0e3), rg_v(56.0e3)); rg_flow!(D, rg_u(56.0e3), rg_v(56.0e3))
            f = rg_row(24.0e3, 4.0e3) + 1; d = only(D)
            sg = d.g.fseg[f]:(d.g.fseg[f+1]-1)
            @test maximum(abs.(P[2].Gu[:, P[2].inner.segs] .- d.Gu[:, sg])) < 1e-12 * maximum(abs, d.Gu[:, sg])
        end
    end

    @testset "constant mixing ratio, mass with the transit, positivity: $(nm)" for (nm, rs, ds, cap) in RG_LAYOUTS
        q0 = 1.0e-3; n0 = 2.0e5; worst = 0.0; worstm = 0.0; mn = Inf
        for recon in (:plm, :dg), nsub in (1, 2)
            P = rg_chain(rs, ds, az; cap, nmom = 2, recon)
            rg_flow!(P, rg_u(rs[end]), rg_v(rs[end]))
            for p in P; p.U[1] .= q0; p.U[2] .= n0; end
            rg_exchange!(P); rg_prime!(P, 10.0, nsub, 1.0, (q0, n0))
            m, x = rg_run!(P, 6, 10.0, nsub, n -> 1.0)
            worst = max(worst, maximum(maximum(abs.(p.U[1][:, rg_cols(p)] ./ q0 .- 1)) for p in P),
                        maximum(maximum(abs.(p.U[2][:, rg_cols(p)] ./ n0 .- 1)) for p in P))
            worstm = max(worstm, m); mn = min(mn, x)
        end
        @printf("  %-22s constant state: max |q/q0 - 1| %.1e, mass %.1e\n", nm, worst, worstm)
        @test worst < 1e-11
        @test worstm < 1e-13
        @test mn > 0
    end

    @testset "constant mixing ratio while the dry density changes (eps /= 0): $(nm)" for (nm, rs, ds, cap) in RG_LAYOUTS
        q0 = 1.0e-3
        P = rg_chain(rs, ds, az; cap, recon = :dg)
        rg_flow!(P, rg_u(rs[end]), rg_v(rs[end]))
        s(r, λ, z) = 1.0e-5 * (cos(2π * r / rs[end] + λ) + 0.3)
        for p in P; p.U[1] .= q0; end
        rg_exchange!(P); rg_prime!(P, 10.0, 1, 1.0, (q0,); s)
        εs = [Float64[] for _ in P]
        rg_advance!(P, length(P), 10.0, 1, 1.0; s, εs)
        @test maximum(maximum(abs.((p.U[1]./p.rd)[:, rg_cols(p)] ./ q0 .- 1)) for p in P) < 1e-12
        # the innermost patch absorbs the chain's mismatch, every other has a free face
        @test abs(only(εs[1])) > 1e-8 && all(e -> only(e) == 0.0, εs[2:end])
    end

    @testset "the imposed segment fluxes are the parent's, both books agree" begin
        P = rg_chain([0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], az; recon = :dg)
        rg_flow!(P, rg_u(56.0e3), rg_v(56.0e3))
        q(r, λ, z) = 1.0e-3 * (1.2 + cos(3λ + r / 8e3))
        for p in P; p.U[1] .= rg_means(p.g, q); end
        rg_exchange!(P)
        c, p = P
        rg_run!(P, 1, 20.0, 2, n -> 1.0)
        @test c.work.Gr[:, c.outer.segs] == p.inner.G == p.work.Gr[:, p.inner.segs]
        # what the parent booked out is what the child booked in, segment by segment; no segment-level
        # is booked out on both sides
        @test maximum(abs.(c.outer.min .- p.inner.mout)) <= 1e-14 * maximum(p.inner.mout)
        @test all(iszero, c.outer.mout .* p.inner.mout)
        @test any(>(0.0), c.outer.mout) && any(>(0.0), p.inner.mout)
        @test all(>=(0.0), c.outer.mout) && all(>=(0.0), p.inner.mout)
    end

    @testset "an axisymmetric state is the shipped axisymmetric register's, ring by ring" begin
        # the same face fluxes, the same means: FV (PLM) in both directions on both sides
        L = 48.0e3; H = RGH; nc = 6; A = 6.0e4; dt = 25.0
        axc = WG.WTAxis(0.0, L / 2 + L / 2nc, nc + 1; cylindrical = true)
        axp = WG.WTAxis(L / 2 - L / nc, L, nc ÷ 2 + 1; cylindrical = true)
        fams = [WG.WTFamily([1, 2])]
        S = map(((axc, :right, false), (axp, :left, true))) do (ax, side, free)
            g = WG.WTGrid(ax, az); w = WG.WTWork(g, 2, fams; reconstruction = :plm, ratio_reconstruction = :limited)
            f = WG.WTOpenFace(g, 2, side, NQ; free)
            op = WG.wt_open_check(g, side === :left ? WG.WTOpen(NQ + 1, g.nx, [f]) : WG.WTOpen(1, g.nx - NQ, [f]), 2)
            (; g, w, f, op, U = [zeros(g.nz, g.nx) for _ in 1:2], rd = ones(g.nz, g.nx))
        end
        sc, sp = S
        P = rg_chain([0.0, L / 2, L], [L / 2nc, L / nc], az; nmom = 2, fams)
        c, p = P
        flux(rf, k) = A * (L / π) * sin(π * rf / L)^2 * (sin(π * az.xf[k+1] / H) - sin(π * az.xf[k] / H)) / az.h[k]
        val(r, z, m) = m == 1 ? 1.0e-3 * exp(-((r - 18.0e3) / 6.0e3)^2 - ((z - 3.0e3) / 2.0e3)^2) :
                                1.0e2 * exp(-((r - 16.0e3) / 7.0e3)^2 - ((z - 3.0e3) / 2.0e3)^2)
        for (a, b) in ((sc, c), (sp, p)), m in 1:2
            for i in 1:a.g.nx, k in 1:a.g.nz; a.U[m][k, i] = val(a.g.ax.xg[i], az.xg[k], m); end
            for x in 1:b.g.ncol, k in 1:b.g.nz; b.U[m][k, x] = a.U[m][k, b.g.row[x]]; end
        end
        for b in P
            for x in 1:b.g.nseg, k in 1:b.g.nz; b.Gu[k, x] = flux(b.g.ar.xf[b.g.sf[x]], k) * (b.g.sb[x] - b.g.sa[x]); end
        end
        acols(a) = a.op.ia:a.op.ib
        ovr = WG.wt_overlap(sc.g.ax, acols(sc), sp.g.ax, collect(1:NQ)); pad = (NQ+1):(2NQ)
        ovg = WG.wt_overlap(sp.g.ax, pad, sc.g.ax, collect(sc.f.frozen); local_src = true)
        coll = zeros(az.n, NQ, 2 + 1); blk = zeros(az.n, NQ, 2 + 1); blk0 = copy(blk); scr = copy(blk); tr = zeros(az.n, 2)
        gx!(a, amp) = (for f in 2:a.g.nx, k in 1:az.n; a.w.Gx0[k, f] = amp * flux(a.g.ax.xf[f], k); end)
        rg_exchange!(P); WG.wt_nest_restrict!(coll, sc.U, sc.rd, ovr); WG.wt_nest_pack!(blk, sp.U, sp.rd, pad)
        nsub = 2; W = RGNONE(2)
        amp(n) = n <= 30 ? 1.0 : -1.0
        for n in 1:60
            rg_advance!(P, 2, dt, nsub, amp(n))
            WG.wt_nest_unpack!(sp.U, sp.rd, 1:NQ, coll); sp.f.rin .= tr ./ dt; WG.wt_open_reset!(sp.f)
            gx!(sp, amp(n)); WG.wt_mass_closure!(sp.w, sp.rd, sp.rd, dt; open = sp.op); WG.wt_ssprk3!(sp.U, sp.w, W, dt; open = sp.op)
            blk0 .= blk; WG.wt_nest_pack!(blk, sp.U, sp.rd, pad); sc.f.G .= sp.f.G; sc.f.rin .= sp.f.mout ./ dt; WG.wt_open_reset!(sc.f)
            for j in 1:nsub
                WG.wt_nest_ghost!(sc.U, sc.rd, blk0, blk, (j - 1) / nsub, ovg, scr); gx!(sc, amp(n))
                WG.wt_mass_closure!(sc.w, sc.rd, sc.rd, dt / nsub; open = sc.op); WG.wt_ssprk3!(sc.U, sc.w, W, dt / nsub; open = sc.op)
            end
            tr .= sc.f.mout; WG.wt_nest_restrict!(coll, sc.U, sc.rd, ovr)
        end
        d = [maximum(abs(b.U[m][k, x] - a.U[m][k, b.g.row[x]]) for x in rg_cols(b), k in 1:az.n) / maximum(a.U[m])
             for (a, b) in ((sc, c), (sp, p)), m in 1:2]
        println("  against the axisymmetric register, 60 windows, n_sub 2: max rel diff $(maximum(d))")
        @test maximum(sp.U[1][:, acols(sp)]) > 1e-5             # water did cross
        @test maximum(d) < 1e-11
    end

    @testset "a blob carried across a junction and back (cap $(cap))" for cap in (0, 48)
        az1 = WG.WTAxis(0.0, 1000.0, 1)
        R = 120.0e3; rj = 60.0e3; Uc = 10.0; T = 3600.0; dt = 15.0; nh = round(Int, T / dt)
        gt(r) = r <= 90e3 ? 1.0 : r >= R ? 0.0 : cos(0.5π * (r - 90e3) / 30e3)^2
        gp(r) = 90e3 < r < R ? -(π / 30e3) * cos(0.5π * (r - 90e3) / 30e3) * sin(0.5π * (r - 90e3) / 30e3) : 0.0
        u(r, λ, z) = Uc * cos(λ - 0.3) * gt(r); v(r, λ, z) = -Uc * sin(λ - 0.3) * (gt(r) + r * gp(r))
        q(r, λ, z) = (d = hypot(r * cos(λ - 0.3) - 42e3, r * sin(λ - 0.3)); d < 16e3 ? 1e-3 * cos(0.5π * d / 16e3)^2 : 0.0)
        e = Dict{String,Float64}()
        for (nm, rs, ds, nsub) in (("fine", [0.0, R], [4e3], 1), ("coarse", [0.0, R], [8e3], 1), ("2:1", [0.0, rj+4e3, R], [4e3, 8e3], 1),
                                   ("2:1 n_sub 2", [0.0, rj+4e3, R], [4e3, 8e3], 2), ("1:1", [0.0, rj+4e3, R], [4e3, 4e3], 1),
                                   ("chain", [0.0, 32e3, rj+4e3, R], [4e3, 4e3, 8e3], 1))
            P = rg_chain(rs, ds, az1; cap)
            rg_flow!(P, u, v)
            for p in P; p.U[1] .= rg_means(p.g, q); end
            rg_exchange!(P)
            m, mn = rg_run!(P, 2nh, dt, nsub, n -> n <= nh ? 1.0 : -1.0)
            e[nm] = rg_l1(P, q)
            @printf("  blob, cap %d, %-12s L1 %.4f  mass %.1e  min %.1e\n", cap, nm, e[nm], m, mn)
            @test m < 1e-13
            @test mn >= 0.0
        end
        # between its two single grids; at 1:1 the cut itself costs little (M3: 0.0718 against 0.0702)
        @test e["fine"] * 0.95 <= e["2:1"] <= e["coarse"]
        @test isapprox(e["2:1 n_sub 2"], e["2:1"]; rtol = 0.02)
        @test isapprox(e["1:1"], e["fine"]; rtol = 0.05)
        @test e["fine"] * 0.95 <= e["chain"] <= e["coarse"]
    end

    @testset "threaded is bitwise serial, the step allocates nothing" begin
        run(threaded) = begin
            P = rg_chain([0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], az; nmom = 2, recon = :dg)
            rg_flow!(P, rg_u(88.0e3), rg_v(88.0e3))
            for p in P, m in 1:2; p.U[m] .= m * rg_means(p.g, (r, λ, z) -> 1e-3 * max(cos(2λ + r / 1e4), 0.0)); end
            rg_exchange!(P); rg_run!(P, 3, 10.0, 1, n -> 1.0; threaded)
            P
        end
        a = run(false); b = run(true)
        @test all(x.U == y.U for (x, y) in zip(a, b)) && all(x.transit == y.transit for (x, y) in zip(a, b))
        p = a[2]; W = RGNONE(2)
        f(p, W) = (WG.wt_ssprk3!(p.U, p.work, W, 1.0; open = p.op); nothing)
        f(p, W)
        @test (@allocated f(p, W)) == 0
    end

    @testset "the step reads one frozen row at each cut end" begin
        run(x) = begin
            P = rg_chain([0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], az; nmom = 2, recon = :dg)
            rg_flow!(P, rg_u(88.0e3), rg_v(88.0e3)); p = P[2]
            for m in 1:2; p.U[m] .= m * rg_means(p.g, (r, λ, z) -> 1e-3 * (1.1 + cos(2λ + r / 1e4))); end
            p.inner.rin .= 1.0e-3; p.outer.G .= p.Gu[:, p.outer.segs]; p.outer.rin .= 2.0e-3
            for i in vcat(1:(p.op.ia-2), (p.op.ib+2):p.g.nr), c in 1:p.g.N[i], m in 1:2
                p.U[m][:, p.g.off[i]+c] .*= x
            end
            p.work.Gr0 .= p.Gu; p.work.Gl0 .= p.Gv
            WG.wt_mass_closure!(p.work, p.rd, p.rd, 5.0; open = p.op)
            WG.wt_ssprk3!(p.U, p.work, RGNONE(2), 5.0; open = p.op)
            p
        end
        a = run(1.0); b = run(7.0)
        @test all(a.U[m][:, rg_cols(a)] == b.U[m][:, rg_cols(b)] for m in 1:2)
        @test a.inner.mout == b.inner.mout && a.outer.mout == b.outer.mout
    end

    @testset "wrong ledgers are refused" begin
        P = rg_chain([0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], az; nmom = 2)
        c = first(P); op1 = WG.WTRingOpen(c.g; right = NQ, right_free = false, nmom = 1)
        c.U[1] .= 1.0; c.U[2] .= 1.0
        @test_throws ErrorException WG.wt_ssprk3!(c.U, c.work, RGNONE(2), 1.0; open = op1)
    end
end
