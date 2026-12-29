# test_water_transport_nest_register.jl -- S1 of the nest condensate register: two FV/DG patches
# (a coarse parent with its collar, a fine child with its ghost cell) exchanging through the
# register at the kernel level (src/water_transport_nest.jl), sub-cycled, no model. The schedule
# is the nested driver's: the parent steps first and sends its window (its decided face mass
# flux, its booked outflow as a rate, its adjacent cell for the child's ghost); the child takes
# n_sub steps and sends up its booked outflow (delivered to the parent over the next step) and
# its state restricted onto the parent's collar.

using Test
using Scythe
using LinearAlgebra

const WTN = Scythe

# The overturning cell ψ(x, z) = A sin(π x / L) sin(π z / H): discretely divergence-free face
# fluxes on any sub-cell grid, zero through the walls, the ground and the lid. On the cylinder ψ
# is the Stokes stream function (area-weighted fluxes) A (L/π) sin²(π r / L) sin(π z / H), which
# vanishes like r² on the axis (a regular w there).
function nr_gx0!(G, g::WTN.WTGrid, a, L, H)
    xf = g.ax.xf; zf = g.az.xf; hz = g.az.h
    for f in 1:(g.nx + 1), k in 1:g.nz
        s = g.ax.cylindrical ? (L / π) * sin(π * xf[f] / L)^2 : sin(π * xf[f] / L)
        G[k, f] = a * s * (sin(π * zf[k+1] / H) - sin(π * zf[k] / H)) / hz[k]
    end
    return G
end

# exact sub-cell means of f(x, z) (8x8 Gauss; r-weighted on the cylinder)
const NR_XI = (-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
               0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363)
const NR_OM = (0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
               0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763)
function nr_means(g::WTN.WTGrid, f)
    u = zeros(g.nz, g.nx)
    cyl = g.ax.cylindrical
    for i in 1:g.nx, k in 1:g.nz
        a = g.ax.xf[i]; b = g.ax.xf[i+1]; c = g.az.xf[k]; d = g.az.xf[k+1]
        s = 0.0; w = 0.0
        for p in 1:8, q in 1:8
            x = 0.5 * (a + b) + 0.5 * (b - a) * NR_XI[p]
            z = 0.5 * (c + d) + 0.5 * (d - c) * NR_XI[q]
            ww = NR_OM[p] * NR_OM[q] * (cyl ? x : 1.0)
            s += ww * f(x, z); w += ww
        end
        u[k, i] = s / w
    end
    return u
end

blobf(x0, z0, R, amp) = (x, z) -> (d = hypot(x - x0, z - z0); d < R ? amp * cos(π * d / (2R))^2 : 0.0)

# One patch of a pair: its grid, work, moments, dry densities, fall speeds and cut.
mutable struct NRPatch
    g::WTN.WTGrid
    work::WTN.WTWork
    U::Vector{Matrix{Float64}}
    rd::Matrix{Float64}
    W::Vector{Union{Nothing,Matrix{Float64}}}
    op::Union{Nothing,WTN.WTOpen}
    face::Union{Nothing,WTN.WTOpenFace}
end

function nr_patch(ax, az, nmom, fams; recon, op_side = nothing, nfrozen = 0, free = false,
                  wfall = 0.0, lim = :mood_outflow)
    g = WTN.WTGrid(ax, az)
    work = WTN.WTWork(g, nmom, fams; reconstruction = recon, ratio_reconstruction = :limited,
                      dg_limiter = lim)
    U = [zeros(g.nz, g.nx) for _ in 1:nmom]
    W = Union{Nothing,Matrix{Float64}}[wfall > 0.0 ? fill(wfall, g.nz, g.nx) : nothing for _ in 1:nmom]
    op = nothing; face = nothing
    if op_side !== nothing
        face = WTN.WTOpenFace(g, nmom, op_side, nfrozen; free)
        ia = op_side === :left ? nfrozen + 1 : 1
        ib = op_side === :left ? g.nx : g.nx - nfrozen
        op = WTN.wt_open_check(g, WTN.WTOpen(ia, ib, [face]), nmom)
        # nothing falls out of a frozen column
        for m in 1:nmom
            W[m] === nothing || (W[m][:, face.frozen] .= 0.0)
        end
    end
    return NRPatch(g, work, U, ones(g.nz, g.nx), W, op, face)
end

# A nested pair on [0, L] x [0, H]: the coarse grid has ncC cells, the fine 2ncC; the child (fine)
# takes the `child_side` half, the parent the other half and its one-cell collar into the child.
function nr_pair(L, H, ncC, ncz, child_side; cyl = false, recon = :plm, nmom = 1,
                 fams = [WTN.WTFamily(collect(1:nmom))], wfall = 0.0, lim = :mood_outflow)
    ncF = 2 * ncC
    dC = L / ncC; dF = L / ncF
    az = WTN.WTAxis(0.0, H, ncz)
    xi = L / 2
    if child_side === :left
        axc = WTN.WTAxis(0.0, xi + dF, ncF ÷ 2 + 1; cylindrical = cyl)
        axp = WTN.WTAxis(xi - dC, L, ncC ÷ 2 + 1; cylindrical = cyl)
        c = nr_patch(axc, az, nmom, fams; recon, op_side = :right, nfrozen = 3, free = false, wfall, lim)
        p = nr_patch(axp, az, nmom, fams; recon, op_side = :left, nfrozen = 3, free = true, wfall, lim)
        padj = 4:6                                    # the parent's cell next to the interface
    else
        axc = WTN.WTAxis(xi - dF, L, ncF ÷ 2 + 1; cylindrical = cyl)
        axp = WTN.WTAxis(0.0, xi + dC, ncC ÷ 2 + 1; cylindrical = cyl)
        c = nr_patch(axc, az, nmom, fams; recon, op_side = :left, nfrozen = 3, free = false, wfall, lim)
        p = nr_patch(axp, az, nmom, fams; recon, op_side = :right, nfrozen = 3, free = true, wfall, lim)
        padj = (p.g.nx - 5):(p.g.nx - 3)
    end
    act(q) = q.op.ia:q.op.ib
    # restriction: the child's active columns onto the parent's collar; the ghost: the parent's
    # adjacent cell (a packed block) onto the child's ghost columns
    ovr = WTN.wt_overlap(c.g.ax, act(c), p.g.ax, collect(p.face.frozen))
    ovg = WTN.wt_overlap(p.g.ax, padj, c.g.ax, collect(c.face.frozen); local_src = true)
    return (; c, p, padj, ovr, ovg, L, H)
end

nr_single(L, H, nc, ncz; cyl = false, recon = :plm, nmom = 1, fams = [WTN.WTFamily(collect(1:nmom))],
          wfall = 0.0, lim = :mood_outflow) =
    nr_patch(WTN.WTAxis(0.0, L, nc; cylindrical = cyl), WTN.WTAxis(0.0, H, ncz), nmom, fams; recon, wfall, lim)

nr_fill!(q::NRPatch, fs) = (for m in eachindex(q.U); q.U[m] .= nr_means(q.g, fs[m]); end; q)

# Run the pair for `nsteps` parent steps of `dtP` with the child at `nsub` steps per parent step;
# the flow amplitude per parent step is `amp(n)` (held over the step). Returns the time series of
# the total content (parent active + child active + in transit + fallen out) and the minimum.
function nr_run!(P, nsteps, dtP, nsub, amp; csteps = 1, prime = nothing)
    c, p = P.c, P.p
    nm = length(c.U)
    blk = zeros(c.g.nz, length(P.padj), nm + 1)       # the parent's adjacent cell, window end
    blk0 = similar(blk); scr = similar(blk)
    coll = zeros(p.g.nz, length(p.face.frozen), nm + 1)
    mout_c = zeros(c.g.nz, nm)                         # the child's booked outflow, in transit
    ismass = [m == 1 for m in 1:nm]                    # the lead is the mass in these tests
    hz = c.g.az.h
    totals = Float64[]; mins = Float64[]; fallen = 0.0
    # initial exchange: the child's restriction up, the parent's adjacent cell down
    WTN.wt_nest_restrict!(coll, c.U, c.rd, P.ovr)
    WTN.wt_nest_pack!(blk, p.U, p.rd, P.padj)
    content(q) = sum(WTN.wt_total_active(q.U[m], q.g, q.op.ia, q.op.ib) for m in 1:nm if ismass[m])
    transit() = sum(hz[k] * mout_c[k, m] for k in eachindex(hz), m in 1:nm if ismass[m]; init = 0.0)
    # `prime` (a steady flow of uniform state, the moments' values): the register primed as if a
    # window had run before t = 0, i.e. carrying the child's outflow of that window (the register's
    # one-window lag then delivers exactly what a steady state needs); its content is part of the
    # initial total
    if prime !== nothing
        WTN.wt_nest_unpack!(p.U, p.rd, collect(p.face.frozen), coll)
        nr_gx0!(p.work.Gx0, p.g, amp(1), P.L, P.H)
        WTN.wt_mass_closure!(p.work, p.rd, p.rd, dtP; open = p.op)
        for m in 1:nm, k in 1:c.g.nz
            mout_c[k, m] = dtP * max(-(p.face.side * p.face.G[k]), 0.0) * prime[m]
        end
    end
    push!(totals, content(p) + content(c) + transit())
    for n in 1:nsteps
        a = amp(n)
        # ── parent: the collar from the child, the delivered inflow, one step ──
        WTN.wt_nest_unpack!(p.U, p.rd, collect(p.face.frozen), coll)
        p.face.rin .= mout_c ./ dtP
        WTN.wt_open_reset!(p.face)
        nr_gx0!(p.work.Gx0, p.g, a, P.L, P.H)
        WTN.wt_mass_closure!(p.work, p.rd, p.rd, dtP; open = p.op)
        for _ in 1:csteps                              # the transport's own sub-steps
            WTN.wt_ssprk3!(p.U, p.work, p.W, dtP / csteps; open = p.op)
        end
        p.W[1] === nothing || (fallen += dtP * sum(p.g.ax.v[i] * p.work.Fsed[1][1, i] for i in p.op.ia:p.op.ib))
        # the window
        blk0 .= blk
        WTN.wt_nest_pack!(blk, p.U, p.rd, P.padj)
        c.face.G .= p.face.G
        c.face.rin .= p.face.mout ./ dtP
        # ── child: n_sub steps ──
        WTN.wt_open_reset!(c.face)
        for j in 1:nsub
            WTN.wt_nest_ghost!(c.U, c.rd, blk0, blk, (j - 1) / nsub, P.ovg, scr)
            nr_gx0!(c.work.Gx0, c.g, a, P.L, P.H)
            dtC = dtP / nsub
            WTN.wt_mass_closure!(c.work, c.rd, c.rd, dtC; open = c.op)
            for _ in 1:csteps
                WTN.wt_ssprk3!(c.U, c.work, c.W, dtC / csteps; open = c.op)
            end
            c.W[1] === nothing || (fallen += dtC * sum(c.g.ax.v[i] * c.work.Fsed[1][1, i] for i in c.op.ia:c.op.ib))
        end
        mout_c .= c.face.mout
        WTN.wt_nest_restrict!(coll, c.U, c.rd, P.ovr)
        push!(totals, content(p) + content(c) + transit() + fallen)
        push!(mins, minimum(minimum(view(q.U[m], :, q.op.ia:q.op.ib)) for q in (p, c), m in 1:nm))
    end
    return totals, mins
end

# the same flow on one walled grid
function nr_run_single!(q::NRPatch, nsteps, dt, amp)
    fallen = 0.0
    for n in 1:nsteps
        nr_gx0!(q.work.Gx0, q.g, amp(n), q.g.ax.xf[end], q.g.az.xf[end])
        WTN.wt_mass_closure!(q.work, q.rd, q.rd, dt)
        WTN.wt_ssprk3!(q.U, q.work, q.W, dt)
        q.W[1] === nothing || (fallen += dt * sum(q.g.ax.v[i] * q.work.Fsed[1][1, i] for i in 1:q.g.nx))
    end
    return fallen
end

# L1 error against the exact sub-cell means of f on a patch's active columns
nr_l1(q::NRPatch, f, cols) = (u0 = nr_means(q.g, f);
    (sum(q.g.ax.v[i] * q.g.az.h[k] * abs(q.U[1][k, i] - u0[k, i]) for i in cols, k in 1:q.g.nz),
     sum(q.g.ax.v[i] * q.g.az.h[k] * abs(u0[k, i]) for i in cols, k in 1:q.g.nz)))

# the schemes: FV, DG with its default limiter, DG with the sub-cell blend
const NR_SCHEMES = ((:plm, :mood_outflow), (:dg, :mood_outflow), (:dg, :subcell))

@testset "nest condensate register (kernel, S1)" begin
    L = 1.0; H = 1.0

    @testset "overlap remap is conservative and exact for constants" begin
        bad = 0
        for cyl in (false, true)
            P = nr_pair(L, H, 8, 4, :left; cyl)
            c, p = P.c, P.p
            u = [0.3 + 0.1 * i + 0.01 * k for k in 1:c.g.nz, i in 1:c.g.nx]
            out = zeros(c.g.nz, 3)
            WTN.wt_remap!(out, u, P.ovr)
            # content of the parent's collar = the child's content over it
            for k in 1:c.g.nz
                cc = sum(P.ovr.w[j][s] * u[k, P.ovr.src[j][s]] for j in 1:3 for s in eachindex(P.ovr.src[j]))
                pc = sum(p.g.ax.v[P.ovr.dst[j]] * out[k, j] for j in 1:3)
                bad += abs(cc - pc) > 1e-14 * abs(cc)
            end
            WTN.wt_remap!(out, fill(0.7, c.g.nz, c.g.nx), P.ovr)
            bad += maximum(abs.(out .- 0.7)) > 1e-15
            bad += maximum(abs.(P.ovr.vol .- p.g.ax.v[P.ovr.dst])) > 1e-13 * maximum(p.g.ax.v)
        end
        @test bad == 0
    end

    @testset "constant mixing ratio preserved, total to rounding, minimum >= 0" begin
        worst = 0.0; worstm = 0.0; negs = 0
        for cyl in (false, true), (recon, lim) in NR_SCHEMES, side in (:left, :right), nsub in (1, 2, 3)
            P = nr_pair(L, H, 8, 6, side; cyl, recon, lim, nmom = 2,
                        fams = [WTN.WTFamily([1, 2])])
            q0 = 1.0e-3; n0 = 2.0e5
            for q in (P.c, P.p)
                q.U[1] .= q0; q.U[2] .= n0
            end
            # a steady flow with the register primed: the register's one-window lag is then exact
            # for a constant (unprimed, the parent's first step gets no child-to-parent inflow: a
            # cold-start transient the model's condensate-free initial states do not see)
            tot, mins = nr_run!(P, 40, 0.01, nsub, n -> 0.2; prime = (q0, n0))
            for q in (P.c, P.p), i in q.op.ia:q.op.ib, k in 1:q.g.nz
                worst = max(worst, abs(q.U[1][k, i] / q0 - 1.0), abs(q.U[2][k, i] / n0 - 1.0))
            end
            worstm = max(worstm, maximum(abs.(tot .- tot[1])) / tot[1])
            negs += count(<(0.0), mins)
        end
        println("  register constant state (slice and cylinder, FV and DG, both sides, n_sub 1-3, " *
                "40 steps): max |q/q0 - 1| $(worst), max relative total change $(worstm)")
        @test worst < 1e-12
        @test worstm < 1e-13
        @test negs == 0
    end

    @testset "blob out and back across the interface: conservation, positivity, accuracy" begin
        # a cos^2 blob in the lower half of the child next to the interface: the reversing
        # overturning cell carries it into the parent (C->P) and back (P->C)
        T = 1.0; dtP = 0.005; nsteps = round(Int, 2T / dtP)
        amp(n) = 0.3 * cos(π * (n - 0.5) * dtP / T)
        f0 = blobf(0.4, 0.3, 0.15, 1.0e-3)
        rows = []
        for (recon, lim) in NR_SCHEMES
            sF = nr_fill!(nr_single(L, H, 16, 16; recon, lim), [f0])
            # the coarse single grid: coarse in x only (the nest shares one vertical grid)
            sC = nr_fill!(nr_patch(WTN.WTAxis(0.0, L, 8), WTN.WTAxis(0.0, H, 16), 1,
                                   [WTN.WTFamily([1])]; recon, lim), [f0])
            nr_run_single!(sF, nsteps, dtP, amp)
            nr_run_single!(sC, nsteps, dtP, amp)
            eF = nr_l1(sF, f0, 1:sF.g.nx); eC = nr_l1(sC, f0, 1:sC.g.nx)
            for nsub in (1, 2, 3)
                P = nr_pair(L, H, 8, 16, :left; recon, lim)
                nr_fill!(P.c, [f0]); nr_fill!(P.p, [f0])
                tot, mins = nr_run!(P, nsteps, dtP, nsub, amp)
                ec = nr_l1(P.c, f0, P.c.op.ia:P.c.op.ib); ep = nr_l1(P.p, f0, P.p.op.ia:P.p.op.ib)
                eN = (ec[1] + ep[1]) / (ec[2] + ep[2])
                push!(rows, (; recon, lim, nsub, eN, eF = eF[1] / eF[2], eC = eC[1] / eC[2],
                              mass = maximum(abs.(tot .- tot[1])) / tot[1], neg = count(<(0.0), mins)))
            end
        end
        for r in rows
            println("  register blob $(r.recon) $(r.lim) n_sub=$(r.nsub): L1 nested $(round(r.eN; sigdigits = 4)), " *
                    "single fine $(round(r.eF; sigdigits = 4)), single coarse $(round(r.eC; sigdigits = 4)), " *
                    "mass $(r.mass), negatives $(r.neg)")
        end
        @test all(r -> r.mass < 1e-13, rows)
        @test all(r -> r.neg == 0, rows)
        # the nest is between its two single grids (no worse than the coarse grid)
        @test all(r -> r.eN <= r.eC * 1.05, rows)
        @test all(r -> r.eN >= r.eF * 0.95, rows)
        # the sub-cycle count changes the error little (the error is spatial)
        for (recon, lim) in NR_SCHEMES
            e = [r.eN for r in rows if r.recon === recon && r.lim === lim]
            @test maximum(e) / minimum(e) < 1.15
        end
    end

    # A SHARP cloud with its number carried across the interface: the blend acts next to the cut.
    # The face itself carries what the other patch books (the donor's bounded FV outflow, or the
    # delivered inflow), never a blended DG trace; the frozen columns are in no census.
    @testset "the sub-cell blend at the cut: a sharp two-moment cloud (cyl = $(cyl), $(side))" for
            cyl in (false, true), side in (:left, :right)
        P = nr_pair(L, H, 8, 16, side; cyl, recon = :dg, lim = :subcell, nmom = 2,
                    fams = [WTN.WTFamily([1, 2])], wfall = 0.1)
        box(x, z) = abs(x - 0.5) < 0.13 && 0.2 < z < 0.45 ? 1.0e-3 : 0.0
        for q in (P.c, P.p); nr_fill!(q, [box, (x, z) -> 1.0e8 * box(x, z)]); end
        tot, mins = nr_run!(P, 240, 0.0025, 2, n -> 0.3)
        @test maximum(abs.(tot .- tot[1])) / tot[1] < 1e-13
        @test minimum(mins) >= 0.0
        for q in (P.p, P.c)
            @test 0 < q.work.dg_fallback[1] < q.work.dg_cells[1]
            nac = (q.op.ib - q.op.ia + 1) ÷ WTN.WT_NQ * (q.g.nz ÷ WTN.WT_NQ)
            @test q.work.dg_cells[1] % (3nac) == 0                  # the active elements only
            fr = [(c - 1) ÷ WTN.WT_NQ + 1 for c in q.face.frozen]
            @test all(iszero, view(q.work.dg_map[1], :, fr))
            # number per mass stays the uniform one
            for i in q.op.ia:q.op.ib, k in 1:q.g.nz
                q.U[1][k, i] > 1e-14 && @test abs(q.U[2][k, i] / q.U[1][k, i] / 1.0e8 - 1) < 1e-9
            end
            # one stage's fluxes: the open face's is the FV ledger where the patch is the donor
            q.face.rin .= 0.0
            WTN._wt_family_fluxes!(q.work, WTN.WTFamily([1, 2]), q.U, q.rd, q.W; dt = 0.00125, open = q.op)
            f = q.face.face
            @test q.work.Fx[1][:, f] == q.work.FxL[1][:, f]
            @test all(k -> q.face.side * q.work.Gx[k, f] > 0 || q.work.Fx[1][k, f] == 0.0, 1:q.g.nz)
        end
    end

    @testset "sedimentation through a nested column" begin
        # rain falling through the parent's and the child's columns next to the interface, no
        # horizontal flow: each nested column falls exactly as the same column of a single grid,
        # and the content plus what fell out is conserved
        fr = blobf(0.5, 0.7, 0.2, 1.0e-3)
        worst = 0.0; mass = 0.0
        for (recon, lim) in NR_SCHEMES
            P = nr_pair(L, H, 8, 12, :left; recon, lim, wfall = 0.4)
            nr_fill!(P.c, [fr]); nr_fill!(P.p, [fr])
            sF = nr_fill!(nr_patch(WTN.WTAxis(0.0, L, 16), WTN.WTAxis(0.0, H, 12), 1,
                                   [WTN.WTFamily([1])]; recon, lim, wfall = 0.4), [fr])
            sC = nr_fill!(nr_patch(WTN.WTAxis(0.0, L, 8), WTN.WTAxis(0.0, H, 12), 1,
                                   [WTN.WTFamily([1])]; recon, lim, wfall = 0.4), [fr])
            tot, _ = nr_run!(P, 30, 0.02, 2, n -> 0.0)
            # the single grids at the child's step (two per parent step) and the parent's
            nr_run_single!(sF, 60, 0.01, n -> 0.0)
            nr_run_single!(sC, 30, 0.02, n -> 0.0)
            for i in P.c.op.ia:P.c.op.ib, k in 1:12
                worst = max(worst, abs(P.c.U[1][k, i] - sF.U[1][k, i]))
            end
            for i in P.p.op.ia:P.p.op.ib, k in 1:12
                worst = max(worst, abs(P.p.U[1][k, i] - sC.U[1][k, i + 9]))   # parent sub-column i is the coarse grid's i - 3 + 12
            end
            mass = max(mass, maximum(abs.(tot .- tot[1])) / tot[1])
        end
        @test worst < 1e-18
        @test mass < 1e-13
    end
end
