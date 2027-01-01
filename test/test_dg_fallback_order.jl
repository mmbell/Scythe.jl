# test_dg_fallback_order.jl -- the DG-P2 element fallback (`dg_limiter = :mood_outflow`, the
# default) must not depend on the order its elements are visited in. The a posteriori sweep
# decides every element's flag from the flags of the PREVIOUS iterate and then applies them, so a
# mirror-symmetric problem stays mirror-symmetric (x-z slice in x and in z, the 3-D box in y, a
# ring grid in z), any visiting order gives the same flags bit for bit, and tiles need no order.
# The guarantees of the fallback are checked beside it: no element left on DG loses more than it
# holds, nothing negative, books closed to rounding. The superseded in-place sweep stays reachable
# (`WT_DG_SWEEP_IN_PLACE[] = true`), which the last testset holds to its recorded bits.

using Test
using Printf
using Random
using Scythe

const WO = Scythe
const WOWV = Vector{Union{Nothing,Matrix{Float64}}}

isdefined(@__MODULE__, :wt_cart_guard) || include("wt_cart_guard.jl")
isdefined(@__MODULE__, :wtt_patch) || include("wt_tile_fixtures.jl")

wo_inplace(f) = (WO.WT_DG_SWEEP_IN_PLACE[] = true; try f() finally WO.WT_DG_SWEEP_IN_PLACE[] = false end)

const WO_LX = 24000.0
const WO_LZ = 12000.0
wo_cloud(kind, s, z; zc = 3500.0) =
    kind === :sharp ? ((abs(s) < 4100 && abs(z - zc) < 1500) ? 1.0e-3 : 0.0) :
                      1.0e-3 * exp(-(s^2 + (z - zc)^2) / 1500.0^2)

# The overturning cell of the kernel study, mirror-symmetric about the middle of the horizontal
# axis `h` to the bit (the right half copied from the left): corner streamfunction (nz+1, nh+1).
function wo_psi(h, az)
    n = h.n; nz = az.n
    P = [4.0 * WO_LX / 2π * sin(2π * (h.xf[f] - WO_LX / 2) / WO_LX) * sin(π * az.xf[k] / WO_LZ)
         for k in 1:nz+1, f in 1:n+1]
    for f in 1:(n÷2), k in 1:nz+1
        P[k, n+2-f] = -P[k, f]
    end
    P[:, n÷2+1] .= 0.0; P[1, :] .= 0.0; P[end, :] .= 0.0; P[:, 1] .= 0.0; P[:, end] .= 0.0
    return P
end

# n steps of a two-moment family (lead mass, number) on the slice (`dir = :x`) or on the box with
# the overturning in x or in y, uniform across it. Returns (U, work, relative mass change, min)
function wo_run(kind; dir = :x, box = false, n = 150, dt = 5.0, sed = false, limiter = :mood_outflow)
    ah = WO.WTAxis(0.0, WO_LX, 24; periodic = true); az = WO.WTAxis(0.0, WO_LZ, 24)
    at = WO.WTAxis(0.0, 2000.0, 2; periodic = true)
    g = !box ? WO.WTGrid(ah, az) : dir === :x ? WO.WTGrid(ah, at, az) : WO.WTGrid(at, ah, az)
    P = wo_psi(ah, az)
    Gx = zeros(g.nz, WO._wt_nfx(g)); Gz = zeros(g.nz + 1, g.ncol)
    Gy = box ? zeros(g.nz, WO._wt_nfy(g)) : zeros(0, 0)
    along(f, k) = -(P[k+1, f] - P[k, f]) / az.h[k]
    if dir === :x
        for f in 1:g.nx+1, j in 1:g.ny, k in 1:g.nz
            Gx[k, WO._wt_fx(g, f, j)] = along(f, k)
        end
    else
        for i in 1:g.nx, f in 1:g.ny+1, k in 1:g.nz
            Gy[k, WO._wt_fy(g, i, f)] = along(f, k)
        end
    end
    u = zeros(g.nz, g.ncol)
    nh = ah.n
    for c in 1:g.ncol
        i, j = WO._wt_ij(g, c)
        p = dir === :x ? i : j
        for k in 1:g.nz+1
            Gz[k, c] = (P[k, p+1] - P[k, p]) / ah.h[p]
        end
        q = min(p, nh + 1 - p)                 # the mirror pair takes one value
        for k in 1:g.nz
            u[k, c] = wo_cloud(kind, ah.xg[q] - WO_LX / 2, az.xg[k])
        end
    end
    w = WO.WTWork(g, 2, [WO.WTFamily([1, 2])]; reconstruction = :dg, ratio_reconstruction = :limited,
                  dg_limiter = limiter)
    rd = ones(g.nz, g.ncol)
    box ? WO.wt_set_fluxes!(w, Gx, Gy, Gz, rd) : WO.wt_set_fluxes!(w, Gx, Gz, rd)
    U = [copy(u), u .* 1.0e7]
    W = sed ? WOWV([fill(5.0, g.nz, g.ncol), fill(3.0, g.nz, g.ncol)]) : WOWV([nothing, nothing])
    m0 = WO.wt_total(U[1], g); mn = 0.0
    for s in 1:n
        WO.wt_ssprk3!(U, w, W, dt)
        mn = min(mn, minimum(U[1]), minimum(U[2]))
        copyto!(w.rhod_a, w.rhod_end)
    end
    return U, w, WO.wt_total(U[1], g) / m0 - 1, mn
end

# max |q(s) - q(-s)| / max q across the middle of the horizontal axis
function wo_asym(q, g, dir)
    a = 0.0
    for c in 1:g.ncol, k in 1:g.nz
        i, j = WO._wt_ij(g, c)
        c2 = dir === :x ? WO._wt_c(g, g.nx + 1 - i, j) : WO._wt_c(g, i, g.ny + 1 - j)
        a = max(a, abs(q[k, c] - q[k, c2]))
    end
    return a / maximum(q)
end

# random sub-cell fluxes and contents (holes included) in one stage of the slice or the box: the
# flags of the sweep are exercised far harder than by a flow
function wo_random_stage(rng; box = false, cyl = false)
    az = WO.WTAxis(0.0, 6000.0, 8)
    ax = cyl ? WO.WTAxis(0.0, 9000.0, 9; cylindrical = true) : WO.WTAxis(0.0, 9000.0, 9; periodic = true)
    g = box ? WO.WTGrid(ax, WO.WTAxis(0.0, 4000.0, 4; periodic = true), az) : WO.WTGrid(ax, az)
    w = WO.WTWork(g, 2, [WO.WTFamily([1, 2])]; reconstruction = :dg, ratio_reconstruction = :limited,
                  dg_limiter = :mood_outflow)
    ψ = 6.0e3 .* randn(rng, g.nz + 1, g.nx + 1)      # corner values: divergence-free by construction
    ψ[1, :] .= 0.0; ψ[end, :] .= 0.0; ψ[:, 1] .= 0.0; ψ[:, end] .= 0.0
    Gx = zeros(g.nz, WO._wt_nfx(g)); Gz = zeros(g.nz + 1, g.ncol)
    for f in 1:g.nx+1, j in 1:g.ny, k in 1:g.nz
        Gx[k, WO._wt_fx(g, f, j)] = -(ψ[k+1, f] - ψ[k, f]) / az.h[k]
    end
    for c in 1:g.ncol, k in 1:g.nz+1
        i = WO._wt_ij(g, c)[1]
        Gz[k, c] = (ψ[k, i+1] - ψ[k, i]) / ax.v[i]
    end
    rd = ones(g.nz, g.ncol)
    box ? WO.wt_set_fluxes!(w, Gx, zeros(g.nz, WO._wt_nfy(g)), Gz, rd) : WO.wt_set_fluxes!(w, Gx, Gz, rd)
    u = [rand(rng) < 0.4 ? 0.0 : 1.0e-3 * rand(rng)^3 for k in 1:g.nz, c in 1:g.ncol]
    U = [u, u .* 1.0e7 .* (1 .+ rand(rng, g.nz, g.ncol))]
    W = WOWV([fill(4.0, g.nz, g.ncol), fill(2.0, g.nz, g.ncol)])
    copyto!(w.rhod_end, rd)                          # divergence-free: ρ_d does not change
    c1 = WO.wt_courant(w, W, 1.0)
    return g, w, U, W, 0.45 / c1
end

# The ledgers before the sweep: the family's FV and DG fluxes unblended, flags all 1.
function wo_presweep!(w, fam, U, W, dt)
    l = fam.moments[1]
    WO._wt_dg_pre!(w, U, w.rhod_a, W, false)
    @assert all(==(1.0), w.theta[l])
    return w.theta[l]
end

@testset "the DG fallback does not depend on the element order" begin
    fam = WO.WTFamily([1, 2])

    @testset "mirror symmetry, $(box ? "box" : "slice") in $(dir), $(kind), $(sed ? "falling" : "suspended")" for
            (box, dir, n) in ((false, :x, 150), (true, :x, 40), (true, :y, 40)),
            kind in (:sharp, :smooth), sed in (false, true)
        U, w, dm, mn = wo_run(kind; dir, box, n, sed)
        a = wo_asym(U[1], w.grid, dir); an = wo_asym(U[2], w.grid, dir)
        @printf("  %-5s %s %-6s sed %-5s: asymmetry mass %.1e number %.1e, mass change %.1e, min %.1e, fallback %d/%d\n",
                box ? "box" : "slice", dir, kind, sed, a, an, dm, mn, w.dg_fallback[1], w.dg_cells[1])
        @test a < 1.0e-12
        @test an < 1.0e-12
        @test w.dg_fallback[1] > 0              # the fallback acted: the test is not vacuous
        sed || @test abs(dm) < 1.0e-12
        @test mn >= 0.0
    end

    @testset "any visiting order gives the same flags, bit for bit ($(tag))" for
            (tag, kw) in (("slice", (;)), ("axisymmetric", (; cyl = true)), ("box", (; box = true)))
        rng = MersenneTwister(20261224)
        nfall = 0; nsweep = 0; norder = 0
        for trial in 1:20
            g, w, U, W, dt = wo_random_stage(rng; kw...)
            ncx = g.nx ÷ WO.WT_NQ
            flags = map((collect(1:ncx), collect(ncx:-1:1), randperm(rng, ncx), randperm(rng, ncx))) do ord
                wo_presweep!(w, fam, U, W, dt)
                ns = WO._wt_dg_fixed_point!(w, fam, U, dt, ord)
                @test ns <= length(w.theta[1]) + 1       # each sweep but the last drops a flag
                nsweep = max(nsweep, ns)
                copy(w.theta[1])
            end
            @test all(==(flags[1]), flags)
            nfall += count(==(0.0), flags[1])
            # the in-place sweep's answer does depend on the order (what this replaces)
            old = wo_inplace() do
                map((1:ncx, ncx:-1:1)) do ord
                    wo_presweep!(w, fam, U, W, dt)
                    WO._wt_dg_fixed_point!(w, fam, U, dt, ord)
                    copy(w.theta[1])
                end
            end
            norder += old[1] != old[2]
        end
        @printf("  %-12s: %d elements fell, at most %d sweeps; in-place flags order-dependent in %d of 20\n",
                tag, nfall, nsweep, norder)
        @test nfall > 0
    end

    @testset "the fixed point keeps the outflow bound ($(tag))" for
            (tag, kw) in (("slice", (;)), ("axisymmetric", (; cyl = true)), ("box", (; box = true)))
        rng = MersenneTwister(7)
        dmax = 0.0; mn = 0.0
        for trial in 1:20
            g, w, U, W, dt = wo_random_stage(rng; kw...)
            wo_presweep!(w, fam, U, W, dt)
            WO._wt_dg_fixed_point!(w, fam, U, dt, 1:(g.nx÷WO.WT_NQ))
            th = copy(w.theta[1])
            @test WO._wt_dg_sweep!(w, fam, U, dt, 1:(g.nx÷WO.WT_NQ), w.thetan[1]) == false
            @test w.theta[1] == th                       # a fixed point: one more sweep changes nothing
            # a full step: books and signs
            wv(x) = sum(g.ax.v[WO._wt_ij(g, c)[1]] * (g.threeD ? g.ay.v[WO._wt_ij(g, c)[2]] : 1.0) * x(c) for c in 1:g.ncol)
            m0 = wv(c -> sum(g.az.h .* U[1][:, c]))
            WO.wt_ssprk3!(U, w, W, dt)
            m1 = wv(c -> sum(g.az.h .* U[1][:, c])) + dt * wv(c -> w.Fsed[1][1, c])
            dmax = max(dmax, abs(m1 / m0 - 1)); mn = min(mn, minimum(U[1]), minimum(U[2]))
        end
        @printf("  %-12s: budget %.1e, min %.1e over 20 random steps\n", tag, dmax, mn)
        @test dmax < 1.0e-13
        @test mn >= 0.0
    end

    @testset "ring grid: the column's fallback has no up/down order" begin
        nr = 6; N = [4 + 4i for i in 1:nr]
        g = WO.WTRingGrid(12.0e3, nr ÷ WO.WT_NQ, N, [π / N[i] * (i - 1) for i in 1:nr], WO.WTAxis(0.0, 9.0e3, 9))
        nz, nc = g.nz, g.ncol
        w = WO.WTRingWork(g, 2, [WO.WTFamily([1, 2])]; reconstruction = :dg, dg_limiter = :mood_outflow)
        rng = MersenneTwister(3)
        nfall = 0; ndiff = 0
        for trial in 1:20
            # a random stage and its reflection in height: contents and fluxes turned over
            u = [rand(rng) < 0.4 ? 0.0 : 1.0e-3 * rand(rng)^3 for k in 1:nz, c in 1:nc]
            FL = [k in (1, nz + 1) ? 0.0 : 1.0e-2 * randn(rng) for k in 1:nz+1, c in 1:nc]
            FH = FL .+ [k in (1, nz + 1) ? 0.0 : 1.0e-2 * randn(rng) for k in 1:nz+1, c in 1:nc]
            fill!(w.Fs[1], 0.0); fill!(w.Fs[2], 0.0); fill!(w.Fr[1], 0.0); fill!(w.Fl[1], 0.0)
            hs = [0.5 * (g.az.h[k] + g.az.h[nz+1-k]) for k in 1:nz]      # widths equal to the bit
            @test hs ≈ g.az.h
            copyto!(g.az.h, hs)
            go(u, L, H) = begin
                copyto!(w.FzL[1], L); copyto!(w.Fz[1], H)
                WO._wtr_ph_net!(w, 1, nc, [u, u .* 1.0e7], 8.0)
                copy(w.theta[1]), copy(w.net[1])
            end
            rv(A) = reverse(A; dims = 1)
            a, na = go(u, FL, FH)
            b, nb = go(rv(u), .-rv(FL), .-rv(FH))
            @test rv(b) == a
            @test rv(nb) == na
            nfall += count(==(0.0), a)
            olda, oldb = wo_inplace(() -> (go(u, FL, FH)[1], go(rv(u), .-rv(FL), .-rv(FH))[1]))
            ndiff += rv(oldb) != olda
        end
        @printf("  ring: %d elements fell; the in-place sweep's flags differ in %d of 20 reflections\n", nfall, ndiff)
        @test nfall > 0
    end

    @testset "tiles: any split is the patch, bit for bit ($(box ? "box" : "slice"), $(periodic ? "periodic" : "walls"))" for
            box in (false, true), periodic in (true, false), inplace in (false, true)
        body() = for cells in ([12], [6, 6], [4, 3, 5], [3, 3, 3, 3])
            p = wtt_patch(; threeD = box, periodic, recon = :dg)
            ts, Us, Ws = wtt_tiles(p, cells)
            Ug = [copy(u) for u in p.U]
            for n in 1:3
                WO.wt_ssprk3!(Ug, p.w, p.W, p.dt)
                WO.wt_tiles_ssprk3!(ts, Us, Ws, p.dt)
            end
            @test all(all(wtt_own_equal(Us[t][k], Ug[k], m) for k in eachindex(Ug))
                      for (t, m) in enumerate(ts.maps))
            @test sum(w.dg_fallback[1] for w in ts.works) == p.w.dg_fallback[1] > 0
        end
        inplace ? wo_inplace(body) : body()
    end

    @testset "threads: the family-parallel stage is the serial one" begin
        out = map((false, true)) do threaded
            p = wtt_patch(; threeD = false, periodic = true, recon = :dg)
            U = [copy(u) for u in p.U]
            for n in 1:5
                WO.wt_ssprk3!(U, p.w, p.W, p.dt; threaded)
            end
            (U, copy(p.w.dg_fallback))
        end
        @test out[1] == out[2]
    end

    @testset "the in-place sweep behind its switch is the kernel of 776fc1a" begin
        @test WO.WT_DG_SWEEP_IN_PLACE[] == false
        @test wo_inplace(() -> wt_cart_guard(:mood_outflow)) === 0x347a66e2aa29eb4c
        for (kind, lo) in ((:sharp, 1.0e-4), (:smooth, 1.0e-7))
            U, w, _, _ = wo_inplace(() -> wo_run(kind))
            @test wo_asym(U[1], w.grid, :x) > lo       # the defect it carries
        end
    end
end
