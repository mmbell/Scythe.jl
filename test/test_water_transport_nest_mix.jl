# test_water_transport_nest_mix.jl -- horizontal water mixing across a nest interface at the kernel
# level (src/water_transport_nest_mix.jl): a cut pair with the register's schedule (the parent
# first, its loss delivered over the same window; the child's over the parent's next step), no
# model. The advective half of the register is test_water_transport_nest_register.jl.

using Test
using Scythe
using Random

const WTX = Scythe

xm_blob(x0, z0, R, amp) = (x, z) -> (d = hypot(x - x0, z - z0); d < R ? amp * cos(π * d / (2R))^2 : 0.0)

# sub-cell means (3x3 Gauss on each sub-cell; r-weighted on the cylinder)
function xm_means(g, f)
    e = (0.5 - sqrt(15.0) / 10, 0.5, 0.5 + sqrt(15.0) / 10); o = (5 / 18, 8 / 18, 5 / 18)
    u = zeros(g.nz, g.nx)
    for i in 1:g.nx, k in 1:g.nz
        s = 0.0; w = 0.0
        for p in 1:3, q in 1:3
            x = g.ax.xf[i] + e[p] * g.ax.h[i]; z = g.az.xf[k] + e[q] * g.az.h[k]
            ww = o[p] * o[q] * (g.ax.cylindrical ? x : 1.0)
            s += ww * f(x, z); w += ww
        end
        u[k, i] = s / w
    end
    return u
end

struct XMPatch
    g::WTX.WTGrid
    work::WTX.WTWork
    hd::WTX.WTHDiff
    U::Vector{Matrix{Float64}}
    rd::Matrix{Float64}
    W::Vector{Union{Nothing,Matrix{Float64}}}
    op::Union{Nothing,WTX.WTOpen}
    face::Union{Nothing,WTX.WTOpenFace}
    mix::Vector{WTX.WTNestMix}
    tag::Symbol
end

function xm_patch(ax, az, nmom, tag; side = nothing, free = false, oth = nothing, co = 0)
    g = WTX.WTGrid(ax, az)
    work = WTX.WTWork(g, nmom, [WTX.WTFamily(collect(1:nmom))]; reconstruction = :dg,
                      ratio_reconstruction = :limited)
    op = nothing; face = nothing; mix = WTX.WTNestMix[]
    if side !== nothing
        face = WTX.WTOpenFace(g, nmom, side, 3; free)
        op = WTX.wt_open_check(g, WTX.WTOpen(side === :left ? 4 : 1, side === :left ? g.nx : g.nx - 3,
                                             [face]), nmom)
        push!(mix, WTX.WTNestMix(face, ax, oth, co, nmom))
    end
    return XMPatch(g, work, WTX.WTHDiff(g, nmom), [zeros(g.nz, g.nx) for _ in 1:nmom],
                   ones(g.nz, g.nx), Union{Nothing,Matrix{Float64}}[nothing for _ in 1:nmom],
                   op, face, mix, tag)
end

# the child on the `side` half of [0, 1] at `ratio` times the parent's ncC cells
function xm_pair(ncC, ncz, side; cyl = false, ratio = 2, nmom = 1)
    dC = 1.0 / ncC; dF = dC / ratio; h = ncC ÷ 2
    az = WTX.WTAxis(0.0, 1.0, ncz)
    A(a, b, n) = WTX.WTAxis(a, b, n; cylindrical = cyl)
    if side === :left
        axc = A(0.0, 0.5 + dF, h * ratio + 1); axp = A(0.5 - dC, 1.0, h + 1)
        ec = axc.n - 3; ep = 4; padj = 4:6; adj1 = 1
        c = xm_patch(axc, az, nmom, :c; side = :right, oth = axp, co = ep)
        p = xm_patch(axp, az, nmom, :p; side = :left, free = true, oth = axc, co = ec)
    else
        axc = A(0.5 - dF, 1.0, h * ratio + 1); axp = A(0.0, 0.5 + dC, h + 1)
        ec = 4; ep = axp.n - 3; padj = (axp.n - 5):(axp.n - 3); adj1 = 3
        c = xm_patch(axc, az, nmom, :c; side = :left, oth = axp, co = ep)
        p = xm_patch(axp, az, nmom, :p; side = :right, free = true, oth = axc, co = ec)
    end
    ovr = WTX.wt_overlap(axc, c.op.ia:c.op.ib, axp, collect(p.face.frozen))
    ovg = WTX.wt_overlap(axp, padj, axc, collect(c.face.frozen); local_src = true)
    return (; c, p, ovr, ovg, padj, adj1, ec, ep)
end
xm_single(nc, ncz; cyl = false) =
    xm_patch(WTX.WTAxis(0.0, 1.0, nc; cylindrical = cyl), WTX.WTAxis(0.0, 1.0, ncz), 1, :s)

xm_fill!(q, f) = (foreach(u -> u .= xm_means(q.g, f), q.U); q)
xm_K(q, K, n) = [K(q.g.ax.xg[i], q.g.az.xg[k], n, q.tag) for k in 1:q.g.nz, i in 1:q.g.nx]
xm_act(q) = q.op === nothing ? (1:q.g.nx) : (q.op.ia:q.op.ib)
xm_content(q) = WTX.wt_total_active(q.U[1], q.g, first(xm_act(q)), last(xm_act(q)))

# the register's advection of one step on an overturning cell (amplitude 0: none)
function xm_advect!(q, dt, a)
    a == 0.0 && return
    g = q.g
    for f in 1:(g.nx + 1), k in 1:g.nz
        x = g.ax.xf[f]; s = g.ax.cylindrical ? sin(π * x)^2 / π : sin(π * x)
        q.work.Gx0[k, f] = a * s * (sin(π * g.az.xf[k+1]) - sin(π * g.az.xf[k])) / g.az.h[k]
    end
    WTX.wt_mass_closure!(q.work, q.rd, q.rd, dt; open = q.op)
    WTX.wt_ssprk3!(q.U, q.work, q.W, dt; open = q.op)
end

function xm_run!(P, nst, dt, nsub, K; amp = 0.0, prime = nothing)
    c, p = P.c, P.p; xc = only(c.mix); xp = only(p.mix)
    nz = c.g.nz; nm = length(c.U); hz = c.g.az.h
    blk = zeros(nz, 3, nm + 1); blk0 = similar(blk); scr = similar(blk); coll = similar(blk)
    ma = zeros(nz, nm); mx = zeros(nz, nm)
    Kc = xm_K(c, K, 0)[:, P.ec]
    WTX.wt_nest_restrict!(coll, c.U, c.rd, P.ovr); WTX.wt_nest_pack!(blk, p.U, p.rd, P.padj)
    transit() = sum(hz[k] * (ma[k, 1] + mx[k, 1]) for k in 1:nz)
    if prime !== nothing          # the advective register primed for a steady flow
        xm_advect!(p, dt, amp)
        foreach((u, v) -> u .= v, p.U, prime)
        for m in 1:nm, k in 1:nz
            ma[k, m] = dt * max(-(p.face.side * p.face.G[k]), 0.0) * prime[m]
        end
    end
    tot0 = xm_content(c) + xm_content(p) + transit()
    mass = 0.0; neg = 0; nmax = 0; crossed = 0.0
    for n in 1:nst
        WTX.wt_nest_unpack!(p.U, p.rd, collect(p.face.frozen), coll)
        p.face.rin .= ma ./ dt; xp.rin .= mx ./ dt
        WTX.wt_open_reset!(p.face); WTX.wt_nest_mix_reset!(xp)
        for m in 1:nm
            xp.other[:, m] .= view(c.U[m], :, P.ec)
        end
        xm_advect!(p, dt, amp)
        KP = xm_K(p, K, n)
        WTX.wt_nest_mix_conductance!(xp, KP[:, P.ep], Kc)
        nmax = max(nmax, WTX.wt_horizontal_diffusion_open!(p.U, p.hd, KP, dt, p.op, p.mix))
        blk0 .= blk; WTX.wt_nest_pack!(blk, p.U, p.rd, P.padj)
        c.face.G .= p.face.G; c.face.rin .= p.face.mout ./ dt
        xc.C .= xp.C; xc.rin .= xp.mout ./ dt
        WTX.wt_open_reset!(c.face); WTX.wt_nest_mix_reset!(xc)
        for j in 1:nsub
            WTX.wt_nest_ghost!(c.U, c.rd, blk0, blk, (j - 1) / nsub, P.ovg, scr)
            for m in 1:nm
                xc.other[:, m] .= view(scr, :, P.adj1, m)
            end
            xm_advect!(c, dt / nsub, amp)
            KC = xm_K(c, K, n); Kc = KC[:, P.ec]
            nmax = max(nmax, WTX.wt_horizontal_diffusion_open!(c.U, c.hd, KC, dt / nsub, c.op, c.mix))
        end
        ma .= c.face.mout; mx .= xc.mout
        WTX.wt_nest_restrict!(coll, c.U, c.rd, P.ovr)
        crossed += sum(hz[k] * (xp.mout[k, 1] + xc.mout[k, 1]) for k in 1:nz)
        mass = max(mass, abs(xm_content(c) + xm_content(p) + transit() - tot0) / tot0)
        neg += sum(count(<(0.0), view(q.U[m], :, xm_act(q))) for q in (c, p), m in 1:nm)
    end
    return (; mass, neg, nmax, crossed)
end
xm_runsingle!(q, nst, dt, K) =
    for n in 1:nst
        WTX.wt_horizontal_diffusion!(q.U, q.hd, xm_K(q, K, n), dt)
    end

# relative L1 of the patches' active columns against a finer single patch
function xm_l1(qs, ref)
    s = 0.0; t = 0.0
    for q in qs
        ov = WTX.wt_overlap(ref.g.ax, 1:ref.g.nx, q.g.ax, collect(xm_act(q)))
        o = zeros(q.g.nz, length(xm_act(q))); WTX.wt_remap!(o, ref.U[1], ov)
        for (j, i) in enumerate(xm_act(q)), k in 1:q.g.nz
            v = q.g.ax.v[i] * q.g.az.h[k]
            s += v * abs(q.U[1][k, i] - o[k, j]); t += v * abs(o[k, j])
        end
    end
    return s / t
end

@testset "horizontal water mixing across a nest interface (kernel)" begin

    @testset "face conductance: the single patch's at 1:1, series resistance at K ~ dx^2" begin
        for cyl in (false, true), side in (:left, :right)
            P = xm_pair(8, 2, side; cyl, ratio = 1)
            s = xm_single(8, 2; cyl)
            K(x, z, n, tag) = 1.0 + 0.7 * sin(9x)
            WTX.wt_horizontal_diffusion_bound(s.hd, xm_K(s, K, 0), 1.0)
            x = only(P.p.mix)
            WTX.wt_nest_mix_conductance!(x, xm_K(P.p, K, 0)[:, P.ep], xm_K(P.c, K, 0)[:, P.ec])
            @test maximum(abs.(x.C .- s.hd.Cx[:, 13])) <= 1e-13 * maximum(x.C)
            # the parent's and the child's conductance factor are the same face's
            @test x.ad ≈ only(P.c.mix).ad rtol = 1e-14
        end
        # K_P = r^2 K_C across a slice face: the linear value IS the flux-continuous one
        for r in (1, 2, 3, 5)
            P = xm_pair(8, 1, :left; ratio = r); x = only(P.p.mix)
            WTX.wt_nest_mix_conductance!(x, fill(Float64(r^2), 3), ones(3))
            dP = P.p.g.ax.h[P.ep]; dC = P.c.g.ax.h[P.ec]
            @test x.C[1] / x.ad ≈ (dP + dC) / (dP / r^2 + dC) rtol = 1e-12
        end
        P = xm_pair(8, 1, :left)
        @test_throws ErrorException WTX.wt_nest_mix_conductance!(only(P.p.mix), fill(-1.0, 3), ones(3))
        # the two sub-cells must meet at the interface
        @test_throws ErrorException WTX.WTNestMix(P.p.face, P.p.g.ax, P.c.g.ax, P.ec - 1, 1)
    end

    @testset "a uniform state stays uniform (K varying in space and time, flow on)" begin
        for cyl in (false, true), side in (:left, :right), r in (1, 2, 3)
            P = xm_pair(8, 4, side; cyl, ratio = r, nmom = 2)
            v = (1.0e-3, 2.0e5)
            foreach(q -> foreach((u, w) -> u .= w, q.U, v), (P.c, P.p))
            R = xm_run!(P, 30, 0.01, r, (x, z, n, s) -> 2e-2 * (1 + 0.9 * sin(7x + 5z + 2.1n));
                        amp = 0.2, prime = v)
            d = maximum(maximum(abs.(view(q.U[m], :, xm_act(q)) ./ v[m] .- 1)) for q in (P.c, P.p), m in 1:2)
            @test d < 1e-13
            @test R.mass < 1e-13 && R.neg == 0
        end
    end

    @testset "a blob over the interface: conserved, non-negative, between the single grids" begin
        f = xm_blob(0.55, 0.45, 0.2, 1.0e-3); K(x, z, n, s) = 5e-3
        for cyl in (false, true), side in (:left, :right)
            ref = xm_fill!(xm_single(64, 4; cyl), f); xm_runsingle!(ref, 200, 0.0025, K)
            co = xm_fill!(xm_single(8, 4; cyl), f); xm_runsingle!(co, 50, 0.01, K)
            ec = xm_l1((co,), ref)
            for r in (1, 2)
                P = xm_pair(8, 4, side; cyl, ratio = r); xm_fill!(P.c, f); xm_fill!(P.p, f)
                R = xm_run!(P, 50, 0.01, r, K)
                e = xm_l1((P.p, P.c), ref)
                println("  nest mixing blob cyl=$(cyl) child $(side) $(r):1: L1 pair $(round(e; sigdigits = 4)), " *
                        "single coarse $(round(ec; sigdigits = 4)), mass $(R.mass)")
                @test R.mass < 1e-13 && R.neg == 0
                @test R.crossed > 0.0
                @test e <= 1.1 * ec
            end
        end
    end

    @testset "random data with zeros, large K, flow on: no negative, conserved" begin
        neg = 0; mass = 0.0; nmax = 0
        for tr in 1:30, side in (:left, :right)
            Random.seed!(tr); r = 1 + tr % 3
            P = xm_pair(4, 3, side; cyl = isodd(tr), ratio = r, nmom = 2)
            foreach(q -> foreach(u -> u .= max.(randn(size(u)), 0.0), q.U), (P.c, P.p))
            R = xm_run!(P, 20, 0.02, r, (x, z, n, s) -> 0.1 * (s === :p ? 4 : 1) * (1 + sin(37x + 11z + 3n));
                        amp = 0.2)
            neg += R.neg; mass = max(mass, R.mass); nmax = max(nmax, R.nmax)
        end
        @test neg == 0
        @test mass < 1e-13
        @test nmax > 1                    # the bound's internal applications were exercised
    end

    @testset "the loss is this side's own; a delivery arrives with K = 0; frozen columns untouched" begin
        P = xm_pair(8, 2, :left); p = P.p; x = only(p.mix); c = p.face.cell
        u = p.U[1]; u .= 1.0; u[:, p.face.frozen] .= 7.0
        x.C .= 1.0; x.other .= 2.0
        K0 = zeros(size(u))
        WTX.wt_horizontal_diffusion_open!(p.U, p.hd, K0, 1e-3, p.op, p.mix)
        @test all(iszero, x.mout) && all(==(1.0), view(u, :, xm_act(p)))   # the poorer side books nothing
        x.other .= -5.0                    # a carried negative on the other side takes at most C u
        WTX.wt_horizontal_diffusion_open!(p.U, p.hd, K0, 1e-3, p.op, p.mix)
        @test all(x.mout .≈ 1e-3)
        u .= -1.0; WTX.wt_nest_mix_reset!(x)
        WTX.wt_horizontal_diffusion_open!(p.U, p.hd, K0, 1e-3, p.op, p.mix)
        @test all(iszero, x.mout)          # a hole loses nothing more
        u .= 1.0; u[:, p.face.frozen] .= 7.0; x.C .= 0.0; x.rin .= 3.0
        WTX.wt_horizontal_diffusion_open!(p.U, p.hd, K0, 1e-3, p.op, p.mix)
        @test all(view(u, :, c) .≈ 1.0 + 3e-3 / p.g.ax.v[c])
        @test all(x.min .≈ 3e-3)
        @test all(==(7.0), view(u, :, p.face.frozen))
        # threaded == serial, bitwise
        A = xm_pair(8, 4, :right; nmom = 2).p; B = xm_pair(8, 4, :right; nmom = 2).p
        Random.seed!(3)
        for m in 1:2
            A.U[m] .= rand.(); B.U[m] .= A.U[m]
        end
        for q in (A, B)
            only(q.mix).C .= 0.3; only(q.mix).other .= 0.4; only(q.mix).rin .= 0.1
        end
        B.hd.nchunk[] = 3
        KK = fill(0.02, size(A.U[1]))
        WTX.wt_horizontal_diffusion_open!(A.U, A.hd, KK, 0.01, A.op, A.mix)
        WTX.wt_horizontal_diffusion_open!(B.U, B.hd, KK, 0.01, B.op, B.mix; threaded = true)
        @test A.U == B.U && only(A.mix).mout == only(B.mix).mout
    end
end
