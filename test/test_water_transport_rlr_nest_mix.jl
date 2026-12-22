# test_water_transport_rlr_nest_mix.jl -- horizontal water mixing across a junction of two ring
# patches at the kernel level (src/water_transport_rlr_nest_mix.jl): the diffusive exchange per mortar
# segment, with variant L's midpoint values and its M-matrix check at the open segments, on chains of
# cut ring patches with the nested driver's schedule (rlr_nest_ring_helpers.jl), no model. The slice's
# and the axisymmetric cylinder's exchange is test_water_transport_nest_mix.jl's.

using Test
using Printf
using Random
using Scythe

isdefined(@__MODULE__, :rg_chain) || include("rlr_nest_ring_helpers.jl")

# the diffusive exchange on a chain of ring patches (`rg_chain`): the driver's schedule, one patch the
# child of the next. `K(r, λ, z, t, i)` the diffusivity of patch i at time t
mutable struct RXMix
    hd::WG.WTRingHDiff
    mixes::Vector{WG.WTRingNestMix}
    inner::Union{Nothing,WG.WTRingNestMix}             # the exchange with its child, with its parent
    outer::Union{Nothing,WG.WTRingNestMix}
    K::Matrix{Float64}
    pend::Array{Float64,3}                             # the child's loss in flight to this patch
    uc::Array{Float64,3}                               # the child's end ring, its K and weights, as received
    Kc::Union{Nothing,Matrix{Float64}}
    wc::Matrix{Float64}
end
rx_ring(p, i) = (p.g.off[i]+1):(p.g.off[i]+p.g.N[i])
function rx_mix(P; mixing = :linear)
    nm = length(first(P).U)
    return map(eachindex(P)) do i
        p = P[i]; g = p.g; e3 = zeros(0, 0, 0)
        length(P) == 1 && return RXMix(WG.WTRingHDiff(g, nm; mixing), WG.WTRingNestMix[], nothing, nothing,
                                       zeros(g.nz, g.ncol), e3, e3, nothing, zeros(0, 0))
        mk(o, q, row) = WG.WTRingNestMix(g, o, q.g.ar.v[row], q.g.ar.xg[row], nm; mixing)
        inner = p.inner === nothing ? nothing : mk(p.inner, P[i-1], P[i-1].op.ib)
        outer = p.outer === nothing ? nothing : mk(p.outer, P[i+1], P[i+1].op.ia)
        mixes = WG.WTRingNestMix[x for x in (inner, outer) if x !== nothing]
        hd = WG.wt_ring_nest_hdiff(g, nm, p.op, mixes; mixing)
        pend = inner === nothing ? e3 : zeros(size(inner.mout))
        uc = inner === nothing ? e3 : zeros(g.nz, P[i-1].g.N[P[i-1].op.ib], nm)
        return RXMix(hd, mixes, inner, outer, zeros(g.nz, g.ncol), pend, uc, nothing,
                     inner === nothing ? zeros(0, 0) : zeros(size(inner.C)))
    end
end
function rx_send_up!(P, X, i)                          # child i's end ring, weights and K to its parent
    c = P[i]; x = X[i+1]; cols = rx_ring(c, c.op.ib)
    for m in eachindex(c.U); x.uc[:, :, m] .= view(c.U[m], :, cols); end
    WG.wt_ring_nest_mix_weights!(x.wc, X[i].hd, X[i].outer)
end
function rx_start!(P, X)
    rg_exchange!(P)
    for i in 1:(length(P)-1); rx_send_up!(P, X, i); end
end
const RX_ADV = Ref(0.0)                                # amplitude of the advecting flow (0: none)
function rx_step!(p, x, dt, K, t, i; threaded = false)
    for c in 1:p.g.ncol, k in 1:p.g.nz; x.K[k, c] = K(p.g.ar.xg[p.g.row[c]], p.g.lam[c], p.g.az.xg[k], t, i); end
    p.op === nothing && return WG.wt_horizontal_diffusion!(p.U, x.hd, x.K, dt; threaded)
    return WG.wt_horizontal_diffusion_open!(p.U, x.hd, x.K, dt, p.op, x.mixes; threaded)
end
function rx_advect!(p, dt)
    a = RX_ADV[]; a == 0.0 && return
    p.work.Gr0 .= a .* p.Gu; p.work.Gl0 .= a .* p.Gv
    WG.wt_mass_closure!(p.work, p.rd, p.rd, dt; open = p.op)
    WG.wt_ssprk3!(p.U, p.work, RGNONE(length(p.U)), dt; open = p.op)
end
function rx_advance!(P, X, i, dt, nsub, K, t; threaded = false, nmax = Ref(0))
    p = P[i]; x = X[i]
    if x.inner !== nothing
        WG.wt_nest_unpack!(p.U, p.rd, p.ovr.dst, p.coll); WG.wt_ring_fill_frozen!(p.U, p.rd, p.g, p.op)
        p.inner.rin .= p.transit ./ dt; WG.wt_open_reset!(p.inner)
        x.inner.rin .= x.pend ./ dt; WG.wt_nest_mix_reset!(x.inner)
        x.inner.ow .= x.wc; WG.wt_ring_nest_mix_other!(x.inner, x.uc)
    end
    rx_advect!(p, dt)
    if x.inner !== nothing
        for c in 1:p.g.ncol, k in 1:p.g.nz; x.K[k, c] = K(p.g.ar.xg[p.g.row[c]], p.g.lam[c], p.g.az.xg[k], t, i); end
        WG.wt_nest_mix_conductance!(x.inner, x.K, x.Kc)
    end
    nmax[] = max(nmax[], rx_step!(p, x, dt, K, t, i; threaded))
    i == 1 && return
    c = P[i-1]; y = X[i-1]
    p.blk0 .= p.blk; WG.wt_nest_pack!(p.blk, p.U, p.rd, p.pack)
    c.outer.G .= p.inner.G; c.outer.rin .= p.inner.mout ./ dt; WG.wt_open_reset!(c.outer)
    y.outer.C .= x.inner.C; y.outer.rin .= x.inner.mout ./ dt; WG.wt_nest_mix_reset!(y.outer)
    WG.wt_ring_nest_mix_weights!(y.outer.ow, x.hd, x.inner)
    for j in 1:nsub
        WG.wt_nest_ghost!(c.U, c.rd, p.blk0, p.blk, (j - 1) / nsub, p.ovg, p.scr)
        WG.wt_ring_fill_frozen!(c.U, c.rd, c.g, c.op)
        WG.wt_ring_nest_mix_other!(y.outer, p.scr)
        rx_advance!(P, X, i - 1, dt / nsub, nsub, K, t + (j - 1) / nsub; threaded, nmax)
    end
    p.transit .= c.outer.mout; x.pend .= y.outer.mout
    WG.wt_nest_restrict!(p.coll, c.U, c.rd, p.ovr)
    rx_send_up!(P, X, i - 1); x.Kc = y.K[:, rx_ring(c, c.op.ib)]
    return
end
rx_pend(P, X, m = 1) = sum((sum(p.g.az.h[k] * x.pend[k, j, m] for k in 1:p.g.nz, j in axes(x.pend, 2))
                            for (p, x) in zip(P, X) if x.inner !== nothing); init = 0.0)
function rx_run!(P, X, nst, dt, nsub, K; threaded = false)
    tot() = sum(rg_total, P) + rg_transit(P) + rx_pend(P, X)
    t0 = tot(); worst = 0.0; mn = Inf; nmax = Ref(0); crossed = 0.0
    for n in 1:nst
        rx_advance!(P, X, length(P), dt, nsub, K, n - 1.0; threaded, nmax)
        worst = max(worst, abs(tot() / t0 - 1))
        mn = min(mn, minimum(minimum(view(p.U[m], :, rg_cols(p))) for p in P, m in eachindex(first(P).U)))
        crossed += sum((sum(x.inner.mout) for x in X if x.inner !== nothing); init = 0.0) + rx_pend(P, X)
    end
    return (; mass = worst, min = mn, nmax = nmax[], crossed)
end
# L1 of a chain against a finer one-patch run
function rx_l1(P, Rf)
    e = 0.0; w = 0.0
    for p in P
        rows = p.op === nothing ? (1:p.g.nr) : (p.op.ia:p.op.ib)
        cov = [i for i in 1:Rf.g.nr if min(p.g.ar.xf[last(rows)+1], Rf.g.ar.xf[i+1]) > max(p.g.ar.xf[first(rows)], Rf.g.ar.xf[i]) + 1e-6]
        ov = WG.wt_ring_overlap(Rf.g, cov, p.g, rows); o = zeros(p.g.nz, length(ov.dst)); WG.wt_remap!(o, Rf.U[1], ov)
        for (j, c) in enumerate(ov.dst), k in 1:p.g.nz
            v = p.g.area[c] * p.g.az.h[k]; e += v * abs(p.U[1][k, c] - o[k, j]); w += v * abs(o[k, j])
        end
    end
    return e / w
end

const RX_LAYOUTS = vcat(RG_LAYOUTS, [("2:1 capped 16", [0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], 16)])
rx_smag(ds) = (i -> (ds[i] / ds[1])^2)

@testset "RLR horizontal water mixing across a junction (kernel)" begin
    az = WG.WTAxis(0.0, RGH, 1)

    # one step of a 1:1 pair on data of the one-patch disc: with the child's loss (in flight to the parent)
    # added, the pair IS the disc -- conductances, weights, setup fallbacks and run-time reverts included
    @testset "a 1:1 pair is the single patch (cap $(cap), $(mixing))" for cap in (0, 32, 16), mixing in (:linear, :sector)
        worst = 0.0; nrev = 0
        for tr in 1:12
            Random.seed!(tr); rs = [0.0, 24.0e3, 56.0e3]
            P = rg_chain(rs, [4.0e3, 4.0e3], az; cap); X = rx_mix(P; mixing)
            s = only(rg_chain([0.0, 56.0e3], [4.0e3], az; cap)); hs = WG.WTRingHDiff(s.g, 1; mixing)
            s.U[1] .= max.(randn.(), 0.0)
            KS = isodd(tr) ? 4.0e3 .* max.(randn(size(s.U[1])), 0.0) : fill(2.0e3, size(s.U[1]))
            shift(i) = i == 1 ? 0 : s.g.off[rg_row(rs[2], 4.0e3)+1] - P[2].g.off[P[2].op.ia]
            for (i, q) in enumerate(P)
                cq = rg_cols(q); q.U[1][:, cq] .= s.U[1][:, cq.+shift(i)]; X[i].K[:, cq] .= KS[:, cq.+shift(i)]
            end
            rx_start!(P, X)
            dt = 0.4 / WG.wt_horizontal_diffusion_bound(hs, KS, 1.0)
            c, p = P; xc, xp = X
            # the weights each side uses with these K, exchanged
            WG.wt_nest_mix_conductance!(xp.inner, xp.K, xc.K[:, rx_ring(c, c.op.ib)]); xc.outer.C .= xp.inner.C
            for (q, x) in ((c, xc), (p, xp)); WG.wt_horizontal_diffusion_open!([copy(q.U[1])], x.hd, x.K, 1e-30, q.op, x.mixes); end
            rx_send_up!(P, X, 1); xp.inner.ow .= xp.wc; WG.wt_ring_nest_mix_other!(xp.inner, xp.uc)
            WG.wt_nest_pack!(p.blk, p.U, p.rd, p.pack)
            WG.wt_ring_nest_mix_weights!(xc.outer.ow, xp.hd, xp.inner); WG.wt_ring_nest_mix_other!(xc.outer, p.blk)
            WG.wt_nest_mix_reset!(xp.inner); WG.wt_nest_mix_reset!(xc.outer)
            WG.wt_horizontal_diffusion_open!(p.U, xp.hd, xp.K, dt, p.op, xp.mixes)
            xc.outer.rin .= xp.inner.mout ./ dt
            WG.wt_horizontal_diffusion_open!(c.U, xc.hd, xc.K, dt, c.op, xc.mixes)
            for (j, q) in enumerate(xp.inner.own), k in 1:p.g.nz; p.U[1][k, q] += xc.outer.mout[k, j, 1] / p.g.area[q]; end
            WG.wt_horizontal_diffusion!(s.U, hs, KS, dt)
            worst = max(worst, maximum(maximum(abs.(q.U[1][:, rg_cols(q)] .- s.U[1][:, rg_cols(q).+shift(i)])) for (i, q) in enumerate(P)))
            @test xc.hd.nfallback + xp.hd.nfallback == hs.nfallback
            @test xc.hd.nrevert[] + xp.hd.nrevert[] == hs.nrevert[]
            nrev += hs.nrevert[]
        end
        @test worst < 1e-14
        mixing === :linear && @test nrev > 0            # the run-time guard was exercised
        mixing === :linear && cap > 0 && @test rx_mix(rg_chain([0.0, 24.0e3, 56.0e3], [4.0e3, 4.0e3], az; cap))[1].hd.nfallback > 0
    end

    @testset "both patches see one face: $(nm)" for (nm, rs, ds, cap) in RX_LAYOUTS
        P = rg_chain(rs, ds, az; cap); X = rx_mix(P)
        for i in 2:length(P)
            a = X[i].inner; b = X[i-1].outer
            @test a.ad ≈ b.ad rtol = 1e-14
            @test all(a.wk .+ b.wk .≈ 1.0)
            # each side's description of the other's cells and weights is the other's own
            c, p = P[i-1], P[i]; hc, hp = X[i-1].hd, X[i].hd
            @test a.oc .+ c.g.off[c.op.ib] == b.own && b.oc .+ p.g.off[p.op.ia] == a.own
            @test a.on .+ c.g.off[c.op.ib] == hc.nL[b.segs] && b.on .+ p.g.off[p.op.ia] == hp.nR[a.segs]
            @test a.ow0 == hc.wL0[b.segs] && b.ow0 == hp.wR0[a.segs]
            # K ~ dx^2: the linear value is the flux-continuous (series) one to the cylinder's curvature
            f = (ds[i] / ds[i-1])^2
            K = fill(f, p.g.nz, p.g.ncol); Kc = ones(p.g.nz, c.g.N[c.op.ib])
            WG.wt_nest_mix_conductance!(a, K, Kc)
            r = p.g.ar.xf[p.inner.face]; dp = p.g.ar.xg[p.op.ia] - r; dc = r - c.g.ar.xg[c.op.ib]
            @test maximum(abs.(a.C[1, :] ./ a.ad ./ ((dp + dc) / (dp / f + dc)) .- 1)) < 0.02
        end
        p = P[end]; x = X[end].inner
        @test_throws ErrorException WG.wt_nest_mix_conductance!(x, fill(-1.0, p.g.nz, p.g.ncol), nothing)
        @test_throws ErrorException WG.WTRingNestMix(p.g, p.inner, 1.0e7, p.g.ar.xg[p.op.ia], 1)
    end

    @testset "uniform state, K varying in space and time, flow on: $(nm)" for (nm, rs, ds, cap) in RX_LAYOUTS
        f = rx_smag(ds)
        for nsub in (1, 2), mixing in (:linear, :sector)
            P = rg_chain(rs, ds, az; cap, nmom = 2); X = rx_mix(P; mixing); rg_flow!(P, rg_u(rs[end]), rg_v(rs[end]))
            v = (1.0e-3, 2.0e5); for p in P, m in 1:2; p.U[m] .= v[m]; end
            rg_prime!(P, 10.0, nsub, 1.0, v); rx_start!(P, X); RX_ADV[] = 1.0
            r = rx_run!(P, X, 10, 10.0, nsub, (r, l, z, t, i) -> 4.0e3 * f(i) * (1 + 0.9 * sin(r / 5e3 + 3l + 2.1t)))
            RX_ADV[] = 0.0
            @test maximum(maximum(abs.(p.U[m][:, rg_cols(p)] ./ v[m] .- 1)) for p in P, m in 1:2) < 1e-13
            @test r.mass < 1e-13
        end
    end

    @testset "random data with zeros, vanishing K, the Smagorinsky jump, flow on: $(nm)" for (nm, rs, ds, cap) in RX_LAYOUTS
        f = rx_smag(ds); mn = Inf; ms = 0.0; nx = 0; cr = Inf
        for tr in 1:6, mixing in (:linear, :sector)
            Random.seed!(tr)
            P = rg_chain(rs, ds, az; cap, nmom = 2); X = rx_mix(P; mixing); rg_flow!(P, rg_u(rs[end]), rg_v(rs[end]))
            for p in P, m in 1:2; p.U[m] .= max.(randn.(), 0.0); end
            rx_start!(P, X); RX_ADV[] = isodd(tr) ? 1.0 : 0.0
            r = rx_run!(P, X, 10, 10.0, 1 + tr % 2, (r, l, z, t, i) -> 2.0e4 * f(i) * max(sin(r / 1.3e3 + 7l + 3t), 0.0))
            RX_ADV[] = 0.0
            mn = min(mn, r.min); ms = max(ms, r.mass); nx = max(nx, r.nmax); cr = min(cr, r.crossed)
        end
        @printf("  %-22s random data: min %.1e, mass %.1e, applications up to %d\n", nm, mn, ms, nx)
        @test mn >= 0.0
        @test ms < 1e-13
        @test nx > 1 && cr > 0.0
    end

    @testset "the M-matrix check is needed and enough at the open segments" begin
        # every segment but the open ones on the sector means, so a negative can only come from them
        lo = Dict(true => Inf, false => Inf)
        for (nm, rs, ds, cap) in RX_LAYOUTS, tr in 1:10, checked in (true, false)
            Random.seed!(tr); P = rg_chain(rs, ds, az; cap); X = rx_mix(P)
            for i in 2:length(P), (q, x, y, row) in ((P[i-1], X[i-1], X[i-1].outer, P[i-1].op.ib), (P[i], X[i], X[i].inner, P[i].op.ia))
                h = x.hd
                only_open(w, side) = (v = zero(w); for z in x.mixes; z.side == side && (v[z.segs] .= w[z.segs]); end; v)
                wL = only_open(checked ? h.wL : h.wL0, 1); wR = only_open(checked ? h.wR : h.wR0, -1)
                hd = WG.WTRingHDiff((f === :wL ? wL : f === :wR ? wR : f === :check ? checked : getfield(h, f) for f in fieldnames(WG.WTRingHDiff))...)
                x.K .= 1.0e3 .* max.(randn(size(x.K)), 0.0); x.K[:, rx_ring(q, row)] .*= rand([0.0, 0.01, 1.0], 1, q.g.N[row])
                y.C .= y.ad' .* 1.0e3; y.other .= 0.0
                u = [Float64(isodd(m)) for k in 1:q.g.nz, m in 1:q.g.ncol]
                WG.wt_horizontal_diffusion_open!([u], hd, x.K, 50.0, q.op, x.mixes)
                lo[checked] = min(lo[checked], minimum(u[:, rg_cols(q)]))
            end
        end
        println("  open segments interpolated: smallest value $(lo[true]) with the check, $(lo[false]) without")
        @test lo[true] >= 0.0
        @test lo[false] < -1e-6
    end

    @testset "a blob over the junction: between the single grids" begin
        q = (r, l, z) -> (d = hypot(r * cos(l) - 21.0e3 * cos(0.7), r * sin(l) - 21.0e3 * sin(0.7)); d < 9.0e3 ? 1.0e-3 * cos(0.5π * d / 9.0e3)^2 : 0.0)
        for jump in (false, true)
            KF(r, l, z, t, i) = 2.0e3 * (jump && r > 24.0e3 ? 4.0 : 1.0)
            run(rs, ds, nsub = 1) = (P = rg_chain(rs, ds, az); X = rx_mix(P); for p in P; p.U[1] .= rg_means(p.g, q); end;
                                     rx_start!(P, X); r = rx_run!(P, X, 180, 20.0, nsub, KF); (P, r))
            ref = only(first(run([0.0, 56.0e3], [1.0e3])))
            e4 = rx_l1(first(run([0.0, 56.0e3], [4.0e3])), ref); e8 = rx_l1(first(run([0.0, 56.0e3], [8.0e3])), ref)
            P, r = run([0.0, 24.0e3, 56.0e3], [4.0e3, 4.0e3]); e1 = rx_l1(P, ref)
            @test r.mass < 1e-13 && r.min >= 0.0 && r.crossed > 0.0
            P, r2 = run([0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], 2); e2 = rx_l1(P, ref)
            @test r2.mass < 1e-13 && r2.min >= 0.0
            @printf("  blob, K jump %s: L1 one 4 km %.4f, 1:1 %.4f, 2:1 %.4f, one 8 km %.4f\n", jump, e4, e1, e2, e8)
            @test isapprox(e1, e4; rtol = 0.03)
            @test e2 <= e8
        end
    end

    @testset "the loss is this side's own; a delivery arrives with K = 0; frozen rows untouched" begin
        P = rg_chain([0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], az); X = rx_mix(P); p = P[2]; x = X[2]; y = x.inner
        u = p.U[1]; act = rg_cols(p); fr = setdiff(1:p.g.ncol, act); K0 = zeros(size(u))
        st!(a) = (u[:, act] .= a; u[:, fr] .= 7.0; WG.wt_nest_mix_reset!(y))
        step!() = WG.wt_horizontal_diffusion_open!(p.U, x.hd, K0, 1.0, p.op, x.mixes)
        y.C .= 1.0; y.other .= 2.0; st!(1.0); step!()
        @test all(iszero, y.mout) && all(==(1.0), u[:, act])
        y.other .= -5.0; st!(1.0); step!(); @test all(y.mout .≈ 1.0)           # another's hole takes at most C u
        st!(-1.0); step!(); @test all(iszero, y.mout)                          # a hole loses nothing more
        y.C .= 0.0; y.rin .= 3.0; st!(1.0); step!()
        got = zeros(p.g.ncol); for c in y.own; got[c] += 3.0 / p.g.area[c]; end
        @test all(u[1, act] .≈ 1.0 .+ got[act]) && all(y.min .≈ 3.0) && all(==(7.0), u[:, fr])
        @test all(iszero, x.hd.Fr[1][:, y.segs])
    end

    @testset "threaded is bitwise serial, the step allocates nothing" begin
        run(thr) = begin
            P = rg_chain([0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], az; nmom = 2, cap = 48); X = rx_mix(P)
            thr && foreach(x -> x.hd.nchunk[] = 3, X)
            Random.seed!(5); for p in P, m in 1:2; p.U[m] .= rand.(); end
            rx_start!(P, X); rx_run!(P, X, 3, 20.0, 1, (r, l, z, t, i) -> 4.0e3 * (1 + sin(r / 3e3 + 4l)); threaded = thr)
            P, X
        end
        (a, xa), (b, xb) = run(false), run(true)
        @test all(p.U == q.U for (p, q) in zip(a, b)) && all(p.pend == q.pend for (p, q) in zip(xa, xb))
        f(p, x) = (WG.wt_horizontal_diffusion_open!(p.U, x.hd, x.K, 20.0, p.op, x.mixes); nothing)
        f(a[2], xa[2])
        @test (@allocated f(a[2], xa[2])) == 0
        @test_throws ErrorException WG.wt_horizontal_diffusion_open!(a[2].U, xa[2].hd, xa[2].K, 20.0, a[2].op, reverse(xa[2].mixes))
    end
end
