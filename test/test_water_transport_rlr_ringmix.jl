# test_water_transport_rlr_ringmix.jl -- the ring horizontal-mixing leg's radial MORTAR flux
# (`WTRingHDiff`, src/water_transport_rlr.jl): variant L (2026-12-14, the default), each side's
# value interpolated linearly along its own ring to the segment MIDPOINT (the cell and the ring
# neighbour on the midpoint's side), one two-point flux per segment between the two
# interpolated values; variant P (`mixing = :sector`, the stage-2 form) the two sector means.
#
# Measured here: agreement with the offline prototype's operators (reference/session_2026-11_
# psd_aerosol/rlr_condensate_build/mixing_study/ring_mixing_study.jl, whose P matched the stage-2
# leg to 6.5e-10), exact conservation, a constant field's zero tendency, the azimuthal
# consistency on G(r) cos mλ (the study's projection residual), the M-matrix property and a
# top-hat decay, the setup check's fallback to P on a capped grid far from the axis, the run-
# time K guard, the energy partner (donor = the CONTAINING cell of the segment side) and a
# threaded application bitwise the serial one. No model types.

using Test
using Printf
using LinearAlgebra
using Scythe

const RM = Scythe

# ── the prototype (ring_mixing_study.jl, copied verbatim apart from the names) ────────────
# (`nz` vertical spline cells: 3 sub-cell levels each)
rm_grid(R, nc; nz = 1, cap = 0) = (nr = 3nc; N = [cap > 0 ? min(4 + 4i, cap) : 4 + 4i for i in 1:nr];
                                   org = [0.5 * (2π / N[i]) * (i - 1) for i in 1:nr];
                                   RM.WTRingGrid(R, nc, N, org, RM.WTAxis(0.0, 1000.0 * nz, nz)))
const RM_GX = [-0.9324695142, -0.6612093865, -0.2386191861, 0.2386191861, 0.6612093865, 0.9324695142]
const RM_GW = [0.1713244924, 0.3607615730, 0.4679139346, 0.4679139346, 0.3607615730, 0.1713244924]
function rm_cellmeans(g, f)
    out = zeros(g.ncol)
    for c in 1:g.ncol
        i = g.row[c]; r1 = g.ar.xf[i]; r2 = g.ar.xf[i+1]; h = 2π / g.N[i]
        s = 0.0; wsum = 0.0
        for a in 1:6, b in 1:6
            r = 0.5 * (r1 + r2) + 0.5 * (r2 - r1) * RM_GX[a]
            λ = g.lam[c] + 0.5 * h * RM_GX[b]
            w = RM_GW[a] * RM_GW[b] * r
            s += w * f(r, λ); wsum += w
        end
        out[c] = s / wsum
    end
    return out
end
function rm_sidevalue(g, u, c, a, b, kind)
    i = g.row[c]; N = g.N[i]; h = 2π / N
    kind === :P && return u[c]
    mid = 0.5 * (a + b)
    x = mod(mid - g.lam[c] + π, 2π) - π
    n = x >= 0 ? g.nxt[c] : g.prv[c]
    w = abs(x) / h
    return (1 - w) * u[c] + w * u[n]
end
function rm_tendency(g, u, kind)
    t = zeros(g.ncol)
    ar = g.ar
    for c in 1:g.ncol
        i = g.row[c]; n = g.nxt[c]
        C = (ar.xf[i+1] - ar.xf[i])^2 / g.area[c]
        F = -C * (u[n] - u[c])
        t[c] -= F / g.area[c]; t[n] += F / g.area[n]
    end
    for s in 1:g.nseg
        f = g.sf[s]; L = g.sL[s]; R = g.sR[s]
        C = (g.sb[s] - g.sa[s]) * 2.0 * ar.a[f]^2 / (ar.v[f-1] + ar.v[f])
        uL = rm_sidevalue(g, u, L, g.sa[s], g.sb[s], kind)
        uR = rm_sidevalue(g, u, R, g.sa[s], g.sb[s], kind)
        F = -C * (uR - uL)
        t[L] -= F / g.area[L]; t[R] += F / g.area[R]
    end
    return t
end
function rm_field(m, a)
    G(r) = (r / a)^m * exp(-(r / a)^2)
    lapG(r) = (x = r / a; exp(-x^2) * x^m / a^2 * (4x^2 - 4m - 4))
    return (r, λ) -> G(r) * cos(m * λ), (r, λ) -> lapG(r) * cos(m * λ)
end
function rm_ringratio(g, t, e, i)
    cs = (g.off[i]+1):(g.off[i]+g.N[i])
    p = dot(t[cs], e[cs]) / dot(e[cs], e[cs])
    return p, norm(t[cs] .- p .* e[cs]) / norm(e[cs])
end

# ── Scythe's leg as an operator on one level ───────────────────────────────────────────────
# the tendency of one application with K = 1 (per unit time); `dt` is the application length
# (one forward-Euler application: dt below the leg's own bound), the increment divided by it
function rm_scythe(hd, u; dt = 1.0, K = 1.0)
    g = hd.grid
    U = [repeat(reshape(u, 1, :), g.nz)]
    U0 = copy(U[1])
    ns = RM.wt_horizontal_diffusion!(U, hd, fill(K, g.nz, g.ncol), dt)
    @assert ns == 1
    return (U[1][1, :] .- U0[1, :]) ./ (dt * K)
end
# the largest single-application step: half the leg's own bound (dt D = 1/4)
rm_dt(hd) = 0.25 / RM.wt_horizontal_diffusion_bound(hd, fill(1.0, hd.grid.nz, hd.grid.ncol), 1.0)

# off-diagonal sign of the one-application operator from impulse responses (columns `cols`)
function rm_negoffdiag(hd, cols)
    g = hd.grid; negs = 0; worst = 0.0
    dt = rm_dt(hd)
    for c in cols
        e = zeros(g.ncol); e[c] = 1.0
        t = rm_scythe(hd, e; dt)
        for cc in 1:g.ncol
            cc == c && continue
            t[cc] < -1e-15 * abs(t[c]) && (negs += 1; worst = min(worst, t[cc] / abs(t[c])))
        end
    end
    return negs, worst
end

@testset "RLR ring mixing: the mortar flux (variant L, the default; P selectable)" begin

    @testset "construction, options, defaults" begin
        g = rm_grid(30.0e3, 4)
        @test RM.WTRingHDiff(g, 1).mixing === :linear
        @test RM.WTRingHDiff(g, 1; mixing = :sector).mixing === :sector
        @test_throws ArgumentError RM.WTRingHDiff(g, 1; mixing = :quadratic)
        @test haskey(Scythe.KNOWN_OPTION_KEYS, :wt_ring_mixing)
    end

    @testset "agreement with the offline prototype's L and P operators" begin
        for nc in (4, 8)
            g = rm_grid(30.0e3, nc)
            f, _ = rm_field(2, 12.0e3)
            u = rm_cellmeans(g, f)
            for (kind, mix) in ((:L, :linear), (:P, :sector))
                hd = RM.WTRingHDiff(g, 1; mixing = mix)
                tp = rm_tendency(g, u, kind)
                # the study's own measure (one application of dt = 1 s: the increment is ~1e-9 of
                # the field, so the subtraction limits it) and the same at the leg's largest
                # single-application step (the increment O(0.1) of the field)
                d1 = maximum(abs.(rm_scythe(hd, u) .- tp)) / maximum(abs, tp)
                dt = rm_dt(hd)
                d2 = maximum(abs.(rm_scythe(hd, u; dt) .- tp)) / maximum(abs, tp)
                @printf("  nc %2d %s: max|Scythe - prototype| / max|tendency| = %.1e (dt 1 s), %.1e (dt %.2e s)\n",
                        nc, kind, d1, d2, dt)
                @test d1 < 1e-8
                @test d2 < 1e-12
            end
        end
    end

    @testset "conservation, constant field, axisymmetric field" begin
        g = rm_grid(30.0e3, 4; nz = 2)
        hd = RM.WTRingHDiff(g, 1)
        @test hd.nfallback == 0                     # the present rule: no fallback (the study)
        # constant field: the tendency is exactly zero
        U = [fill(0.1, g.nz, g.ncol)]
        RM.wt_horizontal_diffusion!(U, hd, fill(2.0e3, g.nz, g.ncol), 50.0)
        @test all(U[1] .== 0.1)
        # an axisymmetric field: equal ring values make the interpolation the identity, so L is
        # bitwise P
        fa = [exp(-(g.ar.xg[g.row[c]] / 8000.0)^2) * (1 + 0.1 * k) for k in 1:g.nz, c in 1:g.ncol]
        Ul = [copy(fa)]; Up = [copy(fa)]
        RM.wt_horizontal_diffusion!(Ul, hd, fill(2.0e3, g.nz, g.ncol), 50.0)
        RM.wt_horizontal_diffusion!(Up, RM.WTRingHDiff(g, 1; mixing = :sector), fill(2.0e3, g.nz, g.ncol), 50.0)
        @test Ul[1] == Up[1]
        # a sharp field over many applications: mass to rounding
        x(c) = g.ar.xg[g.row[c]] * cos(g.lam[c]); y(c) = g.ar.xg[g.row[c]] * sin(g.lam[c])
        f0 = [hypot(x(c) - 6000.0, y(c) - 2000.0) < 5000.0 ? 1.0 : 0.0 for k in 1:g.nz, c in 1:g.ncol]
        U = [copy(f0)]
        ns = 0
        for _ in 1:20
            ns += RM.wt_horizontal_diffusion!(U, hd, fill(2.0e3, g.nz, g.ncol), 300.0)
        end
        cons = abs(RM.wt_total(U[1], g) / RM.wt_total(f0, g) - 1)
        @printf("  L: top-hat, %d applications: mass change %.1e, min %.1e, max %.3f\n", ns, cons, minimum(U[1]), maximum(U[1]))
        @test cons < 1e-14
        @test minimum(U[1]) >= 0.0
    end

    @testset "azimuthal consistency: G(r) cos mλ (the study's projection residual)" begin
        g = rm_grid(30.0e3, 16)
        a = 30.0e3 / 2.5
        hl = RM.WTRingHDiff(g, 1); hp = RM.WTRingHDiff(g, 1; mixing = :sector)
        dl = rm_dt(hl); dp = rm_dt(hp)
        for (lab, rr, ms, tolL) in (("middle", 0.5, (1, 2, 4, 8, 12), (0.005, 0.005, 0.005, 0.02, 0.06)),
                                    ("inner", 0.2, (1, 2, 4, 5), (0.01, 0.01, 0.03, 0.06)))
            i = argmin(abs.(g.ar.xg .- rr * 30.0e3))
            for (j, m) in enumerate(ms)
                f, lf = rm_field(m, a)
                u = rm_cellmeans(g, f); e = rm_cellmeans(g, lf)
                pl, rl = rm_ringratio(g, rm_scythe(hl, u; dt = dl), e, i)
                pp, rp = rm_ringratio(g, rm_scythe(hp, u; dt = dp), e, i)
                @printf("  nc 16 %-6s ring %2d (r %5.0f m, N %3d) m %2d: L ratio %.3f res %.4f | P ratio %.3f res %.3f\n",
                        lab, i, g.ar.xg[i], g.N[i], m, pl, rl, pp, rp)
                @test rl < tolL[j]
                @test rp > 0.15
                @test rl < 0.25 * rp
            end
        end
        # convergence of the relative L2 error over the interior rings, m = 4 (study: L .084 .072 .070)
        f, lf = rm_field(4, a)
        for nc in (4, 8, 16)
            gg = rm_grid(30.0e3, nc)
            u = rm_cellmeans(gg, f); e = rm_cellmeans(gg, lf)
            inner = [c for c in 1:gg.ncol if gg.row[c] < gg.nr]
            el = [norm(rm_scythe(h, u; dt = rm_dt(h))[inner] .- e[inner]) / norm(e[inner])
                  for h in (RM.WTRingHDiff(gg, 1), RM.WTRingHDiff(gg, 1; mixing = :sector))]
            @printf("  m 4 nc %2d: rel L2 error of the Laplacian L %.3f P %.3f\n", nc, el...)
            @test el[1] < 0.1
        end
    end

    @testset "positivity: M-matrix and a top-hat decay, present ring rule" begin
        for nc in (4, 8)
            g = rm_grid(30.0e3, nc)
            hd = RM.WTRingHDiff(g, 1)
            negs, worst = rm_negoffdiag(hd, 1:(nc == 4 ? 1 : 5):g.ncol)
            x(c) = g.ar.xg[g.row[c]] * cos(g.lam[c]); y(c) = g.ar.xg[g.row[c]] * sin(g.lam[c])
            U = [[hypot(x(c) - 6000.0, y(c) - 2000.0) < 5000.0 ? 1.0 : 0.0 for k in 1:g.nz, c in 1:g.ncol]]
            m0 = RM.wt_total(U[1], g); mn = 0.0; ns = 0
            for _ in 1:300
                # Δt K max D = 1/2: the study's step, one application at the leg's bound
                ns += RM.wt_horizontal_diffusion!(U, hd, fill(2.0e3, g.nz, g.ncol), 2.0 * rm_dt(hd) / 2.0e3)
                mn = min(mn, minimum(U[1]))
            end
            @printf("  nc %d L: fallbacks %d, negative off-diagonals %d (worst %.3f); top-hat %d applications min %.1e, mass %.1e\n",
                    nc, hd.nfallback, negs, worst, ns, mn, abs(RM.wt_total(U[1], g) / m0 - 1))
            @test hd.nfallback == 0
            @test negs == 0
            @test mn >= 0.0
        end
    end

    @testset "setup check: capped rings far from the axis fall back to P" begin
        # N capped at 32 (the existing cap-32 test rule) and at 16: equal counts with a half-
        # spacing origin advance put every segment midpoint a quarter width off-centre, and far
        # out the sectors are wide and the rows thin, so the azimuthal conductance hr²/A no
        # longer outweighs the interpolation share of the segment conductance
        for cap in (32, 16)
            g = rm_grid(30.0e3, 4; cap)
            hd = RM.WTRingHDiff(g, 1)
            hn = RM.WTRingHDiff(g, 1; positivity_check = false)
            negs, worst = rm_negoffdiag(hd, 1:g.ncol)
            negn, worstn = rm_negoffdiag(hn, 1:g.ncol)
            rows = sort(unique(vcat([g.row[g.sL[s]] for s in 1:g.nseg if hd.wL[s] == 0.0 && hd.wL0[s] != 0.0],
                                    [g.row[g.sR[s]] for s in 1:g.nseg if hd.wR[s] == 0.0 && hd.wR0[s] != 0.0])))
            # a top-hat far out (centre at r 22 km) decayed at the leg's bound: no negative value
            x(c) = g.ar.xg[g.row[c]] * cos(g.lam[c]); y(c) = g.ar.xg[g.row[c]] * sin(g.lam[c])
            U = [[hypot(x(c) - 22000.0, y(c) - 2000.0) < 5000.0 ? 1.0 : 0.0 for k in 1:g.nz, c in 1:g.ncol]]
            m0 = RM.wt_total(U[1], g); mn = 0.0
            for _ in 1:300
                RM.wt_horizontal_diffusion!(U, hd, fill(2.0e3, g.nz, g.ncol), 2.0 * rm_dt(hd) / 2.0e3)
                mn = min(mn, minimum(U[1]))
            end
            @printf("  cap %d: top-hat at r 22 km, 300 applications: min %.1e, mass %.1e\n", cap, mn,
                    abs(RM.wt_total(U[1], g) / m0 - 1))
            @test mn >= 0.0
            @printf("  cap %d: fallbacks %d of %d segment sides (rings %s); negative off-diagonals %d with the check, %d without (worst %.3f)\n",
                    cap, hd.nfallback, 2 * g.nseg, string(rows), negs, negn, worstn)
            @test hd.nfallback > 0
            @test hn.nfallback == 0
            @test negs == 0
            @test negn > 0
            @test occursin("fallback", RM.wt_ring_mixing_summary(hd))
        end
        # the present rule's far rings pass: no fallback at nc 4, 8, 16
        @test all(RM.WTRingHDiff(rm_grid(30.0e3, nc), 1).nfallback == 0 for nc in (4, 8, 16))
    end

    @testset "run-time K guard: a vanishing azimuthal K reverts the side" begin
        g = rm_grid(30.0e3, 4)
        hd = RM.WTRingHDiff(g, 1)
        # K = 0 on a pair of ring neighbours (row 6), K > 0 elsewhere: their face conducts
        # nothing, the segments of the pair still do
        c = g.off[6] + 3; n = g.nxt[c]
        K = fill(2.0e3, g.nz, g.ncol); K[:, c] .= 0.0; K[:, n] .= 0.0
        dt = 0.25 / RM.wt_horizontal_diffusion_bound(hd, K, 1.0)
        negs = 0
        for j in 1:g.ncol
            U = [zeros(g.nz, g.ncol)]; U[1][:, j] .= 1.0
            RM.wt_horizontal_diffusion!(U, hd, K, dt)
            negs += count(<(0.0), U[1])
        end
        @printf("  K guard: %d (level, side) reverts the latest call, negatives %d\n", hd.nrevert[], negs)
        @test hd.nrevert[] > 0
        @test negs == 0
        # uniform K: nothing reverts
        RM.wt_horizontal_diffusion!([ones(g.nz, g.ncol)], hd, fill(1.0, g.nz, g.ncol), 1.0)
        @test hd.nrevert[] == 0
    end

    @testset "energy partner: the containing cell's energy, telescoping, water-consistent" begin
        g = rm_grid(30.0e3, 4; nz = 2)
        hd = RM.WTRingHDiff(g, 1)
        x(c) = g.ar.xg[g.row[c]] * cos(g.lam[c]); y(c) = g.ar.xg[g.row[c]] * sin(g.lam[c])
        f0 = [hypot(x(c) - 3000.0, y(c) + 2000.0) < 5000.0 ? 1.0 : 0.0 for k in 1:g.nz, c in 1:g.ncol]
        U = [copy(f0)]
        RM.wt_horizontal_diffusion!(U, hd, fill(2.0e3, g.nz, g.ncol), 200.0)
        # a constant specific energy: the partner is e times the water increment, cell by cell
        dE = zeros(g.nz, g.ncol)
        RM.wt_horizontal_diffusion_energy_increment!(dE, hd, 1, fill(1.0e3, g.nz, g.ncol), 200.0)
        dw = maximum(abs.(dE .- 1.0e3 .* (U[1] .- f0))) / maximum(abs, dE)
        # a varying one: the domain total telescopes
        e = [1.0e3 * (1 + 0.1 * sin(g.lam[c])) for k in 1:g.nz, c in 1:g.ncol]
        fill!(dE, 0.0)
        RM.wt_horizontal_diffusion_energy_increment!(dE, hd, 1, e, 200.0)
        et = abs(RM.wt_total(dE, g)) / sum(abs.(dE) .* [g.area[c] * g.az.h[k] for k in 1:g.nz, c in 1:g.ncol])
        @printf("  energy partner: constant e vs e·Δρ %.1e; total %.1e\n", dw, et)
        @test dw < 1e-12
        @test et < 1e-13
    end

    @testset "threaded application bitwise the serial one; no allocation" begin
        g = rm_grid(30.0e3, 4; nz = 3, cap = 16)
        x(c) = g.ar.xg[g.row[c]] * cos(g.lam[c]); y(c) = g.ar.xg[g.row[c]] * sin(g.lam[c])
        f0 = [hypot(x(c) - 6000.0, y(c) - 2000.0) < 5000.0 ? 1.0 + k : 0.0 for k in 1:g.nz, c in 1:g.ncol]
        K = [2.0e3 * (1 + 0.5 * sin(3 * g.lam[c])) for k in 1:g.nz, c in 1:g.ncol]
        res = Matrix{Float64}[]
        for (thr, nch) in ((false, 0), (true, 7))
            hd = RM.WTRingHDiff(g, 1); hd.nchunk[] = nch
            U = [copy(f0)]
            RM.wt_horizontal_diffusion!(U, hd, K, 400.0; threaded = thr)
            push!(res, U[1])
        end
        @test res[1] == res[2]
        hd = RM.WTRingHDiff(g, 1); U = [copy(f0)]
        RM.wt_horizontal_diffusion!(U, hd, K, 400.0)
        a = @allocated RM.wt_horizontal_diffusion!(U, hd, K, 400.0)
        @test a == 0
    end
end
