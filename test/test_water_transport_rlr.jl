# test_water_transport_rlr.jl -- the ring-wise condensate transport kernel on the RLR cylinder
# (src/water_transport_rlr.jl): the grid, the sweep closure, the stage, and the properties the
# design promises (reference/Scythe_hydrometeor_transport_implementation.tex, sec:rlrct): a
# constant mixing ratio preserved in a divergent flow, mass closed to rounding, the minimum
# exactly non-negative, the azimuthal order of WENO-Z, translation across the axis against the
# offline prototype, an axisymmetric field against the production axisymmetric transport, and
# a threaded step bitwise the serial one. No model types (test_water_transport_rlr_model.jl
# couples it to moist_compressible_RLR).

using Test
using Printf
using Scythe

const WR = Scythe

# the present Springsteel ring rule (N = 4 + 4i, the origin advancing half a spacing per ring)
# or a capped one; the source reads both from the grid, so the tests build them by hand
function wr_rule(nr; cap = 0)
    N = [cap > 0 ? min(4 + 4i, cap) : 4 + 4i for i in 1:nr]
    org = [0.5 * (2π / N[i]) * (i - 1) for i in 1:nr]
    return N, org
end
wr_grid(R, nc, zt, ncz; cap = 0) = WR.WTRingGrid(R, nc, wr_rule(WR.WT_NQ * nc; cap)..., WR.WTAxis(0.0, zt, ncz))
wr_r(g, c) = g.ar.xg[g.row[c]]
wr_total(u, g) = WR.wt_total(u, g)

# exactly divergence-free horizontal fluxes from a streamfunction ψ(r, λ) per unit height:
# a radial segment carries ψ(r_f, b) − ψ(r_f, a), an azimuthal face ψ(r_1, λ) − ψ(r_2, λ)
function wr_psi_fluxes(g, ψ; scale = z -> 1.0)
    Gr = zeros(g.nz, g.nseg); Gl = zeros(g.nz, g.ncol)
    for s in 1:g.nseg
        r = g.ar.xf[g.sf[s]]; d = ψ(r, g.sb[s]) - ψ(r, g.sa[s])
        for k in 1:g.nz
            Gr[k, s] = scale(g.az.xg[k]) * d
        end
    end
    for c in 1:g.ncol
        i = g.row[c]; λf = g.lam[c] + π / g.N[i]
        d = ψ(g.ar.xf[i], λf) - ψ(g.ar.xf[i+1], λf)
        for k in 1:g.nz
            Gl[k, c] = scale(g.az.xg[k]) * d
        end
    end
    return Gr, Gl
end

# a smooth divergent 3-D flow's mish values of ρ_d u, ρ_d v and the dry densities at n and
# n+1 (the increment not mass-conserving: ε ≠ 0)
function wr_flow(g; amp = 1.0, t = 0.0)
    nz, nc = g.nz, g.ncol
    R = g.ar.xf[end]; H = g.az.xf[end]
    rhou = zeros(nz, nc); rhov = zeros(nz, nc); ra = zeros(nz, nc); rb = zeros(nz, nc)
    for c in 1:nc, k in 1:nz
        r = wr_r(g, c); λ = g.lam[c]; z = g.az.xg[k]
        ρ0 = 1.1 * exp(-z / 8000.0)
        ra[k, c] = ρ0 * (1 + 0.05 * sin(pi * r / R) * cos(λ - 0.3 + t) * cos(pi * z / H))
        rb[k, c] = ra[k, c] * (1 + 1.0e-4 * amp * cos(2pi * r / R + λ) * sin(pi * z / H) + 2.0e-6 * amp)
        rhou[k, c] = ρ0 * amp * (8.0 * sin(pi * r / R) * cos(pi * z / H) + 5.0 * cos(λ) * (1 - (r / R)^2))
        rhov[k, c] = ρ0 * amp * (-5.0 * sin(λ) * (1 - (r / R)^2) + 3.0 * r / R)
    end
    return rhou, rhov, ra, rb
end

# the allocations of one first guess + closure + step, measured behind a function barrier
function wr_step_allocs(w, U, rhou, rhov, ra, rb, Wf)
    f!() = (WR.wt_ring_first_guess!(w, rhou, rhov); WR.wt_mass_closure!(w, ra, rb, 2.0);
            WR.wt_ssprk3!(U, w, Wf, 2.0))
    f!(); f!()
    return @allocated f!()
end

@testset "RLR ring-wise condensate transport (kernel)" begin

    @testset "the grid: areas, mortar segments, read-from-rule counts" begin
        for cap in (0, 32)
            g = wr_grid(30.0e3, 4, 10.0e3, 2; cap)
            @test g.nr == 12 && g.ncol == sum(wr_rule(12; cap)[1])
            @test isapprox(sum(g.area), π * 30.0e3^2; rtol = 1e-13)
            # every interior radial face is covered once by its segments; every cell's inner and
            # outer coverage is its own width
            for f in 2:g.nr
                L = sum(g.sb[s] - g.sa[s] for s in g.fseg[f]:(g.fseg[f+1]-1))
                @test isapprox(L, 2π; rtol = 1e-13)
            end
            cov_in = zeros(g.ncol); cov_out = zeros(g.ncol)
            for s in 1:g.nseg
                cov_out[g.sL[s]] += g.sb[s] - g.sa[s]; cov_in[g.sR[s]] += g.sb[s] - g.sa[s]
            end
            for c in 1:g.ncol
                w = 2π / g.N[g.row[c]]
                g.row[c] > 1 && @test isapprox(cov_in[c], w; rtol = 1e-12)
                g.row[c] < g.nr && @test isapprox(cov_out[c], w; rtol = 1e-12)
            end
            @test all(abs.(g.xL) .<= 1 + 1e-12) && all(abs.(g.xR) .<= 1 + 1e-12)
        end
        @test_throws ArgumentError WR.WTRingGrid(1.0, 1, [4, 8, 12], [0.0, 0.0, 0.0], WR.WTAxis(0.0, 1.0, 1))
    end

    @testset "first guess: the P2 x 6-point interpolation of a uniform current" begin
        g = wr_grid(30.0e3, 4, 10.0e3, 2)
        U = 7.0
        rhou = [U * cos(g.lam[c]) for k in 1:g.nz, c in 1:g.ncol]
        rhov = [-U * sin(g.lam[c]) for k in 1:g.nz, c in 1:g.ncol]
        w = WR.WTRingWork(g, 1, [WR.WTFamily([1])])
        WR.wt_ring_first_guess!(w, rhou, rhov)
        er = maximum(abs(w.Gr0[1, s] - g.ar.xf[g.sf[s]] * U * (sin(g.sb[s]) - sin(g.sa[s]))) for s in 1:g.nseg)
        el = maximum(abs(w.Gl0[1, c] + U * sin(g.lam[c] + π / g.N[g.row[c]]) *
                         (g.ar.xf[g.row[c]+1] - g.ar.xf[g.row[c]])) for c in 1:g.ncol)
        sr = maximum(abs, w.Gr0); sl = maximum(abs, w.Gl0)
        @printf("  first guess of a uniform current: radial %.1e, azimuthal %.1e (max error / max flux)\n",
                er / sr, el / sl)
        @test er / sr < 1e-3
        @test el / sl < 1e-3
    end

    @testset "the sweep closure reproduces the dry density's increment ($(cap == 0 ? "present rule" : "cap $cap"))" for cap in (0, 32)
        g = wr_grid(30.0e3, 4, 10.0e3, 3; cap)
        w = WR.WTRingWork(g, 1, [WR.WTFamily([1])])
        rhou, rhov, ra, rb = wr_flow(g)
        WR.wt_ring_first_guess!(w, 1.2 .* rhou, 0.8 .* rhov)
        dt = 2.0
        ε = WR.wt_mass_closure!(w, ra, rb, dt)
        res = 0.0; tgt = 0.0
        for c in 1:g.ncol, k in 1:g.nz
            t = (rb[k, c] - ra[k, c]) / dt - ε * ra[k, c]
            div = WR._wtr_hdiv(g, w.Gr, w.Gl, k, c) + (w.Gz[k+1, c] - w.Gz[k, c]) / g.az.h[k]
            res = max(res, abs(t + div)); tgt = max(tgt, abs(t))
        end
        @printf("  closure (cap %d): max|div + target|/max|target| %.1e, ε %.2e /s\n", cap, res / tgt, ε)
        @test res / tgt < 1e-11
        @test all(iszero, w.Gz[1, :]) && all(iszero, w.Gz[end, :])
        @test abs(ε) > 0
    end

    # q = const through the closure in a divergent, non-axisymmetric flow, every scheme
    @testset "constant mixing ratio: vertical $(rec), azimuth $(az), ratio $(rat), cap $(cap)" for
            (rec, az, rat, cap) in ((:dg, :wenoz, :limited, 0), (:plm, :wenoz, :limited, 0),
                                    (:dg, :up7, :upwind, 0), (:dg, :plm, :limited, 0),
                                    (:dg, :wenoz, :limited, 32))
        g = wr_grid(30.0e3, 4, 10.0e3, 3; cap)
        w = WR.WTRingWork(g, 3, [WR.WTFamily([1, 2]), WR.WTFamily([3])]; reconstruction = rec,
                          azimuthal = az, ratio_reconstruction = rat)
        q0 = (1.0e-3, 2.0e5, 3.0e-4)
        dt = 4.0
        rhou, rhov, ra, rb = wr_flow(g)
        U = [q0[m] .* ra for m in 1:3]
        Wn = Union{Nothing,Matrix{Float64}}[nothing, nothing, nothing]
        dmax = 0.0
        for n in 1:40
            rhou, rhov, _, _ = wr_flow(g; t = 0.05 * n)
            WR.wt_ring_first_guess!(w, rhou, rhov)
            rb = ra .* (1 .+ 1.0e-4 .* [cos(0.1n + g.lam[c] + 2 * wr_r(g, c) / 30.0e3) * sin(pi * g.az.xg[k] / 10.0e3)
                                         for k in 1:g.nz, c in 1:g.ncol])
            WR.wt_mass_closure!(w, ra, rb, dt)
            WR.wt_ssprk3!(U, w, Wn, dt)
            for m in 1:3
                dmax = max(dmax, maximum(abs.(U[m] ./ (q0[m] .* w.rhod_end) .- 1)))
            end
            ra = copy(w.rhod_end)
        end
        @printf("  q = const, %s/%s/%s cap %d: max|q/q0 - 1| %.1e over 40 steps\n", rec, az, rat, cap, dmax)
        @test dmax < 1e-12
    end

    # a sharp field with families, sedimentation and a flow through the axis: mass closes to the
    # ground ledger, nothing goes negative, the ratio stays inside its initial range
    @testset "conservation, positivity, ratio bound: $(rec)/$(az)" for (rec, az) in
            ((:dg, :wenoz), (:plm, :wenoz), (:dg, :up7), (:dg, :plm))
        g = wr_grid(30.0e3, 4, 9.0e3, 3)
        w = WR.WTRingWork(g, 3, [WR.WTFamily([1, 2]), WR.WTFamily([3])]; reconstruction = rec,
                          azimuthal = az)
        nz, nc = g.nz, g.ncol
        ρ = [1.0 * exp(-g.az.xg[k] / 8000.0) for k in 1:nz, c in 1:nc]
        x(c) = wr_r(g, c) * cos(g.lam[c]); y(c) = wr_r(g, c) * sin(g.lam[c])
        hat = [(hypot(x(c) + 4000.0, y(c) - 1500.0) < 6000.0 && 2000.0 < g.az.xg[k] < 6000.0) ? 1.0 : 0.0
               for k in 1:nz, c in 1:nc]
        U = [1.0e-3 .* hat .* ρ, 1.0e-3 .* hat .* ρ .* [1.0e5 * (1 + 0.5 * sin(g.lam[c])) for k in 1:nz, c in 1:nc],
             3.0e-4 .* ρ .* [exp(-((g.az.xg[k] - 5000.0) / 1500.0)^2) * (1 + cos(3 * g.lam[c])) for k in 1:nz, c in 1:nc]]
        r0 = extrema(U[2][hat.>0] ./ U[1][hat.>0])
        Wf = [fill(5.0, nz, nc), fill(5.0, nz, nc), nothing]        # equal speeds: n/q bounded
        # a wall-tangent cross-axis current (streamfunction) plus an axisymmetric overturning
        # (divergent: out low, in aloft) closed by the vertical sweep; ρ_d follows the fluxes
        Ψ(r, λ) = 9.0 * r * sin(λ - 0.4) * max(0.0, 1 - (r / 30.0e3)^2)^2
        Gr, Gl = wr_psi_fluxes(g, Ψ; scale = z -> exp(-z / 8000.0))
        for s in 1:g.nseg, k in 1:nz
            rf = g.ar.xf[g.sf[s]]
            Gr[k, s] += (g.sb[s] - g.sa[s]) * rf * 4.0 * sin(pi * rf / 30.0e3) * cos(pi * g.az.xg[k] / 9000.0)
        end
        Gz = zeros(nz + 1, nc)
        for c in 1:nc, k in 1:nz
            Gz[k+1, c] = Gz[k, c] - g.az.h[k] * WR._wtr_hdiv(g, Gr, Gl, k, c)
        end
        Gz[end, :] .= 0.0
        dt = 3.0
        m0 = sum(wr_total(U[m], g) for m in (1, 3))
        bud = 0.0; mn = 0.0; rout = 0.0
        for n in 1:50
            WR.wt_set_fluxes!(w, Gr, Gl, Gz, ρ)
            before = sum(wr_total(U[m], g) for m in (1, 3))
            WR.wt_ssprk3!(U, w, Wf, dt)
            after = sum(wr_total(U[m], g) for m in (1, 3))
            out = dt * sum(g.area[c] * (w.Fsed[1][1, c] + w.Fsed[3][1, c]) for c in 1:nc)
            ρ = copy(w.rhod_end)
            bud = max(bud, abs(after - before + out) / m0)
            mn = min(mn, minimum(minimum.(U)))
            for c in 1:nc, k in 1:nz
                U[1][k, c] > 1.0e-12 * maximum(U[1]) || continue
                rr = U[2][k, c] / U[1][k, c]
                rout = max(rout, max(r0[1] - rr, rr - r0[2], 0.0) / r0[2])
            end
        end
        @printf("  %s/%s: per-step budget %.1e, min %.1e, ratio excursion %.1e, net cells %d, DG fallback %d/%d\n",
                rec, az, bud, mn, rout, w.net_cells[1], w.dg_fallback[1], w.dg_cells[1])
        @test bud < 1e-13
        @test mn >= 0.0
        @test rout < 1e-12
    end

    # one revolution of a smooth wave on equal rings (pure azimuthal transport): the order
    # (dt ∝ h^(p/3) so SSP-RK3's error falls below the spatial one; PLM is clipped at the
    # extrema of the wave, its production 1-D orders 1.5-1.7)
    @testset "azimuthal convergence order ($(az))" for (az, pmin, pe) in ((:wenoz, 4.5, 2 / 3), (:up7, 6.0, 4 / 3), (:plm, 1.5, 0.0))
        errs = Float64[]; Ns = (32, 64, 128)
        for N in Ns
            g = WR.WTRingGrid(30.0e3, 1, [N, N, N], [0.0, 0.0, 0.0], WR.WTAxis(0.0, 1000.0, 1))
            w = WR.WTRingWork(g, 1, [WR.WTFamily([1])]; azimuthal = az, reconstruction = :plm)
            Ω = 1.0e-3; T = 2π / Ω
            h = 2π / N
            dt0 = 0.3 * (h / (2π / 32))^pe * h / Ω
            nst = ceil(Int, T / dt0); dt = T / nst
            Gl = [Ω * (g.ar.xf[g.row[c]+1]^2 - g.ar.xf[g.row[c]]^2) / 2 for k in 1:g.nz, c in 1:g.ncol]
            mean(c, t) = 1 + 0.5 * sin(2 * (g.lam[c] - Ω * t)) * sin(h) / h
            U = [[mean(c, 0.0) for k in 1:g.nz, c in 1:g.ncol]]
            ρ = ones(g.nz, g.ncol)
            for n in 1:nst
                WR.wt_set_fluxes!(w, zeros(g.nz, g.nseg), Gl, zeros(g.nz + 1, g.ncol), ρ)
                WR.wt_ssprk3!(U, w, Union{Nothing,Matrix{Float64}}[nothing], dt)
            end
            ex = [mean(c, T) for k in 1:g.nz, c in 1:g.ncol]
            push!(errs, sqrt(sum(abs2, U[1] .- ex) / sum(abs2, ex .- 1)))
        end
        p = [log2(errs[j] / errs[j+1]) for j in 1:2]
        @printf("  azimuthal %s: L2 %.2e %.2e %.2e at N = %s, orders %.2f %.2f\n", az, errs..., Ns, p...)
        @test p[end] > pmin
    end

    # translation across the axis (a streamfunction flow, wall-tangent, uniform at 10 m/s inside
    # 100 km): the same problem through the offline prototype (tools/.../rlr_radial/d_core.jl,
    # G0, WENO-Z, profile mortar, the same fluxes and steps) gave L2 1.895644e-01 at nc = 10 and
    # 9.395320e-02 at nc = 15 (scratch run, 2026-12-13; RESULTS.txt of the build)
    @testset "translation across the axis against the prototype (nc $(nc))" for (nc, L2p) in ((10, 1.895644e-01), (15, 9.395320e-02))
        R = 150.0e3; Uc = 10.0; T = 10000.0
        gt(r) = r <= 100e3 ? 1.0 : r >= R ? 0.0 : cos(0.5π * (r - 100e3) / 50e3)^2
        ψ(r, λ) = Uc * r * sin(λ) * gt(r)
        blob(xx, yy) = (d = hypot(xx + 50e3, yy); d < 30e3 ? cos(0.5π * d / 30e3)^2 : 0.0)
        g = WR.WTRingGrid(R, nc, wr_rule(WR.WT_NQ * nc)..., WR.WTAxis(0.0, 1000.0, 1))
        w = WR.WTRingWork(g, 1, [WR.WTFamily([1])]; azimuthal = :wenoz, reconstruction = :dg)
        Gr, Gl = wr_psi_fluxes(g, ψ)
        Gz = zeros(g.nz + 1, g.ncol)
        ρ = ones(g.nz, g.ncol)
        WR.wt_set_fluxes!(w, Gr, Gl, Gz, ρ)
        WR._wt_par!(WR._wt_ph_rhoend!, w, g.ncol, false, 1.0)
        c1 = WR.wt_courant(w, Union{Nothing,Matrix{Float64}}[nothing], 1.0)
        nst = ceil(Int, T / (0.4 / c1)); dt = T / nst
        # sector means at the ring radius (8-point midpoint rule across the sector), as the prototype
        cm(c, f) = (h = 2π / g.N[g.row[c]]; sum(f(wr_r(g, c), g.lam[c] - 0.5h + (j - 0.5) * h / 8) for j in 1:8) / 8)
        U = [[cm(c, (r, λ) -> blob(r * cos(λ), r * sin(λ))) for k in 1:g.nz, c in 1:g.ncol]]
        m0 = wr_total(U[1], g)
        mn = 0.0
        for n in 1:nst
            WR.wt_set_fluxes!(w, Gr, Gl, Gz, ρ)
            WR.wt_ssprk3!(U, w, Union{Nothing,Matrix{Float64}}[nothing], dt)
            mn = min(mn, minimum(U[1]))
            ρ = copy(w.rhod_end)
        end
        q = U[1][1, :] ./ ρ[1, :]
        ex = [blob(wr_r(g, c) * cos(g.lam[c]) - Uc * T, wr_r(g, c) * sin(g.lam[c])) for c in 1:g.ncol]
        vol = g.area
        L2 = sqrt(sum(vol .* (q .- ex) .^ 2) / sum(vol .* ex .^ 2))
        @printf("  translation nc %d (%d columns, %d steps): L2 %.6e (prototype %.6e, rel diff %.1e), peak %.4f, min %.1e, mass %.1e\n",
                nc, g.ncol, nst, L2, L2p, abs(L2 / L2p - 1), maximum(q), mn, wr_total(U[1], g) / m0 - 1)
        @test abs(L2 / L2p - 1) < 1e-6
        @test mn >= 0.0
        @test abs(wr_total(U[1], g) / m0 - 1) < 1e-13
    end

    # An axisymmetric problem: the RLR transport with the FV vertical IS the production
    # axisymmetric FV transport ring by ring (the mortar of equal-valued rings, the closure of
    # an axisymmetric increment, the families and the sedimentation all reduce to it); with the
    # DG vertical it is compared with the production axisymmetric DG (DG in r and z)
    @testset "an axisymmetric field: RLR against the production axisymmetric transport" begin
        nc, ncz = 4, 3
        R = 30.0e3; H = 9.0e3
        g = wr_grid(R, nc, H, ncz)
        ga = WR.WTGrid(WR.WTAxis(0.0, R, nc; cylindrical = true), WR.WTAxis(0.0, H, ncz))
        nz, nx = g.nz, g.nr
        # an overturning (up near the axis) whose dry density changes, a rain blob on the axis
        # with number, a cloud layer, rain falling
        rz(i, k) = (ga.ax.xg[i], ga.az.xg[k])
        ρa = [1.1 * exp(-rz(i, k)[2] / 8000.0) for k in 1:nz, i in 1:nx]
        ρb = ρa .* [1 + 2.0e-5 * cos(pi * rz(i, k)[1] / R) * sin(pi * rz(i, k)[2] / H) for k in 1:nz, i in 1:nx]
        rhou = [ρa[k, i] * 6.0 * sin(pi * rz(i, k)[1] / R) * cos(pi * rz(i, k)[2] / H) for k in 1:nz, i in 1:nx]
        blobq = [exp(-(rz(i, k)[1] / 6000.0)^2 - ((rz(i, k)[2] - 4000.0) / 1200.0)^2) for k in 1:nz, i in 1:nx]
        U0a = [1.0e-3 .* blobq .* ρa, 1.0e2 .* blobq .* ρa, 3.0e-4 .* ρa .* [exp(-((rz(i, k)[2] - 6000.0) / 900.0)^2) for k in 1:nz, i in 1:nx]]
        Wa = [fill(4.0, nz, nx), fill(3.0, nz, nx), nothing]
        ring(A) = [A[k, g.row[c]] for k in 1:size(A, 1), c in 1:g.ncol]
        fams = [WR.WTFamily([1, 2]), WR.WTFamily([3])]
        dt = 4.0; nstep = 30
        function run_axi(rec)
            wa = WR.WTWork(ga, 3, fams; reconstruction = rec, ratio_reconstruction = :limited)
            Ua = [copy(u) for u in U0a]
            ra = copy(ρa)
            for n in 1:nstep
                WR.wt_face_values_x!(wa.Gx0, rhou, ga)
                wa.Gx0 .*= ga.ax.a'
                rb = n % 2 == 1 ? ρb : ρa
                WR.wt_mass_closure!(wa, ra, rb, dt)
                WR.wt_ssprk3!(Ua, wa, Wa, dt)
                ra = copy(wa.rhod_end)
            end
            return Ua
        end
        function run_rlr(rec, az)
            w = WR.WTRingWork(g, 3, fams; reconstruction = rec, azimuthal = az, ratio_reconstruction = :limited)
            U = [ring(u) for u in U0a]
            Wr = [ring(Wa[1]), ring(Wa[2]), nothing]
            ra = ring(ρa)
            fx = zeros(nz, nx + 1)
            WR.wt_face_values_x!(fx, rhou, ga)
            fx .*= ga.ax.a'
            for n in 1:nstep
                for s in 1:g.nseg, k in 1:nz
                    w.Gr0[k, s] = fx[k, g.sf[s]] * (g.sb[s] - g.sa[s])
                end
                w.Gl0 .= 0.0
                rb = ring(n % 2 == 1 ? ρb : ρa)
                WR.wt_mass_closure!(w, ra, rb, dt)
                WR.wt_ssprk3!(U, w, Wr, dt)
                ra = copy(w.rhod_end)
            end
            return U, w
        end
        rel(A, B) = maximum(abs.(A .- B)) / maximum(abs, B)
        Ufv = run_axi(:plm); Udg = run_axi(:dg)
        for az in (:wenoz, :up7, :plm)
            Ur, _ = run_rlr(:plm, az)
            d = maximum(rel(Ur[m], ring(Ufv[m])) for m in 1:3)
            @printf("  axisymmetric, RLR FV vertical (%s) vs production axisym FV: %.1e (max rel, 3 moments)\n", az, d)
            @test d < 1e-12
        end
        Ur, w = run_rlr(:dg, :wenoz)
        spread = maximum(maximum(abs(Ur[m][k, c] - Ur[m][k, g.off[g.row[c]]+1]) for k in 1:nz, c in 1:g.ncol) /
                         maximum(abs, Ur[m]) for m in 1:3)
        L2(A, B) = sqrt(sum(abs2, A .- B) / sum(abs2, B))
        dd = [L2(Ur[m], ring(Udg[m])) for m in 1:3]
        df = [L2(ring(Ufv[m]), ring(Udg[m])) for m in 1:3]
        dr = [L2(Ur[m], ring(Ufv[m])) for m in 1:3]
        @printf("  axisymmetric, RLR DG vertical: ring spread %.1e; rel L2 vs axisym DG %.2e %.2e %.2e; axisym FV vs axisym DG %.2e %.2e %.2e; RLR DG vs axisym FV %.2e %.2e %.2e\n",
                spread, dd..., df..., dr...)
        @test spread < 1e-12
        # FV in r, DG in z: closer to the production DG than the all-FV production transport is
        @test all(dd .<= df)
    end

    # the horizontal water-mixing leg on the rings: conservative, positive, the production
    # axisymmetric diffusion on an axisymmetric field, and its azimuthal (mortar) consistency
    @testset "ring horizontal diffusion" begin
        nc, ncz = 4, 2
        R = 30.0e3; H = 4.0e3
        g = wr_grid(R, nc, H, ncz)
        ga = WR.WTGrid(WR.WTAxis(0.0, R, nc; cylindrical = true), WR.WTAxis(0.0, H, ncz))
        K = 2.0e3; dt = 20.0
        # axisymmetric: equal to the production cylinder's leg ring by ring
        fa = [exp(-(ga.ax.xg[i] / 8000.0)^2) * (1 + 0.1 * ga.az.xg[k] / H) for k in 1:g.nz, i in 1:g.nr]
        Ua = [copy(fa)]
        hda = WR.WTHDiff(ga, 1)
        WR.wt_horizontal_diffusion!(Ua, hda, fill(K, g.nz, g.nr), dt)
        Ur = [[fa[k, g.row[c]] for k in 1:g.nz, c in 1:g.ncol]]
        hd = WR.WTRingHDiff(g, 1)
        WR.wt_horizontal_diffusion!(Ur, hd, fill(K, g.nz, g.ncol), dt)
        d = maximum(abs(Ur[1][k, c] - Ua[1][k, g.row[c]]) for k in 1:g.nz, c in 1:g.ncol) / maximum(abs, fa)
        @printf("  ring diffusion, axisymmetric field vs production cylinder: %.1e\n", d)
        @test d < 1e-13
        # a sharp, non-axisymmetric field: conservation to rounding, positivity, the energy
        # partner telescopes
        x(c) = wr_r(g, c) * cos(g.lam[c]); y(c) = wr_r(g, c) * sin(g.lam[c])
        f0 = [hypot(x(c) - 3000.0, y(c) + 2000.0) < 5000.0 ? 1.0 : 0.0 for k in 1:g.nz, c in 1:g.ncol]
        U = [copy(f0)]
        ns = WR.wt_horizontal_diffusion!(U, hd, fill(K, g.nz, g.ncol), 200.0)
        cons = abs(wr_total(U[1], g) / wr_total(f0, g) - 1)
        dE = zeros(g.nz, g.ncol); e = [1.0e3 * (1 + 0.1 * sin(g.lam[c])) for k in 1:g.nz, c in 1:g.ncol]
        WR.wt_horizontal_diffusion_energy_increment!(dE, hd, 1, e, 200.0)
        etot = abs(wr_total(dE, g)) / sum(abs.(dE) .* [g.area[c] * g.az.h[k] for k in 1:g.nz, c in 1:g.ncol])
        @printf("  ring diffusion: %d applications, mass %.1e, min %.1e, energy partner total %.1e\n",
                ns, cons, minimum(U[1]), etot)
        @test cons < 1e-14 && minimum(U[1]) >= 0.0 && etot < 1e-13
        # consistency on SUB-CELL MEANS (the values the operator is written for): ∇²(r²) = 4 and
        # ∇²(r² cos 2λ) = 0 (r² over a sub-cell has the mean (r_L² + r_R²)/2; cos 2λ over a
        # sector of width h the mean cos 2λ_c sin h / h)
        rm2(c) = 0.5 * (g.ar.xf[g.row[c]]^2 + g.ar.xf[g.row[c]+1]^2)
        az2(c) = (h = 2π / g.N[g.row[c]]; cos(2 * g.lam[c]) * sin(h) / h)
        lap(f) = (V = [[f(c) for k in 1:g.nz, c in 1:g.ncol]]; V0 = copy(V[1]);
                  WR.wt_horizontal_diffusion!(V, hd, fill(1.0, g.nz, g.ncol), 1.0); V[1] .- V0)
        inner = [c for c in 1:g.ncol if g.row[c] < g.nr]           # away from the wall
        t0 = lap(rm2); th = lap(c -> rm2(c) * az2(c))
        e0 = maximum(abs(t0[1, c] - 4.0) for c in inner) / 4.0
        eh = maximum(abs(th[1, c]) for c in inner) / 4.0
        # off the axis ring (ring 1's N_1 wedges have no inner face: an axis error the mortar flux
        # does not touch, 0.61 of lap(r²) under either flux) the default midpoint-interpolated
        # mortar flux (variant L) is consistent to 0.003-0.10 (the sector-mean flux: 0.16-0.56)
        eo = maximum(abs(th[1, c]) for c in inner if g.row[c] > 1) / 4.0
        @printf("  ring diffusion consistency (interior rings): lap(r^2) rel err %.2e; lap(r^2 cos 2l) %.2e of lap(r^2), %.2e off the axis ring\n", e0, eh, eo)
        @test e0 < 1e-10
        @test eo < 0.11
    end

    @testset "a threaded step is bitwise the serial one; the step allocates nothing" begin
        g = wr_grid(30.0e3, 4, 9.0e3, 3)
        mk() = WR.WTRingWork(g, 3, [WR.WTFamily([1, 2]), WR.WTFamily([3])]; reconstruction = :dg)
        rhou, rhov, ra, rb = wr_flow(g)
        U0 = [1.0e-3 .* ra .* [exp(-(wr_r(g, c) / 8000.0)^2) * (1 + 0.5 * cos(g.lam[c])) for k in 1:g.nz, c in 1:g.ncol],
              zeros(g.nz, g.ncol), 2.0e-4 .* ra]
        U0[2] .= 1.0e5 .* U0[1]
        Wf = [fill(3.0, g.nz, g.ncol), fill(2.0, g.nz, g.ncol), nothing]
        res = Vector{Vector{Matrix{Float64}}}()
        for (thr, nch) in ((false, 0), (true, 7))
            w = mk(); w.nchunk[] = nch
            U = [copy(u) for u in U0]
            for n in 1:5
                WR.wt_ring_first_guess!(w, rhou, rhov; threaded = thr)
                WR.wt_mass_closure!(w, ra, rb, 2.0; threaded = thr)
                WR.wt_ssprk3!(U, w, Wf, 2.0; threaded = thr)
            end
            push!(res, U)
        end
        @test all(res[1][m] == res[2][m] for m in 1:3)
        a = wr_step_allocs(mk(), [copy(u) for u in U0], rhou, rhov, ra, rb, Wf)
        @printf("  allocations of one first guess + closure + step: %d bytes\n", a)
        @test a == 0
    end
end
