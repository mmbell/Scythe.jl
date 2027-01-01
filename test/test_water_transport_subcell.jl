# test_water_transport_subcell.jl -- the default DG limiter `dg_limiter = :subcell` (one continuous
# factor per sub-cell on the corrections F_DG - F_FV that take water from it): mass, sign, a bounded
# family ratio, and the mirror symmetry an order-dependent element flag does not keep.
using Test
using Scythe
using Random
const WSC = Scythe
const SRC_C = 2.2e-5   # kg^(2/3) m^-2 s^-1: the source 5e-8 kg/m3 per 0.5 s step at rho_c = 1e-7 kg/m3 of the RLR bubble

@testset "DG sub-cell limiter (:subcell)" begin
    @testset "theta: bounds and continuity" begin
        f = WSC._wt_subcell_theta
        @test f(1.0, 0.1, 0.0, 0.0, 1.0) == 1.0          # nothing drawn
        @test f(0.0, 0.0, 1.0, 0.0, 1.0) == 0.0          # a hole gives nothing
        @test f(1.0, 2.0, 1.0, 0.0, 1.0) == 0.0          # the FV ledger already takes it all
        @test f(1.0, 0.2, 0.3, 0.0, 1.0) == 1.0
        @test f(1.0, 0.5, 1.0, 0.0, 1.0) ≈ 0.5
        u = range(1.0e-9, 2.0; length = 4001); t = f.(u, 0.5, 1.0, 0.1, 1.0)
        @test all(diff(t) .>= 0) && maximum(diff(t)) < 1.0e-3
    end

    @testset "x-z slice, sharp cloud in a mirror-symmetric cell: mirror, mass, sign, ratio" begin
        Lx = 24000.0; Lz = 12000.0
        g = WSC.WTGrid(WSC.WTAxis(0.0, Lx, 16; periodic = true), WSC.WTAxis(0.0, Lz, 16))
        hc = g.nx ÷ 2
        P = [4.0 * Lx / 2pi * sin(2pi * (g.ax.xf[f] - Lx / 2) / Lx) * sin(pi * g.az.xf[k] / Lz) for k in 1:g.nz+1, f in 1:g.nx+1]
        for f in 1:hc, k in 1:g.nz+1; P[k, g.nx+2-f] = -P[k, f]; end
        P[:, [1, hc + 1, g.nx + 1]] .= 0.0; P[[1, end], :] .= 0.0
        Gx = [-(P[k+1, f] - P[k, f]) / g.az.h[k] for k in 1:g.nz, f in 1:g.nx+1]
        Gz = [(P[k, i+1] - P[k, i]) / g.ax.h[i] for k in 1:g.nz+1, i in 1:g.nx]
        q = [abs(g.ax.xg[i] - Lx / 2) < 4100 && 2000 < g.az.xg[k] < 5000 ? 1.0e-3 : 0.0 for k in 1:g.nz, i in 1:g.nx]
        q[:, hc+1:end] .= q[:, hc:-1:1]
        w = WSC.WTWork(g, 2, [WSC.WTFamily([1, 2])]; reconstruction = :dg, dg_limiter = :subcell, ratio_reconstruction = :limited)
        U = [copy(q), q .* 1.0e7]; m0 = WSC.wt_total(U[1], g); mn = 0.0
        WSC.wt_set_fluxes!(w, Gx, Gz, ones(g.nz, g.nx))
        W = Vector{Union{Nothing,Matrix{Float64}}}([nothing, nothing])
        for n in 1:150
            WSC.wt_ssprk3!(U, w, W, 5.0); mn = min(mn, minimum(U[1]), minimum(U[2])); copyto!(w.rhod_a, w.rhod_end)
        end
        @test w.dg_fallback[1] > 0                        # the limiter acted
        @test maximum(abs, U[1] .- U[1][:, end:-1:1]) < 1.0e-12 * maximum(U[1])
        @test abs(WSC.wt_total(U[1], g) / m0 - 1) < 1.0e-12
        @test mn >= 0.0
        wet = U[1] .> 1.0e-15
        @test maximum(abs, U[2][wet] ./ U[1][wet] ./ 1.0e7 .- 1) < 1.0e-9
    end

    # Moments whose content is SUBNORMAL (below 2.2e-308) while the mass is not: found in a 24 h TC (ice
    # volume moments, -6e-314). A moment left out of the family's fastest fall may lose more than it
    # holds, by 1e-6 of the field; counted, what is left is a few units in the last place.
    @testset "a subnormal moment keeps its sign" begin
        g = WSC.WTGrid(WSC.WTAxis(0.0, 36.0e3, 12; periodic = true), WSC.WTAxis(0.0, 3.0e3, 4))
        rng = Random.MersenneTwister(1); worst = 0.0
        for trial in 1:200
            ψ = 6.0e2 .* randn(rng, g.nz + 1, g.nx + 1); ψ[[1, end], :] .= 0.0; ψ[:, end] .= ψ[:, 1]
            Gx = [-(ψ[k+1, f] - ψ[k, f]) / g.az.h[k] for k in 1:g.nz, f in 1:g.nx+1]
            Gz = [(ψ[k, i+1] - ψ[k, i]) / g.ax.h[i] for k in 1:g.nz+1, i in 1:g.nx]
            u = [rand(rng) < 0.3 ? 0.0 : 1.0e-3 * rand(rng)^6 for k in 1:g.nz, i in 1:g.nx]
            U = [u, 1.0e-303 .* u .* rand(rng, g.nz, g.nx)]
            W = Union{Nothing,Matrix{Float64}}[fill(0.5, g.nz, g.nx), 8.0 .* rand(rng, g.nz, g.nx)]
            w = WSC.WTWork(g, 2, [WSC.WTFamily([1, 2])]; reconstruction = :dg, dg_limiter = :subcell, ratio_reconstruction = :limited)
            WSC.wt_set_fluxes!(w, Gx, Gz, ones(g.nz, g.nx)); copyto!(w.rhod_end, w.rhod_a)
            WSC.wt_ssprk3!(U, w, W, 0.48 / WSC.wt_courant(w, W, 1.0))
            @test minimum(U[1]) >= 0.0
            worst = min(worst, minimum(U[2]))
        end
        @test worst > -1.0e-321
        # the ring transport takes the same fraction
        rg = WSC.WTRingGrid(9.0e3, 1, [8, 12, 16], zeros(3), WSC.WTAxis(0.0, 3.0e3, 1))
        frac(lim) = (w = WSC.WTRingWork(rg, 2, [WSC.WTFamily([1, 2])]; reconstruction = :dg, dg_limiter = lim);
            fill!(w.Fs[1], 0.0); fill!(w.Fs[2], 1.0e-310);
            WSC._wtr_sedfrac(w, w.families[1], [fill(1.0e-3, 3, 36), fill(1.0e-310, 3, 36)], 1, 1, 1.0))
        @test frac(:subcell) ≈ 1 / rg.az.h[1] && frac(:mood_outflow) == 0.0
    end

    @testset "the FV transport takes no DG limiter: the same bits under every name" begin
        g = WSC.WTGrid(WSC.WTAxis(0.0, 36.0e3, 12; periodic = true), WSC.WTAxis(0.0, 3.0e3, 4))
        run(lim) = begin
            rng = Random.MersenneTwister(2)
            ψ = 6.0e2 .* randn(rng, g.nz + 1, g.nx + 1); ψ[[1, end], :] .= 0.0; ψ[:, end] .= ψ[:, 1]
            u = [rand(rng) < 0.3 ? 0.0 : 1.0e-3 * rand(rng)^6 for k in 1:g.nz, i in 1:g.nx]
            U = [u, 1.0e7 .* u .* rand(rng, g.nz, g.nx)]
            W = Union{Nothing,Matrix{Float64}}[fill(5.0, g.nz, g.nx), fill(3.0, g.nz, g.nx)]
            w = WSC.WTWork(g, 2, [WSC.WTFamily([1, 2])]; reconstruction = :plm, dg_limiter = lim, ratio_reconstruction = :limited)
            WSC.wt_set_fluxes!(w, [-(ψ[k+1, f] - ψ[k, f]) / g.az.h[k] for k in 1:g.nz, f in 1:g.nx+1],
                               [(ψ[k, i+1] - ψ[k, i]) / g.ax.h[i] for k in 1:g.nz+1, i in 1:g.nx], ones(g.nz, g.nx))
            copyto!(w.rhod_end, w.rhod_a); dt = 0.45 / WSC.wt_courant(w, W, 1.0)
            for _ in 1:20; WSC.wt_ssprk3!(U, w, W, dt); end
            U
        end
        @test run(:subcell) == run(:mood_outflow)
    end

    # rings: N = 4 + 4i, the origin advancing half a spacing per ring
    ringgrid(R, nc, H, ncz) = (N = [4 + 4i for i in 1:3nc];
        WSC.WTRingGrid(R, nc, N, [0.5 * (2pi / N[i]) * (i - 1) for i in 1:3nc], WSC.WTAxis(0.0, H, ncz)))
    # an axisymmetric overturning, up at the axis; Gz closes the continuity of a steady density
    function overturn(g, R, H, wmax)
        Gr = zeros(g.nz, g.nseg); Gl = zeros(g.nz, g.ncol); Gz = zeros(g.nz + 1, g.ncol)
        for s in 1:g.nseg, k in 1:g.nz
            rf = g.ar.xf[g.sf[s]]
            Gr[k, s] = -(g.sb[s] - g.sa[s]) * rf * wmax * R / 2H * sin(pi * rf / R) * cos(pi * g.az.xg[k] / H)
        end
        for c in 1:g.ncol, k in 1:g.nz
            Gz[k+1, c] = Gz[k, c] - g.az.h[k] * WSC._wtr_hdiv(g, Gr, Gl, k, c)
        end
        Gz[end, :] .= 0.0
        return Gr, Gl, Gz
    end

    # THE CLOUD BASE ON A RING. A sub-cell under a sharp cloud base holds a trace of cloud; the
    # model's condensation there goes like rho_c^(1/3) (fixed droplet number), which multiplies a
    # difference by 1 + source/(3 rho_c) per step. The on/off flag holds the sub-cell at the trace
    # (DG flux drains it, the flag switches the drain off) and a difference round the ring grows from
    # rounding; the continuous factor returns the sub-cell to the same content every step.
    @testset "rings: a difference round the ring at a cloud base ($(lim))" for lim in (:mood_outflow, :subcell)
        R = 12.0e3; H = 6.0e3
        g = ringgrid(R, 2, H, 4); Gr, Gl, Gz = overturn(g, R, H, 2.0)
        w = WSC.WTRingWork(g, 1, [WSC.WTFamily([1])]; reconstruction = :dg, dg_limiter = lim)
        rho = ones(g.nz, g.ncol); kb = 5                        # level 5: the middle of element 2
        U = [[k > kb ? 1.0e-3 : k == kb ? 1.0e-7 * (1 + 1.0e-13 * cos(g.lam[c])) : 0.0 for k in 1:g.nz, c in 1:g.ncol]]
        dt = 0.5; big = 0.0
        for n in 1:120
            for c in 1:g.ncol, k in kb:g.nz
                U[1][k, c] += dt * SRC_C * cbrt(U[1][k, c])
            end
            WSC.wt_set_fluxes!(w, Gr, Gl, Gz, rho)
            WSC.wt_ssprk3!(U, w, [nothing], dt)
            for i in 1:g.nr, k in 1:g.nz
                x = view(U[1], k, g.off[i]+1:g.off[i]+g.N[i]); big = max(big, maximum(x) - minimum(x))
            end
        end
        @info "cloud base on a ring" lim big trace = U[1][kb, 1]
        lim === :subcell ? (@test big < 1.0e-16) : (@test big > 1.0e-12)
        @test w.dg_fallback[1] > 0
    end

    @testset "rings: mass and the sign of every moment ($(az))" for az in (:wenoz, :up7, :plm)
        R = 30.0e3; H = 9.0e3
        g = ringgrid(R, 4, H, 3); nz, nc = g.nz, g.ncol
        w = WSC.WTRingWork(g, 2, [WSC.WTFamily([1, 2])]; reconstruction = :dg, dg_limiter = :subcell, azimuthal = az)
        Gr, Gl, Gz = overturn(g, R, H, 4.0)
        psi(r, l) = 9.0 * r * sin(l - 0.4) * max(0.0, 1 - (r / R)^2)^2      # a current across the axis
        for s in 1:g.nseg
            r = g.ar.xf[g.sf[s]]; Gr[:, s] .+= psi(r, g.sb[s]) - psi(r, g.sa[s])
        end
        for c in 1:nc
            i = g.row[c]; lf = g.lam[c] + pi / g.N[i]
            Gl[:, c] .+= psi(g.ar.xf[i], lf) - psi(g.ar.xf[i+1], lf)
        end
        xy(c) = (g.ar.xg[g.row[c]] * cos(g.lam[c]), g.ar.xg[g.row[c]] * sin(g.lam[c]))
        hat = [hypot(xy(c)[1] + 4000.0, xy(c)[2] - 1500.0) < 6000.0 && 2000.0 < g.az.xg[k] < 6000.0 for k in 1:nz, c in 1:nc]
        U = [1.0e-3 .* hat, 1.0e2 .* hat .* [1 + 0.5 * sin(g.lam[c]) for k in 1:nz, c in 1:nc]]
        for Wf in ([nothing, nothing], [fill(5.0, nz, nc), fill(3.0, nz, nc)])
            V = copy.(U); rho = ones(nz, nc); mn = 0.0; bud = 0.0; m0 = WSC.wt_total(V[1], g)
            for n in 1:60
                WSC.wt_set_fluxes!(w, Gr, Gl, Gz, rho)
                b = WSC.wt_total(V[1], g)
                WSC.wt_ssprk3!(V, w, Vector{Union{Nothing,Matrix{Float64}}}(Wf), 3.0); rho = copy(w.rhod_end)
                bud = max(bud, abs(WSC.wt_total(V[1], g) - b + 3.0 * sum(g.area[c] * w.Fsed[1][1, c] for c in 1:nc)) / m0)
                mn = min(mn, minimum(minimum.(V)))
            end
            @test mn >= 0.0
            @test bud < 1.0e-13
        end
    end
end
