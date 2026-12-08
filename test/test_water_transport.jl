# test_water_transport.jl -- F0: the sub-cell finite-volume water transport (src/water_transport.jl)
# on its own, no model coupling. Ports the 1-D prototype's tests
# (tools/hydrometeor_transport_proto/run_tests.jl; reference/session_2026-11_psd_aerosol/
# hydrometeor_transport/results_all.txt) and adds the 2-D x-z tests. Each property is asserted
# ONCE over a sweep.

using Test
using Scythe
using Springsteel
using LinearAlgebra
using Printf

const WT = Scythe
const WW = Union{Nothing,Matrix{Float64}}

# A column (1-D) problem on the vertical axis: one horizontal spline cell, no horizontal flow.
function wt_column(N, L; periodic = true, nmom = 1, families = [WT.WTFamily([1])],
                   reconstruction = :plm)
    ax = WT.WTAxis(0.0, 1000.0, 1; periodic = true)
    az = WT.WTAxis(0.0, L, N; periodic = periodic)
    g = WT.WTGrid(ax, az)
    return g, WT.WTWork(g, nmom, families; reconstruction)
end

# uniform vertical mass flux ρ_d w with ρ_d = 1 (lid/ground faces zero when not periodic)
function wt_uniform_w!(work, w)
    g = work.grid
    Gx = zeros(g.nz, g.nx + 1)
    Gz = fill(w, g.nz + 1, g.nx)
    if !g.az.periodic
        Gz[1, :] .= 0.0; Gz[end, :] .= 0.0
    end
    WT.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
end

# exact sub-cell means of f(z) by 8-point Gauss
function wt_cellmeans(az::WT.WTAxis, f)
    ξ = (-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
         0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363)
    ω = (0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
         0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763)
    [sum(ω[j] * f(0.5 * (az.xf[i] + az.xf[i+1]) + 0.5 * az.h[i] * ξ[j]) for j in 1:8) / 2
     for i in 1:az.n]
end

wt_allocs_closure(work, ra, rb) = @allocations WT.wt_mass_closure!(work, ra, rb, 0.5)
wt_allocs_step(U, work, W) = @allocations WT.wt_ssprk3!(U, work, W, 0.5)
wt_allocs_hdiff(U, hd, K, dt) = @allocations WT.wt_horizontal_diffusion!(U, hd, K, dt)
wt_allocs_hdiff_e(dE, hd, e, dt) = @allocations WT.wt_horizontal_diffusion_energy_increment!(dE, hd, 2, e, dt)

relL2(u, ue, h) = sqrt(sum(h .* (u .- ue) .^ 2) / sum(h .* ue .^ 2))
pdist(x, x0, L) = abs(mod(x - x0 + L / 2, L) - L / 2)

@testset "water transport (sub-cell FV, F0)" begin

    @testset "sub-cell geometry is the mish quadrature" begin
        nbad = 0
        for (xmin, xmax, nc) in ((0.0, 150e3, 75), (-3.0, 7.0, 4), (0.0, 25e3, 100))
            ax = WT.WTAxis(xmin, xmax, nc)
            sp = Springsteel.CubicBSpline.SplineParameters(xmin = xmin, xmax = xmax,
                     num_cells = nc, BCL = Springsteel.CubicBSpline.R0,
                     BCR = Springsteel.CubicBSpline.R0)
            s = Springsteel.CubicBSpline.Spline1D(sp)
            nbad += maximum(abs.(ax.xg .- s.mishPoints)) > 1e-9 * (xmax - xmin)
            nbad += abs(sum(ax.h) - (xmax - xmin)) > 1e-12 * (xmax - xmin)
            nbad += maximum(abs.(diff(ax.xf) .- ax.h)) > 1e-9 * (xmax - xmin)
            # each Gauss point lies inside its own sub-cell
            nbad += count(i -> !(ax.xf[i] < ax.xg[i] < ax.xf[i+1]), 1:ax.n)
            # Σ h f(xg) is the spline quadrature: exact for a quintic on each cell
            f(x) = (x - xmin)^5 / (xmax - xmin)^5
            Δ = (xmax - xmin) / nc
            nbad += abs(sum(ax.h .* f.(ax.xg)) - (xmax - xmin) / 6) > 1e-10 * (xmax - xmin)
        end
        @test nbad == 0
    end

    @testset "face interpolation of mish values is P2-exact" begin
        g = WT.WTGrid(WT.WTAxis(0.0, 10.0, 5), WT.WTAxis(0.0, 4.0, 4))
        p(x, z) = 1.0 + 0.3x - 0.02x^2 + 0.5z - 0.07z^2
        v = [p(g.ax.xg[i], g.az.xg[k]) for k in 1:g.nz, i in 1:g.nx]
        Fx = zeros(g.nz, g.nx + 1); Fz = zeros(g.nz + 1, g.nx)
        WT.wt_face_values_x!(Fx, v, g)
        WT.wt_face_values_z!(Fz, v, g)
        ex = [p(g.ax.xf[f], g.az.xg[k]) for k in 1:g.nz, f in 1:(g.nx+1)]
        ez = [p(g.ax.xg[i], g.az.xf[f]) for f in 1:(g.nz+1), i in 1:g.nx]
        @test maximum(abs.(Fx .- ex)) < 1e-12 && maximum(abs.(Fz .- ez)) < 1e-12
    end

    @testset "1-D advection: conservation, positivity, accuracy (prototype test 1)" begin
        L = 20000.0; w = 10.0; ts = 0.15; T = L / w
        ns = round(Int, T / ts); dt = T / ns
        g, work = wt_column(80, L)
        wt_uniform_w!(work, w)
        az = g.az
        tophat(z) = (9000.0 <= z <= 11000.0) ? 1e-3 : 0.0
        U = [repeat(wt_cellmeans(az, tophat), 1, g.nx)]
        m0 = WT.wt_total(U[1], g)
        W = WW[nothing]
        minv = Inf
        for n in 1:ns
            WT.wt_ssprk3!(U, work, W, dt)
            minv = min(minv, minimum(U[1]))
        end
        e = relL2(U[1][:, 1], wt_cellmeans(az, tophat), az.h)
        @printf("  top-hat one period: rel L2 %.3f (prototype B 0.255), Δmass %.1e, min %.1e\n",
                e, WT.wt_total(U[1], g) / m0 - 1, minv)
        @test abs(WT.wt_total(U[1], g) / m0 - 1) < 1e-12 && minv >= 0.0 && e < 0.3
        # smooth bump: second-order convergence
        bump(z) = 1e-3 * exp(-((z - 10000.0) / 1000.0)^2)
        errs = Float64[]
        for N in (40, 80, 160)
            g, work = wt_column(N, L)
            wt_uniform_w!(work, w)
            U = [repeat(wt_cellmeans(g.az, bump), 1, g.nx)]
            dtN = 0.4 * (g.az.h[1]) / w        # Courant 0.4 on the smallest sub-cell
            nsN = ceil(Int, T / dtN); dtN = T / nsN
            for n in 1:nsN
                WT.wt_ssprk3!(U, work, W, dtN)
            end
            push!(errs, relL2(U[1][:, 1], wt_cellmeans(g.az, bump), g.az.h))
        end
        ord = log2.(errs[1:end-1] ./ errs[2:end])
        @printf("  smooth bump rel L2 %s, order %s (prototype B 1.5-1.65)\n",
                string(round.(errs; sigdigits = 3)), string(round.(ord; digits = 2)))
        @test all(ord .> 1.4)
    end

    @testset "1-D one-sided sinks create no mass (prototype test 2)" begin
        L = 20000.0; w = 5.0; T = 1600.0
        nbad = 0
        for ts in (0.15, 0.6)
            g, work = wt_column(80, L; nmom = 2, families = [WT.WTFamily([1]), WT.WTFamily([2])])
            wt_uniform_w!(work, w)
            ns = round(Int, T / ts); dt = T / ns
            sth(z) = 1e-3 * 0.5 * (tanh((z - 4000.0) / 50.0) - tanh((z - 6000.0) / 50.0))
            U = [repeat(wt_cellmeans(g.az, sth), 1, g.nx), zeros(g.nz, g.nx)]
            m0 = WT.wt_total(U[1], g)
            E = 0.0; t = 0.0
            W = WW[nothing, nothing]
            for n in 1:ns
                for i in 1:g.nx, k in 1:g.nz
                    z = g.az.xg[k]
                    ke = pdist(z, 5000.0 + w * t, L) <= 1300.0 ? 0.0 : 0.1
                    kf = 12000.0 <= z <= 16000.0 ? 0.2 : 0.0
                    kk = ke + kf
                    kk == 0.0 && continue
                    d = U[1][k, i] * (-expm1(-kk * dt))     # J0 realization of the shared donor
                    U[1][k, i] -= d
                    U[2][k, i] += d * kf / kk
                    E += g.ax.h[i] * g.az.h[k] * d * ke / kk
                end
                WT.wt_ssprk3!(U, work, W, dt)
                t += dt
            end
            created = (WT.wt_total(U[1], g) + WT.wt_total(U[2], g) + E - m0) / m0
            far = sum(g.ax.h[i] * g.az.h[k] * (U[1][k, i] + U[2][k, i]) for i in 1:g.nx, k in 1:g.nz
                      if pdist(g.az.xg[k], 5000.0 + w * T, L) > 2000.0) / m0
            @printf("  ts=%.3f: created %.1e, far-field %.1e, min %.1e\n", ts, created, far,
                    min(minimum(U[1]), minimum(U[2])))
            nbad += abs(created) > 1e-12
            nbad += far > 1e-12
            nbad += min(minimum(U[1]), minimum(U[2])) < 0.0
        end
        @test nbad == 0
    end

    @testset "two-moment shared limiter keeps n/q bounded (prototype test 3)" begin
        L = 20000.0; w = 5.0; T = 1600.0; ts = 0.15
        g, work = wt_column(80, L; nmom = 2, families = [WT.WTFamily([1, 2])])
        wt_uniform_w!(work, w)
        ns = round(Int, T / ts); dt = T / ns
        sth(z) = 1e-3 * 0.5 * (tanh((z - 4000.0) / 50.0) - tanh((z - 6000.0) / 50.0))
        q0 = wt_cellmeans(g.az, sth)
        # a 20-fold jump of the mean-mass inverse inside the cloud
        r0 = [z < 5000.0 ? 1e8 : 2e9 for z in g.az.xg]
        U = [repeat(q0, 1, g.nx), repeat(q0 .* r0, 1, g.nx)]
        W = WW[nothing, nothing]
        for n in 1:ns
            WT.wt_ssprk3!(U, work, W, dt)
        end
        qm = maximum(U[1])
        live = U[1] .> 1e-4 * qm
        ratio = U[2][live] ./ U[1][live]
        nbad = count(U[2][live] .<= 0.0) +                          # mass with no number
               count(ratio .< 1e8 * (1 - 1e-12)) + count(ratio .> 2e9 * (1 + 1e-12)) +
               count(U[1] .< 0.0) + count(U[2] .< 0.0)
        @printf("  n/q range on live points [%.3e, %.3e] (bounds 1e8, 2e9)\n", extrema(ratio)...)
        @test nbad == 0
    end

    @testset "sedimentation: exact budget, zero-flux lid, positivity (prototype test 4)" begin
        L = 10000.0; T = 2400.0; ts = 0.15
        g, work = wt_column(40, L; periodic = false, nmom = 2,
                            families = [WT.WTFamily([1, 2])])
        wt_uniform_w!(work, 0.0)
        ns = round(Int, T / ts); dt = T / ns
        shaft(z) = 3000.0 <= z <= 5000.0 ? 2e-3 : 0.0
        U = [repeat(wt_cellmeans(g.az, shaft), 1, g.nx), repeat(wt_cellmeans(g.az, shaft) .* 1e6, 1, g.nx)]
        m0 = WT.wt_total(U[1], g); n0 = WT.wt_total(U[2], g)
        Wq = zeros(g.nz, g.nx); Wn = zeros(g.nz, g.nx)
        out = 0.0; outn = 0.0; lid = 0.0; minv = Inf
        for n in 1:ns
            @. Wq = min(9.0, 6.0 * (max(U[1], 0.0) / 1e-3)^0.2)
            @. Wn = 0.6 * Wq                     # number falls slower (moment-weighted)
            WT.wt_ssprk3!(U, work, WW[Wq, Wn], dt)
            out += dt * sum(g.ax.h .* work.Fsed[1][1, :])
            outn += dt * sum(g.ax.h .* work.Fsed[2][1, :])
            lid += abs(sum(work.Fsed[1][end, :])) + abs(sum(work.Fsed[2][end, :]))
            minv = min(minv, minimum(U[1]), minimum(U[2]))
        end
        bres = (WT.wt_total(U[1], g) + out - m0) / m0
        bresn = (WT.wt_total(U[2], g) + outn - n0) / n0
        @printf("  surface total %.4f of m0; budget residual %.1e (number %.1e); min %.1e\n",
                out / m0, bres, bresn, minv)
        @test abs(bres) < 1e-12 && abs(bresn) < 1e-12 && lid == 0.0 && minv >= 0.0 &&
              out / m0 > 0.99
    end

    @testset "2-D x-z: deformational flow reverses, conserves, stays positive" begin
        Lx = 20000.0; Lz = 10000.0
        g = WT.WTGrid(WT.WTAxis(0.0, Lx, 40; periodic = true), WT.WTAxis(0.0, Lz, 20; periodic = true))
        work = WT.WTWork(g, 2, [WT.WTFamily([1, 2])])
        T = 1000.0; U0 = 20.0
        ψ(x, z, t) = U0 * Lx / π * sin(π * x / Lx)^2 * sin(2π * z / Lz) * cos(π * t / T) / 2
        # exactly divergence-free discrete fluxes from the face-corner streamfunction (ρ_d = 1)
        function fluxes!(Gx, Gz, t)
            for f in 1:(g.nx+1), k in 1:g.nz
                Gx[k, f] = (ψ(g.ax.xf[f], g.az.xf[k+1], t) - ψ(g.ax.xf[f], g.az.xf[k], t)) / g.az.h[k]
            end
            for i in 1:g.nx, f in 1:(g.nz+1)
                Gz[f, i] = -(ψ(g.ax.xf[i+1], g.az.xf[f], t) - ψ(g.ax.xf[i], g.az.xf[f], t)) / g.ax.h[i]
            end
        end
        Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
        blob(x, z) = 1e-3 * exp(-((x - 7000.0)^2 + (z - 5000.0)^2) / 1500.0^2)
        q0 = [blob(g.ax.xg[i], g.az.xg[k]) for k in 1:g.nz, i in 1:g.nx]
        U = [copy(q0), q0 .* 1e7]
        m0 = WT.wt_total(U[1], g)
        dt = 1.0; ns = round(Int, T / dt)
        minv = Inf; t = 0.0
        for n in 1:ns
            fluxes!(Gx, Gz, t + 0.5dt)
            WT.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
            WT.wt_ssprk3!(U, work, WW[nothing, nothing], dt)
            minv = min(minv, minimum(U[1]))
            t += dt
        end
        e = sqrt(sum((U[1] .- q0) .^ 2) / sum(q0 .^ 2))
        rat = maximum(abs.(U[2][U[1] .> 1e-8] ./ U[1][U[1] .> 1e-8] .- 1e7)) / 1e7
        @printf("  deformational reversal: rel L2 %.3e, Δmass %.1e, min %.1e, n/q dev %.1e\n",
                e, WT.wt_total(U[1], g) / m0 - 1, minv, rat)
        @test abs(WT.wt_total(U[1], g) / m0 - 1) < 1e-12 && minv >= 0.0 && e < 0.35 && rat < 1e-10
    end

    @testset "2-D constant mixing ratio against a spline-advected dry density" begin
        # The model's geometry: walls in x, ground and lid in z. ρ_d is advanced by spline
        # derivatives of ρ_d u (as the dycore does, here forward Euler), the water by FV.
        CB = Springsteel.CubicBSpline
        Lx = 40000.0; Lz = 10000.0; ncx = 20; ncz = 40
        g = WT.WTGrid(WT.WTAxis(0.0, Lx, ncx), WT.WTAxis(0.0, Lz, ncz))
        # R1T0 (zero flux) fits make the spline dynamics conserve the dry mass to rounding, as
        # the model's flux-consistent legs do; R0 fits do not (their boundary flux is free).
        mk(L, nc, bc) = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = L, num_cells = nc,
                                                        BCL = bc, BCR = bc))
        X = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
        Z = [g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
        u = @. 15.0 * sin(π * X / Lx) * cos(π * Z / Lz)          # divergent, u = 0 at the walls
        w = @. 4.0 * sin(π * Z / Lz) * sin(2π * X / Lx)          # w = 0 at ground and lid
        rho = @. 1.1 * exp(-Z / 8000.0)
        function sdiv(rho, sx, sz)
            d = zeros(size(rho))
            for k in 1:g.nz
                a = CB.SAtransform(sx, CB.SBtransform(sx, rho[k, :] .* u[k, :]))
                d[k, :] .+= CB.SIxtransform(sx.params, a, sx.mishPoints)
            end
            for i in 1:g.nx
                a = CB.SAtransform(sz, CB.SBtransform(sz, rho[:, i] .* w[:, i]))
                d[:, i] .+= CB.SIxtransform(sz.params, a, sz.mishPoints)
            end
            d
        end
        q0 = 0.012
        results = Dict{Symbol,Float64}()
        for mode in (:own_winds, :closure, :closure_R0)
            bc = mode === :closure_R0 ? CB.R0 : CB.R1T0
            sx = mk(Lx, ncx, bc); sz = mk(Lz, ncz, bc)
            work = WT.WTWork(g, 1, [WT.WTFamily([1])])
            epsint = 0.0
            r = copy(rho); U = [q0 .* r]
            dt = 2.0; ns = 500
            Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
            drift = 0.0; εmax = 0.0
            for n in 1:ns
                rb = r .- dt .* sdiv(r, sx, sz)
                rm = 0.5 .* (r .+ rb)
                WT.wt_face_values_x!(Gx, rm .* u, g)
                Gx[:, 1] .= 0.0; Gx[:, end] .= 0.0
                if mode !== :own_winds
                    copyto!(work.Gx0, Gx)
                    ε = WT.wt_mass_closure!(work, r, rb, dt)
                    εmax = max(εmax, abs(ε)); epsint += ε * dt
                else
                    WT.wt_face_values_z!(Gz, rm .* w, g)
                    Gz[1, :] .= 0.0; Gz[end, :] .= 0.0
                    WT.wt_set_fluxes!(work, Gx, Gz, r)
                end
                WT.wt_ssprk3!(U, work, WW[nothing], dt)
                r = rb
                drift = max(drift, maximum(abs.(U[1] ./ (q0 .* r) .- 1)))
            end
            results[mode] = drift
            mode === :closure && (results[:eps] = εmax)
            mode === :closure_R0 && (results[:epsint] = abs(epsint))
        end
        @printf("  max |q/q0 - 1| over 1000 s: own face winds %.2e; mass closure %.2e (max |ε| %.1e /s)\n",
                results[:own_winds], results[:closure], results[:eps])
        @printf("  non-conservative (R0) dynamics: closure drift %.2e = the dynamics' own dry-mass loss |∫ε dt| %.2e\n",
                results[:closure_R0], results[:epsint])
        @test results[:closure] < 1e-11 && results[:own_winds] > 100 * results[:closure] &&
              results[:closure_R0] < 2 * results[:epsint]
    end

    @testset "DG-P2 with the a posteriori FV fallback (F4)" begin
        L = 20000.0; w = 10.0; T = L / w
        WWn = WW[nothing]
        # smooth bump, nodal (point) values: DG's own representation
        bump(z) = 1e-3 * exp(-((z - 10000.0) / 1000.0)^2)
        errs = Float64[]; fb = Float64[]
        for N in (40, 80, 160)
            g, work = wt_column(N, L; reconstruction = :dg)
            wt_uniform_w!(work, w)
            u0 = repeat(bump.(g.az.xg), 1, g.nx)
            U = [copy(u0)]
            dtN = 0.15 * g.az.h[1] / w; nsN = ceil(Int, T / dtN); dtN = T / nsN
            for n in 1:nsN
                WT.wt_ssprk3!(U, work, WWn, dtN)
            end
            push!(errs, relL2(U[1][:, 1], u0[:, 1], g.az.h))
            push!(fb, work.dg_fallback[1] / work.dg_cells[1])
        end
        ord = log2.(errs[1:end-1] ./ errs[2:end])
        @printf("  DG smooth bump rel L2 %s, order %s, fallback cell share %s\n",
                string(round.(errs; sigdigits = 3)), string(round.(ord; digits = 2)),
                string(round.(fb; digits = 2)))
        # top-hat: positive and conservative through the fallback
        g, work = wt_column(80, L; reconstruction = :dg)
        wt_uniform_w!(work, w)
        tophat(z) = (9000.0 <= z <= 11000.0) ? 1e-3 : 0.0
        U = [repeat(tophat.(g.az.xg), 1, g.nx)]
        m0 = WT.wt_total(U[1], g); mn = Inf
        dt = 0.15; ns = round(Int, T / dt); dt = T / ns
        for n in 1:ns
            WT.wt_ssprk3!(U, work, WWn, dt)
            mn = min(mn, minimum(U[1]))
        end
        eth = relL2(U[1][:, 1], tophat.(g.az.xg), g.az.h)
        @printf("  DG top-hat rel L2 %.3f, Δmass %.1e, min %.1e, max/peak %.3f\n", eth,
                WT.wt_total(U[1], g) / m0 - 1, mn, maximum(U[1]) / 1e-3)
        @test errs[end] < 0.05 * 0.0145 && all(ord .> 2.5) && mn >= 0.0 &&
              abs(WT.wt_total(U[1], g) / m0 - 1) < 1e-12 && eth < 0.25
        # two moments, sedimentation, sinks: the FV properties survive under DG
        g, work = wt_column(40, 10000.0; periodic = false, nmom = 2,
                            families = [WT.WTFamily([1, 2])], reconstruction = :dg)
        wt_uniform_w!(work, 0.0)
        shaft(z) = 3000.0 <= z <= 5000.0 ? 2e-3 : 0.0
        U = [repeat(shaft.(g.az.xg), 1, g.nx), repeat(shaft.(g.az.xg) .* 1e6, 1, g.nx)]
        m0 = WT.wt_total(U[1], g)
        Wq = zeros(g.nz, g.nx); out = 0.0; mn = Inf
        for n in 1:round(Int, 1200 / 0.15)
            @. Wq = min(9.0, 6.0 * (max(U[1], 0.0) / 1e-3)^0.2)
            WT.wt_ssprk3!(U, work, WW[Wq, Wq], 0.15)
            out += 0.15 * sum(g.ax.h .* work.Fsed[1][1, :])
            mn = min(mn, minimum(U[1]), minimum(U[2]))
        end
        live = U[1] .> 1e-6 * maximum(U[1])
        ratio = U[2][live] ./ U[1][live]
        bres = (WT.wt_total(U[1], g) + out - m0) / m0
        @printf("  DG sedimentation budget %.1e, min %.1e, n/q range [%.3e, %.3e]\n", bres, mn,
                extrema(ratio)...)
        @test abs(bres) < 1e-12 && mn >= 0.0 && maximum(abs.(ratio .- 1e6)) < 1e-6
    end

    @testset "DG limiter options: :none (unlimited), :zhangshu (positivity scaling)" begin
        # the option is validated
        g0 = WT.WTGrid(WT.WTAxis(0.0, 1000.0, 1; periodic = true), WT.WTAxis(0.0, 1000.0, 4))
        @test_throws ArgumentError WT.WTWork(g0, 1, [WT.WTFamily([1])]; reconstruction = :dg,
                                             dg_limiter = :bogus)
        @test WT.WTWork(g0, 1, [WT.WTFamily([1])]; reconstruction = :dg).dg_limiter === :mood_outflow   # the default (user decision, Stage 4)
        # Zhang-Shu on one element: conservative, every node and face trace >= 0, inert when
        # already positive, identity when the mean is the only content
        g = WT.WTGrid(WT.WTAxis(0.0, 1000.0, 1; periodic = true), WT.WTAxis(0.0, 1000.0, 1))
        wq = [WT.WT_GAUSS_W[i] * WT.WT_GAUSS_W[k] for k in 1:3, i in 1:3]
        okc = true; okp = true; oki = true
        for seed in 1:50
            st = UInt64(seed); rnd() = (st = st * 6364136223846793005 + 1442695040888963407; ((st >> 11) % 1_000_000) / 1e6)
            u = [rnd() - 0.3 for k in 1:3, i in 1:3]
            sum(wq .* u) > 0 || continue
            m0 = sum(wq .* u); v = copy(u)
            WT._wt_zs_limit!(v, g)
            okc &= abs(sum(wq .* v) - m0) <= 1e-15 * max(m0, 1.0)
            tr = [WT.WT_LAG_E0[1] * v[d, 1] + WT.WT_LAG_E0[2] * v[d, 2] + WT.WT_LAG_E0[3] * v[d, 3] for d in 1:3]
            okp &= minimum(v) >= -1e-15 * m0 && minimum(tr) >= -1e-15 * m0
            w = abs.(u) .+ 1.0; w0 = copy(w); WT._wt_zs_limit!(w, g); oki &= w == w0
        end
        @test okc
        @test okp
        @test oki
        # 1-D: the unlimited DG and Zhang-Shu converge on the smooth bump; Zhang-Shu keeps the
        # top-hat non-negative and conservative; the unlimited DG does not stay non-negative
        L = 20000.0; wv = 10.0; T = L / wv
        bump(z) = 1e-3 * exp(-((z - 10000.0) / 1000.0)^2)
        tophat(z) = (9000.0 <= z <= 11000.0) ? 1e-3 : 0.0
        res = Dict{Symbol,Any}()
        for lim in (:none, :zhangshu)
            errs = Float64[]
            for N in (40, 80, 160)
                gg, work = wt_column(N, L; reconstruction = :dg)
                work = WT.WTWork(gg, 1, [WT.WTFamily([1])]; reconstruction = :dg, dg_limiter = lim)
                wt_uniform_w!(work, wv)
                u0 = repeat(bump.(gg.az.xg), 1, gg.nx); U = [copy(u0)]
                dtN = 0.15 * gg.az.h[1] / wv; nsN = ceil(Int, T / dtN); dtN = T / nsN
                for n in 1:nsN
                    WT.wt_ssprk3!(U, work, WW[nothing], dtN)
                end
                push!(errs, relL2(U[1][:, 1], u0[:, 1], gg.az.h))
            end
            gg, work = wt_column(80, L; reconstruction = :dg)
            work = WT.WTWork(gg, 1, [WT.WTFamily([1])]; reconstruction = :dg, dg_limiter = lim)
            wt_uniform_w!(work, wv)
            U = [repeat(tophat.(gg.az.xg), 1, gg.nx)]; m0 = WT.wt_total(U[1], gg); mn = Inf
            dt = 0.15; ns = round(Int, T / dt); dt = T / ns
            for n in 1:ns
                WT.wt_ssprk3!(U, work, WW[nothing], dt); mn = min(mn, minimum(U[1]))
            end
            res[lim] = (errs, mn, abs(WT.wt_total(U[1], gg) / m0 - 1))
        end
        @printf("  DG :none bump L2 %s, top-hat min %.2e | :zhangshu bump L2 %s, top-hat min %.2e, dmass %.1e\n",
                string(round.(res[:none][1]; sigdigits = 3)), res[:none][2],
                string(round.(res[:zhangshu][1]; sigdigits = 3)), res[:zhangshu][2], res[:zhangshu][3])
        @test all(log2.(res[:none][1][1:end-1] ./ res[:none][1][2:end]) .> 2.5)
        @test all(log2.(res[:zhangshu][1][1:end-1] ./ res[:zhangshu][1][2:end]) .> 2.5)
        @test res[:none][2] < 0.0
        # non-negative to ROUNDING (the scaled minimum node lands on ū + θ(m − ū) ≈ 0, not exactly
        # 0); MOOD's fallback is exactly non-negative
        @test res[:zhangshu][2] >= -1e-15 * 1e-3 && res[:zhangshu][3] < 1e-12
    end

    @testset "DG limiters on the 2-D deformational flow with a moment family" begin
        # :mood_outflow (the a posteriori outflow test alone) keeps every moment non-negative and
        # n/q exact like :mood, with the accuracy of the unlimited DG; :zhangshu bounds the lead
        # but not the family (the shared ratio of a non-lead moment is not an outflow bound)
        Lx = 20000.0; Lz = 10000.0
        g = WT.WTGrid(WT.WTAxis(0.0, Lx, 40; periodic = true), WT.WTAxis(0.0, Lz, 20; periodic = true))
        Tt = 1000.0; U0 = 20.0
        ψ(x, z, t) = U0 * Lx / π * sin(π * x / Lx)^2 * sin(2π * z / Lz) * cos(π * t / Tt) / 2
        blob(x, z) = 1e-3 * exp(-((x - 7000.0)^2 + (z - 5000.0)^2) / 1500.0^2)
        q0 = [blob(g.ax.xg[i], g.az.xg[k]) for k in 1:g.nz, i in 1:g.nx]
        r = Dict{Symbol,Any}()
        for lim in (:mood, :mood_outflow, :zhangshu)
            work = WT.WTWork(g, 2, [WT.WTFamily([1, 2])]; reconstruction = :dg, dg_limiter = lim)
            Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
            U = [copy(q0), q0 .* 1e7]; t = 0.0; dt = 1.0; mn = Inf
            for n in 1:round(Int, Tt / dt)
                for f in 1:(g.nx+1), k in 1:g.nz
                    Gx[k, f] = (ψ(g.ax.xf[f], g.az.xf[k+1], t + 0.5dt) - ψ(g.ax.xf[f], g.az.xf[k], t + 0.5dt)) / g.az.h[k]
                end
                for i in 1:g.nx, f in 1:(g.nz+1)
                    Gz[f, i] = -(ψ(g.ax.xf[i+1], g.az.xf[f], t + 0.5dt) - ψ(g.ax.xf[i], g.az.xf[f], t + 0.5dt)) / g.ax.h[i]
                end
                WT.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
                WT.wt_ssprk3!(U, work, WW[nothing, nothing], dt); mn = min(mn, minimum(U[1]), minimum(U[2]))
                t += dt
            end
            live = U[1] .> 1e-8
            r[lim] = (sqrt(sum((U[1] .- q0) .^ 2) / sum(q0 .^ 2)), mn,
                      maximum(abs.(U[2][live] ./ U[1][live] .- 1e7)) / 1e7)
        end
        @printf("  deformational 40x20: L2 mood %.3e, mood_outflow %.3e, zhangshu %.3e; zhangshu min n %.2e, n/q dev %.1e\n",
                r[:mood][1], r[:mood_outflow][1], r[:zhangshu][1], r[:zhangshu][2], r[:zhangshu][3])
        @test r[:mood_outflow][2] >= 0.0 && r[:mood_outflow][3] < 1e-10 && r[:mood][2] >= 0.0
        @test r[:mood_outflow][1] < 0.5 * r[:mood][1]
        @test r[:zhangshu][3] > 1.0                 # the family is not bounded under Zhang-Shu
    end

    @testset "DG: constant mixing ratio against a spline-advected dry density" begin
        CB = Springsteel.CubicBSpline
        Lx = 40000.0; Lz = 10000.0; ncx = 20; ncz = 40
        g = WT.WTGrid(WT.WTAxis(0.0, Lx, ncx), WT.WTAxis(0.0, Lz, ncz))
        mk(L, nc) = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = L, num_cells = nc,
                                                    BCL = CB.R1T0, BCR = CB.R1T0))
        sx = mk(Lx, ncx); sz = mk(Lz, ncz)
        X = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
        Z = [g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
        u = @. 15.0 * sin(π * X / Lx) * cos(π * Z / Lz)
        w = @. 4.0 * sin(π * Z / Lz) * sin(2π * X / Lx)
        r = @. 1.1 * exp(-Z / 8000.0)
        function sdiv(rho)
            d = zeros(size(rho))
            for k in 1:g.nz
                a = CB.SAtransform(sx, CB.SBtransform(sx, rho[k, :] .* u[k, :]))
                d[k, :] .+= CB.SIxtransform(sx.params, a, sx.mishPoints)
            end
            for i in 1:g.nx
                a = CB.SAtransform(sz, CB.SBtransform(sz, rho[:, i] .* w[:, i]))
                d[:, i] .+= CB.SIxtransform(sz.params, a, sz.mishPoints)
            end
            d
        end
        work = WT.WTWork(g, 1, [WT.WTFamily([1])]; reconstruction = :dg)
        q0 = 0.012; U = [q0 .* r]; dt = 2.0; drift = 0.0
        Gx = zeros(g.nz, g.nx + 1)
        for n in 1:500
            rb = r .- dt .* sdiv(r)
            WT.wt_face_values_x!(Gx, 0.5 .* (r .+ rb) .* u, g)
            copyto!(work.Gx0, Gx)
            WT.wt_mass_closure!(work, r, rb, dt)
            WT.wt_ssprk3!(U, work, WW[nothing], dt)
            r = rb
            drift = max(drift, maximum(abs.(U[1] ./ (q0 .* r) .- 1)))
        end
        @printf("  DG: max |q/q0 - 1| over 1000 s with the mass closure %.2e\n", drift)
        @test drift < 1e-11
    end

    @testset "negative neighbours and subnormal masses: transport only" begin
        # A field like the late O01 rain edge: masses ~1e-14 with 10% slightly negative holes and
        # some subnormal cells, number n = r q (r in [1e8, 1e9]) where q > 0 and 0 in the holes.
        # Each property is counted over every step, scheme and fall-speed case, asserted once.
        nfin = 0; nneg = 0; nratio = 0; nchk = 0
        for recon in (:plm, :dg), sedcase in (:shared, :separate), seed in 1:3
            g = WT.WTGrid(WT.WTAxis(0.0, 12000.0, 8; periodic = true),
                          WT.WTAxis(0.0, 6000.0, 8; periodic = false))
            work = WT.WTWork(g, 2, [WT.WTFamily([1, 2])]; reconstruction = recon)
            st = UInt64(seed)
            rnd() = (st = st * 6364136223846793005 + 1442695040888963407; ((st >> 11) % 1_000_000) / 1e6)
            q = [rnd() < 0.1 ? -5e-15 * rnd() : 1e-14 * rnd() for k in 1:g.nz, i in 1:g.nx]
            for c in 1:7:length(q)
                q[c] = 4.4e-322
            end
            r = [1e8 + 9e8 * rnd() for k in 1:g.nz, i in 1:g.nx]
            n = reshape([q[j] > 0.0 ? r[j] * q[j] : 0.0 for j in eachindex(q)], size(q))
            # a divergence-free overturning from a face streamfunction (ρ_d = 1)
            ψ(x, z) = 8.0 * 6000.0 / π * sin(2π * x / 12000.0) * sin(π * z / 6000.0)
            Gx = [(ψ(g.ax.xf[f], g.az.xf[k+1]) - ψ(g.ax.xf[f], g.az.xf[k])) / g.az.h[k]
                  for k in 1:g.nz, f in 1:(g.nx+1)]
            Gz = [-(ψ(g.ax.xf[i+1], g.az.xf[f]) - ψ(g.ax.xf[i], g.az.xf[f])) / g.ax.h[i]
                  for f in 1:(g.nz+1), i in 1:g.nx]
            WT.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
            Wq = fill(4.0, g.nz, g.nx); Wn = sedcase === :shared ? Wq : fill(2.0, g.nz, g.nx)
            U = [q, n]
            for step in 1:10
                q0 = copy(U[1]); n0 = copy(U[2])
                WT.wt_ssprk3!(U, work, WW[Wq, Wn], 2.0)
                for m in 1:2
                    nfin += count(!isfinite, U[m]) + count(!isfinite, work.Fx[m]) +
                            count(!isfinite, work.Fz[m]) + count(!isfinite, work.Fsed[m])
                end
                nneg += count(j -> q0[j] >= 0.0 && U[1][j] < 0.0, eachindex(q0)) +
                        count(j -> n0[j] >= 0.0 && U[2][j] < 0.0, eachindex(n0))
                if sedcase === :shared
                    # the donors' range at the step start (subnormal masses carry their ratio to
                    # only a few digits, so the range is measured, not assumed)
                    lo, hi = extrema(n0[j] / q0[j] for j in eachindex(q0) if q0[j] > 0.0)
                    for j in eachindex(q0)
                        (q0[j] >= 0.0 && U[1][j] > 1e-300) || continue
                        nchk += 1
                        rr = U[2][j] / U[1][j]
                        (rr < lo * (1 - 1e-9) || rr > hi * (1 + 1e-9)) && (nratio += 1)
                    end
                end
            end
        end
        @printf("  negative/subnormal input: non-finite %d, transport-made negatives %d, n/q out of the donors' range %d of %d\n",
                nfin, nneg, nratio, nchk)
        @test nfin == 0 && nneg == 0 && nratio == 0
    end

    # ── Second review (R1/R2/R3/R5): the states the first sweep did not reach ──────────────
    # An overturning on a stratified dry density (ρ_d ≠ 1), the step at outflow Courant 0.499.
    function wt_rev_setup(recon; amp = 8.0, nmom = 2)
        g = WT.WTGrid(WT.WTAxis(0.0, 12000.0, 8; periodic = true),
                      WT.WTAxis(0.0, 6000.0, 8; periodic = false))
        work = WT.WTWork(g, nmom, [WT.WTFamily(collect(1:nmom))]; reconstruction = recon)
        ψ(x, z) = amp * 6000.0 / π * sin(2π * x / 12000.0) * sin(π * z / 6000.0)
        Gx = [(ψ(g.ax.xf[f], g.az.xf[k+1]) - ψ(g.ax.xf[f], g.az.xf[k])) / g.az.h[k]
              for k in 1:g.nz, f in 1:(g.nx+1)]
        Gz = [-(ψ(g.ax.xf[i+1], g.az.xf[f]) - ψ(g.ax.xf[i], g.az.xf[f])) / g.ax.h[i]
              for f in 1:(g.nz+1), i in 1:g.nx]
        rd = [1.2 * exp(-g.az.xc[k] / 8000) for k in 1:g.nz, i in 1:g.nx]
        WT.wt_set_fluxes!(work, Gx, Gz, rd)
        copyto!(work.rhod_end, work.rhod_a)
        return g, work, rd
    end
    wt_rev_dt(work, W) = 0.499 / WT.wt_courant(work, W, 1.0)
    wt_rng(seed) = (st = Ref(UInt64(seed)); () -> (st[] = st[] * 6364136223846793005 + 1442695040888963407;
                                                   ((st[] >> 11) % 1_000_000) / 1e6))

    @testset "subnormal lead mass under normal number: no number made negative (R1)" begin
        # (a) every cell's lead mass a few ulps, number ~1e3 (the D2 debt state of a drained edge);
        # (b) contiguous subnormal ELEMENTS (≥ 2, 3x3 sub-cells each) inside a 1e-6 field;
        # (c) a 1-D DG column with an ulp pattern in the mixing ratio.
        nneg = 0; nfin = 0
        for recon in (:plm, :dg), seed in 1:12
            g, work, rd = wt_rev_setup(recon)
            r = wt_rng(seed)
            q = [(1 + floor(Int, 6r())) * 5e-324 for _ in 1:g.nz, _ in 1:g.nx]
            n = [1e3 * (0.5 + r()) for _ in 1:g.nz, _ in 1:g.nx]
            W = WW[nothing, nothing]; U = [q, n]; dt = wt_rev_dt(work, W)
            for s in 1:5
                n0 = copy(U[2]); WT.wt_ssprk3!(U, work, W, dt)
                nneg += count(j -> n0[j] >= 0 && U[2][j] < 0, eachindex(n0))
                nfin += count(!isfinite, U[1]) + count(!isfinite, U[2])
            end
        end
        for recon in (:plm, :dg), seed in 1:12
            g, work, rd = wt_rev_setup(recon)
            r = wt_rng(100 + seed)
            q = [1e-6 * (0.5 + r()) for _ in 1:g.nz, _ in 1:g.nx]
            n = 1e8 .* q
            for e in 1:6                              # pairs of adjacent subnormal elements
                cj = 2 + floor(Int, 5r()); ci = 1 + floor(Int, 7r())
                for cc in (ci, ci + 1), dk in 1:3, di in 1:3
                    q[3(cj-1)+dk, 3(cc-1)+di] = (1 + floor(Int, 4r())) * 5e-324
                    n[3(cj-1)+dk, 3(cc-1)+di] = 1e2 * (0.5 + r())
                end
            end
            W = WW[nothing, nothing]; U = [q, n]; dt = wt_rev_dt(work, W)
            for s in 1:6
                n0 = copy(U[2]); WT.wt_ssprk3!(U, work, W, dt)
                nneg += count(j -> n0[j] >= 0 && U[2][j] < 0, eachindex(n0))
            end
        end
        for recon in (:plm, :dg), rdv in (1.19, 0.6)
            g, work = wt_column(10, 3000.0; nmom = 2, families = [WT.WTFamily([1, 2])], reconstruction = recon)
            WT.wt_set_fluxes!(work, zeros(g.nz, g.nx + 1), fill(1.0, g.nz + 1, g.nx), fill(rdv, g.nz, g.nx))
            copyto!(work.rhod_end, work.rhod_a)
            W = WW[nothing, nothing]
            q = [(0, 1, 5)[mod1(k, 3)] * 5e-324 * rdv for k in 1:g.nz, _ in 1:g.nx]
            U = [q, fill(1e3, g.nz, g.nx)]; n0 = copy(U[2])
            WT.wt_ssprk3!(U, work, W, wt_rev_dt(work, W))
            nneg += count(<(0.0), U[2])
            # a column with no resolvable lead mass sends no number: the family is a hole
            nneg += count(j -> U[2][j] != n0[j], eachindex(n0))
        end
        @printf("  subnormal lead: number made negative (or moved by a massless lead) %d, non-finite %d\n", nneg, nfin)
        @test nneg == 0
        @test nfin == 0
    end

    @testset "the DG troubled-cell indicator is scale-invariant" begin
        ok = true
        for (a, b, c) in ((1.0, 2.0, 0.5), (0.0, 1.0, 0.0), (3.0, 3.0, 3.0), (1.0, -2.0, 4.0))
            ref = WT._wt_dg_troubled(a, b, c)
            for s in (1e-320, 1e-300, 1e-160, 1e-20, 1e20, 1e300)
                ok &= WT._wt_dg_troubled(s * a, s * b, s * c) == ref
            end
        end
        @test ok
        @test !WT._wt_dg_troubled(0.0, 0.0, 0.0)
    end

    @testset "DG: a non-lead moment falling faster than the lead stays non-negative (R2)" begin
        nneg = 0
        for recon in (:plm, :dg), (wq, wn) in ((0.5, 6.0), (0.0, 8.0), (6.0, 0.5)), seed in 1:6
            g, work, rd = wt_rev_setup(recon)
            r = wt_rng(200 + seed)
            # sharp, sparse lead mass with number everywhere it lives
            q = [r() < 0.3 ? 1e-4 * r() : 1e-12 * r() for _ in 1:g.nz, _ in 1:g.nx]
            n = [1e8 * q[j] * (0.5 + r()) for j in CartesianIndices(q)]
            W = WW[fill(wq, g.nz, g.nx), fill(wn, g.nz, g.nx)]
            U = [q, n]; dt = wt_rev_dt(work, W)
            for s in 1:8
                q0 = copy(U[1]); n0 = copy(U[2]); WT.wt_ssprk3!(U, work, W, dt)
                nneg += count(j -> q0[j] >= 0 && U[1][j] < 0, eachindex(q0)) +
                        count(j -> n0[j] >= 0 && U[2][j] < 0, eachindex(n0))
            end
        end
        @test nneg == 0
    end

    @testset "number in mass holes: conservative; each receiver's n/q inside its own donors' range (R3)" begin
        # Without sedimentation the receiver's ratio after one step lies in the range of the
        # ratios its stencil (the three-stage upwind reach, ±3 sub-cells) and ITS OWN prior
        # content held -- a cell with prior number on non-positive mass is a donor of unbounded
        # ratio, and is exempt (the debt state; reference/Scythe_hydrometeor_transport_implementation.tex).
        nbad = 0; nchk = 0; cons = 0.0
        for recon in (:plm, :dg), seed in 1:8
            g, work, rd = wt_rev_setup(recon)
            r = wt_rng(300 + seed)
            q = [1e-5 * (0.2 + r()) for _ in 1:g.nz, _ in 1:g.nx]
            n = [1e8 * q[j] * (0.5 + r()) for j in CartesianIndices(q)]
            for h in 1:10                                  # holes: zero or negative mass, number kept
                j = 1 + floor(Int, length(q) * r()); q[j] = r() < 0.5 ? 0.0 : -1e-9; n[j] = 1e3
            end
            W = WW[nothing, nothing]; U = [q, n]; dt = wt_rev_dt(work, W)
            q0 = copy(q); n0 = copy(n)
            w = g.az.h * g.ax.h'
            N0 = sum(w .* n0)
            WT.wt_ssprk3!(U, work, W, dt)
            cons = max(cons, abs(sum(w .* U[2]) - N0) / N0)
            for i in 1:g.nx, k in 1:g.nz
                U[1][k, i] > 1e-300 || continue
                (q0[k, i] <= 0.0 && n0[k, i] > 0.0) && continue        # the debt cell itself
                lo = Inf; hi = -Inf
                for di in -3:3, dk in -3:3
                    kk = k + dk; (1 <= kk <= g.nz) || continue
                    ii = mod1(i + di, g.nx)
                    if q0[kk, ii] <= 0.0
                        n0[kk, ii] > 0.0 && (hi = Inf)      # a debt donor: unbounded ratio
                        continue
                    end
                    rr = n0[kk, ii] / q0[kk, ii]; lo = min(lo, rr); hi = max(hi, rr)
                end
                nchk += 1
                rr = U[2][k, i] / U[1][k, i]
                (rr < lo * (1 - 1e-9) || rr > hi * (1 + 1e-9)) && (nbad += 1)
            end
        end
        @printf("  mass holes: number conservation %.2e rel, receivers out of their donors' range %d of %d\n", cons, nbad, nchk)
        @test cons < 1e-13
        @test nbad == 0
    end

    @testset "non-lead face ratio :limited (second order, bounded) vs :upwind" begin
        @test_throws ArgumentError WT.WTWork(WT.WTGrid(WT.WTAxis(0.0, 1.0, 1), WT.WTAxis(0.0, 1.0, 1)), 2,
                                             [WT.WTFamily([1, 2])]; ratio_reconstruction = :bogus)
        @test WT.WTWork(WT.WTGrid(WT.WTAxis(0.0, 1.0, 1), WT.WTAxis(0.0, 1.0, 1)), 2,
                        [WT.WTFamily([1, 2])]).ratio_recon === :upwind
        # (1) a constant ratio stays constant to rounding, any lead, any flow, with sedimentation
        cdev = 0.0
        for recon in (:plm, :dg), seed in 1:4
            g, work, rd = wt_rev_setup(recon)
            work = WT.WTWork(g, 2, [WT.WTFamily([1, 2])]; reconstruction = recon, ratio_reconstruction = :limited)
            WT.wt_set_fluxes!(work, wt_rev_setup(recon)[2].Gx, wt_rev_setup(recon)[2].Gz, rd)
            copyto!(work.rhod_end, work.rhod_a)
            r = wt_rng(400 + seed)
            q = [1e-4 * (r() < 0.3 ? r() : 1e-3 * r()) for _ in 1:g.nz, _ in 1:g.nx]
            U = [q, 3.7e8 .* q]; W = WW[fill(2.0, g.nz, g.nx), fill(2.0, g.nz, g.nx)]
            dt = wt_rev_dt(work, W)
            for s in 1:6
                WT.wt_ssprk3!(U, work, W, dt)
            end
            live = U[1] .> 1e-12
            cdev = max(cdev, maximum(abs.(U[2][live] ./ U[1][live] ./ 3.7e8 .- 1)))
        end
        @test cdev < 1e-12
        # (2) second order in the ratio where it is smooth (1-D, Gaussian q, log-linear r)
        L = 20000.0; wv = 10.0; T = L / wv
        qf(z) = 1e-3 * exp(-((z - 10000.0) / 1500.0)^2); rf(z) = 10.0^(7 + 2 * (z - 7000.0) / 6000.0)
        ords = Dict{Tuple{Symbol,Symbol},Float64}()
        for recon in (:plm, :dg), rat in (:upwind, :limited)
            es = Float64[]
            for N in (80, 160, 320)
                g = WT.WTGrid(WT.WTAxis(0.0, 1000.0, 1; periodic = true), WT.WTAxis(0.0, L, N; periodic = true))
                work = WT.WTWork(g, 2, [WT.WTFamily([1, 2])]; reconstruction = recon, ratio_reconstruction = rat)
                wt_uniform_w!(work, wv)
                z = g.az.xg; q0 = qf.(z); n0 = q0 .* rf.(z)
                U = [repeat(q0, 1, g.nx), repeat(n0, 1, g.nx)]
                dt = 0.15 * g.az.h[1] / wv; ns = ceil(Int, T / dt); dt = T / ns
                for s in 1:ns
                    WT.wt_ssprk3!(U, work, WW[nothing, nothing], dt)
                end
                live = q0 .> 1e-6
                push!(es, sqrt(sum(((U[2][live, 1] ./ U[1][live, 1]) ./ (n0[live] ./ q0[live]) .- 1) .^ 2) / count(live)))
            end
            ords[(recon, rat)] = log2(es[end-1] / es[end])
        end
        @printf("  n/q order 160->320: FV upwind %.2f limited %.2f | DG upwind %.2f limited %.2f\n",
                ords[(:plm, :upwind)], ords[(:plm, :limited)], ords[(:dg, :upwind)], ords[(:dg, :limited)])
        @test ords[(:plm, :limited)] > 1.6 && ords[(:dg, :limited)] > 1.6
        @test ords[(:plm, :upwind)] < 1.3 && ords[(:dg, :upwind)] < 1.3
        # (3) the bounds: subnormal leads, holes with number, Wn > Wq, rho_d != 1, Courant 0.499 --
        # no number made negative, every receiver inside its own donors' range (no sedimentation)
        nneg = 0; nbad = 0; nchk = 0
        for recon in (:plm, :dg), seed in 1:8
            g, work0, rd = wt_rev_setup(recon)
            work = WT.WTWork(g, 2, [WT.WTFamily([1, 2])]; reconstruction = recon, ratio_reconstruction = :limited)
            WT.wt_set_fluxes!(work, work0.Gx, work0.Gz, rd); copyto!(work.rhod_end, work.rhod_a)
            r = wt_rng(500 + seed)
            q = [r() < 0.15 ? (1 + floor(Int, 6r())) * 5e-324 : 1e-5 * (0.2 + r()) for _ in 1:g.nz, _ in 1:g.nx]
            n = [1e8 * max(q[j], 1e-9) * (0.2 + 5r()) for j in CartesianIndices(q)]
            for h in 1:10
                j = 1 + floor(Int, length(q) * r()); q[j] = r() < 0.5 ? 0.0 : -1e-9; n[j] = 1e3
            end
            for (W, chk) in ((WW[nothing, nothing], true), (WW[fill(0.5, g.nz, g.nx), fill(6.0, g.nz, g.nx)], false))
                U = [copy(q), copy(n)]; dt = wt_rev_dt(work, W)
                for s in 1:4
                    q0 = copy(U[1]); n0 = copy(U[2])
                    WT.wt_ssprk3!(U, work, W, dt)
                    nneg += count(j -> n0[j] >= 0 && U[2][j] < 0, eachindex(n0))
                    chk || continue
                    for i in 1:g.nx, k in 1:g.nz
                        U[1][k, i] > 1e-300 || continue
                        lo = Inf; hi = -Inf
                        for di in -3:3, dk in -3:3
                            kk = k + dk; (1 <= kk <= g.nz) || continue
                            ii = mod1(i + di, g.nx)
                            if q0[kk, ii] <= 0.0
                                n0[kk, ii] > 0.0 && (hi = Inf)
                                continue
                            end
                            rr = n0[kk, ii] / q0[kk, ii]; lo = min(lo, rr); hi = max(hi, rr)
                        end
                        nchk += 1
                        rr = U[2][k, i] / U[1][k, i]
                        (rr < lo * (1 - 1e-9) || rr > hi * (1 + 1e-9)) && (nbad += 1)
                    end
                end
            end
        end
        @printf("  :limited bounds sweep: number made negative %d, receivers out of their donors' range %d of %d\n", nneg, nbad, nchk)
        @test nneg == 0
        @test nbad == 0 && nchk > 0
        # (4) allocation-free
        g = WT.WTGrid(WT.WTAxis(0.0, 20000.0, 8), WT.WTAxis(0.0, 10000.0, 8))
        work = WT.WTWork(g, 3, [WT.WTFamily([1, 2]), WT.WTFamily([3])]; ratio_reconstruction = :limited)
        ra = ones(g.nz, g.nx); rb = ra .* (1 .+ 1e-6 .* rand(g.nz, g.nx))
        U = [rand(g.nz, g.nx) for _ in 1:3]
        W = WW[fill(5.0, g.nz, g.nx), fill(3.0, g.nz, g.nx), nothing]
        WT.wt_mass_closure!(work, ra, rb, 0.5)
        WT.wt_ssprk3!(U, work, W, 0.5)
        @test wt_allocs_step(U, work, W) == 0
    end

    @testset "the step refuses to run above the positivity bound" begin
        g, work = wt_column(10, 1000.0)
        wt_uniform_w!(work, 100.0)
        U = [ones(g.nz, g.nx)]
        @test_throws ErrorException WT.wt_ssprk3!(U, work, WW[nothing], 1.0)
    end

    @testset "allocation-free step" begin
        g = WT.WTGrid(WT.WTAxis(0.0, 20000.0, 8), WT.WTAxis(0.0, 10000.0, 8))
        work = WT.WTWork(g, 3, [WT.WTFamily([1, 2]), WT.WTFamily([3])])
        ra = ones(g.nz, g.nx); rb = ra .* (1 .+ 1e-6 .* rand(g.nz, g.nx))
        U = [rand(g.nz, g.nx) for _ in 1:3]
        W = WW[fill(5.0, g.nz, g.nx), fill(3.0, g.nz, g.nx), nothing]
        WT.wt_mass_closure!(work, ra, rb, 0.5)
        WT.wt_ssprk3!(U, work, W, 0.5)
        a1 = wt_allocs_closure(work, ra, rb)
        a2 = wt_allocs_step(U, work, W)
        @test a1 == 0 && a2 == 0
    end

    @testset "threaded step: bitwise the serial one for any split (walls, periodic, :plm/:upwind/:dg, both ratios)" begin
        # The grid-parallel step splits every phase into contiguous column ranges. `nchunk`
        # splits a one-thread process into many ranges with exactly the partition logic a
        # threaded run uses, so the property (no element depends on the split) is tested here
        # whatever the suite's thread count; the real-thread run is the next testset.
        nbad = 0; ncase = 0
        for per in (false, true), recon in (:plm, :upwind, :dg), rat in (:limited, :upwind)
            g = WT.WTGrid(WT.WTAxis(0.0, 24000.0, 7; periodic = per), WT.WTAxis(0.0, 9000.0, 6))
            fams = [WT.WTFamily([1]), WT.WTFamily([2, 2 + 1]), WT.WTFamily([4, 5, 6, 7])]
            mk() = WT.WTWork(g, 7, fams; reconstruction = recon, ratio_reconstruction = rat)
            rd = [1.1 * exp(-g.az.xg[k] / 8000.0) for k in 1:g.nz, i in 1:g.nx]
            rb = rd .* (1 .+ 1e-6 .* [sin(0.7 * k + 0.3 * i) for k in 1:g.nz, i in 1:g.nx])
            ψ(x, z) = 2500.0 * sin(2π * x / g.ax.L) * sin(π * z / g.az.L)
            bl(x, z, a) = a * exp(-((x - 15000.0) / 4000.0)^2 - ((z - 4000.0) / 1500.0)^2)
            U0 = Matrix{Float64}[]
            for m in 1:7
                push!(U0, [bl(g.ax.xg[i], g.az.xg[k], 1e-3 * m) * (1 + 0.2 * sin(m * i)) for k in 1:g.nz, i in 1:g.nx])
            end
            U0[2+1][2, 5] = 0.0; U0[2][2, 5] = 0.0          # a hole
            U0[4][3, 7] = -1e-12                             # a carried overdraw
            W = WW[nothing, fill(6.0, g.nz, g.nx), fill(4.0, g.nz, g.nx), fill(1.0, g.nz, g.nx),
                   fill(0.5, g.nz, g.nx), fill(1.0, g.nz, g.nx), fill(1.0, g.nz, g.nx)]
            run(nch) = begin
                w = mk()
                for f in 1:(g.nx+1), k in 1:g.nz
                    w.Gx0[k, f] = rd[k, min(f, g.nx)] *
                        (ψ(g.ax.xf[f], g.az.xf[k+1]) - ψ(g.ax.xf[f], g.az.xf[k])) / g.az.h[k]
                end
                U = deepcopy(U0)
                ε = 0.0; c = 0.0
                for n in 1:3
                    w.nchunk[] = nch
                    ε = WT.wt_mass_closure!(w, rd, rb, 2.0; threaded = nch > 0)
                    c = WT.wt_ssprk3!(U, w, W, 2.0; threaded = nch > 0)
                end
                (U, w.Fsed, w.Gx, w.Gz, ε, c)
            end
            ref = run(0)
            for nch in (1, 2, 3, 5, g.nx - 1, g.nx + 2)
                ncase += 1
                r = run(nch)
                nbad += !(all(r[1][m] == ref[1][m] for m in 1:7) && all(r[2][m] == ref[2][m] for m in 1:7) &&
                          r[3] == ref[3] && r[4] == ref[4] && r[5] == ref[5] && r[6] == ref[6])
            end
        end
        @printf("  threaded split vs serial: %d of %d (case, split) pairs differ in any bit\n", nbad, ncase)
        @test nbad == 0
        # the non-positive dry-density refusal is raised by the caller, threaded or not
        g = WT.WTGrid(WT.WTAxis(0.0, 1000.0, 2), WT.WTAxis(0.0, 1000.0, 2))
        w = WT.WTWork(g, 1, [WT.WTFamily([1])])
        rd = ones(g.nz, g.nx); rd[2, 4] = 0.0
        WT.wt_set_fluxes!(w, zeros(g.nz, g.nx + 1), zeros(g.nz + 1, g.nx), rd)
        w.nchunk[] = 3
        m1 = try; WT.wt_ssprk3!([ones(g.nz, g.nx)], w, WW[nothing], 1.0; threaded = true); ""; catch e; sprint(showerror, e); end
        m0 = try; WT.wt_ssprk3!([ones(g.nz, g.nx)], w, WW[nothing], 1.0); ""; catch e; sprint(showerror, e); end
        @test occursin("non-positive dry density 0.0 at sub-cell (2, 4)", m1) && m1 == m0
    end

    @testset "implicit vertical diffusion (the MYNN K on the sub-cells)" begin
        # A 2-D slice with a variable-K boundary layer: K at the mish points, zero at the
        # first point (MYNN's wall), a peak aloft, zero above the layer.
        function dsetup(ncz; ncx = 3, Lz = 3000.0)
            g = WT.WTGrid(WT.WTAxis(0.0, 3000.0, ncx), WT.WTAxis(0.0, Lz, ncz))
            work = WT.WTWork(g, 4, [WT.WTFamily([1]), WT.WTFamily([2, 2 + 1, 4])]; vertical_diffusion = true)
            K = [g.az.xg[k] < 1500.0 ? 80.0 * sin(π * g.az.xg[k] / 1500.0)^2 * (1 + 0.3 * sin(i)) : 0.0
                 for k in 1:g.nz, i in 1:g.nx]
            K[1, :] .= 0.0
            return g, work, K
        end
        # conservation, positivity at K dt / h^2 = 100, the zero-flux ground and lid
        g, work, K = dsetup(20)
        hmin = minimum(g.az.h)
        dt = 100.0 * hmin^2 / maximum(K)
        U = [zeros(g.nz, g.nx) for _ in 1:4]
        for i in 1:g.nx, k in 1:g.nz
            U[1][k, i] = k % 7 == 0 ? 1e-3 : 0.0                          # spikes and holes
            U[2][k, i] = 1e-4 * exp(-((g.az.xg[k] - 400.0) / 150.0)^2)
            r = 1e6 * (1 + 0.8 * sin(0.4 * k + i))                       # varying n/q
            U[2+1][k, i] = r * U[2][k, i]
            U[4][k, i] = 0.5 * (1 + 0.5 * cos(0.3 * k)) * U[2][k, i]
        end
        U[2][5, 2] = 0.0; U[2+1][5, 2] = 0.0; U[4][5, 2] = 0.0          # a family hole
        tot0 = [WT.wt_total(U[m], g) for m in 1:4]
        rlo = minimum(U[2+1][U[2] .> 0] ./ U[2][U[2] .> 0]); rhi = maximum(U[2+1][U[2] .> 0] ./ U[2][U[2] .> 0])
        U0 = deepcopy(U)
        WT.wt_vertical_diffusion!(U, work, K, dt)
        cons = maximum(abs(WT.wt_total(U[m], g) / tot0[m] - 1) for m in 1:4)
        mn = minimum(minimum(U[m]) for m in 1:4)
        ok = U[2] .> 0
        r = U[2+1][ok] ./ U[2][ok]
        out_of_range = count(x -> x < rlo * (1 - 1e-12) || x > rhi * (1 + 1e-12), r)
        lidground = maximum(abs(work.Fdif[m][1, i]) + abs(work.Fdif[m][end, i]) for m in 1:4, i in 1:g.nx)
        # the update is the flux divergence of the ledger
        led = maximum(abs(U[m][k, i] - U0[m][k, i] - dt * (work.Fdif[m][k, i] - work.Fdif[m][k+1, i]) / g.az.h[k]) /
                      (maximum(abs.(U0[m])) + 1e-300) for m in 1:4, i in 1:g.nx, k in 1:g.nz)
        @printf("  vertical diffusion at K dt/h^2 = 100: rel. mass change %.1e, min %.1e, n/q out of [%.3g, %.3g] %d of %d, ground+lid flux %.1e, ledger %.1e\n",
                cons, mn, rlo, rhi, out_of_range, length(r), lidground, led)
        @test cons < 1e-14 && mn >= 0.0 && out_of_range == 0 && lidground == 0.0 && led < 1e-12
        # the energy partner telescopes: the column total of the increment is zero
        e = [1e3 * (2.5e3 + 9.81 * g.az.xg[k] - 4.2e3 * (300.0 - 0.0065 * g.az.xg[k])) for k in 1:g.nz, i in 1:g.nx]
        dE = zeros(g.nz, g.nx)
        WT.wt_diffusion_energy_increment!(dE, work, 2, e, dt)
        col = maximum(abs(sum(g.az.h .* dE[:, i])) / sum(g.az.h .* abs.(dE[:, i])) for i in 1:g.nx)
        @test col < 1e-13
        # where the ratio bound fails: number in a mass hole (n > 0 where q = 0)
        U = deepcopy(U0); U[2+1][5, 2] = 1e8
        WT.wt_vertical_diffusion!(U, work, K, dt)
        ok = U[2] .> 0
        @test maximum(U[2+1][ok] ./ U[2][ok]) > rhi       # a massless donor's number is unbounded
        # convergence on a Gaussian (constant K, zero-flux ends far away), dt ∝ h^2
        errs = Float64[]
        Kc = 50.0; T = 2000.0; s0 = 200.0; z0 = 3000.0
        for ncz in (16, 32, 64)
            g, work, _ = dsetup(ncz; ncx = 1, Lz = 6000.0)
            Kk = fill(Kc, g.nz, g.nx)
            f(z, t) = s0 / sqrt(s0^2 + 2Kc * t) * exp(-(z - z0)^2 / (2 * (s0^2 + 2Kc * t)))
            u = repeat(wt_cellmeans(g.az, z -> f(z, 0.0)), 1, g.nx)
            Uc = [copy(u), zeros(g.nz, g.nx), zeros(g.nz, g.nx), zeros(g.nz, g.nx)]
            nst = round(Int, 2 * (ncz / 16)^2) * 20
            for n in 1:nst
                WT.wt_vertical_diffusion!(Uc, work, Kk, T / nst)
            end
            ex = wt_cellmeans(g.az, z -> f(z, T))
            push!(errs, relL2(Uc[1][:, 1], ex, g.az.h))
        end
        ord = log2.(errs[1:end-1] ./ errs[2:end])
        @printf("  diffusion of a Gaussian: rel L2 %s, order %s\n", round.(errs; sigdigits = 3), round.(ord; digits = 2))
        @test all(>(1.8), ord)
        # allocation-free
        g, work, K = dsetup(10)
        U = [rand(g.nz, g.nx) for _ in 1:4]
        WT.wt_vertical_diffusion!(U, work, K, 1.0)
        @test (@allocations WT.wt_vertical_diffusion!(U, work, K, 1.0)) == 0
        # the face K is a convex combination of the two neighbouring point values
        Kf = work.dKf
        @test all(>=(0.0), Kf) && all(Kf[1, :] .== 0.0) && all(Kf[end, :] .== 0.0)
    end

    @testset "explicit horizontal diffusion (sub-cells, x-z slice)" begin
        # Spikes, holes, a family with varying n/q and a family hole; a variable K with a
        # K = 0 region and a strong peak (a Smagorinsky-like field on the mish points).
        function hsetup(ncx; per = true, ncz = 4, Lx = 24000.0)
            g = WT.WTGrid(WT.WTAxis(0.0, Lx, ncx; periodic = per), WT.WTAxis(0.0, 2000.0, ncz))
            hd = WT.WTHDiff(g, 4)
            K = [g.ax.xg[i] < 0.25Lx ? 0.0 : 400.0 * (1.0 + 0.9 * sin(2π * g.ax.xg[i] / Lx + 0.1k))^2
                 for k in 1:g.nz, i in 1:g.nx]
            U = [zeros(g.nz, g.nx) for _ in 1:4]
            for i in 1:g.nx, k in 1:g.nz
                U[1][k, i] = i % 5 == 0 ? 1e-3 : 0.0
                U[2][k, i] = 1e-4 * exp(-((g.ax.xg[i] - 0.6Lx) / 2500.0)^2) + (i % 7 == 0 ? 2e-4 : 0.0)
                U[2+1][k, i] = 1e6 * (1 + 0.8 * sin(0.4 * i + k)) * U[2][k, i]
                U[4][k, i] = 0.5 * (1 + 0.5 * cos(0.3 * i)) * U[2][k, i]
            end
            U[2][2, 17] = 0.0; U[2+1][2, 17] = 0.0; U[4][2, 17] = 0.0       # a family hole
            return g, hd, K, U
        end
        # the explicit bound by hand: D_i = Σ_f a_f K_f / (v_i d_f), c = Δt max D, d_f the
        # centroid spacing, K_f linear between the two mish points
        function hbound(g, K, dt)
            xc = g.ax.xc; L = g.ax.L; n = g.nx; per = g.ax.periodic
            D = 0.0
            for i in 1:n, k in 1:g.nz
                s = 0.0
                for nb in (i - 1, i + 1)
                    if nb < 1 || nb > n
                        per || continue
                        nb = mod1(nb, n)
                    end
                    lo, hi = minmax(i, nb)
                    seam = abs(i - nb) > 1
                    d = seam ? (L - xc[n] + xc[1]) : xc[hi] - xc[lo]
                    xf = seam ? g.ax.xf[end] : g.ax.xf[hi]
                    xl = seam ? g.ax.xg[n] : g.ax.xg[lo]; xr = seam ? g.ax.xg[1] + L : g.ax.xg[hi]
                    kl = seam ? K[k, n] : K[k, lo]; kr = seam ? K[k, 1] : K[k, hi]
                    s += (kl + (xf - xl) / (xr - xl) * (kr - kl)) / d
                end
                D = max(D, s / g.ax.v[i])
            end
            return dt * D
        end
        for per in (true, false)
            g, hd, K, U = hsetup(8; per)
            dt1 = 1.0 / hbound(g, K, 1.0)            # the step at c = 1
            for (label, cwant) in (("at the bound", 1.0), ("37x beyond", 37.0))
                dt = cwant * dt1
                cb = WT.wt_horizontal_diffusion_bound(hd, K, dt)
                @test cb ≈ cwant rtol = 1e-12
                Uc = deepcopy(U)
                tot0 = [WT.wt_total(Uc[m], g) for m in 1:4]
                ok0 = Uc[2] .> 0
                rlo = minimum(Uc[2+1][ok0] ./ Uc[2][ok0]); rhi = maximum(Uc[2+1][ok0] ./ Uc[2][ok0])
                nsub = WT.wt_horizontal_diffusion!(Uc, hd, K, dt)
                @test nsub == ceil(Int, cb / WT.WT_HDIF_CMAX) && nsub >= 2   # sub-steps, not a cap
                @test hd.nsub[] == nsub
                cons = maximum(abs(WT.wt_total(Uc[m], g) / tot0[m] - 1) for m in 1:4)
                mn = minimum(minimum(Uc[m]) for m in 1:4)
                ok = Uc[2] .> 0
                r = Uc[2+1][ok] ./ Uc[2][ok]
                oor = count(x -> x < rlo * (1 - 1e-12) || x > rhi * (1 + 1e-12), r)
                # the update is the divergence of the step-mean ledger
                led = maximum(abs(Uc[m][k, i] - U[m][k, i] +
                                  dt * (hd.Fx[m][k, i+1] - hd.Fx[m][k, i]) / g.ax.v[i]) /
                              maximum(abs.(U[m])) for m in 1:4, i in 1:g.nx, k in 1:g.nz)
                walls = per ? 0.0 : maximum(abs(hd.Fx[m][k, f]) for m in 1:4, k in 1:g.nz, f in (1, g.nx + 1))
                seam = per ? maximum(abs(hd.Fx[m][k, 1] - hd.Fx[m][k, g.nx+1]) for m in 1:4, k in 1:g.nz) : 0.0
                @printf("  horizontal diffusion (%s, %s): c = %.3g, %d sub-steps, rel. mass change %.1e, min %.1e, n/q out of range %d of %d, ledger %.1e, wall flux %.1e\n",
                        per ? "periodic" : "walls", label, cb, nsub, cons, mn, oor, length(r), led, walls)
                @test cons < 1e-14 && mn >= 0.0 && oor == 0 && led < 1e-12
                @test walls == 0.0 && seam == 0.0
                # the energy partner: donor cell, telescoping, Σ vol dE = 0
                e = [4.2e3 * (290.0 + 3.0 * sin(2π * g.ax.xg[i] / g.ax.L)) - 2.5e6 + 9.81 * g.az.xg[k]
                     for k in 1:g.nz, i in 1:g.nx]
                dE = zeros(g.nz, g.nx)
                WT.wt_horizontal_diffusion_energy_increment!(dE, hd, 2, e, dt)
                @test maximum(abs, dE) > 0.0
                @test abs(WT.wt_total(dE, g)) / WT.wt_total(abs.(dE), g) < 1e-14
            end
            # the face conductance a K_f/d: K_f a convex combination of the point values, ≥ 0
            @test all(>=(0.0), hd.Cx)
            # a constant field stays constant (bitwise), under the variable K
            Uk = [fill(3.7e-4, g.nz, g.nx) for _ in 1:4]
            WT.wt_horizontal_diffusion!(Uk, hd, K, 5.0 * dt1)
            @test all(Uk[m] == fill(3.7e-4, g.nz, g.nx) for m in 1:4)
            # K = 0: the identity, bitwise (a -0.0 survives), zero ledgers, no sub-step taken
            U0 = deepcopy(U); U0[1][1, 1] = -0.0
            Uref = deepcopy(U0)
            @test WT.wt_horizontal_diffusion!(U0, hd, zeros(g.nz, g.nx), 100.0) == 0
            @test all(reinterpret(UInt64, U0[m]) == reinterpret(UInt64, Uref[m]) for m in 1:4)
            @test all(all(iszero, hd.Fx[m]) for m in 1:4)
            # a K = 0 region is untouched, bitwise, where none of a cell's faces carries K
            U1 = deepcopy(U)
            WT.wt_horizontal_diffusion!(U1, hd, K, 2.0 * dt1)
            quiet = [i for i in 2:g.nx-1 if g.ax.xg[i+1] < 0.25g.ax.L]
            @test !isempty(quiet) && all(U1[m][:, quiet] == U[m][:, quiet] for m in 1:4)
            # per-column K (a vector) is the matrix K with the column's value at every level
            Kc = [K[1, i] for i in 1:g.nx]
            Ua = deepcopy(U); Ub = deepcopy(U)
            WT.wt_horizontal_diffusion!(Ua, hd, Kc, 3.0 * dt1)
            WT.wt_horizontal_diffusion!(Ub, hd, repeat(permutedims(Kc), g.nz, 1), 3.0 * dt1)
            @test Ua == Ub
            # `moments`: only those listed move
            Um = deepcopy(U)
            WT.wt_horizontal_diffusion!(Um, hd, K, dt1; moments = 2:2)
            @test Um[1] == U[1] && Um[2+1] == U[2+1] && Um[4] == U[4] && Um[2] != U[2]
            # a negative or NaN K is refused; a state of another shape is refused
            Kb = copy(K); Kb[2, 5] = -1.0
            @test_throws ErrorException WT.wt_horizontal_diffusion!(deepcopy(U), hd, Kb, 1.0)
            Kb[2, 5] = NaN
            @test_throws ErrorException WT.wt_horizontal_diffusion!(deepcopy(U), hd, Kb, 1.0)
            @test_throws ErrorException WT.wt_horizontal_diffusion!([zeros(g.nz, g.nx + 1) for _ in 1:4], hd, K, 1.0)
            # threaded: bitwise the serial call, for any split
            Us = deepcopy(U)
            WT.wt_horizontal_diffusion!(Us, hd, K, 9.0 * dt1)
            for nc in (2, 5)
                hd.nchunk[] = nc
                Ut = deepcopy(U)
                WT.wt_horizontal_diffusion!(Ut, hd, K, 9.0 * dt1; threaded = true)
                @test Ut == Us
            end
            hd.nchunk[] = 0
            # allocation-free
            Ua = deepcopy(U)
            WT.wt_horizontal_diffusion!(Ua, hd, K, dt1)
            @test wt_allocs_hdiff(Ua, hd, K, dt1) == 0
            dE = zeros(g.nz, g.nx); e = ones(g.nz, g.nx)
            WT.wt_horizontal_diffusion_energy_increment!(dE, hd, 2, e, dt1)
            wt_allocs_hdiff_e(dE, hd, e, dt1)
            @test wt_allocs_hdiff_e(dE, hd, e, dt1) == 0
        end
        # The bound on a uniform Cartesian axis: the outer Gauss sub-cell (width 5Δ/18, its
        # neighbours at 13Δ/36 inside the spline cell and 5Δ/18 across the cell face) sets it,
        # D_max = (18/5)(36/13 + 18/5) K/Δ² = 22.93 K/Δ² per horizontal direction.
        cfac = (18 / 5) * (36 / 13 + 18 / 5)
        for (Δ, Lz) in ((2000.0, 1000.0), (6000.0, 2000.0))      # 2 km x 250 m, 6 km x 500 m
            g = WT.WTGrid(WT.WTAxis(0.0, 12Δ, 12; periodic = true), WT.WTAxis(0.0, Lz, 4))
            hd = WT.WTHDiff(g, 1)
            Kq = 1000.0
            c = WT.wt_horizontal_diffusion_bound(hd, fill(Kq, g.nz, g.nx), 0.5)
            @test c ≈ cfac * Kq * 0.5 / Δ^2 rtol = 1e-12
            @printf("  horizontal diffusion bound, Δx = %.0f m, Δz = %.0f m, dt = 0.5 s: c = %.4g at K = %.0f m²/s; positivity (c ≤ 1) for K ≤ %.4g, one step (c ≤ %.2g) for K ≤ %.4g m²/s\n",
                    Δ, Lz / 4, c, Kq, Kq / c, WT.WT_HDIF_CMAX, WT.WT_HDIF_CMAX * Kq / c)
        end
        # A Gaussian's variance grows at 2K per unit time (periodic, constant K), and the
        # profile converges to the exact one (dt ∝ Δ², as the vertical test)
        Kq = 400.0; T = 2.0e4; s0 = 3000.0; Lx = 96.0e3
        errs = Float64[]; verr = Float64[]
        for ncx in (24, 48, 96)
            g = WT.WTGrid(WT.WTAxis(0.0, Lx, ncx; periodic = true), WT.WTAxis(0.0, 1000.0, 1))
            hd = WT.WTHDiff(g, 1)
            f(x, t) = s0 / sqrt(s0^2 + 2Kq * t) * exp(-(x - Lx / 2)^2 / (2 * (s0^2 + 2Kq * t)))
            u = repeat(permutedims(wt_cellmeans(g.ax, x -> f(x, 0.0))), g.nz, 1)
            function var(u)
                m0 = sum(g.ax.v .* u[1, :]); xm = sum(g.ax.v .* g.ax.xc .* u[1, :]) / m0
                return sum(g.ax.v .* (g.ax.xc .- xm) .^ 2 .* u[1, :]) / m0
            end
            U = [copy(u)]
            v0 = var(U[1])
            nst = 50 * (ncx ÷ 24)^2
            for n in 1:nst
                WT.wt_horizontal_diffusion!(U, hd, fill(Kq, g.nz, g.nx), T / nst)
            end
            push!(verr, abs((var(U[1]) - v0) / (2Kq * T) - 1))
            push!(errs, relL2(U[1][1, :], wt_cellmeans(g.ax, x -> f(x, T)), g.ax.h))
        end
        ord = log2.(errs[1:end-1] ./ errs[2:end])
        @printf("  horizontal diffusion of a Gaussian (σ0 = 3 km, 2KT = (4 km)²) at Δx = 4, 2, 1 km: variance-growth rel. error %s; rel L2 %s, order %s\n",
                round.(verr; sigdigits = 3), round.(errs; sigdigits = 3), round.(ord; digits = 2))
        # measured: 2.8e-7, 0, 7e-15 (the centroid two-point flux makes the discrete second
        # moment grow at 2K almost exactly; the profile error is the spatial O(Δ²))
        @test all(<(1e-6), verr)
        @test all(>(1.8), ord)
    end

    @testset "threaded step with real threads: bitwise across -t 1 and -t 3 (subprocess)" begin
        bench = joinpath(pkgdir(Scythe), "tools", "fv_transport_bench.jl")
        if !isfile(bench) || Sys.CPU_THREADS < 2
            @info "skipping the real-thread FV check (no bench script or one CPU)"
        else
            d = mktempdir()
            outs = String[]
            for t in (1, 3)
                o = joinpath(d, "t$(t).jld2")
                cmd = `$(Base.julia_cmd()) -t $(t) --project=$(Base.active_project()) $(bench) 20 12 6 $(o)`
                line = readchomp(cmd)
                println("  ", line)
                push!(outs, o)
            end
            a = WT.JLD2.load(outs[1]); b = WT.JLD2.load(outs[2])
            @test all(a[k] == b[k] for k in keys(a))
        end
    end
end
