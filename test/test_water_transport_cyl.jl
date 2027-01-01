# test_water_transport_cyl.jl -- S4: the sub-cell FV / DG-P2 water transport in the axisymmetric
# cylindrical (r, z) metric (src/water_transport.jl, `WTAxis(...; cylindrical = true)`), on its own
# and coupled to the moist-compressible axisymmetric set (`moist_compressible_axisym`).
#
# Geometry (per radian of azimuth): sub-cell volume v_i h_k with v_i = ω_q Δ r_i (the radial
# Gauss weight times the mish radius: the model's own quadrature of ∫ r dr), radial faces placed
# so that (r_{f+1}² − r_f²)/2 = v_i, radial face area r_f h_k (zero at the axis), vertical face
# area v_i. The radial ledger is the AREA-WEIGHTED
# flux r_f F; the divergence is (r_{f+1}F_{f+1} − r_f F_f)/v_i + (F_{k+1} − F_k)/h_k, with no 1/r.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")
include("wt_cart_guard.jl")

const WTc = Scythe
const WWc = Union{Nothing,Matrix{Float64}}

cyl_grid(R, ncr, Lz, ncz) = WTc.WTGrid(WTc.WTAxis(0.0, R, ncr; cylindrical = true),
                                       WTc.WTAxis(0.0, Lz, ncz))

# Area-weighted, exactly divergence-free discrete mass fluxes of the meridional streamfunction ψ
# (r ρ_d u = −∂ψ/∂z, r ρ_d w = ∂ψ/∂r): r_f G_x = −Δ_z ψ / h_k and G_z = Δ_r ψ / v_i, so the
# metric divergence of every sub-cell telescopes to zero.
function cyl_psi_fluxes!(Gx, Gz, g, ψ)
    for f in 1:(g.nx+1), k in 1:g.nz
        Gx[k, f] = -(ψ(g.ax.xf[f], g.az.xf[k+1]) - ψ(g.ax.xf[f], g.az.xf[k])) / g.az.h[k]
    end
    for i in 1:g.nx, f in 1:(g.nz+1)
        Gz[f, i] = (ψ(g.ax.xf[i+1], g.az.xf[f]) - ψ(g.ax.xf[i], g.az.xf[f])) / g.ax.v[i]
    end
    return nothing
end

# the metric divergence ∇·G of area-weighted radial and vertical ledgers, written out here
# independently of the kernels
cyl_div(Gx, Gz, g) = [(Gx[k, i+1] - Gx[k, i]) / g.ax.v[i] + (Gz[k+1, i] - Gz[k, i]) / g.az.h[k]
                      for k in 1:g.nz, i in 1:g.nx]

cyl_total(u, g) = sum(g.ax.v[i] * g.az.h[k] * u[k, i] for k in 1:g.nz, i in 1:g.nx)

# the logistic radial flow u = α r (1 − r²/R²): s = r²/R² obeys ds/dt = 2α s(1 − s), so with
# E = exp(−2αt) the foot of the trajectory through s at t is s₀ = sE/(1 − s + sE), the dry density
# from ρ_d(r, 0) = 1 is ρ_d = E/(1 − s + sE)² (ρ_d r dr is conserved along trajectories) and the
# mixing ratio is q(r, t) = q₀(R √s₀). No flux crosses the axis or the wall.
logi_u(r, α, R) = α * r * (1 - (r / R)^2)
function logi_foot(r, t, α, R)
    s = (r / R)^2; E = exp(-2α * t)
    return R * sqrt(s * E / (1 - s + s * E))
end
logi_rho(r, t, α, R) = (s = (r / R)^2; E = exp(-2α * t); E / (1 - s + s * E)^2)

# the r-weighted mean of f over [a, b] (8-point Gauss)
const CYL_XI = (-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363)
const CYL_OM = (0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763)
function cyl_mean(a, b, f)
    m = 0.5 * (a + b); h = 0.5 * (b - a)
    return sum(CYL_OM[j] * f(m + h * CYL_XI[j]) * (m + h * CYL_XI[j]) for j in 1:8) /
           sum(CYL_OM[j] * (m + h * CYL_XI[j]) for j in 1:8)
end

# `conv = :mean`: the FV convention (the data and the reference are r-weighted sub-cell means; the
# mixing ratio's reference is the mass-weighted mean); `:point`: point values at the Gauss nodes,
# DG's own representation (and the model's: the physics writes point values).
function logi_run(ncr, q0, α, T; recon = :plm, R = 100.0e3, cfl = 0.25, ratio = :upwind,
                  conv = :point)
    g = cyl_grid(R, ncr, 1000.0, 1)
    work = WTc.WTWork(g, 1, [WTc.WTFamily([1])]; reconstruction = recon, ratio_reconstruction = ratio)
    rho = ones(g.nz, g.nx)
    val(f, i) = conv === :point ? f(g.ax.xg[i]) : cyl_mean(g.ax.xf[i], g.ax.xf[i+1], f)
    U = [[val(q0, i) for k in 1:g.nz, i in 1:g.nx]]
    m0 = cyl_total(U[1], g)
    # outflow Courant number at unit dry density, from the face speeds
    um = maximum(abs(logi_u(r, α, R)) for r in g.ax.xf)
    dt0 = cfl * minimum(g.ax.v[i] / (g.ax.a[i+1] + g.ax.a[i]) for i in 1:g.nx) / um /
          exp(2 * abs(α) * T)
    ns = ceil(Int, T / dt0); dt = T / ns
    Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
    t = 0.0; mn = Inf
    for n in 1:ns
        tm = t + 0.5dt
        for f in 1:(g.nx+1), k in 1:g.nz
            r = g.ax.xf[f]
            Gx[k, f] = g.ax.a[f] * logi_rho(r, tm, α, R) * logi_u(r, α, R)
        end
        Gx[:, 1] .= 0.0; Gx[:, end] .= 0.0
        WTc.wt_set_fluxes!(work, Gx, Gz, rho)
        WTc.wt_ssprk3!(U, work, WWc[nothing], dt)
        rho .= work.rhod_end
        mn = min(mn, minimum(U[1]))
        t += dt
    end
    q = U[1] ./ rho
    qex(r) = q0(logi_foot(r, T, α, R))
    qe = conv === :point ? [qex(g.ax.xg[i]) for k in 1:g.nz, i in 1:g.nx] :
         [cyl_mean(g.ax.xf[i], g.ax.xf[i+1], r -> logi_rho(r, T, α, R) * qex(r)) /
          cyl_mean(g.ax.xf[i], g.ax.xf[i+1], r -> logi_rho(r, T, α, R)) for k in 1:g.nz, i in 1:g.nx]
    w = [g.ax.v[i] * g.az.h[k] for k in 1:g.nz, i in 1:g.nx]
    err = sqrt(sum(w .* (q .- qe) .^ 2) / sum(w .* qe .^ 2))
    return err, abs(cyl_total(U[1], g) / m0 - 1), mn
end

@testset "water transport in the axisymmetric cylindrical metric (S4)" begin

    @testset "the cylindrical sub-cell metric" begin
        R = 150.0e3; nc = 15
        ax = WTc.WTAxis(0.0, R, nc; cylindrical = true)
        Δ = R / nc
        @test ax.cylindrical && ax.a[1] === 0.0 && ax.a == ax.xf
        # ω_q Δ r_q: the model's ∫ r dr quadrature (`_eb_horizontal_weight`)
        @test ax.v == [WTc.WT_GAUSS_W[mod1(i, 3)] * Δ * ax.xg[i] for i in 1:ax.n]
        @test all(>(0.0), ax.v)
        # the faces enclose exactly those volumes; the cell faces are the spline cell faces; each
        # Gauss point lies inside its own sub-cell
        @test maximum(abs((ax.xf[i+1]^2 - ax.xf[i]^2) / 2 - ax.v[i]) / ax.v[i] for i in 1:ax.n) < 1e-12
        @test maximum(abs(ax.xf[3j+1] - j * Δ) for j in 0:nc) < 1e-12 * R
        @test all(i -> ax.xf[i] < ax.xg[i] < ax.xf[i+1], 1:ax.n)
        @test ax.h == diff(ax.xf)
        # face interpolation is P2-exact at the moved sub-faces
        gq = cyl_grid(R, nc, 4000.0, 2)
        p(r) = 1.0 + 3e-5 * r - 2e-10 * r^2
        vq = [p(gq.ax.xg[i]) for k in 1:gq.nz, i in 1:gq.nx]
        Fq = zeros(gq.nz, gq.nx + 1)
        WTc.wt_face_values_x!(Fq, vq, gq)
        @test maximum(abs(Fq[k, f] - p(gq.ax.xf[f])) for k in 1:gq.nz, f in 1:(gq.nx+1)) < 1e-12
        # each spline cell's three volumes sum to its exact ∫ r dr (Gauss is exact on r)
        cellv = [sum(ax.v[3j-2:3j]) for j in 1:nc]
        exact = [0.5 * ((j * Δ)^2 - ((j - 1) * Δ)^2) for j in 1:nc]
        @test maximum(abs.(cellv .- exact) ./ exact) < 1e-14
        @test abs(sum(ax.v) / (0.5 * R^2) - 1) < 1e-14
        @test_throws ArgumentError WTc.WTAxis(-1.0, R, nc; cylindrical = true)
        @test_throws ArgumentError WTc.WTAxis(0.0, R, nc; cylindrical = true, periodic = true)
        # Cartesian: unit face areas and the sub-cell widths, the same numbers
        cx = WTc.WTAxis(0.0, R, nc)
        @test !cx.cylindrical && all(==(1.0), cx.a) && cx.v == cx.h
        # Zhang-Shu's element mean is the Cartesian one: refused in the cylindrical metric
        g = cyl_grid(R, 5, 1000.0, 2)
        @test_throws ArgumentError WTc.WTWork(g, 1, [WTc.WTFamily([1])]; reconstruction = :dg,
                                              dg_limiter = :zhangshu)
    end

    @testset "(f) Cartesian kernels are bitwise unchanged" begin
        # re-seeded 2026-12-25 for the order-free DG fallback sweep (3f8dc39); was
        # 0x347a66e2aa29eb4c, still reproduced bitwise with Scythe.WT_DG_SWEEP_IN_PLACE[] = true
        # DEFAULT LIMITER (2027-01-01, :subcell): first the value with the default before it, by name
        @test wt_cart_guard(:mood_outflow) === 0x961255e0e3064195
        @test wt_cart_guard() === 0x39920437d60eb39c
    end

    @testset "(a) constant mixing ratio: divergence-free overturning through the axis" begin
        R = 20.0e3; Lz = 10.0e3
        g = cyl_grid(R, 20, Lz, 20)
        ψ(r, z) = 5.0 * r^2 * (1 - r / R)^2 * sin(π * z / Lz)
        Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
        cyl_psi_fluxes!(Gx, Gz, g, ψ)
        @test all(==(0.0), Gx[:, 1]) && maximum(abs.(cyl_div(Gx, Gz, g))) < 1e-14 * maximum(abs.(Gz))
        rho = [1.1 * exp(-g.az.xg[k] / 8000.0) for k in 1:g.nz, i in 1:g.nx]
        q0 = 0.012
        for recon in (:plm, :dg)
            work = WTc.WTWork(g, 1, [WTc.WTFamily([1])]; reconstruction = recon)
            U = [q0 .* rho]; r = copy(rho); drift = 0.0
            for n in 1:300
                WTc.wt_set_fluxes!(work, Gx, Gz, r)
                WTc.wt_ssprk3!(U, work, WWc[nothing], 2.0)
                r .= work.rhod_end
                drift = max(drift, maximum(abs.(U[1] ./ (q0 .* r) .- 1)))
            end
            @printf("  divergence-free overturning, %s: max |q/q0 - 1| over 300 steps %.1e\n", recon, drift)
            @test drift < 1e-12
        end
    end

    @testset "(a) constant mixing ratio: divergent flow, the mass closure from a poor first guess" begin
        R = 30.0e3; Lz = 10.0e3
        g = cyl_grid(R, 15, Lz, 20)
        Rr = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
        Zz = [g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
        rho = @. 1.1 * exp(-Zz / 8000.0) * (1 + 0.05 * cos(π * Rr / R))
        q0 = 0.012
        for recon in (:plm, :dg)
            work = WTc.WTWork(g, 1, [WTc.WTFamily([1])]; reconstruction = recon)
            U = [q0 .* rho]; r = copy(rho); drift = 0.0; εmax = 0.0; dmax = 0.0
            Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx); F = zeros(g.nz, g.nx + 1)
            dt = 2.0
            for n in 1:200
                # a divergent "dynamics": radial and vertical winds that do not balance, the face
                # mass fluxes formed from the current density, and the density's increment their
                # exact metric divergence (dry mass conserved to rounding)
                tt = n * dt
                u = @. 8.0 * sin(π * Rr / R) * cos(π * Zz / Lz) * (1 + 0.3 * sin(tt / 150.0))
                w = @. 3.0 * sin(π * Zz / Lz) * cos(π * Rr / (2R))
                WTc.wt_face_values_x!(F, r .* u, g)
                for f in 1:(g.nx+1), k in 1:g.nz
                    Gx[k, f] = g.ax.a[f] * F[k, f]
                end
                Gx[:, 1] .= 0.0; Gx[:, end] .= 0.0
                WTc.wt_face_values_z!(Gz, r .* w, g)
                Gz[1, :] .= 0.0; Gz[end, :] .= 0.0
                rb = r .- dt .* cyl_div(Gx, Gz, g)
                # the closure sees only a wrong first guess of the radial flux (20 % off, varying)
                for f in 1:(g.nx+1), k in 1:g.nz
                    work.Gx0[k, f] = Gx[k, f] * (1 + 0.2 * sin(0.7 * f + 0.3 * k))
                end
                ε = WTc.wt_mass_closure!(work, r, rb, dt)
                εmax = max(εmax, abs(ε))
                @test work.Gx[:, 1] == zeros(g.nz)        # the axis face: exactly zero
                WTc.wt_ssprk3!(U, work, WWc[nothing], dt)
                dmax = max(dmax, maximum(abs.(work.rhod_end .- rb) ./ rb))
                r = rb
                drift = max(drift, maximum(abs.(U[1] ./ (q0 .* r) .- 1)))
            end
            @printf("  divergent flow + closure, %s: max |q/q0 - 1| %.1e; closure reproduces the density increment to %.1e; max|ε| %.1e /s\n",
                    recon, drift, dmax, εmax)
            @test drift < 1e-11 && dmax < 1e-13 && εmax < 1e-15
        end
    end

    @testset "(c) radial advection convergence (logistic flow, analytic q), FV and DG" begin
        # Each scheme in its own representation, as the Cartesian tests: FV on sub-cell means
        # (with point data FV is first order in x-z and r-z alike: the point-as-mean reading),
        # DG on point values. The x-z twin of this flow (u = αx(1 − x²/L²)) measures FV 1.74 / 2.03
        # and DG 2.55 / 2.20 (ring / axis profile, 160 -> 320 cells).
        α = 1.0e-3; T = 500.0
        ring(r) = exp(-((r - 30.0e3) / 7.0e3)^2)
        axisb(r) = exp(-(r / 15.0e3)^2)
        res = Dict{Tuple{Symbol,Symbol},Vector{Float64}}()
        for (pname, q0) in ((:ring, ring), (:axis, axisb)), recon in (:plm, :dg)
            errs = Float64[]
            for ncr in (20, 40, 80, 160)
                e, dm, mn = logi_run(ncr, q0, α, T; recon, conv = recon === :dg ? :point : :mean)
                push!(errs, e)
                @test dm < 1e-12 && mn >= 0.0
            end
            res[(pname, recon)] = errs
            ord = log2.(errs[1:end-1] ./ errs[2:end])
            @printf("  logistic radial flow, %-4s %-3s: rel L2 %s, observed order %s\n", pname, recon,
                    string(round.(errs; sigdigits = 3)), string(round.(ord; digits = 2)))
        end
        ordlast(e) = log2(e[end-1] / e[end])
        @test ordlast(res[(:ring, :plm)]) > 1.6 && ordlast(res[(:axis, :plm)]) > 1.8
        @test ordlast(res[(:ring, :dg)]) > 2.4 && ordlast(res[(:axis, :dg)]) > 2.4
        @test res[(:ring, :dg)][end] < res[(:ring, :plm)][end]
    end

    @testset "(b, d) overturning through the axis: conservation, positivity, family bounds" begin
        R = 20.0e3; Lz = 10.0e3; Tt = 1000.0
        g = cyl_grid(R, 20, Lz, 20)
        ψ(r, z, t) = 5.0 * r^2 * (1 - r / R)^2 * sin(π * z / Lz) * cos(π * t / Tt)
        Rr = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
        Zz = [g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
        # one blob ON the axis column, one off it; the number/mass ratio varies 50-fold
        q0 = @. 1e-3 * (exp(-(Rr^2 + (Zz - 3000.0)^2) / 1500.0^2) +
                        exp(-((Rr - 9000.0)^2 + (Zz - 6500.0)^2) / 1800.0^2))
        rat = @. 1e7 * exp(2.0 * sin(Rr / 3000.0) + Zz / 5000.0)
        rlo, rhi = extrema(rat)
        Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
        for (recon, ratio) in ((:plm, :upwind), (:plm, :limited), (:dg, :limited))
            work = WTc.WTWork(g, 2, [WTc.WTFamily([1, 2])]; reconstruction = recon,
                              ratio_reconstruction = ratio)
            U = [copy(q0), q0 .* rat]
            m0 = cyl_total(U[1], g); n0 = cyl_total(U[2], g)
            dt = 2.0; t = 0.0; mn = Inf; axisflux = 0.0; drift = 0.0
            for n in 1:round(Int, Tt / dt)
                cyl_psi_fluxes!(Gx, Gz, g, (r, z) -> ψ(r, z, t + 0.5dt))
                WTc.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
                WTc.wt_ssprk3!(U, work, WWc[nothing, nothing], dt)
                mn = min(mn, minimum(U[1]), minimum(U[2]))
                axisflux = max(axisflux, maximum(abs.(work.Fx[1][:, 1])), maximum(abs.(work.Fx[2][:, 1])))
                drift = max(drift, abs(cyl_total(U[1], g) / m0 - 1), abs(cyl_total(U[2], g) / n0 - 1))
                t += dt
            end
            live = U[1] .> 1e-8 * maximum(U[1])
            r = U[2][live] ./ U[1][live]
            nout = count(x -> x < rlo * (1 - 1e-12) || x > rhi * (1 + 1e-12), r)
            e = sqrt(cyl_total((U[1] .- q0) .^ 2, g) / cyl_total(q0 .^ 2, g))
            # the axis column's own content is conserved through the exchange with its neighbour
            @printf("  overturning reversal %s/%s: rel L2 %.3e, max mass drift %.1e, min %.1e, n/q out of range %d of %d, axis flux %.1e\n",
                    recon, ratio, e, drift, mn, nout, length(r), axisflux)
            @test drift < 1e-12 && mn >= 0.0 && nout == 0 && axisflux == 0.0 && e < 0.3
        end
        # converging onto the axis: the logistic flow reversed squeezes a ring into the axis
        # column, whose volume is the smallest; mass exact and positive
        e, dm, mn = logi_run(40, r -> exp(-((r - 60.0e3) / 10.0e3)^2), -1.0e-3, 1500.0)
        @printf("  logistic convergence onto the axis: rel L2 %.3e, mass drift %.1e, min %.1e\n", e, dm, mn)
        @test dm < 1e-12 && mn >= 0.0
    end

    @testset "threaded split: bitwise the serial step in the cylindrical metric" begin
        nbad = 0; ncase = 0
        for recon in (:plm, :upwind, :dg), rat in (:limited, :upwind)
            g = cyl_grid(24000.0, 7, 9000.0, 6)
            fams = [WTc.WTFamily([1]), WTc.WTFamily([2, 2 + 1])]
            rd = [1.1 * exp(-g.az.xg[k] / 8000.0) for k in 1:g.nz, i in 1:g.nx]
            rb = rd .* (1 .+ 1e-6 .* [sin(0.7 * k + 0.3 * i) for k in 1:g.nz, i in 1:g.nx])
            ψ(r, z) = 0.02 * r^2 * (1 - r / g.ax.L) * sin(π * z / g.az.L)
            U0 = [[1e-3 * m * exp(-(g.ax.xg[i] / 6000.0)^2 - ((g.az.xg[k] - 4000.0) / 1500.0)^2) *
                   (1 + 0.2 * sin(m * i)) for k in 1:g.nz, i in 1:g.nx] for m in 1:3]
            U0[2+1][2, 5] = 0.0; U0[2][2, 5] = 0.0
            W = WWc[nothing, fill(6.0, g.nz, g.nx), fill(4.0, g.nz, g.nx)]
            run(nch) = begin
                w = WTc.WTWork(g, 3, fams; reconstruction = recon, ratio_reconstruction = rat)
                Gz = zeros(g.nz + 1, g.nx)
                cyl_psi_fluxes!(w.Gx0, Gz, g, ψ)
                U = deepcopy(U0); ε = 0.0; c = 0.0
                for n in 1:3
                    w.nchunk[] = nch
                    ε = WTc.wt_mass_closure!(w, rd, rb, 2.0; threaded = nch > 0)
                    c = WTc.wt_ssprk3!(U, w, W, 2.0; threaded = nch > 0)
                end
                (U, w.Fsed, w.Gx, w.Gz, ε, c)
            end
            ref = run(0)
            for nch in (1, 2, 5, g.nx + 2)
                ncase += 1
                r = run(nch)
                nbad += !(all(r[1][m] == ref[1][m] for m in 1:3) && all(r[2][m] == ref[2][m] for m in 1:3) &&
                          r[3] == ref[3] && r[4] == ref[4] && r[5] == ref[5] && r[6] == ref[6])
            end
        end
        @printf("  cylindrical threaded split vs serial: %d of %d pairs differ in any bit\n", nbad, ncase)
        @test nbad == 0
    end

    @testset "(e) sedimentation and vertical diffusion: column and domain budgets" begin
        R = 12.0e3; Lz = 8.0e3
        g = cyl_grid(R, 4, Lz, 16)
        Rr = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
        Zz = [g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
        shaft = @. 2e-3 * exp(-(Rr / 5000.0)^2) * (3000.0 <= Zz <= 5000.0)
        work = WTc.WTWork(g, 2, [WTc.WTFamily([1, 2])]; vertical_diffusion = true,
                          ratio_reconstruction = :limited)
        ψ(r, z) = 1.5 * r^2 * (1 - r / R)^2 * sin(π * z / Lz)
        Gx = zeros(g.nz, g.nx + 1); Gz = zeros(g.nz + 1, g.nx)
        U = [copy(shaft), shaft .* 1e6]
        m0 = [cyl_total(U[m], g) for m in 1:2]
        col0 = [sum(g.az.h .* U[1][:, i]) for i in 1:g.nx]
        out = zeros(2, g.nx); mn = Inf; lid = 0.0
        dt = 1.0
        K = [g.az.xg[k] < 2000.0 ? 60.0 * sin(π * g.az.xg[k] / 2000.0)^2 : 0.0 for k in 1:g.nz, i in 1:g.nx]
        # (i) sedimentation + diffusion alone: each column's budget closes by itself
        Wq = zeros(g.nz, g.nx); Wn = zeros(g.nz, g.nx)
        for n in 1:1200
            @. Wq = min(9.0, 6.0 * (max(U[1], 0.0) / 1e-3)^0.2); @. Wn = 0.6 * Wq
            WTc.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
            WTc.wt_ssprk3!(U, work, WWc[Wq, Wn], dt)
            WTc.wt_vertical_diffusion!(U, work, K, dt)
            for m in 1:2, i in 1:g.nx
                out[m, i] += dt * work.Fsed[m][1, i]
            end
            lid += sum(abs, work.Fsed[1][end, :])
            mn = min(mn, minimum(U[1]), minimum(U[2]))
        end
        colres = maximum(abs(sum(g.az.h .* U[1][:, i]) + out[1, i] - col0[i]) / col0[1] for i in 1:g.nx)
        dom = [abs(cyl_total(U[m], g) + sum(g.ax.v .* out[m, :]) - m0[m]) / m0[m] for m in 1:2]
        @printf("  sedimentation + diffusion, no flow: column residual %.1e, domain residual (v-weighted) %.1e / %.1e, ground share %.3f\n",
                colres, dom..., sum(g.ax.v .* out[1, :]) / m0[1])
        @test colres < 1e-12 && maximum(dom) < 1e-12 && mn >= 0.0 && lid == 0.0
        # (ii) with the overturning crossing the axis: the domain budget closes with the
        # v-weighted ground ledger
        U = [copy(shaft), shaft .* 1e6]; out .= 0.0
        cyl_psi_fluxes!(Gx, Gz, g, ψ)
        for n in 1:1200
            @. Wq = min(9.0, 6.0 * (max(U[1], 0.0) / 1e-3)^0.2); @. Wn = 0.6 * Wq
            WTc.wt_set_fluxes!(work, Gx, Gz, ones(g.nz, g.nx))
            WTc.wt_ssprk3!(U, work, WWc[Wq, Wn], dt)
            WTc.wt_vertical_diffusion!(U, work, K, dt)
            for m in 1:2, i in 1:g.nx
                out[m, i] += dt * work.Fsed[m][1, i]
            end
            mn = min(mn, minimum(U[1]), minimum(U[2]))
        end
        dom = [abs(cyl_total(U[m], g) + sum(g.ax.v .* out[m, :]) - m0[m]) / m0[m] for m in 1:2]
        @printf("  sedimentation + diffusion + overturning: domain residual %.1e / %.1e, min %.1e\n", dom..., mn)
        @test maximum(dom) < 1e-12 && mn >= 0.0
        @test WTc.wt_total(U[1], g) == cyl_total(U[1], g)
    end

    @testset "(g) explicit horizontal (radial) diffusion: budgets, positivity, axis regularity" begin
        # (i) a family with spikes on and next to the axis, a variable K, at and far beyond the
        # explicit bound: conservation with the r-weighted volumes, positivity, the family
        # ratios, zero flux through the axis (zero area) and the outer wall, the ledger, the
        # energy partner
        g = cyl_grid(30.0e3, 10, 2000.0, 2)
        hd = WTc.WTHDiff(g, 2)
        Rr = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
        K = @. 300.0 * (1.0 + 0.7 * cos(Rr / 4000.0))^2
        q = @. 1e-3 * exp(-(Rr / 3000.0)^2) + 5e-4 * (Rr > 20.0e3)
        q[:, 1] .= 2e-3; q[:, 2] .= 0.0                       # a spike on the axis, a hole beside it
        U = [copy(q), q .* (1e6 .* (1.0 .+ 0.5 .* sin.(Rr ./ 2000.0)))]
        U0 = deepcopy(U)
        ok0 = U[1] .> 0
        rlo, rhi = extrema(U[2][ok0] ./ U[1][ok0])
        c1 = WTc.wt_horizontal_diffusion_bound(hd, K, 1.0)
        for cwant in (1.0, 25.0)
            U = deepcopy(U0)
            m0 = [cyl_total(U[m], g) for m in 1:2]
            dt = cwant / c1
            nsub = WTc.wt_horizontal_diffusion!(U, hd, K, dt)
            cons = maximum(abs(cyl_total(U[m], g) / m0[m] - 1) for m in 1:2)
            ok = U[1] .> 0
            r = U[2][ok] ./ U[1][ok]
            oor = count(x -> x < rlo * (1 - 1e-12) || x > rhi * (1 + 1e-12), r)
            axis = maximum(abs, hd.Fx[1][:, 1]) + maximum(abs, hd.Fx[2][:, 1])
            wall = maximum(abs, hd.Fx[1][:, end]) + maximum(abs, hd.Fx[2][:, end])
            led = maximum(abs(U[m][k, i] - U0[m][k, i] + dt * (hd.Fx[m][k, i+1] - hd.Fx[m][k, i]) / g.ax.v[i]) /
                          maximum(abs.(U0[m])) for m in 1:2, i in 1:g.nx, k in 1:g.nz)
            e = [4.2e3 * (295.0 - Rr[k, i] / 1.0e4) - 2.5e6 for k in 1:g.nz, i in 1:g.nx]
            dE = zeros(g.nz, g.nx)
            WTc.wt_horizontal_diffusion_energy_increment!(dE, hd, 1, e, dt)
            esum = abs(cyl_total(dE, g)) / cyl_total(abs.(dE), g)
            @printf("  radial diffusion at c = %.3g: %d sub-steps, rel. mass change %.1e, min %.1e, n/q out of range %d, axis/wall flux %.1e/%.1e, ledger %.1e, energy-partner sum %.1e\n",
                    cwant, nsub, cons, minimum(minimum.(U)), oor, axis, wall, led, esum)
            @test cons < 1e-14 && minimum(minimum.(U)) >= 0.0 && oor == 0
            @test axis == 0.0 && wall == 0.0 && led < 1e-12 && esum < 1e-14
            @test nsub == ceil(Int, cwant / WTc.WT_HDIF_CMAX)
        end
        # (ii) axis regularity and convergence: a Gaussian centred on the axis against the exact
        # axisymmetric solution s0²/(s0² + 4Kt) exp(−r²/(s0² + 4Kt)) (r-weighted sub-cell means)
        Kq = 500.0; T = 1.0e4; s0 = 4000.0; R = 40.0e3
        ex(r, t) = s0^2 / (s0^2 + 4Kq * t) * exp(-r^2 / (s0^2 + 4Kq * t))
        errs = Float64[]; eax = Float64[]; erest = Float64[]; m2err = Float64[]
        for ncr in (20, 40, 80)
            g = cyl_grid(R, ncr, 1000.0, 1)
            hd = WTc.WTHDiff(g, 1)
            mean(i, t) = cyl_mean(g.ax.xf[i], g.ax.xf[i+1], r -> ex(r, t))
            U = [[mean(i, 0.0) for k in 1:g.nz, i in 1:g.nx]]
            # the second radial moment Σ v ⟨r²⟩ ρ (⟨r²⟩ = (r_a² + r_b²)/2 the ring's r-weighted
            # mean of r²) grows at 4K Σ v ρ, as ∂t ∫ρ r² r dr = 4K ∫ρ r dr in the continuum
            r2 = [(g.ax.xf[i]^2 + g.ax.xf[i+1]^2) / 2 for i in 1:g.nx]
            mom2(u) = sum(g.ax.v .* r2 .* u[1, :])
            M0 = sum(g.ax.v .* U[1][1, :]); m20 = mom2(U[1])
            nst = 50 * (ncr ÷ 20)^2
            for n in 1:nst
                WTc.wt_horizontal_diffusion!(U, hd, fill(Kq, g.nz, g.nx), T / nst)
            end
            ue = [mean(i, T) for i in 1:g.nx]
            d = abs.(U[1][1, :] .- ue) ./ maximum(ue)
            push!(eax, maximum(d[1:WTc.WT_NQ]))
            push!(erest, maximum(d[WTc.WT_NQ+1:end]))
            push!(errs, sqrt(sum(g.ax.v .* (U[1][1, :] .- ue) .^ 2) / sum(g.ax.v .* ue .^ 2)))
            push!(m2err, abs((mom2(U[1]) - m20) / (4Kq * T * M0) - 1))
            # no axis spike or dip: the profile falls monotonically from the axis
            @test all(diff(U[1][1, 1:2*WTc.WT_NQ]) .< 0.0)
        end
        ord = log2.(errs[1:end-1] ./ errs[2:end])
        @printf("  radial diffusion of an axis Gaussian (s0 = 4 km to 6 km) at Δr = 2, 1, 0.5 km: rel L2 %s (order %s); max error on the axis cell %s vs elsewhere %s; second-moment growth vs 4K: %s\n",
                round.(errs; sigdigits = 3), round.(ord; digits = 2), round.(eax; sigdigits = 3),
                round.(erest; sigdigits = 3), round.(m2err; sigdigits = 3))
        @test all(>(1.8), ord)
        @test all(eax .<= 2.0 .* erest)                    # the axis cell is no worse than the rest
        @test all(<(1e-10), m2err)                         # exact in the area coordinate
    end

    # ── coupled to the axisymmetric moist-compressible set ─────────────────────────────────
    tmp = mktempdir()
    hrm(p) = sparse(Int64[], Int64[], Float64[], size(p.spectral, 1), size(p.spectral, 2))

    @testset "model: the axisymmetric set runs the FV path in the cylindrical metric" begin
        model, patch, pts, col = fvm_model(tmp, "cyl_build"; mode = :fv_condensate, axisym = true)
        fvm_seed!(patch, pts, model, col; axisym = true)
        @test isempty(Scythe.fvw_option_refusals(model.equation_set, model.options, model.physical_params))
        mt = createModelTile(patch, patch, model, hrm(patch))
        fp = Scythe.fvw_patch(patch, model, mt.fvw)
        ax = fp.work.grid.ax
        isb = patch.ibasis.data[1, 1]
        @test mt.fvw.active && ax.cylindrical && ax.a[1] === 0.0 &&
              isapprox(ax.v, [WTc.WT_GAUSS_W[mod1(i, 3)] * isb.params.DX * isb.mishPoints[i]
                              for i in eachindex(isb.mishPoints)]; rtol = 1e-14)
        # the Cartesian slice keeps the Cartesian metric
        m2, p2, pts2, col2 = fvm_model(tmp, "cart_build"; mode = :fv_condensate)
        fvm_seed!(p2, pts2, m2, col2)
        mt2 = createModelTile(p2, p2, m2, hrm(p2))
        @test !Scythe.fvw_patch(p2, m2, mt2.fvw).work.grid.ax.cylindrical
        # the RLR cylinder is admitted since its ring-wise transport, and is on the DG default
        # (test_water_transport_rlr*.jl); the Cartesian box RRR is admitted
        # (test_water_transport_rrr*.jl)
        @test !any(p -> p.first === :water_transport,
                   Scythe.fvw_option_refusals("moist_compressible_RLR", model.options, model.physical_params))
        @test Scythe.water_transport_default("moist_compressible_RLR", "RLR", 1).mode === :dg_condensate
        @test !any(p -> p.first === :water_transport,
                   Scythe.fvw_option_refusals("moist_compressible_RRR", model.options, model.physical_params))
    end

    @testset "model: constant mixing ratio stays constant (axisymmetric, no physics)" begin
        q0 = 1.0e-3
        res = Dict{Symbol,Float64}()
        for axisym in (false, true)
            model, patch, pts, col = fvm_model(tmp, "cyl_q0_$(axisym)"; condensation = false,
                                               precipitation = false, axisym)
            raw = fvm_seed!(patch, pts, model, col; qconst = q0, axisym)
            V = model.grid_params.vars; kDim = model.grid_params.kDim
            mt0 = createModelTile(patch, patch, model, hrm(patch))
            rdbar = collect(view(Scythe.ref_rho_d(mt0.ref_state), :, 1))
            rc_i = Scythe.mc_slot(V, "rho_c")
            for gg in 1:size(raw, 1)
                raw[gg, rc_i, 1] = q0 * rdbar[mod1(gg, kDim)]
            end
            dpre = Ref(0.0)
            rec = function (t, shared, fp)
                rc = reshape(view(fp.sh.state, :, 1), kDim, :)
                dpre[] = max(dpre[], maximum(abs.(rc ./ (q0 .* fp.rhod_prev) .- 1)))
            end
            out, fp, _ = fvm_run(model, patch, 1, 40; record = rec, raw = raw)
            res[axisym ? :cyl : :cart] = dpre[]
            res[axisym ? :gz_cyl : :gz_cart] = fp.gz_rel_max
            res[axisym ? :eps_cyl : :eps_cart] = fp.eps_max
            res[axisym ? :T_cyl : :T_cart] = fp.steps * model.ts
        end
        @printf("  q = const over 40 steps vs pre-refit rho_d: x-z %.2e, axisymmetric %.2e; closure Gz vs rho_d w (rel L2) x-z %.2e, axisymmetric %.2e; max|eps| %.1e / %.1e\n",
                res[:cart], res[:cyl], res[:gz_cart], res[:gz_cyl], res[:eps_cart], res[:eps_cyl])
        # The closure's vertical flux is the dynamics' own ρ_d w in the axisymmetric metric as
        # well as in x-z (with the Cartesian sub-faces it was 8e-2, 27 % on the axis column).
        # The closure removes a global ε uniformly; with the unweighted radial refit (before the
        # radially weighted fit, Springsteel `i_weight = :radial`) the refit of ρ_d lost
        # −3e-9 .. −1.3e-8 of Σ W r ρ_d per step, ε reached 2.6e-8 /s and q drifted by ∫ε dt. The
        # weighted refit conserves Σ W r ρ_d as the x-z refit conserves Σ W ρ_d
        # (test/test_axisym_mass_conservation.jl): no ε, q = q0 to rounding in both metrics.
        @test res[:cart] < 1e-10 && res[:cyl] < 1e-10 && res[:eps_cyl] < 1e-13 &&
              res[:gz_cyl] < 2 * res[:gz_cart]
    end

    @testset "model: warm and ice, condensate budget and energy ledger close with the r-weighted volumes" begin
        for ice in (false, true)
            model, patch, pts, col = fvm_model(tmp, "cyl_warm$(ice)"; mode = :fv_condensate,
                                               ice, ts = ice ? 0.25 : 0.5, axisym = true)
            raw = fvm_seed!(patch, pts, model, col; axisym = true, xr = 2000.0)
            hx = fvm_weights(model, patch)
            kDim = model.grid_params.kDim
            bres = Ref(0.0); eres = Ref(0.0)
            rec = function (t, shared, fp)
                g = fp.work.grid
                dm = 0.0; o = 0.0; eout = 0.0; scale = 0.0
                for m in 1:fp.nmom
                    Scythe._fvw_is_mass(fp.names[m]) || continue
                    dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                    scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                    if fp.ecol[m] > 0
                        e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                        o += model.ts * sum(g.ax.v .* fp.work.Fsed[m][1, :])
                        eout += model.ts * sum(g.ax.v .* e[1, :] .* fp.work.Fsed[m][1, :])
                    end
                end
                bres[] = max(bres[], abs(dm + o) / scale)
                dE = sum(hx .* view(fp.sh.out, :, 1))
                eres[] = max(eres[], abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
            end
            out, fp, _ = fvm_run(model, patch, 1, ice ? 20 : 40; raw = raw, record = rec)
            println("  axisym $(ice ? "ice" : "warm"): ", Scythe.fvw_census_line(fp))
            @printf("  axisym %s: per-step condensate budget %.1e, energy ledger %.1e\n",
                    ice ? "ice" : "warm", bres[], eres[])
            @test fp.trans_new_neg == 0 && fp.courant_max < 0.5 && bres[] < 1e-12 && eres[] < 1e-12
        end
    end

    @testset "model: :fv and :dg carry the vapor; total water closes against the surface (axisymmetric)" begin
        for mode in (:fv, :dg)
            model, patch, pts, col = fvm_model(tmp, "cyl_wtot_$(mode)"; mode, axisym = true)
            raw = fvm_seed!(patch, pts, model, col; axisym = true, xr = 2000.0)
            w = fvm_weights(model, patch)
            Wprev = Ref(NaN); worst = Ref(0.0)
            rec = function (t, shared, fp)
                Wt = fvm_total_water(fp, w)
                g = fp.work.grid
                o = sum(model.ts * sum(g.ax.v .* fp.work.Fsed[m][1, :]) for m in fvm_mass_moments(fp))
                isnan(Wprev[]) || (worst[] = max(worst[], abs(Wt - Wprev[] + o) / Wt))
                Wprev[] = Wt
            end
            out, fp, _ = fvm_run(model, patch, 1, 40; raw = raw, record = rec)
            println("  axisym :$(mode): ", Scythe.fvw_census_line(fp))
            @test fp.trans_new_neg == 0 && worst[] < 1e-13 &&
                  abs(fp.water - fp.water0 + fp.sfc_mass) / fp.water0 < 1e-12
        end
    end

    @testset "model: MYNN + FV in the axisymmetric metric, budgets close with the diffusion" begin
        model, patch, pts, col = fvm_model(tmp, "cyl_mynn"; mode = :fv_condensate, mynn = true,
                                           axisym = true)
        raw = fvm_seed!(patch, pts, model, col; axisym = true, xr = 2000.0)
        hx = fvm_weights(model, patch)
        kDim = model.grid_params.kDim
        bres = Ref(0.0); eres = Ref(0.0); fdif = Ref(0.0)
        rec = function (t, shared, fp)
            g = fp.work.grid
            dm = 0.0; o = 0.0; eout = 0.0; scale = 0.0
            for m in 1:fp.nmom
                Scythe._fvw_is_mass(fp.names[m]) || continue
                dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                if fp.ecol[m] > 0
                    e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                    o += model.ts * sum(g.ax.v .* fp.work.Fsed[m][1, :])
                    eout += model.ts * sum(g.ax.v .* e[1, :] .* fp.work.Fsed[m][1, :])
                end
                fdif[] = max(fdif[], maximum(abs.(fp.work.Fdif[m])))
            end
            bres[] = max(bres[], abs(dm + o) / scale)
            dE = sum(hx .* view(fp.sh.out, :, 1))
            eres[] = max(eres[], abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
        end
        out, fp, _ = fvm_run(model, patch, 1, 20; raw = raw, record = rec)
        println("  axisym MYNN: ", Scythe.fvw_census_line(fp))
        @printf("  axisym MYNN + FV: condensate budget %.1e, energy ledger %.1e, max diffusive flux %.2e\n",
                bres[], eres[], fdif[])
        @test fp.trans_new_neg == 0 && bres[] < 1e-12 && eres[] < 1e-12 && fdif[] > 0.0
    end
end
