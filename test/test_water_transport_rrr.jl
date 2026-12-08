# test/test_water_transport_rrr.jl -- the FV/DG water transport on the 3-D Cartesian box (RRR):
# the y direction on the same face-flux ledger (src/water_transport.jl, `WTGrid(ax, ay, az)`).
# Scheme level (no model): the layout, the Poisson mass closure, free-stream preservation,
# conservation (walls and periodic), positivity, a y-uniform box reproducing the x-z slice, the
# x <-> y transposition symmetry, the threaded split, allocations.

using Test
using Scythe
using Springsteel

const W3 = Scythe
const W3W = Union{Nothing,Matrix{Float64}}

# A box of ncx x ncy x ncz spline cells.
function w3_grid(; Lx = 24000.0, Ly = 18000.0, Lz = 9000.0, ncx = 4, ncy = 3, ncz = 6,
                 perx = false, pery = false)
    return W3.WTGrid(W3.WTAxis(0.0, Lx, ncx; periodic = perx),
                     W3.WTAxis(0.0, Ly, ncy; periodic = pery), W3.WTAxis(0.0, Lz, ncz))
end

# The sub-cell coordinates of every (k, c) of a box.
function w3_coords(g)
    X = zeros(g.nz, g.ncol); Y = similar(X); Z = similar(X)
    for i in 1:g.nx, j in 1:g.ny, k in 1:g.nz
        c = (i - 1) * g.ny + j
        X[k, c] = g.ax.xg[i]; Y[k, c] = g.ay.xg[j]; Z[k, c] = g.az.xg[k]
    end
    return X, Y, Z
end

# A divergent 3-D flow with closed walls (or periodic seams) and a lid: face fluxes `ρ u` etc.
# from the P2 face values, walls and lid zeroed, and the dry density they carry to over dt
# (exactly mass-conserving: the discrete divergence of those faces). Returns (Gx, Gy, Gz, rb).
function w3_flow(g, ra, dt; amp = 1.0, t = 0.0)
    X, Y, Z = w3_coords(g)
    Lx, Ly, Lz = g.ax.L, g.ay.L, g.az.L
    px = g.ax.periodic; py = g.ay.periodic
    u = @. amp * 10.0 * (px ? (1.0 + 0.5 * cos(2π * X / Lx)) : sin(π * X / Lx)) * cos(π * Z / Lz) *
           (1.0 + 0.3 * cos(2π * Y / Ly + t))
    v = @. amp * 7.0 * (py ? (0.6 + 0.5 * sin(2π * Y / Ly)) : sin(π * Y / Ly)) * cos(π * Z / Lz) *
           (1.0 + 0.4 * sin(2π * X / Lx))
    w = @. amp * 2.0 * sin(π * Z / Lz) * sin(2π * X / Lx + 0.3) * cos(2π * Y / Ly)
    Gx = zeros(g.nz, W3._wt_nfx(g)); Gy = zeros(g.nz, W3._wt_nfy(g)); Gz = zeros(g.nz + 1, g.ncol)
    W3.wt_face_values_x!(Gx, ra .* u, g)
    W3.wt_face_values_y!(Gy, ra .* v, g)
    W3.wt_face_values_z!(Gz, ra .* w, g)
    if !px
        for j in 1:g.ny
            Gx[:, W3._wt_fx(g, 1, j)] .= 0.0; Gx[:, W3._wt_fx(g, g.nx + 1, j)] .= 0.0
        end
    else
        for j in 1:g.ny
            Gx[:, W3._wt_fx(g, g.nx + 1, j)] .= Gx[:, W3._wt_fx(g, 1, j)]
        end
    end
    if !py
        for i in 1:g.nx
            Gy[:, W3._wt_fy(g, i, 1)] .= 0.0; Gy[:, W3._wt_fy(g, i, g.ny + 1)] .= 0.0
        end
    else
        for i in 1:g.nx
            Gy[:, W3._wt_fy(g, i, g.ny + 1)] .= Gy[:, W3._wt_fy(g, i, 1)]
        end
    end
    Gz[1, :] .= 0.0; Gz[end, :] .= 0.0
    R = zeros(g.nz, g.ncol)
    W3.wt_divergence!(R, Gx, Gy, Gz, g)
    return Gx, Gy, Gz, ra .+ dt .* R
end

w3_rhod(g) = (X = w3_coords(g); @. 1.1 * exp(-X[3] / 8000.0) * (1.0 + 0.02 * sin(X[1] / 5000.0) * cos(X[2] / 4000.0)))

function w3_blob(g; x0 = 9000.0, y0 = 7000.0, z0 = 4000.0, a = 1.0e-3, r = 2500.0)
    X, Y, Z = w3_coords(g)
    return @. a * exp(-((X - x0)^2 + (Y - y0)^2 + (Z - z0)^2) / r^2)
end

w3_allocs_hdiff(U, hd, K, dt) = @allocations W3.wt_horizontal_diffusion!(U, hd, K, dt)

@testset "water transport on the 3-D box (RRR)" begin

    @testset "layout and the slice's indices" begin
        g = w3_grid()
        @test g.threeD && g.ncol == g.nx * g.ny && g.nx == 12 && g.ny == 9 && g.nz == 18
        @test W3._wt_ij(g, W3._wt_c(g, 5, 7)) == (5, 7)
        g2 = W3.WTGrid(W3.WTAxis(0.0, 24000.0, 4), W3.WTAxis(0.0, 9000.0, 6))
        @test !g2.threeD && g2.ny == 1 && g2.ncol == g2.nx
        @test W3._wt_c(g2, 7, 1) == 7 && W3._wt_fx(g2, 7, 1) == 7 && W3._wt_nfy(g2) == 0
        # the FV total is the tensor Gauss quadrature
        u = ones(g.nz, g.ncol)
        @test W3.wt_total(u, g) ≈ g.ax.L * g.ay.L * g.az.L rtol = 1e-14
        @test_throws ArgumentError W3.WTGrid(W3.WTAxis(0.0, 1.0, 2; cylindrical = true),
                                             W3.WTAxis(0.0, 1.0, 2), W3.WTAxis(0.0, 1.0, 2))
        @test_throws ArgumentError W3.WTWork(g, 1, [W3.WTFamily([1])]; reconstruction = :dg,
                                             dg_limiter = :zhangshu)
    end

    @testset "Poisson mass closure: exact increments, closed lid and walls ($(per ? "periodic" : "walls"))" for per in (false, true)
        g = w3_grid(; perx = per, pery = per)
        work = W3.WTWork(g, 1, [W3.WTFamily([1])])
        ra = w3_rhod(g); dt = 5.0
        Gx, Gy, Gz, rb = w3_flow(g, ra, dt)
        # a first guess 20 % / -15 % off, and a non-conserving end density (ε must take it)
        work.Gx0 .= 1.2 .* Gx; work.Gy0 .= 0.85 .* Gy
        rb2 = rb .* (1.0 + 1.0e-9)
        ε = W3.wt_mass_closure!(work, ra, rb2, dt)
        @test abs(ε - 1.0e-9 / dt) < 1e-15
        R = zeros(g.nz, g.ncol)
        W3.wt_divergence!(R, work.Gx, work.Gy, work.Gz, g)
        target = (rb2 .- ra) ./ dt .- ε .* ra
        rel = maximum(abs.(R .- target)) / maximum(abs.(target))
        @info "3-D closure ($(per ? "periodic" : "walls")): max |div - target| / max|target| = $rel"
        @test rel < 1e-11
        @test all(==(0.0), work.Gz[1, :]) && all(==(0.0), work.Gz[end, :])
        if !per
            @test all(j -> all(==(0.0), work.Gx[:, W3._wt_fx(g, 1, j)]), 1:g.ny)
            @test all(i -> all(==(0.0), work.Gy[:, W3._wt_fy(g, i, g.ny + 1)]), 1:g.nx)
        end
        # an exact first guess is returned (the correction vanishes to rounding)
        work.Gx0 .= Gx; work.Gy0 .= Gy
        W3.wt_mass_closure!(work, ra, rb, dt)
        @test maximum(abs.(work.Gx .- Gx)) < 1e-12 * maximum(abs.(Gx))
        @test maximum(abs.(work.Gy .- Gy)) < 1e-12 * maximum(abs.(Gy))
    end

    @testset "free stream, conservation, positivity: $(recon) $(per ? "periodic" : "walls")" for recon in (:plm, :dg), per in (false, true)
        g = w3_grid(; perx = per, pery = per)
        fams = [W3.WTFamily([1, 2]), W3.WTFamily([3]), W3.WTFamily([4])]
        work = W3.WTWork(g, 4, fams; reconstruction = recon, ratio_reconstruction = :limited)
        ra = w3_rhod(g); dt = 10.0
        q0 = 3.0e-3
        blob = w3_blob(g)
        U = [copy(blob), blob .* 1.0e7 .* (1.0 .+ 0.5 .* w3_coords(g)[1] ./ g.ax.L), q0 .* ra,
             0.5 .* blob]
        tot0 = [W3.wt_total(u, g) for u in U]
        W = W3W[nothing, nothing, nothing, nothing]
        rd = copy(ra); dq = 0.0; mn = Inf; cmax = 0.0
        for n in 1:40
            Gx, Gy, Gz, rb = w3_flow(g, rd, dt; t = 0.1 * n)
            work.Gx0 .= 1.1 .* Gx; work.Gy0 .= 0.9 .* Gy
            W3.wt_mass_closure!(work, rd, rb, dt)
            cmax = max(cmax, W3.wt_ssprk3!(U, work, W, dt))
            rd = rb
            dq = max(dq, maximum(abs.(U[3] ./ rd .- q0)) / q0)
            mn = min(mn, minimum(U[1]), minimum(U[2]), minimum(U[4]))
        end
        tots = [W3.wt_total(u, g) for u in U]
        cons = maximum(abs.(tots .- tot0) ./ tot0)
        @info "3-D $(recon) $(per ? "periodic" : "walls"): free stream $dq, conservation $cons, min $mn, Courant $cmax"
        @test cmax > 0.02
        @test dq < 1e-13
        @test cons < 1e-13
        @test mn >= 0.0
    end

    @testset "sedimentation and vertical diffusion: exact ground ledger" begin
        g = w3_grid()
        work = W3.WTWork(g, 2, [W3.WTFamily([1, 2])]; ratio_reconstruction = :limited,
                         vertical_diffusion = true)
        ra = w3_rhod(g); dt = 8.0
        blob = w3_blob(g; z0 = 1500.0)
        U = [copy(blob), blob .* 1.0e8]
        Wq = @. 4.0 + 3.0 * (max(U[1], 0.0) / 1e-3)^0.3
        W = W3W[Wq, 0.6 .* Wq]
        lost = 0.0; t0 = W3.wt_total(U[1], g)
        for n in 1:20
            Gx, Gy, Gz, rb = w3_flow(g, ra, dt; amp = 0.3)
            work.Gx0 .= Gx; work.Gy0 .= Gy
            W3.wt_mass_closure!(work, ra, rb, dt)
            W3.wt_ssprk3!(U, work, W, dt)
            lost += dt * sum(W3._wt_colw(g, c) * work.Fsed[1][1, c] for c in 1:g.ncol)
            K = fill(50.0, g.nz, g.ncol)
            W3.wt_vertical_diffusion!(U, work, K, dt)
            ra = rb
        end
        @test lost > 0.0
        @test abs(W3.wt_total(U[1], g) + lost - t0) / t0 < 1e-13
        @test minimum(U[1]) >= 0.0 && minimum(U[2]) >= 0.0
    end

    # The slice (x-z) and a y-uniform box carrying the same problem in every row: same
    # dry-density path (a spline-advected one, as test/wt_cart_guard.jl), v = 0.
    @testset "a y-uniform box reproduces the x-z slice: $(recon)/$(rat), x $(perx ? "periodic" : "walls")" for (recon, rat) in ((:plm, :limited), (:plm, :upwind), (:dg, :limited)), perx in (false, true)
        CB = Springsteel.CubicBSpline
        Lx = 24000.0; Lz = 9000.0; ncx = 6; ncz = 8
        ax = W3.WTAxis(0.0, Lx, ncx; periodic = perx); az = W3.WTAxis(0.0, Lz, ncz)
        g2 = W3.WTGrid(ax, az)
        g3 = W3.WTGrid(ax, W3.WTAxis(0.0, 6000.0, 2), az)
        ny = g3.ny
        bc = perx ? CB.PERIODIC : CB.R1T0
        sx = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = Lx, num_cells = ncx, BCL = bc, BCR = bc))
        sz = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = Lz, num_cells = ncz, BCL = CB.R1T0, BCR = CB.R1T0))
        X = [ax.xg[i] for k in 1:g2.nz, i in 1:g2.nx]
        Z = [az.xg[k] for k in 1:g2.nz, i in 1:g2.nx]
        u = perx ? (@. 8.0 + 4.0 * cos(2π * X / Lx) * cos(π * Z / Lz)) : (@. 12.0 * sin(π * X / Lx) * cos(π * Z / Lz))
        w = @. 3.0 * sin(π * Z / Lz) * sin(2π * X / Lx)
        function sdiv(rho)
            d = zeros(size(rho))
            for k in 1:g2.nz
                a = CB.SAtransform(sx, CB.SBtransform(sx, rho[k, :] .* u[k, :]))
                d[k, :] .+= CB.SIxtransform(sx.params, a, sx.mishPoints)
            end
            for i in 1:g2.nx
                a = CB.SAtransform(sz, CB.SBtransform(sz, rho[:, i] .* w[:, i]))
                d[:, i] .+= CB.SIxtransform(sz.params, a, sz.mishPoints)
            end
            d
        end
        rep(A) = (B = zeros(size(A, 1), size(A, 2) * ny);
                  for i in 1:size(A, 2), j in 1:ny; B[:, (i - 1) * ny + j] .= A[:, i]; end; B)
        mk(g) = W3.WTWork(g, 3, [W3.WTFamily([1, 2]), W3.WTFamily([3])]; reconstruction = recon,
                          ratio_reconstruction = rat, vertical_diffusion = true)
        w2 = mk(g2); w3 = mk(g3)
        blob = @. 1e-3 * exp(-((X - 9000.0)^2 + (Z - 4000.0)^2) / 1800.0^2)
        ratio = @. 1e7 * exp(1.5 * sin(X / 3000.0) + Z / 6000.0)
        U2 = [copy(blob), blob .* ratio, 0.5 .* blob]
        U3 = [rep(v) for v in U2]
        r = @. 1.1 * exp(-Z / 8000.0)
        Gx = zeros(g2.nz, g2.nx + 1)
        dt = 4.0; err = 0.0; errG = 0.0
        for n in 1:30
            rb = r .- dt .* sdiv(r)
            W3.wt_face_values_x!(Gx, 0.5 .* (r .+ rb) .* u, g2)
            copyto!(w2.Gx0, Gx); w3.Gx0 .= rep(Gx); w3.Gy0 .= 0.0
            W3.wt_mass_closure!(w2, r, rb, dt)
            W3.wt_mass_closure!(w3, rep(r), rep(rb), dt)
            errG = max(errG, maximum(abs.(rep(w2.Gx) .- w3.Gx)) / maximum(abs, w2.Gx),
                       maximum(abs.(rep(w2.Gz) .- w3.Gz)) / maximum(abs, w2.Gz))
            Wq = @. 3.0 + 4.0 * (max(U2[1], 0.0) / 1e-3)^0.3
            W3.wt_ssprk3!(U2, w2, W3W[Wq, 0.7 .* Wq, nothing], dt)
            W3.wt_ssprk3!(U3, w3, W3W[rep(Wq), rep(0.7 .* Wq), nothing], dt)
            K = [30.0 * exp(-az.xg[k] / 1500.0) for k in 1:g2.nz, i in 1:g2.nx]
            W3.wt_vertical_diffusion!(U2, w2, K, dt)
            W3.wt_vertical_diffusion!(U3, w3, rep(K), dt)
            r = rb
            for m in 1:3
                err = max(err, maximum(abs.(rep(U2[m]) .- U3[m])) / maximum(abs, U2[m]))
            end
        end
        @info "3-D y-uniform box vs slice, $(recon)/$(rat), x $(perx ? "periodic" : "walls"): fluxes $errG, state $err"
        @test errG < 1e-12
        @test err < 1e-12
    end

    @testset "x <-> y transposition symmetry: $(recon)" for recon in (:plm, :dg)
        g = w3_grid(; Ly = 24000.0, ncy = 4)
        @test g.nx == g.ny
        fams = [W3.WTFamily([1, 2]), W3.WTFamily([3])]
        work = W3.WTWork(g, 3, fams; reconstruction = recon, ratio_reconstruction = :limited,
                         vertical_diffusion = true)
        X, Y, Z = w3_coords(g)
        L = g.ax.L; Lz = g.az.L
        T(A) = (B = similar(A); for i in 1:g.nx, j in 1:g.ny; B[:, W3._wt_c(g, i, j)] .= A[:, W3._wt_c(g, j, i)]; end; B)
        ra = @. 1.1 * exp(-Z / 8000.0) * (1.0 + 0.02 * sin(X / 5000.0) * sin(Y / 5000.0))
        f(a, b) = @. 10.0 * sin(π * a / L) * (1.0 + 0.3 * cos(2π * b / L)) * cos(π * Z / Lz)
        u = f(X, Y); v = f(Y, X)
        w = @. 2.0 * sin(π * Z / Lz) * sin(2π * X / L + 0.3) * sin(2π * Y / L + 0.3)
        blob = @. 1e-3 * exp(-((X - 9000.0)^2 + (Y - 9000.0)^2 + (Z - 4000.0)^2) / 2500.0^2) +
                  5e-4 * exp(-((X - 15000.0)^2 + (Y - 15000.0)^2 + (Z - 3000.0)^2) / 2000.0^2)
        U = [copy(blob), blob .* (1e7 .+ 1e6 .* sin.(X ./ 3000.0) .* sin.(Y ./ 3000.0)), 0.3 .* blob]
        @test maximum(abs.(T(blob) .- blob)) == 0.0
        dt = 6.0; asym = 0.0
        for n in 1:25
            Gx = zeros(g.nz, W3._wt_nfx(g)); Gy = zeros(g.nz, W3._wt_nfy(g)); Gz = zeros(g.nz + 1, g.ncol)
            W3.wt_face_values_x!(Gx, ra .* u, g); W3.wt_face_values_y!(Gy, ra .* v, g)
            W3.wt_face_values_z!(Gz, ra .* w, g)
            for j in 1:g.ny
                Gx[:, W3._wt_fx(g, 1, j)] .= 0.0; Gx[:, W3._wt_fx(g, g.nx + 1, j)] .= 0.0
                Gy[:, W3._wt_fy(g, j, 1)] .= 0.0; Gy[:, W3._wt_fy(g, j, g.ny + 1)] .= 0.0
            end
            Gz[1, :] .= 0.0; Gz[end, :] .= 0.0
            R = zeros(g.nz, g.ncol); W3.wt_divergence!(R, Gx, Gy, Gz, g)
            rb = ra .+ dt .* R
            work.Gx0 .= 1.1 .* Gx; work.Gy0 .= 1.1 .* Gy
            W3.wt_mass_closure!(work, ra, rb, dt)
            Wq = @. 3.0 + 4.0 * (max(U[1], 0.0) / 1e-3)^0.3
            W3.wt_ssprk3!(U, work, W3W[Wq, 0.7 .* Wq, nothing], dt)
            W3.wt_vertical_diffusion!(U, work, @.(30.0 * exp(-Z / 1500.0)), dt)
            ra = rb
            for m in 1:3
                asym = max(asym, maximum(abs.(T(U[m]) .- U[m])) / maximum(abs, U[m]))
            end
        end
        @info "3-D x<->y symmetry, $(recon): max |T(U) - U| / max|U| = $asym"
        @test asym < 1e-12
    end

    @testset "threaded split is bitwise the serial step ($(recon), $(per ? "periodic" : "walls"))" for recon in (:plm, :upwind, :dg), per in (false, true)
        g = w3_grid(; perx = per, pery = !per)
        run(nchunk) = begin
            work = W3.WTWork(g, 3, [W3.WTFamily([1, 2]), W3.WTFamily([3])]; reconstruction = recon,
                             ratio_reconstruction = :limited, vertical_diffusion = true)
            work.nchunk[] = nchunk
            ra = w3_rhod(g); dt = 6.0
            blob = w3_blob(g)
            U = [copy(blob), 1e7 .* blob, 0.4 .* blob]
            for n in 1:6
                Gx, Gy, Gz, rb = w3_flow(g, ra, dt; t = 0.2 * n)
                work.Gx0 .= 1.1 .* Gx; work.Gy0 .= 0.9 .* Gy
                W3.wt_mass_closure!(work, ra, rb, dt; threaded = nchunk > 0)
                Wq = @. 3.0 + 4.0 * (max(U[1], 0.0) / 1e-3)^0.3
                W3.wt_ssprk3!(U, work, W3W[Wq, 0.7 .* Wq, nothing], dt; threaded = nchunk > 0)
                W3.wt_vertical_diffusion!(U, work, fill(20.0, g.nz, g.ncol), dt; threaded = nchunk > 0)
                ra = rb
            end
            U
        end
        ref = run(0)
        for nc in (3, 7)
            @test run(nc) == ref
        end
    end

    @testset "explicit horizontal diffusion on the box: $(perx ? "x periodic" : "x walls"), $(pery ? "y periodic" : "y walls")" for (perx, pery) in ((false, true), (true, false), (true, true))
        g = w3_grid(; perx, pery)
        hd = W3.WTHDiff(g, 3)
        X, Y, Z = w3_coords(g)
        K = @. 600.0 * (1.0 + 0.8 * sin(X / 5000.0) * cos(Y / 3000.0)) * exp(-Z / 6000.0)
        blob = w3_blob(g; r = 3000.0)
        U0 = [blob .+ 3e-4 .* (mod.(1:g.ncol, 7) .== 0)', 1e7 .* blob .* (1.0 .+ 0.6 .* sin.(Y ./ 2000.0)),
              0.5 .* blob]
        U0[1][4, 20] = 0.0; U0[2][4, 20] = 0.0                    # a family hole
        ok0 = U0[1] .> 0
        rlo, rhi = extrema(U0[2][ok0] ./ U0[1][ok0])
        c1 = W3.wt_horizontal_diffusion_bound(hd, K, 1.0)
        for cwant in (1.0, 20.0)
            U = deepcopy(U0)
            dt = cwant / c1
            t0 = [W3.wt_total(U[m], g) for m in 1:3]
            nsub = W3.wt_horizontal_diffusion!(U, hd, K, dt)
            @test nsub == ceil(Int, W3.wt_horizontal_diffusion_bound(hd, K, dt) / W3.WT_HDIF_CMAX)
            cons = maximum(abs(W3.wt_total(U[m], g) / t0[m] - 1) for m in 1:3)
            ok = U[1] .> 0
            r = U[2][ok] ./ U[1][ok]
            oor = count(x -> x < rlo * (1 - 1e-12) || x > rhi * (1 + 1e-12), r)
            # the update is the divergence of the step-mean x and y ledgers
            R = zeros(g.nz, g.ncol)
            led = 0.0
            for m in 1:3
                W3.wt_divergence!(R, hd.Fx[m], hd.Fy[m], zeros(g.nz + 1, g.ncol), g)
                led = max(led, maximum(abs.(U[m] .- U0[m] .- dt .* R)) / maximum(abs, U0[m]))
            end
            wx = perx ? 0.0 : maximum(abs(hd.Fx[m][k, W3._wt_fx(g, f, j)]) for m in 1:3, k in 1:g.nz, j in 1:g.ny, f in (1, g.nx + 1))
            wy = pery ? 0.0 : maximum(abs(hd.Fy[m][k, W3._wt_fy(g, i, f)]) for m in 1:3, k in 1:g.nz, i in 1:g.nx, f in (1, g.ny + 1))
            e = @. 4.2e3 * (290.0 + 2.0 * sin(X / 4000.0) * cos(Y / 7000.0)) - 2.5e6 + 9.81 * Z
            dE = zeros(g.nz, g.ncol)
            W3.wt_horizontal_diffusion_energy_increment!(dE, hd, 1, e, dt)
            esum = abs(W3.wt_total(dE, g)) / W3.wt_total(abs.(dE), g)
            @info "3-D horizontal diffusion at c = $(cwant): $(nsub) sub-steps, rel. mass change $(cons), min $(minimum(minimum.(U))), n/q out of range $(oor), ledger $(led), wall flux x $(wx) y $(wy), energy-partner sum $(esum)"
            @test cons < 1e-14 && minimum(minimum.(U)) >= 0.0 && oor == 0 && led < 1e-12
            @test wx == 0.0 && wy == 0.0 && esum < 1e-14
        end
        # constant field: bitwise constant; K = 0: the identity
        Uc = [fill(2.5e-4, g.nz, g.ncol) for _ in 1:3]
        W3.wt_horizontal_diffusion!(Uc, hd, K, 7.0 / c1)
        @test all(Uc[m] == fill(2.5e-4, g.nz, g.ncol) for m in 1:3)
        U = deepcopy(U0)
        @test W3.wt_horizontal_diffusion!(U, hd, zeros(g.nz, g.ncol), 50.0) == 0 && U == U0
        # threaded: bitwise the serial call
        Us = deepcopy(U0); W3.wt_horizontal_diffusion!(Us, hd, K, 6.0 / c1)
        for nc in (2, 7)
            hd.nchunk[] = nc
            Ut = deepcopy(U0); W3.wt_horizontal_diffusion!(Ut, hd, K, 6.0 / c1; threaded = true)
            @test Ut == Us
        end
        hd.nchunk[] = 0
        # allocation-free
        U = deepcopy(U0)
        w3_allocs_hdiff(U, hd, K, 1.0)
        @test w3_allocs_hdiff(U, hd, K, 1.0) == 0
    end

    @testset "explicit horizontal diffusion: a y-uniform box is the slice; x <-> y symmetry; variance; the bound" begin
        # a y-uniform box carries the slice's problem in every row (one application each)
        ax = W3.WTAxis(0.0, 24000.0, 6; periodic = true); az = W3.WTAxis(0.0, 3000.0, 3)
        g2 = W3.WTGrid(ax, az); g3 = W3.WTGrid(ax, W3.WTAxis(0.0, 6000.0, 2), az)
        ny = g3.ny
        rep(A) = (B = zeros(size(A, 1), size(A, 2) * ny);
                  for i in 1:size(A, 2), j in 1:ny; B[:, (i - 1) * ny + j] .= A[:, i]; end; B)
        X = [ax.xg[i] for k in 1:g2.nz, i in 1:g2.nx]
        K2 = @. 500.0 * (1.0 + 0.9 * sin(X / 3000.0))
        u2 = [@. 1e-3 * exp(-((X - 9000.0) / 2500.0)^2) + 1e-4 * (X > 15000.0)]
        u3 = [rep(u2[1])]
        h2 = W3.WTHDiff(g2, 1); h3 = W3.WTHDiff(g3, 1)
        dt = 0.4 / W3.wt_horizontal_diffusion_bound(h3, rep(K2), 1.0)
        for n in 1:10
            @test W3.wt_horizontal_diffusion!(u2, h2, K2, dt) == 1
            @test W3.wt_horizontal_diffusion!(u3, h3, rep(K2), dt) == 1
        end
        @test rep(u2[1]) == u3[1]
        @test all(iszero, h3.Fy[1])
        # x <-> y transposition on a square box
        g = w3_grid(; Ly = 24000.0, ncy = 4, perx = true, pery = true)
        X, Y, Z = w3_coords(g)
        tr(A) = (B = similar(A); for i in 1:g.nx, j in 1:g.ny; B[:, (j - 1) * g.nx + i] .= A[:, (i - 1) * g.ny + j]; end; B)
        K = @. 400.0 * (1.0 + 0.7 * sin(X / 4000.0) * cos(Y / 2500.0))
        f = w3_blob(g; x0 = 9000.0, y0 = 14000.0, r = 3000.0)
        hd = W3.WTHDiff(g, 1)
        dt = 3.0 / W3.wt_horizontal_diffusion_bound(hd, K, 1.0)
        ua = [copy(f)]; ub = [tr(f)]
        W3.wt_horizontal_diffusion!(ua, hd, K, dt)
        W3.wt_horizontal_diffusion!(ub, hd, tr(K), dt)
        sym = maximum(abs.(tr(ua[1]) .- ub[1])) / maximum(abs, f)
        @info "3-D horizontal diffusion x <-> y transposition: $(sym)"
        @test sym < 1e-14
        # variance growth: 2K per unit time in each direction (constant K, both periodic)
        g = w3_grid(; Lx = 60000.0, Ly = 60000.0, ncx = 15, ncy = 15, ncz = 1, Lz = 1000.0, perx = true, pery = true)
        X, Y, Z = w3_coords(g)
        Kq = 300.0; T = 1.5e4
        hd = W3.WTHDiff(g, 1)
        u = [w3_blob(g; x0 = 30000.0, y0 = 30000.0, z0 = 500.0, r = 4000.0)]
        xc = [g.ax.xc[(c - 1) ÷ g.ny + 1] for k in 1:g.nz, c in 1:g.ncol]
        yc = [g.ay.xc[mod1(c, g.ny)] for k in 1:g.nz, c in 1:g.ncol]
        vol = [W3._wt_vol(g, k, c) for k in 1:g.nz, c in 1:g.ncol]
        function vars(u)
            M = sum(vol .* u); mx = sum(vol .* xc .* u) / M; my = sum(vol .* yc .* u) / M
            return sum(vol .* (xc .- mx) .^ 2 .* u) / M, sum(vol .* (yc .- my) .^ 2 .* u) / M
        end
        vx0, vy0 = vars(u[1])
        for n in 1:60
            W3.wt_horizontal_diffusion!(u, hd, fill(Kq, g.nz, g.ncol), T / 60)
        end
        vx1, vy1 = vars(u[1])
        ex = abs((vx1 - vx0) / (2Kq * T) - 1); ey = abs((vy1 - vy0) / (2Kq * T) - 1)
        @info "3-D horizontal diffusion: variance growth vs 2K, x $(ex), y $(ey)"
        @test ex < 1e-5 && ey < 1e-5          # measured 2.4e-6 at Δ = 4 km, σ0 = 4 km
        # the bound on the 3 km box at dt = 0.5 s: D_max = 2 x 22.93 K/Δ² (two directions)
        cfac = 2 * (18 / 5) * (36 / 13 + 18 / 5)
        g = w3_grid(; Lx = 36000.0, Ly = 36000.0, ncx = 12, ncy = 12, ncz = 4, Lz = 2000.0, perx = true, pery = true)
        hd = W3.WTHDiff(g, 1)
        c = W3.wt_horizontal_diffusion_bound(hd, fill(1000.0, g.nz, g.ncol), 0.5)
        @test c ≈ cfac * 1000.0 * 0.5 / 3000.0^2 rtol = 1e-12
        @info "3-D horizontal diffusion bound, Δx = Δy = 3 km, dt = 0.5 s: c = $(c) at K = 1000 m²/s; positivity for K ≤ $(1000.0 / c), one application for K ≤ $(W3.WT_HDIF_CMAX * 1000.0 / c) m²/s"
    end

    @testset "allocation-free step and closure" begin
        g = w3_grid()
        work = W3.WTWork(g, 2, [W3.WTFamily([1, 2])]; reconstruction = :plm,
                         ratio_reconstruction = :limited)
        ra = w3_rhod(g); dt = 5.0
        Gx, Gy, Gz, rb = w3_flow(g, ra, dt)
        work.Gx0 .= Gx; work.Gy0 .= Gy
        blob = w3_blob(g); U = [copy(blob), 1e7 .* blob]
        W = W3W[nothing, nothing]
        W3.wt_mass_closure!(work, ra, rb, dt); W3.wt_ssprk3!(U, work, W, dt)
        @test (@allocated W3.wt_mass_closure!(work, ra, rb, dt)) == 0
        @test (@allocated W3.wt_ssprk3!(U, work, W, dt)) == 0
    end
end
