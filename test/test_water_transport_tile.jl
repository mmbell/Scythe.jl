using Test
using Scythe

# Tile-local FV/DG water transport (src/water_transport_tile.jl): the patch transport split into
# x tiles on extended grids, the halo refreshed every stage, the DG fallback sweeps pipelined over
# the tiles. Every owned sub-cell must be the patch step's, BITWISE.

const WTT = Scythe

# one test patch: the slice or the box, periodic or walled in x (and y), a 7-moment state of
# three families (one, two and four moments), fall speeds on four moments, the closure's fluxes
function wtt_patch(; threeD::Bool, periodic::Bool, recon::Symbol, ncx = 12, ncy = 2, ncz = 4)
    ax = WTT.WTAxis(0.0, 3.0e3 * ncx, ncx; periodic)
    az = WTT.WTAxis(0.0, 750.0 * ncz, ncz)
    g = threeD ? WTT.WTGrid(ax, WTT.WTAxis(0.0, 3.0e3 * ncy, ncy; periodic), az) : WTT.WTGrid(ax, az)
    fams = [WTT.WTFamily([1]), WTT.WTFamily([2, 3]), WTT.WTFamily([4, 5, 6, 7])]
    nmom = 7
    w = WTT.WTWork(g, nmom, fams; reconstruction = recon, ratio_reconstruction = :limited)
    nz, ncol = g.nz, g.ncol
    xs = g.ax.xg; zs = g.az.xg; ys = g.ay.xg
    ra = zeros(nz, ncol); rb = zeros(nz, ncol)
    U = [zeros(nz, ncol) for _ in 1:nmom]
    for c in 1:ncol
        i, j = WTT._wt_ij(g, c)
        x = xs[i] / ax.L; y = threeD ? ys[j] / g.ay.L : 0.0
        for k in 1:nz
            z = zs[k] / az.L
            ra[k, c] = 1.1 - 0.3 * z + 0.02 * sin(2π * x) * cos(π * z) + 0.01 * cos(2π * y)
            rb[k, c] = ra[k, c] * (1.0 + 1.0e-4 * sin(2π * (x + y)) * sin(π * z))
            b1 = sin(2π * (x + 0.3 * y) + 1.0) * sin(π * z)        # holes where it is negative
            b2 = cos(4π * x) * sin(2π * z + 0.4) - 0.2 * cos(2π * y)
            U[1][k, c] = 1.0e-3 * max(b1, 0.0)
            U[2][k, c] = 2.0e-3 * max(b2, 0.0)
            U[3][k, c] = U[2][k, c] > 0 ? U[2][k, c] / 1.0e-7 * (1.0 + 0.3 * sin(6π * x)) : 0.0
            U[4][k, c] = 5.0e-4 * max(sin(2π * x - 0.7) * cos(π * z - 0.5), 0.0)
            for m in 5:7
                U[m][k, c] = U[4][k, c] > 0 ? U[4][k, c] * (m - 3.5) * (1.0 + 0.2 * cos(2π * (x + z))) : 0.0
            end
        end
    end
    W = Any[nothing for _ in 1:nmom]
    for m in (2, 3, 4, 5)
        W[m] = [3.0 + 2.0 * sin(2π * xs[WTT._wt_ij(g, c)[1]] / ax.L) * (m == 3 ? 0.5 : 1.0)
                for k in 1:nz, c in 1:ncol]
    end
    # the first guess: a sheared wind (and a y wind on the box), the closure
    for f in axes(w.Gx0, 2), k in 1:nz
        w.Gx0[k, f] = 12.0 * cos(π * zs[k] / az.L) + 3.0
    end
    if threeD
        for f in axes(w.Gy0, 2), k in 1:nz
            w.Gy0[k, f] = -6.0 * cos(π * zs[k] / az.L)
        end
    end
    dt = periodic ? 8.0 : 2.5
    WTT.wt_mass_closure!(w, ra, rb, dt)
    return (; g, w, U, W, ra, dt)
end

# the same patch as tiles of `cells` spline cells each
function wtt_tiles(p, cells::Vector{Int})
    g = p.g
    ny = g.ny
    maps = WTT.WTTileMap[]
    a = 1
    for nc in cells
        b = a + 3nc - 1
        push!(maps, WTT.wt_tile_map(a, b, g.nx, ny, g.nz, g.ax.periodic))
        a = b + 1
    end
    works = [WTT.wt_tile_work(p.w, m) for m in maps]
    Us = Vector{Vector{Matrix{Float64}}}()
    Ws = Vector{Vector{Any}}()
    for (t, m) in enumerate(maps)
        tw = works[t]
        nl = tw.grid.ncol
        WTT.wt_tile_fx!(tw.Gx, p.w.Gx, m)
        WTT.wt_tile_cols!(tw.Gz, p.w.Gz, m)
        g.threeD && WTT.wt_tile_fy!(tw.Gy, p.w.Gy, m)
        WTT.wt_tile_cols!(tw.rhod_a, p.w.rhod_a, m)
        push!(Us, [WTT.wt_tile_cols!(zeros(g.nz, nl), u, m) for u in p.U])
        push!(Ws, Any[x === nothing ? nothing : WTT.wt_tile_cols!(zeros(g.nz, nl), x, m) for x in p.W])
    end
    return WTT.WTTileSet(works, maps), Us, Ws
end

# own columns of a tile's local field equal the patch field's
function wtt_own_equal(loc::AbstractMatrix, glob::AbstractMatrix, m)
    ok = true
    for c in WTT._wt_tile_owncols(m)
        ok &= view(loc, :, c) == view(glob, :, WTT._wt_tile_gcol(m, c))
    end
    return ok
end

# the closure split: tiles' column scalars, the master's sweep, the tiles' spread and vertical
# sweep, on tiles whose first guess and densities are sliced from the patch's
function wtt_split_closure!(p, ts, rb, dt)
    g = p.g
    maps = ts.maps; works = ts.works
    rbs = [WTT.wt_tile_cols!(zeros(g.nz, w.grid.ncol), rb, m) for (w, m) in zip(works, maps)]
    for (w, m) in zip(works, maps)
        WTT.wt_tile_fx!(w.Gx0, p.w.Gx0, m)
        g.threeD && WTT.wt_tile_fy!(w.Gy0, p.w.Gy0, m)
    end
    ras = [WTT.wt_tile_cols!(zeros(g.nz, w.grid.ncol), p.ra, m) for (w, m) in zip(works, maps)]
    sums = [WTT.wt_tile_closure_sums!(works[t], maps[t], ras[t], rbs[t]) for t in eachindex(works)]
    ε = WTT.wt_closure_eps(g, reduce(vcat, first.(sums)), reduce(vcat, last.(sums)), dt)
    rates = [WTT.wt_tile_closure_rates!(works[t], maps[t], rbs[t], dt, ε) for t in eachindex(works)]
    pw = WTT.WTWork(g, p.w.nmom, p.w.families; reconstruction = p.w.reconstruction,
                    ratio_reconstruction = :limited)
    colU, colV = WTT.wt_closure_sweep!(pw, reduce(vcat, getindex.(rates, 1)),
                                       reduce(vcat, getindex.(rates, 2)),
                                       reduce(vcat, getindex.(rates, 3)))
    for t in eachindex(works)
        m = maps[t]
        WTT.wt_tile_closure_apply!(works[t], m, WTT.wt_tile_colfx(colU, m), WTT.wt_tile_colfx(pw.colU0, m),
                                   g.threeD ? WTT.wt_tile_colfy(colV, m) : Float64[],
                                   g.threeD ? WTT.wt_tile_colfy(pw.colV0, m) : Float64[], rbs[t], dt, ε)
    end
    return ε
end

@testset "tile-local water transport (extended tiles, bitwise)" begin
    @testset "axis slice keeps the seam geometry" begin
        ax = WTT.WTAxis(0.0, 36.0e3, 12; periodic = true)
        idx = [mod1(i, ax.n) for i in -8:12]
        s = WTT.wt_axis_slice(ax, idx)
        @test s.dm == ax.dm[idx] && s.dp == ax.dp[idx] && !s.periodic
        # the local helpers form the patch's values at every interior local cell
        @test all(WTT._wt_plm_s(s, p) == WTT._wt_plm_s(ax, idx[p]) for p in 2:(length(idx)-1))
        @test all(WTT._wt_doff(s, p, 0, true, s.n) == WTT._wt_doff(ax, idx[p], 0, true, ax.n)
                  for p in 2:length(idx))
    end
    @testset "$(threeD ? "box" : "slice"), $(periodic ? "periodic" : "walls"), $(recon)" for
            threeD in (false, true), periodic in (true, false), recon in (:plm, :dg)
        p = wtt_patch(; threeD, periodic, recon)
        ts, Us, Ws = wtt_tiles(p, [4, 3, 5])
        Ug = [copy(u) for u in p.U]
        cg = WTT.wt_ssprk3!(Ug, p.w, p.W, p.dt)
        ct = WTT.wt_tiles_ssprk3!(ts, Us, Ws, p.dt)
        @test ct == cg
        for (t, m) in enumerate(ts.maps)
            @test all(wtt_own_equal(Us[t][k], Ug[k], m) for k in eachindex(Ug))
            @test all(wtt_own_equal(ts.works[t].Fsed[k], p.w.Fsed[k], m) for k in eachindex(Ug))
        end
        # the closure split, then the same step on its fluxes
        p2 = wtt_patch(; threeD, periodic, recon)
        rb = p2.w.rhod_a .+ 0.0        # wtt_patch's rb, re-formed below
        let g = p2.g, xs = g.ax.xg, zs = g.az.xg, ys = g.ay.xg
            for c in 1:g.ncol
                i, j = WTT._wt_ij(g, c)
                x = xs[i] / g.ax.L; y = g.threeD ? ys[j] / g.ay.L : 0.0
                for k in 1:g.nz
                    rb[k, c] = p2.ra[k, c] * (1.0 + 1.0e-4 * sin(2π * (x + y)) * sin(π * zs[k] / g.az.L))
                end
            end
        end
        ts2, Us2, Ws2 = wtt_tiles(p2, [4, 3, 5])
        ε2 = wtt_split_closure!(p2, ts2, rb, p2.dt)
        ε1 = WTT.wt_mass_closure!(p2.w, p2.ra, rb, p2.dt)
        @test ε2 == ε1
        for (t, m) in enumerate(ts2.maps)
            w = ts2.works[t]
            fx = WTT._wt_tile_ownfx(m)
            @test all(w.Gx[:, f] == p2.w.Gx[:, WTT._wt_tile_gfx(m, (f - 1) ÷ m.ny + 1, mod1(f, m.ny))] for f in fx)
            @test wtt_own_equal(w.Gz, p2.w.Gz, m)
        end
        Ug2 = [copy(u) for u in p2.U]
        WTT.wt_ssprk3!(Ug2, p2.w, p2.W, p2.dt)
        WTT.wt_tiles_ssprk3!(ts2, Us2, Ws2, p2.dt)
        @test all(all(wtt_own_equal(Us2[t][k], Ug2[k], m) for k in eachindex(Ug2))
                  for (t, m) in enumerate(ts2.maps))
        if recon === :dg
            fb = [sum(w.dg_fallback[l] for w in ts.works) for l in (1, 2, 4)]
            @test fb == [p.w.dg_fallback[l] for l in (1, 2, 4)]
            @test sum(w.dg_cells[1] for w in ts.works) == p.w.dg_cells[1]
            @info "tile DG fallback element-stages (patch) per family lead: $(fb)"
        end
    end
end
