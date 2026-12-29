# test/wt_tile_fixtures.jl -- one transport patch (slice or box) and its split into x tiles, shared by
# test_water_transport_tile.jl and test_dg_fallback_order.jl.

using Scythe

const WTT = Scythe

# one test patch: the slice or the box, periodic or walled in x (and y), a 7-moment state of
# three families (one, two and four moments), fall speeds on four moments, the closure's fluxes
function wtt_patch(; threeD::Bool, periodic::Bool, recon::Symbol, ncx = 12, ncy = 2, ncz = 4,
                   lim::Symbol = :mood_outflow)
    ax = WTT.WTAxis(0.0, 3.0e3 * ncx, ncx; periodic)
    az = WTT.WTAxis(0.0, 750.0 * ncz, ncz)
    g = threeD ? WTT.WTGrid(ax, WTT.WTAxis(0.0, 3.0e3 * ncy, ncy; periodic), az) : WTT.WTGrid(ax, az)
    fams = [WTT.WTFamily([1]), WTT.WTFamily([2, 3]), WTT.WTFamily([4, 5, 6, 7])]
    nmom = 7
    w = WTT.WTWork(g, nmom, fams; reconstruction = recon, ratio_reconstruction = :limited,
                   dg_limiter = lim)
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
