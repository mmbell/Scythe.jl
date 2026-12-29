using Test
using Scythe

# Tile-local FV/DG water transport (src/water_transport_tile.jl): the patch transport split into
# x tiles on extended grids, the halo refreshed every stage, the DG fallback's flags
# decided per sweep. Every owned sub-cell must be the patch step's, BITWISE.

isdefined(@__MODULE__, :wtt_patch) || include("wt_tile_fixtures.jl")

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
    # (:dg with its default limiter, the element flag, and with the sub-cell blend)
    @testset "$(threeD ? "box" : "slice"), $(periodic ? "periodic" : "walls"), $(recon), $(lim)" for
            threeD in (false, true), periodic in (true, false),
            (recon, lim) in ((:plm, :mood_outflow), (:dg, :mood_outflow), (:dg, :subcell))
        p = wtt_patch(; threeD, periodic, recon, lim)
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
        p2 = wtt_patch(; threeD, periodic, recon, lim)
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
            @test all(>(0), fb)                             # the limiter acted in every family
            for (t, m) in enumerate(ts.maps), l in (1, 2, 4)      # the fallback map
                ncy = WTT._wt_dg_ncy(p.g); ce = WTT._wt_tile_owneles(m)
                gc = [(m.gidx[WTT.WT_NQ*c] - 1) ÷ WTT.WT_NQ + 1 for c in ce]
                @test all(ts.works[t].dg_map[l][:, (c-1)*ncy+y] == p.w.dg_map[l][:, (g-1)*ncy+y]
                          for (c, g) in zip(ce, gc) for y in 1:ncy)
            end
            @info "tile DG fallback element-stages (patch) per family lead: $(fb) ($(lim))"
        end
    end
end
