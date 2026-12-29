# test_dg_grid_threads.jl -- the DG transport stage split over the grid (`_wt_stage_dg!`): bitwise the
# stage of one family after another, and bitwise the same at any split and any thread count, on the
# slice, the cylinder, a nest-cut slice and the box, for every DG limiter; the tiles likewise.
# `nchunk` splits a one-thread process into many ranges with the partition a threaded run uses; run at
# `-t 4` the same tests run on real threads.

using Test, Random, Printf
using Scythe

isdefined(@__MODULE__, :wtt_patch) || include("wt_tile_fixtures.jl")

const DGT = Scythe
const DGTWV = Vector{Union{Nothing,Matrix{Float64}}}

# A random stage: divergence-free fluxes from random corner values, three families (1, 2, 4 moments)
# with holes and carried negatives, six fall speeds; `cut` freezes 3 sub-columns at each end behind
# open faces with random delivered inflow.
function dgt_problem(kind::Symbol, lim::Symbol, rat::Symbol; seed = 11)
    rng = MersenneTwister(seed)
    az = DGT.WTAxis(0.0, 6000.0, 8)
    ax = DGT.WTAxis(0.0, 9000.0, 9; periodic = kind in (:periodic, :box), cylindrical = kind in (:cyl, :cylcut))
    g = kind in (:box, :boxwall) ? DGT.WTGrid(ax, DGT.WTAxis(0.0, 4000.0, 4; periodic = kind === :box), az) :
        DGT.WTGrid(ax, az)
    w = DGT.WTWork(g, 7, [DGT.WTFamily([1]), DGT.WTFamily([2, 3]), DGT.WTFamily([4, 5, 6, 7])];
                   reconstruction = :dg, ratio_reconstruction = rat, dg_limiter = lim)
    ψ = 6.0e3 .* randn(rng, g.nz + 1, g.nx + 1)
    ψ[1, :] .= 0.0; ψ[end, :] .= 0.0; ψ[:, 1] .= 0.0; ψ[:, end] .= 0.0
    for f in 1:g.nx+1, j in 1:g.ny, k in 1:g.nz
        w.Gx[k, DGT._wt_fx(g, f, j)] = -(ψ[k+1, f] - ψ[k, f]) / az.h[k]
    end
    for c in 1:g.ncol, k in 1:g.nz+1
        i = DGT._wt_ij(g, c)[1]
        w.Gz[k, c] = (ψ[k, i+1] - ψ[k, i]) / ax.v[i]
    end
    if kind === :box                                    # a y wind uniform along each row
        for i in 1:g.nx, k in 1:g.nz
            v = 2.0 * randn(rng)
            for f in 1:g.ny+1
                w.Gy[k, DGT._wt_fy(g, i, f)] = v
            end
        end
    end
    w.rhod_a .= 1.0; w.rhod_end .= 1.0
    U = Matrix{Float64}[]
    for n in (1, 2, 4)
        l = [rand(rng) < 0.4 ? 0.0 : 1.0e-3 * rand(rng)^3 for k in 1:g.nz, c in 1:g.ncol]
        push!(U, l)
        for m in 2:n
            push!(U, l .* 1.0e5 .* (1 .+ rand(rng, g.nz, g.ncol)))
        end
    end
    U[2][3, 7] = -1.0e-12
    W = DGTWV([nothing, (fill(4.0 + rand(rng), g.nz, g.ncol) for _ in 1:6)...])
    op = nothing
    if kind in (:cut, :cylcut)
        faces = [DGT.WTOpenFace(g, 7, side, 3; free) for (side, free) in ((:left, true), (:right, false))]
        op = DGT.wt_open_check(g, DGT.WTOpen(4, g.nx - 3, faces), 7)
        for f in faces, m in 1:7
            f.rin[:, m] .= 1.0e-5 .* rand(rng, g.nz)
            W[m] === nothing || (W[m][:, f.frozen] .= 0.0)
        end
    end
    dt = 0.45 / DGT.wt_courant(w, W, 1.0)
    return (; g, w, U, W, op, dt)
end

# everything a step leaves behind
dgt_state(p) = (p.U, p.w.Fsed, p.w.dg_fallback, p.w.dg_cells, p.w.dg_map, p.w.theta,
                p.op === nothing ? nothing : [(f.mout, f.min) for f in p.op.faces])

function dgt_run(kind, lim, rat; threaded = false, nchunk = 0, steps = 2)
    p = dgt_problem(kind, lim, rat)
    p.w.nchunk[] = nchunk
    for _ in 1:steps
        DGT.wt_ssprk3!(p.U, p.w, p.W, p.dt; courant_max = 0.51, threaded, open = p.op)
        copyto!(p.w.rhod_a, p.w.rhod_end)
    end
    return dgt_state(p)
end

# one stage-1 update: over the grid, and one family after another
function dgt_stage(kind, lim, rat, grid::Bool)
    p = dgt_problem(kind, lim, rat)
    copyto!.(p.w.u0, p.U)
    if grid
        DGT._wt_stage_dg!(p.w, p.U, p.w.rhod_a, p.W, p.U, 1, p.dt, false, p.op)
    else
        for fam in p.w.families
            DGT._wt_family_stage!(p.w, fam, p.U, p.w.rhod_a, p.W, p.U, 1, p.dt, p.op)
        end
    end
    return (dgt_state(p), p.w.u1, p.w.Fx, p.w.Fy, p.w.Fz)
end

function dgt_alloc(p)
    f(p) = DGT.wt_ssprk3!(p.U, p.w, p.W, p.dt; courant_max = 0.51, open = p.op)
    f(p)
    return @allocated f(p)
end

const DGT_KINDS = (:periodic, :wall, :cyl, :cut, :cylcut, :box, :boxwall)

@testset "the grid-parallel DG stage ($(Threads.nthreads()) threads)" begin
    @testset "$(kind), $(lim), $(rat)" for kind in DGT_KINDS,
            lim in (:mood_outflow, :mood, :subcell, :none), rat in (:limited, :upwind)
        @test isequal(dgt_stage(kind, lim, rat, true), dgt_stage(kind, lim, rat, false))
        ref = dgt_run(kind, lim, rat)
        lim === :none || @test all(>(0), ref[3][[1, 2, 4]])      # the limiter acted in every family
        @test isequal(dgt_run(kind, lim, rat; threaded = true), ref)      # these small grids: by family
        DGT.WT_DG_GRID_POINTS[] = 0
        try
            @test all(n -> isequal(dgt_run(kind, lim, rat; threaded = true, nchunk = n), ref), (0, 1, 2, 3, 5, 40))
        finally
            DGT.WT_DG_GRID_POINTS[] = 32768
        end
    end

    @testset "which split" begin
        w = DGT.WTWork(DGT.WTGrid(DGT.WTAxis(0.0, 1.0e5, 50), DGT.WTAxis(0.0, 2.5e4, 50)), 1, [DGT.WTFamily([1])]; reconstruction = :dg)
        by(n, thr = true) = (w.nchunk[] = n; DGT._wt_dg_by_family(w, thr))      # 22500 sub-cells
        @test by(4) && by(1) && !by(4, false)
        DGT.WT_DG_GRID_POINTS[] = 5000
        @test by(8) && !by(4)
        DGT.WT_DG_GRID_POINTS[] = 32768
    end

    @testset "tiles: $(threeD ? "box" : "slice"), $(lim)" for threeD in (false, true), lim in (:mood_outflow, :subcell)
        run(threaded) = begin
            p = wtt_patch(; threeD, periodic = true, recon = :dg, lim)
            ts, Us, Ws = wtt_tiles(p, [4, 3, 5])
            threaded && foreach(w -> w.nchunk[] = 3, ts.works)
            DGT.wt_tiles_ssprk3!(ts, Us, Ws, p.dt; threaded)
            (Us, [w.Fsed for w in ts.works], [w.dg_fallback for w in ts.works], [w.dg_map for w in ts.works])
        end
        @test isequal(run(true), run(false))
    end

    @testset "a serial step allocates nothing ($(kind), $(lim))" for kind in (:periodic, :cylcut, :box),
            lim in (:mood_outflow, :subcell)
        @test dgt_alloc(dgt_problem(kind, lim, :limited)) == 0
    end
end
