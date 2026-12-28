# test/test_box_footprint.jl -- the 3-D box's grids without the memory nothing reads
# (src/box_grid.jl), and the loop master's census-only FV problem, against the full ones.

using Test
using Scythe
using Springsteel
using Random: Xoshiro
using SharedArrays

bf_bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))

function bf_params(; kw...)
    N, D, S2, P = NaturalBC(), DirichletBC(), SecondDerivativeBC(), PeriodicBC()
    return SpringsteelGridParameters(; geometry = "RRR", iMin = 0.0, iMax = 24.0e3, num_cells = 12,
        jMin = 0.0, jMax = 10.0e3, num_cells_j = 5, kMin = 0.0, kMax = 12.0e3, num_cells_k = 7,
        vars = Dict("a" => 1, "w" => 2, "p" => 3),
        l_q = Dict("default" => 2.0, "w" => 1.75, "p_j" => 3.0, "p_k" => 1.5),
        BCL = Dict("default" => P), BCR = Dict("default" => P),
        BCD = Dict("a" => N, "w" => P, "p" => N), BCU = Dict("a" => D, "w" => P, "p" => N),
        BCB = Dict("a" => N, "w" => D, "p" => S2), BCT = Dict("a" => N, "w" => D, "p" => N), kw...)
end
bf_same(p::SpringsteelGridParameters, q::SpringsteelGridParameters) =
    [f for f in fieldnames(typeof(p)) if !isequal(getfield(p, f), getfield(q, f))]

@testset "box footprint" begin
    gp = bf_params()
    full = createGrid(gp)
    lean = Scythe.box_grid(gp)

    @testset "box_grid: one spline per variable and direction, createGrid's transforms" begin
        @test typeof(lean) == typeof(full)
        @test isempty(bf_same(lean.params, full.params))
        for b in (:ibasis, :jbasis, :kbasis)
            f, l = getfield(full, b).data, getfield(lean, b).data
            @test size(f) == size(l)
            @test all(f[I].params == l[I].params for I in CartesianIndices(f))
            @test all(l[1, 1, v] === l[end, end, v] for v in axes(l, 3))
        end
        @test getGridpoints(lean) == getGridpoints(full)
        full.physical[:, :, 1] .= randn(Xoshiro(3), size(full.physical)[1:2]...)
        lean.physical .= full.physical
        for g in (full, lean); spectralTransform!(g); gridTransform!(g); end
        @test bf_bits(lean.spectral, full.spectral) && bf_bits(lean.physical, full.physical)
        @test maximum(abs, full.physical[:, :, 7]) > 0.0
        # the regular-grid output's transform
        x, y, z = [0.0, 5.0e3, 24.0e3], [0.0, 3.0e3], [0.0, 700.0, 12.0e3]
        @test bf_bits(regularGridTransform(lean, x, y, z), regularGridTransform(full, x, y, z))
        distinct(g) = length(Set(objectid(s) for b in (g.ibasis, g.jbasis, g.kbasis) for s in b.data))
        @test distinct(lean) == 9 && distinct(full) > 1000
    end

    @testset "a worker's patch replica: no physical array, the same tile solve and maps" begin
        rep = Scythe.box_grid(gp; physical = false)
        @test size(rep.physical) == (0, 3, 7) && size(rep.spectral) == size(full.spectral)
        S = SharedArray{Float64,2}(size(full.spectral)); S .= randn(Xoshiro(4), size(S)...)
        for t in calcTileSizes(full, 2)
            tl = Scythe.box_grid(t.params)
            splineTransform!(S, full, t); splineTransform!(S, rep, tl)
            @test bf_bits(tl.spectral, t.spectral)
            tileTransform!(S, t, t.physical, t.spectral); tileTransform!(S, tl, tl.physical, tl.spectral)
            @test bf_bits(tl.physical, t.physical)
            @test calcPatchMap(rep, tl) == calcPatchMap(full, t)
            @test calcHaloMap(rep, tl) == calcHaloMap(full, t)
        end
    end

    @testset "tile_shapes == calcTileSizes ($n tiles)" for n in (1, 2, 4)
        a, b = Scythe.tile_shapes(lean, n), calcTileSizes(full, n)
        @test length(a) == length(b) == n
        for (s, t) in zip(a, b)
            @test isempty(bf_same(s.params, t.params))
            @test (s.spectral, s.physical) == (size(t.spectral), size(t.physical))
            @test Scythe.restart_tile_signature(s) == Scythe.restart_tile_signature(t)
        end
    end

    @testset "a checkpoint's spectral coefficients without its physical array" begin
        mktempdir() do dir
            p = joinpath(dir, "1.0.jld2"); save_grid(p, full)
            g = Scythe.load_checkpoint_spectral(p)
            @test bf_bits(g.spectral, full.spectral) && isempty(g.physical)
            @test Scythe._same_points(g, lean)
            # a large physical array is stored uncompressed: the same datasets, the same grid
            q = joinpath(dir, "2.0.jld2"); Scythe._save_checkpoint_grid(q, full; compress_max = 0)
            r = Scythe.load_grid(q)
            @test bf_bits(r.spectral, full.spectral) && bf_bits(r.physical, full.physical)
            @test isempty(bf_same(r.params, full.params))
            @test filesize(q) > sizeof(full.physical) > 0
            @test !Scythe._same_points(Scythe.box_grid(bf_params(num_cells_j = 6)), lean)
        end
    end

    @testset "grids the sharing is not proven for are createGrid's" begin
        pos = bf_params(positivity = Dict("a" => Dict(:k => 0.0)))
        g = Scythe.box_grid(pos; physical = false)
        @test g.kbasis.data[1, 1, 1] !== g.kbasis.data[2, 1, 1] && !isempty(g.physical)
        xz = SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 1.0, num_cells = 6,
                                       kMin = 0.0, kMax = 1.0, num_cells_k = 5, vars = Dict("a" => 1))
        @test !isempty(Scythe.box_grid(xz; physical = false).physical)
        @test Scythe.tile_shapes(createGrid(xz), 2)[2].params.spectralIndexL ==
              calcTileSizes(createGrid(xz), 2)[2].params.spectralIndexL
    end
end
