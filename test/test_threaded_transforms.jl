# test/test_threaded_transforms.jl -- the patch solve and the tile fit threaded over variables
# (src/threaded_transforms.jl) against Springsteel's serial methods, bitwise, whatever the number
# of chunks: RiRk, RRR and RLR (full and capped rings), whole patches and tiles, with every kind of
# boundary data the model installs (periodic, walls, positivity bounds, a nest's R3X borders per
# mode and per wavenumber).

using Test
using Scythe
using Springsteel
using Random: Xoshiro
using SharedArrays

tt_same(a, b) = size(a) == size(b) && all(reinterpret(UInt64, vec(collect(a))) .== reinterpret(UInt64, vec(collect(b))))
const TT_CHUNKS = (1, 2, 3, 5, 64)

function tt_params(geometry; kw...)
    N, D, S2, P = NaturalBC(), DirichletBC(), SecondDerivativeBC(), PeriodicBC()
    vars = Dict("a" => 1, "w" => 2, "p" => 3, "q" => 4, "s" => 5)
    b = (; vars, kMin = 0.0, kMax = 12.0e3, num_cells_k = 7,
         l_q = Dict("default" => 2.0, "w" => 1.75, "p_k" => 1.5),
         BCB = Dict("default" => N, "w" => D, "p" => S2), BCT = Dict("default" => N, "w" => D))
    geometry == "RRR" && (b = (; b..., jMin = 0.0, jMax = 10.0e3, num_cells_j = 5,
        BCL = Dict("default" => P), BCR = Dict("default" => P),
        BCD = Dict("default" => N, "a" => P, "w" => D), BCU = Dict("default" => N, "a" => P)))
    return SpringsteelGridParameters(; geometry, iMin = 0.0, iMax = 24.0e3, num_cells = 12, b..., kw...)
end
const TT_R3X = (; BCL = Dict("default" => FixedBC()), BCR = Dict("default" => NaturalBC()))
const TT_CASES = [
    ("RiRk periodic", () -> tt_params("RiRk"; BCL = Dict("default" => PeriodicBC()), BCR = Dict("default" => PeriodicBC()))),
    ("RiRk walls, bounds", () -> tt_params("RiRk"; positivity = Dict("q" => Dict(:i => 0.0, :k => 0.0)))),
    ("RiRk nest border", () -> tt_params("RiRk"; TT_R3X...)),
    ("RRR", () -> tt_params("RRR")),
    ("RLR", () -> tt_params("RLR")),
    ("RLR capped rings", () -> tt_params("RLR"; max_ring_points = 24)),
    ("RLR nest border", () -> tt_params("RLR"; iMin = 24.0e3, iMax = 48.0e3, TT_R3X...))]

# border data for the R3X cases: per vertical mode on RiRk, per mode and wavenumber on RLR
function tt_border!(g, rng)
    any(s -> s._ahat_bc, g.ibasis.data) || return false
    n = length(g.ibasis.data[1].ahat)
    trio() = [i <= 3 ? randn(rng) : 0.0 for i in 1:n]
    if g.params.geometry == "RLR"
        ns = g.params.b_kDim * (1 + 2 * (g.params.iDim + g.params.patchOffsetL))
        for v in 1:5, s in 0:(ns - 1); Springsteel._set_wavenumber_ahat!(g, v, s, trio(), ns); end
    else
        for s in g.ibasis.data; s.ahat .= trio(); end
    end
    return true
end

@testset "transforms threaded over variables ($(Threads.nthreads()) threads): $name" for (name, mk) in TT_CASES
    gp = mk()
    patch, ref = createGrid(gp), createGrid(gp)
    @test tt_border!(patch, Xoshiro(7)) == tt_border!(ref, Xoshiro(7)) == occursin("border", name)
    tiles = Any[(patch, ref)]
    for (a, b) in zip(calcTileSizes(patch, 2), calcTileSizes(ref, 2)); push!(tiles, (a, b)); end
    S = SharedArray{Float64,2}(size(patch.spectral)); S .= randn(Xoshiro(4), size(S)...)
    @testset "patch solve, tile $i" for (i, (t, r)) in enumerate(tiles)
        r.spectral .= -7.0; splineTransform!(S, ref, r)
        for n in TT_CHUNKS
            t.spectral .= -7.0; Scythe.patch_solve!(S, patch, t; nchunks = n)
            @test tt_same(t.spectral, r.spectral)
        end
        t.spectral .= -7.0; Scythe.patch_solve!(S, patch, t)
        @test tt_same(t.spectral, r.spectral)
    end
    # the bound acts (the case is not vacuous)
    if occursin("bounds", name)
        plain = createGrid(tt_params("RiRk"))
        splineTransform!(S, plain, plain); splineTransform!(S, ref, ref)
        @test !tt_same(plain.spectral[:, 4], ref.spectral[:, 4]) && tt_same(plain.spectral[:, 1], ref.spectral[:, 1])
    end
    @testset "tile fit, tile $i" for (i, (t, r)) in enumerate(tiles)
        u = randn(Xoshiro(5), size(t.physical)[1:2]...)
        r.physical[:, :, 1] .= u; spectralTransform!(r)
        for n in TT_CHUNKS
            t.physical[:, :, 1] .= u; t.spectral .= -7.0; Scythe.tile_fit!(t; nchunks = n)
            @test tt_same(t.spectral, r.spectral)
        end
        # the next tile transform, on the buffers the fit used
        Springsteel.tileTransform!(S, t, t.physical, t.spectral); Springsteel.tileTransform!(S, r, r.physical, r.spectral)
        @test tt_same(t.physical, r.physical)
    end
    # one serial solve and one serial-chunk fit allocate no work arrays
    p, t = patch, tiles[2][1]
    Scythe.patch_solve!(S, p, t; nchunks = 1)
    @test (@allocated Scythe.patch_solve!(S, p, t; nchunks = 1)) < 2_000
    s = Springsteel._tile_scratch_pool(t, 1)[1]
    Scythe._tt_fit_vars!(t, 1:5, s)
    @test (@allocated Scythe._tt_fit_vars!(t, 1:5, s)) == 0
end

@testset "row loops of a tile" begin
    n = 3 * 4096 + 17
    x = randn(n, 4); full = zeros(n, 4, 5); full .= x
    for nch in (1, 2, 3, 7)
        y = fill(NaN, n, 4, 5); Scythe._tile_rows!(Scythe._tile_copy_rows!, n, y, x; nchunks = nch)
        @test y == full
        hit = zeros(Int, n)
        Scythe._tile_rows!((a, b, h) -> (for g in a:b; h[g] += 1; end), n, hit; nchunks = nch)
        @test all(==(1), hit)                     # each row in exactly one range
    end
    y = zeros(n, 4, 5); go(y, x, n) = @allocated Scythe._tile_rows!(Scythe._tile_copy_rows!, n, y, x; nchunks = 1)
    go(y, x, n); @test go(y, x, n) == 0
end
