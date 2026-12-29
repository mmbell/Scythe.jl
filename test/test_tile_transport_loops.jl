using Test
using Scythe
using Springsteel: createGrid
using Random
using SharedArrays
import Scythe: save_at, myid

# The loop master's and the workers' copy and census loops under the remote transport
# (src/spectral_transport.jl, src/water_transport_tile_run.jl): type-stable, no allocation per
# element whatever the arrays come out of (a Main global, a `fetch`), and the tile-wise census
# equal, bit for bit, to the patch loop over the gathered columns that it replaced.

@testset "remote transport: copy and census loops" begin
    @testset "the spectral copies" begin
        nr, nc = 600, 24
        S = Scythe.xt_local_shared(nr, nc); S .= randn(nr, nc)
        ranges = [11:30, 45:45, 100:380]
        rows = reduce(vcat, collect.(ranges))
        M = zeros(length(rows), nc)
        @inferred Scythe._xt_take!(M, sdata(S), ranges)
        @test M == S[rows, :]
        T = zeros(nr, nc)
        @inferred Scythe._xt_scatter!(T, M, ranges)
        @test T[rows, :] == M && all(iszero, T[setdiff(1:nr, rows), :])
        @inferred Scythe._xt_load_rows!(T, rows, 2 .* M)
        @test T[rows, :] == 2 .* M
        take!_(M, S, r) = @allocated Scythe._xt_take!(M, S, r)
        scat!_(T, M, r) = @allocated Scythe._xt_scatter!(T, M, r)
        load!_(T, r, M) = @allocated Scythe._xt_load_rows!(T, r, M)
        for f in ((() -> take!_(M, sdata(S), ranges)), (() -> scat!_(T, M, ranges)), (() -> load!_(T, rows, M)))
            f(); @test f() == 0
        end
        # through the Main globals a worker holds: a few dispatches, nothing per element
        me = myid()
        wait(save_at(me, :sharedSpectral, S)); wait(save_at(me, :xt_trows, rows))
        wait(save_at(me, :mtile, (; tile = (; spectral = zeros(nr, nc)))))
        Scythe.xt_load_window!(M); Scythe.xt_take_rows(ranges)
        @test (@allocated Scythe.xt_load_window!(M)) < 1000
        @test (@allocated Scythe.xt_take_rows(ranges)) < sizeof(M) + 16384     # (page rounding)
        @test Scythe.xt_take_rows(ranges) == M
        @test getfield(Main, :mtile).tile.spectral[rows, :] == M
    end

    @testset "the census in tiles is the patch loop's" begin
        rng = MersenneTwister(7)
        nmom, nc = 5, 300
        cn = rand(rng, 0:3, nmom, nc)
        cm = -rand(rng, nmom, nc) .* 10.0 .^ (-8 .* rand(rng, nmom, nc)) .* (rand(rng, nmom, nc) .> 0.5)
        fl = randn(rng, nc) .* 10.0 .^ (-12 .* rand(rng, nc)); cc = rand(rng, nc) .* 10.0 .^ (6 .* rand(rng, nc))
        F = rand(rng, 7, nc) .* (rand(rng, 7, nc) .> 0.6); F[1, 5] = -0.0
        tiles = [1:90, 91:130, 131:300]
        @inferred Scythe._xtf_colsum(cn, 1:nc)
        @test sum(Scythe._xtf_colsum(cn, oc) for oc in tiles) == vec(sum(cn; dims = 2))
        @inferred Scythe._xtf_colmin(cm, 1:nc)
        @test [minimum(Scythe._xtf_colmin(cm, oc)[m] for oc in tiles) for m in 1:nmom] == vec(minimum(cm; dims = 2, init = 0.0))
        # the sums: chained through the tiles, the additions of the flat loop in its order
        chain(ts) = (r = (0.0, 0.0); mneg = zeros(nmom);
                     for oc in ts; r = Scythe._xtf_census_add!(mneg, r..., true, fl, cm, cc, oc); end; (r..., mneg))
        ms = 0.0; for x in fl; ms += x; end
        wn = 0.0; for x in cc; wn += x; end
        mneg = [(s = 0.0; for i in 1:nc; s += cm[m, i]; end; s) for m in 1:nmom]
        @test chain(tiles) == (ms, wn, mneg)
        # (a sum of tile sums is another number: the order matters on these values)
        @test sum(first(chain([oc])) for oc in tiles) != ms || sum(chain([oc])[2] for oc in tiles) != wn
        g = Scythe.WTGrid(Scythe.WTAxis(0.0, 1.0e5, 100; cylindrical = true), Scythe.WTAxis(0.0, 1.0e3, 2))
        s0 = 0.123; s = s0
        for i in 1:nc
            s += 0.5 * Scythe._wt_colw(g, i) * F[1, i]
        end
        st = s0
        for oc in tiles
            sed = @inferred Scythe._xtf_ground_flux(F, oc)
            st = @inferred Scythe._xtf_sfc_add(st, 0.5, g, oc, sed)
        end
        @test st === s
        n0 = zeros(nmom)
        add!_(n0, fl, cm, cc, oc) = @allocated Scythe._xtf_census_add!(n0, 0.0, 0.0, true, fl, cm, cc, oc)
        add!_(n0, fl, cm, cc, 1:nc); @test add!_(n0, fl, cm, cc, 1:nc) <= 48     # the returned pair
    end

    @testset "the final checkpoint is written once" begin
        mp(; ts = 0.5, T = 10.0, every = 5.0, off = 0, dir = "x") = begin
            o = Dict{Symbol,Any}(); off == 0 || (o[:step_offset] = off)
            gp = Scythe.GridParameters(geometry = "R", num_cells = 4, iMin = 0.0, iMax = 1.0,
                                       vars = Dict("u" => 1), BCL = Dict("u" => Scythe.NaturalBC()),
                                       BCR = Dict("u" => Scythe.NaturalBC()))
            Scythe.ModelParameters(ts = ts, integration_time = T, output_interval = T, restart_interval = every,
                                   equation_set = "LinearAdvection1D", initial_conditions = "x", output_dir = dir,
                                   grid_params = gp, options = o)
        end
        w = Scythe.loop_writes_final_checkpoint
        @test w(mp())                                     # the last step is a restart step
        @test !w(mp(every = 0.0))                         # no checkpoints
        @test !w(mp(every = 4.0))                         # the loop's last one is at 8 s
        @test w(mp(every = 4.0, off = 4)) && !w(mp(off = 3))      # a chained segment: the global step
        # finalize_model writes it unless told that the loop has
        for written in (true, false)
            m = mp(dir = mktempdir())
            redirect_stdout(devnull) do
                finalize_model(createGrid(m.grid_params), m; checkpoint_written = written)
            end
            @test isfile(Scythe.checkpoint_path(m.output_dir, 10.0)) == !written
        end
    end
end
