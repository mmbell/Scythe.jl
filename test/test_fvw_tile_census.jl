# test_fvw_tile_census.jl -- the DG fallback census (`work.dg_cells`, `work.dg_fallback`) of the
# tile-local FV/DG condensate (src/water_transport_tile_run.jl) across a restart: the tiles count
# from the start of their run, the loop master's totals continue the restored ones. One tile on
# this process; the same through the segment driver with two workers is in
# test_spectral_transport.jl.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays

include("fvw_model_fixtures.jl")

@testset "tile-local DG census across a restart" begin
    model, patch, pts, col = fvm_model(mktempdir(), "tcensus"; mode = :dg_condensate)
    raw = fvm_seed!(patch, pts, model, col)
    _, fp, _ = fvm_run(model, patch, 1, 2; raw = raw)
    w = fp.work
    n = size(fp.sh.state, 1)
    cols = map(f -> size(getfield(fp.sh, f), 2), Scythe.XT_FV_ALL)
    me = Scythe.myid()
    wait(Scythe.save_at(me, :fvw_shared, :(Scythe.xt_fv_local($n, $cols))))

    # a run of the tiles whose restart state holds the counters (cells, fallback)
    function start!(cells, fallback)
        ft = Scythe.fvw_tiles_setup(fp, [me], [1])
        xt = Scythe.SpectralTransport(:lean, "test", [me], [UnitRange{Int}[]], [Int[]], [1:n],
                                      0, 0, 0, 0, 0.0, 0.0, 0.0, ft)
        w.dg_cells .= cells; w.dg_fallback .= fallback     # restart_state_restore_master!
        Scythe.spectral_transport_fv_push!(xt, fp, (:state,))
        Scythe.fvw_tiles_restore!(ft, fp)
        return ft, xt
    end
    # the tile's counters and fallback map advance as its transport advances them
    function count!(cells, fallback)
        tw = Scythe._xtf().fp.work
        tw.dg_cells .+= cells; tw.dg_fallback .+= fallback
        foreach(m -> isempty(m) || (m[1] += 1.0), tw.dg_map)
    end
    lead = w.families[1].moments[1]
    ids = collect(eachindex(w.dg_cells))
    state = copy(fp.sh.state)

    @testset "fresh start: the tiles' counts" begin
        ft, xt = start!(0, 0)
        count!(100 .* ids, ids)
        Scythe.fvw_tiles_gather!(ft, fp, xt)
        @test w.dg_cells == 100 .* ids && w.dg_fallback == ids
    end

    @testset "restart: the restored totals plus the tiles' counts" begin
        cells0 = 1000 .+ ids; fb0 = 10 .+ ids
        ft, xt = start!(cells0, fb0)
        Scythe.fvw_tiles_gather!(ft, fp, xt)               # before any step
        @test w.dg_cells == cells0 && w.dg_fallback == fb0
        count!(100 .* ids, ids)
        for _ in 1:3                                       # a gather repeats without counting twice
            Scythe.fvw_tiles_gather!(ft, fp, xt)
            @test w.dg_cells == cells0 .+ 100 .* ids && w.dg_fallback == fb0 .+ ids
        end
        # the checkpoint's clear empties the maps, not the counters
        @test w.dg_map[lead][1] == 1.0
        Scythe.fvw_tiles_clear_dg_map!(ft)
        count!(100 .* ids, ids)
        Scythe.fvw_tiles_gather!(ft, fp, xt)
        @test w.dg_map[lead][1] == 1.0
        @test w.dg_cells == cells0 .+ 200 .* ids && w.dg_fallback == fb0 .+ 2 .* ids
        # a second restart, from these totals
        cells1 = copy(w.dg_cells); fb1 = copy(w.dg_fallback)
        ft, xt = start!(cells1, fb1)
        count!(ids, ids)
        Scythe.fvw_tiles_gather!(ft, fp, xt)
        @test w.dg_cells == cells1 .+ ids && w.dg_fallback == fb1 .+ ids
    end
    @test fp.sh.state == state
end
