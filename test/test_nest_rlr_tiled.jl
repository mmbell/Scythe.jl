# test/test_nest_rlr_tiled.jl -- RL/RLR nest patches tiled over several workers.
#
# WHY. `run_nested_patch` refused more than one worker on an RL/RLR nest patch: the collar
# injection map (which tile owns each collar row of the parent's `physical`, and its tile-local
# row) used the tensor-product arithmetic (row = column x kDim), which does not hold on ragged
# rings. A ring tile covers whole rings, so its rows start after kDim x the point counts of the
# rings before it (the `fvw_tile_rowstart` rule): `nest_ring_tile_rowstart`.
#
# What is tested:
#   1. `nest_ring_tile_rowstart` names exactly the patch rows of every tile Springsteel cuts
#      (RL and RLR, nest patches with and without a ring offset, 2 and 3 tiles).
#   2. the real driver, the 2:1 RLR nest of test_nest_ring_coupling_cap.jl (seeded at azimuthal
#      wavenumbers below and above its cap):
#        - the child tiled ([2, 1]) and the parent tiled ([1, 2]) reproduce the untiled nest
#          ([1, 1]) to the standard of single-patch RLR tiling (test_3d_timestepping.jl: tiled
#          RLR is not bitwise the untiled run -- the tiles' halo sums reach the shared B in
#          another order -- and is asserted to 1e-12 of the field scale there);
#        - for the SAME tiling, the remote transports (lean and reference, forced between local
#          workers) are bitwise the shared one, on every patch;
#   3. the seeded 2:1 junction mode (k* = 11, test_nest_ring_coupling_cap.jl) still decays with
#      a tiled parent and with a tiled child (the cap acts on the group master: the payload
#      taken and the collar evaluated there, whatever the tiling).
# MEASURED 2026-12-21 (20 steps): tiled vs untiled, worst slot relative to its scale over both
# patches: [2, 1] 5.2e-14, [1, 2] 6.6e-14 (w); k* = 11 after 100 s: x0.153 for both tilings.
# With one worker per patch the injection map is the previous one (the patch rows themselves), so
# that path is bitwise unchanged.
#   4. refused: exact_si on a tiled RLR nest patch (its patch solve takes the whole patch's rows
#      from row 1).

using Test
using Scythe
using Springsteel
using Distributed
using CSV
using DataFrames

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")

# ── 1. the ring tile's patch rows ────────────────────────────────────────────────────────────

@testset "nest_ring_tile_rowstart == Springsteel's tiles ($(geom), $(n) tiles)" for
        geom in ("RL", "RLR"), n in (2, 3)
    models, topo = nps_nest(geom; cells = [12, 12, 12])   # >= 3 cells per tile
    for (i, m) in enumerate(models)
        patch = createGrid(m.grid_params)
        kz = geom == "RLR" ? patch.params.kDim : 1
        ppts = getGridpoints(patch)
        tiles = calcTileSizes(patch, n)
        @test length(tiles) == n
        covered = 0
        for tile in tiles
            tp = getGridpoints(tile)
            rs = Scythe.nest_ring_tile_rowstart(patch, tp[1, 1], kz)
            rows = rs:(rs + size(tp, 1) - 1)
            @test rs == covered + 1                    # contiguous, in order
            # the same points (the tile's mish is computed from its own spline parameters:
            # equal to rounding)
            @test maximum(abs.(tp .- ppts[rows, :]) ./ max.(1.0, abs.(ppts[rows, :]))) <= 1.0e-12
            covered = last(rows)
        end
        @test covered == size(ppts, 1)
        @test patch.params.patchOffsetL > 0 || i == 1  # the outer nests carry a ring offset
    end
end

# ── 4. refused: exact_si on a tiled ring nest patch ──────────────────────────────────────────

@testset "exact_si on a tiled RLR nest patch is refused" begin
    cfg = nps_cfg(mktempdir(), "RLR")
    nest = build_model(cfg)
    xsi = Dict{Symbol,Any}(nest.base.options)
    xsi[:exact_si] = true
    xsi[:xsi_rlr_experimental] = true
    mk(w) = NestedModelParameters(boundaries = nest.boundaries, num_cells = nest.num_cells,
        ts = nest.ts, workers_per_patch = w, initial_conditions = nest.initial_conditions,
        base = ModelParameters(ts = nest.base.ts, integration_time = nest.base.integration_time,
            output_interval = nest.base.output_interval, restart_interval = nest.base.restart_interval,
            equation_set = nest.base.equation_set, initial_conditions = nest.base.initial_conditions,
            output_dir = nest.base.output_dir, ref_state_file = nest.base.ref_state_file,
            grid_params = nest.base.grid_params, physical_params = nest.base.physical_params,
            options = xsi))
    @test_throws ArgumentError build_nest(mk([2, 1]))
    @test_throws ArgumentError build_nest(mk([1, 2]))
    models, _ = build_nest(mk([1, 1]))                 # one worker per patch: as before
    @test length(models) == 2
    # without exact_si the tiled layout builds
    @test length(first(build_nest(NestedModelParameters(boundaries = nest.boundaries,
        num_cells = nest.num_cells, ts = nest.ts, workers_per_patch = [2, 1],
        initial_conditions = nest.initial_conditions, base = nest.base)))) == 2
end

# ── 2./3. the real driver ────────────────────────────────────────────────────────────────────

"Scale of slot `v` over every patch of a run (wind slots share the max wind)."
function nrt_scale(sp, vars, v)
    return max(maximum(maximum(abs, view(s, :, vars[v])) for s in sp), 1.0e-30)
end

@testset "tiled RLR nest patches" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        ks = [3, 12]
        one = nps_run(joinpath(tmp, "w11"), "RLR"; wpp = [1, 1], ks = ks)
        for wpp in ([2, 1], [1, 2])
            @testset "workers $(wpp)" begin
                sh = nps_run(joinpath(tmp, "sh$(wpp[1])$(wpp[2])"), "RLR"; wpp = wpp, ks = ks)
                ln = nps_run(joinpath(tmp, "ln$(wpp[1])$(wpp[2])"), "RLR"; wpp = wpp, ks = ks,
                             transport = :remote)
                rf = nps_run(joinpath(tmp, "rf$(wpp[1])$(wpp[2])"), "RLR"; wpp = wpp, ks = ks,
                             transport = :remote_reference)
                tiled = findfirst(==(2), wpp)
                @test occursin("Nest patch starting up with 2 workers", sh.logs[tiled])
                @test occursin("remote, reference", rf.logs[tiled])
                # :remote is the lean form on the patch from the axis; an annulus patch (a ring
                # offset, patchOffsetL > 0) runs the reference form instead: the lean check takes a
                # ring offset for "not a whole patch" (spectral_transport_lean_refusal) -- the
                # behaviour of the transport as built, recorded here
                @test occursin(tiled == 1 ? "remote, lean" :
                               "remote, reference (every worker solves the merged patch; the loop " *
                               "master's patch is not a whole patch", ln.logs[tiled])
                for i in 1:2
                    @test all(isfinite, sh.spectral[i])
                    @test ln.spectral[i] == sh.spectral[i]
                    @test rf.spectral[i] == sh.spectral[i]
                end
                # against the untiled nest, per slot relative to the slot's scale over both patches
                vars = one.vars
                worst = 0.0; wname = ""
                for v in sort(collect(keys(vars)))
                    sc = nrt_scale(one.spectral, vars, v)
                    d = maximum(maximum(abs, view(sh.spectral[i], :, vars[v]) .- view(one.spectral[i], :, vars[v]))
                                for i in 1:2)
                    println("  tiled RLR nest $(wpp) vs [1, 1], slot $(v): max |diff| $(d), scale $(sc)")
                    d / sc > worst && (worst = d / sc; wname = v)
                end
                println("tiled RLR nest $(wpp) vs [1, 1]: worst slot difference $(worst) (relative, $(wname))")
                @test worst <= 1.0e-12
            end
        end
        # 3. the seeded 2:1 junction mode (k* = 11, the parent's middle collar ring) still decays
        # with the parent or the child tiled: 200 steps of 0.5 s (it grew x6.4 in 150 s without
        # the cap, test_nest_ring_coupling_cap.jl)
        for wpp in ([2, 1], [1, 2])
            @testset "seeded k* = 11 decays, workers $(wpp)" begin
                r = nps_run(joinpath(tmp, "kstar$(wpp[1])$(wpp[2])"), "RLR"; wpp = wpp, ks = [11], T = 100.0)
                @test only(r.topo.interfaces).couple_kmax == 10
                @test all(x -> all(isfinite, x), r.physical)
                a = maximum(nps_ring_amp(view(r.physical[i], :, r.vars["u"], 1), r.points[i], 4.0e4, 11)
                            for i in 1:2)
                println("tiled RLR nest $(wpp): k* = 11 after 100 s x$(round(a / r.a0; sigdigits = 3)) " *
                        "(u at z ~ 2 km, from $(r.a0) m/s)")
                @test r.a0 > 0.1
                @test a / r.a0 < 1.0
            end
        end
    finally
        rmprocs(added)
    end
end
