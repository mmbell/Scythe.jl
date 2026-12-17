# test_census_final_record.jl -- the domain census's record at the END of a run / segment
# (`census_final_record!`, src/energy_budget.jl).
#
# The census records the state at the START of a step (`energy_census_trace`), so the run's
# final state used to have no record: `census_domain.nc` stopped one output interval short. At
# the end of the loop every tile now takes one more record, of the state the next step would
# start from, and `finalize_model`'s `write_output` reports it.
#
#   A. In process (test/fvw_model_fixtures.jl): the final record of an N-step run IS the record
#      the start of step N + 1 takes, bit for bit (integrals, booked sources, step count), on
#      the slice (spline and FV/DG water, 1 and 2 tiles), the axisymmetric cylinder and RLR.
#   B. The master reports a record time once (`census_record_is_new`).
#   C. Driver runs (workers): a single patch on 2 tiles and a 2-patch nest with the relaxed
#      border and the conservative interface bookings: rows at 0, interval, ..., the end; the
#      nest's books close over every interval including the last (the register's and the
#      bookings' content in transit at the final time is added); across a segment restart the
#      final row of segment 1 and the first row of segment 2 agree.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Distributed
using NCDatasets
import Springsteel.Thermodynamics: L_v, Cpv, gravity

include("mass_energy_census_fixtures.jl")

@testset "the census record at the end of a run" begin

tmp = mktempdir()

# ── A. the final record is the next step's start record ──────────────────────────────────────
# Run N steps with the census every step; then, after the last step, `census_final_record!`
# on every tile (`shared`, the FV state and the tile's first row as the run's loop passes them).
function cfr_run(tag, geo, arm; nsteps, ntiles = 1, final = false)
    a = mec_arm(arm)
    kw = (; fv = false, mec_geokw(geo)..., a.kw...)
    model, patch, pts, col = fvm_model(tmp, tag; kw...)
    raw = mec_seed!(patch, pts, model, col; geo, lowrain = a.lowrain)
    pre = (t, j, mt) -> (t == 1 ? Scythe._ecen_baseline!(mt) :
                                  Scythe.census_record!(mt, (t - 1) * model.ts, 1); nothing)
    shared_ref = Ref{Any}(nothing)
    fp_ref = Ref{Any}(nothing)
    record = (t, shared, fp) -> (shared_ref[] = shared; fp_ref[] = fp; nothing)
    out, fp, mtiles = fvm_run(model, patch, ntiles, nsteps; raw = kw.fv ? raw : nothing, pre, record)
    if final
        T = nsteps * model.ts
        for mt in mtiles
            if fp === nothing
                Scythe.census_final_record!(mt, shared_ref[], T)
            else
                Scythe.census_final_record!(mt, shared_ref[], T, fp.sh,
                                            Scythe.fvw_tile_rowstart(patch, model, mt.tilepoints[1, 1]))
            end
        end
    end
    return [Scythe.census_take!(mt) for mt in mtiles], model
end

@testset "A. final record == the start record of step N + 1: $(geo) $(arm) $(nt) tile(s)" for
        (geo, arm, nt) in ((:xz, :mynn_sfc, 1), (:xz, :rain_fv, 1), (:xz, :mynn_sfc, 2),
                           (:axisym, :rain, 1), (:rlr, :off, 1))
    N = 6
    fin, model = cfr_run("f_$(geo)_$(arm)_$(nt)", geo, arm; nsteps = N, ntiles = nt, final = true)
    nxt, _ = cfr_run("n_$(geo)_$(arm)_$(nt)", geo, arm; nsteps = N + 1, ntiles = nt)
    for (a, b) in zip(fin, nxt)
        # N + 1 records each: the baseline, steps 2..N, and the final one / the start of step N + 1
        @test size(a, 2) == N + 1 && size(b, 2) == N + 1
        @test a[Scythe.CREC_TIME, end] == N * model.ts
        @test a[:, 1:N] == b[:, 1:N]
        # bit for bit, every field (integrals, booked sources, the step count)
        @test reinterpret(UInt64, a[:, end]) == reinterpret(UInt64, b[:, end])
    end
end

@testset "A. nothing to record on a tile without a census" begin
    # a tile whose census is off (no reference: `ebudget` empty) records nothing
    model, patch, pts, col = fvm_model(tmp, "noref"; fv = false)
    tiles = calcTileSizes(patch, 1)
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    empty!(mt.ebudget.wnom)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    @test Scythe.census_final_record!(mt, shared, 1.0) === nothing
end

# ── B. one report per record time ─────────────────────────────────────────────────────────────
@testset "B. a record time is reported once" begin
    st = Scythe.CensusDomain()
    rec(t) = (r = zeros(Scythe.CREC_N); r[Scythe.CREC_TIME] = t; r)
    @test Scythe.census_record_is_new(st, rec(0.0))
    Scythe.census_domain_step!(st, rec(0.0))
    @test !Scythe.census_record_is_new(st, rec(0.0))
    @test Scythe.census_record_is_new(st, rec(10.0))
    Scythe.census_domain_step!(st, rec(10.0))
    @test !Scythe.census_record_is_new(st, rec(10.0))
    @test !Scythe.census_record_is_new(st, rec(5.0))
    src = read(joinpath(pkgdir(Scythe), "src", "energy_budget.jl"), String)
    @test occursin("census_record_is_new(st, rec) || continue", src)
end

# ── C. driver runs ────────────────────────────────────────────────────────────────────────────
CFR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
cfr_xz(root, T; extra = String[], out = T / 4, bounds = "[0.0,40.0e3,80.0e3]", cells = "[8,4]", seg = 0.0) =
    load_config(CFR_OWB; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$(seg)",
        "output.interval=$(out)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.boundaries=$(bounds)", "grid.num_cells=$(cells)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "initial_conditions.temperature_bubble.xc=30.0e3",
        "initial_conditions.temperature_bubble.xr=10.0e3",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "numerics.water_transport=dg_condensate", "timestep.ts=0.5"], extra))

added = addprocs(2; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe
try
    function cfr_drive!(cfg; nested)
        root = cfg.output.dir
        n = length(cfg.grid.num_cells)
        plan = Scythe.segment_plan(cfg)
        mkpath(root)
        seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
        initialize_case!(cfg, build_model(cfg; segment = seg1))
        exec = Scythe.ExecutionEnv(workers_per_patch = nested ? fill(1, n) : [2], worker_threads = 1)
        for s in plan
            Scythe._run_segment(cfg, s.index, exec;
                                integrate = nested ? integrate_nested_model : integrate_model)
        end
        return [Scythe.segment_patch_dirs(root, s.index, n) for s in plan]
    end
    worst(c, b, I) = maximum(abs.(getproperty(c, b)[2:end] ./ getproperty(c, I)[2:end]))
    T = 40.0

    @testset "C1. single patch, 2 tiles: rows to the end; segment boundary" begin
        one = ["grid.boundaries=[0.0,80.0e3]", "grid.num_cells=[12]"]
        d = only(only(cfr_drive!(cfr_xz(mktempdir(), T; extra = one); nested = false)))
        c = Scythe.read_census(d)
        @test c.time == [0.0, 10.0, 20.0, 30.0, 40.0]
        NCDataset(joinpath(d, "census_domain.nc")) do ds
            @test ds["tiles"][:] == fill(2.0, 5)
            @test ds["steps"][:] == [0.0, 20.0, 20.0, 20.0, 20.0]
        end
        @printf("  census final row, single patch: worst rel interval budget dry %.2e, energy %.2e, water %.2e\n",
                worst(c, :rho_d_budget, :rho_d_int), worst(c, :E_budget, :E_int), worst(c, :rho_w_budget, :rho_w_int))
        @test worst(c, :rho_d_budget, :rho_d_int) < 1e-13
        # two segments of 20 s: segment 1 ends with a row at its end, segment 2 starts with one
        segs = cfr_drive!(cfr_xz(mktempdir(), T; extra = one, seg = 20.0); nested = false)
        c1 = Scythe.read_census(only(segs[1])); c2 = Scythe.read_census(only(segs[2]))
        @test c1.time == [0.0, 10.0, 20.0]
        # a single patch restarts bit for bit and continues the global step: its first row is the
        # segment start, labelled in run time
        @test c2.time == [20.0, 30.0, 40.0]
        for (k, nm) in ((:rho_d_int, "dry"), (:E_int, "energy"), (:rho_w_int, "water"))
            a = getproperty(c1, k)[end]; b = getproperty(c2, k)[1]
            @printf("  segment boundary, single patch, %-6s: seg 1 final %.17g, seg 2 first %.17g, rel diff %.2e\n",
                    nm, a, b, abs(a - b) / abs(a))
            @test a == b
        end
        # the uninterrupted run's rows are the chain's rows
        @test c1.rho_d_int == c.rho_d_int[1:3] && c1.E_int == c.E_int[1:3]
    end

    @testset "C2. 2-patch nest, relaxed border + bookings: rows to the end, books close, segment boundary" begin
        on = ["numerics.nest_border_relax=0.9", "numerics.nest_interface_bookings=conservative"]
        dirs = only(cfr_drive!(cfr_xz(mktempdir(), T; extra = on); nested = true))
        @test length(dirs) == 2
        for d in dirs
            @test Scythe.read_census(d).time == [0.0, 10.0, 20.0, 30.0, 40.0]
        end
        c = Scythe.read_census(dirs)
        b = (dry = worst(c, :rho_d_budget, :rho_d_int), energy = worst(c, :E_budget, :E_int),
             water = worst(c, :rho_w_budget, :rho_w_int))
        @printf("  census final row, nest: worst rel interval budget dry %.2e, energy %.2e, water %.2e; last interval dry %.2e, energy %.2e, water %.2e\n",
                b.dry, b.energy, b.water, abs(c.rho_d_budget[end] / c.rho_d_int[end]),
                abs(c.E_budget[end] / c.E_int[end]), abs(c.rho_w_budget[end] / c.rho_w_int[end]))
        # every interval closes, the last one (the transit at the final time) included
        @test b.dry < 1e-13 && b.energy < 1e-13 && b.water < 1e-12
        # two segments: the final row of segment 1 against the first row of segment 2 (the
        # nested restart is warm: reported, bounded at the books' own level)
        segs = cfr_drive!(cfr_xz(mktempdir(), T; extra = on, seg = 20.0); nested = true)
        c1 = Scythe.read_census(segs[1]); c2 = Scythe.read_census(segs[2])
        @test c1.time == [0.0, 10.0, 20.0]
        for (k, nm) in ((:rho_d_int, "dry"), (:E_int, "energy"), (:rho_w_int, "water"))
            a = getproperty(c1, k)[end]; bb = getproperty(c2, k)[1]
            r = abs(a - bb) / abs(a)
            @printf("  segment boundary, nest (sum of patches), %-6s: seg 1 final %.17g, seg 2 first %.17g, rel diff %.2e\n",
                    nm, a, bb, r)
            @test r < 1e-12
        end
        for (i, (d1, d2)) in enumerate(zip(segs[1], segs[2]))
            p1 = Scythe.read_census(d1); p2 = Scythe.read_census(d2)
            @printf("  segment boundary, nest patch %d: rel diff dry %.2e, energy %.2e, water %.2e\n", i,
                    abs(p1.rho_d_int[end] - p2.rho_d_int[1]) / abs(p1.rho_d_int[end]),
                    abs(p1.E_int[end] - p2.E_int[1]) / abs(p1.E_int[end]),
                    abs(p1.rho_w_int[end] - p2.rho_w_int[1]) / abs(p1.rho_w_int[end]))
        end
    end
finally
    rmprocs(added)
end

end
