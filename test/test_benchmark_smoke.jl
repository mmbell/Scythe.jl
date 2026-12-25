using Test
using Scythe
using Springsteel
using SparseArrays

include("distributed_test_helpers.jl")
include(joinpath(@__DIR__, "..", "benchmarks", "common", "harness.jl"))

# Pure path/lookup construction for arm-aware reference keying (benchmarks/common/
# harness.jl: reference_csv_path, load_targets). No model run, so this runs unconditionally
# (not gated behind SCYTHE_SLOW_TESTS). The design point under test: an ARMED benchmark
# variant (e.g. o01_rainfall's ISHMAEL ice arm, benchmarks/o01_rainfall.jl) must read/write
# its OWN reference file and target windows, while an UNARMED call (the default arm="")
# must be completely unaffected -- byte-identical to the path/lookup construction before
# the `arm` keyword existed at all.
# The regression comparison under the vapor control variable (compare_reference's `vapor`
# keyword): a nu_v run is compared to a nu_v reference directly, and to a density-vapor
# reference through the recovered vapor ahyp(nu_v' + bhyp(rho_vbar)) - rho_vbar.
@testset "Benchmark harness: vapor control variable regression comparison" begin
    mktempdir() do dir
        kD = 4; nc = 3; mu = 1.0e-9
        rvb = [1.2e-2, 6.0e-3, 2.0e-3, 4.0e-4]
        rb = repeat(rvb, nc)
        dv = 1.0e-4 .* sin.(1:(kD * nc))                    # the density perturbation
        nu = Scythe.bhyp.(rb .+ dv, mu) .- Scythe.bhyp.(rb, mu)
        z = repeat(collect(1.0:kD), nc)
        wcsv(path, cols) = open(path, "w") do io
            ks = collect(keys(cols))
            println(io, join(ks, ","))
            for i in eachindex(z)
                println(io, join((repr(cols[k][i]) for k in ks), ","))
            end
        end
        out = joinpath(dir, "out.csv"); refd = joinpath(dir, "ref_rho_v.csv")
        refn = joinpath(dir, "ref_nu_v.csv")
        wcsv(out, Dict("z" => z, "nu_v" => nu))
        wcsv(refd, Dict("z" => z, "rho_v" => dv))
        wcsv(refn, Dict("z" => z, "nu_v" => nu))
        # recovered against the density reference: passes (round trip ~1e-16)
        ok, st = compare_reference(out, refd, ["nu_v"]; vapor = (rvb, kD, mu))
        @test ok === true && st["nu_v"][1] < 1.0e-9
        # a wrong recovery (the raw nu column read as density) would fail by ~1/2
        ok2, st2 = compare_reference(out, refd, ["nu_v"]; vapor = (rvb, kD, 1.0e-2))
        @test st2["nu_v"][1] > st["nu_v"][1]
        # nu_v to nu_v directly
        ok3, st3 = compare_reference(out, refn, ["nu_v"])
        @test ok3 === true && st3["nu_v"][1] == 0.0
        # without the reference vapor a density reference is not comparable: skipped
        ok4, st4 = compare_reference(out, refd, ["nu_v"])
        @test ok4 === nothing && isempty(st4)
    end
end

@testset "Benchmark harness: arm-aware reference keying" begin
    quick_opts = BenchmarkOptions(:quick, STAGE_MC, :rirk, 1, false, false, 1.0, 1, false, false)
    full_opts  = BenchmarkOptions(:full,  STAGE_MC, :rirk, 1, false, false, 1.0, 1, false, false)

    @testset "worker_threads: positional 10-arg form defaults to the CPU split" begin
        @test quick_opts.worker_threads == 0
        @test parse_benchmark_args(String["--worker-threads", "3"]).worker_threads == 3
        @test parse_benchmark_args(String[]).worker_threads ==
              parse(Int, get(ENV, "SCYTHE_BENCH_THREADS", "0"))
        @test_throws ErrorException parse_benchmark_args(String["--worker-threads", "-1"])
    end

    @testset "reference_csv_path: unarmed is byte-identical to the pre-arm path" begin
        @test reference_csv_path("o01_rainfall", quick_opts) ==
              joinpath(REFERENCE_DATA_DIR, "o01_rainfall", "quick_mc_rirk_final.csv")
        @test reference_csv_path("o01_rainfall", full_opts) ==
              joinpath(REFERENCE_DATA_DIR, "o01_rainfall", "full_mc_rirk_diagnostics.csv")
        # Explicit arm="" must equal the no-keyword call exactly.
        @test reference_csv_path("o01_rainfall", quick_opts; arm="") ==
              reference_csv_path("o01_rainfall", quick_opts)
        @test reference_csv_path("o01_rainfall", full_opts; arm="") ==
              reference_csv_path("o01_rainfall", full_opts)
    end

    @testset "reference_csv_path: armed gets its own distinct path" begin
        @test reference_csv_path("o01_rainfall", quick_opts; arm="ice") ==
              joinpath(REFERENCE_DATA_DIR, "o01_rainfall", "quick_mc_rirk_ice_final.csv")
        @test reference_csv_path("o01_rainfall", full_opts; arm="ice") ==
              joinpath(REFERENCE_DATA_DIR, "o01_rainfall", "full_mc_rirk_ice_diagnostics.csv")
        # Armed and unarmed paths must never collide (the point of the whole change).
        @test reference_csv_path("o01_rainfall", quick_opts; arm="ice") !=
              reference_csv_path("o01_rainfall", quick_opts)
        @test reference_csv_path("o01_rainfall", full_opts; arm="ice") !=
              reference_csv_path("o01_rainfall", full_opts)
    end

    @testset "load_targets: unarmed is byte-identical to the pre-arm lookup" begin
        warm_names = [t.name for t in load_targets("o01_rainfall", quick_opts)]
        @test !isempty(warm_names)
        @test "peak_rain_rate_gm2s" in warm_names
        # Explicit arm="" must equal the no-keyword call exactly.
        @test [t.name for t in load_targets("o01_rainfall", quick_opts; arm="")] == warm_names
    end

    @testset "load_targets: armed lookup does NOT fall back to the warm windows" begin
        # "o01_rainfall_ice" carries its OWN 11 windows (seeded 2026-08-20 from the first
        # full-3600 s production ice run) -- an armed run must get exactly those, never the
        # warm case's: the ice arm's centers (accum 3.4, max_w 7.1) are physically different
        # numbers from the warm ones (2.476, 9.98), which is the whole reason arm-qualified
        # keys exist.
        ice_targets = load_targets("o01_rainfall", quick_opts; arm="ice")
        @test length(ice_targets) == 11
        ice_names = [t.name for t in ice_targets]
        @test "max_rho_i1_gm3" in ice_names          # a window the warm case cannot have
        @test !("max_n_i1_perL" in ice_names)        # deliberately unwindowed (§2c family)
        # An arm with no entry in BENCHMARK_EXPECTED at all behaves the same way: empty,
        # not an error and not a silent fallback to "o01_rainfall".
        @test isempty(load_targets("o01_rainfall", quick_opts; arm="nonexistent_arm"))
        # The unarmed lookup for a genuinely undefined case still errors, exactly as before.
        @test_throws ErrorException load_targets("no_such_benchmark_case", quick_opts)
    end

    @testset "load_targets: full mode prefers the mode-qualified ice windows" begin
        # "o01_rainfall_ice_full" (seeded 2026-09-01 from the accepted full run) wins in
        # full mode: the 4x-resolution storm is not the quick storm re-run finer (accum
        # 0.90 vs 3.7), so its windows carry their own centers. Quick mode is untouched,
        # and an arm/case with no _full entry falls through to its ordinary key.
        full_opts = BenchmarkOptions(:full, STAGE_MC, :rirk, 1, false, false, 1.0, 1,
                                     false, false)
        ice_full = Dict(t.name => t for t in load_targets("o01_rainfall", full_opts; arm="ice"))
        @test length(ice_full) == 11
        @test ice_full["accum_rainfall_mm"].value == 1.95       # the _full center (re-seeded 2026-12-13)
        @test ice_full["ice_top_km"].value == 17.6
        ice_quick = Dict(t.name => t for t in load_targets("o01_rainfall", quick_opts; arm="ice"))
        # quick key, not the _full one (3.24: the filter-defaults PROPOSED quick centre, was 3.5)
        @test ice_quick["accum_rainfall_mm"].value == 3.24
        # The warm case has its own _full entry (2026-12-13): full mode no longer reads the
        # quick windows, so the accepted full onset of 31 min is inside its window.
        warm_full = Dict(t.name => t for t in load_targets("o01_rainfall", full_opts))
        @test length(warm_full) == 5
        @test warm_full["rain_onset_min"].value == 31.0
        @test warm_full["peak_rain_rate_gm2s"].value == 178.0
        warm_quick = Dict(t.name => t for t in load_targets("o01_rainfall", quick_opts))
        @test warm_quick["rain_onset_min"].value == 20.0        # quick windows untouched
    end

    @testset "load_targets: quick mode prefers a grid-qualified window set" begin
        # "straka93_quick_rirk" (author's decision 2026-12-11): the RiRk quick grid's own
        # min_w centre (-11.79, measured at dbc014a). Full mode on RiRk and every RZ stage
        # read the paper windows of "straka93" (min_w -15.95).
        mw(opts) = only(t for t in load_targets("straka93", opts) if t.name == "min_w")
        q_rirk = BenchmarkOptions(:quick, STAGE_MC, :rirk, 1, false, false, 1.0, 1, false, false)
        q_rz   = BenchmarkOptions(:quick, STAGE_MC, :rz, 1, false, false, 1.0, 1, false, false)
        q_pe   = BenchmarkOptions(:quick, STAGE_PE_RHOD, :rz, 1, false, false, 1.0, 1, false, false)
        f_rirk = BenchmarkOptions(:full, STAGE_MC, :rirk, 1, false, false, 1.0, 1, false, false)
        f_leg  = BenchmarkOptions(:full, :legacy, :rz, 1, false, false, 1.0, 1, false, false)
        @test mw(q_rirk).value == -11.79 && mw(q_rirk).atol <= 3.0
        for o in (q_rz, q_pe, f_rirk, f_leg)
            @test mw(o).value == -15.95
        end
        @test mw(f_leg).atol == 1.5 && mw(q_rz).atol == 3.0
        # the measured quick values pass their windows (the regression gate's intent)
        @test abs(-11.79 - mw(q_rirk).value) <= mw(q_rirk).atol
        @test abs(-15.10 - mw(q_rz).value) <= mw(q_rz).atol
        @test abs(-14.81 - mw(q_pe).value) <= mw(q_pe).atol
        @test abs(-15.73 - mw(f_rirk).value) <= mw(f_rirk).atol
        # no grid-qualified key for the other cases: their RiRk quick lookup is the base key's
        @test [(t.name, t.value, t.atol) for t in load_targets("o01_rainfall", q_rirk)] ==
              [(t.name, t.value, t.atol) for t in sort([Target(d, v[1], v[3], v[4])
                   for (d, v) in BENCHMARK_EXPECTED["o01_rainfall"]], by = t -> t.name)]
        @test !any(k -> occursin("_quick_", k) && k != "straka93_quick_rirk", keys(BENCHMARK_EXPECTED))
    end
end

# Which benchmarks hold w at their vertical side walls. The benchmark scripts run a model when
# included, so each is evaluated here only as far as its definitions (imports, includes,
# constants, functions) in a module of its own, and the model it would run is built and read.
# bf02_dry and bf02_moist hold w (their original configuration, author's decision 2026-12-25);
# the O01 family is free slip like the config walls (src/config_build.jl), and so has straka93
# always been.
function benchmark_script_module(script, args)
    M = Module(gensym(:BenchmarkScript))
    path = joinpath(@__DIR__, "..", "benchmarks", script)
    Core.eval(M, :(include(p) = Base.include($M, p)))
    Core.eval(M, :(ARGS = $args))
    keep(ex) = ex isa Expr && (ex.head in (:using, :import, :const, :function) ||
        (ex.head === :call && ex.args[1] === :include) ||
        (ex.head === :(=) && (ex.args[1] === :opts || Meta.isexpr(ex.args[1], :call))) ||
        (ex.head === :macrocall && ex.args[1] == GlobalRef(Core, Symbol("@doc"))))
    Core.eval(M, :(using Springsteel, Scythe))
    for ex in Meta.parseall(read(path, String); filename = path).args
        keep(ex) && Core.eval(M, ex)
    end
    # the run's output directory: not created under benchmarks/output by a test
    Core.eval(M, :(benchmark_output_dir(name::String, opts::BenchmarkOptions) = mktempdir() * "/"))
    return M
end

@testset "Benchmark side walls: who holds w" begin
    rirk = ["--stage", "mc", "--grid", "rirk"]
    for (script, fn, holds_w) in (("bf02_dry.jl", :bf02_dry_model, true),
                                  ("bf02_moist.jl", :bf02_moist_model, true),
                                  ("straka93.jl", :straka_model, false),
                                  ("o01_rainfall.jl", :o01_model, false),
                                  ("o01_axisym.jl", :o01_axisym_model, false))
        for mode in ("quick", "full")
            M = benchmark_script_module(script, vcat(["--mode", mode], rirk))
            gp = Base.invokelatest(() -> getfield(M, fn)(M.opts)).grid_params
            for side in (gp.BCL, gp.BCR)
                @test side["u"] == DirichletBC()
                @test side["w"] == (holds_w ? DirichletBC() : NeumannBC())
            end
            # the ground and the lid hold w in every case
            @test gp.BCB["w"] == DirichletBC() && gp.BCT["w"] == DirichletBC()
        end
    end
    @testset "o01_rainfall, ice arm and the 3-level nest" begin
        withenv("SCYTHE_O01_ICE" => "1", "SCYTHE_O01_RAIN_MOMENTS" => "2") do
            M = benchmark_script_module("o01_rainfall.jl", rirk)
            gp = Base.invokelatest(() -> M.o01_model(M.opts)).grid_params
            @test haskey(gp.vars, "n_r") || haskey(gp.vars, "nu_nr")
            @test gp.BCL["w"] == NeumannBC() && gp.BCR["w"] == NeumannBC()
            @test gp.BCL["u"] == DirichletBC() && gp.BCR["u"] == DirichletBC()
        end
        for mode in ("quick", "full")
            M = benchmark_script_module("o01_rainfall.jl",
                                        vcat(["--mode", mode, "--nests", "3"], rirk))
            models, _ = Base.invokelatest(() -> build_nest(M.o01_nest(M.opts)))
            @test length(models) == 5
            west, east = models[1].grid_params.BCL, models[end].grid_params.BCR
            @test west["w"] == NeumannBC() && east["w"] == NeumannBC()
            @test west["u"] == DirichletBC() && east["u"] == DirichletBC()
        end
    end
end

# Micro smoke test of the Straka density current configuration: a few seconds
# of integration on a tiny grid, single process. Catches gross breakage of the
# Euler_test + semi-implicit + reference state path without the cost of the
# real benchmarks (which live in benchmarks/ and run at paper-grade
# resolution). Gated behind SCYTHE_SLOW_TESTS because it still integrates a
# few hundred timesteps.

if get(ENV, "SCYTHE_SLOW_TESTS", "") == "1"
    @testset "Straka93 smoke test" begin
        mktempdir() do tmpdir
            vars = Dict("s" => 1, "xi" => 2, "mu" => 3, "u" => 4, "w" => 5)
            scalar_bc = Dict(v => NeumannBC() for v in keys(vars))
            bc_side = merge(scalar_bc, Dict("u" => DirichletBC()))
            bc_topbot = merge(scalar_bc, Dict("w" => DirichletBC()))
            gp = GridParameters(
                geometry = "RZ",
                num_cells = 64,
                iMin = 0.0, iMax = 25.6e3,
                kMin = 0.0, kMax = 6.4e3,
                kDim = 32,
                BCL = bc_side, BCR = bc_side, BCB = bc_topbot, BCT = bc_topbot,
                vars = vars,
            )
            sounding = Scythe.write_dry_sounding(joinpath(tmpdir, "straka.ref");
                                                 theta = 300.0, zmax = 8000.0)
            model = ModelParameters(
                ts = 0.25,
                integration_time = 10.0,
                output_interval = 10.0,
                equation_set = "Euler_test",
                ref_state_file = sounding,
                grid_params = gp,
                physical_params = Dict(:K => 75.0, :Kvdiff => 0.0),
                options = Dict(:semiimplicit => true, :exact_reference_state => false),
            )

            patch = createGrid(gp)
            gridpoints = getGridpoints(patch)
            z = gridpoints[1:gp.kDim, 2]
            column = Scythe.reference_column(patch, gp)
            ref = Scythe.calculate_reference_state(model, z, column)
            patch.physical .= 0.0
            Scythe.temperature_bubble!(patch, gridpoints, ref)
            spectralTransform!(patch)

            num_ts = round(Int, model.integration_time / model.ts)
            result, _ = run_single_process_simulation(model, copy(patch.spectral), num_ts)

            @test !any(isnan, result)
            # The cold bubble must start sinking: negative w below the bubble
            w = result[:, 5]
            @test minimum(w) < -0.1
            @test maximum(abs.(w)) < 50.0   # and nothing explosive
            # Entropy perturbation still negative (cold pool present)
            @test minimum(result[:, 1]) < -10.0
        end
    end
else
    @info "Skipping benchmark smoke test (set SCYTHE_SLOW_TESTS=1 to enable)"
end
