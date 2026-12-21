using Test
using Scythe
using Springsteel

# Stages 3a/3b of the configuration plan: the src-side helpers the segmented run driver calls —
# checkpoint naming, segment arithmetic, per-patch nest initial conditions, the strict
# whole-step guard in build_nest, and the ExecutionEnv defaults. No workers are spawned.

@testset "Run driver helpers" begin

    @testset "checkpoint_path" begin
        @test checkpoint_path("out", 3600.0) == joinpath("out", "3600.0.jld2")
        @test checkpoint_path("out", 3600) == joinpath("out", "3600.0.jld2")
        @test checkpoint_path("/a/b", 12.3456) == joinpath("/a/b", "12.35.jld2")
        @test checkpoint_path("x", 0.0) == joinpath("x", "0.0.jld2")
        # the name write_restart uses, character for character
        t = 86400.0 * 1.5
        @test basename(checkpoint_path("d", t)) == "$(string(round(t; digits=2))).jld2"
    end

    @testset "seg_length / seg_offset" begin
        # whole number of segments
        @test [Scythe.seg_length(j, 10.0, 2.0) for j in 1:5] == fill(2.0, 5)
        @test [Scythe.seg_offset(k, 10.0, 2.0) for k in 1:5] == [0.0, 2.0, 4.0, 6.0, 8.0]
        # non-integer number of segments: 10 / 4 → 4, 4, 2
        @test [Scythe.seg_length(j, 10.0, 4.0) for j in 1:3] == [4.0, 4.0, 2.0]
        @test [Scythe.seg_offset(k, 10.0, 4.0) for k in 1:3] == [0.0, 4.0, 8.0]
        @test Scythe.seg_offset(3, 10.0, 4.0) + Scythe.seg_length(3, 10.0, 4.0) == 10.0
        # one segment longer than the run
        @test Scythe.seg_length(1, 1.5, 2.0) == 1.5
        @test Scythe.seg_offset(1, 1.5, 2.0) == 0.0
        # integer arguments are accepted and return Float64
        @test Scythe.seg_length(2, 5, 3) === 2.0
        @test Scythe.seg_offset(2, 5, 3) === 3.0
    end

    @testset "whole_steps" begin
        @test Scythe.whole_steps(3600.0, 0.5)
        @test Scythe.whole_steps(86400.0, 0.15)          # 576000 steps despite 0.15 in binary
        @test Scythe.whole_steps(0.3, 0.1)               # 2.9999999999999996 → within 1e-9
        @test !Scythe.whole_steps(3600.0, 0.7)
        @test !Scythe.whole_steps(1.0, 0.3)
        @test Scythe.whole_steps(1.0 + 1e-12, 0.5)
        @test !Scythe.whole_steps(1.0 + 1e-6, 0.5)
    end

    @testset "ExecutionEnv defaults" begin
        e = ExecutionEnv()
        @test e.workers_per_patch == [1]
        @test e.worker_threads == 0
        @test e.blas_threads == 1
        @test e.slurm == false
        e2 = ExecutionEnv(workers_per_patch = [2, 1, 2], slurm = true)
        @test sum(e2.workers_per_patch) == 5
        @test e2.slurm
        @test_throws ArgumentError setup_workers!(ExecutionEnv(workers_per_patch = Int[]))
        @test_throws ArgumentError setup_workers!(ExecutionEnv(workers_per_patch = [1, 0]))
        # worker helpers compile (no spawn): argument guards fire before addprocs
        @test_throws ArgumentError Scythe.add_workers(0)
        @test_throws ArgumentError Scythe.add_slurm_workers(1; worker_threads = -1)
        @test hasmethod(Scythe._pin_blas_and_load, Tuple{Vector{Int}, Int})
    end

    @testset "worker_exeflags" begin
        # Job 8341: the flags were ONE String ("--project=... --threads=20"), which a Cmd
        # interpolates as a single argument, so every worker got a project path that does
        # not exist. The flags are a Vector, one element per argument, none with a space.
        f = Scythe.worker_exeflags(worker_threads = 20)
        @test f isa Vector{String}
        @test f == ["--threads=20"]
        @test all(!occursin(' ', x) for x in f)
        @test `julia $f --worker`.exec == ["julia", "--threads=20", "--worker"]
        # 0 leaves the thread count to the environment: no flag at all
        @test Scythe.worker_exeflags(worker_threads = 0) == String[]
        @test `julia $(Scythe.worker_exeflags()) --worker`.exec == ["julia", "--worker"]
        @test_throws ArgumentError Scythe.worker_exeflags(worker_threads = -1)
    end

    @testset "SLURM allocation guards" begin
        # outside an allocation: a clear error, before anything is launched
        withenv("SLURM_JOB_ID" => nothing, "SLURM_JOBID" => nothing, "SLURM_NTASKS" => nothing) do
            err = try Scythe.add_slurm_workers(2); "" catch e; sprint(showerror, e) end
            @test occursin("SLURM allocation", err)
            @test_throws ErrorException Scythe.slurm_ntasks()
        end
        # SlurmManager launches SLURM_NTASKS workers, whatever was asked for: a mismatch is
        # refused, naming both counts
        withenv("SLURM_JOB_ID" => "1", "SLURM_NTASKS" => "11") do
            @test Scythe.slurm_ntasks() == 11
            err = try Scythe.add_slurm_workers(3); "" catch e; sprint(showerror, e) end
            @test occursin("3", err) && occursin("SLURM_NTASKS = 11", err)
        end
        withenv("SLURM_JOBID" => "1", "SLURM_JOB_ID" => nothing, "SLURM_NTASKS" => "x") do
            @test_throws ErrorException Scythe.slurm_ntasks()
        end
    end

    @testset "patch groups and the spectral transport" begin
        # Each group's transport: :shared when every worker of the group is on the host of
        # the group's loop master (its first worker), else :remote (a SharedArray maps only
        # within one host). The result is one Symbol per patch group.
        @test Scythe.check_patch_group_hosts(["n1", "n2", "n3"], [1, 1, 1]) == [:shared, :shared, :shared]
        @test Scythe.check_patch_group_hosts(["n1", "n1", "n2", "n3", "n3"], [2, 1, 2]) ==
              [:shared, :shared, :shared]
        @test Scythe.check_patch_group_hosts(fill("mac", 4), [4]) == [:shared]
        # one patch tiled across hosts (the owb3d layout): :auto resolves it to :remote
        @test Scythe.check_patch_group_hosts(["n1", "n2", "n3"], [3]) == [:remote]
        @test Scythe.check_patch_group_hosts(["n1", "n2", "n3"], [3];
                                             spectral_transport = :auto) == [:remote]
        @test Scythe.check_patch_group_hosts(["n1", "n1", "n2", "n2"], [1, 2, 1]) ==
              [:shared, :remote, :shared]
        # an explicit :remote applies to every group, even a one-host one (the bitwise tests
        # force it between local workers)
        @test Scythe.check_patch_group_hosts(fill("mac", 3), [2, 1];
                                             spectral_transport = :remote) == [:remote, :remote]
        @test Scythe.check_patch_group_hosts(fill("mac", 3), [2, 1];
                                             spectral_transport = :remote_reference) ==
              [:remote_reference, :remote_reference]
        # an explicit :shared on a group that spans hosts: refused, naming patch, hosts and the fix
        err = try
            Scythe.check_patch_group_hosts(["n1", "n2", "n3"], [3]; spectral_transport = :shared); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("patch 1", err) && occursin("n1", err) && occursin("n3", err)
        @test occursin("one host", err) && occursin("--spectral-transport", err)
        @test occursin("remote", err)
        @test Scythe.check_patch_group_hosts(["n1", "n2", "n2", "n3"], [1, 2, 1];
                                             spectral_transport = :shared) == [:shared, :shared, :shared]
        @test_throws ErrorException Scythe.check_patch_group_hosts(["n1", "n1", "n2", "n2"],
                                                                   [1, 2, 1]; spectral_transport = :shared)
        @test_throws ArgumentError Scythe.check_patch_group_hosts(["n1"], [1, 1])
        @test_throws ArgumentError Scythe.check_patch_group_hosts(["n1"], [1];
                                                                  spectral_transport = :bogus)
        # the per-group resolution on its own (the loop master is hosts[1])
        @test Scythe.resolve_spectral_transport(:auto, ["a", "a"]) === :shared
        @test Scythe.resolve_spectral_transport(:auto, ["a", "b"]) === :remote
        @test Scythe.resolve_spectral_transport(:remote, ["a", "a"]) === :remote
        @test_throws ErrorException Scythe.resolve_spectral_transport(:shared, ["a", "b"])
    end

    @testset "hsi / exact SI under a remote spectral transport" begin
        # their patch-level arrays are SharedArrays every tile worker reads: refused, by name
        for key in (:horizontal_semiimplicit, :exact_si)
            m = (options = Dict{Symbol,Any}(key => true),)
            for tr in (:remote, :remote_reference)
                err = try
                    Scythe.check_spectral_transport_model(m, tr); ""
                catch e
                    sprint(showerror, e)
                end
                @test occursin(string(key), err) && occursin("one host", err)
            end
            @test Scythe.check_spectral_transport_model(m, :shared) === nothing
            # before any worker is spawned: an explicit remote transport in the execution
            # environment; :auto is decided from the hosts once the workers exist
            @test_throws ErrorException Scythe.spectral_transport_preflight(m,
                ExecutionEnv(spectral_transport = :remote))
            @test Scythe.spectral_transport_preflight(m, ExecutionEnv()) === nothing
            @test Scythe.spectral_transport_preflight(m,
                ExecutionEnv(spectral_transport = :shared)) === nothing
            # a nest: the base model's options
            nm = (base = m,)
            @test_throws ErrorException Scythe.spectral_transport_preflight(nm,
                ExecutionEnv(spectral_transport = :remote_reference))
        end
        @test Scythe.check_spectral_transport_model((options = Dict{Symbol,Any}(),), :remote) === nothing
        @test_throws ArgumentError Scythe.check_spectral_transport_model((options = Dict{Symbol,Any}(),), :auto)
    end

    @testset "spectral transport in the execution environment" begin
        @test ExecutionEnv().spectral_transport === :auto
        @test parse_launcher_args(String[]).exec.spectral_transport === :auto
        for m in ("auto", "shared", "remote", "remote_reference")
            @test parse_launcher_args(["--spectral-transport", m]).exec.spectral_transport ===
                  Symbol(m)
        end
        @test_throws ArgumentError parse_launcher_args(["--spectral-transport", "mpi"])
        # the child's flags carry it (left out at the default, so the flag list of a default
        # run is unchanged)
        e = ExecutionEnv(workers_per_patch = [2], spectral_transport = :remote)
        @test parse_launcher_args(Scythe.exec_flags(e)).exec.spectral_transport === :remote
        @test !("--spectral-transport" in Scythe.exec_flags(ExecutionEnv()))
        # provenance
        @test occursin("spectral_transport = remote", Scythe._exec_string(e))
        @test_throws ArgumentError setup_workers!(ExecutionEnv(spectral_transport = :bogus))
    end

    @testset "git helpers" begin
        root = normpath(joinpath(@__DIR__, ".."))
        sha, dirty = Scythe.git_info(root)
        @test sha isa String && dirty isa Bool
        @test Scythe.git_untracked_count(root) isa Int
    end

    base_1d(; output_interval = 80.0, restart_interval = 0.0, ics = "") = ModelParameters(
        ts = 0.1,
        integration_time = 80.0,
        output_interval = output_interval,
        restart_interval = restart_interval,
        equation_set = "LinearAdvection1D",
        initial_conditions = ics,
        output_dir = "./output_rundriver_test/",
        grid_params = GridParameters(
            geometry = "R",
            num_cells = 10, iMin = 0.0, iMax = 10.0,   # placeholder, ignored
            BCL = Dict("u" => DirichletBC()),
            BCR = Dict("u" => NaturalBC()),
            vars = Dict("u" => 1)),
        physical_params = Dict(:c_0 => 1.0, :K => 0.0),
    )
    nest_1d(base; ts = [0.1, 0.05, 0.1], ics = String[]) = NestedModelParameters(
        boundaries = [-60.0, -20.0, 20.0, 60.0],
        num_cells = [40, 80, 40],
        ts = ts,
        workers_per_patch = [1, 1, 1],
        base = base,
        initial_conditions = ics)

    @testset "NestedModelParameters initial_conditions" begin
        # default (empty): derived nest{i}_<basename> beside the base path
        models, _ = build_nest(nest_1d(base_1d(ics = "/tmp/ics/run_ics.csv")))
        @test [m.initial_conditions for m in models] ==
              [joinpath("/tmp/ics", "nest$(i)_run_ics.csv") for i in 1:3]
        # default with no base IC: every patch empty
        models, _ = build_nest(nest_1d(base_1d()))
        @test all(isempty(m.initial_conditions) for m in models)
        # keyword omitted entirely == empty vector
        @test NestedModelParameters(boundaries = [0.0, 1.0], num_cells = [1], ts = [1.0],
                                    workers_per_patch = [1],
                                    base = base_1d()).initial_conditions == String[]
        # explicit per-patch paths are used verbatim, overriding the base path
        paths = ["/r/seg_01/nest1/3600.0.jld2", "/r/seg_01/nest2/3600.0.jld2",
                 "/r/seg_01/nest3/3600.0.jld2"]
        models, _ = build_nest(nest_1d(base_1d(ics = "/tmp/ics/run_ics.csv"); ics = paths))
        @test [m.initial_conditions for m in models] == paths
        # wrong length is refused
        @test_throws ArgumentError build_nest(nest_1d(base_1d(); ics = paths[1:2]))
        @test_throws ArgumentError build_nest(nest_1d(base_1d(); ics = [paths; paths[1]]))
    end

    @testset "build_nest strict_intervals" begin
        # ts_actual = [0.1, 0.05, 0.1]: 80 s is whole on every patch
        @test build_nest(nest_1d(base_1d()); strict_intervals = true) isa Tuple
        @test build_nest(nest_1d(base_1d(restart_interval = 40.0));
                         strict_intervals = true) isa Tuple
        # 0.125 s output: whole on 0.05? 2.5 steps — no; on 0.1 — 1.25, no
        @test_throws ArgumentError build_nest(nest_1d(base_1d(output_interval = 0.125));
                                              strict_intervals = true)
        # restart interval off the child's step
        @test_throws ArgumentError build_nest(nest_1d(base_1d(restart_interval = 40.025));
                                              strict_intervals = true)
        # a child whose ts rounds down (0.1 / ceil(0.1/0.03) = 0.025): 80 s still whole
        @test build_nest(nest_1d(base_1d(); ts = [0.1, 0.03, 0.1]);
                         strict_intervals = true)[2].ts_actual[2] ≈ 0.025
        # default keeps the legacy warning, no error
        @test_logs (:warn, r"output_interval") match_mode=:any build_nest(
            nest_1d(base_1d(output_interval = 0.125)))
        @test_logs (:warn, r"restart_interval") match_mode=:any build_nest(
            nest_1d(base_1d(restart_interval = 40.025)))
    end

    # ── Stage 3b: the segment driver's pure pieces ────────────────────────────────────

    owb = joinpath(@__DIR__, "..", "simulations", "ocean_warm_bubble", "scythe_config.toml")
    tc = joinpath(@__DIR__, "..", "simulations", "tc_axisym", "scythe_config.toml")

    @testset "segment_plan" begin
        plan(N, D) = Scythe.segment_plan(load_config(owb; set = [
            "run.integration_time=$N", "run.segment_length=$D"]))
        p = plan(20.0, 10.0)
        @test length(p) == 2
        @test [s.index for s in p] == [1, 2]
        @test [s.t_offset for s in p] == [0.0, 10.0]
        @test [s.integration_time for s in p] == [10.0, 10.0]
        # non-integer count: 25 / 10 -> 10, 10, 5
        p = plan(25.0, 10.0)
        @test [s.integration_time for s in p] == [10.0, 10.0, 5.0]
        @test [s.t_offset for s in p] == [0.0, 10.0, 20.0]
        # a ratio within round-off of an integer adds no sliver segment
        p = plan(0.3, 0.1)
        @test length(p) == 3
        @test sum(s.integration_time for s in p) ≈ 0.3
        # unsegmented: one segment of the whole run
        p = plan(7200.0, 0.0)
        @test length(p) == 1 && p[1].integration_time == 7200.0 && p[1].t_offset == 0.0
        # segment longer than the run
        p = plan(100.0, 3600.0)
        @test length(p) == 1 && p[1].integration_time == 100.0
        # the TC case: five 1-day segments
        p = Scythe.segment_plan(load_config(tc))
        @test length(p) == 5 && p[5].t_offset == 4 * 86400.0
    end

    @testset "layout helpers" begin
        @test Scythe.segment_dirname(3) == "seg_03"
        @test Scythe.segment_dirname(12) == "seg_12"
        @test Scythe.segment_patch_dirs("/r", 2, 1) == ["/r/seg_02"]
        @test Scythe.segment_patch_dirs("/r", 1, 2) == ["/r/seg_01/nest1", "/r/seg_01/nest2"]
        @test Scythe.initial_ics_paths("/r", 1) == ["/r/ics.csv"]
        @test Scythe.initial_ics_paths("/r", 3) == ["/r/nest$(i)_ics.csv" for i in 1:3]
        @test Scythe.exec_flags(ExecutionEnv(workers_per_patch = [2, 1], worker_threads = 3,
                                             blas_threads = 0, slurm = true)) ==
              ["--workers-per-patch", "2,1", "--worker-threads", "3", "--blas-threads", "0",
               "--slurm"]
    end

    @testset "checkpoint discovery" begin
        mktempdir() do root
            dirs = Scythe.segment_patch_dirs(root, 1, 2)
            foreach(mkpath, dirs)
            for t in (5.0, 10.0), d in dirs     # 10.0 written last: the newest
                touch(checkpoint_path(d, t))
                sleep(0.05)
            end
            # the expected name
            @test Scythe.find_segment_checkpoints(dirs, 10.0) ==
                  [checkpoint_path(d, 10.0) for d in dirs]
            @test Scythe.find_segment_checkpoints(dirs, 5) ==
                  [checkpoint_path(d, 5.0) for d in dirs]
            # expected name missing -> the newest by mtime, with a warning per patch
            paths = @test_logs (:warn, r"not found") (:warn, r"not found") begin
                Scythe.find_segment_checkpoints(dirs, 12.0)
            end
            @test paths == [checkpoint_path(d, 10.0) for d in dirs]
            # the patches' newest checkpoints disagree on t -> error
            sleep(0.05)
            touch(checkpoint_path(dirs[1], 7.0))
            @test_throws ErrorException Scythe.find_segment_checkpoints(dirs, 12.0)
            # no checkpoint at all
            empty = joinpath(root, "seg_09")
            mkpath(empty)
            @test_throws ErrorException Scythe.find_segment_checkpoints([empty], 10.0)
            @test_throws ErrorException Scythe.find_segment_checkpoints(
                [joinpath(root, "missing")], 10.0)
        end
    end

    @testset "segments.csv" begin
        mktempdir() do root
            @test Scythe.read_segments_csv(root) == Dict{Int,Dict{String,String}}()
            @test Scythe.segment_status(root, 1) == ""
            Scythe.update_segment_row!(root, 2, Dict("status" => "running", "t_offset_s" => 10.0,
                                                     "ts_actual" => "0.5;0.25"))
            Scythe.update_segment_row!(root, 1, Dict("status" => "done", "dir" => "/x, y",
                                                     "note" => "a \"quoted\" note"))
            rows = Scythe.read_segments_csv(root)
            @test sort(collect(keys(rows))) == [1, 2]
            @test rows[1]["dir"] == "/x, y"
            @test rows[1]["note"] == "a \"quoted\" note"
            @test rows[2]["ts_actual"] == "0.5;0.25"
            @test rows[2]["t_offset_s"] == "10.0"
            @test rows[2]["finished"] == ""
            # upsert merges: unspecified columns keep their values
            Scythe.update_segment_row!(root, 2, Dict("status" => "done"))
            @test Scythe.segment_status(root, 2) == "done"
            @test Scythe.read_segments_csv(root)[2]["ts_actual"] == "0.5;0.25"
            # the header is exactly the documented column list, rows sorted
            lines = readlines(joinpath(root, "segments.csv"))
            @test split(lines[1], ',') == Scythe.SEGMENTS_CSV_COLS
            @test startswith(lines[2], "1,") && startswith(lines[3], "2,")
            @test_throws ArgumentError Scythe.update_segment_row!(root, 1, Dict("bogus" => 1))
        end
    end

    @testset "fresh-start refusal" begin
        mktempdir() do root
            @test Scythe.check_fresh_root(root) === nothing
            @test Scythe.check_fresh_root(joinpath(root, "not_yet")) === nothing
            touch(joinpath(root, "scythe_config.toml")); touch(joinpath(root, "ics.csv"))
            @test Scythe.check_fresh_root(root) === nothing      # inputs are not output
            mkpath(joinpath(root, "seg_01"))
            @test_throws ErrorException Scythe.check_fresh_root(root)
        end
        mktempdir() do root
            mkpath(joinpath(root, "old", "nest2"))
            touch(joinpath(root, "old", "nest2", "3600.0.nc"))
            err = try Scythe.check_fresh_root(root); "" catch e; sprint(showerror, e) end
            @test occursin("mv", err) && occursin("never rm", err) && occursin("3600.0.nc", err)
        end
        # run_simulation refuses before writing anything
        mktempdir() do root
            mkpath(joinpath(root, "seg_01"))
            cfg = load_config(owb; set = ["output.dir=$root", "physics.radiation.scheme=none"])
            @test_throws ErrorException run_simulation(cfg, ExecutionEnv())
            @test !isfile(joinpath(root, "scythe_config.toml"))
            # resume with a disallowed --set is refused
            err = try
                run_simulation(cfg, ExecutionEnv(); resume = true, set = ["grid.num_cells=[8]"])
                ""
            catch e
                sprint(showerror, e)
            end
            @test occursin("only run.integration_time", err)
            # resume with nothing to resume
            @test_throws ErrorException run_simulation(cfg, ExecutionEnv(); resume = true)
            # a tree written before the rename (config.toml) is named, with the fix
            touch(joinpath(root, "config.toml"))
            err = try
                run_simulation(cfg, ExecutionEnv(); resume = true); ""
            catch e
                sprint(showerror, e)
            end
            @test occursin("before the resolved config was renamed", err) && occursin("mv", err)
            @test Scythe.run_config_file(root) == joinpath(root, "config.toml")
            touch(joinpath(root, "scythe_config.toml"))
            @test Scythe.run_config_file(root) == joinpath(root, "scythe_config.toml")
        end
    end

    @testset "segment_model whole-step guards" begin
        mktempdir() do root
            base = ["output.dir=$root", "grid.num_cells=[8]",
                    "timestep.ts=0.5", "output.interval=10", "output.restart_interval=10",
                    "run.integration_time=20", "run.segment_length=10"]
            cfg = load_config(owb; set = base)
            seg = merge(Scythe.segment_plan(cfg)[1], (initial_conditions = ["/x/ics.csv"],))
            m, ts = Scythe.segment_model(cfg, seg, ExecutionEnv())
            @test m isa ModelParameters && ts == [0.5]
            @test m.initial_conditions == "/x/ics.csv"
            @test m.output_dir == joinpath(root, "seg_01")
            # a nest's worker groups come from the execution environment
            @test_throws ErrorException Scythe.segment_model(cfg, seg,
                                                             ExecutionEnv(workers_per_patch = [1, 1]))
            bad(s...) = Scythe.segment_model(load_config(owb; set = [base; s...]), seg, ExecutionEnv())
            @test_throws ErrorException bad("timestep.ts=0.3")          # 10 / 0.3
            @test_throws ErrorException bad("output.interval=4")        # 10 / 4 outputs
            @test_throws ErrorException bad("output.restart_interval=0.7")
            # surface fluxes with no boundary-layer closure die at build, not on a worker
            @test_throws ErrorException bad("physics.boundary_layer.scheme=none")
            @test bad("physics.boundary_layer.scheme=none", "physics.surface.fluxes=false")[2] == [0.5]
        end
    end

    @testset "preflight_checks" begin
        # The struct-default config (diurnal all-sky RRTMGP: Springsteel symbols + lookup
        # tables) and the OWB case (radiation off: no artifact check) both pass.
        @test Scythe.preflight_checks(RunConfig()) === nothing
        @test Scythe.preflight_checks(load_config(owb)) === nothing
        @test Scythe.preflight_checks(load_config(tc)) === nothing
    end

    @testset "parse_launcher_args" begin
        a = parse_launcher_args(["--config", "/c/scythe_config.toml",
                                 "--set", "run.integration_time=20", "--set", "grid.num_cells=[8]",
                                 "--resume", "--workers-per-patch", "2,1,1",
                                 "--worker-threads", "4", "--blas-threads", "0", "--slurm"])
        @test a.config_path == "/c/scythe_config.toml"
        @test a.set == ["run.integration_time=20", "grid.num_cells=[8]"]
        @test a.resume
        @test a.exec.workers_per_patch == [2, 1, 1]
        @test a.exec.worker_threads == 4 && a.exec.blas_threads == 0 && a.exec.slurm
        @test a.segment == 0
        d = parse_launcher_args(String[])
        @test d.config_path == joinpath(dirname(abspath(PROGRAM_FILE)), "scythe_config.toml")
        # a run is ONE config file: a positional argument (an old-style overlay) is refused,
        # and the refusal names --config
        err = try
            parse_launcher_args(["--config", "/c/scythe_config.toml", "fine.toml",
                                 "--workers", "1"]); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("--config", err) && occursin("fine.toml", err)
        @test_throws ArgumentError parse_launcher_args(["fine.toml"])
        @test d.set == String[] && !d.resume && d.segment == 0
        @test d.exec.workers_per_patch == [1] && d.exec.worker_threads == 0 &&
              d.exec.blas_threads == 1 && !d.exec.slurm
        @test parse_launcher_args(["--workers", "4"]).exec.workers_per_patch == [4]
        @test parse_launcher_args(["--config", "x.toml", "--segment", "3"]).segment == 3
        @test_throws ArgumentError parse_launcher_args(["--workers", "2",
                                                        "--workers-per-patch", "1,1"])
        @test_throws ArgumentError parse_launcher_args(["--workers-per-patch", "1,0"])
        @test_throws Scythe.ArgParse.ArgParseError parse_launcher_args(["--bogus"])
        # the child's flags round-trip through the parser
        e = ExecutionEnv(workers_per_patch = [3, 1], worker_threads = 2, blas_threads = 0,
                         slurm = true)
        r = parse_launcher_args(["--config", "c.toml", "--segment", "2",
                                 Scythe.exec_flags(e)...]).exec
        @test (r.workers_per_patch, r.worker_threads, r.blas_threads, r.slurm) ==
              (e.workers_per_patch, e.worker_threads, e.blas_threads, e.slurm)
        # the MASTER's threads (the segment child that runs the time loop and the patch-level
        # FV water step): 0 = the launcher's own count; N > 0 is passed on as --threads=N
        @test d.exec.master_threads == 0
        @test parse_launcher_args(["--master-threads", "8"]).exec.master_threads == 8
        @test_throws ArgumentError parse_launcher_args(["--master-threads", "-1"])
        em = ExecutionEnv(workers_per_patch = [2], master_threads = 6)
        @test "--master-threads" in Scythe.exec_flags(em)
        @test parse_launcher_args(Scythe.exec_flags(em)).exec.master_threads == 6
        @test !("--master-threads" in Scythe.exec_flags(ExecutionEnv()))
        c6 = Scythe.segment_child_cmd(em, "/p", "code", ["--segment", "1"])
        @test "--threads=6" in c6.exec
        # the time loop (and the FV water step) runs on workers()[1]: it gets the time-loop
        # threads, the others worker_threads
        @test Scythe.worker_thread_plan(2, 3, 8) == [8, 3]
        @test Scythe.worker_thread_plan(2, 3, 1) == [3, 3]
        @test Scythe.worker_thread_plan(1, 2, 4) == [4]
        @test Scythe.worker_thread_plan(3, 4, 2) == [4, 4, 4]
        c0 = Scythe.segment_child_cmd(ExecutionEnv(), "/p", "code", ["--segment", "1"])
        @test count(a -> startswith(a, "--threads"), c0.exec) == (Threads.nthreads() > 1 ? 1 : 0)
    end
end
