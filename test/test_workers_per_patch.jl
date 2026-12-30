# The load-balanced worker layout of a nest: `--workers-per-patch auto:N` (src/worker_layout.jl).
using Test
using Scythe
using Scythe: split_workers, nest_worker_costs, resolve_worker_layout

const _WPP_CASE = joinpath(@__DIR__, "..", "simulations", "tc_axisym")
_wpp_cfg(file; set = String[]) = load_config(joinpath(_WPP_CASE, file);
    set = ["output.dir=" * joinpath(tempdir(), "scythe_wpp_unused"); set])

@testset "workers-per-patch auto" begin
    @testset "split_workers" begin
        # proportional when the quotas are whole
        @test split_workers([1, 2, 3], 6) == [1, 2, 3]
        @test split_workers([100, 200, 300], 12) == [2, 4, 6]
        # largest remainder: quotas 7w/W = 3.05, 2.08, 1.87
        @test split_workers([225, 153, 138], 7) == [3, 2, 2]
        # every patch at least one, however small its weight
        @test split_workers([1, 1000, 1000], 3) == [1, 1, 1]
        @test split_workers([1, 1000, 1000], 9) == [1, 4, 4]
        # ties go to the earlier patch
        @test split_workers([5, 5, 5], 4) == [2, 1, 1]
        @test split_workers([5, 5, 5], 5) == [2, 2, 1]
        # caps (the tiles a patch can be cut into)
        @test split_workers([1, 1, 10], 9; caps = [5, 5, 5]) == [2, 2, 5]
        @test split_workers([10, 1, 1], 7; caps = [1, 5, 5]) == [1, 3, 3]
        # one patch
        @test split_workers([7], 4) == [4]
        # sum, minimum, cap and monotonicity over a sweep; the same answer twice
        w, caps = [4896, 9792, 12240], [5, 5, 5]
        for n in 3:15
            s = split_workers(w, n; caps)
            @test sum(s) == n && all(1 .<= s .<= caps)
            @test issorted(s)
            @test s == split_workers(w, n; caps)
            # within one worker of the exact quota wherever no bound acts
            q = n .* w ./ sum(w)
            all(1 .<= q .<= caps) && @test all(abs.(s .- q) .< 1)
        end
        @test_throws ArgumentError split_workers([1, 2, 3], 2)
        @test_throws ArgumentError split_workers([1, 2, 3], 16; caps = [5, 5, 5])
        @test_throws ArgumentError split_workers([0, 1], 2)
        @test_throws ArgumentError split_workers(Int[], 2)
    end

    @testset "weights: axisymmetric nest" begin
        cfg = _wpp_cfg("examples/fine_bookings.toml")
        c = nest_worker_costs(cfg, 7)
        # radial mish points (3 per cell); each junction's parent, the coarser patch outside
        # it, carries one collar cell into its child
        @test c.columns == 3 .* (cfg.grid.num_cells .+ [0, 1, 1])
        @test c.columns == [225, 153, 138]
        @test c.substeps == [1, 1, 1]
        @test c.weights == c.columns
        @test all(c.caps .== 7)          # 45+ cells: no cap reached at 7 workers
        @test split_workers(c.weights, 7; caps = c.caps) == [3, 2, 2]
    end

    @testset "caps: few cells, many workers" begin
        # the coarse TC nest has 15, 16 and 16 cells: 5 tiles of 3 cells fit 15 cells, but
        # Springsteel's Cartesian splitter cannot cut 16 into 5
        cfg = _wpp_cfg("scythe_config.toml")
        c = nest_worker_costs(cfg, 30)
        @test c.columns == [45, 48, 48]
        @test c.caps == [5, 4, 4]
        @test split_workers(c.weights, 13; caps = c.caps) == [5, 4, 4]
        @test_throws ArgumentError resolve_worker_layout(cfg,
            ExecutionEnv(workers_per_patch = Int[], workers_total = 14))
    end

    @testset "weights: RLR nest" begin
        cfg = _wpp_cfg("examples/rlr_bookings.toml")
        c = nest_worker_costs(cfg, 15)
        # ring ri of the global numbering holds 4 + 4ri points; three rings per cell; the two
        # outer patches carry one collar cell on their inner side
        dx = diff(cfg.grid.boundaries) ./ cfg.grid.num_cells
        expected = map(eachindex(cfg.grid.num_cells)) do i
            cells = cfg.grid.num_cells[i] + (i > 1)
            inner = cfg.grid.boundaries[i] - (i > 1) * dx[i]
            r0 = 3 * round(Int, inner / dx[i])
            sum(4 + 4 * ri for ri in (r0 + 1):(r0 + 3 * cells))
        end
        @test c.columns == expected
        @test c.weights == expected
        # at least 3 cells per tile
        @test all(c.caps .== 5)
        @test split_workers(c.weights, 6; caps = c.caps) == [1, 2, 3]
    end

    @testset "weights: a sub-cycled nest weighs its substeps" begin
        cfg = _wpp_cfg("examples/fine_bookings.toml"; set = ["timestep.ts_per_patch=[0.25,0.5,0.5]"])
        c = nest_worker_costs(cfg, 7)
        @test c.substeps == [2, 1, 1]
        @test c.weights == c.columns .* [2, 1, 1]
    end

    @testset "command line and resolution" begin
        a = parse_launcher_args(["--workers-per-patch", "auto:7"]).exec
        @test a.workers_total == 7 && isempty(a.workers_per_patch)
        @test parse_launcher_args(Scythe.exec_flags(a)).exec.workers_total == 7
        @test parse_launcher_args(["--workers-per-patch", "2,1"]).exec.workers_total == 0
        for bad in ("auto", "auto:", "auto:0", "auto:-2", "auto:x", "auto:2,1")
            @test_throws ArgumentError parse_launcher_args(["--workers-per-patch", bad])
        end
        @test_throws ArgumentError parse_launcher_args(["--workers", "2",
                                                        "--workers-per-patch", "auto:3"])
        # unresolved layouts never reach the workers
        @test_throws ArgumentError setup_workers!(a)

        cfg = _wpp_cfg("examples/fine_bookings.toml")
        e, note = resolve_worker_layout(cfg, ExecutionEnv(workers_per_patch = Int[],
                                                          workers_total = 7, worker_threads = 3))
        @test e.workers_per_patch == [3, 2, 2] && e.workers_total == 7 && e.worker_threads == 3
        @test occursin("3,2,2", note) && occursin("225", note)
        @test occursin("auto:7", Scythe._exec_string(e))
        # resolving again changes nothing, and the child gets the explicit list
        @test resolve_worker_layout(cfg, e)[1].workers_per_patch == [3, 2, 2]
        f = Scythe.exec_flags(e)
        @test f[findfirst(==("--workers-per-patch"), f) + 1] == "3,2,2"
        # an explicit layout is left alone, silently
        x = ExecutionEnv(workers_per_patch = [1, 1, 1])
        @test resolve_worker_layout(cfg, x) === (x, "")
        @test_throws ArgumentError resolve_worker_layout(cfg,
            ExecutionEnv(workers_per_patch = Int[], workers_total = 2))
        # one patch takes them all, with no grid built
        one = _wpp_cfg("examples/single_patch.toml")
        @test resolve_worker_layout(one, ExecutionEnv(workers_per_patch = Int[],
                                    workers_total = 2))[1].workers_per_patch == [2]
    end
end
