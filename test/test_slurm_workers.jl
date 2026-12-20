using Test
using Scythe
using Springsteel
using Distributed

# add_slurm_workers end to end without SLURM: test/fake_srun/srun stands in for srun on PATH
# and starts SLURM_NTASKS local workers from the exact argument list SlurmClusterManager
# builds. This is the test job 8341 needed: there the worker flags reached srun as one
# argument ("--project=... --threads=20"), every worker started in a project that does not
# exist, and `using Scythe` failed on all 11 nodes.

@testset "SLURM workers through a fake srun" begin
    shim = joinpath(@__DIR__, "fake_srun")
    @test isfile(joinpath(shim, "srun"))
    chmod(joinpath(shim, "srun"), 0o755)
    argv_log = tempname()
    pids = Int[]
    try
        withenv("PATH" => shim * ":" * ENV["PATH"], "SLURM_JOB_ID" => "1",
                "SLURM_NTASKS" => "2", "FAKE_SRUN_ARGV_LOG" => argv_log) do
            pids = Scythe.add_slurm_workers(2; worker_threads = 2, blas_threads = 1)
        end
        @test length(pids) == 2
        @test all(in(workers()), pids)
        # each flag is its own argument; the worker count came from SLURM_NTASKS
        argv = readlines(argv_log)
        @test "--threads=2" in argv
        @test argv[end] == "--worker"
        @test all(!occursin(' ', a) for a in argv[2:end])
        # the workers started in the master's project and can run the model code
        for p in pids
            @test remotecall_fetch(Threads.nthreads, p) == 2
            @test remotecall_fetch(() -> isdefined(Main, :Scythe) && isdefined(Main, :Springsteel), p)
            @test remotecall_fetch(Base.active_project, p) == Base.active_project()
            @test remotecall_fetch(() -> Main.LinearAlgebra.BLAS.get_num_threads(), p) == 1
        end
        # the whole group is on this host, so any patch layout over it is accepted
        hosts = [remotecall_fetch(gethostname, p) for p in pids]
        @test Scythe.check_patch_group_hosts(hosts, [2]) == [:shared]
        @test Scythe.check_patch_group_hosts(hosts, [1, 1]) == [:shared, :shared]
    finally
        isempty(pids) || rmprocs(pids)
        rm(argv_log; force = true)
    end
end
