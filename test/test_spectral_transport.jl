using Test
using Scythe
using Springsteel
using Distributed
using SharedArrays

# The spectral transport of a tiled patch (src/spectral_transport.jl, ExecutionEnv
# spectral_transport). The remote transports exist so one patch can be tiled over workers on
# DIFFERENT hosts; they must be bitwise the shared transport for the same tiling. Nothing here
# needs SLURM: the remote code path is forced between LOCAL workers.
#
# At most three workers at a time (the suite's process budget).

# ── A cheap patch for the worker-chain tests: 1-D linear advection on R ─────────────────────
function st_advection_model(dir; num_cells = 60, nsteps = 40)
    gp = GridParameters(geometry = "R", num_cells = num_cells, iMin = -30.0, iMax = 30.0,
                        BCL = Dict("u" => NaturalBC()), BCR = Dict("u" => NaturalBC()),
                        vars = Dict("u" => 1))
    ics = joinpath(dir, "adv_ics.csv")
    g = createGrid(gp)
    open(ics, "w") do io
        println(io, "u")
        for x in vec(getGridpoints(g))
            println(io, exp(-(x + 10.0)^2 / 18.0))
        end
    end
    return ModelParameters(ts = 0.1, integration_time = nsteps * 0.1,
                           output_interval = nsteps * 0.1, equation_set = "LinearAdvection1D",
                           initial_conditions = ics, output_dir = joinpath(dir, "out"),
                           grid_params = gp, physical_params = Dict(:c_0 => 1.0, :K => 0.0))
end

# integrate_model on `wids`; the final patch spectral and physical state of the loop master
function st_integrate(model, wids; transport = :auto)
    integrate_model(model; workerids = wids, spectral_transport = transport)
    return (spectral = Scythe.get_val_from(wids[1], :(patch.spectral)),
            physical = Scythe.get_val_from(wids[1], :(patch.physical)))
end

@testset "Spectral transport" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe

        @testset "halo chain follows the worker list (non-contiguous pids)" begin
            p1, p2, p3 = added
            ref = st_integrate(st_advection_model(mktempdir()), [p1, p2])
            # the chain used to send to pid w + 1: [p1, p3] put p1's halo channel on p2
            gap = st_integrate(st_advection_model(mktempdir()), [p1, p3])
            @test gap.spectral == ref.spectral
            @test gap.physical == ref.physical
            # the same for a reversed order of pids (the loop master is the first in the list)
            rev = st_integrate(st_advection_model(mktempdir()), [p3, p1])
            @test rev.spectral == ref.spectral
        end
    finally
        rmprocs(added)
    end
end
