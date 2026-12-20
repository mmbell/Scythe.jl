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

# ── Moist-compressible arms through the run driver (the default physics, FV/DG water) ──────
const ST_SOUNDING = "@scythe/benchmarks/reference_data/o01_rainfall/dunion_MT_hum90.ref"

function st_toml(name, outdir, geom)
    eqs, grid, bc, bubble, water = if geom == "XZ"
        ("moist_compressible_XZ",
         "geometry = \"RiRk\"\nboundaries = [0.0, 32.0e3]\nnum_cells = [8]\n",
         "periodic", "xc = 16.0e3\nxr = 8.0e3\n", "auto")
    elseif geom == "RRR"
        # a periodic slab: 8 x 3 cells
        ("moist_compressible_RRR",
         "geometry = \"RRR\"\nboundaries = [0.0, 32.0e3]\nnum_cells = [8]\n" *
         "boundaries_j = [0.0, 12.0e3]\nnum_cells_j = [3]\n",
         "periodic", "xc = 16.0e3\nyc = 6.0e3\nxr = 8.0e3\n", "auto")
    else
        # the ring-wise FV/DG condensate is opt-in on RLR: asked for, so its windows move too
        ("moist_compressible_RLR",
         "geometry = \"RLR\"\nboundaries = [0.0, 24.0e3]\nnum_cells = [6]\n",
         "walls", "xc = 0.0\nxr = 8.0e3\n", "dg_condensate")
    end
    return """
    [run]
    name             = "$name"
    equation_set     = "$eqs"
    integration_time = 10.0
    segment_length   = 0.0

    [output]
    dir      = "$outdir"
    interval = 10.0
    formats  = ["csv"]
    sidecars = false

    [grid]
    $(grid)z_top = 4000.0
    num_cells_k = 8

    [boundary_conditions]
    lateral = "$bc"

    [timestep]
    ts = 0.5

    [reference_state]
    sounding = "$ST_SOUNDING"

    [initial_conditions]
    method = "temperature_bubble"

    [initial_conditions.temperature_bubble]
    $(bubble)zc = 500.0
    zr = 1000.0
    dT_max = 3.0

    [environment]
    f_latitude = 15.0
    sst        = 302.65

    [physics.radiation]
    scheme = "none"

    [numerics]
    water_transport = "$water"
    """
end

# One arm through the run driver on `wids`; the loop master's final patch and the final CSV.
function st_run(tmp, name, geom, wids, transport)
    out = joinpath(tmp, name)
    p = joinpath(tmp, "$(name).toml")
    write(p, st_toml(name, out, geom))
    cfg = load_config(p)
    plan = Scythe.segment_plan(cfg)
    mkpath(out)
    model1 = build_model(cfg; segment = merge(plan[1],
        (initial_conditions = Scythe.initial_ics_paths(cfg, out, 1),)))
    redirect_stdout(devnull) do
        initialize_case!(cfg, model1)
    end
    t = @elapsed Scythe._run_segment(cfg, 1, ExecutionEnv();
        integrate = m -> integrate_model(m; workerids = wids, spectral_transport = transport))
    println("spectral transport $(name) ($(geom), $(transport)): $(round(t; digits = 1)) s")
    seg = joinpath(out, "seg_01")
    log = read(joinpath(seg, "scythe_out.log"), String)
    return (spectral = Scythe.get_val_from(wids[1], :(patch.spectral)),
            physical = Scythe.get_val_from(wids[1], :(patch.physical)),
            csv = read(joinpath(seg, "10.0_physical.csv")), log = log)
end


# ── B2: a tile's window of the patch A-coefficients, against Springsteel's own 3-arg solve ──
# `tile_window_rows(patch, tile)` must name exactly the rows the 3-arg
# `splineTransform!(B, patch, tile)` copies into the tile, and the lean transport's one patch
# solve (`splineTransform!(B, patch, patch)`) must give those rows bitwise.
function st_window_check(gp, n)
    patch = createGrid(gp)
    tiles = calcTileSizes(patch, n)
    nr, nc = size(patch.spectral)
    B = Scythe.xt_local_shared(nr, nc)
    B .= sin.(1.0:nr) .* cos.((1.0:nc)')     # an arbitrary, deterministic B-array
    master = createGrid(gp)
    Springsteel.splineTransform!(B, master, master)
    ok = true
    for tile in tiles
        rep = createGrid(gp)
        fill!(tile.spectral, NaN)
        Springsteel.splineTransform!(B, rep, tile)
        pr, tr = Scythe.tile_window_rows(master, tile)
        ok &= allunique(tr) && length(pr) == length(tr)
        ok &= tile.spectral[tr, :] == master.spectral[pr, :]
        ok &= all(isnan, tile.spectral[setdiff(axes(tile.spectral, 1), tr), :])
    end
    return ok
end

function st_gridparams(geom)
    geom == "R" && return st_advection_model(mktempdir()).grid_params
    if geom == "RL"
        return GridParameters(geometry = "RL", num_cells = 12, iMin = 0.0, iMax = 60.0e3,
                              BCL = Dict("default" => DirichletBC()),
                              BCR = Dict("default" => NaturalBC()),
                              vars = Dict("u" => 1, "v" => 2))
    end
    tmp = mktempdir()
    p = joinpath(tmp, "g.toml")
    write(p, st_toml("g", joinpath(tmp, "out"), geom))
    return build_model(load_config(p)).grid_params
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

        @testset "tile window rows == Springsteel's 3-arg copy ($(geom), $(n) tiles)" for
                (geom, n) in (("R", 3), ("RL", 3), ("XZ", 2), ("RRR", 2), ("RLR", 2))
            @test st_window_check(st_gridparams(geom), n)
        end
        @test Scythe.tile_window_rows(createGrid(st_gridparams("XZ")),
                                      createGrid(st_gridparams("XZ"))) !== nothing

        # B1: the reference transport (each worker's own B-array, merged on the loop master,
        # the merged array shipped back and solved by every worker) is the shared transport
        # bitwise, for the same tiling: periodic RiRk (XZ), a periodic RRR slab, RLR (ragged
        # rings, ring-wise FV/DG water)
        # B2: the lean transport (the loop master solves the patch once and sends each worker
        # its tile's window) is the reference transport, and so the shared one, bitwise
        @testset "reference and lean transports == shared ($(geom))" for geom in ("XZ", "RRR", "RLR")
            tmp = mktempdir()
            wids = added[1:2]
            sh = st_run(tmp, "sh_$(geom)", geom, wids, :auto)
            rf = st_run(tmp, "rf_$(geom)", geom, wids, :remote_reference)
            ln = st_run(tmp, "ln_$(geom)", geom, wids, :remote)
            @test occursin("remote, reference", rf.log)
            @test occursin("remote, lean", ln.log)
            # the FV/DG water windows moved (every arm carries FV/DG condensate)
            @test occursin(r"MiB distributed, [0-9.]+ MiB FV water", ln.log) &&
                  !occursin(" 0.0 MiB FV water", ln.log)
            @test all(isfinite, sh.spectral)
            @test rf.spectral == sh.spectral
            @test rf.physical == sh.physical
            @test rf.csv == sh.csv
            @test ln.spectral == rf.spectral
            @test ln.physical == rf.physical
            @test ln.csv == sh.csv
            if geom == "XZ"
                # the lean transport's fallback test: a reference-offset bound (here a
                # positivity bound declared on rho_d, never zero) is seen on the worker
                w1 = wids[1]
                @test !Scythe.get_val_from(w1, :(Scythe.reference_offset_bound_active(
                    mtile.ref_state, model)))
                @test Scythe.get_val_from(w1, :(Scythe.reference_offset_bound_active(
                    mtile.ref_state, (grid_params = (positivity = Dict("rho_d" => Dict(:i => 0.0)),
                                                     vars = Dict("rho_d" => 1)),))))
            end
        end
    finally
        rmprocs(added)
    end
end
