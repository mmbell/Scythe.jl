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
    # "XZlim", "RRRlim": the limited refit of the vapor slot (it acts on the loop master's merged B)
    # "XZsub", ...: the DG sub-cell limiter (the blend is formed on each tile from its halo)
    refit = endswith(geom, "lim") ? "limited" : "full"
    # "XZfv", "RRRwfv": the FV condensate; "XZmood": DG with the a priori element flags
    fv = endswith(geom, "fv")
    limiter = endswith(geom, "mood") ? "mood" : endswith(geom, "sub") ? "subcell" : "mood_outflow"
    geom = replace(geom, "lim" => "", "fv" => "", "mood" => "", "sub" => "")
    eqs, grid, bc, bubble, water = if geom == "XZ"
        ("moist_compressible_XZ",
         "geometry = \"RiRk\"\nboundaries = [0.0, 32.0e3]\nnum_cells = [8]\n",
         "periodic", "xc = 16.0e3\nxr = 8.0e3\n", "auto")
    elseif geom == "AX"
        ("moist_compressible_axisym",
         "geometry = \"RiRk\"\nboundaries = [0.0, 32.0e3]\nnum_cells = [8]\n",
         "walls", "xc = 0.0\nxr = 20.0e3\n", "auto")
    elseif geom == "RRR"
        # a periodic slab: 8 x 3 cells
        ("moist_compressible_RRR",
         "geometry = \"RRR\"\nboundaries = [0.0, 32.0e3]\nnum_cells = [8]\n" *
         "boundaries_j = [0.0, 12.0e3]\nnum_cells_j = [3]\n",
         "periodic", "xc = 16.0e3\nyc = 6.0e3\nxr = 8.0e3\n", "auto")
    elseif geom == "RRRw"
        # the walled box (owb3d's lateral condition), the transport in two fixed sub-steps
        ("moist_compressible_RRR",
         "geometry = \"RRR\"\nboundaries = [0.0, 32.0e3]\nnum_cells = [8]\n" *
         "boundaries_j = [0.0, 12.0e3]\nnum_cells_j = [3]\n",
         "walls", "xc = 16.0e3\nyc = 6.0e3\nxr = 8.0e3\n", "auto\"\nwt_substeps = 2\n#")
    else
        # the ring-wise DG condensate (the default there too), named, so its windows move too
        ("moist_compressible_RLR",
         "geometry = \"RLR\"\nboundaries = [0.0, 24.0e3]\nnum_cells = [6]\n",
         "walls", "xc = 0.0\nxr = 8.0e3\n", "dg_condensate")
    end
    fv && (water = replace(water, "auto" => "fv_condensate"))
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
    vapor_refit = "$refit"
    water_transport = "$water"

    [extra.options]
    dg_limiter = "$limiter"
    """
end

# Cloud, rain and ice across the tile interfaces, and a flow through them, added to the case's
# ics.csv: over the few seconds of these runs the bubble alone makes no condensate, and a transport
# of zeros compares equal whatever the halo carries. E_t is raised by the condensate's energy at a
# rough T(z), as in test_bitwise_restart.jl.
function st_seed!(path::String, model)
    TH = Springsteel.Thermodynamics
    df = Scythe.CSV.read(path, Scythe.DataFrame)
    V = model.grid_params.vars
    nm(role) = first(k for (k, v) in V if v == Scythe.mc_slot(V, role))
    o, pp = model.options, model.physical_params
    cslot(rho) = Scythe.condensate_slot(rho, 0.0, Scythe.condensate_transform_mode(o), get(pp, :condensate_mu, 1.0e-7))
    rslot(rho) = Scythe.condensate_slot(rho, 0.0, Scythe.rain_transform_mode(o), get(pp, :rain_mu, 1.0e-7))
    L = model.grid_params.iMax
    for g in 1:size(df, 1)
        x = df[g, "r"]; z = df[g, "z"]; T = 300.0 - 0.0065 * z
        rc = 1.0e-3 * exp(-((z - 1500.0) / 600.0)^2) * (1 + 0.5 * sin(6pi * x / L))
        rr = 1.0e-3 * exp(-((z - 1800.0) / 700.0)^2) * (1 + 0.8 * cos(10pi * x / L + 0.4))
        df[g, nm("rho_c")] += cslot(rc); df[g, nm("rho_r")] += rslot(rr)
        e = (rc + rr) * (TH.Cpv * T - TH.L_v(T) + TH.gravity * z)
        haskey(V, "n_r") && (df[g, "n_r"] += rr / 1.0e-7)
        if haskey(V, "rho_i1")
            qi = 3.0e-4 * exp(-((z - 3000.0) / 500.0)^2) * (1 + 0.6 * sin(8pi * x / L))
            vi = Scythe._ice_nucleation_volume(qi, qi / 1.0e-10)
            df[g, "rho_i1"] += qi; df[g, "n_i1"] += qi / 1.0e-10
            df[g, "a_i1"] += vi; df[g, "c_i1"] += vi
            e += qi * (TH.Cpv * T - Scythe.L_s(T) + TH.gravity * z)
        end
        df[g, "E_t"] += e
        df[g, "u"] += 5.0 * sin(pi * x / L)^2
    end
    Scythe.CSV.write(path, df)
    return nothing
end

# One arm through the run driver on `wids`; the loop master's final patch and the final CSV.
function st_run(tmp, name, geom, wids, transport; cells = 8)
    out = joinpath(tmp, name)
    p = joinpath(tmp, "$(name).toml")
    write(p, replace(st_toml(name, out, geom), "num_cells = [8]" => "num_cells = [$(cells)]"))
    cfg = load_config(p)
    plan = Scythe.segment_plan(cfg)
    mkpath(out)
    model1 = build_model(cfg; segment = merge(plan[1],
        (initial_conditions = Scythe.initial_ics_paths(cfg, out, 1),)))
    redirect_stdout(devnull) do
        initialize_case!(cfg, model1)
    end
    st_seed!(joinpath(out, "ics.csv"), model1)
    t = @elapsed Scythe._run_segment(cfg, 1, ExecutionEnv();
        integrate = m -> integrate_model(m; workerids = wids, spectral_transport = transport))
    println("spectral transport $(name) ($(geom), $(transport)): $(round(t; digits = 1)) s")
    seg = joinpath(out, "seg_01")
    log = read(joinpath(seg, "scythe_out.log"), String)
    return (spectral = Scythe.get_val_from(wids[1], :(patch.spectral)),
            physical = Scythe.get_val_from(wids[1], :(patch.physical)),
            csv = read(joinpath(seg, "10.0_physical.csv")), log = log)
end

# ── The halo of the tile-local water: what is not sent is not read (tile_halo_poison.jl) ───
# The halo bytes of one step summed over the workers, counted here from what the step reads: per
# side of a tile that no wall cuts, per moment and field, sub-columns x rows x levels. `nsub`
# sub-steps have 3 nsub - 1 stage exchanges.
function st_halo_bytes(w1, nsides, nsub)
    q = Scythe.get_val_from(w1, :(let fp = fvw_tile.fp
        (; dg = fp.work.reconstruction === :dg, sub = fp.work.dg_limiter === :subcell, fams = [f.moments for f in fp.work.families], wcol = fp.wcol,
           ny = fp.work.grid.ny, kD = fp.kDim, box = fp.work.grid.threeD)
    end))
    lead, mass = q.dg ? (6, 9) : (2, 3)
    nl = length(q.fams); no = sum(length, q.fams) - nl
    # fall speeds: 1 wide, a family's non-lead moments; under :subcell 2 wide, every moment (1 for a lone lead)
    falls = q.dg && q.sub ? sum(Int[length(f) > 1 ? 2 : 1 for f in q.fams for m in f if q.wcol[m] > 0]) :
                    length(unique(q.wcol[m] for f in q.fams for m in f[2:end] if q.wcol[m] > 0))
    moments = lead * nl + 2 * no
    inputs = moments + falls + 4 * mass + (q.box ? 2 * lead : 0)        # + rho_d, u (both times), v
    return 8 * q.kD * q.ny * nsides * (inputs + (3 * nsub - 1) * moments)
end

# One case (default XZ) as two segments of 5 s (an output, so a census gather, every 2.5 s): each
# segment's restart state of the loop master, and its log.
function st_chain(tmp, name, wids, transport; geom = "XZ")
    out = joinpath(tmp, name)
    p = joinpath(tmp, "$(name).toml")
    write(p, st_toml(name, out, geom))
    cfg = load_config(p; set = ["run.segment_length=5.0", "output.interval=2.5",
                                "output.restart_interval=5.0"])
    plan = Scythe.segment_plan(cfg)
    mkpath(out)
    model1 = build_model(cfg; segment = merge(plan[1],
        (initial_conditions = Scythe.initial_ics_paths(cfg, out, 1),)))
    redirect_stdout(devnull) do
        initialize_case!(cfg, model1)
    end
    st_seed!(joinpath(out, "ics.csv"), model1)
    for s in plan
        Scythe._run_segment(cfg, s.index, ExecutionEnv();
            integrate = m -> integrate_model(m; workerids = wids, spectral_transport = transport))
    end
    segs = [joinpath(out, Scythe.segment_dirname(s.index)) for s in plan]
    # when each final checkpoint and the restart state beside it were written
    ck = [Scythe.checkpoint_path(d, s.integration_time) for (d, s) in zip(segs, plan)]
    return (written = [(mtime(c), mtime(Scythe.restart_state_path(c))) for c in ck],
            masters = [Scythe.restart_state_load(Scythe.restart_state_path(
                           Scythe.checkpoint_path(d, s.integration_time)))["master"]
                       for (d, s) in zip(segs, plan)],
            logs = [read(joinpath(d, "scythe_out.log"), String) for d in segs])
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

# ── B3: nested patches, the parent tiled over two workers ───────────────────────────────────
# The tiny 2-patch nests of the interface studies (test_nest_condensate_register.jl): x-z and
# axisymmetric, DG condensate through the nest register.
const ST_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const ST_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
function st_nest_cfg(root, case)
    common = ["output.dir=$root", "run.integration_time=10.0", "run.segment_length=0.0",
              "output.interval=10.0", "output.restart_interval=10.0",
              "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
              "grid.z_top=15000.0", "grid.num_cells_k=10",
              "physics.radiation.scheme=none", "physics.microphysics.ice=none",
              "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
              "numerics.water_transport=dg_condensate", "timestep.ts=0.5",
              "numerics.vapor_refit=full"]      # the TC case ships "limited": its own arm, below
    # "axisymlim": the limited vapor refit, with the interface bookings that carry its border flux
    endswith(case, "lim") && append!(common, ["numerics.vapor_refit=limited",
        "numerics.nest_interface_bookings=conservative", "numerics.nest_border_relax=0.9"])
    return case == "XZ" ?
        load_config(ST_OWB; set = vcat(common, ["initial_conditions.temperature_bubble.xc=30.0e3",
                                                "initial_conditions.temperature_bubble.xr=10.0e3"])) :
        load_config(ST_TC; set = vcat(common, ["initial_conditions.balanced_vortex.r_m=20.0e3",
                                               "initial_conditions.balanced_vortex.r_0=70.0e3"]))
end

# One nested arm on every current worker ([2, 1]); each group master's final patch.
function st_nest_run(tmp, name, case, transport)
    root = joinpath(tmp, name)
    cfg = st_nest_cfg(root, case)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
    redirect_stdout(devnull) do
        initialize_case!(cfg, build_model(cfg; segment = seg1))
    end
    exec = ExecutionEnv(workers_per_patch = [2, 1], worker_threads = 1)
    t = @elapsed Scythe._run_segment(cfg, 1, exec;
        integrate = m -> integrate_nested_model(m; spectral_transport = transport))
    println("spectral transport nest $(name) ($(case), $(transport)): $(round(t; digits = 1)) s")
    ws = workers()
    gm = [ws[1], ws[3]]
    logs = [read(joinpath(root, "seg_01", "nest$(i)", "scythe_out.log"), String) for i in 1:2]
    return (spectral = [Scythe.get_val_from(g, :(patch.spectral)) for g in gm],
            physical = [Scythe.get_val_from(g, :(patch.physical)) for g in gm], logs = logs)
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
        @testset "reference and lean transports == shared ($(geom))" for
                geom in ("XZ", "RRR", "RRRw", "RLR", "XZlim", "RRRlim", "XZfv", "XZmood", "AX", "RRRwfv",
                         "XZsub", "RRRsub", "RRRwsub", "RLRsub")
            tmp = mktempdir()
            wids = added[1:2]
            sh = st_run(tmp, "sh_$(geom)", geom, wids, :auto)
            rf = st_run(tmp, "rf_$(geom)", geom, wids, :remote_reference)
            ln = st_run(tmp, "ln_$(geom)", geom, wids, :remote)
            if !startswith(geom, "RLR")
                # the traffic: 20 steps, two tiles, a halo on the sides no wall cuts; and the log
                # line counts these bytes (with the fallback flags)
                byt = [Scythe.get_val_from(w, :((fvw_tile.bytes, fvw_tile.fbytes))) for w in wids]
                per = startswith(geom, "XZ") || geom in ("RRR", "RRRlim", "RRRsub")
                @test sum(first, byt) == 20 * st_halo_bytes(wids[1], per ? 4 : 2, startswith(geom, "RRRw") ? 2 : 1)
                @test occursin("per step $(round(sum(sum, byt) / 20 / 2^20; digits = 2)) MiB of halos", ln.log)
            end
            @test occursin("remote, reference", rf.log)
            @test occursin("remote, lean", ln.log)
            # C1: the FV/DG condensate runs as tiles on the tensor grids; RLR's ring-wise
            # transport stays on the loop master
            if startswith(geom, "RLR")
                @test occursin("FV water: on the loop master (the RLR ring-wise", ln.log)
            else
                @test occursin("FV water: tile-local", ln.log) && occursin("FV water: tile-local", rf.log)
                @test occursin("FV water tiles:", ln.log)
            end
            # the FV census lines, every number but the transport's wall time, as the shared run's
            st_census(log) = [replace(l, r"transport [0-9.]+ s on [0-9]+ thread\(s\) of process [0-9]+" => "")
                              for l in split(log, '\n') if startswith(l, "Scythe: FV water:")]
            @test !isempty(st_census(sh.log))
            @test occursin("DG (subcell)", last(st_census(ln.log))) == endswith(geom, "sub")
            @test st_census(ln.log) == st_census(sh.log)
            @test st_census(rf.log) == st_census(sh.log)
            # the FV/DG water windows moved (every arm carries FV/DG condensate)
            @test occursin(r"MiB distributed, [0-9.]+ MiB FV water", ln.log)
            @test all(isfinite, sh.spectral)
            @test rf.spectral == sh.spectral
            @test rf.physical == sh.physical
            @test rf.csv == sh.csv
            @test ln.spectral == rf.spectral
            @test ln.physical == rf.physical
            @test ln.csv == sh.csv
            @test occursin("vapor_refit: limited", ln.log) == endswith(geom, "lim")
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

        # What the halo does not carry is not read: with it overwritten by wrong values after every
        # pull the run is the shared one, bitwise; with the moments' halo wrong it is not
        @testset "values outside the halo widths are not read ($(geom))" for geom in ("XZ", "RRRw", "RRRwfv")
            tmp = mktempdir()
            wids = added[1:2]
            for w in wids
                Scythe.get_val_from(w, :(isdefined(Main, :ST_POISON))) || remotecall_fetch(Core.eval, w, Main, :(include($(joinpath(@__DIR__, "tile_halo_poison.jl")))))
            end
            poison!(mode) = foreach(w -> remotecall_fetch(Core.eval, w, Main, :(ST_POISON[] = $(QuoteNode(mode)); global st_poison_count = 0; nothing)), wids)
            try
                sh = st_run(tmp, "ps_$(geom)", geom, wids, :auto)
                poison!(:unsent)
                un = st_run(tmp, "pu_$(geom)", geom, wids, :remote)
                @test all(w -> Scythe.get_val_from(w, :st_poison_count) > 0, wids)
                @test un.spectral == sh.spectral && un.physical == sh.physical && un.csv == sh.csv
                poison!(:control)
                ct = st_run(tmp, "pc_$(geom)", geom, wids, :remote)
                @test ct.physical != sh.physical && ct.spectral != sh.spectral
            finally
                poison!(:off)
            end
        end

        # one tile (its own neighbour on the periodic slice) and three
        @testset "remote == shared on $(n) tile(s) ($(geom))" for (n, geom) in ((1, "XZ"), (1, "RRRw"), (3, "XZ"), (3, "RRRwfv"))
            tmp = mktempdir()
            sh = st_run(tmp, "sh$(n)", geom, added[1:n], :auto; cells = 12)
            ln = st_run(tmp, "ln$(n)", geom, added[1:n], :remote; cells = 12)
            @test occursin("FV water: tile-local on $(n) workers", ln.log)
            @test ln.spectral == sh.spectral && ln.physical == sh.physical && ln.csv == sh.csv
        end

        # The restart state of a two-segment chain, the DG fallback census (cumulative over the
        # chain) included: the tile-local transport's is the shared one's, bitwise
        @testset "restart chain: remote == shared, the DG census included" begin
            tmp = mktempdir()
            wids = added[1:2]
            sh = st_chain(tmp, "sh_chain", wids, :auto)
            ln = st_chain(tmp, "ln_chain", wids, :remote)
            @test occursin("FV water: tile-local", ln.logs[2])
            for k in 1:2
                a = sh.masters[k]; b = ln.masters[k]
                @test keys(a) == keys(b)
                @test isempty([n for n in keys(a) if haskey(b, n) && !isequal(a[n], b[n])])
            end
            # the last step's checkpoint, written before its restart state, is not written again
            # by finalize_model
            @test all(((c, st),) -> 0 < c <= st, vcat(sh.written, ln.written))
            cells(r, k) = r.masters[k]["fvw.work.dg_cells"]
            @test sum(cells(sh, 1)) > 0
            @test cells(ln, 2) == cells(sh, 2) == 2 .* cells(sh, 1)
            @test ln.masters[2]["fvw.work.dg_fallback"] == sh.masters[2]["fvw.work.dg_fallback"]
        end

        # B3: a nested run whose parent patch is tiled over two workers: the remote transports
        # (lean and reference) are the shared one, bitwise, on both patches
        @testset "nested [2, 1]: remote == shared ($(case))" for case in ("XZ", "axisym", "axisymlim")
            tmp = mktempdir()
            sh = st_nest_run(tmp, "sh_$(case)", case, :auto)
            ln = st_nest_run(tmp, "ln_$(case)", case, :remote)
            rf = st_nest_run(tmp, "rf_$(case)", case, :remote_reference)
            @test occursin("remote, lean", ln.logs[1]) && occursin("remote, reference", rf.logs[1])
            @test occursin("nest step timing", ln.logs[1])
            @test all(isfinite, sh.spectral[1]) && all(isfinite, sh.spectral[2])
            for i in 1:2
                @test ln.spectral[i] == sh.spectral[i]
                @test ln.physical[i] == sh.physical[i]
                @test rf.spectral[i] == sh.spectral[i]
            end
        end
    finally
        rmprocs(added)
    end
end

# The workers' thread count does not change a bit: the transport's grid stages, the patch solve, the
# tile fit, the tile transform and the columns split independent work over the threads, and no sum
# is split. Two segments with a restart between, the loop master's restart state after each (the
# carried water, the spectral state and the censuses), on a remote, a shared and a one-worker run;
# and a nest.
@testset "the same run on any number of threads" begin
    arms = [("RRRwsub", 2, :remote), ("RRR", 2, :remote), ("RRR", 2, :auto), ("RRRw", 1, :remote),
            ("AX", 2, :remote), ("XZlim", 2, :auto), ("RLR", 2, :auto), ("RLR", 2, :remote)]
    runs = map((1, 3)) do nth
        added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=$(nth)"])
        try
            foreach(w -> remotecall_fetch(Core.eval, w, Main, :(using Springsteel, Scythe)), added)
            tmp = mktempdir()
            @test all(w -> remotecall_fetch(Threads.nthreads, w) == nth, added)
            ch = [st_chain(tmp, "t$(nth)_$(i)", added[1:n], tr; geom).masters for (i, (geom, n, tr)) in enumerate(arms)]
            (; ch, nest = st_nest_run(tmp, "nest$(nth)", "axisymlim", :auto))
        finally
            rmprocs(added)
        end
    end
    a, b = runs
    @testset "$(geom), $(n) worker(s), $(tr)" for (i, (geom, n, tr)) in enumerate(arms), k in 1:2
        x, y = a.ch[i][k], b.ch[i][k]
        @test keys(x) == keys(y)
        @test isempty([q for q in keys(x) if haskey(y, q) && !isequal(x[q], y[q])])
        @test sum(x["fvw.work.dg_cells"]) > 0
    end
    @testset "nest, patch $(i)" for i in 1:2
        @test isequal(a.nest.spectral[i], b.nest.spectral[i]) && isequal(a.nest.physical[i], b.nest.physical[i])
    end
end
