# test/nest_post_solve_helpers.jl -- fixtures shared by test_nest_post_solve.jl and
# test_nest_rlr_tiled.jl: small nests of every nest geometry, the driver runs of small x-z,
# axisymmetric and RLR nests, and the ring-amplitude diagnostic of the RLR junction mode.

using Test
using Scythe
using Springsteel
using Distributed
using CSV
using DataFrames

const NPS_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const NPS_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const NPS_CB = Springsteel.CubicBSpline
# getGridpoints columns of the RLR grid
const NPS_R, NPS_L, NPS_Z = 1, 2, 3

# ── 1. unit ──────────────────────────────────────────────────────────────────────────────────

# The 3-patch nests of the unit checks, (models, topo) per geometry: R the 1-D advection nest of
# test_distributed_nesting.jl (fine middle: the child of both coarse patches); RiRk and RLR the
# tc_axisym chain of test_rlr_three_patch_nest.jl and RL a Twoway_PV_mixing chain on the same
# layout (patch 2 the child of 3 and the parent of 1).
function nps_nest(geom; cells = [4, 4, 4])
    if geom == "R"
        gp = GridParameters(geometry = "R", num_cells = 10, iMin = 0.0, iMax = 10.0,
                            BCL = Dict("u" => DirichletBC()), BCR = Dict("u" => NaturalBC()),
                            vars = Dict("u" => 1))
        base = ModelParameters(ts = 0.1, integration_time = 1.0, output_interval = 1.0,
                               equation_set = "LinearAdvection1D", output_dir = mktempdir(),
                               grid_params = gp, physical_params = Dict(:c_0 => 1.0, :K => 0.0))
        return build_nest(NestedModelParameters(boundaries = [-60.0, -20.0, 20.0, 60.0],
            num_cells = [40, 80, 40], ts = [0.1, 0.05, 0.1], workers_per_patch = [1, 1, 1], base = base))
    elseif geom == "RL"
        v = Dict("h" => 1, "u" => 2, "v" => 3)
        gp = SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 5.6e5, num_cells = 10,
            BCL = Dict("h" => NPS_CB.R1T1, "u" => NPS_CB.R1T0, "v" => NPS_CB.R1T0),
            BCR = Dict("h" => NPS_CB.R0, "u" => NPS_CB.R1T0, "v" => NPS_CB.R0), vars = v,
            l_q = Dict{String,Float64}("default" => 2.0), i_weight = :radial)
        base = ModelParameters(ts = 6.0, integration_time = 6.0, output_interval = 6.0,
            equation_set = "Twoway_PV_mixing", output_dir = mktempdir(), grid_params = gp,
            physical_params = Dict(:g => 9.81, :f => 5.0e-5))
        return build_nest(NestedModelParameters(boundaries = [0.0, 8.0e4, 2.4e5, 5.6e5],
            num_cells = cells, ts = [6.0, 6.0, 6.0], workers_per_patch = [1, 1, 1], base = base))
    end
    cfg = load_config(NPS_TC; set = ["output.dir=$(mktempdir())",
        "run.equation_set=" * (geom == "RLR" ? "moist_compressible_RLR" : "moist_compressible_axisym"),
        "grid.geometry=$geom", "grid.boundaries=[0.0,80.0e3,240.0e3,560.0e3]",
        "grid.num_cells=[$(join(cells, ","))]", "grid.z_top=15000.0", "grid.num_cells_k=10",
        "numerics.water_transport=spline", "physics.radiation.scheme=none",
        "numerics.vapor_refit=full"])     # the TC case's "limited" is not built on RLR
    return build_nest(build_model(cfg))
end

"""The patches of `nps_nest(geom)` with a deterministic pseudo-random spectral state and every
child's registry ahat installed from its parents' capped payloads, roots first (the driver's
initial exchange)."""
function nps_chain(geom)
    models, topo = nps_nest(geom)
    n = length(models)
    patches = [createGrid(m.grid_params) for m in models]
    for (i, p) in enumerate(patches)
        m = length(p.spectral)
        p.spectral .= reshape([sin(0.37 * j + 1.3 * i) + 0.1 * cos(0.011 * j * j) for j in 1:m], size(p.spectral))
    end
    done = falses(n)
    while !all(done)
        for i in 1:n
            done[i] && continue
            all(k -> done[topo.interfaces[k].parent], topo.parent_ifaces[i]) || continue
            for k in topo.parent_ifaces[i]
                ni = topo.interfaces[k]
                gridTransform!(patches[ni.parent])
                pay = Scythe.nest_ring_couple_cap!(compute_interface_payload(ni.meta, patches[ni.parent]),
                                                   ni.meta, ni.couple_kmax)
                Springsteel.apply_interface_payload!(ni.meta, patches[i], pay)
            end
            done[i] = true
        end
    end
    return models, topo, patches
end

# every mode spline's radial A (the per-mode payload's input)
nps_modeA(p) = [copy(s.a) for s in p.ibasis.data]

"""The small nests of the driver checks: x-z and axisymmetric (2 patches, DG condensate through
the register; test_spectral_transport.jl's), RLR 2 patches (2:1 at 40 km) and an RLR 3-patch
chain (spline water: nested RLR). `T` s at ts 0.5 s with an output step at `T/2`."""
function nps_cfg(root, case; T = 10.0, extra = String[])
    common = ["output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
              "output.interval=$(T / 2)", "output.restart_interval=$T",
              "grid.z_top=15000.0", "grid.num_cells_k=10",
              "physics.radiation.scheme=none", "physics.microphysics.ice=none",
              "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
              "timestep.ts=0.5"]
    if case == "XZ"
        return load_config(NPS_OWB; set = vcat(common, ["grid.boundaries=[0.0,40.0e3,80.0e3]",
            "grid.num_cells=[8,4]", "numerics.water_transport=dg_condensate",
            "initial_conditions.temperature_bubble.xc=30.0e3",
            "initial_conditions.temperature_bubble.xr=10.0e3"]))
    elseif startswith(case, "axisym")
        case == "axisymbook" && append!(common, ["numerics.vapor_refit=limited",
            "numerics.nest_interface_bookings=conservative", "numerics.nest_border_relax=0.9"])
        return load_config(NPS_TC; set = vcat(common, ["grid.boundaries=[0.0,40.0e3,80.0e3]",
            "grid.num_cells=[8,4]", "numerics.water_transport=dg_condensate",
            "initial_conditions.balanced_vortex.r_m=20.0e3",
            "initial_conditions.balanced_vortex.r_0=70.0e3"]))
    end
    rlr = ["run.equation_set=moist_compressible_RLR", "grid.geometry=RLR",
           "numerics.water_transport=spline", "numerics.vapor_refit=full"]
    lay = case == "RLR" ? ["grid.boundaries=[0.0,40.0e3,120.0e3]", "grid.num_cells=[8,8]"] :
                          ["grid.boundaries=[0.0,80.0e3,240.0e3,560.0e3]", "grid.num_cells=[4,4,4]"]
    return load_config(NPS_TC; set = vcat(common, rlr, lay, extra))
end

"""Seed the RLR initial conditions with u' = A G cos(k λ), v' = A G sin(k λ) at every k of `ks`
(G a Gaussian of 10 km about every junction, decaying to 10 km height), so the coupled
wavenumbers below and above the cap carry content."""
function nps_seed!(paths, junctions, ks; A = 0.5)
    a0 = 0.0
    for path in paths
        df = CSV.read(path, DataFrame)
        G = zeros(nrow(df))
        for rj in junctions
            G .+= A .* exp.(-((df.r .- rj) ./ 1.0e4) .^ 2) .* max.(0.0, 1.0 .- df.z ./ 1.0e4)
        end
        for (n, k) in enumerate(ks)
            df.u .+= G .* cos.(k .* df.l .+ 0.7 * n)
            df.v .+= G .* sin.(k .* df.l .+ 0.7 * n)
        end
        CSV.write(path, df)
        pts = Matrix(df[:, [:r, :l, :z]])
        for rj in junctions, k in ks
            a0 = max(a0, nps_ring_amp(df.u, pts, rj, k))
        end
    end
    return a0
end

"""One nested run of `case` on the current workers (`wpp` workers per patch); the final
patch.spectral of every group master, and the topology."""
function nps_run(root, case; wpp, transport = :auto, ks = Int[], T = 10.0, extra = String[])
    cfg = nps_cfg(root, case; T = T, extra = extra)
    n = length(cfg.grid.num_cells)
    models, topo = build_nest(build_model(cfg))
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    redirect_stdout(devnull) do
        initialize_case!(cfg, build_model(cfg; segment = seg1))
    end
    a0 = isempty(ks) ? 0.0 : nps_seed!(seg1.initial_conditions, cfg.grid.boundaries[2:(end - 1)], ks)
    exec = ExecutionEnv(workers_per_patch = wpp, worker_threads = 1)
    t = @elapsed Scythe._run_segment(cfg, 1, exec;
        integrate = m -> integrate_nested_model(m; spectral_transport = transport))
    println("nest post-solve run $(basename(root)) ($(case), $(wpp), $(transport)): $(round(t; digits = 1)) s")
    ws = workers()
    gm = [ws[1 + sum(wpp[1:(i - 1)]; init = 0)] for i in 1:n]
    logs = [read(joinpath(root, "seg_01", "nest$(i)", "scythe_out.log"), String) for i in 1:n]
    return (spectral = [Scythe.get_val_from(g, :(patch.spectral)) for g in gm],
            physical = [Scythe.get_val_from(g, :(patch.physical)) for g in gm],
            points = [getGridpoints(createGrid(m.grid_params)) for m in models],
            vars = models[1].grid_params.vars, topo = topo, logs = logs, a0 = a0)
end


"Amplitude of wavenumber `k` of `x` sampled at equispaced azimuths `lam` (one ring)."
nps_amp(x, lam, k) = 2 * abs(sum(x .* cis.(-k .* lam))) / length(x)

"""Max over the rings of `pts` within `w` of `rj` of the amplitude of wavenumber `k` of `field`
at the level nearest `z` (test_nest_ring_coupling_cap.jl's `rcc_ring_amp`)."""
function nps_ring_amp(field, pts, rj, k; w = 12.0e3, z = 2000.0)
    zs = unique(pts[:, NPS_Z])
    zl = zs[argmin(abs.(zs .- z))]
    best = 0.0
    for r0 in unique(pts[:, NPS_R])
        abs(r0 - rj) <= w || continue
        rows = findall(q -> pts[q, NPS_Z] == zl && pts[q, NPS_R] == r0, 1:size(pts, 1))
        best = max(best, nps_amp(field[rows], pts[rows, NPS_L], k))
    end
    return best
end
