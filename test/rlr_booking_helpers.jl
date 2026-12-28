# test/rlr_booking_helpers.jl -- fixtures shared by test_nest_interface_bookings_rlr.jl and
# test_vapor_refit_rlr.jl: small nested RLR (or axisymmetric) runs through the driver and their census
# budgets. Not a test file.

using CSV
using DataFrames

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")

const NBR_TOL = (dry = 1.5e-10, water = 1.5e-10, energy = 3.0e-10)      # measured 5.2e-11, 4.9e-11, 9.0e-11
const NBR_ON = ["numerics.nest_interface_bookings=conservative"]
const NBR_LAYOUTS = Dict(
    "pair" => ["grid.boundaries=[0.0,40.0e3,120.0e3]", "grid.num_cells=[8,8]"],
    "chain" => ["grid.boundaries=[0.0,40.0e3,120.0e3,280.0e3]", "grid.num_cells=[8,8,8]"],
    "capped" => ["grid.boundaries=[0.0,40.0e3,120.0e3]", "grid.num_cells=[8,8]", "grid.max_ring_points=32"],
    "coarse inside" => ["grid.boundaries=[0.0,80.0e3,120.0e3]", "grid.num_cells=[8,8]"])

function nbr_cfg(root, layout; T = 10.0, seg = 0.0, geom = "RLR", extra = String[])
    load_config(NPS_TC; set = vcat(["output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$((seg > 0 ? seg : T) / 2)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.z_top=15000.0", "grid.num_cells_k=10", "physics.radiation.scheme=none",
        "physics.microphysics.ice=none", "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "physics.horizontal_mixing.water=false", "timestep.ts=0.5", "grid.geometry=$geom",
        "run.equation_set=moist_compressible_" * (geom == "RLR" ? "RLR" : "axisym"),
        "numerics.water_transport=dg_condensate", "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3", "numerics.vapor_refit=full"], NBR_LAYOUTS[layout], extra))
end

# condensate and a wind astride the first junction: off-axis blobs and steering, or (sym) a ring and a
# radial pulse
function nbr_seed!(paths, x0; sym, geom)
    for path in paths
        df = CSV.read(path, DataFrame)
        for g in 1:nrow(df)
            r, z = df.r[g], df.z[g]; l = geom == "RLR" ? df.l[g] : 0.0
            d2 = sym ? ((r - x0) / 1.0e4)^2 : ((r * cos(l) - x0 * cos(0.7))^2 + (r * sin(l) - x0 * sin(0.7))^2) / 1.0e8
            w = 1.0e-3 * exp(-d2); T = 300.0 - 0.0065z
            rc = w * exp(-((z - 2.0e3) / 1.0e3)^2); rr = w * exp(-((z - 3.0e3) / 1.2e3)^2)
            df.rho_c[g] += rc; df.rho_r[g] += rr
            df.E_t[g] += (rc + rr) * (Scythe.Cpv * T - Scythe.L_v(T) + 9.81z)
            if sym
                df.u[g] -= 10.0 * exp(-d2) * cos(pi * z / 15.0e3)
            else
                df.u[g] += 10.0 * cos(l - 0.7); df.v[g] -= 10.0 * sin(l - 0.7)
            end
        end
        CSV.write(path, df)
    end
end

function nbr_run(root, layout; wpp, transport = :auto, geom = "RLR", sym = false, tweak! = paths -> nothing, kwargs...)
    cfg = nbr_cfg(root, layout; geom, kwargs...)
    n = length(cfg.grid.num_cells); plan = Scythe.segment_plan(cfg); mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg1)), devnull)
    nbr_seed!(seg1.initial_conditions, cfg.grid.boundaries[2]; sym, geom)
    tweak!(seg1.initial_conditions)
    for s in plan
        Scythe._run_segment(cfg, s.index, ExecutionEnv(workers_per_patch = wpp, worker_threads = 1);
                            integrate = m -> integrate_nested_model(m; spectral_transport = transport))
    end
    gm = [workers()[1+sum(wpp[1:(i-1)]; init = 0)] for i in 1:n]
    dirs = [[joinpath(root, "seg_" * lpad(s, 2, '0'), "nest$(i)") for i in 1:n] for s in eachindex(plan)]
    return (; spectral = [Scythe.get_val_from(g, :(patch.spectral)) for g in gm],
            physical = [Scythe.get_val_from(g, :(patch.physical)) for g in gm],
            points = [Scythe.get_val_from(g, :(getGridpoints(patch))) for g in gm],
            vars = build_model(cfg).base.grid_params.vars, dirs)
end

# the largest interval budget of each census row, relative to the row's integral
function nbr_rows(dirs, lab)
    c = Scythe.read_census(dirs)
    w(b, I) = maximum(abs.(b[2:end] ./ I[2:end]))
    r = (dry = w(c.rho_d_budget, c.rho_d_int), water = w(c.rho_w_budget, c.rho_w_int), energy = w(c.E_budget, c.E_int))
    println("  RLR bookings, $(lab): worst interval dry $(r.dry), water $(r.water), energy $(r.energy)")
    return r
end
