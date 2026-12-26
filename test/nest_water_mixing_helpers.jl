# test/nest_water_mixing_helpers.jl -- fixtures shared by test_nest_water_mixing.jl and
# test_nest_bookings_water_mixing.jl: tiny x-z and axisymmetric 2-patch nests with horizontal water mixing,
# cloud seeded over the interface, and the mixing books of the census line. Not a test file.

using Test
using Scythe
using Springsteel
using Distributed

const NWM_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const NWM_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const NWM_SMAG = ["physics.horizontal_mixing.scheme=smagorinsky", "physics.horizontal_mixing.water=true"]
const NWM_CONST = ["physics.horizontal_mixing.scheme=constant", "physics.horizontal_mixing.K=2000.0",
                   "physics.horizontal_mixing.water=true"]

# the tiny 2-patch nests of test_nest_condensate_register.jl
function nwm_cfg(case, root, T; seg = 0.0, out = T / 2, extra = String[], wt = "dg_condensate")
    common = ["output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
              "output.interval=$(out)", "output.restart_interval=$(seg > 0 ? seg : T)",
              "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
              "grid.z_top=15000.0", "grid.num_cells_k=10",
              "physics.radiation.scheme=none", "physics.microphysics.ice=none",
              "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
              "numerics.water_transport=$wt", "timestep.ts=0.5"]
    ic = case === :xz ? ["initial_conditions.temperature_bubble.xc=36.0e3",
                         "initial_conditions.temperature_bubble.xr=12.0e3"] :
                        ["initial_conditions.balanced_vortex.r_m=20.0e3",
                         "initial_conditions.balanced_vortex.r_0=70.0e3"]
    return load_config(case === :xz ? NWM_OWB : NWM_TC; set = vcat(common, ic, extra))
end

# Cloud put into the initial condition files over the interface (x = 40 km): a blob centred on the
# child's side at 2.5 km and one on the parent's at 6 km, so the mixing crosses it both ways. The cloud
# comes with its energy in E_t, `(C_pv T_0 - L_v(T_0) + g z) rho_c` (its heat C_l (T - T_0) left out):
# without it the E_t slot of a run that carries the condensate's energy with the condensate starts with
# the cloud's energy, of the opposite sign, and closes at the floor of a slot with a cloud in it.
function nwm_seed_cloud!(paths)
    b(x, z, x0, z0) = (d = hypot((x - x0) / 12.0e3, (z - z0) / 2.0e3); d < 1.0 ? 1.0e-3 * cos(π * d / 2)^2 : 0.0)
    for p in paths
        L = readlines(p); h = split(L[1], ',')
        iz = findfirst(==("z"), h); ic = findfirst(==("rho_c"), h); ie = findfirst(==("E_t"), h)
        open(p, "w") do io
            println(io, L[1])
            for l in L[2:end]
                f = split(l, ',')
                x = parse(Float64, f[1]); z = parse(Float64, f[iz])
                q = b(x, z, 36.0e3, 2.5e3) + b(x, z, 44.0e3, 6.0e3)
                f[ic] = string(parse(Float64, f[ic]) + q)
                f[ie] = string(parse(Float64, f[ie]) + q * (Scythe.CEC_LIQUID + Scythe.gravity * z))
                println(io, join(f, ','))
            end
        end
    end
end

function nwm_run!(cfg; wpp = [1, 1], integrate = integrate_nested_model, cloud = false)
    root = cfg.output.dir
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
    initialize_case!(cfg, build_model(cfg; segment = seg1))
    cloud && nwm_seed_cloud!(seg1.initial_conditions)
    for s in plan
        Scythe._run_segment(cfg, s.index, ExecutionEnv(workers_per_patch = wpp, worker_threads = 1);
                            integrate)
    end
    return root
end

# the mixing books of a patch's last FV census line
function nwm_books(dir)
    line = ""
    for l in eachline(joinpath(dir, "scythe_out.log"))
        occursin("Scythe: FV water:", l) && (line = l)
    end
    m = match(r"mixing (?<r>parent|child) side (?<s>left|right): water sent (?<a>\S+), delivered (?<b>\S+), latest (?<c>\S+) \S+, energy sent (?<ea>\S+), delivered (?<eb>\S+), latest (?<ec>\S+) \S+", line)
    m === nothing && error("no mixing books in $(dir): $(line)")
    f(k) = parse(Float64, m[k])
    return (; role = Symbol(m[:r]), sent = f(:a), delivered = f(:b), latest = f(:c), esent = f(:ea),
            edelivered = f(:eb), elatest = f(:ec),
            tneg = parse(Int, match(r"transport-made negatives (\d+)", line)[1]),
            res = parse(Float64, match(r"max \|res\| (\S+) of the patch water", line)[1]))
end

function nwm_books_close(root; k = 1)
    d = Scythe.segment_patch_dirs(root, k, 2)
    c = nwm_books(d[1]); p = nwm_books(d[2])
    println("  mixing books $(basename(root)): P->C $(p.sent) = $(c.delivered); C->P $(c.sent) = " *
            "$(p.delivered) + $(c.latest); energy P->C $(p.esent) = $(c.edelivered); C->P $(c.esent) = " *
            "$(p.edelivered) + $(c.elatest); max |res| $(c.res), $(p.res)")
    @test c.role === :child && p.role === :parent
    @test c.tneg == 0 && p.tneg == 0
    @test c.res < 1e-13 && p.res < 1e-13
    sc = max(c.sent, p.sent, floatmin()); se = max(abs(c.esent), abs(p.esent), floatmin())
    @test abs(p.sent - c.delivered) <= 1e-12 * sc
    @test abs(c.sent - (p.delivered + c.latest)) <= 1e-12 * sc
    @test abs(p.esent - c.edelivered) <= 1e-12 * se
    @test abs(c.esent - (p.edelivered + c.elatest)) <= 1e-12 * se
    @test c.sent >= 0.0 && p.sent >= 0.0
    return c, p
end
