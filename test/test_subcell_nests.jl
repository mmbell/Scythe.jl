# test_subcell_nests.jl -- `dg_limiter = :subcell`, the default (one continuous factor per sub-cell instead of the
# element flag; test_water_transport_subcell.jl) across the junctions of nested runs: x-z,
# axisymmetric and RLR (2:1, a chain of three, a ring cap), the relaxed child border and the
# conservative interface bookings on. Condensate is seeded astride the junction with a wind across it,
# so the blend acts beside the cut while water crosses it.
#
# Checked: the books of the register (what one patch sent, the other received) and of each patch's
# transport close to rounding, the domain census closes with the transit, no transport-made
# negative; a tiled patch under the remote transport is the shared one bit for bit.

using Test
using Scythe
using Springsteel
using Distributed

isdefined(@__MODULE__, :nbr_run) || include("rlr_booking_helpers.jl")

const SCN = ["extra.options.dg_limiter=subcell"]
const SCN_ON = vcat(SCN, NBR_ON, ["numerics.nest_border_relax=0.9"])

# the last FV census line of a patch: links (sent, delivered, latest message), transport-made
# negatives, the largest per-step residual of the patch's transport, the limiter and its largest share
function scn_books(dir)
    line = last(filter(l -> occursin("Scythe: FV water:", l), readlines(joinpath(dir, "scythe_out.log"))))
    links = [parse.(Float64, (m[1], m[2], m[3])) for m in
             eachmatch(r"side \w+: sent (\S+) \S+, delivered (\S+) \S+, latest message (\S+) \S+", line)]
    roles = [m[1] for m in eachmatch(r"(parent|child) side \w+: sent", line)]
    share = [parse(Float64, m[1]) for m in eachmatch(r"=([0-9.]+)", match(r"cell share ([^;]*)", line)[1])]
    return (; links, roles, tneg = parse(Int, match(r"transport-made negatives (\d+)", line)[1]),
            res = parse(Float64, match(r"max \|res\| (\S+) of the patch water", line)[1]),
            lim = match(r"DG \((\w+)\)", line)[1], share = maximum(share))
end

# every link of a chain from the inside out (patch i the child of patch i + 1)
function scn_check(dirs, lab)
    b = scn_books.(dirs)
    @test all(x -> x.lim == "subcell", b)
    @test all(x -> x.tneg == 0, b)
    @test all(x -> x.res < 1e-13, b)
    @test maximum(x.share for x in b) > 0.0                 # the limiter acted
    for i in 1:(length(b)-1)
        c = b[i].links[findfirst(==("child"), b[i].roles)]; p = b[i+1].links[findfirst(==("parent"), b[i+1].roles)]
        sc = max(c[1], p[1])
        @test sc > 0.0                                       # water crossed
        @test abs(p[1] - c[2]) <= 1e-12 * sc                 # parent -> child: the same window
        @test abs(c[1] - (p[2] + c[3])) <= 1e-12 * sc        # child -> parent: one window in transit
    end
    r = nbr_rows(dirs, lab)
    @test r.dry < NBR_TOL.dry
    @test r.water < NBR_TOL.water
    @test r.energy < NBR_TOL.energy
end

# the x-z pair of the interface studies, seeded like the others (a cloud and rain blob and a wind)
function scn_xz(root; wpp, transport = :auto, extra = String[])
    cfg = load_config(joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml");
        set = vcat(["output.dir=$root", "run.integration_time=10.0", "run.segment_length=0.0",
            "output.interval=5.0", "output.restart_interval=10.0", "grid.boundaries=[0.0,40.0e3,80.0e3]",
            "grid.num_cells=[8,4]", "grid.z_top=15000.0", "grid.num_cells_k=10",
            "initial_conditions.temperature_bubble.xc=30.0e3", "initial_conditions.temperature_bubble.xr=10.0e3",
            "physics.radiation.scheme=none", "physics.microphysics.ice=none", "physics.boundary_layer.scheme=none",
            "physics.surface.fluxes=false", "numerics.water_transport=dg_condensate", "timestep.ts=0.5"], extra))
    mkpath(root); plan = Scythe.segment_plan(cfg)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
    redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg1)), devnull)
    nbr_seed!(seg1.initial_conditions, 40.0e3; sym = true, geom = "XZ")
    Scythe._run_segment(cfg, 1, ExecutionEnv(workers_per_patch = wpp, worker_threads = 1);
                        integrate = m -> integrate_nested_model(m; spectral_transport = transport))
    gm = [workers()[1+sum(wpp[1:(i-1)]; init = 0)] for i in 1:2]
    return (; spectral = [Scythe.get_val_from(g, :(patch.spectral)) for g in gm],
            dirs = [[joinpath(root, "seg_01", "nest$(i)") for i in 1:2]])
end

@testset "the :subcell limiter on nested patches" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        @testset "$(lab)" for (lab, f) in (
                ("x-z", (r, w, t) -> scn_xz(r; wpp = w, transport = t, extra = SCN_ON)),
                ("axisymmetric", (r, w, t) -> nbr_run(r, "pair"; wpp = w, transport = t, geom = "RiRk", sym = true, extra = SCN_ON)),
                ("RLR", (r, w, t) -> nbr_run(r, "pair"; wpp = w, transport = t, extra = SCN_ON)))
            one = f(joinpath(tmp, "$(lab)_11"), [1, 1], :auto)
            scn_check(one.dirs[1], "$(lab), :subcell")
            sh = f(joinpath(tmp, "$(lab)_21s"), [2, 1], :auto)
            rm_ = f(joinpath(tmp, "$(lab)_21r"), [2, 1], :remote)
            @test all(rm_.spectral[i] == sh.spectral[i] for i in 1:2)
            scn_check(rm_.dirs[1], "$(lab), :subcell, child on 2 workers")
            for i in 1:2, v in axes(one.spectral[i], 2)
                sc = max(maximum(maximum(abs, view(x, :, v)) for x in one.spectral), 1e-30)
                @test maximum(abs, view(sh.spectral[i], :, v) .- view(one.spectral[i], :, v)) <= 1e-9 * sc
            end
        end
        @testset "RLR $(lab)" for (lab, layout, extra) in (("chain", "chain", String[]), ("ring cap", "capped", String[]),
                ("sub-cycled child", "pair", ["timestep.ts_per_patch=[0.25,0.5]"]))
            n = length(split(split(NBR_LAYOUTS[layout][2], "=")[2], ","))
            r = nbr_run(joinpath(tmp, replace(lab, " " => "_")), layout; wpp = fill(1, n), extra = vcat(SCN_ON, extra))
            scn_check(r.dirs[1], "RLR $(lab), :subcell")
        end
        @testset "RLR reset border, no bookings: the register closes" begin
            r = nbr_run(joinpath(tmp, "reset"), "pair"; wpp = [1, 1], extra = SCN)
            b = scn_books.(r.dirs[1])
            @test all(x -> x.res < 1e-13 && x.tneg == 0 && x.lim == "subcell", b)
        end
    finally
        rmprocs(added)
    end
end
