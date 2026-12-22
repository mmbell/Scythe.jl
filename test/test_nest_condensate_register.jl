# test_nest_condensate_register.jl -- S2/S3 of the nest condensate register: the FV/DG condensate
# across the interfaces of a nested run (src/water_transport_nest.jl, the model side in
# src/water_transport_model.jl and src/nesting.jl).
#
# (1) the configuration: `auto` resolves to dg_condensate on nested slices and cylinders; what the
#     register does not build (nested RLR with horizontal water mixing) falls back / is refused by name
#     (nested RLR itself: test_nest_condensate_register_rlr.jl);
# (2) a tiny axisymmetric nest and a sub-cycled tiny x-z nest run DG through the register: no
#     transport-made negative, and the register's books close -- every content a donor booked out
#     was delivered to the other patch, except the child's last window, still in transit;
# (3) a nested restart (warm) carries the delivery in transit, so the books close across it.

using Test
using Scythe
using Springsteel
using Distributed

const CNR_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const CNR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const CNR_RLR = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")

# the tiny 2-patch nests of the interface studies (test_nest_border_relax.jl), the water transport
# a parameter
cnr_tiny(root, T; wt = "dg_condensate", seg = 0.0, extra = String[], out = T / 2) =
    load_config(CNR_TC; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$(out)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=$wt", "timestep.ts=0.5"], extra))
cnr_xz(root, T; wt = "dg_condensate", extra = String[], out = T / 2) =
    load_config(CNR_OWB; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
        "output.interval=$(out)", "output.restart_interval=$(T)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "initial_conditions.temperature_bubble.xc=30.0e3",
        "initial_conditions.temperature_bubble.xr=10.0e3",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "numerics.water_transport=$wt", "timestep.ts=0.5"], extra))

function cnr_run!(cfg)
    root = cfg.output.dir
    n = length(cfg.grid.num_cells)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    initialize_case!(cfg, build_model(cfg; segment = seg1))
    exec = ExecutionEnv(workers_per_patch = fill(1, n), worker_threads = 1)
    for s in plan
        Scythe._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
    end
    return root
end

# The register clauses of a patch's LAST FV census line: per link (role, side, sent, delivered,
# latest message), the content in transit to it, and the transport-made negatives.
function cnr_books(dir)
    line = ""
    for l in eachline(joinpath(dir, "scythe_out.log"))
        occursin("Scythe: FV water:", l) && (line = l)
    end
    isempty(line) && error("no FV census line in $(dir)")
    links = [(role = Symbol(m[:r]), side = Symbol(m[:s]), sent = parse(Float64, m[:a]),
              delivered = parse(Float64, m[:b]), latest = parse(Float64, m[:c]))
             for m in eachmatch(r"(?<r>parent|child) side (?<s>left|right): sent (?<a>\S+) \S+, delivered (?<b>\S+) \S+, latest message (?<c>\S+) \S+", line)]
    tm = match(r"transport-made negatives (?<n>\d+)", line)
    rm = match(r"max \|res\| (?<r>\S+) of the patch water", line)
    return (; links, tneg = parse(Int, tm[:n]), res = parse(Float64, rm[:r]), line)
end

@testset "nest condensate register (model, S2/S3)" begin

    @testset "(1) configuration: auto on nests, what the register does not build" begin
        tmp = mktempdir()
        for c in (cnr_tiny(tmp, 8.0; wt = "auto"), cnr_xz(tmp, 8.0; wt = "auto"))
            r = Scythe.resolve_water_transport(c)
            @test r.water_transport === :dg_condensate
            @test !r.fallback
        end
        # horizontal water mixing crosses the interface too (test_nest_water_mixing.jl)
        c = cnr_tiny(tmp, 8.0; wt = "auto", extra = ["physics.horizontal_mixing.water=true"])
        r = Scythe.resolve_water_transport(c)
        @test r.water_transport === :dg_condensate && !r.fallback
        @test build_model(cnr_tiny(tmp, 8.0;
            extra = ["physics.horizontal_mixing.water=true"])) isa Scythe.NestedModelParameters
        # nested RLR with horizontal water mixing: refused by name, and auto keeps the spline water
        hm = "physics.horizontal_mixing.water=true"
        rl = load_config(CNR_TC, CNR_RLR; set = ["output.dir=$(tmp)", hm])
        r = Scythe.resolve_water_transport(rl)
        @test r.water_transport === :spline
        @test any(s -> occursin("horizontal water mixing", s), r.reasons)
        @test_throws ErrorException build_model(load_config(CNR_TC, CNR_RLR;
            set = ["output.dir=$(tmp)", hm, "numerics.water_transport=dg_condensate"]))
        # the library refusal list
        o = Dict{Symbol,Any}(:water_transport => :dg_condensate)
        @test isempty(Scythe.nest_fvw_refusals("moist_compressible_axisym", "RiRk", o, Dict{Symbol,Float64}()))
        @test isempty(Scythe.nest_fvw_refusals("moist_compressible_XZ", "RiRk", o, Dict{Symbol,Float64}()))
        @test isempty(Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", o, Dict{Symbol,Float64}()))
        @test !isempty(Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", o, Dict(:Khdiff_water => -1.0)))
        @test isempty(Scythe.nest_fvw_refusals("moist_compressible_axisym", "RiRk", o,
                                               Dict(:Khdiff_water => -1.0)))
        @test isempty(Scythe.nest_fvw_refusals("moist_compressible_axisym", "RiRk",
                                               Dict{Symbol,Any}(), Dict(:Khdiff_water => -1.0)))
    end

    added = addprocs(2; exeflags = "--project=$(Base.active_project())")
    @everywhere added using Springsteel
    @everywhere added using Scythe
    try
        # The register's books of a nest of a child (nest 1) and its parent (nest 2): P->C, what
        # the parent booked out is what the child delivered (same window); C->P, what the child
        # booked out is what the parent delivered plus the child's last window (in transit).
        function books_close(root; k = 1)
            dirs = Scythe.segment_patch_dirs(root, k, 2)
            bc = cnr_books(dirs[1]); bp = cnr_books(dirs[2])
            c = only(bc.links); p = only(bp.links)
            @test c.role === :child && p.role === :parent
            @test bc.tneg == 0 && bp.tneg == 0
            # each patch's transport closes its water through the register every step
            println("  register transport budget $(basename(root)): max |res| child $(bc.res), parent $(bp.res)")
            @test bc.res < 1e-13 && bp.res < 1e-13
            sc = max(abs(c.sent), abs(p.sent), floatmin())
            println("  register books $(basename(root)): P->C sent $(p.sent), delivered $(c.delivered); " *
                    "C->P sent $(c.sent), delivered $(p.delivered) + in transit $(c.latest)")
            @test abs(p.sent - c.delivered) <= 1e-12 * sc
            @test abs(c.sent - (p.delivered + c.latest)) <= 1e-12 * sc
            return bc, bp
        end

        @testset "(2a) tiny axisymmetric nest: DG through the register" begin
            root = cnr_run!(cnr_tiny(mktempdir(), 120.0; out = 60.0))
            bc, bp = books_close(root)
            # the condensate crossed the interface (the books are not trivially zero)
            @test only(bc.links).sent + only(bp.links).sent > 0.0
            # the census rows exist and are finite on both patches
            r = Scythe.read_census(Scythe.segment_patch_dirs(root, 1, 2))
            @test all(isfinite, r.rho_w_budget)
        end

        @testset "(2b) tiny x-z nest, child sub-cycled (n_sub = 2)" begin
            root = cnr_run!(cnr_xz(mktempdir(), 60.0; out = 30.0,
                                   extra = ["timestep.ts_per_patch=[0.25,0.5]"]))
            books_close(root)
            @test any(l -> occursin("2 per parent step", l),
                      eachline(joinpath(Scythe.segment_patch_dirs(root, 1, 2)[1], "scythe_out.log")))
        end

        @testset "(3) nested restart carries the delivery in transit" begin
            # two segments: the child's last window of segment 1 is in its sidecar and is delivered
            # by the parent at the first step of segment 2
            root = cnr_run!(cnr_tiny(mktempdir(), 180.0; seg = 90.0, out = 45.0))
            d1 = Scythe.segment_patch_dirs(root, 1, 2); d2 = Scythe.segment_patch_dirs(root, 2, 2)
            side = Scythe.fvw_sidecar_path(checkpoint_path(d1[1], 90.0))
            @test isfile(side)
            pend = Scythe.JLD2.load(side)["nest_mout"]
            @test length(pend) == 1 && size(pend[1], 1) > 0
            b1c = cnr_books(d1[1]); b2p = cnr_books(d2[2]); b2c = cnr_books(d2[1])
            c1 = only(b1c.links); p2 = only(b2p.links); c2 = only(b2c.links)
            # segment 2's parent delivered segment 1's last child window (the sidecar's pending)
            # plus every child window of segment 2 but its last
            sc = max(c1.sent + c2.sent, floatmin())
            @test abs((c1.latest + c2.sent) - (p2.delivered + c2.latest)) <= 1e-12 * sc
            @test b2c.tneg == 0 && b2p.tneg == 0
            @test c1.sent + c2.sent + only(cnr_books(d1[2]).links).sent + p2.sent > 0.0
        end
    finally
        rmprocs(added)
    end
end
