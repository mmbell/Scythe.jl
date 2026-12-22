# test_nest_water_mixing.jl -- horizontal water mixing of the FV/DG condensate across the
# interfaces of a nested run (src/water_transport_nest_mix.jl and _mix_model.jl, through
# src/nesting.jl): the XZ slice and the axisymmetric cylinder on RiRk.
#
# (1) the configuration: `auto` keeps DG on a nest with water mixing, constant or Smagorinsky;
#     nested RLR with it stays refused;
# (1b) the FV patches of a three-patch chain without the driver: water and the E_t partner close;
# (2) tiny nests, 1:1 and sub-cycled: every content (water, and the energy it carries) a side
#     booked out was delivered to the other, but the child's last window; each patch's transport
#     budget closes through the face; no transport-made negative; the census counts the transit;
# (3) a nested restart carries the diffusive delivery and its energy;
# (4) remote == shared transport, bitwise, on the same tiling;
# (5) mixing off: the register's messages and sidecar carry nothing of it.

using Test
using Scythe
using Springsteel
using Distributed

const NWM_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const NWM_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const NWM_RLR = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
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
# child's side at 2.5 km and one on the parent's at 6 km, so the mixing crosses it both ways.
function nwm_seed_cloud!(paths)
    b(x, z, x0, z0) = (d = hypot((x - x0) / 12.0e3, (z - z0) / 2.0e3); d < 1.0 ? 1.0e-3 * cos(π * d / 2)^2 : 0.0)
    for p in paths
        L = readlines(p); h = split(L[1], ',')
        iz = findfirst(==("z"), h); ic = findfirst(==("rho_c"), h)
        open(p, "w") do io
            println(io, L[1])
            for l in L[2:end]
                f = split(l, ',')
                x = parse(Float64, f[1]); z = parse(Float64, f[iz])
                f[ic] = string(parse(Float64, f[ic]) + b(x, z, 36.0e3, 2.5e3) + b(x, z, 44.0e3, 6.0e3))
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

@testset "horizontal water mixing across nest interfaces (model)" begin

    @testset "(1) configuration" begin
        tmp = mktempdir()
        for case in (:xz, :axi), hm in (NWM_SMAG, NWM_CONST)
            r = Scythe.resolve_water_transport(nwm_cfg(case, tmp, 8.0; wt = "auto", extra = hm))
            @test r.water_transport === :dg_condensate && !r.fallback
        end
        o = Dict{Symbol,Any}(:water_transport => :dg_condensate)
        for eq in ("moist_compressible_axisym", "moist_compressible_XZ"), K in (-1.0, 500.0)
            @test isempty(Scythe.nest_fvw_refusals(eq, "RiRk", o, Dict(:Khdiff_water => K)))
        end
        @test any(p -> first(p) === :Khdiff_water,
                  Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", o, Dict(:Khdiff_water => -1.0)))
        @test_throws ErrorException build_model(load_config(NWM_TC, NWM_RLR;
            set = vcat(["output.dir=$(tmp)", "numerics.water_transport=dg_condensate"], NWM_SMAG)))
    end

    # The model side without the driver's workers: a three-patch chain (the middle patch a child on
    # one side and a parent on the other), each patch 2 steps per step of its parent, no wind, no
    # physics, specific energies and K varying from cell to cell. What the mixing puts into E_t adds
    # up to zero over the patches and what is in transit, as the water does.
    @testset "(1b) three-patch chain: water and energy partners close ($(case))" for case in (:xz, :axi)
        tmp = mktempdir()
        cfg = nwm_cfg(case, tmp, 8.0; extra = vcat(NWM_CONST, ["grid.boundaries=[0.0,30.0e3,60.0e3,120.0e3]",
            "grid.num_cells=[12,6,6]", "timestep.ts_per_patch=[0.25,0.5,1.0]"]))
        nest = build_model(cfg)
        initialize_case!(cfg, nest)
        models, topo = build_nest(nest)
        dt = [m.ts for m in models]
        gridof(i) = (; xmin = models[i].grid_params.iMin, xmax = models[i].grid_params.iMax,
                     num_cells = models[i].grid_params.num_cells)
        fps = map(1:3) do i
            g = createGrid(models[i].grid_params)
            hrm = Scythe.sparse(Int64[], Int64[], Float64[], size(g.spectral)...)
            mt = createModelTile(g, g, models[i], hrm)
            links = vcat([(; role = :child, side = topo.interfaces[k].child_side,
                            other = gridof(topo.interfaces[k].parent)) for k in topo.parent_ifaces[i]],
                         [(; role = :parent, side = topo.interfaces[k].parent_side,
                            other = gridof(topo.interfaces[k].child)) for k in topo.child_ifaces[i]])
            fp = Scythe.fvw_patch(g, models[i], mt.fvw; nest = links)
            kD = fp.kDim; pts = getGridpoints(g)
            for r in axes(fp.sh.state, 1)
                x = pts[r, 1]; k = mod1(r, kD)
                fp.sh.state[r, 1] = 1.0e-3 * (1 + sin(x / 5.0e3 + k))
                fp.sh.state[r, 2] = 1.0e-3 * (1 + cos(x / 3.0e3 - k))
                fp.sh.cap[r, fp.dcol[1]] = -2.5e6 * (1 + 0.3 * sin(x / 4.0e3 + 2k))
                fp.sh.cap[r, fp.khcol] = 3.0e4 * (1 + 0.5 * cos(x / 6.0e3 + k))
            end
            fp.sh.aux[:, Scythe.FVW_RD0] .= 1.0; fp.sh.aux[:, Scythe.FVW_RD1] .= 1.0
            Scythe.fvw_nest_load_state!(fp, zeros(size(fp.sh.state, 1), 1, 1), ones(kD), 1)
            fp
        end
        # the driver's link order is parent links (this patch the child) first
        lk(i, role) = findfirst(l -> l.role === role, fps[i].nest.links)
        energy = Ref(0.0); gross = Ref(0.0); neg = Ref(0)
        up = Dict{Int,Any}()                            # each child's message in transit
        for i in 1:2
            up[i] = Scythe.fvw_nest_up_msg(fps[i], lk(i, :child); mout = zeros(fps[i].kDim, fps[i].nmom),
                mix = (; mout = zeros(fps[i].kDim, fps[i].nmom), eout = zeros(fps[i].kDim), K = fill(NaN, fps[i].kDim)))
            Scythe.fvw_nest_take_down!(fps[i], lk(i, :child),
                Scythe.fvw_nest_down_msg(fps[i+1], lk(i + 1, :parent), dt[i+1]; initial = true); initial = true)
        end
        water(fp) = sum(Scythe._fvw_nest_total(fp, view(fp.sh.state, :, m)) for m in 1:2)
        transit(f) = sum(f(fps[i+1], up[i]) for i in 1:2)
        w0 = sum(water, fps) + transit(Scythe.fvw_nest_up_content)
        function step!(i, theta)
            fp = fps[i]
            if i > 1
                Scythe.fvw_nest_take_up!(fp, lk(i, :parent), up[i-1], dt[i])
                Scythe.fvw_nest_write_collar!(fp); Scythe.fvw_nest_reset!(fp, :parent)
            end
            fp.nest.theta = theta
            fp.sh.post .= fp.sh.state
            Scythe.fvw_transport!(fp, dt[i])
            neg[] += fp.trans_new_neg
            energy[] += Scythe._fvw_nest_total(fp, view(fp.sh.out, :, 1))
            gross[] += Scythe._fvw_nest_total(fp, abs.(view(fp.sh.out, :, 1)))
            if i > 1
                Scythe.fvw_nest_take_down!(fps[i-1], lk(i - 1, :child),
                                           Scythe.fvw_nest_down_msg(fp, lk(i, :parent), dt[i]))
                Scythe.fvw_nest_reset!(fps[i-1], :child)
                step!(i - 1, 0.0); step!(i - 1, 0.5)
                up[i-1] = Scythe.fvw_nest_up_msg(fps[i-1], lk(i - 1, :child))
            end
        end
        for _ in 1:20
            step!(3, 0.0)
        end
        w1 = sum(water, fps) + transit(Scythe.fvw_nest_up_content)
        e = energy[] + transit(Scythe.fvw_nest_up_energy)
        println("  three-patch chain $(case): water change $(w1 / w0 - 1), energy sum/gross $(e / gross[]) " *
                "(in transit $(transit(Scythe.fvw_nest_up_energy) / gross[])), max |res| $(maximum(fp.nest.res_max for fp in fps))")
        @test abs(w1 / w0 - 1) < 1e-13
        @test gross[] > 0.0 && abs(e / gross[]) < 1e-12
        @test neg[] == 0
        @test all(fp -> fp.nest.res_max < 1e-13, fps)
        @test all(l -> l.mix.sent > 0.0, l for fp in fps for l in fp.nest.links)
    end

    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    @everywhere added using Springsteel
    @everywhere added using Scythe
    try
        @testset "(2) books close, no negatives ($(case), $(nm), n_sub $(ns))" for (case, nm, hm, ns, T) in
                ((:xz, "constant", NWM_CONST, 2, 120.0), (:axi, "Smagorinsky", NWM_SMAG, 1, 120.0),
                 (:axi, "constant", NWM_CONST, 2, 60.0))
            ex = ns == 2 ? vcat(hm, ["timestep.ts_per_patch=[0.25,0.5]"]) : hm
            root = nwm_run!(nwm_cfg(case, mktempdir(), T; extra = ex); cloud = true)
            c, p = nwm_books_close(root)
            @test c.sent > 0.0 && p.sent > 0.0          # both ways
            @test c.esent != 0.0 && p.esent != 0.0
            r = Scythe.read_census(Scythe.segment_patch_dirs(root, 1, 2))
            @test all(isfinite, r.rho_w_budget) && all(isfinite, r.E_budget)
        end

        @testset "(3) a nested restart carries the diffusive delivery" begin
            root = nwm_run!(nwm_cfg(:axi, mktempdir(), 120.0; seg = 60.0, out = 30.0, extra = NWM_CONST); cloud = true)
            d1 = Scythe.segment_patch_dirs(root, 1, 2); d2 = Scythe.segment_patch_dirs(root, 2, 2)
            s = Scythe.JLD2.load(Scythe.fvw_sidecar_path(checkpoint_path(d1[1], 60.0)))
            @test length(s["nest_mix_mout"]) == 1 && size(s["nest_mix_mout"][1]) == size(s["nest_mout"][1])
            @test all(isfinite, s["nest_mix_K"][1]) && maximum(s["nest_mix_K"][1]) == 2000.0
            @test any(>(0.0), s["nest_mix_mout"][1]) && any(!=(0.0), s["nest_mix_eout"][1])
            c1 = nwm_books(d1[1]); c2 = nwm_books(d2[1]); p2 = nwm_books(d2[2])
            sc = max(c1.sent + c2.sent, floatmin()); se = max(abs(c1.esent) + abs(c2.esent), floatmin())
            @test abs((c1.latest + c2.sent) - (p2.delivered + c2.latest)) <= 1e-12 * sc
            @test abs((c1.elatest + c2.esent) - (p2.edelivered + c2.elatest)) <= 1e-12 * se
            @test c2.tneg == 0 && p2.tneg == 0
        end

        @testset "(4) nested [2, 1]: remote == shared ($(case))" for case in (:xz, :axi)
            tmp = mktempdir()
            arm(name, transport) = begin
                nwm_run!(nwm_cfg(case, joinpath(tmp, name), 20.0; extra = NWM_CONST); wpp = [2, 1], cloud = true,
                         integrate = m -> integrate_nested_model(m; spectral_transport = transport))
                ws = workers()
                [(copy(Scythe.get_val_from(g, :(patch.spectral))), copy(Scythe.get_val_from(g, :(patch.physical))))
                 for g in (ws[1], ws[3])]
            end
            sh = arm("sh", :auto); ln = arm("ln", :remote)
            @test all(isfinite, sh[1][1]) && all(isfinite, sh[2][1])
            for i in 1:2
                @test ln[i][1] == sh[i][1]
                @test ln[i][2] == sh[i][2]
            end
        end

        @testset "(5) mixing off: nothing of the exchange exists" begin
            root = nwm_run!(nwm_cfg(:xz, mktempdir(), 10.0))
            d = Scythe.segment_patch_dirs(root, 1, 2)
            @test !occursin("mixing child", read(joinpath(d[1], "scythe_out.log"), String))
            @test !haskey(Scythe.JLD2.load(Scythe.fvw_sidecar_path(checkpoint_path(d[1], 10.0))), "nest_mix_mout")
        end
    finally
        rmprocs(added)
    end
end
