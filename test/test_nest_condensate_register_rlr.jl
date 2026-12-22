# test_nest_condensate_register_rlr.jl -- stage R2 of the RLR nest condensate register: the FV/DG
# condensate across the junctions of a nested RLR run (the ring kernel is
# test_water_transport_rlr_register.jl's; the model side src/water_transport_rlr_nest_model.jl, driven
# by src/nesting.jl).
#
# (1) the configuration: `auto` is dg_condensate on nested RLR, except with horizontal water mixing
#     (no ring flux across a junction yet), which falls back / is refused by name;
# (2) the model side without workers: chains of patches (2:1, three patches, a fine middle patch that
#     is the child of both neighbours, a ring cap), a sub-cycled schedule, an asymmetric wind: a
#     constant mixing ratio stays constant, water is conserved with the transit, no negative;
# (3) the nested driver, condensate and wind seeded asymmetrically across the junction: the books
#     close, no transport-made negative, the domain water closes with the transit; tiled patches,
#     remote == shared, restart, three patches, a ring cap.

using Test
using Scythe
using Springsteel
using Distributed
using CSV
using DataFrames

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")

const RCN_OPTS = Dict{Symbol,Any}(:water_transport => :dg_condensate)
const RCN_LAYOUTS = Dict(
    "pair 2:1" => ["grid.boundaries=[0.0,40.0e3,120.0e3]", "grid.num_cells=[8,8]"],
    "chain" => ["grid.boundaries=[0.0,40.0e3,120.0e3,280.0e3]", "grid.num_cells=[8,8,8]"],
    "chain capped" => ["grid.boundaries=[0.0,40.0e3,120.0e3,280.0e3]", "grid.num_cells=[8,8,8]", "grid.max_ring_points=32"],
    "both sides" => ["grid.boundaries=[0.0,80.0e3,120.0e3,200.0e3]", "grid.num_cells=[8,8,8]"])

rcn_cfg(root, layout; T = 10.0, seg = 0.0, wt = "dg_condensate", extra = String[]) =
    load_config(NPS_TC; set = vcat(["output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$(T / 2)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "timestep.ts=0.5", "run.equation_set=moist_compressible_RLR", "grid.geometry=RLR",
        "initial_conditions.balanced_vortex.r_m=20.0e3", "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=$wt"], RCN_LAYOUTS[layout], extra))

# ── (1) ──────────────────────────────────────────────────────────────────────────────────────

@testset "RLR nest register (1): configuration" begin
    tmp = mktempdir(); none = Dict{Symbol,Float64}()
    @test isempty(Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", RCN_OPTS, none))
    @test any(p -> first(p) === :Khdiff_water,
              Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", RCN_OPTS, Dict(:Khdiff_water => -1.0)))
    @test !isempty(Scythe.nest_fvw_refusals("moist_compressible_RRR", "RRR", RCN_OPTS, none))
    nomix = ["physics.horizontal_mixing.water=false"]; mix = ["physics.horizontal_mixing.water=true"]
    r = Scythe.resolve_water_transport(rcn_cfg(tmp, "chain"; wt = "auto", extra = nomix))
    @test r.water_transport === :dg_condensate && !r.fallback
    r = Scythe.resolve_water_transport(rcn_cfg(tmp, "chain"; wt = "auto", extra = mix))
    @test r.water_transport === :spline && r.fallback
    @test any(s -> occursin("mixing", s), r.reasons)
    @test build_model(rcn_cfg(tmp, "chain"; extra = nomix)) isa Scythe.NestedModelParameters
    @test_throws ErrorException build_model(rcn_cfg(tmp, "chain"; extra = mix))
end

# ── (2) ──────────────────────────────────────────────────────────────────────────────────────

# the patch problems of a nest, as the driver's group masters build them
function rcn_patches(layout)
    cfg = rcn_cfg(mktempdir(), layout)
    nest = build_model(cfg)
    redirect_stdout(() -> initialize_case!(cfg, nest), devnull)
    models, topo = build_nest(nest)
    grids = [createGrid(m.grid_params) for m in models]
    oth(i) = Scythe.nest_fv_other(models[i], Scythe.nest_ring_table(grids[i]))
    fps = map(eachindex(models)) do i
        hrm = Scythe.sparse(Int64[], Int64[], Float64[], size(grids[i].spectral)...)
        mt = createModelTile(grids[i], grids[i], models[i], hrm)
        links = vcat([(; role = :child, side = topo.interfaces[k].child_side, other = oth(topo.interfaces[k].parent))
                      for k in topo.parent_ifaces[i]],
                     [(; role = :parent, side = topo.interfaces[k].parent_side, other = oth(topo.interfaces[k].child))
                      for k in topo.child_ifaces[i]])
        Scythe.fvw_patch(grids[i], models[i], mt.fvw; nest = links)
    end
    return fps, topo, grids
end

# the driver's schedule on `fps`: `nsub` child steps per parent step, `n` steps of the outermost
# (`q0`: start as if a window of a uniform mixing ratio q0 had run, from the junction mass fluxes the
# patches hold)
function rcn_schedule!(fps, topo, n, dt, nsub; q0 = nothing)
    np = length(fps)
    pl(i) = topo.parent_ifaces[i]; cl(i) = topo.child_ifaces[i]
    li(i, k) = something(findfirst(==(k), vcat(pl(i), cl(i))))
    depth(i) = isempty(pl(i)) ? 0 : 1 + depth(topo.interfaces[first(pl(i))].parent)
    up = Dict{Int,Any}()
    for i in 1:np
        Scythe.fvw_nest_load_state!(fps[i], reshape(fps[i].sh.aux[:, Scythe.FVW_RD0], :, 1, 1), zeros(fps[i].kDim), 1)
    end
    for (k, ni) in enumerate(topo.interfaces)
        c = fps[ni.child]; p = fps[ni.parent]
        f = c.nest.links[li(ni.child, k)].face
        M = zeros(size(f.mout))
        q0 === nothing || for m in axes(M, ndims(M))
            M[:, :, m] .= (dt / nsub^depth(ni.parent)) .* max.(f.side .* f.G, 0.0) .* q0[m]
        end
        up[k] = Scythe.fvw_nest_up_msg(c, li(ni.child, k); mout = M)
        Scythe.fvw_nest_take_down!(c, li(ni.child, k),
            Scythe.fvw_nest_down_msg(p, li(ni.parent, k), dt; initial = true); initial = true)
    end
    mass(fp, m) = Scythe._fvw_nest_total(fp, view(fp.sh.state, :, m))
    transit(k) = Scythe.fvw_nest_up_content(fps[topo.interfaces[k].parent], up[k])
    total() = sum(mass(fp, m) for fp in fps for m in 1:fp.nmom if fp.nest.ismass[m]) +
              sum(transit, eachindex(topo.interfaces))
    function window!(i, h, theta)
        fp = fps[i]
        for k in cl(i)
            Scythe.fvw_nest_take_up!(fp, li(i, k), up[k], h)
        end
        Scythe.fvw_nest_write_collar!(fp); Scythe.fvw_nest_reset!(fp, :parent)
        fp.nest.theta = theta
        fp.sh.post .= fp.sh.state
        Scythe.fvw_transport!(fp, h)
        for k in cl(i)
            Scythe.fvw_nest_take_down!(fps[topo.interfaces[k].child], li(topo.interfaces[k].child, k),
                                       Scythe.fvw_nest_down_msg(fp, li(i, k), h))
        end
    end
    function advance!(i, h, theta)
        window!(i, h, theta)
        for c in unique(topo.interfaces[k].child for k in cl(i))
            all(k -> topo.interfaces[k].parent == i || done[topo.interfaces[k].parent], pl(c)) || continue
            Scythe.fvw_nest_reset!(fps[c], :child)
            for j in 1:nsub
                advance!(c, h / nsub, (j - 1) / nsub)
            end
            for k in pl(c)
                up[k] = Scythe.fvw_nest_up_msg(fps[c], li(c, k))
            end
        end
    end
    done = falses(np); w0 = total(); worst = 0.0
    roots = [i for i in 1:np if isempty(pl(i))]
    for _ in 1:n
        fill!(done, false)
        for r in roots
            done[r] = true
            advance!(r, dt, 0.0)
        end
        worst = max(worst, abs(total() / w0 - 1))
    end
    return worst
end

# an asymmetric wind and a (dry) density field on the patch rows; `q(r, λ, z)` the leads' mixing ratio
function rcn_fields!(fps, grids, q; U = 20.0)
    for (fp, g) in zip(fps, grids)
        pts = getGridpoints(g)
        for r in axes(pts, 1)
            x, l, z = pts[r, NPS_R], pts[r, NPS_L], pts[r, NPS_Z]
            rd = 1.1 * exp(-z / 9.0e3)
            fp.sh.aux[r, Scythe.FVW_RD0] = rd; fp.sh.aux[r, Scythe.FVW_RD1] = rd
            u = U * cos(l - 0.4) + 3.0 * cos(5l + x / 9.0e3); v = -U * sin(l - 0.4) + 6.0
            for (a, b) in ((Scythe.FVW_U0, u), (Scythe.FVW_U1, u), (Scythe.FVW_V0, v), (Scythe.FVW_V1, v))
                fp.sh.aux[r, a] = b
            end
            for m in 1:fp.nmom
                fp.sh.state[r, m] = rd * q(x, l, z) * (fp.nest.ismass[m] ? 1.0 : 1.0e7)
            end
        end
    end
end

@testset "RLR nest register (2): model side, $(layout)" for layout in ("pair 2:1", "chain", "chain capped", "both sides")
    fps, topo, grids = rcn_patches(layout)
    @testset "column map and collar" begin
        for (fp, g) in zip(fps, grids)
            pts = getGridpoints(g); tg = fp.work.grid; kD = fp.kDim
            cols = Scythe._fvw_acols(fp.nest.op)
            pcs = [Scythe._fvw_pc(fp, i) for i in cols]
            @test maximum(abs(pts[(p-1)*kD+1, NPS_R] - tg.ar.xg[tg.row[i]]) for (i, p) in zip(cols, pcs)) < 1e-6
            @test maximum(abs(mod(pts[(p-1)*kD+1, NPS_L] - tg.lam[i] + π, 2π) - π) for (i, p) in zip(cols, pcs)) < 1e-9
            @test all(i -> i in cols || Scythe._fvw_pc(fp, i) == 0, 1:tg.ncol)
        end
        # the active columns cover the domain once
        R = maximum(fp.work.grid.ar.xf[fp.nest.op.ib+1] for fp in fps)
        @test isapprox(sum(sum(fp.work.grid.area[Scythe._fvw_acols(fp.nest.op)]) for fp in fps), π * R^2; rtol = 1e-12)
    end
    @testset "constant mixing ratio, n_sub $(nsub)" for nsub in (1, 2)
        fps, topo, grids = rcn_patches(layout)
        rcn_fields!(fps, grids, (r, l, z) -> 1.0e-3)
        # one window gives the (steady) junction mass fluxes; then start from the uniform state with
        # the delivery a window of it would have left in transit
        rcn_schedule!(fps, topo, 1, 4.0, nsub)
        rcn_fields!(fps, grids, (r, l, z) -> 1.0e-3)
        q0 = [1.0e-3 * (x ? 1.0 : 1.0e7) for x in first(fps).nest.ismass]
        foreach(fp -> (fp.nest.res_max = 0.0), fps)
        w = rcn_schedule!(fps, topo, 4, 4.0, nsub; q0)
        d = maximum(maximum(abs, view(fp.sh.state, :, m) ./ view(fp.sh.aux, :, Scythe.FVW_RD0) ./ q0[m] .- 1)
                    for fp in fps for m in 1:fp.nmom)
        println("  RLR model side $(layout), n_sub $(nsub): max |q/q0 - 1| $(d), water with transit $(w)")
        @test d < 1e-11
        @test w < 1e-12
        @test all(fp -> fp.trans_new_neg == 0 && fp.nest.res_max < 1e-13, fps)
    end
    @testset "a cloud across the junctions: water with the transit, positivity" begin
        fps, topo, grids = rcn_patches(layout)
        rcn_fields!(fps, grids, (r, l, z) -> 1.0e-3 * max(cos(l + r / 3.0e4), 0.0)^2 * max(1 - z / 9.0e3, 0.0))
        w = rcn_schedule!(fps, topo, 12, 4.0, 2)
        println("  RLR model side $(layout): water with transit $(w), max |res| $(maximum(fp.nest.res_max for fp in fps)), " *
                "Courant $(maximum(fp.courant_max for fp in fps))")
        @test w < 1e-12
        @test all(fp -> fp.trans_new_neg == 0 && minimum(fp.sh.state) >= 0.0, fps)
        @test all(fp -> fp.nest.res_max < 1e-13, fps)
        sent = [l.sent for fp in fps for l in fp.nest.links]
        @test all(>(0.0), sent)                              # water crossed every junction both ways
        # a parent's collar rows of the carried state hold its child's water, on the parent's rings
        for fp in fps, l in fp.nest.links
            l.role === :parent || continue
            rows = ((first(l.mcols)-1)*fp.kDim+1):(last(l.mcols)*fp.kDim)
            @test maximum(abs.(fp.sh.state[rows, 1])) > 0.0
        end
    end
end

# ── (3) ──────────────────────────────────────────────────────────────────────────────────────

# a cloud and a rain column (with its number and energy) astride each junction, off-axis in azimuth, and
# a steering wind across it, added to the case's initial conditions
function rcn_seed!(paths, junctions; A = 1.0e-3, U = 10.0)
    # the slot is the density under DG, its transform (default mu; no water there yet) under the spline
    add!(df, g, a, b, x) = a in names(df) ? (df[g, a] += x) : (df[g, b] += Scythe.bhyp(x, 1.0e-7))
    for path in paths
        df = CSV.read(path, DataFrame)
        for g in 1:nrow(df)
            r, l, z = df.r[g], df.l[g], df.z[g]
            T = 300.0 - 0.0065 * z
            # one where the flow leaves the child, one where it enters
            for (n, rj) in enumerate(junctions), side in (0.0, π)
                a = 0.7n + side
                d2 = ((r * cos(l) - rj * cos(a))^2 + (r * sin(l) - rj * sin(a))^2) / 1.5e4^2
                w = A * exp(-d2)
                rc = w * exp(-((z - 2.0e3) / 1.0e3)^2); rr = w * exp(-((z - 3.0e3) / 1.2e3)^2)
                add!(df, g, "rho_c", "nu_c", rc); add!(df, g, "rho_r", "nu_r", rr)
                df.E_t[g] += (rc + rr) * (Scythe.Cpv * T - Scythe.L_v(T) + 9.81 * z)
            end
            df.u[g] += U * cos(l - 0.4); df.v[g] -= U * sin(l - 0.4)
        end
        CSV.write(path, df)
    end
end

function rcn_run(root, layout; wpp, transport = :auto, wt = "dg_condensate", T = 10.0, seg = 0.0, extra = String[])
    cfg = rcn_cfg(root, layout; T, seg, wt, extra)
    n = length(cfg.grid.num_cells)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg1)), devnull)
    rcn_seed!(seg1.initial_conditions, cfg.grid.boundaries[2:(end-1)])
    exec = ExecutionEnv(workers_per_patch = wpp, worker_threads = 1)
    t = @elapsed for s in plan
        Scythe._run_segment(cfg, s.index, exec; integrate = m -> integrate_nested_model(m; spectral_transport = transport))
    end
    println("  RLR nest register run $(basename(root)) ($(layout), $(wpp), $(transport), $(wt)): $(round(t; digits = 1)) s")
    gm = [workers()[1+sum(wpp[1:(i-1)]; init = 0)] for i in 1:n]
    k = length(plan)
    dirs(s) = [joinpath(root, "seg_" * lpad(s, 2, '0'), "nest$(i)") for i in 1:n]
    return (; spectral = [Scythe.get_val_from(g, :(patch.spectral)) for g in gm],
            physical = [Scythe.get_val_from(g, :(patch.physical)) for g in gm],
            vars = build_model(cfg).base.grid_params.vars, dirs, nseg = k)
end

# the last FV census line of a patch: its register clauses, transport-made negatives and budget residual
function rcn_books(dir)
    line = ""
    for l in eachline(joinpath(dir, "scythe_out.log"))
        occursin("Scythe: FV water:", l) && (line = l)
    end
    isempty(line) && error("no FV census line in $(dir)")
    links = [(role = Symbol(m[:r]), side = Symbol(m[:s]), sent = parse(Float64, m[:a]),
              delivered = parse(Float64, m[:b]), latest = parse(Float64, m[:c]))
             for m in eachmatch(r"(?<r>parent|child) side (?<s>left|right): sent (?<a>\S+) \S+, delivered (?<b>\S+) \S+, latest message (?<c>\S+) \S+", line)]
    return (; links, tneg = parse(Int, match(r"transport-made negatives (\d+)", line)[1]),
            res = parse(Float64, match(r"max \|res\| (\S+) of the patch water", line)[1]))
end

# the books of every junction (patch i the child of i+1) and every patch's own budget close
function rcn_check_books(dirs)
    b = rcn_books.(dirs)
    @test all(x -> x.tneg == 0 && x.res < 1e-13, b)
    for i in 1:(length(dirs)-1)
        c = only(filter(l -> l.role === :child, b[i].links))
        p = only(filter(l -> l.role === :parent, b[i+1].links))
        println("  junction $(i): P->C sent $(p.sent) delivered $(c.delivered); C->P sent $(c.sent) delivered " *
                "$(p.delivered) + in transit $(c.latest); max |res| $(b[i].res), $(b[i+1].res)")
        sc = max(abs(c.sent), abs(p.sent))
        @test c.sent > 0.0 && p.sent > 0.0
        @test abs(p.sent - c.delivered) <= 1e-12 * sc
        @test abs(c.sent - (p.delivered + c.latest)) <= 1e-12 * sc
    end
    return b
end

@testset "RLR nest register (3): the nested driver" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        nomix = ["physics.horizontal_mixing.water=false"]
        water = ("rho_c", "rho_r")
        one = rcn_run(joinpath(tmp, "w11"), "pair 2:1"; wpp = [1, 1], extra = nomix)
        @testset "one worker per patch" begin
            rcn_check_books(one.dirs(1))
            @test all(x -> all(isfinite, x), one.physical)
            @test all(minimum(view(one.physical[i], :, one.vars[v], 1)) >= 0.0 for i in 1:2, v in water)
            # The domain census takes the patches together and the content in transit. The condensate's part
            # closes to rounding (above); what is left is the border refit of the SPLINE slots (dry
            # air, energy, vapor), which the run with spline water has as well: no larger with DG
            sp = rcn_run(joinpath(tmp, "sp11"), "pair 2:1"; wpp = [1, 1], wt = "spline", extra = nomix)
            r = Scythe.read_census(one.dirs(1)); q = Scythe.read_census(sp.dirs(1))
            for k in (:rho_d_budget, :rho_w_budget, :E_budget)
                a = maximum(abs, getproperty(r, k)); b = maximum(abs, getproperty(q, k))
                println("  census $(k): DG $(getproperty(r, k)), spline $(getproperty(q, k))")
                # the dry-air row over 20 steps is noise of either sign (1e-8 of the mass)
                k === :rho_d_budget ? (@test a <= 1.0e-7 * 8.9e3 * π * 1.2e5^2) : (@test a <= 1.5 * b)
            end
        end
        @testset "tiled $(wpp)" for wpp in ([2, 1], [1, 2])
            sh = rcn_run(joinpath(tmp, "sh$(wpp[1])$(wpp[2])"), "pair 2:1"; wpp, extra = nomix)
            rm_ = rcn_run(joinpath(tmp, "rm$(wpp[1])$(wpp[2])"), "pair 2:1"; wpp, transport = :remote, extra = nomix)
            rcn_check_books(sh.dirs(1))
            @test all(rm_.spectral[i] == sh.spectral[i] for i in 1:2)
            @test all(rm_.physical[i] == sh.physical[i] for i in 1:2)
            for v in sort(collect(keys(one.vars)))
                s = one.vars[v]
                sc = max(maximum(maximum(abs, view(x, :, s, 1)) for x in one.physical), 1e-30)
                d = maximum(maximum(abs, view(sh.physical[i], :, s, 1) .- view(one.physical[i], :, s, 1)) for i in 1:2) / sc
                println("  tiled $(wpp) vs [1, 1], $(v): $(d)")
                @test d <= 1.0e-9
            end
        end
        @testset "restart carries the delivery in transit" begin
            a = rcn_run(joinpath(tmp, "seg"), "pair 2:1"; wpp = [1, 1], T = 10.0, seg = 5.0, extra = nomix)
            @test a.nseg == 2
            d1 = a.dirs(1); d2 = a.dirs(2)
            side = Scythe.fvw_sidecar_path(checkpoint_path(d1[1], 5.0))
            pend = Scythe.JLD2.load(side)["nest_mout"]
            @test length(pend) == 1 && ndims(pend[1]) == length(("k", "segment", "moment")) && sum(pend[1]) > 0.0
            c1 = only(rcn_books(d1[1]).links); c2 = only(rcn_books(d2[1]).links); p2 = only(rcn_books(d2[2]).links)
            @test abs((c1.latest + c2.sent) - (p2.delivered + c2.latest)) <= 1e-12 * (c1.sent + c2.sent)
            @test all(x -> rcn_books(x).tneg == 0, vcat(d1, d2))
        end
        @testset "three patches: $(layout)" for layout in ("chain", "chain capped")
            r = rcn_run(joinpath(tmp, replace(layout, " " => "_")), layout; wpp = [1, 1, 1], T = 6.0, extra = nomix)
            rcn_check_books(r.dirs(1))
            @test all(x -> all(isfinite, x), r.physical)
            @test all(minimum(view(r.physical[i], :, r.vars[v], 1)) >= 0.0 for i in 1:3, v in water)
        end
    finally
        rmprocs(added)
    end
end
