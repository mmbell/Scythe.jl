# test/rlr_nest_driver_helpers.jl -- fixtures shared by test_nest_condensate_register_rlr.jl (the RLR
# nest condensate register) and test_nest_water_mixing_rlr.jl (horizontal water mixing across its
# junctions): small nested RLR configurations, their patch problems under the nested driver's schedule
# without workers, seeded driver runs and the books of the register and of the mixing read from the census line. Not a test
# file.

using CSV
using DataFrames

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")

const RCN_OPTS = Dict{Symbol,Any}(:water_transport => :dg_condensate)
const RCN_LAYOUTS = Dict(
    "pair 2:1" => ["grid.boundaries=[0.0,40.0e3,120.0e3]", "grid.num_cells=[8,8]"],
    "chain" => ["grid.boundaries=[0.0,40.0e3,120.0e3,280.0e3]", "grid.num_cells=[8,8,8]"],
    "chain capped" => ["grid.boundaries=[0.0,40.0e3,120.0e3,280.0e3]", "grid.num_cells=[8,8,8]", "grid.max_ring_points=32"],
    "both sides" => ["grid.boundaries=[0.0,80.0e3,120.0e3,200.0e3]", "grid.num_cells=[8,8,8]"])

const NWR_CONST = ["physics.horizontal_mixing.scheme=constant", "physics.horizontal_mixing.K=2000.0",
                   "physics.horizontal_mixing.water=true"]
const NWR_SMAG = ["physics.horizontal_mixing.scheme=smagorinsky", "physics.horizontal_mixing.water=true"]

rcn_cfg(root, layout; T = 10.0, seg = 0.0, wt = "dg_condensate", extra = String[]) =
    load_config(NPS_TC; set = vcat(["output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$(T / 2)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "timestep.ts=0.5", "run.equation_set=moist_compressible_RLR", "grid.geometry=RLR",
        "initial_conditions.balanced_vortex.r_m=20.0e3", "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=$wt", "numerics.vapor_refit=full"], RCN_LAYOUTS[layout], extra))

# the patch problems of a nest, as the driver's group masters build them
function rcn_patches(layout; extra = String[])
    cfg = rcn_cfg(mktempdir(), layout; extra)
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

# a cold start of the horizontal mixing's exchange at link `i` (`nothing` with the mixing off)
function rcn_cold(fp, i)
    M = fp.nest.links[i].mix
    M === nothing && return nothing
    x = M.x; c = Scythe._fvw_ring_end(fp.nest.op, x.side, fp.work.grid)
    return (; mout = zero(x.mout), eout = zero(x.eout), K = fill(NaN, fp.kDim, length(c)),
            ow = Scythe.wt_ring_nest_mix_weights!(similar(x.C), fp.hd, x))
end

# the driver's schedule on `fps`: `nsub` child steps per parent step, `n` steps of the outermost
# (`q0`: start as if a window of a uniform mixing ratio q0 had run, from the junction mass fluxes the
# patches hold; `each(fp, h)` after every patch step)
function rcn_schedule!(fps, topo, n, dt, nsub; q0 = nothing, each = (fp, h) -> nothing)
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
        up[k] = Scythe.fvw_nest_up_msg(c, li(ni.child, k); mout = M, mix = rcn_cold(c, li(ni.child, k)))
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
        each(fp, h)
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

function rcn_run(root, layout; wpp, transport = :auto, wt = "dg_condensate", T = 10.0, seg = 0.0, extra = String[], A = 1.0e-3)
    cfg = rcn_cfg(root, layout; T, seg, wt, extra)
    n = length(cfg.grid.num_cells)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg1)), devnull)
    rcn_seed!(seg1.initial_conditions, cfg.grid.boundaries[2:(end-1)]; A)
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

# the mixing books of a patch's last FV census line, one entry per junction
function nwr_books(dir)
    line = ""
    for l in eachline(joinpath(dir, "scythe_out.log"))
        occursin("Scythe: FV water:", l) && (line = l)
    end
    f(m, k) = parse(Float64, m[k])
    return [(role = Symbol(m[:r]), side = Symbol(m[:s]), sent = f(m, :a), delivered = f(m, :b), latest = f(m, :c),
             esent = f(m, :ea), edelivered = f(m, :eb), elatest = f(m, :ec))
            for m in eachmatch(r"mixing (?<r>parent|child) side (?<s>left|right): water sent (?<a>\S+), delivered (?<b>\S+), latest (?<c>\S+) \S+, energy sent (?<ea>\S+), delivered (?<eb>\S+), latest (?<ec>\S+) \S+", line)]
end
nwr_link(dir, role) = only(filter(l -> l.role === role, nwr_books(dir)))

# every junction of a chain (patch i the child of i+1); the register's own books and budgets too
function nwr_check_books(dirs)
    rcn_check_books(dirs)
    for i in 1:(length(dirs)-1)
        c = nwr_link(dirs[i], :child); p = nwr_link(dirs[i+1], :parent)
        println("  mixing junction $(i): P->C $(p.sent) = $(c.delivered); C->P $(c.sent) = $(p.delivered) + $(c.latest); " *
                "energy P->C $(p.esent) = $(c.edelivered); C->P $(c.esent) = $(p.edelivered) + $(c.elatest)")
        sc = max(c.sent, p.sent); se = max(abs(c.esent), abs(p.esent))
        @test c.sent > 0.0 && p.sent > 0.0 && c.esent != 0.0 && p.esent != 0.0
        @test abs(p.sent - c.delivered) <= 1e-12 * sc
        @test abs(c.sent - (p.delivered + c.latest)) <= 1e-12 * sc
        @test abs(p.esent - c.edelivered) <= 1e-12 * se
        @test abs(c.esent - (p.edelivered + c.elatest)) <= 1e-12 * se
    end
end
