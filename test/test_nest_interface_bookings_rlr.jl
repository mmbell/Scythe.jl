# test_nest_interface_bookings_rlr.jl -- the conservative interface bookings on nested RLR
# (src/nest_interface_bookings_rlr.jl; the RiRk scheme's tests are test_nest_interface_bookings.jl).
#
#   A. the configuration: accepted on RLR (ring caps included); what stays refused, by name.
#   B. in process, on the patches of small nests (2:1, chain, capped, a parent
#      inside its child): the refit functionals against the refit itself, the zone state against
#      gridTransform, the face contribution against the integral of the discrete flux divergence, the
#      booking (exact in the nominal integral, local, inert above the cap) and the partner's loads.
#   C. the driver: the domain census with the bookings, the axisymmetric limit against the RiRk
#      bookings, tiles, remote == shared, chain, caps, sub-cycled child, restart, the ring junction mode.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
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

@testset "RLR bookings A: configuration" begin
    tmp = mktempdir()
    rlr = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
    ok(extra...) = Scythe.validate(load_config(NPS_TC, rlr; set = vcat(["output.dir=$tmp"], extra...)))
    msg(extra...) = try
        ok(extra...); ""
    catch e
        sprint(showerror, e)
    end
    ok(NBR_ON)
    ok(NBR_ON, ["grid.max_ring_points=16"])
    models = first(build_nest(build_model(load_config(NPS_TC, rlr; set = vcat(["output.dir=$tmp"], NBR_ON)))))
    @test all(m -> Scythe.nest_interface_bookings_mode(m.options) === :conservative, models)
    # the relaxed border runs with them (test_nest_border_relax_rlr.jl); the refit options stay refused on RLR
    ok(NBR_ON, ["numerics.nest_border_relax=0.9"])
    @test occursin("nest_mass_refit", msg(["numerics.nest_mass_refit=profile"]))
    @test occursin("nest_water_refit", msg(["numerics.nest_water_refit=profile"]))
    # and what the bookings refuse on RiRk they refuse here
    @test occursin("spline condensate", msg(NBR_ON, ["numerics.water_transport=spline"]))
    @test occursin("needs a nest", msg(NBR_ON, ["grid.boundaries=[0.0,160.0e3]", "grid.num_cells=[16]"]))
    @test msg(NBR_ON, ["numerics.exact_si=true"]) != ""
end

# ── B ────────────────────────────────────────────────────────────────────────────────────────

# the patches of a nest with a smooth asymmetric state, the children's borders installed, and every
# patch's bookings built with this process as its only worker
function nbr_patches(layout; extra = String[])
    cfg = nbr_cfg(mktempdir(), layout; extra = vcat(NBR_ON, extra))
    nest = build_model(cfg)
    redirect_stdout(() -> initialize_case!(cfg, nest), devnull)
    models, topo = build_nest(nest)
    patches = [createGrid(m.grid_params) for m in models]
    for p in patches
        pts = getGridpoints(p); vars = p.params.vars
        for (n, v) in vars, g in axes(pts, 1)
            r, l, z = pts[g, NPS_R], pts[g, NPS_L], pts[g, NPS_Z]
            amp = n == "p" ? 50.0 : n == "rho_d" ? 1e-3 : n == "E_t" ? 300.0 : n in ("u", "v", "w") ? 5.0 : 1e-4
            b = exp(-((r - 5.0e4) / 3.0e4)^2) * (r / 5.0e4)^3 * cos(z / 6.0e3)
            p.physical[g, v, 1] = amp * b * (1 + 0.5cos(l + v) + 0.4sin(2l - r / 4.0e4) + 0.3cos(3l + 0.2v))
        end
        spectralTransform!(p)
    end
    done = falses(length(patches))
    for _ in patches, i in eachindex(patches)                # roots first
        (done[i] || !all(k -> done[topo.interfaces[k].parent], topo.parent_ifaces[i])) && continue
        for k in topo.parent_ifaces[i]
            ni = topo.interfaces[k]
            Springsteel.apply_interface_payload!(ni.meta, patches[i],
                Scythe.nest_interface_payload(ni.meta, patches[ni.parent], ni.couple_kmax))
        end
        done[i] = true
    end
    tiles = Any[]
    books = map(eachindex(patches)) do i
        gridTransform!(patches[i])
        mt = createModelTile(patches[i], patches[i], models[i],
                             Scythe.sparse(Int64[], Int64[], Float64[], size(patches[i].spectral)...))
        Core.eval(Main, :(mtile = $mt)); push!(tiles, mt)
        pls = [(; meta = topo.interfaces[k].meta, couple_kmax = topo.interfaces[k].couple_kmax) for k in topo.parent_ifaces[i]]
        cls = [(; collar_rows = topo.interfaces[k].collar_rows, couple_kmax = topo.interfaces[k].couple_kmax) for k in topo.child_ifaces[i]]
        maps = [[(1, collect(eachindex(c.collar_rows)), c.collar_rows)] for c in cls]
        nb = redirect_stdout(() -> Scythe.nest_books_setup(patches[i], models[i], pls, cls, maps, [1]), devnull)
        Scythe.nest_books_init!(nb, patches[i], patches[i].spectral)
        nb
    end
    return patches, tiles, topo, books
end

# the census weights of the patch rows: radial quadrature (radius included) x 2 pi / N x vertical
function nbr_weights(p, v, rings)
    w = Float64[]
    wr = vec(sum(p.ibasis.data[1, v]._sb_matrix; dims = 1)); wz = vec(sum(p.kbasis.data[v]._sb_matrix; dims = 1))
    for r in 1:p.params.iDim
        N = p.jbasis.data[r, 1].params.yDim
        for _ in 1:N
            append!(w, (r in rings ? 2π * wr[r] / N : 0.0) .* wz)
        end
    end
    return w
end

@testset "RLR bookings B: $(layout)" for layout in (
        "pair", "chain", "capped", "coarse inside")
    patches, tiles, topo, books = nbr_patches(layout)
    for (i, (p, nb)) in enumerate(zip(patches, books))
        nr = p.params.iDim; ns = length(nb.slots)
        row0 = cumsum(vcat(1, [nb.kD * p.jbasis.data[r, 1].params.yDim for r in 1:nr]))
        collar = Int[]
        for k in topo.child_ifaces[i]
            append!(collar, unique(searchsortedlast(row0, r) for r in topo.interfaces[k].collar_rows))
        end
        nominal = setdiff(1:nr, collar)
        integral(sp, v, rings) = (ph = zeros(size(p.physical));
                                  Springsteel.gridTransform(p, ph, sp); dot(nbr_weights(p, v, rings), view(ph, :, v, 1)))
        k0(nb, s, x) = [(z - 1) * s.nsb + 1 for z in 1:nb.nz] |> b -> 2π * sum(x[b])
        @testset "patch $(i), $(s.kind)" for (d, s) in enumerate(nb.sides)
            # (1) the side error is what the refit does to the census integral
            if s.kind === :collar
                # the collar share the workers sum is the B of a field that is zero off the collar
                Core.eval(Main, :(mtile = $(tiles[i])))
                tiles[i].tile.physical .= p.physical
                Scythe.nest_books_gather!(nb)
                f = zeros(size(p.physical)); spc = zeros(size(p.spectral))
                for r in collar
                    f[row0[r]:(row0[r+1]-1), :, 1] .= p.physical[row0[r]:(row0[r+1]-1), :, 1]
                end
                Springsteel.spectralTransform(p, f, spc)
                own = [e for e in nb.sides if e.kind === :collar]
                for (si, v) in enumerate(nb.slots), z in 1:nb.nz, a in 1:s.nsb
                    length(own) == 1 || continue
                    o = ((z - 1) * nb.nslz + (a - 1)) * nb.bI
                    @test isapprox(nb.colshare[(z-1)*s.nsb+a, si, d], sum(view(spc, (o+1):(o+nb.bI), v));
                                   atol = 1e-12 * sum(abs, view(spc, :, v)))
                end
            end
            nb.colshare .= 0.0
            Scythe._nbr_side_errors!(nb, p.spectral, p)
            for (si, v) in enumerate(nb.slots)
                E = k0(nb, s, view(nb.Eside, :, si, d))
                sc = dot(nbr_weights(p, v, 1:nr), abs.(view(p.physical, :, v, 1)))
                if s.kind === :pin
                    B0 = sum(sum(view(p.spectral, ((z-1)*nb.nslz*nb.bI+1):((z-1)*nb.nslz*nb.bI+nb.bI), v)) for z in 1:nb.nz)
                    @test abs(E - (integral(p.spectral, v, 1:nr) - 2π * B0)) <= 1e-11 * sc
                else
                    @test abs(E + integral(p.spectral, v, collar)) <= 1e-11 * sc
                end
            end
            # (2) the face contribution: the nominal integral of the discrete divergence of (qbar + q') u
            #     over the patch is the sum of its faces (u = 0 at the axis; the outer wall carries none)
            if length(nb.sides) == 1 && s.kind === :pin && s.sgn < 0
                u = nb.evals[1]; vv = p.params.vars["v"]
                pts = getGridpoints(p); rr = view(pts, :, NPS_R)
                F, FR, FL = Scythe._EV_F, Scythe._EV_FR, Scythe._EV_FL
                ph = p.physical; w = nbr_weights(p, u, 1:nr)
                for (si, v) in enumerate(nb.slots)
                    nb.work[si] && continue
                    qb = repeat(view(nb.qbar, :, si), length(rr) ÷ nb.kD)
                    q = qb .+ ph[:, v, F]
                    div = q .* (ph[:, u, FR] .+ (ph[:, u, F] .+ ph[:, vv, FL]) ./ rr) .+
                          ph[:, u, F] .* ph[:, v, FR] .+ ph[:, vv, F] .* ph[:, v, FL] ./ rr
                    sc = dot(w, abs.(div))
                    @test abs(dot(w, div) - k0(nb, s, view(nb.Phi, :, si, d))) <= 2e-4 * sc
                end
            end
            s.kind === :collar || continue
            # (3) the partner's state is gridTransform's
            for (q, z) in enumerate(s.rings)
                r = nr + 1 - findfirst(==(true), reverse([p.jbasis.data[j, 1].params.yDim == z.N &&
                    p.physical[row0[j], nb.vp, 1] ≈ z.p[1, 1] for j in 1:nr]))
                rows = row0[r]:(row0[r+1]-1)
                for (f, v) in ((z.p, nb.vp), (z.rd, nb.vd), (z.nv, nb.vv))
                    a = transpose(reshape(p.physical[rows, v, 1], nb.kD, z.N))
                    @test maximum(abs.(a .- f)) <= 1e-11 * maximum(abs, view(p.physical, :, v, 1))
                end
            end
            # (4) a booking: exact in the nominal integral, nothing above the cap, zero away from the
            #     junction; and the partner's p, Q_ss are the fixed-temperature increments
            fill!(nb.recv, 0.0); fill!(nb.own_prev, 0.0)
            @views nb.colshare[1:(nb.nz*s.nsb), :, d] .= nb.colshare[1:(nb.nz*s.nsb), :, d] .- nb.Eside[1:(nb.nz*s.nsb), :, d]
            vol = sum(nbr_weights(p, nb.vd, 1:nr)) / (2π * nb.nz)
            for si in 1:ns, b in 1:(nb.nz*s.nsb)            # T = 0, then a prescribed message
                nb.recv[b, si, s.link, 1] = 1.0e-5 * vol * sin(0.3b + si) * maximum(abs, view(nb.qbar, :, si))
            end
            B = copy(p.spectral)
            Scythe.nest_books_apply!(nb, B, p, 1)
            for (si, v) in enumerate(nb.slots)
                dI = integral(B, v, nominal) - integral(p.spectral, v, nominal)
                want = k0(nb, s, view(nb.add, :, si, d))
                @test abs(want) > 0 && abs(dI - want) <= 1e-9 * 2π * sum(abs, view(nb.add, :, si, d))
            end
            dB = B .- p.spectral
            for v in vcat(nb.slots, [nb.vp, nb.vq]), z in 1:nb.nz
                o = ((z - 1) * nb.nslz + 1 + 2 * s.kc) * nb.bI
                @test all(iszero, view(dB, (o+1):(z*nb.nslz*nb.bI), v))
            end
            others = setdiff(1:size(B, 2), vcat(nb.slots, [nb.vp, nb.vq]))
            @test all(iszero, view(dB, :, others))
            ph1 = zeros(size(p.physical)); Springsteel.gridTransform(p, ph1, B)
            x = getGridpoints(p)[:, NPS_R]; dx = (p.params.iMax - p.params.iMin) / p.params.num_cells
            far = abs.(x .- s.xI) .> (Scythe.NEST_MASS_LOCAL_COEFFS + 3) * dx
            for v in nb.slots
                dv = abs.(ph1[:, v, 1] .- p.physical[:, v, 1])
                @test maximum(dv[far]; init = 0.0) <= 1e-9 * maximum(dv)
            end
        end
    end
    foreach(Springsteel._clear_wavenumber_ahat!, patches)
end

# ── C ────────────────────────────────────────────────────────────────────────────────────────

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

function nbr_run(root, layout; wpp, transport = :auto, geom = "RLR", sym = false, kwargs...)
    cfg = nbr_cfg(root, layout; geom, kwargs...)
    n = length(cfg.grid.num_cells); plan = Scythe.segment_plan(cfg); mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg1)), devnull)
    nbr_seed!(seg1.initial_conditions, cfg.grid.boundaries[2]; sym, geom)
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

@testset "RLR bookings C: the nested driver" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        off = nbr_run(joinpath(tmp, "off"), "pair"; wpp = [1, 1])
        on = nbr_run(joinpath(tmp, "on"), "pair"; wpp = [1, 1], extra = NBR_ON)
        closes(r) = (@test r.dry < NBR_TOL.dry; @test r.water < NBR_TOL.water; @test r.energy < NBR_TOL.energy)
        @testset "pair" begin
            a = nbr_rows(off.dirs[1], "pair, off"); b = nbr_rows(on.dirs[1], "pair, on")
            closes(b)
            @test a.dry > 30 * b.dry && a.energy > 30 * b.energy && a.water > 30 * b.water
            @test all(x -> all(isfinite, x), on.physical)
            @test any(l -> occursin("nest_interface_bookings cost", l), eachline(joinpath(on.dirs[1][2], "scythe_out.log")))
        end
        @testset "off is the model without the key" begin
            o2 = nbr_run(joinpath(tmp, "off2"), "pair"; wpp = [1, 1], extra = ["numerics.nest_interface_bookings=off"])
            @test all(o2.spectral[i] == off.spectral[i] for i in 1:2)
        end
        @testset "tiled $(wpp)" for wpp in ([2, 1], [1, 2])
            sh = nbr_run(joinpath(tmp, "sh$(wpp[1])"), "pair"; wpp, extra = NBR_ON)
            rm_ = nbr_run(joinpath(tmp, "rm$(wpp[1])"), "pair"; wpp, transport = :remote, extra = NBR_ON)
            @test all(rm_.spectral[i] == sh.spectral[i] for i in 1:2)
            closes(nbr_rows(sh.dirs[1], "tiled $(wpp)"))
            for v in values(on.vars), i in 1:2
                sc = max(maximum(maximum(abs, view(x, :, v, 1)) for x in on.physical), 1e-30)
                @test maximum(abs, view(sh.physical[i], :, v, 1) .- view(on.physical[i], :, v, 1)) <= 1e-9 * sc
            end
        end
        @testset "$(lab)" for (lab, layout, extra) in (("chain", "chain", String[]), ("capped", "capped", String[]),
                ("sub-cycled child", "pair", ["timestep.ts_per_patch=[0.25,0.5]"]))
            n = length(split(split(NBR_LAYOUTS[layout][2], "=")[2], ","))
            r = nbr_run(joinpath(tmp, replace(lab, " " => "_")), layout; wpp = fill(1, n), extra = vcat(NBR_ON, extra))
            closes(nbr_rows(r.dirs[1], lab))
        end
        @testset "restart" begin
            r = nbr_run(joinpath(tmp, "seg"), "pair"; wpp = [1, 1], T = 10.0, seg = 5.0, extra = NBR_ON)
            @test any(l -> occursin("bookings in transit", l) && occursin("restored", l),
                      eachline(joinpath(r.dirs[2][2], "scythe_out.log")))
            foreach(s -> closes(nbr_rows(r.dirs[s], "restart, segment $(s)")), 1:2)
            # the domain integrals are continuous across the segment boundary (the transit carried)
            c1 = Scythe.read_census(r.dirs[1]); c2 = Scythe.read_census(r.dirs[2])
            @test abs(first(c2.rho_d_int) / last(c1.rho_d_int) - 1) < NBR_TOL.dry
            @test abs(first(c2.E_int) / last(c1.E_int) - 1) < NBR_TOL.energy
        end
        @testset "an axisymmetric state: the RiRk bookings' run" begin
            run(g, x) = nbr_run(joinpath(tmp, "sym_$(g)_$(length(x))"), "pair"; wpp = [1, 1], geom = g, sym = true, extra = x)
            dist(a, r) = maximum(1:2) do i
                kD = findfirst(<(0), diff(a.points[i][:, 2])); ra = a.points[i][1:kD:end, 1]
                maximum(("p", "rho_d", "E_t", "w", "u", "nu_v")) do n
                    va = a.vars[n]; vr = r.vars[n]
                    sc = maximum(maximum(abs, view(x, :, va, 1)) for x in a.physical)
                    maximum(1:(size(r.points[i], 1)÷kD)) do c
                        q = findfirst(==(r.points[i][(c-1)*kD+1, NPS_R]), ra)
                        maximum(abs, view(r.physical[i], ((c-1)*kD+1):(c*kD), vr, 1) .-
                                     view(a.physical[i], ((q-1)*kD+1):(q*kD), va, 1))
                    end / sc
                end
            end
            d0 = dist(run("RiRk", String[]), run("RLR", String[])); d1 = dist(run("RiRk", NBR_ON), run("RLR", NBR_ON))
            println("  RLR - axisymmetric, largest slot difference: bookings off $(d0), on $(d1)")
            @test d1 <= 2 * d0
        end
        # k = 10 is the largest coupled (and booked) wavenumber of this junction, k* = 11 the mode
        # that grew before the ring-coupling cap. Off: 0.288 and 0.059 after 100 s.
        @testset "the ring junction modes still decay" begin
            r = nps_run(joinpath(tmp, "kstar"), "RLR"; wpp = [1, 1], ks = [10, 11], T = 100.0,
                        extra = vcat(NBR_ON, ["numerics.water_transport=dg_condensate"]))
            a(k) = maximum(nps_ring_amp(view(r.physical[i], :, r.vars["u"], 1), r.points[i], 4.0e4, k) for i in 1:2)
            println("  junction modes, bookings on: amplitude $(r.a0) -> k = 10: $(a(10)), k = 11: $(a(11)) after 100 s")
            @test r.a0 > 0.1 && a(10) < 0.85 * r.a0 && a(11) < 0.25 * r.a0
        end
    finally
        rmprocs(added)
    end
end
