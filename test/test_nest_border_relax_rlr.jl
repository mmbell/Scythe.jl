# test_nest_border_relax_rlr.jl -- the relaxed child border on nested RLR (src/nest_border_relax_rlr.jl;
# the option itself and the R, x-z and axisymmetric nests are test_nest_border_relax.jl).
#
#   A. the configuration: accepted on RLR, alone and with the conservative interface bookings; what stays refused.
#   B. in process, per layout: the free-fit trio of every slot, vertical block and coupled wavenumber
#      against Springsteel's own free fit; the child's refit carries (1 - a) P + a F for k <= k_c and the
#      homogeneous rank-3 border above; the bookings' pin error under the relaxed trio.
#   C. the driver, bookings and DG condensate on: the domain census closes to the bookings' own bounds
#      (2:1 pair, chain, capped rings, tiled, sub-cycled, with horizontal water mixing), remote == shared,
#      restart, the axisymmetric limit, the ring junction modes.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using CSV
using DataFrames

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")
isdefined(@__MODULE__, :rcn_run) || include("rlr_nest_driver_helpers.jl")

const NXR_BOOK = ["numerics.nest_interface_bookings=conservative"]
const NXR_ON = vcat(["numerics.nest_border_relax=0.9"], NXR_BOOK)
# the bounds of the bookings' own tests (test_nest_interface_bookings_rlr.jl)
const NXR_TOL = (dry = 1.5e-10, water = 1.5e-10, energy = 3.0e-10)

@testset "RLR border relax A: configuration" begin
    tmp = mktempdir()
    rlr = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
    cfg(extra...) = load_config(NPS_TC, rlr; set = vcat(["output.dir=$tmp"], extra...))
    for extra in (["numerics.nest_border_relax=0.9"], NXR_ON, vcat(NXR_ON, ["grid.max_ring_points=16"]))
        c = cfg(extra)
        Scythe.validate(c)
        models = first(build_nest(build_model(c)))
        @test all(m -> Scythe.nest_border_relax(m.options) == 0.9, models)
    end
    # the bookings close the books themselves: no note on conservation
    @test length(Scythe.nest_border_relax_notice(first(build_nest(build_model(cfg(NXR_ON)))))) == 1
    @test !haskey(first(build_nest(build_model(cfg())))[1].options, :nest_border_relax)
    for bad in (["numerics.nest_border_relax=1.0"], ["numerics.nest_border_relax=-0.1"],
                ["numerics.nest_border_relax=0.9", "numerics.exact_si=true", "numerics.state_dependent_si=false"],
                ["numerics.nest_border_relax=0.9", "grid.boundaries=[0.0,160.0e3]", "grid.num_cells=[16]"])
        @test_throws ErrorException Scythe.validate(cfg(bad))
    end
    # the 2-D rings are not built
    models, topo = nps_nest("RL")
    models[1].options[:nest_border_relax] = 0.9
    @test_throws ArgumentError Scythe.validate_nest_border_relax(models, [ni.meta for ni in topo.interfaces])
end

@testset "RLR border relax B: $(layout) $(join(extra, " "))" for (layout, extra) in (("pair 2:1", String[]), ("chain", String[]),
        ("chain capped", String[]), ("both sides", String[]), ("pair 2:1", ["numerics.axis_regularity=true", "numerics.wavenumber_cut=none"]))
    models, topo = build_nest(build_model(rcn_cfg(mktempdir(), layout; extra)))
    seen = 0
    for i in eachindex(models)
        ks = topo.parent_ifaces[i]
        isempty(ks) && continue
        nis = topo.interfaces[ks]; metas = [ni.meta for ni in nis]; kcs = [ni.couple_kmax for ni in nis]
        g = createGrid(models[i].grid_params)
        g.spectral .= reshape([sin(0.37j) + 0.1cos(0.011j * j) for j in eachindex(g.spectral)], size(g.spectral))
        sides = Tuple(m.secondary_side for m in metas)
        nsl = 1 + 2 * metas[1].kDim_s; bI = g.params.b_iDim
        P = map(enumerate(metas)) do (li, m)
            p = Springsteel._allocate_payload(m)
            p.border .= [0.9 + 0.01j + 0.003c - 0.02v + li for j in 1:3, c in 1:m.n_slots, v in 1:m.nvars]
            Scythe.nest_ring_couple_cap!(p, m, kcs[li])
        end
        for a in (0.0, 0.5, 0.9)
            nbr = Scythe.nest_border_relax_build(g, a, metas, kcs)
            Scythe.nest_border_relax_free!(nbr, g.spectral)
            for (li, m) in enumerate(metas)
                F = compute_free_border_payload(m, g; free_sides = sides)
                out = Scythe.nest_border_relax_blend!(nbr.out[li], P[li], nbr, li)
                lo = reduce(vcat, [Scythe.nest_payload_wavenumber_slots(m, k) for k in 0:kcs[li]])
                hi = setdiff(1:m.n_slots, lo)
                want = (1 - a) .* P[li].border[:, lo, :] .+ a .* F.border[:, lo, :]
                @test maximum(abs, out.border[:, lo, :] .- want) <= 1e-11 * maximum(abs, F.border)
                @test all(iszero, out.border[:, hi, :])
                @test maximum(abs, F.border[:, lo, :]) > 0
                a == 0 && @test out.border == P[li].border
                Springsteel.apply_interface_payload!(m, g, out)
                # the child's own refit returns the blended trio, slot by slot
                side = m.secondary_side
                tr = side === :left ? (1:3) : ((bI-2):bI)
                worst = 0.0
                for v in 1:m.nvars, z in 1:g.params.b_kDim, s in 1:nsl
                    sp = s == 1 ? g.ibasis.data[1, v] : Springsteel._wn_spline(g.ibasis, iseven(s) ? 2 : 3, v, s ÷ 2)
                    c = (z - 1) * nsl + s
                    ah = Vector(Springsteel._wavenumber_ahat_matrix(g, v)[:, c])
                    x = NPS_CB.SAtransform(sp, Vector(g.spectral[((c-1)*bI+1):(c*bI), v]), ah)
                    worst = max(worst, maximum(abs, x[tr] .- out.border[:, c, v]))
                end
                @test worst <= 1e-11 * maximum(abs, F.border)
                seen += 1
            end
            @test (@allocated Scythe.nest_border_relax_blend!(nbr.out[1], P[1], nbr, 1)) == 0
        end
        Springsteel._clear_wavenumber_ahat!(g)
    end
    @test seen == 3 * length(topo.interfaces)
    # the outermost patch is no child: its sides are not R3X
    root = findfirst(isempty, topo.parent_ifaces)
    @test_throws ErrorException Scythe.nest_border_relax_build(createGrid(models[root].grid_params), 0.9,
                                                               [topo.interfaces[1].meta], [topo.interfaces[1].couple_kmax])
end

# the worst interval budget of each census row, relative to the row's integral
function nxr_rows(dirs, lab)
    c = Scythe.read_census(dirs)
    w(b, I) = maximum(abs.(b[2:end] ./ I[2:end]))
    r = (dry = w(c.rho_d_budget, c.rho_d_int), water = w(c.rho_w_budget, c.rho_w_int), energy = w(c.E_budget, c.E_int))
    println("  RLR border relax, $(lab): worst interval dry $(r.dry), water $(r.water), energy $(r.energy)")
    return r
end
nxr_closes(r) = (@test r.dry < NXR_TOL.dry; @test r.water < NXR_TOL.water; @test r.energy < NXR_TOL.energy)
nxr_log(dir) = read(joinpath(dir, "scythe_out.log"), String)

# an axisymmetric radial pulse on the junction, on either grid
function nxr_pulse(root, geom, extra)
    cfg = rcn_cfg(root, "pair 2:1"; extra = vcat(["physics.horizontal_mixing.water=false", "grid.geometry=$(geom)",
        "run.equation_set=moist_compressible_" * (geom == "RLR" ? "RLR" : "axisym")], extra))
    mkpath(root)
    seg = merge(Scythe.segment_plan(cfg)[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
    redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg)), devnull)
    for path in seg.initial_conditions
        df = CSV.read(path, DataFrame)
        df.u .-= 10.0 .* exp.(-((df.r .- 4.0e4) ./ 1.0e4) .^ 2) .* cos.(pi .* df.z ./ 15.0e3)
        CSV.write(path, df)
    end
    Scythe._run_segment(cfg, 1, ExecutionEnv(workers_per_patch = [1, 1], worker_threads = 1); integrate = integrate_nested_model)
    gm = workers()[1:2]
    return (; physical = [Scythe.get_val_from(g, :(patch.physical)) for g in gm],
            points = [Scythe.get_val_from(g, :(getGridpoints(patch))) for g in gm], vars = build_model(cfg).base.grid_params.vars)
end
# the largest slot difference of an RLR run from the axisymmetric one, relative to the slot
function nxr_dist(a, r)
    maximum(1:2) do i
        kD = findfirst(<(0), diff(a.points[i][:, 2])); ra = a.points[i][1:kD:end, 1]
        maximum(("p", "rho_d", "E_t", "w", "u", "nu_v")) do n
            va = a.vars[n]; vr = r.vars[n]
            sc = maximum(maximum(abs, view(x, :, va, 1)) for x in a.physical)
            maximum(1:(size(r.points[i], 1)÷kD)) do c
                q = argmin(abs.(ra .- r.points[i][(c-1)*kD+1, NPS_R]))
                maximum(abs, view(r.physical[i], ((c-1)*kD+1):(c*kD), vr, 1) .- view(a.physical[i], ((q-1)*kD+1):(q*kD), va, 1))
            end / sc
        end
    end
end

@testset "RLR border relax C: the nested driver" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        nomix = ["physics.horizontal_mixing.water=false"]
        reset = rcn_run(joinpath(tmp, "reset"), "pair 2:1"; wpp = [1, 1], extra = vcat(nomix, NXR_BOOK))
        on = rcn_run(joinpath(tmp, "on"), "pair 2:1"; wpp = [1, 1], extra = vcat(nomix, NXR_ON))
        # read off the workers, so before the next run replaces their patches
        @testset "the live trio is the blend of the parent's payload and the free fit" begin
            cfg = rcn_cfg(joinpath(tmp, "on"), "pair 2:1"; extra = vcat(nomix, NXR_ON))
            _, topo = build_nest(build_model(cfg)); ni = topo.interfaces[1]
            w = workers()
            P = remotecall_fetch(Core.eval, w[2], Main, :(Scythe.nest_interface_payload($(ni.meta), patch, $(ni.couple_kmax)).border))
            F = remotecall_fetch(Core.eval, w[1], Main, :(Springsteel.compute_free_border_payload($(ni.meta), patch).border))
            nv = ni.meta.nvars
            A = remotecall_fetch(Core.eval, w[1], Main, :([Springsteel._wavenumber_ahat_matrix(patch, v)[(end-2):end, :] for v in 1:$nv]))
            lo = reduce(vcat, [Scythe.nest_payload_wavenumber_slots(ni.meta, k) for k in 0:ni.couple_kmax])
            # condensate is not a spline state under DG: its copy is written after the refit
            # (`fvw_`), so the conserved slots and the wind are what is compared
            for n in ("p", "rho_d", "E_t", "nu_v", "u", "v", "w")
                v = on.vars[n]
                want = 0.1 .* P[:, lo, v] .+ 0.9 .* F[:, lo, v]
                @test maximum(abs, A[v][:, lo] .- want) <= 1e-10 * maximum(abs, F[:, lo, v])
                @test all(iszero, A[v][:, setdiff(1:end, lo)])
            end
        end
        @testset "pair" begin
            nxr_closes(nxr_rows(on.dirs(1), "pair"))
            rcn_check_books(on.dirs(1))
            @test all(x -> all(isfinite, x), on.physical)
            @test on.spectral[1] != reset.spectral[1]
            @test occursin("nest_border_relax: a = 0.9", nxr_log(on.dirs(1)[1]))
            @test !occursin("nest_border_relax: a", nxr_log(on.dirs(1)[2]))         # the parent is no child
            # without the bookings the relaxed border does not close
            r = nxr_rows(rcn_run(joinpath(tmp, "alone"), "pair 2:1"; wpp = [1, 1], extra = vcat(nomix, NXR_ON[1:1])).dirs(1), "pair, no bookings")
            @test r.dry > NXR_TOL.dry && r.energy > NXR_TOL.energy
        end
        @testset "a = 0 is the reset" begin
            z = rcn_run(joinpath(tmp, "zero"), "pair 2:1"; wpp = [1, 1], extra = vcat(nomix, NXR_BOOK, ["numerics.nest_border_relax=0.0"]))
            @test z.spectral == reset.spectral
        end
        @testset "tiled $(wpp)" for wpp in ([2, 1], [1, 2])
            sh = rcn_run(joinpath(tmp, "sh$(wpp[1])"), "pair 2:1"; wpp, extra = vcat(nomix, NXR_ON))
            rm_ = rcn_run(joinpath(tmp, "rm$(wpp[1])"), "pair 2:1"; wpp, transport = :remote, extra = vcat(nomix, NXR_ON))
            @test rm_.spectral == sh.spectral && rm_.physical == sh.physical
            nxr_closes(nxr_rows(sh.dirs(1), "tiled $(wpp)"))
            for v in values(on.vars)
                sc = max(maximum(maximum(abs, view(x, :, v, 1)) for x in on.physical), 1e-30)
                @test maximum(maximum(abs, view(sh.physical[i], :, v, 1) .- view(on.physical[i], :, v, 1)) for i in 1:2) <= 1e-9 * sc
            end
        end
        @testset "$(lab)" for (lab, layout, ex) in (("chain", "chain", nomix), ("chain capped", "chain capped", nomix),
                ("sub-cycled child", "pair 2:1", vcat(nomix, ["timestep.ts_per_patch=[0.25,0.5]"])),
                ("water mixing, constant", "pair 2:1", NWR_CONST), ("water mixing, Smagorinsky, chain", "chain", NWR_SMAG))
            n = layout == "pair 2:1" ? 2 : 3
            r = rcn_run(joinpath(tmp, replace(lab, r"\W+" => "_")), layout; wpp = fill(1, n), extra = vcat(ex, NXR_ON))
            nxr_closes(nxr_rows(r.dirs(1), lab))
            ex[1:1] == nomix ? rcn_check_books(r.dirs(1)) : nwr_check_books(r.dirs(1))
            @test all(x -> all(isfinite, x), r.physical)
        end
        @testset "restart" begin
            ex = vcat(nomix, NXR_ON)
            r = rcn_run(joinpath(tmp, "seg"), "pair 2:1"; wpp = [1, 1], T = 10.0, seg = 5.0, extra = ex)
            foreach(s -> nxr_closes(nxr_rows(r.dirs(s), "restart, segment $(s)")), 1:2)
            @test occursin("the t = 0 trio is blended", nxr_log(r.dirs(2)[1])) && !occursin("the t = 0 trio is blended", nxr_log(r.dirs(1)[1]))
            ck = checkpoint_path(r.dirs(1)[1], 5.0)
            @test Scythe.nest_border_relax_archive(ck) == 0.9
            c1 = Scythe.read_census(r.dirs(1)); c2 = Scythe.read_census(r.dirs(2))
            @test abs(first(c2.rho_d_int) / last(c1.rho_d_int) - 1) < NXR_TOL.dry
            @test abs(first(c2.rho_w_int) / last(c1.rho_w_int) - 1) < NXR_TOL.water
            @test abs(first(c2.E_int) / last(c1.E_int) - 1) < NXR_TOL.energy
            # the same checkpoint continues to the same bits
            cfg = rcn_cfg(joinpath(tmp, "seg"), "pair 2:1"; T = 10.0, seg = 5.0, extra = ex)
            Scythe._run_segment(cfg, 2, ExecutionEnv(workers_per_patch = [1, 1], worker_threads = 1); integrate = integrate_nested_model)
            @test all(Scythe.get_val_from(workers()[i], :(patch.spectral)) == r.spectral[i] for i in 1:2)
        end
        @testset "an axisymmetric state: the axisymmetric grid's relaxed border" begin
            d(x, lab) = nxr_dist(nxr_pulse(joinpath(tmp, "a$(lab)"), "RiRk", x), nxr_pulse(joinpath(tmp, "r$(lab)"), "RLR", x))
            d0 = d(NXR_BOOK, "reset"); d1 = d(NXR_ON, "relax")
            println("  RLR - axisymmetric, largest slot difference: reset $(d0), relaxed $(d1)")
            # both are rounding (1e-11): the reset discards a border difference at every refit, the relaxed
            # border remembers it over 1/(1 - a) = 10 of them
            @test d1 <= 10 * d0
        end
        # k = 10 is the largest coupled wavenumber of this junction, k* = 11 the mode that grew before the cap
        @testset "the ring junction modes still decay" begin
            r = nps_run(joinpath(tmp, "kstar"), "RLR"; wpp = [1, 1], ks = [10, 11], T = 100.0,
                        extra = vcat(NXR_ON, ["numerics.water_transport=dg_condensate"]))
            a(k) = maximum(nps_ring_amp(view(r.physical[i], :, r.vars["u"], 1), r.points[i], 4.0e4, k) for i in 1:2)
            println("  junction modes, relaxed border: amplitude $(r.a0) -> k = 10: $(a(10)), k = 11: $(a(11)) after 100 s")
            # the relaxed border drains the coupled mode more slowly than the reset (0.90 against 0.75 of a0
            # after 100 s); its growth rates over 900 s, all k, are in the record. k* as with the reset
            @test r.a0 > 0.1 && a(10) < 0.95 * r.a0 && a(11) < 0.25 * r.a0
        end
    finally
        rmprocs(added)
    end
end
