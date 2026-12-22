# test_nest_condensate_register_rlr.jl -- stage R2 of the RLR nest condensate register: the FV/DG
# condensate across the junctions of a nested RLR run (the ring kernel is
# test_water_transport_rlr_register.jl's; the model side src/water_transport_rlr_nest_model.jl, driven
# by src/nesting.jl).
#
# (1) the configuration: `auto` is dg_condensate on nested RLR (with horizontal water mixing:
#     test_nest_water_mixing_rlr.jl);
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

isdefined(@__MODULE__, :rcn_run) || include("rlr_nest_driver_helpers.jl")

# ── (1) ──────────────────────────────────────────────────────────────────────────────────────

@testset "RLR nest register (1): configuration" begin
    tmp = mktempdir(); none = Dict{Symbol,Float64}()
    @test isempty(Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", RCN_OPTS, none))
    @test !isempty(Scythe.nest_fvw_refusals("moist_compressible_RRR", "RRR", RCN_OPTS, none))
    nomix = ["physics.horizontal_mixing.water=false"]
    r = Scythe.resolve_water_transport(rcn_cfg(tmp, "chain"; wt = "auto", extra = nomix))
    @test r.water_transport === :dg_condensate && !r.fallback
    @test build_model(rcn_cfg(tmp, "chain"; extra = nomix)) isa Scythe.NestedModelParameters
end

# ── (2) ──────────────────────────────────────────────────────────────────────────────────────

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
            r = Scythe.read_census(one.dirs(1))
            # (a sanity limit only, 1e-7 of the mass: the row holds the spline slots' interface refit, not
            # the register; the control below and the books above are the tests)
            @test maximum(abs, r.rho_d_budget) <= 1.0e-7 * 8.9e3 * π * 1.2e5^2
        end
        # The decisive control of the domain census. Its rows do not close to rounding on a nest, whichever
        # water: the border refits of the spline slots (dry air, energy, vapor) stay in them, and once
        # there is condensate the two transports' flows differ (reference: rlr_nest_census). Without condensate,
        # with condensation off and the same semi-implicit slaving of the vapor, nothing distinguishes the
        # two runs: whatever the DG path wrote into a spline slot or a census row would show, exactly.
        @testset "no condensate: DG and spline runs are identical" begin
            dry = vcat(nomix, ["physics.microphysics.condensation=false", "numerics.si_water_slots=none"])
            dg = rcn_run(joinpath(tmp, "dry_dg"), "pair 2:1"; wpp = [1, 1], extra = dry, A = 0.0)
            sp = rcn_run(joinpath(tmp, "dry_sp"), "pair 2:1"; wpp = [1, 1], wt = "spline", extra = dry, A = 0.0)
            r = Scythe.read_census(dg.dirs(1)); q = Scythe.read_census(sp.dirs(1))
            @test Set(propertynames(r)) == Set(propertynames(q))
            @test all(isequal(getproperty(r, k), getproperty(q, k)) for k in propertynames(r))
            println("  no condensate, dry census row: DG $(r.rho_d_budget), spline $(q.rho_d_budget)")
            @test any(!=(0.0), r.rho_d_budget)                     # the row is not trivially zero
            both = sort(collect(intersect(keys(dg.vars), keys(sp.vars))))
            @test all(v -> v in both, ("rho_d", "E_t", "u", "v", "w"))
            for v in both, i in 1:2
                @test view(dg.physical[i], :, dg.vars[v], 1) == view(sp.physical[i], :, sp.vars[v], 1)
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
