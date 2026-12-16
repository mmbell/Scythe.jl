# test/test_nest_interface_bookings.jl -- the opt-in conservative interface bookings of nested
# patches (numerics.nest_interface_bookings = off | conservative, options[:nest_interface_bookings];
# src/nest_interface_bookings.jl).
#
# Each patch's spline dynamics integrate the face flux of its own spline at the junction; the
# relaxed child border makes the two stop cancelling, and both refits make an error at the
# interface (the child's pin, the parent's collar transfer). The bookings keep the child untouched,
# remove the parent's collar transfer where it is made and book the child's face flux and pin error
# on the parent one window late, with the EOS partner in p and Q_ss; the census books what is in
# transit (reference/Scythe_hydrometeor_transport_implementation.tex, the conservative relaxed
# border sections).
#
#   A. in process: the config (default off, no key; written only when on; refusals), the library
#      refusals, the partner primitive (it holds R = E_t - E_implied to second order; at the
#      fixed-temperature energy it is the fixed-temperature booking).
#   B. runs (workers): off is the model without the key, bit for bit; the domain census (with the
#      transit) closes on the tiny x-z and axisymmetric nests (relaxed and reset borders), on three
#      patches, with a sub-cycled child and across a restart.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra

const NIB_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const NIB_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const NIB_RLR = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")

# the tiny 2-patch nests of the interface studies (test_nest_water_refit.jl), DG condensate
nib_tiny(root, T; extra = String[], out = T / 4, bounds = "[0.0,40.0e3,80.0e3]", cells = "[8,4]", seg = 0.0) =
    load_config(NIB_TC; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$(seg)",
        "output.interval=$(out)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.boundaries=$(bounds)", "grid.num_cells=$(cells)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=dg_condensate", "timestep.ts=0.5"], extra))
nib_xz(root, T; extra = String[], out = T / 4) =
    load_config(NIB_OWB; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
        "output.interval=$(out)", "output.restart_interval=$(T)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "initial_conditions.temperature_bubble.xc=30.0e3",
        "initial_conditions.temperature_bubble.xr=10.0e3",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "numerics.water_transport=dg_condensate", "timestep.ts=0.5"], extra))

const NIB_ON = ["numerics.nest_interface_bookings=conservative"]
const NIB_RELAX = ["numerics.nest_border_relax=0.9"]

@testset "nest interface bookings (conservative relaxed border)" begin

@testset "A. configuration, refusals, the partner (in process)" begin
    tmp = mktempdir()
    @testset "config: default off, written only when on" begin
        @test Scythe.Numerics().nest_interface_bookings === :off
        c0 = load_config(NIB_TC; set = ["output.dir=$(tmp)"])          # the shipped 3-nest TC
        @test c0.numerics.nest_interface_bookings === :off
        @test !haskey(Scythe.build_physics(c0)[1], :nest_interface_bookings)
        @test !occursin("nest_interface_bookings", Scythe.canonical_toml(c0))
        m0 = first(build_nest(build_model(c0)))
        @test !haskey(m0[1].options, :nest_interface_bookings)
        @test Scythe.nest_interface_bookings_mode(m0[1].options) === :off
        c1 = load_config(NIB_TC; set = vcat(["output.dir=$(tmp)"], NIB_ON, NIB_RELAX))
        @test Scythe.build_physics(c1)[1][:nest_interface_bookings] === :conservative
        @test occursin("nest_interface_bookings = \"conservative\"", Scythe.canonical_toml(c1))
        m1 = first(build_nest(build_model(c1)))
        @test all(m -> Scythe.nest_interface_bookings_mode(m.options) === :conservative, m1)
        coff = load_config(NIB_TC; set = ["output.dir=$(tmp)", "numerics.nest_interface_bookings=off"])
        @test !haskey(Scythe.build_physics(coff)[1], :nest_interface_bookings)
        # with the reset border (a = 0) it is allowed: the reset's refit errors are booked too
        c2 = load_config(NIB_TC; set = vcat(["output.dir=$(tmp)"], NIB_ON))
        @test Scythe.build_physics(c2)[1][:nest_interface_bookings] === :conservative
    end
    @testset "config refusals" begin
        @test_throws Exception load_config(NIB_TC; set = ["output.dir=$(tmp)", "numerics.nest_interface_bookings=patch"])
        # one patch
        @test_throws ErrorException Scythe.validate(load_config(NIB_TC; set = vcat(["output.dir=$(tmp)",
            "grid.boundaries=[0.0,100.0e3]", "grid.num_cells=[10]"], NIB_ON)))
        # RLR
        @test_throws ErrorException Scythe.validate(load_config(NIB_TC, NIB_RLR; set = vcat(["output.dir=$(tmp)"], NIB_ON)))
        # ... also with the RLR ring caps set (springsteel-1.5); refused by the bookings' own check
        let cap = ["grid.max_ring_points=16"]
            Scythe.validate(load_config(NIB_TC, NIB_RLR; set = vcat(["output.dir=$(tmp)"], cap)))
            for c in (cap, vcat(cap, ["grid.capped_ring_layout=aligned"]))
                err = try
                    Scythe.validate(load_config(NIB_TC, NIB_RLR; set = vcat(["output.dir=$(tmp)"], c, NIB_ON)))
                    nothing
                catch e
                    e
                end
                @test err isa ErrorException && occursin("nest_interface_bookings", err.msg) &&
                      occursin("RiRk", err.msg)
            end
        end
        # exact SI
        @test_throws ErrorException Scythe.validate(load_config(NIB_TC; set = vcat(["output.dir=$(tmp)",
            "numerics.exact_si=true"], NIB_ON)))
        # the refit constraints would correct the same errors a second time
        @test_throws ErrorException Scythe.validate(load_config(NIB_TC; set = vcat(["output.dir=$(tmp)",
            "numerics.nest_mass_refit=profile"], NIB_ON)))
        @test_throws ErrorException Scythe.validate(load_config(NIB_TC; set = vcat(["output.dir=$(tmp)",
            "numerics.nest_water_refit=profile"], NIB_ON)))
        # spline water: the spline condensate's exchange is not booked
        @test_throws ErrorException Scythe.validate(load_config(NIB_TC; set = vcat(["output.dir=$(tmp)",
            "numerics.water_transport=spline"], NIB_ON)))
        # the default stays accepted everywhere
        Scythe.validate(load_config(NIB_TC, NIB_RLR; set = ["output.dir=$(tmp)"]))
    end
    @testset "library refusals" begin
        nm = build_model(nib_tiny(tmp, 8.0))
        nm.base.options[:nest_interface_bookings] = :sideways
        @test_throws ArgumentError build_nest(nm)
        nm.base.options[:nest_interface_bookings] = :conservative
        @test all(m -> Scythe.nest_interface_bookings_mode(m.options) === :conservative, first(build_nest(nm)))
        nm.base.options[:nest_mass_refit] = :local
        @test_throws ArgumentError build_nest(nm)
        delete!(nm.base.options, :nest_mass_refit)
        nm.base.options[:water_transport] = :spline
        @test_throws ArgumentError build_nest(nm)
        nm.base.options[:water_transport] = :dg_condensate
        nm.base.options[:exact_si] = true
        @test_throws ArgumentError build_nest(nm)
    end
    @testset "the partner holds R = E_t - E_implied; fixed-T limit" begin
        Rd, Rv, Cvd, Cvv = Scythe.Rd, Scythe.Rv, Scythe.Cvd, Scythe.Cvv
        g = Scythe.gravity
        Tk = 285.0; rho_d = 1.05; rho_v = 0.012; rho_l = 0.0; rho_i = 0.0; z = 1500.0
        u = 12.0; w = 1.5
        geo = 0.5 * (u^2 + w^2) + g * z
        rho_t = rho_d + rho_v
        E(T, rd, rv, rt) = Scythe.implied_total_energy(T, rd, rv, rho_l, rho_i, rt, geo)
        p = (rho_d * Rd + rho_v * Rv) * Tk
        for (drd, drv, dE) in ((1e-6, 0.0, 3e-1), (0.0, 2e-7, -1e-1), (-3e-6, 1e-7, 2.0), (2e-6, -1e-7, 0.0))
            drt = drd + drv                      # an untransformed vapor: alpha 1, recovered = slot
            dp, dq, dT = Scythe.nest_booking_partner(drd, drv, drt, dE, Tk, rho_d, rho_v, geo,
                                                     Scythe.drho_vsat_dT(Tk, p / 100), Scythe.drho_vsat_dp(Tk, p / 100); hold = :R)
            T1 = Scythe.eos_temperature(p + dp, rho_d + drd, rho_v + drv)
            @test T1 - Tk ≈ dT rtol = 1e-5      # second order: (drho/rho) ~ 3e-6
            # R held: the implied energy moves by dE_t, to second order in the masses
            dEimp = E(T1, rho_d + drd, rho_v + drv, rho_t + drt) - E(Tk, rho_d, rho_v, rho_t)
            @test abs(dEimp - dE) <= 1e-6 * (abs(dE) + 1e3 * (abs(drd) + abs(drv)) * 1e5) + 1e-9
        end
        # dE_t at the fixed-temperature energy of the added masses: dT = 0, dp = T (R_d drd + R_v drv)
        drd = 2e-6; drv = 1e-7; drt = drd + 2 * (drv / 2)
        dE = (Cvd * Tk + geo) * drd + Cvv * Tk * drv + geo * (drt - drd)
        dp, dq, dT = Scythe.nest_booking_partner(drd, drv, drt, dE, Tk, rho_d, rho_v, geo, 0.0, 0.0; hold = :R)
        @test abs(dT) <= 1e-14
        @test dp ≈ Tk * (Rd * drd + Rv * drv) rtol = 1e-12
        @test dq ≈ drv rtol = 1e-12
        # enthalpy booked (the face flux of E_t + p): the air warms, dT = p drho / (rho_d C_vt) / rho
        dE2 = (Cvd * Tk + geo + Rd * Tk) * drd
        _, _, dT2 = Scythe.nest_booking_partner(drd, 0.0, drd, dE2, Tk, rho_d, rho_v, geo, 0.0, 0.0; hold = :R)
        # the bookings' form (fixed temperature): dT = 0 whatever E_t is booked; the EOS increment
        @test Scythe.NEST_BOOKS_HOLD === :T
        dp3, dq3, dT3 = Scythe.nest_booking_partner(drd, drv, drd + 2 * drv, 5.0, Tk, rho_d, rho_v, geo, 1e-3, 2e-8; hold = :T)
        @test dT3 == 0.0
        @test dp3 ≈ Tk * (Rd * drd + Rv * drv) rtol = 1e-14
        @test dq3 ≈ drv - 2e-8 * dp3 rtol = 1e-14
        @test Scythe.eos_temperature(p + dp3, rho_d + drd, rho_v + drv) ≈ Tk rtol = 1e-12
        @test dT2 ≈ Rd * Tk * drd / (rho_d * Cvd + rho_v * Cvv) rtol = 1e-12
    end
end

added = addprocs(3; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe
try
    function nib_run!(cfg)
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
        return [Scythe.segment_patch_dirs(root, s.index, n) for s in plan]
    end
    # the domain census over the patches: the worst per-interval relative budget of each row
    function nib_budgets(dirs)
        c = Scythe.read_census(dirs)
        w(b, I) = maximum(abs.(b[2:end] ./ I[2:end]))
        return (dry = w(c.rho_d_budget, c.rho_d_int), energy = w(c.E_budget, c.E_int),
                water = w(c.rho_w_budget, c.rho_w_int), n = length(c.time))
    end
    bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
    final(dirs, T) = [Scythe.JLD2.load(checkpoint_path(d, T))["spectral"] for d in dirs]
    show(lab, b) = println("nest interface bookings, $(lab), worst interval (dry, energy, water): ",
                           round.((b.dry, b.energy, b.water); sigdigits = 3))
    T = 40.0

    @testset "B1. tiny x-z nest: off bit for bit; relaxed and reset borders close" begin
        d_def = only(nib_run!(nib_xz(mktempdir(), T; extra = NIB_RELAX)))
        d_off = only(nib_run!(nib_xz(mktempdir(), T; extra = vcat(NIB_RELAX, ["numerics.nest_interface_bookings=off"]))))
        d_on = only(nib_run!(nib_xz(mktempdir(), T; extra = vcat(NIB_RELAX, NIB_ON))))
        d_r0 = only(nib_run!(nib_xz(mktempdir(), T; extra = NIB_ON)))
        @test all(bits.(final(d_def, T), final(d_off, T)))
        @test !all(bits.(final(d_def, T), final(d_on, T)))
        bo = nib_budgets(d_off); bb = nib_budgets(d_on); b0 = nib_budgets(d_r0)
        show("tiny x-z a 0.9 off", bo); show("tiny x-z a 0.9 on", bb); show("tiny x-z reset on", b0)
        @test bo.dry > 1e-9 && bo.water > 1e-9
        @test bb.dry < 1e-13 && bb.energy < 1e-13 && bb.water < 1e-12
        @test b0.dry < 1e-13 && b0.energy < 1e-13 && b0.water < 1e-12
        @test any(l -> occursin("nest_interface_bookings cost", l), eachline(joinpath(d_on[2], "scythe_out.log")))
    end

    @testset "B2. tiny axisymmetric nest, and a sub-cycled x-z child" begin
        d_on = only(nib_run!(nib_tiny(mktempdir(), T; extra = vcat(NIB_RELAX, NIB_ON))))
        b = nib_budgets(d_on); show("tiny axi a 0.9 on", b)
        @test b.dry < 1e-12 && b.energy < 1e-12 && b.water < 1e-11
        sub = ["timestep.ts_per_patch=[0.25,0.5]"]
        s_on = only(nib_run!(nib_xz(mktempdir(), T; extra = vcat(sub, NIB_RELAX, NIB_ON))))
        @test any(l -> occursin("2 per parent step", l), eachline(joinpath(s_on[1], "scythe_out.log")))
        bs = nib_budgets(s_on); show("tiny x-z sub-cycled a 0.9 on", bs)
        @test bs.dry < 1e-13 && bs.energy < 1e-13 && bs.water < 1e-12
    end

    @testset "B3. three patches (axisymmetric; the middle patch is a child and a parent)" begin
        d = only(nib_run!(nib_tiny(mktempdir(), T; bounds = "[0.0,20.0e3,60.0e3,100.0e3]", cells = "[8,8,4]",
                                   extra = vcat(NIB_RELAX, NIB_ON))))
        @test length(d) == 3
        b = nib_budgets(d); show("3-patch axi a 0.9 on", b)
        @test b.dry < 1e-12 && b.energy < 1e-12 && b.water < 1e-11
    end

    @testset "B4. a restart carries the bookings in transit" begin
        segs = nib_run!(nib_xz(mktempdir(), T; extra = vcat(NIB_RELAX, NIB_ON, ["run.segment_length=20.0",
                                                                                "output.restart_interval=20.0"])))
        @test length(segs) == 2
        @test any(l -> occursin("bookings in transit", l) && occursin("restored", l),
                  eachline(joinpath(segs[2][2], "scythe_out.log")))
        for s in segs
            b = nib_budgets(s); show("tiny x-z restart segment", b)
            @test b.dry < 1e-13 && b.energy < 1e-13 && b.water < 1e-12
        end
    end
finally
    rmprocs(added)
end

end
