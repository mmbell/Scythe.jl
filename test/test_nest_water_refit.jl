# test/test_nest_water_refit.jl -- the opt-in vapor constraint of nested patches
# (numerics.nest_water_refit = off | profile, options[:nest_water_refit]; src/nest_mass_refit.jl).
#
# The nested water residual is the interface refit error (the parent's collar transfer T and the
# child's pin Pin) acting on the vapor slot, the same error `nest_mass_refit` removes from rho_d
# and E_t (reference/session_2026-11_psd_aerosol/nest_vapor_rootcause/RESULTS.txt, sections 1, 2,
# 4). `profile` holds each patch's refit of the vapor slot to the nominal 2-D integral of its own
# end state with ONE multiplier per patch along the slot's reference profile (the `:profile` form
# of src/nest_mass_refit.jl, on the vapor). A BOOKKEEPING constraint: the border-made error is
# spread over the patch, not cured.
#
#   A. in process: the config (default off, no key; written only when on; refusals); the
#      library refusals; the correction is theta w_z I_nom on the vapor slot (one multiplier,
#      the reference vapor column's k-load) and closes the patch's nominal integral.
#   B. runs (workers): the domain census's water budget closes to rounding on the tiny
#      axisymmetric and x-z nests (with nest_mass_refit = profile and the DG register: dry,
#      energy and water together) and on 3 patches; with a sub-cycled child the refit part is
#      removed and the sub-cycled dynamics' own interface floor (~1e-10) remains; off is the model
#      without the key, bit for bit; the per-patch trace closes every step.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using SharedArrays

const NWR_CB = Springsteel.CubicBSpline
const NWR_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const NWR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const NWR_RLR = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")

# the tiny 2-patch nests of the interface studies (test_nest_condensate_register.jl)
nwr_tiny(root, T; extra = String[], out = T / 2, bounds = "[0.0,40.0e3,80.0e3]", cells = "[8,4]") =
    load_config(NWR_TC; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
        "output.interval=$(out)", "output.restart_interval=$(T)",
        "grid.boundaries=$(bounds)", "grid.num_cells=$(cells)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3",
        "timestep.ts=0.5"], extra))
nwr_xz(root, T; extra = String[], out = T / 2) =
    load_config(NWR_OWB; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
        "output.interval=$(out)", "output.restart_interval=$(T)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "initial_conditions.temperature_bubble.xc=30.0e3",
        "initial_conditions.temperature_bubble.xr=10.0e3",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "timestep.ts=0.5"], extra))

const NWR_ON = ["numerics.nest_water_refit=profile"]
const NWR_BOTH = ["numerics.nest_water_refit=profile", "numerics.nest_mass_refit=profile"]

@testset "nest water refit (vapor constraint)" begin

@testset "A. configuration, refusals, the correction's shape (in process)" begin
    tmp = mktempdir()
    @testset "config: default off, written only when on" begin
        @test Scythe.Numerics().nest_water_refit === :off
        c0 = load_config(NWR_TC; set = ["output.dir=$(tmp)"])          # the shipped 3-nest TC
        @test c0.numerics.nest_water_refit === :off
        @test !haskey(Scythe.build_physics(c0)[1], :nest_water_refit)
        @test !occursin("nest_water_refit", Scythe.canonical_toml(c0))
        m0 = first(build_nest(build_model(c0)))
        @test !haskey(m0[1].options, :nest_water_refit)
        @test Scythe.nest_water_refit_mode(m0[1].options) === :off
        c1 = load_config(NWR_TC; set = vcat(["output.dir=$(tmp)"], NWR_ON))
        @test Scythe.build_physics(c1)[1][:nest_water_refit] === :profile
        @test occursin("nest_water_refit = \"profile\"", Scythe.canonical_toml(c1))
        m1 = first(build_nest(build_model(c1)))
        @test all(m -> Scythe.nest_water_refit_mode(m.options) === :profile, m1)
        # an explicit off is the default (no key)
        coff = load_config(NWR_TC; set = ["output.dir=$(tmp)", "numerics.nest_water_refit=off"])
        @test !haskey(Scythe.build_physics(coff)[1], :nest_water_refit)
        # independent of nest_mass_refit, and both together
        @test Scythe.build_physics(load_config(NWR_TC; set = vcat(["output.dir=$(tmp)"], NWR_BOTH)))[1][:nest_mass_refit] === :profile
    end
    @testset "config refusals" begin
        # only off | profile
        @test_throws Exception load_config(NWR_TC; set = ["output.dir=$(tmp)", "numerics.nest_water_refit=patch"])
        # one patch
        @test_throws ErrorException Scythe.validate(load_config(NWR_TC; set = vcat(["output.dir=$(tmp)",
            "grid.boundaries=[0.0,100.0e3]", "grid.num_cells=[10]"], NWR_ON)))
        # an RLR nest (the dry-mass profile mode refuses it too)
        crl = load_config(NWR_TC, NWR_RLR; set = vcat(["output.dir=$(tmp)"], NWR_ON))
        @test_throws ErrorException Scythe.validate(crl)
        @test_throws ErrorException build_model(crl)
        # the default stays accepted everywhere
        Scythe.validate(load_config(NWR_TC, NWR_RLR; set = ["output.dir=$(tmp)"]))
    end
    @testset "library refusals" begin
        nm = build_model(nwr_tiny(tmp, 8.0))
        nm.base.options[:nest_water_refit] = :sideways
        @test_throws ArgumentError build_nest(nm)
        nm.base.options[:nest_water_refit] = :patch            # profile is the one form built
        @test_throws ArgumentError build_nest(nm)
        nm.base.options[:nest_water_refit] = :profile
        @test all(m -> Scythe.nest_water_refit_mode(m.options) === :profile, first(build_nest(nm)))
        # a set without a pressure reference has no vapor slot to constrain
        base = ModelParameters(ts = 1.0, integration_time = 1.0, output_interval = 1.0,
            equation_set = "LinearAdvection1D", initial_conditions = joinpath(tmp, "x.csv"),
            output_dir = joinpath(tmp, "out"),
            grid_params = GridParameters(geometry = "R", num_cells = 10, iMin = 0.0, iMax = 10.0,
                                         BCL = Dict("u" => NeumannBC()), BCR = Dict("u" => NeumannBC()),
                                         vars = Dict("u" => 1)),
            physical_params = Dict(:c_0 => 0.0, :K => 0.0),
            options = Dict{Symbol,Any}(:nest_water_refit => :profile))
        @test_throws ArgumentError build_nest(NestedModelParameters(boundaries = [0.0, 40.0e3, 120.0e3],
            num_cells = [8, 8], ts = [1.0, 1.0], workers_per_patch = [1, 1], base = base))
    end
    @testset "the mode in the checkpoint; a restart under another mode is noted" begin
        gp1 = first(build_nest(build_model(nwr_tiny(tmp, 8.0))))[1].grid_params
        g = createGrid(gp1)
        mon = ModelParameters(output_dir = joinpath(tmp, "ckpon"), grid_params = gp1,
                              options = Dict{Symbol,Any}(:nest_water_refit => :profile))
        Scythe.write_restart(g, mon, 10.0)
        pon = checkpoint_path(mon.output_dir, 10.0)
        @test Scythe.nest_water_refit_archive_mode(pon) === :profile
        @test Scythe.nest_water_refit_restart_note(pon, :profile, 1) === nothing
        note = Scythe.nest_water_refit_restart_note(pon, :off, 2)
        @test note isa String && occursin("nest 2", note) &&
              occursin("written under nest_water_refit = profile", note) &&
              occursin("applies off", note) && !occursin('\n', note)
        # under the conservative interface bookings (which refuse nest_water_refit != off) the
        # note names both settings that reproduce the archive, never the vapor constraint alone
        noteb = Scythe.nest_water_refit_restart_note(pon, :off, 2; bookings = :conservative)
        @test noteb isa String && occursin("written under nest_water_refit = profile", noteb) &&
              occursin("numerics.nest_interface_bookings = \"off\"", noteb) &&
              occursin("numerics.nest_water_refit = \"profile\"", noteb) && !occursin('\n', noteb)
        @test Scythe.nest_water_refit_restart_note(pon, :off, 2; bookings = :off) == note
        # a checkpoint without the key: written with the constraint off (no key when off)
        moff = ModelParameters(output_dir = joinpath(tmp, "ckpoff"), grid_params = gp1,
                               options = Dict{Symbol,Any}())
        Scythe.write_restart(g, moff, 10.0)
        poff = checkpoint_path(moff.output_dir, 10.0)
        @test !haskey(Scythe.JLD2.load(poff), "nest_water_refit")
        @test Scythe.nest_water_refit_archive_mode(poff) === :off
        @test Scythe.nest_water_refit_restart_note(poff, :off, 1) === nothing
        note = Scythe.nest_water_refit_restart_note(poff, :profile, 1)
        @test note isa String && occursin("nest 1", note) && occursin("off", note) &&
              occursin("applies profile", note) && !occursin('\n', note)
        # not a checkpoint (a CSV initial condition): nothing to compare
        @test Scythe.nest_water_refit_restart_note(joinpath(tmp, "ics.csv"), :profile, 1) === nothing
        # integrate_nested_model prints it beside the nest_mass_refit note
        src = read(joinpath(pkgdir(Scythe), "src", "nesting.jl"), String)
        @test occursin("nest_water_refit_restart_note(models[i].initial_conditions", src)
        @test occursin(r"nest_water_refit_restart_note\(models\[i\]\.initial_conditions, wmode, i;\s*bookings", src)
        @test Scythe.nest_water_refit_restart_note(poff, :off, 1; bookings = :conservative) === nothing
    end
    @testset "the correction: theta w_z I_nom on the vapor slot, closes the nominal integral" begin
        models = first(build_nest(build_model(nwr_tiny(tmp, 8.0; extra = NWR_ON))))
        vname = only(Scythe.nest_water_refit_vars(models[1]))
        @test vname == Scythe.vapor_var_name(models[1].options)
        child = createGrid(models[1].grid_params)
        parent = createGrid(models[2].grid_params)
        gpp = models[2].grid_params
        dxp = (gpp.iMax - gpp.iMin) / gpp.num_cells
        xp = unique(getGridpoints(parent)[:, 1])
        colp = findall(<(gpp.iMin + dxp), xp)
        sides_c = [Scythe.NMRSide(:pin, :right, models[1].grid_params.iMax, Int[])]
        sides_p = [Scythe.NMRSide(:collar, :left, gpp.iMin + dxp, colp)]
        for (grid, model, sides) in ((child, models[1], sides_c), (parent, models[2], sides_p))
            gp = model.grid_params
            v = gp.vars[vname]
            zk = grid.kbasis.data[v].mishPoints
            prof = 1.2e-2 .* exp.(-zk ./ 2.5e3) .+ 1.0e-6      # a vapor-like reference column
            pts = getGridpoints(grid)
            grid.physical[:, v, 1] .= [1.0e-3 * (exp(-((p[1] - 40.0e3) / 15.0e3)^2) * sin(2pi * p[2] / 6.0e3) +
                                                  0.05 * cos(2pi * p[1] / 33.0e3)) for p in eachrow(pts)]
            spectralTransform!(grid)
            B0 = copy(grid.spectral)
            nz = size(grid.ibasis.data, 1); bI = length(grid.ibasis.data[1, v].b)
            if isempty(sides[1].cols)
                for z in 1:nz
                    grid.ibasis.data[z, v].ahat[end-2:end] .= 1.0e-3 .* [0.031, 0.027, 0.012]
                end
            end
            nmr = Scythe.nest_mass_refit_build(grid, model, sides; mode = :profile,
                                               names = [vname], refprof = Dict(vname => prof))
            @test nmr.names == [vname] && nmr.slots == [v]
            W = vec(sum(grid.ibasis.data[1, v]._sb_matrix; dims = 1))
            isempty(sides[1].cols) || Scythe.nest_collar_share!(view(nmr.colshare, :, :, 1), grid, nmr.slots, sides[1].cols, W[sides[1].cols])
            Bm = copy(B0)
            Scythe.nest_mass_refit!(nmr, Bm, grid, 1)
            # only the vapor slot moves
            @test Bm[:, setdiff(1:size(B0, 2), [v])] == B0[:, setdiff(1:size(B0, 2), [v])]
            Inom = view(nmr.D, :, 1, 1, 1)
            Ia(B) = [dot(Inom, NWR_CB.SAtransform(grid.ibasis.data[z, v], Vector(B[((z - 1) * bI + 1):(z * bI), v]))) for z in 1:nz]
            tgt = nmr.target[:, 1]
            scale = sum(abs, tgt)
            @test abs(sum(Ia(Bm)) - sum(tgt)) <= 1e-13 * scale       # the nominal 2-D integral closes
            @test abs(sum(Ia(B0)) - sum(tgt)) > 1e-10 * scale        # the defect it removes
            # the increment: one multiplier times the reference vapor column's k-load
            dB = Bm[:, v] .- B0[:, v]
            wz = grid.kbasis.data[v]._sb_matrix * prof; wz ./= sum(wz)
            lam = nmr.lam[:, 1, 1]
            @test lam ./ wz ≈ fill(lam[1] / wz[1], nz) rtol = 1e-13
            @test all(>(0), lam .* sign(lam[1]))                      # no sign change in z: no bands
            for z in 1:nz
                @test maximum(abs, dB[((z - 1) * bI + 1):(z * bI)] .- lam[z] .* Inom) <=
                      1e-13 * maximum(abs, dB) + 4eps() * maximum(abs, B0[:, v])
            end
            S = SharedArray{Float64}(size(B0)...); S .= B0
            Scythe.nest_mass_refit!(nmr, S, grid, 2)
            @test (@allocated Scythe.nest_mass_refit!(nmr, S, grid, 3)) == 0
        end
    end
end

added = addprocs(3; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe
try
    function nwr_run!(cfg)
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
        return Scythe.segment_patch_dirs(root, 1, n)
    end
    # the domain census over the patches: the worst per-interval relative budget of each row
    function nwr_budgets(dirs)
        c = Scythe.read_census(dirs)
        w(b, I) = maximum(abs.(b[2:end] ./ I[2:end]))
        return (dry = w(c.rho_d_budget, c.rho_d_int), energy = w(c.E_budget, c.E_int),
                water = w(c.rho_w_budget, c.rho_w_int), n = length(c.time))
    end
    bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
    final(dirs, T) = [Scythe.JLD2.load(checkpoint_path(d, T))["spectral"] for d in dirs]
    T = 40.0

    @testset "B1. tiny axisymmetric nest (DG register): off / on / with nest_mass_refit" begin
        d_def = nwr_run!(nwr_tiny(mktempdir(), T))
        d_off = nwr_run!(nwr_tiny(mktempdir(), T; extra = ["numerics.nest_water_refit=off"]))
        d_on = nwr_run!(nwr_tiny(mktempdir(), T; extra = vcat(NWR_ON, ["extra.options.nest_mass_trace=4"])))
        d_mass = nwr_run!(nwr_tiny(mktempdir(), T; extra = ["numerics.nest_mass_refit=profile"]))
        d_both = nwr_run!(nwr_tiny(mktempdir(), T; extra = NWR_BOTH))
        # off is the model without the key, bit for bit
        @test all(bits.(final(d_def, T), final(d_off, T)))
        @test !all(bits.(final(d_def, T), final(d_on, T)))
        b = Dict(k => nwr_budgets(d) for (k, d) in (("off", d_off), ("on", d_on), ("mass", d_mass), ("both", d_both)))
        println("nest water refit, tiny axi nest, worst interval (dry, energy, water): ",
                join(["$(k) $(round.((v.dry, v.energy, v.water); sigdigits = 3))" for (k, v) in b], "; "))
        @test b["off"].n >= 2
        @test b["off"].water > 1e-9                     # the nested water residual it removes
        @test b["on"].water < 1e-11                     # closed (water: vapor constrained, DG condensate conservative)
        @test b["mass"].water > 1e-9                    # nest_mass_refit alone leaves it
        @test b["both"].water < 1e-11 && b["both"].dry < 1e-12
        @test b["both"].energy <= b["mass"].energy * 1.01 + 1e-12   # the vapor constraint adds nothing to E_t
        # the per-patch trace (the water instance writes nest_water_trace.*): every step closes
        for d in d_on
            tr = Scythe.read_nest_mass_trace(d; prefix = "nest_water")
            @test tr.hdr["mode"] == "profile"
            s = tr.slots[only(keys(tr.slots))]
            sc = maximum(abs, s.target)
            @test maximum(abs, s.Fa_new .- s.target) <= 1e-13 * sc
            @test maximum(abs, s.Fa_fit .- s.target) > 1e-13 * sc
        end
        # the two instances write separate traces (the dry one runs off here, observation only)
        @test isfile(joinpath(d_on[1], "nest_water_trace.bin")) && isfile(joinpath(d_on[1], "nest_mass_trace.bin"))
        @test Scythe.read_nest_mass_trace(d_on[1]).hdr["mode"] == "off"
    end

    @testset "B2. tiny x-z nest: one step ratio, and a sub-cycled child (n_sub = 2)" begin
        d_off = nwr_run!(nwr_xz(mktempdir(), T))
        d_both = nwr_run!(nwr_xz(mktempdir(), T; extra = NWR_BOTH))
        bo = nwr_budgets(d_off); bb = nwr_budgets(d_both)
        println("nest water refit, tiny x-z nest, worst interval (dry, energy, water): off ",
                round.((bo.dry, bo.energy, bo.water); sigdigits = 3), "; both ",
                round.((bb.dry, bb.energy, bb.water); sigdigits = 3))
        @test bo.water > 1e-9
        @test bb.water < 1e-13 && bb.dry < 1e-13 && bb.energy < 1e-13
        # sub-cycled: the refit constraints close each patch's refit as before, but the nested
        # dynamics of a sub-cycled child (its border trio time-interpolated over the parent step)
        # leave a floor of their own across the interface -- measured 4.3e-11 dry / 4.2e-11
        # energy with nest_mass_refit = profile ALONE (integration_2026-12-15 RESULTS.txt), and the
        # vapor's share of it with both on (6.4e-10, the vapor's interface structure). The vapor
        # constraint removes the refit part (1.9e-3) and leaves that floor; it does not add to it.
        sub = ["timestep.ts_per_patch=[0.25,0.5]"]
        s_off = nwr_run!(nwr_xz(mktempdir(), T; extra = sub))
        s_both = nwr_run!(nwr_xz(mktempdir(), T; extra = vcat(sub, NWR_BOTH)))
        so = nwr_budgets(s_off); sb = nwr_budgets(s_both)
        println("nest water refit, tiny x-z nest sub-cycled, worst interval (dry, energy, water): off ",
                round.((so.dry, so.energy, so.water); sigdigits = 3), "; both ",
                round.((sb.dry, sb.energy, sb.water); sigdigits = 3))
        @test any(l -> occursin("2 per parent step", l), eachline(joinpath(s_both[1], "scythe_out.log")))
        @test so.water > 1e-9
        @test sb.water < 1e-5 * so.water
        @test sb.dry < 1e-9 && sb.energy < 1e-9
    end

    @testset "B3. three patches (axisymmetric)" begin
        d = nwr_run!(nwr_tiny(mktempdir(), T; bounds = "[0.0,20.0e3,40.0e3,80.0e3]", cells = "[8,4,4]",
                              extra = NWR_BOTH))
        @test length(d) == 3
        b = nwr_budgets(d)
        println("nest water refit, 3-patch axi nest, worst interval (dry, energy, water): ",
                round.((b.dry, b.energy, b.water); sigdigits = 3))
        @test b.water < 1e-11 && b.dry < 1e-12
    end
finally
    rmprocs(added)
end

end
