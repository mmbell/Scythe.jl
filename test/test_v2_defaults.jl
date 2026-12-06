# test/test_v2_defaults.jl -- the two v2.0.0 default changes and how each default RESOLVES.
#
# (1) The vertical semi-implicit Helmholtz in the Dirichlet subspace of the cubic B-spline
#     (`options[:si_constrained_galerkin]`, config `numerics.si_constrained_galerkin`): ON by
#     default wherever it applies (a moist-compressible set on a cubic B-spline vertical, not
#     under `exact_si`). Where it cannot apply (exact_si, a Chebyshev vertical, the legacy
#     equation sets) the DEFAULT resolves to the row-replacement solve without an error, and an
#     EXPLICIT request there is refused. `false`/`"off"` keeps the row-replacement solve
#     selectable (bitwise: test_driver_stages.jl's `*_si_rowrep` arms carry the pre-flip goldens).
# (2) The condensate transport `numerics.water_transport = "auto"` (the config default):
#     `dg_condensate` where the FV/DG transport is implemented (moist_compressible_XZ and
#     _axisym on RiRk, moist_compressible_RRR; one patch) and nothing the configuration asks
#     for is refused with it; the spline water otherwise, with ONE printed warning naming why.
#     The FV-carried slots' transforms and `si_water_slots` default to "auto" and follow the
#     resolved transport (none under FV/DG, bhyp / mass under the spline). The library
#     `options` default stays `:spline` (the tke_transform precedent: config default on, the
#     legacy overlays pin the old value).

using Test
using Scythe
using Springsteel
using JLD2

v2_errmsg(f) = try
    f()
    ""
catch e
    sprint(showerror, e)
end

const V2_ROOT = normpath(joinpath(@__DIR__, ".."))
const V2_SIM = joinpath(V2_ROOT, "simulations")
v2_cfg(rel; set = String[]) = load_config(joinpath(V2_SIM, rel); set = ["output.dir=$(tempdir())"; set])

"Resolve, quietly, the options a config builds (the transport warning is tested separately)."
v2_opts(cfg) = first(Scythe.build_physics(cfg))

@testset "v2.0.0 defaults: SI constrained Galerkin and DG condensate" begin

    @testset "(1) library: options[:si_constrained_galerkin] absent resolves by applicability" begin
        vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))
        bc = Dict(v => NeumannBC() for v in keys(vars))
        gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
            kMin = 0.0, kMax = 5000.0, num_cells_k = 20, BCL = bc, BCR = bc, BCB = bc,
            BCT = bc, vars = vars)
        gpz = GridParameters(geometry = "RZ", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
            kMin = 0.0, kMax = 5000.0, kDim = 20, BCL = bc, BCR = bc, BCB = bc, BCT = bc,
            vars = vars)
        mk(eq, opts; g = gp) = ModelParameters(ts = 0.3, integration_time = 1.0,
            output_interval = 1.0, equation_set = eq, grid_params = g, options = opts)
        none = Dict{Symbol,Any}()
        # applies: the default is ON
        @test Scythe._si_constrained(mk("moist_compressible_XZ", none))
        @test Scythe._si_constrained(mk("moist_compressible_axisym", none))
        # cannot apply: the DEFAULT resolves off, silently (no refusal)
        for m in (mk("moist_compressible_XZ", Dict{Symbol,Any}(:exact_si => true)),
                  mk("moist_compressible_XZ", none; g = gpz),
                  mk("Twoway_PV_mixing", none))
            @test !Scythe._si_constrained(m)
            @test Scythe.validate_si_constrained_galerkin(m) === nothing
        end
        # explicit false: the row-replacement solve, anywhere
        off = Dict{Symbol,Any}(:si_constrained_galerkin => false)
        @test !Scythe._si_constrained(mk("moist_compressible_XZ", off))
        @test Scythe.validate_si_constrained_galerkin(mk("moist_compressible_XZ", off)) === nothing
        @test Scythe.validate_si_constrained_galerkin(
            mk("moist_compressible_XZ", merge(off, Dict{Symbol,Any}(:exact_si => true)))) === nothing
        # explicit true where it cannot apply: still refused
        on = Dict{Symbol,Any}(:si_constrained_galerkin => true)
        @test_throws ErrorException Scythe.validate_si_constrained_galerkin(
            mk("moist_compressible_XZ", merge(on, Dict{Symbol,Any}(:exact_si => true))))
        @test_throws ErrorException Scythe.validate_si_constrained_galerkin(
            mk("moist_compressible_XZ", on; g = gpz))
        @test_throws ErrorException Scythe.validate_si_constrained_galerkin(mk("Twoway_PV_mixing", on))
    end

    @testset "(1) config: numerics.si_constrained_galerkin" begin
        @test :si_constrained_galerkin in fieldnames(Scythe.Numerics)
        @test Scythe.RunConfig().numerics.si_constrained_galerkin === :auto
        @test haskey(Scythe.OWNED_OPTION_KEYS, :si_constrained_galerkin)
        @test occursin("numerics.si_constrained_galerkin",
                       v2_errmsg(() -> load_config(set = ["numerics.si_constrained_galerkin=maybe"])))
        # one way to set it
        @test occursin("numerics.si_constrained_galerkin",
                       v2_errmsg(() -> load_config(set = ["extra.options.si_constrained_galerkin=true"])))
        # auto writes no key (the library resolves it the same way); on/off write the Bool
        @test !haskey(v2_opts(load_config()), :si_constrained_galerkin)
        @test v2_opts(load_config(set = ["numerics.si_constrained_galerkin=on"]))[:si_constrained_galerkin] === true
        @test v2_opts(load_config(set = ["numerics.si_constrained_galerkin=off"]))[:si_constrained_galerkin] === false
        # the default build applies it on every geometry it can (XZ, axisym, RLR, RRR, nests)
        for (rel, set) in (("ocean_2D_rce/scythe_config.toml", String[]),
                           ("ocean_warm_bubble/scythe_config.toml", String[]),
                           ("ocean_warm_bubble_3d/scythe_config.toml", String[]),
                           ("ocean_warm_bubble/examples/axisym_control.toml", String[]),
                           ("ocean_warm_bubble/examples/rlr_smoke.toml", String[]))
            m = build_model(v2_cfg(rel; set))
            @test Scythe._si_constrained(m)
        end
        nest = build_model(v2_cfg("tc_axisym/scythe_config.toml"))
        models, _ = Scythe.build_nest(nest)
        @test all(Scythe._si_constrained, models)
        # exact_si: the default resolves off without an error; an explicit "on" is refused
        xsi = ["numerics.exact_si=true", "numerics.state_dependent_si=false",
               "numerics.water_transport=spline"]
        @test !Scythe._si_constrained(build_model(load_config(set = xsi)))
        @test occursin("si_constrained_galerkin",
                       v2_errmsg(() -> build_model(load_config(set = [xsi; "numerics.si_constrained_galerkin=on"]))))
        # a Chebyshev vertical: the same
        rz = ["grid.geometry=RZ", "numerics.water_transport=spline"]
        @test !Scythe._si_constrained(build_model(load_config(set = rz)))
        @test occursin("si_constrained_galerkin",
                       v2_errmsg(() -> build_model(load_config(set = [rz; "numerics.si_constrained_galerkin=on"]))))
        # "off" is the row-replacement solve on the production grid
        @test !Scythe._si_constrained(build_model(load_config(set = ["numerics.si_constrained_galerkin=off"])))
    end

    @testset "(1) restart: a mismatched si_constrained_galerkin is refused" begin
        mktempdir() do dir
            vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))
            bc = Dict(v => NeumannBC() for v in keys(vars))
            gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
                kMin = 0.0, kMax = 5000.0, num_cells_k = 20, BCL = bc, BCR = bc, BCB = bc,
                BCT = bc, vars = vars)
            ic = joinpath(dir, "3600.0.jld2")
            touch(ic)
            mk(opts) = ModelParameters(ts = 0.3, integration_time = 1.0, output_interval = 1.0,
                equation_set = "moist_compressible_XZ", grid_params = gp,
                initial_conditions = ic, options = opts)
            side(; kw...) = JLD2.jldsave(Scythe.restart_state_path(ic); version = Scythe.RESTART_STATE_VERSION,
                step = 10, ts = 0.3, equation_set = "moist_compressible_XZ", start_hour = NaN,
                tile_sigs = Dict{String,Any}[], kw...)
            on, off = Dict{Symbol,Any}(), Dict{Symbol,Any}(:si_constrained_galerkin => false)
            # recorded and equal: the probe goes on (here to the empty tiling, which matches)
            side(si_constrained_galerkin = true)
            @test Scythe.restart_state_probe(mk(on), []) !== nothing
            @test occursin("si_constrained_galerkin", v2_errmsg(() -> Scythe.restart_state_probe(mk(off), [])))
            side(si_constrained_galerkin = false)
            @test Scythe.restart_state_probe(mk(off), []) !== nothing
            @test occursin("si_constrained_galerkin", v2_errmsg(() -> Scythe.restart_state_probe(mk(on), [])))
            # a sidecar from before the key was written by the row-replacement solve
            side()
            @test Scythe.restart_state_probe(mk(off), []) !== nothing
            @test occursin("si_constrained_galerkin", v2_errmsg(() -> Scythe.restart_state_probe(mk(on), [])))
        end
    end

end
