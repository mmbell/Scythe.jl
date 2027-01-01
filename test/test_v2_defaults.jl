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
using Logging

v2_errmsg(f) = try
    f()
    ""
catch e
    sprint(showerror, e)
end

const V2_ROOT = normpath(joinpath(@__DIR__, ".."))
const V2_SIM = joinpath(V2_ROOT, "simulations")
# `rel` may name a case file and its overlays, `case.toml|examples/x.toml` (overlays relative to
# the case file's directory)
v2_cfg(rel; set = String[]) = (f = split(rel, '|');
    load_config(joinpath(V2_SIM, f[1]), [joinpath(V2_SIM, dirname(f[1]), x) for x in f[2:end]]...;
                set = ["output.dir=$(tempdir())"; set]))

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

    @testset "(2) config: numerics.water_transport = auto" begin
        @test Scythe.RunConfig().numerics.water_transport === :auto
        mp = Scythe.RunConfig().physics.microphysics
        @test (mp.condensate_transform, mp.rain_transform, mp.rain_number_transform,
               mp.ice_transform) === (:auto, :auto, :auto, :auto)
        @test Scythe.RunConfig().numerics.si_water_slots === :auto
        @test mp.vapor_transform === :bhyp          # the vapor stays a spline slot
        # the library default is unchanged
        @test Scythe.water_transport_mode(Dict{Symbol,Any}()) === :spline

        dg = (water_transport = :dg_condensate, condensate_transform = :none, rain_transform = :none,
              rain_number_transform = :none, ice_transform = :none, si_water_slots = :none)
        sp = (water_transport = :spline, condensate_transform = :bhyp, rain_transform = :bhyp,
              rain_number_transform = :bhyp, ice_transform = :bhyp, si_water_slots = :mass)
        got(o) = (water_transport = Scythe.water_transport_mode(o),
                  condensate_transform = o[:condensate_transform], rain_transform = o[:rain_transform],
                  rain_number_transform = o[:rain_number_transform], ice_transform = o[:ice_transform],
                  si_water_slots = o[:si_water_slots])
        # the shipped cases and examples: which transport each resolves to
        for (rel, want) in (("ocean_2D_rce/scythe_config.toml", dg),
                            ("ocean_2D_rce/scythe_config.toml|examples/full.toml", dg),
                            ("ocean_warm_bubble/scythe_config.toml", dg),
                            ("ocean_warm_bubble/examples/axisym_control.toml", dg),
                            ("ocean_warm_bubble/examples/rrr_120km.toml", dg),
                            ("ocean_warm_bubble_3d/scythe_config.toml", dg),
                            ("ocean_warm_bubble/examples/rlr_smoke.toml", dg),
                            ("ocean_warm_bubble/examples/rlr_60km.toml", dg),
                            ("ocean_warm_bubble/examples/rlr_150km.toml", dg),
                            # nests: DG through the condensate nest register (since 2026-12-14)
                            ("tc_axisym/scythe_config.toml", dg),
                            ("tc_axisym/scythe_config.toml|examples/fine.toml", dg),
                            ("tc_axisym/scythe_config.toml|examples/rlr.toml", dg))
            files = split(rel, '|')
            paths = [joinpath(V2_SIM, files[1]);
                     [joinpath(V2_SIM, dirname(files[1]), f) for f in files[2:end]]]
            cfg = load_config(paths...; set = ["output.dir=$(tempdir())"])
            @testset "$(rel)" begin
                @test got(v2_opts(cfg)) == want
                # every shipped config builds on its default
                @test build_model(cfg) isa Union{ModelParameters,NestedModelParameters}
            end
        end
        # one RLR patch is on the default like every other grid (2026-12-22): no fallback, no warning
        @test !Scythe.resolve_water_transport(v2_cfg("ocean_warm_bubble/examples/rlr_smoke.toml")).fallback
        @test_logs min_level = Logging.Warn build_model(v2_cfg("ocean_warm_bubble/examples/rlr_smoke.toml"))
        # ... with horizontal water mixing too, and with the opt-in axis keys or a ring cap
        for kv in ("physics.horizontal_mixing.water=true", "grid.max_ring_points=16",
                   "numerics.wavenumber_cut=ring_zeros", "numerics.axis_regularity=true")
            cfg = v2_cfg("ocean_warm_bubble/examples/rlr_smoke.toml"; set = [kv])
            @test got(v2_opts(cfg)) == dg
        end
        # an explicit spline on it is the spline configuration auto gave there before
        @test got(v2_opts(v2_cfg("ocean_warm_bubble/examples/rlr_smoke.toml";
                                 set = ["numerics.water_transport=spline"]))) == sp
        # nested RLR with horizontal water mixing stays on the default (the mixing crosses the ring
        # junctions, src/water_transport_rlr_nest_mix.jl), and an explicit DG/FV request builds
        for (wt, mode) in (("auto", :dg_condensate), ("dg_condensate", :dg_condensate),
                           ("fv_condensate", :fv_condensate))
            cfg = v2_cfg("tc_axisym/scythe_config.toml|examples/rlr.toml";
                         set = ["physics.horizontal_mixing.water=true", "numerics.water_transport=$(wt)"])
            @test Scythe.water_transport_mode(v2_opts(cfg)) === mode
            @test !Scythe.resolve_water_transport(cfg).fallback
            m = build_model(cfg)
            @test m isa NestedModelParameters
            @test Scythe.water_transport_mode(m.base.options) === mode
            @test m.base.physical_params[:Khdiff_water] != 0.0
        end
        # an explicit spline request is not a fallback: no warning
        @test_logs min_level = Logging.Warn build_model(v2_cfg("ocean_warm_bubble/examples/rlr_smoke.toml";
                                                              set = ["numerics.water_transport=spline"]))
        # an explicit DG/FV request where it is not built stays refused (the all-water modes on a nest)
        for wt in ("dg", "fv")
            m = v2_errmsg(() -> build_model(v2_cfg("tc_axisym/scythe_config.toml|examples/rlr.toml";
                                                   set = ["numerics.water_transport=$(wt)"])))
            @test occursin("not taken across nest interfaces", m)
        end
        # one RLR patch: an explicit request of the ring-wise condensate transport builds as given
        for wt in ("dg_condensate", "fv_condensate")
            m = build_model(v2_cfg("ocean_warm_bubble/examples/rlr_smoke.toml";
                                   set = ["numerics.water_transport=$(wt)"]))
            @test Scythe.water_transport_mode(m.options) === Symbol(wt)
            @test m.options[:condensate_transform] === :none
        end
        # an explicitly chosen option the DG path refuses: auto falls back, naming the key
        for kv in ("physics.microphysics.condensate_transform=bhyp",
                   "numerics.si_water_slots=mass",
                   "physics.boundary_layer.mynn_edmf=true")
            cfg = load_config(set = [kv])
            @test Scythe.water_transport_mode(v2_opts(cfg)) === :spline
            key = first(split(kv, '='))
            @test_logs (:warn, Regex("SPLINE water.*because:.*" * replace(key, "." => "\\."), "s")) match_mode = :any build_model(cfg)
        end
        # ... and an explicit transport with an explicit incompatible option is refused
        @test occursin("cannot run", v2_errmsg(() -> build_model(load_config(set = [
            "numerics.water_transport=dg_condensate", "physics.microphysics.condensate_transform=bhyp"]))))
        # auto transforms follow an EXPLICIT FV/DG transport too
        o = v2_opts(load_config(set = ["numerics.water_transport=fv_condensate"]))
        @test (o[:water_transport], o[:condensate_transform], o[:si_water_slots]) === (:fv_condensate, :none, :none)
        # ... and an explicit spline
        o = v2_opts(load_config(set = ["numerics.water_transport=spline"]))
        @test !haskey(o, :water_transport)
        @test (o[:condensate_transform], o[:rain_transform], o[:si_water_slots]) === (:bhyp, :bhyp, :mass)
        # the DG defaults that stay as they were
        # (no key written: the library defaults :subcell / :continuous, water_transport_model.jl)
        o = v2_opts(load_config())
        @test !haskey(o, :dg_limiter) && !haskey(o, :wt_ratio_reconstruction)
    end

    @testset "(2) the resolver the benchmarks share" begin
        @test Scythe.water_transport_default("moist_compressible_XZ", "RiRk", 1).mode === :dg_condensate
        @test Scythe.water_transport_default("moist_compressible_axisym", "RiRk", 1).mode === :dg_condensate
        @test Scythe.water_transport_default("moist_compressible_RRR", "RRR", 1).mode === :dg_condensate
        # nests on the slice and the cylinder: the condensate crosses the interfaces through the
        # nest condensate register (src/water_transport_nest.jl), so DG is the default there too
        @test Scythe.water_transport_default("moist_compressible_axisym", "RiRk", 3).mode === :dg_condensate
        @test Scythe.water_transport_default("moist_compressible_XZ", "RiRk", 2).mode === :dg_condensate
        @test Scythe.water_transport_default("moist_compressible_RLR", "RLR", 2).mode === :dg_condensate
        # the 3-D cylinder on one patch too (2026-12-22)
        let r = Scythe.water_transport_default("moist_compressible_RLR", "RLR", 1)
            @test r.mode === :dg_condensate && isempty(r.reasons)
        end
        for (es, g, n, why) in (("moist_compressible_XZ", "RZ", 1, "RZ"),)
            r = Scythe.water_transport_default(es, g, n)
            @test r.mode === :spline
            @test any(s -> occursin(why, s), r.reasons)
        end
    end

    @testset "(3) numerics.dg_limiter: a first-class key, one default on every grid" begin
        def = Scythe.WT_DG_LIMITER_DEFAULT
        @test def === :subcell                  # since 2027-01-01 (mood_outflow before)
        @test Scythe.Numerics().dg_limiter === :subcell
        cases = ("ocean_warm_bubble/scythe_config.toml", "ocean_2D_rce/scythe_config.toml",
                 "ocean_warm_bubble_3d/scythe_config.toml", "tc_axisym/scythe_config.toml",
                 "ocean_warm_bubble/examples/axisym_control.toml", "ocean_warm_bubble/examples/rrr_120km.toml",
                 "ocean_warm_bubble/examples/rlr_smoke.toml", "tc_axisym/examples/rlr_bookings.toml")
        for c in cases
            cfg = v2_cfg(c); m = build_model(cfg)
            o = (m isa Scythe.NestedModelParameters ? m.base : m).options      # one table for every patch of a nest
            @test Scythe.wt_dg_limiter(o) === def && !haskey(o, :dg_limiter)
            @test cfg.numerics.dg_limiter === def && occursin("dg_limiter = \"$(def)\"", Scythe.canonical_toml(cfg))
        end
        # the kernels' own default is the same
        g = Scythe.WTGrid(Scythe.WTAxis(0.0, 6.0e3, 2), Scythe.WTAxis(0.0, 6.0e3, 2))
        @test Scythe.WTWork(g, 1, [Scythe.WTFamily([1])]; reconstruction = :dg).dg_limiter === def
        gr = Scythe.WTRingGrid(12.0e3, 2, [4 + 4i for i in 1:6], zeros(6), Scythe.WTAxis(0.0, 6.0e3, 2))
        @test Scythe.WTRingWork(gr, 1, [Scythe.WTFamily([1])]).dg_limiter === def
        # another value: into the options, into the canonical text, and back from it
        for v in setdiff(Scythe.WT_DG_LIMITERS, (def,))
            cfg = v2_cfg(cases[1]; set = ["numerics.dg_limiter=$(v)"])
            @test v2_opts(cfg)[:dg_limiter] === v
            t = Scythe.canonical_toml(cfg)
            @test occursin("dg_limiter = \"$(v)\"", t)
            f = joinpath(mktempdir(), "c.toml"); write(f, t)
            @test Scythe.canonical_toml(load_config(f)) == t
            # the spelling before the key: the same config
            old = v2_cfg(cases[1]; set = ["extra.options.dg_limiter=$(v)"])
            @test Scythe.canonical_toml(old) == t && Scythe.config_hash(old) == Scythe.config_hash(cfg)
        end
        @test Scythe.canonical_toml(v2_cfg(cases[1]; set = ["numerics.dg_limiter=$(def)"])) ==
              Scythe.canonical_toml(v2_cfg(cases[1])) ==
              Scythe.canonical_toml(v2_cfg(cases[1]; set = ["extra.options.dg_limiter=$(def)"]))
        @test occursin("not recognized", v2_errmsg(() -> v2_cfg(cases[1]; set = ["numerics.dg_limiter=clip"])))
        @test occursin("not recognized", v2_errmsg(() -> v2_cfg(cases[1]; set = ["extra.options.dg_limiter=clip"])))
        @test occursin("same setting", v2_errmsg(() -> v2_cfg(cases[1];
            set = ["numerics.dg_limiter=mood", "extra.options.dg_limiter=none"])))
        # a restart names a checkpoint of another limiter, and only then
        dg = Dict{Symbol,Any}(:water_transport => :dg_condensate)
        note(d, o = dg) = Scythe.dg_limiter_restart_note(d, o, "x_fvw.jld2")
        @test note(Dict("dg_limiter" => String(def))) === nothing === note(Dict())
        @test occursin("numerics.dg_limiter = \"mood\"", note(Dict("dg_limiter" => "mood")))
        @test note(Dict("dg_limiter" => "mood"), Dict{Symbol,Any}(:water_transport => :fv_condensate)) === nothing
    end

    @testset "(4) numerics.wt_ratio_reconstruction: a first-class key, one default on every grid" begin
        def = Scythe.WT_RATIO_DEFAULT; key = "wt_ratio_reconstruction"
        @test def === :continuous               # since 2027-01-01 (limited before)
        @test Scythe.Numerics().wt_ratio_reconstruction === :continuous
        cases = ("ocean_warm_bubble/scythe_config.toml", "ocean_2D_rce/scythe_config.toml",
                 "ocean_warm_bubble_3d/scythe_config.toml", "tc_axisym/scythe_config.toml",
                 "ocean_warm_bubble/examples/axisym_control.toml", "ocean_warm_bubble/examples/rrr_120km.toml",
                 "ocean_warm_bubble/examples/rlr_smoke.toml", "tc_axisym/examples/rlr_bookings.toml")
        for c in cases
            cfg = v2_cfg(c); m = build_model(cfg)
            o = (m isa Scythe.NestedModelParameters ? m.base : m).options
            @test Scythe.wt_ratio_reconstruction(o) === def && !haskey(o, :wt_ratio_reconstruction)
            # always written: a run tree does not follow a later change of the default
            @test occursin("$(key) = \"$(def)\"", Scythe.canonical_toml(cfg))
        end
        # another value: into the options, into the canonical text, and back from it
        for v in setdiff(Scythe.WT_RATIO_SCHEMES, (def,))
            cfg = v2_cfg(cases[1]; set = ["numerics.$(key)=$(v)"])
            @test v2_opts(cfg)[:wt_ratio_reconstruction] === v
            t = Scythe.canonical_toml(cfg); f = joinpath(mktempdir(), "c.toml"); write(f, t)
            @test occursin("$(key) = \"$(v)\"", t) && Scythe.canonical_toml(load_config(f)) == t
            old = v2_cfg(cases[1]; set = ["extra.options.$(key)=$(v)"])         # the spelling before the key
            @test Scythe.canonical_toml(old) == t && Scythe.config_hash(old) == Scythe.config_hash(cfg)
        end
        for k in ("numerics", "extra.options")
            @test occursin("not recognized", v2_errmsg(() -> v2_cfg(cases[1]; set = ["$(k).$(key)=clip"])))
        end
        @test occursin("same setting", v2_errmsg(() -> v2_cfg(cases[1];
            set = ["numerics.$(key)=limited", "extra.options.$(key)=upwind"])))
        # a restart names a checkpoint of another scheme; one without the record was :limited
        note(d, o) = Scythe.wt_ratio_restart_note(d, o, "x_fvw.jld2")
        for mode in (:dg_condensate, :fv_condensate)
            o(v) = Dict{Symbol,Any}(:water_transport => mode, :wt_ratio_reconstruction => v)
            @test note(Dict("wt_ratio_reconstruction" => "continuous"), o(:continuous)) === nothing === note(Dict(), o(:limited))
            @test occursin("$(key) = \"limited\"", note(Dict(), o(:continuous)))
            @test occursin("$(key) = \"continuous\"", note(Dict("wt_ratio_reconstruction" => "continuous"), o(:limited)))
        end
        @test note(Dict(), Dict{Symbol,Any}(:wt_ratio_reconstruction => :continuous)) === nothing     # spline water
    end
end
