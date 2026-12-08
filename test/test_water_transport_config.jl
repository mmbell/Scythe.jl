# test_water_transport_config.jl -- the FV water transport through the run configuration
# (numerics.water_transport): the refusals raised on the master at config build (before any
# worker is spawned), the positivity rule under FV, and the segment driver's checkpoint
# discovery next to FV sidecars.

using Test
using Scythe

wtc_errmsg(f) = try
    f()
    ""
catch e
    sprint(showerror, e)
end

# A runnable FV configuration: every FV slot untransformed and unslaved; the default boundary
# layer (MYNN, its condensate mixed by the FV diffusion) and surface fluxes.
const WTC_FV_OK = ["numerics.water_transport=fv_condensate",
                   "physics.microphysics.condensate_transform=none",
                   "physics.microphysics.rain_transform=none",
                   "physics.microphysics.rain_number_transform=none",
                   "physics.microphysics.ice_transform=none",
                   "numerics.si_water_slots=none"]

wtc_set(base, kv...) = vcat(filter(s -> !any(k -> startswith(s, first(split(k, '=')) * "="), kv), base),
                            collect(kv))

@testset "water transport through the config (numerics.water_transport)" begin
    @testset "the typed field" begin
        # (the v2.0.0 default "auto" resolves to dg_condensate where it is built;
        # test/test_v2_defaults.jl)
        @test Scythe.RunConfig().numerics.water_transport === :auto
        @test :water_transport in fieldnames(Scythe.Numerics)
        @test haskey(Scythe.OWNED_OPTION_KEYS, :water_transport)
        # an unknown mode dies at load, naming the field
        @test occursin("numerics.water_transport",
                       wtc_errmsg(() -> load_config(set = ["numerics.water_transport=weno"])))
        # the escape hatch cannot set it a second way
        @test occursin("numerics.water_transport",
                       wtc_errmsg(() -> load_config(set = ["extra.options.water_transport=\"fv_condensate\""])))
        # :spline writes no key at all (a spline build has the options it had before the key)
        o, _ = Scythe.build_physics(load_config(set = ["numerics.water_transport=spline"]))
        @test !haskey(o, :water_transport)
        o, _ = Scythe.build_physics(load_config())
        @test o[:water_transport] === :dg_condensate
        o, _ = Scythe.build_physics(load_config(set = WTC_FV_OK))
        @test o[:water_transport] === :fv_condensate
    end

    @testset "refusals at config build, all at once, named by config field" begin
        # the pre-v2.0.0 production values (bhyp transforms, si_water_slots = mass), set
        # explicitly (their "auto" defaults follow the transport), with MYNN, under FV
        m = wtc_errmsg(() -> build_model(load_config(set = ["numerics.water_transport=fv_condensate",
            "physics.microphysics.condensate_transform=bhyp", "physics.microphysics.rain_transform=bhyp",
            "physics.microphysics.rain_number_transform=bhyp", "physics.microphysics.ice_transform=bhyp",
            "numerics.si_water_slots=mass"])))
        @test occursin("numerics.water_transport = \"fv_condensate\" cannot run", m)
        for k in ("physics.microphysics.condensate_transform = \"none\"",
                  "physics.microphysics.rain_transform = \"none\"",
                  "physics.microphysics.rain_number_transform = \"none\"",
                  "physics.microphysics.ice_transform = \"none\"",
                  "numerics.si_water_slots = \"none\"")
            @test occursin(k, m)
        end
        # MYNN is coupled (its condensate legs are the FV diffusion's); its plumes are not
        @test !occursin("physics.boundary_layer.scheme", m)
        me = wtc_errmsg(() -> build_model(load_config(set = wtc_set(WTC_FV_OK, "physics.boundary_layer.mynn_edmf=true"))))
        @test occursin("physics.boundary_layer.mynn_edmf = false", me)
        # the vapor transform is fine under :fv_condensate ...
        @test !occursin("vapor_transform", m)
        # ... and refused under the all-water :fv
        m2 = wtc_errmsg(() -> build_model(load_config(set = wtc_set(WTC_FV_OK, "numerics.water_transport=fv"))))
        @test occursin("physics.microphysics.vapor_transform = \"none\"", m2)
        # Louis, exact SI, horizontal SI (horizontal water mixing is no longer refused under the
        # condensate modes: the FV/DG condensate is mixed by the sub-cell face-flux diffusion;
        # it is refused only with the vapor on FV/DG, below)
        for (kv, key) in (("physics.boundary_layer.scheme=louis", "physics.boundary_layer.scheme"),
                          ("numerics.exact_si=true", "numerics.exact_si"),
                          ("numerics.horizontal_semiimplicit=true", "numerics.horizontal_semiimplicit"))
            set = wtc_set(WTC_FV_OK, kv)
            kv == "numerics.exact_si=true" && push!(set, "numerics.state_dependent_si=false")
            kv == "physics.horizontal_mixing.water=true" && push!(set, "physics.horizontal_mixing.scheme=smagorinsky")
            kv == "physics.boundary_layer.scheme=louis" && (set = wtc_set(set, "physics.microphysics.ice=none",
                                                                          "physics.microphysics.rain_moments=1"))
            kv == "physics.horizontal_mixing.water=true" || kv == "physics.boundary_layer.scheme=louis" ||
                (set = wtc_set(set, "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false"))
            mm = wtc_errmsg(() -> build_model(load_config(set = set)))
            @test occursin("cannot run", mm) && occursin(key, mm)
        end
        hmw = wtc_set(WTC_FV_OK, "physics.horizontal_mixing.scheme=smagorinsky",
                      "physics.horizontal_mixing.water=true")
        @test Scythe.water_transport_mode(build_model(load_config(set = hmw)).options) === :fv_condensate
        mh = wtc_errmsg(() -> build_model(load_config(set = wtc_set(hmw, "numerics.water_transport=fv",
                                                                   "physics.microphysics.vapor_transform=none"))))
        @test occursin("cannot run", mh) && occursin("physics.horizontal_mixing.water", mh)
        # geometry and patch count: what only the config knows
        mg = wtc_errmsg(() -> build_model(load_config(set = wtc_set(WTC_FV_OK, "grid.geometry=RZ"))))
        @test occursin("grid.geometry", mg)
        # the runnable configuration builds
        model = build_model(load_config(set = WTC_FV_OK))
        @test Scythe.water_transport_mode(model.options) === :fv_condensate
    end

    @testset "positivity: no bound on an FV-carried slot" begin
        # walls + the untransformed rain slot: the spline path bounds rho_r on i and k ...
        spl = ["physics.microphysics.rain_transform=none", "boundary_conditions.lateral=walls",
               "numerics.water_transport=spline"]
        m_spl = build_model(load_config(set = spl))
        @test haskey(m_spl.grid_params.positivity, "rho_r")
        # ... the FV path carries rho_r as the projected copy of a non-negative FV state:
        # no bound (it would only reshape the copy's derivatives)
        m_fv = build_model(load_config(set = wtc_set(WTC_FV_OK, "boundary_conditions.lateral=walls")))
        @test !haskey(m_fv.grid_params.positivity, "rho_r")
        @test isempty(m_fv.grid_params.positivity)
    end

    @testset "segment checkpoints are never the FV sidecar" begin
        mktempdir() do root
            d = joinpath(root, "seg_01")
            mkpath(d)
            touch(checkpoint_path(d, 300.0))
            sleep(0.05)
            touch(Scythe.fvw_sidecar_path(checkpoint_path(d, 300.0)))   # newest file
            # the expected name missing -> the newest CHECKPOINT, not the sidecar
            p = @test_logs (:warn, r"not found") Scythe.find_segment_checkpoints([d], 600.0)
            @test p == [checkpoint_path(d, 300.0)]
            # a directory holding only a sidecar has no checkpoint
            e = joinpath(root, "seg_02")
            mkpath(e)
            touch(Scythe.fvw_sidecar_path(checkpoint_path(e, 300.0)))
            @test occursin("no .jld2 checkpoint",
                           wtc_errmsg(() -> Scythe.find_segment_checkpoints([e], 600.0)))
        end
    end
end
