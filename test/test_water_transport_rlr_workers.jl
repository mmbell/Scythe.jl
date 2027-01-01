using Test
using Springsteel
using Scythe
using CSV
using DataFrames
using Distributed

# The ring-wise condensate transport on the 3-D cylinder through the run driver
# (run_simulation, `numerics.water_transport` explicit: both condensate modes). One worker against
# two radial tiles on two worker processes (integrate_model; the FV patch arrays are
# SharedArrays and the transport runs on the time-loop process over the whole patch, a tile's
# rows a window of the patch's: `fvw_tile_rowstart` = kDim·Σ_{i<i1} N_i + 1 on RLR), and the
# ring symmetry of an axis-centred bubble. 30 steps at ts 0.5 s, the default physics (ice +
# MYNN + two-moment rain), f = 0.

const W3L_SOUNDING = "@scythe/benchmarks/reference_data/o01_rainfall/dunion_MT_hum90.ref"

function w3l_toml(name, outdir, mode; lim = "", cap = 0)
    options = isempty(lim) ? "" : "[extra.options]\ndg_limiter = \"$(lim)\""
    ringcap = cap == 0 ? "" : "max_ring_points = $(cap)"
    return """
    [run]
    name             = "$name"
    equation_set     = "moist_compressible_RLR"
    integration_time = 15.0
    segment_length   = 0.0

    [output]
    dir      = "$outdir"
    interval = 15.0
    formats  = ["csv"]
    sidecars = false

    [grid]
    geometry     = "RLR"
    boundaries   = [0.0, 24.0e3]
    num_cells    = [6]
    z_top        = 4000.0
    num_cells_k  = 8
    $ringcap

    [boundary_conditions]
    lateral = "walls"

    [timestep]
    ts = 0.5

    [reference_state]
    sounding = "$W3L_SOUNDING"

    [initial_conditions]
    method = "temperature_bubble"

    [initial_conditions.temperature_bubble]
    xc     = 0.0
    xr     = 8.0e3
    zc     = 500.0
    zr     = 1000.0
    dT_max = 3.0

    [environment]
    f_latitude = 0.0
    sst        = 302.65

    [physics.radiation]
    scheme = "none"

    [numerics]
    water_transport = "$mode"

    $options
    """
end

# Seed a cloud sheet, a rain blob (with number) and ice aloft centred on the axis (so the
# problem is axisymmetric), into the case's ics.csv; E_t raised by each condensate's energy.
function w3l_seed!(path::String, model)
    df = CSV.read(path, DataFrame)
    for g in 1:size(df, 1)
        r = df[g, "r"]; z = df[g, "z"]
        T = 300.0 - 0.0065 * z
        d2 = (r / 5000.0)^2
        rc = 1.0e-3 * exp(-((z - 1500.0) / 400.0)^2 - d2)
        rr = 1.0e-3 * exp(-((z - 2500.0) / 500.0)^2 - d2)
        qi = 3.0e-4 * exp(-((z - 3200.0) / 400.0)^2 - d2)
        df[g, "rho_c"] += rc; df[g, "rho_r"] += rr; df[g, "n_r"] += rr / 1.0e-7
        # a realizable population: solid spheres of 1e-6 kg (test_water_transport_rrr_workers.jl)
        ni = qi / 1.0e-6; vi = Scythe._ice_nucleation_volume(qi, ni)
        df[g, "rho_i1"] += qi; df[g, "n_i1"] += ni; df[g, "a_i1"] += vi; df[g, "c_i1"] += vi
        df[g, "E_t"] += (rc + rr) * ((Scythe.Cpv * T) - Scythe.L_v(T) + 9.81 * z) +
                        qi * ((Scythe.Cpv * T) - Scythe.L_s(T) + 9.81 * z)
    end
    CSV.write(path, df)
    return path
end

function w3l_inprocess(model)
    w = [myid()]
    patch = initialize_model(model, w)
    wait(Scythe.save_at(w[1], :patch, patch))
    ctx = Scythe.netcdf_output_context(patch, model)
    run_model(patch, model, w; ctx = ctx)
    finalize_model(patch, model; ctx = ctx, workerids = w)
    return nothing
end

function w3l_run(tmp, name, mode; integrate = w3l_inprocess, kw...)
    out = joinpath(tmp, name)
    p = joinpath(tmp, "$(name).toml")
    write(p, w3l_toml(name, out, mode; kw...))
    cfg = load_config(p)
    plan = Scythe.segment_plan(cfg)
    mkpath(out)
    model1 = build_model(cfg; segment = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, out, 1),)))
    @test Scythe.water_transport_mode(model1.options) === Symbol(mode)
    vars = first.(sort(collect(model1.grid_params.vars), by = last))
    redirect_stdout(devnull) do
        initialize_case!(cfg, model1)
    end
    w3l_seed!(joinpath(out, "ics.csv"), model1)
    t = @elapsed Scythe._run_segment(cfg, 1, ExecutionEnv(); integrate)
    println("RLR water transport $(name): $(round(t; digits = 1)) s")
    seg = joinpath(out, "seg_01")
    files = filter(f -> endswith(f, "_physical.csv"), readdir(seg))
    tags = [parse(Float64, replace(f, "_physical.csv" => "")) for f in files]
    df = CSV.read(joinpath(seg, files[argmax(tags)]), DataFrame)
    return (df = df, vars = vars, t = maximum(tags))
end

const W3L_OK = hasmethod(Scythe.Springsteel.tileTransform!,
    Tuple{Scythe.SharedArray{Float64}, Scythe.RLR_Grid, Array{Float64}, Array{Float64}})

W3L_OK && @testset "RLR ring-wise condensate through the run driver (1 vs 2 workers, ring symmetry)" begin
    tmp = mktempdir()
    dg1 = w3l_run(tmp, "dg1", "dg_condensate"; lim = "mood_outflow")      # the default until 2027-01-01
    # the sub-cell blend (the default), on the full rings and on capped ones
    sub1 = w3l_run(tmp, "sub1", "dg_condensate"; lim = "subcell")
    cap1 = w3l_run(tmp, "cap1", "dg_condensate"; lim = "subcell", cap = 16)
    added = addprocs(2; exeflags = ["--project=$(Base.active_project())"])
    dg2, sub2, sub2r, cap2 = try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        (w3l_run(tmp, "dg2", "dg_condensate"; integrate = integrate_model, lim = "mood_outflow"),
         w3l_run(tmp, "sub2", "dg_condensate"; integrate = integrate_model, lim = "subcell"),
         w3l_run(tmp, "sub2r", "dg_condensate"; lim = "subcell",
                 integrate = m -> integrate_model(m; spectral_transport = :remote)),
         w3l_run(tmp, "cap2", "dg_condensate"; integrate = integrate_model, lim = "subcell", cap = 16))
    finally
        rmprocs(added)
    end
    vars = dg1.vars
    @test dg1.t == 15.0 && dg2.t == 15.0
    wind = max(maximum(abs, dg1.df.u), maximum(abs, dg1.df.w), 1.0e-10)
    sc(df, v) = v in ("u", "v", "w") ? wind : max(maximum(abs, df[!, v]), 1.0e-10)
    water = [v for v in vars if v in ("rho_c", "rho_r", "n_r") || startswith(v, "rho_i")]
    for a in (dg1, dg2, sub1, sub2, cap1, cap2)
        @test all(isfinite, Matrix(a.df))
        @test all(v -> minimum(a.df[!, v]) >= 0.0, water)
    end
    @test maximum(dg1.df.rho_c) > 1.0e-4 && maximum(dg1.df.rho_r) > 1.0e-4
    # 2 workers reproduce 1 worker (the dynamics are not bitwise across tilings; DG's binary
    # fallback can flip on rounding-level differences, as on the slice and the box)
    @test dg1.df.r == dg2.df.r && dg1.df.l == dg2.df.l && dg1.df.z == dg2.df.z
    w12 = maximum(maximum(abs, dg1.df[!, v] .- dg2.df[!, v]) / sc(dg1.df, v) for v in vars)
    @info "RLR DG 2-worker vs 1-worker (scaled max) = $w12"
    @test w12 <= 1.0e-6
    # an axis-centred, f = 0 problem stays axisymmetric: every point of a ring equals the ring's
    # first point (the ring-wise transport carries no preferred azimuth)
    function ring_spread(df)
        first_of = Dict{Tuple{Float64,Float64},Int}()
        for i in 1:nrow(df)
            get!(first_of, (df.r[i], df.z[i]), i)
        end
        return maximum(maximum(abs(df[i, v] - df[first_of[(df.r[i], df.z[i])], v]) for i in 1:nrow(df)) / sc(df, v)
                       for v in water)
    end
    spread = ring_spread(dg1.df)
    @info "RLR DG ring spread of the condensate (scaled max) = $spread"
    @test spread <= 1.0e-9
    # the sub-cell blend: continuous, so 2 workers reproduce 1 to the dynamics' rounding
    for (nm, a, b) in (("full rings", sub1, sub2), ("16-point cap", cap1, cap2))
        d = maximum(maximum(abs, a.df[!, v] .- b.df[!, v]) / sc(a.df, v) for v in vars)
        s = ring_spread(a.df)
        @info "RLR DG :subcell, $nm: 2-worker vs 1-worker $d, ring spread $s (scaled max)"
        @test d <= 1.0e-12
        @test s <= 1.0e-12
    end
    @test all(v -> sub2.df[!, v] == sub2r.df[!, v], vars)
    @test any(v -> sub1.df[!, v] != dg1.df[!, v], water)
    @test maximum(count(==(r), cap1.df.r) for r in unique(cap1.df.r)) == 16 * length(unique(cap1.df.z))
end
