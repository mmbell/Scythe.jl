using Test
using Springsteel
using Scythe
using CSV
using DataFrames
using Distributed

# The FV/DG condensate on the 3-D box through the run driver (run_simulation): the RRR arms of
# test_3d_rrr_timestepping.jl with numerics.water_transport set. One worker against two
# x tiles on two worker processes (integrate_model; the FV patch arrays are SharedArrays and the transport runs
# on the time-loop process over the whole patch, so a tile's rows are a window of the patch's:
# `fvw_rowstart` = (i1-1)*jDim*kDim + 1 on the box), and the x <-> y symmetry of a centred
# bubble. 30 steps at ts 0.5 s, the default physics (ice + MYNN + two-moment rain), f = 0.

const W3R_SOUNDING = "@scythe/benchmarks/reference_data/o01_rainfall/dunion_MT_hum90.ref"

function w3r_toml(name, outdir, mode; lim = "")
    options = isempty(lim) ? "" : "[extra.options]\ndg_limiter = \"$(lim)\""
    return """
    [run]
    name             = "$name"
    equation_set     = "moist_compressible_RRR"
    integration_time = 15.0
    segment_length   = 0.0

    [output]
    dir      = "$outdir"
    interval = 15.0
    formats  = ["csv"]
    sidecars = false

    [grid]
    geometry     = "RRR"
    boundaries   = [0.0, 24.0e3]
    num_cells    = [6]
    boundaries_j = [0.0, 24.0e3]
    num_cells_j  = [6]
    z_top        = 4000.0
    num_cells_k  = 8

    [boundary_conditions]
    lateral = "walls"

    [timestep]
    ts = 0.5

    [reference_state]
    sounding = "$W3R_SOUNDING"

    [initial_conditions]
    method = "temperature_bubble"

    [initial_conditions.temperature_bubble]
    xc     = 12.0e3
    yc     = 12.0e3
    xr     = 8.0e3
    zc     = 500.0
    zr     = 1000.0
    dT_max = 3.0

    [environment]
    f_latitude = 0.0
    sst        = 302.65

    [physics.radiation]
    scheme = "none"

    [physics.microphysics]
    condensate_transform  = "none"
    rain_transform        = "none"
    rain_number_transform = "none"
    ice_transform         = "none"

    [numerics]
    water_transport = "$mode"
    si_water_slots  = "none"

    $options
    """
end

# Seed a cloud sheet, a rain blob (with number) and ice aloft, round about the box centre (so
# the x <-> y symmetry is exact), into the case's ics.csv; E_t raised by each condensate's
# energy at a rough T(z) (as test_bitwise_restart.jl's br_seed!).
#
# The ice is a REALIZABLE population: solid spheres, the volume moments from the scheme's own
# nucleation relation (a = c = qi / (920 (4/3) pi Γ(ν+3)/Γ(ν))), 1e-6 kg per particle (characteristic
# axis 0.13 mm, 300 /m^3 at the peak). The quick O01 ice run's species 1 carries 1e-6 to 1e-5 kg per
# particle (mass-weighted) around and below its freezing level, where this seed sits, so it melts
# slowly and is still there at the end.
const W3R_ICE_MASS = 1.0e-6     # seeded mass per ice particle [kg]
function w3r_seed!(path::String, model)
    df = CSV.read(path, DataFrame)
    V = model.grid_params.vars
    for g in 1:size(df, 1)
        x = df[g, "r"]; y = df[g, "l"]; z = df[g, "z"]
        T = 300.0 - 0.0065 * z
        d2 = ((x - 12.0e3)^2 + (y - 12.0e3)^2) / 5000.0^2
        rc = 1.0e-3 * exp(-((z - 1500.0) / 400.0)^2 - d2)
        rr = 1.0e-3 * exp(-((z - 2500.0) / 500.0)^2 - d2)
        qi = 3.0e-4 * exp(-((z - 3200.0) / 400.0)^2 - d2)
        df[g, "rho_c"] += rc; df[g, "rho_r"] += rr; df[g, "n_r"] += rr / 1.0e-7
        ni = qi / W3R_ICE_MASS; vi = Scythe._ice_nucleation_volume(qi, ni)
        df[g, "rho_i1"] += qi; df[g, "n_i1"] += ni
        df[g, "a_i1"] += vi; df[g, "c_i1"] += vi
        df[g, "E_t"] += (rc + rr) * ((Scythe.Cpv * T) - Scythe.L_v(T) + 9.81 * z) +
                        qi * ((Scythe.Cpv * T) - Scythe.L_s(T) + 9.81 * z)
    end
    CSV.write(path, df)
    return path
end

# `integrate_model` on THIS process as the only worker (test_bitwise_restart.jl).
function w3r_inprocess(model)
    w = [myid()]
    patch = initialize_model(model, w)
    wait(Scythe.save_at(w[1], :patch, patch))
    ctx = Scythe.netcdf_output_context(patch, model)
    run_model(patch, model, w; ctx = ctx)
    finalize_model(patch, model; ctx = ctx, workerids = w)
    return nothing
end

function w3r_run(tmp, name, mode; integrate = w3r_inprocess, lim = "")
    out = joinpath(tmp, name)
    p = joinpath(tmp, "$(name).toml")
    write(p, w3r_toml(name, out, mode; lim))
    cfg = load_config(p)
    plan = Scythe.segment_plan(cfg)
    mkpath(out)
    model1 = build_model(cfg; segment = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, out, 1),)))
    vars = first.(sort(collect(model1.grid_params.vars), by = last))
    redirect_stdout(devnull) do
        initialize_case!(cfg, model1)
    end
    w3r_seed!(joinpath(out, "ics.csv"), model1)
    t = @elapsed Scythe._run_segment(cfg, 1, ExecutionEnv(); integrate)
    println("RRR water transport $(name): $(round(t; digits = 1)) s")
    seg = joinpath(out, "seg_01")
    files = filter(f -> endswith(f, "_physical.csv"), readdir(seg))
    tags = [parse(Float64, replace(f, "_physical.csv" => "")) for f in files]
    df = CSV.read(joinpath(seg, files[argmax(tags)]), DataFrame)
    return (df = df, vars = vars, t = maximum(tags))
end

const W3R_OK = hasmethod(Scythe.Springsteel.tileTransform!,
    Tuple{Scythe.SharedArray{Float64}, Scythe.RRR_Grid, Array{Float64}, Array{Float64}})

W3R_OK && @testset "RRR FV/DG condensate through the run driver (1 vs 2 workers, x<->y symmetry)" begin
    tmp = mktempdir()
    fv1 = w3r_run(tmp, "fv1", "fv_condensate")
    dg1 = w3r_run(tmp, "dg1", "dg_condensate"; lim = "mood_outflow")      # the default until 2027-01-01
    sub1 = w3r_run(tmp, "sub1", "dg_condensate"; lim = "subcell")
    added = addprocs(2; exeflags = ["--project=$(Base.active_project())"])
    fv2, sub2, sub2r = try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        (w3r_run(tmp, "fv2", "fv_condensate"; integrate = integrate_model),
         w3r_run(tmp, "sub2", "dg_condensate"; integrate = integrate_model, lim = "subcell"),
         w3r_run(tmp, "sub2r", "dg_condensate"; lim = "subcell",
                 integrate = m -> integrate_model(m; spectral_transport = :remote)))
    finally
        rmprocs(added)
    end
    vars = fv1.vars
    @test fv1.t == 15.0 && fv2.t == 15.0 && dg1.t == 15.0
    wind = max(maximum(abs, fv1.df.u), maximum(abs, fv1.df.w), 1.0e-10)
    sc(df, v) = v in ("u", "v", "w") ? wind : max(maximum(abs, df[!, v]), 1.0e-10)
    water = [v for v in vars if v in ("rho_c", "rho_r", "n_r") || startswith(v, "rho_i")]
    for a in (fv1, fv2, dg1, sub1, sub2)
        @test all(isfinite, Matrix(a.df))
        @test all(v -> minimum(a.df[!, v]) >= 0.0, water)
    end
    @test maximum(fv1.df.rho_c) > 1.0e-4 && maximum(fv1.df.rho_r) > 1.0e-4   # water is carried
    @test maximum(fv1.df.rho_i1) > 1.0e-4                                    # the ice is a population, not a trace
    # 2 workers reproduce 1 worker (FV is continuous in its inputs: the dynamics' rounding)
    @test fv1.df.r == fv2.df.r && fv1.df.l == fv2.df.l && fv1.df.z == fv2.df.z
    w12v = [maximum(abs, fv1.df[!, v] .- fv2.df[!, v]) / sc(fv1.df, v) for v in vars]
    w12 = maximum(w12v)
    @info "RRR FV 2-worker vs 1-worker (scaled max) = $w12 in $(vars[argmax(w12v)]); max rho_c $(maximum(fv1.df.rho_c))"
    @test w12 <= 1.0e-12
    # so does DG with the sub-cell blend, continuous too (the element flag can flip on rounding);
    # its tiles under the remote transport are the shared run, bit for bit
    s12 = maximum(maximum(abs, sub1.df[!, v] .- sub2.df[!, v]) / sc(sub1.df, v) for v in vars)
    @info "RRR DG :subcell 2-worker vs 1-worker (scaled max) = $s12"
    @test s12 <= 1.0e-12
    @test all(v -> sub2.df[!, v] == sub2r.df[!, v], vars)
    @test any(v -> sub1.df[!, v] != dg1.df[!, v], water)          # the limiter acts
    # x <-> y symmetry, FV and DG
    for (nm, a) in (("fv", fv1), ("dg", dg1), ("dg :subcell", sub1))
        df = a.df
        idx = Dict((df.r[i], df.l[i], df.z[i]) => i for i in 1:nrow(df))
        mir = [idx[(df.l[i], df.r[i], df.z[i])] for i in 1:nrow(df)]
        swap = Dict("u" => "v", "v" => "u")
        symv = [maximum(abs.(df[!, v] .- df[mir, get(swap, v, v)])) / sc(df, v) for v in vars]
        symd = maximum(symv)
        @info "RRR $(nm) x<->y symmetry (scaled max) = $symd in $(vars[argmax(symv)])"
        @info "RRR $(nm) per variable" Dict(v => (symv[i], maximum(abs, df[!, v])) for (i, v) in enumerate(vars) if symv[i] > 1.0e-13)
        @test symd <= (nm == "dg" ? 1.0e-6 : 1.0e-10)
    end
end
