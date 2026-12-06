# Geometry coverage of options[:si_constrained_galerkin]: the smallest config-driven fixtures
# (pattern of test/test_3d_rrr_timestepping.jl) on XZ, axisymmetric, RLR and RRR, each run with
# the option off and on for T seconds from a warm bubble. Reports finiteness, max|w|, and the
# relative difference on - off of the final state (nonzero = the option was applied).
#   julia --project=. tools/si_wall/geometry_coverage.jl <workdir> [T=60] [arms=xz,axi,rlr,rrr]
using Scythe, CSV, DataFrames, Printf
work = abspath(ARGS[1]); mkpath(work)
kw = Dict(split(a, "="; limit = 2)[1] => split(a, "="; limit = 2)[2] for a in ARGS[2:end])
T = parse(Float64, get(kw, "T", "60"))
arms = split(get(kw, "arms", "xz,axi,rlr,rrr"), ",")
SND = "@scythe/benchmarks/reference_data/o01_rainfall/dunion_MT_hum90.ref"

function toml(name, es, geom, outdir, on; jaxis = "", xc = 12.0e3, yc = "")
    """
    [run]
    name             = "$name"
    equation_set     = "$es"
    integration_time = $T
    segment_length   = 0.0
    [output]
    dir      = "$outdir"
    interval = $T
    formats  = ["csv"]
    sidecars = false
    [grid]
    geometry    = "$geom"
    boundaries  = [0.0, 24.0e3]
    num_cells   = [6]
    $jaxis
    z_top       = 4000.0
    num_cells_k = 8
    [boundary_conditions]
    lateral = "walls"
    [timestep]
    ts = 0.5
    [reference_state]
    sounding = "$SND"
    [initial_conditions]
    method = "temperature_bubble"
    [initial_conditions.temperature_bubble]
    xc     = $xc
    $yc
    xr     = 8.0e3
    zc     = 500.0
    zr     = 1000.0
    dT_max = 3.0
    [environment]
    f_latitude = 0.0
    sst        = 302.65
    [physics.radiation]
    scheme = "none"
    $(on ? "[extra.options]\nsi_constrained_galerkin = true" : "")
    """
end
specs = Dict(
    "xz"  => ("moist_compressible_XZ", "RiRk", "", 12.0e3, ""),
    "axi" => ("moist_compressible_axisym", "RiRk", "", 0.0, ""),
    "rlr" => ("moist_compressible_RLR", "RLR", "", 0.0, ""),
    "rrr" => ("moist_compressible_RRR", "RRR", "boundaries_j = [0.0, 24.0e3]\nnum_cells_j = [6]", 12.0e3, "yc     = 12.0e3"),
)
function final(out)
    seg = joinpath(out, "seg_01")
    fs = filter(f -> endswith(f, "_physical.csv"), readdir(seg))
    tg = [parse(Float64, replace(f, "_physical.csv" => "")) for f in fs]
    CSV.read(joinpath(seg, fs[argmax(tg)]), DataFrame), maximum(tg)
end
for a in arms
    es, geom, jax, xc, yc = specs[a]
    res = Dict{Bool,Any}()
    for on in (false, true)
        name = "$(a)_$(on ? "on" : "off")"
        out = joinpath(work, name)
        p = joinpath(work, "$(name).toml")
        write(p, toml(name, es, geom, out, on; jaxis = jax, xc = xc, yc = yc))
        try
            cfg = load_config(p)
            exec = ExecutionEnv(workers_per_patch = [1], worker_threads = 1)
            redirect_stdout(devnull) do
                run_simulation(cfg, exec; config_sources = [p])
            end
            res[on] = final(out)
        catch err
            res[on] = sprint(showerror, err)
        end
    end
    for on in (false, true)
        r = res[on]
        if r isa String
            println(@sprintf("%-4s %-3s ERROR: %s", a, on ? "on" : "off", first(r, 300)))
        else
            df, t = r
            fin = all(isfinite, Matrix(df[:, 3:end]))
            println(@sprintf("%-4s %-3s t=%.0f finite=%s max|w|=%.4f max|p|=%.3f", a, on ? "on" : "off",
                             t, fin, maximum(abs, df.w), maximum(abs, df.p)))
        end
    end
    if !(res[false] isa String) && !(res[true] isa String)
        A, B = res[true][1], res[false][1]
        d = join([@sprintf("%s %.2e", v, sqrt(sum(abs2, A[!, v] .- B[!, v])) / max(sqrt(sum(abs2, B[!, v])), 1e-300))
                  for v in ("p", "rho_d", "w", "E_t")], ", ")
        println("$a on-vs-off rel_L2: $d")
    end
end
