#!/usr/bin/env julia
# Side-by-side ice-view movie + final-time figure + per-snapshot time series for two existing
# o01_rainfall single-grid ice runs (no re-run). Left = run A (control), right = run B.
# Same fills/contours/colour scales/times as `o01_movie.jl --field ice` (rho_c fill, rho_r black
# contours, ice MASS contours: planar dodgerblue, columnar purple, aggregate darkorange).
# Snapshots may be .csv or .csv.gz.
#
#   julia --project=. benchmarks/o01_sidebyside.jl DIR_A DIR_B OUTDIR LABEL_A LABEL_B STEM [--fps 8]
#
# Writes OUTDIR/STEM.mp4, OUTDIR/STEM_final.png and OUTDIR/STEM_series.csv / _series.png.
# max K_smag is NOT in the output; the series carries an ESTIMATE from the stored u:
# K = max(Ls^2 sqrt(2)|du/dx|, K_min), Ls = C_s*dx = 100 m (C_s 0.2, dx 500 m), K_min = 25,
# du/dx by centred differences on the Gauss-point mish (a lower bound on the model's value,
# which differentiates the spline).

using CSV, DataFrames, CairoMakie, Printf, Scythe, Springsteel
include(joinpath(@__DIR__, "common", "diagnostics.jl"))

dirA, dirB, outdir, labA, labB, stem = ARGS[1:6]
fps = 8
let i = 7
    while i <= length(ARGS)
        ARGS[i] == "--fps" ? (global fps = parse(Int, ARGS[i+1]); i += 2) : error("bad arg $(ARGS[i])")
    end
end
mkpath(outdir)
LS, KMIN = 100.0, 25.0

function snaps(dir)
    ts = Float64[]
    for f in readdir(dir)
        m = match(r"^([0-9.]+)_physical\.csv(\.gz)?$", f)
        m === nothing || push!(ts, parse(Float64, m.captures[1]))
    end
    sort(unique(ts))
end
function snapfile(dir, t)
    f = joinpath(dir, "$(t)_physical.csv")
    isfile(f) ? f : joinpath(dir, "$(t)_physical.csv.gz")
end

# Shared reference column (same sounding in both runs; take A's o01_exact.ref).
ref_rho_cbar = nothing
function build_rho_cbar(dir, path)
    df = CSV.read(path, DataFrame; limit = 2000)
    zc = df.z
    kDim = findfirst(i -> zc[i+1] < zc[i], 1:length(zc)-1)
    ztop = zc[1] + zc[kDim]
    scalar_bc = Dict(v => NeumannBC() for v in Scythe.MC_VARS)
    gp = Scythe.compute_derived_params(GridParameters(;
        geometry = "RiRk", iMin = 0.0, iMax = 150.0e3, num_cells_i = 8,
        kMin = 0.0, kMax = ztop, num_cells_k = div(kDim, 3),
        BCL = scalar_bc, BCR = scalar_bc, BCB = scalar_bc, BCT = scalar_bc,
        vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))))
    rp = createGrid(gp)
    column = Scythe.reference_column(rp, gp)
    reffiles = filter(f -> endswith(f, "_exact.ref"), readdir(dir))
    ref = Springsteel.exact_pressure_reference_state(joinpath(dir, only(reffiles)),
        Scythe.getGridpoints(rp)[1:kDim, 2], column)
    Springsteel.ref_rho_c(ref)[:, 1]
end

function load(dir, t, rho_cbar)
    df = CSV.read(snapfile(dir, t), DataFrame)
    zc = df.z
    kDim = findfirst(i -> zc[i+1] < zc[i], 1:length(zc)-1)
    ncol = div(nrow(df), kDim)
    x = reshape(df.r, kDim, ncol)[1, :] ./ 1000.0
    z = reshape(df.z, kDim, ncol)[:, 1] ./ 1000.0
    rc, rr = mc_water(df, rho_cbar, ncol)
    ri1, ri2, ri3 = mc_ice(df)
    rs(v) = Float32.(reshape(1000.0 .* v, kDim, ncol))
    u = reshape(df.u, kDim, ncol); w = reshape(df.w, kDim, ncol)
    xm = x .* 1000.0
    dudx = similar(u)
    for j in 2:ncol-1; dudx[:, j] = (u[:, j+1] .- u[:, j-1]) ./ (xm[j+1] - xm[j-1]); end
    dudx[:, 1] = dudx[:, 2]; dudx[:, ncol] = dudx[:, ncol-1]
    Kest = maximum(max.(LS^2 * sqrt(2.0) .* abs.(dudx), KMIN))
    (x = x, z = z, rc = rs(rc), rr = rs(rr), i1 = rs(ri1), i2 = rs(ri2), i3 = rs(ri3),
     maxw = maximum(w), minw = minimum(w), Kest = Kest)
end

tA, tB = snaps(dirA), snaps(dirB)
ts = intersect(tA, tB)
println("snapshots: A $(length(tA)), B $(length(tB)), common $(length(ts))")
rho_cbar = build_rho_cbar(dirA, snapfile(dirA, ts[1]))

A = Vector{Any}(undef, length(ts)); B = Vector{Any}(undef, length(ts))
for (i, t) in enumerate(ts)
    A[i] = load(dirA, t, rho_cbar); B[i] = load(dirB, t, rho_cbar)
    i % 10 == 0 && println("  read $i / $(length(ts))")
end

# Time series
series = DataFrame(t_s = ts,
    maxw_A = [a.maxw for a in A], maxw_B = [b.maxw for b in B],
    Kest_A = [a.Kest for a in A], Kest_B = [b.Kest for b in B],
    maxrr_A = [maximum(a.rr) for a in A], maxrr_B = [maximum(b.rr) for b in B],
    maxi1_A = [maximum(a.i1) for a in A], maxi1_B = [maximum(b.i1) for b in B],
    maxi2_A = [maximum(a.i2) for a in A], maxi2_B = [maximum(b.i2) for b in B],
    maxi3_A = [maximum(a.i3) for a in A], maxi3_B = [maximum(b.i3) for b in B])
CSV.write(joinpath(outdir, stem * "_series.csv"), series)
let fig = Figure(size = (1100, 900))
    for (k, (nm, ca, cb, yl)) in enumerate((("max w", :maxw_A, :maxw_B, "m/s"),
            ("max rho_r", :maxrr_A, :maxrr_B, "g/m3"),
            ("max K_smag ESTIMATE from stored u (formula only; the control never applied it)",
             :Kest_A, :Kest_B, "m2/s")))
        ax = Axis(fig[k, 1], title = nm, xlabel = "t (min)", ylabel = yl)
        lines!(ax, ts ./ 60, series[!, ca], label = labA, color = :black)
        lines!(ax, ts ./ 60, series[!, cb], label = labB, color = :red)
        k == 1 && axislegend(ax, position = :lt)
    end
    save(joinpath(outdir, stem * "_series.png"), fig)
end

# Shared colour scales over both runs and all times
vmax = maximum(max(maximum(a.rc), maximum(b.rc)) for (a, b) in zip(A, B))
cmax = max(0.7 * vmax, 0.4)
levels = range(0.05, cmax; length = 30)
imax(f) = maximum(max(maximum(f(a)), maximum(f(b))) for (a, b) in zip(A, B))
ladder = [0.01, 0.05, 0.2, 0.5, 1.0, 2.0]
il1 = filter(l -> l <= imax(s -> s.i1), ladder)
il2 = filter(l -> l <= imax(s -> s.i2), ladder)
il3 = filter(l -> l <= imax(s -> s.i3), ladder)
rain_pos = [0.5, 1.0, 2.0, 4.0, 8.0]
println(@sprintf("cloud fill 0.05..%.2f g/m3; ice ladders i1 %s i2 %s i3 %s", cmax, il1, il2, il3))

function panel!(ax, s)
    cf = contourf!(ax, s.x, s.z, s.rc', levels = levels, extendhigh = :auto, colormap = :viridis)
    contour!(ax, s.x, s.z, s.rr', levels = rain_pos, color = :black, linewidth = 1.0)
    isempty(il1) || contour!(ax, s.x, s.z, s.i1', levels = il1, color = :dodgerblue, linewidth = 1.3)
    isempty(il2) || contour!(ax, s.x, s.z, s.i2', levels = il2, color = :purple, linewidth = 1.3)
    isempty(il3) || contour!(ax, s.x, s.z, s.i3', levels = il3, color = :darkorange, linewidth = 1.3)
    xlims!(ax, 0, 150); ylims!(ax, 0, 17)
    cf
end
function frame(i)
    fig = Figure(size = (1500, 900))
    axa = Axis(fig[1, 1], xlabel = "x (km)", ylabel = "z (km)",
        title = @sprintf("%s   t = %d min   max w %.1f m/s  max rho_r %.1f g/m3", labA,
                         round(Int, ts[i] / 60), A[i].maxw, maximum(A[i].rr)))
    axb = Axis(fig[2, 1], xlabel = "x (km)", ylabel = "z (km)",
        title = @sprintf("%s   t = %d min   max w %.1f m/s  max rho_r %.1f g/m3", labB,
                         round(Int, ts[i] / 60), B[i].maxw, maximum(B[i].rr)))
    cf = panel!(axa, A[i]); panel!(axb, B[i])
    Colorbar(fig[1:2, 2], cf, label = "rho_c (g/m3)   [lines: rho_r black; ice mass i1 planar " *
             "dodgerblue, i2 columnar purple, i3 aggregate darkorange]")
    fig
end
framedir = joinpath(outdir, stem * "_frames")
mkpath(framedir)
for f in readdir(framedir; join = true); endswith(f, ".png") && rm(f); end
for i in eachindex(ts)
    save(joinpath(framedir, "frame_" * lpad(i - 1, 4, '0') * ".png"), frame(i))
    i % 10 == 0 && println("  frame $i / $(length(ts))")
end
save(joinpath(outdir, stem * "_final.png"), frame(length(ts)))
movie = joinpath(outdir, stem * ".mp4")
run(`ffmpeg -y -loglevel error -framerate $fps -i $(joinpath(framedir, "frame_%04d.png"))
     -c:v libx264 -pix_fmt yuv420p -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2" $movie`)
println("Wrote $movie")
