# Resting-column growth probe (see si_setup.jl for the keys).
include(joinpath(@__DIR__, "si_setup.jl"))

nsteps = round(Int, Ttot / ts)
names = ["p", "rho_d", "w", "E_t", "u"]
println(@sprintf("# kind=%s lqv=%.2f on %s lqh=%.2f ts=%.3f pwall=%s(%s) ztop=%.0f dz=%.0f seed=%s",
                 kind, lqv, join(lqv_vars, ","), lqh, ts, pwall, join(pwall_vars, ","), ztop, dz, seedvar))
hist = Float64[]
tt = Float64[]
mx(v) = maximum(abs, view(patch.physical, :, vars[v], 1))
for t in 1:nsteps
    try
        for c in 1:ncols
            Scythe.advance_column(mtile, c, t)
        end
    catch err
        println(@sprintf("FAILED at t=%.1f s: %s", t * ts, first(sprint(showerror, err), 120))); break
    end
    Scythe.calcTendency(mtile)
    gridTransform!(patch)
    if !all(isfinite, view(patch.physical, :, :, 1))
        println(@sprintf("NONFINITE at t=%.1f s", t * ts)); break
    end
    if t % max(1, round(Int, 3.0 / ts)) == 0 || t == nsteps
        push!(tt, t * ts); push!(hist, mx("p"))
        println(@sprintf("t=%7.1f  |p'|=%.3e  |w|=%.3e  |rho_d'|=%.3e  |E_t'|=%.3e  |u|=%.3e",
                         t * ts, mx("p"), mx("w"), mx("rho_d"), mx("E_t"), mx("u"))); flush(stdout)
        mx("p") > 1e6 && break
    end
end
# growth rate over the last third
n = length(hist)
if n > 6
    i0 = max(1, n - div(n, 3));
    sig = log(hist[n] / hist[i0]) / (tt[n] - tt[i0])
    println(@sprintf("growth sigma(|p'|, last third) = %.4f 1/s (e-fold %.2f s)", sig, 1 / sig))
end
# structure in the middle column (lowest 12 mish points)
c = div(ncols, 2) + 1
r = (c - 1) * kDim .+ (1:min(kDim, 15))
println("lowest mish points, column $c: z  p'  w  rho_d'  E_t'")
for i in r
    println(@sprintf("%8.1f % .3e % .3e % .3e % .3e", gpts[i, end], patch.physical[i, vars["p"], 1],
                     patch.physical[i, vars["w"], 1], patch.physical[i, vars["rho_d"], 1],
                     patch.physical[i, vars["E_t"], 1]))
end
pz = [maximum(abs, patch.physical[(c - 1) * kDim + k, vars["p"], 1] for c in 1:ncols) for k in 1:kDim]
kmax = argmax(pz)
println(@sprintf("argmax |p'| at mish k=%d z=%.1f m (of %d)", kmax, z[kmax], kDim))
if !isempty(outprof)
    open(outprof, "w") do f
        println(f, "z p w rho_d E_t")
        for k in 1:kDim
            i = (c - 1) * kDim + k
            println(f, join((z[k], patch.physical[i, vars["p"], 1], patch.physical[i, vars["w"], 1],
                             patch.physical[i, vars["rho_d"], 1], patch.physical[i, vars["E_t"], 1]), " "))
        end
    end
end
