#!/usr/bin/env julia
# The patch-level FV water step on its own, at a production size, for the threading work:
# times `wt_mass_closure!` + `wt_ssprk3!` + the sedimentation energy increment per step, and
# writes the final state so runs at different thread counts can be compared BITWISE.
#
#   julia -t N --project=. tools/fv_transport_bench.jl [nx_cells nz_cells nsteps out.jld2]
#
# Defaults: the 1 km O01 patch (150 x 100 spline cells = 450 x 300 sub-cells), the ice arm's
# 15 moments in five families (cloud; rain mass + number; three ice species x 4), 60 steps at
# dt = 0.15 s. The flow is a stratified overturning cell (the dry density e-folds with height),
# the closure diagnoses the mass fluxes from a prescribed dry-density increment, and every mass
# moment but the cloud falls. Nothing here is physics; it is a cost and reproducibility probe.

using Scythe
using JLD2
using Printf

const WT = Scythe

function bench_problem(ncx, ncz; Lx = 150.0e3, Lz = 25.0e3)
    g = WT.WTGrid(WT.WTAxis(0.0, Lx, ncx), WT.WTAxis(0.0, Lz, ncz))
    fams = [WT.WTFamily([1]), WT.WTFamily([2, 2 + 1]),
            WT.WTFamily(collect(4:7)), WT.WTFamily(collect(8:11)), WT.WTFamily(collect(12:15))]
    work = WT.WTWork(g, 15, fams)
    xc = g.ax.xg; zc = g.az.xg
    rd = [1.15 * exp(-zc[k] / 8000.0) for k in 1:g.nz, i in 1:g.nx]
    blob(x, z, x0, z0, a) = a * exp(-((x - x0) / 8000.0)^2 - ((z - z0) / 2000.0)^2)
    U = Matrix{Float64}[]
    # cloud, rain (mass, number), three ice species (mass, number, a, c)
    push!(U, [blob(xc[i], zc[k], 75e3, 4e3, 1e-3) for k in 1:g.nz, i in 1:g.nx])
    r = [blob(xc[i], zc[k], 70e3, 2.5e3, 2e-3) for k in 1:g.nz, i in 1:g.nx]
    push!(U, r, r ./ 1e-6 .* (1 .+ 0.3 .* sin.(xc' ./ 5e3)))
    for (s, z0) in ((1, 9e3), (2, 7e3), (3, 11e3))
        q = [blob(xc[i], zc[k], 80e3 - 5e3 * s, z0, 5e-4) for k in 1:g.nz, i in 1:g.nx]
        push!(U, q, q ./ 1e-9, q ./ 900.0 .* 0.6, q ./ 900.0 .* 0.4)
    end
    W = Union{Nothing,Matrix{Float64}}[nothing]
    for m in 2:15
        push!(W, fill(m <= 3 ? 5.0 : 1.0, g.nz, g.nx))
    end
    return g, work, rd, U, W
end

# dry-air mass fluxes of an overturning cell: G = rho_d (u, w) from a streamfunction, then the
# closure against the increment the cell's divergence implies (so eps is ~0)
function bench_fluxes!(work, g, rd, t)
    U0 = 15.0
    ψ(x, z) = U0 * 3000.0 * sin(π * x / g.ax.L) * sin(π * z / g.az.L) * (1 + 0.2 * sin(2π * t / 600.0))
    @inbounds for f in 1:(g.nx+1), k in 1:g.nz
        work.Gx0[k, f] = (ψ(g.ax.xf[f], g.az.xf[k+1]) - ψ(g.ax.xf[f], g.az.xf[k])) / g.az.h[k]
    end
    return work
end

function main(args)
    ncx = length(args) >= 1 ? parse(Int, args[1]) : 150
    ncz = length(args) >= 2 ? parse(Int, args[2]) : 100
    nsteps = length(args) >= 3 ? parse(Int, args[begin+2]) : 60
    out = length(args) >= 4 ? args[4] : ""
    g, work, rd, U, W = bench_problem(ncx, ncz)
    dt = 0.15
    rb = similar(rd)
    E = similar(rd); e = fill(-2.5e6, g.nz, g.nx)
    threaded = Threads.nthreads() > 1
    # warm-up (compile) on a copy
    Uw = deepcopy(U)
    bench_fluxes!(work, g, rd, 0.0)
    rb .= rd .* (1 .+ 1e-7 .* sin.(g.az.xg ./ 3000.0))
    WT.wt_mass_closure!(work, rd, rb, dt; threaded)
    WT.wt_ssprk3!(Uw, work, W, dt; threaded)
    tc = 0.0; tr = 0.0; te = 0.0
    a0 = Base.gc_num()
    for n in 1:nsteps
        t = n * dt
        bench_fluxes!(work, g, rd, t)
        @inbounds for i in 1:g.nx, k in 1:g.nz
            rb[k, i] = rd[k, i] * (1 + 1e-7 * sin(g.az.xg[k] / 3000.0 + t))
        end
        tc += @elapsed WT.wt_mass_closure!(work, rd, rb, dt; threaded)
        tr += @elapsed WT.wt_ssprk3!(U, work, W, dt; threaded)
        te += @elapsed begin
            fill!(E, 0.0)
            for m in 2:15
                WT.wt_sed_energy_increment!(E, work, m, e, dt)
            end
        end
    end
    d = Base.GC_Diff(Base.gc_num(), a0)
    @printf("threads %2d  grid %d x %d sub-cells, 15 moments, %d steps: closure %.2f ms/step, RK3 %.2f ms/step, sed energy %.2f ms/step; allocations %d (%d bytes) over the timed steps\n",
            Threads.nthreads(), g.nx, g.nz, nsteps, 1e3 * tc / nsteps, 1e3 * tr / nsteps,
            1e3 * te / nsteps, Base.gc_alloc_count(d), d.allocd)
    isempty(out) || JLD2.jldsave(out; U = U, Gx = work.Gx, Gz = work.Gz, E = E,
                                 Fsed = work.Fsed)
    return nothing
end

main(ARGS)
