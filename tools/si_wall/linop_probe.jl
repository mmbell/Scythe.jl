# Matrix-free probe of the model's ONE-STEP map about the resting dry base state.
#
# The state of the step map is the carried spectral coefficients plus the multistep
# histories (expdot_nm1, expdot_nm2, impdot_n, impdot_nm1) of the active variables. The map
# X -> F(X) is evaluated by the model's own code (advance_column + calcTendency), with a
# central difference about rest (an exact discrete fixed point for the dry analytic base) so
# that it is linear to O(eps^2). The dense matrix is assembled column by column and its
# spectrum computed. Closure of the state is checked by comparing A^n X0 with n real steps.
#
# usage: julia --project=. tools/si_wall/linop_probe.jl key=val ... (keys: si_setup.jl, plus)
#   pvars=p,rho_d,w,E_t,Q_ss   tstep=10   out=<prefix for eigen dump>
include(joinpath(@__DIR__, "si_setup.jl"))
using LinearAlgebra, DelimitedFiles
BLAS.set_num_threads(1)

pvars = split(getk("pvars", "p,rho_d,w,E_t,Q_ss"), ",")
tstep = parse(Int, getk("tstep", "10"))
out = getk("out", "")
vidx = [vars[v] for v in pvars]
nphys = size(patch.physical, 1)
nspec = size(patch.spectral, 1)
hist = (mtile.expdot_nm1, mtile.expdot_nm2, mtile.impdot_n, mtile.impdot_nm1)
blocks = Tuple{Symbol,Int,Int}[]   # (kind, var, length)
for v in vidx; push!(blocks, (:spec, v, nspec)); end
for (h, _) in enumerate(hist), v in vidx; push!(blocks, (Symbol("h", h), v, nphys)); end
N = sum(last(b) for b in blocks)
println("# state dimension N = $N  (nspec=$nspec nphys=$nphys vars=$(join(pvars, ",")))")

function zero_state!()
    patch.spectral .= 0.0
    for h in hist; h .= 0.0; end
    for a in (mtile.expdot_n, mtile.impdot_nm2, mtile.diffdot_n, mtile.diffdot_nm1); a .= 0.0; end
end
function set_state!(X)
    zero_state!()
    o = 0
    for (kind, v, n) in blocks
        x = view(X, o+1:o+n)
        if kind === :spec
            patch.spectral[:, v] .= x
        else
            hist[parse(Int, string(kind)[2:end])][:, v] .= x
        end
        o += n
    end
    gridTransform!(patch)
end
function get_state()
    X = zeros(N); o = 0
    for (kind, v, n) in blocks
        X[o+1:o+n] .= kind === :spec ? view(patch.spectral, :, v) :
                      view(hist[parse(Int, string(kind)[2:end])], :, v)
        o += n
    end
    X
end
function step!(t)
    for c in 1:ncols
        Scythe.advance_column(mtile, c, t)
    end
    Scythe.calcTendency(mtile)
end
F(X) = (set_state!(X); step!(tstep); get_state())

# fixed point check
F0 = F(zeros(N))
let o = 0
    for (kind, v, n) in blocks
        m = maximum(abs, view(F0, o+1:o+n)); m > 0 && println("# F(0) block $kind $(v): ", m); o += n
    end
end
# scale per block so the perturbation is linear in every variable
scale = Dict("p" => 1e-3, "rho_d" => 1e-8, "w" => 1e-5, "E_t" => 1e-3, "Q_ss" => 1e-8,
             "u" => 1e-5, "rho_v" => 1e-8, "rho_r" => 1e-8, "rho_c" => 1e-8)
vname = Dict(i => v for (v, i) in vars)
epsv = Float64[]
for (kind, v, n) in blocks; append!(epsv, fill(scale[vname[v]], n)); end
A = zeros(N, N)
t0 = time()
for j in 1:N
    e = zeros(N); e[j] = epsv[j]
    A[:, j] .= (F(e) .- F(-e)) ./ (2 * epsv[j])
end
println(@sprintf("# assembled in %.1f s", time() - t0))
# closure check: A^n x0 vs n consecutive real steps from x0
x0 = zeros(N); x0 .= epsv .* sin.(0.5 * sqrt(2.0) .* (1:N) .^ 2)
function run20(x)
    set_state!(x)
    for s in 1:20; step!(tstep); gridTransform!(patch); end
    get_state()
end
xr = run20(x0) .- run20(zeros(N))
xa = let y = copy(x0); for s in 1:20; y = A * y; end; y; end
println(@sprintf("# closure: |A^20 x0 - run| / |run| = %.3e", norm((xr .- xa) ./ epsv) / norm(xr ./ epsv)))

# Sub-system spectra: rows/cols of the chosen variables only (all their blocks), i.e. the
# map with every coupling FROM the other variables removed.
function idx_of(vs)
    ii = Int[]; o = 0
    for (kind, v, n) in blocks
        vname[v] in vs && append!(ii, o+1:o+n); o += n
    end
    ii
end
for sub in (["p", "w"], ["p", "w", "rho_d"], ["p", "w", "E_t", "Q_ss"])
    ii = idx_of(sub)
    m = eigvals(A[ii, ii]); k = argmax(abs.(m))
    println(@sprintf("# subsystem %-22s max|mu|=%.6f sigma=% .4f period=%.2f s  n(|mu|>1)=%d",
                     join(sub, ","), abs(m[k]), log(abs(m[k])) / ts,
                     abs(angle(m[k])) > 1e-12 ? 2pi * ts / abs(angle(m[k])) : Inf,
                     count(x -> abs(x) > 1 + 1e-10, m)))
end
ev = eigen(A)
mu = ev.values
o = sortperm(abs.(mu), rev = true)
println("# top |mu| (growth sigma = ln|mu|/ts [1/s], period 2pi ts/arg mu [s])")
for i in o[1:12]
    m = mu[i]
    println(@sprintf("  |mu|=%.6f  sigma=% .4f  arg=% .4f  period=%8.2f", abs(m), log(abs(m)) / ts,
                     angle(m), abs(angle(m)) > 1e-12 ? 2pi * ts / abs(angle(m)) : Inf))
end
nunst = count(m -> abs(m) > 1 + 1e-10, mu)
println("# number of |mu| > 1: $nunst")
# dominant eigenvector structure: put it into the state and evaluate on the mish
vec1 = ev.vectors[:, o[1]]
for (lab, vv) in (("re", real.(vec1)), ("im", imag.(vec1)))
    set_state!(vv .* (maximum(abs, vv) > 0 ? 1 / maximum(abs, vv) : 1.0))
    c = 2
    println("# dominant eigvec ($lab) on mish column $c, lowest 12 points: z p' w rho_d' E_t'")
    for k in 1:12
        i = (c - 1) * kDim + k
        println(@sprintf("  %8.1f % .3e % .3e % .3e % .3e", z[k], patch.physical[i, vars["p"], 1],
                         patch.physical[i, vars["w"], 1], patch.physical[i, vars["rho_d"], 1],
                         patch.physical[i, vars["E_t"], 1]))
    end
    pz = [abs(patch.physical[(c - 1) * kDim + k, vars["p"], 1]) for k in 1:kDim]
    println(@sprintf("  |p'| decay: max at z=%.0f; |p'|(z>1km)/max = %.2e", z[argmax(pz)],
                     maximum(pz[z .> 1000]) / maximum(pz)))
end
if !isempty(out)
    writedlm(out * "_mu.txt", hcat(real.(mu), imag.(mu)))
end
