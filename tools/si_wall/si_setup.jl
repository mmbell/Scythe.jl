# Resting-column growth probe for the vertical SI / refit-filter question.
#
# Small RiRk XZ box (horizontally uniform seed), DRY analytic reference (a discrete fixed
# point), no physics, inviscid. Seeds a small broadband perturbation and integrates; anything
# that grows is numerical. Reports the growth rate and the structure of the dominant mode.
#
# shared setup (included by rest_probe.jl and linop_probe.jl); keys as below
#   kind=isothermal|stratified   lqv=1.0   lqv_vars=p,w   lqh=2.0   ts=0.3   T=120
#   pwall=neumann|d2|natural  (wall BC of every scalar unless scalarwall given)  ztop=25000
#   dz=250  dx=2000  ni=4  seed=w|p|rho_d  amp=1e-4  uniform=1 (seed same in every column)
using Scythe, Springsteel, SparseArrays, Printf, LinearAlgebra

getk0(k, d) = (for a in ARGS; startswith(a, k * "=") && return split(a, "="; limit = 2)[2]; end; d)
getk0("consistent", "0") == "1" && include(joinpath(@__DIR__, "consistent_helmholtz.jl"))
getk0("wpoint", "0") == "1" && include(joinpath(@__DIR__, "wpoint_history.jl"))
const Rd_ = 287.0
const g_ = 9.80665
kw = Dict{String,String}()
for a in ARGS
    k, v = split(a, "="; limit = 2); kw[k] = v
end
getk(k, d) = get(kw, k, d)
kind = Symbol(getk("kind", "stratified"))
lqv = parse(Float64, getk("lqv", "1.0"))
lqh = parse(Float64, getk("lqh", "2.0"))
lqv_vars = split(getk("lqv_vars", "p,w"), ",")
ts = parse(Float64, getk("ts", "0.3"))
Ttot = parse(Float64, getk("T", "120"))
pwall = getk("pwall", "neumann")
ztop = parse(Float64, getk("ztop", "25000"))
dz = parse(Float64, getk("dz", "250"))
dx = parse(Float64, getk("dx", "2000"))
ni = parse(Int, getk("ni", "4"))
seedvar = getk("seed", "w")
amp = parse(Float64, getk("amp", "1e-4"))
uniform = getk("uniform", "1") == "1"
pwall_vars = split(getk("pwall_vars", "all"), ",")
outprof = getk("prof", "")

function column(z; kind, p0 = 101325.0)
    n = length(z)
    if kind == :isothermal
        T0 = 250.0
        Tk = fill(T0, n)
        p_Pa = @. p0 * exp(-g_ * z / (Rd_ * T0))
    else
        gam = (300.0 - 195.0) / 17000.0
        Tk = [zz <= 17000.0 ? 300.0 - gam * zz : 195.0 + 2.0e-3 * (zz - 17000.0) for zz in z]
        p_trop = p0 * (195.0 / 300.0)^(g_ / (Rd_ * gam))
        p_Pa = [zz <= 17000.0 ? p0 * ((300.0 - gam * zz) / 300.0)^(g_ / (Rd_ * gam)) :
                p_trop * ((195.0 + 2.0e-3 * (zz - 17000.0)) / 195.0)^(-g_ / (Rd_ * 2.0e-3))
                for zz in z]
    end
    return (; z, Tk, p_Pa, rho_d = p_Pa ./ (Rd_ .* Tk), rho_v = zeros(n), rho_c = zeros(n))
end

wallbc(s) = s == "neumann" ? NeumannBC() : s == "d2" ? SecondDerivativeBC() :
            s == "natural" ? NaturalBC() : error("pwall $s")

vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))
scalar_bc = Dict(v => NeumannBC() for v in keys(vars))
side_bc = merge(scalar_bc, Dict("u" => DirichletBC(), "w" => (getk("wside", "dirichlet") == "neumann" ? NeumannBC() : DirichletBC())))
getk("sides", "walls") == "periodic" && (side_bc = Dict(v => PeriodicBC() for v in keys(vars)))
wall_bc = Dict(v => ((pwall_vars == ["all"] || v in pwall_vars) ? wallbc(pwall) : NeumannBC())
               for v in keys(vars))
wall_bc["w"] = DirichletBC()
lq = Dict{String,Float64}("default" => lqh)
for v in keys(vars)
    (lqv_vars == ["all"] || v in lqv_vars) && (lq[v * "_k"] = lqv)
end

tmpdir = mktempdir()
gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = ni * dx, num_cells_i = ni,
    kMin = 0.0, kMax = ztop, num_cells_k = round(Int, ztop / dz), l_q = lq,
    BCL = side_bc, BCR = side_bc, BCB = wall_bc, BCT = wall_bc, vars = vars)
ref_file = joinpath(tmpdir, "probe.ref")
model = ModelParameters(ts = ts, integration_time = Ttot, output_interval = Ttot,
    equation_set = "moist_compressible_XZ", ref_state_file = ref_file, grid_params = gp,
    physical_params = Dict(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                           :Kvdiff_water => 0.0, :tau_qss => 10.0, :alpha => 0.0,
                           :z_damp => 1.0e9, :f => 0.0),
    options = merge(Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                   :precipitation => false),
                   getk("sicg", "0") == "1" ? Dict{Symbol,Any}(:si_constrained_galerkin => true) : Dict{Symbol,Any}(),
                   getk("sd", "0") == "1" ? Dict{Symbol,Any}(:state_dependent_si => true) : Dict{Symbol,Any}()))
gp = model.grid_params
patch = createGrid(gp)
gpts = Scythe.getGridpoints(patch)
kDim = gp.kDim
z = gpts[1:kDim, end]
col = column(z; kind)
Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
patch.physical .= 0.0
si = vars[seedvar]
npts = size(patch.physical, 1)
ncols = div(npts, kDim)
for i in 1:npts
    k = uniform ? mod1(i, kDim) : i
    patch.physical[i, si, 1] = amp * sin(0.5 * sqrt(2.0) * k^2)
end
let u0 = parse(Float64, getk("u0", "0.0"))   # uniform background wind (periodic sides only)
    u0 != 0.0 && (patch.physical[:, vars["u"], 1] .+= u0)
end
spectralTransform!(patch); gridTransform!(patch)
hm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
mtile = createModelTile(patch, patch, model, hm)

