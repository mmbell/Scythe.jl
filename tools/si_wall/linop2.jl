# Matrix-free Arnoldi probe of the model's ONE-STEP map about a dry resting base, for 2-D boxes
# with horizontal structure: walled or periodic sides, options[:exact_si], the constrained
# vertical solve, per-direction l_q. The state is every carried array the step reads (spectral
# coefficients, AB3/AI2* histories, the horizontal-acoustic histories and, under exact_si, the
# solve's history planes). Linear by central differences about rest. Reports the leading Ritz
# values (|mu|, sigma = ln|mu|/ts, residual) and where the dominant eigenvector lives.
#
#   julia --project=. tools/si_wall/linop2.jl key=val ...
#     ni=6 nk=8 dx=2000 dz=250 ts=0.3 sides=walls|periodic wside=dirichlet|neumann (w on the
#     walls: no-slip, or free-slip, the model's rule since 2026-12-24)  lqh=2 lqv=2 (all vars; or
#     lqh_vars / lqv_vars lists)  xsi=0|1 lidrows=strong|natural  sicg=0|1  kind=stratified
#     m=250 (Krylov dimension)  vars=p,rho_d,u,w,E_t,Q_ss  pwall=neumann|natural|d2
#     patch_sicg_xsi=0|1 (exact_si strong lid rows replaced by a constrained treatment; see below)
using Scythe, Springsteel, SparseArrays, LinearAlgebra, Printf, Random
BLAS.set_num_threads(1)
kw = Dict{String,String}()
for a in ARGS; k, v = split(a, "="; limit = 2); kw[k] = v; end
g(k, d) = get(kw, k, d)
ni = parse(Int, g("ni", "6")); nk = parse(Int, g("nk", "8"))
dx = parse(Float64, g("dx", "2000")); dz = parse(Float64, g("dz", "250"))
ts = parse(Float64, g("ts", "0.3")); m = parse(Int, g("m", "250"))
sides = g("sides", "walls"); xsi = g("xsi", "0") == "1"; sicg = g("sicg", "0") == "1"
lqh = parse(Float64, g("lqh", "2.0")); lqv = parse(Float64, g("lqv", "2.0"))
lqh_vars = split(g("lqh_vars", "all"), ","); lqv_vars = split(g("lqv_vars", "all"), ",")
pvars = split(g("vars", "p,rho_d,u,w,E_t,Q_ss"), ",")
pwall = g("pwall", "neumann")
const Rd_ = 287.0; const g_ = 9.80665

vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))
wb(s) = s == "neumann" ? NeumannBC() : s == "d2" ? SecondDerivativeBC() : NaturalBC()
if sides == "periodic"
    side_bc = Dict(v => PeriodicBC() for v in keys(vars))
else
    side_bc = merge(Dict(v => NeumannBC() for v in keys(vars)),
                    Dict("u" => DirichletBC(),
                         "w" => g("wside", "dirichlet") == "neumann" ? NeumannBC() : DirichletBC()))
end
wall_bc = merge(Dict(v => wb(pwall) for v in keys(vars)), Dict("w" => DirichletBC()))
lq = Dict{String,Float64}("default" => 2.0)
for v in keys(vars)
    (lqh_vars == ["all"] || v in lqh_vars) && (lq[v] = lqh)
    (lqv_vars == ["all"] || v in lqv_vars) && (lq[v * "_k"] = lqv)
    haskey(lq, v) && !haskey(lq, v * "_k") && (lq[v * "_k"] = 2.0)
end
opts = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                        :precipitation => false)
xsi && (opts[:exact_si] = true; opts[:xsi_lid_rows] = g("lidrows", "strong"))
sicg && (opts[:si_constrained_galerkin] = true)
hsi = g("hsi", "0") == "1"
hsi && (opts[:horizontal_semiimplicit] = true)
if g("hsicg", "0") == "1"
    # OFFLINE MONKEYPATCH (probe only): the horizontal SI's per-level u-solve in the Dirichlet
    # subspace instead of wall-row replacement. The scalar-alpha spline assembly returns a
    # constrained factor, and horizontal_si_correct! is re-evaluated from its source with the
    # load-row zeroing removed (the constrained solve needs the full load M0'W rhs).
    @eval Main struct HCF{F} <: Factorization{Float64}; Z::Matrix{Float64}; F::F; end
    @eval Main Base.size(c::HCF) = (size(c.Z, 1), size(c.Z, 1))
    @eval Main LinearAlgebra.ldiv!(x::AbstractVector, c::HCF, b::AbstractVector) = (x .= c.Z * (c.F \ (c.Z' * b)); x)
    @eval Scythe function _assemble_spline_matrix(d, α::Float64, β::Float64,
            bc_bottom::BoundaryConditions, bc_top::BoundaryConditions)
        A = (-α) .* (d.M1' * (d.W .* d.M1)) .+ β .* (d.M0' * (d.W .* d.M0))
        Z = _dirichlet_subspace(d.Nb, _is_dirichlet(bc_bottom), _is_dirichlet(bc_top))
        return Main.HCF(Z, lu(Z' * A * Z))
    end
    srcf = joinpath(pkgdir(Scythe), "src", "horizontal_si.jl")
    txt = read(srcf, String)
    txt = replace(txt, "if hsd.dirichlet[1]; hsd.load[1] = 0.0; end" => "",
                       "if hsd.dirichlet[2]; hsd.load[end] = 0.0; end" => "")
    for ex in Meta.parseall(txt).args
        ex isa Expr || continue
        e = ex.head === :macrocall ? ex.args[end] : ex
        e isa Expr && e.head === :function || continue
        occursin("horizontal_si_correct!", string(e.args[1])) || continue
        Core.eval(Scythe, e)
        println("# hsicg: re-evaluated ", first(string(e.args[1]), 60))
    end
end
tmp = mktempdir()
gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = ni * dx, num_cells_i = ni,
    kMin = 0.0, kMax = nk * dz, num_cells_k = nk, l_q = lq,
    BCL = side_bc, BCR = side_bc, BCB = wall_bc, BCT = wall_bc, vars = vars)
ref_file = joinpath(tmp, "l2.ref")
model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
    equation_set = "moist_compressible_XZ", ref_state_file = ref_file, grid_params = gp,
    physical_params = Dict(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                           :Kvdiff_water => 0.0, :tau_qss => parse(Float64, g("tauqss", "10.0")), :alpha => 0.0,
                           :z_damp => 1.0e9, :f => 0.0),
    options = opts)
gp = model.grid_params
patch = createGrid(gp)
kDim = gp.kDim
pts = Scythe.getGridpoints(patch)
z = pts[1:kDim, end]
gam = (300.0 - 195.0) / 17000.0
Tk = [300.0 - gam * zz for zz in z]
p_Pa = [101325.0 * ((300.0 - gam * zz) / 300.0)^(g_ / (Rd_ * gam)) for zz in z]
Scythe.write_exact_ref_mc(ref_file, z, p_Pa, p_Pa ./ (Rd_ .* Tk), zeros(kDim), zeros(kDim))
patch.physical .= 0.0
spectralTransform!(patch); gridTransform!(patch)
hm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
mtile = Scythe.createModelTile(patch, patch, model, hm)
esd = nothing
if xsi
    esd = Scythe.create_exact_si_data(patch, model, mtile.mc_ref_diag.Pxi_prof,
        collect(view(Springsteel.ref_rho_t(mtile.ref_state), :, 1:2)),
        collect(view(Springsteel.ref_rho_d(mtile.ref_state), :, 1:2)),
        collect(view(Springsteel.ref_total_energy(mtile.ref_state), :, 1:2) .+
                view(Springsteel.ref_pressure(mtile.ref_state), :, 1:2)))
end
npts = size(patch.physical, 1); ncols = div(npts, kDim)
hsd = nothing; u_incr = zeros(npts, 6)
if hsi
    hsd = Scythe.create_horizontal_solve_data(patch, model, mtile.mc_ref_diag.Pxi_prof,
        collect(view(Springsteel.ref_rho_t(mtile.ref_state), :, 1)),
        collect(view(Springsteel.ref_rho_d(mtile.ref_state), :, 1)),
        collect(view(Springsteel.ref_total_energy(mtile.ref_state), :, 1) .+
                view(Springsteel.ref_pressure(mtile.ref_state), :, 1)))
end
hfields = zeros(npts, Scythe.XSI_NPLANES); xstar = zeros(npts, 3)
vidx = [vars[v] for v in pvars]
hist = Any[mtile.expdot_nm1, mtile.expdot_nm2, mtile.impdot_n, mtile.impdot_nm1]
size(mtile.hacdot_n, 1) == npts && append!(hist, [mtile.hacdot_n, mtile.hacdot_nm1])
blocks = Tuple{Symbol,Int,Int}[]
for v in vidx; push!(blocks, (:spec, v, size(patch.spectral, 1))); end
for h in eachindex(hist), v in vidx; push!(blocks, (Symbol("h", h), v, npts)); end
if xsi; for pl in 1:Scythe.XSI_NPLANES; push!(blocks, (:hf, pl, npts)); end; end
if hsi; for pl in 1:6; push!(blocks, (:ui, pl, npts)); end; end
N = sum(last(b) for b in blocks)
vname = Dict(i => v for (v, i) in vars)
scale = Dict("p" => 1e-3, "rho_d" => 1e-8, "w" => 1e-5, "u" => 1e-5, "E_t" => 1e-3, "Q_ss" => 1e-8,
             "rho_v" => 1e-8, "rho_r" => 1e-8, "rho_c" => 1e-8)
epsv = Float64[]
for (kind, v, n) in blocks
    append!(epsv, fill(kind in (:hf, :ui) ? 1e-5 : scale[vname[v]], n))
end
println("# N = $N  ni=$ni nk=$nk dx=$dx dz=$dz ts=$ts sides=$sides wside=$(g("wside","dirichlet")) xsi=$xsi lidrows=$(g("lidrows","strong")) sicg=$sicg hsi=$hsi hsicg=$(g("hsicg","0")) lqh=$lqh($(join(lqh_vars,","))) lqv=$lqv($(join(lqv_vars,","))) pwall=$pwall")

function set_state!(X)
    patch.spectral .= 0.0
    for h in hist; h .= 0.0; end
    mtile.expdot_n .= 0.0; mtile.impdot_nm2 .= 0.0; hfields .= 0.0; u_incr .= 0.0
    o = 0
    for (kind, v, n) in blocks
        x = view(X, o+1:o+n)
        if kind === :spec; patch.spectral[:, v] .= x
        elseif kind === :hf; hfields[:, v] .= x
        elseif kind === :ui; u_incr[:, v] .= x
        else; hist[parse(Int, string(kind)[2:end])][:, v] .= x; end
        o += n
    end
    gridTransform!(patch)
end
function get_state()
    X = zeros(N); o = 0
    for (kind, v, n) in blocks
        X[o+1:o+n] .= kind === :spec ? view(patch.spectral, :, v) :
                      kind === :hf ? view(hfields, :, v) : kind === :ui ? view(u_incr, :, v) :
                      view(hist[parse(Int, string(kind)[2:end])], :, v)
        o += n
    end
    X
end
const TSTEP = 10
function step!()
    xsi && Scythe.exact_si_load_history!(mtile, hfields, TSTEP, 1)
    hsi && Scythe.horizontal_si_load_increment!(mtile, u_incr, TSTEP, 1)
    for c in 1:ncols; Scythe.advance_column(mtile, c, TSTEP); end
    if xsi
        for (j, v) in enumerate(("u", "w", "p"))   # the solve's (u*, w*, p'*) planes
            xstar[:, j] .= view(mtile.var_np1, :, vars[v])
        end
        Scythe.exact_si_solve!(hfields, esd, patch, model, TSTEP, xstar)
        for c in 1:ncols
            cs = (c - 1) * kDim + 1
            Scythe.exact_si_apply_column!(mtile, cs, cs + kDim - 1, TSTEP, hfields, 1)
        end
    end
    Scythe.calcTendency(mtile)
    hsi && (u_incr .= Scythe.horizontal_si_correct!(patch.spectral, patch, model, hsd, TSTEP))
end
F(X) = (set_state!(X); step!(); get_state())
Amul(y) = (F(epsv .* y) .- F(-(epsv .* y))) ./ (2 .* epsv)   # in scaled coordinates

# Arnoldi (no restart) from a broadband start
Random.seed!(7)
V = zeros(N, m + 1); H = zeros(m + 1, m)
v0 = randn(N); V[:, 1] .= v0 ./ norm(v0)
t0 = time(); mm = m
for j in 1:m
    w = Amul(V[:, j])
    for i in 1:j
        H[i, j] = dot(V[:, i], w); w .-= H[i, j] .* V[:, i]
    end
    for i in 1:j   # reorthogonalize
        c = dot(V[:, i], w); H[i, j] += c; w .-= c .* V[:, i]
    end
    H[j+1, j] = norm(w)
    if H[j+1, j] < 1e-12; global mm = j; break; end
    V[:, j+1] .= w ./ H[j+1, j]
end
println(@sprintf("# Arnoldi m=%d in %.0f s", mm, time() - t0))
E = eigen(H[1:mm, 1:mm])
o = sortperm(abs.(E.values), rev = true)
for r in o[1:8]
    mu = E.values[r]; y = E.vectors[:, r]
    res = abs(H[mm+1, mm] * y[end]) / norm(y)
    println(@sprintf("  |mu|=%.6f sigma=% .4f 1/s  arg=% .3f  ritz-residual=%.1e", abs(mu),
                     log(abs(mu)) / ts, angle(mu), res))
end
println("# Ritz |mu| > 1+1e-6 with residual < 1e-3: ",
        count(r -> abs(E.values[r]) > 1 + 1e-6 &&
              abs(H[mm+1, mm] * E.vectors[end, r]) / norm(E.vectors[:, r]) < 1e-3, 1:mm))
# Dominant eigenvector -> mish structure of p' (abs), location of its maximum
y = E.vectors[:, o[1]]
x = real.(V[:, 1:mm] * y) .* epsv
set_state!(x)
P = abs.(reshape(patch.physical[:, vars["p"], 1], kDim, ncols))
U = abs.(reshape(patch.physical[:, vars["u"], 1], kDim, ncols))
W = abs.(reshape(patch.physical[:, vars["w"], 1], kDim, ncols))
km, cm = Tuple(argmax(P))
println(@sprintf("# dominant |p'| max at x-column %d of %d (x=%.0f m), z=%.0f m (k=%d of %d)",
                 cm, ncols, pts[(cm - 1) * kDim + 1, 1], z[km], km, kDim))
println("# |p'| by column (max over z), normalized: ",
        join([@sprintf("%.2f", maximum(P[:, c]) / maximum(P)) for c in 1:ncols], " "))
println("# |p'| by level (max over x), normalized, bottom->top: ",
        join([@sprintf("%.2f", maximum(P[k, :]) / maximum(P)) for k in 1:kDim], " "))
println(@sprintf("# max|u|/max|w| in the mode: %.3g", maximum(U) / max(maximum(W), 1e-300)))
