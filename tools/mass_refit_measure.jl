# tools/mass_refit_measure.jl -- where does the quadrature mass of the carried state change?
#
# Measures, per step and per variable, the change of the quadrature integral of the carried
# perturbation state across (a) the dynamics step (post-refit state n -> pre-refit var_np1) and
# (b) the per-step spline refit (pre-refit var_np1 -> post-refit state n+1), on the FV-model
# fixture's RiRk slice in three configurations: axisymmetric (r-z), Cartesian walled x-z,
# Cartesian periodic x-z; each with a chosen vertical BC family. Two functionals: the Cartesian
# sum_g W_g f_g and the cylindrical sum_g W_g r_g f_g (W = the Gauss mish weights).
#
# Then decomposes the refit of the last step's pre-refit field offline: radial/horizontal-only
# and vertical-only 1-D projections, with the model's BCs, with the filter off (l_q -> 0), and
# with the axis BC replaced by R0 (natural), and an r-weighted Galerkin projection.
#
#   julia --project=. tools/mass_refit_measure.jl [nsteps]
using Scythe, Springsteel, SparseArrays, SharedArrays, Printf, LinearAlgebra
using Springsteel: NeumannBC, DirichletBC, NaturalBC, PeriodicBC, SecondDerivativeBC
using Springsteel.CubicBSpline
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "test", "fvw_model_fixtures.jl"))

# the fixture's model with a chosen vertical scalar BC family (:neumann = the fixture's, :natural
# = the production cases', :d2 = SecondDerivativeBC)
function mm_model(tmpdir, tag; axisym, periodic, vbc = :neumann, ts = 0.5, moist = false,
                  extra = Dict{Symbol,Any}())
    fam = vbc === :neumann ? NeumannBC() : vbc === :natural ? NaturalBC() : SecondDerivativeBC()
    model, patch, pts, col = fvm_model(tmpdir, tag; fv = false, axisym, periodic, ts,
                                       condensation = moist, precipitation = moist, extra)
    gp0 = model.grid_params
    tb = Dict{String,Any}(v => fam for v in keys(gp0.vars)); tb["w"] = DirichletBC()
    gp = GridParameters(geometry = "RiRk", iMin = gp0.iMin, iMax = gp0.iMax,
        num_cells_i = gp0.num_cells_i, kMin = gp0.kMin, kMax = gp0.kMax,
        num_cells_k = gp0.num_cells_k, BCL = gp0.BCL, BCR = gp0.BCR, BCB = tb, BCT = tb,
        vars = gp0.vars)
    model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
        equation_set = model.equation_set, ref_state_file = model.ref_state_file,
        grid_params = gp, physical_params = model.physical_params, options = model.options,
        output_dir = tmpdir, initial_conditions = "ics.csv")
    patch = createGrid(model.grid_params)
    return model, patch, Scythe.getGridpoints(patch), col
end

function mm_weights(model, patch; cyl)
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    wi = [Scythe.WT_GAUSS_W[mod1(i, 3)] * isb.params.DX * (cyl ? isb.mishPoints[i] : 1.0)
          for i in 1:length(isb.mishPoints)]
    wk = [Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX for k in 1:length(ksb.mishPoints)]
    return vec([wk[k] * wi[i] for k in eachindex(wk), i in eachindex(wi)])
end

const MM_VARS = ("rho_d", "E_t", "rho_v", "p", "u", "w")

# run nsteps, recording the per-step dynamics and refit changes of both functionals
function mm_run(model, patch, nsteps)
    V = model.grid_params.vars
    names = [n for n in MM_VARS if haskey(V, n) || (n == "rho_v" && haskey(V, "nu_v"))]
    slot(n) = haskey(V, n) ? V[n] : V["nu_v"]
    Wc = mm_weights(model, patch; cyl = false); Wr = mm_weights(model, patch; cyl = true)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    @assert size(mt.tile.physical, 1) == length(Wc)
    splineTransform!(shared, patch, mt.tile)
    kDim = model.grid_params.kDim
    rdbar = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 1))
    Md = sum(Wc .* [rdbar[mod1(g, kDim)] for g in eachindex(Wc)])
    Mdr = sum(Wr .* [rdbar[mod1(g, kDim)] for g in eachindex(Wr)])
    dyn = Dict(n => zeros(nsteps, 2) for n in names); fit = Dict(n => zeros(nsteps, 2) for n in names)
    scale = Dict{String,Vector{Float64}}()
    pre = Dict{String,Vector{Float64}}()
    lastpre = nothing
    gaussdef = Float64[]
    for t in 1:nsteps
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        post = Dict(n => copy(view(mt.tile.physical, :, slot(n), 1)) for n in names)
        if t > 1
            for n in names
                fit[n][t-1, 1] = sum(Wc .* (post[n] .- pre[n]))
                fit[n][t-1, 2] = sum(Wr .* (post[n] .- pre[n]))
            end
        end
        # the radial Gauss defect of the advective dry continuity: Σ W r (u ρ'_r + ρ' u_r + ρ' u/r)
        # = Σ W (r ρ' u)_r, whose exact integral is the boundary flux (zero: r = 0 and u = 0)
        if haskey(V, "v")
            ph = mt.tile.physical; id = V["rho_d"]; iu = V["u"]
            rr = [patch.ibasis.data[1, 1].mishPoints[div(g - 1, kDim) + 1] for g in 1:size(ph, 1)]
            Dr = sum(Wc .* (rr .* ph[:, iu, 1] .* ph[:, id, 2] .+ rr .* ph[:, id, 1] .* ph[:, iu, 2] .+
                            ph[:, id, 1] .* ph[:, iu, 1]))
            push!(gaussdef, Dr * model.ts / Mdr)
        end
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        for n in names
            pre[n] = copy(view(mt.var_np1, :, slot(n)))
            dyn[n][t, 1] = sum(Wc .* (pre[n] .- post[n]))
            dyn[n][t, 2] = sum(Wr .* (pre[n] .- post[n]))
            sc = [sum(Wc .* abs.(post[n])), sum(Wr .* abs.(post[n]))]
            scale[n] = t == 1 ? sc : max.(scale[n], sc)     # the largest size over the run
        end
        lastpre = copy(mt.var_np1)
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    # the last refit
    tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
    for n in names
        post = view(mt.tile.physical, :, slot(n), 1)
        fit[n][nsteps, 1] = sum(Wc .* (post .- pre[n]))
        fit[n][nsteps, 2] = sum(Wr .* (post .- pre[n]))
    end
    return (; names, dyn, fit, Md, Mdr, scale, lastpre, slot, mt, gaussdef)
end

# ── offline 1-D projections of one field f (kDim x iDim on the mish) ───────────────────────
# Galerkin fit with the spline `sp` along dimension `dim` (1 = vertical, 2 = horizontal) and an
# optional mish weight `wt` (the r-weighted variant: minimise sum W wt (fit - f)^2 + filter)
function proj1d(sp::CubicBSpline.Spline1D, f::AbstractMatrix, dim::Int; wt = nothing)
    out = similar(f)
    if wt === nothing
        for j in 1:size(f, 3 - dim)
            v = dim == 1 ? f[:, j] : f[j, :]
            sp.uMish .= v
            CubicBSpline.SBtransform!(sp); CubicBSpline.SAtransform!(sp); CubicBSpline.SItransform!(sp)
            dim == 1 ? (out[:, j] .= sp.uMish) : (out[j, :] .= sp.uMish)
        end
        return out
    end
    # weighted: build the weighted Gram from the basis at the mish points
    prm = sp.params
    x = sp.mishPoints
    qw = [Scythe.WT_GAUSS_W[mod1(i, 3)] * prm.DX for i in eachindex(x)]
    Mdim = prm.bDim
    Φ = zeros(length(x), Mdim)
    for (i, xi) in enumerate(x), m in 1:Mdim
        Φ[i, m] = CubicBSpline.basis(prm, m - 2, xi, 0)
    end
    Γ = Matrix(sp.gammaBC)
    eps_q = ((prm.l_q * prm.DX) / (2π))^6
    Q = zeros(Mdim, Mdim)
    qpts, qwts = CubicBSpline._quadrature_rule(prm.mubar, prm.quadrature)
    for mc in 0:(prm.num_cells-1), mu in 1:prm.mubar
        xx = prm.xmin + mc * prm.DX + qpts[mu] * prm.DX
        d3 = [CubicBSpline.basis(prm, m - 2, xx, 3) for m in 1:Mdim]
        Q .+= prm.DX * qwts[mu] * eps_q .* (d3 * d3')
    end
    G = Γ * (Φ' * Diagonal(qw .* wt) * Φ + Q) * Γ'
    for j in 1:size(f, 3 - dim)
        v = dim == 1 ? f[:, j] : f[j, :]
        b = Γ * (Φ' * (qw .* wt .* v))
        a = Γ' * (G \ b)
        dim == 1 ? (out[:, j] .= Φ * a) : (out[j, :] .= Φ * a)
    end
    return out
end

function spline_like(sp::CubicBSpline.Spline1D; BCL = sp.params.BCL, BCR = sp.params.BCR,
                     l_q = sp.params.l_q)
    p = sp.params
    return CubicBSpline.Spline1D(CubicBSpline.SplineParameters(xmin = p.xmin, xmax = p.xmax,
        num_cells = p.num_cells, mubar = p.mubar, quadrature = p.quadrature, l_q = l_q,
        BCL = BCL, BCR = BCR))
end

function decompose(model, patch, f; cyl)
    kDim = model.grid_params.kDim
    F = reshape(f, kDim, :)
    isp = patch.ibasis.data[1, model.grid_params.vars["rho_d"]]
    ksp = patch.kbasis.data[model.grid_params.vars["rho_d"]]
    wz = [Scythe.WT_GAUSS_W[mod1(k, 3)] * ksp.params.DX for k in 1:kDim]
    wx = [Scythe.WT_GAUSS_W[mod1(i, 3)] * isp.params.DX for i in 1:size(F, 2)]
    r = isp.mishPoints
    wxr = cyl ? wx .* r : wx
    M(G, wh) = sum(wz[k] * wh[i] * G[k, i] for k in 1:kDim, i in 1:size(G, 2))
    M0 = M(F, wxr); scale = M(abs.(F), wxr)
    rows = Tuple{String,Float64,Float64}[]
    rel(G) = (M(G, wxr) - M0) / scale
    relc(G) = (M(G, wx) - M(F, wx)) / M(abs.(F), wx)
    push!(rows, ("horizontal only (model BCs, l_q)", rel(proj1d(isp, F, 2)), relc(proj1d(isp, F, 2))))
    push!(rows, ("vertical only (model BCs, l_q)", rel(proj1d(ksp, F, 1)), relc(proj1d(ksp, F, 1))))
    push!(rows, ("both (horizontal then vertical)", rel(proj1d(ksp, proj1d(isp, F, 2), 1)),
                 relc(proj1d(ksp, proj1d(isp, F, 2), 1))))
    i0 = spline_like(isp; l_q = 1e-8)
    push!(rows, ("horizontal only, filter off", rel(proj1d(i0, F, 2)), relc(proj1d(i0, F, 2))))
    iR0 = spline_like(isp; BCL = CubicBSpline.R0)
    push!(rows, ("horizontal only, left BC R0", rel(proj1d(iR0, F, 2)), relc(proj1d(iR0, F, 2))))
    push!(rows, ("horizontal only, r-weighted Galerkin", rel(proj1d(isp, F, 2; wt = r)),
                 relc(proj1d(isp, F, 2; wt = r))))
    push!(rows, ("horizontal only, unweighted via the weighted code", rel(proj1d(isp, F, 2; wt = ones(length(r)))),
                 relc(proj1d(isp, F, 2; wt = ones(length(r))))))
    return rows
end

function report(label, model, patch, res; cyl)
    println("\n=== $label ===")
    if !isempty(res.gaussdef)
        d = res.dyn["rho_d"][:, 2] ./ res.Mdr
        @printf("  radial Gauss defect -dt Σ W (r ρ' u)_r / M_r: max|.| %.2e; dynamics Σ W r ρ_d' change max|.| %.2e; corr %.3f; last 5: defect %s dyn %s\n",
                maximum(abs, res.gaussdef), maximum(abs, d),
                sum(-res.gaussdef .* d) / sqrt(sum(res.gaussdef .^ 2) * sum(d .^ 2)),
                string(round.(-res.gaussdef[end-4:end], sigdigits = 3)), string(round.(d[end-4:end], sigdigits = 3)))
    end
    println("  BCs of rho_d: i ", model.grid_params.BCL["rho_d"], " | ", model.grid_params.BCR["rho_d"],
            "; k ", model.grid_params.BCB["rho_d"], " | ", model.grid_params.BCT["rho_d"],
            "; l_q i=", patch.ibasis.data[1, 1].params.l_q, " k=", patch.kbasis.data[1].params.l_q)
    for n in res.names
        for (j, fn) in ((1, "sum W f"), (2, "sum W r f"))
            s = n == "rho_d" ? (j == 1 ? res.Md : res.Mdr) : res.scale[n][j]
            s == 0.0 && (s = 1.0)
            d = res.dyn[n][:, j] ./ s; f = res.fit[n][:, j] ./ s
            @printf("  %-6s %-10s dynamics: max|.| %.2e mean %+.2e | refit: max|.| %.2e mean %+.2e  (rel to %s)\n",
                    n, fn, maximum(abs, d), sum(d) / length(d), maximum(abs, f), sum(f) / length(f),
                    n == "rho_d" ? "total rho_d" : "max_t sum W|f'|")
        end
    end
    for (fname, fslot) in (("rho_d", res.slot("rho_d")), ("E_t", res.slot("E_t")))
        rows = decompose(model, patch, res.lastpre[:, fslot]; cyl)
        println("  offline decomposition of the last pre-refit $fname (rel to sum W|f'|): [functional of this geometry] [Cartesian sum W f]")
        for (nm, a, b) in rows
            @printf("    %-52s %+.2e   %+.2e\n", nm, a, b)
        end
    end
end

nsteps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 40
suite = length(ARGS) >= 2 ? ARGS[2] : "bc"
tmp = mktempdir()
const SDSI = Dict{Symbol,Any}(:state_dependent_si => true)
if suite == "cyl"
    model, patch, pts, col = mm_model(tmp, "cylonly"; axisym = true, periodic = false, vbc = :natural)
    fvm_seed!(patch, pts, model, col; axisym = true)
    res = mm_run(model, patch, nsteps)
    report("axisymmetric r-z, vertical natural (TC case)", model, patch, res; cyl = true)
    exit()
end
if suite == "si"
    for (label, axisym, periodic, moist, extra) in (
            ("Cartesian walls natural, moist, reference-coefficient SI", false, false, true, Dict{Symbol,Any}()),
            ("Cartesian walls natural, moist, state-dependent SI", false, false, true, SDSI),
            ("Cartesian periodic natural, moist, state-dependent SI", false, true, true, SDSI),
            ("Cartesian walls natural, dry seed, state-dependent SI", false, false, false, SDSI),
            ("axisymmetric natural, moist, state-dependent SI", true, false, true, SDSI))
        tag = replace(label, r"[^A-Za-z0-9]" => "")
        model, patch, pts, col = mm_model(tmp, tag; axisym, periodic, vbc = :natural, moist, extra)
        fvm_seed!(patch, pts, model, col; axisym, periodic)
        res = mm_run(model, patch, nsteps)
        report(label, model, patch, res; cyl = axisym)
    end
    exit()
end
for (label, axisym, periodic, vbc) in (("axisymmetric r-z, vertical Neumann (fixture)", true, false, :neumann),
                                       ("axisymmetric r-z, vertical natural (TC case)", true, false, :natural),
                                       ("Cartesian x-z walls, vertical Neumann", false, false, :neumann),
                                       ("Cartesian x-z walls, vertical natural (OWB/O01 case)", false, false, :natural),
                                       ("Cartesian x-z periodic, vertical natural (RCE case)", false, true, :natural),
                                       ("Cartesian x-z periodic, vertical d2", false, true, :d2))
    tag = replace(label, r"[^A-Za-z0-9]" => "")
    model, patch, pts, col = mm_model(tmp, tag; axisym, periodic, vbc)
    fvm_seed!(patch, pts, model, col; axisym, periodic)
    res = mm_run(model, patch, nsteps)
    report(label, model, patch, res; cyl = axisym)
end
