# tools/mass_refit_measure_rlr.jl -- the refit's mass and energy functionals on the 3-D cylinder
#
# The companion of tools/mass_refit_measure.jl for the RLR grid (spline r x Fourier λ x spline
# z; ring ri carries 4 + 4 ri points). Runs the FV-model fixture (test/fvw_model_fixtures.jl,
# `rlr = true`: the axisymmetric seed times an azimuthal modulation of wavenumbers 1-3, plus a
# tangential wind) through the single-tile model loop and records, per step and per variable,
# the change of the cylindrical quadrature functional
#
#     M[f] = Σ_g W_z(k) W_r(i) r_i (2π / N_ri) f_g          (= ∫∫∫ f r dr dλ dz on the mish)
#
# across (a) the dynamics (post-refit state n -> pre-refit var_np1) and (b) the per-step refit
# (var_np1 -> post-refit state n+1). The same is reported for the axisymmetric RiRk fixture
# (M = Σ W_z W_r r f) for the before/after table.
#
# Then, offline on the last pre-refit field of each variable, the RLR transform pair with three
# radial fits: unweighted (the old transform), r-weighted on wavenumber 0 only, r-weighted on
# every wavenumber (real and imaginary parts alike). Reported: the change of M (only wavenumber
# 0 carries it) and of the cylindrical quadratic functional Σ W r f² of the non-axisymmetric
# part, which a fit that is a projection in the cylindrical metric can only decrease.
#
#   julia --project=. tools/mass_refit_measure_rlr.jl [nsteps] [weight]
#
# weight = model (default: what ModelParameters installs, radial_fit_weight) or none (force the
# unweighted radial fit on both cylinders, the pre-fix transform).
using Scythe, Springsteel, SparseArrays, SharedArrays, Printf, LinearAlgebra
using Springsteel.CubicBSpline
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "test", "fvw_model_fixtures.jl"))

nsteps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 20
wmode = length(ARGS) >= 2 ? ARGS[2] : "model"
if wmode == "none"
    @eval Scythe radial_fit_weight(::AbstractString) = :none
end

# the quadrature weight of every mish point of an RiRk (i outer, k inner) or RLR (r, λ, z with
# z fastest) grid, with the cylindrical factor r (and 2π/N_ri on the rings)
function rm_weights(patch, pts; cyl = true)
    gp = patch.params
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    _, qwi = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    rm = isb.mishPoints
    W = zeros(size(pts, 1))
    kDim = gp.kDim
    for g in eachindex(W)
        r = pts[g, 1]
        i = findfirst(==(r), rm)
        k = mod1(g, kDim)
        wi = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * (cyl ? r : 1.0)
        wk = qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
        wl = gp.geometry == "RLR" ? 2π / (4 + 4 * (i + gp.patchOffsetL)) : 1.0
        W[g] = wi * wk * wl
    end
    return W
end

function rm_run(model, patch, pts, nsteps, names)
    V = model.grid_params.vars
    W = rm_weights(patch, pts)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    dyn = Dict(n => zeros(nsteps) for n in names); fit = Dict(n => zeros(nsteps) for n in names)
    sz = Dict(n => 0.0 for n in names); pre = Dict{String,Vector{Float64}}()
    for t in 1:(nsteps + 1)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        for n in names
            post = view(mt.tile.physical, :, V[n], 1)
            t > 1 && (fit[n][t-1] = sum(W .* (post .- pre[n])))
            sz[n] = max(sz[n], sum(W .* abs.(post)))
        end
        t == nsteps + 1 && break
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        for n in names
            pre[n] = copy(view(mt.var_np1, :, V[n]))
            dyn[n][t] = sum(W .* (pre[n] .- view(mt.tile.physical, :, V[n], 1)))
        end
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    kDim = model.grid_params.kDim
    rdbar = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 1))
    Md = sum(W .* [rdbar[mod1(g, kDim)] for g in eachindex(W)])
    return (; dyn, fit, sz, Md, W, pre)
end

function rm_report(label, model, res, names)
    println("\n=== $label (i_weight = $(repr(model.grid_params.i_weight))) ===")
    for n in names
        s = n == "rho_d" ? res.Md : res.sz[n]
        d = res.dyn[n] ./ s; f = res.fit[n] ./ s
        @printf("  %-6s dynamics: max|.| %.2e mean %+.2e | refit: max|.| %.2e mean %+.2e  (rel to %s)\n",
                n, maximum(abs, d), sum(d) / length(d), maximum(abs, f), sum(f) / length(f),
                n == "rho_d" ? "the total dry mass" : "max_t Σ W|f'|")
    end
end

# an RLR grid like `gp` whose radial fits are: :none everywhere, :k0 (wavenumber-0 spline
# r-weighted, the others unweighted) or :all (every wavenumber r-weighted)
function rm_variant(gp, which)
    g = createGrid(gp)
    for v in 1:size(g.ibasis.data, 2), z in 1:size(g.ibasis.data, 1)
        p = g.ibasis.data[z, v].params
        w = which === :all ? :radial : which === :k0 && z == 1 ? :radial : :none
        p.weight === w && continue
        g.ibasis.data[z, v] = CubicBSpline.Spline1D(CubicBSpline.SplineParameters(
            xmin = p.xmin, xmax = p.xmax, num_cells = p.num_cells, mubar = p.mubar,
            quadrature = p.quadrature, l_q = p.l_q, BCL = p.BCL, BCR = p.BCR, weight = w))
    end
    return g
end

# offline: the transform pair of the last pre-refit field under each radial-fit variant
function rm_offline(model, pts, res, names)
    gp = model.grid_params
    V = gp.vars
    W = res.W
    # ring mean of a field on the RLR mish, broadcast back to every ring point
    kDim = gp.kDim
    function ringmean(f)
        m = similar(f); g0 = 0
        r_prev = NaN; rows = Int[]
        flush!() = begin
            if !isempty(rows)
                for k in 1:kDim
                    idx = [rw for rw in rows if mod1(rw, kDim) == k]
                    m[idx] .= sum(f[idx]) / length(idx)
                end
            end
            empty!(rows)
        end
        for g in eachindex(f)
            if pts[g, 1] != r_prev
                flush!(); r_prev = pts[g, 1]
            end
            push!(rows, g)
        end
        flush!()
        return m
    end
    println("  offline transform pair of the last pre-refit fields:")
    println("    variant            var     ΔM / Σ W|f|      Δ Σ W r f'^2 / Σ W r f'^2 (non-axisymmetric part f')")
    for which in (:none, :k0, :all)
        g = rm_variant(gp, which)
        for n in names
            f = res.pre[n]
            g.physical .= 0.0
            g.physical[:, V[n], 1] .= f
            spectralTransform!(g); gridTransform!(g)
            u = g.physical[:, V[n], 1]
            fa = f .- ringmean(f); ua = u .- ringmean(u)
            @printf("    %-18s %-6s %+.2e        %+.2e\n", which, n,
                    sum(W .* (u .- f)) / sum(W .* abs.(f)),
                    (sum(W .* ua .^ 2) - sum(W .* fa .^ 2)) / sum(W .* fa .^ 2))
        end
    end
end

tmp = mktempdir()
names = ["rho_d", "E_t", "rho_v", "u", "v", "w"]

model, patch, pts, col = fvm_model(tmp, "rlr"; fv = false, condensation = false,
                                   precipitation = false, rlr = true)
fvm_seed!(patch, pts, model, col; rlr = true)
res = rm_run(model, patch, pts, nsteps, names)
rm_report("RLR (3-D cylinder, wavenumbers 0-3)", model, res, names)
rm_offline(model, pts, res, names)

model_a, patch_a, pts_a, col_a = fvm_model(tmp, "ax"; fv = false, condensation = false,
                                           precipitation = false, axisym = true)
fvm_seed!(patch_a, pts_a, model_a, col_a; axisym = true)
res_a = rm_run(model_a, patch_a, pts_a, nsteps, ["rho_d", "E_t", "rho_v"])
rm_report("axisymmetric r-z (RiRk)", model_a, res_a, ["rho_d", "E_t", "rho_v"])
