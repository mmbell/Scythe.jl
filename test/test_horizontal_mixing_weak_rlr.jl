# test/test_horizontal_mixing_weak_rlr.jl -- the weak-form horizontal mixing on the RLR cylinder
# (moist_compressible_RLR: spline r × Fourier λ × spline z), src/horizontal_mixing_weak.jl: the
# ring Fourier channel of the apply (`_hm_bsum_rlr!`), the azimuthal fluxes of the water and
# heat legs, the guard's measured spectral radius.
#
# The instrument is test_horizontal_mixing_weak.jl's: the increment's own B-vector, applied on
# zero arrays, summed through the halo maps and solved on the patch, integrated on the
# cylinder's quadrature W_r r (2π/N_q) W_z (wavenumber 0 alone).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")

const HMR_SMAG = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0, :Khdiff_water => -1.0,
                                      :Khdiff_heat => -1.0)
const HMR_K = 300.0
const HMR_CONST = Dict{Symbol,Float64}(:Khdiff_water => HMR_K, :Khdiff_heat => HMR_K)
const HMR_WATER = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0, :Khdiff_water => -1.0,
                                       :Khdiff_heat => 0.0)
const HMR_HEAT = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0, :Khdiff_heat => -1.0)

"Tiles of `patch` (the model loop's, in one process)."
function hmr_tiles(model, patch, ntiles)
    tiles = calcTileSizes(patch, ntiles)
    shared = SharedArray{Float64}(size(patch.spectral))
    shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mts = Scythe.ModelTile[]
    push!(mts, createModelTile(patch, tiles[1], model, firstMap))
    for i in 2:ntiles
        push!(mts, createModelTile(patch, tiles[i], model, mts[i-1].haloSendMap))
    end
    for mt in mts
        splineTransform!(shared, patch, mt.tile)
    end
    return mts, shared
end

"Sum per-tile spectral arrays into the patch layout through the halo maps, and solve."
function hmr_merge(model, mts, specs)
    shared = SharedArray{Float64}(size(createGrid(model.grid_params).spectral))
    shared .= 0.0
    saved = [copy(mt.tile.spectral) for mt in mts]
    for (mt, s) in zip(mts, specs)
        mt.tile.spectral .= s
    end
    halos = [Scythe.extract_halo_values(mt.tile) for mt in mts]
    for mt in mts
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
    end
    for i in 2:length(mts)
        Scythe.accumulate_at_map!(shared, mts[i].haloReceiveMap, halos[i-1])
    end
    Scythe.accumulate_at_map!(shared, mts[end].haloSendMap, halos[end])
    for (mt, s) in zip(mts, saved)
        mt.tile.spectral .= s
    end
    out = createGrid(model.grid_params)
    out.spectral .= shared
    gridTransform!(out)
    return out
end

"One step on `ntiles` tiles: the reconstructed weak INCREMENT alone, the state after, the tiles."
function hmr_step(model, patch, ntiles)
    mts, shared = hmr_tiles(model, patch, ntiles)
    shared .= 0.0
    for mt in mts
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        Scythe.hmix_weak_prepass!(mt)
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, 1)
        end
    end
    incs = Matrix{Float64}[]
    for mt in mts
        z = zeros(size(mt.tile.spectral))
        if mt.hmix.active
            Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
            mt.hmix.ready = true
        end
        push!(incs, z)
    end
    inc = hmr_merge(model, mts, incs)
    for mt in mts
        Scythe.calcTendency(mt)
    end
    state = hmr_merge(model, mts, [mt.tile.spectral for mt in mts])
    return inc, state, mts, incs
end

"The cylinder's quadrature weight of every RLR mish point: W_r r (2π/N_q) W_z."
function hmr_weights(patch)
    gp = patch.params
    pts = Scythe.getGridpoints(patch)
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    _, qwi = Springsteel.CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = Springsteel.CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    rm = isb.mishPoints
    W = zeros(size(pts, 1))
    for g in eachindex(W)
        i = findfirst(==(pts[g, 1]), rm)
        k = mod1(g, gp.kDim)
        W[g] = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * pts[g, 1] *
               (2π / (4 + 4 * (i + gp.patchOffsetL))) *
               qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
    end
    return W
end

hmr_rel(w, D) = sum(w .* D) / sum(w .* abs.(D))

"""
The fixture's RLR seed (`fvm_seed!(rlr = true)`: wavenumbers 1-3 in every field, a tangential
wind) plus an azimuthally modulated vapor plume and a pressure bump / dry-density dip off the
axis, so T, the vapor and every water slot have r AND λ structure.
"""
function hmr_seed!(patch, pts, model, col; azm = λ -> 1.0 + 0.3 * cos(λ) + 0.2 * sin(2λ) + 0.1 * cos(3λ - 0.4))
    fvm_seed!(patch, pts, model, col; rlr = true, azm = azm)
    V = model.grid_params.vars
    rv = Scythe.mc_slot(V, "rho_v")
    for g in 1:size(patch.physical, 1)
        r = pts[g, 1]; lam = pts[g, 2]; z = pts[g, end]
        a = azm(lam)
        patch.physical[g, rv, 1] = 1.0e-3 * a * exp(-((r - 0.4 * FVM_SPAN) / 4000.0)^2 -
                                                    ((z - 2500.0) / 1200.0)^2)
        b = a * exp(-((r - 0.6 * FVM_SPAN) / 5000.0)^2 - ((z - 3000.0) / 2000.0)^2)
        patch.physical[g, V["p"], 1] += 80.0 * b
        patch.physical[g, V["rho_d"], 1] -= 4.0e-3 * b
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return nothing
end

"The wavenumber-0 rows of an RLR spectral array (per vertical mode the first radial block)."
function hmr_wn0_rows(gp)
    nblk = 1 + 2 * (gp.iDim + gp.patchOffsetL)
    return vcat([((z - 1) * nblk * gp.b_iDim) .+ (1:gp.b_iDim) for z in 1:gp.b_kDim]...)
end

"The apply's allocations, behind a function barrier."
function hmr_apply_allocs(hm, z, ts)
    hm.ready = true
    Scythe.hmix_weak_apply!(hm, z, ts)
    hm.ready = true
    return @allocations(Scythe.hmix_weak_apply!(hm, z, ts))
end

@testset "weak-form horizontal mixing on the RLR cylinder" begin

    @testset "selection: the water and heat legs are weak on RLR, Smagorinsky and constant K" begin
        mktempdir() do tmp
            for (pp, water, heat, kwc, khc) in ((HMR_SMAG, true, true, 0.0, 0.0),
                                                (HMR_CONST, true, true, HMR_K, HMR_K),
                                                (HMR_WATER, true, false, 0.0, 0.0),
                                                (HMR_HEAT, false, true, 0.0, 0.0))
                model, patch, pts, col = fvm_model(tmp, "sel"; fv = false, rlr = true, ppx = pp)
                mts, _ = hmr_tiles(model, patch, 1)
                hm = mts[1].hmix
                @test hm.active && hm.kind == 4
                @test hm.water == water && hm.heat == heat
                @test hm.kwc == kwc && hm.khc == khc
                @test size(hm.Fy) == size(hm.Fx) && size(hm.PFy) == size(hm.PFx)
                # the rings are the tile's own, every radius once
                @test length(hm.rings) == model.grid_params.iDim
                @test all(hm.rings[q] === mts[1].tile.jbasis.data[q, 1] for q in eachindex(hm.rings))
                @test sum(hm.rnpts) * model.grid_params.kDim == size(mts[1].tile.physical, 1)
            end
            # off is inert
            model, patch, pts, col = fvm_model(tmp, "off"; fv = false, rlr = true)
            mts, _ = hmr_tiles(model, patch, 1)
            @test !mts[1].hmix.active
        end
    end

    @testset "the apply on a prescribed flux: wavenumber 0 conserved, one tile = two tiles" begin
        # An analytic flux with r, λ and z structure written into every tile's Fx, Fy, PFx,
        # PFy and P, applied, merged through the halo maps and solved on the patch. Every
        # field's cylinder integral (wavenumber 0) is unchanged to rounding: the azimuthal flux
        # never reaches wavenumber 0 and the radial one is the axisymmetric B-sum.
        mktempdir() do tmp
            function run(ntiles)
                model, patch, pts, col = fvm_model(tmp, "pf"; fv = false, rlr = true, ppx = HMR_SMAG)
                hmr_seed!(patch, pts, model, col)
                mts, _ = hmr_tiles(model, patch, ntiles)
                specs = Matrix{Float64}[]
                for mt in mts
                    hm = mt.hmix; tp = mt.tilepoints
                    for g in axes(hm.Fx, 1)
                        r = tp[g, 1]; lam = tp[g, 2]; z = tp[g, end]
                        for f in 1:hm.nf
                            hm.Fx[g, f] = f * (1.0 + sin(2pi * r / FVM_SPAN + 0.3 * f) * cos(lam)) * exp(-z / 4000.0)
                            hm.Fy[g, f] = (cos(2lam + 0.2 * f) + 0.5 * sin(3lam)) * exp(-z / 3000.0) * r / FVM_SPAN
                        end
                        for c in 1:2
                            hm.PFx[g, c] = c * cos(pi * r / FVM_SPAN) * (1.0 + 0.4 * sin(lam))
                            hm.PFy[g, c] = cos(lam + c) * exp(-z / 5000.0)
                        end
                        hm.P[g, 1] = cos(2pi * r / FVM_SPAN) * (1.0 + 0.2 * cos(2lam))
                        hm.P[g, 2] = 1.0e-6 * exp(-z / 2000.0)
                    end
                    hm.ready = true
                    z0 = zeros(size(mt.tile.spectral))
                    Scythe.hmix_weak_apply!(hm, z0, model.ts)
                    @test !hm.ready
                    push!(specs, z0)
                end
                return hmr_merge(model, mts, specs), model, patch, mts[1].hmix
            end
            inc1, model, patch, hm = run(1)
            inc2, _, _, _ = run(2)
            w = hmr_weights(patch)
            V = model.grid_params.vars
            for s in hm.slots
                D = inc1.physical[:, s, 1]
                @test sum(w .* abs.(D)) > 0.0
                @test abs(hmr_rel(w, D)) <= 1.0e-13
            end
            for s in vcat(hm.slots, [V["p"], V["Q_ss"]])
                a = inc1.physical[:, s, 1]; b = inc2.physical[:, s, 1]
                @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
            end
            @printf("  RLR prescribed flux: worst ∫Δ/∫|Δ| = %.1e, max |1 tile − 2 tiles| / max = %.1e\n",
                    maximum(abs(hmr_rel(w, inc1.physical[:, s, 1])) for s in hm.slots),
                    maximum(maximum(abs.(inc1.physical[:, s, 1] .- inc2.physical[:, s, 1])) /
                            maximum(abs.(inc1.physical[:, s, 1])) for s in hm.slots))
        end
    end

    @testset "the azimuthal channel is the weak (1/r²)∂λλ: a pure azimuthal flux against the strong form" begin
        # Constant K, a field φ = A(r, z) cos(2λ + 0.3) and its physical azimuthal flux
        # F_λ = K (1/r) ∂λ φ alone (no radial flux): the solved increment is Δt K (1/r²) ∂λλ φ to
        # the radial discretization of A/r² (the projection of a smooth function), away from
        # the axis; and the radial and azimuthal channels' increments add.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "az"; fv = false, rlr = true, ppx = HMR_CONST)
            hmr_seed!(patch, pts, model, col)
            mts, _ = hmr_tiles(model, patch, 1)
            hm = mts[1].hmix; tp = mts[1].tilepoints
            A(r, z) = exp(-((r - 0.55 * FVM_SPAN) / 5000.0)^2) * exp(-((z - 3000.0) / 2000.0)^2)
            fill!(hm.Fx, 0.0); fill!(hm.Fy, 0.0); fill!(hm.PFx, 0.0); fill!(hm.PFy, 0.0); fill!(hm.P, 0.0)
            et = hm.nf
            for g in axes(hm.Fy, 1)
                r = tp[g, 1]; lam = tp[g, 2]; z = tp[g, end]
                hm.Fy[g, et] = HMR_K * (-2.0 * A(r, z) * sin(2lam + 0.3)) / r
            end
            hm.ready = true
            z0 = zeros(size(mts[1].tile.spectral))
            Scythe.hmix_weak_apply!(hm, z0, model.ts)
            inc = hmr_merge(model, mts, [z0])
            exact = [model.ts * HMR_K * (-4.0 * A(tp[g, 1], tp[g, end]) * cos(2tp[g, 2] + 0.3)) / tp[g, 1]^2
                     for g in axes(tp, 1)]
            D = inc.physical[:, model.grid_params.vars["E_t"], 1]
            far = [tp[g, 1] > 0.25 * FVM_SPAN for g in axes(tp, 1)]
            err = maximum(abs.(D[far] .- exact[far])) / maximum(abs.(exact[far]))
            @printf("  RLR azimuthal channel vs Δt K (1/r²)∂λλφ (r > L/4): max err / max = %.2e\n", err)
            @test err < 2.0e-2
            # the wavenumber-0 rows got nothing (cos 2λ projects on k = 2 alone)
            @test maximum(abs.(z0[hmr_wn0_rows(mts[1].tile.params), :])) <= 1.0e-14 * maximum(abs.(z0))
        end
    end

    @testset "mass and E_t conserved to rounding: $kl" for (kl, pp) in
            (("Smagorinsky water + heat", HMR_SMAG), ("constant K water + heat", HMR_CONST),
             ("Smagorinsky water", HMR_WATER), ("Smagorinsky heat", HMR_HEAT))
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "c"; fv = false, rlr = true, ppx = pp,
                                               precipitation = true)
            hmr_seed!(patch, pts, model, col)
            inc, _, mts, _ = hmr_step(model, patch, 1)
            hm = mts[1].hmix
            w = hmr_weights(patch)
            V = model.grid_params.vars
            for nm in (hm.water ? ("rho_v", "rho_c", "rho_r", "E_t") : ("E_t",))
                D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                @test sum(w .* abs.(D)) > 0.0
                r = hmr_rel(w, D)
                @printf("  RLR %-26s %-6s ∫Δ/∫|Δ| = %+.2e\n", kl, nm, r)
                @test abs(r) <= 1.0e-13
            end
            @test all(inc.physical[:, V["rho_d"], 1] .== 0.0)
            # the azimuthal fluxes are live
            @test maximum(abs.(hm.Fy)) > 0.0
        end
    end

    @testset "a wavenumber-0 state: the RLR increments are the axisymmetric set's ($kl)" for (kl, pp) in
            (("Smagorinsky water + heat", HMR_SMAG), ("constant K water + heat", HMR_CONST))
        # The same r–z seed (no λ dependence, no tangential wind) on the RLR grid and on the
        # matched RiRk cylinder: the RLR wavenumber-0 B-vector of the increment IS the
        # axisymmetric one (ring sums of a ring-constant field are its value), every wavenumber
        # ≥ 1 gets nothing, and the fluxes agree pointwise.
        mktempdir() do tmp
            res = Dict{Bool,Any}()
            for rlr in (true, false)
                model, patch, pts, col = fvm_model(tmp, rlr ? "w0r" : "w0a"; fv = false, rlr = rlr,
                                                   axisym = true, ppx = pp, precipitation = true)
                fvm_seed!(patch, pts, model, col; axisym = true, rlr = rlr, azm = λ -> 1.0, vamp = 0.0)
                V = model.grid_params.vars
                rv = Scythe.mc_slot(V, "rho_v")
                for g in 1:size(patch.physical, 1)
                    r = pts[g, 1]; z = pts[g, end]
                    patch.physical[g, rv, 1] = 1.0e-3 * exp(-((r - 0.4 * FVM_SPAN) / 4000.0)^2 -
                                                            ((z - 2500.0) / 1200.0)^2)
                    b = exp(-((r - 0.6 * FVM_SPAN) / 5000.0)^2 - ((z - 3000.0) / 2000.0)^2)
                    patch.physical[g, V["p"], 1] += 80.0 * b
                    patch.physical[g, V["rho_d"], 1] -= 4.0e-3 * b
                    rlr && (patch.physical[g, V["v"], 1] = 0.0)
                end
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, mts, incs = hmr_step(model, patch, 1)
                res[rlr] = (; model, mts, spec = incs[1], pts = mts[1].tilepoints)
            end
            R = res[true]; X = res[false]
            gpr = R.mts[1].tile.params
            rows0 = hmr_wn0_rows(gpr)
            hr = R.mts[1].hmix; hx = X.mts[1].hmix
            @test hr.slots == hx.slots
            worst = 0.0
            rest = setdiff(1:size(R.spec, 1), rows0)
            # p and Q_ss carry the momentum leg's heating as well (with the Smagorinsky scheme),
            # whose dissipation is the deviatoric stress's on RLR (the momentum testset)
            for s in vcat(hr.slots, !(hr.mom || hx.mom) ? [hr.ip, hr.iqss] : Int[])
                a = R.spec[rows0, s]; b = X.spec[:, s]
                @test length(a) == length(b)
                # a floor at the rounding of the slot's own state B-vector: a slot the seed
                # leaves radially uniform (the cloud sheet) has a rounding-level increment
                fl = 1.0e-15 * maximum(abs.(X.mts[1].tile.spectral[:, s]))
                d = maximum(abs.(a .- b)) / max(maximum(abs.(b)), fl)
                worst = max(worst, d)
                @test maximum(abs.(a .- b)) <= 1.0e-11 * maximum(abs.(b)) + fl
                # nothing in wavenumbers ≥ 1
                @test maximum(abs.(R.spec[rest, s])) <= 1.0e-12 * maximum(abs.(b)) + fl
            end
            # the radial fluxes pointwise: each RLR column against the RiRk column of its radius
            kD = R.model.grid_params.kDim
            ra = X.pts[1:kD:end, 1]
            fw = 0.0
            for c in 1:div(size(R.pts, 1), kD)
                i0 = (c - 1) * kD
                a = findfirst(==(R.pts[i0 + 1, 1]), ra); j0 = (a - 1) * kD
                fw = max(fw, maximum(abs.(hr.Fx[i0+1:i0+kD, :] .- hx.Fx[j0+1:j0+kD, :])))
            end
            @test fw <= 1.0e-12 * maximum(abs.(hx.Fx))
            @test maximum(abs.(hr.Fy)) <= 1.0e-12 * maximum(abs.(hx.Fx))
            @printf("  RLR wavenumber 0 vs axisym (%s): worst B-vector mismatch / max = %.1e, flux %.1e\n",
                    kl, worst, fw / maximum(abs.(hx.Fx)))
        end
    end

    @testset "one tile and two tiles agree ($kl)" for (kl, pp) in
            (("Smagorinsky", HMR_SMAG), ("constant K", HMR_CONST))
        mktempdir() do tmp
            function fresh(tag)
                model, patch, pts, col = fvm_model(tmp, tag; fv = false, rlr = true, ppx = pp)
                hmr_seed!(patch, pts, model, col)
                return model, patch
            end
            model, patch = fresh("t1")
            inc1, st1, _, _ = hmr_step(model, patch, 1)
            model, patch = fresh("t2")
            inc2, st2, _, _ = hmr_step(model, patch, 2)
            V = model.grid_params.vars
            for nm in ("rho_v", "rho_c", "rho_r", "E_t", "p", "Q_ss")
                s = Scythe.mc_slot(V, nm)
                a = inc1.physical[:, s, 1]; b = inc2.physical[:, s, 1]
                @test maximum(abs.(a)) > 0.0
                @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
                a = st1.physical[:, s, 1]; b = st2.physical[:, s, 1]
                @test maximum(abs.(a .- b)) <= 1.0e-11 * maximum(abs.(a))
            end
        end
    end

    @testset "resting base exactly zero; allocation-free column and apply" begin
        mktempdir() do tmp
            for pp in (HMR_SMAG, HMR_CONST)
                model, patch, pts, col = fvm_model(tmp, "rb"; fv = false, rlr = true, ppx = pp)
                patch.physical .= 0.0
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, mts, _ = hmr_step(model, patch, 1)
                @test mts[1].hmix.active
                @test all(inc.physical[:, :, 1] .== 0.0)
                @test all(inc.spectral .== 0.0)
            end
            for pp in (HMR_SMAG, HMR_CONST)
                model, patch, pts, col = fvm_model(tmp, "al"; fv = false, rlr = true, ppx = pp)
                hmr_seed!(patch, pts, model, col)
                mts, _ = hmr_tiles(model, patch, 1)
                mt = mts[1]; kD = model.grid_params.kDim
                Scythe.hmix_weak_prepass!(mt)
                Scythe.advance_column(mt, 1, 4)
                a1 = @allocations(Scythe.moist_compressible_RLR(mt, 1, kD, 4))
                z = zeros(size(mt.tile.spectral))
                Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
                a2 = hmr_apply_allocs(mt.hmix, z, model.ts)
                @printf("  RLR weak legs (%s): column allocations %d, apply %d\n",
                        pp === HMR_SMAG ? "Smagorinsky" : "constant K", a1, a2)
                @test a1 == 0 && a2 == 0
            end
        end
    end

    @testset "the guard: the measured spectral radius with the azimuthal term; an error, never a cap" begin
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "gl"; fv = false, rlr = true, ppx = HMR_CONST)
            mts, _ = hmr_tiles(model, patch, 1)
            hm = mts[1].hmix
            h = FVM_SPAN / FVM_NCELL
            lamh2 = 10.0 * hm.kdx2 * h^2
            @printf("  RLR guard: Λ Δr² = %.3f (axis patch, wavenumber 1 binds; axisymmetric 10.7)\n", lamh2)
            @test 25.0 < lamh2 < 32.0
            # just above the limit: refused, naming RLR's Λ; just below: runs
            for (fac, bad) in ((1.05, true), (0.95, false))
                KB = fac * Scythe.HMIX_EULER_LIMIT / (model.ts * hm.kdx2)
                m2, p2, pts2, col2 = fvm_model(tmp, "gk"; fv = false, rlr = true,
                                               ppx = Dict{Symbol,Float64}(:Khdiff_water => KB))
                hmr_seed!(p2, pts2, m2, col2)
                err = try
                    hmr_step(m2, p2, 1); nothing
                catch e
                    e
                end
                if bad
                    @test err isa ErrorException
                    msg = sprint(showerror, err)
                    @test occursin("UNSTABLE", msg) && occursin("RLR", msg) && occursin("K = $(KB)", msg)
                    @printf("  RLR guard: %s\n", first(msg, 200))
                else
                    @test err === nothing
                end
            end
        end
    end
end

# ── The momentum leg on RLR (deviatoric stress, angular-momentum form of v) ─────────────────

const HMRM_SMAG = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0)
const HMRM_CONST = Dict{Symbol,Float64}(:Khdiff => HMR_K, :Khdiff_heat => 0.0)
# every vertical rule natural except w's, and v natural at the outer wall (ψ is then in v's
# space; a v-Neumann wall takes the wall torque); `hmrm_natw` makes w's natural as well (an
# instrument: w is Dirichlet at the ground in every model run)
hmrm_nat(l, r, y, tb) = (for k in keys(tb); k == "w" || (tb[k] = NaturalBC()); end; r["v"] = NaturalBC())
hmrm_natw(l, r, y, tb) = (for k in keys(tb); tb[k] = NaturalBC(); end; r["v"] = NaturalBC())

"`hmr_seed!` plus a vortex in v (an outer flow and a λ-modulated core)."
function hmrm_seed!(patch, pts, model, col)
    hmr_seed!(patch, pts, model, col)
    V = model.grid_params.vars
    for g in 1:size(patch.physical, 1)
        x = pts[g, 1]; lam = pts[g, 2]; z = pts[g, end]
        patch.physical[g, V["v"], 1] += (6.0 * (x / 8000.0) * exp(0.5 * (1 - (x / 8000.0)^2)) *
                                         (1.0 + 0.2 * cos(2lam)) + 1.5 * (x / FVM_SPAN)^3) *
                                        cos(pi * z / FVM_ZTOP)
    end
    spectralTransform!(patch); gridTransform!(patch)
    return nothing
end

"One step of the momentum leg on RLR with the boundary edit `bc` and filter `lq` (`gx`: more grid keys)."
function hmrm_step(tmp, tag, bc, lq; ntiles = 1, pp = HMRM_SMAG, gx = (;))
    model, patch, pts, col = fvm_model(tmp, tag; fv = false, rlr = true, ppx = pp, bcmod = bc,
                                       gpkw = (; l_q = Dict("default" => lq), gx...))
    hmrm_seed!(patch, pts, model, col)
    ph = copy(patch.physical)
    inc, st, mts, _ = hmr_step(model, patch, ntiles)
    return (; inc, ph, mts, model, pts, w = hmr_weights(patch), kD = model.grid_params.kDim)
end

"The momentum leg's density at every mish point of the one-tile state `ph`."
hmrm_rho(mt, ph, kD) = [Scythe._hm_rho(mt.hmix, ph, g, mod1(g, kD),
                                       ph[g, mt.hmix.ird, 1] + mt.ebudget.rho_dbar[mod1(g, kD)],
                                       Scythe._HM_V) for g in 1:size(ph, 1)]

"ψ (the spline of ρ r in v's space) of the one-tile run: the pre-pass's ψ′ plus r ρ̄."
function hmrm_psi(mt, ph, pts, kD)
    hm = mt.hmix
    rho = hmrm_rho(mt, ph, kD)
    psi = zeros(size(ph, 1))
    for g in eachindex(psi)
        rp = ph[g, hm.ird, 1] + sum(hm.ralpha[j] * ph[g, hm.rslots[j], 1] for j in eachindex(hm.rslots); init = 0.0)
        psi[g] = hm.PSI[g, Scythe._HM_PSI_V] + pts[g, 1] * (rho[g] - rp)
    end
    return psi
end

"The Smagorinsky K of RLR (`mc_smag_k!`, Ls = C_s Δr) or the constant, and the dissipation Φ."
function hmrm_K_phi(model, ph, pts, rho; Kc = 0.0)
    V = model.grid_params.vars
    Ls = HMRM_SMAG[:C_s] * FVM_SPAN / FVM_NCELL
    K = zeros(size(ph, 1)); Phi = zeros(size(ph, 1))
    for g in eachindex(K)
        r = pts[g, 1]
        u = ph[g, V["u"], 1]; ur = ph[g, V["u"], 2]; ul = ph[g, V["u"], 4]
        v = ph[g, V["v"], 1]; vr = ph[g, V["v"], 2]; vl = ph[g, V["v"], 4]
        wr = ph[g, V["w"], 2]; wl = ph[g, V["w"], 4]
        Q = 2 * (ur^2 + (vl / r + u / r)^2 + 2 * (0.5 * (ul / r + vr - v / r))^2)
        K[g] = Kc > 0.0 ? Kc : max(Ls^2 * sqrt(Q), HMRM_SMAG[:K_min])
        D1 = ur - u / r - vl / r; D2 = ul / r + vr - v / r
        Phi[g] = rho[g] * K[g] * (D1^2 + D2^2 + wr^2 + (wl / r)^2)
    end
    return K, Phi
end

@testset "weak-form horizontal mixing on the RLR cylinder: the momentum leg" begin

    @testset "selection; the strong K∇²u, K∇²v and FRIC_KE are off where it runs" begin
        mktempdir() do tmp
            for (pp, kmc) in ((HMRM_SMAG, 0.0), (HMRM_CONST, HMR_K))
                model, patch, pts, col = fvm_model(tmp, "ms"; fv = false, rlr = true, ppx = pp)
                mts, _ = hmr_tiles(model, patch, 1)
                hm = mts[1].hmix
                V = model.grid_params.vars
                @test hm.active && hm.mom && !hm.water && !hm.heat && hm.kind == 4
                @test hm.mslot == [V["u"], V["v"], V["w"]] && hm.mtyp == [4, 5, 1]
                @test hm.kmc == kmc
            end
            # the column tendencies: the weak leg on = no horizontal mixing at all, bit for bit
            ex = Matrix{Float64}[]
            V = Dict{String,Int}()
            for pp in (HMRM_SMAG, HMRM_CONST, Dict{Symbol,Float64}())
                model, patch, pts, col = fvm_model(tmp, "me"; fv = false, rlr = true, ppx = pp)
                V = model.grid_params.vars
                hmrm_seed!(patch, pts, model, col)
                mts, _ = hmr_tiles(model, patch, 1)
                Scythe.hmix_weak_prepass!(mts[1])
                for c in 1:Springsteel.num_columns(mts[1].tile)
                    Scythe.advance_column(mts[1], c, 1)
                end
                push!(ex, copy(mts[1].expdot_n))
            end
            for nm in ("u", "v", "w", "E_t")
                @test ex[1][:, V[nm]] == ex[3][:, V[nm]]
                @test ex[2][:, V[nm]] == ex[3][:, V[nm]]
            end
            # the v fill refuses a step whose pre-pass did not run (ψ is whole-tile work)
            model, patch, pts, col = fvm_model(tmp, "np"; fv = false, rlr = true, ppx = HMRM_SMAG)
            hmrm_seed!(patch, pts, model, col)
            mts, _ = hmr_tiles(model, patch, 1)
            @test_throws ErrorException Scythe.advance_column(mts[1], 1, 1)
        end
    end

    @testset "ψ: the Greville spline of ρ r, the axisymmetric set's local formula at wavenumber 0" begin
        # A wavenumber-0 state on RLR and on the matched RiRk cylinder: the pre-pass's ψ at
        # every RLR column against the axisymmetric fill's local formula at that radius
        # (ψ = r ρ + (h²/3) ρ_r − (h⁴/6) t²(1−t)² ρ_rrr), to rounding.
        mktempdir() do tmp
            mr, pr, ptr, colr = fvm_model(tmp, "pr"; fv = false, rlr = true, ppx = HMRM_SMAG)
            ma, pa, pta, cola = fvm_model(tmp, "pa"; fv = false, axisym = true, ppx = HMRM_SMAG)
            for (m, p, pt, c, rlr) in ((mr, pr, ptr, colr, true), (ma, pa, pta, cola, false))
                fvm_seed!(p, pt, m, c; axisym = true, rlr = rlr, azm = λ -> 1.0, vamp = 0.0)
                V = m.grid_params.vars
                for g in 1:size(p.physical, 1)
                    r = pt[g, 1]; z = pt[g, end]
                    p.physical[g, V["rho_d"], 1] -= 4.0e-3 * exp(-((r - 0.6 * FVM_SPAN) / 5000.0)^2 -
                                                                  ((z - 3000.0) / 2000.0)^2)
                end
                spectralTransform!(p); gridTransform!(p)
            end
            mtr, shr = hmr_tiles(mr, pr, 1); mta, sha = hmr_tiles(ma, pa, 1)
            tileTransform!(shr, mtr[1].tile, mtr[1].tile.physical, mtr[1].tile.spectral)
            tileTransform!(sha, mta[1].tile, mta[1].tile.physical, mta[1].tile.spectral)
            Scythe.hmix_weak_prepass!(mtr[1])
            kD = mr.grid_params.kDim
            psir = hmrm_psi(mtr[1], mtr[1].tile.physical, mtr[1].tilepoints, kD)
            # the axisymmetric local formula (the fill's), test_horizontal_mixing_weak.jl's hmm_psi
            hm = mta[1].hmix; ph = mta[1].tile.physical; pts = mta[1].tilepoints
            h = hm.hx; mub = hm.mubar
            psia = zeros(size(ph, 1))
            for g in eachindex(psia)
                k = mod1(g, kD); cell = div(div(g - 1, kD), mub)
                rd = ph[g, hm.ird, 1] + mta[1].ebudget.rho_dbar[k]
                rho = Scythe._hm_rho(hm, ph, g, k, rd, Scythe._HM_V)
                rx = Scythe._hm_rho(hm, ph, g, k, rd, Scythe._HM_X)
                g1 = (cell * mub) * kD + k; g3 = (cell * mub + mub - 1) * kD + k
                r3 = (Scythe._hm_rho(hm, ph, g3, k, rd, Scythe._HM_XX) -
                      Scythe._hm_rho(hm, ph, g1, k, rd, Scythe._HM_XX)) / (pts[g3, 1] - pts[g1, 1])
                r = pts[g, 1]; t = (r - (hm.x0 + cell * h)) / h
                psia[g] = r * rho + h^2 / 3 * rx - h^4 / 6 * t^2 * (1 - t)^2 * r3
            end
            ra = pts[1:kD:end, 1]; worst = 0.0
            for c in 1:div(size(psir, 1), kD)
                i0 = (c - 1) * kD; a = findfirst(==(mtr[1].tilepoints[i0 + 1, 1]), ra); j0 = (a - 1) * kD
                worst = max(worst, maximum(abs.(psir[i0+1:i0+kD] .- psia[j0+1:j0+kD])))
            end
            @printf("  RLR ψ vs the axisymmetric local formula: max |Δψ| / max ψ = %.1e\n", worst / maximum(abs.(psia)))
            @test worst <= 1.0e-11 * maximum(abs.(psia))
            # the azimuthal derivative of a wavenumber-0 ψ vanishes (per radian)
            @test maximum(abs.(mtr[1].hmix.PSI[:, Scythe._HM_PSI_L])) <= 1.0e-11 * maximum(abs.(psia))
        end
    end

    @testset "angular momentum and w momentum conserved to rounding, filter off ($kl)" for (kl, ppm) in
            (("Smagorinsky", HMRM_SMAG), ("constant K", HMRM_CONST))
        # Σ W ψ v̇ (the angular momentum: wavenumber 0 of ψ v) and Σ W ρ ẇ vanish where ψ and ρ
        # are in the components' spaces: natural vertical rules, v natural at the outer wall (w
        # natural as an instrument). EXCEPT for the RLR ring truncation: wavenumber k's solved
        # radial spline is nonzero at the inner rings that do not carry k (k > r_i, or above
        # max_wavenumber), where the physical field drops it, so a product's wavenumber 0 loses
        # Σ_{q: k_q < k} W ψ_k δφ_k — the pre-existing RLR defect `ring_zeros` exists to reduce
        # (src/mc_geometry.jl). Measured: v (Dirichlet axis) 2e-14 at constant K, 1.4e-9 with
        # the Smagorinsky K (whose λ structure reaches the higher wavenumbers), w (Neumann axis)
        # 1-2e-8; with ring_zeros below. The l_q filter's residual is measured beside it.
        mktempdir() do tmp
            for (bi, bc) in enumerate((hmrm_nat, hmrm_natw)), lq in (0.0, 1.75)
                r = hmrm_step(tmp, "am$(bi)", bc, lq; pp = ppm)
                mt = r.mts[1]; hm = mt.hmix; V = r.model.grid_params.vars
                rho = hmrm_rho(mt, r.ph, r.kD)
                psi = hmrm_psi(mt, r.ph, r.pts, r.kD)
                for (nm, wgt) in (("v", psi), ("w", rho))
                    d = r.inc.physical[:, V[nm], 1]
                    rel = sum(r.w .* wgt .* d) / sum(r.w .* abs.(wgt .* d))
                    @printf("  RLR momentum %-11s %s l_q %.2f %-14s ∫wφ̇/∫|wφ̇| = %+.2e\n", kl, nm, lq,
                            bi == 1 ? "(w Dirichlet)" : "(w natural)", rel)
                    @test maximum(abs.(d)) > 0.0
                    if lq == 0.0 && nm == "v"
                        @test abs(rel) <= (ppm === HMRM_CONST ? 1.0e-13 : 1.0e-8)
                    elseif lq == 0.0 && bi == 2
                        @test abs(rel) <= 1.0e-7
                    else
                        @test abs(rel) <= 1.0e-5
                    end
                end
            end
        end
    end

    @testset "the ring truncation is the residual: wavenumber_cut = ring_zeros reduces it" begin
        mktempdir() do tmp
            for rz in (false, true)
                r = hmrm_step(tmp, "rz$(rz)", hmrm_natw, 0.0; pp = HMRM_SMAG,
                              gx = rz ? (; wavenumber_cut = Dict("default" => :ring_zeros)) : (;))
                mt = r.mts[1]; V = r.model.grid_params.vars
                rho = hmrm_rho(mt, r.ph, r.kD); psi = hmrm_psi(mt, r.ph, r.pts, r.kD)
                rv = (sum(r.w .* psi .* r.inc.physical[:, V["v"], 1]) / sum(r.w .* abs.(psi .* r.inc.physical[:, V["v"], 1])))
                rw = (sum(r.w .* rho .* r.inc.physical[:, V["w"], 1]) / sum(r.w .* abs.(rho .* r.inc.physical[:, V["w"], 1])))
                @printf("  RLR ring truncation (Smagorinsky, filter off, natural w), ring_zeros %-5s: v %+.2e, w %+.2e\n", rz, rv, rw)
                @test abs(rv) <= 1.0e-8 && abs(rw) <= 1.0e-7
            end
        end
    end

    @testset "energy: E_t untouched, positive-definite heating, the KE removed is the heat ($kl)" for (kl, ppm, Kc) in
            (("Smagorinsky", HMRM_SMAG, 0.0), ("constant K", HMRM_CONST, HMR_K))
        mktempdir() do tmp
            r = hmrm_step(tmp, "en", hmrm_nat, 0.0; pp = ppm)
            mt = r.mts[1]; hm = mt.hmix; V = r.model.grid_params.vars
            @test all(r.inc.physical[:, V["E_t"], 1] .== 0.0)
            @test minimum(hm.P[:, 1]) >= 0.0 && maximum(hm.P[:, 1]) > 0.0
            rho = hmrm_rho(mt, r.ph, r.kD)
            K, Phi = hmrm_K_phi(r.model, r.ph, r.pts, rho; Kc = Kc)
            dke = sum(r.w .* rho .* sum(r.ph[:, s, 1] .* r.inc.physical[:, s, 1] for s in hm.mslot)) / r.model.ts
            ip = sum(r.w .* Phi)
            dp = sum(r.w .* r.inc.physical[:, V["p"], 1]) / r.model.ts
            @printf("  RLR KE %-11s d/dt Σ W ρ φ·φ = %+.6e, −∫Φ = %+.6e, (KE + ∫Φ)/∫Φ = %+.2e; ∫δp/Δt vs ∫P %+.1e\n",
                    kl, dke, -ip, (dke + ip) / ip, (dp - sum(r.w .* hm.P[:, 1])) / dp)
            @test abs(dp - sum(r.w .* hm.P[:, 1])) <= 1.0e-12 * abs(dp)
            @test abs((dke + ip) / ip) <= 1.0e-4
        end
    end

    @testset "a wavenumber-0 state: every momentum row and the heating are the axisymmetric set's ($kl)" for (kl, ppm) in
            (("Smagorinsky", HMRM_SMAG), ("constant K", HMRM_CONST))
        # The deviatoric stress τ = 2ρK D (the one symmetric, isotropic stress whose constant-
        # coefficient divergence is K∇²u) at wavenumber 0 IS the axisymmetric set since 2026-12-10:
        # v (the angular-momentum form), w, and u (the radial row (1/r)∂r(r ρK D1) + ρK D1/r,
        # D1 = u_r − u/r) agree to rounding for a VARIABLE ρK, and so does the dissipative heating
        # ρK(D1² + D2²) in p and Q_ss. The vector-Laplacian row the axisymmetric set carried before
        # ((1/r)∂r(r ρK u_r) − ρK u/r²) differs by −(ρK)_r u/r: its flux columns MFx −K u/r,
        # MV −(ρ_r/ρ) K u/r + K u_r/r are measured below to be a real difference on this state.
        mktempdir() do tmp
            res = Dict{Bool,Any}()
            for rlr in (true, false)
                model, patch, pts, col = fvm_model(tmp, rlr ? "m0r" : "m0a"; fv = false, rlr = rlr,
                                                   axisym = true, ppx = ppm)
                fvm_seed!(patch, pts, model, col; axisym = true, rlr = rlr, azm = λ -> 1.0, vamp = 0.0)
                V = model.grid_params.vars
                for g in 1:size(patch.physical, 1)
                    x = pts[g, 1]; z = pts[g, end]
                    patch.physical[g, V["v"], 1] = 6.0 * (x / 8000.0) * exp(0.5 * (1 - (x / 8000.0)^2)) *
                                                   cos(pi * z / FVM_ZTOP) + 1.5 * (x / FVM_SPAN)^3
                    patch.physical[g, V["rho_d"], 1] -= 4.0e-3 * exp(-((x - 0.6 * FVM_SPAN) / 5000.0)^2 -
                                                                      ((z - 3000.0) / 2000.0)^2)
                end
                spectralTransform!(patch); gridTransform!(patch)
                ph0 = copy(patch.physical)            # state n (the step overwrites the tile's)
                inc, _, mts, incs = hmr_step(model, patch, 1)
                res[rlr] = (; model, mts, spec = incs[1], pts = mts[1].tilepoints, ph0)
            end
            R = res[true]; X = res[false]
            rows0 = hmr_wn0_rows(R.mts[1].tile.params)
            rest = setdiff(1:size(R.spec, 1), rows0)
            hr = R.mts[1].hmix; hx = X.mts[1].hmix
            V = R.model.grid_params.vars
            for nm in ("u", "v", "w", "p", "Q_ss")
                s = V[nm]
                a = R.spec[rows0, s]; b = X.spec[:, s]
                d = maximum(abs.(a .- b)) / maximum(abs.(b))
                @printf("  RLR wavenumber 0 vs axisym (%s) %-4s: max |Δb| / max |b| = %.1e\n", kl, nm, d)
                @test maximum(abs.(b)) > 0.0
                @test d <= 1.0e-11
                @test maximum(abs.(R.spec[rest, s])) <= 1.0e-12 * maximum(abs.(b))
            end
            # the term the vector-Laplacian row lacked is REAL on this state (variable ρK): its
            # flux columns through the axisymmetric tile's own B-sums
            kD = X.model.grid_params.kDim
            ph = X.ph0; pts = X.pts
            # the K the axisymmetric fill used, read back from its own w flux (MFx = K w_r)
            mw = findfirst(==(V["w"]), hx.mslot)
            Kx = hx.kmc > 0.0 ? fill(hx.kmc, size(ph, 1)) :
                 [abs(ph[g, V["w"], 2]) > 0.0 ? hx.MFx[g, mw] / ph[g, V["w"], 2] : 0.0 for g in axes(ph, 1)]
            Dx = zeros(size(ph, 1), 1); Dv = zeros(size(ph, 1), 1)
            for g in axes(ph, 1)
                k = mod1(g, kD); r = pts[g, 1]
                rd = ph[g, hx.ird, 1] + X.mts[1].ebudget.rho_dbar[k]
                rho = Scythe._hm_rho(hx, ph, g, k, rd, Scythe._HM_V)
                rx = Scythe._hm_rho(hx, ph, g, k, rd, Scythe._HM_X)
                u = ph[g, V["u"], 1]; ur = ph[g, V["u"], 2]
                Dx[g, 1] = -Kx[g] * u / r
                Dv[g, 1] = -(rx / rho) * Kx[g] * u / r + Kx[g] * ur / r
            end
            ext = zeros(size(X.spec))
            Scythe._hm_bsum!(ext, V["u"], Dx, 1, -X.model.ts, hx.Sk, hx.Sj, hx.Sid, hx)
            Scythe._hm_bsum!(ext, V["u"], Dv, 1, X.model.ts, hx.Sk, hx.Sj, hx.Si, hx)
            b = X.spec[:, V["u"]]
            @printf("  RLR wavenumber 0 (%s): the vector-Laplacian row's difference, %.1e of u\n",
                    kl, maximum(abs.(ext[:, V["u"]])) / maximum(abs.(b)))
            @test maximum(abs.(ext[:, V["u"]])) > 1.0e-4 * maximum(abs.(b))
        end
    end

    @testset "one tile and two tiles agree ($kl)" for (kl, ppm) in
            (("Smagorinsky", HMRM_SMAG), ("constant K", HMRM_CONST))
        mktempdir() do tmp
            r1 = hmrm_step(tmp, "t1", nothing, 2.0; ntiles = 1, pp = ppm)
            r2 = hmrm_step(tmp, "t2", nothing, 2.0; ntiles = 2, pp = ppm)
            V = r1.model.grid_params.vars
            for nm in ("u", "v", "w", "p", "Q_ss")
                a = r1.inc.physical[:, V[nm], 1]; b = r2.inc.physical[:, V[nm], 1]
                @test maximum(abs.(a)) > 0.0
                @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
            end
        end
    end

    @testset "resting base exactly zero; the guard counts the momentum leg; allocations" begin
        mktempdir() do tmp
            for pp in (HMRM_SMAG, HMRM_CONST)
                model, patch, pts, col = fvm_model(tmp, "mr"; fv = false, rlr = true, ppx = pp)
                patch.physical .= 0.0
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, mts, _ = hmr_step(model, patch, 1)
                @test mts[1].hmix.mom
                @test all(inc.physical[:, :, 1] .== 0.0)
            end
            model, patch, pts, col = fvm_model(tmp, "mg"; fv = false, rlr = true, ppx = HMRM_CONST)
            mts, _ = hmr_tiles(model, patch, 1)
            hm = mts[1].hmix
            @test hm.mfac >= 1.0
            KB = 1.05 * Scythe.HMIX_EULER_LIMIT / (model.ts * hm.kdx2 * hm.mfac)
            m2, p2, pts2, col2 = fvm_model(tmp, "mg2"; fv = false, rlr = true,
                                           ppx = Dict{Symbol,Float64}(:Khdiff => KB, :Khdiff_heat => 0.0))
            hmrm_seed!(p2, pts2, m2, col2)
            err = try
                hmr_step(m2, p2, 1); nothing
            catch e
                e
            end
            @test err isa ErrorException && occursin("UNSTABLE", sprint(showerror, err))
            for pp in (HMRM_SMAG, merge(HMR_SMAG, HMRM_SMAG), HMRM_CONST)
                model, patch, pts, col = fvm_model(tmp, "ma"; fv = false, rlr = true, ppx = pp)
                hmrm_seed!(patch, pts, model, col)
                mts, _ = hmr_tiles(model, patch, 1)
                mt = mts[1]; kD = model.grid_params.kDim
                Scythe.hmix_weak_prepass!(mt)
                Scythe.advance_column(mt, 1, 4)
                a0 = @allocations(Scythe.hmix_weak_prepass!(mt))
                a1 = @allocations(Scythe.moist_compressible_RLR(mt, 1, kD, 4))
                z = zeros(size(mt.tile.spectral))
                Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
                a2 = hmr_apply_allocs(mt.hmix, z, model.ts)
                @printf("  RLR momentum leg: pre-pass allocations %d, column %d, apply %d\n", a0, a1, a2)
                @test a0 == 0 && a1 == 0 && a2 == 0
            end
        end
    end
end
