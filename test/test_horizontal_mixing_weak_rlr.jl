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
