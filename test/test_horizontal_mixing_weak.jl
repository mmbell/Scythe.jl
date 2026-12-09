# test/test_horizontal_mixing_weak.jl -- the weak-form (flux) horizontal mixing of the
# variable-K legs (src/horizontal_mixing_weak.jl): the Smagorinsky water leg as a forward-Euler
# B-vector increment `-Δt Σ W ∂B F` added in `calcTendency`.
#
# THE INSTRUMENT. The weak leg never enters `expdot` (test_horizontal_mixing_budget.jl's
# on-off measure), so it is measured on the RECONSTRUCTION: the increment's own B-vector
# (`hmix_weak_apply!` on a zero spectral array, every tile, summed through the halo maps exactly
# as `model_loop` sums the state) is solved on the patch (`gridTransform!`: the BC fold, the
# l_q filter) and integrated on the mish quadrature. Measuring the increment alone, rather than
# the difference of two full states, keeps the ulps of the state out of a 1e-13 bound.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")

const HMW_SMAG = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0, :Khdiff_water => -1.0)

"Tiles of `patch` advanced one step, replicating `model_loop` (spline water)."
function hmw_tiles(model, patch, ntiles)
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

"Sum per-tile spectral arrays `specs` into the patch layout (the model's halo exchange)."
function hmw_merge(model, mts, specs)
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

"""
One step from the seeded `patch` on `ntiles` tiles: returns the reconstructed INCREMENT of the
weak leg alone, the reconstructed full state after the step, and the tiles.
"""
function hmw_step(model, patch, ntiles)
    mts, shared = hmw_tiles(model, patch, ntiles)
    shared .= 0.0
    for mt in mts
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, 1)
        end
    end
    # the increment alone, from the fluxes the columns recorded (apply clears `ready`, so
    # take it on zero arrays FIRST and re-arm the flag for `calcTendency`)
    incs = Matrix{Float64}[]
    for mt in mts
        z = zeros(size(mt.tile.spectral))
        if mt.hmix.active
            Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
            mt.hmix.ready = true
        end
        push!(incs, z)
    end
    inc = hmw_merge(model, mts, incs)
    for mt in mts
        Scythe.calcTendency(mt)
    end
    state = hmw_merge(model, mts, [mt.tile.spectral for mt in mts])
    return inc, state, mts
end

"""
`fvm_seed!` plus horizontal structure in every water field the leg mixes: a vapor plume
(the slot, ν_v' under the default vapor transform) and the cloud sheet modulated in x.
"""
function hmw_seed!(patch, pts, model, col; kw...)
    fvm_seed!(patch, pts, model, col; kw...)
    V = model.grid_params.vars
    rv = Scythe.mc_slot(V, "rho_v"); rc = Scythe.mc_slot(V, "rho_c")
    for g in 1:size(patch.physical, 1)
        x = pts[g, 1]; z = pts[g, end]
        patch.physical[g, rv, 1] = 1.0e-3 * exp(-((x - 0.4 * FVM_SPAN) / 4000.0)^2 -
                                                ((z - 2500.0) / 1200.0)^2)
        patch.physical[g, rc, 1] *= 1.0 + 0.5 * sin(2pi * x / FVM_SPAN)
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return nothing
end

hmw_rel(w, D) = sum(w .* D) / sum(w .* abs.(D))

"The four geometries the weak form runs on, as fixture keywords."
const HMW_CASES = (("periodic slice", (; periodic = true)),
                   ("walled slice", (;)),
                   ("cylinder", (; axisym = true)),
                   ("3-D box", (; rrr = true)))

@testset "weak-form horizontal mixing (variable K)" begin

    @testset "the B-sum operators are Springsteel's own" begin
        mktempdir() do tmp
            for (lbl, kw) in HMW_CASES
                model, patch, pts, col = fvm_model(tmp, "op"; fv = false, ppx = HMW_SMAG, kw...)
                fvm_seed!(patch, pts, model, col; kw...)
                mts, _ = hmw_tiles(model, patch, 1)
                hm = mts[1].hmix
                @test hm.active && hm.water
                isp = model.equation_set == "moist_compressible_RRR" ?
                      mts[1].tile.ibasis.data[1, 1, 1] : mts[1].tile.ibasis.data[1, 1]
                @test hm.Si == isp._sb_matrix
                # the derivative operator annihilates the constant: Σ_m ∂B_m ≡ 0 at every point
                @test maximum(abs.(sum(hm.Sid; dims = 1))) <= 1.0e-12 * maximum(abs.(hm.Sid))
            end
        end
    end

    @testset "the apply on a prescribed flux: conservative, and tiling-invariant" begin
        # The instrument and the insertion alone: an analytic pointwise flux (nonzero at the
        # walls and across the tile seam) written into every tile's `Fx`/`Fy` and partner
        # columns, applied, merged through the halo maps and solved on the patch. Every mixed
        # slot's domain integral is unchanged to rounding; one tile and two tiles agree.
        mktempdir() do tmp
            for (lbl, kw) in HMW_CASES
                function run(ntiles)
                    model, patch, pts, col = fvm_model(tmp, "pf"; fv = false, ppx = HMW_SMAG, kw...)
                    fvm_seed!(patch, pts, model, col; kw...)
                    mts, _ = hmw_tiles(model, patch, ntiles)
                    specs = Matrix{Float64}[]
                    for mt in mts
                        hm = mt.hmix; tp = mt.tilepoints
                        for g in axes(hm.Fx, 1)
                            x = tp[g, 1]; z = tp[g, end]
                            for f in 1:hm.nf
                                hm.Fx[g, f] = f * (1.0 + sin(2pi * x / FVM_SPAN + 0.3 * f)) * exp(-z / 4000.0)
                                hm.kind == 3 && (hm.Fy[g, f] = cos(2pi * tp[g, 2] / FVM_SPAN_J) * exp(-z / 3000.0))
                            end
                            hm.P[g, 1] = cos(2pi * x / FVM_SPAN); hm.P[g, 2] = 1.0e-6 * exp(-z / 2000.0)
                        end
                        hm.ready = true
                        z0 = zeros(size(mt.tile.spectral))
                        Scythe.hmix_weak_apply!(hm, z0, model.ts)
                        @test !hm.ready
                        push!(specs, z0)
                    end
                    return hmw_merge(model, mts, specs), model, patch, mts[1].hmix.slots
                end
                inc1, model, patch, slots = run(1)
                inc2, _, _, _ = run(2)
                w = fvm_weights(model, patch)
                for s in slots
                    D = inc1.physical[:, s, 1]
                    @test sum(w .* abs.(D)) > 0.0
                    @test abs(hmw_rel(w, D)) <= 1.0e-13
                end
                for s in vcat(slots, [1, 7])
                    a = inc1.physical[:, s, 1]; b = inc2.physical[:, s, 1]
                    @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
                end
                @printf("  prescribed flux, %-15s worst ∫Δ/∫|Δ| = %.1e, max |1 tile − 2 tiles| / max = %.1e\n", lbl,
                        maximum(abs(hmw_rel(w, inc1.physical[:, s, 1])) for s in slots),
                        maximum(maximum(abs.(inc1.physical[:, s, 1] .- inc2.physical[:, s, 1])) /
                                maximum(abs.(inc1.physical[:, s, 1])) for s in slots))
            end
        end
    end

    @testset "mass and E_t conserved to rounding: $lbl" for (lbl, kw) in HMW_CASES
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "c"; fv = false, ppx = HMW_SMAG,
                                               precipitation = true, kw...)
            hmw_seed!(patch, pts, model, col; kw...)
            inc, _, mts = hmw_step(model, patch, 1)
            w = fvm_weights(model, patch)
            V = model.grid_params.vars
            for nm in ("rho_v", "rho_c", "rho_r", "E_t")
                D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                @test sum(w .* abs.(D)) > 0.0
                r = hmw_rel(w, D)
                @printf("  %-15s %-6s ∫Δ/∫|Δ| = %+.2e\n", lbl, nm, r)
                @test abs(r) <= 1.0e-13
            end
            # nothing else is mixed: the dry air, the momentum
            for nm in ("rho_d", "u", "w")
                @test all(inc.physical[:, V[nm], 1] .== 0.0)
            end
        end
    end

    @testset "one tile and two tiles agree (the halo rides the exchange)" begin
        mktempdir() do tmp
            for (lbl, kw) in (("walled slice", (;)), ("periodic slice", (; periodic = true)))
                # a fresh patch per run: the tiles' `splineTransform!` works in the patch
                function fresh(tag)
                    model, patch, pts, col = fvm_model(tmp, tag; fv = false, ppx = HMW_SMAG, kw...)
                    hmw_seed!(patch, pts, model, col; kw...)
                    return model, patch
                end
                model, patch = fresh("h1")
                inc1, st1, _ = hmw_step(model, patch, 1)
                model, patch = fresh("h2")
                inc2, st2, _ = hmw_step(model, patch, 2)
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
    end

    @testset "selection: constant K and RLR keep the strong path; off is inert" begin
        mktempdir() do tmp
            for (pp, on) in ((Dict{Symbol,Float64}(), false),
                             (Dict{Symbol,Float64}(:Khdiff_water => 300.0), false),
                             (Dict{Symbol,Float64}(:C_s => 0.2), false),
                             (HMW_SMAG, true))
                model, patch, pts, col = fvm_model(tmp, "s"; fv = false, ppx = pp)
                fvm_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                @test mts[1].hmix.active == on
            end
            model, patch, pts, col = fvm_model(tmp, "rlr"; fv = false, rlr = true, ppx = HMW_SMAG)
            mts, _ = hmw_tiles(model, patch, 1)
            @test !mts[1].hmix.active
            # the DG condensate's slots are not spline-mixed: only the vapor and E_t fields
            model, patch, pts, col = fvm_model(tmp, "dg"; fv = true, mode = :dg_condensate,
                                               ppx = HMW_SMAG)
            mts, _ = hmw_tiles(model, patch, 1)
            V = model.grid_params.vars
            @test mts[1].hmix.slots == [Scythe.mc_slot(V, "rho_v"), V["E_t"]]
        end
    end

    @testset "KNOWN LIMITATION: a bhyp-transformed spline condensate conserves ν, not ρ" begin
        # The leg mixes the slot. Under `condensate_transform = :bhyp` (the spline condensate of
        # the nested runs) the slot is ν = bhyp(ρ), so the weak form conserves ∫ν to rounding
        # but the recovered density ∫ahyp(ν) only where bhyp is affine (ρ ≫ μ). At the cloud
        # edges it is not. Measured, not fixed (the author's decision): a density-space flux
        # would need the Jacobian inside the B-vector, which is not linear in ν.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "bh"; fv = false, ppx = HMW_SMAG,
                extra = Dict{Symbol,Any}(:condensate_transform => :bhyp))
            fvm_seed!(patch, pts, model, col)
            V = model.grid_params.vars; rc = Scythe.mc_slot(V, "rho_c")
            mu = Float64(get(model.physical_params, :condensate_mu, 1.0e-7))
            # the seeded cloud as ν, x-modulated
            for g in 1:size(patch.physical, 1)
                rho = patch.physical[g, rc, 1] * (1.0 + 0.5 * sin(2pi * pts[g, 1] / FVM_SPAN))
                patch.physical[g, rc, 1] = Scythe.bhyp(rho, mu)
            end
            spectralTransform!(patch); gridTransform!(patch)
            nu0 = copy(patch.physical[:, rc, 1])
            w = fvm_weights(model, patch)
            inc, _, _ = hmw_step(model, patch, 1)
            dnu = inc.physical[:, rc, 1]
            drho = Scythe.ahyp.(nu0 .+ dnu, mu) .- Scythe.ahyp.(nu0, mu)
            rnu = hmw_rel(w, dnu); rrho = hmw_rel(w, drho)
            @printf("  bhyp cloud: ∫Δν/∫|Δν| = %+.2e, ∫Δρ/∫|Δρ| = %+.3e\n", rnu, rrho)
            @test abs(rnu) <= 1.0e-13
            @test abs(rrho) > 1.0e-6                    # the limitation is real ...
            @test abs(rrho) < 0.1                       # ... and bounded on this fixture
        end
    end

    @testset "resting base and dry limit: exactly zero increment" begin
        mktempdir() do tmp
            for (lbl, kw) in HMW_CASES
                # the reference at rest: every slot zero (no gradient anywhere, K at the floor)
                model, patch, pts, col = fvm_model(tmp, "r"; fv = false, ppx = HMW_SMAG, kw...)
                patch.physical .= 0.0
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, _ = hmw_step(model, patch, 1)
                @test all(inc.physical[:, :, 1] .== 0.0)
                @test all(inc.spectral .== 0.0)
                # flow but no water perturbation: the vapor is the z-only reference, no
                # condensate — the leg moves nothing
                model, patch, pts, col = fvm_model(tmp, "d"; fv = false, ppx = HMW_SMAG,
                                                   precipitation = false, kw...)
                fvm_seed!(patch, pts, model, col; amp = 0.0, ramp = 0.0, kw...)
                V = model.grid_params.vars
                for nm in ("rho_c", "rho_r", "rho_v")
                    patch.physical[:, Scythe.mc_slot(V, nm), 1] .= 0.0
                end
                spectralTransform!(patch); gridTransform!(patch)
                mts, _ = hmw_tiles(model, patch, 1)
                inc, _, mts = hmw_step(model, patch, 1)
                @test maximum(abs.(mts[1].hmix.Fx)) == 0.0
                @test all(inc.physical[:, :, 1] .== 0.0)
            end
        end
    end
end
