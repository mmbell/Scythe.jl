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
# CONSTANT K (Stage CK, 2026-12): the same weak legs with K a constant. `:Khdiff_heat` defaults
# to `:Khdiff` (`_mc_driver_params`), so the momentum-only case zeroes it explicitly.
const HMC_K = 300.0
const HMC_WATER = Dict{Symbol,Float64}(:Khdiff_water => HMC_K)
const HMC_HEAT = Dict{Symbol,Float64}(:Khdiff_heat => HMC_K)
const HMC_BOTH = Dict{Symbol,Float64}(:Khdiff_heat => HMC_K, :Khdiff_water => HMC_K)
const HMC_MOM = Dict{Symbol,Float64}(:Khdiff => HMC_K, :Khdiff_heat => 0.0)
const HMC_ALL = Dict{Symbol,Float64}(:Khdiff => HMC_K, :Khdiff_water => HMC_K)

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
                V = model.grid_params.vars
                for s in vcat(slots, [V["p"], V["Q_ss"]])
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

    @testset "mass and E_t conserved to rounding: $lbl ($kl)" for (lbl, kw) in HMW_CASES,
                                                                   (kl, pp) in (("Smagorinsky", HMW_SMAG),
                                                                                ("constant K", HMC_WATER))
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "c"; fv = false, ppx = pp,
                                               precipitation = true, kw...)
            hmw_seed!(patch, pts, model, col; kw...)
            inc, _, mts = hmw_step(model, patch, 1)
            @test mts[1].hmix.water
            w = fvm_weights(model, patch)
            V = model.grid_params.vars
            for nm in ("rho_v", "rho_c", "rho_r", "E_t")
                D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                @test sum(w .* abs.(D)) > 0.0
                r = hmw_rel(w, D)
                @printf("  %-15s %-11s %-6s ∫Δ/∫|Δ| = %+.2e\n", lbl, kl, nm, r)
                @test abs(r) <= 1.0e-13
            end
            # the dry air is not mixed (the momentum is, by the Smagorinsky momentum leg)
            @test all(inc.physical[:, V["rho_d"], 1] .== 0.0)
        end
    end

    @testset "one tile and two tiles agree (the halo rides the exchange)" begin
        mktempdir() do tmp
            for (lbl, kw) in (("walled slice", (;)), ("periodic slice", (; periodic = true))),
                pp in (HMW_SMAG, HMC_ALL)
                # a fresh patch per run: the tiles' `splineTransform!` works in the patch
                function fresh(tag)
                    model, patch, pts, col = fvm_model(tmp, tag; fv = false, ppx = pp, kw...)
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

    @testset "selection: constant K is weak; RLR is weak (its own file); off is inert" begin
        mktempdir() do tmp
            # (pp, water, momentum, active, the constant water K the leg carries)
            for (pp, on, mom, act, kw) in ((Dict{Symbol,Float64}(), false, false, false, 0.0),
                                           (HMC_WATER, true, false, true, HMC_K),
                                           (Dict{Symbol,Float64}(:C_s => 0.2), false, true, true, 0.0),
                                           (HMW_SMAG, true, true, true, 0.0),
                                           (HMC_ALL, true, true, true, HMC_K))
                model, patch, pts, col = fvm_model(tmp, "s"; fv = false, ppx = pp)
                fvm_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                @test mts[1].hmix.water == on
                @test mts[1].hmix.mom == mom
                @test mts[1].hmix.active == act
                @test mts[1].hmix.kwc == kw
            end
            # the RLR cylinder takes the weak water leg too since 2026-12 (it kept the strong
            # form before; test_horizontal_mixing_weak_rlr.jl), variable and constant K
            for pp in (HMW_SMAG, HMC_ALL)
                model, patch, pts, col = fvm_model(tmp, "rlr"; fv = false, rlr = true, ppx = pp)
                mts, _ = hmw_tiles(model, patch, 1)
                @test mts[1].hmix.active && mts[1].hmix.water && mts[1].hmix.kind == 4
            end
            # constant K writes nothing into the column tendencies of the mixed fields: bit for
            # bit the run without mixing (the weak increment is the B-vector's alone)
            ex = Matrix{Float64}[]
            for pp in (HMC_ALL, Dict{Symbol,Float64}())
                model, patch, pts, col = fvm_model(tmp, "ce"; fv = false, ppx = pp)
                hmw_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                for c in 1:Springsteel.num_columns(mts[1].tile)
                    Scythe.advance_column(mts[1], c, 1)
                end
                push!(ex, copy(mts[1].expdot_n))
            end
            V = model.grid_params.vars
            for nm in ("u", "w", "E_t", "p", "Q_ss", "rho_v", "rho_c", "rho_r")
                @test ex[1][:, Scythe.mc_slot(V, nm)] == ex[2][:, Scythe.mc_slot(V, nm)]
            end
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
                # the reference at rest: every slot zero (no gradient anywhere, K at the floor
                # or constant)
                for pp in (HMW_SMAG, HMC_ALL)
                    model, patch, pts, col = fvm_model(tmp, "r"; fv = false, ppx = pp, kw...)
                    patch.physical .= 0.0
                    spectralTransform!(patch); gridTransform!(patch)
                    inc, _, mts = hmw_step(model, patch, 1)
                    @test mts[1].hmix.active
                    @test all(inc.physical[:, :, 1] .== 0.0)
                    @test all(inc.spectral .== 0.0)
                end
                # flow but no water perturbation: the vapor is the z-only reference, no
                # condensate — the water leg moves nothing (the momentum leg mixes the flow
                # and heats p and Q_ss)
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
                for s in mts[1].hmix.slots
                    @test all(inc.physical[:, s, 1] .== 0.0)
                end
            end
        end
    end
end

# ── Stage C: the heat leg (Khdiff_heat < 0) ───────────────────────────────────────────────

const HMH_HEAT = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0, :Khdiff_heat => -1.0)
const HMH_BOTH = merge(HMH_HEAT, Dict{Symbol,Float64}(:Khdiff_water => -1.0))

"`hmw_seed!` plus a pressure bump and a dry-density dip, so T has horizontal structure."
function hmh_seed!(patch, pts, model, col; kw...)
    hmw_seed!(patch, pts, model, col; kw...)
    hmh_bump!(patch, pts, model)
end

function hmh_bump!(patch, pts, model)
    V = model.grid_params.vars
    for g in 1:size(patch.physical, 1)
        x = pts[g, 1]; z = pts[g, end]
        y = model.equation_set == "moist_compressible_RRR" ? pts[g, 2] : 0.5 * FVM_SPAN_J
        b = exp(-((x - 0.6 * FVM_SPAN) / 5000.0)^2 - ((z - 3000.0) / 2000.0)^2 -
                ((y - 0.5 * FVM_SPAN_J) / 4000.0)^2)
        patch.physical[g, V["p"], 1] += 80.0 * b
        patch.physical[g, V["rho_d"], 1] -= 4.0e-3 * b
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return nothing
end

"""
A synthetic column for the heat fill: `n` points with prescribed `T, ρ_d, ρ_v, ρ_c` and their
x-derivatives; `p = T D` and the slots' derivative layers by the chain rule (the vapor slot
through the control variable's Jacobian). Returns the inputs `_hmix_weak_heat_fill!` takes.
"""
function hmh_column(mt, st)
    hm = mt.hmix; V = mt.model.grid_params.vars
    n = length(st.T)
    phys = zeros(size(mt.tile.physical))
    gp = copy(mt.tilepoints)
    Rd = Scythe.Rd; Rv = Scythe.Rv
    rc_i = Scythe.mc_slot(V, "rho_c")
    p = zeros(n); C_vt = zeros(n); R_m = zeros(n)
    for i in 1:n
        T, rd, rv, rc = st.T[i], st.rd[i], st.rv[i], st.rc[i]
        Tx, Txx, rdx, rdxx, rvx, rvxx, rcx = st.Tx[i], st.Txx[i], st.rdx[i], st.rdxx[i],
                                             st.rvx[i], st.rvxx[i], st.rcx[i]
        D = rd * Rd + rv * Rv; Dx = rd > 0 ? Rd * rdx + Rv * rvx : 0.0
        Dxx = Rd * rdxx + Rv * rvxx
        p[i] = T * D
        phys[i, V["p"], 2] = Tx * D + T * Dx
        phys[i, V["p"], 3] = Txx * D + 2 * Tx * Dx + T * Dxx
        phys[i, V["rho_d"], 2] = rdx; phys[i, V["rho_d"], 3] = rdxx
        mu = hm.vmu
        J = hm.vtr === :none ? 1.0 : Scythe.dbhyp(rv, mu)
        Jp = hm.vtr === :none ? 0.0 : -mu^2 / (rv + mu)^3
        phys[i, hm.irv, 2] = J * rvx
        phys[i, hm.irv, 3] = J * rvxx + Jp * rvx^2
        # the cloud under :none: the slot is the perturbation density, the value is ν − ν̄_c
        phys[i, rc_i, 1] = rc - hm.nu_cbar[i]
        phys[i, rc_i, 2] = rcx
        C_vt[i] = Scythe.Cvd + (rv / rd) * Scythe.Cvv + (rc / rd) * Scythe.Cl
        R_m[i] = Rd + (rv / rd) * Rv
    end
    return phys, gp, p, C_vt, R_m
end

function hmh_fill!(mt, st, K)
    hm = mt.hmix; n = length(st.T)
    phys, gp, p, C_vt, R_m = hmh_column(mt, st)
    fill!(hm.Fx, 0.0); fill!(hm.P, 0.0)
    hmh_call!(hm, phys, gp, fill(K, n), collect(st.T), collect(st.rd), p, collect(st.rv), C_vt, R_m)
    hm.ready = false
    return hm.Fx[1:n, hm.nf], hm.P[1:n, 1], hm.P[1:n, 2], p, C_vt
end

"""
`_hmix_weak_heat_fill!` on a synthetic column (rows `1:n` of the tile): the saturation
derivatives the driver would form at `(T, p)`, `Pr_t = 1`.
"""
function hmh_call!(hm, phys, gp, Kc, T, rd, p, rv, C_vt, R_m)
    n = length(T)
    dT = Scythe.drho_vsat_dT.(T, p ./ 100.0); dP = Scythe.drho_vsat_dp.(T, p ./ 100.0)
    # the anchor total with no gap to the recovered partition (`_hm_ct` is then ρ_d C_vt)
    rc = (C_vt .* rd .- Scythe.Cvd .* rd .- Scythe.Cvv .* rv) ./ Scythe.Cl
    Scythe._hmix_weak_heat_fill!(hm, phys, gp, 1, Kc, 1.0, T, rd, p, rv, C_vt, rd .+ rv .+ rc,
                                 rc, zeros(n), dT, dP)
    return nothing
end

"""
A synthetic column with the VAPOR CONTROL VARIABLE `ν` (`:bhyp`) at uniform `T` and `ρ_d`:
the slot holds `ν − ν̄_v` with the given `ν_x`, `ν_xx` (and, `y = true`, the same in y), the
pressure the recovered vapor `ρ_v = ahyp(ν)` implies to FIRST order (`p_x = T R_v ρ_v,x`, with
`ρ_v,x = 0` where `ν ≤ 0`: the clipped vapor is flat) and a pressure curvature that does not
know the transform's knee (`p_xx = T R_v ν_xx/J`, what a spline of `p` carries). The exact
fixed-composition heat flux is zero everywhere.
"""
function hmv_column(mt, nu, nux, nuxx; T0 = 260.0, rd0 = 0.6, y = false)
    hm = mt.hmix; V = mt.model.grid_params.vars
    n = length(nu); mu = hm.vmu
    phys = zeros(size(mt.tile.physical)); gp = copy(mt.tilepoints)
    # the ν the fill reads back (slot + ν̄_v), so the fixture's ρ_v is the fill's to the bit
    slot = nu .- hm.nu_vbar[1:n]
    nu = slot .+ hm.nu_vbar[1:n]
    rv = Scythe.ahyp.(nu, mu)
    J = Scythe.dbhyp.(rv, mu)
    rvx = ifelse.(nu .> 0.0, nux ./ J, 0.0)
    rvxx = ifelse.(nu .> 0.0, nuxx ./ J, 0.0)
    p = T0 .* (rd0 * Scythe.Rd .+ rv .* Scythe.Rv)
    ip = V["p"]
    layers = y ? ((Scythe._HM_X, Scythe._HM_XX), (Scythe._HM_Y, Scythe._HM_YY)) :
                 ((Scythe._HM_X, Scythe._HM_XX),)
    for i in 1:n
        phys[i, hm.irv, Scythe._HM_V] = slot[i]
        for (L1, L2) in layers
            phys[i, ip, L1] = T0 * Scythe.Rv * rvx[i]
            phys[i, ip, L2] = T0 * Scythe.Rv * rvxx[i]
            phys[i, hm.irv, L1] = nux[i]
            phys[i, hm.irv, L2] = nuxx[i]
        end
    end
    C_vt = Scythe.Cvd .+ (rv ./ rd0) .* Scythe.Cvv
    R_m = Scythe.Rd .+ (rv ./ rd0) .* Scythe.Rv
    return phys, gp, p, C_vt, R_m, rv, fill(T0, n), fill(rd0, n)
end

"The partner columns of the heat leg, whatever this version records (rows `1:n`)."
hmv_partners(hm, n) = hasproperty(hm, :PFx) ?
    (hm.P[1:n, :], hm.PFx[1:n, :], hm.kind == 3 ? hm.PFy[1:n, :] : zeros(n, 2)) :
    (hm.P[1:n, :], zeros(n, 2), zeros(n, 2))

"The apply's allocations, measured behind a function barrier (no testset-scope boxing)."
function hmh_apply_allocs(hm, z, ts)
    hm.ready = true
    Scythe.hmix_weak_apply!(hm, z, ts)
    hm.ready = true
    return @allocations(Scythe.hmix_weak_apply!(hm, z, ts))
end

@testset "weak-form horizontal mixing: the heat leg (fixed-composition entropy flux)" begin

    @testset "the identities: F_E = ρ_d T K ∂s_t|_q, its dry limit, and zero for vapor at uniform T" begin
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "id"; fv = false, ppx = HMH_HEAT)
            fvm_seed!(patch, pts, model, col)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; hm = mt.hmix
            @test hm.active && hm.heat && !hm.water && hm.nf == 1
            K = 750.0
            n = 6
            # (1) a general moist state: F_E/K against the centred difference of the model's
            # moist_entropy_total along x with every q_k held fixed
            st = (; T = [300.0, 290.0, 280.0, 270.0, 260.0, 250.0],
                    rd = [1.15, 1.05, 0.95, 0.85, 0.75, 0.65],
                    rv = [1.5e-2, 1.0e-2, 6.0e-3, 3.0e-3, 1.0e-3, 2.0e-4],
                    rc = [0.0, 1.0e-4, 5.0e-4, 1.0e-3, 2.0e-4, 0.0],
                    Tx = [1.0e-3, -2.0e-4, 5.0e-4, 0.0, -1.0e-3, 3.0e-4],
                    Txx = [1.0e-7, -3.0e-8, 0.0, 2.0e-8, 5.0e-8, -1.0e-7],
                    rdx = [-2.0e-6, 1.0e-6, 0.0, 3.0e-6, -1.0e-6, 2.0e-7],
                    rdxx = [1.0e-10, 0.0, -2.0e-10, 1.0e-10, 0.0, 3.0e-11],
                    rvx = [1.0e-7, -5.0e-8, 2.0e-8, 0.0, 1.0e-8, -1.0e-9],
                    rvxx = [1.0e-11, 0.0, -1.0e-11, 2.0e-12, 0.0, 1.0e-13],
                    rcx = [0.0, 1.0e-8, -2.0e-8, 1.0e-8, 0.0, 0.0])
            FE, dp, dq, p, C_vt = hmh_fill!(mt, st, K)
            for i in 1:n
                T, rd, rv, rc = st.T[i], st.rd[i], st.rv[i], st.rc[i]
                qv = rv / rd; ql = rc / rd
                h = 1.0
                s(dx) = Scythe.moist_entropy_total(T + dx * st.Tx[i], rd + dx * st.rdx[i], qv, ql, 0.0)
                dsdx = (s(h) - s(-h)) / (2h)
                lit = rd * T * K * dsdx
                @test isapprox(FE[i], lit; rtol = 1.0e-7, atol = 1.0e-9 * K * rd * C_vt[i] * 1e-3)
                # the closed form (1)
                @test isapprox(FE[i], K * (rd * C_vt[i] * st.Tx[i] - (p[i] / rd) * st.rdx[i]);
                               rtol = 1.0e-12, atol = 1.0e-14 * K * rd * C_vt[i] * 1e-3)
                # the weak partners: γ F_E and β F_E to the derivative B-sum, −γ_x F_E and
                # −β_x F_E to the value B-sum, with γ = R_m/C_vt, β = −(ρ_vs,T/(ρ_d C_vt) +
                # ρ_vs,p γ) and their x-derivatives against a centred difference of the
                # coefficients along the column's own first-order line
                line(dx) = begin
                    Tq = T + dx * st.Tx[i]; rdq = rd + dx * st.rdx[i]
                    rvq = rv + dx * st.rvx[i]; rcq = rc + dx * st.rcx[i]
                    pq = Tq * (rdq * Scythe.Rd + rvq * Scythe.Rv)
                    Cq = Scythe.Cvd * rdq + Scythe.Cvv * rvq + Scythe.Cl * rcq
                    gq = (rdq * Scythe.Rd + rvq * Scythe.Rv) / Cq
                    bq = -(Scythe.drho_vsat_dT(Tq, pq / 100.0) / Cq +
                           Scythe.drho_vsat_dp(Tq, pq / 100.0) * gq)
                    (gq, bq)
                end
                h = 50.0                  # m: the coefficients are smooth along the line
                gam, bet = line(0.0)
                gx = (line(h)[1] - line(-h)[1]) / (2h); bx = (line(h)[2] - line(-h)[2]) / (2h)
                @test isapprox(hm.PFx[i, 1], gam * FE[i]; rtol = 1.0e-12)
                @test isapprox(hm.PFx[i, 2], bet * FE[i]; rtol = 1.0e-10)
                @test isapprox(dp[i], -gx * FE[i]; rtol = 1.0e-6, atol = 1.0e-12 * abs(gam * FE[i]) * 1e-6)
                @test isapprox(dq[i], -bx * FE[i]; rtol = 1.0e-5, atol = 1.0e-12 * abs(bet * FE[i]) * 1e-6)
            end
            # (2) the dry limit: no water, F_E is the dry leg's ρ_d T K ∂x s_d
            dry = (; st..., rv = zeros(n), rc = zeros(n), rvx = zeros(n), rvxx = zeros(n),
                     rcx = zeros(n))
            FE, dp, _, p, C_vt = hmh_fill!(mt, dry, K)
            for i in 1:n
                T, rd = dry.T[i], dry.rd[i]
                px = dry.Tx[i] * rd * Scythe.Rd + T * Scythe.Rd * dry.rdx[i]
                sdx = Scythe.Cvd * px / p[i] - (Scythe.Cvd + Scythe.Rd) * dry.rdx[i] / rd
                @test isapprox(FE[i], rd * T * K * sdx; rtol = 1.0e-11, atol = 1.0e-13 * K * rd * Scythe.Cvd * 1e-3)
                @test C_vt[i] == Scythe.Cvd
            end
            # (3) a vapor gradient (and a cloud gradient) at uniform T and uniform ρ_d: the flux
            # and the pointwise heating vanish; the literal ρ_d T K ∂s_t does not
            vap = (; st..., Tx = zeros(n), Txx = zeros(n), rdx = zeros(n), rdxx = zeros(n))
            FE, dp, dq, p, C_vt = hmh_fill!(mt, vap, K)
            for i in 1:n
                scale = K * vap.rd[i] * C_vt[i] * vap.T[i] * Scythe.Rv * abs(vap.rvx[i]) / p[i] * vap.T[i]
                @test abs(FE[i]) <= 1.0e-13 * max(scale, 1e-30) + 1e-300
                @test abs(dp[i]) <= 1.0e-12 * max(scale, 1e-30) + 1e-300
                if vap.rvx[i] != 0.0
                    T, rd, rv = vap.T[i], vap.rd[i], vap.rv[i]
                    s(dx) = Scythe.moist_entropy_total(T, rd, (rv + dx * vap.rvx[i]) / rd, vap.rc[i] / rd, 0.0)
                    lit = rd * T * K * (s(1.0) - s(-1.0)) / 2.0
                    # the latent energy the literal form moves a second time, per kg of vapor
                    @test abs(lit / (K * vap.rvx[i])) > 1.0e6
                end
            end
            @printf("  heat leg identities: vapor at uniform T, max |F_E| = %.1e, max |dp| = %.1e\n",
                    maximum(abs.(FE)), maximum(abs.(dp)))
        end
    end

    @testset "the clipped vapor is flat: zero heat for a vapor lobe at uniform T ($lbl)" for (lbl, kw) in
            (("slice", (;)), ("3-D box", (; rrr = true)))
        # The RCE crash (crash_diag, 2026-12-08): where the bhyp vapor control variable is
        # ≤ 0 the recovered ρ_v ≡ 0 is flat, but the chain rule gave ρ_v,x = ν_x/J and a
        # curvature μ²ρ_v,x²/(ρ_v+μ)³ = ρ_v,x²/μ — a false cooling in p that E_t never saw. At
        # uniform T and ρ_d the exact flux and every partner are zero: on a sinusoidal ν
        # crossing zero, at one point inside the knee (0 < ν < 10μ) whose pressure spline does
        # not carry the transform's curvature, and whatever the second-derivative layers hold.
        mktempdir() do tmp
            box = haskey(kw, :rrr)
            model, patch, pts, col = fvm_model(tmp, "vl"; fv = false, ppx = HMH_HEAT,
                extra = Dict{Symbol,Any}(:vapor_transform => :bhyp), kw...)
            fvm_seed!(patch, pts, model, col; kw...)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; hm = mt.hmix
            @test hm.heat && hm.vtr === :bhyp
            n = model.grid_params.kDim
            A = 1.0e-4; k = 2pi / FVM_SPAN; mu = hm.vmu
            th = [2pi * (j - 0.5) / n for j in 1:n]
            nu = A .* sin.(th); nux = A * k .* cos.(th); nuxx = -A * k^2 .* sin.(th)
            nu[3] = 3.0 * mu; nux[3] = A * k; nuxx[3] = 0.0          # the knee point
            @test count(<=(0.0), nu) > 0 && 0.0 < nu[3] < 10.0 * mu
            phys, gp, p, C_vt, R_m, rv, T, rd = hmv_column(mt, nu, nux, nuxx; y = box)
            K = 2000.0
            hmh_call!(hm, phys, gp, fill(K, n), T, rd, p, rv, C_vt, R_m)
            FE = hm.Fx[1:n, hm.nf]; FEy = box ? hm.Fy[1:n, hm.nf] : zeros(n)
            P, PFx, PFy = hmv_partners(hm, n)
            # the flux the chain rule would make of the clipped lobe: K ρ_d C_vt T R_v ν_x / D
            D = rd .* Scythe.Rd .+ rv .* Scythe.Rv
            sF = K .* rd .* C_vt .* T .* Scythe.Rv .* abs.(nux) ./ D
            tolF = 1.0e-12 * maximum(sF)
            tolP = tolF * k
            @printf("  clipped vapor (%s): max |F_E| = %.1e (scale %.1e), max |P| = %.1e, max |γF, βF| = %.1e\n",
                    lbl, maximum(abs.(vcat(FE, FEy))), maximum(sF), maximum(abs.(P)),
                    maximum(abs.(vcat(PFx, PFy))))
            @test maximum(abs.(FE)) <= tolF
            @test maximum(abs.(FEy)) <= tolF
            @test maximum(abs.(P)) <= tolP                 # dp and dQ_ss (value parts)
            @test maximum(abs.(PFx)) <= tolF && maximum(abs.(PFy)) <= tolF
            # the heat leg reads first derivatives only: any second-derivative layers, the same
            # flux and partners bit for bit
            ph2 = copy(phys)
            for L in (box ? (Scythe._HM_XX, Scythe._HM_YY) : (Scythe._HM_XX,))
                for s in axes(ph2, 2), i in 1:n
                    ph2[i, s, L] = 1.0e3 * sin(7.0 * i + s)
                end
            end
            F0 = copy(hm.Fx[1:n, hm.nf]); P0 = copy.(hmv_partners(hm, n))
            hmh_call!(hm, ph2, gp, fill(K, n), T, rd, p, rv, C_vt, R_m)
            @test hm.Fx[1:n, hm.nf] == F0
            @test all(hmv_partners(hm, n) .== P0)
        end
    end

    @testset "constant γ (dry): δp = γ δE_t to rounding ($lbl, $kl)" for (lbl, kw) in HMW_CASES,
                                                                        (kl, pp) in (("Smagorinsky", HMH_HEAT),
                                                                                     ("constant K", HMC_HEAT))
        # The heat leg's p partner is the weak form of γ ∇·F_E with the SAME test functions as
        # E_t's: −Σ W (B_i γ)′ F_E. With γ = R_m/C_vt constant (no water: R_d/C_vd) it is γ
        # times E_t's increment, after the patch solve as before it.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "dg"; fv = false, ppx = pp,
                                               precipitation = false, rh = z -> 0.0, kw...)
            # no flow: the momentum leg (on with the Smagorinsky scheme) heats nothing
            fvm_seed!(patch, pts, model, col; amp = 0.0, ramp = 0.0, iamp = 0.0, uamp = 0.0,
                      wamp = 0.0, vamp = 0.0, kw...)
            V = model.grid_params.vars
            for nm in ("rho_c", "rho_r", "rho_v")
                patch.physical[:, Scythe.mc_slot(V, nm), 1] .= 0.0
            end
            spectralTransform!(patch); gridTransform!(patch)
            hmh_bump!(patch, pts, model)
            inc, _, mts = hmw_step(model, patch, 1)
            dE = inc.physical[:, V["E_t"], 1]; dp = inc.physical[:, V["p"], 1]
            g = Scythe.Rd / Scythe.Cvd
            err = maximum(abs.(dp .- g .* dE)) / maximum(abs.(dp))
            @test mts[1].hmix.heat
            @printf("  dry heat leg %-15s %-11s max |δp − γ δE_t| / max |δp| = %.1e\n", lbl, kl, err)
            @test maximum(abs.(dp)) > 0.0
            @test err <= 1.0e-12
        end
    end

    @testset "E_t conserved to rounding, p and Q_ss partners: $lbl ($leg)" for (lbl, kw) in HMW_CASES,
                                                                                 (leg, pp) in (("heat", HMH_HEAT), ("heat + water", HMH_BOTH),
                                                                                               ("constant heat", HMC_HEAT),
                                                                                               ("constant heat + water", HMC_BOTH))
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "hc"; fv = false, ppx = pp, precipitation = true, kw...)
            hmh_seed!(patch, pts, model, col; kw...)
            inc, _, mts = hmw_step(model, patch, 1)
            @test mts[1].hmix.heat
            w = fvm_weights(model, patch)
            V = model.grid_params.vars
            names = !occursin("water", leg) ? ("E_t",) : ("rho_v", "rho_c", "rho_r", "E_t")
            for nm in names
                D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                @test sum(w .* abs.(D)) > 0.0
                r = hmw_rel(w, D)
                @printf("  heat leg %-15s %-13s %-6s ∫Δ/∫|Δ| = %+.2e\n", lbl, leg, nm, r)
                @test abs(r) <= 1.0e-13
            end
            @test maximum(abs.(inc.physical[:, V["p"], 1])) > 0.0
            @test maximum(abs.(inc.physical[:, V["Q_ss"], 1])) > 0.0
            @test all(inc.physical[:, V["rho_d"], 1] .== 0.0)
            !occursin("water", leg) && @test all(inc.physical[:, Scythe.mc_slot(V, "rho_v"), 1] .== 0.0)
        end
    end

    @testset "heat + water on the DG condensate ($kl)" for (kl, ppd) in (("Smagorinsky", HMH_BOTH),
                                                                         ("constant K", HMC_BOTH))
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "hdg"; fv = true, mode = :dg_condensate,
                                               ppx = ppd)
            V = model.grid_params.vars
            mts, _ = hmw_tiles(model, patch, 1)
            # the DG-carried condensate is in neither the mixed slots nor the composition gradient
            @test mts[1].hmix.slots == [Scythe.mc_slot(V, "rho_v"), V["E_t"]]
            @test isempty(mts[1].hmix.cslots)
            model, patch, pts, col = fvm_model(tmp, "hdg2"; fv = true, mode = :dg_condensate,
                                               ppx = ppd)
            raw = fvm_seed!(patch, pts, model, col)
            rv = Scythe.mc_slot(V, "rho_v")
            for g in 1:size(patch.physical, 1)      # a vapor plume (the spline slot)
                patch.physical[g, rv, 1] = 1.0e-3 * exp(-((pts[g, 1] - 0.4 * FVM_SPAN) / 4000.0)^2 -
                                                        ((pts[g, end] - 2500.0) / 1200.0)^2)
            end
            hmh_bump!(patch, pts, model)
            out, fp, mts = fvm_run(model, patch, 1, 1; raw = raw)
            hm = mts[1].hmix
            @test maximum(abs.(hm.Fx[:, hm.nf])) > 0.0
            # the step's recorded fluxes, re-applied alone: E_t and the vapor close to rounding
            hm.ready = true
            z = zeros(size(mts[1].tile.spectral))
            Scythe.hmix_weak_apply!(hm, z, model.ts)
            inc = hmw_merge(model, mts, [z])
            w = fvm_weights(model, patch)
            for nm in ("rho_v", "E_t")
                r = hmw_rel(w, inc.physical[:, Scythe.mc_slot(V, nm), 1])
                @printf("  heat + water, DG condensate (%s): %-6s ∫Δ/∫|Δ| = %+.2e\n", kl, nm, r)
                @test abs(r) <= 1.0e-13
            end
        end
    end

    @testset "one tile and two tiles agree" begin
        mktempdir() do tmp
            for (lbl, kw) in (("walled slice", (;)), ("periodic slice", (; periodic = true))),
                pp in (HMH_BOTH, HMC_BOTH)
                function fresh(tag)
                    model, patch, pts, col = fvm_model(tmp, tag; fv = false, ppx = pp, kw...)
                    hmh_seed!(patch, pts, model, col; kw...)
                    return model, patch
                end
                model, patch = fresh("t1")
                inc1, st1, _ = hmw_step(model, patch, 1)
                model, patch = fresh("t2")
                inc2, st2, _ = hmw_step(model, patch, 2)
                V = model.grid_params.vars
                for nm in ("rho_v", "E_t", "p", "Q_ss")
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

    @testset "selection, resting base, allocations" begin
        mktempdir() do tmp
            # the heat leg is weak for the sentinel and for a constant K (Stage CK), each leg's
            # K its own: a constant heat K beside the Smagorinsky momentum, and `:Khdiff_heat`
            # defaulting to `:Khdiff`
            # (pp, heat, water, mom, khc, kmc)
            for (pp, heat, mom, khc, kmc) in
                    ((Dict{Symbol,Float64}(:Khdiff_heat => 300.0, :C_s => 0.2), true, true, 300.0, 0.0),
                     (HMH_HEAT, true, true, 0.0, 0.0),
                     (HMC_HEAT, true, false, HMC_K, 0.0),
                     (HMC_MOM, false, true, 0.0, HMC_K),
                     (Dict{Symbol,Float64}(:Khdiff => 200.0), true, true, 200.0, 200.0))
                model, patch, pts, col = fvm_model(tmp, "hs"; fv = false, ppx = pp)
                fvm_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                hm = mts[1].hmix
                @test hm.heat == heat && !hm.water && hm.mom == mom
                @test hm.khc == khc && hm.kmc == kmc && hm.kwc == 0.0
            end
            # the RLR cylinder's heat leg is weak since 2026-12 (strong before)
            for pp in (HMH_HEAT, HMC_HEAT)
                model, patch, pts, col = fvm_model(tmp, "hrlr"; fv = false, rlr = true, ppx = pp)
                mts, _ = hmw_tiles(model, patch, 1)
                @test mts[1].hmix.active && mts[1].hmix.heat && mts[1].hmix.kind == 4
            end
            # the resting base: nothing anywhere
            for (lbl, kw) in HMW_CASES, pp in (HMH_BOTH, HMC_BOTH)
                model, patch, pts, col = fvm_model(tmp, "hr"; fv = false, ppx = pp, kw...)
                patch.physical .= 0.0
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, _ = hmw_step(model, patch, 1)
                @test all(inc.physical[:, :, 1] .== 0.0)
                @test all(inc.spectral .== 0.0)
            end
            # the column step and the apply allocate nothing (heat + water, variable and constant)
            for pp in (HMH_BOTH, HMC_BOTH)
                model, patch, pts, col = fvm_model(tmp, "hal"; fv = false, ppx = pp)
                hmh_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                mt = mts[1]; kD = model.grid_params.kDim
                Scythe.advance_column(mt, 1, 4)
                a1 = @allocations(Scythe.moist_compressible_XZ(mt, 1, kD, 4))
                z = zeros(size(mt.tile.spectral))
                Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
                mt.hmix.ready = true
                a2 = hmh_apply_allocs(mt.hmix, z, model.ts)
                @printf("  heat + water weak legs (%s): column allocations %d, apply %d\n",
                        pp === HMH_BOTH ? "Smagorinsky" : "constant K", a1, a2)
                @test a1 == 0 && a2 == 0
            end
        end
    end

    @testset "the explicit-stability guard: an error naming K, the limit and the patch" begin
        mktempdir() do tmp
            # an absolute Ls of 200 km on the 3 km cells: K ~ 2e7 m²/s, K dt/Δx² ≈ 1 ≫ 0.18
            for (leg, pp) in (("heat", HMH_HEAT), ("water", HMW_SMAG))
                big = merge(pp, Dict{Symbol,Float64}(:Ls => 2.0e5))
                model, patch, pts, col = fvm_model(tmp, "g"; fv = false, ppx = big)
                fvm_seed!(patch, pts, model, col)
                err = try
                    hmw_step(model, patch, 1); nothing
                catch e
                    e
                end
                @test err isa ErrorException
                msg = sprint(showerror, err)
                @test occursin("UNSTABLE", msg) && occursin("$(Scythe.HMIX_EULER_LIMIT)", msg)
                @test occursin("Δx = $(FVM_SPAN / FVM_NCELL) m", msg) && occursin("K = ", msg)
                @printf("  guard (%s): %s\n", leg, first(msg, 160))
            end
            # a CONSTANT K above the limit is refused the same way, leg by leg (Stage CK): K =
            # 1e7 m²/s on the 3 km cells at ts 0.5 s, K Δt/Δx² = 0.56 (the box adds y: 1.1)
            KB = 1.0e7
            for (leg, pp) in (("constant water", Dict{Symbol,Float64}(:Khdiff_water => KB)),
                              ("constant heat", Dict{Symbol,Float64}(:Khdiff_heat => KB)),
                              ("constant momentum", Dict{Symbol,Float64}(:Khdiff => KB, :Khdiff_heat => 0.0)),
                              ("constant heat, Smagorinsky momentum",
                               Dict{Symbol,Float64}(:Khdiff_heat => KB, :C_s => 0.2, :K_min => 5.0))),
                kw in ((;), (; rrr = true))
                model, patch, pts, col = fvm_model(tmp, "gc"; fv = false, ppx = pp, kw...)
                fvm_seed!(patch, pts, model, col; kw...)
                err = try
                    hmw_step(model, patch, 1); nothing
                catch e
                    e
                end
                @test err isa ErrorException
                msg = sprint(showerror, err)
                @test occursin("UNSTABLE", msg) && occursin("$(Scythe.HMIX_EULER_LIMIT)", msg)
                # the walled box's momentum counts K × its measured factor (2026-12-24)
                @test occursin("Δx = $(FVM_SPAN / FVM_NCELL) m", msg) &&
                      occursin(leg == "constant momentum" && !isempty(kw) ? "momentum $(KB) m²/s × 1.49" : "K = $(KB)", msg)
                @printf("  guard (%s%s): %s\n", leg, isempty(kw) ? "" : ", box", first(msg, 160))
            end
            # just inside the limit runs: K Δt/Δx² = 0.17 on the slice
            KI = 0.17 * (FVM_SPAN / FVM_NCELL)^2 / 0.5
            model, patch, pts, col = fvm_model(tmp, "gi"; fv = false,
                                               ppx = Dict{Symbol,Float64}(:Khdiff_water => KI))
            hmw_seed!(patch, pts, model, col)
            inc, _, _ = hmw_step(model, patch, 1)
            @test maximum(abs.(inc.physical[:, Scythe.mc_slot(model.grid_params.vars, "rho_v"), 1])) > 0.0
            # the fixture's own Smagorinsky and constant K run well inside it
            for pp in (HMH_BOTH, HMC_ALL)
                model, patch, pts, col = fvm_model(tmp, "g0"; fv = false, ppx = pp)
                hmh_seed!(patch, pts, model, col)
                inc, _, _ = hmw_step(model, patch, 1)
                @test maximum(abs.(inc.physical[:, model.grid_params.vars["E_t"], 1])) > 0.0
            end
        end
    end
end

# ── The water leg's weak p / Q_ss partners (2026-12-09) ──────────────────────────────────────

"""
A synthetic column for the WATER fill: per point the temperature `T`, dry density `rd`, the
vapor CONTROL variable `nu` (total, `:bhyp` under the fixture's default), the cloud density `rc`
(`:none`), the wind `u`, the height `z`, and their x-derivatives `Tx, rdx, nux, rcx, ux`. The
pressure is `p = T D` with the RECOVERED vapor, its x-derivative to first order (`ρ_v,x = ν_x/J`,
0 where `ν ≤ 0`). Second-derivative layers hold `xx` (any value: the fill must not read them).
"""
function hmp_column(mt, st; xx = 0.0)
    hm = mt.hmix; V = mt.model.grid_params.vars
    n = length(st.T); mu = hm.vmu
    phys = zeros(size(mt.tile.physical)); gp = copy(mt.tilepoints)
    rc_i = Scythe.mc_slot(V, "rho_c")
    rv = Scythe.ahyp.(st.nu, mu)
    rvx = [st.nu[i] > 0.0 ? st.nux[i] / Scythe.dbhyp(rv[i], mu) : 0.0 for i in 1:n]
    D = st.rd .* Scythe.Rd .+ rv .* Scythe.Rv
    p = st.T .* D
    for i in 1:n
        Dx = Scythe.Rd * st.rdx[i] + Scythe.Rv * rvx[i]
        phys[i, V["p"], Scythe._HM_X] = st.Tx[i] * D[i] + st.T[i] * Dx
        phys[i, V["rho_d"], Scythe._HM_X] = st.rdx[i]
        phys[i, hm.irv, Scythe._HM_V] = st.nu[i] - hm.nu_vbar[i]
        phys[i, hm.irv, Scythe._HM_X] = st.nux[i]
        phys[i, rc_i, Scythe._HM_V] = st.rc[i] - hm.nu_cbar[i]
        phys[i, rc_i, Scythe._HM_X] = st.rcx[i]
        phys[i, V["u"], Scythe._HM_V] = st.u[i]
        phys[i, V["u"], Scythe._HM_X] = st.ux[i]
        for s in axes(phys, 2)
            phys[i, s, Scythe._HM_XX] = xx * sin(3.0 * i + s)
        end
        gp[i, end] = st.z[i]
    end
    C_vt = Scythe.Cvd .+ (rv .* Scythe.Cvv .+ st.rc .* Scythe.Cl) ./ st.rd
    R_m = Scythe.Rd .+ (rv ./ st.rd) .* Scythe.Rv
    return phys, gp, p, C_vt, R_m, rv
end

"The water fill on a `hmp_column` (rows `1:n`), `Sc_t = 1`."
function hmp_call!(hm, phys, gp, K, st, p, rv, C_vt, R_m)
    n = length(st.T)
    fill!(hm.Fx, 0.0); fill!(hm.P, 0.0); fill!(hm.PFx, 0.0)
    ke = 0.5 .* st.u .^ 2
    # the derived anchor ρ_d + α_v ν_v + ρ_c and the condensate the retrieval reads
    rt = st.rd .+ hm.valpha .* st.nu .+ st.rc
    Scythe._hmix_weak_fill!(hm, phys, gp, 1, fill(K, n), 1.0, collect(st.T), collect(st.rd), p,
                            rv, C_vt, rt, collect(st.rc), zeros(n),
                            Scythe.drho_vsat_dT.(st.T, p ./ 100.0),
                            Scythe.drho_vsat_dp.(st.T, p ./ 100.0), Scythe.L_v.(st.T), ke)
    hm.ready = false
    return nothing
end

"Buck's liquid saturation vapor density (Springsteel's `rho_v_sat`), generic in the number type."
function hmp_rvs(T, p_hPa)
    Tc = T - 273.15
    fw = 1 + 7.2e-4 + p_hPa * (3.20e-6 + 5.9e-10 * Tc^2)
    ew = 6.1121 * exp((18.729 - Tc / 227.3) * Tc / (Tc + 257.87))
    return 100 * fw * ew / (Scythe.Rv * T)
end

"""
THE INDEPENDENT REFERENCE. At a state `(T, rd, ν, rc, u, z)` the total energy that makes the
energy retrieval give `T` (`Scythe.retrieve_temperature`, the model's own), then the pressure as
a function of `(E_t, ν_anchor, ρ_v, ρ_c)`: the root of `T_eos(p) = T_energy(p)` (both affine in
`p`), and `Q_ss = ρ_v − ρ_vs(T_eos, p)`. Returns `γ = ∂p/∂E_t`, `∂p/∂ν` (the anchor at fixed
recovered vapor), `∂p/∂ρ_v` (recovered, fixed anchor), `∂p/∂ρ_c` (the cloud is `:none`: anchor and
recovered at once), and the same four for `Q_ss`, by centred differences in BigFloat (so the
x-derivatives of the coefficients along the line can be differenced again).
"""
function hmp_coefs(T, rd, nu, rc, u, z, av, mu)
    rv = Scythe.ahyp(nu, mu)
    geo = u^2 / 2 + Scythe.gravity * z
    rw(nv, c) = av * nv + c
    Ten(pp, E, nv, c) = Scythe.retrieve_temperature(pp + E - (rd + rw(nv, c)) * geo, rd,
                                                    rd + rw(nv, c), c)
    E0 = let pp = T * (rd * Scythe.Rd + rv * Scythe.Rv)
        A = Ten(pp, zero(T), nu, rc); B = Ten(pp, one(T), nu, rc) - A
        (T - A) / B
    end
    function pf(E, nv, r, c)
        A = Ten(zero(T), E, nv, c); B = Ten(one(T), E, nv, c) - A
        return A / (1 / (rd * Scythe.Rd + r * Scythe.Rv) - B)
    end
    function qf(E, nv, r, c)
        pp = pf(E, nv, r, c)
        return r - hmp_rvs(pp / (rd * Scythe.Rd + r * Scythe.Rv), pp / 100)
    end
    d(f, j, h) = begin
        x = [E0, nu, rv, rc]; xp = copy(x); xm = copy(x)
        xp[j] += h; xm[j] -= h
        (f(xp...) - f(xm...)) / (2h)
    end
    hE = big"1e-20"; hn = big"1e-30"
    return (; p0 = pf(E0, nu, rv, rc), gam = d(pf, 1, hE), pnu = d(pf, 2, hn), prv = d(pf, 3, hn),
              prc = d(pf, 4, hn), qE = d(qf, 1, hE), qnu = d(qf, 2, hn), qrv = d(qf, 3, hn),
              qrc = d(qf, 4, hn))
end

@testset "weak-form horizontal mixing: the water leg's weak p and Q_ss partners" begin

    @testset "the partners keep T_eos = T_energy: the fluxes against an independent reference" begin
        # The fill's derivative fluxes PF and value parts P against the two-temperature reference
        # (`hmp_coefs`): PF_p = γ F_E + Σ_k (∂p/∂ν_k + ∂p/∂ρ_k r_k) F_k, r_k = 1/J_k (0 clipped),
        # P_p = −(γ_x F_E + Σ_k ((∂p/∂ν_k)_x + (∂p/∂ρ_k)_x r_k) F_k), the x-derivatives along
        # the column's own first-order line; the same for Q_ss. A general moist column (vapor
        # under :bhyp, cloud, wind, temperature and density gradients), one point INSIDE the
        # vapor knee (0 < ν < 10μ) and two in a clipped lobe (ν ≤ 0).
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "wp"; fv = false, ppx = HMW_SMAG,
                extra = Dict{Symbol,Any}(:vapor_transform => :bhyp))
            fvm_seed!(patch, pts, model, col)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; hm = mt.hmix
            @test hm.water && hm.vtr === :bhyp && hm.alpha[1] == 2.0
            mu = hm.vmu; av = hm.alpha[1]
            n = 8
            st = (; T = [300.0, 290.0, 280.0, 270.0, 262.0, 255.0, 250.0, 245.0],
                    rd = [1.10, 1.02, 0.95, 0.85, 0.78, 0.72, 0.68, 0.64],
                    nu = [8.0e-3, 5.0e-3, 2.0e-3, 6.0e-4, 3.0 * mu, -2.0e-5, -4.0e-5, 1.0e-4],
                    rc = [0.0, 2.0e-4, 8.0e-4, 1.0e-3, 0.0, 0.0, 3.0e-4, 0.0],
                    u = [3.0, -2.0, 5.0, 0.0, 1.0, 7.0, -4.0, 2.0],
                    z = [500.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0, 6500.0, 7500.0],
                    Tx = [1.0e-3, -2.0e-4, 5.0e-4, 0.0, 0.0, 3.0e-4, -1.0e-3, 2.0e-4],
                    rdx = [-2.0e-6, 1.0e-6, 0.0, 3.0e-6, 0.0, 2.0e-7, -1.0e-6, 5.0e-7],
                    nux = [2.0e-7, -1.0e-7, 5.0e-8, 3.0e-8, 1.0e-10, 4.0e-8, -6.0e-8, 2.0e-8],
                    rcx = [0.0, 1.0e-8, -2.0e-8, 1.0e-8, 0.0, 0.0, 5.0e-9, 0.0],
                    ux = [1.0e-4, -3.0e-4, 0.0, 2.0e-4, 1.0e-4, -1.0e-4, 0.0, 3.0e-4])
            @test count(<=(0.0), st.nu) == 2 && 0.0 < st.nu[5] < 10.0 * mu
            K = 1500.0
            phys, gp, p, C_vt, R_m, rv = hmp_column(mt, st)
            hmp_call!(hm, phys, gp, K, st, p, rv, C_vt, R_m)
            nf = hm.nf; rc_f = findfirst(==(Scythe.mc_slot(mt.model.grid_params.vars, "rho_c")), hm.slots)
            # the line state at x + h and its reference coefficients
            setprecision(BigFloat, 256)
            @test hmp_rvs(262.0, 612.0) ≈ Scythe.rho_v_sat(262.0, 612.0) rtol = 1.0e-14
            line(i, h) = hmp_coefs(big(st.T[i]) + h * st.Tx[i], big(st.rd[i]) + h * st.rdx[i],
                                   big(st.nu[i]) + h * st.nux[i], big(st.rc[i]) + h * st.rcx[i],
                                   big(st.u[i]) + h * st.ux[i], big(st.z[i]), av, big(mu))
            worst = zeros(4)
            for i in 1:n
                c0 = line(i, big"0.0")
                @test isapprox(Float64(c0.p0), p[i]; rtol = 1.0e-12)
                h = big"1e-15"
                cp = line(i, h); cm = line(i, -h)
                dx(f) = (getfield(cp, f) - getfield(cm, f)) / (2h)
                J = Scythe.dbhyp(rv[i], mu)
                r = st.nu[i] > 0.0 ? 1.0 / J : 0.0
                FE = hm.Fx[i, nf]; Fv = hm.Fx[i, 1]; Fc = hm.Fx[i, rc_f]
                @test Fv == K * st.nux[i] && Fc == K * st.rcx[i]
                PFp = c0.gam * FE + (c0.pnu + c0.prv * r) * Fv + c0.prc * Fc
                Pp = -(dx(:gam) * FE + (dx(:pnu) + dx(:prv) * r) * Fv + dx(:prc) * Fc)
                PFq = c0.qE * FE + (c0.qnu + c0.qrv * r) * Fv + c0.qrc * Fc
                Pq = -(dx(:qE) * FE + (dx(:qnu) + dx(:qrv) * r) * Fv + dx(:qrc) * Fc)
                sc1 = abs(c0.gam * FE) + abs(c0.pnu * Fv) + abs(c0.prv * r * Fv) + abs(c0.prc * Fc)
                sc2 = abs(c0.qE * FE) + abs(c0.qnu * Fv) + abs(c0.qrv * r * Fv) + abs(c0.qrc * Fc)
                e = (abs(hm.PFx[i, 1] - PFp) / sc1, abs(hm.P[i, 1] - Pp) / (sc1 * 1.0e-3),
                     abs(hm.PFx[i, 2] - PFq) / sc2, abs(hm.P[i, 2] - Pq) / (sc2 * 1.0e-3))
                e = Float64.(e)
                worst .= max.(worst, collect(e))
                @test e[1] <= 1.0e-10 && e[3] <= 1.0e-10
                @test e[2] <= 1.0e-10 && e[4] <= 1.0e-10
                # a clipped point (r = 0): the recovered vapor does not move, and p takes only
                # the anchor's consistency term; the general check above is that statement
            end
            @printf("  water partners vs the two-temperature reference: max rel err PF_p %.1e, P_p %.1e, PF_Q %.1e, P_Q %.1e\n",
                    worst...)
            # FIRST derivatives only: any second-derivative layers, the same fill bit for bit
            F0 = copy(hm.Fx); P0 = copy(hm.P); PF0 = copy(hm.PFx)
            phys2, _, _, _, _, _ = hmp_column(mt, st; xx = 1.0e3)
            hmp_call!(hm, phys2, gp, K, st, p, rv, C_vt, R_m)
            @test hm.Fx == F0 && hm.P == P0 && hm.PFx == PF0
        end
    end

    @testset "constant coefficients: δp = R_v T δρ_v to rounding after the patch solve ($lbl)" for (lbl, kw) in
            (("periodic slice", (; periodic = true)), ("walled slice", (;)))
        # Uniform T and ρ_d, the vapor UNtransformed, no wind: every coefficient of the vapor
        # partner is the constant R_v T (PF_p = R_v T F, P_p = 0), so the reconstructed pressure
        # increment is R_v T times the vapor's, to rounding, through the BC fold and the filter.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "cc"; fv = false, ppx = HMW_SMAG,
                extra = Dict{Symbol,Any}(:vapor_transform => :none), kw...)
            hmw_seed!(patch, pts, model, col; kw...)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; hm = mt.hmix; V = model.grid_params.vars
            @test hm.vtr === :none
            T0 = 265.0; rd0 = 0.8; kD = model.grid_params.kDim
            phys = zeros(size(mt.tile.physical))
            rvs = Scythe.mc_slot(V, "rho_v")
            phys[:, rvs, :] .= patch.physical[:, rvs, :]
            ncol = size(phys, 1) ÷ kD
            for c in 1:ncol
                rows = ((c - 1) * kD + 1):(c * kD)
                rv = phys[rows, rvs, 1] .+ hm.nu_vbar[1:kD]
                phys[rows, V["p"], Scythe._HM_X] .= T0 * Scythe.Rv .* phys[rows, rvs, Scythe._HM_X]
                p = T0 .* (rd0 * Scythe.Rd .+ rv .* Scythe.Rv)
                C_vt = Scythe.Cvd .+ rv ./ rd0 .* Scythe.Cvv
                T = fill(T0, kD)
                Scythe._hmix_weak_fill!(hm, phys, mt.tilepoints, first(rows), fill(900.0, kD), 1.0,
                                        T, fill(rd0, kD), p, rv, C_vt, rd0 .+ rv, zeros(kD),
                                        zeros(kD),
                                        Scythe.drho_vsat_dT.(T, p ./ 100.0),
                                        Scythe.drho_vsat_dp.(T, p ./ 100.0), Scythe.L_v.(T), zeros(kD))
            end
            z = zeros(size(mt.tile.spectral))
            Scythe.hmix_weak_apply!(hm, z, model.ts)
            inc = hmw_merge(model, mts, [z])
            dp = inc.physical[:, V["p"], 1]; dv = inc.physical[:, rvs, 1]
            err = maximum(abs.(dp .- (Scythe.Rv * T0) .* dv)) / maximum(abs.(dp))
            @printf("  constant coefficients %-15s max |δp − R_v T δρ_v| / max |δp| = %.1e\n", lbl, err)
            @test maximum(abs.(dp)) > 0.0
            @test err <= 1.0e-12
        end
    end

    @testset "the saturation partials are analytic" begin
        # `_hm_dsat` against centred differences of the driver's own coefficients
        hT = 1.0e-3; hP = 1.0
        worst = 0.0
        for T in 200.0:5.0:320.0, pp in (2.0e3, 3.0e4, 1.0e5)
            ph = pp / 100.0
            fT = (Scythe.drho_vsat_dT(T + hT, ph) - Scythe.drho_vsat_dT(T - hT, ph)) / (2hT)
            fp = (Scythe.drho_vsat_dT(T, ph + hP) - Scythe.drho_vsat_dT(T, ph - hP)) / (200hP)
            gT = (Scythe.drho_vsat_dp(T + hT, ph) - Scythe.drho_vsat_dp(T - hT, ph)) / (2hT)
            a = Scythe._hm_dsat(T, pp)
            worst = max(worst, abs(a[1] / fT - 1), abs(a[2] / fp - 1), abs(a[3] / gT - 1))
            @test a[4] == 0.0
        end
        @printf("  _hm_dsat analytic vs centred differences: max rel diff %.1e\n", worst)
        @test worst <= 1.0e-7
    end
end

# ── Stage 2: the momentum leg (Smagorinsky, density-weighted weak form) ───────────────────────

const HMM_SMAG = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0)
# every vertical rule natural except w's (the RCE's `vertical_scalars = natural`): the density
# is then in u's (and v's) vertical spline space; `hmm_natw` makes w's natural as well (an
# INSTRUMENT: w is Dirichlet at the ground in every model run)
hmm_nat(l, r, y, tb) = (for k in keys(tb); k == "w" || (tb[k] = NaturalBC()); end)
hmm_natw(l, r, y, tb) = (for k in keys(tb); tb[k] = NaturalBC(); end)
# the cylinder's outer wall natural for v as well (ψ is then in v's space; a v-Neumann wall
# takes the wall torque)
hmm_nat_cyl(l, r, y, tb) = (hmm_nat(l, r, y, tb); r["v"] = NaturalBC())
hmm_natw_cyl(l, r, y, tb) = (hmm_natw(l, r, y, tb); r["v"] = NaturalBC())

"A tangential wind on the cylinder (the axisymmetric seed has none): a vortex plus an outer flow."
function hmm_seedv!(patch, pts, model)
    V = model.grid_params.vars
    for g in 1:size(patch.physical, 1)
        x = pts[g, 1]; z = pts[g, end]
        patch.physical[g, V["v"], 1] = 6.0 * (x / 8000.0) * exp(0.5 * (1 - (x / 8000.0)^2)) *
                                       cos(pi * z / FVM_ZTOP) + 1.5 * (x / FVM_SPAN)^3
    end
    spectralTransform!(patch); gridTransform!(patch)
    return nothing
end

"The momentum leg's density at every mish point of the one-tile state `ph`."
hmm_rho(mt, ph, kD) = [Scythe._hm_rho(mt.hmix, ph, g, mod1(g, kD),
                                       ph[g, mt.hmix.ird, 1] + mt.ebudget.rho_dbar[mod1(g, kD)],
                                       Scythe._HM_V) for g in 1:size(ph, 1)]

"The cylinder's ψ (the spline of ρ r in v's space), the fill's formula, at every mish point."
function hmm_psi(mt, ph, pts, kD)
    hm = mt.hmix; h = hm.hx; mub = hm.mubar
    psi = zeros(size(ph, 1))
    for g in eachindex(psi)
        k = mod1(g, kD); cell = div(div(g - 1, kD), mub)
        rd = ph[g, hm.ird, 1] + mt.ebudget.rho_dbar[k]
        rho = Scythe._hm_rho(hm, ph, g, k, rd, Scythe._HM_V)
        rx = Scythe._hm_rho(hm, ph, g, k, rd, Scythe._HM_X)
        g1 = (cell * mub) * kD + k; g3 = (cell * mub + mub - 1) * kD + k
        r3 = (Scythe._hm_rho(hm, ph, g3, k, rd, Scythe._HM_XX) -
              Scythe._hm_rho(hm, ph, g1, k, rd, Scythe._HM_XX)) / (pts[g3, 1] - pts[g1, 1])
        r = pts[g, 1]; t = (r - (hm.x0 + cell * h)) / h
        psi[g] = r * rho + h^2 / 3 * rx - h^4 / 6 * t^2 * (1 - t)^2 * r3
    end
    return psi
end

"The Smagorinsky K of the geometry (`mc_smag_k!`), `Ls = C_s Δx` (or the constant `Kc`), and the dissipation Φ."
function hmm_K_phi(model, ph, pts, rho; Kc = 0.0)
    V = model.grid_params.vars
    Ls = HMM_SMAG[:C_s] * FVM_SPAN / FVM_NCELL
    es = model.equation_set
    K = zeros(size(ph, 1)); Phi = zeros(size(ph, 1))
    for g in eachindex(K)
        ux = ph[g, V["u"], 2]; wx = ph[g, V["w"], 2]
        if es == "moist_compressible_XZ"
            Q = 2ux^2
            P = ux^2 + wx^2
        elseif es == "moist_compressible_axisym"
            r = pts[g, 1]; u = ph[g, V["u"], 1]; v = ph[g, V["v"], 1]; vx = ph[g, V["v"], 2]
            Q = 2 * (ux^2 + (u / r)^2 + 2 * (0.5 * (vx - v / r))^2)
            # the deviatoric stress's dissipation (2026-12-10): D1 = u_r − u/r, D2 = v_r − v/r
            P = (ux - u / r)^2 + (vx - v / r)^2 + wx^2
        else
            uy = ph[g, V["u"], 4]; vx = ph[g, V["v"], 2]; vy = ph[g, V["v"], 4]; wy = ph[g, V["w"], 4]
            Q = 2 * (ux^2 + vy^2 + 2 * (0.5 * (uy + vx))^2)
            # the deviatoric stress's dissipation (2026-12-24): D1 = u_x − v_y, D2 = u_y + v_x
            P = (ux - vy)^2 + (uy + vx)^2 + wx^2 + wy^2
        end
        K[g] = Kc > 0.0 ? Kc : max(Ls^2 * sqrt(Q), HMM_SMAG[:K_min])
        Phi[g] = rho[g] * K[g] * P
    end
    return K, Phi
end

"""
One step of the momentum leg alone (the Smagorinsky scheme, water and heat off) on `kw`'s
geometry with the boundary edit `bc` and filter length `lq`: the reconstructed increment, the
state n, the tile, the mish weights.
"""
function hmm_step(tmp, tag, kw, bc, lq; ntiles = 1, pp = HMM_SMAG, wseed = nothing)
    model, patch, pts, col = fvm_model(tmp, tag; fv = false, ppx = pp, bcmod = bc,
                                       gpkw = (; l_q = Dict("default" => lq)), kw...)
    skw = (; (k => v for (k, v) in pairs(kw) if k in (:periodic, :axisym, :rrr))...)
    hmw_seed!(patch, pts, model, col; skw...)
    haskey(kw, :axisym) && hmm_seedv!(patch, pts, model)
    if wseed !== nothing
        patch.physical[:, model.grid_params.vars["w"], 1] .= [wseed(pts[g, 1], pts[g, end]) for g in axes(pts, 1)]
        spectralTransform!(patch); gridTransform!(patch)
    end
    ph = copy(patch.physical)
    # the splines at the side walls (the slice; before the step, which reuses the patch)
    ev = haskey(kw, :rrr) ? nothing : Springsteel.evaluate_grid_ipoints(patch, [0.0, FVM_SPAN])
    inc, st, mts = hmw_step(model, patch, ntiles)
    return (; inc, ph, mts, model, pts, w = fvm_weights(model, patch), ev,
              kD = model.grid_params.kDim)
end

@testset "weak-form horizontal mixing: the momentum leg (density-weighted, Stage 2)" begin

    @testset "selection; the strong K∇²u and FRIC_KE are off where it runs" begin
        mktempdir() do tmp
            for (kw, nm) in (((;), 2), ((; axisym = true), 3), ((; rrr = true), 3))
                model, patch, pts, col = fvm_model(tmp, "ms"; fv = false, ppx = HMM_SMAG, kw...)
                fvm_seed!(patch, pts, model, col; kw...)
                mts, _ = hmw_tiles(model, patch, 1)
                hm = mts[1].hmix
                @test hm.active && hm.mom && !hm.water && !hm.heat && hm.nm == nm
                @test hm.mtyp == (haskey(kw, :axisym) ? [2, 3, 1] : haskey(kw, :rrr) ? [6, 7, 1] : fill(1, nm))
            end
            # a constant Khdiff takes the same weak leg (Stage CK), the momentum alone with the
            # heat K zeroed; the RLR cylinder takes it too since 2026-12 (the deviatoric stress,
            # test_horizontal_mixing_weak_rlr.jl; it kept the strong form before)
            for (kw, nm) in (((;), 2), ((; axisym = true), 3), ((; rrr = true), 3))
                model, patch, pts, col = fvm_model(tmp, "mc"; fv = false, ppx = HMC_MOM, kw...)
                mts, _ = hmw_tiles(model, patch, 1)
                hm = mts[1].hmix
                @test hm.active && hm.mom && !hm.water && !hm.heat && hm.nm == nm
                @test hm.kmc == HMC_K
                @test hm.mtyp == (haskey(kw, :axisym) ? [2, 3, 1] : haskey(kw, :rrr) ? [6, 7, 1] : fill(1, nm))
            end
            for pp in (HMM_SMAG, HMC_MOM)
                model, patch, pts, col = fvm_model(tmp, "mr"; fv = false, rlr = true, ppx = pp)
                mts, _ = hmw_tiles(model, patch, 1)
                @test mts[1].hmix.active && mts[1].hmix.mom && mts[1].hmix.mtyp == [4, 5, 1]
            end
            # the column tendencies of u, w and E_t: the weak leg on (Smagorinsky or constant) =
            # no horizontal mixing at all, bit for bit (the strong legs run with an exact 0.0)
            ex = Matrix{Float64}[]
            V = Dict{String,Int}()
            for pp in (HMM_SMAG, HMC_MOM, Dict{Symbol,Float64}())
                model, patch, pts, col = fvm_model(tmp, "me"; fv = false, ppx = pp)
                V = model.grid_params.vars
                fvm_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                for c in 1:Springsteel.num_columns(mts[1].tile)
                    Scythe.advance_column(mts[1], c, 1)
                end
                push!(ex, copy(mts[1].expdot_n))
            end
            for nm in ("u", "w", "E_t")
                @test ex[1][:, V[nm]] == ex[3][:, V[nm]]
                @test ex[2][:, V[nm]] == ex[3][:, V[nm]]
            end
        end
    end

    @testset "momentum conserved to rounding, filter off: $lbl ($kl)" for (lbl, kw, bcs) in
            (("periodic slice", (; periodic = true), (hmm_nat, hmm_natw)),
             ("cylinder", (; axisym = true), (hmm_nat_cyl, hmm_natw_cyl)),
             ("periodic box", (; rrr = true, periodic = true, pery = true), (hmm_nat, hmm_natw))),
            (kl, ppm) in (("Smagorinsky", HMM_SMAG), ("constant K", HMC_MOM))
        # Σ_q W ρ φ̇ (the cylinder's v: Σ_q W ψ v̇, the angular momentum) vanishes to rounding
        # where the density is in the component's space: natural vertical rules (u, v; w as an
        # instrument), periodic sides, the cylinder's outer wall natural for v. The filter's
        # residual (l_q 1.75) and w's Dirichlet ground are measured beside it.
        mktempdir() do tmp
            for (bi, bc) in enumerate(bcs), lq in (0.0, 1.75)
                r = hmm_step(tmp, "mc$(bi)", kw, bc, lq; pp = ppm)
                mt = r.mts[1]; hm = mt.hmix; V = r.model.grid_params.vars
                @test hm.mom
                rho = hmm_rho(mt, r.ph, r.kD)
                for (m, s) in enumerate(hm.mslot)
                    hm.mtyp[m] == 2 && continue          # the cylinder's u: no conservation law
                    wgt = hm.mtyp[m] == 3 ? hmm_psi(mt, r.ph, r.pts, r.kD) : rho
                    d = r.inc.physical[:, s, 1]
                    rel = sum(r.w .* wgt .* d) / sum(r.w .* wgt .* abs.(d))
                    nm = first(k for (k, v) in V if v == s)
                    @printf("  momentum %-14s %-11s %-2s l_q %.2f %-14s ∫ρφ̇/∫|ρφ̇| = %+.2e\n", lbl, kl, nm, lq,
                            bi == 1 ? "(w Dirichlet)" : "(w natural)", rel)
                    # not vacuous: the mixing moved this component. (The residual itself may cancel
                    # to exactly 0; an all-zero increment makes `rel` NaN and fails here and below.)
                    @test any(!=(0.0), d)
                    if lq == 0.0 && (s != hm.iw || bi == 2)
                        @test abs(rel) <= 1.0e-13
                    else
                        # the l_q filter's residual (−ε cᵀ Q a: 0.05-2.2e-6 measured), and w
                        # against its Dirichlet ground (1.6-3.1e-7: the vertical projection onto
                        # w's space does not commute with ρ(z))
                        @test abs(rel) <= 1.0e-5
                    end
                end
            end
        end
    end

    @testset "against a Dirichlet wall the non-closure is the wall stress ($kl)" for (kl, ppm, Kc) in
            (("Smagorinsky", HMM_SMAG, 0.0), ("constant K", HMC_MOM, HMC_K))
        # u = 0 on both walls of the slice: Σ W ρ u̇ is the boundary flux Σ_k W_k [ρ K u_x]_0^L
        # (the splines at the walls), to the discretization (converging; 1e-5 at 24 cells offline)
        mktempdir() do tmp
            r = hmm_step(tmp, "mw", (;), hmm_nat, 0.0; pp = ppm)
            mt = r.mts[1]; hm = mt.hmix; V = r.model.grid_params.vars; kD = r.kD
            rho = hmm_rho(mt, r.ph, kD)
            du = r.inc.physical[:, V["u"], 1] ./ r.model.ts
            lhs = sum(r.w .* rho .* du)
            ksb = first(mt.tile.kbasis.data)
            Ls = HMM_SMAG[:C_s] * FVM_SPAN / FVM_NCELL
            tau = 0.0
            for (j, sg) in ((1, -1.0), (2, 1.0)), k in 1:kD
                g = (j - 1) * kD + k
                rw = Scythe._hm_rho(hm, r.ev, g, k, r.ev[g, hm.ird, 1] + mt.ebudget.rho_dbar[k], Scythe._HM_V)
                ux = r.ev[g, V["u"], 2]
                tau += sg * (Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX) * rw *
                       (Kc > 0.0 ? Kc : max(Ls^2 * sqrt(2ux^2), HMM_SMAG[:K_min])) * ux
            end
            rel = (lhs - tau) / sum(r.w .* rho .* abs.(du))
            @printf("  wall stress (%s): Σ W ρ u̇ = %.6e, Σ_k W_k [ρ K u_x]_0^L = %.6e, difference / gross = %.2e\n",
                    kl, lhs, tau, rel)
            @test abs(lhs) > 0.1 * sum(r.w .* rho .* abs.(du))     # a real wall flux
            @test abs(rel) <= 1.0e-3
        end
    end

    @testset "a free-slip wall takes no vertical momentum; a no-slip one does" begin
        # the slice's side walls since 2026-12-24: w Neumann (tangential, stress-free), so the
        # mixing conserves ∫ρw to rounding between walls; with w held (the rule before it) the
        # walls take ρK w_x. (w natural in the vertical: the instrument of the test above.)
        # The seed is one updraft between the walls, w ∝ sin(πx/L): both no-slip walls drag it
        # the same way (the shared seed's slopes are equal at the two walls, and cancel).
        mktempdir() do tmp
            for (lbl, side) in (("free slip", NeumannBC()), ("no slip", DirichletBC()))
                bc(l, r, y, tb) = (hmm_natw(l, r, y, tb); l["w"] = side; r["w"] = side)
                s = hmm_step(tmp, "fs", (;), bc, 0.0; pp = HMC_MOM,
                             wseed = (x, z) -> 2.0 * sin(pi * x / FVM_SPAN) * exp(-((z - 2500.0) / 1200.0)^2))
                mt = s.mts[1]; hm = mt.hmix; iw = s.model.grid_params.vars["w"]; kD = s.kD
                rho = hmm_rho(mt, s.ph, kD); d = s.inc.physical[:, iw, 1] ./ s.model.ts
                lhs = sum(s.w .* rho .* d); gross = sum(s.w .* rho .* abs.(d))
                ksb = first(mt.tile.kbasis.data)
                tau = sum(sg * Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX * HMC_K * s.ev[g, iw, 2] *
                          Scythe._hm_rho(hm, s.ev, g, k, s.ev[g, hm.ird, 1] + mt.ebudget.rho_dbar[k], Scythe._HM_V)
                          for (j, sg) in ((1, -1.0), (2, 1.0)) for k in 1:kD for g in ((j - 1) * kD + k,))
                @printf("  walled slice, w %-9s Σ W ρ ẇ = %+.6e, Σ_k W_k [ρ K w_x]_0^L = %+.6e, Σ W ρ ẇ / gross = %+.2e\n",
                        lbl, lhs, tau, lhs / gross)
                if lbl == "free slip"
                    @test abs(lhs) <= 1.0e-13 * gross
                else
                    @test lhs < -0.1 * gross                      # the walls drag the updraft
                    @test abs(lhs - tau) <= 1.0e-3 * gross        # by the wall stress, as for u above
                end
            end
        end
    end

    @testset "energy: E_t untouched, positive-definite heating, the KE removed is the heat ($lbl, $kl)" for (lbl, kw, bc) in
            (("periodic slice", (; periodic = true), hmm_nat),
             ("cylinder", (; axisym = true), hmm_nat_cyl),
             ("periodic box", (; rrr = true, periodic = true, pery = true), hmm_nat)),
            (kl, ppm, Kc) in (("Smagorinsky", HMM_SMAG, 0.0), ("constant K", HMC_MOM, HMC_K))
        mktempdir() do tmp
            r = hmm_step(tmp, "me", kw, bc, 0.0; pp = ppm)
            mt = r.mts[1]; hm = mt.hmix; V = r.model.grid_params.vars
            @test all(r.inc.physical[:, V["E_t"], 1] .== 0.0)
            @test minimum(hm.P[:, 1]) >= 0.0 && maximum(hm.P[:, 1]) > 0.0
            rho = hmm_rho(mt, r.ph, r.kD)
            K, Phi = hmm_K_phi(r.model, r.ph, r.pts, rho; Kc = Kc)
            # the KE change of the reconstructed update against the dissipation the fill heats with
            dke = sum(r.w .* rho .* sum(r.ph[:, s, 1] .* r.inc.physical[:, s, 1] for s in hm.mslot)) / r.model.ts
            ip = sum(r.w .* Phi)
            # the heating actually given to p (its reconstruction, per unit time) is the
            # value B-sum of P to rounding (the constant is in p's space)
            dp = sum(r.w .* r.inc.physical[:, V["p"], 1]) / r.model.ts
            @printf("  KE %-14s %-11s d/dt Σ W ρ φ·φ = %+.6e, −∫Φ = %+.6e, (KE + ∫Φ)/∫Φ = %+.2e; ∫δp/Δt vs ∫P %+.1e\n",
                    lbl, kl, dke, -ip, (dke + ip) / ip, (dp - sum(r.w .* hm.P[:, 1])) / dp)
            @test abs(dp - sum(r.w .* hm.P[:, 1])) <= 1.0e-12 * abs(dp)
            @test abs((dke + ip) / ip) <= 1.0e-5
            @test dke < 0.0                        # mixing alone never makes kinetic energy
        end
    end

    @testset "one tile and two tiles agree ($lbl, $kl)" for (lbl, kw) in
            (("walled slice", (;)), ("periodic slice", (; periodic = true)), ("cylinder", (; axisym = true))),
            (kl, ppm) in (("Smagorinsky", HMM_SMAG), ("constant K", HMC_MOM))
        mktempdir() do tmp
            r1 = hmm_step(tmp, "t1", kw, nothing, 2.0; ntiles = 1, pp = ppm)
            r2 = hmm_step(tmp, "t2", kw, nothing, 2.0; ntiles = 2, pp = ppm)
            V = r1.model.grid_params.vars
            for nm in (haskey(kw, :axisym) ? ("u", "v", "w", "p", "Q_ss") : ("u", "w", "p", "Q_ss"))
                a = r1.inc.physical[:, V[nm], 1]; b = r2.inc.physical[:, V[nm], 1]
                @test maximum(abs.(a)) > 0.0
                @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
            end
        end
    end

    @testset "the cylinder's u row is the deviatoric stress's: rigid motions are stress-free, constant ρK the vector Laplacian ($kl)" for (kl, ppm) in
            (("Smagorinsky", HMM_SMAG), ("constant K", HMC_MOM))
        # Since 2026-12-10 the axisymmetric radial row is the wavenumber 0 of the RLR deviatoric
        # stress τ = 2ρK D: D1 = u_r − u/r (τ_rr = −τ_λλ = ρK D1), D2 = v_r − v/r, the row
        # ρ u̇ = (1/r)∂r(r τ_rr) + τ_rr/r, the heating ρK(D1² + D2²). Checked on the column fill
        # itself (`_hmix_weak_mom_fill!`) with prescribed value and radial-derivative layers.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "dv"; fv = false, axisym = true, ppx = ppm)
            fvm_seed!(patch, pts, model, col; axisym = true)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; hm = mt.hmix; V = model.grid_params.vars; kD = model.grid_params.kDim
            @test hm.kind == 2 && hm.mtyp == [2, 3, 1]
            iu = V["u"]; iv = V["v"]; iw = V["w"]
            ncol = div(size(pts, 1), kD)
            Ksm(c) = [60.0 + 30.0 * sin(0.7 * c + 0.3 * k) for k in 1:kD]   # a variable K_smag
            Kof(c) = hm.kmc > 0.0 ? fill(hm.kmc, kD) : Ksm(c)
            function fill_all!(ph)
                for c in 1:ncol
                    rows = ((c - 1) * kD + 1):(c * kD)
                    rd = ph[rows, hm.ird, 1] .+ mt.ebudget.rho_dbar
                    Scythe._hmix_weak_mom_fill!(hm, ph, pts, first(rows), Ksm(c), fill(280.0, kD), rd,
                                                ph[rows, hm.irv, 1] .+ hm.nu_vbar, fill(718.0, kD), rd,
                                                zeros(kD), zeros(kD), zeros(kD), zeros(kD))
                end
            end
            # (1) RIGID ROTATION v = Ω r and ISOTROPIC EXPANSION u = c r (w at rest): no stress,
            # no heating, on the seeded (variable) density and a variable K
            ph = copy(mt.tile.physical)
            Om = 2.0e-3; cx = 1.0e-3
            for g in axes(ph, 1)
                r = pts[g, 1]
                ph[g, iu, 1] = cx * r; ph[g, iu, 2] = cx
                ph[g, iv, 1] = Om * r; ph[g, iv, 2] = Om
                ph[g, iw, 1] = 0.0; ph[g, iw, 2] = 0.0
            end
            fill_all!(ph)
            sc = maximum(abs, vcat((Kof(c) for c in 1:ncol)...)) * max(cx, Om)
            mu = findfirst(==(iu), hm.mslot); mv = findfirst(==(iv), hm.mslot)
            worst = maximum(maximum(abs.(A[:, m])) for A in (hm.MFx, hm.MV), m in (mu, mv)) / sc
            # the heating against the scale it would have at an O(1) strain
            ph_scale = maximum(mt.ebudget.rho_dbar) * sc * max(cx, Om)
            @printf("  cylinder (%s): rigid rotation + isotropic expansion, max |flux| / K Ω = %.1e, max |P| / ρKΩ² = %.1e\n",
                    kl, worst, maximum(abs.(hm.P)) / ph_scale)
            @test worst <= 1.0e-13
            @test maximum(abs.(hm.P)) <= 1.0e-13 * ph_scale
            # (2) CONSTANT ρ AND K: the row is the strong vector Laplacian's r-component,
            # K(u_rr + u_r/r − u/r²), through the same B-sums. u = r (L − r)² has D1(L) = 0 and
            # r D1 → 0 at the axis (no boundary term), and every integrand is a degree-5
            # polynomial per cell (exact for the 3-point Gauss rule): equal to rounding.
            L = FVM_SPAN; K0 = 150.0
            ph = copy(mt.tile.physical)
            for g in axes(ph, 1)
                r = pts[g, 1]
                ph[g, iu, 1] = r * (L - r)^2; ph[g, iu, 2] = (L - r) * (L - 3r)
                ph[g, hm.ird, 2] = 0.0; ph[g, hm.ird, 3] = 0.0
                for s in hm.rslots
                    ph[g, s, 2] = 0.0; ph[g, s, 3] = 0.0
                end
            end
            for c in 1:ncol
                rows = ((c - 1) * kD + 1):(c * kD)
                rd = ph[rows, hm.ird, 1] .+ mt.ebudget.rho_dbar
                Scythe._hmix_weak_mom_fill!(hm, ph, pts, first(rows), fill(K0, kD), fill(280.0, kD), rd,
                                            ph[rows, hm.irv, 1] .+ hm.nu_vbar, fill(718.0, kD), rd,
                                            zeros(kD), zeros(kD), zeros(kD), zeros(kD))
            end
            Kc = hm.kmc > 0.0 ? hm.kmc : K0
            weak = zeros(size(mt.tile.spectral)); strong = zeros(size(mt.tile.spectral))
            Scythe._hm_bsum!(weak, iu, hm.MFx, mu, -1.0, hm.Sk, hm.Sj, hm.Sid, hm)
            Scythe._hm_bsum!(weak, iu, hm.MV, mu, 1.0, hm.Sk, hm.Sj, hm.Si, hm)
            S = zeros(size(ph, 1), 1)
            for g in axes(ph, 1)
                r = pts[g, 1]
                u = r * (L - r)^2; ur = (L - r) * (L - 3r); urr = 6r - 4L
                S[g, 1] = Kc * ((urr + ur / r) - u / r^2)
            end
            Scythe._hm_bsum!(strong, iu, S, 1, 1.0, hm.Sk, hm.Sj, hm.Si, hm)
            d = maximum(abs.(weak[:, iu] .- strong[:, iu])) / maximum(abs.(strong[:, iu]))
            @printf("  cylinder (%s): constant ρK, weak u row vs the strong vector Laplacian %.1e\n", kl, d)
            @test d <= 1.0e-12
            hm.ready = false
        end
    end

    @testset "the guard counts the momentum leg; allocations" begin
        mktempdir() do tmp
            big = merge(HMM_SMAG, Dict{Symbol,Float64}(:Ls => 2.0e5))
            model, patch, pts, col = fvm_model(tmp, "mg"; fv = false, ppx = big)
            fvm_seed!(patch, pts, model, col)
            err = try
                hmw_step(model, patch, 1); nothing
            catch e
                e
            end
            @test err isa ErrorException && occursin("UNSTABLE", sprint(showerror, err))
            # THE CYLINDER'S MOMENTUM FACTOR (2026-12-10): the deviatoric u row and the
            # angular-momentum v row have a larger filter-off spectral radius than the scalar's
            # (measured Λ Δr² 15.9 and 15.3 against 10.7 on this 8-cell axis patch; the
            # vector-Laplacian u row the set carried before was 15.9 here, 29.8 on 15+ cells),
            # so the guard counts K × mfac; the slice and the box keep 1.0; the Chebyshev
            # vertical shares the spline cylinder's radial basis and so its factor
            mf = Dict{String,Float64}()
            for (lbl, kw) in (("slice", (;)), ("cylinder", (; axisym = true)), ("box", (; rrr = true)),
                              ("Chebyshev cylinder", (; axisym = true, cheb = true)))
                model, patch, pts, col = fvm_model(tmp, "mf"; fv = false, ppx = HMC_MOM, kw...)
                mts, _ = hmw_tiles(model, patch, 1)
                mf[lbl] = mts[1].hmix.mfac
                @printf("  momentum guard factor %-18s mfac = %.4f\n", lbl, mf[lbl])
            end
            @test mf["slice"] == 1.0
            # measured on the box since 2026-12-24 (`_hm_box_lambda_mom`): between walls the
            # Dirichlet component's spectral radius (1.49 on this 8 x 3 box; it was assumed 1)
            @test 1.45 <= mf["box"] <= 1.55
            @test 1.4 <= mf["cylinder"] <= 1.6
            @test mf["Chebyshev cylinder"] ≈ mf["cylinder"] rtol = 1.0e-12
            model, patch, pts, col = fvm_model(tmp, "mk"; fv = false, axisym = true, ppx = HMC_MOM)
            mts, _ = hmw_tiles(model, patch, 1)
            hm = mts[1].hmix
            for (fac, bad) in ((1.05, true), (0.95, false))
                KB = fac * Scythe.HMIX_EULER_LIMIT / (model.ts * hm.kdx2 * hm.mfac)
                m2, p2, pts2, col2 = fvm_model(tmp, "mk2"; fv = false, axisym = true,
                                               ppx = Dict{Symbol,Float64}(:Khdiff => KB, :Khdiff_heat => 0.0))
                fvm_seed!(p2, pts2, m2, col2; axisym = true)
                err = try
                    hmw_step(m2, p2, 1); nothing
                catch e
                    e
                end
                @test bad ? (err isa ErrorException && occursin("UNSTABLE", sprint(showerror, err))) :
                            err === nothing
            end
            for kw in ((;), (; axisym = true), (; rrr = true)), ppm in (HMM_SMAG, HMC_ALL)
                model, patch, pts, col = fvm_model(tmp, "ma"; fv = false, ppx = ppm, kw...)
                fvm_seed!(patch, pts, model, col; kw...)
                mts, _ = hmw_tiles(model, patch, 1)
                mt = mts[1]; kD = model.grid_params.kDim
                Scythe.advance_column(mt, 1, 4)
                es = model.equation_set
                f = es == "moist_compressible_XZ" ? Scythe.moist_compressible_XZ :
                    es == "moist_compressible_axisym" ? Scythe.moist_compressible_axisym :
                    Scythe.moist_compressible_RRR
                a1 = @allocations(f(mt, 1, kD, 4))
                z = zeros(size(mt.tile.spectral))
                Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
                a2 = hmh_apply_allocs(mt.hmix, z, model.ts)
                @test mt.hmix.mom
                @printf("  momentum leg %s (%s): column allocations %d, apply %d\n", es,
                        ppm === HMM_SMAG ? "Smagorinsky" : "constant K, all legs", a1, a2)
                @test a1 == 0 && a2 == 0
            end
        end
    end
end

# ── The box's deviatoric stress (2026-12-24) ─────────────────────────────────────────────────

const HMB_L = 24.0e3
"""
A periodic (or walled) box of `n × n` cells over [0, HMB_L]², 4 cells deep (too coarse a column for
the discrete hydrostatic reference, which these fills do not use), filter off.
"""
hmb_box(tmp, n; pp = HMC_MOM, periodic = true, extra = Dict{Symbol,Any}(), lj = HMB_L, nj = n,
        bcmod = nothing) =
    fvm_model(tmp, "hb"; fv = false, rrr = true, periodic, pery = periodic, ppx = pp, bcmod,
              extra = merge(Dict{Symbol,Any}(:hydrostatic_reference => false), extra),
              ncell_j = nj, gpkw = (; l_q = Dict("default" => 0.0), num_cells_i = n, jMax = lj,
                                    num_cells_k = 4))

"The reference part of the momentum leg's density, ρ̄_d + Σ α_k ν̄_k, per level."
hmb_rbar(mt, kD) = mt.ebudget.rho_dbar .+ [Scythe._hm_rho_ref(mt.hmix, k, 0.0) for k in 1:kD]

"""
The momentum fill on prescribed value/derivative layers: `st(x, y)` returns `(; u, ux, uy, v, vx,
vy, rho, rhox, rhoy, K)`, `rho` the density's perturbation as a FRACTION of the reference, so the
total is ρ̄(z)(1 + rho(x, y)) and the exact tendency has no z structure for the coarse column to miss.
Returns the reconstructed (patch-solved) tendencies per unit time and the tile.
"""
function hmb_fill(model, patch, pts, st)
    patch.physical .= 0.0
    spectralTransform!(patch); gridTransform!(patch)
    mts, _ = hmw_tiles(model, patch, 1)
    mt = mts[1]; hm = mt.hmix; V = model.grid_params.vars; kD = model.grid_params.kDim
    ph = zeros(size(mt.tile.physical)); K = zeros(size(ph, 1))
    rb = hmb_rbar(mt, kD)
    for g in axes(ph, 1)
        s = st(pts[g, 1], pts[g, 2]); b = rb[mod1(g, kD)]
        for (nm, f) in (("u", (s.u, s.ux, s.uy)), ("v", (s.v, s.vx, s.vy)), ("rho_d", (b * s.rho, b * s.rhox, b * s.rhoy)))
            ph[g, V[nm], 1] = f[1]; ph[g, V[nm], 2] = f[2]; ph[g, V[nm], 4] = f[3]
        end
        K[g] = s.K
    end
    for c in 1:div(size(ph, 1), kD)
        rows = ((c - 1) * kD + 1):(c * kD)
        rd = ph[rows, hm.ird, 1] .+ mt.ebudget.rho_dbar
        Scythe._hmix_weak_mom_fill!(hm, ph, pts, first(rows), K[rows], fill(280.0, kD), rd,
                                    copy(hm.nu_vbar), fill(718.0, kD), rd,
                                    zeros(kD), zeros(kD), zeros(kD), zeros(kD))
    end
    z = zeros(size(mt.tile.spectral))
    Scythe.hmix_weak_apply!(hm, z, 1.0)
    return hmw_merge(model, mts, [z]), mt
end

@testset "weak-form horizontal mixing: the box's deviatoric stress" begin
    # every case prescribes K through the Smagorinsky channel (`Kc`)
    smag = HMM_SMAG
    a = 2pi / HMB_L

    @testset "translation, rigid rotation and isotropic expansion are stress-free; the Laplacian form is not" begin
        mktempdir() do tmp
            Om = 2.0e-3; cx = 1.0e-3
            st(x, y) = (; u = 7.0 - Om * y + cx * x, ux = cx, uy = -Om, v = -3.0 + Om * x + cx * y, vx = Om, vy = cx,
                        rho = 0.05 * sin(a * x), rhox = 0.05a * cos(a * x), rhoy = 0.03, K = 80.0 + 30.0 * sin(a * y))
            for (form, zero_) in ((:deviatoric, true), (:laplacian, false))
                model, patch, pts, col = hmb_box(tmp, 6; pp = smag,
                                                 extra = Dict{Symbol,Any}(:rrr_momentum_mixing => form))
                _, mt = hmb_fill(model, patch, pts, st)
                hm = mt.hmix
                sc = 110.0 * Om
                f = maximum(maximum(abs, A[:, 1:2]) for A in (hm.MFx, hm.MFy, hm.MV)) / sc
                h = maximum(abs, hm.P) / (1.2 * sc * Om)
                @printf("  box %-10s rigid motion + expansion: |flux|/KΩ %.1e, |heating| %.1e\n", form, f, h)
                @test zero_ ? (f <= 1.0e-13 && h <= 1.0e-13) : (f > 0.1 && h > 0.1)
            end
            m2, p2, pts2, _ = hmb_box(tmp, 6; extra = Dict{Symbol,Any}(:rrr_momentum_mixing => :lapl))
            @test_throws ErrorException hmw_tiles(m2, p2, 1)
        end
    end

    @testset "pure strain and pure shear: the analytic tendency, fourth order ($lbl)" for lbl in ("strain", "shear")
        mktempdir() do tmp
            K(x, y) = 100.0 * (1.0 + 0.4 * sin(a * x) * cos(a * y))
            Kx(x, y) = 40.0a * cos(a * x) * cos(a * y); Ky(x, y) = -40.0a * sin(a * x) * sin(a * y)
            R(x, y) = 0.05 * cos(a * x + 0.3) * sin(a * y)
            Rx(x, y) = -0.05a * sin(a * x + 0.3) * sin(a * y); Ry(x, y) = 0.05a * cos(a * x + 0.3) * cos(a * y)
            st(x, y) = lbl == "strain" ?
                (; u = 5sin(a * x), ux = 5a * cos(a * x), uy = 0.0, v = -4sin(a * y), vx = 0.0, vy = -4a * cos(a * y),
                 rho = R(x, y), rhox = Rx(x, y), rhoy = Ry(x, y), K = K(x, y)) :
                (; u = 5sin(a * y), ux = 0.0, uy = 5a * cos(a * y), v = 4cos(a * x), vx = -4a * sin(a * x), vy = 0.0,
                 rho = R(x, y), rhox = Rx(x, y), rhoy = Ry(x, y), K = K(x, y))
            # ρ u̇ = ∂x(ρK D1) + ∂y(ρK D2), ρ v̇ = ∂x(ρK D2) − ∂y(ρK D1)
            function exact(x, y)
                s = st(x, y); r = 1.0 + s.rho
                D1 = s.ux - s.vy; D2 = s.uy + s.vx
                D1x, D1y, D2x, D2y = lbl == "strain" ? (-5a^2 * sin(a * x), -4a^2 * sin(a * y), 0.0, 0.0) :
                                     (0.0, 0.0, -4a^2 * cos(a * x), -5a^2 * sin(a * y))
                px = (s.rhox * s.K + r * Kx(x, y)) / r; py = (s.rhoy * s.K + r * Ky(x, y)) / r
                (px * D1 + s.K * D1x + py * D2 + s.K * D2y, px * D2 + s.K * D2x - py * D1 - s.K * D1y)
            end
            err = Float64[]
            for n in (6, 12, 24)
                model, patch, pts, col = hmb_box(tmp, n; pp = smag)
                inc, mt = hmb_fill(model, patch, pts, st)
                V = model.grid_params.vars; kD = model.grid_params.kDim
                e = 0.0; sc = 0.0; k = 5                 # one level: the tendency has no z structure
                for g in k:kD:size(pts, 1)
                    du, dv = exact(pts[g, 1], pts[g, 2])
                    e += (inc.physical[g, V["u"], 1] - du)^2 + (inc.physical[g, V["v"], 1] - dv)^2
                    sc += du^2 + dv^2
                end
                push!(err, sqrt(e / sc))
            end
            o = log2.(err[1:2] ./ err[2:3])
            @printf("  box pure %s: relative L2 error %s, order %s\n", lbl, string(round.(err; sigdigits = 3)), string(round.(o; digits = 2)))
            @test err[3] <= 1.0e-3 && o[2] >= 3.5
        end
    end

    @testset "a y-uniform box is the slice" begin
        mktempdir() do tmp
            lq = (; l_q = Dict("default" => 1.75))
            for per in (true, false), pp in (HMM_SMAG, HMC_MOM)
                ms, ps, ptss, c1 = fvm_model(tmp, "ys"; fv = false, ppx = pp, periodic = per, gpkw = lq)
                hmw_seed!(ps, ptss, ms, c1; periodic = per)
                is, _, _ = hmw_step(ms, ps, 1)
                # square cells, so the two length scales are one (Δ = √(Δx Δy) = Δx)
                mb, pb, ptsb, c2 = fvm_model(tmp, "yb"; fv = false, rrr = true, ppx = pp, periodic = per, gpkw = lq,
                                             pery = true)
                hmw_seed!(pb, ptsb, mb, c2; periodic = per, rrr = true, vamp = 0.0, ymod = y -> 1.0)
                ib, _, _ = hmw_step(mb, pb, 1)
                kD = ms.grid_params.kDim; nj = 3 * FVM_NCELL_J
                for nm in ("u", "w", "p", "Q_ss")
                    A = is.physical[:, ms.grid_params.vars[nm], 1]; B = ib.physical[:, mb.grid_params.vars[nm], 1]
                    d = maximum(abs(B[((i - 1) * nj + j - 1) * kD + k] - A[(i - 1) * kD + k])
                                for i in 1:div(length(A), kD), j in 1:nj, k in 1:kD) / maximum(abs, A)
                    @test d <= 1.0e-11
                end
                @test maximum(abs, ib.physical[:, mb.grid_params.vars["v"], 1]) <= 1.0e-12 * maximum(abs, ib.physical[:, mb.grid_params.vars["u"], 1])
            end
        end
    end

    @testset "a vortex centred in the box: the axisymmetric grid's tendencies, to truncation" begin
        mktempdir() do tmp
            s0 = 2.5e3
            # u_r = c r e, v_λ = Ω r e, e = exp(−(r/s0)²/2); ρ' and K of the radius alone
            c0 = -1.0e-3; Om = 4.0e-3
            E(r) = exp(-0.5 * (r / s0)^2)
            Kr(r) = 60.0 + 80.0 * E(r); Rr(r) = -0.04 * E(r); Rrr(r) = 0.04 * r / s0^2 * E(r)
            # the axisymmetric reference: the same fill on a fine radius
            ma, pa, ptsa, _ = fvm_model(tmp, "va"; fv = false, axisym = true, ppx = HMM_SMAG,
                                        extra = Dict{Symbol,Any}(:hydrostatic_reference => false),
                                        gpkw = (; l_q = Dict("default" => 0.0), num_cells_i = 96, num_cells_k = 4))
            pa.physical .= 0.0; spectralTransform!(pa); gridTransform!(pa)
            mts, _ = hmw_tiles(ma, pa, 1); mt = mts[1]; hm = mt.hmix
            V = ma.grid_params.vars; kD = ma.grid_params.kDim
            ph = zeros(size(mt.tile.physical)); rb = hmb_rbar(mt, kD)
            for g in axes(ph, 1)
                r = ptsa[g, 1]; e = E(r); d = e * (1 - (r / s0)^2); b = rb[mod1(g, kD)]
                ph[g, V["u"], 1] = c0 * r * e; ph[g, V["u"], 2] = c0 * d
                ph[g, V["v"], 1] = Om * r * e; ph[g, V["v"], 2] = Om * d
                ph[g, V["rho_d"], 1] = b * Rr(r); ph[g, V["rho_d"], 2] = b * Rrr(r)
                ph[g, V["rho_d"], 3] = b * 0.04 / s0^2 * d
            end
            for c in 1:div(size(ph, 1), kD)
                rows = ((c - 1) * kD + 1):(c * kD)
                rd = ph[rows, hm.ird, 1] .+ mt.ebudget.rho_dbar
                Scythe._hmix_weak_mom_fill!(hm, ph, ptsa, first(rows), fill(Kr(ptsa[first(rows), 1]), kD), fill(280.0, kD),
                                            rd, copy(hm.nu_vbar), fill(718.0, kD), rd, zeros(kD), zeros(kD), zeros(kD), zeros(kD))
            end
            z = zeros(size(mt.tile.spectral)); Scythe.hmix_weak_apply!(hm, z, 1.0)
            ia = hmw_merge(ma, mts, [z])
            err = Float64[]; old = Float64[]
            for n in (8, 16, 32), form in (n == 32 ? (:deviatoric, :laplacian) : (:deviatoric,))
                mb, pb, ptsb, _ = hmb_box(tmp, n; pp = HMM_SMAG, extra = Dict{Symbol,Any}(:rrr_momentum_mixing => form))
                function st(xx, yy)
                    x = xx - HMB_L / 2; y = yy - HMB_L / 2; r = hypot(x, y); e = E(r); q = -e / s0^2
                    (; u = (c0 * x - Om * y) * e, ux = c0 * e + (c0 * x - Om * y) * x * q, uy = -Om * e + (c0 * x - Om * y) * y * q,
                     v = (c0 * y + Om * x) * e, vx = Om * e + (c0 * y + Om * x) * x * q, vy = c0 * e + (c0 * y + Om * x) * y * q,
                     rho = Rr(r), rhox = 0.04 * x / s0^2 * e, rhoy = 0.04 * y / s0^2 * e, K = Kr(r))
                end
                ib, _ = hmb_fill(mb, pb, ptsb, st)
                Vb = mb.grid_params.vars; k = 5
                gs = [g for g in k:kD:size(ptsb, 1) if hypot(ptsb[g, 1] - HMB_L / 2, ptsb[g, 2] - HMB_L / 2) < 9.0e3]
                rs = [hypot(ptsb[g, 1] - HMB_L / 2, ptsb[g, 2] - HMB_L / 2) for g in gs]
                ra = ptsa[k:kD:end, 1]
                # the reference between its (fine) mish radii: local cubic interpolation
                lag(f, r) = begin
                    i = clamp(searchsortedlast(ra, r) - 1, 1, length(ra) - 3)
                    sum(f[i + m] * prod((r - ra[i + q]) / (ra[i + m] - ra[i + q]) for q in 0:3 if q != m) for m in 0:3)
                end
                fu = ia.physical[k:kD:end, V["u"], 1]; fv = ia.physical[k:kD:end, V["v"], 1]
                e = 0.0; sc = 0.0
                for (g, r) in zip(gs, rs)
                    cs = (ptsb[g, 1] - HMB_L / 2) / r; sn = (ptsb[g, 2] - HMB_L / 2) / r
                    du = ib.physical[g, Vb["u"], 1]; dv = ib.physical[g, Vb["v"], 1]
                    ar = lag(fu, r); at = lag(fv, r)
                    e += (cs * du + sn * dv - ar)^2 + (cs * dv - sn * du - at)^2; sc += ar^2 + at^2
                end
                push!(form === :deviatoric ? err : old, sqrt(e / sc))
            end
            o = log2.(err[1:2] ./ err[2:3])
            @printf("  box vortex vs the axisymmetric grid: relative L2 %s, order %s; the Laplacian form at 32 cells %.3g\n",
                    string(round.(err; sigdigits = 3)), string(round.(o; digits = 2)), old[1])
            @test err[3] <= 2.0e-3 && o[1] >= 3.0
            @test old[1] >= 20 * err[3]
        end
    end

    @testset "constant ρ and K: the Laplacian form's momentum increments, to rounding" begin
        mktempdir() do tmp
            incs = Dict{Symbol,Any}()
            for form in (:deviatoric, :laplacian)
                model, patch, pts, col = hmb_box(tmp, 8; extra = Dict{Symbol,Any}(:rrr_momentum_mixing => form))
                V = model.grid_params.vars
                patch.physical .= 0.0
                for g in axes(pts, 1)          # DIVERGENT as well as rotational
                    x = pts[g, 1]; y = pts[g, 2]
                    patch.physical[g, V["u"], 1] = 5sin(a * x + 0.2) * cos(2a * y) + sin(a * y)
                    patch.physical[g, V["v"], 1] = 4cos(a * x) * sin(a * y + 0.5)
                end
                spectralTransform!(patch); gridTransform!(patch)
                incs[form] = hmw_step(model, patch, 1)[1].physical[:, [V["u"], V["v"]], 1]
            end
            d = maximum(abs, incs[:deviatoric] .- incs[:laplacian]) / maximum(abs, incs[:laplacian])
            @printf("  box constant ρK: deviatoric vs Laplacian momentum increments %.1e\n", d)
            @test d <= 1.0e-12
        end
    end

    @testset "the length scale √(Δx Δy); the guard's measured factor" begin
        mktempdir() do tmp
            m, _, _, _ = hmb_box(tmp, 6; pp = smag, lj = 12.0e3, nj = 12)       # Δx 4 km, Δy 1 km
            @test Scythe.smagorinsky_length(m) ≈ 0.2 * 2000.0
            m, _, _, _ = hmb_box(tmp, 6; pp = smag, lj = 12.0e3, nj = 12, extra = Dict{Symbol,Any}(:rrr_momentum_mixing => :laplacian))
            @test Scythe.smagorinsky_length(m) == 0.2 * 4000.0
            m, _, _, _ = hmb_box(tmp, 6; pp = smag)
            @test Scythe.smagorinsky_length(m) == 0.2 * 4000.0                     # square cells: Δx exactly
            # Λ_m by power iteration against the dense operator, on periodic, free-slip and
            # u-, v-natural faces
            nat(l, r, y, tb) = (for d in (l, r, y), v in ("u", "v"); d[v] = NaturalBC(); end)
            for (lbl, per, bc) in (("periodic", true, nothing), ("free slip", false, nothing), ("natural u, v", false, nat))
                m, p, pts, _ = hmb_box(tmp, 5; periodic = per, bcmod = bc)
                mts, _ = hmw_tiles(m, p, 1); hm = mts[1].hmix; t = mts[1].tile
                iu = hm.iu; iv = hm.iv
                lm = Scythe._hm_box_lambda_mom(t, iu, iv, hm.Si, hm.Sid, hm.Sj, hm.Sjd)
                ls = Scythe._hm_box_lambda(t, m.grid_params.vars["E_t"], hm.Sid, hm.Sjd)
                Eui, Dui = Scythe._hm_line_solve(t.ibasis.data[1, 1, iu]); Euj, Duj = Scythe._hm_line_solve(t.jbasis.data[1, 1, iu])
                Evi, Dvi = Scythe._hm_line_solve(t.ibasis.data[1, 1, iv]); Evj, Dvj = Scythe._hm_line_solve(t.jbasis.data[1, 1, iv])
                A1 = [kron(Euj, Dui) -kron(Dvj, Evi)]; A2 = [kron(Duj, Eui) kron(Evj, Dvi)]
                Bx = kron(Matrix(hm.Sj), Matrix(hm.Sid)); By = kron(Matrix(hm.Sjd), Matrix(hm.Si))
                dense = maximum(abs, Scythe.eigvals([Bx * A1 + By * A2; Bx * A2 - By * A1]))
                @printf("  box Λ_m/Λ %-13s power %.6f, dense %.6f; mfac %.6f; Λ/Σ1/Δ² %.4f\n", lbl, lm / ls, dense / ls, hm.mfac, ls / hm.kdx2)
                @test lm ≈ dense rtol = 1.0e-3
                @test hm.mfac == max(lm / ls, 1.0)
                per && @test hm.mfac <= 1.0 + 1.0e-9
                # between free-slip walls: the larger component Laplacian (the cross term is a
                # null Lagrangian), Λ_u = Λ_x(Dirichlet) + Λ_y(Neumann)
                if bc === nothing
                    lu = Scythe._hm_line_lambda(t.ibasis.data[1, 1, iu], hm.Sid) + Scythe._hm_line_lambda(t.jbasis.data[1, 1, iu], hm.Sjd)
                    lv = Scythe._hm_line_lambda(t.ibasis.data[1, 1, iv], hm.Sid) + Scythe._hm_line_lambda(t.jbasis.data[1, 1, iv], hm.Sjd)
                    @test dense ≈ max(lu, lv) rtol = 1.0e-10
                end
            end
        end
    end
end

# ── The Chebyshev vertical (the RZ grid; Stage R3, 2026-12) ─────────────────────────────────

"The seed's keywords of a Chebyshev case (the seeds know only the geometry, not the vertical)."
hmz_skw(kw) = haskey(kw, :axisym) ? (; axisym = true) : (;)

const HMZ_CASES = (("Chebyshev walled slice", (; cheb = true)),
                   ("Chebyshev cylinder", (; cheb = true, axisym = true)))

@testset "weak-form horizontal mixing on a Chebyshev vertical (RZ)" begin

    @testset "selection; the vertical projection is Springsteel's own Chebyshev transform" begin
        mktempdir() do tmp
            for (lbl, kw) in HMZ_CASES
                model, patch, pts, col = fvm_model(tmp, "zs"; fv = false, ppx = HMH_BOTH, kw...)
                fvm_seed!(patch, pts, model, col; hmz_skw(kw)...)
                mts, _ = hmw_tiles(model, patch, 1)
                hm = mts[1].hmix
                @test mts[1].tile isa Springsteel.RZ_Grid
                @test hm.active && hm.water && hm.heat && hm.mom
                @test hm.kind == (haskey(kw, :axisym) ? 2 : 1)
                kc = mts[1].tile.kbasis.data[1]
                u = cos.(range(0.0, 3.0; length = length(kc.mishPoints))) .+ 0.1
                @test hm.Sk * u ≈ Springsteel.Chebyshev.CBtransform(kc, u) rtol = 1.0e-13
            end
        end
    end

    @testset "mass and E_t conserved to rounding: $lbl ($kl)" for (lbl, kw) in HMZ_CASES,
            (kl, pp) in (("Smagorinsky", HMH_BOTH), ("constant K", HMC_BOTH))
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "zc"; fv = false, ppx = pp, kw...)
            hmh_seed!(patch, pts, model, col; hmz_skw(kw)...)
            inc, _, mts = hmw_step(model, patch, 1)
            w = fvm_weights(model, patch)
            V = model.grid_params.vars
            for nm in ("rho_v", "rho_c", "rho_r", "E_t")
                D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                @test sum(w .* abs.(D)) > 0.0
                r = hmw_rel(w, D)
                @printf("  %-24s %-11s %-6s ∫Δ/∫|Δ| = %+.2e\n", lbl, kl, nm, r)
                @test abs(r) <= 1.0e-13
            end
            @test all(inc.physical[:, V["rho_d"], 1] .== 0.0)
        end
    end

    @testset "momentum: E_t untouched, positive heating; the density-weighted sums to the filter ($lbl)" for (lbl, kw) in HMZ_CASES
        # Σ W ρ φ̇ is conserved only to the vertical filter on a Chebyshev column (its
        # telescoping needs the transform to interpolate; `_hm_cheb_bmatrix`) and the vertical
        # BC correction: measured, w 5e-6 (slice) and 4e-7 (cylinder).
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "zm"; fv = false, ppx = HMM_SMAG, kw...)
            hmw_seed!(patch, pts, model, col; hmz_skw(kw)...)
            haskey(kw, :axisym) && hmm_seedv!(patch, pts, model)
            ph = copy(patch.physical)
            inc, _, mts = hmw_step(model, patch, 1)
            mt = mts[1]; hm = mt.hmix; V = model.grid_params.vars
            @test all(inc.physical[:, V["E_t"], 1] .== 0.0)
            @test minimum(hm.P[:, 1]) >= 0.0 && maximum(hm.P[:, 1]) > 0.0
            w = fvm_weights(model, patch)
            rho = hmm_rho(mt, ph, model.grid_params.kDim)
            for (m, s) in enumerate(hm.mslot)
                hm.mtyp[m] == 2 && continue
                wgt = hm.mtyp[m] == 3 ? hmm_psi(mt, ph, pts, model.grid_params.kDim) : rho
                d = inc.physical[:, s, 1]
                rel = sum(w .* wgt .* d) / sum(w .* wgt .* abs.(d))
                nm = first(k for (k, v) in V if v == s)
                @printf("  %-24s momentum %-2s: ∫wφ̇/∫|wφ̇| = %+.2e\n", lbl, nm, rel)
                # u (Dirichlet side walls) and the cylinder's v (Neumann outer wall) carry the
                # wall stress / torque; w (Neumann walls) is the instrument here
                nm == "w" && @test abs(rel) <= 1.0e-4
            end
        end
    end

    @testset "one tile and two tiles agree; resting base zero; allocations" begin
        mktempdir() do tmp
            for (lbl, kw) in HMZ_CASES
                function fresh(tag)
                    model, patch, pts, col = fvm_model(tmp, tag; fv = false, ppx = HMH_BOTH, kw...)
                    hmh_seed!(patch, pts, model, col; hmz_skw(kw)...)
                    return model, patch
                end
                model, patch = fresh("z1"); inc1, _, _ = hmw_step(model, patch, 1)
                model, patch = fresh("z2"); inc2, _, _ = hmw_step(model, patch, 2)
                V = model.grid_params.vars
                for nm in ("rho_v", "E_t", "p", "Q_ss", "u", "w")
                    s = Scythe.mc_slot(V, nm)
                    a = inc1.physical[:, s, 1]; b = inc2.physical[:, s, 1]
                    @test maximum(abs.(a)) > 0.0
                    @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
                end
                model, patch, pts, col = fvm_model(tmp, "zr"; fv = false, ppx = HMH_BOTH, kw...)
                patch.physical .= 0.0
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, _ = hmw_step(model, patch, 1)
                @test all(inc.physical[:, :, 1] .== 0.0)
                model, patch, pts, col = fvm_model(tmp, "za"; fv = false, ppx = HMH_BOTH, kw...)
                hmh_seed!(patch, pts, model, col; hmz_skw(kw)...)
                mts, _ = hmw_tiles(model, patch, 1)
                mt = mts[1]; kD = model.grid_params.kDim
                Scythe.advance_column(mt, 1, 4)
                f = haskey(kw, :axisym) ? Scythe.moist_compressible_axisym : Scythe.moist_compressible_XZ
                a1 = @allocations(f(mt, 1, kD, 4))
                z = zeros(size(mt.tile.spectral))
                Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
                a2 = hmh_apply_allocs(mt.hmix, z, model.ts)
                @printf("  %-24s column allocations %d, apply %d\n", lbl, a1, a2)
                @test a1 == 0 && a2 == 0
            end
        end
    end
end
