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
    Scythe._hmix_weak_heat_fill!(hm, phys, gp, 1, Kc, 1.0, T, rd, p, rv, C_vt, R_m, dT, dP)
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

    @testset "the clipped vapor is flat: the water leg's T_x" begin
        # The water leg's partner reads T_x (the heat its moved water carries at the gradient
        # of T). On a vapor RAMP crossing zero (ν_xx = 0, so the flux divergence and the
        # realized vapor change vanish) at uniform T, the partner is exactly the T_x term,
        # and T_x = 0: the clipped vapor contributes no gradient. A knee point as well.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "vw"; fv = false, ppx = HMW_SMAG,
                extra = Dict{Symbol,Any}(:vapor_transform => :bhyp))
            fvm_seed!(patch, pts, model, col)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; hm = mt.hmix
            @test hm.water && hm.vtr === :bhyp
            n = model.grid_params.kDim; mu = hm.vmu
            A = 1.0e-4; k = 2pi / FVM_SPAN
            nu = collect(range(-A, A; length = n)); nux = fill(A * k, n); nuxx = zeros(n)
            nu[div(n, 2) + 2] = 3.0 * mu
            @test count(<=(0.0), nu) > 0
            phys, gp, p, C_vt, R_m, rv, T, rd = hmv_column(mt, nu, nux, nuxx)
            K = 2000.0
            fill!(hm.P, 0.0)
            Scythe._hmix_weak_fill!(hm, phys, gp, 1, fill(K, n), 1.0, 0.0, 0.0, model.ts, T, rd,
                                    p, rv, C_vt, R_m, Scythe.drho_vsat_dT.(T, p ./ 100.0),
                                    Scythe.drho_vsat_dp.(T, p ./ 100.0), Scythe.L_v.(T), zeros(n))
            hm.ready = false
            D = rd .* Scythe.Rd .+ rv .* Scythe.Rv
            # what a spurious T_x = −T R_v ν_x/D would put into p through the vapor's heat
            sP = (R_m ./ C_vt) .* (2.0 * K .* nux) .* Scythe.Cvv .* T .* Scythe.Rv .* nux ./ D
            @printf("  water-leg T_x on a clipped vapor ramp: max |dp| = %.1e, max |dQ_ss| = %.1e (scale %.1e)\n",
                    maximum(abs.(hm.P[1:n, 1])), maximum(abs.(hm.P[1:n, 2])), maximum(sP))
            @test maximum(abs.(hm.P[1:n, 1])) <= 1.0e-12 * maximum(sP)
            @test maximum(abs.(hm.P[1:n, 2])) <= 1.0e-12 * maximum(sP) * 1.0e-3
        end
    end

    @testset "constant γ (dry): δp = γ δE_t to rounding ($lbl)" for (lbl, kw) in HMW_CASES
        # The heat leg's p partner is the weak form of γ ∇·F_E with the SAME test functions as
        # E_t's: −Σ W (B_i γ)′ F_E. With γ = R_m/C_vt constant (no water: R_d/C_vd) it is γ
        # times E_t's increment, after the patch solve as before it.
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "dg"; fv = false, ppx = HMH_HEAT,
                                               precipitation = false, rh = z -> 0.0, kw...)
            fvm_seed!(patch, pts, model, col; amp = 0.0, ramp = 0.0, iamp = 0.0, kw...)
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
            @printf("  dry heat leg %-15s max |δp − γ δE_t| / max |δp| = %.1e\n", lbl, err)
            @test maximum(abs.(dp)) > 0.0
            @test err <= 1.0e-12
        end
    end

    @testset "E_t conserved to rounding, p and Q_ss partners: $lbl ($leg)" for (lbl, kw) in HMW_CASES,
                                                                                 (leg, pp) in (("heat", HMH_HEAT), ("heat + water", HMH_BOTH))
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "hc"; fv = false, ppx = pp, precipitation = true, kw...)
            hmh_seed!(patch, pts, model, col; kw...)
            inc, _, mts = hmw_step(model, patch, 1)
            w = fvm_weights(model, patch)
            V = model.grid_params.vars
            names = leg == "heat" ? ("E_t",) : ("rho_v", "rho_c", "rho_r", "E_t")
            for nm in names
                D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                @test sum(w .* abs.(D)) > 0.0
                r = hmw_rel(w, D)
                @printf("  heat leg %-15s %-13s %-6s ∫Δ/∫|Δ| = %+.2e\n", lbl, leg, nm, r)
                @test abs(r) <= 1.0e-13
            end
            @test maximum(abs.(inc.physical[:, V["p"], 1])) > 0.0
            @test maximum(abs.(inc.physical[:, V["Q_ss"], 1])) > 0.0
            for nm in ("rho_d", "u", "w")
                @test all(inc.physical[:, V[nm], 1] .== 0.0)
            end
            leg == "heat" && @test all(inc.physical[:, Scythe.mc_slot(V, "rho_v"), 1] .== 0.0)
        end
    end

    @testset "heat + water on the DG condensate" begin
        mktempdir() do tmp
            model, patch, pts, col = fvm_model(tmp, "hdg"; fv = true, mode = :dg_condensate,
                                               ppx = HMH_BOTH)
            V = model.grid_params.vars
            mts, _ = hmw_tiles(model, patch, 1)
            # the DG-carried condensate is in neither the mixed slots nor the composition gradient
            @test mts[1].hmix.slots == [Scythe.mc_slot(V, "rho_v"), V["E_t"]]
            @test isempty(mts[1].hmix.cslots)
            model, patch, pts, col = fvm_model(tmp, "hdg2"; fv = true, mode = :dg_condensate,
                                               ppx = HMH_BOTH)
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
                @printf("  heat + water, DG condensate: %-6s ∫Δ/∫|Δ| = %+.2e\n", nm, r)
                @test abs(r) <= 1.0e-13
            end
        end
    end

    @testset "one tile and two tiles agree" begin
        mktempdir() do tmp
            for (lbl, kw) in (("walled slice", (;)), ("periodic slice", (; periodic = true)))
                function fresh(tag)
                    model, patch, pts, col = fvm_model(tmp, tag; fv = false, ppx = HMH_BOTH, kw...)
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
            # constant heat K stays strong; the sentinel alone activates the heat leg only
            for (pp, on) in ((Dict{Symbol,Float64}(:Khdiff_heat => 300.0, :C_s => 0.2), false),
                             (HMH_HEAT, true))
                model, patch, pts, col = fvm_model(tmp, "hs"; fv = false, ppx = pp)
                fvm_seed!(patch, pts, model, col)
                mts, _ = hmw_tiles(model, patch, 1)
                @test mts[1].hmix.active == on
                on && @test mts[1].hmix.heat && !mts[1].hmix.water
            end
            model, patch, pts, col = fvm_model(tmp, "hrlr"; fv = false, rlr = true, ppx = HMH_HEAT)
            mts, _ = hmw_tiles(model, patch, 1)
            @test !mts[1].hmix.active
            # the resting base: nothing anywhere
            for (lbl, kw) in HMW_CASES
                model, patch, pts, col = fvm_model(tmp, "hr"; fv = false, ppx = HMH_BOTH, kw...)
                patch.physical .= 0.0
                spectralTransform!(patch); gridTransform!(patch)
                inc, _, _ = hmw_step(model, patch, 1)
                @test all(inc.physical[:, :, 1] .== 0.0)
                @test all(inc.spectral .== 0.0)
            end
            # the column step and the apply allocate nothing (heat + water)
            model, patch, pts, col = fvm_model(tmp, "hal"; fv = false, ppx = HMH_BOTH)
            hmh_seed!(patch, pts, model, col)
            mts, _ = hmw_tiles(model, patch, 1)
            mt = mts[1]; kD = model.grid_params.kDim
            Scythe.advance_column(mt, 1, 4)
            a1 = @allocations(Scythe.moist_compressible_XZ(mt, 1, kD, 4))
            z = zeros(size(mt.tile.spectral))
            Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
            mt.hmix.ready = true
            a2 = hmh_apply_allocs(mt.hmix, z, model.ts)
            @printf("  heat + water weak legs: column allocations %d, apply %d\n", a1, a2)
            @test a1 == 0 && a2 == 0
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
            # the fixture's own Smagorinsky runs well inside it
            model, patch, pts, col = fvm_model(tmp, "g0"; fv = false, ppx = HMH_BOTH)
            hmh_seed!(patch, pts, model, col)
            inc, _, _ = hmw_step(model, patch, 1)
            @test maximum(abs.(inc.physical[:, model.grid_params.vars["E_t"], 1])) > 0.0
        end
    end
end
