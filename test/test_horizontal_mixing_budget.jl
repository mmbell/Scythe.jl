# test/test_horizontal_mixing_budget.jl -- a MEASURED BASELINE of the three spline horizontal
# mixing legs of `mc_driver!` (momentum K∇²u with its FRIC_KE energy sink, heat as
# ρ_d T K ∇²s_d through QDOT_TH, water as K∇²φ on every water slot): what each does to the
# DOMAIN integrals it should, or might be expected to, conserve. Nothing here is a fix: the
# non-closures are pinned (to 3 digits, on this fixture) and the conservation they lack is
# recorded with `@test_broken`, so a change to any leg shows up here, and a leg made
# conservative turns its `@test_broken` into an "unexpected pass".
#
# Every number was the DIFFERENCE of two tiles advanced one column step from the same state
# with the leg on and off (since the weak form, the leg's own reconstructed increment) (test_horizontal_water_mixing.jl's method): advection, pressure
# gradient, buoyancy and the microphysics cancel identically and what is left is the leg.
# Integrals are the mish quadrature Σ w_x w_z (the energy budget's own weights, per unit
# length in y). The tile is a PERIODIC x-z slice, so no wall flux can hide a non-closure.
#
# Fixture: 48 km x 10 km, 24 x 10 spline cells (Δx = 2 km), every water slot untransformed
# (`:none`, so a water slot IS its density), a wavy u and w, a warm (low-ρ_d) bubble and a
# pressure bump, and the sharp vapor / cloud / rain features of test_horizontal_water_mixing.jl.
# Constant K = 2000 m² s⁻¹; the variable-K case is Smagorinsky with C_s = 0.2 (K_min 5).
#
# MEASURED (2026-12, at 6319087), the deliverable of this file:
#   (a) water mass, Σ∫D / Σ∫|D| per species: constant K closes to 1e-15 (φ_xx of a periodic
#       cubic spline is piecewise linear and the 3-point Gauss mish integrates it exactly).
#       Smagorinsky did NOT close in the strong form (K∇²φ is not ∇·K∇φ; the defect is
#       −∫K_x φ_x): rho_v −8.21e-2, rho_c −6.20e-2, rho_r and n_r +2.10e-2 of the gross.
#       SINCE 2026-12 variable K is the weak form (src/horizontal_mixing_weak.jl) and closes
#       to ≤ 1e-16, measured on the reconstruction of its B-vector increment.
#   (b) momentum, CONSTANT K (the strong form until Stage CK, below; the Smagorinsky leg is the
#       weak density-weighted form since 2026-12, Stage 2: E_t untouched, its dissipation ρ_t K|∇u|² heats p, the KE it
#       removes is that dissipation to −7.95e-5 and ∫ρ_t u closes to +1.66e-7 of the gross on this
#       tile — the l_q filter and the Neumann ground/lid; −6.48e-4 strong):
#       the E_t change IS the KE change of the u, w increments, ∫ρ_t(u D_u + w D_w),
#       to 1e-11 (FRIC_KE: E_t follows the resolved KE down, p untouched, by design). The E_t
#       lost is −3.76 W m⁻² (−0.279 of the domain KE per hour) at K = 2000 and −0.144 W m⁻²
#       under Smagorinsky: energy that leaves the resolved budget for a subgrid reservoir the
#       model does not carry. Against the positive-definite
#       dissipation −∫ρ_t K|∂x u|²: +6.3e-4 (constant K; ρ_t varies) and −0.499
#       (Smagorinsky: ∫ρ u K u_xx is not −∫ρ K u_x² when K varies). Momentum ∫ρ_t D_u is not
#       conserved: −2.7e-4 (constant) and −6.5e-4 (Smagorinsky) of the gross.
#   (c) heat: ∫QDOT_TH (the E_t change) / ∫|QDOT_TH| = −4.28e-5 (constant K, −1.08e-2 W m⁻²
#       over the domain) and −0.298 (Smagorinsky, −5.36 W m⁻²). The leg is not conservative
#       in either case (ρ_d T K∇²s_d is not a flux divergence), and with variable K it is
#       of order its own gross. SINCE 2026-12 (Stage C) variable K is the weak form of the
#       fixed-composition entropy flux (src/horizontal_mixing_weak.jl) and closes to ≤ 1e-16;
#       constant K kept the strong form and its defect until Stage CK (below).
#   (e) the weak heat leg's reconstruction ledger over one step (its p partner against the weak
#       E_t flux, the analogue of (d)'s −1.763e-3): +1.192e-4 W m⁻² since the p/Q_ss partners
#       are weak as well (−Σ W (B_i γ)′ F_E, first derivatives only; 2026-12-08), against
#       −2.297e-3 with the pointwise second-derivative partner and the strong form's −5.36
#       W m⁻² of ∫E_t. What remains is the commutator of the variable γ = R_m/C_vt.
#   (d) energy budget row `explicit:hwater` (the water leg writes no E_t and no p, so R =
#       E_t − E_implied moves by −ΔE_implied: the energy the moved water should have carried),
#       domain mean over 4 steps: −3.447e-2 W m⁻² (constant K), −8.716e-2 W m⁻² (Smagorinsky,
#       strong form). Since 2026-12 the Smagorinsky leg carries its energy (weak E_t flux):
#       its reconstruction ledger over one step was −3.17e-4 W m⁻² with pointwise p/Q_ss
#       partners and is −1.763e-3 W m⁻² with the weak ones (2026-12-09; the same T_split change
#       per step, a smaller gross; the old net cancelled between levels, see (d)).
#   Horizontal heat is booked inside `explicit:dyn`; (c) isolates it by the on-off difference,
#   so no `explicit:hheat` row was needed (and none was added).
#
# CONSTANT K (Stage CK, 2026-12): the three constant-K legs take the same weak path (K a
# constant), so every case is now measured on its reconstruction and the three `@test_broken`
# items are real assertions. Measured on this fixture (K = 2000):
#   (a) water mass −5.6e-17 .. +7.2e-17 of the gross (the strong K φ_xx closed too, to 1e-15).
#   (b) momentum ∫ρ_t D_u +6.627e-8 of the gross (was −2.730e-4, the `@test_broken`); E_t
#       untouched, the KE removed is the heating Φ to −5.39e-5, KE −0.2792 per hour (the strong
#       leg's E_t sink was −0.2794).
#   (c) heat ∫E_t −5.256e-17 of the gross (was −4.275e-5, −1.082e-2 W m⁻²: the `@test_broken`).
#   (e) heat ledger +2.566e-4 W m⁻² (linear in K: +2.567e-5 at K = 200).
#   (d) the `explicit:hwater` row is exactly 0 (was −3.447e-2 W m⁻², the `@test_broken`: water
#       moved without its energy); the reconstruction ledger is −1.994e-2 W m⁻², exactly linear
#       in K, the same commutator per unit flux as Smagorinsky's −1.763e-3 at K ~ 150.
#   Pinned values that left with the strong form: (b) diss +6.30e-4, mom −2.730e-4, perh
#   −0.2794; (c) rel −4.275e-5, −1.082e-2 W m⁻²; (d) row −3.4473e-2 W m⁻².

using Test
using Scythe
using Springsteel
using SparseArrays
using Printf
using Springsteel: PeriodicBC, NeumannBC, DirichletBC

@testset "horizontal mixing legs: domain budgets (measured baseline)" begin

    HMB_L = 48.0e3
    HMB_NC = 24
    HMB_DX = HMB_L / HMB_NC
    HMB_K = 2000.0
    HMB_CS = 0.2

    hmb_gauss(x, x0, s) = exp(-((x - x0) / s)^2)

    "Moist, cloud-free reference column (test_horizontal_water_mixing.jl's)."
    function hmb_column(z)
        Tk = @. 300.0 - 0.0065 * z
        p_Pa = @. 100000.0 * exp(-z / 8000.0)
        rho_v = 0.7 .* Scythe.rho_v_sat.(Tk, p_Pa ./ 100.0)
        rho_d = (p_Pa .- (Scythe.Rv .* Tk .* rho_v)) ./ (Scythe.Rd .* Tk)
        return (; Tk, p_Pa, rho_d, rho_v, rho_c = zeros(length(z)))
    end

    "The periodic slice, seeded, with physical parameters `pp` over the all-off defaults."
    function hmb_tile(tmp, tag; pp = Dict{Symbol,Float64}(), extra = Dict{Symbol,Any}())
        opts = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
            :precipitation => true, :vertical_mixing => false, :rain_moments => 2,
            :condensate_transform => :none, :rain_transform => :none,
            :rain_number_transform => :none)
        merge!(opts, extra)
        varnames = Scythe.mc_var_names(opts)
        vars = Dict(v => i for (i, v) in enumerate(varnames))
        side_bc = Dict{String,Any}(v => PeriodicBC() for v in varnames)
        wall_bc = merge(Dict{String,Any}(v => NeumannBC() for v in varnames),
                        Dict{String,Any}("w" => DirichletBC()))
        gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = HMB_L, num_cells_i = HMB_NC,
            kMin = 0.0, kMax = 10.0e3, num_cells_k = 10,
            BCL = side_bc, BCR = side_bc, BCB = wall_bc, BCT = wall_bc, vars = vars)
        ref_file = joinpath(tmp, "hmb_$(tag).ref")
        P = merge(Dict{Symbol,Float64}(:Khdiff => 0.0, :Khdiff_heat => 0.0, :Kvdiff => 0.0,
            :Kvdiff_heat => 0.0, :Kvdiff_water => 0.0, :Kv_mudiff => 0.0, :tau_qss => 10.0,
            :alpha => 0.0, :z_damp => 20.0e3, :f => 0.0, :N_r => 1.0e-3, :K_min => 5.0,
            :Khdiff_water => 0.0), pp)
        model = ModelParameters(ts = 0.5, integration_time = 10.0, output_interval = 10.0,
            equation_set = "moist_compressible_XZ", ref_state_file = ref_file,
            output_dir = joinpath(tmp, "out_$(tag)") * "/",
            grid_params = gp, physical_params = P, options = opts)
        gp = model.grid_params
        patch = createGrid(gp)
        pts = Scythe.getGridpoints(patch)
        z = pts[1:gp.kDim, end]
        col = hmb_column(z)
        Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
        patch.physical .= 0.0
        V = gp.vars
        rv_i = Scythe.mc_slot(V, "rho_v"); rc_i = Scythe.mc_slot(V, "rho_c")
        rr_i = Scythe.mc_slot(V, "rho_r"); nr_i = Scythe.mc_slot(V, "n_r")
        x0 = 0.5 * HMB_L
        for i in 1:size(patch.physical, 1)
            x = pts[i, 1]; zz = pts[i, end]; k = mod1(i, gp.kDim)
            u = 5.0 * sin(2pi * x / HMB_L) + 2.0 * cos(4pi * x / HMB_L) * hmb_gauss(zz, 3000.0, 2000.0)
            w = sin(2pi * x / HMB_L) * sin(pi * zz / 10.0e3)
            rdp = -0.01 * col.rho_d[k] * hmb_gauss(x, x0 + 5.0e3, 4.0e3) * hmb_gauss(zz, 2000.0, 1500.0)
            pp_ = 50.0 * hmb_gauss(x, x0 - 6.0e3, 5.0e3) * hmb_gauss(zz, 3000.0, 2000.0)
            rt = col.rho_d[k] + rdp + col.rho_v[k]
            patch.physical[i, V["u"], 1] = u
            patch.physical[i, V["w"], 1] = w
            patch.physical[i, V["rho_d"], 1] = rdp
            patch.physical[i, V["p"], 1] = pp_
            patch.physical[i, V["E_t"], 1] = (Scythe.Cvd * pp_ / Scythe.Rd) + rdp * 9.81 * zz +
                                             0.5 * rt * (u^2 + w^2)
            patch.physical[i, rv_i, 1] = 1.0e-3 * hmb_gauss(x, x0, 3.0e3) * hmb_gauss(zz, 3000.0, 1000.0)
            patch.physical[i, rc_i, 1] = 5.0e-4 * hmb_gauss(x, x0 + 2.0e3, 2.0e3) * hmb_gauss(zz, 4000.0, 700.0)
            rr = 3.0e-4 * hmb_gauss(x, x0 - 3.0e3, 2.0e3) * hmb_gauss(zz, 1500.0, 700.0)
            patch.physical[i, rr_i, 1] = rr
            patch.physical[i, nr_i, 1] = rr / 5.0e-7
        end
        spectralTransform!(patch)
        gridTransform!(patch)
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        mtile = createModelTile(patch, patch, model, hrm)
        return mtile, patch, model
    end

    hmb_ncols(p, mo) = div(size(p.physical, 1), mo.grid_params.kDim)

    "The weak legs' increment of the last column step, reconstructed per unit time (zero spectral array, the patch solve)."
    function hmb_recon(m, mo)
        q = createGrid(mo.grid_params); q.spectral .= 0.0
        Scythe.hmix_weak_apply!(m.hmix, q.spectral, mo.ts)
        gridTransform!(q)
        return q.physical[:, :, 1] ./ mo.ts
    end
    hmb_step!(m, p, mo; t = 1) = (for c in 1:hmb_ncols(p, mo); Scythe.advance_column(m, c, t); end)

    "expdot(on) − expdot(off) from the same state, and the on tile."
    function hmb_increment(tmp, tag, on, off)
        m1, p1, mo1 = hmb_tile(tmp, "$(tag)_on"; pp = on)
        m0, p0, mo0 = hmb_tile(tmp, "$(tag)_off"; pp = off)
        hmb_step!(m1, p1, mo1)
        hmb_step!(m0, p0, mo0)
        return m1.expdot_n .- m0.expdot_n, m1, p1, mo1
    end

    "Per-point mish quadrature weight w_x w_z [m² per unit y] (the energy budget's own)."
    function hmb_weights(m, mo)
        eb = m.ebudget; kD = mo.grid_params.kDim
        return [eb.wx[div(g - 1, kD) + 1] * eb.wz[mod1(g, kD)] for g in 1:size(m.expdot_n, 1)]
    end

    "The Smagorinsky K the driver forms on the slice, from the tile's own u_x."
    hmb_smag(p, V) = max.((HMB_CS * HMB_DX)^2 * sqrt(2.0) .* abs.(p.physical[:, V["u"], 2]), 5.0)

    CONST = "constant K"
    SMAG = "Smagorinsky"
    # recorded values (see the header); pinned to rtol PIN
    PIN = 1.0e-3
    # the strong Smagorinsky heat leg's d/dt∫E_t (c), and the weak leg's measured ledger (e)
    recorded_heat_smag_wm2 = -5.359
    HMB_HEAT_LEDGER = 1.192e-4      # −2.297e-3 with the pointwise p partner (4771307)
    HMB_WATER_LEDGER = -1.763e-3    # −3.170e-4 with the pointwise p/Q_ss partner (e3087ba)
    HMB_MOM_SMAG = 1.658e-7         # the weak momentum leg's ∫ρ_t D_u / gross (−6.476e-4 strong)
    # constant K on the weak path (Stage CK): MEASURED, see the header
    recorded_heat_const_wm2 = -1.082e-2
    HMB_MOM_CONST = 6.627e-8        # ∫ρ_t D_u / gross (−2.730e-4 strong)
    HMB_HEAT_LEDGER_CONST = 2.566e-4
    HMB_WATER_LEDGER_CONST = -1.994e-2

    mktempdir() do tmp

        # ── (a) the water leg's domain mass ────────────────────────────────────────────
        @testset "(a) water leg: domain mass of every species" begin
            recorded = Dict("rho_v" => -8.214e-2, "rho_c" => -6.201e-2, "rho_r" => 2.100e-2,
                            "n_r" => 2.100e-2)
            for (case, on, off) in ((CONST, Dict(:Khdiff_water => HMB_K), Dict{Symbol,Float64}()),
                                    (SMAG, Dict(:Khdiff_water => -1.0, :C_s => HMB_CS),
                                     Dict(:C_s => HMB_CS)))
                D, m, p, mo = hmb_increment(tmp, "a_$(case == CONST ? "c" : "s")", on, off)
                w = hmb_weights(m, mo); V = mo.grid_params.vars
                # Both are the WEAK form since 2026-12 (src/horizontal_mixing_weak.jl; constant K
                # since Stage CK): nothing in expdot. The increment is the forward-Euler B-vector
                # the columns recorded, measured on its own reconstruction (a zero spectral
                # array, the patch solve, the mish quadrature); per unit time, like expdot.
                @test m.hmix.water
                @test all(D[:, Scythe.mc_slot(V, "rho_v")] .== 0.0)
                D = hmb_recon(m, mo)
                for nm in ("rho_v", "rho_c", "rho_r", "n_r")
                    s = Scythe.mc_slot(V, nm)
                    net = sum(w .* D[:, s]); gross = sum(w .* abs.(D[:, s]))
                    @test gross > 0.0
                    rel = net / gross
                    @printf("  (a) %-12s %-5s d/dt ∫ = %+.4e per unit y, %+.3e of the gross\n",
                            case, nm, net, rel)
                    # the weak form closes for any K (Smagorinsky: it was recorded[nm] under the
                    # strong K∇²φ, the defect this file pinned at 6319087; constant K: the strong
                    # K φ_xx closed as well, but carried no energy, (d))
                    @test abs(rel) < 1.0e-13
                end
            end
        end

        # ── (b) the momentum leg's E_t against the KE it removes ─────────────────────────
        @testset "(b) momentum leg: E_t change vs the frictional KE term" begin
            recorded = Dict(CONST => (diss = 6.30e-4, mom = -2.730e-4, perh = -0.2794),
                            SMAG => (diss = -0.4991, mom = -6.476e-4, perh = -1.071e-2))
            for (case, on) in ((CONST, Dict(:Khdiff => HMB_K)), (SMAG, Dict(:C_s => HMB_CS)))
                D, m, p, mo = hmb_increment(tmp, "b_$(case == CONST ? "c" : "s")", on,
                                            Dict{Symbol,Float64}())
                w = hmb_weights(m, mo); V = mo.grid_params.vars
                eb = m.ebudget; kD = mo.grid_params.kDim
                u = p.physical[:, V["u"], 1]; wv = p.physical[:, V["w"], 1]
                # ρ_t = ρ_d + ρ_v + ρ_c + ρ_r (every water slot a density under :none)
                rt = [eb.rho_dbar[mod1(g, kD)] + p.physical[g, V["rho_d"], 1] +
                      eb.rho_vbar[mod1(g, kD)] +
                      sum(p.physical[g, Scythe.mc_slot(V, nm), 1] for nm in ("rho_v", "rho_c", "rho_r"))
                      for g in eachindex(u)]
                # The momentum leg is the WEAK density-weighted form since 2026-12 (Smagorinsky:
                # Stage 2; constant K: Stage CK; src/horizontal_mixing_weak.jl): nothing in
                # expdot (the strong legs run with an exact 0.0); its increment is measured on
                # its own reconstruction, as (a) and (c)
                @test m.hmix.mom
                @test all(D[:, V["u"]] .== 0.0) && all(D[:, V["w"]] .== 0.0) &&
                      all(D[:, V["E_t"]] .== 0.0)
                D = hmb_recon(m, mo)
                dEt = sum(w .* D[:, V["E_t"]])
                dKE = sum(w .* rt .* ((u .* D[:, V["u"]]) .+ (wv .* D[:, V["w"]])))
                K = case == CONST ? fill(HMB_K, length(u)) : hmb_smag(p, V)
                diss = -sum(w .* rt .* K .* (p.physical[:, V["u"], 2] .^ 2 .+ p.physical[:, V["w"], 2] .^ 2))
                mom = sum(w .* rt .* D[:, V["u"]]) / sum(w .* rt .* abs.(D[:, V["u"]]))
                KE = sum(w .* 0.5 .* rt .* (u .^ 2 .+ wv .^ 2))
                # the weak form: E_t untouched; the KE it removes heats p (direct dissipative
                # heating); ∫ρ_t u conserved but for the l_q filter's residual and the vertical
                # projection (this tile's rules are Neumann at the ground and lid, where ρ_t(z)
                # is not in u's space; natural rules and no filter close it to rounding,
                # test_horizontal_mixing_weak.jl, for both K). The constant-K item was a
                # `@test_broken abs(mom) < 1e-13` of the strong form (−2.730e-4 of the gross).
                dp = sum(w .* D[:, V["p"]])
                perh = 3600.0 * dKE / KE
                @printf("  (b) %-12s weak: d/dt∫E_t = %+.1e, ∫ρ_t u·D_u = %+.4e, −∫ρ_t K|∇u|² = %+.4e (KE/that − 1 = %+.2e), ∫δp/Δt = %+.4e; momentum %+.3e of gross (strong %+.3e); KE per hour %+.4e\n",
                        case, dEt, dKE, diss, dKE / diss - 1, dp, mom, recorded[case].mom, perh)
                @test dEt == 0.0                                       # E_t untouched
                @test dp > 0.0                                         # dissipative heating
                @test abs(dKE / diss - 1) < 1.0e-3                     # the KE it removes is Φ
                @test abs(mom) < 1.0e-5                                # conserved (filter, walls)
                @test isapprox(mom, case == CONST ? HMB_MOM_CONST : HMB_MOM_SMAG; rtol = 1.0e-2)
            end
        end

        # ── (c) the heat leg's domain E_t ──────────────────────────────────────────────
        @testset "(c) heat leg: domain integral of QDOT_TH" begin
            recorded = Dict(CONST => (rel = -4.275e-5, wm2 = -1.082e-2),
                            SMAG => (rel = -0.2983, wm2 = -5.359))
            for (case, on, off) in ((CONST, Dict(:Khdiff_heat => HMB_K), Dict{Symbol,Float64}()),
                                    (SMAG, Dict(:Khdiff_heat => -1.0, :C_s => HMB_CS),
                                     Dict(:C_s => HMB_CS)))
                D, m, p, mo = hmb_increment(tmp, "c_$(case == CONST ? "c" : "s")", on, off)
                w = hmb_weights(m, mo); V = mo.grid_params.vars
                # The WEAK form since 2026-12 (Smagorinsky: Stage C; constant K: Stage CK): the
                # fixed-composition entropy flux, nothing in expdot; measured on its own
                # reconstruction, as (a)
                @test m.hmix.heat
                @test all(D[:, V["E_t"]] .== 0.0) && all(D[:, V["p"]] .== 0.0)
                D = hmb_recon(m, mo)
                dEt = sum(w .* D[:, V["E_t"]]); gross = sum(w .* abs.(D[:, V["E_t"]]))
                rel = dEt / gross; wm2 = dEt / HMB_L
                @printf("  (c) %-12s d/dt∫E_t = %+.4e W/m (%+.4e W/m2), %+.3e of the gross (%.4e W/m2)\n",
                        case, dEt, wm2, rel, gross / HMB_L)
                @test gross > 0.0
                # (the Smagorinsky reconstruction carries the momentum leg as well: Stage 2)
                case == CONST && @test all(D[:, V["u"]] .== 0.0) && all(D[:, V["w"]] .== 0.0)
                # the weak form conserves ∫E_t (it was recorded[case]: −0.298 of the gross under
                # Smagorinsky, −4.275e-5 under constant K, where it was a `@test_broken`)
                @test abs(rel) < 1.0e-13
            end
        end

        # ── (d) the energy budget's explicit:hwater row ───────────────────────────────────
        @testset "(d) water leg: the explicit:hwater residual increments" begin
            recorded = Dict(CONST => -3.4473e-2, SMAG => -8.7158e-2)
            # Smagorinsky is the WEAK form since 2026-12: it writes no expdot, so its row is
            # zero and what it does to R is in the next step's state (the `refit` row). Its
            # ledger is measured on the RECONSTRUCTIONS of one step with and without the leg:
            # ΔR = ∫R(on) − ∫R(off), the energy the moved water did not carry consistently
            # (the pointwise p partner against the weak E_t flux; −8.716e-2 W m⁻² before).
            for (case, hon, hoff) in ((SMAG, Dict(:Khdiff_heat => -1.0, :C_s => HMB_CS), Dict(:C_s => HMB_CS)),
                                      (CONST, Dict(:Khdiff_heat => HMB_K), Dict{Symbol,Float64}()))
                # (e) the HEAT leg's ledger, the same instrument: the weak E_t flux against the
                # weak p partner (the commutator of the variable γ; the pointwise partner gave −2.297e-3)
                function rstep_h(tag, pp)
                    m, p, mo = hmb_tile(tmp, tag; pp = pp)
                    hmb_step!(m, p, mo); Scythe.calcTendency(m); gridTransform!(p)
                    eb = m.ebudget; kD = mo.grid_params.kDim
                    R = [Scythe._eb_point_RX(eb, p.physical, g, 1, mod1(g, kD))[1]
                         for g in 1:size(p.physical, 1)]
                    return R, hmb_weights(m, mo), mo
                end
                tg = case == CONST ? "c" : "s"
                Ron, w, mo = rstep_h("e_$(tg)_on", hon)
                Roff, _, _ = rstep_h("e_$(tg)_off", hoff)
                hm_wm2 = sum(w .* (Ron .- Roff)) / mo.ts / HMB_L
                @printf("  (e) %-12s heat leg reconstruction ledger dR/dt = %+.4e W/m2 (strong-form ∫E_t defect %+.4e)\n",
                        case, hm_wm2, case == CONST ? recorded_heat_const_wm2 : recorded_heat_smag_wm2)
                @test isapprox(hm_wm2, case == CONST ? HMB_HEAT_LEDGER_CONST : HMB_HEAT_LEDGER; rtol = 1.0e-2)
            end
            for (case, won, woff) in ((SMAG, Dict(:Khdiff_water => -1.0, :C_s => HMB_CS), Dict(:C_s => HMB_CS)),
                                      (CONST, Dict(:Khdiff_water => HMB_K), Dict{Symbol,Float64}()))
                function rstep(tag, pp)
                    m, p, mo = hmb_tile(tmp, tag; pp = pp)
                    hmb_step!(m, p, mo); Scythe.calcTendency(m); gridTransform!(p)
                    eb = m.ebudget; kD = mo.grid_params.kDim
                    R = [Scythe._eb_point_RX(eb, p.physical, g, 1, mod1(g, kD))[1]
                         for g in 1:size(p.physical, 1)]
                    return R, hmb_weights(m, mo), mo
                end
                tg = case == CONST ? "c" : "s"
                Ron, w, mo = rstep("d_$(tg)_on", won)
                Roff, _, _ = rstep("d_$(tg)_off", woff)
                wm2 = sum(w .* (Ron .- Roff)) / mo.ts / HMB_L
                @printf("  (d) %-12s reconstruction ledger dR/dt = %+.4e W/m2 (strong form %+.4e)\n",
                        case, wm2, recorded[case])
                # −3.170e-4 with the pointwise partner (e3087ba), −1.763e-3 with the weak one
                # (2026-12-09): the same per-step T_split change (max 1.79e-5 K, ∫|δT_split| 103.35
                # vs 103.38) and a 10 % smaller gross ∫|ΔR| (530 vs 590); the pointwise one's net
                # cancelled between levels (+10 at 0.9-1.1 km against −10 at 1.3-1.7 km). What both
                # leave is common to them, not the partner.
                # Smagorinsky: 2 % of the strong leg's 4-step row. Constant K: 58 % of it, the
                # SAME linear commutator at a 13x larger K (exactly linear in K: −1.9938e-3,
                # −1.9938e-2, −1.9938e-1 W m⁻² at K = 200, 2000, 20000; |ledger|/∫|ΔR| 0.078
                # against Smagorinsky's 0.080, hmix_weak_checks/stage_ck/ledger_vs_K.jl)
                @test abs(wm2) < (case == CONST ? 1.0 : 5.0e-2) * abs(recorded[case])
                @test isapprox(wm2, case == CONST ? HMB_WATER_LEDGER_CONST : HMB_WATER_LEDGER; rtol = 1.0e-2)
            end
            for (case, on) in ((CONST, Dict(:Khdiff_water => HMB_K)),)
                m, p, mo = hmb_tile(tmp, "d_$(case == CONST ? "c" : "s")"; pp = on,
                                    extra = Dict{Symbol,Any}(:energy_budget => true))
                for t in 1:4
                    hmb_step!(m, p, mo; t = t)
                    Scythe.calcTendency(m)
                    gridTransform!(p)
                end
                rows = Scythe.energy_budget_rows([Scythe.energy_budget_snapshot!(m)])
                row(s) = rows[findfirst(r -> r.stage == s, rows)]
                hw = row("explicit:hwater"); act = row("actual"); clo = row("closure")
                @printf("  (d) %-12s explicit:hwater dR/dt = %+.4e W/m2 (dX %+.1e kg/m2/h); actual %+.4e, closure %+.1e\n",
                        case, hw.dR_dt_Wm2, hw.dX_dt_kgm2h, act.dR_dt_Wm2, clo.dR_dt_Wm2)
                @test abs(clo.dR_dt_Wm2) <= 1.0e-10 * abs(act.dR_dt_Wm2)   # the instrument closes
                # The weak leg writes no expdot (Stage CK): the row is exactly zero, and what the
                # leg does to R is the reconstruction ledger above (was a `@test_broken` of the
                # strong leg's −3.447e-2 W m⁻²: water moved without its energy)
                @test m.hmix.water
                @test hw.dR_dt_Wm2 == 0.0
            end
        end
    end
end
