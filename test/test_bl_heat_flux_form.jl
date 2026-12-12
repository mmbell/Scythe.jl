using Test
using Scythe
using Springsteel
using SparseArrays

isdefined(Main, :MYNNTestFixtures) || include("mynn_test_fixtures.jl")
using .MYNNTestFixtures

# The boundary layer's vertical HEAT-FLUX FORM (`options[:bl_heat_flux_form]`,
# `physics.boundary_layer.heat_flux_form`; `bl_heat_flux_form` in src/mc_boundary_layer.jl).
#
# The legacy heat leg of both closures is `S_h = rho_d T K dz(s_t')` on the TOTAL moist
# entropy (`:total_entropy`, the default until 2026-12-09; `:fixed_composition` is the default
# since, so every legacy arm below names `:total_entropy`). `dz s_t` contains `sum_k s_hat_k dz q_k` (`s_hat_v = s_v - R_v`,
# `s_hat_l = C_l ln(T/T_0)`), and the water legs already carry each species' energy `e_k`
# with its own flux, so the latent energy of the mixed water reaches `E_t` twice. The ANCHOR
# testsets below reproduce that on the legacy path (`:total_entropy` by name) through
# the real column routines, MYNN and Louis, at uniform temperature; the fixed-composition
# form `rho_d T K (dz s_t - sum_k s_hat_k dz q_k)'` is then exactly zero there, and equal to
# the legacy leg where there is no water.
#
# Every number is read off the column scratch the boundary layer leaves behind:
# `S.QDOT_V` is the heat leg's divergence [W/m^3] (nothing else writes it), the MYNN water
# legs are `MYNNColumnScratch.div_v`/`div_c`, the Louis ones `S.VDOT_w` (vapor) and
# `S.VDOT_v` (cloud). With `-t 1` (and single-threaded loops anyway) the scratch of
# `threadid()` holds the LAST column stepped, and every column here is the same column
# (x-uniform state, Neumann side walls).

@testset "BL heat-flux form: total entropy vs fixed composition" begin

    import Springsteel.Thermodynamics: Rd, Rv, Cvd, Cvv, Cpd, Cpv, Cl, gravity, T_0
    vapor_entropy = Springsteel.Thermodynamics.vapor_entropy

    NK = 50; KMAX = 5000.0; T_ISO = 300.0
    FC = Dict{Symbol,Any}(:bl_heat_flux_form => :fixed_composition)
    TE = Dict{Symbol,Any}(:bl_heat_flux_form => :total_entropy)

    "A MYNN (or Louis) tile on the fixture's grid, the closure's K live, no surface fluxes."
    function tile(tmp; louis = false, form = Dict{Symbol,Any}(), lapse = 0.0, edmf = false)
        opts = merge(louis ? Dict{Symbol,Any}(:louis_bl => true) : Dict{Symbol,Any}(), form)
        edmf && (opts[:mynn_edmf] = 1)
        return make_mynn_tile(tmp; mynn = !louis, init = :zero, num_cells_k = NK,
                              kMax = KMAX, fluxes = false, Cd = 0.0, SST = T_ISO,
                              lapse = lapse, extra_options = opts,
                              extra_params = Dict{Symbol,Any}(:z_damp => 50.0e3))
    end

    """Impose a THERMODYNAMIC perturbation on the resting reference: `T = T̄ + dT(z)`,
    `rho_d = rho_dbar + drd(z)`, vapor and cloud perturbations `rv(z)`, `rc(z)`, with `p'`
    from the EOS and `E_t'` from the implied energy (so the state is what it says), plus the
    fixture's x-uniform boundary-layer jet (Louis's K needs shear), the TKE seed (MYNN's K
    needs q) and the fitted-KE compensation of `set_state!`."""
    function set_thermo!(mtile, patch, model, kDim, z; rv = zz -> 0.0, rc = zz -> 0.0,
                         dT = zz -> 0.0, drd = zz -> 0.0, V0 = 12.0, zs = 500.0,
                         e0 = 0.4, ze = 1500.0, rest = false)
        vars = model.grid_params.vars
        ref = mtile.ref_state
        Tbar = mtile.mc_ref_diag.Tbar
        rvbar = mtile.mc_ref_diag.rho_vbar
        rdbar = Scythe.ref_rho_d(ref)[:, 1]
        pbar = Scythe.ref_pressure(ref)[:, 1]
        rcbar = Springsteel.ref_rho_c(ref)[:, 1]
        rei = Scythe.mc_optional_slot(vars, "rho_e")
        ui = vars["u"]
        u = bl_jet(z, V0, zs)
        npts = size(patch.physical, 1)
        for j in 1:npts
            k = mod1(j, kDim)
            gz = gravity * z[k]
            T = Tbar[k] + dT(z[k]); rd = rdbar[k] + drd(z[k])
            rvt = rvbar[k] + rv(z[k]); rct = rcbar[k] + rc(z[k])
            # (`rest`: the thermodynamic slots stay EXACTLY zero; the EOS expression above
            # would leave the rounding of `rho_dbar R_d Tbar - pbar` in p')
            if !rest
                patch.physical[j, vars["p"], 1] = ((rd * Rd) + (rvt * Rv)) * T - pbar[k]
                patch.physical[j, vars["rho_d"], 1] = drd(z[k])
                patch.physical[j, vars["E_t"], 1] =
                    Scythe.implied_total_energy(T, rd, rvt, rct, 0.0, rd + rvt + rct, gz) -
                    Scythe.implied_total_energy(Tbar[k], rdbar[k], rvbar[k], rcbar[k], 0.0,
                                                rdbar[k] + rvbar[k] + rcbar[k], gz)
                patch.physical[j, vars["rho_v"], 1] = rv(z[k])
                patch.physical[j, vars["rho_c"], 1] = rc(z[k])
            end
            patch.physical[j, ui, 1] = u[k]
            rei > 0 && (patch.physical[j, rei, 1] = (rd + rvt) * e0 * exp(-z[k] / ze))
        end
        spectralTransform!(patch); gridTransform!(patch)
        for j in 1:npts
            k = mod1(j, kDim)
            rt = rdbar[k] + rvbar[k] + rv(z[k]) + rcbar[k] + rc(z[k])
            patch.physical[j, vars["E_t"], 1] += rt * 0.5 * patch.physical[j, ui, 1]^2
        end
        spectralTransform!(patch); gridTransform!(patch)
        return nothing
    end

    """Step every column once and return the last column's heat-leg divergence, its gradient
    scratch, the vapor and cloud legs (density rates, no transforms here) and the column's
    explicit tendencies."""
    function heat_leg(mtile, patch, kDim; louis = false)
        ncols = step_all!(mtile, patch, kDim)
        tid = Threads.threadid()
        S = mtile.mc_scratch[tid]
        rng = ((ncols - 1) * kDim + 1):(ncols * kDim)
        if louis
            dv = copy(S.VDOT_w); dc = copy(S.VDOT_v); K = copy(S.Kv)
        else
            MN = mtile.mynn.colscratch[tid]
            dv = copy(MN.div_v); dc = copy(MN.div_c); K = copy(MN.Kh)
        end
        return (; Q = copy(S.QDOT_V), sz = copy(S.bl_s_z), dv, dc, K,
                  X = mtile.expdot_n[rng, :], rng)
    end

    "`<Q sign(d)> / <|d|>`: the heat-leg energy per kilogram of water the water leg moves."
    per_kg(Q, d, w) = sum(w .* Q .* sign.(d)) / sum(w .* abs.(d))

    bump(a, zc = 800.0, wd = 400.0) = zz -> a * exp(-((zz - zc) / wd)^2)

    # ──────────────────────────────────────────────────────────────────────────────
    # 1. ANCHOR: the double count on the legacy path, and its absence on the new one
    # ──────────────────────────────────────────────────────────────────────────────
    for louis in (false, true)
        name = louis ? "Louis" : "MYNN"
        @testset "$name, isothermal column, vapor gradient: legacy moves T s_hat_v per kg" begin
            mktempdir() do tmp
                rv = bump(5.0e-3)
                res = Dict{Symbol,Any}()
                for (lab, form) in ((:legacy, TE), (:fc, FC))
                    m, p, mo, gpo, z, col = tile(tmp; louis, form)
                    set_thermo!(m, p, mo, gpo.kDim, z; rv)
                    res[lab] = (; heat_leg(m, p, gpo.kDim; louis)..., z, kDim = gpo.kDim,
                                vars = mo.grid_params.vars, T = copy(m.mc_ref_diag.Tbar),
                                rd = Scythe.ref_rho_d(m.ref_state)[:, 1])
                end
                L = res[:legacy]; F = res[:fc]
                w = gauss_weights(L.kDim, NK, KMAX)
                @test maximum(L.K) > 0.0                     # the closure mixes
                @test maximum(abs.(L.dv)) > 0.0              # the vapor leg is live
                @test L.dv == F.dv                           # ...and the form does not touch it
                # the legacy heat leg: T s_hat_v per kilogram of vapor the vapor leg moves
                e_leg = per_kg(L.Q, L.dv, w)
                # ...against T s_hat_v = T (s_v - R_v) averaged with the same weights: s_v
                # carries -R_v ln(rho_v), so it is larger on the bump's flanks than at its peak
                Tsv = [L.T[k] * (vapor_entropy(L.T[k], L.rd[k], rv(L.z[k]) / L.rd[k]) - Rv)
                       for k in eachindex(L.z)]
                e_th = sum(w .* abs.(L.dv) .* Tsv) / sum(w .* abs.(L.dv))
                @info "$name legacy heat leg per kg of vapor mixed" e_leg T_shat_v_weighted = e_th T_shat_v_at_peak = Tsv[argmax(rv.(L.z))] max_Q_W_m3 = maximum(abs.(L.Q)) max_K = maximum(L.K)
                @test 2.5e6 < e_leg < 3.0e6
                @test abs(e_leg / e_th - 1.0) < 0.03
                # the fixed-composition leg: zero, to the fit error of T = Tbar
                @test maximum(abs.(F.Q)) <= 1.0e-7 * maximum(abs.(L.Q))
                @test abs(per_kg(F.Q, F.dv, w)) < 1.0
                # the two forms differ ONLY through the heat leg: dE_t moves by dQ and p by
                # (R_m/C_vt) dQ, pointwise (the QDOT_TH routing)
                vars = L.vars
                dQ = L.Q .- F.Q
                dE = L.X[:, vars["E_t"]] .- F.X[:, vars["E_t"]]
                @test maximum(abs.(dE .- dQ)) <= 1.0e-12 * maximum(abs.(dQ))
                @test L.X[:, vars["rho_v"]] == F.X[:, vars["rho_v"]]
            end
        end

        @testset "$name, isothermal column, cloud gradient: legacy moves T C_l ln(T/T_0) per kg" begin
            mktempdir() do tmp
                rc = bump(5.0e-4)
                res = Dict{Symbol,Any}()
                for (lab, form) in ((:legacy, TE), (:fc, FC))
                    m, p, mo, gpo, z, col = tile(tmp; louis, form)
                    set_thermo!(m, p, mo, gpo.kDim, z; rc)
                    res[lab] = (; heat_leg(m, p, gpo.kDim; louis)..., z, kDim = gpo.kDim)
                end
                L = res[:legacy]; F = res[:fc]
                w = gauss_weights(L.kDim, NK, KMAX)
                @test maximum(abs.(L.dc)) > 0.0
                e_leg = per_kg(L.Q, L.dc, w)
                e_th = T_ISO * Cl * log(T_ISO / T_0)
                @info "$name legacy heat leg per kg of cloud mixed" e_leg T_Cl_ln = e_th max_Q_W_m3 = maximum(abs.(L.Q))
                @test abs(e_leg / e_th - 1.0) < 0.05
                @test maximum(abs.(F.Q)) <= 1.0e-7 * maximum(abs.(L.Q))
            end
        end

        # ──────────────────────────────────────────────────────────────────────────
        # 2. Dry limit: the two forms are one flux
        # ──────────────────────────────────────────────────────────────────────────
        @testset "$name, dry temperature and density perturbation: forms agree to rounding" begin
            mktempdir() do tmp
                res = Dict{Symbol,Any}()
                for (lab, form) in ((:legacy, TE), (:fc, FC))
                    m, p, mo, gpo, z, col = tile(tmp; louis, form, lapse = 0.004)
                    set_thermo!(m, p, mo, gpo.kDim, z; dT = bump(1.0),
                                drd = bump(-2.0e-3, 1500.0, 500.0))
                    res[lab] = heat_leg(m, p, gpo.kDim; louis)
                end
                L = res[:legacy]; F = res[:fc]
                rel = maximum(abs.(L.Q .- F.Q)) / maximum(abs.(L.Q))
                @info "$name dry limit: max |Q_fc - Q_legacy| / max |Q_legacy|" rel
                @test maximum(abs.(L.Q)) > 0.0
                @test rel <= 1.0e-10
            end
        end

        # ──────────────────────────────────────────────────────────────────────────
        # 3. Rest: exactly zero in both forms
        # ──────────────────────────────────────────────────────────────────────────
        @testset "$name, resting reference with wind and TKE: heat leg exactly 0.0" begin
            mktempdir() do tmp
                for form in (Dict{Symbol,Any}(), TE, FC)
                    m, p, mo, gpo, z, col = tile(tmp; louis, form, lapse = 0.004)
                    set_thermo!(m, p, mo, gpo.kDim, z; rest = true)
                    r = heat_leg(m, p, gpo.kDim; louis)
                    @test maximum(r.K) > 0.0
                    @test all(iszero, r.Q)
                end
            end
        end

        # ──────────────────────────────────────────────────────────────────────────
        # 4. The default (the absent key) is :fixed_composition, bitwise; :total_entropy by
        #    name differs from it (the legacy flux)
        # ──────────────────────────────────────────────────────────────────────────
        @testset "$name, :fixed_composition spelled out is the absent key, bitwise" begin
            mktempdir() do tmp
                X = Dict{Symbol,Any}()
                for (lab, form) in ((:absent, Dict{Symbol,Any}()), (:named, FC), (:legacy, TE))
                    m, p, mo, gpo, z, col = tile(tmp; louis, form, lapse = 0.004)
                    set_thermo!(m, p, mo, gpo.kDim, z; rv = bump(3.0e-3), rc = bump(2.0e-4),
                                dT = bump(0.5))
                    step_all!(m, p, gpo.kDim)
                    X[lab] = copy(m.expdot_n)
                end
                @test X[:absent] == X[:named]
                @test X[:absent] != X[:legacy]
            end
        end
    end

    # ──────────────────────────────────────────────────────────────────────────────
    # 5. The neutral profile of the new form, on the helper itself
    # ──────────────────────────────────────────────────────────────────────────────
    @testset "neutral profile: the hydrostatic adiabat at fixed composition, lapse g(1+q_t)/C_pt" begin
        mktempdir() do tmp
            m, p, mo, gpo, z, col = tile(tmp; lapse = 0.004)
            n = gpo.kDim
            s_col = Scythe.scratch_column(m, 6)
            q_v = 0.015; q_l = 1.0e-3
            C_vt = Cvd + q_v * Cvv + q_l * Cl
            R_m = Rd + q_v * Rv
            C_pt = C_vt + R_m
            # no reference: Tbar, rho_dbar uniform, so G is the bare d s_t|_q
            Tbar = fill(300.0, n); rdbar = fill(1.1, n, 3)
            G = zeros(n); work = zeros(n)
            Cv = fill(C_vt, n); Rm = fill(R_m, n)
            # hydrostatic: dp/dz = -rho_d (1 + q_t) g with p = rho_d R_m T and constant
            # composition gives T = T0 - Gamma z, p ∝ T^{C_pt/R_m}, rho_d ∝ T^{C_vt/R_m}
            Gam = gravity * (1.0 + q_v + q_l) / C_pt
            T = @. 300.0 - Gam * z
            rho_d = @. 1.1 * (T / 300.0)^(C_vt / R_m)
            # ...which IS hydrostatic: d ln p/dz of p ∝ T^{C_pt/R_m} is -(1+q_t) g/(R_m T)
            pz = @. -(C_pt / R_m) * Gam / T
            @test maximum(abs.(pz .+ (1.0 + q_v + q_l) * gravity ./ (R_m .* T))) <=
                  1.0e-12 * maximum(abs.(pz))
            scale = C_vt * Gam / 300.0
            Scythe._bl_heat_gradient_fc!(G, work, s_col, T, Tbar, rho_d, rdbar, Cv, Rm, n)
            @info "neutral profile (moist adiabat at fixed composition)" max_G = maximum(abs.(G)) scale
            @test maximum(abs.(G)) <= 1.0e-9 * scale
            # The DRY-adiabatic lapse g/C_pd (steeper than g(1+q_t)/C_pt here) on the same
            # density is not neutral for moist air of this C_vt: an unstable departure, and
            # G says so (entropy at fixed composition decreasing upward).
            T2 = @. 300.0 - (gravity / Cpd) * z
            Scythe._bl_heat_gradient_fc!(G, work, s_col, T2, Tbar, rho_d, rdbar, Cv, Rm, n)
            @test maximum(abs.(G)) > 1.0e-3 * scale
            @test sum(G) < 0.0
        end
    end

    # ──────────────────────────────────────────────────────────────────────────────
    # 6. The column books: MYNN's D3 identity (E_t + rho_e) still closes
    # ──────────────────────────────────────────────────────────────────────────────
    @testset "MYNN column energy + TKE budget closes under :fixed_composition" begin
        mktempdir() do tmp
            for (Cd, fluxes) in ((0.0, false), (-1.0, true))
                r, scale, = budget_residual(tmp; num_cells_k = 50, ts = 0.5, Cd = Cd,
                                            fluxes = fluxes, extra_options = FC)
                @test isfinite(r)
                @test abs(r) <= 1.0e-12 * scale
            end
        end
    end

    # ──────────────────────────────────────────────────────────────────────────────
    # 7. The EDMF PLUME heat leg, on a synthetic plume ensemble
    # ──────────────────────────────────────────────────────────────────────────────
    # The plume heat flux is `rho_d T Sigma_aw (s_t,up - s_t)` on the legacy path: a TOTAL
    # entropy excess at equal rho_d, so a plume that differs from its environment only in
    # COMPOSITION carries `T (s_t(T, rho_d, r_up) - s_t(T, rho_d, r))` of heat while the water
    # legs carry `e_k M_k` for the same water. Under `:fixed_composition` the plume is where
    # MYNN puts it, at the ENVIRONMENT's PRESSURE (`T_up = Pi thl_up + xlvcp qc_up` with the
    # environment's Pi; condensation_edmf at the environment's P), its density differing, and
    # its excess is that of `s_t` at fixed (plume) composition between (T, rho_d) and
    # (T_up, rho_d,up), rho_d,up/rho_d = R_m T/(R_m,up T_up):
    #   C_pt,up ln(T_up/T) + R_m,up ln(R_m,up/R_m),
    # the entropy form of the plume's enthalpy excess less the `e_k` its water legs carry:
    # `C_pt,up (T_up - T) + R_v T (r_v,up - r_v)` (the second term turns the vapour's `e_v`
    # into its enthalpy). Dry, it is `C_pd ln(T_up/T)` = MYNN's own theta flux in entropy
    # form, `C_pd/C_vd` times the legacy (equal-rho_d) leg.
    #
    # The plumes are written into the closure's own EDMF work arrays and mapped onto the held
    # sums by the model's `_mynn_plume_sums!` (the real two-wall average at the mish, the real
    # `T_up = exner thl_up + xlvcp qc_up`), on a RESTING isothermal column with wind and TKE:
    # the eddy-diffusive heat leg is then an exact 0.0 in both forms (section 3), so `QDOT_V`
    # is the plume leg and nothing else. The second step (`t = 2`) is inside the closure
    # cadence (20 s at 0.5 s), so the crafted sums are the ones the apply reads.

    """Synthetic plume `m = 1`, constant `a w = aw` on every wall, total water `qt(z)` and cloud
    `qc(z)` (specific) on the walls, and `thl` solved wall by wall so that the closure's
    two-wall average lands EXACTLY on `T_up(z_i) = T(z_i) + dT(z_i)` at every mish point
    (`T` the column's own retrieved temperature). Mapped onto the held sums of every column."""
    function craft_plumes!(m, kDim, ncols; dT = zz -> 0.0, qt = zz -> 0.0, qc = zz -> 0.0,
                           aw = 0.02, qt_env = false)
        MY = m.mynn
        tid = Threads.threadid()
        S = m.mc_scratch[tid]; MN = MY.colscratch[tid]; ew = MY.ework[tid]
        cst = MY.constants
        zl = MY.z_lay; zw = MY.zw
        n = kDim
        for M in (ew.upa, ew.upw, ew.upthl, ew.upqt, ew.upqc, ew.upu, ew.upv, ew.upqke)
            fill!(M, 0.0)
        end
        for k in 1:n
            ew.upa[k, 1] = aw; ew.upw[k, 1] = 1.0
            ew.upqt[k, 1] = qt(zw[k + 1]); ew.upqc[k, 1] = qc(zw[k + 1])
        end
        if qt_env
            # the plume's vapour ON the environment's own (retrieved, fitted) mixing ratio at
            # every mish point, wall values solved like `thl` below (cloud-free plume)
            for i in 1:n
                qe = S.q_v[i] / (1.0 + S.q_v[i])
                ew.upqt[i, 1] = i == 1 ? qe : 2.0 * qe - ew.upqt[i - 1, 1]
            end
        end
        ex = MN.exner; Tk = S.Tk
        for i in 1:n
            Tt = Tk[i] + dT(zl[i])
            if i == 1
                ew.upthl[1, 1] = (Tt - cst.xlvcp * ew.upqc[1, 1]) / ex[1]
            else
                qcm = 0.5 * (ew.upqc[i - 1, 1] + ew.upqc[i, 1])
                ew.upthl[i, 1] = 2.0 * ((Tt - cst.xlvcp * qcm) / ex[i]) - ew.upthl[i - 1, 1]
            end
        end
        # (maxwidth, ktop, maxmf, ztop, active, fltv2, minwidth, superadiabatic, psig_w,
        #  cloud_base, k50, nup2, adjustment)
        gate = Scythe.EDMFGate(0.0, n, 0.0, zw[end], true, 0.0, 0.0, true, 1.0, 0.0, 0, 1, 1.0)
        for ci in 1:ncols
            Scythe._mynn_plume_sums!(MY, S, MN, ew, gate, (ci - 1) * n + 1, n, ci)
        end
        return nothing
    end

    "Rest + wind + TKE, one closure step, the crafted plumes, then the step that reads them."
    function plume_leg(tmp, form; env_r = 0.0, kw...)
        m, p, mo, gpo, z, col = tile(tmp; form, edmf = true)
        kDim = gpo.kDim
        if env_r == 0.0
            set_thermo!(m, p, mo, kDim, z; rest = true)
        else
            # a MOIST environment at the reference T and rho_d with a uniform vapour MIXING
            # RATIO `env_r` (set_thermo! reads `rv` only at the mish heights)
            rdb = Scythe.ref_rho_d(m.ref_state)[:, 1]
            rvb = m.mc_ref_diag.rho_vbar
            lut = Dict(z[k] => env_r * rdb[k] - rvb[k] for k in 1:kDim)
            set_thermo!(m, p, mo, kDim, z; rv = zz -> lut[zz])
        end
        ncols = step_all!(m, p, kDim, 1)
        @assert m.mynn.edmf == 1
        craft_plumes!(m, kDim, ncols; kw...)
        r = heat_leg_t(m, p, kDim, 2)
        return (; r..., m, z, kDim, vars = mo.grid_params.vars)
    end

    "`heat_leg` at step `t` (MYNN only)."
    function heat_leg_t(mtile, patch, kDim, t)
        ncols = step_all!(mtile, patch, kDim, t)
        tid = Threads.threadid()
        S = mtile.mc_scratch[tid]
        MN = mtile.mynn.colscratch[tid]
        rng = ((ncols - 1) * kDim + 1):(ncols * kDim)
        return (; Q = copy(S.QDOT_V), dv = copy(MN.div_v), dc = copy(MN.div_c),
                  K = copy(MN.Kh), X = mtile.expdot_n[rng, :], rng,
                  Tk = copy(S.Tk), rho_d = copy(S.rho_d), R_m = copy(S.R_m),
                  colstart = (ncols - 1) * kDim + 1)
    end

    """The plume heat FLUX [W/m^2, upward] the fixed-composition leg folds into the heat column
    at every mish point of the last column, from the held sums (`_mynn_mf_heat_fc!` on a zero
    column: the column receives minus the upward flux)."""
    function plume_flux_fc(r)
        MY = r.m.mynn
        colv = zeros(r.kDim)
        Scythe._mynn_mf_heat_fc!(colv, r.rho_d, r.Tk, r.R_m, MY.s_aw_cp, MY.s_aw_cpl,
                                 MY.s_aw_rm, MY.s_aw_rml, r.colstart, r.kDim)
        return -colv
    end

    pbump(a, zc = 900.0, wd = 450.0) = zz -> a * exp(-((zz - zc) / wd)^2)

    @testset "EDMF plume, composition only (T_up = T): R_v T per kg of plume vapour, the latent energy moved once" begin
        # The anchor of the original defect, on the plume leg: the legacy leg carries the plume
        # vapour's composition entropy, ~T s_hat_v ~ 2.7e6 J per kg, which the water legs carry
        # again with `e_k M_k`. The equal-pressure leg carries R_m,up ln(R_m,up/R_m) per unit
        # dry mass of plume air: R_v T per kg of the plume's vapour excess (to O(r_v)), the
        # pressure work that makes the vapour's `e_v` its enthalpy -- not its latent energy.
        mktempdir() do tmp
            qt = pbump(1.2e-2); qc = pbump(1.2e-3)
            L = plume_leg(tmp, TE; qt, qc)
            F = plume_leg(tmp, FC; qt, qc)
            @test maximum(L.K) > 0.0                       # the closure is live
            @test maximum(L.m.mynn.s_aw) > 0.0             # ...and the plume is there
            @test maximum(abs.(L.dv)) > 0.0                # its vapor leg moves water
            @test L.dv == F.dv                             # ...the same in both forms
            @test maximum(abs.(L.Q)) > 0.0                 # legacy: heat from composition
            w = gauss_weights(L.kDim, NK, KMAX)
            e_leg = per_kg(L.Q, L.dv, w)
            e_fc = per_kg(F.Q, F.dv, w)
            # the flux itself against R_v T M_v (environment dry: M_v = rho_t Sigma_aw q_v,up)
            MY = F.m.mynn; cs = F.colstart; n = F.kDim
            M = plume_flux_fc(F)
            Mv = [F.rho_d[i] * MY.s_aw_qv[cs + i - 1] for i in 1:n]      # rho_t = rho_d here
            act = findall(k -> abs(Mv[k]) > 1.0e-3 * maximum(abs.(Mv)), 1:n)
            ratio = M[act] ./ (Rv .* F.Tk[act] .* Mv[act])
            @info "EDMF composition-only plume: heat leg per kg of plume vapour" e_leg e_fc R_v_T = Rv * T_ISO flux_over_RvT_Mv = extrema(ratio)
            @test 2.0e6 < e_leg < 3.2e6                    # legacy: the composition entropy
            @test 0.85 * Rv * T_ISO < e_fc < 1.15 * Rv * T_ISO
            @test e_fc < 0.06 * e_leg
            # (1 + r_v R_v/(2 R_d)) (1 + r_v), r_v <= 1.2e-2: the O(r_v) of the entropy form
            @test all(r -> 1.0 <= r <= 1.05, ratio)
        end
    end

    @testset "EDMF plume, dry: the equal-pressure leg is MYNN's own theta flux, C_pd/C_vd x the equal-rho_d leg" begin
        mktempdir() do tmp
            dT = pbump(0.8, 600.0, 300.0)
            L = plume_leg(tmp, TE; dT)
            F = plume_leg(tmp, FC; dT)
            @test maximum(abs.(L.Q)) > 0.0
            # ...the dry plume carries no water: both forms' vapor legs are zero
            @test all(iszero, L.dv) && all(iszero, F.dv)
            # (i) the divergence is C_pd/C_vd times the legacy (equal-rho_d) leg's: the legacy
            # dry excess is C_vd ln(T_up/T) exactly and the fits are linear
            rel = maximum(abs.(F.Q .- (Cpd / Cvd) .* L.Q)) / maximum(abs.(F.Q))
            # (ii) the flux is rho_d T C_pd Sigma_aw ln(T_up/T): MYNN's plume flux of its own
            # theta (T_up/T = theta_up/theta at the environment's Pi) in entropy form, to
            # rounding; against MYNN's ENTHALPY flux rho_d C_pd Sigma_aw (T_up - T) the ratio is
            # T ln(T_up/T)/(T_up - T) = 1 - (T_up - T)/(2T) + ..., within dT/T of 1
            MY = F.m.mynn; zl = MY.z_lay; cs = F.colstart; n = F.kDim
            M = plume_flux_fc(F)
            aw = [MY.s_aw[cs + i - 1] for i in 1:n]
            Tup = F.Tk .+ dT.(zl)
            Ment = F.rho_d .* F.Tk .* Cpd .* aw .* log.(Tup ./ F.Tk)
            Menth = F.rho_d .* Cpd .* aw .* (Tup .- F.Tk)
            act = findall(k -> abs(Menth[k]) > 1.0e-3 * maximum(abs.(Menth)), 1:n)
            ratio = M[act] ./ Menth[act]
            bound = maximum(abs.(dT.(zl))) / minimum(F.Tk)
            rel_ent = maximum(abs.(M .- Ment)) / maximum(abs.(Ment))
            @info "EDMF dry plume, equal pressure" rel_div_vs_CpdCvd_legacy = rel rel_flux_vs_theta_entropy = rel_ent flux_over_enthalpy = extrema(ratio) max_flux = maximum(abs.(M))
            @test rel <= 1.0e-10
            @test rel_ent <= 1.0e-10
            @test all(r -> 1.0 - bound <= r <= 1.0 + 1.0e-12, ratio)
        end
    end

    @testset "EDMF plume identical to its environment carries no heat (dry and moist)" begin
        mktempdir() do tmp
            Fd = plume_leg(tmp, FC; dT = pbump(0.8, 600.0, 300.0))
            P0 = plume_leg(tmp, FC)                         # T_up = T, dry like the column
            @test maximum(P0.m.mynn.s_aw) > 0.0
            @test maximum(abs.(P0.Q)) <= 1.0e-9 * maximum(abs.(Fd.Q))
            @test maximum(abs.(plume_flux_fc(P0))) <= 1.0e-9 * maximum(abs.(plume_flux_fc(Fd)))
            # moist: environment and plume at the same vapour mixing ratio and T
            r0 = 1.2e-2
            Pm = plume_leg(tmp, FC; env_r = r0, qt_env = true)
            Cm = plume_leg(tmp, FC; qt = zz -> r0 / (1.0 + r0))   # the same plume, dry column
            @test maximum(Pm.m.mynn.s_aw_rm) > 0.0
            Mm = plume_flux_fc(Pm); Mc = plume_flux_fc(Cm)
            @info "EDMF identical moist plume" max_flux = maximum(abs.(Mm)) same_plume_in_dry_env = maximum(abs.(Mc))
            @test maximum(abs.(Mm)) <= 1.0e-9 * maximum(abs.(Mc))
        end
    end

    @testset "EDMF plume, thermal + composition: the thermal part is at the plume's C_pt" begin
        # C_pt,up ln(T_up/T) + R_m,up ln(R_m,up/R_m): the second term is the composition alone,
        # so the leg of a warm moist plume minus that of the same plume at T_up = T is
        # rho_d T Sigma_aw C_pt,up ln(T_up/T) -- the dry plume's leg times C_pt,up/C_pd
        # (~1e-2 here), not the composition entropy (O(1) of the legacy leg).
        mktempdir() do tmp
            dT = pbump(0.8, 600.0, 300.0); qt = pbump(1.2e-2); qc = pbump(1.2e-3)
            Fb = plume_leg(tmp, FC; dT, qt, qc)
            Fc = plume_leg(tmp, FC; qt, qc)
            Fd = plume_leg(tmp, FC; dT)
            relT = maximum(abs.((Fb.Q .- Fc.Q) .- Fd.Q)) / maximum(abs.(Fd.Q))
            # pointwise, on the flux: (M_b - M_c)/M_d = C_pt,up/C_pd with the plume's water as
            # `_mynn_plume_sums!` maps it (equal a w on every wall: the two-wall mean; the
            # ground half at the first mish point)
            MY = Fb.m.mynn; zw = MY.zw; n = Fb.kDim
            Mb = plume_flux_fc(Fb); Mc = plume_flux_fc(Fc); Md = plume_flux_fc(Fd)
            wall(f, i) = i == 1 ? f(zw[2]) : 0.5 * (f(zw[i]) + f(zw[i + 1]))
            cpt = map(1:n) do i
                qtu = wall(qt, i); qcu = wall(qc, i); qvu = qtu - qcu; dry = 1.0 - qvu
                Cvd + (qvu / dry) * Cvv + (qcu / dry) * Cl + Rd + (qvu / dry) * Rv
            end
            act = findall(k -> abs(Md[k]) > 1.0e-2 * maximum(abs.(Md)), 1:n)
            rp = maximum(abs.((Mb[act] .- Mc[act]) ./ Md[act] .- cpt[act] ./ Cpd))
            @info "EDMF moist warm plume, equal pressure" relT rel_pointwise_Cpt = rp max_composition_part = maximum(abs.(Fc.Q)) max_fc = maximum(abs.(Fb.Q))
            @test 1.0e-3 < relT < 5.0e-2
            @test rp <= 1.0e-6
        end
    end

    # ──────────────────────────────────────────────────────────────────────────────
    # 8. Refusals and the config route
    # ──────────────────────────────────────────────────────────────────────────────
    @testset "refusals: an unknown form; :fixed_composition with the EDMF plumes is built" begin
        @test Scythe.bl_heat_flux_form(Dict{Symbol,Any}()) === :fixed_composition   # the default
        @test Scythe.bl_heat_flux_form(FC) === :fixed_composition
        @test Scythe.bl_heat_flux_form(TE) === :total_entropy
        @test_throws ErrorException Scythe.bl_heat_flux_form(
            Dict{Symbol,Any}(:bl_heat_flux_form => :liquid_water_potential_temperature))
        mktempdir() do tmp
            m, = make_mynn_tile(tmp; num_cells_k = 25,
                extra_options = Dict{Symbol,Any}(:mynn_edmf => 1,
                                                 :bl_heat_flux_form => :fixed_composition))
            @test m.mynn.edmf == 1
        end
    end

    @testset "config: physics.boundary_layer.heat_flux_form" begin
        bl(; kw...) = Scythe.RunConfig(physics = Scythe.Physics(
            boundary_layer = Scythe.BoundaryLayer(; kw...)))
        @test Scythe.BoundaryLayer().heat_flux_form === :fixed_composition   # the config default
        o, = Scythe.build_physics(bl())
        @test !haskey(o, :bl_heat_flux_form)                  # the default writes nothing
        @test Scythe.bl_heat_flux_form(o) === :fixed_composition
        o, = Scythe.build_physics(bl(heat_flux_form = :fixed_composition))
        @test !haskey(o, :bl_heat_flux_form)
        o, = Scythe.build_physics(bl(heat_flux_form = :total_entropy))
        @test o[:bl_heat_flux_form] === :total_entropy
        o, = Scythe.build_physics(bl(heat_flux_form = :total_entropy, scheme = :louis))
        @test o[:bl_heat_flux_form] === :total_entropy
        o, = Scythe.build_physics(bl(heat_flux_form = :total_entropy, scheme = :none))
        @test !haskey(o, :bl_heat_flux_form)                  # no closure, nothing to read it
        @test_throws ErrorException Scythe.validate(bl(heat_flux_form = :theta_l))
        @test Scythe.validate(bl(heat_flux_form = :fixed_composition, mynn_edmf = true)) ===
              nothing
    end

    # ──────────────────────────────────────────────────────────────────────────────
    # 9. Restarts: the form is recorded, and a restart under the other form is refused
    # ──────────────────────────────────────────────────────────────────────────────
    @testset "restart state records the form; a mismatch (or a pre-key archive under the new default) is refused" begin
        S = Scythe
        errmsg(f) = try f(); "" catch e; sprint(showerror, e) end
        mktempdir() do dir
            vars = Dict(v => i for (i, v) in enumerate(S.MC_VARS))
            bc = Dict(v => S.NeumannBC() for v in keys(vars))
            gp = S.GridParameters(geometry = "RiRk", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
                kMin = 0.0, kMax = 5000.0, num_cells_k = 20, BCL = bc, BCR = bc, BCB = bc,
                BCT = bc, vars = vars)
            ic = joinpath(dir, "3600.0.jld2")
            touch(ic)
            mk(opts) = S.ModelParameters(ts = 0.3, integration_time = 1.0, output_interval = 1.0,
                equation_set = "moist_compressible_XZ", grid_params = gp,
                initial_conditions = ic, options = opts)
            side(; kw...) = S.JLD2.jldsave(S.restart_state_path(ic); version = S.RESTART_STATE_VERSION,
                step = 10, ts = 0.3, equation_set = "moist_compressible_XZ", start_hour = NaN,
                tile_sigs = Dict{String,Any}[], si_constrained_galerkin = true, kw...)
            my(; kw...) = Dict{Symbol,Any}(:mynn => true, kw...)
            lo(; kw...) = Dict{Symbol,Any}(:louis_bl => true, kw...)
            # the resolved form: the closure's, "none" without one
            @test S._rs_bl_heat_flux_form(mk(my())) == "fixed_composition"
            @test S._rs_bl_heat_flux_form(mk(lo(bl_heat_flux_form = :total_entropy))) == "total_entropy"
            @test S._rs_bl_heat_flux_form(mk(Dict{Symbol,Any}(:bl_heat_flux_form => :total_entropy))) == "none"
            # recorded and equal: the probe goes on (to the empty tiling, which matches)
            side(bl_heat_flux_form = "fixed_composition")
            @test S.restart_state_probe(mk(my()), []) !== nothing
            @test occursin("heat-flux form",
                           errmsg(() -> S.restart_state_probe(mk(my(bl_heat_flux_form = :total_entropy)), [])))
            side(bl_heat_flux_form = "total_entropy")
            @test S.restart_state_probe(mk(lo(bl_heat_flux_form = :total_entropy)), []) !== nothing
            @test occursin("heat_flux_form = \"total_entropy\"", errmsg(() -> S.restart_state_probe(mk(lo()), [])))
            # an archive from before the key: the total-entropy leg -- refused under the new
            # default, carried when the run names the legacy form
            side()
            @test occursin("written under total_entropy", errmsg(() -> S.restart_state_probe(mk(my()), [])))
            @test S.restart_state_probe(mk(my(bl_heat_flux_form = :total_entropy)), []) !== nothing
            # no closure in this run (nothing reads the form) or in the archive: never compared
            @test S.restart_state_probe(mk(Dict{Symbol,Any}()), []) !== nothing
            side(bl_heat_flux_form = "none")
            @test S.restart_state_probe(mk(my()), []) !== nothing
        end
    end

    @testset "--resume of a tree configured before the key is refused, not silently flipped" begin
        mktempdir() do dir
            cfg = Scythe.RunConfig(physics = Scythe.Physics(
                boundary_layer = Scythe.BoundaryLayer(scheme = :louis)))
            path = joinpath(dir, "scythe_config.toml")
            Scythe.write_config(cfg, path)
            # a tree written since the key records every field: it carries its form
            @test occursin("heat_flux_form", read(path, String))
            @test Scythe._check_resume_heat_flux_form(path, Scythe.load_config(path)) === nothing
            # ...one written before it does not
            txt = join(filter(l -> !occursin("heat_flux_form", l), split(read(path, String), '\n')), '\n')
            write(path, txt)
            c2 = Scythe.load_config(path)
            @test c2.physics.boundary_layer.heat_flux_form === :fixed_composition
            @test_throws ErrorException Scythe._check_resume_heat_flux_form(path, c2)
            # no closure: nothing to flip
            cfg0 = Scythe.RunConfig(physics = Scythe.Physics(
                boundary_layer = Scythe.BoundaryLayer(scheme = :none),
                surface = Scythe.Surface(fluxes = false)))
            Scythe.write_config(cfg0, path)
            txt = join(filter(l -> !occursin("heat_flux_form", l), split(read(path, String), '\n')), '\n')
            write(path, txt)
            @test Scythe._check_resume_heat_flux_form(path, Scythe.load_config(path)) === nothing
        end
    end
end
