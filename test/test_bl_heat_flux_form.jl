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
# entropy. `dz s_t` contains `sum_k s_hat_k dz q_k` (`s_hat_v = s_v - R_v`,
# `s_hat_l = C_l ln(T/T_0)`), and the water legs already carry each species' energy `e_k`
# with its own flux, so the latent energy of the mixed water reaches `E_t` twice. The ANCHOR
# testsets below reproduce that on the unchanged code path (no key = `:total_entropy`) through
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
    function tile(tmp; louis = false, form = Dict{Symbol,Any}(), lapse = 0.0)
        opts = merge(louis ? Dict{Symbol,Any}(:louis_bl => true) : Dict{Symbol,Any}(), form)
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
                for (lab, form) in ((:legacy, Dict{Symbol,Any}()), (:fc, FC))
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
                for (lab, form) in ((:legacy, Dict{Symbol,Any}()), (:fc, FC))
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
                for (lab, form) in ((:legacy, Dict{Symbol,Any}()), (:fc, FC))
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
                for form in (Dict{Symbol,Any}(), FC)
                    m, p, mo, gpo, z, col = tile(tmp; louis, form, lapse = 0.004)
                    set_thermo!(m, p, mo, gpo.kDim, z; rest = true)
                    r = heat_leg(m, p, gpo.kDim; louis)
                    @test maximum(r.K) > 0.0
                    @test all(iszero, r.Q)
                end
            end
        end

        # ──────────────────────────────────────────────────────────────────────────
        # 4. Off = legacy, bitwise
        # ──────────────────────────────────────────────────────────────────────────
        @testset "$name, :total_entropy spelled out is the absent key, bitwise" begin
            mktempdir() do tmp
                X = Dict{Symbol,Any}()
                for (lab, form) in ((:absent, Dict{Symbol,Any}()), (:named, TE))
                    m, p, mo, gpo, z, col = tile(tmp; louis, form, lapse = 0.004)
                    set_thermo!(m, p, mo, gpo.kDim, z; rv = bump(3.0e-3), rc = bump(2.0e-4),
                                dT = bump(0.5))
                    step_all!(m, p, gpo.kDim)
                    X[lab] = copy(m.expdot_n)
                end
                @test X[:absent] == X[:named]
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
    # 7. Refusals and the config route
    # ──────────────────────────────────────────────────────────────────────────────
    @testset "refusals: an unknown form; :fixed_composition with the EDMF plumes" begin
        @test Scythe.bl_heat_flux_form(Dict{Symbol,Any}()) === :total_entropy
        @test Scythe.bl_heat_flux_form(FC) === :fixed_composition
        @test_throws ErrorException Scythe.bl_heat_flux_form(
            Dict{Symbol,Any}(:bl_heat_flux_form => :liquid_water_potential_temperature))
        mktempdir() do tmp
            @test_throws ErrorException make_mynn_tile(tmp; num_cells_k = 25,
                extra_options = Dict{Symbol,Any}(:mynn_edmf => 1,
                                                 :bl_heat_flux_form => :fixed_composition))
        end
    end

    @testset "config: physics.boundary_layer.heat_flux_form" begin
        bl(; kw...) = Scythe.RunConfig(physics = Scythe.Physics(
            boundary_layer = Scythe.BoundaryLayer(; kw...)))
        o, = Scythe.build_physics(bl())
        @test !haskey(o, :bl_heat_flux_form)                  # the default writes nothing
        o, = Scythe.build_physics(bl(heat_flux_form = :fixed_composition))
        @test o[:bl_heat_flux_form] === :fixed_composition
        o, = Scythe.build_physics(bl(heat_flux_form = :fixed_composition, scheme = :louis))
        @test o[:bl_heat_flux_form] === :fixed_composition
        @test_throws ErrorException Scythe.validate(bl(heat_flux_form = :theta_l))
        @test_throws ErrorException Scythe.validate(bl(heat_flux_form = :fixed_composition,
                                                       mynn_edmf = true))
    end
end
