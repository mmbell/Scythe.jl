# test/test_ice_melt_coefficients.jl -- the two ISHMAEL melting-coefficient options, both
# default ON (corrections of the original scheme); an explicit false = the Fortran-faithful
# port, bit for bit:
#
#   options[:ice_prandtl_cp]        the heat ventilation's Prandtl number is mu c_p/k_a
#                                   (ishmael_prandtl) instead of the Fortran's mu/(rho_a k_a)
#                                   (ishmael_prandtl_fortran; module_mp_jensen_ishmael.F:1020);
#   options[:ice_melt_capacitance]  the melting rate's size factor is 4 pi n Cbar on the
#                                   distribution-mean capacitance (capacitance_gamma) instead
#                                   of 2 pi n nu max(a_n, c_n) (F:1539-1541).
#
# The yardstick is the steady heat balance of a melting particle with its surface at T_0,
#
#     L_f dm/dt = -4 pi C [k_a f_h (T - T_0) + L_v D_v f_v (rho_v - rho_vs(T_0))],
#
# C = r for a sphere, f = 0.78 + 0.308 N^(1/3) Re^(1/2) with N = Pr (heat) or Sc (vapor).
# The rate is linear in the radius, so a population of spheres of mean radius rbar = nu a_n
# melts at n times the rate of one sphere of radius rbar when f_h, f_v are the population's.

using Test
using Scythe
using SpecialFunctions: gamma
import Springsteel.Thermodynamics: Cpd, Cpv

@testset "ISHMAEL melting coefficients (ice_prandtl_cp, ice_melt_capacitance)" begin
    S = Scythe
    NU = S.ISHMAEL_NU
    T0 = S.ISHMAEL_T0
    visc(T) = 1.496e-6 * T^1.5 / (T + 120.0)              # the scheme's mu (F:1015)
    cond(T) = 2.3823e-2 + (7.1177e-5 * (T - S.T_0))        # the scheme's k_a (F:1018)

    @testset "the Prandtl number: about 0.7 with c_p, about 9e-4 without" begin
        T = 273.15; mu = visc(T); kt = cond(T)
        pr_dry = S.ishmael_prandtl(mu, Cpd, kt)
        @test 0.70 <= pr_dry <= 0.74                        # air at 0 C: 0.71-0.72
        @test pr_dry == (mu * Cpd) / kt
        # the model's moist-air c_p: the gas phase, dry air and vapor
        @test S.moist_air_cp(1.0, 0.0) == Cpd
        cpm = S.moist_air_cp(0.75, 0.015)
        @test cpm ≈ (0.75 * Cpd + 0.015 * Cpv) / 0.765 rtol = 1e-15
        @test Cpd < cpm < 1.03 * Cpd
        @test 0.70 <= S.ishmael_prandtl(mu, cpm, kt) <= 0.75
        # 20 C: still ~0.7 (the weak temperature dependence of mu c_p / k)
        @test 0.69 <= S.ishmael_prandtl(visc(293.15), Cpd, cond(293.15)) <= 0.74
        # the Fortran's quantity: Pr/(rho_a c_p), three orders smaller
        npr = S.ishmael_prandtl_fortran(mu, 0.75, kt)
        @test npr == mu / (0.75 * kt)
        @test 8.0e-4 <= npr <= 1.1e-3
        @test npr * 0.75 * Cpd ≈ pr_dry rtol = 1e-14
    end

    # A population of dense spheres, number-mean diameter 3 mm (graupel / small-hail-like, as
    # the O01 ice arm carries into the melting layer): a_n = c_n, delta* = 1, rho = 920.
    T = T0 + 5.0; p_hPa = 600.0
    rhoair = 0.74
    mu = visc(T); kt = cond(T)
    dv = 1.0e-4 * S.vapor_diffusivity(T, p_hPa)
    xxlv = S.L_v(T); xxlf = S.L_f(T)
    rv = S.rho_v_sat(T, p_hPa)                               # saturated air at T
    qv = rv / rhoair
    qs0 = S.rho_v_sat(S.T_0, p_hPa) / rhoair
    nsch = mu / (rhoair * dv)
    cpm = S.moist_air_cp(rhoair, rv)
    pr = S.ishmael_prandtl(mu, cpm, kt)
    npr = S.ishmael_prandtl_fortran(mu, rhoair, kt)
    a_n = 1.5e-3 / NU                                        # mean radius nu a_n = 1.5 mm
    rhobar = 920.0; ds = 1.0; alphstr = 1.0
    nim3 = 50.0                                              # 50 m^-3
    ni = nim3 / rhoair
    g3 = gamma(NU + 3.0) * S.ISHMAEL_I_GAMMNU
    qi = ni * rhobar * S.ISHMAEL_FOURTHIRDSPI * a_n^3 * g3
    ai = ni * a_n^3 * g3; ci = ai
    coef(n) = S.ishmael_vapor_coefficients(a_n, a_n, ds, NU, S.ISHMAEL_I_GAMMNU, alphstr,
                                           rhobar, rhoair, mu, nsch, n)
    Nre = S.ishmael_fall_speeds(a_n, a_n, ds, NU, S.ISHMAEL_I_GAMMNU, alphstr, rhobar,
                                rhoair, mu).Nre
    vf = coef(npr); vp = coef(pr)
    melt(fh, fv; kw...) = S.ishmael_melting(T, ni, a_n, a_n, ds, rhobar, qi, ai, ci, kt, fh,
                                            rhoair, xxlv, dv, fv, qs0, qv, xxlf, 0.0, 0.0, 0.0,
                                            0.15, alphstr, S.ISHMAEL_GAMMNU, S.ISHMAEL_I_GAMMNU,
                                            S.ISHMAEL_FOURTHIRDSPI; reservoir_caps = false, kw...)

    @testset "heat ventilation at the Reynolds number of 3 mm graupel" begin
        @test 300.0 <= Nre <= 3000.0                         # Re of a mm-size dense sphere
        # the textbook fit 0.78 + 0.308 Pr^(1/3) Re^(1/2), which is the kernel's own branch
        fh_y = 0.78 + 0.308 * cbrt(pr) * sqrt(Nre)
        @test vp.fh ≈ fh_y rtol = 1e-12
        @test 5.0 <= vp.fh <= 15.0
        # heat and vapor ventilation are of one size when both numbers are physical
        @test 0.85 <= vp.fh / vp.fv <= 1.25
        # the Fortran's quantity collapses it
        @test 1.2 <= vf.fh <= 2.2
        @test vp.fh > 3.0 * vf.fh
        # f_v and the capacitance do not read the Prandtl number
        @test vp.fv === vf.fv && vp.Cbar === vf.Cbar
        # spheres: the distribution-mean capacitance is the mean radius
        @test vp.Cbar ≈ NU * a_n rtol = 2e-3
        println("  ice melt coefficients: Re = $(round(Nre; digits = 1)), Pr = $(round(pr; digits = 4)) " *
                "(Fortran npr = $(round(npr; sigdigits = 3))), f_h = $(round(vp.fh; digits = 2)) " *
                "(Fortran $(round(vf.fh; digits = 2))), f_v = $(round(vp.fv; digits = 2)), " *
                "Cbar/(nu a_n) = $(round(vp.Cbar / (NU * a_n); digits = 5))")
    end

    @testset "off: the Fortran's rate, bit for bit" begin
        m0 = melt(vf.fh, vf.fv)
        @test m0 === melt(vf.fh, vf.fv; capacitance = NaN)
        want = 2.0 * S.ISHMAEL_PI * (kt * vf.fh * (T0 - T) + rhoair * xxlv * dv * vf.fv * (qs0 - qv)) /
               xxlf * (ni * NU * max(a_n, a_n))
        @test m0.qmlt === want
        @test m0.qmlt < 0.0
        @test m0.nmlt === ni * m0.qmlt / qi
        # below T_0: nothing, either way
        cold = S.ishmael_melting(T0 - 1.0, ni, a_n, a_n, ds, rhobar, qi, ai, ci, kt, vp.fh,
                                 rhoair, xxlv, dv, vp.fv, qs0, qv, xxlf, 0.0, 0.0, 0.0, 0.15,
                                 alphstr, S.ISHMAEL_GAMMNU, S.ISHMAEL_I_GAMMNU,
                                 S.ISHMAEL_FOURTHIRDSPI; reservoir_caps = false,
                                 capacitance = vp.Cbar)
        @test cold === (qmlt = 0.0, nmlt = 0.0, amlt = 0.0, cmlt = 0.0)
    end

    @testset "both on: the ventilated heat balance of the sphere population" begin
        m2 = melt(vp.fh, vp.fv; capacitance = vp.Cbar)
        rbar = NU * a_n
        # (a) the heat balance with the kernel's own coefficients, on the capacitance: exact
        # (the scheme's own value of pi, `ISHMAEL_PI`, for the identity; the true one below)
        hb(fh, fv, C; PI = pi) = -4.0 * PI * C * (kt * fh * (T - T0) + xxlv * dv * fv * (rv - rhoair * qs0)) / xxlf
        @test m2.qmlt ≈ ni * hb(vp.fh, vp.fv, vp.Cbar; PI = S.ISHMAEL_PI) rtol = 1e-13
        # (b) the independent yardstick: one sphere of the mean radius, textbook coefficients
        # for heat AND vapor (the kernel's vapor branch is 0.86 + 0.28 X, 7 % below 0.78 +
        # 0.308 X at this Reynolds number). Stated tolerance: 10 %.
        fy(n) = 0.78 + 0.308 * cbrt(n) * sqrt(Nre)
        yard = ni * hb(fy(pr), fy(nsch), rbar)
        @test isapprox(m2.qmlt, yard; rtol = 0.10)
        # ...and to 0.5 % for the conduction term alone (air saturated at T_0: no vapor term),
        # where the only differences are Cbar against rbar and the kernel's T_0
        mc = S.ishmael_melting(T, ni, a_n, a_n, ds, rhobar, qi, ai, ci, kt, vp.fh, rhoair, xxlv,
                               dv, vp.fv, qs0, qs0, xxlf, 0.0, 0.0, 0.0, 0.15, alphstr,
                               S.ISHMAEL_GAMMNU, S.ISHMAEL_I_GAMMNU, S.ISHMAEL_FOURTHIRDSPI;
                               reservoir_caps = false, capacitance = vp.Cbar)
        yc = ni * (-4.0 * pi * rbar * kt * fy(pr) * (T - T0) / xxlf)
        @test isapprox(mc.qmlt, yc; rtol = 5e-3)
        # against the faithful rate: the geometry alone is a factor 2 for spheres, the
        # Prandtl number alone raises the conduction term by f_h(Pr)/f_h(npr)
        m0 = melt(vf.fh, vf.fv)
        mg = melt(vf.fh, vf.fv; capacitance = vf.Cbar)
        mp = melt(vp.fh, vp.fv)
        @test mg.qmlt / m0.qmlt ≈ 2.0 * vp.Cbar / rbar rtol = 1e-13
        @test 1.99 <= mg.qmlt / m0.qmlt <= 2.01
        @test mp.qmlt / m0.qmlt > 1.2
        @test m0.qmlt / yard < 0.45                         # the faithful rate: well under half
        # number leaves in proportion to mass in every arm; the axis legs follow the mass
        for m in (m0, mg, mp, m2)
            @test m.nmlt ≈ ni * m.qmlt / qi rtol = 1e-14
            @test m.amlt < 0.0 && m.cmlt < 0.0
        end
        println("  ice melt coefficients: melt rate / yardstick: faithful $(round(m0.qmlt / yard; digits = 3)), " *
                "geometry only $(round(mg.qmlt / yard; digits = 3)), Prandtl only $(round(mp.qmlt / yard; digits = 3)), " *
                "both $(round(m2.qmlt / yard; digits = 3))")
    end

    # ── the host: one column of mc_ice_sources! ─────────────────────────────────────────
    make_S(n) = NamedTuple{S.MC_SCRATCH_SLOTS}(ntuple(_ -> zeros(Float64, n), length(S.MC_SCRATCH_SLOTS)))
    tab = S.load_ishmael_tables_or_error()
    # level 1: the melting spheres above; level 2: the same ice at -8 C in cloud (riming,
    # deposition; no melting); level 3: no ice
    function column(; kw...)
        Sc = make_S(3)
        for (k, (Tk, rc)) in enumerate(((T, 0.0), (T0 - 8.0, 5.0e-4), (T, 0.0)))
            p = 100.0 * p_hPa
            rvs = S.rho_v_sat(Tk, p_hPa)
            Sc.Tk[k] = Tk; Sc.p[k] = p; Sc.p_hPa[k] = p_hPa; Sc.rho_d[k] = rhoair
            Sc.rho_vs[k] = rvs; Sc.rho_v[k] = rvs; Sc.Q_ss[k] = 0.0; Sc.rho_c[k] = rc
            Sc.Q_s[k] = S.Q_s_energy(Tk, p, rhoair, rvs / rhoair, rc / rhoair, 0.0)
            Sc.Q_s_i[k] = S.Q_s_energy_ice(Tk, p, rhoair, rvs / rhoair, rc / rhoair, qi)
            Sc.f_cloud[k] = 1.0; Sc.f_rain[k] = 1.0; Sc.f_nrain[k] = 1.0
            Sc.Jc[k] = 1.0; Sc.Jr[k] = 1.0
            if k < 3
                Sc.i1q[k] = qi * rhoair; Sc.i1n[k] = nim3
                Sc.i1a[k] = ai * rhoair; Sc.i1c[k] = ci * rhoair
                Sc.nu_i1q[k] = Sc.i1q[k]; Sc.nu_i1n[k] = Sc.i1n[k]
                Sc.nu_i1a[k] = Sc.i1a[k]; Sc.nu_i1c[k] = Sc.i1c[k]
            end
            for f in (:J_i1q, :J_i1n, :J_i1a, :J_i1c, :J_i2q, :J_i2n, :J_i2a, :J_i2c,
                      :J_i3q, :J_i3n, :J_i3a, :J_i3c)
                getfield(Sc, f)[k] = 1.0
            end
        end
        S.mc_ice_sources!(Sc, tab, 0.15, 100.0, true, true, false, true, true, true, true, false,
                          true, true, 5.0, 1.0, 5.0, zeros(1, 0), 1;
                          agg_shape_trans = false, agg_shape_mu_a = 1e-16, agg_shape_mu_c = 1e-16,
                          kw...)
        return Sc
    end
    same(a, b) = all(reinterpret(UInt64, getfield(a, f)) == reinterpret(UInt64, getfield(b, f))
                     for f in S.MC_SCRATCH_SLOTS)

    @testset "mc_ice_sources!: on is the default, bitwise; on moves melting only where it should" begin
        @test S.ICE_PRANDTL_CP_DEFAULT === true && S.ICE_MELT_CAPACITANCE_DEFAULT === true
        c0 = column(; prandtl_cp = false, melt_capacitance = false)     # the original scheme
        cg = column(; prandtl_cp = false, melt_capacitance = true)
        cp = column(; prandtl_cp = true, melt_capacitance = false)
        c2 = column(; prandtl_cp = true, melt_capacitance = true)
        @test same(c2, column())                                        # the default call
        @test !same(c0, column())
        # level 1 melts: ice mass to rain, in every arm
        for c in (c0, cg, cp, c2)
            @test c.SRC_i1q[1] < 0.0
            @test c.SRC_i1n[1] < 0.0
            @test c.ICE_R[1] ≈ -c.SRC_i1q[1] rtol = 1e-12      # the melt exchange closes
        end
        # the melting rate through the realized donor factor: faster with either option
        # (spheres: the geometry alone is a factor 2 before the J0 realization)
        @test 1.9 <= cg.SRC_i1q[1] / c0.SRC_i1q[1] <= 2.01
        @test cp.SRC_i1q[1] / c0.SRC_i1q[1] > 1.2
        @test c2.SRC_i1q[1] / c0.SRC_i1q[1] > cg.SRC_i1q[1] / c0.SRC_i1q[1]
        @test c2.SRC_i1q[1] / c0.SRC_i1q[1] > cp.SRC_i1q[1] / c0.SRC_i1q[1]
        # level 2 (below T_0): the geometry option changes nothing at all
        for f in S.MC_SCRATCH_SLOTS
            a = getfield(c0, f); b = getfield(cg, f)
            @test reinterpret(UInt64, a[2:3]) == reinterpret(UInt64, b[2:3])
        end
        # ...and the Prandtl option leaves the deposition channel alone (it does not read f_h)
        @test cp.invtau_i1[2] === c0.invtau_i1[2]
        @test cp.Qdot_i1[2] === c0.Qdot_i1[2]
        @test c0.invtau_i1[2] > 0.0
        # level 3 (no ice): untouched
        @test c2.SRC_i1q[3] === 0.0 && c0.SRC_i1q[3] === 0.0
    end

    @testset "the wet-growth limit reads the same f_h (the Prandtl option's second consumer)" begin
        # just below T_0 the limit is small, so there is a rime rate that is dry growth at the
        # corrected f_h and wet growth at the Fortran's
        Tw = T0 - 1.0
        qvw = S.rho_v_sat(Tw, p_hPa) / rhoair
        rni = NU * a_n
        wetg(fh) = 2.0 * S.ISHMAEL_PI * (ni * NU * 2.0 * rni) *
                   (kt * fh * (T0 - Tw) + rhoair * S.L_v(Tw) * dv * vp.fv * (qs0 - qvw)) /
                   (S.L_f(Tw) + S.ISHMAEL_CPW * (Tw - T0))
        @test wetg(vp.fh) > wetg(vf.fh) > 0.0
        rime = 0.5 * (wetg(vp.fh) + wetg(vf.fh)) * rhoair
        chk(fh) = S.ishmael_wet_growth_check(NU, Tw, rhoair, S.L_v(Tw), S.L_f(Tw), qvw, dv, kt,
                                             qs0, vp.fv, fh, rime, rni, ni)
        @test chk(vp.fh) === true                           # dry growth
        @test chk(vf.fh) === false                          # wet growth
    end

    @testset "the option and config surface" begin
        @test S.KNOWN_OPTION_KEYS[:ice_prandtl_cp][1] === Bool
        @test S.KNOWN_OPTION_KEYS[:ice_melt_capacitance][1] === Bool
        @test S.OWNED_OPTION_KEYS[:ice_prandtl_cp] == "physics.microphysics.ice_prandtl_cp"
        @test S.OWNED_OPTION_KEYS[:ice_melt_capacitance] == "physics.microphysics.ice_melt_capacitance"
        mktempdir() do dir
            # default: both on, no option key (the library default), the keys in the record
            c0 = S.load_config(set = ["output.dir=$(dir)"])
            @test c0.physics.microphysics.ice_prandtl_cp === true
            @test c0.physics.microphysics.ice_melt_capacitance === true
            @test S.Microphysics().ice_prandtl_cp === S.ICE_PRANDTL_CP_DEFAULT
            @test S.Microphysics().ice_melt_capacitance === S.ICE_MELT_CAPACITANCE_DEFAULT
            o0, _ = S.build_physics(c0)
            @test !haskey(o0, :ice_prandtl_cp) && !haskey(o0, :ice_melt_capacitance)
            @test S.ice_prandtl_cp(o0) === true && S.ice_melt_capacitance(o0) === true
            t0 = S.canonical_toml(c0)
            @test occursin("ice_prandtl_cp = true", t0) && occursin("ice_melt_capacitance = true", t0)
            # off: an explicit false, each key alone
            c1 = S.load_config(set = ["output.dir=$(dir)", "physics.microphysics.ice_prandtl_cp=false"])
            o1, _ = S.build_physics(c1)
            @test o1[:ice_prandtl_cp] === false && !haskey(o1, :ice_melt_capacitance)
            @test S.ice_prandtl_cp(o1) === false && S.ice_melt_capacitance(o1) === true
            c2 = S.load_config(set = ["output.dir=$(dir)", "physics.microphysics.ice_prandtl_cp=false",
                                      "physics.microphysics.ice_melt_capacitance=false"])
            o2, _ = S.build_physics(c2)
            @test o2[:ice_prandtl_cp] === false && o2[:ice_melt_capacitance] === false
            @test S.ice_prandtl_cp(o2) === false && S.ice_melt_capacitance(o2) === false
            @test occursin("ice_prandtl_cp = false", S.canonical_toml(c2))
            @test S.load_config(S.write_config(c2, joinpath(dir, "melt.toml"))) == c2
            @test S.config_hash(c2) != S.config_hash(c0)
            @test S.config_hash(c1) != S.config_hash(c0)
            @test S.config_hash(c0) == S.config_hash(S.load_config(S.write_config(c0, joinpath(dir, "on.toml"))))
            # the keys are owned: refused in [extra.options]
            @test_throws Exception S.load_config(set = ["output.dir=$(dir)", "extra.options.ice_prandtl_cp=false"])
        end
    end

    # A run restarted under another melting formulation is not a continuation: the restart
    # state records the resolved pair and a mismatch is refused (as si_constrained_galerkin).
    @testset "restart: a mismatched melting formulation is refused" begin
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
            icy(; kw...) = Dict{Symbol,Any}(:ice_microphysics => :ishmael, :rain_moments => 2, kw...)
            # the resolved pair: the options where ice runs, false where it does not
            @test S._rs_ice_melt(mk(icy())) == (ice_prandtl_cp = true, ice_melt_capacitance = true)
            @test S._rs_ice_melt(mk(icy(ice_prandtl_cp = false))) ==
                  (ice_prandtl_cp = false, ice_melt_capacitance = true)
            @test S._rs_ice_melt(mk(Dict{Symbol,Any}())) ==
                  (ice_prandtl_cp = false, ice_melt_capacitance = false)
            # recorded and equal: the probe goes on (to the empty tiling, which matches)
            side(ice_prandtl_cp = true, ice_melt_capacitance = true)
            @test S.restart_state_probe(mk(icy()), []) !== nothing
            @test occursin("ice_prandtl_cp", errmsg(() -> S.restart_state_probe(mk(icy(ice_prandtl_cp = false)), [])))
            @test occursin("ice_melt_capacitance",
                           errmsg(() -> S.restart_state_probe(mk(icy(ice_melt_capacitance = false)), [])))
            side(ice_prandtl_cp = false, ice_melt_capacitance = false)
            @test S.restart_state_probe(mk(icy(ice_prandtl_cp = false, ice_melt_capacitance = false)), []) !== nothing
            @test occursin("ice_prandtl_cp", errmsg(() -> S.restart_state_probe(mk(icy()), [])))
            # a sidecar from before the keys: the original coefficients (ice), nothing to
            # mismatch without ice
            side()
            @test S.restart_state_probe(mk(icy(ice_prandtl_cp = false, ice_melt_capacitance = false)), []) !== nothing
            @test occursin("ice_", errmsg(() -> S.restart_state_probe(mk(icy()), [])))
            @test S.restart_state_probe(mk(Dict{Symbol,Any}()), []) !== nothing
            # an ice-free archive restarts under either setting of the (unread) options
            side(ice_prandtl_cp = false, ice_melt_capacitance = false)
            @test S.restart_state_probe(mk(Dict{Symbol,Any}(:ice_prandtl_cp => true)), []) !== nothing
        end
    end
end
