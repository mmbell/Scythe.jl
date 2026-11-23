# test/test_ice_aggregate_reshape.jl -- the forced-aggregate RESHAPE of ISHMAEL's species 3 is
# a reassignment of the aggregate class's shape, applied as a DIRECT INCREMENT outside the AB3
# multistep (`_ice_agg_forced_shape`, `mc_ice_sources!`, `_etd_precompute_stage!`,
# `relaxation_adjustment_qss!`).
#
# The Fortran (lines 2406-2416) ASSIGNS the aggregate's volume moments each step:
#     ani = dn3/2,  cni = 0.2 ani Gamma(nu)/Gamma(nu - 1 + ds),
#     ai = ani^2 cni ni,  ci = cni^2 ani ni.
# The port used to difference that assignment against the effective tuple and divide by the
# step, `(target - eff)/dt`, and hand it to AB3 as a rate. That is a relaxation with
# lambda*dt = -1 to -1.3 for c (-0.86 for a), outside AB3's stability interval (-6/11, 0): the
# ice3 c moment flipped sign every step in a phase-locked period-2 cycle on the O01 ice arm
# (reference/session_2026-11_psd_aerosol/accept/analysis/closs/closs_point_ab3.txt), and halving
# ts did not help because a 1/dt law keeps lambda*dt fixed.
#
# The harness is a single gridpoint: the model's own source routine (`mc_ice_sources!`) and the
# model's own ETD pre-compute (`_etd_precompute_stage!`, which adds the deposition habit
# partition), integrated with the driver's multistep (`explicit_timestep`: Euler, AB2, then AB3
# 23/12, -16/12, 5/12) and the direct increments applied as `relaxation_adjustment_qss!` applies
# them. Everything but the ice3 a and c control variables is frozen (mass, number, T, p, vapour,
# the other species), so the aggregate's shape has a fixed point to reach; there is no
# transport, sedimentation or refit.
#
# The states are O01 ice-arm gridpoints (quick mode, ice_transform = :bhyp, the default MU),
# copied from reference/session_2026-11_psd_aerosol/accept/runs/*/out/*.nc.

using Test
using Scythe

module AggReshapeFixtures
using Scythe

const MU = Scythe.MC_ICE_MU_DEFAULTS[1:4]   # (q, n, a, c) widths, every species
const TAU_HF = 5.0; const TAU_ACT = 1.0; const TAU_VC = 5.0; const MAXNC = 100.0

# (T, p, rho_d, rho_v, Q_ss, rho_c, rho_r, n_r, rho_ice), then the twelve control variables
# (nu_q, nu_n, nu_a, nu_c) x species 1..3.
const STATES = (
    # O01_ice_axis t = 2700 s, (39, 41): the ice3 c slot is a NEGATIVE lobe (class L)
    (th = (253.04673393799203, 29143.842329571926, 0.39947792007188865, 0.0010956361404205269,
           3.362081269138738e-5, 0.00027269064641744596, 0.0, 9597.807099724265,
           0.002196446972497423),
     nu = (0.000792131836123513, -195228.50203584798, 5.297035503179592e-8, 5.2347895539374384e-8,
           0.0002523714634686237, 852.7385811047096, 6.543699023944638e-9, 6.506543426512917e-9,
           5.372018815657479e-5, 567.559176803646, 5.0608157202716844e-9, -4.702876506190085e-10)),
    # O01_ice_axis t = 2700 s, (38, 41): the same air, ice3 c positive (class H)
    (th = (253.05115353986676, 29144.00157317394, 0.39947265541188637, 0.00109591557297747,
           3.356882961294872e-5, 0.000271542218611271, 0.0, 9683.904392758684,
           0.0021998657697458856),
     nu = (0.0007938863778736108, -192754.20418108234, 5.300325630146381e-8, 5.237950336291842e-8,
           0.0002522601839660478, 852.6620739717699, 6.546894589211459e-9, 6.509565132430423e-9,
           5.37863245332842e-5, 572.5117902693247, 5.123871865397078e-9, 5.533406592695678e-10)),
    # O01_ice_axisF t = 2400 s, (39, 43): a thin, colder aggregate population (class H)
    (th = (233.42335155437829, 26960.965222864343, 0.4021777251889126, 0.00013291357675135156,
           -4.834150019893527e-5, 0.0, 0.0, 20.190797289368152, 2.058441282416981e-5),
     nu = (1.029198105619678e-5, 1.729382779995184e6, 4.968249248221088e-10, 4.965912786305765e-10,
           -5.964691016507752e-10, -0.10266395108334977, -1.2499840600928627e-14,
           -6.846748195660562e-16, 2.2635478364163987e-10, 4.813129198729018,
           1.5536260472970017e-13, 3.906283571217151e-15)),
)

make_S(n) = NamedTuple{Scythe.MC_SCRATCH_SLOTS}(
    ntuple(_ -> zeros(Float64, n), length(Scythe.MC_SCRATCH_SLOTS)))

const XN = (:i1q, :i1n, :i1a, :i1c, :i2q, :i2n, :i2a, :i2c, :i3q, :i3n, :i3a, :i3c)
const NUN = map(s -> Symbol(:nu_, s), XN)
const JN = map(s -> Symbol(:J_, s), XN)

"Load one ice moment as `_load_total_slot!` does under `:bhyp` (no lobe transport)."
@inline function load!(S, j::Int, nu::Float64)
    mu = MU[mod1(j, 4)]
    x = Scythe.ahyp(nu, mu)
    getfield(S, XN[j])[1] = x
    getfield(S, NUN[j])[1] = nu
    getfield(S, JN[j])[1] = Scythe.dbhyp(max(x, 0.0), mu)
    return nothing
end

"The frozen thermodynamic and liquid columns of one state (what the earlier stages write)."
function setpoint!(S, st)
    T, p, ra, rv, qss, rc, rr, nr, rice = st.th
    S.Tk[1] = T; S.p[1] = p; S.p_hPa[1] = p / 100.0; S.rho_d[1] = ra; S.rho_v[1] = rv
    S.rho_vs[1] = Scythe.rho_v_sat(T, p / 100.0); S.Q_ss[1] = qss
    S.rho_c[1] = max(rc, 0.0); S.rho_r[1] = max(rr, 0.0); S.n_r[1] = max(nr, 0.0)
    S.Q_s_i[1] = Scythe.Q_s_energy_ice(T, p, ra, rv / ra, (S.rho_c[1] + S.rho_r[1]) / ra,
                                       max(rice, 0.0) / ra)
    S.kappa_ev[1] = 0.0; S.kappa_c[1] = 0.0
    # the warm closure's columns the ETD pre-compute reads: no liquid channel here
    S.invtau_c[1] = 0.0; S.invtau_r[1] = 0.0; S.Q_s[1] = 0.0; S.Qdot[1] = 0.0
    S.Qdot_r[1] = 0.0; S.f_cloud[1] = 1.0; S.f_rain[1] = 1.0; S.Jr[1] = 1.0; S.Jc[1] = 1.0
    S.Lv[1] = Scythe.L_v(T); S.C_pt[1] = Scythe.Cpd; S.R_m[1] = Scythe.Rd
    S.C_vt[1] = Scythe.Cpd - Scythe.Rd; S.AUTO_COLL[1] = 0.0; S.Fr_z[1] = 0.0
    for j in 1:12
        load!(S, j, st.nu[j])
    end
    return nothing
end

const ETD_FLAGS = (; ice_on = true, vtrans_on = false,
                   cloud_evap_real = Scythe.CLOUD_EVAP_REALIZATION_DEFAULT,
                   census_on = false, attr_on = false, lobe_relax = false, lr_c = false,
                   lr_r = false, lr_i = false, a_lobe = 0.0)

"""The model's ice sources at the current scratch state, with the driver's default switches
(`_mc_driver_params`) and the O01 transform (`:bhyp`, default widths)."""
function sources!(S, tab, ts, stx; active = true)
    Scythe.mc_ice_sources!(S, tab, ts, MAXNC, active, true, false, true, true,
                           Scythe.CLOUD_EVAP_REALIZATION_DEFAULT, true, false, true, true,
                           TAU_HF, TAU_ACT, TAU_VC, stx, 1;
                           agg_shape_trans = true, agg_shape_mu_a = MU[3],
                           agg_shape_mu_c = MU[4])
    return nothing
end

"""One model step of the ice3 (a, c) slots at gridpoint 1: sources, the ETD pre-compute, the
multistep, then the direct increments. `H` is the 3x2 tendency history (newest first) and is
updated in place; returns the new (nu_a, nu_c)."""
function step!(S, tab, ts, t, nua, nuc, H, E, stx)
    load!(S, 11, nua); load!(S, 12, nuc)
    S.etd_lam[1] = 0.0                       # the warm stage's liquid conductance: none
    sources!(S, tab, ts, stx)
    fa = S.J_i3a[1] * S.SRC_i3a[1]           # the slot forcing (`FORCING`, no transport)
    fc = S.J_i3c[1] * S.SRC_i3c[1]
    Scythe._etd_precompute_stage!(S, E, E, E, E1, J1, stx, 1, t, ts, 1, ETD_FLAGS)
    H[3, 1] = H[2, 1]; H[3, 2] = H[2, 2]
    H[2, 1] = H[1, 1]; H[2, 2] = H[1, 2]
    H[1, 1] = fa; H[1, 2] = fc
    # `explicit_timestep`'s startup and multistep, verbatim
    if t == 1
        da = ts * fa; dc = ts * fc
    elseif t == 2
        da = (0.5 * ts) * ((3.0 * H[1, 1]) - H[2, 1])
        dc = (0.5 * ts) * ((3.0 * H[1, 2]) - H[2, 2])
    else
        da = (ts / 12.0) * ((23.0 * H[1, 1]) - (16.0 * H[2, 1]) + (5.0 * H[3, 1]))
        dc = (ts / 12.0) * ((23.0 * H[1, 2]) - (16.0 * H[2, 2]) + (5.0 * H[3, 2]))
    end
    nua += da; nuc += dc
    # `relaxation_adjustment_qss!`: the direct increments, skipped where exactly zero
    S.etd_da3[1] != 0.0 && (nua += S.etd_da3[1])
    S.etd_dc3[1] != 0.0 && (nuc += S.etd_dc3[1])
    return nua, nuc
end

const E1 = zeros(1)
const J1 = ones(1)

"Integrate `nstep` steps from `st` (optionally overriding the initial ice3 a, c). Returns traces."
function integrate(tab, st, ts, nstep; nua0 = st.nu[11], nuc0 = st.nu[12])
    S = make_S(1)
    setpoint!(S, st)
    E = zeros(1, 8)                          # the Q_ss column of expdot and its history: N = 0
    stx = zeros(1, 0)
    H = zeros(3, 2)
    ta = zeros(nstep); tc = zeros(nstep)
    nua = nua0; nuc = nuc0
    for t in 1:nstep
        nua, nuc = step!(S, tab, ts, t, nua, nuc, H, E, stx)
        ta[t] = nua; tc[t] = nuc
    end
    return ta, tc
end

"Allocations of one `step!` after a compiling call, behind a function barrier."
function step_allocations(S, tab, ts, t, nua, nuc, H, E, stx)
    step!(S, tab, ts, t, nua, nuc, H, E, stx)
    return @allocations step!(S, tab, ts, t, nua, nuc, H, E, stx)
end

end # module

@testset "ISHMAEL forced-aggregate reshape: a direct increment, not an AB3 rate" begin
    F = AggReshapeFixtures
    tab = Scythe.load_ishmael_tables_or_error()
    NSTEP = 400
    TSS = (0.15, 0.30)
    # initial ice3 (a, c) per state: as saved, and with c pushed to a deep lobe and well above
    inits(st) = ((st.nu[11], st.nu[12]), (st.nu[11], -3.0 * abs(st.nu[11])),
                 (0.5 * st.nu[11], 2.0 * abs(st.nu[11])))

    runs = [(si, ii, ts, F.integrate(tab, st, ts, NSTEP; nua0 = a0, nuc0 = c0)...)
            for (si, st) in enumerate(F.STATES) for (ii, (a0, c0)) in enumerate(inits(st))
            for ts in TSS]

    @testset "a fixed point, no sign alternation, no negative steps (a and c)" begin
        nneg = 0; nalt = 0; nconv = 0; nfin = 0
        for (si, ii, ts, ta, tc) in runs
            for tr in (ta, tc)
                h = tr[(NSTEP ÷ 2 + 1):end]
                all(isfinite, h) || (nfin += 1; continue)
                # negative control variable over the second half of the run
                nneg += count(<(0.0), h)
                # period-2 alternation: consecutive increments of opposite sign, above roundoff
                d = diff(h); sc = maximum(abs, h)
                nalt += count(k -> d[k] * d[k + 1] < 0.0 &&
                                   min(abs(d[k]), abs(d[k + 1])) > 1.0e-10 * sc,
                              1:(length(d) - 1))
                # converged: the last 20 steps move the slot by less than 1e-9 of itself
                maximum(abs, diff(h[(end - 20):end])) <= 1.0e-9 * abs(h[end]) || (nconv += 1)
            end
        end
        @test nfin == 0
        @test nneg == 0
        @test nalt == 0
        @test nconv == 0
    end

    @testset "the fixed point does not depend on ts (0.15 vs 0.30)" begin
        # What is left of a ts dependence is the O(ts) of the rates still on the multistep —
        # the var_check relaxation on tau_vc = 5 s, riming — acting for one step on top of the
        # reassignment, and the aggregation kernel's own one-step increments that set the
        # target's number: ts/tau_vc = 0.03 at 0.15 s. Measured on these states: <= 2 % (a),
        # <= 0.2 % (c), and the fixed point sits within 2 % of the forced target itself. The old
        # 1/dt law had no fixed point.
        nbad = 0
        for si in eachindex(F.STATES), ii in 1:3
            r = [x for x in runs if x[1] == si && x[2] == ii]
            for m in (4, 5)                  # a, c
                v1 = r[1][m][end]; v2 = r[2][m][end]
                abs(v1 - v2) <= 0.05 * max(abs(v1), abs(v2)) || (nbad += 1)
            end
        end
        @test nbad == 0
    end

    @testset "the fixed point is the forced target (the Fortran's assignment)" begin
        # At the end state the reshape increment alone (`mc_ice_sources!`, before the ETD
        # pre-compute adds the partition) is T(x_f) - nu: what is left is the one step of the
        # multistep rates and the partition acting on top of the reassignment.
        nbad = 0
        S = F.make_S(1); stx = zeros(1, 0)
        for (si, ii, ts, ta, tc) in runs
            F.setpoint!(S, F.STATES[si])
            F.load!(S, 11, ta[end]); F.load!(S, 12, tc[end])
            F.sources!(S, tab, ts, stx)
            abs(S.etd_da3[1]) <= 0.05 * abs(ta[end]) || (nbad += 1)
            abs(S.etd_dc3[1]) <= 0.05 * abs(tc[end]) || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "the reshape reaches the ice3 slots as a step increment, not a 1/dt rate" begin
        # Doubling the step at a frozen state: a rate held in SRC_i3a/SRC_i3c must not scale
        # as 1/dt (the old law: dt * (SRC(dt) - SRC(2dt)) ~ (target - eff)/2), and the direct
        # increment itself is dt-free to first order.
        nbad = 0
        S = F.make_S(1); stx = zeros(1, 0)
        for st in F.STATES, ts in TSS
            F.setpoint!(S, st)
            F.sources!(S, tab, ts, stx)
            sa1 = S.SRC_i3a[1]; sc1 = S.SRC_i3c[1]; da1 = S.etd_da3[1]; dc1 = S.etd_dc3[1]
            F.sources!(S, tab, 2.0 * ts, stx)
            sa2 = S.SRC_i3a[1]; sc2 = S.SRC_i3c[1]; da2 = S.etd_da3[1]; dc2 = S.etd_dc3[1]
            (da1 != 0.0 && dc1 != 0.0) || (nbad += 1)          # it fires on these states
            ts * abs(sa1 - sa2) <= 0.05 * abs(da1) || (nbad += 1)
            ts * abs(sc1 - sc2) <= 0.05 * abs(dc1) || (nbad += 1)
            abs(da1 - da2) <= 0.1 * abs(da1) || (nbad += 1)
            abs(dc1 - dc2) <= 0.1 * abs(dc1) || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "the increment is zero wherever the reshape does not fire" begin
        nbad = 0
        S = F.make_S(1); stx = zeros(1, 0)
        for st in F.STATES, ts in TSS
            T = st.th[1]
            for case in 1:4
                th = case == 1 ? (Scythe.T_0 + 2.0, st.th[2:end]...) : st.th   # above T_0
                nu = case == 2 ? ntuple(_ -> 0.0, 12) :                       # no ice at all
                     case == 3 ? ntuple(j -> j in (9, 10, 11, 12) ? 0.0 : st.nu[j], 12) :
                     st.nu                                                     # no ice3 only
                s2 = (th = th, nu = nu)
                F.setpoint!(S, s2)
                fill!(S.etd_da3, NaN); fill!(S.etd_dc3, NaN)
                F.sources!(S, tab, ts, stx; active = case != 4)  # 4: condensation off
                if case == 3
                    # ice3 empty but ice1/2 aggregate INTO it: the reshape may fire (that is
                    # the first aggregate), and when it does the slots hold a finite number
                    isfinite(S.etd_da3[1]) && isfinite(S.etd_dc3[1]) || (nbad += 1)
                else
                    (S.etd_da3[1] === 0.0 && S.etd_dc3[1] === 0.0) || (nbad += 1)
                end
            end
        end
        @test nbad == 0
    end

    @testset "zero allocations" begin
        S = F.make_S(1); stx = zeros(1, 0); E = zeros(1, 8); H = zeros(3, 2)
        st = F.STATES[1]
        F.setpoint!(S, st)
        @test F.step_allocations(S, tab, 0.15, 3, st.nu[11], st.nu[12], H, E, stx) == 0
    end
end
