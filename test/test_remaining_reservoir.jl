# test/test_remaining_reservoir.jl -- the step-mean phase-change sinks realized on the
# REMAINING reservoir (`remaining_reservoir_draw`).
#
# The ETD pre-compute's step-mean evaporation `q̄_c` (and the rain's `q̄_r`, the ice's
# sublimation `q̄_k`) is set by the vapor deficit over the step; the donor factor the other
# sinks of the reservoir were realized on is built from the FROZEN state-n rate. Two ways that
# leaves the sum unbounded, both measured on the FV RCE run (2026-11-27, a trace cloud of
# 1.06e-10 kg/m3 at 14.4 km taken to -1.93e-10):
#   * a sign flip: condensing at state n (the evaporation is not in κ_tot at all), evaporating
#     in the step-mean;
#   * a step-mean evaporation several times the frozen rate, which J₀(κ_tot Δt) built on the
#     frozen rate does not bound.
# The cure realizes the step-mean sink LAST, on what the reservoir's other realized sinks leave:
# `rate·J₀(κΔt)`, `κ = |rate|/rem`, so `Δt|rate|J₀ = rem(1 − e^{−κΔt}) < rem` for every Δt.

using Test
using Scythe
using Printf

@testset "step-mean sinks on the remaining reservoir" begin
    R(r, rem, dt) = Scythe.remaining_reservoir_draw(r, rem, dt)
    J0f(rate, res, dt) = Scythe.relaxation_realization(rate, res, dt)
    ts = 0.5

    @testset "the probe case: a sign flip on a trace cloud with a freezing sink" begin
        rho_c = 1.0565456674052192e-10
        frz = 2.0109e-11            # the realized freezing draw (ICE_C = -frz)
        qbar = -5.7812e-10          # step-mean evaporation, 2.7 reservoirs over the step
        # today: the evaporation is not in κ_tot (state-n rate condensing), so its factor is the
        # freezing-only J₀, ≈ 1, and the cloud goes negative
        f_today = J0f(frz, rho_c, ts)
        today = rho_c + ts * (-frz) + ts * Scythe.cloud_evap_realized(qbar, f_today)
        @test today < 0.0
        # the remaining-reservoir realization
        rem = rho_c + ts * (-frz)
        d = R(qbar, rem, ts)
        @test d < 0.0 && rem + ts * d >= 0.0
        @test -ts * d <= rem
    end

    @testset "evaporation the only sink; all sinks together bounded" begin
        for rho in (1e-12, 1e-10, 1e-8, 1e-6, 1e-3), qb in (-1e-14, -1e-10, -1e-6, -1.0),
            dt in (0.15, 0.5, 2.0, 600.0)
            @test rho + dt * R(qb, rho, dt) >= 0.0
        end
        # evaporation + freezing + autoconversion + riming: the other three realized on their
        # one factor first (as the driver does), the evaporation on what they leave
        # (dt up to 0.5 s at κ = 9 /s: κΔt ≤ 4.5. Past κΔt ≈ 37 the OTHER sinks' own
        # J₀(κΔt) saturates and their realized draw can exceed the reservoir by an ulp: an
        # existing rounding, not the evaporation's; see the E3 notes.)
        for rho in (1e-11, 1e-9, 1e-6), dt in (0.15, 0.5)
            auto = 3.0 * rho; frz = 2.0 * rho; rime = 4.0 * rho          # /s, all huge
            k = (auto + frz + rime) / rho
            f = J0f(k * rho, rho, dt)
            others = (auto + frz + rime) * f
            rem = rho + dt * (-others)
            @test rem > 0.0
            d = R(-10.0 * rho, rem, dt)
            @test rem + dt * d >= 0.0 && dt * (others - d) <= rho * (1 + 4eps())
        end
    end

    @testset "non-flip: step-mean evaporation several times the frozen rate" begin
        rho = 1.0e-10; qdot_n = -1.0e-10; qbar = 10.0 * qdot_n
        f_today = J0f(-qdot_n, rho, ts)                      # κ_tot on the frozen rate
        today = rho + ts * Scythe.cloud_evap_realized(qbar, f_today)
        @test today < 0.0                                    # today's construction overdraws
        @test rho + ts * R(qbar, rho, ts) >= 0.0             # the remaining-reservoir one does not
    end

    @testset "condensation untouched; an empty or negative remainder draws nothing" begin
        @test R(3.0e-9, 1.0e-10, ts) === 3.0e-9
        @test R(0.0, 1.0e-10, ts) === 0.0
        @test R(-1.0e-9, 0.0, ts) === 0.0
        @test R(-1.0e-9, -2.0e-12, ts) === 0.0               # a carried overdraw: no further draw
    end

    @testset "rain and ice sign flips: the same construction, the driver's remainders" begin
        # rain condensing at n, evaporating over the step: realized on rho_r + Δt(AUTO_COLL +
        # ICE_R) (autoconversion a source, the ice collection a sink); ice depositing at n,
        # sublimating over the step: on rho_i + Δt·SRC_i (the realized ISHMAEL sources/sinks)
        for (rho, src, qb) in ((1e-12, 5e-13, -1e-10), (1e-10, -1e-11, -1e-9), (2e-9, 0.0, -1e-8))
            rem = rho + ts * src
            d = Scythe.remaining_reservoir_flip(qb, false, rem, ts)
            @test rem + ts * d >= 0.0 && d <= 0.0
            # where the sink IS in the state-n factor (not a flip) the realized value is kept
            @test Scythe.remaining_reservoir_flip(qb, true, rem, ts) === qb
        end
        # a flip with nothing left: no draw
        @test Scythe.remaining_reservoir_flip(-1e-9, false, -1e-15, ts) === 0.0
        @test Scythe.remaining_reservoir_flip(2e-9, false, 1e-10, ts) === 2e-9
    end

    @testset "saturated J0 on the clipped path: an ulp guard on the rate, never the state" begin
        rho = 2.903e-38; dt = 0.5
        rate = -rho * Scythe.relaxation_realization(120.0 * rho, rho, dt) * 120.0
        g = Scythe.reservoir_ulp_guard(rate, rho, dt)
        @test rho + dt * g >= 0.0 && abs(g - rate) <= 8 * eps(abs(rate))
        @test Scythe.reservoir_ulp_guard(-1.0, 1.0e-3, 0.5) === -1.0      # more than rounding: left
        @test Scythe.reservoir_ulp_guard(1.0e-9, 0.0, 0.5) === 1.0e-9
    end

    @testset "ice-stage riming debit: the per-donor J0 rule, f x the nominal component" begin
        # FV RCE probe (2026-11-28): rain 3.252874e-12 at κΔt ≈ 22. The PASS-TWO riming debit
        # was 1 + 7.5e-8 reservoirs (it is nonlinear in the collection, so it is not exactly
        # the factor times what is in κ); the liquid is now debited with exactly f x the
        # nominal (pass-one) component, which J0 bounds by construction.
        rho = 3.252874e-12; dt = 0.5; kdt = 22.0
        prdr0 = (kdt / dt) * rho                       # the nominal riming in κ (density units)
        f = J0f(prdr0, rho, dt)
        D2 = (rho / dt) * (1 + 7.5e-8)                 # the pass two's debit
        @test rho - dt * D2 < 0.0                      # the debit 33cdcbe found
        d = Scythe.ice_stage_rime_debit(f, prdr0, D2)
        @test d === f * prdr0
        @test rho - dt * d >= 0.0                      # the probe's rain stays >= 0
        # the stiff limit takes the reservoir to rounding (and never below zero)
        for kdt in (40.0, 1.0e3, 1.0e12), rho in (1.0e-30, 3.0e-12, 1.0e-4)
            p0 = (kdt / dt) * rho
            dd = Scythe.ice_stage_rime_debit(J0f(p0, rho, dt), p0, p0)
            s = Scythe.ice_stage_ulp_scale(dd, rho, dt)
            @test rho - dt * (s * dd) >= 0.0
            @test rho - dt * (s * dd) <= 8 * eps(rho)
        end
        # the two zero cases, explicitly: no pass-two collection means no partner to book a
        # debit to (0, whatever the nominal), and no nominal component means f x 0 = 0
        @test Scythe.ice_stage_rime_debit(0.7, 1.0e-9, 0.0) === 0.0
        @test Scythe.ice_stage_rime_debit(0.7, 0.0, 1.0e-9) === 0.0
        @test Scythe.ice_stage_rime_debit(1.0, 0.0, 0.0) === 0.0
    end

    @testset "ice-stage ulp scale: rounding only, anything larger stays visible" begin
        rho = 1.0e-10; dt = 0.5
        @test Scythe.ice_stage_ulp_scale(0.0, rho, dt) === 1.0
        @test Scythe.ice_stage_ulp_scale(0.5 * rho / dt, rho, dt) === 1.0     # unsaturated
        sink = (rho / dt) * (1 + 2 * eps())                                 # an ulp over
        s = Scythe.ice_stage_ulp_scale(sink, rho, dt)
        @test s < 1.0 && 1.0 - s < 1.0e-14 && rho - dt * (s * sink) >= 0.0
        @test Scythe.ice_stage_ulp_scale((rho / dt) * (1 + 1.0e-6), rho, dt) === 1.0
        @test Scythe.ice_stage_ulp_scale(1.0, -1.0e-12, dt) === 1.0         # a carried negative
    end

    @testset "ice a/c net sinks on their own reservoirs: the melting probe case" begin
        # T = 281.8 K, i2_a = 6.427957e-20, SRC_i2a = -1.7616e-19 /s: 1.37 reservoirs per step
        a = 6.427957e-20; src = -1.7616e-19; dt = 0.5
        @test a + dt * src < 0.0                                      # today
        r = Scythe.remaining_reservoir_draw(src, a, dt)
        @test a + dt * r >= 0.0
        # ordinary melting (κΔt = 1e-3): the habit ratio a/c is unchanged when a and c melt
        # in proportion, and each moment's draw moves by O(κΔt/2)
        a0 = 1.0e-12; c0 = 2.0e-12; k = 2.0e-3
        ra = Scythe.remaining_reservoir_draw(-k * a0, a0, dt); rc = Scythe.remaining_reservoir_draw(-k * c0, c0, dt)
        @test isapprox((a0 + dt * ra) / (c0 + dt * rc), a0 / c0; rtol = 1e-14)
        @test 0.0 < 1 - ra / (-k * a0) < 1e-3
    end

    @testset "non-flip rain evaporation / sublimation several times the frozen rate overdraws today" begin
        # the rain's and the ice's step-mean sink carry the frozen-rate factor inside their
        # conductance: realized = f·q̄ with f = J0(κ_frozen Δt); a step-mean 10x the frozen rate
        # on a trace reservoir overdraws it, so E1 is extended to every unclipped sink
        for rho in (1.0e-12, 1.0e-10)
            qdot_n = -rho; qbar = 10.0 * qdot_n
            f = J0f(-qdot_n, rho, ts)
            @test rho + ts * (f * qbar) < 0.0
            @test rho + ts * R(f * qbar, rho, ts) >= 0.0
        end
    end

    @testset "converges to the rate as Δt → 0" begin
        rho = 1.0e-6; qb = -1.0e-9
        @test abs(R(qb, rho, 1e-6) / qb - 1) < 1e-8
    end
end
