# test/test_cloud_gate.jl -- the cloud channel's existence threshold (user decision 2026-11-27).
#
# Before: the cloud channel was open only for q_c > 1e-8 kg/kg (a pre-ISHMAEL threshold of
# e2546ba, 2025-05-25) or, below it, for nucleation at S > 1e-4; a trace cloud in subsaturated
# air could not evaporate, and in the evaporating branch a 1 um droplet count below 1 cm^-3
# shut the channel too. Under the FV transport such trace cloud piled up from the ground to the
# lid (2585 of 2585 cloudy points at 48 h of the FV RCE run).
# Now:
#   * evaporation acts for ANY q_c > 0, on the 1 um droplet count, so the conductance goes
#     smoothly to zero with the cloud;
#   * the nucleation branch (q_c below the nucleation threshold, S > 1e-4) is condensation-only,
#     at state n and in the step-mean;
#   * the rain-condensation gate keeps its value under its own name.

using Test
using Scythe
using Printf

include("fvw_model_fixtures.jl")

@testset "cloud channel: evaporation for any cloud, nucleation condensation-only" begin
    Tk = 280.0; p = 800.0; rd = 1.0
    rvs = Scythe.rho_v_sat(Tk, p)
    rates(qss, rc; rr = 0.0) = Scythe.qss_condensation_rates(qss, rvs + qss, rc, rr, rd, Tk, p, 0.5, 0.5, 1.0e-3)

    @testset "evaporation is continuous across the old 1e-8 threshold and acts on trace cloud" begin
        qss = -0.3 * rvs                                   # RH 0.7
        lo = rates(qss, 1.0e-8 * (1 - 1e-9) * rd)
        hi = rates(qss, 1.0e-8 * (1 + 1e-9) * rd)
        @test lo[1] < 0.0 && hi[1] < 0.0
        @test abs(lo[1] / hi[1] - 1) < 1e-6
        for qc in (1.0e-10, 1.0e-9, 5.0e-9, 1.0e-12)
            @test rates(qss, qc * rd)[1] < 0.0              # trace cloud evaporates
        end
        # smooth to zero with the cloud: the rate is proportional to q_c at 1 um drops
        r1 = rates(qss, 1.0e-12)[1]; r2 = rates(qss, 2.0e-12)[1]
        @test abs(r2 / r1 - 2) < 1e-9
        @test rates(qss, 0.0)[1] == 0.0
        @test rates(qss, -1.0e-9)[1] == 0.0                 # a negative cell exchanges nothing
    end

    @testset "nucleation: condensation at state n, never evaporation in the step-mean" begin
        qss = 2.0e-4 * rvs                                  # S = 2e-4 > 1e-4
        r = rates(qss, 1.0e-10 * rd)
        @test r[1] > 0.0                                    # nucleation condenses
        # a negative cell in supersaturated air is refilled by nucleation (q_c = max(rho_c,0)/rho_d = 0)
        @test rates(qss, -1.0e-9)[1] > 0.0
        # the step-mean: a nucleation-only channel that turns over the step gives no evaporation
        @test Scythe.cloud_nucleation_only(r[1], 1.0e-10) === true
        @test Scythe.cloud_nucleation_only(r[1], 5.0e-8) === false     # growth on existing cloud
        @test Scythe.cloud_nucleation_only(-1.0e-12, 1.0e-10) === false
    end

    @testset "the rain-condensation gate: its own name, the same value and behaviour" begin
        @test Scythe.RAIN_CONDENSATION_QC_GATE == 1.0e-8
        @test Scythe.CLOUD_NUCLEATION_QC == 1.0e-8
        # rain-only, supersaturated: no condensation onto rain without cloud
        r = rates(1.0e-4 * rvs, 0.0; rr = 1.0e-4)
        @test r[2] == 0.0
        # rain-only, subsaturated: evaporation unconditional
        @test rates(-0.3 * rvs, 0.0; rr = 1.0e-4)[2] < 0.0
    end

    @testset "trace cloud in subsaturated air drains over a few steps, never negative (FV)" begin
        tmp = mktempdir()
        for qc0 in (1.0e-10, 1.0e-9, 5.0e-9)
            model, patch, pts, col = fvm_model(tmp, "tr$(qc0)"; mode = :fv_condensate,
                                               precipitation = false, rh = z -> 0.7)
            raw = fvm_seed!(patch, pts, model, col; qconst = qc0, wamp = 0.0, uamp = 0.0)
            w = fvm_weights(model, patch)
            m0 = sum(w .* raw[:, Scythe.mc_slot(model.grid_params.vars, "rho_c"), 1])
            out, fp, _ = fvm_run(model, patch, 1, 6; raw = raw)
            m6 = sum(w .* view(fp.sh.state, :, 1))
            @printf("  trace cloud q_c = %.0e: remaining after 6 steps %.2e of the initial; post-physics negatives %d; min %.2e\n",
                    qc0, m6 / m0, fp.phys_neg_pts, minimum(view(fp.sh.state, :, 1)))
            @test m6 / m0 < 1e-3
            @test fp.phys_neg_pts == 0 && minimum(view(fp.sh.state, :, 1)) >= 0.0
        end
    end
end
