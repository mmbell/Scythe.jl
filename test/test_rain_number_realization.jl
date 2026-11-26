# test/test_rain_number_realization.jl -- the rain NUMBER donor: its warm sinks (the
# evaporation number loss and the self-collection loss) realized on the number donor's factor,
# as the ice number legs are (`rain_number_warm_sink`, `rain_number_realization`,
# `rain_number_realized_sink`, `_ice_donor_factors(...; knr)`).
#
# Before: `NR_SRC` carried the evaporation number loss at the FROZEN `Q̇_r` while the mass leg it
# rides on was realized on `f_qr`, so one step could draw the number past zero with the mass
# still positive (warm two-moment fixture, Δt = 2 s, RH 0.3, 1e-12 kg drops: 28 points of n_r at
# −9.2e3 m⁻³). The FV path applies the realized sources by forward Euler, so the carried state
# shows the overdraw directly; it is the assertion here.

using Test
using Scythe

include("fvw_model_fixtures.jl")

@testset "rain number donor: warm sinks realized on the number factor" begin
    tmp = mktempdir()

    @testset "rain_number_warm_sink: evaporation + the self-collection LOSS, never positive" begin
        ok = true; zero_ok = true
        for rr in (1e-9, 1e-6, 1e-3), md in (1e-13, 1e-10, 1e-7), q in (-1e-3, -1e-6, 0.0, 1e-6)
            nr = rr / md
            s = Scythe.rain_number_warm_sink(q, rr, nr, 1.0)
            ref = Scythe.rain_number_evaporation_2m(q, rr, nr) +
                  min(Scythe.rain_selfcollection_2m(rr, nr, 1.0), 0.0)
            ok &= (s === ref) && s <= 0.0
            zero_ok &= Scythe.rain_number_warm_sink(q, rr, 0.0, 1.0) === 0.0 &&
                       Scythe.rain_number_warm_sink(q, rr, -nr, 1.0) === 0.0
        end
        @test ok
        @test zero_ok
    end

    @testset "the share: every number sink on one factor, the summed draw below the reservoir" begin
        bounded = true
        for n in (1e-3, 1.0, 1e6), sink in (0.0, -1e-3, -1.0, -1e6, -1e9), ice in (0.0, 1e-2, 1e4, 1e10),
            dt in (0.15, 2.0, 60.0)
            f = Scythe.relaxation_realization(-sink + ice, n, dt)
            draw = dt * (f * (-sink) + f * ice)
            bounded &= draw <= n * (1.0 + 4.0 * eps())      # J₀: n(1 − e^{−x}), one rounding at most
        end
        @test bounded
        # the warm-only factor is the same J₀ on the warm conductance
        @test Scythe.rain_number_realization(-2.0, 1.0, 0.5) === Scythe.relaxation_realization(2.0, 1.0, 0.5)
        @test Scythe.rain_number_realization(-2.0, 0.0, 0.5) === 1.0
        @test Scythe.rain_number_realization(0.0, 1.0, 0.5) === 1.0
    end

    @testset "rain_number_realized_sink: the frozen legs replaced by their realized share" begin
        @test Scythe.rain_number_realized_sink(5.0, 1.0, -3.0) === 5.0
        @test Scythe.rain_number_realized_sink(5.0, 0.25, -4.0) == 5.0 + (0.25 - 1.0) * -4.0
    end

    @testset "_ice_donor_factors: the number donor's warm conductance is `knr`" begin
        z = Scythe._ice_empty_pre()
        hf = (mim = 0.0, nim = 0.0, mimr = 1e-4, nimr = 1e3); bg = (mbiggr = 0.0, nbiggr = 0.0)
        qc, qr, nr, dt = 1e-4, 1e-4, 1e4, 0.5
        # default knr = kev: bitwise the evaporation-only construction
        @test Scythe._ice_donor_factors(hf, bg, z, z, z, qc, qr, nr, 0.3, dt) ===
              Scythe._ice_donor_factors(hf, bg, z, z, z, qc, qr, nr, 0.3, dt; knr = 0.3)
        # a larger warm number conductance lowers f_nr only
        a = Scythe._ice_donor_factors(hf, bg, z, z, z, qc, qr, nr, 0.3, dt)
        b = Scythe._ice_donor_factors(hf, bg, z, z, z, qc, qr, nr, 0.3, dt; knr = 3.0)
        @test a[1] === b[1] && a[2] === b[2] && b[3] < a[3]
    end

    @testset "warm two-moment FV step: the carried rain number never goes negative" begin
        clean = true; drew = true
        for ts in (2.0, 5.0), rh in (0.1, 0.3), md in (1e-12, 1e-13)
            extra = Dict{Symbol,Any}(:rain_moments => 2, :rain_number_transform => :none)
            model, patch, pts, col = fvm_model(tmp, "rnr_$(ts)_$(rh)_$(md)"; mode = :fv_condensate,
                                               ts = ts, extra = extra, rh = z -> rh)
            V = model.grid_params.vars
            raw = fvm_seed!(patch, pts, model, col; amp = 0.0, wamp = 0.0, uamp = 0.0)
            raw[:, V["n_r"], 1] .= raw[:, Scythe.mc_slot(V, "rho_r"), 1] ./ md
            patch.physical .= raw
            spectralTransform!(patch); gridTransform!(patch)
            n0 = sum(raw[:, V["n_r"], 1])
            out, fp, _ = fvm_run(model, patch, 1, 1; raw = raw)
            m = findfirst(==("n_r"), fp.names)
            clean &= fp.phys_neg_pts == 0 && minimum(view(fp.sh.state, :, m)) >= 0.0
            drew &= sum(view(fp.sh.state, :, m)) < n0          # the evaporation did act
        end
        @test clean
        @test drew
    end
end
