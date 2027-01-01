# Published benchmark target values and tolerances.
#
# Format: "case" => Dict("diagnostic" => (target, atol_full, atol_quick, source))
#
# Full-mode tolerances are wider than the inter-reference-model spread reported
# in the papers (Scythe is a spectral-transform model; the references are finite
# difference codes) and are the paper-grade validation criteria. Quick-mode
# tolerances are routine-regression guards: they span the measured coarse-grid
# behavior of both equation-set stages (tuned 2026-06 from converged quick
# runs), so a quick failure means "the solution moved", not "differs from the
# paper". The primitive equation stage (--stage pe) uses the quick tolerances.
# Tight version-to-version regression is enforced separately by the committed
# reference comparison at rel 1e-6.
#
# Sources:
# - Straka et al. (1993), Int. J. Numer. Methods Fluids 17, 1-22.
#   Table IV: 200-m statistics; REFC25 row is the 25-m compressible reference
#   sampled at 200 m (front location 15537.44 m, theta'_min -9.77375 K).
#   Table V: 25-m extrema (REFC: u 36.46/-15.19, w 12.93/-15.95 m/s);
#   REFC/REFS/REFQ spread is a few percent.
# - Bryan & Fritsch (2002), Mon. Wea. Rev. 130, 2917-2928.
#   Fig. 1 (dry, 100 m): theta' max 2.07178 / min -0.144409 K,
#   w max 14.5396 / min -8.58069 m/s.
#   Fig. 3 (moist, theta_e=320 K, r_t=0.020): theta_e' max 4.09521 /
#   min -0.305695 K, w max 15.713 / min -9.92698 m/s.

const BENCHMARK_EXPECTED = Dict{String,Dict{String,Tuple{Float64,Float64,Float64,String}}}(
    "straka93" => Dict(
        "min_theta_p"    => (-9.77,    0.3, 1.5, "Straka93 Table V REFC (25 m)"),
        "max_theta_p"    => (0.0,      0.5, 1.0, "Straka93 Table V REFC"),
        "max_u"          => (36.46,    2.0, 6.0, "Straka93 Table V REFC"),
        "min_u"          => (-15.19,   2.0, 6.0, "Straka93 Table V REFC"),
        "max_w"          => (12.93,    1.5, 3.0, "Straka93 Table V REFC"),
        "min_w"          => (-15.95,   1.5, 3.0, "Straka93 Table V REFC"),
        "front_location" => (15537.44, 250.0, 750.0, "Straka93 Table IV REFC25"),
    ),
    # The RiRk grid's own QUICK window set (load_targets prefers "<key>_quick_<grid>" in quick
    # mode; full mode on RiRk, and every RZ stage, read the paper windows above). The 200 m
    # quick grid cannot reach the paper's 25 m min_w, and the B-spline vertical's quick value
    # sits further from it than the Chebyshev's. Measured 2026-12-10 at dbc014a (--mode
    # quick): mc rirk -11.79; mc rz -15.10 and pe-rho_d rz -14.81 (both within the paper
    # window); full mc rirk -15.73. Every other window is the paper window (the measured
    # rirk quick values all sit inside them).
    "straka93_quick_rirk" => Dict(
        "min_theta_p"    => (-9.77,    0.3, 1.5, "Straka93 Table V REFC (25 m)"),
        "max_theta_p"    => (0.0,      0.5, 1.0, "Straka93 Table V REFC"),
        "max_u"          => (36.46,    2.0, 6.0, "Straka93 Table V REFC"),
        "min_u"          => (-15.19,   2.0, 6.0, "Straka93 Table V REFC"),
        "max_w"          => (12.93,    1.5, 3.0, "Straka93 Table V REFC"),
        "min_w"          => (-11.79,   1.5, 1.5, "RiRk quick re-centred: measured 2026-12-10 at dbc014a (mc rirk quick -11.79), author's decision 2026-12-11; was -15.95 +- 3.0 (Straka93 Table V REFC, 25 m)"),
        "front_location" => (15537.44, 250.0, 750.0, "Straka93 Table IV REFC25"),
    ),
    "bf02_dry" => Dict(
        "max_theta_p" => (2.07178,   0.15, 0.5, "BF02 Fig. 1a (100 m)"),
        "min_theta_p" => (-0.144409, 0.10, 0.3, "BF02 Fig. 1a"),
        "max_w"       => (14.5396,   0.75, 5.5, "BF02 Fig. 1b"),
        "min_w"       => (-8.58069,  0.75, 2.0, "BF02 Fig. 1b"),
    ),
    "bf02_moist" => Dict(
        "max_theta_e_p" => (4.09521,   0.3, 2.5, "BF02 Fig. 3a (100 m)"),
        "min_theta_e_p" => (-0.305695, 0.2, 1.5, "BF02 Fig. 3a"),
        "max_w"         => (15.713,    1.0, 5.5, "BF02 Fig. 3b"),
        "min_w"         => (-9.92698,  1.0, 3.0, "BF02 Fig. 3b"),
    ),
    # O01 warm rain: sanity WINDOWS, RE-SEEDED 2026-07-29 from the two runs that
    # define the shipped configuration of that date — prognostic rho_c (the phantom-
    # cloud fix) and the regime-blended vapor retrieval as the default
    # (reference/HANDOFF_VAPOR_RETRIEVAL.md). The previous seeds (2026-07-13,
    # re-validated 2026-07-15: peak 55, max rho_r 8.5, max w 9.0, onset 24, accum
    # 1.05) predate both and had been FAILING on accum_rainfall_mm and max_rho_r_gm3
    # ever since prognostic rho_c; the storm rains more and holds more rain now.
    #
    # The measurements the windows are built from, both --stage mc --grid rirk:
    #   quick (2 km / 250 m): peak 59.94, onset 23 min, max w 9.87,
    #                         max rho_r 13.12, accum 2.500   (2026-07-29)
    #   quick re-measured 2026-10-20 on e81e00e (EOS temperature, J0 cloud evaporation,
    #                         energy partners, natural walls, MYNN water closure):
    #                         peak 45.96, onset 23 min, max w 11.42, max rho_r 9.50, accum 3.02
    #                         -- the peak-rain window is re-centered on it (author decision
    #                         2026-10-20); the regression CSV quick_mc_rirk_final.csv is re-seeded.
    #   quick re-measured 2026-10-22 on ccbbdea (rho_t RETIRED: derived anchor rho_d + sum alpha nu,
    #                         vapor nu_v in slot 3, exchange closure, affine-defect refit partner,
    #                         Stage L off, no vapor nudge): peak 35.92, onset 23, max w 4.39,
    #                         max rho_r 6.84, accum 3.06 -- max_w and max_rho_r windows re-centered
    #                         (the old updraft was fed by the nudge returning the cloud-edge refit
    #                         ring to the vapor; the slot anchor with the nudge off gives w 4.25);
    #                         CSV re-seeded with the nu_v column in slot 3.
    #   full  (500 m / 83 m): peak 121.88, onset 31 min, max w 17.29,
    #                         max rho_r 14.76, accum 3.200   (2026-07-29; NOT re-run on e81e00e --
    #                         the re-centered peak window will need the full value when it is)
    # The mc stage always takes the QUICK tolerance (load_targets), so each window
    # must span BOTH resolutions, and the resolution sensitivity is the same one
    # O01 reports in his own Dx = 1 vs 2 km comparison (Fig. 6: ~125 vs ~75
    # g m^-2 s^-1) — which the pair above now brackets almost exactly. The equation
    # set, tau_r microphysics closure (no separate Qevap), humidified-Dunion
    # sounding and single non-nested grid all differ from Ooyama (2001), so only
    # comparable magnitude and timing are enforced here; tight version-to-version
    # regression comes from the committed reference CSVs.
    # Ocean warm bubble (benchmarks/ocean_warm_bubble.jl, MYNN-EDMF plan S1): mesoscale bubble
    # over a fixed-SST ocean with surface fluxes and the boundary layer ON. No published target;
    # an EMPTY window set (the harness then runs zero targets) until the accepted control run
    # seeds "the solution moved" guards.
    "ocean_warm_bubble" => Dict{String,Tuple{Float64,Float64,Float64,String}}(),
    # FILTER-DEFAULTS RE-SEED (2026-12, RESEED_LIST_filterdefaults.txt): every quick O01 arm
    # (warm, ice, axisymmetric) now runs at ts = 0.5 s with the spline filter held per unit time
    # (l_q 1.75 at T_ref = 1 s, applied 1.559) and wt_substeps auto (benchmarks/common/harness.jl
    # o01_numerics). The weaker filter roughly doubles peak rain and rain maxima; the windows
    # below are re-centred on the quick runs with tolerances scaled with the centre.
    # SCYTHE_O01_NUMERICS=legacy reproduces the previous references (git b1952a4), not these.
    "o01_rainfall" => Dict(
        "peak_rain_rate_gm2s" => (156.7, 57.0, 65.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 156.71, tolerances scaled with the centre; was 96.1 +- 35.0/40.0"),
        "max_rho_r_gm3"       => (18.2, 6.2, 7.7, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 18.25, tolerances scaled with the centre; was 11.8 +- 4.0/5.0"),
        "max_w"               => (4.8, 3.5, 4.8, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 4.80, tolerances scaled with the centre; was 5.5 +- 4.0/5.5"),
        "rain_onset_min"      => (20.0, 6.0, 8.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 20, tolerances kept (minutes); was 17.0; O01 Fig. 6 ~25-40 min"),
        "accum_rainfall_mm"   => (4.2, 1.1, 1.3, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 4.19, tolerances scaled with the centre; was 3.9 +- 1.0/1.2"),
    ),
    # FULL-mode warm windows (load_targets prefers "<key>_full" in full mode; before
    # 2026-12-13 full mode read the quick o01_rainfall windows above, so the accepted full
    # onset of 31 min failed the quick 20 +- 8 window). Centred on the full run accepted by
    # the author 2026-12-13: made at c9de872, clean tree, default numerics, 2 workers x 2
    # threads, `SCYTHE_BENCH_TAG=_v2defaults_warm julia -t 1 --project=. benchmarks/o01_rainfall.jl
    # --mode full --stage mc --grid rirk --workers 2 --worker-threads 2`. Measured: peak 178.04,
    # max_rho_r 20.26, max_w 8.09, onset 31, accum 3.684. Widths are the o01_rainfall quick
    # widths, carried over unchanged (both columns; stage mc reads the quick column), and are
    # PROVISIONAL: one run, to be revisited after repeat runs. The rtol-1e-6 diagnostics
    # reference (full_mc_rirk_diagnostics.csv) is the tight gate.
    "o01_rainfall_full" => Dict(
        "peak_rain_rate_gm2s" => (178.0, 57.0, 65.0, "ACCEPTED by the author 2026-12-13, full/mc/rirk warm run at c9de872 (clean tree, default numerics preset, ts 0.15 s, 2 workers x 2 threads; reference/session_2026-11_psd_aerosol/o01_full_v2defaults/warm); widths PROVISIONAL (carried over from the quick o01_rainfall set) pending repeat runs"),
        "max_rho_r_gm3"       => (20.3, 6.2, 7.7, "ACCEPTED by the author 2026-12-13, full/mc/rirk warm run at c9de872 (clean tree, default numerics preset, ts 0.15 s, 2 workers x 2 threads; reference/session_2026-11_psd_aerosol/o01_full_v2defaults/warm); widths PROVISIONAL (carried over from the quick o01_rainfall set) pending repeat runs"),
        "max_w"               => (13.1, 5.7, 7.8, "ACCEPTED by the author 2027-01-01 with the dg_limiter = subcell / wt_ratio_reconstruction = continuous defaults on Julia 1.13.6 (value at 3600 s 13.125; the run maximum moved 41.74 -> 41.96; reference/session_2026-11_psd_aerosol/reseed_113_flip), widths scaled with the centre; was 8.1 - 3.5 / + 4.8, ACCEPTED 2026-12-13, full/mc/rirk warm run at c9de872 (clean tree, default numerics preset, ts 0.15 s, 2 workers x 2 threads; reference/session_2026-11_psd_aerosol/o01_full_v2defaults/warm); widths PROVISIONAL (carried over from the quick o01_rainfall set) pending repeat runs"),
        "rain_onset_min"      => (31.0, 6.0, 8.0, "ACCEPTED by the author 2026-12-13, full/mc/rirk warm run at c9de872 (clean tree, default numerics preset, ts 0.15 s, 2 workers x 2 threads; reference/session_2026-11_psd_aerosol/o01_full_v2defaults/warm); widths PROVISIONAL (carried over from the quick o01_rainfall set) pending repeat runs"),
        "accum_rainfall_mm"   => (3.68, 1.1, 1.3, "ACCEPTED by the author 2026-12-13, full/mc/rirk warm run at c9de872 (clean tree, default numerics preset, ts 0.15 s, 2 workers x 2 threads; reference/session_2026-11_psd_aerosol/o01_full_v2defaults/warm); widths PROVISIONAL (carried over from the quick o01_rainfall set) pending repeat runs"),
    ),
    # Axisymmetric-cylinder O01 at large mean radius (r in [1000, 1150] km, f = 0):
    # the metric terms are O(dx/r) ~ 0.2%, so the rain windows WERE the o01_rainfall
    # quick values; the tangential wind must stay identically zero (no source with
    # f = 0 and v0 = 0), which validates the 9-var cylindrical machinery.
    #
    # DELIBERATELY NOT RE-SEEDED WITH o01_rainfall ON 2026-07-29, and the mirror above
    # is now broken. A quick run of this case under the same shipped configuration as
    # the o01_rainfall re-seed measures peak 43.24, onset 22 min, max w 4.63,
    # max rho_r 6.84, accum 3.791 — against o01_rainfall's quick 59.94 / 23 / 9.87 /
    # 13.12 / 2.500. The two cases tracked each other to ~2 % as recently as
    # 2026-07-16 (1.377 / 5.79 / 9.93 / 27.7 / 24 there against 1.37 / 5.8 / 10.1 /
    # 27.9 / 24 here), so this is a DIVERGENCE that appeared on the prognostic-rho_c
    # branch, not a metric-term effect, and it is a measurement to explain rather than
    # a window to move: the cylindrical storm now has less than half the peak updraft
    # and rains 50 % more. This case's committed field reference
    # (o01_axisym/quick_mc_rirk_final.csv, 2026-07-16) is stale for the same reason —
    # it has no rho_c column at all, so compare_reference throws on it. Both are left
    # for the axisym owner; the values below are the untouched 2026-07-13 seeds.
    # Ice arm (SCYTHE_O01_ICE=1 + SCYTHE_O01_RAIN_MOMENTS=2): arm-qualified key, looked up
    # via load_targets(name, opts; arm="ice") -> "o01_rainfall_ice" (benchmarks/common/
    # harness.jl). EMPTY on purpose (seeded 2026-08-19, values to follow at S9 close-out):
    # the ice port (S8, 1357f81) only runs to the glaciation-onset divergence at t ~ 1031 s
    # so far, which is not a stable configuration to draw sanity windows from yet. DO NOT
    # borrow the warm o01_rainfall windows above -- the ice arm's rain/rain-number/ice
    # control-variable transforms and the ice thermodynamics (rho_i in the temperature
    # retrieval, mixture heat capacities, entropy, rho_t budget) make it a different run,
    # and load_targets() will not fall back to the base case for exactly that reason: an
    # armed run against this empty entry gets zero targets, not a spurious pass/fail.
    # Seeded 2026-08-20 from the first full-3600 s production ice run (Stage B closed:
    # per-donor exact realization, ts=0.15, cloud :bhyp, two-moment rain — commits
    # e95d980/a4707ae; reference quick_mc_rirk_ice_final.csv from the same run). Rain
    # windows are the warm arm's diagnostics re-centered on the ice arm's own values
    # (the WBF pathway moves rain production: accum 3.41 vs warm 2.48). Ice windows
    # anchor the physical gates: ice above the freezing level (~4.7 km on Dunion) and
    # only falling through below it; species maxima within a factor ~2. The n_i maxima
    # are DELIBERATELY not windowed: max_n_i1 reads 8.5e14 /L — a number-without-mass
    # transient (per-crystal ~5e-21 kg) of the transport-decorrelation family recorded
    # at the S9 close-out; window it only after that family is addressed.
    # FULL-mode ice windows (load_targets prefers "<key>_full" in full mode). Seeded from
    # the accepted 2026-09-01 full run (the author's overnight run on the Stage D physics;
    # fields/movie review: physical anvil at the tropopause, transient downburst ice below
    # the melting level, ~0.1 mg/m^3 lid trace excluded by the ice_top cap). The arm
    # reproduces bitwise on the same code (FINDINGS 5n; the 4d' spread was a code-state
    # confound), so these are physics-drift guards, not realization spread; the rtol-1e-6
    # diagnostics reference is the tight gate. Tolerances copied from the quick set (both
    # columns; stage mc reads the quick column).
    # RE-SEEDED 2026-12-13 (replaces the 2026-09-01 centres): centred on the full ice run
    # accepted by the author 2026-12-13, made at c9de872, clean tree, default numerics preset,
    # `SCYTHE_BENCH_TAG=_v2defaults_ice SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2 julia -t 1
    # --project=. benchmarks/o01_rainfall.jl --mode full --stage mc --grid rirk --workers 2
    # --worker-threads 2` (reference/session_2026-11_psd_aerosol/o01_full_v2defaults/ice). The
    # 2026-09-01 windows (Stage D physics, old filter defaults) no longer bracket the v2.0.0
    # storm (peak rain 215 vs 84.8, max_w 12.3 vs 6.4, max_rho_r 31.9 vs 15.7 ...). Widths:
    # the 2026-09-01 widths, carried over where the centre moved by < 1.5x; where a centre
    # grew by >= 1.5x (peak rain, max_rho_r, max_w, max_rho_i1, max_rho_i2) the width is
    # scaled with the centre (old width x new/old centre, the 2026-12-08 reseed precedent),
    # because the old absolute width would be a 12-15 % window on the new centre, tighter in
    # relative terms than anything the repo has used. The ice arm is sensitive at rounding
    # level, so all widths are PROVISIONAL: one run, to be revisited after repeat runs.
    # Tolerances in both columns (stage mc reads the quick column).
    "o01_rainfall_ice_full" => Dict(
        "peak_rain_rate_gm2s" => (215.0, 76.0, 91.0, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 84.8 +- 25.0/30.0 (widths scaled x2.54)"),
        "max_rho_r_gm3" => (31.9, 7.1, 8.1, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 15.7 +- 3.5/4.0 (widths scaled x2.03)"),
        "max_w" => (12.3, 5.9, 6.7, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 6.4 +- 3.0/3.5 (widths scaled x1.92)"),
        "rain_onset_min" => (31.0, 6.0, 8.0, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 26.0 +- 6.0/8.0 (widths kept)"),
        "accum_rainfall_mm" => (1.95, 1.2, 1.4, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 0.90 +- 1.2/1.4 (widths kept)"),
        "max_ice_water_path_mm" => (3.45, 1.5, 1.8, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 4.63 +- 1.5/1.8 (widths kept)"),
        "ice_base_km" => (1.72, 1.5, 1.5, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 2.63 +- 1.5 (widths kept; 1 %-of-peak threshold diagnostic that jumps between nearby runs)"),
        "ice_top_km" => (17.6, 2.5, 2.5, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 19.97 +- 2.5 (widths kept; scan capped at 20 km)"),
        "max_rho_i1_gm3" => (17.0, 3.8, 4.4, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 10.04 +- 2.0/2.3 (widths scaled x1.69)"),
        "max_rho_i2_gm3" => (18.4, 5.1, 5.9, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 7.13 +- 2.0/2.3 (widths scaled x2.58)"),
        "max_rho_i3_gm3" => (0.58, 1.7, 2.0, "re-seeded 2026-12-13 from the accepted full ice run at c9de872 (clean tree, default numerics, SCYTHE_O01_ICE=1 SCYTHE_O01_RAIN_MOMENTS=2, 2 workers x 2 threads); was 1.08 +- 1.7/2.0 (widths kept, already wider than the value)"),
    ),
    "o01_rainfall_ice" => Dict(
        # Re-centered 2026-08-31 on the Stage D seeding run (tag stageD_final_reseed):
        # donor bounds sealed (aggregation, evaporation, ice-number legs), the population
        # and minimum-crystal reconciliations in, Bigg/self-collection phantom-DSD gates
        # in, seed :local. First RESOLVED ice arm (ice1 ts/tau 0.96, 0 past 1); the
        # number-without-mass family is CLOSED (max_n_i1 1.8e5 /L vs 8.5e14 pre-Stage-D)
        # — n_i windows are now drawable, an author decision recorded for the next stage.
        # Old (2026-08-20) centers were drawn on the pre-reconciliation physics whose ice
        # cloud was ~70% number-less mass (FINDINGS §5e); tolerances kept.
        "peak_rain_rate_gm2s"   => (219.0, 66.0, 79.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 219.00, tolerances scaled with the centre; was 83.1 +- 25.0/30.0 (old configuration 83.12)"),
        "max_rho_r_gm3"         => (24.8, 8.3, 9.5, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 24.79, tolerances scaled with the centre; was 10.4 +- 3.5/4.0 (old configuration 10.42)"),
        "max_w"                 => (6.3, 3.3, 3.9, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 6.33, tolerances scaled with the centre; was 5.7 +- 3.0/3.5 (old configuration 5.73)"),
        "rain_onset_min"        => (23.0, 6.0, 8.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 23, tolerances kept (minutes); was 20.0 (old configuration 20)"),
        "accum_rainfall_mm"     => (3.24, 1.1, 1.3, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 3.24, tolerances scaled with the centre; was 3.5 +- 1.2/1.4 (old configuration 3.51)"),
        "max_ice_water_path_mm" => (2.5, 1.7, 2.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 2.50, tolerances scaled with the centre; was 2.25 +- 1.5/1.8 (old configuration 2.21)"),
        "ice_base_km"           => (2.35, 2.35, 2.35, "UPPER BOUND ONLY (author decision 2026-12-08): the window 0-4.7 km is the ground to the 0C level (~4.7 km), i.e. the check is that ice exists and its base is below the freezing level; ice below 0C is accepted as physical. The diagnostic is a 1 %-of-peak threshold that jumps between nearby runs (0.88-3.28 km over the step_convergence and lq_ladder arms), so no centre is checked. Filter-defaults quick value 3.22 (RESEED_LIST_filterdefaults.txt); was 3.2 +- 2.3"),
        "ice_top_km"            => (16.9, 2.6, 2.6, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 16.88, tolerances scaled with the centre; was 16.0 +- 2.5/2.5 (old configuration 15.97)"),
        "max_rho_i1_gm3"        => (20.6, 9.6, 11.1, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 20.61, tolerances scaled with the centre; was 12.4 +- 5.8/6.7 (old configuration 12.43)"),
        "max_rho_i2_gm3"        => (19.2, 8.3, 9.5, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 19.20, tolerances scaled with the centre; was 14.4 +- 6.2/7.1 (old configuration 14.40)"),
        "max_rho_i3_gm3"        => (0.037, 1.7, 2.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 0.037, tolerances kept (already wider than the value); was 0.02 (old configuration 0.020)"),
    ),
    # Nested 3-level arm (--nests 3): its OWN windows, looked up by the nest-qualified
    # key in run_nested_benchmark. Two reasons it cannot borrow the single-grid windows
    # above: (1) max_w/min_w are the RUN-MAXIMUM over all snapshots on the nested arm
    # (user decision 2026-07-14) vs the final snapshot on the single grid — a different
    # unit (the single grid's own run-maximum is 65.1 m/s against its reported
    # final-time 16.5); (2) the fine nests resolve the convective core (1|0.5|0.25 km
    # since 82a0fde), which legitimately rains ~25% more than the 500 m single grid.
    # Centers/spreads from the four preserved nested full runs 2026-07-22..08-20
    # (n3_stage5_pre, n3_ladder_none, n3_ladder_bhyp, and the 2026-08-20 re-seed):
    # accum 3.85-4.05, max_rho_r 19.9-21.3, max_w 41.9-44.6 — family spread ~5%.
    # PROVISIONAL: author review at the S9 close-out.
    "o01_rainfall_n3" => Dict(
        "peak_rain_rate_gm2s" => (175.0, 50.0, 60.0, "seeded 2026-08-20 (nested family; single-grid full 118 + refinement)"),
        "max_rho_r_gm3"       => (20.5,  4.0,  5.0,  "seeded 2026-08-20 (nested family 19.9-21.3)"),
        "max_w"               => (43.0,  8.0, 10.0,  "seeded 2026-08-20 (RUN-MAX definition; family 41.9-44.6)"),
        "rain_onset_min"      => (26.0,  6.0,  8.0,  "seeded 2026-08-20 (family 24-25; single grid 23-31)"),
        "accum_rainfall_mm"   => (3.95,  1.0,  1.2,  "seeded 2026-08-20 (nested family 3.85-4.05)"),
    ),
    "o01_axisym" => Dict(
        "peak_rain_rate_gm2s" => (139.7, 58.0, 58.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 139.70, tolerances scaled with the centre; was 83.7 +- 35.0/35.0"),
        "max_rho_r_gm3"       => (16.3, 6.3, 6.3, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 16.32, tolerances scaled with the centre; was 10.4 +- 4.0/4.0"),
        "max_w"               => (5.4, 3.8, 3.8, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 5.37, tolerances scaled with the centre; was 5.7 +- 4.0/4.0"),
        "rain_onset_min"      => (19.0, 6.0, 8.0, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 19, tolerances kept (minutes); was 17.0"),
        "accum_rainfall_mm"   => (3.9, 0.56, 0.67, "ACCEPTED by the author 2026-12-08, v2.0.0 (filter per unit time: l_q 1.75 at T_ref 1 s, ts 0.5 s, wt_substeps auto) (RESEED_LIST_filterdefaults.txt): quick 3.92, tolerances scaled with the centre; was 3.5 +- 0.5/0.6"),
        "max_abs_v"           => (0.0,  1.0e-12, 1.0e-12, "v has no source at f = 0, v0 = 0"),
    ),
)
