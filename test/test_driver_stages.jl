# test/test_driver_stages.jl -- the BITWISE GATE of the moist-compressible driver refactor
# (Stream B, reference/HANDOFF_DRIVER_COMPILE_CLIFF.md direction A): `mc_driver!` is split by
# physical stage into `@noinline` functions on plain arrays (src/mc_driver_stages.jl), and
# every split must leave the answer bit for bit what the inline driver produced.
#
# The captures were seeded at bdb0b48 (the inline driver, before any stage was moved) and are
# NEVER re-seeded by the refactor (the three step-2 arms were added at 85e3743 and the two
# step-3 arms at d8b03a2, each bitwise bdb0b48, before the stages they cover moved): a
# mismatch is a broken move, not a new reference. Each arm
# runs three full steps (every column, then the refit) of the vapor-transform fixture tile
# (or the MYNN fixture's live column) and sums every bit of the advanced state `var_np1`, of
# the refit patch `physical` and of the water census matrix `mc_water_stats` (which the census
# hooks inside the stages write, so a hook that moved or changed order shows here too).
#
# Arms: the four of test_vapor_transform.jl's `:none` capture (warm, ice, Louis, MYNN), plus
# branch-coverage arms for the ETD pre-compute (stage 16): the vapor control variable `:bhyp`
# with the lobe relaxation and the ice attribution census on (the `lr_*`, `etd_dl*`,
# `MC_ATTR_QR_*` and `J_v` paths), warm and ice; and the warm arm with the cloud-evaporation
# realization off (the `cloud_evap_real = false` branch).

using Test
using Scythe
using Springsteel
using SparseArrays

isdefined(Main, :VaporTransformFixtures) || include("vapor_transform_fixtures.jl")
isdefined(Main, :MYNNTestFixtures) || include("mynn_test_fixtures.jl")

@testset "driver stages: bitwise against the inline driver (bdb0b48 goldens)" begin
    F = Main.VaporTransformFixtures
    M = Main.MYNNTestFixtures
    ck(m, p) = (F.vt_checksum(m.var_np1), F.vt_checksum(p.physical),
                F.vt_checksum(m.mc_water_stats))
    # RE-SEEDED at 50438aa (fv-rce-tc, 2026-11-28): moved by the step-mean sinks on the remaining
    # reservoir (d13a1e8), the cloud gate (fe7c68c), the a/c habit-moment draws (3770dc6) and the
    # per-donor ice-stage debit (3fc6cff); see that commit for which arms moved.
    golden = Dict(
        "warm"           => (0x000000000077327959776cb9841bb9d6, 0x000000000d691020d5440552a9909424, 0x00000000000000c2b229024c61c0192c),
        # (the ice-tagged goldens -- ice, ice_bhyp_lobe, ice_natlid -- were re-seeded when the
        # ice-nucleation volume-moment convention fix moved them, and again when the Fortran-
        # faithful nucleation (unclamped volume, var_check floor band, DeMott deficit in nuclei)
        # moved their state checksums, and again (state checksums) when homogeneous freezing
        # moved to the reader's floor crystal M_FLOOR (2026-11-24); warm/dry/Louis/MYNN/ice_nocond
        # did not move.)
        "ice"            => (0x000000000169f5b0382b1be403a04a99, 0x0000000035f4ef738498dec3954fc6fe, 0x00000000000000d548cb75ed74753fe4),
        "louis"          => (0x000000000077327960bc67735901a6c4, 0x000000000d691020f0d5e82580c40ef1, 0x00000000000000ea4a0cf60564b0d433),
        "mynn"           => (0x0000000000f220d6ba43110b4ec7f883, 0x000000001d755370f712fdeea4269c04, 0x00000000000000f76d07441d315aa284),
        "warm_bhyp_lobe" => (0x00000000007fff7b4dafe33d7667e206, 0x000000000d731f5385739a78cbe710c2, 0x00000000000000e6dd0c3081e75e90e4),
        "ice_bhyp_lobe"  => (0x000000000172c0bafa9625367014b05b, 0x0000000036016e753cf2f1988bf7431e, 0x0000000000000181dbc6f317c9864af8),
        "warm_noevapreal" => (0x00000000008189cd1eaf1b709ef7a42d, 0x000000000d761a088e94ddcc92f50a9e, 0x00000000000000c297faada6c68d2bd0),
        "warm_precip"    => (0x000000000092f73a9dc53968923ec1c0, 0x000000000f4efdf9e9f9664432f2d54b, 0x000000000000014a7b3df2f72bd5d506),
        "ice_nocond"     => (0x0000000000b3ffc21c93eaab97b09ccf, 0x0000000024f39e0ceba69a01916419f4, 0x00000000000000491bdaf6aee82b4624),
        # (ice_natlid equals ice: nothing reaches the lid in three steps; the arm pins the
        # scratch-column branch of the flux-column selection.)
        "ice_natlid"     => (0x000000000169f5b0382b1be403a04a99, 0x0000000035f4ef738498dec3954fc6fe, 0x00000000000000d548cb75ed74753fe4),
        "warm_floor_energy" => (0x0000000000937247ea2eab2772e601a1, 0x000000000f59528d25cb469e12ba99b0, 0x000000000000014a7e1345d921cffdbb),
        "warm_budget"    => (0x0000000000945fa798f39bba60f0ac49, 0x000000000f465c90a4995027230d468e, 0x000000000000030f8a70ffa895f7e15f))
    lobe = Dict{Symbol,Any}(:lobe_relaxation => true, :ice_attr_census => true)
    arms = (
        ("warm",            false, false, nothing, Dict{Symbol,Any}(), true),
        ("ice",             true,  false, nothing, Dict{Symbol,Any}(), true),
        ("louis",           false, true,  nothing, Dict{Symbol,Any}(), true),
        ("warm_bhyp_lobe",  false, false, :bhyp,   lobe, false),
        ("ice_bhyp_lobe",   true,  false, :bhyp,   lobe, false),
        ("warm_noevapreal", false, false, nothing,
            Dict{Symbol,Any}(:cloud_evap_realization => false), true),
        # Step 2 (stages 5-6) branch coverage, seeded at 85e3743 before those stages moved:
        # single-moment precipitating rain (the `cloud_evap_real && precipitation` loop
        # without its `rain_2m` leg), the phase change off (`fill!` branch of the fold and
        # the gated ice sources/population), and the forensics natural-lid flux fits.
        ("warm_precip",     false, false, nothing,
            Dict{Symbol,Any}(:precipitation => true), (; amp = 5.0e-3)),
        ("ice_nocond",      true,  false, nothing,
            Dict{Symbol,Any}(:condensation => false), true),
        ("ice_natlid",      true,  false, nothing,
            Dict{Symbol,Any}(:sedimentation_flux_lid => :natural), true),
        # Step 3 (stages 3-4) branch coverage, seeded at d8b03a2 before those stages moved:
        # the diagnostic condensate floor, the closed-form `:energy` temperature, the
        # state-dependent SI coefficient (`S.sd_pxi`) and the rain-evaporation realization
        # off, on precipitating single-moment rain; and the water-budget trace (the AB3 sink
        # bounds `cap_*` and the depletion probe), which is refused under any water transform.
        ("warm_floor_energy", false, false, nothing,
            Dict{Symbol,Any}(:precipitation => true, :condensate_floor => :diagnostic,
                             :temperature => :energy, :state_dependent_si => true,
                             :rain_evap_realization => false), (; amp = 5.0e-3)),
        ("warm_budget",     false, false, nothing,
            Dict{Symbol,Any}(:precipitation => true, :water_budget_trace => 1),
            (; amp = 5.0e-3), (; tr = :none)))
    got = Dict{String,Any}()
    mktempdir() do tmp
        for arm in arms
            (tag, ice, louis, vtr, extra, vbump) = arm[1:6]
            tkw = length(arm) > 6 ? arm[7] : (;)   # extra `vt_tile` keywords
            # The prognostic vapor bump is written as a density perturbation, which is the
            # slot only under `:none`; the `:bhyp` arms keep the cloud sheet, E_t bump and w.
            # (`vbump` may instead be a NamedTuple of seed keywords, e.g. a thicker cloud.)
            skw = vbump isa NamedTuple ? vbump : (;)
            seed! = vbump !== false ? ((p, x, V, c) -> F.vt_seed_vapor!(p, x, V, c; skw...)) :
                                      ((p, x, V, c) -> F.vt_seed!(p, x, V, c))
            m, p, mo = F.vt_tile(tmp, "ds_$(tag)"; vtr, ice, louis, extra, seed!, tkw...)
            F.vt_run!(m, p, mo, 3)
            got[tag] = ck(m, p)
            @testset "$(tag)" begin
                @test got[tag][1] == golden[tag][1]
                @test got[tag][2] == golden[tag][2]
                @test got[tag][3] == golden[tag][3]
            end
        end
        m, p, mo, gp, z, col = M.make_mynn_tile(tmp; num_cells_k = 25, kMax = 5.0e3,
                                                ctrans = :none, rtrans = :none)
        M.set_state!(p, mo, gp.kDim, z, col; W0 = 0.3)
        for t in 1:3
            M.step_all!(m, p, gp.kDim, t); Scythe.calcTendency(m); gridTransform!(p)
        end
        got["mynn"] = ck(m, p)
        @testset "mynn" begin
            @test got["mynn"][1] == golden["mynn"][1]
            @test got["mynn"][2] == golden["mynn"][2]
            @test got["mynn"][3] == golden["mynn"][3]
        end
    end
    get(ENV, "SCYTHE_PRINT_GOLDENS", "") == "1" &&
        foreach(k -> println("GOLDEN driver_stages \"$(k)\" => $(got[k])"), sort(collect(keys(got))))
end
