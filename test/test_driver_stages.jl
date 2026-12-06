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
        "warm"           => (0x000000000077327959aa6b8caf9ee318, 0x000000000d69102115e44003ddde7b96, 0x00000000000000c2b229024c5c949f72),
        # (the ice-tagged goldens -- ice, ice_bhyp_lobe, ice_natlid -- were re-seeded when the
        # ice-nucleation volume-moment convention fix moved them, and again when the Fortran-
        # faithful nucleation (unclamped volume, var_check floor band, DeMott deficit in nuclei)
        # moved their state checksums, and again (state checksums) when homogeneous freezing
        # moved to the reader's floor crystal M_FLOOR (2026-11-24); warm/dry/Louis/MYNN/ice_nocond
        # did not move.)
        "ice"            => (0x000000000169f5b0385e1b0c927b2550, 0x0000000035f4ef746d00fc6e5d0174dd, 0x00000000000000d548cb75ed6f3b9b2c),
        "louis"          => (0x000000000077327960ef68823e15a1d5, 0x000000000d6910213176070782de3094, 0x00000000000000ea4a0cf6055fdee5bd),
        "mynn"           => (0x0000000000f220dc882372c05598b8b4, 0x000000001d7d6ee199e1b699e0240804, 0x00000000000000f76d06163ca201037c),
        "warm_bhyp_lobe" => (0x00000000007fff7b05852226eca6e0f9, 0x000000000d731f6eb12fad734bd2b6e8, 0x00000000000000e6dd0c3081e2b9d945),
        "ice_bhyp_lobe"  => (0x000000000172c0bab26c15af9beda6c2, 0x0000000036016eafa7e8de422555ae89, 0x0000000000000181dbc6f317c4d50aea),
        "warm_noevapreal" => (0x00000000008189cd1dbe24a10c98c05a, 0x000000000d761a0a5b03c3d581af6e52, 0x00000000000000c297faada6bac07f22),
        "warm_precip"    => (0x000000000092f73aa2ffadfe3b6efee9, 0x000000000f4efdfadd85ac0c89e48f3c, 0x000000000000014a7b3df2f72a0a6700),
        "ice_nocond"     => (0x0000000000b3ffc21c6dccf4f89a4646, 0x0000000024f39e0eacaee511c8d60997, 0x00000000000000491bdaf6aee85bf7fa),
        # (ice_natlid equals ice: nothing reaches the lid in three steps; the arm pins the
        # scratch-column branch of the flux-column selection.)
        "ice_natlid"     => (0x000000000169f5b0385e1b0c927b2550, 0x0000000035f4ef746d00fc6e5d0174dd, 0x00000000000000d548cb75ed6f3b9b2c),
        "warm_floor_energy" => (0x0000000000937247ed6980335f1dd355, 0x000000000f59529046e0adab30d02cf0, 0x000000000000014a7e1345fec921304e),
        "warm_budget"    => (0x0000000000945fa79ddf26e7ac744ac2, 0x000000000f465c8dcd53e3c8fc664a2f, 0x000000000000030f8a70ffaa08d4542e),
        # The row-replacement vertical SI (`options[:si_constrained_galerkin] = false`), the
        # default before v2.0.0: these two goldens are the "warm" and "warm_floor_energy"
        # goldens as they stood BEFORE the default flip (reference and state-dependent SI
        # paths), and are never re-seeded for it -- `false` must stay bitwise the old solve.
        "warm_si_rowrep" => (0x000000000077327959aa6b8caf9ee318, 0x000000000d69102115e44003ddde7b96, 0x00000000000000c2b229024c5c949f72),
        "warm_floor_energy_si_rowrep" => (0x0000000000937247ed6980335f1dd355, 0x000000000f59529046e0adab30d02cf0, 0x000000000000014a7e1345fec921304e))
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
            (; amp = 5.0e-3), (; tr = :none)),
        # the row-replacement vertical SI, both coefficient paths (v2.0.0 default flip)
        ("warm_si_rowrep",  false, false, nothing,
            Dict{Symbol,Any}(:si_constrained_galerkin => false), true),
        ("warm_floor_energy_si_rowrep", false, false, nothing,
            Dict{Symbol,Any}(:precipitation => true, :condensate_floor => :diagnostic,
                             :temperature => :energy, :state_dependent_si => true,
                             :rain_evap_realization => false, :si_constrained_galerkin => false),
            (; amp = 5.0e-3)))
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
