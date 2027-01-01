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
    # CENSUS CHECKSUMS (third entry) RE-SEEDED on census-melt (2026-12-06) for louis, mynn,
    # warm_precip, warm_floor_energy, warm_budget and warm_floor_energy_si_rowrep: `MC_W_SRC`
    # books the surface source with the model's Adams-Bashforth weights (the state checksums
    # did not move; reference/session_2026-11_psd_aerosol/census_melt/RESEED_LIST_census.txt).
    # RE-SEEDED on v2-defaults (2026-12-06): every arm with the vertical SI key absent moved with the
    # v2.0.0 constrained-Galerkin default (reference/session_2026-11_psd_aerosol/fv_rce_tc/runs/
    # RESEED_LIST_v2defaults.txt).
    # RE-SEEDED at 50438aa (fv-rce-tc, 2026-11-28): moved by the step-mean sinks on the remaining
    # reservoir (d13a1e8), the cloud gate (fe7c68c), the a/c habit-moment draws (3770dc6) and the
    # per-donor ice-stage debit (3fc6cff); see that commit for which arms moved.
    golden = Dict(
        # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        "warm"           => (0x0000000000773bdcdbfd6ec062321060, 0x000000000d6cf266b4432c34e34addeb, 0x00000000000000c2b21e6bbdbcbc1be8),
        # (the ice-tagged goldens -- ice, ice_bhyp_lobe, ice_natlid -- were re-seeded when the
        # ice-nucleation volume-moment convention fix moved them, and again when the Fortran-
        # faithful nucleation (unclamped volume, var_check floor band, DeMott deficit in nuclei)
        # moved their state checksums, and again (state checksums) when homogeneous freezing
        # moved to the reader's floor crystal M_FLOOR (2026-11-24); warm/dry/Louis/MYNN/ice_nocond
        # did not move.)
        "ice"            => (0x000000000169ff13ff4af87097c2cb9b, 0x0000000035fde093980ad9b23fa25993, 0x00000000000000d548c0f36eaf8f1f3f),
        # "louis" and "mynn" RE-SEEDED for the heat-flux-form default flip (2026-12-09,
        # :fixed_composition); their pre-flip values are the *_total_entropy arms below.
        "louis"          => (0x0000000000773bdcdba2fde6602a3de9, 0x000000000d6cf26699f8393c53d124c6, 0x00000000000000ea49fa44c4b4a61440),
        "mynn"           => (0x0000000000f370005ab4def9300dca08, 0x000000001de0ae9ef025d5614aa881e2, 0x00000000000000f74a4f4af6f13ce537),
        # The TOTAL-ENTROPY heat leg (`options[:bl_heat_flux_form] = :total_entropy`), the
        # default before 2026-12-09: these two goldens are the "louis" and "mynn" goldens as
        # they stood BEFORE that default flip, and are never re-seeded for it -- the legacy
        # form must stay bitwise the old model.
        "louis_total_entropy" => (0x0000000000773bdcdba2193fe59dfc2b, 0x000000000d6cf266986aca8aa5724a1a, 0x00000000000000ea49fa44c4b55482d0),
        "mynn_total_entropy"  => (0x0000000000f370008e6f047f55a3bfa5, 0x000000001de2bede8608bec7f97f790b, 0x00000000000000f74a4f3d5c1af6c732),
        "warm_bhyp_lobe" => (0x00000000007feeffed15c0ff244db348, 0x000000000d792a82ea50237ded6247e8, 0x00000000000000e6dd01c4c34196d24a),
        "ice_bhyp_lobe"  => (0x000000000172b03fe2c0455bc973ff7a, 0x00000000360ae9d8b347b3b317939d67, 0x0000000000000181dbbcafd35787ab2f),
        "warm_noevapreal" => (0x000000000081b5801419ffcaabb0f41d, 0x000000000d791d03490ffe237c09f7d5, 0x00000000000000c297e4385fb0e37828),
        "warm_precip"    => (0x000000000092ebd92b885d3b11f3b004, 0x000000000f509f39e9d8b91bfce110f7, 0x000000000000014a7f8554e8fd81dc9e),
        "ice_nocond"     => (0x0000000000b3fe4997095285b5f0fe85, 0x0000000024e116d4191a80d04caf9c04, 0x00000000000000491bdb6a05f75e8f13),
        # (ice_natlid equals ice: nothing reaches the lid in three steps; the arm pins the
        # scratch-column branch of the flux-column selection.)
        "ice_natlid"     => (0x000000000169ff13ff4af87097c2cb9b, 0x0000000035fde093980ad9b23fa25993, 0x00000000000000d548c0f36eaf8f1f3f),
        "warm_floor_energy" => (0x000000000093783a55ca82f6750151b0, 0x000000000f5856487cedc04ed15e6b65, 0x000000000000014a8255f74e4ec68cbf),
        "warm_budget"    => (0x000000000094717c4931424d73e34807, 0x000000000f4bd95c7175a36a92f963f0, 0x000000000000030f9143c8f2073b151a),
        # The row-replacement vertical SI (`options[:si_constrained_galerkin] = false`), the
        # default before v2.0.0: these two goldens are the "warm" and "warm_floor_energy"
        # goldens as they stood BEFORE the default flip (reference and state-dependent SI
        # paths), and are never re-seeded for it -- `false` must stay bitwise the old solve.
        "warm_si_rowrep" => (0x000000000077327959aa6b8d671b5602, 0x000000000d69102115e4400891f2b2c2, 0x00000000000000c2b229024c5cb07655),
        "warm_floor_energy_si_rowrep" => (0x0000000000937247ed69803465627915, 0x000000000f59529046e0addb701a3235, 0x000000000000014a825a8e50219b642b))
    lobe = Dict{Symbol,Any}(:lobe_relaxation => true, :ice_attr_census => true)
    arms = (
        ("warm",            false, false, nothing, Dict{Symbol,Any}(), true),
        ("ice",             true,  false, nothing, Dict{Symbol,Any}(), true),
        ("louis",           false, true,  nothing, Dict{Symbol,Any}(), true),
        ("louis_total_entropy", false, true, nothing,
            Dict{Symbol,Any}(:bl_heat_flux_form => :total_entropy), true),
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
        for (tag, xo) in (("mynn", Dict{Symbol,Any}()),
                          ("mynn_total_entropy", Dict{Symbol,Any}(:bl_heat_flux_form => :total_entropy)))
            m, p, mo, gp, z, col = M.make_mynn_tile(tmp; num_cells_k = 25, kMax = 5.0e3,
                                                    ctrans = :none, rtrans = :none,
                                                    extra_options = xo)
            M.set_state!(p, mo, gp.kDim, z, col; W0 = 0.3)
            for t in 1:3
                M.step_all!(m, p, gp.kDim, t); Scythe.calcTendency(m); gridTransform!(p)
            end
            got[tag] = ck(m, p)
            @testset "$(tag)" begin
                @test got[tag][1] == golden[tag][1]
                @test got[tag][2] == golden[tag][2]
                @test got[tag][3] == golden[tag][3]
            end
        end
    end
    get(ENV, "SCYTHE_PRINT_GOLDENS", "") == "1" &&
        foreach(k -> println("GOLDEN driver_stages \"$(k)\" => $(got[k])"), sort(collect(keys(got))))
end
