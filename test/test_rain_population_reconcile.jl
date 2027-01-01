# test/test_rain_population_reconcile.jl -- the RAIN population reconciliation
# (`options[:rain_population_source]`, `options[:rain_population_seed]`; Stage 2 of the n_r = 0
# fix, reference/session_2026-11_psd_aerosol/nr_zero/FINDINGS.md) and the per-slot filter
# length switch `numerics.l_q_slot`.
#
# An "n0" point is two-moment rain with mass past the scheme's own threshold
# (q_r >= RAIN_2M_Q_MIN) and a recovered carried number n_r <= 0. Without the device every DSD
# consumer there reads `ishmael_rain_lambda`'s floored, LAMMINR-clamped distribution (2800 um,
# the 9.1 m/s cap, evaporation ~1e3 too slow). With it:
#   * a DIAGNOSED population n_fb is what the warm DSD consumers read at that point (the
#     evaporation conductance through `qss_condensation_rates`, both fall speeds);
#   * a NUMBER SOURCE n_fb/tau returns the carried number toward it (no mass, no heat);
#   * `rain_population_seed` picks n_fb: :mp (fixed-intercept Marshall-Palmer at the
#     reflectivity's N0), :local (the nearest live point's mean drop mass, clamped into the
#     scheme's admissible range, falling back to :mp), :embryo (one 25 um drop per
#     RAIN_2M_M_AUTO).
# Off is bitwise the code without it; on is bitwise in a column with no n0 point.

using Test
using Scythe
using Springsteel
using SparseArrays
using Springsteel: PeriodicBC, NeumannBC, DirichletBC

isdefined(Main, :VaporTransformFixtures) || include("vapor_transform_fixtures.jl")

@testset "rain population reconciliation" begin

    # ── fixture (test_number_lobe_transport.jl's periodic XZ slice) ──────────────────
    SPAN = 8.0e3; NCELL = 4; ZTOP = 10.0e3; NCELL_K = 20
    MU_NR = 1.0
    IMU = Scythe.MC_ICE_MU_DEFAULTS
    SEEDS = (:mp, :local, :embryo)

    function rp_column(z)
        Tk = @. 300.0 - 0.0065 * z
        p_Pa = @. 100000.0 * exp(-z / 8000.0)
        rho_v = 0.8 .* Scythe.rho_v_sat.(Tk, p_Pa ./ 100.0)
        rho_d = (p_Pa .- (Scythe.Rv .* Tk .* rho_v)) ./ (Scythe.Rd .* Tk)
        return (; Tk, p_Pa, rho_d, rho_v, rho_c = zeros(length(z)))
    end
    gz(z, z0, w) = exp(-((z - z0) / w)^2)

    """A divergent flow, a rain shaft and its number. `positive = false` digs a negative
    number lobe at 2.5 km, under rain mass (the n0 points); `true` lifts the number everywhere
    so no point is n0. With `ice`, one ice species and its moments (non-negative)."""
    function rp_seed!(patch, pts, V; ice = false, positive = false)
        u_i = Scythe.mc_slot(V, "u"); r_i = Scythe.mc_slot(V, "rho_r")
        nr_i = Scythe.mc_slot(V, Scythe.rain_number_var_name(
            Dict{Symbol,Any}(:rain_moments => 2, :rain_number_transform => :bhyp)))
        ii = ice ? Scythe.mc_ice_slot_indices(V) : Int[]
        for i in 1:size(patch.physical, 1)
            x = pts[i, 1]; z = pts[i, end]
            hx = 1.0 + 0.5 * cos(2pi * x / SPAN)
            patch.physical[i, u_i, 1] = 5.0 * sin(2pi * x / SPAN) * gz(z, 4000.0, 2000.0)
            patch.physical[i, r_i, 1] =
                Scythe.total_slot(1.0e-3 * hx * gz(z, 4000.0, 600.0), :bhyp, 1.0e-7)
            nu = Scythe.total_slot(1.0e4 * hx * gz(z, 4500.0, 400.0), :bhyp, MU_NR)
            patch.physical[i, nr_i, 1] =
                positive ? nu + 1.0e3 : nu - 3.0e3 * hx * gz(z, 2500.0, 300.0)
            if ice
                ni = 1.0e4 * hx * gz(z, 7000.0, 500.0) + 1.0
                patch.physical[i, ii[1], 1] =
                    Scythe.total_slot(1.0e-4 * hx * gz(z, 7000.0, 500.0), :bhyp, IMU[1])
                patch.physical[i, ii[2], 1] = Scythe.total_slot(ni, :bhyp, IMU[2])
                patch.physical[i, ii[3], 1] = Scythe.total_slot(1.0e-13 * ni, :bhyp, IMU[3])
                patch.physical[i, ii[4], 1] = Scythe.total_slot(2.0e-13 * ni, :bhyp, IMU[4])
            end
        end
    end

    """A periodic XZ RiRk tile, two-moment rain (optionally ISHMAEL ice), water slots :bhyp.
    `src`/`seed`/`budget` are the option values (`nothing` = key absent); `pp` extra
    physical_params; `opts` extra options."""
    function rp_tile(tmpdir, tag; ice = false, src = nothing, seed = nothing,
                     positive = false, budget = nothing, ts = 0.5, rain_moments = 2,
                     pp = Dict{Symbol,Float64}(), opts = Dict{Symbol,Any}(), l_q = nothing)
        o = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                             :precipitation => true, :vertical_mixing => false,
                             :condensate_transform => :bhyp, :rain_transform => :bhyp,
                             :rain_moments => rain_moments)
        rain_moments == 2 && (o[:rain_number_transform] = :bhyp)
        if ice
            o[:ice_microphysics] = :ishmael
            o[:ice_transform] = :bhyp
        end
        src === nothing || (o[:rain_population_source] = src)
        seed === nothing || (o[:rain_population_seed] = seed)
        budget === nothing || (o[:rain_number_budget] = budget)
        merge!(o, opts)
        varnames = Scythe.mc_var_names(o)
        vars = Dict(v => i for (i, v) in enumerate(varnames))
        side_bc = Dict{String,Any}(v => PeriodicBC() for v in varnames)
        wall_bc = merge(Dict{String,Any}(v => NeumannBC() for v in varnames),
                        Dict{String,Any}("w" => DirichletBC()))
        gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = SPAN, num_cells_i = NCELL,
            kMin = 0.0, kMax = ZTOP, num_cells_k = NCELL_K,
            BCL = side_bc, BCR = side_bc, BCB = wall_bc, BCT = wall_bc, vars = vars,
            l_q = l_q === nothing ? Dict("default" => 2.0) : l_q)
        ref_file = joinpath(tmpdir, "rp_$(tag).ref")
        ppd = Dict{Symbol,Float64}(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                                   :Kvdiff_water => 0.0, :Kv_mudiff => 0.0, :tau_qss => 10.0,
                                   :alpha => 0.0, :z_damp => 20.0e3, :f => 0.0,
                                   :N_r => 1.0e-3)
        merge!(ppd, pp)
        model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
            output_dir = tmpdir, equation_set = "moist_compressible_XZ", ref_state_file = ref_file,
            grid_params = gp, physical_params = ppd, options = o)
        gp = model.grid_params
        patch = createGrid(gp)
        pts = Scythe.getGridpoints(patch)
        z = pts[1:gp.kDim, end]
        col = rp_column(z)
        Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
        patch.physical .= 0.0
        rain_moments == 2 && rp_seed!(patch, pts, gp.vars; ice, positive)
        spectralTransform!(patch)
        gridTransform!(patch)
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1),
                     size(patch.spectral, 2))
        mtile = createModelTile(patch, patch, model, hrm)
        return mtile, patch, model
    end

    ncols(p, mo) = div(size(p.physical, 1), mo.grid_params.kDim)
    advance_all!(m, p, mo; t = 1) =
        (for c in 1:ncols(p, mo); Scythe.advance_column(m, c, t); end)
    function run!(m, p, mo, n)
        for t in 1:n
            advance_all!(m, p, mo; t)
            Scythe.calcTendency(m)
            gridTransform!(p)
        end
        return copy(p.physical)
    end
    nr_slot(mo) = Scythe.mc_slot(mo.grid_params.vars, Scythe.rain_number_var_name(mo.options))
    N0MP = Scythe.REFL_N0_DEFAULT

    """Brute-force reference of the diagnosed column: the nearest live point (ties to the
    lower index), its mean drop mass, else Marshall-Palmer."""
    function ref_diag(rho_r, n_r, rho_d, seed, N0)
        k = length(rho_r)
        live(j) = Scythe.rain_population_present(rho_r[j], rho_d[j]) && n_r[j] > 0.0
        out = copy(n_r)
        for i in 1:k
            (Scythe.rain_population_present(rho_r[i], rho_d[i]) && n_r[i] <= 0.0) || continue
            m_nb = 0.0
            if seed === :local
                for d in 1:k
                    j = i - d
                    if j >= 1 && live(j)
                        m_nb = rho_r[j] / n_r[j]; break
                    end
                    j = i + d
                    if j <= k && live(j)
                        m_nb = rho_r[j] / n_r[j]; break
                    end
                end
            end
            out[i] = Scythe.rain_population_number(rho_r[i], rho_d[i], seed, N0, m_nb)
        end
        return out
    end

    # ── the pointwise rule ───────────────────────────────────────────────────────────
    @testset "n_fb: the three seeds, clamp-consistent, and no 2800 um drops" begin
        rd = 1.0
        @test Scythe.RAIN_2M_M_MIN ≈ Scythe.ISHMAEL_PI * Scythe.ISHMAEL_RHOW /
                                     Scythe.ISHMAEL_LAMMAXR^3
        @test Scythe.RAIN_2M_M_MAX ≈ Scythe.ISHMAEL_PI * Scythe.ISHMAEL_RHOW /
                                     Scythe.ISHMAEL_LAMMINR^3
        # mass present is the consumers' own threshold
        @test Scythe.rain_population_present(1.0e-8, 1.0)
        @test !Scythe.rain_population_present(0.99e-8, 1.0)
        @test !Scythe.rain_population_present(-1.0e-3, 1.0)
        for rho_r in (1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 5.0e-3)
            # :mp -- n = N0/lambda, lambda = (pi rho_w N0/rho_r)^(1/4): small mass, small drops
            lam = Scythe.mp_slope(rho_r, N0MP)
            nmp = Scythe.rain_population_number(rho_r, rd, :mp, N0MP, 0.0)
            d = Scythe.rain_dsd_2m(rho_r, nmp, rd)
            @test d.lamr > Scythe.ISHMAEL_LAMMINR                       # never the clamp
            if lam < Scythe.ISHMAEL_LAMMAXR
                @test nmp ≈ N0MP / lam rtol = 1.0e-8
                @test d.lamr ≈ lam rtol = 1.0e-8
                @test d.n0rr ≈ N0MP rtol = 1.0e-6
            else
                @test d.lamr == Scythe.ISHMAEL_LAMMAXR                   # 20 um, the far end
            end
            # :embryo -- one 25 um drop per RAIN_2M_M_AUTO
            nem = Scythe.rain_population_number(rho_r, rd, :embryo, N0MP, 0.0)
            @test nem ≈ rho_r / Scythe.RAIN_2M_M_AUTO rtol = 1.0e-12
            @test Scythe.rain_dsd_2m(rho_r, nem, rd).lamr > Scythe.ISHMAEL_LAMMINR
            # :local -- the neighbour's mean drop mass, clamped into the scheme's range
            m_nb = 1.0e-8
            @test Scythe.rain_population_number(rho_r, rd, :local, N0MP, m_nb) ≈
                  rho_r / m_nb rtol = 1.0e-12
            @test Scythe.rain_population_number(rho_r, rd, :local, N0MP, 1.0) ≈
                  rho_r / Scythe.RAIN_2M_M_MAX rtol = 1.0e-9
            @test Scythe.rain_population_number(rho_r, rd, :local, N0MP, 1.0e-20) ≈
                  rho_r / Scythe.RAIN_2M_M_MIN rtol = 1.0e-9
            # no neighbour: Marshall-Palmer
            @test Scythe.rain_population_number(rho_r, rd, :local, N0MP, 0.0) === nmp
        end
        # monotone: more mass, bigger MP drops
        @test Scythe.rain_dsd_2m(1.0e-3, Scythe.rain_population_number(1.0e-3, rd, :mp, N0MP, 0.0), rd).lamr <
              Scythe.rain_dsd_2m(1.0e-5, Scythe.rain_population_number(1.0e-5, rd, :mp, N0MP, 0.0), rd).lamr
        # nothing below the threshold
        for s in SEEDS
            @test Scythe.rain_population_number(1.0e-9, rd, s, N0MP, 1.0e-8) === 0.0
        end
        # the clamp it replaces: n_r = 0 is 2800 um
        @test Scythe.rain_dsd_2m(1.0e-4, 0.0, rd).lamr == Scythe.ISHMAEL_LAMMINR
    end

    @testset "column helpers: diagnosis bitwise off the n0 points; census and source" begin
        k = 12
        rho_d = fill(1.0, k)
        rho_r = [0.0, 1.0e-9, 2.0e-6, 3.0e-6, 1.0e-5, 2.0e-5, 1.0e-5, 4.0e-6, 2.0e-6,
                 1.0e-6, 5.0e-7, 0.0]
        n_r = [0.0, 0.0, 0.0, 0.0, 3.0e3, 5.0e3, 0.0, 0.0, -0.0, 1.0e2, 0.0, 0.0]
        n0 = [Scythe.rain_population_present(rho_r[i], rho_d[i]) && n_r[i] <= 0.0 for i in 1:k]
        @test count(n0) == 6
        for seed in SEEDS
            n_dsd = fill(NaN, k)
            Scythe._rain_population_diag!(n_dsd, rho_r, n_r, rho_d, seed, N0MP)
            ref = ref_diag(rho_r, n_r, rho_d, seed, N0MP)
            @test n_dsd == ref
            for i in 1:k
                n0[i] || @test n_dsd[i] === n_r[i]                    # bitwise copy
                n0[i] && @test n_dsd[i] > 0.0
            end
            # :local reads the nearest live point: index 4 -> 5, 7 -> 6 (tie 6/8: 8 is n0)
            if seed === :local
                @test n_dsd[4] ≈ rho_r[4] / (rho_r[5] / n_r[5])
                @test n_dsd[7] ≈ rho_r[7] / (rho_r[6] / n_r[6])
                @test n_dsd[11] ≈ rho_r[11] / (rho_r[10] / n_r[10])
            end
            # census + source
            tau = 10.0; ts = 0.5
            st = zeros(Float64, length(Scythe.MC_WATER_STATS), 1)
            src = fill(-0.0, k); src0 = copy(src)
            Scythe._rain_population_reconcile!(src, n_dsd, n_r, rho_r, rho_d, tau,
                                               true, st, 1, ts)
            for i in 1:k
                if n0[i]
                    @test src[i] == n_dsd[i] / tau
                else
                    @test src[i] === src0[i]                           # untouched, even -0.0
                end
            end
            @test st[Scythe.MC_RPOP_PTS, 1] == count(n0)
            @test st[Scythe.MC_RPOP_MASS, 1] ≈ ts * sum(rho_r[n0]) rtol = 1.0e-14
            @test st[Scythe.MC_RPOP_MAX, 1] == maximum(rho_r[n0])
            @test st[Scythe.MC_RPOP_SEED, 1] ≈ ts * sum(n_dsd[n0]) / tau rtol = 1.0e-14
            # apply = false: the census, and nothing written
            st2 = zeros(Float64, length(Scythe.MC_WATER_STATS), 1)
            src2 = fill(-0.0, k)
            Scythe._rain_population_reconcile!(src2, n_dsd, n_r, rho_r, rho_d, tau,
                                               false, st2, 1, ts)
            @test all(x -> x === -0.0, src2)
            @test st2[Scythe.MC_RPOP_PTS, 1] == count(n0)
            @test st2[Scythe.MC_RPOP_SEED, 1] == 0.0
        end
        # a column with no live point: :local falls back to :mp everywhere
        nz = zeros(k); nd = zeros(k); nm = zeros(k)
        Scythe._rain_population_diag!(nd, rho_r, nz, rho_d, :local, N0MP)
        Scythe._rain_population_diag!(nm, rho_r, nz, rho_d, :mp, N0MP)
        @test nd == nm
        @test length(Scythe.MC_WATER_STATS) == Scythe.MC_STATS_LAST
        @test Scythe.MC_STATS_LAST == Scythe.MC_RPOP_LAST
    end

    # ── options ──────────────────────────────────────────────────────────────────────
    @testset "options: registered, defaults, refusals" begin
        @test Scythe.KNOWN_OPTION_KEYS[:rain_population_source][1] === Bool
        @test Scythe.KNOWN_OPTION_KEYS[:rain_population_seed][1] === Symbol
        @test Scythe.KNOWN_PHYSICAL_KEYS[:tau_rain_population][1] === Float64
        mktempdir() do tmp
            m, p, mo = rp_tile(tmp, "bad_seed"; src = true, seed = :large)
            @test_throws ErrorException Scythe.advance_column(m, 1, 1)
            m, p, mo = rp_tile(tmp, "bad_1m"; src = true, rain_moments = 1)
            @test_throws ErrorException Scythe.advance_column(m, 1, 1)
            m, p, mo = rp_tile(tmp, "bad_tau"; src = true, pp = Dict(:tau_rain_population => 0.0))
            @test_throws ErrorException Scythe.advance_column(m, 1, 1)
            # THE DEFAULT: on wherever two-moment rain is carried, off for single-moment rain
            # (nothing to reconcile); an explicit `false` is off and an explicit `true` with
            # single-moment rain is refused (above). One helper resolves it, so the driver,
            # the output's DerivedConfig and the census line cannot disagree.
            cases = ((Dict{Symbol,Any}(), false),
                     (Dict{Symbol,Any}(:rain_moments => 1), false),
                     (Dict{Symbol,Any}(:rain_moments => 2), true),
                     (Dict{Symbol,Any}(:rain_moments => 2, :rain_population_source => false), false),
                     (Dict{Symbol,Any}(:rain_moments => 2, :rain_population_source => true), true),
                     (Dict{Symbol,Any}(:rain_moments => 1, :rain_population_source => false), false))
            nbad = count(((o, want),) -> Scythe.rain_population_source(o) !== want, cases)
            @test nbad == 0
            @test_throws ErrorException Scythe.rain_population_source(
                Dict{Symbol,Any}(:rain_moments => 1, :rain_population_source => true))
            # ...and the driver and the output read that one resolution, on tiles: the key
            # absent on two-moment rain, the key absent on single-moment rain, explicit false
            dcases = (("def_2m", 2, nothing, true), ("def_1m", 1, nothing, false),
                      ("off_2m", 2, false, false))
            nbad = 0
            for (tag, nm, s, want) in dcases
                m, p, mo = rp_tile(tmp, tag; rain_moments = nm, src = s)
                P = Scythe._mc_driver_params(mo, m.mc_slots, nothing, m.radiation)
                (P.rain_pop_src === want && Scythe.derived_config(mo).rpop === want) ||
                    (nbad += 1)
            end
            @test nbad == 0
            m, p, mo = rp_tile(tmp, "def_1m_runs"; rain_moments = 1)
            Scythe.advance_column(m, 1, 1)                  # the default never refuses 1-moment
            # defaults: on (two-moment rain), :mp, the ice population timescale, the N0
            m, p, mo = rp_tile(tmp, "defaults")
            P = Scythe._mc_driver_params(mo, m.mc_slots, nothing, m.radiation)
            @test P.rain_pop_src === true
            @test P.rain_pop_seed === :mp
            @test P.tau_rpop == 10.0
            @test P.rain_n0_mp == Scythe.REFL_N0_DEFAULT
            m, p, mo = rp_tile(tmp, "defaults2"; pp = Dict(:N_0 => 2.0e7, :tau_ice_population => 30.0))
            P = Scythe._mc_driver_params(mo, m.mc_slots, nothing, m.radiation)
            @test P.rain_n0_mp == 2.0e7
            @test P.tau_rpop == 30.0
            @test Scythe.derived_config(mo).N0 == P.rain_n0_mp           # the output's N0
        end
    end

    # ── (a) the default and the explicit off ─────────────────────────────────────────
    # The absent key IS the explicit `true` on two-moment rain (the default since the device
    # became default), and the explicit `false` is the code without the device: the seed is
    # inert off (no n0 diagnosis is ever made), and off and on separate on this fixture,
    # which has n0 points (the census premise). GOLDEN: the explicit-off checksums
    # (var_np1, refit physical, mc_water_stats; four steps) captured on development 8c6a5d5,
    # the tree before the default flip, where `false` and the absent key were the same code:
    # explicit `false` stays bitwise the code without the device.
    @testset "(a) absent == true on two-moment rain; explicit false is off, warm and ice" begin
        VTF = Main.VaporTransformFixtures
        # RE-SEEDED at 50438aa (fv-rce-tc, 2026-11-28): moved by the step-mean sinks on the remaining
        # reservoir (d13a1e8), the cloud gate (fe7c68c), the a/c habit-moment draws (3770dc6) and the
        # per-donor ice-stage debit (3fc6cff); see that commit for which arms moved.
        # CENSUS CHECKSUMS (third entries) RE-SEEDED on census-melt (2026-12-06): `MC_W_SRC` books
        # the surface source with the model's Adams-Bashforth weights; the state checksums did not
        # move (reference/session_2026-11_psd_aerosol/census_melt/RESEED_LIST_census.txt).
        # MELT DEFAULTS (2026-12-06): the off arm on the default ISHMAEL melting coefficients.
        # The warm entry IS golden_off[false] (no ice: the flip cannot move it).
        # CAPACITANCE CONTINUITY (2026-12-26): the ice entries of both re-seeded for the exact 1/1.57
        # and 1/1.75 of `capacitance_gamma`; with the Fortran's 0.6369427 and 0.5714285 put back the
        # old ones return bitwise.
        # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        golden_off_melt = Dict(
            false => (UInt128(0x0000000000a1a80d8c5b6d07d835dc22), UInt128(0x0000000010d58c0a542384488f1c2840),
                      UInt128(0x000000000000010b987dfaebbf8a0165)),
            true  => (UInt128(0x00000000035cfd038d72e8f551da103d), UInt128(0x00000000573ab7c538aad7ab58072327),
                      UInt128(0x0000000000000249dc94b1673902b475)))
        golden_off = Dict(
            # both re-seeded 2026-11-26: the rain number's warm sinks (evaporation, self-collection
            # loss) realized on the number donor's factor (`rain_number_realized_sink`)
            false => (UInt128(0x0000000000a1a80d8c5b6d07d835dc22), UInt128(0x0000000010d58c0a542384488f1c2840),
                      UInt128(0x000000000000010b987dfaebbf8a0165)),
            true  => (UInt128(0x00000000035c543ed50ac238f5837d29), UInt128(0x000000005741468ac11767240ced296e),
                      UInt128(0x0000000000000249cefa309bfb3a7f33)))
        mktempdir() do tmp
            nbad = 0
            for ice in (false, true)
                mA, pA, moA = rp_tile(tmp, "def_abs_$(ice)"; ice)
                mT, pT, moT = rp_tile(tmp, "def_on_$(ice)"; ice, src = true)
                mF, pF, moF = rp_tile(tmp, "off_mp_$(ice)"; ice, src = false)
                mL, pL, moL = rp_tile(tmp, "off_loc_$(ice)"; ice, src = false, seed = :local)
                PA = run!(mA, pA, moA, 4); PT = run!(mT, pT, moT, 4)
                PF = run!(mF, pF, moF, 4); PL = run!(mL, pL, moL, 4)
                n0pts = sum(view(mF.mc_water_stats, Scythe.MC_RPOP_PTS, :))
                gotF = (VTF.vt_checksum(mF.var_np1), VTF.vt_checksum(PF),
                        VTF.vt_checksum(mF.mc_water_stats))
                get(ENV, "SCYTHE_PRINT_GOLDENS", "") == "1" &&
                    println("GOLDEN rain_population off ice=$(ice) => $(gotF)")
                # MELT DEFAULTS (2026-12-06): `golden_off` is the pre-flip code, whose ISHMAEL
                # melting coefficients were the original scheme's -- reproduced bitwise with
                # both melting options pinned off (the warm arm has no ice and never moves);
                # `golden_off_melt` is the ice arm on the default (corrected) coefficients.
                mO, pO, moO = rp_tile(tmp, "off_orig_$(ice)"; ice, src = false,
                                      opts = Dict{Symbol,Any}(:ice_prandtl_cp => false,
                                                              :ice_melt_capacitance => false))
                PO = run!(mO, pO, moO, 4)
                gotO = (VTF.vt_checksum(mO.var_np1), VTF.vt_checksum(PO),
                        VTF.vt_checksum(mO.mc_water_stats))
                get(ENV, "SCYTHE_PRINT_GOLDENS", "") == "1" &&
                    println("GOLDEN rain_population off (original melt) ice=$(ice) => $(gotO)")
                ok = all(isfinite, PA) && all(isfinite, PF) &&
                     gotO == golden_off[ice] &&                     # off == pre-flip code
                     gotF == golden_off_melt[ice] &&                # the default melting
                     PA == PT && mA.expdot_n == mT.expdot_n &&      # absent == true
                     PF == PL && mF.expdot_n == mL.expdot_n &&      # off: the seed is inert
                     n0pts > 0 && PF != PT                          # not vacuous
                ok || (nbad += 1)
            end
            @test nbad == 0
        end
    end

    # ── (b) on, no n0 point: bitwise ─────────────────────────────────────────────────
    @testset "(b) on with no n0 point: bitwise, every seed" begin
        mktempdir() do tmp
            for ice in (false, true)
                m0, p0, mo = rp_tile(tmp, "pos_off_$(ice)"; ice, positive = true, src = false)
                P0 = run!(m0, p0, mo, 3)
                nr = nr_slot(mo)
                @test minimum(p0.physical[:, nr, 1]) > 0.0                   # the premise
                for seed in SEEDS
                    m1, p1, _ = rp_tile(tmp, "pos_on_$(ice)_$(seed)"; ice, positive = true,
                                        src = true, seed)
                    @test run!(m1, p1, mo, 3) == P0
                    @test m1.expdot_n == m0.expdot_n
                    @test m1.var_np1 == m0.var_np1
                end
            end
        end
    end

    # ── (c) the consumers read the diagnosed population at the n0 points ─────────────
    @testset "(c) at the n0 points every warm DSD consumer reads n_fb, not the clamp" begin
        mktempdir() do tmp
            for seed in SEEDS
                m, p, mo = rp_tile(tmp, "cons_$(seed)"; src = true, seed)
                m0, p0, _ = rp_tile(tmp, "cons_off_$(seed)"; src = false)
                tid = Threads.threadid()
                Scythe.advance_column(m, 1, 1)
                S = deepcopy(m.mc_scratch[tid])
                nd = copy(m.species.rho[nr_slot(mo), tid])
                Scythe.advance_column(m0, 1, 1)
                S0 = deepcopy(m0.mc_scratch[tid])
                n0 = [Scythe.rain_population_present(S.rho_r[i], S.rho_d[i]) && S.n_r[i] <= 0.0
                      for i in eachindex(S.n_r)]
                @test count(n0) >= 2                                           # the premise
                @test any(i -> S.n_r[i] > 0.0 &&
                          Scythe.rain_population_present(S.rho_r[i], S.rho_d[i]),
                          eachindex(S.n_r))                                   # live points too
                # the diagnosed column is the rule's, and the carried column elsewhere
                @test nd == ref_diag(S.rho_r, S.n_r, S.rho_d, seed, N0MP)
                for i in eachindex(S.n_r)
                    if n0[i]
                        lam = Scythe.rain_dsd_2m(S.rho_r[i], nd[i], S.rho_d[i]).lamr
                        @test lam > 2.0 * Scythe.ISHMAEL_LAMMINR            # << 2800 um
                        # fall speeds: the mass-weighted speed is n_fb's ...
                        @test S.Vt[i] == Scythe.rain_fall_speeds_2m(S.rho_r[i], nd[i], S.rho_d[i])[1]
                        @test S.Vtn[i] == Scythe.rain_fall_speeds_2m(S.rho_r[i], nd[i], S.rho_d[i])[2]
                        # ... and the off run's was the clamp's
                        @test S0.Vt[i] == Scythe.rain_fall_speeds_2m(S.rho_r[i], 0.0, S.rho_d[i])[1]
                        # :mp and :embryo are small drops at these masses; :local inherits
                        # its neighbour's (here the shaft's thin edge, near the large end)
                        seed === :local || @test abs(S.Vt[i]) < abs(S0.Vt[i])
                        # evaporation conductance: the closure was handed n_fb
                        q = Scythe.qss_condensation_rates(S.Q_ss[i], S.rho_v[i], S.rho_c[i],
                                S.rho_r[i], S.rho_d[i], S.Tk[i], S.p_hPa[i], S.Q_s[i],
                                mo.ts, 1.0e-3, get(mo.physical_params, :max_N_c, 100.0);
                                N_0 = 0.0, rain_2m = true, n_r_density = nd[i])
                        @test S.kappa_ev[i] == -q[2] / S.rho_r[i]
                        @test S.kappa_ev[i] > S0.kappa_ev[i] > 0.0
                        seed === :local || @test S.kappa_ev[i] > 10.0 * S0.kappa_ev[i]
                        # the number closures see the CARRIED (absent) population: exact 0
                        @test Scythe.rain_selfcollection_2m(S.rho_r[i], S.n_r[i], S.rho_d[i]) === 0.0
                        # no number flux where none is carried
                        @test S.Fnr[i] == 0.0
                    else
                        @test nd[i] === S.n_r[i]
                        @test S.Vt[i] === S0.Vt[i]
                        @test S.kappa_ev[i] === S0.kappa_ev[i]
                    end
                end
            end
        end
    end

    # ── (d) the source is number-only ────────────────────────────────────────────────
    @testset "(d) the source moves number only: mass, water and energy untouched" begin
        mktempdir() do tmp
            for ice in (false, true), seed in (:mp, :local)
                eb = Dict{Symbol,Any}(:energy_budget => true)
                m1, p1, mo = rp_tile(tmp, "src_$(ice)_$(seed)"; ice, src = true, seed, opts = eb)
                # the same consumers, the source switched off by an infinite timescale
                m2, p2, _ = rp_tile(tmp, "nosrc_$(ice)_$(seed)"; ice, src = true, seed,
                                    opts = eb, pp = Dict(:tau_rain_population => Inf))
                nr = nr_slot(mo)
                nu_n = copy(p1.physical[:, nr, 1])
                kDim = mo.grid_params.kDim
                advance_all!(m1, p1, mo); advance_all!(m2, p2, mo)
                for s in 1:size(m1.expdot_n, 2)
                    s == nr && continue
                    @test m1.expdot_n[:, s] == m2.expdot_n[:, s]
                    @test m1.var_np1[:, s] == m2.var_np1[:, s]
                end
                # the number slot differs at the n0 points only, by J n_fb / tau
                d = m1.expdot_n[:, nr] .- m2.expdot_n[:, nr]
                @test any(!iszero, d)
                @test all(d .>= 0.0)
                @test all(iszero, d[nu_n .> 0.0])
                s1 = Scythe.energy_budget_snapshot!(m1); s2 = Scythe.energy_budget_snapshot!(m2)
                @test s1.dR == s2.dR
                @test s1.dX == s2.dX
            end
        end
    end

    # ── (e) the census closes, and the budget books the source ───────────────────────
    @testset "(e) census and rain-number budget close with the source" begin
        mktempdir() do tmp
            for seed in SEEDS
                m, p, mo = rp_tile(tmp, "cen_$(seed)"; src = true, seed, budget = 1)
                nr = nr_slot(mo); kDim = mo.grid_params.kDim
                st = m.mc_water_stats
                @test size(st, 2) > 0
                fill!(st, 0.0)
                nu_n = copy(p.physical[:, nr, 1])
                tau = 10.0; ts = mo.ts
                # the expected seeded number, column by column, from the recovered state the
                # driver reads (one column at a time, each column's own scratch)
                seedsum = 0.0; pts = 0; mass = 0.0; popL = 0.0
                for c in 1:ncols(p, mo)
                    Scythe.advance_column(m, c, 1)
                    S = m.mc_scratch[Threads.threadid()]
                    nd = m.species.rho[nr, Threads.threadid()]
                    for i in 1:kDim
                        if Scythe.rain_population_present(S.rho_r[i], S.rho_d[i]) && S.n_r[i] <= 0.0
                            pts += 1; mass += ts * S.rho_r[i]; seedsum += ts * nd[i] / tau
                            S.nu_nr[i] < 0.0 && (popL += ts * S.Jnr[i] * nd[i] / tau)
                        end
                    end
                end
                @test pts > 0
                @test sum(st[Scythe.MC_RPOP_PTS, :]) == pts
                @test sum(st[Scythe.MC_RPOP_MASS, :]) ≈ mass rtol = 1.0e-12
                @test sum(st[Scythe.MC_RPOP_SEED, :]) ≈ seedsum rtol = 1.0e-12
                # the budget's own row for the source, and the budget still closes on the
                # assembled tendency
                k_pop = findfirst(==("pop"), Scythe.MC_NB_NAMES) - 1
                @test sum(st[Scythe.MC_NB_L + k_pop, :]) ≈ popL rtol = 1.0e-12
                E = m.expdot_n[:, nr]
                lob = nu_n .< 0.0
                Lsum = sum(sum(st[Scythe.MC_NB_L + k, :]) for k in 0:(Scythe.MC_NB_TERMS - 1))
                Psum = sum(sum(st[Scythe.MC_NB_P + k, :]) for k in 0:(Scythe.MC_NB_TERMS - 1))
                @test Lsum ≈ ts * sum(E[lob]) rtol = 1.0e-9
                @test Psum ≈ ts * sum(E[.!lob]) rtol = 1.0e-9
                @test occursin("L_pop", Scythe.RNB_CSV_HEADER)
            end
        end
    end

    # ── (f) the per-slot filter length ───────────────────────────────────────────────
    @testset "(f) numerics.l_q_slot: unset bitwise, set changes only that slot" begin
        SS = Scythe.Springsteel
        @test Scythe.Numerics().l_q_slot == Dict{String,Float64}()
        mktempdir() do dir
            # (on the spline water: l_q_slot filters the spline number/habit slots by their
            # transformed names; the v2.0.0 default DG condensate carries them on FV/DG)
            # (the filter before the filter-defaults flip, l_q 2.0 per step, so the values are
            # the configured ones; the per-unit-time scaling of l_q_slot: test_l_q_per_time.jl)
            cf(xs...) = load_config(set = ["output.dir=$(dir)", "numerics.water_transport=spline",
                                           "physics.microphysics.rain_moments=2",
                                           "numerics.l_q=2.0", "numerics.l_q_reference_ts=off", xs...])
            vs(cfg) = Scythe.mc_var_names(first(Scythe.build_physics(cfg));
                                          cyl = Scythe.EQUATION_SETS[cfg.run.equation_set].cyl)
            c0 = cf()
            @test Scythe.build_l_q(c0, vs(c0)) == Dict("default" => 2.0)
            # rain number, both directions
            c1 = cf("numerics.l_q_slot.nu_nr=1.0", "numerics.l_q_slot.nu_nr_k=0.5")
            back = load_config(write_config(c1, joinpath(dir, "lqs.toml")))
            @test back == c1
            m1 = build_model(c1)
            lq = m1.grid_params.l_q
            @test lq == Dict("default" => 2.0, "nu_nr" => 1.0, "nu_nr_k" => 0.5)
            g1 = SS.createGrid(m1.grid_params); g0 = SS.createGrid(build_model(c0).grid_params)
            V = m1.grid_params.vars
            for (v, i) in V
                hz = v == "nu_nr" ? 1.0 : 2.0
                vt = v == "nu_nr" ? 0.5 : 2.0
                @test all(g1.ibasis.data[z, i].params.l_q == hz for z in axes(g1.ibasis.data, 1))
                @test g1.kbasis.data[i].params.l_q == vt
                v == "nu_nr" || @test g1.kbasis.data[i].params.l_q == g0.kbasis.data[i].params.l_q
            end
            # horizontal only: the slot's vertical keeps the run's vertical value (Springsteel
            # would otherwise inherit the new horizontal one)
            c2 = cf("numerics.l_q_slot.nu_nr=1.0", "numerics.l_q_vertical=3.0")
            lq2 = Scythe.build_l_q(c2, vs(c2))
            @test lq2["nu_nr"] == 1.0 && lq2["nu_nr_k"] == 3.0 && lq2["nu_r_k"] == 3.0
            c3 = cf("numerics.l_q_slot.nu_nr=1.0")
            @test Scythe.build_l_q(c3, vs(c3)) ==
                  Dict("default" => 2.0, "nu_nr" => 1.0, "nu_nr_k" => 2.0)
            # the ice number / habit slots take the same keys
            c4 = cf("numerics.l_q_slot.nu_ni1=1.0", "numerics.l_q_slot.nu_ai2_k=1.5")
            lq4 = build_model(c4).grid_params.l_q
            @test lq4["nu_ni1"] == 1.0 && lq4["nu_ai2_k"] == 1.5
            # refused: a mass, dynamic or unknown slot, a bad value
            for bad in ("numerics.l_q_slot.nu_r=1.0", "numerics.l_q_slot.u_k=1.0",
                        "numerics.l_q_slot.p=1.0", "numerics.l_q_slot.bogus=1.0",
                        "numerics.l_q_slot.nu_nr=-1.0")
                @test_throws ErrorException build_model(cf(bad))
            end
            # rain_moments = 1 has no rain-number slot to filter
            @test_throws ErrorException build_model(load_config(
                set = ["output.dir=$(dir)", "physics.microphysics.rain_moments=1",
                       "physics.microphysics.ice=none", "numerics.l_q_slot.nu_nr=1.0"]))
        end
        # at the driver: one step with the rain-number slot filtered differently changes
        # that slot's refit and nothing in the other slots' state before the next tendency
        mktempdir() do tmp
            mA, pA, moA = rp_tile(tmp, "lqA")
            nrn = Scythe.rain_number_var_name(moA.options)
            mB, pB, moB = rp_tile(tmp, "lqB"; l_q = Dict("default" => 2.0, nrn => 1.0,
                                                          nrn * "_k" => 1.0))
            nr = nr_slot(moA)
            for s in 1:size(pA.physical, 2)
                s == nr && continue
                @test pA.physical[:, s, :] == pB.physical[:, s, :]
            end
            @test pA.physical[:, nr, 1] != pB.physical[:, nr, 1]
        end
    end

    # ── (g) allocation-free ──────────────────────────────────────────────────────────
    @testset "(g) allocation-free with the reconciliation acting" begin
        mktempdir() do tmp
            for ice in (false, true), seed in SEEDS
                m, p, mo = rp_tile(tmp, "alloc_$(ice)_$(seed)"; ice, src = true, seed,
                                   budget = 1)
                kDim = mo.grid_params.kDim
                Scythe.moist_compressible_XZ(m, 1, kDim, 2)          # compile
                @test (@allocations Scythe.moist_compressible_XZ(m, 1, kDim, 2)) == 0
            end
        end
    end

    # ── (h) the saved diagnostics read the model's own population ─────────────────────
    # The comprehensive file of the same seeded state (n0 points under the 4 km shaft) written
    # with the device off and on: `rain_rate` follows the population the fall speed reads,
    # `reflectivity_2m` is the sixth moment of that population, and the fixed-N0
    # `reflectivity` and every other field are untouched by the option.
    @testset "(h) NetCDF output: rain_rate and reflectivity_2m follow the rain population" begin
        rd(ds, nm) = Float64.(coalesce.(Array(ds[nm])[1, :, :], NaN))
        files = Dict{Bool,Dict{String,Matrix{Float64}}}()
        nc_cm3 = NaN
        for src in (false, true)
            mktempdir() do tmp
                m, p, mo = rp_tile(tmp, "nc_$(src)"; src)
                @test Scythe.derived_config(mo).rpop === src
                @test Scythe.derived_config(mo).rpop_seed === :mp
                Scythe.write_output(p, mo, 0.0)
                Scythe.NCDatasets.NCDataset(joinpath(mo.output_dir, "0.0.nc"), "r") do ds
                    @test haskey(ds, "reflectivity_2m")
                    @test ds["reflectivity_2m"].attrib["units"] == "dBZ"
                    @test haskey(ds["reflectivity_2m"].attrib, "long_name")
                    @test ds.attrib["rain_population_source"] == Int(src)
                    nc_cm3 = Float64(ds.attrib["reflectivity_Nc_cm3"])
                    files[src] = Dict(nm => rd(ds, nm) for nm in keys(ds)
                                      if ndims(ds[nm]) == 3)
                end
            end
        end
        off = files[false]; on = files[true]
        rr = off["rho_r"]; nr = off["n_r"]; rdd = off["rho_d"]
        n0 = map((r, n, d) -> n <= 0.0 && Scythe.rain_population_present(r, d), rr, nr, rdd)
        live = map((r, n, d) -> n > 0.0 && Scythe.rain_population_present(r, d), rr, nr, rdd)
        @test count(n0) > 0 && count(live) > 0
        # Every field but the two population readers is bitwise the same file.
        for nm in keys(off)
            nm in ("rain_rate", "reflectivity_2m", "Vt") && continue
            @test isequal(on[nm], off[nm])
        end
        @test sort(collect(keys(on))) == sort(collect(keys(off)))
        # Off: the carried number (the LAMMINR clamp at the n0 points, on the 9.1 m/s cap).
        w_off = first.(Scythe.rain_fall_speeds_2m.(rr, nr, rdd))
        @test off["rain_rate"] == .-rr .* w_off .* 3600.0
        @test all(w_off[n0] .== -Scythe.RAIN_2M_VT_MAX)
        # On: the model's sedimentation convention F = max(rho_r, 0) w_m(n_dsd) at the
        # diagnosed :mp population, column by column through the driver's own diagnosis.
        N0 = Scythe.REFL_N0_DEFAULT
        n_dsd = similar(nr)
        for i in axes(nr, 1)
            nd = zeros(size(nr, 2))
            Scythe._rain_population_diag!(nd, rr[i, :], nr[i, :], rdd[i, :], :mp, N0)
            n_dsd[i, :] = nd
        end
        w_on = first.(Scythe.rain_fall_speeds_2m.(rr, n_dsd, rdd))
        @test on["rain_rate"] == .-max.(rr, 0.0) .* w_on .* 3600.0
        @test on["rain_rate"][live] == off["rain_rate"][live]
        @test all(on["rain_rate"][n0] .< off["rain_rate"][n0])
        # reflectivity_2m: equal at the live points, the diagnosed population at the n0 ones
        # (the :mp population IS the fixed-N0 reflectivity's, to the scheme's pi).
        @test isequal(on["reflectivity_2m"][live], off["reflectivity_2m"][live])
        Nc = 1.0e6 * nc_cm3                                 # the file's cloud droplet number
        rc = off["rho_c"]
        @test isequal(off["reflectivity_2m"], Scythe.reflectivity_dBZ_2m.(rc, rr, nr, rdd, Nc))
        @test isequal(on["reflectivity_2m"], Scythe.reflectivity_dBZ_2m.(rc, rr, n_dsd, rdd, Nc))
        both = n0 .& .!isnan.(on["reflectivity_2m"]) .& .!isnan.(off["reflectivity_2m"])
        @test count(both) > 0
        @test all(abs.(on["reflectivity_2m"][both] .- off["reflectivity_2m"][both]) .> 0.1)
        ok = n0 .& .!isnan.(on["reflectivity"])
        @test count(ok) > 0
        @test maximum(abs.(on["reflectivity_2m"][ok] .- on["reflectivity"][ok])) < 1.0e-6
    end
end
