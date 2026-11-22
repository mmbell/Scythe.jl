# test/test_number_lobe_transport.jl -- `options[:number_lobe_transport]` (Stage 1 of the
# n_r = 0 fix, reference/session_2026-11_psd_aerosol/nr_zero/FINDINGS.md) and the rain-number
# process budget `options[:rain_number_budget]`.
#
# Below nu = 0 a transformed NUMBER or HABIT slot (the rain number, the three ice numbers, the
# six ice volume moments a and c) took the clipped-point forms: recovered moment 0, Jacobian
# J = dbhyp(0) = 1, so the compression term vanished and a fitted flux divergence moved the lobe
# twice as far in nu as a positive point. The option gives these slots the continuation the
# water-MASS slots have under `:water_lobe_transport` (`lobe_transport_jacobian`/`_density`,
# `_lobe_divergence!`), each at its own mu. The physics (every rate, fall speed and flux) still
# reads the recovered, non-negative moment. Default OFF; off is bitwise the code without it, and
# on is bitwise wherever those slots are non-negative.
#
# Every comparison advances two identically seeded tiles (a periodic XZ slice, 500 m cells,
# two-moment rain, optionally ISHMAEL ice, every water slot under :bhyp) with the switch in
# each position.

using Test
using Scythe
using Springsteel
using SparseArrays
using Springsteel: PeriodicBC, NeumannBC, DirichletBC

@testset "number lobe transport" begin

    # ── fixture ──────────────────────────────────────────────────────────────────────
    SPAN = 8.0e3; NCELL = 4; ZTOP = 10.0e3; NCELL_K = 20
    MU_NR = 1.0                                     # physical_params[:mu_rain_n] default
    IMU = Scythe.MC_ICE_MU_DEFAULTS

    function nl_column(z)
        Tk = @. 300.0 - 0.0065 * z
        p_Pa = @. 100000.0 * exp(-z / 8000.0)
        rho_v = 0.8 .* Scythe.rho_v_sat.(Tk, p_Pa ./ 100.0)
        rho_d = (p_Pa .- (Scythe.Rv .* Tk .* rho_v)) ./ (Scythe.Rd .* Tk)
        return (; Tk, p_Pa, rho_d, rho_v, rho_c = zeros(length(z)))
    end
    gz(z, z0, w) = exp(-((z - z0) / w)^2)

    """Seed a divergent flow, a sharp rain shaft and its number; with `ice`, one ice species and
    its three moments. `positive = false` digs explicit negative lobes into the rain number and
    the ice number/habit slots beside the positive features; `true` lifts every number/habit
    slot by a uniform 10 % of its peak instead, so the refit field stays >= 0."""
    function nl_seed!(patch, pts, V; ice = false, positive = false)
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
                ni = 1.0e4 * hx * gz(z, 7000.0, 500.0)
                lob = positive ? 0.0 : hx * gz(z, 8200.0, 300.0)
                off = positive ? 0.1 : 0.0
                patch.physical[i, ii[1], 1] =
                    Scythe.total_slot(1.0e-4 * hx * gz(z, 7000.0, 500.0), :bhyp, IMU[1])
                patch.physical[i, ii[2], 1] =
                    Scythe.total_slot(ni, :bhyp, IMU[2]) - 2.0e3 * lob + off * 1.0e4
                patch.physical[i, ii[3], 1] =
                    Scythe.total_slot(1.0e-13 * ni, :bhyp, IMU[3]) - 2.0e-10 * lob +
                    off * 1.0e-9
                patch.physical[i, ii[4], 1] =
                    Scythe.total_slot(2.0e-13 * ni, :bhyp, IMU[4]) - 4.0e-10 * lob +
                    off * 2.0e-9
            end
        end
    end

    """A periodic XZ RiRk tile with two-moment rain (and ISHMAEL ice), every water slot :bhyp.
    `num`/`budget` are the option values, `nothing` = key absent."""
    function nl_tile(tmpdir, tag; ice = false, num = nothing, positive = false,
                     budget = nothing, ts = 0.5, rain_moments = 2)
        opts = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                                :precipitation => true, :vertical_mixing => false,
                                :condensate_transform => :bhyp, :rain_transform => :bhyp,
                                :rain_moments => rain_moments)
        rain_moments == 2 && (opts[:rain_number_transform] = :bhyp)
        if ice
            opts[:ice_microphysics] = :ishmael
            opts[:ice_transform] = :bhyp
        end
        num === nothing || (opts[:number_lobe_transport] = num)
        budget === nothing || (opts[:rain_number_budget] = budget)
        varnames = Scythe.mc_var_names(opts)
        vars = Dict(v => i for (i, v) in enumerate(varnames))
        side_bc = Dict{String,Any}(v => PeriodicBC() for v in varnames)
        wall_bc = merge(Dict{String,Any}(v => NeumannBC() for v in varnames),
                        Dict{String,Any}("w" => DirichletBC()))
        gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = SPAN, num_cells_i = NCELL,
            kMin = 0.0, kMax = ZTOP, num_cells_k = NCELL_K,
            BCL = side_bc, BCR = side_bc, BCB = wall_bc, BCT = wall_bc, vars = vars)
        ref_file = joinpath(tmpdir, "nl_$(tag).ref")
        pp = Dict{Symbol,Float64}(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                                  :Kvdiff_water => 0.0, :Kv_mudiff => 0.0, :tau_qss => 10.0,
                                  :alpha => 0.0, :z_damp => 20.0e3, :f => 0.0, :N_r => 1.0e-3)
        model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
            output_dir = tmpdir, equation_set = "moist_compressible_XZ", ref_state_file = ref_file,
            grid_params = gp, physical_params = pp, options = opts)
        gp = model.grid_params
        patch = createGrid(gp)
        pts = Scythe.getGridpoints(patch)
        z = pts[1:gp.kDim, end]
        col = nl_column(z)
        Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
        patch.physical .= 0.0
        rain_moments == 2 && nl_seed!(patch, pts, gp.vars; ice, positive)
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
    """`n` full steps (columns, tendency, refit), the `cloudy_run!` pattern."""
    function run!(m, p, mo, n)
        for t in 1:n
            advance_all!(m, p, mo; t)
            Scythe.calcTendency(m)
            gridTransform!(p)
        end
        return copy(p.physical)
    end

    """The newly covered slots: the rain number, and with ice the nine number/habit slots."""
    function covered(V, ice)
        nr = Scythe.mc_slot(V, Scythe.rain_number_var_name(
            Dict{Symbol,Any}(:rain_moments => 2, :rain_number_transform => :bhyp)))
        ice || return [nr]
        ii = Scythe.mc_ice_slot_indices(V)
        return [nr; ii[2]; ii[3]; ii[4]; ii[6]; ii[7]; ii[8]; ii[10]; ii[11]; ii[12]]
    end

    # ── (a) helper level ─────────────────────────────────────────────────────────────
    @testset "(a) the continuation at a number slot's own mu" begin
        for mu in (MU_NR, IMU[2], IMU[3], IMU[4])
            for a in (mu, 10.0 * mu, 1.0e2 * mu, 1.0e4 * mu, 1.0e6 * mu)
                Js = Scythe.lobe_transport_jacobian(-a, 0.0, mu)
                rs = Scythe.lobe_transport_density(-a, 0.0, mu)
                # even Jacobian, Ooyama's bound, odd density
                @test Js === Scythe.dbhyp(Scythe.ahyp(a, mu), mu)
                @test 0.5 <= Js <= 1.0
                @test rs === -Scythe.ahyp_smooth(a, mu)
                # J_s rho_s = nu + O(mu): the slot compresses its lobe as the moment does
                @test abs(Js * rs + a) <= mu
                # THE CONTINUITY INCREMENT IS THE nu-IMAGE OF THE POSITIVE SIDE: at nu = -a,
                # J_s(-rho_s D - G) is exactly minus the positive point's increment under the
                # mirrored flux divergence, J(+a)(-rho(+a) D + G).
                rp = Scythe.ahyp(a, mu)
                Jp = Scythe.lobe_transport_jacobian(a, rp, mu)
                for (D, G) in ((1.0e-3, 0.0), (0.0, 1.0e-2 * a), (-2.0e-3, -3.0e-2 * a))
                    inc_neg = Js * ((-rs * D) - G)
                    inc_pos = Jp * ((-rp * D) + G)
                    @test inc_neg == -inc_pos
                end
                # the clipped form it replaces: J = 1, rho = 0
                @test Scythe.dbhyp(max(Scythe.ahyp(-a, mu), 0.0), mu) === 1.0
            end
            # -> 1/2 deep in the lobe, 1 at the origin
            @test Scythe.lobe_transport_jacobian(-1.0e6 * mu, 0.0, mu) - 0.5 < 1.0e-6
            @test Scythe.lobe_transport_jacobian(-1.0e-6 * mu, 0.0, mu) ≈ 1.0 rtol = 1.0e-5
        end
        # Twice the slot's flux-divergence increment is the moment's, to O(mu/a), deep in the
        # lobe (under the clipped form it was the moment's, i.e. twice too far in nu).
        a = 1.0e4 * MU_NR; G = 50.0
        Js = Scythe.lobe_transport_jacobian(-a, 0.0, MU_NR)
        @test abs(2.0 * (Js * -G) + G) / G < 1.0e-3
        @test abs(2.0 * (1.0 * -G) + G) / G > 0.9
    end

    @testset "(a') the driver's number Jacobians at seeded lobes" begin
        mktempdir() do tmp
            Ss = Dict{Any,Any}()
            for num in (nothing, false, true)
                m, p, mo = nl_tile(tmp, "jac_$(num)"; ice = true, num)
                nu_n = copy(p.physical[:, :, 1])
                Scythe.advance_column(m, 1, 1)
                Ss[num] = (deepcopy(m.mc_scratch[Threads.threadid()]), nu_n, mo)
            end
            Son, nu_n, mo = Ss[true]; Soff = Ss[false][1]; Sdef = Ss[nothing][1]
            kDim = mo.grid_params.kDim
            V = mo.grid_params.vars
            cov = covered(V, true)
            # Default OFF.
            @test Scythe.KNOWN_OPTION_KEYS[:number_lobe_transport][1] === Bool
            for f in (:Jnr, :J_i1n, :J_i1a, :J_i1c, :J_i2n, :J_i3c)
                @test getfield(Sdef, f) == getfield(Soff, f)
            end
            pairs = ((:Jnr, :nu_nr, MU_NR), (:J_i1n, :nu_i1n, IMU[2]),
                     (:J_i1a, :nu_i1a, IMU[3]), (:J_i1c, :nu_i1c, IMU[4]))
            for (Jf, nf, mu) in pairs
                nu = getfield(Son, nf)
                lob = findall(<(0.0), nu)
                pos = findall(>=(0.0), nu)
                @test !isempty(lob)                                  # the premise
                Jon = getfield(Son, Jf); Joff = getfield(Soff, Jf)
                for k in lob
                    @test Jon[k] === Scythe.dbhyp(Scythe.ahyp_smooth(-nu[k], mu), mu)
                    @test Joff[k] === 1.0
                end
                @test any(k -> Jon[k] < 0.6, lob)                    # deep lobes: ~1/2
                @test Jon[pos] == Joff[pos]
            end
            # The PHYSICS reads the recovered, non-negative moment either way.
            for f in (:n_r, :i1n, :i1a, :i1c, :Tk, :Vtn, :Fnr, :NR_SRC)
                @test getfield(Son, f) == getfield(Soff, f)
            end
            # ...and the ice mass Jacobian (water_lobe_transport's) is untouched.
            @test Son.J_i1q == Soff.J_i1q && Son.Jr == Soff.Jr
        end
    end

    # ── (b) off = the code without it ────────────────────────────────────────────────
    @testset "(b) off: absent key == false, bitwise, warm and ice, multistep" begin
        mktempdir() do tmp
            for ice in (false, true)
                mA, pA, moA = nl_tile(tmp, "off_abs_$(ice)"; ice)
                mB, pB, moB = nl_tile(tmp, "off_set_$(ice)"; ice, num = false)
                @test pA.physical == pB.physical
                PA = run!(mA, pA, moA, 4)
                PB = run!(mB, pB, moB, 4)
                @test all(isfinite, PA)
                @test PA == PB
                @test mA.expdot_n == mB.expdot_n
            end
        end
    end

    # ── (c) on, number/habit slots non-negative: bitwise ─────────────────────────────
    @testset "(c) on with non-negative number columns: bitwise" begin
        mktempdir() do tmp
            for ice in (false, true)
                m1, p1, mo = nl_tile(tmp, "pos_on_$(ice)"; ice, positive = true, num = true)
                m0, p0, _ = nl_tile(tmp, "pos_off_$(ice)"; ice, positive = true, num = false)
                cov = covered(mo.grid_params.vars, ice)
                @test minimum(p1.physical[:, cov, 1]) >= 0.0               # the premise
                @test p1.physical == p0.physical
                advance_all!(m1, p1, mo); advance_all!(m0, p0, mo)
                @test m1.expdot_n == m0.expdot_n
                @test m1.var_np1 == m0.var_np1
            end
        end
    end

    # ── (d) on, with lobes: the tendency changes only at nu < 0 of the covered slots ─
    @testset "(d) on changes the tendency only at nu < 0 points of the covered slots" begin
        mktempdir() do tmp
            for ice in (false, true)
                m1, p1, mo = nl_tile(tmp, "neg_on_$(ice)"; ice, num = true)
                m0, p0, _ = nl_tile(tmp, "neg_off_$(ice)"; ice, num = false)
                nu_n = copy(p1.physical[:, :, 1])
                @test p1.physical == p0.physical
                advance_all!(m1, p1, mo); advance_all!(m0, p0, mo)
                V = mo.grid_params.vars
                cov = covered(V, ice)
                # the seeded lobes: the rain number and (ice) species 1's n, a, c; species 2
                # and 3 carry nothing, so their slots are zero and must not move
                seeded = ice ? cov[1:4] : cov
                nslot = size(nu_n, 2)
                for s in 1:nslot
                    E1 = m1.expdot_n[:, s]; E0 = m0.expdot_n[:, s]
                    X1 = m1.var_np1[:, s]; X0 = m0.var_np1[:, s]
                    if s in cov
                        lob = nu_n[:, s] .< 0.0
                        s in seeded && @test any(lob)                      # the premise
                        @test E1[.!lob] == E0[.!lob]
                        @test X1[.!lob] == X0[.!lob]
                        any(lob) && @test E1[lob] != E0[lob]               # it acts
                    else
                        @test E1 == E0
                        @test X1 == X0
                    end
                end
            end
        end
    end

    # ── the rain-number process budget ───────────────────────────────────────────────
    @testset "rain-number budget: inert, closes on the assembled tendency, refusal" begin
        mktempdir() do tmp
            for ice in (false, true), num in (false, true)
                # inert: the budget on, every state bit and tendency the same as off
                mA, pA, moA = nl_tile(tmp, "nb_off_$(ice)_$(num)"; ice, num)
                mB, pB, moB = nl_tile(tmp, "nb_on_$(ice)_$(num)"; ice, num, budget = 1)
                @test run!(mA, pA, moA, 3) == run!(mB, pB, moB, 3)
                @test mA.expdot_n == mB.expdot_n
                # closure: one step's probe sums are ts x the assembled number tendency, split
                # by the state-n sign of nu_nr (no mixing leg is added after the probe here)
                m, p, mo = nl_tile(tmp, "nb_close_$(ice)_$(num)"; ice, num, budget = 1)
                nr = covered(mo.grid_params.vars, false)[1]
                nu_n = copy(p.physical[:, nr, 1])
                st = m.mc_water_stats
                fill!(st, 0.0)
                advance_all!(m, p, mo)
                ts = mo.ts
                E = m.expdot_n[:, nr]
                lob = nu_n .< 0.0
                Lsum = sum(st[Scythe.MC_NB_L + k, :] |> sum for k in 0:(Scythe.MC_NB_TERMS - 1))
                Psum = sum(st[Scythe.MC_NB_P + k, :] |> sum for k in 0:(Scythe.MC_NB_TERMS - 1))
                @test Lsum ≈ ts * sum(E[lob]) rtol = 1.0e-9
                @test Psum ≈ ts * sum(E[.!lob]) rtol = 1.0e-9
                @test sum(st[Scythe.MC_NB_LPTS, :]) == count(lob)
                # the terms are where they should be: no self-collection or evaporation loss at
                # a clipped point (both gated at n_r = 0), and the sedimentation term is live
                @test sum(st[Scythe.MC_NB_L + 3, :]) == 0.0
                @test sum(st[Scythe.MC_NB_L + 4, :]) == 0.0
                @test sum(st[Scythe.MC_NB_L + 5, :]) != 0.0
                ice || @test sum(st[Scythe.MC_NB_L + 6, :]) == 0.0
                # the trace: the first call sets the start, the next report closes the interval
                fill!(st, 0.0)
                Scythe.rain_number_budget_trace(m, 1)
                @test st[Scythe.MC_NB_SEEN, 1] == 1.0
                @test st[Scythe.MC_NB_INEG, 1] ≈ sum(min.(p.physical[:, nr, 1], 0.0)) rtol = 1.0e-12
                @test st[Scythe.MC_NB_IPOS, 1] ≈ sum(max.(p.physical[:, nr, 1], 0.0)) rtol = 1.0e-12
                # one step later (interval 1) the report row closes the interval: the L-class
                # terms are the probe's, and dI - sum = resid
                advance_all!(m, p, mo; t = 1)
                Scythe.calcTendency(m); gridTransform!(p)
                csv = joinpath(tmp, "rain_number_budget.csv")
                isfile(csv) && mv(csv, csv * ".prev"; force = true)
                ineg0 = st[Scythe.MC_NB_INEG, 1]
                Scythe.rain_number_budget_trace(m, 2)
                lines = readlines(csv)
                @test lines[1] == Scythe.RNB_CSV_HEADER
                hdr = split(lines[1], ","); row = parse.(Float64, split(lines[2], ","))
                col(n) = row[findfirst(==(n), hdr)]
                @test col("steps") == 1.0
                @test col("L_dI") ≈ sum(min.(p.physical[:, nr, 1], 0.0)) -
                                   ineg0 rtol = 1.0e-9 atol = 1.0e-6
                @test col("L_resid") ≈ col("L_dI") - col("L_sum") rtol = 1.0e-9 atol = 1.0e-6
                @test col("L_sed") != 0.0
            end
            # refused without a rain-number slot
            m, p, mo = nl_tile(tmp, "nb_1m"; budget = 1, rain_moments = 1)
            @test_throws ErrorException Scythe.advance_column(m, 1, 1)
            @test Scythe.KNOWN_OPTION_KEYS[:rain_number_budget][1] === Int
            @test length(Scythe.MC_WATER_STATS) == Scythe.MC_STATS_LAST
        end
    end

    @testset "allocation-free with the continuation and the budget acting" begin
        mktempdir() do tmp
            for ice in (false, true)
                m, p, mo = nl_tile(tmp, "alloc_$(ice)"; ice, num = true, budget = 1)
                kDim = mo.grid_params.kDim
                Scythe.moist_compressible_XZ(m, 1, kDim, 2)          # compile
                @test (@allocations Scythe.moist_compressible_XZ(m, 1, kDim, 2)) == 0
            end
        end
    end
end
