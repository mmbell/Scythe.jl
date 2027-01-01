# test/test_wt_trace_floor.jl -- the numerical trace floor of the FV/DG condensate transport
# (`options[:wt_trace_floor]`, default ON under :fv_condensate/:dg_condensate/:fv/:dg; user decision
# 2026-12-04: "anything below machine precision is not trustworthy anyway").
#
# THE RULE. At the end of the patch transport step (after advection, sedimentation and the
# implicit vertical diffusion, before the new state is stored), every family whose LEAD mass
# satisfies |ρ_lead| < eps(Float64)·ρ_d (ρ_d the dry density the state was carried to) has ALL its
# moments set to zero together: mass, number and habit moments, so no number without mass and no
# orphan habit. Symmetric in sign: a tiny negative lead is zeroed too, a negative at or above the
# threshold is left as it is (an unclamped diagnostic). Condensate families only: the vapor of the
# experimental all-water :fv/:dg is never floored. The removed water is dropped and booked in
# a running ledger (signed, volume-weighted with the transport's own sub-cell volumes, r-weighted in
# the cylindrical metric) that closes the FV water budget. With the option OFF the transport is
# bitwise what it was before the floor existed (development f86a5ef).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")
include("wt_floor_off_guard.jl")

const WTF = Scythe
const WTF_EPS = eps(Float64)

@testset "FV/DG condensate trace floor (|lead| < eps * rho_d zeroes the family)" begin
    tmp = mktempdir()

    @testset "the kernel: threshold, families, sign symmetry, ledger (Cartesian and cylindrical)" begin
        for cyl in (false, true)
            g = WTF.WTGrid(WTF.WTAxis(0.0, 6000.0, 2; cylindrical = cyl), WTF.WTAxis(0.0, 3000.0, 2))
            nz, nx = g.nz, g.nx
            # families: cloud [1]; rain [2, 3]; ice [4, 5, 6, 7]
            work = WTF.WTWork(g, 7, [WTF.WTFamily([1]), WTF.WTFamily([2, 3]), WTF.WTFamily([4, 5, 6, 7])])
            ismass = [true, true, false, true, false, false, false]
            rd = [1.2 - 0.1 * k for k in 1:nz, i in 1:nx]
            thr(k, i) = WTF_EPS * rd[k, i]
            U = [fill(1.0e-3, nz, nx) for _ in 1:7]
            U[3] .= 1.0e4; U[5] .= 1.0e7; U[6] .= 1.0e-9; U[7] .= 2.0e-9
            # (1, 1): cloud just below the threshold                -> zeroed
            U[1][1, 1] = 0.5 * thr(1, 1)
            # (2, 1): cloud a tiny NEGATIVE below the threshold      -> zeroed
            U[1][2, 1] = -0.5 * thr(2, 1)
            # (3, 1): cloud NEGATIVE above the threshold             -> untouched (diagnostic)
            U[1][3, 1] = -2.0 * thr(3, 1)
            # (4, 1): cloud subnormal                                 -> zeroed
            U[1][4, 1] = 5.0e-324
            # (1, 2): rain at the threshold exactly (not below)       -> untouched
            U[2][1, 2] = thr(1, 2); U[3][1, 2] = 3.0
            # (2, 2): rain below with a large number                  -> rain AND number zeroed
            U[2][2, 2] = 0.25 * thr(2, 2); U[3][2, 2] = 7.0e3
            # (3, 2): rain lead exactly 0, orphan number              -> number zeroed (no mass moved)
            U[2][3, 2] = 0.0; U[3][3, 2] = 5.0
            # (4, 2): ice below with number and habit moments         -> the whole family zeroed
            U[4][4, 2] = 1.0e-200; U[5][4, 2] = 1.0e3; U[6][4, 2] = 1.0e-210; U[7][4, 2] = -1.0e-224
            # (5, 2): ice above, tiny habit moments                   -> untouched
            U[4][5, 2] = 1.0e-12; U[6][5, 2] = 1.0e-300; U[7][5, 2] = -1.0e-224
            # (6, 3): a value that is below at one dry density and above at a smaller one
            U[1][6, 3] = 0.9 * WTF_EPS * rd[6, 3]
            U[1][6, 4] = 0.9 * WTF_EPS * rd[6, 3]; rd[6, 4] = 0.5 * rd[6, 3]
            # (5, 5): a NaN is never touched
            U[1][5, 5] = NaN
            U0 = deepcopy(U)
            cm = zeros(nx); cn = zeros(Int, 7, nx); cneg = zeros(Int, nx)
            floored = trues(7)
            WTF.wt_trace_floor!(U, work, rd, 1, nx, ismass, floored, cm, cn, cneg)
            @test U[1][1, 1] === 0.0 && U[1][2, 1] === 0.0 && U[1][4, 1] === 0.0
            @test U[1][3, 1] === U0[1][3, 1]
            @test U[2][1, 2] === U0[2][1, 2] && U[3][1, 2] === 3.0
            @test U[2][2, 2] === 0.0 && U[3][2, 2] === 0.0
            @test U[2][3, 2] === 0.0 && U[3][3, 2] === 0.0
            @test all(U[m][4, 2] === 0.0 for m in 4:7)
            @test all(U[m][5, 2] === U0[m][5, 2] for m in 4:7)
            @test U[1][6, 3] === 0.0 && U[1][6, 4] === U0[1][6, 4]
            @test isnan(U[1][5, 5])
            # nothing else moved
            changed = [(m, k, i) for m in 1:7, k in 1:nz, i in 1:nx
                       if !(U[m][k, i] === U0[m][k, i]) && !(isnan(U[m][k, i]) && isnan(U0[m][k, i]))]
            @test sort(changed) == sort([(1, 1, 1), (1, 2, 1), (1, 4, 1), (2, 2, 2), (3, 2, 2), (3, 3, 2),
                                         (4, 4, 2), (5, 4, 2), (6, 4, 2), (7, 4, 2), (1, 6, 3)])
            # the ledger: signed removed WATER MASS (mass moments only), with the transport's own
            # sub-cell volumes; per column; events per family lead; tiny negatives
            vol(k, i) = g.ax.v[i] * g.az.h[k]
            @test cm[1] == vol(1, 1) * U0[1][1, 1] + vol(2, 1) * U0[1][2, 1] + vol(4, 1) * U0[1][4, 1]
            @test cm[2] == vol(2, 2) * U0[2][2, 2] + vol(4, 2) * U0[4][4, 2]
            @test cm[3] == vol(6, 3) * U0[1][6, 3]
            @test cn[1, 1] == 3 && cn[2, 2] == 2 && cn[4, 2] == 1 && cn[1, 3] == 1 && sum(cn) == 7
            @test cneg[1] == 1 && sum(cneg) == 1
            # a second application changes nothing
            U1 = deepcopy(U)
            WTF.wt_trace_floor!(U, work, rd, 1, nx, ismass, floored, cm, cn, cneg)
            @test all(isequal(U[m], U1[m]) for m in 1:7) && sum(cn) == 0 && all(==(0.0), cm)
            # a family that is not floored (the vapor under the all-water :fv/:dg) is never touched
            V = [fill(0.5 * WTF_EPS, nz, nx)]
            wv = WTF.WTWork(g, 1, [WTF.WTFamily([1])])
            WTF.wt_trace_floor!(V, wv, rd, 1, nx, [true], [false], cm, zeros(Int, 1, nx), cneg)
            @test all(==(0.5 * WTF_EPS), V[1]) && all(==(0.0), cm)
        end
    end

    @testset "the option: registered, default ON on the FV/DG paths, off by request" begin
        @test haskey(Scythe.KNOWN_OPTION_KEYS, :wt_trace_floor)
        @test Scythe.fvw_trace_floor_on(Dict{Symbol,Any}())
        @test !Scythe.fvw_trace_floor_on(Dict{Symbol,Any}(:wt_trace_floor => false))
        for mode in (:fv_condensate, :dg_condensate)
            model, patch, pts, col = fvm_model(tmp, "opt_$(mode)"; mode)
            fvm_seed!(patch, pts, model, col)
            mt = createModelTile(patch, patch, model, sparse(Int64[], Int64[], Float64[],
                                 size(patch.spectral, 1), size(patch.spectral, 2)))
            @test Scythe.fvw_patch(patch, model, mt.fvw).floor
            m2, p2, pts2, col2 = fvm_model(tmp, "optoff_$(mode)"; mode,
                                           extra = Dict{Symbol,Any}(:wt_trace_floor => false))
            fvm_seed!(p2, pts2, m2, col2)
            mt2 = createModelTile(p2, p2, m2, sparse(Int64[], Int64[], Float64[],
                                  size(p2.spectral, 1), size(p2.spectral, 2)))
            @test !Scythe.fvw_patch(p2, m2, mt2.fvw).floor
        end
    end

    @testset "OFF is bitwise the transport before the floor (development f86a5ef)" begin
        # (re-based for the v2.0.0 constrained-Galerkin vertical SI default: the guard's
        # fixtures run the SI with the key absent; was 0x2c09cb429db14828 on the row
        # replacement. RESEED_LIST_v2defaults.txt)
        # MELT DEFAULTS (2026-12-06): the guard's ice cases ran the original ISHMAEL melting
        # coefficients; 0x42ee1ac3659ccb75 is reproduced bitwise with both melting options
        # pinned off, and the second value is the same guard on the default (corrected)
        # coefficients (census_melt/RESEED_LIST_meltdefaults.txt).
        # ORDER-FREE DG FALLBACK SWEEP (3f8dc39, re-seeded 2026-12-25): the two values were
        # 0x42ee1ac3659ccb75 and 0xbabd0810f13e421a, both still reproduced bitwise with
        # Scythe.WT_DG_SWEEP_IN_PLACE[] = true.
        # CAPACITANCE CONTINUITY (2026-12-26): the ice values re-seeded for the exact 1/1.57 and 1/1.75 of
        # `capacitance_gamma`; with the Fortran's 0.6369427 and 0.5714285 put back the old ones return bitwise.
        # (They were 0xa20b0ca2ea68efac and 0x98b3ef4e4f6c90ad.)
        # JULIA 1.13.6 (2027-01-01): `old` re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        # DEFAULTS (2027-01-01, :subcell and :continuous): both arms with the defaults before them, by name,
        # then on the defaults.
        old = Dict{Symbol,Any}(:wt_trace_floor => false, :dg_limiter => :mood_outflow,
                               :wt_ratio_reconstruction => :limited)
        @test wt_floor_off_guard(tmp; extra = merge(old, Dict{Symbol,Any}(:ice_prandtl_cp => false,
                 :ice_melt_capacitance => false))) == 0xaca1db9c76e0964d
        @test wt_floor_off_guard(tmp; extra = old) == 0x76489f5535a4ae79
        h0 = wt_floor_off_guard(tmp; extra = Dict{Symbol,Any}(:wt_trace_floor => false,
                 :ice_prandtl_cp => false, :ice_melt_capacitance => false))
        @printf("  floor-off model guard, original melt: 0x%016x (expected 0xd2c2d2d19cb779f0)\n", h0)
        @test h0 == 0xd2c2d2d19cb779f0
        h = wt_floor_off_guard(tmp; extra = Dict{Symbol,Any}(:wt_trace_floor => false))
        @printf("  floor-off model guard: 0x%016x (expected 0x33f4bca941e6fc53)\n", h)
        @test h == 0x33f4bca941e6fc53
        # the spline path never sees the option
        m1, p1, pts, col = fvm_model(tmp, "spl_f1"; fv = false)
        fvm_seed!(p1, pts, m1, col)
        m2, p2, _, _ = fvm_model(tmp, "spl_f2"; fv = false, extra = Dict{Symbol,Any}(:wt_trace_floor => true))
        fvm_seed!(p2, pts, m2, col)
        o1, _, _ = fvm_run(m1, p1, 1, 4)
        o2, _, _ = fvm_run(m2, p2, 1, 4)
        @test o1.physical == o2.physical
    end

    # every point of the carried state: a family whose lead is below eps * rho_d (rho_d the
    # dry density the step carried the state to) holds nothing at all
    function floor_violations(fp)
        kD = fp.kDim
        rd1 = view(fp.sh.aux, :, Scythe.FVW_RD1)
        nv = 0
        for f in fp.work.families
            lead = f.moments[1]
            for gg in axes(fp.sh.state, 1)
                abs(fp.sh.state[gg, lead]) < WTF_EPS * rd1[gg] || continue
                any(m -> fp.sh.state[gg, m] != 0.0, f.moments) && (nv += 1)
            end
        end
        return nv
    end

    @testset "ON: the carried state holds no sub-eps family, on every geometry and scheme" begin
        for c in WFG_CASES
            model, patch, pts, col = fvm_model(tmp, "on_" * c.tag; mode = c.mode, ice = c.ice,
                                               ts = c.ts, axisym = c.axisym)
            raw = fvm_seed!(patch, pts, model, col; axisym = c.axisym,
                            xr = c.axisym ? 2000.0 : 9000.0)
            viol = Ref(0); acted = Ref(0)
            rec = (t, shared, fp) -> (viol[] += floor_violations(fp); acted[] = fp.floor_pts)
            out, fp, _ = fvm_run(model, patch, 1, 12; raw = raw, record = rec)
            line = Scythe.fvw_census_line(fp)
            println("  ", c.tag, ": ", line[findfirst("trace floor", line)[1]:end])
            @test fp.floor && viol[] == 0 && acted[] > 0 && fp.trans_new_neg == 0
            @test occursin("trace floor", line)
            # without the floor the same run carries sub-eps families (the floor has work to do)
            m2, p2, pts2, col2 = fvm_model(tmp, "off_" * c.tag; mode = c.mode, ice = c.ice,
                                           ts = c.ts, axisym = c.axisym,
                                           extra = Dict{Symbol,Any}(:wt_trace_floor => false))
            raw2 = fvm_seed!(p2, pts2, m2, col2; axisym = c.axisym, xr = c.axisym ? 2000.0 : 9000.0)
            v2 = Ref(0)
            o2, f2, _ = fvm_run(m2, p2, 1, 12; raw = raw2,
                                record = (t, s, fp) -> (v2[] += floor_violations(fp)))
            @test v2[] > 0 && f2.floor_pts == 0 && f2.floor_mass == 0.0
            @test occursin("trace floor off", Scythe.fvw_census_line(f2))
        end
    end

    @testset "ON: the removed water closes the FV water budget (x-z and axisymmetric, FV and DG)" begin
        for axisym in (false, true), mode in (:fv, :dg)
            model, patch, pts, col = fvm_model(tmp, "bud_$(mode)_$(axisym)"; mode, axisym)
            raw = fvm_seed!(patch, pts, model, col; axisym, xr = axisym ? 2000.0 : 9000.0)
            w = fvm_weights(model, patch)
            Wprev = Ref(NaN); worst = Ref(0.0); fl = Ref(0.0)
            rec = function (t, shared, fp)
                Wt = fvm_total_water(fp, w)
                g = fp.work.grid
                o = sum(model.ts * sum(g.ax.v .* fp.work.Fsed[m][1, :]) for m in fvm_mass_moments(fp))
                isnan(Wprev[]) || (worst[] = max(worst[], abs(Wt - Wprev[] + o + fp.floor_mass_step) / Wt))
                Wprev[] = Wt
                fl[] += abs(fp.floor_mass_step)
            end
            out, fp, _ = fvm_run(model, patch, 1, 40; raw = raw, record = rec)
            line = Scythe.fvw_census_line(fp)
            @printf("  %s %s: removed %.3e (|sum| per step %.3e) of %.3e; per-step budget %.1e; run budget %.1e\n",
                    axisym ? "r-z" : "x-z", mode, fp.floor_mass, fl[], fp.water, worst[],
                    abs(fp.water - fp.water0 + fp.sfc_mass + fp.floor_mass) / fp.water0)
            @test fp.floor_pts > 0 && worst[] < 1e-13 &&
                  abs(fp.water - fp.water0 + fp.sfc_mass + fp.floor_mass) / fp.water0 < 1e-12
            # the removal is below the rounding of the domain total, step by step
            @test fl[] / 40 < 1e-13 * fp.water
        end
    end

    @testset "ON: the FV step still allocates nothing" begin
        model, patch, pts, col = fvm_model(tmp, "alloc_on"; ice = true, ts = 0.25, mode = :dg_condensate)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 3; raw = raw)
        @test fp.floor
        # THE SERIAL PATCH STEP is what is measured: with more than one thread `fvw_patch` sets
        # `fp.threaded`, and every `Threads.@threads` region allocates its task objects (a
        # fixed count per phase, independent of the grid). The gate protects the kernels and
        # the per-step arrays, which are the same code on both paths; the threaded split is
        # held to the serial result bitwise by "the patch step split over threads".
        fp.threaded = false
        a = @allocations Scythe.fvw_transport!(fp, model.ts)
        @test a == 0
    end
end
