# test_water_transport_model.jl -- F1: the finite-volume water transport coupled to the
# moist-compressible XZ set (options[:water_transport] = :fv; src/water_transport_model.jl).
# Driver-level properties on a small walled RiRk slice in the O01 configuration family, stepped
# in one process with the exact phase sequence of `model_loop` (tiles, the shared spectral
# B-sum, phase A / patch transport / phase B).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

@testset "water transport coupled to the model (:fv_condensate, :dg_condensate; experimental :fv, :dg)" begin
    tmp = mktempdir()

    @testset "option registry and refusals" begin
        @test Scythe.water_transport_mode(Dict{Symbol,Any}()) === :spline
        @test Scythe.water_transport_mode(Dict{Symbol,Any}(:water_transport => :fv)) === :fv
        @test_throws ErrorException Scythe.water_transport_mode(Dict{Symbol,Any}(:water_transport => :weno))
        @test Scythe.water_transport_mode(Dict{Symbol,Any}(:water_transport => :fv_condensate)) === :fv_condensate
        @test Scythe.water_transport_mode(Dict{Symbol,Any}(:water_transport => :dg)) === :dg
        @test Scythe.water_transport_mode(Dict{Symbol,Any}(:water_transport => :dg_condensate)) === :dg_condensate
        @test haskey(Scythe.KNOWN_OPTION_KEYS, :water_transport)
        # a transform on an FV slot is refused at tile construction
        model, patch, pts, col = fvm_model(tmp, "refuse"; extra = Dict{Symbol,Any}(:condensate_transform => :bhyp))
        fvm_seed!(patch, pts, model, col)
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        @test_throws ErrorException createModelTile(patch, patch, model, hrm)
        model, patch, pts, col = fvm_model(tmp, "refusev"; extra = Dict{Symbol,Any}(:vapor_transform => :bhyp))
        fvm_seed!(patch, pts, model, col)
        @test_throws ErrorException createModelTile(patch, patch, model, hrm)
    end

    @testset "explicit :spline is bitwise the default" begin
        m1, p1, pts, col = fvm_model(tmp, "spl1"; fv = false)
        fvm_seed!(p1, pts, m1, col)
        m2, p2, _, _ = fvm_model(tmp, "spl2"; fv = false,
                                 extra = Dict{Symbol,Any}(:water_transport => :spline))
        fvm_seed!(p2, pts, m2, col)
        o1, _, _ = fvm_run(m1, p1, 1, 4)
        o2, _, _ = fvm_run(m2, p2, 1, 4)
        @test o1.physical == o2.physical
    end

    @testset "constant mixing ratio stays constant (no physics)" begin
        q0 = 1.0e-3
        model, patch, pts, col = fvm_model(tmp, "q0"; condensation = false, precipitation = false)
        raw = fvm_seed!(patch, pts, model, col; qconst = q0)
        V = model.grid_params.vars
        id = V["rho_d"]; kDim = model.grid_params.kDim
        # the model's own reference dry density (the .ref fit), so q starts exactly at q0
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        mt0 = createModelTile(patch, patch, model, hrm)
        rdbar = collect(view(Scythe.ref_rho_d(mt0.ref_state), :, 1))
        rc_i = Scythe.mc_slot(V, "rho_c")
        for g in 1:size(raw, 1)
            raw[g, rc_i, 1] = q0 * rdbar[mod1(g, kDim)]
        end
        dpre = 0.0; dpost = 0.0
        rec = function (t, shared, fp)
            # against the pre-refit dry density the closure tracked
            rc = reshape(view(fp.sh.state, :, 1), kDim, :)
            dpre = max(dpre, maximum(abs.(rc ./ (q0 .* fp.rhod_prev) .- 1)))
        end
        out, fp, _ = fvm_run(model, patch, 1, 40; record = rec, raw = raw)
        rd = out.physical[:, id, 1] .+ [rdbar[mod1(g, kDim)] for g in 1:size(out.physical, 1)]
        dpost = maximum(abs.(out.physical[:, Scythe.mc_slot(V, "rho_c"), 1] ./ (q0 .* rd) .- 1))
        @printf("  q = const over 40 steps: vs pre-refit ρ_d %.2e; vs the refitted ρ_d the physics reads %.2e; max|ε| %.1e /s\n",
                dpre, dpost, fp.eps_max)
        @test dpre < 1e-10 && dpost < 1e-3
    end

    @testset "warm: positivity, exact condensate budget, energy ledger" begin
        model, patch, pts, col = fvm_model(tmp, "warm")
        raw = fvm_seed!(patch, pts, model, col)
        w = fvm_weights(model, patch)
        hx = fvm_weights(model, patch)
        kDim = model.grid_params.kDim
        bres = 0.0; eres = 0.0
        rec = function (t, shared, fp)
            g = fp.work.grid
            dm = 0.0; out = 0.0; eout = 0.0; scale = 0.0
            for m in 1:fp.nmom
                fp.ecol[m] == 0 && m != 1 && continue          # mass moments: cloud + rain
                dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                if fp.ecol[m] > 0
                    e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                    out += model.ts * sum(g.ax.h .* fp.work.Fsed[m][1, :])
                    eout += model.ts * sum(g.ax.h .* e[1, :] .* fp.work.Fsed[m][1, :])
                end
            end
            bres = max(bres, abs(dm + out) / scale)
            dE = sum(hx .* view(fp.sh.out, :, 1))
            eres = max(eres, abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
        end
        out, fp, _ = fvm_run(model, patch, 1, 40; raw = raw, record = rec)
        println("  ", Scythe.fvw_census_line(fp))
        @printf("  per-step condensate budget residual %.1e (relative); energy ledger closure %.1e (relative to the gross increment)\n",
                bres, eres)
        @test fp.trans_new_neg == 0 && fp.courant_max < 0.5 && bres < 1e-12 && eres < 1e-12
    end

    @testset ":fv carries the vapor; total water closes against the surface flux" begin
        for ice in (false, true)
            model, patch, pts, col = fvm_model(tmp, "wtot$(ice)"; ice, ts = ice ? 0.25 : 0.5)
            raw = fvm_seed!(patch, pts, model, col)
            w = fvm_weights(model, patch)
            W0 = Ref(NaN); Wprev = Ref(NaN); out = Ref(0.0); worst = Ref(0.0)
            rec = function (t, shared, fp)
                Wt = fvm_total_water(fp, w)
                g = fp.work.grid
                o = sum(model.ts * sum(g.ax.h .* fp.work.Fsed[m][1, :]) for m in fvm_mass_moments(fp))
                if !isnan(Wprev[])
                    worst[] = max(worst[], abs(Wt - Wprev[] + o) / Wt)
                end
                Wprev[] = Wt
            end
            # the first step's increment is measured from the initial state
            out1, fp, mts = fvm_run(model, patch, 1, ice ? 20 : 40; raw = raw, record = rec)
            @printf("  :fv %s: vapor moment %d (%s); worst per-step total-water residual %.1e (relative); %s\n",
                    ice ? "ice" : "warm", fp.work.nmom, fp.names[end], worst[],
                    Scythe.fvw_census_line(fp))
            @test mts[1].fvw.vapor == fp.nmom && fp.names[end] == "rho_v" && worst[] < 1e-13 &&
                  abs(fp.water - fp.water0 + fp.sfc_mass) / fp.water0 < 1e-12
        end
    end

    @testset ":dg (DG-P2, FV fallback): positive, total water closes" begin
        for ice in (false, true)
            model, patch, pts, col = fvm_model(tmp, "dg$(ice)"; mode = :dg, ice,
                                               ts = ice ? 0.25 : 0.5)
            raw = fvm_seed!(patch, pts, model, col)
            w = fvm_weights(model, patch)
            Wprev = Ref(NaN); worst = Ref(0.0)
            rec = function (t, shared, fp)
                Wt = fvm_total_water(fp, w)
                g = fp.work.grid
                o = sum(model.ts * sum(g.ax.h .* fp.work.Fsed[m][1, :]) for m in fvm_mass_moments(fp))
                isnan(Wprev[]) || (worst[] = max(worst[], abs(Wt - Wprev[] + o) / Wt))
                Wprev[] = Wt
            end
            out, fp, mts = fvm_run(model, patch, 1, ice ? 20 : 40; raw = raw, record = rec)
            println("  ", Scythe.fvw_census_line(fp))
            @test fp.work.reconstruction === :dg && fp.trans_new_neg == 0 && worst[] < 1e-13
        end
    end

    @testset "the physics reads the carried state, signed; the step starts from it" begin
        model, patch, pts, col = fvm_model(tmp, "recov")
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 2; raw = raw)
        mt = mts[1]
        sc = fp.slots[1]
        g = 7
        fp.sh.state[g, 1] = -3.0e-9                       # a carried overdraw
        Scythe.fvw_load!(mt, fp.sh, 1)
        @test mt.tile.physical[g, sc, 1] == -3.0e-9 && mt.fvw.raw[g, 1] == -3.0e-9
        expd = zeros(size(mt.var_np1))
        Scythe._fvw_euler_sources!(mt.var_np1, mt.tile.physical, expd, mt.fvw, 1,
                                   size(mt.var_np1, 1), model.ts)
        @test mt.var_np1[g, sc] == -3.0e-9
    end

    @testset "the Euler source step: a whole-reservoir sink lands >= 0, rounding only" begin
        # FV RCE b3613b0 probe (step 7681 from the 30 h checkpoint): rain 7.099513e-12 at
        # 9.75 km, ICE_R = -raw/ts to rounding (the ice stage took the whole reservoir, κΔt >> 1),
        # no evaporation, post-physics -8.08e-28: one ulp below zero through the slot's own
        # arithmetic `raw + ts*S`, which the ice stage's guard (formed on rho_d*q) does not see.
        raw = 7.099513e-12; ts = 0.5
        src = -raw / ts
        while raw + ts * src >= 0.0
            src = prevfloat(src)
        end
        @test raw + ts * src < 0.0                         # the measured case
        v = Scythe.fvw_euler_value(raw, 0.0, src, ts)
        @test v >= 0.0 && v <= 8 * eps(raw)
        # a draw past the reservoir by more than rounding stays visible
        big = -(raw / ts) * (1 + 1.0e-6)
        @test Scythe.fvw_euler_value(raw, 0.0, big, ts) === raw + ts * big
        # a carried negative, a source, an ordinary sink: the plain Euler value, bitwise
        @test Scythe.fvw_euler_value(-3.0e-9, 0.0, -1.0e-9, ts) === -3.0e-9 + ts * -1.0e-9
        @test Scythe.fvw_euler_value(raw, 0.0, 1.0e-12, ts) === raw + ts * 1.0e-12
        @test Scythe.fvw_euler_value(raw, 0.0, -0.5 * raw, ts) === raw + ts * (-0.5 * raw)
        # with a reference profile the guard reads the full value, (raw - ref) + ts*S + ref
        ref = 1.0e-13
        s2 = -raw / ts
        while ((raw - ref) + ts * s2) + ref >= 0.0
            s2 = prevfloat(s2)
        end
        w = Scythe.fvw_euler_value(raw, ref, s2, ts)
        @test w + ref >= 0.0
    end

    @testset "regular-grid output carries the FV state, not the spline copy" begin
        model, patch, pts, col = fvm_model(tmp, "regout")
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 5; raw = raw)
        rp = Springsteel.getRegularGridpoints(out)
        rph = Springsteel.regularGridTransform(out, rp)
        sc = Scythe.mc_slot(model.grid_params.vars, "rho_c")
        negspline = count(<(0.0), view(rph, :, sc, 1))
        Scythe.fvw_regular_overwrite!(rph, rp, out, model)
        slots = Scythe.fvw_fv_slots(model)
        kDim = model.grid_params.kDim
        g = fp.work.grid
        nbad = 0
        for r in 1:size(rp, 1)
            i = clamp(searchsortedlast(g.ax.xf, rp[r, 1]), 1, g.nx)
            k = clamp(searchsortedlast(g.az.xf, rp[r, end]), 1, kDim)
            for s in slots
                nbad += rph[r, s, 1] != out.physical[(i - 1) * kDim + k, s, 1]
            end
        end
        @printf("  regular output: spline copy had %d negative rho_c points; after the FV overwrite %d\n",
                negspline, count(<(0.0), view(rph, :, sc, 1)))
        # the remaining negatives are the carried microphysics overdraw (shown, never hidden)
        nfv = count(<(0.0), view(out.physical, :, sc, 1))
        @test nbad == 0 && count(<(0.0), view(rph, :, sc, 1)) <= nfv && negspline > nfv
    end

    @testset "the non-finite trap names the stage, slot and point" begin
        model, patch, pts, col = fvm_model(tmp, "trap"; extra = Dict{Symbol,Any}(:fv_nonfinite_trap => true))
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 2; raw = raw)
        mt = mts[1]
        @test Scythe.fvw_trap_on(model)
        mt.var_np1[11, model.grid_params.vars["w"]] = NaN
        msg = try
            Scythe.fvw_trap(mt.var_np1, mt, "test"); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("slot(s) w at tile row 11", msg)
        # ... and the patch-state trap after the transport names the moment, the row and the
        # post-physics values there
        @test Scythe.fvw_trap_state(fp, model) === nothing
        fp.sh.state[7, 1] = NaN
        msg2 = try
            Scythe.fvw_trap_state(fp, model); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("after the transport: $(fp.names[1]) at patch row 7", msg2) &&
              occursin("post-physics there", msg2)
    end

    @testset "a physical-value file IC seeds the FV state from its own values" begin
        # A compact positive condensate profile (a thin ice layer) that the spline fit of the
        # IC undershoots below zero around its edges.
        model, patch, pts, col = fvm_model(tmp, "csvic"; mode = :fv_condensate, ice = true, ts = 0.25)
        raw = fvm_seed!(patch, pts, model, col; iamp = 0.0)
        V = model.grid_params.vars; kDim = model.grid_params.kDim
        for g in 1:size(raw, 1)
            z = pts[g, end]
            q = (6800.0 <= z <= 7200.0) ? 2.0e-4 : 0.0                 # a top hat: rings under a fit
            raw[g, V["rho_i1"], 1] = q; raw[g, V["n_i1"], 1] = q / 1.0e-10
            raw[g, V["a_i1"], 1] = q / 1800.0; raw[g, V["c_i1"], 1] = q / 1800.0
        end
        names_ = sort(collect(keys(V)); by = v -> V[v])
        csvf = joinpath(tmp, "csvic_ics.csv")
        wcsv(r) = Scythe.CSV.write(csvf, Scythe.DataFrame([v => r[:, V[v], 1] for v in names_]))
        wcsv(raw)
        p2 = deepcopy(patch); p2.physical .= raw
        spectralTransform!(p2); gridTransform!(p2)                       # what the model loads
        @test minimum(p2.physical[:, V["rho_i1"], 1]) < 0.0             # the fit undershoots
        hrm = sparse(Int64[], Int64[], Float64[], size(p2.spectral, 1), size(p2.spectral, 2))
        mt = createModelTile(p2, p2, model, hrm)
        fp = Scythe.fvw_patch(p2, model, mt.fvw)
        stub = (; initial_conditions = csvf, grid_params = model.grid_params)
        Scythe.fvw_init_state!(fp, p2.physical, stub)                    # must not refuse
        w = fvm_weights(model, p2)
        ok = true; mass_err = 0.0
        for m in 1:fp.nmom
            s = fp.slots[m]
            ok &= view(fp.sh.state, :, m) == raw[:, s, 1]                # the file's own values
            ok &= minimum(view(fp.sh.state, :, m)) >= 0.0
            tot = sum(w .* raw[:, s, 1])
            tot > 0 && (mass_err = max(mass_err, abs(sum(w .* view(fp.sh.state, :, m)) / tot - 1)))
        end
        @printf("  file IC: FV state == file values %s; seeded mass vs the file's quadrature %.1e; fitted min rho_i1 %.2e\n",
                ok, mass_err, minimum(p2.physical[:, V["rho_i1"], 1]))
        @test ok && mass_err == 0.0
        @test minimum(p2.physical[:, V["rho_i1"], 1]) < 0.0             # the spline slots keep the fit
        # a genuinely negative value in the file is still refused
        raw[5, V["rho_c"], 1] = -1.0e-9
        wcsv(raw)
        @test_throws ErrorException Scythe.fvw_init_state!(fp, p2.physical, stub)
        # a file with no condensate: the zero state, as the fitted path gives
        raw .= 0.0
        wcsv(raw)
        Scythe.fvw_init_state!(fp, p2.physical .* 0.0, stub)
        @test all(==(0.0), fp.sh.state)
    end

    @testset "restart sidecar round trip" begin
        model, patch, pts, col = fvm_model(tmp, "rst")
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 3; raw = raw)
        stub = (; output_dir = tmp)
        Scythe.fvw_write_restart(stub, 1.5, fp)
        cp = Scythe.checkpoint_path(tmp, 1.5)
        @test isfile(Scythe.fvw_sidecar_path(cp))
        fp2 = Scythe.fvw_patch(patch, model, mts[1].fvw)
        Scythe.fvw_init_state!(fp2, out.physical, (; initial_conditions = cp))
        @test fp2.sh.state == fp.sh.state && fp2.rhod_prev == fp.rhod_prev && fp2.started
        # a restart archive without its sidecar is refused
        @test_throws ErrorException Scythe.fvw_init_state!(fp2, out.physical,
                                                          (; initial_conditions = joinpath(tmp, "none.jld2")))
    end

    @testset ":dg_condensate: DG for the condensate, the vapor a spline slot" begin
        model, patch, pts, col = fvm_model(tmp, "dgc"; mode = :dg_condensate)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 10; raw = raw)
        @test fp.work.reconstruction === :dg && mts[1].fvw.vapor == 0 && !("rho_v" in fp.names) &&
              fp.trans_new_neg == 0
    end

    @testset ":dg_condensate with options[:dg_limiter]: :mood_outflow (default), :mood, :zhangshu; the fallback map" begin
        for (lim, tag) in ((nothing, "dgd"), (:mood, "dgm"), (:zhangshu, "dgz"))
            extra = lim === nothing ? Dict{Symbol,Any}() : Dict{Symbol,Any}(:dg_limiter => lim)
            model, patch, pts, col = fvm_model(tmp, tag; mode = :dg_condensate, ice = true, ts = 0.25, extra = extra)
            raw = fvm_seed!(patch, pts, model, col)
            out, fp, mts = fvm_run(model, patch, 1, 10; raw = raw)
            want = lim === nothing ? :mood_outflow : lim      # the default since Stage 4
            line = Scythe.fvw_census_line(fp)
            lead = fp.work.families[1].moments[1]
            # the map holds the counts the census shares are formed from
            @test fp.work.dg_limiter === want && occursin("DG ($(want))", line) &&
                  all(m -> all(>=(0.0), m), fp.work.dg_map) &&
                  sum(fp.work.dg_map[lead]) == fp.work.dg_fallback[lead]
            # the sidecar carries the map since the last checkpoint and clears it
            Scythe.fvw_write_restart((; output_dir = tmp), 2.5, fp)
            d = Scythe.JLD2.load(Scythe.fvw_sidecar_path(Scythe.checkpoint_path(tmp, 2.5)))
            @test d["dg_limiter"] == String(want) && length(d["dg_map"]) == fp.nmom &&
                  all(m -> all(==(0.0), m), fp.work.dg_map)
        end
    end

    @testset "options[:wt_ratio_reconstruction]: :limited (default) and :upwind, ice arm" begin
        res = Dict{Any,Any}()
        for (rat, tag) in ((nothing, "rdef"), (:upwind, "rupw"))
            extra = rat === nothing ? Dict{Symbol,Any}() : Dict{Symbol,Any}(:wt_ratio_reconstruction => rat)
            model, patch, pts, col = fvm_model(tmp, tag; mode = :fv_condensate, ice = true, ts = 0.25, extra = extra)
            raw = fvm_seed!(patch, pts, model, col)
            out, fp, mts = fvm_run(model, patch, 1, 12; raw = raw)
            res[rat] = (fp.work.ratio_recon, fp.trans_new_neg, copy(fp.sh.state))
        end
        @test res[nothing][1] === :limited && res[:upwind][1] === :upwind
        @test res[nothing][2] == 0 && res[:upwind][2] == 0
        @test res[nothing][3] != res[:upwind][3]          # the option acts
    end

    @testset ":fv_condensate keeps the vapor a spline slot" begin
        model, patch, pts, col = fvm_model(tmp, "fvc"; mode = :fv_condensate)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 10; raw = raw)
        @test mts[1].fvw.vapor == 0 && !("rho_v" in fp.names) && fp.trans_new_neg == 0
        # the census line does not claim a closure it cannot have
        @test occursin("budget N/A", Scythe.fvw_census_line(fp)) && !occursin("rel Inf", Scythe.fvw_census_line(fp))
    end

    @testset "rain falls and converts with condensation off: positive by construction" begin
        model, patch, pts, col = fvm_model(tmp, "noevap"; condensation = false)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, _ = fvm_run(model, patch, 1, 40; raw = raw)
        println("  ", Scythe.fvw_census_line(fp))
        @test fp.trans_new_neg == 0 && fp.phys_neg_pts == 0 && minimum(fp.sh.state) >= 0.0 &&
              fp.sfc_mass > 0.0
    end

    @testset "ice arm: every moment stays non-negative" begin
        model, patch, pts, col = fvm_model(tmp, "ice"; ice = true, ts = 0.25)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, _ = fvm_run(model, patch, 1, 20; raw = raw)
        println("  ", Scythe.fvw_census_line(fp))
        @test fp.trans_new_neg == 0
    end

    @testset "the FV step allocates nothing" begin
        model, patch, pts, col = fvm_model(tmp, "alloc"; ice = true, ts = 0.25)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 3; raw = raw)
        mt = mts[1]
        # THE SERIAL PATCH STEP is what is measured: with more than one thread `fvw_patch` sets
        # `fp.threaded`, and every `Threads.@threads` region allocates its task objects (a
        # fixed count per phase, independent of the grid). The gate protects the kernels and
        # the per-step arrays, which are the same code on both paths; the threaded split is
        # held to the serial result bitwise by "the patch step split over threads".
        fp.threaded = false
        a1 = @allocations Scythe.fvw_publish!(mt, fp.sh, 1)
        a2 = @allocations Scythe.fvw_transport!(fp, model.ts)
        a3 = @allocations Scythe.fvw_store!(mt, fp.sh, 1)
        a4 = @allocations Scythe.fvw_load!(mt, fp.sh, 1)
        kDim = model.grid_params.kDim
        Scythe.advance_column(mt, 1, 4)
        a5 = @allocations Scythe.moist_compressible_XZ(mt, 1, kDim, 4)
        @printf("  allocations: publish %d, transport %d, store %d, load %d, column %d\n",
                a1, a2, a3, a4, a5)
        @test a1 == 0 && a2 == 0 && a3 == 0 && a4 == 0 && a5 == 0
    end

    @testset "periodic x: constant q held, budgets close, two tiles across the seam == one" begin
        # (a) a constant mixing ratio stays constant through a flow that crosses the seam
        q0 = 1.0e-3
        model, patch, pts, col = fvm_model(tmp, "perq"; periodic = true, mode = :fv_condensate,
                                           condensation = false, precipitation = false)
        raw = fvm_seed!(patch, pts, model, col; qconst = q0, periodic = true)
        V = model.grid_params.vars
        kDim = model.grid_params.kDim
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        rdbar = collect(view(Scythe.ref_rho_d(createModelTile(patch, patch, model, hrm).ref_state), :, 1))
        rc_i = Scythe.mc_slot(V, "rho_c")
        for g in 1:size(raw, 1)
            raw[g, rc_i, 1] = q0 * rdbar[mod1(g, kDim)]
        end
        dpre = Ref(0.0); seam = Ref(0.0)
        rec = function (t, shared, fp)
            rc = reshape(view(fp.sh.state, :, 1), kDim, :)
            dpre[] = max(dpre[], maximum(abs.(rc ./ (q0 .* fp.rhod_prev) .- 1)))
            seam[] = max(seam[], maximum(abs.(view(fp.work.Gx, :, 1))))
        end
        out, fp, _ = fvm_run(model, patch, 1, 40; record = rec, raw = raw)
        @printf("  periodic q = const over 40 steps: vs pre-refit rho_d %.2e; max |G| through the seam %.2e kg/m2/s; max|eps| %.1e /s\n",
                dpre[], seam[], fp.eps_max)
        @test fp.work.grid.ax.periodic && seam[] > 1.0 && dpre[] < 1e-10
        @test fp.work.Gx[:, 1] == fp.work.Gx[:, end]      # one seam face, seen from both sides

        # (b) warm physics: per-step condensate budget and the sedimentation energy ledger
        model, patch, pts, col = fvm_model(tmp, "perw"; periodic = true)
        raw = fvm_seed!(patch, pts, model, col; periodic = true)
        hx = fvm_weights(model, patch)
        bres = Ref(0.0); eres = Ref(0.0)
        rec2 = function (t, shared, fp)
            g = fp.work.grid
            dm = 0.0; o = 0.0; eout = 0.0; scale = 0.0
            for m in 1:fp.nmom
                fp.ecol[m] == 0 && m != 1 && continue
                dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                if fp.ecol[m] > 0
                    e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                    o += model.ts * sum(g.ax.h .* fp.work.Fsed[m][1, :])
                    eout += model.ts * sum(g.ax.h .* e[1, :] .* fp.work.Fsed[m][1, :])
                end
            end
            bres[] = max(bres[], abs(dm + o) / scale)
            dE = sum(hx .* view(fp.sh.out, :, 1))
            eres[] = max(eres[], abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
        end
        out, fp, _ = fvm_run(model, patch, 1, 40; raw = raw, record = rec2)
        println("  periodic: ", Scythe.fvw_census_line(fp))
        @printf("  periodic: per-step condensate budget residual %.1e; energy ledger closure %.1e\n",
                bres[], eres[])
        @test fp.trans_new_neg == 0 && fp.courant_max < 0.5 && bres[] < 1e-12 && eres[] < 1e-12

        # (c) two tiles (the seam between tile 2's right edge and tile 1's left) == one tile
        model, patch, pts, col = fvm_model(tmp, "pert"; periodic = true)
        raw = fvm_seed!(patch, pts, model, col; periodic = true)
        p2 = deepcopy(patch)
        o1, f1, _ = fvm_run(model, patch, 1, 10; raw = raw)
        o2, f2, _ = fvm_run(model, p2, 2, 10; raw = raw)
        d = maximum(abs.(f1.sh.state .- f2.sh.state)) / maximum(abs.(f1.sh.state))
        # relative to each slot's scale over the run (its initial maximum included): since the
        # cloud channel evaporates any cloud (fe7c68c) the seeded cloud sheet drains to ~1e-28
        # in RH 0.7, and a slot that has vanished compares rounding against rounding
        dall = maximum(abs.(o1.physical[:, :, 1] .- o2.physical[:, :, 1]) ./
                       (max.(maximum(abs.(o1.physical[:, :, 1]); dims = 1),
                             maximum(abs.(raw[:, :, 1]); dims = 1)) .+ 1e-300))
        @printf("  periodic tiled vs untiled after 10 steps: FV state rel %.1e (bitwise: %s), all slots rel %.1e\n",
                d, f1.sh.state == f2.sh.state, dall)
        @test d < 1e-10 && dall < 1e-10
    end

    @testset "MYNN + FV: the condensate mixed by the implicit diffusion, MYNN's condensate legs off" begin
        hrm(p) = sparse(Int64[], Int64[], Float64[], size(p.spectral, 1), size(p.spectral, 2))
        # refused: EDMF, unmixed numbers, the all-water modes
        for (ex, mode) in ((Dict{Symbol,Any}(:mynn_edmf => 1), :fv_condensate),
                           (Dict{Symbol,Any}(:mynn_mix_numbers => false), :fv_condensate),
                           (Dict{Symbol,Any}(:vapor_transform => :none), :fv))
            model, patch, pts, col = fvm_model(tmp, "myref"; mode, mynn = true, ice = true, ts = 0.25, extra = ex)
            fvm_seed!(patch, pts, model, col)
            @test_throws ErrorException createModelTile(patch, patch, model, hrm(patch))
        end
        # (a) MYNN adds nothing to an FV slot: with no microphysics (warm, no condensation, no
        # precipitation) the post-physics FV moments are exactly the carried state
        model, patch, pts, col = fvm_model(tmp, "mynn0"; mode = :fv_condensate, mynn = true,
                                           condensation = false, precipitation = false)
        raw = fvm_seed!(patch, pts, model, col)
        leak = Ref(0.0); kh = Ref(0.0)
        rec = function (t, shared, fp)
            # sh.post is this step's post-physics state; the state before it is the previous
            # step's carried state, which rec saw last time
            t > 1 && (leak[] = max(leak[], maximum(abs.(fp.sh.post .- prev[]))))
            prev[] = copy(fp.sh.state)
            kh[] = max(kh[], maximum(view(fp.sh.aux, :, Scythe.FVW_KH)))
        end
        prev = Ref(zeros(0, 0))
        out, fp, mts = fvm_run(model, patch, 1, 6; raw = raw, record = rec)
        @printf("  MYNN + FV, no microphysics: max |post-physics - carried| %.1e (must be 0); max published K_h %.2f m2/s\n",
                leak[], kh[])
        @test leak[] == 0.0 && kh[] > 1.0 && fp.diffuse
        # (b) warm and ice with physics: positivity of the transport, the condensate budget and
        # the energy ledger close with the diffusion in them
        for ice in (false, true)
            model, patch, pts, col = fvm_model(tmp, "mynn$(ice)"; mode = :fv_condensate, mynn = true,
                                               ice, ts = ice ? 0.25 : 0.5)
            raw = fvm_seed!(patch, pts, model, col)
            hx = fvm_weights(model, patch)
            kDim = model.grid_params.kDim
            bres = Ref(0.0); eres = Ref(0.0); fdif = Ref(0.0)
            rec2 = function (t, shared, fp)
                g = fp.work.grid
                dm = 0.0; o = 0.0; eout = 0.0; scale = 0.0
                for m in 1:fp.nmom
                    Scythe._fvw_is_mass(fp.names[m]) || continue
                    dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                    scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                    if fp.ecol[m] > 0
                        e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                        o += model.ts * sum(g.ax.h .* fp.work.Fsed[m][1, :])
                        eout += model.ts * sum(g.ax.h .* e[1, :] .* fp.work.Fsed[m][1, :])
                    end
                    fdif[] = max(fdif[], maximum(abs.(fp.work.Fdif[m])))
                end
                bres[] = max(bres[], abs(dm + o) / scale)
                dE = sum(hx .* view(fp.sh.out, :, 1))
                eres[] = max(eres[], abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
            end
            out, fp, mts = fvm_run(model, patch, 1, ice ? 12 : 20; raw = raw, record = rec2)
            println("  MYNN + FV $(ice ? "ice" : "warm"): ", Scythe.fvw_census_line(fp))
            @printf("  MYNN + FV %s: condensate budget %.1e, energy ledger %.1e, max diffusive flux %.2e\n",
                    ice ? "ice" : "warm", bres[], eres[], fdif[])
            @test fp.trans_new_neg == 0 && bres[] < 1e-12 && eres[] < 1e-12 && fdif[] > 0.0
        end
        # (c) allocation-free with the diffusion
        model, patch, pts, col = fvm_model(tmp, "mynnal"; mode = :fv_condensate, mynn = true, ice = true, ts = 0.25)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 3; raw = raw)
        mt = mts[1]
        # measured behind a function barrier (a top-level call with untyped globals allocates
        # in the dispatch itself)
        meas1(mt, fp, ts) = (@allocations(Scythe.fvw_publish!(mt, fp.sh, 1)),
                             @allocations(Scythe.fvw_transport!(fp, ts)))
        meas2(mt, kDim) = @allocations(Scythe.moist_compressible_XZ(mt, 1, kDim, 4))
        # THE SERIAL PATCH STEP is what is measured: with more than one thread `fvw_patch` sets
        # `fp.threaded`, and every `Threads.@threads` region allocates its task objects (a
        # fixed count per phase, independent of the grid). The gate protects the kernels and
        # the per-step arrays, which are the same code on both paths; the threaded split is
        # held to the serial result bitwise by "the patch step split over threads".
        fp.threaded = false
        a1, a2 = meas1(mt, fp, model.ts)
        Scythe.advance_column(mt, 1, 4)
        a3 = meas2(mt, model.grid_params.kDim)
        @printf("  MYNN + FV allocations: publish %d, transport %d, column %d\n", a1, a2, a3)
        @test a1 == 0 && a2 == 0 && a3 == 0
    end

    @testset "horizontal water mixing on the FV/DG condensate (wt_horizontal_diffusion! in the patch step)" begin
        KC = Dict{Symbol,Float64}(:Khdiff_water => 400.0)
        KS = Dict{Symbol,Float64}(:Khdiff_water => -1.0, :C_s => 0.25, :Ls => 0.0, :K_min => 5.0,
                                  :Sc_t => 1.0 / 3.0)
        # the refusal is lifted for the condensate modes and kept with the vapor on FV/DG
        for mode in (:fv_condensate, :dg_condensate)
            @test isempty(Scythe.fvw_option_refusals("moist_compressible_XZ",
                Dict{Symbol,Any}(:water_transport => mode), KC))
        end
        for mode in (:fv, :dg)
            @test any(r -> first(r) === :Khdiff_water, Scythe.fvw_option_refusals(
                "moist_compressible_XZ", Dict{Symbol,Any}(:water_transport => mode), KC))
        end
        # the default with horizontal water mixing on is the DG condensate (it used to fall back)
        d = Scythe.water_transport_default("moist_compressible_XZ", "RiRk", 1,
                                           Dict{Symbol,Any}(), KS)
        @test d.mode === :dg_condensate && isempty(d.reasons)
        # (a) the spline leg adds nothing to an FV slot: with no microphysics the post-physics FV
        # moments are exactly the carried state, and the patch step mixes them with the
        # published K
        model, patch, pts, col = fvm_model(tmp, "hm0"; mode = :dg_condensate, ice = true, ts = 0.25,
                                           condensation = false, precipitation = false, ppx = KC)
        raw = fvm_seed!(patch, pts, model, col)
        leak = Ref(0.0); prev = Ref(zeros(0, 0)); fmax = Ref(0.0)
        rec0 = function (t, shared, fp)
            t > 1 && (leak[] = max(leak[], maximum(abs.(fp.sh.post .- prev[]))))
            prev[] = copy(fp.sh.state)
            fmax[] = max(fmax[], maximum(maximum(abs.(F)) for F in fp.hd.Fx))
        end
        out, fp, mts = fvm_run(model, patch, 1, 6; raw = raw, record = rec0)
        @printf("  hmix + DG, no microphysics: max |post-physics - carried| %.1e (must be 0); max face flux %.2e\n",
                leak[], fmax[])
        @test leak[] == 0.0 && fmax[] > 0.0 && fp.hd !== nothing && mts[1].fvw.khcol > 0
        @test all(view(fp.sh.cap, :, fp.khcol) .== 400.0)
        # (b) the domain condensate budget closes against the surface flux to rounding, the energy
        # ledger closes (the horizontal partner telescopes), the transport makes no negative and
        # the trace floor still applies after the mixing, on the walled and periodic slices, the
        # cylinder and the box, constant K and Smagorinsky
        cases = (("XZ walled, constant K", (;), KC, false),
                 ("XZ walled, Smagorinsky", (;), KS, false),
                 ("XZ periodic, Smagorinsky", (; periodic = true), KS, false),
                 ("axisym, Smagorinsky", (; axisym = true), KS, false),
                 ("RRR, Smagorinsky", (; rrr = true), KS, false),
                 ("XZ walled, Smagorinsky, ice", (;), KS, true))
        for (lab, gkw, pp, ice) in cases
            model, patch, pts, col = fvm_model(tmp, "hmb"; mode = :dg_condensate, ice,
                                               ts = ice ? 0.25 : 0.5, ppx = pp, gkw...)
            raw = fvm_seed!(patch, pts, model, col; gkw...)
            hx = fvm_weights(model, patch)
            kDim = model.grid_params.kDim
            bres = Ref(0.0); eres = Ref(0.0); hE = Ref(0.0); hEg = Ref(0.0); ns = Ref(0)
            rec = function (t, shared, fp)
                g = fp.work.grid
                dm = 0.0; o = 0.0; eout = 0.0; scale = 0.0
                for m in 1:fp.nmom
                    Scythe._fvw_is_mass(fp.names[m]) || continue
                    dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                    scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                    if fp.ecol[m] > 0
                        e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                        o += model.ts * sum(Scythe._wt_colw(g, i) * fp.work.Fsed[m][1, i] for i in 1:g.ncol)
                        eout += model.ts * sum(Scythe._wt_colw(g, i) * e[1, i] * fp.work.Fsed[m][1, i]
                                               for i in 1:g.ncol)
                    end
                end
                bres[] = max(bres[], abs(dm + o) / scale)
                dE = sum(hx .* view(fp.sh.out, :, 1))
                eres[] = max(eres[], abs(dE + eout) / sum(hx .* abs.(view(fp.sh.out, :, 1))))
                # the horizontal partner alone: its domain sum is zero, its gross is not
                dEh = zeros(size(fp.sh.out, 1), 1)
                for m in 1:fp.nmom
                    fp.dcol[m] == 0 && continue
                    for c in 1:g.ncol
                        Scythe._fvw_hdif_energy_col!(dEh, fp.sh.cap, fp.hd, m, fp.dcol[m], c,
                                                     kDim, model.ts)
                    end
                end
                hE[] = max(hE[], abs(sum(hx .* dEh)) / max(sum(hx .* abs.(dEh)), 1e-300))
                hEg[] = max(hEg[], sum(hx .* abs.(dEh)))
                ns[] = max(ns[], fp.hd.nsub[])
            end
            out, fp, mts = fvm_run(model, patch, 1, ice ? 10 : 16; raw = raw, record = rec)
            @printf("  hmix + DG %-28s budget %.1e, energy ledger %.1e, horizontal partner sum/gross %.1e (gross %.2e), nsub %d, transport-made negatives %d\n",
                    lab, bres[], eres[], hE[], hEg[], ns[], fp.trans_new_neg)
            @test fp.trans_new_neg == 0 && bres[] < 1e-12 && eres[] < 1e-12
            @test hE[] < 1e-12 && hEg[] > 0.0 && ns[] >= 1
            rd1 = view(fp.sh.aux, :, Scythe.FVW_RD1)
            for f in fp.work.families
                l = f.moments[1]
                st = view(fp.sh.state, :, l)
                @test all(st[g] == 0.0 || abs(st[g]) >= eps(Float64) * rd1[g] for g in eachindex(st))
            end
        end
        # (c) allocation-free (the serial patch step; see the threaded note in the FV allocation
        # testset)
        model, patch, pts, col = fvm_model(tmp, "hmal"; mode = :dg_condensate, ice = true,
                                           ts = 0.25, ppx = KS)
        raw = fvm_seed!(patch, pts, model, col)
        out, fp, mts = fvm_run(model, patch, 1, 3; raw = raw)
        mt = mts[1]
        meas1(mt, fp, ts) = (@allocations(Scythe.fvw_publish!(mt, fp.sh, 1)),
                             @allocations(Scythe.fvw_transport!(fp, ts)),
                             @allocations(Scythe.fvw_store!(mt, fp.sh, 1)))
        meas2(mt, kDim) = @allocations(Scythe.moist_compressible_XZ(mt, 1, kDim, 4))
        # THE SERIAL PATCH STEP is what is measured: with more than one thread `fvw_patch` sets
        # `fp.threaded`, and every `Threads.@threads` region allocates its task objects (a
        # fixed count per phase, independent of the grid). The gate protects the kernels and
        # the per-step arrays, which are the same code on both paths; the threaded split is
        # held to the serial result bitwise by "the patch step split over threads".
        fp.threaded = false
        a1, a2, a4 = meas1(mt, fp, model.ts)
        Scythe.advance_column(mt, 1, 4)
        a3 = meas2(mt, model.grid_params.kDim)
        @printf("  hmix + DG allocations: publish %d, transport %d, store %d, column %d\n", a1, a2, a4, a3)
        @test a1 == 0 && a2 == 0 && a3 == 0 && a4 == 0
    end

    @testset "the patch step split over threads is bitwise the serial one" begin
        # `nchunk` splits the one-thread suite process into many column ranges with the
        # threaded run's partition logic (see test_water_transport.jl for the real-thread check)
        res = Dict{Int,Any}()
        for nch in (0, 3, 7)
            model, patch, pts, col = fvm_model(tmp, "thr$(nch)"; mode = :fv_condensate, ice = true, ts = 0.25)
            raw = fvm_seed!(patch, pts, model, col)
            setup = fp -> (fp.threaded = nch > 0; fp.work.nchunk[] = nch)
            out, fp, _ = fvm_run(model, patch, 1, 6; raw = raw, setup = setup)
            res[nch] = (copy(fp.sh.state), copy(fp.sh.out), copy(out.physical), fp.phys_neg_pts,
                        fp.trans_new_neg, copy(fp.carried_neg_pts), fp.sfc_mass, fp.refit_offset_max,
                        fp.water)
        end
        same(a, b) = all(a[j] == b[j] for j in eachindex(a))
        @printf("  patch step split into 3 / 7 column ranges vs serial: bitwise %s / %s\n",
                same(res[3], res[0]), same(res[7], res[0]))
        @test same(res[3], res[0]) && same(res[7], res[0])
    end

    @testset "tiled == untiled" begin
        model, patch, pts, col = fvm_model(tmp, "tile")
        raw = fvm_seed!(patch, pts, model, col)
        p2 = deepcopy(patch)
        o1, f1, _ = fvm_run(model, patch, 1, 10; raw = raw)
        o2, f2, _ = fvm_run(model, p2, 2, 10; raw = raw)
        d = maximum(abs.(f1.sh.state .- f2.sh.state)) / maximum(abs.(f1.sh.state))
        # relative to each slot's scale over the run (its initial maximum included): since the
        # cloud channel evaporates any cloud (fe7c68c) the seeded cloud sheet drains to ~1e-28
        # in RH 0.7, and a slot that has vanished compares rounding against rounding
        dall = maximum(abs.(o1.physical[:, :, 1] .- o2.physical[:, :, 1]) ./
                       (max.(maximum(abs.(o1.physical[:, :, 1]); dims = 1),
                             maximum(abs.(raw[:, :, 1]); dims = 1)) .+ 1e-300))
        @printf("  tiled vs untiled after 10 steps: FV state rel %.1e, all slots rel %.1e\n", d, dall)
        @test d < 1e-10 && dall < 1e-10
    end
end
