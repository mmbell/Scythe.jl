# test_water_transport_rlr_model.jl -- the ring-wise condensate transport coupled to the 3-D
# cylinder (moist_compressible_RLR, the RLR grid): the sibling of
# test_water_transport_rrr_model.jl. Stepped in one process with the phase sequence of
# `model_loop` (tiles, the shared spectral B-sum, phase A / patch transport / phase B).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

# the step's ground outflow of moment m, Σ_c A_c Fsed[1, c]
wrm_out(fp, m) = sum(Scythe._wt_colw(fp.work.grid, c) * fp.work.Fsed[m][1, c] for c in 1:fp.work.grid.ncol)

const WRM_RLR_OK = hasmethod(Springsteel.tileTransform!,
    Tuple{SharedArray{Float64}, Scythe.RLR_Grid, Array{Float64}, Array{Float64}})

WRM_RLR_OK && @testset "water transport coupled to the 3-D cylinder (RLR)" begin
    tmp = mktempdir()

    @testset "condensate modes admitted; dg_condensate is the default on one patch" begin
        o = Dict{Symbol,Any}(:water_transport => :dg_condensate, :condensate_transform => :none,
                             :rain_transform => :none)
        @test isempty(Scythe.fvw_option_refusals("moist_compressible_RLR", o, Dict{Symbol,Float64}()))
        o[:water_transport] = :fv_condensate
        @test isempty(Scythe.fvw_option_refusals("moist_compressible_RLR", o, Dict{Symbol,Float64}()))
        # the vapor stays a spline slot on RLR
        o[:water_transport] = :dg; o[:vapor_transform] = :none
        @test any(p -> p.first === :water_transport,
                  Scythe.fvw_option_refusals("moist_compressible_RLR", o, Dict{Symbol,Float64}()))
        # the DEFAULT on one RLR patch is the DG condensate, as on every other grid (2026-12-22)
        d = Scythe.water_transport_default("moist_compressible_RLR", "RLR", 1)
        @test d.mode === :dg_condensate
        @test isempty(d.reasons)
        @test Scythe.water_transport_default("moist_compressible_RLR", "RLR", 1,
                                             Dict{Symbol,Any}(:condensate_transform => :none,
                                                              :rain_transform => :none),
                                             Dict{Symbol,Float64}()).mode === :dg_condensate
        # an option the FV/DG path refuses still falls back, naming the key
        s = Scythe.water_transport_default("moist_compressible_RLR", "RLR", 1,
                                           Dict{Symbol,Any}(:condensate_transform => :bhyp,
                                                            :rain_transform => :none),
                                           Dict{Symbol,Float64}())
        @test s.mode === :spline && any(occursin("condensate_transform", r) for r in s.reasons)
    end

    @testset "restart across the condensate transport: refused, naming the setting" begin
        # `auto` was the spline water on one RLR patch before 2026-12-22, so a checkpoint of
        # such a run carries the control variables nu_c, nu_r, ... where the default now carries
        # densities. Nothing converts it; the refusal must say which setting continues the run.
        owb = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
        cfgof(sets) = begin
            dir = joinpath(tmp, "rst_" * string(hash(sets), base = 16))
            load_config(owb; set = vcat(["output.dir=$(dir)", "run.equation_set=moist_compressible_RLR",
                "grid.geometry=RLR", "grid.boundaries=[0.0,24000.0]", "grid.num_cells=[4]",
                "grid.z_top=10000.0", "grid.num_cells_k=10", "physics.radiation.scheme=none"], collect(sets)))
        end
        seg(cfg, ics) = build_model(cfg; segment = merge(Scythe.segment_plan(cfg)[1],
                                                         (initial_conditions = ics,)))
        mdl(sets...; ic = "") = isempty(ic) ? build_model(cfgof(sets)) : seg(cfgof(sets), [ic])
        # a checkpoint of the configuration, holding arbitrary coefficients
        ck(sets...) = begin
            m = mdl(sets...)
            g = createGrid(m.grid_params)
            g.spectral .= reshape(1.0:length(g.spectral), size(g.spectral)) .* 1.0e-9
            Scythe.write_restart(g, m, 0.0)
            (Scythe.checkpoint_path(m.output_dir, 0.0), g)
        end
        load(m) = Scythe.load_initial_conditions!(createGrid(m.grid_params), m)
        err(f) = try
            f(); ""
        catch e
            sprint(showerror, e)
        end
        spl = "numerics.water_transport=spline"
        cs, gs = ck(spl)
        e = err(() -> load(mdl(; ic = cs)))
        @test occursin("numerics.water_transport = \"spline\"", e) && occursin("nu_c", e) &&
              occursin("dg_condensate", e) && occursin(cs, e)
        # pinned, it loads the archive's coefficients
        @test load(mdl(spl; ic = cs)).spectral == gs.spectral
        # the reverse: a DG checkpoint into the spline water
        cd, gd = ck()
        e = err(() -> load(mdl(spl; ic = cd)))
        @test occursin("rho_c", e) && occursin("numerics.water_transport", e) && occursin(cd, e)
        @test load(mdl(; ic = cd)).spectral == gd.spectral
        # an untransformed spline checkpoint has the same slot names: the missing FV sidecar is
        # what refuses it, with the same advice
        none = ["physics.microphysics.$(t)=none" for t in
                ("condensate_transform", "rain_transform", "rain_number_transform", "ice_transform")]
        cn, _ = ck(spl, none...)
        let c = cfgof(())           # the reference state the tile below reads
            mkpath(c.output.dir)
            redirect_stdout(devnull) do
                initialize_case!(c, seg(c, Scythe.initial_ics_paths(c, c.output.dir, 1)))
            end
        end
        m = mdl(; ic = cn)
        p = load(m)
        rows = sparse(Int64[], Int64[], Float64[], size(p.spectral, 1), size(p.spectral, 2))
        fvt = createModelTile(p, p, m, rows).fvw
        e = err(() -> Scythe.fvw_init_state!(Scythe.fvw_patch(p, m, fvt), p.physical, m))
        @test occursin("FV sidecar", e) && occursin("numerics.water_transport = \"spline\"", e)
    end

    @testset "the patch grid is read from the Springsteel rings" begin
        model, patch, pts, col = fvm_model(tmp, "grid"; rlr = true, mode = :dg_condensate)
        g = Scythe.fvw_ring_grid(patch, model)
        @test g.ncol * model.grid_params.kDim == size(patch.physical, 1)
        @test g.N == [patch.jbasis.data[i, 1].params.yDim for i in 1:g.nr]
        # the mish columns ARE the cells: every mish point is its column's (r, λ)
        kD = model.grid_params.kDim
        @test maximum(abs(pts[(c-1)*kD+1, 1] - g.ar.xg[g.row[c]]) for c in 1:g.ncol) < 1e-9
        @test maximum(abs(pts[(c-1)*kD+1, 2] - g.lam[c]) for c in 1:g.ncol) < 1e-12
    end

    @testset "constant mixing ratio stays constant (no physics, $(mode))" for mode in (:dg_condensate, :fv_condensate)
        q0 = 1.0e-3
        model, patch, pts, col = fvm_model(tmp, "q0$(mode)"; rlr = true, mode, condensation = false,
                                           precipitation = false)
        raw = fvm_seed!(patch, pts, model, col; qconst = q0, rlr = true)
        V = model.grid_params.vars
        kDim = model.grid_params.kDim
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        mt0 = createModelTile(patch, patch, model, hrm)
        rdbar = collect(view(Scythe.ref_rho_d(mt0.ref_state), :, 1))
        rc_i = Scythe.mc_slot(V, "rho_c")
        for g in 1:size(raw, 1)
            raw[g, rc_i, 1] = q0 * rdbar[mod1(g, kDim)]
        end
        dpre = 0.0
        rec = function (t, shared, fp)
            rc = reshape(view(fp.sh.state, :, 1), kDim, :)
            dpre = max(dpre, maximum(abs.(rc ./ (q0 .* fp.rhod_prev) .- 1)))
        end
        out, fp, _ = fvm_run(model, patch, 1, 30; record = rec, raw = raw)
        @test fp.work isa Scythe.WTRingWork
        # The closure removes the dynamics' own domain dry-mass residual as the uniform rate ε
        # (water conservation exact, consistency giving way by that much): on RLR that residual
        # is the known radial-quadrature defect of the truncated rings (implementation note,
        # sec:rlrdyn), so a constant q holds to Σ|ε|Δt, not to rounding
        eb = 30 * model.ts * fp.eps_max
        @printf("  RLR %s: q = const over 30 steps vs pre-refit rho_d %.2e; bound 30 ts max|eps| %.2e (max|eps| %.1e /s); Courant %.3f; closure Gz vs rho_d w %.2e\n",
                mode, dpre, eb, fp.eps_max, fp.courant_max, fp.gz_rel_max)
        @test dpre < eb + 1e-12
        @test fp.eps_max < 1e-9
    end

    # per-step condensate budget (mass moments) against the ground ledger, and the energy ledger
    function budget_recorder(model, patch)
        hx = fvm_weights(model, patch)
        kDim = model.grid_params.kDim
        res = (b = Ref(0.0), e = Ref(0.0))
        rec = function (t, shared, fp)
            g = fp.work.grid
            dm = 0.0; out = 0.0; eout = 0.0; scale = 0.0
            for m in 1:fp.nmom
                Scythe._fvw_is_mass(fp.names[m]) || continue
                dm += sum(hx .* (view(fp.sh.state, :, m) .- view(fp.sh.post, :, m)))
                scale += sum(hx .* abs.(view(fp.sh.state, :, m)))
                if fp.ecol[m] > 0
                    e = reshape(view(fp.sh.cap, :, fp.ecol[m]), kDim, :)
                    out += model.ts * wrm_out(fp, m)
                    eout += model.ts * sum(Scythe._wt_colw(g, c) * e[1, c] * fp.work.Fsed[m][1, c] for c in 1:g.ncol)
                end
            end
            dm += fp.floor_mass_step
            res.b[] = max(res.b[], abs(dm + out) / scale)
            dE = sum(hx .* view(fp.sh.out, :, 1))
            gross = sum(hx .* abs.(view(fp.sh.out, :, 1)))
            gross > 0 && (res.e[] = max(res.e[], abs(dE + eout) / gross))
        end
        return rec, res
    end

    @testset "$(mode) $(ice ? "ice" : "warm")$(mynn ? " + MYNN" : "")$(kh ? " + horizontal mixing" : ""): positivity, exact condensate budget, energy ledger" for (mode, ice, mynn, kh) in
            ((:dg_condensate, false, false, false), (:fv_condensate, false, false, false),
             (:dg_condensate, true, false, false), (:dg_condensate, false, true, false),
             (:dg_condensate, false, false, true))
        model, patch, pts, col = fvm_model(tmp, "b$(mode)$(ice)$(mynn)$(kh)"; rlr = true, mode, ice, mynn,
                                           ts = ice ? 0.25 : 0.5,
                                           ppx = kh ? Dict{Symbol,Float64}(:Khdiff_water => 4.0e3) : Dict{Symbol,Float64}())
        raw = fvm_seed!(patch, pts, model, col; rlr = true)
        rec, res = budget_recorder(model, patch)
        out, fp, _ = fvm_run(model, patch, 1, ice ? 16 : 24; raw = raw, record = rec)
        println("  ", Scythe.fvw_census_line(fp))
        @printf("  RLR %s %s%s%s: per-step condensate budget %.1e, energy ledger %.1e\n", mode,
                ice ? "ice" : "warm", mynn ? " + MYNN" : "", kh ? " + Khdiff_water" : "", res.b[], res.e[])
        @test fp.trans_new_neg == 0
        @test fp.courant_max < 0.5
        @test res.b[] < 1e-12
        @test res.e[] < 1e-12
        @test wrm_out(fp, 2) >= 0.0
        @test sum(fp.carried_neg_pts) == 0
        kh && @test fp.hd isa Scythe.WTRingHDiff && fp.hd.nsub[] >= 1
        # the default mortar flux is the midpoint-interpolated one (variant L); the present ring
        # rule passes the setup M-matrix check everywhere, and the census names both
        kh && @test fp.hd.mixing === :linear && fp.hd.nfallback == 0
        kh && @test occursin("ring mortar flux linear", Scythe.fvw_census_line(fp))
    end

    @testset "two radial tiles reproduce one tile ($(mode))" for mode in (:fv_condensate, :dg_condensate)
        model, patch, pts, col = fvm_model(tmp, "tile$(mode)"; rlr = true, mode)
        raw = fvm_seed!(patch, pts, model, col; rlr = true)
        o1, f1, _ = fvm_run(model, patch, 1, 12; raw = raw)
        model2, patch2, pts2, col2 = fvm_model(tmp, "tile2$(mode)"; rlr = true, mode)
        raw2 = fvm_seed!(patch2, pts2, model2, col2; rlr = true)
        o2, f2, mts = fvm_run(model2, patch2, 2, 12; raw = raw2)
        @test length(mts) == 2
        d = maximum(abs.(f1.sh.state .- f2.sh.state)) / maximum(abs, f1.sh.state)
        dd = maximum(abs.(o1.physical .- o2.physical)) / maximum(abs, o1.physical)
        @printf("  RLR %s 2 tiles vs 1: FV state %.1e, whole state %.1e (relative max)\n", mode, d, dd)
        # as on the slice and the box: the spline dynamics are not bitwise across tilings, and
        # DG's binary fallback flips on rounding-level input differences
        @test d < (mode === :dg_condensate ? 1e-6 : 1e-12)
    end
end
