# test/test_lateral_zone.jl -- the absorbing lateral zone (options[:lateral_zone], config
# [boundary_conditions.lateral_zone]; src/lateral_zone.jl).
#
#   1. the mask; the option, the config table and every refusal;
#   2. the target: each zone column's own initial state;
#   3. OFF is bitwise: the key absent against the goldens recorded at 89d2b73;
#   4. the tendencies at every point, and the driver's column with them allocates nothing;
#   5. perturbations decay in the zone at the analytic rate;
#   6. the domain census closes with the zone on, one tile and two.
#
# The restart chain and the worker runs are test_lateral_zone_restart.jl.

using Test
using Printf
using Random

include("mass_energy_census_fixtures.jl")

const LZT_PP = Dict{Symbol,Float64}(:alpha => 0.05, :z_damp => 6000.0)
lzt_on(; width = 9.0e3, timescale = 50.0, water = :none, kw...) =
    Dict{Symbol,Any}(:lateral_zone => (; width, timescale, water), kw...)

lzt_model(tmp, tag, geo; extra = Dict{Symbol,Any}(), kw...) =
    fvm_model(tmp, tag; fv = false, precipitation = false, condensation = false,
              mec_geokw(geo)..., extra = copy(extra), kw...)
# 0.75 km cells and a weak filter: what a rate that varies in x leaves is then resolved
const LZT_FINE = (; num_cells_i = 32, l_q = Dict("default" => 0.5))
lzt_err(f) = try f(); "" catch e; sprint(showerror, e) end
lzt_tile(patch, model, n = 1, nt = 1) =
    createModelTile(patch, calcTileSizes(patch, nt)[n], model,
                    sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2)))

@testset "lateral zone" begin
    tmp = mktempdir()
    S = Scythe

    @testset "the mask" begin
        sh(x) = S.lateral_zone_shape(x, 0.0, 200.0, 40.0)
        @test sh(0.0) == sh(200.0) == 1.0
        @test sh(40.0) == sh(160.0) == sh(100.0) == 0.0
        @test sh(20.0) ≈ 0.5 && sh(180.0) ≈ 0.5
        @test sh(30.0) ≈ sin(pi / 8)^2 && sh(10.0) ≈ cos(pi / 8)^2
        @test issorted([sh(x) for x in 0.0:1.0:40.0]; rev = true)
        # continued through a periodic seam: one zone, symmetric about it, smooth there
        @test sh(200.0 - 1.0) ≈ sh(1.0)
    end

    @testset "the option and its refusals" begin
        @test S.lateral_zone(Dict{Symbol,Any}()) === nothing
        @test S.lateral_zone(Dict{Symbol,Any}(:lateral_zone => (; width = 9000, timescale = 50))) ===
              (; width = 9000.0, timescale = 50.0, water = :none)
        @test_throws ErrorException S.lateral_zone(Dict{Symbol,Any}(:lateral_zone => 3.0))
        @test_throws ErrorException S.lateral_zone(Dict{Symbol,Any}(:lateral_zone => (; width = 1.0, timescale = 1.0, tau = 2.0)))
        val(tag, geo, o; kw...) = lzt_err(() -> S.validate_lateral_zone(first(lzt_model(tmp, tag, geo; extra = o, kw...))))
        @test val("v_ok", :xz, lzt_on()) == ""
        for geo in (:axisym, :rlr)
            e = val("v_$(geo)", geo, lzt_on())
            @test occursin("lateral_zone", e) && occursin("moist_compressible_" * (geo === :rlr ? "RLR" : "axisym"), e)
        end
        @test occursin("less than half", val("v_wide", :xz, lzt_on(width = 12.0e3)))
        @test occursin("positive", val("v_w0", :xz, lzt_on(width = 0.0)))
        @test occursin("at least 1.4", val("v_tau", :xz, lzt_on(timescale = 1.0)))
        @test occursin("lateral_zone.water", val("v_water", :xz, lzt_on(water = :some)))
        @test occursin("numerics.temperature", val("v_temp", :xz, lzt_on(temperature = :energy)))
        # a zone narrower than the grid spacing; a tile whose target was never captured
        model, patch, pts, col = lzt_model(tmp, "v_thin", :xz; extra = lzt_on(width = 10.0))
        @test occursin("no grid column", lzt_err(() -> S.lateral_zone_setup!(model, patch)))
        model, patch, pts, col = lzt_model(tmp, "v_nocap", :xz; extra = lzt_on())
        @test occursin("not captured", lzt_err(() -> lzt_tile(patch, model)))
    end

    @testset "the config table" begin
        base = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
        cfg(set...) = load_config(base; set = ["output.dir=$(tmp)", "boundary_conditions.lateral=walls",
                                               "grid.boundaries=[0.0,200000.0]", "grid.num_cells=[100]", set...])
        z(k, v) = "boundary_conditions.lateral_zone.$k=$v"
        c0 = cfg(); c1 = cfg(z("width", 30.0e3))
        @test c0.boundary_conditions.lateral_zone === nothing
        @test c1.boundary_conditions.lateral_zone == S.LateralZoneSection(width = 30.0e3)
        # absent: not in the canonical text, so the hash is the one before the key existed
        @test !occursin("lateral_zone", S.canonical_toml(c0))
        @test occursin("[boundary_conditions.lateral_zone]", S.canonical_toml(c1))
        @test S.config_hash(c0) != S.config_hash(c1)
        p = joinpath(tmp, "back.toml"); write_config(c1, p)
        @test load_config(p) == c1 && hash(load_config(p)) == hash(c1)
        m0 = build_model(c0); m1 = build_model(c1)
        @test !haskey(m0.options, :lateral_zone)
        @test m1.options[:lateral_zone] === (; width = 30.0e3, timescale = 100.0, water = :none)
        @test_throws ErrorException cfg(z("water", "some"))
        @test_throws ErrorException cfg(z("tau", 3.0))
        @test occursin("less than half", lzt_err(() -> build_model(cfg(z("width", 100.0e3)))))
        @test occursin("nested", lzt_err(() -> build_model(cfg(z("width", 30.0e3),
            "grid.boundaries=[0.0,120000.0,200000.0]", "grid.num_cells=[120,40]"))))
        tc = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        @test_throws ErrorException build_model(load_config(tc; set = ["output.dir=$(tmp)", z("width", 30.0e3)]))
        for k in (:lateral_zone, :lateral_zone_target)
            @test haskey(S.OWNED_OPTION_KEYS, k) && haskey(S.KNOWN_OPTION_KEYS, k)
        end
    end

    @testset "OFF is bitwise the code before the option: $(geo)" for geo in (:xz, :rrr)
        a = mec_run(tmp, "off_$(geo)", geo, :sponge)
        # recorded at 89d2b73 (test_mass_energy_census.jl's `(geo, :sponge)` goldens)
        golden = Dict(:xz => (0x00000000001614ede3625ed074e052a7, 0x000000003e85c62dbc82e422ebaacf35),
                      :rrr => (0x0000000003c53aab1adbc2c3efe6f57d, 0x000000301525d76a7ab53be80787402d))
        @test mec_checksums(a) == golden[geo]
        @test all(r -> r.lateral_zone === nothing, a.R)
        @test !a.mtiles[1].lzone.active && a.mtiles[1].ebudget.lz0 == 0
        @test size(a.mtiles[1].ebudget.esrc_n, 1) == S.ECEN_NAB
        @test !occursin("lateral_zone", S.census_domain_line(a.R[end]))
    end

    # the zone's columns of a tile, their depth and rate from the formula
    lzt_sigma(model, x) = (lz = model.options[:lateral_zone]; L = lz.width; gp = model.grid_params;
        q = max(L - min(x - gp.iMin, gp.iMax - x), 0.0) / L; sin(pi * q / 2)^2 / lz.timescale)

    @testset "the target is each column's own initial state: $(geo)" for geo in (:xz,)
        model, patch, pts, col = lzt_model(tmp, "tgt_$(geo)", geo; extra = lzt_on())
        fvm_seed!(patch, pts, model, col; rrr = geo === :rrr)
        V = model.grid_params.vars; K = model.grid_params.kDim
        t = S.lateral_zone_setup!(model, patch)
        @test S.lateral_zone_target(model) === t
        n = size(pts, 1) ÷ K; x = pts[1:K:end, 1]
        zc = [c for c in 1:n if lzt_sigma(model, x[c]) > 0]
        @test t.x == x[zc]
        @test t.sigma ≈ [lzt_sigma(model, x[c]) for c in zc] rtol = 1e-13
        @test 0 < length(zc) < n
        for (j, c) in enumerate(zc)
            r = (c-1)*K .+ (1:K)
            @test t.u[:, j] == patch.physical[r, V["u"], 1]
            @test t.nu[:, j] == patch.physical[r, S.mc_slot(V, "rho_v"), 1]
        end
        # the temperature and pressure are the ones the driver retrieves: checked by the exactly
        # vanishing departure below. Two tiles hold the same columns between them.
        mts = [lzt_tile(patch, model, q, 2) for q in 1:2]
        @test sum(count(>(0), mt.lzone.col) for mt in mts) == length(zc)
        @test vcat(mts[1].lzone.tgt.x, mts[2].lzone.tgt.x) == t.x
        # a worker's model carries its tile's part only
        L = model.grid_params.iMax
        ma = S.lateral_zone_worker_model(model, 0.0, L / 2); mb = S.lateral_zone_worker_model(model, L / 2, L)
        @test hcat(S.lateral_zone_target(ma).T, S.lateral_zone_target(mb).T) == t.T
        @test length(S.lateral_zone_target(model).x) == length(zc)
        @test ma.grid_params === model.grid_params && ma.ts == model.ts
        off, _, _, _ = lzt_model(tmp, "tgt_off_$(geo)", geo)
        @test S.lateral_zone_worker_model(off, 0.0, L) === off
    end

    @testset "momentum and its energy at every point: $(geo)" for geo in (:xz,)
        model, patch, pts, col = lzt_model(tmp, "mom_$(geo)", geo; extra = lzt_on())
        fvm_seed!(patch, pts, model, col; rrr = geo === :rrr)
        t = S.lateral_zone_setup!(model, patch)
        mt = lzt_tile(patch, model)
        V = model.grid_params.vars; K = model.grid_params.kDim
        rng = Xoshiro(3); P = copy(patch.physical)
        winds = [n for n in ("u", "v", "w") if haskey(V, n)]
        for n in winds; P[:, V[n], 1] .= 10.0 .* randn(rng, size(P, 1)); end
        rho = 1.2 .* exp.(-pts[1:K, end] ./ 8000.0); z = pts[1:K, end]
        D = zeros(size(P, 1), size(P, 2))
        for c in eachindex(mt.lzone.col)
            S.lateral_zone_apply!(mt.lzone, D, P, V, (c-1)*K+1, z, rho, mt.ebudget)
        end
        for c in eachindex(mt.lzone.col)
            r = (c-1)*K .+ (1:K); j = mt.lzone.col[c]
            if j == 0
                @test all(iszero, D[r, :])
                continue
            end
            tg(n) = n == "u" ? t.u[:, j] : n == "v" ? t.v[:, j] : zeros(K)
            for n in winds
                @test D[r, V[n]] ≈ -t.sigma[j] .* (P[r, V[n], 1] .- tg(n)) rtol = 1e-13
            end
            @test D[r, V["E_t"]] ≈ rho .* sum(P[r, V[n], 1] .* D[r, V[n]] for n in winds) rtol = 1e-12
        end
    end

    # one run whose state departs from the captured target by `pert!(P, model, pts, col)`
    function lzt_run(tag, geo, n; pert!, extra = lzt_on(), record = false, ntiles = 1, seed = true, kw...)
        model, patch, pts, col = lzt_model(tmp, tag, geo; extra, kw...)
        seed && fvm_seed!(patch, pts, model, col; rrr = geo === :rrr)
        S.lateral_zone_setup!(model, patch)
        pert!(patch.physical, model, pts, col)
        raw = copy(patch.physical)
        spectralTransform!(patch); gridTransform!(patch)
        p0 = copy(patch.physical)
        pre = (t, j, mt) -> t == 1 ? S._ecen_baseline!(mt) : S.census_record!(mt, (t - 1) * model.ts, 1)
        fv = get(kw, :fv, false)
        out, fp, mts = fvm_run(model, patch, ntiles, n; pre, raw = fv ? raw : nothing)
        recs = [S.census_take!(mt) for mt in mts]
        st = S.CensusDomain()
        R = [S.census_domain_step!(st, S.census_combine([Vector(q[:, k]) for q in recs]); ntiles)
             for k in 1:size(recs[1], 2)][2:end]
        return (; model, pts, p0, out, fp, mts, R, T = n * model.ts)
    end

    # Decay over a time short against the acoustic response (c t = 0.35 km of a 9 km zone), so what
    # is left of a perturbation is exp(-sigma t) of it, on a grid that resolves the zone.
    @testset "wind departures decay as exp(-sigma t): $(geo)" for geo in (:xz,)
        d = 1.0
        r = lzt_run("dec_$(geo)", geo, 16; extra = lzt_on(timescale = 1.0), seed = false,
            ts = 0.0625, gpkw = LZT_FINE, pert! = (P, m, pts, col) -> begin
                V = m.grid_params.vars; K = m.grid_params.kDim
                for g in axes(P, 1)
                    # (u keeps its wall value 0)
                    e = d * sinpi(pts[g, 1] / m.grid_params.iMax)
                    P[g, V["u"], 1] += e
                    k = mod1(g, K)
                    P[g, V["E_t"], 1] += 0.5 * (col.rho_d[k] + col.rho_v[k]) * e^2
                end
            end)
        V = r.model.grid_params.vars
        s = [lzt_sigma(r.model, x) for x in r.pts[:, 1]]
        u0 = r.p0[:, V["u"], 1]; u1 = r.out.physical[:, V["u"], 1]
        err = maximum(abs, u1 .- u0 .* exp.(-s .* r.T))
        @printf("  u decay %s: rates to %.2f /s over %.0f s, max error %.4f of %.1f m/s\n", geo, maximum(s), r.T, err, d)
        @test err < 0.01 * d
        @test minimum(exp.(-s .* r.T)) < 0.45
    end

    lzt_wind!(P, m, pts, col) = begin
        V = m.grid_params.vars; K = m.grid_params.kDim
        for g in axes(P, 1)
            k = mod1(g, K); e = 2.0 * sinpi(2 * pts[g, 1] / m.grid_params.iMax)
            u = P[g, V["u"], 1]
            P[g, V["u"], 1] = u + e
            P[g, V["E_t"], 1] += 0.5 * (col.rho_d[k] + col.rho_v[k]) * ((u + e)^2 - u^2)
        end
    end

    @testset "the census closes: $(geo), $(nt) tile(s)" for (geo, nt) in ((:xz, 1), (:xz, 2))
        off = lzt_run("cen_off_$(geo)_$(nt)", geo, 12; pert! = lzt_wind!, ntiles = nt, extra = Dict{Symbol,Any}(), ppx = copy(LZT_PP))
        on = lzt_run("cen_on_$(geo)_$(nt)", geo, 12; pert! = lzt_wind!, ntiles = nt, ppx = copy(LZT_PP))
        rel(R) = maximum(abs(r.E_budget) / abs(r.E) for r in R)
        lz = [r.lateral_zone for r in on.R]
        @printf("  census %s, %d tile(s): rel energy budget off %.1e, on %.1e; zone %.3e J per step (KE %.3e)\n",
                geo, nt, rel(off.R), rel(on.R), lz[end].E, lz[end].KE)
        @test rel(on.R) <= max(10.0 * rel(off.R), 1.0e-14)
        @test maximum(abs(r.E_budget) for r in on.R) <= max(10.0 * maximum(abs(r.E_budget) for r in off.R),
                                                            1.0e-6 * maximum(abs(q.E) for q in lz))
        @test all(q -> q.KE != 0.0 && q.E == sum(q[j] for j in S.LZ_ENERGY), lz)
        @test all(r -> r.src_total ≈ sum(r.src) + r.lateral_zone.E, on.R)
        @test maximum(abs(r.rho_d_budget / r.rho_d) for r in on.R) < 1.0e-13
        @test occursin("lateral_zone=", S.census_domain_line(on.R[end]))
        dir = mkpath(joinpath(tmp, "cen_nc_$(geo)_$(nt)"))
        foreach(r -> S.write_census_netcdf((; output_dir = dir, equation_set = "x"), r), on.R)
        @test S.read_census(dir).src_lateral_zone == [q.E for q in lz]
        # the per-operator budget still closes on the same state with the zone on
        @test on.mts[1].ebudget.lz0 == S.ECEN_NAB
    end

    @testset "with the sponge's own census row beside it" begin
        r = lzt_run("both", :xz, 6; pert! = lzt_wind!, ppx = copy(LZT_PP),
                    extra = lzt_on(sponge_wind_target = :zero))
        @test all(q -> q.sponge_wind_forcing === nothing, r.R)
    end

    @testset "the driver's column allocates nothing with the zone on: $(geo)" for geo in (:xz,)
        model, patch, pts, col = lzt_model(tmp, "alloc_$(geo)", geo; extra = lzt_on())
        fvm_seed!(patch, pts, model, col; rrr = geo === :rrr)
        S.lateral_zone_setup!(model, patch)
        mt = lzt_tile(patch, model)
        mt.tile.physical .= patch.physical
        step! = geo === :rrr ? S.moist_compressible_RRR : S.moist_compressible_XZ
        K = model.grid_params.kDim
        @test mt.lzone.col[1] > 0
        step!(mt, 1, K, 2)
        @test (@allocations step!(mt, 1, K, 2)) == 0
    end
end
