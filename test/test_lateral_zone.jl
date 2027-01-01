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
# With water = "all": the condensate sink keeps every family's moment ratios, makes no negative
# value and is booked once; a uniform sheared environment is held on the periodic mask.
#
# The restart chain and the worker runs are test_lateral_zone_restart.jl.

using Test
using Printf
using Random

include("mass_energy_census_fixtures.jl")

const LZT_GEOS = (:xz, :rrr)
const LZT_HEAT_CASES = ((:xz, :none), (:xz, :vapor), (:rrr, :none), (:rrr, :vapor))
const LZT_SINK = (:xz, :rrr)
const LZT_HOLD = ((:xz, 300), (:rrr, 60))
const LZT_CENSUS = ((:xz, :walls, 1), (:xz, :walls, 2), (:xz, :periodic, 1), (:xz, :periodic, 2),
                    (:rrr, :walls, 1), (:rrr, :walls, 2), (:rrr, :periodic, 2))
const LZT_PP = Dict{Symbol,Float64}(:alpha => 0.05, :z_damp => 6000.0)
lzt_on(; width = 9.0e3, timescale = 50.0, water = :none, kw...) =
    Dict{Symbol,Any}(:lateral_zone => (; width, timescale, water), kw...)

# the box is 9 km in y: a zone at each of its faces must be narrower than the slice's
lzt_ong(geo; kw...) = lzt_on(; width = geo === :rrr ? 4.0e3 : 9.0e3, kw...)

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
        # the box: all four faces; 1 - (1 - S_x)(1 - S_y), what two zones on top of each other let
        # through, so 1 at every face, the one-axis mask beside a face, and no kink at a corner
        gp = (; iMin = 0.0, iMax = 200.0, jMin = -100.0, jMax = 100.0, geometry = "RRR")
        m(x, y) = S.lateral_zone_mask(gp, 40.0, x, y)
        for q in (3.0, 17.0, 31.0)
            @test m(q, 0.0) == m(200.0 - q, 0.0) == sh(q)
            @test m(100.0, -100.0 + q) ≈ sh(q) && m(100.0, 100.0 - q) ≈ sh(q)
            @test m(q, -100.0 + 2q / 3) ≈ 1 - (1 - sh(q)) * (1 - sh(2q / 3))
            @test m(q, -100.0) == m(200.0, 100.0 - q) == 1.0
            @test max(sh(q), sh(q / 2)) <= m(q, 100.0 - q / 2) <= 1.0
        end
        @test m(100.0, 0.0) == m(41.0, -59.0) == 0.0
    end

    @testset "the option and its refusals" begin
        @test S.lateral_zone(Dict{Symbol,Any}()) === nothing
        @test S.lateral_zone(Dict{Symbol,Any}(:lateral_zone => (; width = 9000, timescale = 50))) ===
              (; width = 9000.0, timescale = 50.0, water = :none)
        @test_throws ErrorException S.lateral_zone(Dict{Symbol,Any}(:lateral_zone => 3.0))
        @test_throws ErrorException S.lateral_zone(Dict{Symbol,Any}(:lateral_zone => (; width = 1.0, timescale = 1.0, tau = 2.0)))
        val(tag, geo, o; kw...) = lzt_err(() -> S.validate_lateral_zone(first(lzt_model(tmp, tag, geo; extra = o, kw...))))
        @test val("v_ok", :xz, lzt_on()) == ""
        @test val("v_okr", :rrr, lzt_ong(:rrr)) == ""
        @test occursin("y in", val("v_wider", :rrr, lzt_on(width = 5.0e3)))      # half of 9 km
        @test occursin("periodic", val("v_perr", :rrr, lzt_ong(:rrr); periodic = true))
        @test occursin("periodic", val("v_pery", :rrr, lzt_ong(:rrr); periodic = false, pery = true))
        for geo in (:axisym, :rlr)
            e = val("v_$(geo)", geo, lzt_on())
            @test occursin("lateral_zone", e) && occursin("moist_compressible_" * (geo === :rlr ? "RLR" : "axisym"), e)
        end
        @test occursin("less than half", val("v_wide", :xz, lzt_on(width = 12.0e3)))
        @test occursin("positive", val("v_w0", :xz, lzt_on(width = 0.0)))
        @test occursin("at least 1.4", val("v_tau", :xz, lzt_on(timescale = 1.0)))
        @test occursin("lateral_zone.water", val("v_water", :xz, lzt_on(water = :some)))
        # water: a periodic seam needs the vapor and the condensate; the sink needs FV/DG condensate
        @test occursin("periodic", val("v_per", :xz, lzt_on(); periodic = true))
        @test occursin("periodic", val("v_perv", :xz, lzt_on(water = :vapor); periodic = true))
        @test occursin("dg_condensate", val("v_spl", :xz, lzt_on(water = :all)))
        @test val("v_all", :xz, lzt_on(water = :all); fv = true, mode = :dg_condensate, periodic = true) == ""
        @test val("v_vap", :xz, lzt_on(water = :vapor)) == ""
        @test occursin("vapor", val("v_fv", :xz, lzt_on(water = :vapor); fv = true, mode = :fv))
        @test occursin("numerics.temperature", val("v_temp", :xz, lzt_on(temperature = :energy)))
        @test occursin("exact_si", val("v_xsi", :xz, lzt_on(exact_si = true, state_dependent_si = false)))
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
        per = "boundary_conditions.lateral=periodic"
        @test occursin("periodic", lzt_err(() -> build_model(cfg(per, z("width", 30.0e3)))))
        @test build_model(cfg(per, z("width", 30.0e3), z("water", "all"))).options[:lateral_zone].water === :all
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
        # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        golden = Dict(:xz => (0x00000000001614ede3625ed0badbfecf, 0x000000003e85c62dbc83037d7d52fc9d),
                      :rrr => (0x0000000003c53aab1adbc2d6e2a82162, 0x000000301525d76a7ae8dab01ea0fcc8))
        @test mec_checksums(a) == golden[geo]
        @test all(r -> r.lateral_zone === nothing, a.R)
        @test !a.mtiles[1].lzone.active && a.mtiles[1].ebudget.lz0 == 0
        @test size(a.mtiles[1].ebudget.esrc_n, 1) == S.ECEN_NAB
        @test !occursin("lateral_zone", S.census_domain_line(a.R[end]))
    end

    # the zone's columns of a tile, their depth and rate from the formula
    function lzt_sigma(model, x, y = nothing)
        lz = model.options[:lateral_zone]; L = lz.width; gp = model.grid_params
        sh(a, a0, a1) = sin(pi * max(L - min(a - a0, a1 - a), 0.0) / L / 2)^2
        sx = sh(x, gp.iMin, gp.iMax); sy = y === nothing ? 0.0 : sh(y, gp.jMin, gp.jMax)
        return (sx + sy - sx * sy) / lz.timescale
    end

    @testset "the target is each column's own initial state: $(geo)" for geo in LZT_GEOS
        model, patch, pts, col = lzt_model(tmp, "tgt_$(geo)", geo; extra = lzt_ong(geo))
        fvm_seed!(patch, pts, model, col; rrr = geo === :rrr)
        V = model.grid_params.vars; K = model.grid_params.kDim
        t = S.lateral_zone_setup!(model, patch)
        @test S.lateral_zone_target(model) === t
        n = size(pts, 1) ÷ K; x = pts[1:K:end, 1]
        sg = [geo === :rrr ? lzt_sigma(model, x[c], pts[(c-1)*K+1, 2]) : lzt_sigma(model, x[c]) for c in 1:n]
        zc = findall(>(0), sg)
        @test t.x == x[zc]
        @test t.sigma ≈ sg[zc] rtol = 1e-13
        geo === :rrr && @test t.y == pts[(zc .- 1) .* K .+ 1, 2]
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

    # one run whose state departs from the captured target by `pert!(P, model, pts, col)`
    function lzt_run(tag, geo, n; pert!, extra = lzt_on(), record = false, ntiles = 1, seed = true, kw...)
        model, patch, pts, col = lzt_model(tmp, tag, geo; extra, kw...)
        # the FV water starts from the unfitted seed (non-negative), the splines from its fit
        raw = seed ? fvm_seed!(patch, pts, model, col; rrr = geo === :rrr, periodic = get(kw, :periodic, false)) : nothing
        S.lateral_zone_setup!(model, patch)
        pert!(patch.physical, model, pts, col)
        raw === nothing || pert!(raw, model, pts, col)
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

    # What the zone adds to every slot's tendency of the state `pert!` leaves, from the DRIVER: the
    # columns run with the zone on and off on the same state, `expdot_n` differenced.
    function lzt_added(tag, geo; pert!, extra = lzt_ong(geo), kw...)
        D = Matrix{Float64}[]; keep = nothing
        for on in (true, false)
            ex = copy(extra); on || delete!(ex, :lateral_zone)
            model, patch, pts, col = lzt_model(tmp, "$(tag)_$(on)", geo; extra = ex, kw...)
            fvm_seed!(patch, pts, model, col; rrr = geo === :rrr, periodic = get(kw, :periodic, false))
            S.lateral_zone_setup!(model, patch)
            pert!(patch.physical, model, pts, col)
            mt = lzt_tile(patch, model)
            mt.tile.physical .= patch.physical
            step! = geo === :rrr ? S.moist_compressible_RRR : S.moist_compressible_XZ
            K = model.grid_params.kDim
            for c in 1:(size(pts, 1) ÷ K); step!(mt, (c-1)*K+1, c*K, 2); end
            push!(D, copy(mt.expdot_n))
            on && (keep = (; model, mt, pts, P = copy(patch.physical)))
        end
        return (; keep..., D = D[1] .- D[2])
    end
    # the thermodynamic state of the physical array `P`
    function lzt_thermo(r)
        V = r.model.grid_params.vars; K = r.model.grid_params.kDim; mt = r.mt; P = r.P
        k = mod1.(axes(P, 1), K)
        p = P[:, V["p"], 1] .+ S.ref_pressure(mt.ref_state)[k, 1]
        rd = P[:, V["rho_d"], 1] .+ S.ref_rho_d(mt.ref_state)[k, 1]
        nu = P[:, S.mc_slot(V, "rho_v"), 1] .+ S.mc_nu_vbar(mt)[k]
        tr = S.vapor_transform_mode(r.model.options); mu = S.vapor_mu(r.model.physical_params)
        rv = S.recover_rho_v.(nu, 0.0, tr, mu)
        rc = P[:, S.mc_slot(V, "rho_c"), 1] .+ P[:, S.mc_slot(V, "rho_r"), 1]    # signed, as the driver reads it
        T = p ./ (rd .* Rd .+ rv .* Rv)
        w2 = sum(P[:, V[n], 1] .^ 2 for n in ("u", "v", "w") if haskey(V, n))
        return (; p, rd, nu, rv, rc, T, geo = 0.5 .* w2 .+ gravity .* r.pts[:, end], alpha = tr === :bhyp ? 2.0 : 1.0, mu, tr)
    end
    # T raised by `A` at fixed pressure and vapor (and the vapor by the fraction `B` at fixed T and
    # dry density), its energy and Q_ss with it
    function lzt_heat!(P, m, pts, col; A = z -> 0.0, B = z -> 0.0)
        V = m.grid_params.vars; K = m.grid_params.kDim
        tr = S.vapor_transform_mode(m.options); mu = S.vapor_mu(m.physical_params)
        inu = S.mc_slot(V, "rho_v")
        for g in axes(P, 1)
            k = mod1(g, K); z = pts[g, end]; T = col.Tk[k]; rv = col.rho_v[k]; rd = col.rho_d[k]; p = col.p_Pa[k]
            T1 = T + A(z); rd1 = (p - rv * Rv * T1) / (Rd * T1); rv1 = rv * (1 + B(z)); p1 = p + (rv1 - rv) * Rv * T1
            e(rd, rv, T) = rd * S.internal_energy_bf02(T, rv / rd, 0.0) + (rd + rv) * gravity * z
            q(rv, T, p) = rv - rho_v_sat(T, p / 100)
            P[g, V["p"], 1] += p1 - p
            P[g, V["rho_d"], 1] += rd1 - rd
            P[g, inu, 1] += tr === :bhyp ? S.bhyp(rv1, mu) - S.bhyp(rv, mu) : rv1 - rv
            P[g, V["E_t"], 1] += e(rd1, rv1, T1) - e(rd, rv, T)
            P[g, V["Q_ss"], 1] += q(rv1, T1, p1) - q(rv, T, p)
        end
    end

    @testset "momentum and its energy at every point, from the driver: $(geo)" for geo in LZT_GEOS
        r = lzt_added("mom_$(geo)", geo; pert! = (P, m, pts, col) -> begin
            V = m.grid_params.vars; rng = Xoshiro(3)
            for n in ("u", "v", "w"); haskey(V, n) && (P[:, V[n], 1] .+= 3.0 .* randn(rng, size(P, 1))); end
        end)
        V = r.model.grid_params.vars; K = r.model.grid_params.kDim; s = lzt_thermo(r); t = r.mt.lzone.tgt
        jc = repeat(r.mt.lzone.col; inner = K); zn = findall(>(0), jc); sg = t.sigma[jc[zn]]
        tg(a) = [a[mod1(g, K), jc[g]] for g in zn]
        winds = [n for n in ("u", "v", "w") if haskey(V, n)]
        for n in winds
            t0 = n == "u" ? tg(t.u) : n == "v" ? tg(t.v) : 0.0
            @test r.D[zn, V[n]] ≈ -sg .* (r.P[zn, V[n], 1] .- t0) rtol = 1e-10
            @test all(iszero, r.D[jc .== 0, V[n]])
        end
        rho = (s.rd .+ s.rv .+ s.rc)[zn]
        ke = rho .* sum(r.P[zn, V[n], 1] .* r.D[zn, V[n]] for n in winds)
        @test r.D[zn, V["E_t"]] ≈ ke rtol = 1e-4
        @test maximum(abs, r.D[zn, V["p"]]) < 1.0e-6       # T is on the target
    end

    @testset "the heating at every point, from the driver: $(geo), water $(water)" for
            (geo, water) in LZT_HEAT_CASES
        A = z -> 2.0 * sinpi(z / FVM_ZTOP); B = z -> water === :none ? 0.0 : -0.2
        r = lzt_added("heat_$(geo)_$(water)", geo; extra = lzt_ong(geo; water, vapor_transform = :bhyp),
                      pert! = (P, m, pts, col) -> lzt_heat!(P, m, pts, col; A, B))
        V = r.model.grid_params.vars; K = r.model.grid_params.kDim; s = lzt_thermo(r); t = r.mt.lzone.tgt
        jc = repeat(r.mt.lzone.col; inner = K)
        zn = findall(>(0), jc)
        tg(a) = [a[mod1(g, K), jc[g]] for g in zn]
        D(n) = r.D[zn, n isa Int ? n : V[n]]
        q(x) = x[zn]
        sg = t.sigma[jc[zn]]
        inu = S.mc_slot(V, "rho_v")
        dnu = D(inu); drv = dnu ./ (s.tr === :bhyp ? S.lobe_transport_jacobian.(q(s.nu), q(s.rv), s.mu) : 1.0)
        if water === :none
            @test all(iszero, dnu)
        else
            @test dnu ≈ -sg .* (q(r.P[:, inu, 1]) .- tg(t.nu)) rtol = 1e-10
        end
        # the temperature tendency that the pressure's implies at fixed dry density
        Rm = q(Rd .+ Rv .* s.rv ./ s.rd)
        dT = (D("p") .- q(s.T) .* Rv .* drv) ./ (q(s.rd) .* Rm)
        Cvt = q(S.Cvd .+ (S.Cvv .* s.rv .+ S.Cl .* s.rc) ./ s.rd); kap = Rm ./ (Cvt .+ Rm)
        # potential temperature at fixed densities relaxes at sigma: d ln(theta)/dt = -sigma (theta - theta0)/theta
        dth = -sg .* (q(s.T) .- tg(t.T) .* (q(s.p) ./ tg(t.p)) .^ kap)
        @test dT .* (1 .- kap) ≈ dth rtol = 1e-7
        @test maximum(abs, dth) > 0.01
        # E_t: the internal energy at fixed composition, the vapor's own and the kinetic energy's
        ke = q(s.rd .+ s.rv .+ s.rc) .* sum(q(r.P[:, V[n], 1]) .* D(n) for n in ("u", "v", "w") if haskey(V, n))
        eth = q(s.rd) .* Cvt .* dT; ev = S.Cvv .* q(s.T) .* drv .+ q(s.geo) .* s.alpha .* dnu
        @test D("E_t") ≈ eth .+ ev .+ ke rtol = 1e-6
        # Q_ss = rho_v - rho_vs(T, p)
        h = 1.0e-3; rvs(T, p) = rho_v_sat(T, p / 100)
        dT_ = (rvs.(q(s.T) .+ h, q(s.p)) .- rvs.(q(s.T) .- h, q(s.p))) ./ 2h
        dp_ = (rvs.(q(s.T), q(s.p) .+ 50.0) .- rvs.(q(s.T), q(s.p) .- 50.0)) ./ 100.0
        @test D("Q_ss") ≈ drv .- dT_ .* dT .- dp_ .* D("p") rtol = 1e-4
        # nothing else, and nothing outside the zone
        moved = [V[n] for n in ("p", "u", "v", "w", "E_t", "Q_ss") if haskey(V, n)]
        rest = setdiff(axes(r.D, 2), vcat(moved, inu))
        @test all(iszero, r.D[:, rest])
        @test all(iszero, r.D[jc .== 0, :])
        # on the target there is nothing to do, to rounding
        r0 = lzt_added("rest_$(geo)_$(water)", geo; extra = lzt_ong(geo; water, vapor_transform = :bhyp), pert! = (a...) -> nothing)
        @test maximum(abs, r0.D[:, V["p"]]) < 1.0e-9 * maximum(abs, D("p"))
        @test all(iszero, r0.D[:, V["u"]])
    end

    @testset "theta' (and the vapor) decay as exp(-sigma t): $(geo), water $(water)" for (geo, water) in LZT_HEAT_CASES[1:2]
        # (the vapor relaxes at fixed T, which moves p and so theta: one departure at a time)
        A = z -> water === :none ? sinpi(z / FVM_ZTOP)^2 : 0.0; B = z -> water === :none ? 0.0 : -0.1 * sinpi(z / FVM_ZTOP)^2
        r = lzt_run("hdec_$(geo)_$(water)", geo, 16; extra = lzt_on(; timescale = 1.0, water), seed = false,
                    ts = 0.0625, gpkw = LZT_FINE, pert! = (P, m, pts, col) -> lzt_heat!(P, m, pts, col; A, B))
        f(P) = lzt_thermo((; r.model, mt = r.mts[1], pts = r.pts, P))
        s = [lzt_sigma(r.model, x) for x in r.pts[:, 1]]; e = exp.(-s .* r.T)
        a = f(r.p0); b = f(r.out.physical); z0 = f(zero(r.p0))
        th(q) = q.T .* (q.p ./ 1.0e5) .^ (-Rd / 1004.0) .- z0.T .* (z0.p ./ 1.0e5) .^ (-Rd / 1004.0)
        et = water === :none ? maximum(abs, th(b) .- th(a) .* e) / maximum(abs, th(a)) : 0.0
        nv(q) = q.nu .- z0.nu
        ev = water === :none ? 0.0 : maximum(abs, nv(b) .- nv(a) .* e) / maximum(abs, nv(a))
        @printf("  theta decay %s: max error %.4f of the initial departure; vapor %.4f\n", geo, et, ev)
        @test et < 0.02 && ev < 0.02
    end

    lzt_wind!(P, m, pts, col) = begin
        V = m.grid_params.vars; K = m.grid_params.kDim
        for g in axes(P, 1)
            k = mod1(g, K); e = 2.0 * sinpi(2 * pts[g, 1] / m.grid_params.iMax)
            u = P[g, V["u"], 1]
            P[g, V["u"], 1] = u + e
            P[g, V["E_t"], 1] += 0.5 * (col.rho_d[k] + col.rho_v[k]) * ((u + e)^2 - u^2)
        end
        lzt_heat!(P, m, pts, col; A = z -> 2.0 * sinpi(z / FVM_ZTOP), B = z -> -0.2)
    end

    # `:walls`: spline water, no water treatment. `:periodic`: ISHMAEL ice on the DG transport with
    # condensation and fallout, the vapor relaxed and every condensate moment sunk.
    lzt_full(o) = Dict{Symbol,Any}(:vapor_transform => :bhyp, :vapor_refit => :limited, o...)
    @testset "the census closes: $(geo), $(side), $(nt) tile(s)" for (geo, side, nt) in LZT_CENSUS
        per = side === :periodic
        kw = per ? (; fv = true, mode = :dg_condensate, ice = true, periodic = true, condensation = true, precipitation = true) : (;)
        ex = per ? lzt_full(lzt_ong(geo; water = :all)) : lzt_ong(geo)
        exo = copy(ex); delete!(exo, :lateral_zone)
        off = lzt_run("cen_off_$(geo)_$(side)_$(nt)", geo, 12; pert! = lzt_wind!, ntiles = nt, extra = exo, ppx = copy(LZT_PP), kw...)
        on = lzt_run("cen_on_$(geo)_$(side)_$(nt)", geo, 12; pert! = lzt_wind!, ntiles = nt, extra = ex, ppx = copy(LZT_PP), kw...)
        # the water budget: the source holds the zone's water once
        relw(R) = maximum(abs(r.w_budget) / abs(r.rho_w) for r in R)
        @printf("  water %s %s: rel budget off %.1e, on %.1e; zone vapor %.3e, condensate %.3e kg per step\n", geo, side,
                relw(off.R), relw(on.R), on.R[end].lateral_zone.vapor_mass, on.R[end].lateral_zone.condensate_mass)
        @test relw(on.R) <= max(10.0 * relw(off.R), 1.0e-14)
        if per
            @test all(r -> r.lateral_zone.vapor_mass != 0.0 && r.lateral_zone.condensate_mass < 0.0 &&
                           r.lateral_zone.vapor_E != 0.0 && r.lateral_zone.condensate_E != 0.0, on.R)
            @test maximum(abs(r.w_budget) for r in on.R) < 1.0e-6 * abs(on.R[end].lateral_zone.condensate_mass)
        end
        rel(R) = maximum(abs(r.E_budget) / abs(r.E) for r in R)
        lz = [r.lateral_zone for r in on.R]
        @printf("  census %s %s, %d tile(s): rel energy budget off %.1e, on %.1e; zone %.3e J per step (KE %.3e)\n",
                geo, side, nt, rel(off.R), rel(on.R), lz[end].E, lz[end].KE)
        @test rel(on.R) <= max(10.0 * rel(off.R), 1.0e-14)
        @test maximum(abs(r.E_budget) for r in on.R) <= max(10.0 * maximum(abs(r.E_budget) for r in off.R),
                                                            1.0e-6 * maximum(abs(q.E) for q in lz))
        @test all(q -> q.KE != 0.0 && q.thermal != 0.0 && q.E ≈ sum(q[S.LZ_ROW_NAMES[j]] for j in S.LZ_ENERGY), lz)
        @test all(r -> r.src_total ≈ sum(r.src) + r.lateral_zone.E, on.R)
        @test maximum(abs(r.rho_d_budget / r.rho_d) for r in on.R) < 1.0e-13
        @test occursin("lateral_zone=", S.census_domain_line(on.R[end]))
        dir = mkpath(joinpath(tmp, "cen_nc_$(geo)_$(side)_$(nt)"))
        foreach(r -> S.write_census_netcdf((; output_dir = dir, equation_set = "x"), r), on.R)
        @test S.read_census(dir).src_lateral_zone == [q.E for q in lz]
        # the per-operator budget still closes on the same state with the zone on
        @test on.mts[1].ebudget.lz0 == S.ECEN_NAB
    end

    @testset "the condensate sink: $(geo)" for geo in LZT_SINK
        model, patch, pts, col = lzt_model(tmp, "sink_$(geo)", geo; fv = true, mode = :dg_condensate, ice = true,
                                           periodic = true, extra = lzt_full(lzt_ong(geo; water = :all)))
        fvm_seed!(patch, pts, model, col; rrr = geo === :rrr, periodic = true)
        S.lateral_zone_setup!(model, patch)
        mt = lzt_tile(patch, model)
        fv = mt.fvw; K = model.grid_params.kDim; lz = mt.lzone; V = model.grid_params.vars
        rng = Xoshiro(11); vn = mt.var_np1
        for s in fv.slots; vn[:, s] .= exp.(randn(rng, size(vn, 1))) .* 1.0e-4; end
        neg = 5:17:size(vn, 1); vn[neg, fv.slots[1]] .*= -1.0            # overdraws, carried
        vn[:, fv.iE] .= 1.0e5
        lz.Tk .= 260.0 .+ randn(rng, size(lz.Tk)); lz.geo .= 5.0e4
        a = copy(vn)
        S._ecen_baseline!(mt)
        S.lateral_zone_sink!(mt)
        jc = repeat(lz.col; inner = K); inz = jc .> 0
        fac = exp.(-lz.tgt.sigma[jc[inz]] .* model.ts)
        for s in fv.slots
            @test vn[inz, s] ≈ a[inz, s] .* fac rtol = 1e-15
            @test vn[.!inz, s] == a[.!inz, s]
            @test all(sign.(vn[:, s]) .== sign.(a[:, s]))             # no sign changes: no new negatives
        end
        # the ratios of each family's moments
        for f in fv.families, m in f[2:end]
            r(x) = x[inz, fv.slots[m]] ./ x[inz, fv.slots[f[1]]]
            @test r(vn) ≈ r(a) rtol = 1e-15
        end
        # the energy: the mass removed times its specific energy, less the carried constant
        k = [mod1(g, K) for g in findall(inz)]
        T = [lz.Tk[k[i], j] for (i, j) in enumerate(jc[inz])]; geo_ = 5.0e4
        dE = zeros(length(T)); dT = zero(dE); dW = zero(dE)
        for (m, s) in enumerate(fv.slots)
            nm = fv.names[m]; ph = nm in ("rho_c", "rho_r") ? 1 : endswith(nm, "_q") ? 2 : 0
            ph == 0 && continue
            d = vn[inz, s] .- a[inz, s]
            e = Cpv .* T .- (ph == 1 ? L_v.(T) : S.L_s.(T)) .+ geo_
            dE .+= (e .- fv.ecar[m]) .* d; dT .+= e .* d; dW .+= d
        end
        @test vn[inz, fv.iE] .- a[inz, fv.iE] ≈ dE rtol = 1e-8
        rest = setdiff(axes(vn, 2), vcat(fv.slots, fv.iE))
        @test vn[:, rest] == a[:, rest]
        # the census: once each, the energy as the zone's, the mass also in the water source
        w = fvm_weights(model, patch)[inz]; eb = mt.ebudget; rw = eb.lz0 + S.ECEN_NROW - S.ECEN_NAB
        @test sum(eb.ecen[rw + S.LZ_COND_E, :]) ≈ sum(w .* dT) rtol = 1e-11
        @test sum(eb.ecen[rw + S.LZ_COND_MASS, :]) ≈ sum(w .* dW) rtol = 1e-11
        @test sum(eb.ecen[S.ECEN_A_WSRC, :]) == sum(eb.ecen[rw + S.LZ_COND_MASS, :])
        S.lateral_zone_sink!(mt)
        # Once per tile per step, outside the columns: a fixed box of the (large, immutable) tile at
        # the call and nothing per column, level or moment.
        nb(m) = (b0 = Base.gc_bytes(); S.lateral_zone_sink!(m); Base.gc_bytes() - b0)
        nb(mt)
        @test nb(mt) <= 4096 < 8 * count(inz)
    end

    @testset "a uniform sheared environment is held across the seam: $(geo)" for (geo, n) in LZT_HOLD
        U(z) = 2.0 - 6.0 * cos(pi * z / FVM_ZTOP)
        function hold(tag, extra)
            model, patch, pts, col = lzt_model(tmp, tag, geo; fv = true, mode = :dg_condensate, periodic = true, extra)
            V = model.grid_params.vars; K = model.grid_params.kDim
            patch.physical .= 0.0
            for g in axes(patch.physical, 1)
                k = mod1(g, K); u = U(pts[g, end]); v = haskey(V, "v") ? 0.5 * u : 0.0
                patch.physical[g, V["u"], 1] = u
                haskey(V, "v") && (patch.physical[g, V["v"], 1] = v)
                patch.physical[g, V["E_t"], 1] = 0.5 * (col.rho_d[k] + col.rho_v[k]) * (u^2 + v^2)
            end
            spectralTransform!(patch); gridTransform!(patch)
            S.lateral_zone_setup!(model, patch)
            p0 = copy(patch.physical)
            out, _, _ = fvm_run(model, patch, 1, n)
            return p0, out.physical, V
        end
        p0, a, V = hold("hold_on_$(geo)", lzt_ong(geo; water = :all))
        _, b, _ = hold("hold_off_$(geo)", Dict{Symbol,Any}())
        du = maximum(abs, a[:, V["u"], 1] .- p0[:, V["u"], 1])
        dw = maximum(abs, a[:, V["w"], 1])
        dab = maximum(abs, a[:, V["u"], 1] .- b[:, V["u"], 1])
        @printf("  uniform shear %s, %d steps: max |du| %.1e, |w| %.1e m/s; against no zone %.1e m/s\n", geo, n, du, dw, dab)
        @test du < 1.0e-3 && dab < 1.0e-3 && dw < 1.0e-3
    end

    @testset "with the sponge's own census row beside it" begin
        r = lzt_run("both", :xz, 6; pert! = lzt_wind!, ppx = copy(LZT_PP),
                    extra = lzt_on(sponge_wind_target = :zero))
        @test all(q -> q.sponge_wind_forcing === nothing, r.R)
    end

    @testset "the driver's column allocates nothing with the zone on: $(geo)" for geo in LZT_GEOS
        model, patch, pts, col = lzt_model(tmp, "alloc_$(geo)", geo; fv = true, mode = :dg_condensate, periodic = true,
                                           extra = lzt_full(lzt_ong(geo; water = :all)))
        fvm_seed!(patch, pts, model, col; rrr = geo === :rrr, periodic = true)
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
