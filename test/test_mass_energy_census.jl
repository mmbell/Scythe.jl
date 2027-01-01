# test_mass_energy_census.jl -- the model's dry-mass and total-energy census rows
# (src/energy_budget.jl, `ECEN_*`, `mass_energy_census!`).
#
#   1. QUADRATURE: each integral against an analytic field on every geometry (x-z RiRk, the
#      x-z Chebyshev vertical, axisymmetric RiRk, RLR, RRR): the census's column weights
#      (`wnom`, `wz`) are the domain quadrature (the cylinder's r weight, RLR's ring weight
#      2π/N, the box's y weight).
#   2. CLOSURE: per step, budget_n = E_{n+1} − E_n − (sources booked in step n), with E the
#      census integral of E_t (+ ρ_e under MYNN), read where the census reads it. With every
#      external source off it is the level the dynamics conserve on that geometry; with each
#      source on in turn it stays at that level (the source is booked as applied, with the
#      step's own AB weights). The dry mass has no source: its budget is its change.
#   3. The nest collar mask, the NetCDF time series and its reader.
#   4. BITWISE: the census reads only. The final states of a matrix of fixture runs are the
#      states of the code before the census (c9de872), checksum for checksum.
#
# Fixture: test/fvw_model_fixtures.jl (8 x 20 cells; the box 8 x 3 x 20), stepped in one
# process; the census report is taken every step from the `pre` hook (where
# `energy_census_trace` takes it at the output cadence).

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using NCDatasets
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: L_v, Cpv, gravity

include("mass_energy_census_fixtures.jl")

# The bitwise goldens (section 4): (spectral, physical) checksums of the fixture run's final
# patch, recorded on the code BEFORE the census (c9de872) with this file's own `mec_run`.
const MEC_GOLDEN = Dict{Tuple{Symbol,Symbol},Tuple{UInt128,UInt128}}(
    # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
    # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
    (:xz, :off) => (0x00000000001611696f21755aef5753d8, 0x000000003ea294aaa194ccb059bb0809),
    (:xz, :sponge) => (0x00000000001614ede3625ed0badbfecf, 0x000000003e85c62dbc83037d7d52fc9d),
    (:xz, :mynn_sfc) => (0x0000000000186aa1bfc090c2a59a0a0b, 0x000000004cac71fe589e2993525d4986),
    (:xz, :louis_sfc) => (0x00000000001611694cbbe8eddfa46d4c, 0x000000003ea2891b5cd190ec68313e5e),
    (:xz, :rain) => (0x000000000015c1e6158775855a90d7bf, 0x000000003e5335d5241b556dc64eaa2c),
    (:xz, :rain_fv) => (0x00000000000d9972317e6ec130309108, 0x000000003589d0d598dd520438051576),
    (:xz, :vdiff) => (0x00000000001611697c158578cd8eb305, 0x000000003ea34a71a422fe60ec82aaad),
    (:rrr, :off) => (0x0000000003c4c8d6a1adfe1c04cddb21, 0x000000302d4191adc2419fa8f494df7e),
    (:rrr, :sponge) => (0x0000000003c53aab1adbc2d6e2a82162, 0x000000301525d76a7ae8dab01ea0fcc8),
    (:rrr, :mynn_sfc) => (0x000000000423161e4b1cb93e4371152b, 0x00000039fc14c7fd6335088fe1d8ed6f),
    (:rrr, :louis_sfc) => (0x0000000003c4c8d1174dc5e3b4c4f348, 0x000000302d2d36863035708e81d341b6),
    (:rrr, :rain) => (0x0000000003bad44cb0f33e9a171f5b17, 0x0000002ffa61214a0ace8f845600925d),
    (:rrr, :rain_fv) => (0x000000000292d50c1d0fb5c37a1c4ee0, 0x0000002a754b00bf9f762647c4d02d44),
    (:rrr, :vdiff) => (0x0000000003c4c8d57806971766f13bb9, 0x000000302d474fee7bc5db44151389a9),
    (:axisym, :off) => (0x000000000016122ee5f419adc3f14984, 0x0000000044eb459f5967bb7065256b9f),
    (:axisym, :sponge) => (0x000000000016121bc79026bfaabd2035, 0x0000000044f187f237981a11667bb868),
    (:axisym, :mynn_sfc) => (0x000000000018b2f370edcf62d689ca8a, 0x00000000544b5422fa9d4fed1f9a07f6),
    (:axisym, :louis_sfc) => (0x000000000016122ecb8c78805faf88c8, 0x0000000044ec1f8ef82a3299c7b1d4be),
    (:axisym, :rain) => (0x000000000015cb8d43dc23664755c112, 0x0000000044a34b907e8f50e27ac2a175),
    (:axisym, :rain_fv) => (0x00000000000d8c595ec0c7e9a8855f89, 0x000000003b5501483543455c092193e1),
    (:axisym, :vdiff) => (0x000000000016122f0af7eb12731b8816, 0x0000000044ea5c868c582c519e6b0c7c),
    (:rlr, :off) => (0x00000000219a4bec9fe4b010b0354a0b, 0x000006d129ac8d6a2d2767c4e84032e8),
    (:rlr, :sponge) => (0x000000002199a885aae24d9b93a0b2db, 0x000006cc9d7087722314ee9ddbea9d55),
    (:rlr, :mynn_sfc) => (0x0000000027fbb30d5a30888fe88f488e, 0x00000837ce27a68efdffbab92e299728),
    (:rlr, :louis_sfc) => (0x00000000219cbec9071613ecfc80e56b, 0x000006d12fde0e67bc80b557ab152426),
    (:rlr, :rain) => (0x00000000218ffac244190ba3821ed112, 0x000006cb966fb5d9f127fb0bf5fad43f),
    (:rlr, :vdiff) => (0x00000000219a3d974d56abb97ba6ccad, 0x000006d133ac4da91ae791b7473030b0),
)

const MEC_RRR_OK = hasmethod(Springsteel.tileTransform!,
    Tuple{SharedArray{Float64}, Scythe.RRR_Grid, Array{Float64}, Array{Float64}})

mec_resid(o) = [r.E_budget for r in o.R]
mec_rel(o) = maximum(abs(r.E_budget) / abs(r.E) for r in o.R)

@testset "the dry-mass and total-energy census" begin
    tmp = mktempdir()

    # ── 1. Quadrature ────────────────────────────────────────────────────────────────────
    @testset "quadrature: $(name)" for (name, geo, kw, tol) in Any[
            ("x-z RiRk", :xz, (;), 1.0e-13),
            ("x-z Chebyshev vertical", :xz, (; cheb = true), 3.0e-3),
            ("axisymmetric RiRk", :axisym, (; axisym = true), 1.0e-13),
            ("RLR", :rlr, (; rlr = true), 1.0e-13),
            (MEC_RRR_OK ? [("RRR", :rrr, (; rrr = true), 1.0e-13)] : [])...]
        cheb = haskey(kw, :cheb)
        model, patch, pts, col = fvm_model(tmp, "q_$(geo)_$(cheb)"; fv = false,
                                           mynn = !cheb, kw...)
        tiles = calcTileSizes(patch, 1)
        firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
        mt = createModelTile(patch, tiles[1], model, firstMap)
        eb = mt.ebudget
        V = model.grid_params.vars
        L = FVM_SPAN; H = FVM_ZTOP; Ly = FVM_SPAN_J
        hfac(g) = geo === :rrr ? 1.0 + mt.tilepoints[g, 2] / Ly :
                  geo === :rlr ? 1.0 + 0.3 * cos(mt.tilepoints[g, 2]) +
                                 0.2 * sin(2.0 * mt.tilepoints[g, 2]) : 1.0
        f(g) = (1.0 + mt.tilepoints[g, 1] / L) * hfac(g) * (1.0 + (mt.tilepoints[g, end] / H)^2)
        P = mt.tile.physical
        kDim = eb.kDim
        ie = Scythe.mc_optional_slot(V, "rho_e")
        for g in 1:size(P, 1)
            k = mod1(g, kDim)
            P[g, V["rho_d"], 1] = f(g) - eb.rho_dbar[k]
            P[g, V["E_t"], 1] = 1.0e5 * f(g) - eb.E_tbar[k]
            ie > 0 && (P[g, ie, 1] = 2.0 * f(g))   # the TKE slot
        end
        md, et, ee = Scythe._ecen_integrals(eb, P)
        exact = geo === :xz ? 1.5L * (4H / 3) :
                geo === :axisym ? (5L^2 / 6) * (4H / 3) :
                geo === :rlr ? 2π * (5L^2 / 6) * (4H / 3) :
                1.5L * 1.5Ly * (4H / 3)
        @printf("  census quadrature %-24s: int rho_d %.15e, exact %.15e (rel %.2e); E_t rel %.2e; rho_e rel %.2e\n",
                name, md, exact, md / exact - 1, et / (1.0e5 * exact) - 1, ee / (2exact) - 1)
        @test isapprox(md, exact; rtol = tol)
        @test isapprox(et, 1.0e5 * exact; rtol = tol)
        # the TKE (the fixture's slot is the density, `tke_transform = :none`)
        ie > 0 && @test isapprox(ee, 2.0 * exact; rtol = tol)
        # the raw weights sum to the domain measure (the slice: per metre of y)
        Wex = geo === :xz ? L : geo === :axisym ? L^2 / 2 : geo === :rlr ? π * L^2 : L * Ly
        @test isapprox(sum(eb.wnom), Wex; rtol = 1.0e-13)
    end

    # ── 2. Closure ───────────────────────────────────────────────────────────────────────
    geos = [:xz, :axisym, :rlr]
    MEC_RRR_OK && insert!(geos, 2, :rrr)
    # the off arm's per-step rel residual on each geometry: a regression bound on the level the
    # dynamics conserve (measured 2026-12-13: x-z 6e-16, RRR 1.2e-15, axisym 3.7e-14,
    # RLR 3.2e-11)
    off_bound = Dict(:xz => 1.0e-14, :rrr => 1.0e-14, :axisym => 1.0e-12, :rlr => 1.0e-9)
    offres = Dict{Symbol,Float64}()
    offvec = Dict{Symbol,Vector{Float64}}()
    @testset "closure $(geo) $(arm)" for geo in geos,
            arm in (:off, :sponge, :mynn_sfc, :louis_sfc, :rain, :rain_fv, :vdiff)
        (geo === :rlr && arm === :rain_fv) && continue    # RLR carries spline water only
        # (the goldens' E_t slot is the total energy and they predate the heat of the fallout in p and
        # Q_ss; the FV arm with them is test_condensate_energy_carry.jl's and test_fallout_heating.jl's)
        o = mec_run(tmp, "c_$(geo)_$(arm)", geo, arm;
                    extra = arm === :rain_fv ?
                        Dict{Symbol,Any}(:condensate_energy_carry => false, :fallout_heating => false) :
                        Dict{Symbol,Any}())
        r = mec_resid(o)
        n = length(r)
        Eabs = abs(o.R[end].E)
        src = [r_.src_total for r_ in o.R]
        rowsum(nm) = sum(abs(r_.src[findfirst(==(nm), Scythe.ECEN_SRC_NAMES)]) for r_ in o.R)
        rmd = maximum(abs(r_.rho_d_budget) / abs(r_.rho_d) for r_ in o.R)
        @printf("  census closure %-6s %-9s: max|budget| %.3e J/m2-measure (rel E %.2e, rms %.2e), max|sources| %.3e (rel E %.2e), dry mass rel %.2e%s\n",
                geo, arm, maximum(abs, r), mec_rel(o), sqrt(sum(abs2, r) / n) / Eabs,
                maximum(abs, src), maximum(abs, src) / Eabs, rmd,
                isempty(o.rows) ? "" : "; rows " * join(["$(s)=" *
                    @sprintf("%.3e", rowsum(s) / n) for s in o.rows], ", ") * " per step")
        if arm === :off
            offres[geo] = maximum(abs, r)
            offvec[geo] = r
            @test mec_rel(o) <= off_bound[geo]
            @test all(r_ -> r_.src_total == 0.0, o.R)
        else
            # the source is there...
            for s in o.rows
                @test rowsum(s) > 0.0
            end
            # ...and booked: the budget stays at the dynamics' level (10x the sources-off
            # run's largest step, or 1e-6 of the largest booked source per step)
            @test maximum(abs, r) <= max(10.0 * offres[geo], 1.0e-6 * maximum(abs, src))
            # ...where the dynamics' own residual is larger than the source (RLR), step by step
            # against the off run: what the source adds to the residual is a small fraction of
            # it (measured <= 2.2e-5, RLR sponge, whose flow change moves the dynamics' residual)
            d = maximum(abs, r .- offvec[geo])
            @printf("    vs the off run: max|r - r_off| / max|sources| = %.2e\n", d / maximum(abs, src))
            @test d <= 1.0e-4 * maximum(abs, src)
        end
        # the dry mass has no source on any arm: rounding / the dynamics' own level
        @test rmd <= off_bound[geo]
        # the drag work is booked under Louis only (MYNN's goes to the TKE, inside E)
        @test all(r_ -> r_.drag_booked == (arm !== :mynn_sfc), o.R)
        # BITWISE: the census reads only (the goldens are the code before it, c9de872)
        got = mec_checksums(o)
        got == MEC_GOLDEN[(geo, arm)] || println("  census bitwise $(geo) $(arm): got $(got)")
        @test got == MEC_GOLDEN[(geo, arm)]
    end

    # ── 3. The collar mask, the time series, the reader ──────────────────────────────────
    @testset "nest collar mask" begin
        model, patch, pts, col = fvm_model(tmp, "mask"; fv = false)
        tiles = calcTileSizes(patch, 1)
        firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
        mt = createModelTile(patch, tiles[1], model, firstMap)
        eb = mt.ebudget
        kDim = eb.kDim
        xs = [mt.tilepoints[(c - 1) * kDim + 1, 1] for c in eachindex(eb.wnom)]
        W0 = sum(eb.wnom)
        # the last cell's three Gauss columns, as a parent's collar
        n = Scythe.census_exclude_columns!(mt, xs[end-2:end])
        @test n == 3
        @test all(==(0.0), eb.wnom[end-2:end])
        @test eb.wnom[1:end-3] == eb.wx[1:end-3]
        @test isapprox(W0 - sum(eb.wnom), FVM_SPAN / FVM_NCELL; rtol = 1.0e-13)
        # the water rows keep their weights
        @test eb.wxn ≈ eb.wx ./ sum(eb.wx)
    end

    @testset "NetCDF time series, reader and the domain line" begin
        o = mec_run(tmp, "nc", :xz, :mynn_sfc; nsteps = 4)
        # two "patches" (directories): the reader sums their raw rows
        d1 = mkpath(joinpath(tmp, "nc_out1")); d2 = mkpath(joinpath(tmp, "nc_out2"))
        for d in (d1, d2), r in o.R
            Scythe.write_census_netcdf((; output_dir = d, equation_set = o.model.equation_set), r)
        end
        c1 = Scythe.read_census(d1)
        c = Scythe.read_census([d1, d2])
        @test c1.time == [r.time for r in o.R]
        @test c1.E_budget == [r.E_budget for r in o.R]
        @test c.E_budget ≈ 2 .* [r.E_budget for r in o.R]
        @test c.src_sfc_sensible ≈ 2 .* [r.src[Scythe.ECEN_SENS] for r in o.R]
        @test c.rho_d_int ≈ 2 .* [r.rho_d for r in o.R]
        @test c.rho_w_budget ≈ 2 .* [r.w_budget for r in o.R]
        @test c.weight ≈ 2 .* [r.W for r in o.R]
        ln = Scythe.census_domain_line(o.R[end])
        @test startswith(ln, "Scythe: domain census t=")
        @test occursin("sfc_drag_work=", ln)
        # the conservation gate's water regex (tools/conservation_gate/run_gate.jl) reads the
        # domain line unchanged
        rx = r"census t=(\S+) s: .*water anchor: int rho_w=(\S+) kg/m2, budget=(\S+) kg/m2 \(src=(\S+), rel (\S+)\)"
        m = match(rx, ln)
        @test m !== nothing
        m === nothing || @test parse(Float64, m[2]) ≈ o.R[end].rho_w / o.R[end].W rtol = 1e-3
    end

    # ── 4. Tiles: the domain budget is the tiles' sum, the tile budgets are not ───────────
    @testset "1 tile: the domain water rows are the old water rows" begin
        o = mec_run(tmp, "ow", :xz, :mynn_sfc; nsteps = 12, oldwater = true)
        # OW[t] = (tile-mean ∫ρ_w at state t, MC_W_SRC booked before it); R[k] covers t = k → k+1
        for (k, r) in enumerate(o.R)
            wi_old = o.OW[k+1][1]
            bud_old = (o.OW[k+1][1] - o.OW[k][1]) - o.OW[k+1][2]
            @test isapprox(r.rho_w / r.W, wi_old; rtol = 1.0e-13)
            @test isapprox(r.w_src / r.W, o.OW[k+1][2]; rtol = 1.0e-12, atol = 1.0e-14 * wi_old)
            @test abs(r.w_budget / r.W - bud_old) <= 1.0e-13 * wi_old
        end
    end

    @testset "2 tiles: $(geo) $(arm) closes as 1 tile does" for (geo, arm) in
            ((:xz, :mynn_sfc), (:xz, :rain_fv), (:axisym, :mynn_sfc), (:axisym, :rain))
        o1 = mec_run(tmp, "t1_$(geo)_$(arm)", geo, arm)
        o2 = mec_run(tmp, "t2_$(geo)_$(arm)", geo, arm; ntiles = 2)
        @test length(o2.mtiles) == 2
        rel(o, f, g) = maximum(abs(getproperty(r, f)) / abs(getproperty(r, g)) for r in o.R)
        for (f, g, nm) in ((:E_budget, :E, "energy"), (:w_budget, :rho_w, "water"),
                           (:rho_d_budget, :rho_d, "dry mass"))
            a = rel(o1, f, g); b = rel(o2, f, g)
            @printf("  census 2 tiles %-6s %-9s %-8s: max rel budget per step 1 tile %.2e, 2 tiles %.2e\n",
                    geo, arm, nm, a, b)
            @test b <= max(10.0 * a, 10.0 * off_bound[geo])
        end
        # the two tiles' own water budgets (what each tile line printed) are not closed: they
        # carry the exchange across the tile interface; their sum is the domain's
        @test o2.R[end].W ≈ o1.R[end].W
    end
end
