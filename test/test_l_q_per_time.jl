# test/test_l_q_per_time.jl -- the spline refit filter defined PER UNIT TIME
# (`numerics.l_q_reference_ts`, `options[:l_q_reference_ts]`; src/config_build.jl
# `l_q_per_time`, src/nesting.jl `build_nest`).
#
# The refit filter (eps_q = (l_q dx/2pi)^6) is applied once per step, so its strength per unit
# time goes as l_q^6/ts. With T_ref > 0 every filter length a patch applies is multiplied by
# (ts/T_ref)^(1/6), ts that patch's own step, so eps_q/ts is the T_ref value at any ts.
#
# What is tested: the scaling rule (every entry, zero stays zero, ts = T_ref and off unchanged);
# the config plumbing (the default 1.75 at T_ref = 1 s since the filter-defaults flip; "off"
# writes no option key and is the configured dict; refusals); the applied values at the POINT OF USE (every
# spline basis of the patch and the tile's derived vertical columns); per-direction and per-slot
# entries; per-patch steps on a nest; and short real runs: ts = T_ref bitwise the off run, the
# option at ts/2 bitwise a hand-set l_q*2^(-1/6) run at ts/2, both applying the same eps_q per
# unit time as l_q at ts.

using Test
using Printf
using Distributed
using Scythe
using Springsteel
using SparseArrays
using Scythe: JLD2

const LQT_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const LQT_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const LQT_WARM = ["physics.microphysics.ice=none", "physics.radiation.scheme=none",
                  "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false"]

# the OWB case shrunk to a 6 x 50-cell slice, `nsteps` steps of `ts`, one checkpoint at the end.
# `legacy = true` (the default here) pins the filter before the filter-defaults flip (l_q 2.0
# applied per step, `LQT_LEGACY`), the "off" reference every case below compares against;
# `extra` comes after it and overrides it. `legacy = false` is the config default.
const LQT_LEGACY = ["numerics.l_q=2.0", "numerics.l_q_reference_ts=off"]
function lqt_cfg(root; ts = 0.5, nsteps = 6, extra = String[], legacy = true)
    T = ts * nsteps
    set = ["output.dir=$root", "grid.boundaries=[0.0,48000.0]", "grid.num_cells=[6]",
           "grid.z_top=25000.0", "grid.num_cells_k=50", "timestep.ts=$ts",
           "run.integration_time=$T", "output.interval=$T", "output.restart_interval=$T"]
    return load_config(LQT_OWB; set = vcat(set, LQT_WARM, legacy ? LQT_LEGACY : String[], extra))
end

function lqt_inprocess(model)
    w = [myid()]
    patch = initialize_model(model, w)
    wait(Scythe.save_at(w[1], :patch, patch))
    ctx = Scythe.netcdf_output_context(patch, model)
    run_model(patch, model, w; ctx = ctx)
    finalize_model(patch, model; ctx = ctx, workerids = w)
    return nothing
end

# initialize the case and run its one segment; the final checkpoint's grid
function lqt_run(cfg)
    root = cfg.output.dir
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 1),))
    initialize_case!(cfg, build_model(cfg; segment = seg1))
    Scythe._run_segment(cfg, 1, ExecutionEnv(); integrate = lqt_inprocess)
    cp = Scythe.checkpoint_path(joinpath(root, "seg_01"), cfg.run.integration_time)
    return load_grid(cp), cp
end

lqt_bits(a::AbstractArray{Float64}, b::AbstractArray{Float64}) =
    size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))

# every spline basis of a grid: (direction, its l_q)
function lqt_basis_lq(grid)
    out = Tuple{Symbol,Float64}[]
    for (dir, f) in ((:i, :ibasis), (:j, :jbasis), (:k, :kbasis))
        hasproperty(grid, f) || continue
        ba = getproperty(grid, f)
        hasproperty(ba, :data) || continue          # (a NoBasisArray: no such direction)
        for b in ba.data
            b isa Springsteel.CubicBSpline.Spline1D && push!(out, (dir, b.params.l_q))
        end
    end
    return out
end

@testset "spline filter per unit time (numerics.l_q_reference_ts)" begin
    tmp = mktempdir()

    @testset "the rule: every entry x (ts/T_ref)^(1/6); 0 stays 0; ts = T_ref and off unchanged" begin
        lq = Dict("default" => 2.0, "u_k" => 1.5, "nu_nr" => 0.0, "nu_nr_k" => 3.0, "w_j" => 2.5)
        f = (0.25 / 1.0)^(1 / 6)
        s = Scythe.l_q_per_time(lq, 0.25, 1.0)
        @test keys(s) == keys(lq)
        @test all(s[k] == lq[k] * f for k in keys(lq))
        @test s["nu_nr"] === 0.0
        # eps_q per unit time is the T_ref value: (l f)^6 / ts == l^6 / T_ref
        @test all(isapprox(s[k]^6 / 0.25, lq[k]^6 / 1.0; rtol = 1e-13) for k in keys(lq))
        # ts = T_ref: the values themselves, bitwise
        s1 = Scythe.l_q_per_time(lq, 0.7, 0.7)
        @test all(reinterpret(UInt64, s1[k]) == reinterpret(UInt64, lq[k]) for k in keys(lq))
        # off: the dict itself
        @test Scythe.l_q_per_time(lq, 0.25, 0.0) === lq
        # the reader
        @test Scythe.l_q_reference_ts(Dict{Symbol,Any}()) == 0.0
        @test Scythe.l_q_reference_ts(Dict{Symbol,Any}(:l_q_reference_ts => 2)) == 2.0
        @test_throws Exception Scythe.l_q_reference_ts(Dict{Symbol,Any}(:l_q_reference_ts => -1.0))
        @test_throws Exception Scythe.l_q_reference_ts(Dict{Symbol,Any}(:l_q_reference_ts => Inf))
    end

    @testset "config: default 1.75 at 1 s; \"off\" writes no option; refusals; registry" begin
        # the filter-defaults flip: the config default is l_q 1.75 held at T_ref = 1 s
        @test Scythe.Numerics().l_q_reference_ts == 1.0 && Scythe.Numerics().l_q == 1.75
        @test Scythe.KNOWN_OPTION_KEYS[:l_q_reference_ts][1] === Float64
        @test Scythe.OWNED_OPTION_KEYS[:l_q_reference_ts] == "numerics.l_q_reference_ts"
        cdef = lqt_cfg(joinpath(tmp, "c0"); legacy = false)
        @test occursin("l_q_reference_ts = 1.0", Scythe.canonical_toml(cdef))
        mdef = build_model(cdef)
        @test mdef.options[:l_q_reference_ts] == 1.0
        @test mdef.grid_params.l_q == Scythe.l_q_per_time(Dict("default" => 1.75), 0.5, 1.0)
        # "off" (pinned by lqt_cfg) is the filter per step: no option key, the configured dict;
        # the key is always written to the canonical text (an omitted 0 would read back as 1)
        c0 = lqt_cfg(joinpath(tmp, "c0"))
        coff = lqt_cfg(joinpath(tmp, "c0"); extra = ["numerics.l_q_reference_ts=off"])
        czero = lqt_cfg(joinpath(tmp, "c0"); extra = ["numerics.l_q_reference_ts=0"])
        @test coff.numerics.l_q_reference_ts == 0.0 && czero.numerics.l_q_reference_ts == 0.0
        t0 = Scythe.canonical_toml(c0)
        @test occursin("l_q_reference_ts = 0.0", t0)
        @test Scythe.canonical_toml(coff) == t0 && Scythe.canonical_toml(czero) == t0
        p0 = joinpath(tmp, "c0.toml"); write_config(c0, p0)
        @test load_config(p0).numerics.l_q_reference_ts == 0.0
        m0 = build_model(c0)
        @test !haskey(m0.options, :l_q_reference_ts)
        @test m0.grid_params.l_q == Scythe.build_l_q(c0, collect(keys(m0.grid_params.vars)))
        @test m0.grid_params.l_q == Dict("default" => 2.0)
        con = lqt_cfg(joinpath(tmp, "c0"); extra = ["numerics.l_q_reference_ts=1.0"])
        @test occursin("l_q_reference_ts = 1.0", Scythe.canonical_toml(con))
        @test build_model(con).options[:l_q_reference_ts] == 1.0
        # written and read back
        p = joinpath(tmp, "con.toml"); write_config(con, p)
        @test load_config(p).numerics.l_q_reference_ts == 1.0
        @test_throws Exception build_model(lqt_cfg(joinpath(tmp, "c0"); extra = ["numerics.l_q_reference_ts=-1.0"]))
        @test_throws Exception build_model(lqt_cfg(joinpath(tmp, "c0"); extra = ["numerics.l_q_reference_ts=inf"]))
        # the typed key, not the escape hatch
        @test_throws Exception lqt_cfg(joinpath(tmp, "c0"); extra = ["extra.options.l_q_reference_ts=1.0"])
    end

    @testset "applied at the point of use: every basis, per direction and per slot" begin
        ts, tref = 0.25, 1.0
        f = (ts / tref)^(1 / 6)
        extra = ["numerics.l_q=2.0", "numerics.l_q_horizontal=1.75", "numerics.l_q_vertical=1.5",
                 "physics.microphysics.ice=ishmael", "physics.microphysics.rain_moments=2",
                 "numerics.l_q_slot={n_r = 3.0, n_r_k = 0.0}"]
        con = lqt_cfg(joinpath(tmp, "pu"); ts, extra = vcat(extra, ["numerics.l_q_reference_ts=$tref"]))
        cof = lqt_cfg(joinpath(tmp, "pu"); ts, extra)
        mon = build_model(con); mof = build_model(cof)
        lon = mon.grid_params.l_q; lof = mof.grid_params.l_q
        @test keys(lon) == keys(lof)
        @test all(lon[k] == lof[k] * f for k in keys(lof))
        @test lon["default"] == 1.75 * f            # the horizontal (i)
        @test lon["u_k"] == 1.5 * f                 # a vertical key
        @test lon["n_r"] == 3.0 * f                 # a per-slot horizontal entry
        @test lon["n_r_k"] === 0.0                  # a per-slot zero stays zero
        # every spline basis of the patch carries the applied value (Springsteel's
        # eps_q = (l_q dx/2pi)^6 reads it there): the off basis times f, zeros zero
        gon = createGrid(mon.grid_params); gof = createGrid(mof.grid_params)
        bon = lqt_basis_lq(gon); bof = lqt_basis_lq(gof)
        @test length(bon) == length(bof) > 0
        @test all(a[1] == b[1] && a[2] == b[2] * f for (a, b) in zip(bon, bof))
        @test any(b[2] == 0.0 for b in bon) && any(b[1] === :k && b[2] == 1.5 * f for b in bon)
        # the tile's derived vertical columns (the lid/wall flux columns the column physics
        # and the SI water slaving fit on) copy the patch's vertical basis, so they scale too
        hrm = sparse(Int64[], Int64[], Float64[], size(gon.spectral, 1), size(gon.spectral, 2))
        for (m, g) in ((mon, gon), (mof, gof))
            # (a reference file for the tile; the values are irrelevant to the bases)
            mkpath(dirname(m.ref_state_file))
            Scythe.build_reference_state(m === mon ? con : cof, g, m.grid_params; path = m.ref_state_file)
        end
        mt_on = createModelTile(gon, gon, mon, hrm); mt_of = createModelTile(gof, gof, mof, hrm)
        V = mon.grid_params.vars
        for v in ("u", "rho_d", "n_r")
            a = Scythe.wall_flux_column(mt_on, V[v]).params.l_q
            b = Scythe.wall_flux_column(mt_of, V[v]).params.l_q
            @test a == b * f
        end
        # the run log names the reference and the applied values
        line = Scythe.l_q_log_line(mon)
        @test occursin("l_q_reference_ts = 1.0", line) && occursin("applied", line) &&
              occursin("u_k=$(1.5 * f)", line)
        @test occursin("per step as configured", Scythe.l_q_log_line(mof))
    end

    @testset "nests: each patch at its own step; the base keeps the configured values" begin
        tref = 0.5
        tcf(xs...) = load_config(LQT_TC; set = ["output.dir=$(joinpath(tmp, "tc"))",
                                                 "timestep.ts_per_patch=[0.125, 0.25, 0.5]",
                                                 LQT_LEGACY..., xs...])
        non = build_model(tcf("numerics.l_q_reference_ts=$tref"))
        nof = build_model(tcf())
        @test non isa NestedModelParameters
        @test non.base.grid_params.l_q == nof.base.grid_params.l_q      # configured, unscaled
        mon, _ = Scythe.build_nest(non); mof, _ = Scythe.build_nest(nof)
        tss = [m.ts for m in mon]
        @test length(unique(tss)) > 1                                   # the steps do differ
        for (a, b) in zip(mon, mof)
            @test a.ts == b.ts
            f = (a.ts / tref)^(1 / 6)
            @test all(a.grid_params.l_q[k] == (a.ts == tref ? b.grid_params.l_q[k] :
                                                b.grid_params.l_q[k] * f) for k in keys(b.grid_params.l_q))
        end
        # the patch at T_ref applies the configured values exactly; build_nest is idempotent
        i0 = findfirst(==(tref), tss)
        @test i0 !== nothing && mon[i0].grid_params.l_q == nof.base.grid_params.l_q
        mon2, _ = Scythe.build_nest(non)
        @test all(a.grid_params.l_q == b.grid_params.l_q for (a, b) in zip(mon, mon2))
        # off: every patch the base's dict, as before the key
        @test all(m.grid_params.l_q == nof.base.grid_params.l_q for m in mof)
    end

    @testset "short runs: ts = T_ref == off; the option at ts/2 == a hand-set l_q*2^(-1/6) run" begin
        ts = 0.5
        # the reference run (off, l_q 2.0 at ts/2) and the option with T_ref = ts/2: bitwise
        g0, _ = lqt_run(lqt_cfg(joinpath(tmp, "r0"); ts = ts / 2, nsteps = 6))
        g1, _ = lqt_run(lqt_cfg(joinpath(tmp, "r1"); ts = ts / 2, nsteps = 6,
                                extra = ["numerics.l_q_reference_ts=$(ts / 2)"]))
        @test lqt_bits(g0.spectral, g1.spectral) && lqt_bits(g0.physical, g1.physical)
        # T_ref = ts at a step of ts/2, against the same model with l_q set by hand to
        # 2.0 * (1/2)^(1/6): bitwise (the option only sets the grid's filter lengths)
        lh = 2.0 * (0.5)^(1 / 6)
        g2, _ = lqt_run(lqt_cfg(joinpath(tmp, "r2"); ts = ts / 2, nsteps = 6,
                                extra = ["numerics.l_q_reference_ts=$ts"]))
        g3, _ = lqt_run(lqt_cfg(joinpath(tmp, "r3"); ts = ts / 2, nsteps = 6,
                                extra = ["numerics.l_q=$lh"]))
        @test lqt_bits(g2.spectral, g3.spectral) && lqt_bits(g2.physical, g3.physical)
        # and it is a different run from the unscaled one (the filter did change)
        @test !lqt_bits(g0.physical, g2.physical)
        # the same eps_q per unit time as l_q = 2 at ts: read off the bases the runs used
        cts = build_model(lqt_cfg(joinpath(tmp, "r4"); ts = ts))
        con = build_model(lqt_cfg(joinpath(tmp, "r2"); ts = ts / 2, extra = ["numerics.l_q_reference_ts=$ts"]))
        eps(b) = ((b.params.l_q * b.params.DX) / (2pi))^6
        ka = first(createGrid(cts.grid_params).kbasis.data)
        kb = first(createGrid(con.grid_params).kbasis.data)
        @test isapprox(eps(kb) / (ts / 2), eps(ka) / ts; rtol = 1e-13)
        @printf("  eps_q/ts (vertical, cell %.0f m): %.6e at ts = %.2f s (l_q 2), %.6e at ts = %.2f s (l_q %.6f)\n",
                ka.params.DX, eps(ka) / ts, ts, eps(kb) / (ts / 2), ts / 2, kb.params.l_q)
    end
end
