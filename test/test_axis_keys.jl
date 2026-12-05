# test_axis_keys.jl -- the cylinder axis keys of Springsteel 1.4.0, OPT-IN in the model
# (`numerics.wavenumber_cut`, `numerics.axis_regularity`; src/mc_geometry.jl).
#
# Ring i of the RLR cylinder carries the azimuthal wavenumbers k ≤ min(max_wavenumber, i), each
# with its own radial spline fit.
#   wavenumber_cut = :ring_zeros   wavenumber k's spline vanishes at the rings that cannot carry
#       it, so the ring-summed radial flux divergence nearly telescopes: at the model's mubar = 3
#       the per-step dry-mass residual drops (measured below, 28x on this fixture; 35-70x on the
#       cloud-free probe of reference/session_2026-11_psd_aerosol/axis_wavenumbers/scythe_rlr/),
#       but it is NOT conserved -- the Gauss-3 quadrature defect remains (exact only at mubar 4).
#   axis_regularity = true   the regularity table at r = 0 per wavenumber: :vector for u, v
#       (the polar wind components), :scalar for every other slot, w included.
# Off (the default) every grid is bitwise the one built before the keys existed: the full suite's
# stored checksums are that proof. Here: the config surface and its refusals, the plumbing
# (nests: patch 1 only; tiles; restart refusal in test_bitwise_restart.jl, which also runs the
# bitwise restart with the keys on), and what each key buys, with thresholds from measured values.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")

const AK_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const AK_RLR = ["run.equation_set=moist_compressible_RLR", "grid.geometry=RLR",
                "grid.boundaries=[0.0,24000.0]", "grid.num_cells=[6]",
                "grid.z_top=10000.0", "grid.num_cells_k=10",
                "physics.microphysics.ice=none", "physics.radiation.scheme=none",
                "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false"]

ak_errmsg(f) = try
    f(); ""
catch e
    sprint(showerror, e)
end

ak_cfg(root, extra...) = load_config(AK_OWB; set = vcat(["output.dir=$root"], AK_RLR, collect(extra)))

# the GridParameters keywords of the two keys on the fixture's slots
function ak_kw(model_opts; cut = false, reg = false)
    names = Scythe.mc_var_names(model_opts; cyl = true)
    kw = Dict{Symbol,Any}()
    cut && (kw[:wavenumber_cut] = Scythe.wavenumber_cut_table(:ring_zeros))
    reg && (kw[:axis_regularity] = Scythe.axis_regularity_table(names))
    return (; kw...)
end
# the option set of `fvm_model(...; fv = false, condensation = false, precipitation = false)`
const AK_OPTS = Dict{Symbol,Any}(:semiimplicit => true, :precipitation => false,
    :vertical_mixing => false, :condensate_transform => :none, :rain_transform => :none,
    :condensation => false)

ak_model(tmp, tag; cut = false, reg = false, nwave = 3) =
    fvm_model(tmp, tag; fv = false, condensation = false, precipitation = false, rlr = true,
              nwave = nwave, gpkw = ak_kw(AK_OPTS; cut, reg))

# the cylindrical quadrature weight of every RLR mish point (test_rlr_mass_conservation.jl)
function ak_weights(patch, pts)
    gp = patch.params
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    _, qwi = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    rm = isb.mishPoints
    W = zeros(size(pts, 1))
    for g in eachindex(W)
        i = findfirst(==(pts[g, 1]), rm)
        k = mod1(g, gp.kDim)
        W[g] = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * pts[g, 1] *
               (2π / (4 + 4 * (i + gp.patchOffsetL))) *
               qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
    end
    return W
end

# One tile, the model loop (test_rlr_mass_conservation.jl `rmc_run`): per step the change of the
# dry mass across the dynamics plus the refit, / the reference mass; and the final state.
function ak_run(model, patch, pts, nsteps)
    V = model.grid_params.vars
    W = ak_weights(patch, pts)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    step = zeros(nsteps)
    M() = sum(W .* view(mt.tile.physical, :, V["rho_d"], 1))
    m0 = 0.0
    for t in 1:(nsteps + 1)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        t > 1 && (step[t-1] = M() - m0)
        t == nsteps + 1 && break
        m0 = M()
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    rdbar = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 1))
    kDim = model.grid_params.kDim
    Md = sum(W .* [rdbar[mod1(g, kDim)] for g in eachindex(W)])
    return (; step = step ./ Md, phys = copy(mt.tile.physical))
end

@testset "cylinder axis keys (opt-in)" begin
    tmp = mktempdir()

    @testset "config surface: defaults off, written only when set, typed" begin
        @test Scythe.Numerics().wavenumber_cut === :none
        @test Scythe.Numerics().axis_regularity === false
        @test Scythe.WAVENUMBER_CUT_MODES == (:none, :ring_zeros)
        off = ak_cfg(tmp)
        txt = Scythe.canonical_toml(off)
        @test !occursin("wavenumber_cut", txt) && !occursin("axis_regularity", txt)
        on = ak_cfg(tmp, "numerics.wavenumber_cut=ring_zeros", "numerics.axis_regularity=true")
        @test on.numerics.wavenumber_cut === :ring_zeros && on.numerics.axis_regularity
        txt = Scythe.canonical_toml(on)
        @test occursin("wavenumber_cut = \"ring_zeros\"", txt) && occursin("axis_regularity = true", txt)
        @test Scythe.config_hash(on) != Scythe.config_hash(off)
        p = write_config(on, joinpath(tmp, "on.toml"))
        @test load_config(p) == on
        @test occursin("ring_zeros", ak_errmsg(() -> ak_cfg(tmp, "numerics.wavenumber_cut=ring")))
    end

    @testset "config -> grid parameters: u, v :vector, every other slot :scalar" begin
        m0 = build_model(ak_cfg(tmp))
        @test isempty(m0.grid_params.wavenumber_cut) && isempty(m0.grid_params.axis_regularity)
        @test !Scythe.axis_keys_active(m0.grid_params)
        m = build_model(ak_cfg(tmp, "numerics.wavenumber_cut=ring_zeros", "numerics.axis_regularity=true"))
        gp = m.grid_params
        @test gp.wavenumber_cut == Dict("default" => :ring_zeros)
        @test Set(keys(gp.axis_regularity)) == Set(keys(gp.vars))
        @test gp.axis_regularity["u"] === :vector && gp.axis_regularity["v"] === :vector
        @test gp.axis_regularity["w"] === :scalar
        @test all(gp.axis_regularity[v] === :scalar for v in keys(gp.vars) if !(v in ("u", "v")))
        # the two switches are independent
        mc = build_model(ak_cfg(tmp, "numerics.wavenumber_cut=ring_zeros"))
        @test isempty(mc.grid_params.axis_regularity) && !isempty(mc.grid_params.wavenumber_cut)
        mr = build_model(ak_cfg(tmp, "numerics.axis_regularity=true"))
        @test !isempty(mr.grid_params.axis_regularity) && isempty(mr.grid_params.wavenumber_cut)
        # the grid builds, and its tiles carry the treatment
        g = createGrid(gp)
        @test all(Scythe.axis_treatment(t.params) == Scythe.axis_treatment(gp) for t in calcTileSizes(g, 2))
        # every other slot keeps today's axis BC in wavenumber 0: the m = 0 splines are unchanged
        g0 = createGrid(m0.grid_params)
        @test all(g.ibasis.data[1, v].params.BCL == g0.ibasis.data[1, v].params.BCL for v in values(gp.vars))
    end

    @testset "refusals" begin
        # not a Fourier cylinder: the XZ slice and the axisymmetric set
        for set in (["output.dir=$tmp"],
                    ["output.dir=$tmp", "run.equation_set=moist_compressible_axisym"])
            for key in ("numerics.wavenumber_cut=ring_zeros", "numerics.axis_regularity=true")
                msg = ak_errmsg(() -> build_model(load_config(AK_OWB; set = vcat(set, [key]))))
                @test occursin(split(key, "=")[1], msg) && occursin("RLR", msg)
            end
        end
        # axis_regularity replaces the axis BC: an inner override would be ignored
        msg = ak_errmsg(() -> build_model(ak_cfg(tmp, "numerics.axis_regularity=true",
                                                 "boundary_conditions.override.w.inner=dirichlet")))
        @test occursin("override", msg) && occursin("w", msg)
        # the RLR exact solve is built on the shared radial spline
        msg = ak_errmsg(() -> build_model(ak_cfg(tmp, "numerics.wavenumber_cut=ring_zeros",
                                                 "numerics.exact_si=true", "numerics.state_dependent_si=false")))
        @test occursin("exact_si", msg)
        m = build_model(ak_cfg(tmp, "numerics.axis_regularity=true"))
        o = merge(m.options, Dict{Symbol,Any}(:exact_si => true, :xsi_rlr_experimental => true,
                                              :state_dependent_si => false))
        mx = ModelParameters(ts = m.ts, integration_time = m.integration_time,
            output_interval = m.output_interval, equation_set = m.equation_set,
            initial_conditions = m.initial_conditions, output_dir = m.output_dir,
            ref_state_file = m.ref_state_file, grid_params = m.grid_params,
            physical_params = m.physical_params, options = o)
        @test occursin("axis keys", ak_errmsg(() -> Scythe.validate_exact_si_options(mx)))
    end

    @testset "nests: patch 1 only; ring_zeros preflight at an interface" begin
        # config: a fine axis patch (child, R3X right edge) under the ragged truncation every
        # config RLR run carries -> refused by the preflight, with the model's names
        nest2 = ["grid.boundaries=[0.0,12000.0,24000.0]", "grid.num_cells=[4,2]",
                 "timestep.ts_per_patch=[0.5,0.5]"]
        msg = ak_errmsg(() -> build_model(ak_cfg(tmp, nest2..., "numerics.wavenumber_cut=ring_zeros")))
        @test occursin("nest interface", msg) && occursin("max_wavenumber", msg) &&
              occursin("numerics.wavenumber_cut", msg)
        # axis_regularity has no interface constraint: patch 1 takes it, patch 2 does not
        nest = build_model(ak_cfg(tmp, nest2..., "numerics.axis_regularity=true"))
        models, _ = build_nest(nest)
        @test Scythe.axis_keys_active(models[1].grid_params)
        @test !Scythe.axis_keys_active(models[2].grid_params)
        @test all(createGrid(mi.grid_params) isa Springsteel.SpringsteelGrid for mi in models)

        # Julia surface, capped max_wavenumber K = 3: both keys on patch 1, which builds
        m, _, _, _ = ak_model(tmp, "nest3"; cut = true, reg = true, nwave = 3)
        mk(K) = (gp = m.grid_params;
                 ModelParameters(ts = m.ts, integration_time = m.integration_time,
                     output_interval = m.output_interval, equation_set = m.equation_set,
                     initial_conditions = m.initial_conditions, output_dir = m.output_dir,
                     ref_state_file = m.ref_state_file,
                     grid_params = SpringsteelGridParameters(; (f => (f === :max_wavenumber ?
                         Dict(v => K for v in keys(gp.vars)) : getfield(gp, f))
                         for f in fieldnames(SpringsteelGridParameters))...),
                     physical_params = m.physical_params, options = m.options))
        nestp(mm) = NestedModelParameters(boundaries = [0.0, 12.0e3, FVM_SPAN], num_cells = [8, 4],
                                          ts = [0.5, 0.5], workers_per_patch = [1, 1], base = mm)
        models, topo = build_nest(nestp(m))
        @test (topo.interfaces[1].parent, topo.interfaces[1].child) == (2, 1)
        @test models[1].grid_params.wavenumber_cut == Dict("default" => :ring_zeros)
        @test models[1].grid_params.axis_regularity == m.grid_params.axis_regularity
        @test isempty(models[2].grid_params.wavenumber_cut) && isempty(models[2].grid_params.axis_regularity)
        p1 = createGrid(models[1].grid_params); p2 = createGrid(models[2].grid_params)
        @test all(Scythe.axis_treatment(t.params) == Scythe.axis_treatment(p1.params)
                  for t in calcTileSizes(p1, 2))
        # the preflight is Springsteel's rule exactly: 8 cells at mubar 3 take K ≤ 16
        @test createGrid(build_nest(nestp(mk(16)))[1][1].grid_params) isa Springsteel.SpringsteelGrid
        msg = ak_errmsg(() -> build_nest(nestp(mk(17))))
        @test occursin("nest interface", msg) && occursin("16", msg)
        # ...and Springsteel itself refuses K = 17 on that patch (bypassing the preflight)
        gp17 = models[1].grid_params
        gp17 = SpringsteelGridParameters(; (f => (f === :max_wavenumber ?
            Dict(v => 17 for v in keys(gp17.vars)) : getfield(gp17, f))
            for f in fieldnames(SpringsteelGridParameters))...)
        @test_throws ArgumentError createGrid(gp17)
        @test occursin("nest interface", ak_errmsg(() -> build_nest(nestp(mk(-1)))))

        # smoke: the keyed axis patch steps (standalone, its interface payload left at zero)
        pts1 = Scythe.getGridpoints(p1)
        z = pts1[1:models[1].grid_params.kDim, end]
        col = VTF.vt_column(z, z -> 0.7)
        fvm_seed!(p1, pts1, models[1], col; rlr = true)
        r = ak_run(models[1], p1, pts1, 4)
        @test all(isfinite, r.phys) && all(isfinite, r.step)
    end

    @testset "ring_zeros cuts the RLR per-step dry-mass residual (mubar 3: reduced, not exact)" begin
        res = Dict{Tuple{Bool,Bool},Vector{Float64}}()
        for (cut, reg) in ((false, false), (true, false), (true, true))
            model, patch, pts, col = ak_model(tmp, "mass_$(cut)_$(reg)"; cut, reg)
            fvm_seed!(patch, pts, model, col; rlr = true)
            res[(cut, reg)] = abs.(ak_run(model, patch, pts, 10).step)
        end
        off = maximum(res[(false, false)]); cut = maximum(res[(true, false)])
        both = maximum(res[(true, true)])
        @printf("  RLR dry-mass residual per step (max of 10, of the total): off %.2e, ring_zeros %.2e (%.0fx), + axis_regularity %.2e\n",
                off, cut, off / cut, both)
        # measured 2026-12-05: off 1.59e-11, ring_zeros 5.61e-13 (28x), both 1.33e-13
        @test off > 5.0e-12                  # the defect is there to cut
        @test cut < 1.0e-12
        @test off / cut > 15.0
        @test both < 3.0e-13
        @test cut > 1.0e-15                  # mubar 3: not conservation
    end

    @testset "axis_regularity: a uniform flow across the axis" begin
        U = 5.0
        err = Dict{Bool,Float64}()
        for reg in (false, true)
            model, _, _, _ = ak_model(tmp, "uniform_$(reg)"; reg)
            # an open outer edge for the winds (the fixture's wall holds u there, which no
            # uniform flow satisfies); the axis is what is tested
            gp = model.grid_params
            bcr = merge(gp.BCR, Dict{String,Any}("u" => NaturalBC(), "v" => NaturalBC()))
            patch = createGrid(SpringsteelGridParameters(; (f => (f === :BCR ? bcr : getfield(gp, f))
                                                              for f in fieldnames(SpringsteelGridParameters))...))
            pts = Scythe.getGridpoints(patch)
            V = gp.vars
            patch.physical .= 0.0
            for g in 1:size(patch.physical, 1)
                λ = pts[g, 2]
                patch.physical[g, V["u"], 1] = U * cos(λ)          # u_r of (U, 0)
                patch.physical[g, V["v"], 1] = -U * sin(λ)         # u_λ
            end
            want = copy(patch.physical[:, :, 1])
            spectralTransform!(patch); gridTransform!(patch)
            err[reg] = maximum(abs, patch.physical[:, [V["u"], V["v"]], 1] .- want[:, [V["u"], V["v"]]]) / U
        end
        @printf("  uniform cross-axis flow, max|error|/U: Dirichlet u, v %.2e; axis_regularity %.2e\n",
                err[false], err[true])
        # measured 2026-12-05: 0.72 (Dirichlet u, v at every wavenumber) vs 2.3e-15
        @test err[false] > 0.1
        @test err[true] < 1.0e-12
    end

    @testset "an exactly wavenumber-0 state: keys on = keys off to rounding" begin
        phys = Dict{Bool,Matrix{Float64}}()
        for on in (false, true)
            model, patch, pts, col = ak_model(tmp, "wn0_$(on)"; cut = on, reg = on)
            fvm_seed!(patch, pts, model, col; rlr = true, azm = λ -> 1.0)
            V = model.grid_params.vars
            for g in 1:size(patch.physical, 1)      # the seed's v carries a wavenumber 1
                x = pts[g, 1]; z = pts[g, end]
                patch.physical[g, V["v"], 1] = 2.0 * sin(pi * x / FVM_SPAN) * cos(pi * z / FVM_ZTOP)
            end
            spectralTransform!(patch); gridTransform!(patch)
            phys[on] = ak_run(model, patch, pts, 10).phys[:, :, 1]
        end
        d = maximum(abs, phys[true] .- phys[false]) / maximum(abs, phys[false])
        @printf("  wavenumber-0 state after 10 steps, keys on vs off: max|diff| %.2e of max|f| (%s)\n",
                d, phys[true] == phys[false] ? "bitwise" : "not bitwise")
        # measured 2026-12-05: 1.0e-14 (the k ≥ 1 amplitudes of an axisymmetric ring are
        # rounding, which the two fits treat differently)
        @test d < 1.0e-12
    end
end
