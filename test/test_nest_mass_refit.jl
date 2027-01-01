# test/test_nest_mass_refit.jl -- the opt-in mass-constrained refit of nested patches
# (options[:nest_mass_refit], numerics.nest_mass_refit; src/nest_mass_refit.jl).
#
# The per-step l_q-filtered refit conserves a patch's integral only when its BCs admit the
# constant. In a nest the parent's refit moves mass between its nominal area and the collar the
# child overwrites, and the child's R3X pin changes its integral by the trio mismatch
# (reference/session_2026-11_psd_aerosol/nest_interface_stage0/rootcause/RESULTS.txt). The
# constraint holds each refit to the integral of the patch's own end state (a child: its whole
# patch; a parent: its nominal area), per slot and vertical block, by a B-space correction along a
# fixed direction (:patch the fit-metric representer of the mass functional, :local one direction
# per interface confined to the coefficients next to it). :profile holds the same per-patch
# target summed over the vertical blocks, with ONE multiplier per slot per patch along the
# reference profile (B_z += theta w_z I_nom, w_z the k-load of the slot's reference column).
#
#   A. the algebra, in process: the solve-free functionals equal Springsteel's SA; the corrected
#      refit meets the target to rounding (both forms); :local moves only its zone; :off leaves
#      the state bit for bit; the collar share is the vertical load spectralTransform forms;
#      zero allocations.
#   B. a 2-patch Cartesian R nest AT REST (LinearAdvection1D, c = K = 0, l_q = 2 filter on): the
#      whole-nest integral drifts 1e-10..1e-8 per step with the constraint off and stays at
#      rounding with either form -- 1 worker per patch, a tiled parent (2 workers), a subcycled
#      child.
#   C. the moist-compressible axisymmetric 2-patch nest (tc_axisym shrunk, sources off): per-step
#      whole-nest budget of rho_d and E_t, the trace read-only under :off, the DEFAULT (no key)
#      = :off bit for bit and = development before the option, the run mode recorded in the
#      NetCDF attributes and checkpoints, and a restart with the option on keeps the nest
#      integral continuous (nested restarts are warm in the model itself, so bit-for-bit restart
#      is not available there).
#   The default (2026-12-11): off on every run; patch, local and profile by name.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using SharedArrays

const NMR_CB = Springsteel.CubicBSpline

# ── A. algebra ── (the R nest is Cartesian: LinearAdvection1D refuses the radial fit weight;
# the in-process algebra below re-builds its grids with the radial weight, and part C runs the
# radially weighted axisymmetric nest)

# A 2-patch R nest (child [0, 40 km] 5 km cells, parent [40, 120 km] 10 km cells; the
# parent carries a one-cell collar into the child), built through build_nest.
function nmr_r_nest(tmp; mode = :off, trace = 0, wpp = [1, 1], ts = [1.0, 1.0], nsteps = 40,
                    c0 = 0.0)
    T = nsteps * maximum(ts)
    base = ModelParameters(
        ts = maximum(ts), integration_time = T, output_interval = T,
        equation_set = "LinearAdvection1D",
        initial_conditions = joinpath(tmp, "adv_ics.csv"),
        output_dir = joinpath(tmp, "out"),
        grid_params = GridParameters(geometry = "R", num_cells = 10, iMin = 0.0, iMax = 10.0,
                                     BCL = Dict("u" => NeumannBC()), BCR = Dict("u" => NeumannBC()),
                                     vars = Dict("u" => 1)),
        physical_params = Dict(:c_0 => c0, :K => 0.0),
        options = Dict{Symbol,Any}(:nest_mass_refit => mode, :nest_mass_trace => trace,
                                   :nest_mass_refit_vars => ["u"]))
    return NestedModelParameters(boundaries = [0.0, 40.0e3, 120.0e3], num_cells = [8, 8],
                                 ts = ts, workers_per_patch = wpp, base = base)
end

nmr_field(x) = 1.0 + 0.3 * exp(-((x - 40.0e3) / 15.0e3)^2) + 0.1 * cos(2pi * x / 33.0e3)

# patch spline objects and interface sides for the in-process algebra
function nmr_inprocess(models)
    radial(gp) = SpringsteelGridParameters(; (f => (f === :i_weight ? :radial : getfield(gp, f))
                                              for f in fieldnames(SpringsteelGridParameters))...)
    child = createGrid(radial(models[1].grid_params))
    parent = createGrid(radial(models[2].grid_params))
    # child: R3X right side; parent: collar = its first cell (mish columns 1:3)
    sides_c = [Scythe.NMRSide(:pin, :right, 40.0e3, Int[])]
    sides_p = [Scythe.NMRSide(:collar, :left, 40.0e3, collect(1:3))]
    return child, parent, sides_c, sides_p
end

function nmr_load(grid)
    x = vec(getGridpoints(grid))
    grid.physical[:, 1, 1] .= nmr_field.(x)
    sp = grid.ibasis.data[1, 1]
    return NMR_CB.SBtransform(sp.params, grid.physical[:, 1, 1])
end

# The shipped axisymmetric TC shrunk to a 2-patch nest (child [0, 40 km] 8 cells, parent
# [40, 80 km] 4 cells, 10 k-cells to 15 km); part C runs it, part A builds its patch grids.
const NMR_TC_SRC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
# Full vapor refit (the case ships "limited"): the stored pins below are the full refit's.
nmr_tiny(root, T, seg; extra = String[], cells = "[8,4]", bounds = "[0.0,40.0e3,80.0e3]") =
    load_config(NMR_TC_SRC; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$seg",
        "output.interval=$(T / 2)", "output.restart_interval=$(T / 2)",
        "grid.boundaries=$(bounds)", "grid.num_cells=$(cells)",
        "grid.z_top=15000.0", "grid.num_cells_k=10",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3",
        "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=spline", "timestep.ts=0.5",
        "numerics.vapor_refit=full"], extra))

# Part C final-state pins of :patch and :local (per patch (sum, sum |.|) of the spectral state),
# measured on eb397e2 before :profile was added (2026-12-12; the same script gave the :off legacy
# pin below exactly).
# JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
# version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
const NMR_PIN_PATCH = [(-1.8716260623571728e15, 2.031596378375596e15), (-3.48395960018618e14, 8.398459382663028e14)]
const NMR_PIN_LOCAL = [(-1.871626942149227e15, 2.0315972604392408e15), (-3.483564722232986e14, 8.395981923662462e14)]

# The value field of slot v of an RiRk patch from a B (the refit's own arithmetic: i-leg SA with
# the patch's ahat (or none) and SI per k-block, then the k-leg SA/SI per column), kD x iD.
function nmr_rirk_field(grid, v, B::AbstractVector; ahat::Bool = true)
    data = grid.ibasis.data
    nz = size(data, 1); bI = length(data[1, v].b)
    iD = length(data[1, v].mishPoints)
    buf = zeros(iD, nz)
    for z in 1:nz
        sp = data[z, v]
        Bz = Vector{Float64}(B[((z - 1) * bI + 1):(z * bI)])
        a = ahat ? NMR_CB.SAtransform(sp, Bz) : NMR_CB.SAtransform(sp, Bz, zeros(bI))
        buf[:, z] .= NMR_CB.SItransform(sp.params, a)
    end
    kcol = grid.kbasis.data[v]
    kD = length(kcol.mishPoints)
    out = zeros(kD, iD)
    for i in 1:iD
        out[:, i] .= NMR_CB.SItransform(kcol.params, NMR_CB.SAtransform(kcol, buf[i, :]))
    end
    return out
end

# |cos| between the dominant vertical (left singular) vectors of two kD x iD fields, and the
# rank-one residual sigma_2/sigma_1 of the first
function nmr_zshape(F)
    S = svd(F)
    return S.U[:, 1], S.S[2] / S.S[1]
end

@testset "nest mass-constrained refit" begin

@testset "A. algebra (in process)" begin
    tmp = mktempdir()
    models, topo = build_nest(nmr_r_nest(tmp))
    child, parent, sides_c, sides_p = nmr_inprocess(models)
    W(g) = vec(sum(g.ibasis.data[1, 1]._sb_matrix; dims = 1))     # i-quadrature weights
    for (grid, model, sides, ahat) in ((child, models[1], sides_c, [0.0, 0.0, 0.0, 1.31, 0.97, 1.12]),
                                       (parent, models[2], sides_p, Float64[]))
        sp = grid.ibasis.data[1, 1]
        bI = length(sp.b)
        if !isempty(ahat)
            sp.ahat[end-2:end] .= ahat[4:6]      # a pinned trio (the parent's, roughly)
        end
        B0 = nmr_load(grid)
        x = vec(getGridpoints(grid))
        col = isempty(sides[1].cols) ? 0.0 : sum(W(grid)[sides[1].cols] .* grid.physical[sides[1].cols, 1, 1])
        Inom = NMR_CB.SBtransform(sp.params, Float64.([!(i in sides[1].cols) for i in eachindex(x)]))
        target = sum(B0) - col
        a0 = NMR_CB.SAtransform(sp, B0)
        Bmode = Dict{Symbol,Vector{Float64}}()
        for mode in (:off, :patch, :local, :profile)
            nmr = Scythe.nest_mass_refit_build(grid, model, sides; mode = mode)
            nmr.colshare[1, 1, 1] = col
            Bm = reshape(copy(B0), :, 1)
            Scythe.nest_mass_refit!(nmr, Bm, grid, 1)
            B = vec(Bm)
            Bmode[mode] = copy(B)
            # the solve-free unconstrained integral and the target
            @test isapprox(nmr.err[1, 1] + nmr.target[1, 1], dot(Inom, a0); rtol = 1e-13)
            @test nmr.target[1, 1] ≈ target rtol = 1e-14
            a = NMR_CB.SAtransform(sp, B)
            if mode === :off
                @test B == B0                            # bit for bit
                @test abs(dot(Inom, a0) - target) > 1e-9 * abs(target)   # the defect exists
            else
                @test abs(dot(Inom, a) - target) <= 5e-15 * abs(target)
            end
            if mode === :local
                Z = Scythe.nest_mass_local_zone(sp.params.num_cells, sides[1].side, sides[1].kind)
                da = a .- a0
                outside = setdiff(1:bI, Z)
                @test maximum(abs, da[outside]) <= 1e-13 * maximum(abs, a0)     # rounding
                @test maximum(abs, da[Z]) > 1e-6 * maximum(abs, a0)
                @test length(Z) == Scythe.NEST_MASS_LOCAL_COEFFS
            end
            if mode === :patch
                # the correction is the minimum-norm one: a multiple of SA(I_nom, 0)
                g = NMR_CB.SAtransform(sp, Inom, zeros(bI))
                da = a .- a0
                @test norm(da .- (dot(da, g) / dot(g, g)) .* g) <= 1e-10 * norm(da)
            end
            # zero allocations per step (SharedArray, as in the model)
            S = SharedArray{Float64}(length(B0), 1); S[:, 1] .= B0
            Scythe.nest_mass_refit!(nmr, S, grid, 2)
            @test (@allocated Scythe.nest_mass_refit!(nmr, S, grid, 3)) == 0
        end
        # R has one vertical block: one multiplier per patch IS one per block, and the
        # reference-profile weight of the single block is 1, so :profile is :patch bit for bit
        @test Bmode[:profile] == Bmode[:patch]
    end

    @testset "collar share = the vertical load spectralTransform forms (RiRk)" begin
        gp = Springsteel.compute_derived_params(SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 60.0e3, num_cells = 6,
                                       kMin = 0.0, kMax = 10.0e3, num_cells_k = 5,
                                       vars = Dict("rho_d" => 1, "E_t" => 2), i_weight = :radial,
                                       BCL = Dict("default" => NeumannBC()), BCR = Dict("default" => NaturalBC()),
                                       BCB = Dict("default" => NaturalBC()), BCT = Dict("default" => NaturalBC())))
        g = createGrid(gp)
        pts = getGridpoints(g)
        kD = gp.kDim
        for v in 1:2
            g.physical[:, v, 1] .= [1.0 + 0.1v * sin(p[1] / 7.0e3) * cos(p[2] / 3.0e3) for p in eachrow(pts)]
        end
        cols = [1, 2, 3]
        w = vec(sum(g.ibasis.data[1, 1]._sb_matrix; dims = 1))
        out = zeros(gp.b_kDim, 2)
        Scythe.nest_collar_share!(out, g, [1, 2], cols, w[cols])
        @test (@allocated Scythe.nest_collar_share!(out, g, [1, 2], cols, w[cols])) <= 160  # the w[cols] copy only
        fill!(out, 0.0)
        wc = w[cols]; sl = [1, 2]
        Scythe.nest_collar_share!(out, g, sl, cols, wc)
        @test (@allocated Scythe.nest_collar_share!(out, g, sl, cols, wc)) == 0
        fill!(out, 0.0); Scythe.nest_collar_share!(out, g, sl, cols, wc)
        # reference: the B of the field zeroed outside the collar columns, summed over the i-leg
        h = createGrid(gp)
        h.physical .= 0.0
        for c in cols, v in 1:2
            h.physical[((c - 1) * kD + 1):(c * kD), v, 1] .= g.physical[((c - 1) * kD + 1):(c * kD), v, 1]
        end
        spectralTransform!(h)
        bI = gp.b_iDim
        for v in 1:2, z in 1:gp.b_kDim
            @test out[z, v] ≈ sum(h.spectral[((z - 1) * bI + 1):(z * bI), v]) rtol = 1e-13 atol = 1e-12 * maximum(abs, out)
        end
    end

    # :profile on the axisymmetric RiRk patches: the per-patch target is :patch's, summed over
    # the vertical blocks, and the correction is ONE multiplier per slot per patch along the
    # slot's reference profile (B_z += theta w_z I_nom): it closes the patch's nominal 2-D
    # integral to rounding, the B increment is separable with the reference's k-load as its
    # vertical factor, and the realized correction field is the reference column times one
    # horizontal shape -- no vertical bands, where :patch's per-block multipliers alternate.
    @testset "profile (RiRk): one multiplier per slot, shaped like the reference profile" begin
        models = first(build_nest(build_model(nmr_tiny(tmp, 8.0, 0.0; extra = ["numerics.nest_mass_refit=profile"]))))
        @test models[1].options[:nest_mass_refit] === :profile
        child = createGrid(models[1].grid_params)
        parent = createGrid(models[2].grid_params)
        gpp = models[2].grid_params
        dxp = (gpp.iMax - gpp.iMin) / gpp.num_cells
        xp = unique(getGridpoints(parent)[:, 1])
        colp = findall(<(gpp.iMin + dxp), xp)
        @test !isempty(colp)
        sides_c = [Scythe.NMRSide(:pin, :right, models[1].grid_params.iMax, Int[])]
        sides_p = [Scythe.NMRSide(:collar, :left, gpp.iMin + dxp, colp)]
        for (grid, model, sides) in ((child, models[1], sides_c), (parent, models[2], sides_p))
            gp = model.grid_params
            vd, vE = gp.vars["rho_d"], gp.vars["E_t"]
            kD = gp.kDim; iD = length(grid.ibasis.data[1, vd].mishPoints)
            zk = grid.kbasis.data[vd].mishPoints
            refprof = Dict("rho_d" => 1.1 .* exp.(-zk ./ 9.0e3), "E_t" => 2.5e5 .* exp.(-zk ./ 7.0e3))
            pts = getGridpoints(grid)
            # perturbation-like values whose structure at the interface alternates in z (the
            # per-block errors then alternate in sign, as the TC's do)
            for (v, amp) in ((vd, 1.0e-3), (vE, 1.0e2))
                grid.physical[:, v, 1] .= [amp * (exp(-((p[1] - 40.0e3) / 15.0e3)^2) * sin(2pi * p[2] / 6.0e3) +
                                                  0.05 * cos(2pi * p[1] / 33.0e3)) for p in eachrow(pts)]
            end
            spectralTransform!(grid)
            B0 = copy(grid.spectral)
            nz = size(grid.ibasis.data, 1); bI = length(grid.ibasis.data[1, vd].b)
            if isempty(sides[1].cols)          # a child: a pinned trio on the right (the parent's, roughly)
                for z in 1:nz, v in (vd, vE)
                    grid.ibasis.data[z, v].ahat[end-2:end] .= (v == vd ? 1.0e-3 : 1.0e2) .* [0.031, 0.027, 0.012]
                end
            end
            W = vec(sum(grid.ibasis.data[1, vd]._sb_matrix; dims = 1))
            res = Dict{Symbol,Any}()
            for mode in (:patch, :profile)
                nmr = Scythe.nest_mass_refit_build(grid, model, sides; mode = mode, refprof = refprof)
                @test nmr.names == ["rho_d", "E_t"]
                isempty(sides[1].cols) || Scythe.nest_collar_share!(view(nmr.colshare, :, :, 1), grid, nmr.slots, sides[1].cols, W[sides[1].cols])
                Bm = copy(B0)
                Scythe.nest_mass_refit!(nmr, Bm, grid, 1)
                # the step's target and multipliers (the calls below recompute them on other states)
                res[mode] = (B = Bm, nmr = nmr, target = copy(nmr.target), lam = copy(nmr.lam))
                if mode === :profile
                    S = SharedArray{Float64}(size(B0)...); S .= B0
                    Scythe.nest_mass_refit!(nmr, S, grid, 2)
                    @test (@allocated Scythe.nest_mass_refit!(nmr, S, grid, 3)) == 0
                end
            end
            for (si, v) in enumerate((vd, vE))
                nmr = res[:profile].nmr
                Inom = view(nmr.D, :, 1, 1, si)
                # the patch's nominal integral of the corrected refit, per block, by the real SA
                Ia(B) = [dot(Inom, NMR_CB.SAtransform(grid.ibasis.data[z, v], Vector(B[((z - 1) * bI + 1):(z * bI), v]))) for z in 1:nz]
                tgt = res[:profile].target[:, si]
                @test res[:patch].target[:, si] == tgt                # the same per-patch target
                scale = sum(abs, tgt)
                ip = Ia(res[:profile].B); ib = Ia(res[:patch].B); i0 = Ia(B0)
                @test abs(sum(ip) - sum(tgt)) <= 1e-13 * scale        # :profile closes the 2-D integral
                @test maximum(abs, ib .- tgt) <= 1e-13 * scale        # :patch closes every block
                @test maximum(abs, ip .- tgt) > 1e-8 * scale          # :profile does not (by design)
                @test maximum(abs, i0 .- tgt) > 1e-8 * scale          # the defect exists
                @test abs(sum(i0) - sum(tgt)) > 1e-10 * scale
                # the B increment is theta w_z I_nom: one multiplier, the reference's k-load
                dB = res[:profile].B[:, v] .- B0[:, v]
                wz = grid.kbasis.data[v]._sb_matrix * refprof[nmr.names[si]]
                wz ./= sum(wz)
                lam = res[:profile].lam[:, si, 1]
                thsrc = lam[1] / wz[1]
                @test lam ./ wz ≈ fill(thsrc, nz) rtol = 1e-13               # one multiplier
                for z in 1:nz
                    # (rounding of (B0 + dB) - B0: a few ulp of B0)
                    @test maximum(abs, dB[((z - 1) * bI + 1):(z * bI)] .- lam[z] .* Inom) <=
                          1e-13 * maximum(abs, dB) + 4eps() * maximum(abs, B0[:, v])
                end
                # and it is the one that closes the integral by the real SA (the solve-free
                # functionals agree with SA to ~1e-12 relative)
                th = -sum(i0 .- tgt) / sum(wz .* nmr.Fg[1, :, si])
                @test thsrc ≈ th rtol = 1e-9
                # realized correction field: rank one, vertical factor = the refitted reference column
                Fp = nmr_rirk_field(grid, v, res[:profile].B[:, v]) .- nmr_rirk_field(grid, v, B0[:, v])
                Fb = nmr_rirk_field(grid, v, res[:patch].B[:, v]) .- nmr_rirk_field(grid, v, B0[:, v])
                Bref = zeros(size(B0, 1))
                let h = createGrid(gp)
                    h.physical .= 0.0
                    for i in 1:iD
                        h.physical[((i - 1) * kD + 1):(i * kD), v, 1] .= refprof[nmr.names[si]]
                    end
                    spectralTransform!(h)
                    Bref .= h.spectral[:, v]
                end
                Fr = nmr_rirk_field(grid, v, Bref; ahat = false)     # separable: q(x) x refit(z)
                ur, rr = nmr_zshape(Fr); up, rp = nmr_zshape(Fp); ub, _ = nmr_zshape(Fb)
                @test rr < 1e-12 && rp < 1e-10
                @test abs(dot(up, ur)) > 1 - 1e-10                    # proportional to the reference
                @test all(>(0), up .* sign(up[1]))                    # no sign change in z: no bands
                @test abs(dot(ub, ur)) < 0.99                         # :patch is shaped by its per-block errors
                @test any(<(0), ub .* sign(ub[1]))                    # ... which alternate in sign (bands)
            end
        end
        # a slot without a reference profile on an RiRk patch is refused (the shape needs one)
        @test_throws ErrorException Scythe.nest_mass_refit_build(child, models[1], sides_c; mode = :profile)
        bad = Dict("rho_d" => fill(-1.0, models[1].grid_params.kDim), "E_t" => ones(models[1].grid_params.kDim))
        @test_throws ErrorException Scythe.nest_mass_refit_build(child, models[1], sides_c; mode = :profile, refprof = bad)
    end

    @testset "validation" begin
        @test_throws ArgumentError build_nest(nmr_r_nest(tmp; mode = :sideways))
        nest = nmr_r_nest(tmp; mode = :patch)
        bad = NestedModelParameters(boundaries = nest.boundaries, num_cells = nest.num_cells,
            ts = nest.ts, workers_per_patch = nest.workers_per_patch,
            base = ModelParameters(; (f => (f === :options ? Dict{Symbol,Any}(:nest_mass_refit => :patch) :
                                            getfield(nest.base, f)) for f in fieldnames(ModelParameters))...))
        @test_throws ArgumentError build_nest(bad)          # no default conserved slot for this set
        # the config: one patch, or a geometry other than RiRk, is refused
        src = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        @test_throws ErrorException Scythe.validate(load_config(src; set = ["numerics.nest_mass_refit=local",
            "grid.boundaries=[0.0,100.0e3]", "grid.num_cells=[10]"]))
        cfg = load_config(src; set = ["numerics.nest_mass_refit=local"])
        @test Scythe.build_physics(cfg)[1][:nest_mass_refit] === :local
        @test occursin("nest_mass_refit = \"local\"", Scythe.canonical_toml(cfg))
        # profile: refused on one patch like the others; on an RiRk nest it needs every slot to
        # have a reference profile (rho_d, E_t of the pressure-reference sets): a library slot
        # list naming another slot is refused at build_nest
        @test_throws ErrorException Scythe.validate(load_config(src; set = ["numerics.nest_mass_refit=profile",
            "grid.boundaries=[0.0,100.0e3]", "grid.num_cells=[10]"]))
        @test_throws Exception load_config(src; set = ["numerics.nest_mass_refit=profiles"])
        nm = build_model(nmr_tiny(tmp, 8.0, 0.0; extra = ["numerics.nest_mass_refit=profile"]))
        nm.base.options[:nest_mass_refit_vars] = ["u"]
        @test_throws ArgumentError build_nest(nm)
        nm.base.options[:nest_mass_refit_vars] = ["rho_d"]
        @test first(build_nest(nm))[1].options[:nest_mass_refit] === :profile
    end

    # THE DEFAULT (author's decision 2026-12-11): OFF on every run, nested or not; patch and
    # local are selectable by name. (`auto`, the default of fc2c995 that resolved to patch on a
    # RiRk nest, is removed: the patch form's per-vertical-block correction accumulates banded
    # local changes, up to ~1 K/h in the inner TC nest, until the per-patch target and the
    # correction shape are resolved.)
    @testset "default: off on a nest; the explicit modes by name" begin
        src = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        cfg0 = load_config(src; set = ["output.dir=$(tmp)"])        # the shipped 3-nest TC
        @test cfg0.numerics.nest_mass_refit === :off
        @test Scythe.Numerics().nest_mass_refit === :off
        @test !haskey(Scythe.build_physics(cfg0)[1], :nest_mass_refit)       # off writes no key
        @test !occursin("nest_mass_refit", Scythe.canonical_toml(cfg0))      # the record before the option
        models0 = first(build_nest(build_model(cfg0)))
        @test !haskey(models0[1].options, :nest_mass_refit)
        @test Scythe.nest_mass_refit_mode(models0[1].options) === :off
        line0 = Scythe.nest_mass_refit_notice(models0)
        @test occursin("off (the default)", line0) && !occursin('\n', line0)
        # `auto` is not a value any more: refused by the config and by the library
        @test_throws Exception load_config(src; set = ["output.dir=$(tmp)", "numerics.nest_mass_refit=auto"])
        @test_throws ArgumentError build_nest(nmr_r_nest(tmp; mode = :auto))
        # explicit names are honoured as given
        for m in (:off, :patch, :local, :profile)
            c = load_config(src; set = ["output.dir=$(tmp)", "numerics.nest_mass_refit=$(m)"])
            if m === :off
                @test !haskey(Scythe.build_physics(c)[1], :nest_mass_refit)   # = the default, bitwise
            else
                @test Scythe.build_physics(c)[1][:nest_mass_refit] === m
                @test occursin("nest_mass_refit = \"$(m)\"", Scythe.canonical_toml(c))
            end
            models = first(build_nest(build_model(c)))
            @test Scythe.nest_mass_refit_mode(models[1].options) === m
            @test occursin("= $(m)", Scythe.nest_mass_refit_notice(models))
        end
        # an explicit patch is honoured under exact SI too
        cxp = load_config(src; set = ["output.dir=$(tmp)", "numerics.exact_si=true",
                                      "numerics.state_dependent_si=false", "numerics.vapor_refit=full",
                                      "numerics.nest_mass_refit=patch"])
        Scythe.validate(cxp)
        @test Scythe.nest_mass_refit_mode(first(build_nest(build_model(cxp)))[1].options) === :patch
    end

    @testset "default: a single patch is untouched" begin
        src = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        c1 = load_config(src; set = ["output.dir=$(tmp)", "grid.boundaries=[0.0,100.0e3]",
                                     "grid.num_cells=[10]"])
        @test c1.numerics.nest_mass_refit === :off
        Scythe.validate(c1)
        m1 = build_model(c1)
        @test m1 isa ModelParameters
        @test !haskey(m1.options, :nest_mass_refit)            # no key: no code path, bitwise
    end

    @testset "default: RLR nest is off; explicit patch refused" begin
        src = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        rlr = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
        c = load_config(src, rlr; set = ["output.dir=$(tmp)"])
        @test c.grid.geometry == "RLR" && length(c.grid.num_cells) > 1
        Scythe.validate(c)                                     # the default: no error
        models = first(build_nest(build_model(c)))             # build_nest accepts it
        @test Scythe.nest_mass_refit_mode(models[1].options) === :off
        cp = load_config(src, rlr; set = ["output.dir=$(tmp)", "numerics.nest_mass_refit=patch"])
        @test_throws ErrorException Scythe.validate(cp)
        @test_throws ErrorException build_model(cp)
        cpr = load_config(src, rlr; set = ["output.dir=$(tmp)", "numerics.nest_mass_refit=profile"])
        @test_throws ErrorException Scythe.validate(cpr)
        nm = build_model(c)
        nm.base.options[:nest_mass_refit] = :patch                    # the library request
        @test_throws ArgumentError build_nest(nm)
    end

    @testset "the run mode in the checkpoint; restart from an off archive" begin
        gp1 = first(build_nest(nmr_r_nest(tmp)))[1].grid_params
        g = createGrid(gp1)
        m = ModelParameters(output_dir = joinpath(tmp, "ckp"), grid_params = gp1,
                            options = Dict{Symbol,Any}(:nest_mass_refit => :patch))
        Scythe.write_restart(g, m, 10.0)
        p = checkpoint_path(m.output_dir, 10.0)
        @test Scythe.nest_mass_refit_archive_mode(p) === :patch
        @test Scythe.load_grid(p).spectral == g.spectral                # the grid still loads
        @test Scythe.nest_mass_refit_restart_note(p, :patch, 1) === nothing
        mpr = ModelParameters(output_dir = joinpath(tmp, "ckpr"), grid_params = gp1,
                              options = Dict{Symbol,Any}(:nest_mass_refit => :profile))
        Scythe.write_restart(g, mpr, 10.0)
        ppr = checkpoint_path(mpr.output_dir, 10.0)
        @test Scythe.nest_mass_refit_archive_mode(ppr) === :profile
        @test occursin("written under nest_mass_refit = profile", Scythe.nest_mass_refit_restart_note(ppr, :patch, 1))
        # under the conservative interface bookings (which refuse nest_mass_refit != off) the
        # note names both settings that reproduce the archive
        noteb = Scythe.nest_mass_refit_restart_note(ppr, :off, 1; bookings = :conservative)
        @test noteb isa String && occursin("numerics.nest_interface_bookings = \"off\"", noteb) &&
              occursin("numerics.nest_mass_refit = \"profile\"", noteb) && !occursin('\n', noteb)
        @test occursin(r"nest_mass_refit_restart_note\(models\[i\]\.initial_conditions, nmr_mode, i;\s*bookings",
                       read(joinpath(pkgdir(Scythe), "src", "nesting.jl"), String))
        # a checkpoint without the key: written before the mode was recorded, i.e. under off
        m0 = ModelParameters(output_dir = joinpath(tmp, "ckp0"), grid_params = gp1,
                             options = Dict{Symbol,Any}())
        Scythe.write_restart(g, m0, 10.0)
        p0 = checkpoint_path(m0.output_dir, 10.0)
        @test !haskey(Scythe.JLD2.load(p0), "nest_mass_refit")       # single patch: unchanged file
        @test Scythe.nest_mass_refit_archive_mode(p0) === :off
        note = Scythe.nest_mass_refit_restart_note(p0, :patch, 2)
        @test note isa String && occursin("nest 2", note) && occursin("off", note) &&
              occursin("applies patch", note) && !occursin('\n', note)
        @test Scythe.nest_mass_refit_restart_note(joinpath(tmp, "ics.csv"), :patch, 1) === nothing
    end
end

# ── B and C need worker processes ─────────────────────────────────────────────────────────

function nmr_write_r_ics(models)
    for m in models
        g = createGrid(m.grid_params)
        open(m.initial_conditions, "w") do io
            println(io, "u")
            for x in vec(getGridpoints(g))
                println(io, nmr_field(x))
            end
        end
    end
end

# whole-nest integral per step from the patches' traces (aligned on the coarsest patch's times)
function nmr_nest_series(dirs, slot; refmass = false)
    trs = [Scythe.read_nest_mass_trace(d) for d in dirs]
    tc = trs[end].time
    tot = zeros(length(tc))
    for tr in trs
        idx = [findfirst(t -> isapprox(t, tt; atol = 1e-9), tr.time) for tt in tc]
        tot .+= tr.slots[slot].Fa_new[idx]
        refmass && (tot .+= parse(Float64, tr.hdr["refcol_$(slot)"]) * parse(Float64, tr.hdr["nominal_area"]))
    end
    return tc, tot, trs
end

added = addprocs(3; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe

try

@testset "B. R nest at rest, filter on" begin
    results = Dict{Any,Float64}()
    for (label, kw) in (("1+1 workers", (wpp = [1, 1],)), ("tiled parent", (wpp = [1, 2],)),
                        ("subcycled child", (wpp = [1, 1], ts = [0.5, 1.0])))
        for mode in (:off, :patch, :local, :profile)
            tmp = mktempdir()
            nest = nmr_r_nest(tmp; mode = mode, trace = 5, kw...)
            models, _ = build_nest(nest)
            nmr_write_r_ics(models)
            integrate_nested_model(nest)
            _, M, trs = nmr_nest_series([m.output_dir for m in models], "u")
            dM = maximum(abs, diff(M)) / abs(M[1])
            results[(label, mode)] = dM
            println("nest mass refit, R at rest, $(label), :$(mode): max per-step |dM|/M = $(dM)")
            if mode === :off
                @test dM > 1.0e-12            # the refit's defect (fails today, the point of the option)
                @test all(iszero, trs[1].slots["u"].corr)
            else
                @test dM < 2.0e-15            # rounding
            end
        end
    end
end

@testset "C. moist-compressible axisymmetric 2-patch nest" begin
    tiny = nmr_tiny
    exec1 = ExecutionEnv(workers_per_patch = [1, 1], worker_threads = 1)
    function run!(cfg; exec = exec1)
        root = cfg.output.dir
        plan = Scythe.segment_plan(cfg)
        mkpath(root)
        seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
        initialize_case!(cfg, build_model(cfg; segment = seg1))
        for s in plan
            Scythe._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
        end
        return root
    end
    final_b(root, k, T) = [Scythe.JLD2.load(checkpoint_path(d, T))
                           for d in Scythe.segment_patch_dirs(root, k, 2)]
    bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
    same_state(A, B) = all(bits(A[i]["spectral"], B[i]["spectral"]) for i in eachindex(A))
    T = 8.0                               # 16 steps
    r_off = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=off"]))
    r_offtr = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=off", "extra.options.nest_mass_trace=4"]))
    r_default = run!(tiny(mktempdir(), T, 0.0))
    r_loc = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=local", "extra.options.nest_mass_trace=4"]))
    r_pat = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=patch", "extra.options.nest_mass_trace=4"]))
    r_locseg = run!(tiny(mktempdir(), T, T / 2; extra = ["numerics.nest_mass_refit=local", "extra.options.nest_mass_trace=4"]))
    r_prof = run!(tiny(mktempdir(), T, 0.0; extra = ["numerics.nest_mass_refit=profile", "extra.options.nest_mass_trace=4"]))
    # tiling: a wider parent (8 cells to 120 km) run untiled and as 2 tiles, profile and off
    wide(m) = tiny(mktempdir(), T, 0.0; cells = "[8,8]", bounds = "[0.0,40.0e3,120.0e3]",
                   extra = ["numerics.nest_mass_refit=$(m)", "extra.options.nest_mass_trace=4"])
    exec2 = ExecutionEnv(workers_per_patch = [1, 2], worker_threads = 1)
    r_wprof = run!(wide("profile")); r_wproft = run!(wide("profile"); exec = exec2)
    r_woff = run!(wide("off"))

    @testset "patch and local are unchanged by :profile's arrival (bit for bit)" begin
        # per-patch (sum, sum |.|) of the final spectral state, measured on eb397e2 (the commit
        # before :profile) with this same tiny config and trace, 2026-12-12
        @test [(sum(b["spectral"]), sum(abs, b["spectral"])) for b in final_b(r_pat, 1, T)] == NMR_PIN_PATCH
        @test [(sum(b["spectral"]), sum(abs, b["spectral"])) for b in final_b(r_loc, 1, T)] == NMR_PIN_LOCAL
    end
    @testset ":profile closes each patch's nominal 2-D integral every step; whole nest to rounding" begin
        for slot in ("rho_d", "E_t")
            for d in Scythe.segment_patch_dirs(r_prof, 1, 2)
                tr = Scythe.read_nest_mass_trace(d)
                s = tr.slots[slot]
                scale = abs(parse(Float64, tr.hdr["refcol_$(slot)"]) * parse(Float64, tr.hdr["nominal_area"]))
                @test tr.hdr["mode"] == "profile"
                @test maximum(abs, s.Fa_new .- s.target) <= 1e-14 * scale
                @test maximum(abs, s.Fa_fit .- s.target) > 1e-14 * scale       # the defect it removes
                @test maximum(abs, s.corr .+ (s.Fa_fit .- s.target)) <= 1e-14 * scale
            end
            _, M, _ = nmr_nest_series(Scythe.segment_patch_dirs(r_prof, 1, 2), slot; refmass = true)
            @test maximum(abs, diff(M)) / abs(M[1]) < 1.0e-14
        end
    end
    @testset ":profile is tiling-invariant (a 2-tile parent = the untiled one, to rounding)" begin
        A = final_b(r_wprof, 1, T); Bt = final_b(r_wproft, 1, T); O = final_b(r_woff, 1, T)
        for i in eachindex(A)
            dtile = maximum(abs, A[i]["spectral"] .- Bt[i]["spectral"])
            dmode = maximum(abs, A[i]["spectral"] .- O[i]["spectral"])
            println("nest mass refit profile, tiling: patch $i max |tiled - untiled| = $(dtile), |profile - off| = $(dmode)")
            @test dmode > 0
            @test dtile <= 1e-6 * dmode
        end
        for slot in ("rho_d", "E_t")
            _, M, _ = nmr_nest_series(Scythe.segment_patch_dirs(r_wproft, 1, 2), slot; refmass = true)
            @test maximum(abs, diff(M)) / abs(M[1]) < 1.0e-14
        end
    end

    @testset ":off is the model without the key, bit for bit (the trace only reads)" begin
        @test same_state(final_b(r_off, 1, T), final_b(r_offtr, 1, T))
        @test !same_state(final_b(r_off, 1, T), final_b(r_loc, 1, T))
        # LEGACY GUARD: the explicit :off nest reproduces development (the model without the
        # option, whose nests run the unconstrained refit) bit for bit. The per-patch
        # (sum, sum |.|) of the final spectral state were measured on development a02a7ae with
        # this same tiny config (no key there), 2026-12-11. (First pinned on dbc014a, 2026-12-10;
        # re-pinned after merging development a02a7ae, which moves this nest by ~1e-10 relative:
        # a02a7ae itself, run from an archive of that commit, gives exactly these numbers.)
        @test [(sum(b["spectral"]), sum(abs, b["spectral"])) for b in final_b(r_off, 1, T)] ==
              [(-1.8734870168090385e15, 2.0334570304780102e15),
               (-3.47488338561182e14, 8.40740841615785e14)]
    end
    @testset "the default (no key) is :off on this nest, bit for bit; the mode is recorded" begin
        @test same_state(final_b(r_default, 1, T), final_b(r_off, 1, T))
        @test !same_state(final_b(r_default, 1, T), final_b(r_pat, 1, T))
        nc_attr(d) = [Scythe.NCDatasets.NCDataset(ds -> ds.attrib["nest_mass_refit"], f)
                      for f in filter(f -> endswith(f, ".nc") &&
                                          basename(f) != basename(Scythe.census_netcdf_path(d)),
                                      readdir(d; join = true))]
        for (r, lab) in ((r_default, "off"), (r_off, "off"), (r_pat, "patch"), (r_loc, "local"), (r_prof, "profile"))
            for d in Scythe.segment_patch_dirs(r, 1, 2)
                @test Scythe.nest_mass_refit_archive_mode(checkpoint_path(d, T)) === Symbol(lab)
                a = nc_attr(d)
                @test !isempty(a) && all(==(lab), a)
            end
        end
    end
    # A nested restart is WARM in the model without the option (run_nested_patch carries no
    # restart state: AB3 histories restart with an Euler step, logged as "WARM, NOT bitwise"), so
    # a restarted nest is not bit for bit the uninterrupted one with or without the constraint.
    # What the constraint must guarantee is that it carries no state of its own: the checkpoint
    # holds the constrained B, and the first refit after the restart meets the constraint on it,
    # so the whole-nest integral is continuous across the segment boundary to rounding.
    @testset "restart: the constraint carries no state (the nest integral is continuous)" begin
        for slot in ("rho_d", "E_t")
            _, M1, _ = nmr_nest_series(Scythe.segment_patch_dirs(r_locseg, 1, 2), slot; refmass = true)
            _, M2, _ = nmr_nest_series(Scythe.segment_patch_dirs(r_locseg, 2, 2), slot; refmass = true)
            M = vcat(M1, M2)
            @test maximum(abs, diff(M)) / abs(M[1]) < 1.0e-14
            # and segment 1 is bit for bit the first half of the uninterrupted run
            @test bits(M1, nmr_nest_series(Scythe.segment_patch_dirs(r_loc, 1, 2), slot; refmass = true)[2][1:length(M1)])
        end
    end
    @testset "per-step whole-nest budget" begin
        dirs(r) = Scythe.segment_patch_dirs(r, 1, 2)
        for slot in ("rho_d", "E_t")
            rel = Dict{String,Float64}()
            for (lab, r) in (("off", r_offtr), ("local", r_loc), ("patch", r_pat), ("profile", r_prof))
                _, M, _ = nmr_nest_series(dirs(r), slot; refmass = true)
                rel[lab] = maximum(abs, diff(M)) / abs(M[1])
            end
            println("nest mass refit, axisym 2-patch, $(slot): max per-step |dM|/M = $(rel)")
            @test rel["off"] > 1.0e-13
            @test rel["local"] < 1.0e-14
            @test rel["patch"] < 1.0e-14
            @test rel["profile"] < 1.0e-14
        end
    end
end

finally
    rmprocs(added)
end

end
