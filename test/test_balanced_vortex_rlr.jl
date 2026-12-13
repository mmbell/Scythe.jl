# test_balanced_vortex_rlr.jl -- `balanced_vortex_native!` on the 3-D cylinder (RLR: spline r,
# Fourier λ, spline z) is the axisymmetric construction, ring by ring.
#
# THE DEFECT (before the fix). The native solve was written for the RiRk layout, where every
# physical column is one radius. On RLR a column is one (r, λ) pair and ring r carries
# 4 + 4 r_i of them, so
#   1. `_radial_antiderivative!` copied `num_columns = jDim` values into the iDim-point radial
#      integrator under `@inbounds` -- an out-of-bounds write (BoundsError at index iDim + 1
#      under --check-bounds=yes, a segfault or silent corruption otherwise), and
#   2. the hydrostatic leg read physical slice 4 as ∂z p'. On RLR slice 4 is ∂λ (∂z is slice 6,
#      `zslot`), so the ρ_t' target was identically zero and the vortex had no warm core.
#
# THE CONTRACT tested here, on the same radial and vertical grid, the same reference and the
# same BCs for the two sets:
#   - the RLR init runs and is axisymmetric to rounding across every ring;
#   - its ring values are the RiRk (axisymmetric set) init's column values. The tolerance is
#     rounding-level because the two sets' wavenumber-0 fits are the same operator
#     (`i_weight = :radial` on both; test_moist_compressible.jl "RLR: WN0 tendencies match the
#     axisymmetric set"), so the Picard solve has the same fixed point and the same iterates;
#     only the summation order of the Fourier transform differs;
#   - the gradient-wind and hydrostatic residuals the equation set computes are the
#     axisymmetric set's;
#   - a few steps from rest stay as balanced as the axisymmetric run (the u, w spun up and the
#     p' drift agree).

using Test
using Scythe
using Springsteel
using SparseArrays
import Springsteel.Thermodynamics: Rd, Cpd, gravity

@testset "balanced_vortex_native! on the RLR cylinder" begin
    vortex = (; v_m = 15.0, r_m = 40.0e3, r_0 = 180.0e3, v_top = 8.0e3, fcor = 5.0e-5)
    R = 200.0e3
    H = 10.0e3
    ts = 0.5
    nsteps = 6

    function moist_column(z; theta0 = 300.0)
        exner = @. 1.0 - (gravity * z) / (Cpd * theta0)
        Tk = theta0 .* exner
        p_Pa = @. 100000.0 * exner^(Cpd / Rd)
        rho_d = p_Pa ./ (Rd .* Tk)
        q_v = @. 0.012 * exp(-z / 3000.0)
        return (; p_Pa, rho_d, rho_v = rho_d .* q_v, rho_c = zeros(length(z)))
    end

    vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS_CYL))
    scalar = Dict(v => NeumannBC() for v in keys(vars))
    axis = merge(scalar, Dict("u" => DirichletBC(), "v" => DirichletBC()))
    wall = merge(scalar, Dict("u" => DirichletBC()))
    vert = Dict{String,Any}(v => SecondDerivativeBC() for v in keys(vars))
    bot = merge(vert, Dict{String,Any}("w" => DirichletBC(), "rho_r" => NaturalBC()))
    top = merge(vert, Dict{String,Any}("w" => DirichletBC()))

    "One patch of `geometry`, its model, reference, gridpoints and the z slice/column."
    function build(tmpdir, geometry)
        rlr = geometry == "RLR"
        eqset = rlr ? "moist_compressible_RLR" : "moist_compressible_axisym"
        geom = rlr ? Scythe.MCCylindricalRLR() : Scythe.MCAxisymRZ()
        gp0 = GridParameters(; geometry = geometry, iMin = 0.0, iMax = R, num_cells_i = 8,
                             kMin = 0.0, kMax = H, num_cells_k = 10,
                             BCL = axis, BCR = wall, BCB = bot, BCT = top, vars = vars,
                             (rlr ? (; max_wavenumber = Dict(v => 2 for v in keys(vars))) :
                                    (;))...)
        ref_file = joinpath(tmpdir, "vortex_$(geometry).ref")
        model = ModelParameters(
            ts = ts, integration_time = 1.0, output_interval = 1.0,
            equation_set = eqset, ref_state_file = ref_file, grid_params = gp0,
            physical_params = Dict(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                                   :Kvdiff_water => 0.0, :Kv_mudiff => 0.0,
                                   :tau_qss => 10.0, :N_r => 1.0e-3, :alpha => 0.0,
                                   :z_damp => 20.0e3, :f => vortex.fcor),
            options = Dict{Symbol,Any}(:semiimplicit => true,
                                       :exact_reference_state => true,
                                       :state_dependent_si => true,
                                       :precipitation => false,
                                       :vertical_mixing => false))
        patch = createGrid(model.grid_params)   # the set's radial fit weight
        gp = patch.params
        zc = Scythe.zcoord(geom)
        gpts = Scythe.getGridpoints(patch)
        z = gpts[1:gp.kDim, zc]
        col = moist_column(z)
        Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
        ref = Springsteel.exact_pressure_reference_state(
                  ref_file, z, Scythe.reference_column(patch, gp))
        return (; gp, patch, model, ref, gpts, zc, zs = Scythe.zslot(geom))
    end

    function init!(b)
        topo = Scythe.NestTopology(Scythe.NestInterface[], [Int[]], [Int[]], [1], [ts])
        mishes = Scythe.balanced_vortex_native!([b.patch], topo, b.ref; zcol = b.zc,
                                                fcor = vortex.fcor, vortex_profile = :re87,
                                                v_m = vortex.v_m, r_m = vortex.r_m,
                                                r_0 = vortex.r_0, v_top = vortex.v_top,
                                                verbose = false)
        return mishes[1]
    end

    "Fit once (== load_initial_conditions!), build the tile, and return the two balance
    residuals the equation set computes [m/s²] together with the tile."
    function residuals(b)
        spectralTransform!(b.patch)
        gridTransform!(b.patch)
        hrm = sparse(Int64[], Int64[], Float64[], size(b.patch.spectral, 1),
                     size(b.patch.spectral, 2))
        mtile = createModelTile(b.patch, b.patch, b.model, hrm)
        kDim = b.gp.kDim
        ncol = Scythe.num_columns(b.patch)
        npts = ncol * kDim
        for c in 1:ncol
            cs = ((c - 1) * kDim) + 1
            Scythe.physical_model(mtile, cs, cs + kDim - 1, 1)
        end
        gw = maximum(abs, view(mtile.expdot_n, 1:npts, b.gp.vars["u"]))
        rho_tbar = Scythe.mc_rho_tbar_ref(mtile)[:, 1]
        ws = Scythe.water_anchor_set(b.model.options, b.model.physical_params, mtile.mc_slots)
        p_i = b.gp.vars["p"]; rd_i = b.gp.vars["rho_d"]
        hy = 0.0
        i = 1
        for _ in 1:ncol, k in 1:kDim
            rtp = Scythe.anchor_rho_tp(b.patch.physical[i, rd_i, 1],
                                       Scythe.anchor_Wp(b.patch.physical, i, 1, ws))
            hy = max(hy, abs(b.patch.physical[i, p_i, b.zs] + (gravity * rtp)) /
                         (rtp + rho_tbar[k]))
            i += 1
        end
        return gw, hy, mtile
    end

    "Ring (radius) of every physical column, in column order."
    ring_of(b) = (rs = b.gpts[1:b.gp.kDim:end, 1]; u = unique(rs);
                  [findfirst(==(r), u) for r in rs])

    mktempdir() do tmpdir
        ax = build(tmpdir, "RiRk")
        rl = build(tmpdir, "RLR")
        kDim = ax.gp.kDim
        @test rl.gp.kDim == kDim
        ncol_ax = Scythe.num_columns(ax.patch)
        ncol_rl = Scythe.num_columns(rl.patch)
        @test ncol_rl > ncol_ax                        # several columns per ring

        mish_ax = init!(ax)
        mish_rl = init!(rl)                            # threw BoundsError before the fix
        @test all(isfinite, mish_rl)

        # The ring of every RLR column, and the axisymmetric column at the same radius.
        rring = ring_of(rl)
        r_ax = ax.gpts[1:kDim:end, 1]
        @test length(unique(rring)) == ncol_ax
        @test all(rl.gpts[((c - 1) * kDim) + 1, 1] == r_ax[rring[c]] for c in 1:ncol_rl)

        names = sort(collect(keys(vars)))
        spread = Dict{String,Float64}()
        agree = Dict{String,Float64}()
        for name in names
            s = vars[name]
            scale = max(maximum(abs, view(mish_ax, :, s)), floatmin())
            sp = 0.0; ag = 0.0
            for c in 1:ncol_rl
                c0 = findfirst(==(rring[c]), rring)        # first column of this ring
                for k in 1:kDim
                    x = mish_rl[((c - 1) * kDim) + k, s]
                    sp = max(sp, abs(x - mish_rl[((c0 - 1) * kDim) + k, s]))
                    ag = max(ag, abs(x - mish_ax[((rring[c] - 1) * kDim) + k, s]))
                end
            end
            spread[name] = sp / scale
            agree[name] = ag / scale
        end
        @info "RLR balanced vortex vs RiRk (relative, worst slot)" max_ring_spread =
            maximum(values(spread)) max_disagreement = maximum(values(agree))
        # A real vortex was built (not the zero-ρ_t' one the ∂λ slice gave).
        @test maximum(abs, view(mish_rl, :, vars["v"])) > 10.0
        @test maximum(abs, view(mish_rl, :, vars["rho_d"])) > 1.0e-4
        # Measured at the fix (2026-12-12): worst slot 2.0e-12 (ring spread) and 2.3e-12
        # (RLR vs RiRk), both in E_t, relative to the slot's maximum. The 50x margin covers
        # rounding drift across platforms/BLAS, not a modelling difference: a real ring- or
        # layout-dependent error (a wrong slice, a column treated as a ring) is O(1).
        for name in names
            @test spread[name] <= 1.0e-10
            @test agree[name] <= 1.0e-10
        end

        gw_ax, hy_ax, mt_ax = residuals(ax)
        gw_rl, hy_rl, mt_rl = residuals(rl)
        @info "balance residuals [m/s^2]" gw_ax gw_rl hy_ax hy_rl
        @test gw_rl <= (gw_ax * 1.001) + 1.0e-12
        @test hy_rl <= (hy_ax * 1.001) + 1.0e-12

        # A few steps: the spin-up of u and w and the p' drift from the balanced state.
        function run!(b, mtile)
            p0 = copy(view(b.patch.physical, :, b.gp.vars["p"], 1))
            nc = Scythe.num_columns(b.patch)
            for t in 1:nsteps
                for c in 1:nc
                    Scythe.advance_column(mtile, c, t)
                end
                Scythe.calcTendency(mtile)
                gridTransform!(b.patch)
            end
            ph = b.patch.physical
            return (; u = maximum(abs, view(ph, :, b.gp.vars["u"], 1)),
                      w = maximum(abs, view(ph, :, b.gp.vars["w"], 1)),
                      dp = maximum(abs, view(ph, :, b.gp.vars["p"], 1) .- p0))
        end
        st_ax = run!(ax, mt_ax)
        st_rl = run!(rl, mt_rl)
        @info "after $(nsteps) steps of $(ts) s" st_ax st_rl
        @test all(isfinite, rl.patch.physical)
        for f in (:u, :w, :dp)
            a = getfield(st_ax, f); b = getfield(st_rl, f)
            @test abs(b - a) <= 1.0e-6 * a + 1.0e-12
        end
    end
end
