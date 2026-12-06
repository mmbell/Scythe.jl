# test/test_si_constrained_galerkin.jl -- options[:si_constrained_galerkin]: the vertical SI
# Helmholtz solved in the Dirichlet subspace of the cubic B-spline (trial AND test functions
# vanish at the walls) instead of the full basis with the wall rows overwritten by phi = 0.
#
# The row-replacement form keeps the rows of the two other basis functions that are nonzero at
# each wall (B_0, B_1) but drops their weak-form boundary term [psi dtau^2 Pxi phi_z], so the
# p'-phi pair is not the weak form of the continuous pair at the wall. On a dry resting column
# that leaves a wall-trapped 2-dz acoustic mode growing at sigma ~ 0.15 1/s (e-fold ~6.5 s,
# independent of ts) which only the per-step l_q refit filter (l_q >= 1.5) holds down
# (tools/si_wall/linop_probe.jl; reference/session_2026-11_psd_aerosol/si_wall/).
using Test, Scythe, Springsteel, SparseArrays, LinearAlgebra

@testset "SI constrained Galerkin (options[:si_constrained_galerkin])" begin
    Rd_t = 287.0
    g_t = 9.80665
    # Dry resting stratified column (a discrete fixed point), 5 km x 20 cells, one cell wide.
    function cg_column(z; p0 = 101325.0)
        gam = (300.0 - 195.0) / 17000.0
        Tk = [300.0 - gam * zz for zz in z]
        p_Pa = [p0 * ((300.0 - gam * zz) / 300.0)^(g_t / (Rd_t * gam)) for zz in z]
        return (; Tk, p_Pa, rho_d = p_Pa ./ (Rd_t .* Tk), zr = zeros(length(z)))
    end
    function cg_run(; constrained::Bool, lq_k::Float64, wall, sd::Bool = false,
                    ts = 0.3, T = 60.0)
        mktempdir() do tmpdir
            vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))
            scalar_bc = Dict(v => NeumannBC() for v in keys(vars))
            side_bc = merge(scalar_bc, Dict("u" => DirichletBC(), "w" => DirichletBC()))
            wall_bc = merge(Dict(v => wall for v in keys(vars)), Dict("w" => DirichletBC()))
            lq = Dict{String,Float64}("default" => 2.0, "p_k" => lq_k, "w_k" => lq_k)
            gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
                kMin = 0.0, kMax = 5000.0, num_cells_k = 20, l_q = lq,
                BCL = side_bc, BCR = side_bc, BCB = wall_bc, BCT = wall_bc, vars = vars)
            ref_file = joinpath(tmpdir, "cg.ref")
            opts = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                                    :precipitation => false)
            # explicit either way: absent is the v2.0.0 default (on here; test_v2_defaults.jl)
            opts[:si_constrained_galerkin] = constrained
            sd && (opts[:state_dependent_si] = true)
            model = ModelParameters(ts = ts, integration_time = T, output_interval = T,
                equation_set = "moist_compressible_XZ", ref_state_file = ref_file,
                grid_params = gp,
                physical_params = Dict(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                                       :Kvdiff_water => 0.0, :tau_qss => 10.0, :alpha => 0.0,
                                       :z_damp => 1.0e9, :f => 0.0),
                options = opts)
            gp = model.grid_params
            patch = createGrid(gp)
            kDim = gp.kDim
            z = Scythe.getGridpoints(patch)[1:kDim, end]
            col = cg_column(z)
            Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.zr, col.zr)
            patch.physical .= 0.0
            w_i = gp.vars["w"]
            p_i = gp.vars["p"]
            npts = size(patch.physical, 1)
            for i in 1:npts       # broadband w seed, grid scale included
                patch.physical[i, w_i, 1] = 1.0e-4 * sin(0.5 * sqrt(2.0) * mod1(i, kDim)^2)
            end
            spectralTransform!(patch); gridTransform!(patch)
            hm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1),
                        size(patch.spectral, 2))
            mtile = createModelTile(patch, patch, model, hm)
            ncols = div(npts, kDim)
            pmax_early = 0.0
            nsteps = round(Int, T / ts)
            for t in 1:nsteps
                for c in 1:ncols
                    Scythe.advance_column(mtile, c, t)
                end
                Scythe.calcTendency(mtile)
                gridTransform!(patch)
                t * ts <= 6.0 && (pmax_early = max(pmax_early,
                                                   maximum(abs, view(patch.physical, :, p_i, 1))))
            end
            return (; mtile, pmax_early,
                    pmax_end = maximum(abs, view(patch.physical, :, p_i, 1)),
                    finite = all(isfinite, view(patch.physical, :, :, 1)))
        end
    end

    @testset "solve is the constrained weak form" begin
        r = cg_run(constrained = true, lq_k = 2.0, wall = NeumannBC(), T = 0.6)
        mtile = r.mtile
        d = mtile.solve_data
        h = mtile.h_matrix
        @test h isa Scythe.ConstrainedSplineFactor
        nb = size(d.M0, 2)
        rhs = sin.(0.37 .* (1:size(d.M0, 1)))
        col = Scythe.scratch_column(mtile, mtile.model.grid_params.vars["w"])
        Scythe._vertical_solve!(col, h, rhs, mtile)
        a = copy(col.a)
        # phi vanishes at both walls
        @test maximum(abs, d.Nb * a) < 1e-12 * maximum(abs, a)
        # Galerkin orthogonality against every test function of the Dirichlet subspace
        Pxi = mtile.mc_ref_diag.Pxi_prof
        tt = 1.25 * mtile.model.ts
        A = -(d.M1' * ((d.W .* (tt^2 .* Pxi)) .* d.M1)) .- d.M0' * (d.W .* d.M0)
        Z = nullspace(Matrix(d.Nb))
        res = Z' * (A * a .- d.M0' * (d.W .* rhs))
        @test maximum(abs, res) < 1e-10 * maximum(abs, d.M0' * (d.W .* rhs))
        @test size(Z, 2) == nb - 2
    end

    @testset "resting column stable at vertical l_q = 0 on p and w" begin
        for wall in (NeumannBC(), NaturalBC(), SecondDerivativeBC())
            r = cg_run(constrained = true, lq_k = 0.0, wall = wall)
            @test r.finite
            @test r.pmax_end < 2.0 * r.pmax_early
        end
        # state-dependent coefficients take the same constrained solve
        r = cg_run(constrained = true, lq_k = 0.0, wall = NeumannBC(), sd = true)
        @test r.finite
        @test r.pmax_end < 2.0 * r.pmax_early
    end

    @testset "flag off is the row-replacement solve" begin
        r = cg_run(constrained = false, lq_k = 2.0, wall = NeumannBC(), T = 0.6)
        @test r.mtile.h_matrix isa Scythe.SplineFactor
    end
    @testset "refused where the vertical solve would not apply it" begin
        vars = Dict(v => i for (i, v) in enumerate(Scythe.MC_VARS))
        bc = Dict(v => NeumannBC() for v in keys(vars))
        gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
            kMin = 0.0, kMax = 5000.0, num_cells_k = 20, BCL = bc, BCR = bc, BCB = bc,
            BCT = bc, vars = vars)
        mk(eq, opts) = ModelParameters(ts = 0.3, integration_time = 1.0, output_interval = 1.0,
            equation_set = eq, grid_params = gp, options = opts)
        on = Dict{Symbol,Any}(:si_constrained_galerkin => true)
        # the production vertical solve: accepted
        @test Scythe.validate_si_constrained_galerkin(mk("moist_compressible_XZ", on)) === nothing
        @test Scythe.validate_si_constrained_galerkin(mk("moist_compressible_XZ",
                                                          Dict{Symbol,Any}())) === nothing
        # exact_si bypasses the per-column vertical solve
        @test_throws ErrorException Scythe.validate_si_constrained_galerkin(
            mk("moist_compressible_XZ", merge(on, Dict{Symbol,Any}(:exact_si => true))))
        # legacy equation sets take the scalar-coefficient solve, not this one
        @test_throws ErrorException Scythe.validate_si_constrained_galerkin(
            mk("Twoway_PV_mixing", on))
        # Chebyshev vertical
        gpz = GridParameters(geometry = "RZ", iMin = 0.0, iMax = 2000.0, num_cells_i = 1,
            kMin = 0.0, kMax = 5000.0, kDim = 20, BCL = bc, BCR = bc, BCB = bc, BCT = bc,
            vars = vars)
        @test_throws ErrorException Scythe.validate_si_constrained_galerkin(
            ModelParameters(ts = 0.3, integration_time = 1.0, output_interval = 1.0,
                equation_set = "moist_compressible_XZ", grid_params = gpz, options = on))
    end
end
