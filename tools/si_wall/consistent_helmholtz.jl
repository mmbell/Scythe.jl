# OFFLINE PROBE ONLY (not src): replace the vertical Helmholtz's Dirichlet ROW REPLACEMENT by a
# consistent constrained Galerkin solve. The production assembly keeps the full cubic B-spline
# test space and overwrites row 1 (row N) by the boundary-value constraint phi(z_wall) = 0. The
# rows of the other test functions that are nonzero at the wall (B_0, B_1) then carry the weak
# form WITHOUT its boundary term [psi * dtau^2 Pxi phi_z] -- a natural (phi_z = 0) condition
# imposed weakly on top of the strong phi = 0. Here both trial and test functions are taken from
# the Dirichlet subspace {s : s(z_wall) = 0} (Z = null(Nb)), so the boundary term vanishes
# identically and the elimination is the exact weak form of the p'-phi pair.
using LinearAlgebra
struct ConsistentFactor{F<:Factorization} <: Factorization{Float64}
    Z::Matrix{Float64}
    F::F
end
Base.size(cf::ConsistentFactor) = (size(cf.Z, 1), size(cf.Z, 1))

@eval Scythe begin
    function _assemble_spline_matrix(d, α::AbstractVector{Float64}, β::Float64,
            bc_bottom::BoundaryConditions, bc_top::BoundaryConditions)
        Mass  = d.M0' * (d.W .* d.M0)
        Stiff = d.M1' * ((d.W .* α) .* d.M1)
        A = (-1.0) .* Stiff .+ β .* Mass
        db = _is_dirichlet(bc_bottom); dt = _is_dirichlet(bc_top)
        rows = Int[]
        db && push!(rows, 1); dt && push!(rows, 2)
        Z = isempty(rows) ? Matrix{Float64}(I, size(A, 1), size(A, 1)) :
            nullspace(Matrix(d.Nb[rows, :]))
        return Main.ConsistentFactor(Z, factorize(Z' * A * Z))
    end
    function _vertical_solve!(col, h_a::Main.ConsistentFactor, rhs_mish::AbstractVector,
            mtile::ModelTile; dirichlet = nothing)
        d = mtile.solve_data
        b = d.M0' * (d.W .* rhs_mish)
        col.a .= h_a.Z * (h_a.F \ (h_a.Z' * b))
        return col
    end
end
println("# CONSISTENT constrained-Galerkin Helmholtz installed (probe monkeypatch)")
