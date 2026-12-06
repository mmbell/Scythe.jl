# Per-solve cost and allocation of the vertical SI Helmholtz: row replacement (default) vs the
# constrained Galerkin (options[:si_constrained_galerkin]), O01 vertical (100 cells, 25 km).
# Interleaved repetitions in one process, so machine load affects both arms alike; still only a
# ratio, not an absolute timing.
using Scythe, Springsteel, SparseArrays, Printf, LinearAlgebra
BLAS.set_num_threads(1)
push!(ARGS, "ztop=25000", "ni=1", "lqv=2")
include(joinpath(@__DIR__, "si_setup.jl"))
d = mtile.solve_data
Pxi = mtile.mc_ref_diag.Pxi_prof
tt = 1.25 * ts
h_rr = Scythe.calc_Helmholtz_semiimplicit_matrix(mtile.tile, model, Pxi, tt)
h_cg = Scythe._assemble_spline_matrix_constrained(d, (tt^2) .* Pxi, -1.0, true, true)
col = Scythe.scratch_column(mtile, vars["w"])
rhs = sin.(0.37 .* (1:size(d.M0, 1)))
Scythe._vertical_solve!(col, h_rr, rhs, mtile); Scythe._vertical_solve!(col, h_cg, rhs, mtile)
a_rr = @allocated Scythe._vertical_solve!(col, h_rr, rhs, mtile)
a_cg = @allocated Scythe._vertical_solve!(col, h_cg, rhs, mtile)
n = 20000
trr = 0.0; tcg = 0.0
for rep in 1:5
    global trr += @elapsed for i in 1:n; Scythe._vertical_solve!(col, h_rr, rhs, mtile); end
    global tcg += @elapsed for i in 1:n; Scythe._vertical_solve!(col, h_cg, rhs, mtile); end
end
println(@sprintf("b_kDim=%d  row-replacement %.2f us/solve (%d B alloc)  constrained %.2f us/solve (%d B alloc)  ratio %.2f",
                 size(d.M0, 2), 1e6 * trr / (5n), a_rr, 1e6 * tcg / (5n), a_cg, tcg / trr))
