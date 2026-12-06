# test_rrr_census.jl -- the horizontal quadrature of every census / budget integral on the
# 3-D Cartesian box (RRR). The tile's column weights (`EnergyBudget.wx`, `wxn`) feed the energy
# census, the energy budget rows, the water-anchor ledger (MC_W_*, the FV surface flux), the
# lobe rows and the refit rows; `domain_integral` (benchmarks/common/diagnostics.jl) feeds
# `conservation_drift`. On the box a column (i, j) carries the x AND the y Gauss weight.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
include(joinpath(@__DIR__, "..", "benchmarks", "common", "diagnostics.jl"))
include("fvw_model_fixtures.jl")

@testset "census quadrature on the 3-D box (RRR)" begin
    tmp = mktempdir()
    model, patch, pts, col = fvm_model(tmp, "census"; rrr = true, fv = false)
    fvm_seed!(patch, pts, model, col; rrr = true)
    hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, patch, model, hrm)
    eb = mt.ebudget
    gp = model.grid_params
    kDim = gp.kDim
    Lx = gp.iMax - gp.iMin; Ly = gp.jMax - gp.jMin; Lz = gp.kMax - gp.kMin
    ncol = size(patch.physical, 1) ÷ kDim
    @test length(eb.wx) == ncol
    xc = [pts[(c - 1) * kDim + 1, 1] for c in 1:ncol]
    yc = [pts[(c - 1) * kDim + 1, 2] for c in 1:ncol]
    # the integral of a constant is the area; of a y-varying polynomial (degree <= 5 per
    # direction: the 3-point Gauss rule per cell is exact) its analytic integral
    @test sum(eb.wx) ≈ Lx * Ly rtol = 1e-13
    f(x, y) = (x / Lx) * (1.0 + 3.0 * (y / Ly)^2)
    exact = Lx * Ly * 0.5 * (1.0 + 1.0)            # ∫x/Lx = Lx/2; ∫(1+3y²/Ly²) = 2 Ly
    @test sum(eb.wx .* f.(xc, yc)) ≈ exact rtol = 1e-13
    # the tile-normalized weights give the domain MEAN of a y-only field
    g(y) = (y / Ly)^4
    @test sum(eb.wxn .* g.(yc)) ≈ 1 / 5 rtol = 1e-13
    # the energy-budget rows' domain mean (the raw weights across tiles)
    snaps = [(; offset = 0, dR = zeros(Scythe.EB_NSTAGE, ncol), dX = zeros(Scythe.EB_NSTAGE, ncol),
               actualR = g.(yc), actualX = zeros(ncol), wx = copy(eb.wx), nsteps = [1], ts = 1.0)]
    rows = Scythe.energy_budget_rows(snaps)
    act = rows[findfirst(r -> r.stage == "actual", rows)]
    @test act.dR_dt_Wm2 ≈ 1 / 5 rtol = 1e-13
    # the benchmark integral (`conservation_drift`): a constant is the box volume, a field
    # varying in y and z its analytic integral
    @test domain_integral(fill(2.0, kDim, ncol), model) ≈ 2.0 * Lx * Ly * Lz rtol = 1e-12
    zc = pts[1:kDim, end]
    F = [(yc[c] / Ly)^2 * (zc[k] / Lz) for k in 1:kDim, c in 1:ncol]
    @test domain_integral(F, model) ≈ Lx * Ly * Lz / 6 rtol = 1e-12
end

@testset "census weights unchanged on the slice and the axisymmetric cylinder" begin
    tmp = mktempdir()
    for (tag, kw) in (("xz", (;)), ("axi", (; axisym = true)))
        model, patch, pts, col = fvm_model(tmp, "cw$(tag)"; fv = false, kw...)
        fvm_seed!(patch, pts, model, col; kw...)
        hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
        mt = createModelTile(patch, patch, model, hrm)
        eb = mt.ebudget; gp = model.grid_params; kDim = gp.kDim
        cyl = tag != "xz"
        # the formula before the box's y weight existed, bit for bit
        old = [Scythe._eb_horizontal_weight(gp, Float64(pts[(c - 1) * kDim + 1, 1]), cyl)
               for c in 1:length(eb.wx)]
        @test eb.wx == old
    end
end

# The RLR cylinder: every ring is a uniform periodic line of N_i = 4 + 4 i points, so a point's
# area weight is the radial Gauss weight x r x 2π/N_i (the ring's Parseval weight, as Springsteel's
# radial-weight transform uses); the census then integrates over the disc.
@testset "census quadrature on the RLR cylinder" begin
    tmp = mktempdir()
    model, patch, pts, col = fvm_model(tmp, "cwrlr"; fv = false, rlr = true)
    fvm_seed!(patch, pts, model, col; rlr = true)
    hrm = sparse(Int64[], Int64[], Float64[], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, patch, model, hrm)
    eb = mt.ebudget; gp = model.grid_params; kDim = gp.kDim
    ncol = length(eb.wx)
    rc = [pts[(c - 1) * kDim + 1, 1] for c in 1:ncol]
    lc = [pts[(c - 1) * kDim + 1, 2] for c in 1:ncol]
    R = gp.iMax
    @test sum(eb.wx) ≈ pi * R^2 rtol = 1e-13                            # the disc area
    f(r, l) = (r / R)^2 * (1.0 + cos(l) + 0.5 * sin(2l))
    @test sum(eb.wxn .* f.(rc, lc)) ≈ 0.5 rtol = 1e-12                  # its disc mean
    # the benchmark integral: a constant is the cylinder's volume
    @test domain_integral(fill(3.0, kDim, ncol), model) ≈ 3.0 * pi * R^2 * (gp.kMax - gp.kMin) rtol = 1e-12
    # each ring's weights are equal and sum to 2π w(r) r
    for r in unique(rc)
        w = eb.wx[rc .== r]
        @test all(==(w[1]), w)
        @test sum(w) ≈ 2pi * Scythe._eb_horizontal_weight(gp, r, true) rtol = 1e-14
    end
end
