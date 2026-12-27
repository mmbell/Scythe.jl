# box_grid.jl -- the grids of the 3-D Cartesian box (RRR) without the memory nothing reads.
#
# `Springsteel.createGrid` gives an RRR grid one `Spline1D` object per (j, k), (i, k) and (i, j)
# line and variable, each with its own factors and work vectors. All of a variable's lines in one
# direction have the same parameters, and every RRR transform uses a line's spline as serial work
# space: load it, solve, evaluate, copy out, then the next line (the threaded transforms split by
# VARIABLE). So one object per variable and direction gives bitwise the same transforms. On the
# production box (150 x 150 x 50 cells, 24 variables) the separate objects are 5.6 million
# splines, tens of GB, on every process that builds the patch.
#
# `physical = false` leaves the grid's physical array empty (0 rows), for a grid used only for its
# parameters, its splines and its spectral coefficients: a worker's replica of the patch, whose
# physical array would be as large as the loop master's.
#
# Any grid the sharing is not proven for (another geometry, positivity bounds, inhomogeneous wall
# data) is `createGrid`'s.

# the fields of the grid parameters `compute_derived_params` derives from the others
const _BOX_DERIVED = (:num_cells_i, :iDim, :b_iDim, :jDim, :b_jDim, :kDim, :b_kDim, :spectralIndexR,
                      :patchOffsetR, :i_regular_out, :j_regular_out, :k_regular_out)

# `gp` with other cell counts, its derived fields derived again
function _box_resized(gp::SpringsteelGridParameters; num_cells = gp.num_cells,
                      num_cells_j = gp.num_cells_j, num_cells_k = gp.num_cells_k)
    kept = (f => getfield(gp, f) for f in fieldnames(SpringsteelGridParameters)
            if !(f in _BOX_DERIVED) && !(f in (:num_cells, :num_cells_j, :num_cells_k)))
    return SpringsteelGridParameters(; kept..., num_cells, num_cells_j, num_cells_k)
end

_box_shares(gp::SpringsteelGridParameters) = gp.geometry == "RRR" && isempty(gp.positivity)

"""
    box_grid(gp; physical = true) -> SpringsteelGrid

`createGrid(gp)`, except that an RRR grid holds one spline object per variable and direction
(bitwise the same transforms; see the file header) and, with `physical = false`, no physical array.
"""
function box_grid(gp0::SpringsteelGridParameters; physical::Bool = true)
    _box_shares(gp0) || return createGrid(gp0)
    gp = Springsteel.compute_derived_params(gp0)
    # a 4 x 4 x 4-cell grid of the same configuration: `createGrid`'s own validation, and its
    # choice of filter length and boundary conditions per variable and direction
    small = createGrid(_box_resized(gp; num_cells = 4, num_cells_j = 4, num_cells_k = 4))
    nv = length(values(gp.vars))
    line(basis, v, n) = let p = basis.data[1, 1, v].params
        CubicBSpline.Spline1D(CubicBSpline.SplineParameters(; xmin = p.xmin, xmax = p.xmax,
            num_cells = n, mubar = p.mubar, quadrature = p.quadrature, l_q = p.l_q,
            BCL = p.BCL, BCR = p.BCR))
    end
    I = [line(small.ibasis, v, gp.num_cells) for v in 1:nv]
    J = [line(small.jbasis, v, gp.num_cells_j) for v in 1:nv]
    K = [line(small.kbasis, v, gp.num_cells_k) for v in 1:nv]
    any(s -> s._ahat_bc, Iterators.flatten((I, J, K))) && return createGrid(gp0)
    shared(S, n1, n2) = Springsteel.SplineBasisArray(
        CubicBSpline.Spline1D[S[v] for _ in 1:n1, _ in 1:n2, v in 1:nv])
    return typeof(small)(gp, shared(I, gp.b_jDim, gp.b_kDim), shared(J, gp.iDim, gp.b_kDim),
                         shared(K, gp.iDim, gp.jDim),
                         zeros(Float64, gp.b_iDim * gp.b_jDim * gp.b_kDim, nv),
                         zeros(Float64, physical ? gp.iDim * gp.jDim * gp.kDim : 0, nv, 7))
end

"""
    TileShape(params, spectral, physical)

A tile of the patch as the loop master needs it: its grid parameters and the sizes of its arrays.
"""
struct TileShape
    params::SpringsteelGridParameters
    spectral::Tuple{Int,Int}
    physical::Tuple{Int,Int,Int}
end
TileShape(t::AbstractGrid) = TileShape(t.params, size(t.spectral), size(t.physical))

"""
    tile_shapes(patch, num_tiles) -> Vector{TileShape}

`calcTileSizes(patch, num_tiles)` without building the tiles where they are not used (together
they are a second patch). The box is tiled in i alone, and its i split does not depend on j or k,
so the tiles are taken from the same patch with 4 x 4 cells in j and k.
"""
function tile_shapes(patch::AbstractGrid, num_tiles::Int)
    gp = patch.params
    _box_shares(gp) || return [TileShape(t) for t in calcTileSizes(patch, num_tiles)]
    thin = calcTileSizes(box_grid(_box_resized(gp; num_cells_j = 4, num_cells_k = 4)), num_tiles)
    return map(thin) do t
        p = Springsteel.compute_derived_params(_box_resized(t.params;
                num_cells_j = gp.num_cells_j, num_cells_k = gp.num_cells_k))
        nv = length(values(p.vars))
        TileShape(p, (p.b_iDim * p.b_jDim * p.b_kDim, nv), (p.iDim * p.jDim * p.kDim, nv, 7))
    end
end

"""
    load_checkpoint_spectral(path) -> SpringsteelGrid

`load_grid(path)` for a restart, which reads the archive's parameters and spectral coefficients
only: on the box the grid's physical array is empty and the archive's is not read.
"""
function load_checkpoint_spectral(path::String)
    gp, spectral = JLD2.jldopen(path, "r") do f
        Springsteel._upgrade_params(f["params"]), f["spectral"]
    end
    _box_shares(gp) || return load_grid(path)
    grid = box_grid(gp; physical = false)
    grid.spectral .= spectral
    return grid
end

# whether an archive's grid has the patch's gridpoints (a box archive is loaded without its
# physical array, whose size its parameters give)
_same_points(loaded::AbstractGrid, patch::AbstractGrid) = _box_shares(loaded.params) ?
    all(getfield(loaded.params, f) == getfield(patch.params, f) for f in (:iDim, :jDim, :kDim)) :
    size(loaded.physical) == size(patch.physical)
