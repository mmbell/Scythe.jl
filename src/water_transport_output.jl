# water_transport_output.jl -- the FV/DG water on the output grids.
#
# The FV/DG transport carries cell averages on SUB-CELLS (WT_NQ per spline cell and direction).
# The regular output grid has, by default, one point per spline cell EDGE, so it cannot hold the
# sub-cells one to one. Each regular point stands for its OUTPUT CELL: everything closer to it
# than to any other point (from midpoint to midpoint, cut at the domain ends). The value written is the
# volume mean of the sub-cells over that cell, each sub-cell weighted by the volume it shares
# with it. Consequences, for any output resolution:
#   - Σ (output cell volume × value) is the transport's domain content, to rounding;
#   - every value is a weighted mean of carried values: no new extremum, no new negative.
# The spline fields are point values at the same points, the centres of the output cells.
# `options[:netcdf_subcells]` also writes the sub-cells themselves (`write_netcdf_subcells`).

"""
    FVWOutputMap

The conservative map from an FV/DG patch's sub-cells to its regular output grid. The value at
output column `c` (Springsteel's flat order: i outer, j inner) and level `k` is
`Σ_p wh[p] Σ_q wz[q] · u[kz[q], ch[p]]` over `p in ph[c]:ph[c+1]-1`, `q in pz[k]:pz[k+1]-1`;
the weights are the shares of the output cell's volume and sum to one.

`cell_area` (output columns) and `cell_thickness` (output levels) are the volumes to integrate
the output with. A periodic direction has the seam at both ends: each of the two end points
holds the mean over the whole cell around the seam and counts half of it. `sub_area`,
`sub_thickness` are the same for the sub-cells. Areas: per metre of y on the x-z slice [m],
the full annulus on the axisymmetric cylinder [m²], [m²] on the 3-D grids.
"""
struct FVWOutputMap
    ph::Vector{Int}
    ch::Vector{Int}
    wh::Vector{Float64}
    pz::Vector{Int}
    kz::Vector{Int}
    wz::Vector{Float64}
    cell_area::Vector{Float64}
    cell_thickness::Vector{Float64}
    sub_area::Vector{Float64}
    sub_thickness::Vector{Float64}
end

# overlaps below this fraction of the sub-cell are rounding of a shared face, not volume
const FVW_OUT_SLIVER = 1.0e-10

# the regular output points of one axis (as `getRegularGridpoints`)
_fvw_out_points(lo, hi, n::Integer) = collect(LinRange(lo, hi, n))

"""
    _fvw_axis_map(ax::WTAxis, x; periodic = false) -> (ptr, idx, wgt, vol)

One axis of the map: for each output point `x[m]`, the sub-cells `idx[ptr[m]:ptr[m+1]-1]` its cell
shares volume with, their shares `wgt` (summing to one), and the cell's volume width `vol[m]`
inside the domain (`∫ dx`, or `∫ r dr` on a cylindrical axis).
"""
function _fvw_axis_map(ax::WTAxis, x::AbstractVector{Float64}; periodic::Bool = false)
    n = length(x)
    lo, hi = ax.xf[1], ax.xf[end]
    width(a, b) = ax.cylindrical ? 0.5 * (b - a) * (b + a) : b - a
    ptr = Int[1]; idx = Int[]; wgt = Float64[]; vol = Float64[]
    acc = zeros(ax.n)
    for m in 1:n
        a = m == 1 ? lo : 0.5 * (x[m-1] + x[m])
        b = m == n ? hi : 0.5 * (x[m] + x[m+1])
        push!(vol, width(a, b))
        parts = [(a, b)]
        if periodic && n > 1 && (m == 1 || m == n)       # the cell around the seam
            parts = [(lo, 0.5 * (x[1] + x[2])), (0.5 * (x[n-1] + x[n]), hi)]
        end
        fill!(acc, 0.0)
        for (p, q) in parts, i in 1:ax.n
            l = max(p, ax.xf[i]); r = min(q, ax.xf[i+1])
            r - l > FVW_OUT_SLIVER * (ax.xf[i+1] - ax.xf[i]) && (acc[i] += width(l, r))
        end
        s = sum(acc)
        for i in 1:ax.n
            acc[i] > 0.0 && (push!(idx, i); push!(wgt, acc[i] / s))
        end
        push!(ptr, length(idx) + 1)
    end
    return ptr, idx, wgt, vol
end

# The sectors of a ring of N points (first point at `org`) that the output sector `j` of `n_j`
# (centred on 2π(j-1)/n_j) shares angle with, and their shares.
function _fvw_ring_shares(j::Int, n_j::Int, N::Int, org::Float64)
    # u: the angle in ring sectors, the sector m (from 0) spanning [m, m+1]
    u0 = (2π * (j - 1.5) / n_j - org) * N / 2π + 0.5
    u1 = u0 + N / n_j
    ms = Int[]; ws = Float64[]
    for m in floor(Int, u0):(ceil(Int, u1) - 1)
        w = min(m + 1.0, u1) - max(Float64(m), u0)
        w > FVW_OUT_SLIVER || continue
        push!(ms, mod(m, N) + 1); push!(ws, w)
    end
    return ms, ws ./ sum(ws)
end

_fvw_spline_axis(b; cylindrical = false) =
    WTAxis(b.params.xmin, b.params.xmax, b.params.num_cells; cylindrical)
_fvw_axis_periodic(b) = b.params.BCL == Springsteel.CubicBSpline.PERIODIC

"""
    fvw_output_map(grid, model) -> FVWOutputMap

Build the map of `grid` (a patch whose `physical` holds the FV state) to its regular output
grid. A nested patch's map covers the patch as its file does, the collar included.
"""
function fvw_output_map(grid, model)
    gp = grid.params
    isb = first(grid.ibasis.data)
    x = _fvw_out_points(gp.iMin, gp.iMax, gp.i_regular_out)
    z = _fvw_out_points(gp.kMin, gp.kMax, gp.k_regular_out)
    ph = Int[1]; ch = Int[]; wh = Float64[]; area = Float64[]
    if fvw_rings(model.equation_set)
        g = fvw_ring_grid(grid, model)
        az = g.az
        n_j = gp.j_regular_out
        ip, ii, iw, iv = _fvw_axis_map(g.ar, x)
        for i in eachindex(x), j in 1:n_j
            for p in ip[i]:(ip[i+1]-1)
                r = ii[p]
                ms, ws = _fvw_ring_shares(j, n_j, g.N[r], g.org[r])
                for (m, w) in zip(ms, ws)
                    push!(ch, g.off[r] + m); push!(wh, iw[p] * w)
                end
            end
            push!(ph, length(ch) + 1); push!(area, iv[i] * 2π / n_j)
        end
        sub = copy(g.area)
    else
        cyl = fvw_cylindrical(model.equation_set)
        ax = _fvw_spline_axis(isb; cylindrical = cyl)
        az = _fvw_spline_axis(first(grid.kbasis.data))
        ip, ii, iw, iv = _fvw_axis_map(ax, x; periodic = _fvw_axis_periodic(isb))
        full = cyl ? 2π : 1.0
        if fvw_threeD(model.equation_set)
            jsb = first(grid.jbasis.data)
            ay = _fvw_spline_axis(jsb)
            y = _fvw_out_points(gp.jMin, gp.jMax, gp.j_regular_out)
            jp, ji, jw, jv = _fvw_axis_map(ay, y; periodic = _fvw_axis_periodic(jsb))
        else
            ay = WT_UNIT_AXIS
            jp, ji, jw, jv = [1, 2], [1], [1.0], [1.0]
        end
        for i in eachindex(x), j in eachindex(jv)
            for p in ip[i]:(ip[i+1]-1), q in jp[j]:(jp[j+1]-1)
                push!(ch, (ii[p] - 1) * ay.n + ji[q]); push!(wh, iw[p] * jw[q])
            end
            push!(ph, length(ch) + 1); push!(area, full * iv[i] * jv[j])
        end
        sub = [full * ax.v[i] * ay.h[j] for i in 1:ax.n for j in 1:ay.n]
    end
    pz, kz, wz, dz = _fvw_axis_map(az, z)
    size(grid.physical, 1) == length(sub) * az.n ||
        error("fvw_output_map: the patch has $(size(grid.physical, 1)) mish points, the sub-cells " *
              "are $(az.n) x $(length(sub))")
    return FVWOutputMap(ph, ch, wh, pz, kz, wz, area, dz, sub, copy(az.h))
end

"The volume mean of the sub-cell field `u` (nz, ncol) over output cell (`c`, `k`)."
@inline function fvw_output_mean(m::FVWOutputMap, u::AbstractMatrix, c::Int, k::Int)
    v = 0.0
    @inbounds for p in m.ph[c]:(m.ph[c+1]-1)
        s = 0.0
        for q in m.pz[k]:(m.pz[k+1]-1)
            s += m.wz[q] * u[m.kz[q], m.ch[p]]
        end
        v += m.wh[p] * s
    end
    return v
end

"The transport's content of the sub-cell field `u` (nz, ncol): Σ area · thickness · u."
fvw_subcell_integral(m::FVWOutputMap, u::AbstractMatrix) =
    sum(m.sub_area[c] * sum(m.sub_thickness[k] * u[k, c] for k in axes(u, 1)) for c in axes(u, 2))

"""
    fvw_subcell_state(grid, model, s; vapor_ref = nothing) -> Matrix{Float64}

The carried FV state of slot `s` as (nz, ncol): the value column of `grid.physical`, which holds
the FV state on the mish at every output. The vapor slot (the experimental `:fv`/`:dg` modes) is a
deviation from the reference vapor `vapor_ref.sub`, added back here.
"""
function fvw_subcell_state(grid, model, s::Int; vapor_ref = nothing)
    nz = grid.params.kDim
    u = reshape(grid.physical[:, s, 1], nz, :)
    (vapor_ref !== nothing && s == mc_slot(model.grid_params.vars, "rho_v")) &&
        (u .+= vapor_ref.sub)
    return u
end

"""
    fvw_regular_overwrite!(reg_phys, grid, model; map, vapor_ref = nothing)

The regular-grid output of an FV/DG run: the spline evaluation `reg_phys` of an FV slot is the
projected copy, not the model's water, so its value column is replaced by the mean of the
carried sub-cells over each output cell ([`FVWOutputMap`](@ref)): conservative, no new extremum.
The other slots are not touched. A no-op under `:spline`.

`vapor_ref = (; sub, reg)` (the reference vapor at the sub-cell levels and the output levels)
matters only where the vapor is an FV slot: the mean is taken of the TOTAL vapor and stored less
`reg`, so the total the writer forms is the mean of the totals.
"""
function fvw_regular_overwrite!(reg_phys::AbstractArray, grid, model;
                                map::Union{Nothing,FVWOutputMap} = nothing, vapor_ref = nothing)
    slots = fvw_fv_slots(model)
    isempty(slots) && return reg_phys
    m = map === nothing ? fvw_output_map(grid, model) : map
    n_k = length(m.cell_thickness)
    iv = mc_slot(model.grid_params.vars, "rho_v")
    for s in slots
        u = fvw_subcell_state(grid, model, s; vapor_ref)
        for c in eachindex(m.cell_area), k in 1:n_k
            v = fvw_output_mean(m, u, c, k)
            (vapor_ref !== nothing && s == iv) && (v -= vapor_ref.reg[k])
            reg_phys[(c-1)*n_k+k, s, 1] = v
        end
    end
    return reg_phys
end

"The file's variable name of each FV slot: `[(slot, name, units)]`. The slots hold densities."
function fvw_output_names(model)
    vars = model.grid_params.vars
    slots = fvw_fv_slots(model)
    ice = mc_ice_slot_indices(vars)
    named = Tuple{Int,String,String}[]
    for s in slots
        j = findfirst(==(s), ice)
        if j !== nothing
            push!(named, (s, MC_ICE_VARS[j], j % 4 == 1 ? "kg m-3" : j % 4 == 2 ? "m-3" : "m3 m-3"))
        elseif s == mc_optional_slot(vars, "n_r")
            push!(named, (s, "n_r", "m-3"))
        else
            push!(named, (s, only(n for n in ("rho_v", "rho_c", "rho_r") if mc_slot(vars, n) == s),
                          "kg m-3"))
        end
    end
    return named
end

"""
    write_netcdf_water_cells!(ds, map, grid, model, dimsh, dimz, n_i, n_j; vapor_ref) -> Nothing

What a reader needs to use the cell means of an FV/DG run's `<t>.nc`: the variables `cell_area` and
`cell_thickness` (mass = Σ cell_area · cell_thickness · density), and on every FV variable the
attributes `cell_methods`, `domain_integral` (the transport's own content), and `subcell_min` /
`subcell_max` (the extremes of the carried sub-cells, which the means do not reach).
"""
function write_netcdf_water_cells!(ds, m::FVWOutputMap, grid, model, dimsh, dimz, n_i::Int,
                                   n_j::Int; vapor_ref = nothing)
    slice = model.equation_set == "moist_compressible_XZ"
    v = NCDatasets.defVar(ds, "cell_area", Float64, dimsh)
    v.attrib["units"] = slice ? "m" : "m2"
    v.attrib["long_name"] = "horizontal area of the output cell around each point" *
                            (slice ? " (per metre of y)" : "")
    v.attrib["comment"] = "water content = sum(cell_area * cell_thickness * density). At the two " *
        "ends of a periodic direction the density is the mean over the whole cell around the seam " *
        "and each end counts half of it."
    v[:] = length(dimsh) == 2 ? _to_ij(m.cell_area, n_i, n_j) : m.cell_area
    v = NCDatasets.defVar(ds, "cell_thickness", Float64, (dimz,))
    v.attrib["units"] = "m"
    v.attrib["long_name"] = "depth of the output cell around each level"
    v[:] = m.cell_thickness
    for (s, name, _) in fvw_output_names(model)
        u = fvw_subcell_state(grid, model, s; vapor_ref)
        a = ds[name].attrib
        a["cell_methods"] = "area: height: mean (the transport's sub-cells, over the output cell)"
        a["domain_integral"] = fvw_subcell_integral(m, u)
        a["subcell_min"] = minimum(u); a["subcell_max"] = maximum(u)
    end
    return nothing
end

"""
    write_netcdf_subcells(ds, map, grid, model; vapor_ref) -> Nothing

`options[:netcdf_subcells]`: the group `subcells` of `<t>.nc`, every carried value of every FV
variable under its own name. Dimensions `(x, z)` on the slice and the axisymmetric cylinder,
`(x, y, z)` on the box and `(column, z)` on the RLR cylinder, whose rings differ in length (the
column's `radius`, `azimuth` and `ring` are given). The coordinates are the mish points; `cell_area`
and `cell_thickness` are the sub-cells' own.
"""
function write_netcdf_subcells(ds, m::FVWOutputMap, grid, model; vapor_ref = nothing)
    g = NCDatasets.defGroup(ds, "subcells")
    g.attrib["description"] = "the finite-volume/DG water on the transport's own sub-cells"
    pts = getGridpoints(grid)
    nz = length(m.sub_thickness); ncol = length(m.sub_area)
    put(name, d, a, units, long) = begin
        v = NCDatasets.defVar(g, name, eltype(a), d)
        v.attrib["units"] = units; v.attrib["long_name"] = long
        v[:] = a
    end
    NCDatasets.defDim(g, "z", nz)
    aunits = model.equation_set == "moist_compressible_XZ" ? "m" : "m2"
    if fvw_rings(model.equation_set)
        NCDatasets.defDim(g, "column", ncol)
        dimsh = ("column",); shape = (ncol,)
        put("radius", dimsh, pts[1:nz:end, 1], "m", "radius of the column")
        put("azimuth", dimsh, rad2deg.(pts[1:nz:end, 2]), "degrees", "azimuth of the column")
        N = fvw_ring_grid(grid, model).N
        put("ring", dimsh, Int32.(reduce(vcat, [fill(i, n) for (i, n) in enumerate(N)])), "1",
            "ring of the column, counted from the inner edge")
    elseif fvw_threeD(model.equation_set)
        y = first(grid.jbasis.data).mishPoints; ny = length(y); nx = ncol ÷ ny
        NCDatasets.defDim(g, "x", nx); NCDatasets.defDim(g, "y", ny)
        dimsh = ("x", "y"); shape = (nx, ny)
        put("x", ("x",), pts[1:(ny*nz):end, 1], "m", "horizontal coordinate")
        put("y", ("y",), collect(Float64, y), "m", "second horizontal coordinate")
    else
        NCDatasets.defDim(g, "x", ncol)
        dimsh = ("x",); shape = (ncol,)
        put("x", ("x",), pts[1:nz:end, 1], "m",
            fvw_cylindrical(model.equation_set) ? "radius" : "horizontal coordinate")
    end
    put("z", ("z",), pts[1:nz, end], "m", "height")
    # (nz, ncol) in the mish order (z fastest, then y, then x) -> (columns..., z)
    lay(a, tail...) = length(shape) == 2 ?
        permutedims(reshape(a, tail..., shape[2], shape[1]), isempty(tail) ? (2, 1) : (3, 2, 1)) :
        (isempty(tail) ? a : permutedims(a))
    put("cell_area", dimsh, lay(m.sub_area), aunits, "horizontal area of the sub-cell column")
    put("cell_thickness", ("z",), m.sub_thickness, "m", "depth of the sub-cell")
    for (s, name, units) in fvw_output_names(model)
        v = NCDatasets.defVar(g, name, Float64, (dimsh..., "z"); deflatelevel = 4, shuffle = true)
        v.attrib["units"] = units
        v.attrib["long_name"] = "$(name), the carried sub-cell mean"
        a = lay(fvw_subcell_state(grid, model, s; vapor_ref), nz)
        length(shape) == 2 ? (v[:, :, :] = a) : (v[:, :] = a)
    end
    return nothing
end
