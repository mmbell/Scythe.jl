# water_transport.jl -- sub-cell finite-volume transport of the water species on the mish.
#
# Design: reference/Scythe_hydrometeor_transport_design.tex (scheme B, staged plan item 1-3) and
# the implementation addendum reference/Scythe_hydrometeor_transport_implementation.tex.
#
# THE SUB-CELL GRID. Each spline cell of width Δ holds three Gauss-Legendre points (the mish).
# The three values are read as the MEANS of three contiguous sub-cells of widths ω_q Δ
# (ω = 5/18, 8/18, 5/18), so the FV total Σ_i h_i ρ_i is exactly the model's quadrature integral.
# On the x-z slice the sub-cells are the tensor product, area h_x h_z.
#
# THE METRIC. The horizontal direction is Cartesian x (the x-z slice) or the radius r of the
# axisymmetric cylinder (`WTAxis(...; cylindrical = true)`). Per unit length in y, or per radian
# of azimuth, a sub-cell has volume v_i h_k, its two horizontal faces areas a_f h_k and its two
# vertical faces area v_i: Cartesian a_f = 1, v_i = h_i; cylindrical a_f = r_f (zero on the
# axis) and v_i = ω_q Δ r_i, the radial Gauss weight times the mish radius, which is the model's
# own quadrature of ∫ r dr (exact on each spline cell; the sub-cell split is the quadrature's,
# as the Cartesian widths are), and the radial sub-faces are placed so that each sub-cell's
# geometric ∫ r dr IS v_i (`WTAxis`). The horizontal ledgers (Gx, Fx) hold AREA-WEIGHTED fluxes a_f F
# and the vertical ones (Gz, Fz, Fs) flux densities, so every update is
#   ∂ρ/∂t = −(Fx_{f+1} − Fx_f)/v_i − (Fz_{k+1} − Fz_k)/h_k,
# the Cartesian expression with h_i → v_i: no 1/r appears anywhere, and the axis face carries
# exactly zero (a zero-area wall). The column operators (sedimentation, vertical diffusion)
# act on one sub-column and need no metric; the totals weight by v_i h_k.
#
# ARRAY LAYOUT. Every field is an (nz, ncol) matrix: k (vertical sub-cell) runs fastest, the
# sub-column c is the outer index. On the slice c = i, the RiRk mish row order g = (i-1)*kDim + k,
# so a mish column `v[colstart:colend]` is `reshape(v, kDim, iDim)[:, i]` with no copy. On the 3-D
# Cartesian box (RRR) c = (i-1)*ny + j, the RRR mish order g = ((i-1)*jDim + j-1)*kDim + k, so the
# same reshape holds with ncol = iDim*jDim (`WTGrid`).
#
# THE 3-D BOX. A third direction y on the same ledger: tensor sub-cells of volume h_x h_y h_z,
# y-face ledgers beside the x ones, the same per-direction reconstruction (limited PLM, or the DG
# line residual) and the same UNSPLIT update (every face flux of a stage from the same stage
# state, one divergence), so every bound of the slice carries over with the outflow sums taken
# over six faces. The horizontal mass closure becomes a correction potential on the column
# integrals (`WTPoisson`).
#
# WHAT IS TRANSPORTED. Each water moment ρ_m (a density: kg m⁻³, or m⁻³ for a number) moves with
# the dry-air MASS FLUX G (kg m⁻² s⁻¹) at the sub-cell faces in mixing-ratio form,
# F_m = G · q_m^face with q_m = ρ_m/ρ_d, plus (vertical only) the sedimentation flux
# W_m ρ_d q_m^face taken from the cell ABOVE the face (W_m ≥ 0 is the fall speed). G is diagnosed
# by `wt_mass_closure!` so that its divergence is the dry density's ACTUAL increment over the step:
# a constant mixing ratio then stays constant to rounding (the tracer/dry-mass consistency).
#
# THE FLUX INTERFACE. A stage computes face fluxes into `Fx[m]` (nz, nx+1) and `Fz[m]` (nz+1, nx)
# and nothing else; the update is the flux divergence. A different reconstruction (PPM, WENO) or a
# DG-P2 element residual written as sub-cell fluxes (the cumulative-sum identity of the design
# note, Eq. DG-is-FV) slots in by filling the same two arrays, and a troubled-cell fallback blends
# two such ledgers face by face. `reconstruction` selects the reconstruction; only `:plm` and the
# first-order `:upwind` exist today.
#
# TIME. SSP-RK3 (Shu-Osher) with the step-mean mass flux G held over the step and the dry density
# varying linearly between ρ_d^a and ρ_d^a − Δt ∇·G at the stage times 0, Δt, Δt/2, which makes
# constant-q preservation exact through the stages.
#
# POSITIVITY. Under forward Euler each sub-cell's new value is a non-negative combination of old
# ones provided the outflow Courant number is ≤ 1/2 (`wt_courant`); SSP-RK3 keeps it. The limited
# PLM face value lies in [0, 2 q_i]. Nothing is clipped anywhere: the step refuses to run above the
# bound instead (`wt_ssprk3!` errors).
#
# MOMENT FAMILIES (Morrison et al. 2016 scaled-flux transport). The advective flux of every
# non-lead moment of a family is its donor's content times the lead's OUTFLOW FRACTION through the
# face, F_n = n^up (F_q/q^up), so the ratio of the updated cell is a convex combination of its
# donors' ratios (its own prior content included). A donor whose lead mass is a HOLE -- not a
# normal positive number (≤ 0, or subnormal, where F_q/q^up is not resolvable) -- sends no moment
# of the family. Sedimentation: each moment falls at its own moment-weighted speed (physical size
# sorting) with the LEAD's face shape (`_wt_sed_fluxes!`). Only the lead is reconstructed.
#
# No literal 3 is used as a trailing index (test/test_slot3_audit.jl): the third Gauss weight is
# `begin + 2`.

# The sub-cell grids and their work spaces: the tensor grids of this file (`WTGrid`, `WTWork`:
# the x-z slice, the axisymmetric cylinder, the 3-D box) and the RLR ring grid
# (src/water_transport_rlr.jl: `WTRingGrid`, `WTRingWork`). The column-local operators (the
# stage update, the vertical diffusion, the trace floor, the totals) take either.
abstract type WTAbstractGrid end
abstract type WTAbstractWork end

"""
    WTAxis

One direction of the sub-cell grid: `n` sub-cells of widths `h`, faces `xf` (n+1), centroids
`xc`, the Gauss (mish) points `xg`, and whether the direction is periodic; and its metric: the
face area factors `a` (n+1) and the volume widths `v` (n) — `a = 1`, `v = h` (Cartesian), or
`a_f = r_f`, `v_i = ω_q Δ r_i` (`cylindrical`: the radius of an axisymmetric cylinder; see the
constructor). `lf` (3, n+1) holds the P2 interpolation weights of each interior sub-cell face
from its cell's three Gauss values (cylindrical only; 0x0 Cartesian, whose faces sit at the
fixed η = 5/18, 13/18). Only the horizontal axis of a [`WTGrid`](@ref) may be cylindrical.

The reconstruction's centroid gaps and donor offsets are formed ONCE here (`_wt_axis_gaps`), with
the periodic seam's `+ L`: `dm[i]`, `dp[i]` the gaps to the left and right neighbour's centroid
(`_wt_plm_s`, `_wt_rslope`), `dof[f]`, `dob[f]` the offset of face f from its left / right donor's
centroid (`_wt_doff`). A transport tile's axis (src/water_transport_tile.jl) copies them from its
patch axis, so a sub-cell next to the seam forms the identical value on a tile.
"""
struct WTAxis
    n::Int
    h::Vector{Float64}
    xf::Vector{Float64}
    xc::Vector{Float64}
    xg::Vector{Float64}
    periodic::Bool
    L::Float64
    cylindrical::Bool
    a::Vector{Float64}
    v::Vector{Float64}
    lf::Matrix{Float64}
    dm::Vector{Float64}
    dp::Vector{Float64}
    dof::Vector{Float64}
    dob::Vector{Float64}
end

# The axis with its gaps formed from its centroids and faces (the expressions the reconstruction
# helpers evaluated before they were stored, so every value is the same Float64).
WTAxis(n::Int, h, xf, xc, xg, periodic::Bool, L::Real, cylindrical::Bool, a, v, lf) =
    WTAxis(n, h, xf, xc, xg, periodic, Float64(L), cylindrical, a, v, lf,
           _wt_axis_gaps(n, xf, xc, periodic, Float64(L))...)

function _wt_axis_gaps(n::Int, xf, xc, periodic::Bool, L::Float64)
    dm = Vector{Float64}(undef, n); dp = Vector{Float64}(undef, n)
    for i in 1:n
        im = i == 1 ? n : i - 1
        ip = i == n ? 1 : i + 1
        dm[i] = i == 1 ? (xc[i] - xc[n] + L) : (xc[i] - xc[im])
        dp[i] = i == n ? (xc[1] + L - xc[i]) : (xc[ip] - xc[i])
    end
    dof = Vector{Float64}(undef, n + 1); dob = Vector{Float64}(undef, n + 1)
    for f in 1:(n+1)
        iu = f == 1 ? n : f - 1                 # the forward (left) donor
        d = xf[f] - xc[iu]
        (periodic && f == 1) && (d = xf[f] + L - xc[iu])
        dof[f] = d
        iu = f == n + 1 ? 1 : f                 # the backward (right) donor
        d = xf[f] - xc[iu]
        (periodic && f == n + 1) && (d = xf[f] - L - xc[iu])
        dob[f] = d
    end
    return dm, dp, dof, dob
end

const WT_GAUSS_ETA = (0.5 - sqrt(15.0) / 10, 0.5, 0.5 + sqrt(15.0) / 10)
const WT_GAUSS_W = (5.0 / 18, 8.0 / 18, 5.0 / 18)
# the Gauss points (sub-cells) per spline cell, Springsteel's `mubar`; the P2 element formulas
# below are written for three, and new code names the count rather than writing the number
const WT_NQ = length(WT_GAUSS_W)

"""
    WTAxis(xmin, xmax, num_cells; periodic = false, cylindrical = false)

The sub-cell axis of a uniform spline direction with three Gauss points per cell (Springsteel's
`mubar = 3`, `:gauss`). The sub-cell widths are the quadrature weights times the cell width, so
`sum(h) == xmax - xmin` and `Σ h f(xg)` is the spline's own quadrature of `f`.

`cylindrical = true`: the axis is the radius r ≥ 0 of an axisymmetric cylinder (`xmin ≥ 0`,
not periodic). The volume widths are the model's radial quadrature weights,
`v_i = ω_q Δ r_i` (`r_i` the mish radius), so `Σ v f(xg)` is the model's quadrature of `∫ f r dr`
and each spline cell's `Σ v` is its exact `∫ r dr` (Gauss is exact on `r`). The sub-cell FACES
are placed where the enclosed area matches: inside spline cell `[r_L, r_L + Δ]`,
`r_{f+1}² = r_f² + 2 v_i` from `r_L`, so `v_i = (r_{f+1}² − r_f²)/2` is also the geometric
`∫ r dr` of the sub-cell, the cell faces are the spline cell faces, and the face area factors
are the face radii, `a_f = r_f` (zero on the axis when `xmin = 0`). The sub-faces sit inside the
Cartesian ones by `O(Δ²/r)` (on the axis cell 0.250Δ, 0.712Δ instead of 0.278Δ, 0.722Δ); with
the Cartesian faces and the quadrature volumes the axis sub-cell's radial divergence was 23 %
off the dynamics' (measured: the closure's vertical flux 27 % off ρ_d w on the axis column).
Cartesian: `a = 1`, `v = h`.
"""
function WTAxis(xmin::Real, xmax::Real, num_cells::Integer; periodic::Bool = false,
                cylindrical::Bool = false)
    if cylindrical
        xmin >= 0 || throw(ArgumentError("a cylindrical (radial) axis needs xmin >= 0, got $(xmin)"))
        periodic && throw(ArgumentError("a cylindrical (radial) axis cannot be periodic"))
    end
    Δ = (xmax - xmin) / num_cells
    n = 3 * num_cells
    h = Vector{Float64}(undef, n)
    xg = Vector{Float64}(undef, n)
    for j in 1:num_cells, q in 1:3
        i = 3 * (j - 1) + q
        h[i] = WT_GAUSS_W[q] * Δ
        xg[i] = xmin + (j - 1) * Δ + WT_GAUSS_ETA[q] * Δ
    end
    xf = Vector{Float64}(undef, n + 1)
    xf[1] = xmin
    if cylindrical
        v = h .* xg
        lf = zeros(3, n + 1)
        for j in 1:num_cells
            rL = xmin + (j - 1) * Δ
            r = rL
            for q in 1:3
                i = 3 * (j - 1) + q
                r = q < 3 ? sqrt(r * r + 2 * v[i]) : rL + Δ
                xf[i+1] = r
                if q < 3              # the interior sub-face's P2 weights from the cell's nodes
                    η = (r - rL) / Δ
                    for p in 1:3
                        lf[p, i+1] = _wt_lag(p, η)
                    end
                end
            end
        end
        xf[end] = xmax
        h = diff(xf)
        a = copy(xf)
    else
        for i in 1:n
            xf[i+1] = xf[i] + h[i]
        end
        xf[end] = xmax
        a = ones(n + 1)
        v = copy(h)
        lf = zeros(0, 0)
    end
    xc = [0.5 * (xf[i] + xf[i+1]) for i in 1:n]
    return WTAxis(n, h, xf, xc, xg, periodic, Float64(xmax - xmin), cylindrical, a, v, lf)
end

"""
    WTGrid(ax, az)
    WTGrid(ax, ay, az)

The tensor-product sub-cell grid: the x-z slice or the axisymmetric r-z half-plane (`ax`
horizontal, Cartesian or cylindrical; `az` vertical, Cartesian), or the 3-D Cartesian box
(`ax`, `ay` horizontal, `az` vertical, all Cartesian: the RRR grid). The vertical axis's first
face is the ground, its last the lid.

LAYOUT. A sub-column is indexed `c = (i-1)·ny + j` -- the RRR mish order (k fastest, then j,
then i), and `c = i` on the slice, where `ny = 1` -- and every cell field is an (nz, ncol)
matrix, so a patch mish vector is `reshape(v, nz, ncol)` with no copy. The x faces of row j are
`(f-1)·ny + j`, f = 1..nx+1 (ledgers (nz, (nx+1)·ny)); the y faces of slab i are
`(i-1)·(ny+1) + f`, f = 1..ny+1 (ledgers (nz, nx·(ny+1)); empty on the slice); the z faces are
(nz+1, ncol). On the slice every index reduces to the 2-D one, and `ay` is a unit placeholder
that no kernel reads.
"""
struct WTGrid <: WTAbstractGrid
    ax::WTAxis
    az::WTAxis
    nx::Int
    nz::Int
    ay::WTAxis
    ny::Int
    ncol::Int
    threeD::Bool
end
const WT_UNIT_AXIS = WTAxis(1, [1.0], [0.0, 1.0], [0.5], [0.5], false, 1.0, false, [1.0, 1.0],
                            [1.0], zeros(0, 0))
function WTGrid(ax::WTAxis, az::WTAxis)
    az.cylindrical && throw(ArgumentError("the vertical sub-cell axis cannot be cylindrical"))
    return WTGrid(ax, az, ax.n, az.n, WT_UNIT_AXIS, 1, ax.n, false)
end
function WTGrid(ax::WTAxis, ay::WTAxis, az::WTAxis)
    (ax.cylindrical || ay.cylindrical || az.cylindrical) &&
        throw(ArgumentError("the 3-D sub-cell grid is the Cartesian box (RRR): no axis may be " *
                            "cylindrical (the RLR ring-wise form is a different grid)"))
    return WTGrid(ax, az, ax.n, az.n, ay, ay.n, ax.n * ay.n, true)
end

# index maps of the layout (see `WTGrid`)
@inline _wt_c(g::WTGrid, i::Int, j::Int) = (i - 1) * g.ny + j
@inline _wt_fx(g::WTGrid, f::Int, j::Int) = (f - 1) * g.ny + j
@inline _wt_fy(g::WTGrid, i::Int, f::Int) = (i - 1) * (g.ny + 1) + f
@inline function _wt_ij(g::WTGrid, c::Int)
    i = (c - 1) ÷ g.ny + 1
    return i, c - (i - 1) * g.ny
end
_wt_nfx(g::WTGrid) = (g.nx + 1) * g.ny
_wt_nfy(g::WTGrid) = g.threeD ? g.nx * (g.ny + 1) : 0
# the left/right neighbour of sub-cell i on an axis of n (0 = a wall)
@inline _wt_left(i::Int, n::Int, per::Bool) = i == 1 ? (per ? n : 0) : i - 1
@inline _wt_right(i::Int, n::Int, per::Bool) = i == n ? (per ? 1 : 0) : i + 1

"""
    WTOpenFace

One OPEN x face of a sub-cell grid cut by a nest interface: the face of the nest condensate
register (src/water_transport_nest.jl; implementation note, "the register"). The sub-columns
beyond it (`frozen`, a whole number of spline cells) are not transported: they hold the other
patch's state (a parent's collar, restricted from the child; a child's ghost cell, prolonged
from the parent) and serve only as the limiter neighbour of the active end sub-column `cell`.

  * `side`: `+1` when the face is the RIGHT end of the active range (outward = `+x`), `-1` the
    LEFT end (outward = `-x`).
  * `free`: the patch's own closure decides the face's dry-air mass flux (the parent side);
    otherwise it is IMPOSED from `G` (the child side). After a closure `G` holds the face's
    area-weighted step-mean mass flux, `+x` positive, either way.
  * `rin` (nz, nmom): the inflow RATE of every moment (content per unit area weight and time,
    `≥ 0`), delivered into `cell` as given, whatever the sign of `G`: the other patch's booked
    outflow. Where `G` points inward it IS the face flux (the donor is the other patch); where
    `G` points outward the face carries this patch's own outflow, and a nonzero `rin` there (a
    lagged delivery whose level changed direction) enters beside it.
  * `mout`, `min` (nz, nmom): the time-integrated outflow (this patch's donor flux through the
    face where `G` points outward) and inflow (`rin`) since the caller last reset them: the
    register's books. `Σ_k h_k mout[k, m]` is the content that left (per metre of y on the slice,
    per radian on the cylinder).
"""
struct WTOpenFace
    side::Int
    face::Int
    cell::Int
    frozen::UnitRange{Int}
    free::Bool
    G::Vector{Float64}
    rin::Matrix{Float64}
    mout::Matrix{Float64}
    min::Matrix{Float64}
end

"""
    WTOpen(ia, ib, faces)

The nest cut of a sub-cell grid: the ACTIVE sub-columns `ia:ib` (the patch's nominal region)
and its open faces ([`WTOpenFace`](@ref), at `ia` and/or `ib + 1`). Every sub-column outside
`ia:ib` is frozen. The x-z slice and the cylinder only (nests are 1-D chains in x or r).
"""
struct WTOpen
    ia::Int
    ib::Int
    faces::Vector{WTOpenFace}
end

"""
    WTFamily(moments; lead = first(moments))

A set of moment indices (into the transported state) that share the lead moment's advective
limiter (scaled-flux transport). A single-moment species is a family of one.
"""
struct WTFamily
    moments::Vector{Int}
end

"""
    WTPoisson

The 3-D box's horizontal dry-mass closure (`wt_mass_closure!`, the author's choice of
2026-12-04: a correction POTENTIAL on the column integrals). The column fluxes are the first
guess plus the gradient of a potential φ with unit face conductance,
`U' = −(φ_{i+1,j} − φ_{i,j})`, `V' = −(φ_{i,j+1} − φ_{i,j})`, which is the correction of least
sum of squares (the 1-D least-squares choice of the slice, which it reduces to on a y-uniform
problem). Its operator is separable, `(Hx⁻¹Kx) ⊗ I + I ⊗ (Hy⁻¹Ky)` (K the 1-D graph Laplacian
of a direction, walled or periodic; H its sub-cell widths), and is inverted by FAST
DIAGONALIZATION: `Kx Px = Hx Px Λx` with `Px' Hx Px = I`, so `φ = Px [(Px' r Py) ./ (λx ⊕ λy)] Py'`
with the one null mode (the constant) set to zero. Fixed loops, no BLAS: bitwise reproducible.
"""
struct WTPoisson
    Px::Matrix{Float64}
    lx::Vector{Float64}
    Py::Matrix{Float64}
    ly::Vector{Float64}
    r::Matrix{Float64}      # (nx, ny) the column budget residual (the right side)
    t::Matrix{Float64}      # (nx, ny) scratch
    phi::Matrix{Float64}    # (nx, ny) the potential
end
WTPoisson() = WTPoisson(zeros(0, 0), Float64[], zeros(0, 0), Float64[], zeros(0, 0), zeros(0, 0),
                        zeros(0, 0))

# The generalized eigenvectors of one direction's graph Laplacian (unit face conductances,
# walls or periodic) against its sub-cell widths, the constant (null) mode first and exact.
function _wt_poisson_axis(ax::WTAxis)
    n = ax.n
    h = ax.v
    K = zeros(n, n)
    for i in 1:(n-1)
        K[i, i] += 1.0; K[i+1, i+1] += 1.0; K[i, i+1] -= 1.0; K[i+1, i] -= 1.0
    end
    if ax.periodic && n > 2
        K[n, n] += 1.0; K[1, 1] += 1.0; K[n, 1] -= 1.0; K[1, n] -= 1.0
    end
    s = 1.0 ./ sqrt.(h)
    E = eigen(Symmetric(s .* K .* s'))
    λ = copy(E.values)
    P = E.vectors .* s
    λ[1] = 0.0
    P[:, 1] .= 1.0 / sqrt(sum(h))
    return P, λ
end

function WTPoisson(g::WTGrid)
    Px, lx = _wt_poisson_axis(g.ax)
    Py, ly = _wt_poisson_axis(g.ay)
    return WTPoisson(Px, lx, Py, ly, zeros(g.nx, g.ny), zeros(g.nx, g.ny), zeros(g.nx, g.ny))
end

# φ from pz.r (see `WTPoisson`)
function _wt_poisson_solve!(pz::WTPoisson)
    Px = pz.Px; Py = pz.Py; lx = pz.lx; ly = pz.ly
    r = pz.r; t = pz.t; φ = pz.phi
    nx, ny = size(r)
    @inbounds begin
        for j in 1:ny, a in 1:nx                 # t = Px' r
            s = 0.0
            for i in 1:nx
                s += Px[i, a] * r[i, j]
            end
            t[a, j] = s
        end
        for b in 1:ny, a in 1:nx                 # Ψ = (t Py) ./ (λx ⊕ λy), null mode zero
            s = 0.0
            for j in 1:ny
                s += t[a, j] * Py[j, b]
            end
            φ[a, b] = (a == 1 && b == 1) ? 0.0 : s / (lx[a] + ly[b])
        end
        for b in 1:ny, i in 1:nx                 # t = Px Ψ
            s = 0.0
            for a in 1:nx
                s += Px[i, a] * φ[a, b]
            end
            t[i, b] = s
        end
        for j in 1:ny, i in 1:nx                 # φ = t Py'
            s = 0.0
            for b in 1:ny
                s += t[i, b] * Py[j, b]
            end
            φ[i, j] = s
        end
    end
    return φ
end

"""
    WTWork

Preallocated workspace of one transport problem (one patch). Every array the step touches lives
here, so `wt_ssprk3!` and `wt_mass_closure!` allocate nothing. The y-direction arrays (`Gy`,
`Gy0`, `dqy`, `Fy`, `colV0`, `colV`, `FyL`, `Fey`, `rsy`) and the Poisson closure `pz` are
empty on the slice.

`census = true` is the loop master's work space when the step runs as tiles on the workers
(src/water_transport_tile_run.jl): the grid, the families and settings, the column arrays of the
closure's horizontal sweep, the Poisson data and the DG fallback census (`dg_map` and its counts)
are the patch's, every other array is empty.
"""
struct WTWork <: WTAbstractWork
    grid::WTGrid
    nmom::Int
    families::Vector{WTFamily}
    reconstruction::Symbol
    # step-mean dry-air mass fluxes and their first guess
    Gx::Matrix{Float64}        # (nz, nfx)
    Gz::Matrix{Float64}        # (nz+1, ncol)
    Gx0::Matrix{Float64}       # (nz, nfx)
    rhod_a::Matrix{Float64}    # (nz, ncol)  start-of-step dry density
    rhod_end::Matrix{Float64}  # (nz, ncol)  ρ_d^a − Δt ∇·G
    rhod_s::Matrix{Float64}    # (nz, ncol)  stage dry density
    # per-moment stage storage
    q::Vector{Matrix{Float64}}     # mixing ratio at the stage
    dqx::Vector{Matrix{Float64}}   # PLM half-increments in x
    dqz::Vector{Matrix{Float64}}   # PLM half-increments in z
    Fx::Vector{Matrix{Float64}}    # (nz, nfx) advective face flux of the stage
    Fz::Vector{Matrix{Float64}}    # (nz+1, ncol) net upward vertical face flux of the stage
    Fs::Vector{Matrix{Float64}}    # (nz+1, ncol) downward sedimentation face flux of the stage
    Fsed::Vector{Matrix{Float64}}  # (nz+1, ncol) step-mean sedimentation flux (the RK3 ledger)
    u0::Vector{Matrix{Float64}}
    u1::Vector{Matrix{Float64}}
    R::Vector{Matrix{Float64}}
    # column work for the closure
    colM::Vector{Float64}      # (ncol)  column dry-mass rate
    colU0::Vector{Float64}     # (nfx)
    colU::Vector{Float64}      # (nfx)
    # DG-P2 (`reconstruction = :dg`): the FV fallback ledgers of each family's lead, the
    # per-cell blending flag θ (1 = DG, 0 = FV) and the element-face fluxes
    FxL::Vector{Matrix{Float64}}
    FzL::Vector{Matrix{Float64}}
    theta::Vector{Matrix{Float64}}     # (ncz, ncx·ncy), indexed by the family lead
    thetan::Vector{Matrix{Float64}}    # the next iterate of θ inside one fallback sweep
    Fex::Vector{Matrix{Float64}}       # (nz, (ncx + 1)·ny) element-face x fluxes
    Fez::Vector{Matrix{Float64}}       # (ncz + 1, ncol) element-face z fluxes
    dg_fallback::Vector{Int}           # per lead: cell-stages run on the FV fallback (census)
    dg_cells::Vector{Int}              # per lead: cell-stages evaluated
    # DG limiter: :subcell (the default since 2027-01-01: one continuous factor per sub-cell on the
    # DG - FV correction), :mood_outflow (the default before: the a posteriori outflow test flags a
    # cell to its FV fallback), :mood (adds the a priori smoothness indicator; it flagged 80-97 % of
    # cells on smooth data and cost DG most of its accuracy),
    # :zhangshu (Zhang & Shu 2010
    # positivity scaling of every moment's element polynomial after each stage; no fallback;
    # the Cartesian slice only), :none (the unlimited DG, for measurement only). Under :zhangshu
    # `dg_fallback` counts the element-stages the scaling acted on, per moment.
    dg_limiter::Symbol
    # per moment, per cell: the cell-stages that ran on the FV fallback (MOOD, the family
    # lead) or that the Zhang-Shu scaling acted on (every moment); accumulated, reset by the
    # caller (the FV sidecar writes and clears it) -- the fallback map by region
    dg_map::Vector{Matrix{Float64}}
    # The non-lead moments' face RATIO (`ratio_reconstruction`): :upwind (the donor's cell ratio,
    # first order) or :limited (a second-order, bounded face ratio; `_wt_ratio_fluxes!`) or
    # :continuous (the same with a trace neighbour weighted by its mass; `_wt_ratio_nb`), and the
    # scratch the latter needs, per NON-LEAD moment (0x0 for a lead or a single-moment family):
    # the cell ratio, its x and z slopes, and the donor's limiter factor. Per moment rather than
    # per family so that every non-lead moment of every family is formed in the same grid-parallel
    # phase (`_wt_stage_grid!`).
    ratio_recon::Symbol
    rr::Vector{Matrix{Float64}}
    rsx::Vector{Matrix{Float64}}
    rsz::Vector{Matrix{Float64}}
    rlam::Vector{Matrix{Float64}}
    # per-chunk reduction scratch of the grid-parallel step (one slot per thread id): the
    # largest outflow Courant number of the chunk, and its first non-positive dry density
    red_c::Vector{Float64}
    red_bad::Vector{Int}
    # per-column partial sums of the mass closure (so the global sums are formed in column order
    # whatever the thread count)
    colRg::Vector{Float64}
    colMt::Vector{Float64}
    # the number of column ranges a threaded step is split into: 0 = one per thread (the run);
    # a test sets it to split a one-thread process into many ranges (the same partition logic)
    nchunk::Base.RefValue{Int}
    # The implicit vertical diffusion (`wt_vertical_diffusion!`, `vertical_diffusion = true`;
    # 0x0 otherwise): per moment, the step's diffusive face flux (nz+1, ncol), upward positive;
    # the face diffusivity (nz+1, ncol); the column's lower/upper coefficients and its Thomas
    # factors (nz, ncol).
    Fdif::Vector{Matrix{Float64}}
    dKf::Matrix{Float64}
    dA::Matrix{Float64}
    dC::Matrix{Float64}
    dG::Matrix{Float64}
    dB::Matrix{Float64}
    # The 3-D box's y direction (empty on the slice): the y-face mass fluxes and first guess
    # (nz, nfy), the lead's PLM half-increments in y, the y advective ledgers, the column y
    # fluxes of the closure (nfy), the DG fallback y ledgers and element-face y fluxes
    # (nz, nx·(ncy + 1)), the ratio slopes in y, and the Poisson closure.
    Gy::Matrix{Float64}
    Gy0::Matrix{Float64}
    dqy::Vector{Matrix{Float64}}
    Fy::Vector{Matrix{Float64}}
    colV0::Vector{Float64}
    colV::Vector{Float64}
    FyL::Vector{Matrix{Float64}}
    Fey::Vector{Matrix{Float64}}
    rsy::Vector{Matrix{Float64}}
    pz::WTPoisson
    # DG fallback sweeps over all families at once (`_wt_dg_sweeps!`): the families still sweeping,
    # and per (family, thread slot) whether one of its flags falls
    live::Vector{Int}
    red_fam::Matrix{Int}
end

"""
The limiters of the DG condensate transport (`numerics.dg_limiter`, `options[:dg_limiter]`):
`:subcell`, one continuous factor per sub-cell on the DG - FV correction that takes water from it;
`:mood_outflow`, the a posteriori outflow test that sends a whole 3x3 element to its FV fallback;
`:mood`, the same with the a priori smoothness indicator; and for measurement `:zhangshu` (the
Cartesian slice only) and `:none` (unlimited).
"""
const WT_DG_LIMITERS = (:subcell, :mood_outflow, :mood, :zhangshu, :none)
"The limiter of an absent `options[:dg_limiter]`, on every grid; the config default is the same."
const WT_DG_LIMITER_DEFAULT = :subcell

"""
The schemes of the non-lead moments' face ratio (`numerics.wt_ratio_reconstruction`,
`options[:wt_ratio_reconstruction]`), under FV and DG alike: `:continuous`, the bounded second-order ratio
with a neighbour of less than `WT_RATIO_TRACE` of the cell's lead mixing ratio counted in proportion to it;
`:limited`, the same with every neighbour that holds any lead mass counted in full; `:upwind`, the donor's
cell ratio (first order).
"""
const WT_RATIO_SCHEMES = (:continuous, :limited, :upwind)
"The scheme of an absent `options[:wt_ratio_reconstruction]`, on every grid; the config default is the same."
const WT_RATIO_DEFAULT = :continuous

function WTWork(grid::WTGrid, nmom::Int, families::Vector{WTFamily};
                reconstruction::Symbol = :plm, dg_limiter::Symbol = WT_DG_LIMITER_DEFAULT,
                ratio_reconstruction::Symbol = :upwind, vertical_diffusion::Bool = false,
                census::Bool = false)
    reconstruction in (:plm, :upwind, :dg) ||
        throw(ArgumentError("water transport reconstruction must be :plm, :upwind or :dg, got $(reconstruction)"))
    ratio_reconstruction in WT_RATIO_SCHEMES ||
        throw(ArgumentError("ratio reconstruction must be one of $(join(repr.(WT_RATIO_SCHEMES), ", ")), got $(repr(ratio_reconstruction))"))
    dg_limiter in WT_DG_LIMITERS ||
        throw(ArgumentError("DG limiter must be one of $(join(repr.(WT_DG_LIMITERS), ", ")), got $(repr(dg_limiter))"))
    # Zhang-Shu scales each element toward its Cartesian Gauss mean; in the cylindrical metric
    # that is not the element's mass, so the scaling would not conserve. (A measurement option.)
    (reconstruction === :dg && dg_limiter === :zhangshu && grid.ax.cylindrical) &&
        throw(ArgumentError("the :zhangshu DG limiter is Cartesian only (its element mean is not the " *
                            "r-weighted mass); use :mood_outflow or :mood in the cylindrical metric"))
    (reconstruction === :dg && dg_limiter === :zhangshu && grid.threeD) &&
        throw(ArgumentError("the :zhangshu DG limiter (a measurement option) is built for the x-z " *
                            "slice only; use :mood_outflow or :mood on the 3-D box"))
    seen = Int[]
    for f in families
        isempty(f.moments) && throw(ArgumentError("empty water-transport family"))
        append!(seen, f.moments)
    end
    sort(seen) == collect(1:nmom) ||
        throw(ArgumentError("water-transport families must partition the moments 1:$(nmom); got $(seen)"))
    nx, nz, ny, ncol = grid.nx, grid.nz, grid.ny, grid.ncol
    t3 = grid.threeD
    NQ = WT_NQ
    (nx % NQ == 0 && nz % NQ == 0 && (!t3 || ny % NQ == 0)) ||
        throw(ArgumentError("every sub-cell axis must hold whole spline cells of $(NQ) sub-cells"))
    nfx = _wt_nfx(grid); nfy = _wt_nfy(grid)
    ncx = nx ÷ NQ; ncz = nz ÷ NQ; ncy = t3 ? ny ÷ NQ : 1
    dg = reconstruction === :dg
    # the arrays of the step itself; empty (0 x 0) in a census work space
    Z(a, b) = census ? zeros(0, 0) : zeros(a, b)
    M() = Z(nz, ncol)
    vm(f) = [f() for _ in 1:nmom]
    e0() = zeros(0, 0)
    nonleads = Set(m for f in families if length(f.moments) > 1 for m in f.moments[2:end])
    rsc() = [(ratio_reconstruction !== :upwind && m in nonleads) ? M() : zeros(0, 0) for m in 1:nmom]
    rsc3() = [(t3 && ratio_reconstruction !== :upwind && m in nonleads) ? M() : zeros(0, 0) for m in 1:nmom]
    nt = Threads.maxthreadid()
    return WTWork(grid, nmom, families, reconstruction,
                  Z(nz, nfx), Z(nz + 1, ncol), Z(nz, nfx),
                  M(), M(), M(),
                  vm(M), vm(M), vm(M),
                  vm(() -> Z(nz, nfx)), vm(() -> Z(nz + 1, ncol)),
                  vm(() -> Z(nz + 1, ncol)), vm(() -> Z(nz + 1, ncol)),
                  vm(M), vm(M), vm(M),
                  zeros(ncol), zeros(nfx), zeros(nfx),
                  dg ? vm(() -> Z(nz, nfx)) : Matrix{Float64}[],
                  dg ? vm(() -> Z(nz + 1, ncol)) : Matrix{Float64}[],
                  dg ? vm(() -> fill!(Z(ncz, ncx * ncy), 1.0)) : Matrix{Float64}[],
                  dg ? vm(() -> fill!(Z(ncz, ncx * ncy), 1.0)) : Matrix{Float64}[],
                  dg ? vm(() -> Z(nz, (ncx + 1) * ny)) : Matrix{Float64}[],
                  dg ? vm(() -> Z(ncz + 1, ncol)) : Matrix{Float64}[],
                  zeros(Int, nmom), zeros(Int, nmom), dg_limiter,
                  dg ? vm(() -> zeros(ncz, ncx * ncy)) : Matrix{Float64}[],
                  ratio_reconstruction, rsc(), rsc(), rsc(), rsc(),
                  zeros(nt), zeros(Int, nt), zeros(ncol), zeros(ncol), Ref(0),
                  vertical_diffusion ? vm(() -> Z(nz + 1, ncol)) : Matrix{Float64}[],
                  vertical_diffusion ? Z(nz + 1, ncol) : zeros(0, 0),
                  vertical_diffusion ? M() : zeros(0, 0), vertical_diffusion ? M() : zeros(0, 0),
                  vertical_diffusion ? M() : zeros(0, 0), vertical_diffusion ? M() : zeros(0, 0),
                  # the y direction
                  Z(nz, nfy), Z(nz, nfy),
                  t3 ? vm(M) : [e0() for _ in 1:nmom],
                  vm(() -> Z(nz, nfy)),
                  zeros(nfy), zeros(nfy),
                  (dg && t3) ? vm(() -> Z(nz, nfy)) : Matrix{Float64}[],
                  (dg && t3) ? vm(() -> Z(nz, nx * (ncy + 1))) : Matrix{Float64}[],
                  rsc3(),
                  t3 ? WTPoisson(grid) : WTPoisson(),
                  Int[], zeros(Int, length(families), nt))
end

# The positivity bound on the reconstruction (not on the state): a cell's faces lie in
# [0, 2 max(q_i, 0)]. With non-negative neighbours the minmod slope already satisfies |δ| ≤ q_i
# (its third argument is q_i − q_{i−1} ≤ q_i), so this changes nothing there; a negative
# neighbour can make the minmod slope exceed q_i, and a cell with q_i ≤ 0 (a hole) gets no slope.
@inline _wt_bounded_slope(d, qi) = qi > 0.0 ? clamp(d, -qi, qi) : 0.0
# The donor face value of an upwind flux: a hole (q_i ≤ 0) gives nothing; otherwise q_i ± δ_i,
# which the bounded slope keeps in [0, 2 q_i].
@inline _wt_face(qi, d) = qi > 0.0 ? qi + d : 0.0

@inline _wt_minmod3(a, b, c) = (a > 0.0 && b > 0.0 && c > 0.0) ? min(a, b, c) :
                               (a < 0.0 && b < 0.0 && c < 0.0) ? max(a, b, c) : 0.0

# ── Face values of a mish field ───────────────────────────────────────────────────────────
#
# Inside a spline cell the three Gauss values define a P2 Lagrange polynomial; its value at the
# two interior sub-cell faces (η = 5/18, 13/18) is third-order. At a cell face the two adjacent
# cells' extrapolations are averaged. The weights are fixed numbers of the rule.
_wt_lag(q, η) = prod((η - WT_GAUSS_ETA[r]) / (WT_GAUSS_ETA[q] - WT_GAUSS_ETA[r]) for r in 1:3 if r != q)
const WT_LAG_E0 = ntuple(q -> _wt_lag(q, 0.0), 3)
const WT_LAG_E1 = ntuple(q -> _wt_lag(q, 1.0), 3)
const WT_LAG_F1 = ntuple(q -> _wt_lag(q, 5.0 / 18), 3)
const WT_LAG_F2 = ntuple(q -> _wt_lag(q, 13.0 / 18), 3)

const WT_NOLF = zeros(0, 0)     # no per-face weights (the fixed Cartesian η)

# The face values along one line of `nc` cells: `F` (3nc+1) from the nodal values `v` (3nc),
# with the interior sub-face weights `lf` (cylindrical) or the fixed η = 5/18, 13/18 (`lf`
# empty). A non-periodic end face takes the one-sided extrapolation.
@inline function _wt_face_line!(F, v, nc::Int, per::Bool, lf)
    @inbounds for j in 1:nc
        i0 = 3 * (j - 1)
        a = v[i0+1]; b = v[i0+2]; c = v[i0+3]
        if isempty(lf)
            F[i0+2] = WT_LAG_F1[1] * a + WT_LAG_F1[2] * b + WT_LAG_F1[begin+2] * c
            F[i0+3] = WT_LAG_F2[1] * a + WT_LAG_F2[2] * b + WT_LAG_F2[begin+2] * c
        else
            F[i0+2] = lf[1, i0+2] * a + lf[2, i0+2] * b + lf[begin+2, i0+2] * c
            F[i0+3] = lf[1, i0+3] * a + lf[2, i0+3] * b + lf[begin+2, i0+3] * c
        end
    end
    @inbounds for j in 1:(nc+1)
        f = 3 * (j - 1) + 1
        left = NaN; right = NaN
        jl = j - 1; jr = j
        if per
            jl = jl < 1 ? nc : jl
            jr = jr > nc ? 1 : jr
        end
        if 1 <= jl <= nc
            i0 = 3 * (jl - 1)
            left = WT_LAG_E1[1] * v[i0+1] + WT_LAG_E1[2] * v[i0+2] + WT_LAG_E1[begin+2] * v[i0+3]
        end
        if 1 <= jr <= nc
            i0 = 3 * (jr - 1)
            right = WT_LAG_E0[1] * v[i0+1] + WT_LAG_E0[2] * v[i0+2] + WT_LAG_E0[begin+2] * v[i0+3]
        end
        F[f] = isnan(left) ? right : isnan(right) ? left : 0.5 * (left + right)
    end
    return F
end

"""
    wt_face_values_x!(F, v, grid)

The x-face values `F` (nz, nfx) of the mish field `v` (nz, ncol) by the cell's P2 interpolant
(interior sub-cell faces, at their own positions on a cylindrical axis) and the mean of the two
cells' P2 extrapolations (cell faces). A non-periodic end face takes the one-sided
extrapolation (callers impose wall fluxes themselves).
"""
function wt_face_values_x!(F::AbstractMatrix, v::AbstractMatrix, grid::WTGrid)
    nz, ny = grid.nz, grid.ny
    nc = grid.nx ÷ WT_NQ
    lf = grid.ax.cylindrical ? grid.ax.lf : WT_NOLF
    @inbounds for jy in 1:ny, k in 1:nz
        _wt_face_line!(view(F, k, jy:ny:size(F, 2)), view(v, k, jy:ny:size(v, 2)), nc,
                       grid.ax.periodic, lf)
    end
    return F
end

"""
    wt_face_values_y!(F, v, grid)

The y-face values `F` (nz, nfy) of `v` (nz, ncol) on the 3-D box, the y twin of
`wt_face_values_x!`.
"""
function wt_face_values_y!(F::AbstractMatrix, v::AbstractMatrix, grid::WTGrid)
    grid.threeD || error("water transport: wt_face_values_y! needs the 3-D grid")
    nz, nx, ny = grid.nz, grid.nx, grid.ny
    nc = ny ÷ WT_NQ
    e = WT_NOLF
    @inbounds for i in 1:nx, k in 1:nz
        _wt_face_line!(view(F, k, ((i-1)*(ny+1)+1):(i*(ny+1))), view(v, k, ((i-1)*ny+1):(i*ny)),
                       nc, grid.ay.periodic, e)
    end
    return F
end

"""
    wt_face_values_z!(F, v, grid)

The z-face values `F` (nz+1, ncol) of `v` (nz, ncol), the vertical twin of `wt_face_values_x!`.
"""
function wt_face_values_z!(F::AbstractMatrix, v::AbstractMatrix, grid::WTAbstractGrid)
    nc = grid.nz ÷ WT_NQ
    e = WT_NOLF
    @inbounds for i in 1:grid.ncol
        _wt_face_line!(view(F, :, i), view(v, :, i), nc, grid.az.periodic, e)
    end
    return F
end

# ── The dry-air mass fluxes ───────────────────────────────────────────────────────────────

"""
    wt_set_fluxes!(work, Gx, Gz, rhod_a)
    wt_set_fluxes!(work, Gx, Gy, Gz, rhod_a)          (the 3-D box)

Install given step-mean mass fluxes (no closure) and form `rhod_end = ρ_d^a − Δt∇·G` lazily: the
end density is formed by `wt_ssprk3!` from these fluxes. `Gx` is AREA-WEIGHTED (`a_f ρ_d u`:
`r_f ρ_d u` in the cylindrical metric), `Gy` (the box) `ρ_d v`, `Gz` the flux density `ρ_d w`.
Wall and lid faces must already be zero where the caller wants no flow. Used by the tests to
measure what the closure buys.
"""
function wt_set_fluxes!(work::WTWork, Gx::AbstractMatrix, Gz::AbstractMatrix,
                        rhod_a::AbstractMatrix)
    work.grid.threeD && error("water transport: the 3-D box needs wt_set_fluxes!(work, Gx, Gy, Gz, rhod_a)")
    copyto!(work.Gx, Gx)
    copyto!(work.Gz, Gz)
    copyto!(work.rhod_a, rhod_a)
    return work
end
function wt_set_fluxes!(work::WTWork, Gx::AbstractMatrix, Gy::AbstractMatrix, Gz::AbstractMatrix,
                        rhod_a::AbstractMatrix)
    work.grid.threeD || error("water transport: the slice has no y fluxes")
    copyto!(work.Gx, Gx)
    copyto!(work.Gy, Gy)
    copyto!(work.Gz, Gz)
    copyto!(work.rhod_a, rhod_a)
    return work
end

"""
    wt_mass_closure!(work, rhod_a, rhod_b, dt; threaded = false) -> ε

Diagnose the step-mean dry-air mass fluxes `work.Gx`, `work.Gz` (and `work.Gy` on the 3-D box)
whose discrete divergence is the dry density's actual increment `(ρ_d^b − ρ_d^a)/Δt` on every
sub-cell, from the first-guess horizontal face fluxes `work.Gx0` (and `work.Gy0`) (the dynamics'
own ρ_d u at the faces, AREA-WEIGHTED by the caller: `a_f ρ_d u`, which is `r_f ρ_d u` in the
cylindrical metric and `ρ_d u` in x-z). `work.Gx` is area-weighted like it; the divergence is the
metric one (see THE METRIC above).

Two sweeps:

1. Horizontal, on column integrals. The column-integrated (area-weighted) x flux U must satisfy
   `U_{i+1/2} − U_{i−1/2} = −v_i Ṁ_i` (Ṁ the column dry-mass rate, `v_i` the volume width). On
   the slice: a cumulative sum from the left wall or the axis (U = 0), or, periodic, the
   cumulative sum plus the constant closest in least squares to the first guess. On the 3-D box
   the column budget `h_y (U_{i+1,j} − U_{i,j}) + h_x (V_{i,j+1} − V_{i,j}) = −h_x h_y Ṁ` is met
   by the first guess plus the gradient of a correction potential, the least-squares correction
   (`WTPoisson`; one refinement pass takes the solve's rounding out). The correction `U − U⁰`
   is spread down the face in proportion to the face dry density: a column-uniform correction
   of `a_f u` (of the velocity in x-z and on the box), which needs no division by the face area.
2. Vertical, per sub-column: a cumulative sum from the ground (G = 0) closes every sub-cell
   exactly. The lid face then carries the column's mismatch, which step 1 has made zero to
   rounding; it is set to an exact zero.

Exactly solvable only if the domain dry mass is conserved by the increment (walls/periodic). The
global residual is removed as a uniform RELATIVE rate `ε` (returned, s⁻¹): the target is
`(ρ_d^b − ρ_d^a)/Δt − ε ρ_d^a`, so a constant mixing ratio is preserved up to `ε Δt` per step.
"""
function wt_mass_closure!(work::WTWork, rhod_a::AbstractMatrix, rhod_b::AbstractMatrix,
                          dt::Float64; threaded::Bool = false, open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    copyto!(work.rhod_a, rhod_a)
    # a nest-cut grid (the condensate register): the closure of the active range with its open
    # faces' mass fluxes imposed or decided (src/water_transport_nest.jl)
    open === nothing || return _wt_mass_closure_open!(work, rhod_b, dt, open)
    g.threeD && return _wt_mass_closure3!(work, rhod_b, dt, threaded)
    nz, nx = g.nz, g.nx
    vx = g.ax.v
    Gx = work.Gx; Gx0 = work.Gx0
    # global residual: per-column partial sums (parallel), then summed in column order
    _wt_par!(_wt_cl_colsums!, work, nx, threaded, rhod_b)
    Rg = 0.0; Mt = 0.0
    @inbounds for i in 1:nx
        Rg += vx[i] * work.colRg[i]
        Mt += vx[i] * work.colMt[i]
    end
    ε = (Rg / dt) / Mt
    # column dry-mass rate of the target, and the first-guess column fluxes
    _wt_par!(_wt_cl_colrate!, work, nx + 1, threaded, rhod_b, dt, ε)
    U0 = work.colU0; U = work.colU; M = work.colM
    U[1] = 0.0
    @inbounds for i in 1:nx
        U[i+1] = U[i] - vx[i] * M[i]
    end
    if g.ax.periodic
        c = 0.0
        @inbounds for f in 1:nx
            c += U0[f] - U[f]
        end
        c /= nx
        @inbounds for f in 1:(nx+1)
            U[f] += c
        end
    else
        U[nx+1] = 0.0     # rounding-level by construction of ε
    end
    # spread the column correction down each face by the face dry density
    _wt_par!(_wt_cl_spread!, work, nx + 1, threaded)
    if g.ax.periodic
        @inbounds for k in 1:nz
            Gx[k, nx+1] = Gx[k, 1]
        end
    end
    # vertical cumulative sum from the ground
    _wt_par!(_wt_cl_vertical!, work, nx, threaded, rhod_b, dt, ε)
    return ε
end

# per column (c = 1:ncol): the column sums of the global residual
function _wt_cl_colsums!(work::WTWork, i1::Int, i2::Int, rhod_b)
    hz = work.grid.az.h; ra = work.rhod_a
    @inbounds for i in i1:i2
        s = 0.0; m = 0.0
        for k in 1:work.grid.nz
            s += hz[k] * (rhod_b[k, i] - ra[k, i])
            m += hz[k] * ra[k, i]
        end
        work.colRg[i] = s
        work.colMt[i] = m
    end
    return nothing
end

# over 1:nx+1: the column rate M[i] (i ≤ nx) and the first-guess column flux U0[f]
function _wt_cl_colrate!(work::WTWork, f1::Int, f2::Int, rhod_b, dt::Float64, ε::Float64)
    g = work.grid
    nz, nx = g.nz, g.nx
    hz = g.az.h; ra = work.rhod_a; Gx0 = work.Gx0
    @inbounds for f in f1:f2
        if f <= nx
            i = f
            s = 0.0
            for k in 1:nz
                s += hz[k] * ((rhod_b[k, i] - ra[k, i]) / dt - ε * ra[k, i])
            end
            work.colM[i] = s
        end
        s = 0.0
        for k in 1:nz
            s += hz[k] * Gx0[k, f]
        end
        work.colU0[f] = s
    end
    return nothing
end

function _wt_cl_spread!(work::WTWork, f1::Int, f2::Int)
    g = work.grid
    nz, nx = g.nz, g.nx
    hz = g.az.h; ra = work.rhod_a; Gx = work.Gx; Gx0 = work.Gx0
    U = work.colU; U0 = work.colU0
    @inbounds for f in f1:f2
        il = f - 1; ir = f
        if g.ax.periodic
            il = il < 1 ? nx : il
            ir = ir > nx ? 1 : ir
        elseif f == 1 || f == nx + 1
            for k in 1:nz
                Gx[k, f] = 0.0
            end
            continue
        end
        den = 0.0
        for k in 1:nz
            den += hz[k] * 0.5 * (ra[k, il] + ra[k, ir])
        end
        dU = (U[f] - U0[f]) / den
        for k in 1:nz
            Gx[k, f] = Gx0[k, f] + dU * 0.5 * (ra[k, il] + ra[k, ir])
        end
    end
    return nothing
end

function _wt_cl_vertical!(work::WTWork, i1::Int, i2::Int, rhod_b, dt::Float64, ε::Float64)
    g = work.grid
    nz = g.nz
    vx = g.ax.v; hz = g.az.h; ra = work.rhod_a; Gx = work.Gx; Gz = work.Gz
    @inbounds for i in i1:i2
        Gz[1, i] = 0.0
        for k in 1:nz
            r = (rhod_b[k, i] - ra[k, i]) / dt - ε * ra[k, i]
            Gz[k+1, i] = Gz[k, i] - hz[k] * (r + (Gx[k, i+1] - Gx[k, i]) / vx[i])
        end
        Gz[nz+1, i] = 0.0
    end
    return nothing
end

# ── The 3-D box's closure (`wt_mass_closure!`, step 1 by the correction potential) ─────────

function _wt_mass_closure3!(work::WTWork, rhod_b, dt::Float64, threaded::Bool)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    vx = g.ax.v; vy = g.ay.v
    perx = g.ax.periodic; pery = g.ay.periodic
    _wt_par!(_wt_cl_colsums!, work, g.ncol, threaded, rhod_b)
    Rg = 0.0; Mt = 0.0
    @inbounds for i in 1:nx, j in 1:ny
        c = _wt_c(g, i, j)
        a = vx[i] * vy[j]
        Rg += a * work.colRg[c]
        Mt += a * work.colMt[c]
    end
    ε = (Rg / dt) / Mt
    _wt_par!(_wt_cl3_colrate!, work, nx + 1, threaded, rhod_b, dt, ε)
    U = work.colU; V = work.colV; U0 = work.colU0; V0 = work.colV0; M = work.colM
    pz = work.pz; r = pz.r
    # the first guess, with the wall faces closed
    @inbounds for j in 1:ny, f in 1:(nx+1)
        fx = _wt_fx(g, f, j)
        U[fx] = (!perx && (f == 1 || f == nx + 1)) ? 0.0 : U0[fx]
    end
    @inbounds for i in 1:nx, f in 1:(ny+1)
        fy = _wt_fy(g, i, f)
        V[fy] = (!pery && (f == 1 || f == ny + 1)) ? 0.0 : V0[fy]
    end
    # the potential of the column budget's residual, and one refinement pass on the corrected
    # fluxes' own residual (the fast-diagonalization solve is backward stable to a few ulps of
    # the condition number; the pass takes that out of the lid)
    for pass in 1:2
        @inbounds for j in 1:ny, i in 1:nx
            div = vy[j] * (U[_wt_fx(g, i + 1, j)] - U[_wt_fx(g, i, j)]) +
                  vx[i] * (V[_wt_fy(g, i, j + 1)] - V[_wt_fy(g, i, j)])
            r[i, j] = -(vx[i] * vy[j]) * M[_wt_c(g, i, j)] - div
        end
        φ = _wt_poisson_solve!(pz)
        @inbounds for j in 1:ny, f in 1:(nx+1)
            (!perx && (f == 1 || f == nx + 1)) && continue
            il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
            U[_wt_fx(g, f, j)] -= φ[ir, j] - φ[il, j]
        end
        @inbounds for i in 1:nx, f in 1:(ny+1)
            (!pery && (f == 1 || f == ny + 1)) && continue
            jl = f == 1 ? ny : f - 1; jr = f == ny + 1 ? 1 : f
            V[_wt_fy(g, i, f)] -= φ[i, jr] - φ[i, jl]
        end
    end
    _wt_par!(_wt_cl3_spread!, work, nx + 1, threaded)
    Gx = work.Gx; Gy = work.Gy
    if perx
        @inbounds for j in 1:ny, k in 1:nz
            Gx[k, _wt_fx(g, nx + 1, j)] = Gx[k, _wt_fx(g, 1, j)]
        end
    end
    if pery
        @inbounds for i in 1:nx, k in 1:nz
            Gy[k, _wt_fy(g, i, ny + 1)] = Gy[k, _wt_fy(g, i, 1)]
        end
    end
    _wt_par!(_wt_cl3_vertical!, work, g.ncol, threaded, rhod_b, dt, ε)
    return ε
end

# over slabs 1:nx+1: the column rates of slab s (s ≤ nx), the first-guess column fluxes of its
# x faces and (s ≤ nx) of its y faces
function _wt_cl3_colrate!(work::WTWork, s1::Int, s2::Int, rhod_b, dt::Float64, ε::Float64)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    hz = g.az.h; ra = work.rhod_a; Gx0 = work.Gx0; Gy0 = work.Gy0
    @inbounds for s in s1:s2
        for j in 1:ny
            if s <= nx
                c = _wt_c(g, s, j)
                m = 0.0
                for k in 1:nz
                    m += hz[k] * ((rhod_b[k, c] - ra[k, c]) / dt - ε * ra[k, c])
                end
                work.colM[c] = m
            end
            fx = _wt_fx(g, s, j)
            u = 0.0
            for k in 1:nz
                u += hz[k] * Gx0[k, fx]
            end
            work.colU0[fx] = u
        end
        s <= nx || continue
        for f in 1:(ny+1)
            fy = _wt_fy(g, s, f)
            v = 0.0
            for k in 1:nz
                v += hz[k] * Gy0[k, fy]
            end
            work.colV0[fy] = v
        end
    end
    return nothing
end

# the column correction spread down a face by the face dry density (one face: `G`/`G0` its
# ledgers, columns `cl`, `cr` on either side, `dU` its column correction)
@inline function _wt_cl_face!(G, G0, ra, hz, nz::Int, f::Int, cl::Int, cr::Int, U::Float64, U0::Float64)
    den = 0.0
    @inbounds for k in 1:nz
        den += hz[k] * 0.5 * (ra[k, cl] + ra[k, cr])
    end
    dU = (U - U0) / den
    @inbounds for k in 1:nz
        G[k, f] = G0[k, f] + dU * 0.5 * (ra[k, cl] + ra[k, cr])
    end
    return nothing
end

function _wt_cl3_spread!(work::WTWork, s1::Int, s2::Int)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    hz = g.az.h; ra = work.rhod_a
    perx = g.ax.periodic; pery = g.ay.periodic
    @inbounds for s in s1:s2
        for j in 1:ny
            fx = _wt_fx(g, s, j)
            if !perx && (s == 1 || s == nx + 1)
                for k in 1:nz
                    work.Gx[k, fx] = 0.0
                end
                continue
            end
            il = s == 1 ? nx : s - 1; ir = s == nx + 1 ? 1 : s
            _wt_cl_face!(work.Gx, work.Gx0, ra, hz, nz, fx, _wt_c(g, il, j), _wt_c(g, ir, j),
                         work.colU[fx], work.colU0[fx])
        end
        s <= nx || continue
        for f in 1:(ny+1)
            fy = _wt_fy(g, s, f)
            if !pery && (f == 1 || f == ny + 1)
                for k in 1:nz
                    work.Gy[k, fy] = 0.0
                end
                continue
            end
            jl = f == 1 ? ny : f - 1; jr = f == ny + 1 ? 1 : f
            _wt_cl_face!(work.Gy, work.Gy0, ra, hz, nz, fy, _wt_c(g, s, jl), _wt_c(g, s, jr),
                         work.colV[fy], work.colV0[fy])
        end
    end
    return nothing
end

function _wt_cl3_vertical!(work::WTWork, c1::Int, c2::Int, rhod_b, dt::Float64, ε::Float64)
    g = work.grid
    nz = g.nz
    vx = g.ax.v; vy = g.ay.v; hz = g.az.h; ra = work.rhod_a
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    @inbounds for c in c1:c2
        i, j = _wt_ij(g, c)
        fl = _wt_fx(g, i, j); fr = _wt_fx(g, i + 1, j)
        fd = _wt_fy(g, i, j); fu = _wt_fy(g, i, j + 1)
        Gz[1, c] = 0.0
        for k in 1:nz
            r = (rhod_b[k, c] - ra[k, c]) / dt - ε * ra[k, c]
            Gz[k+1, c] = Gz[k, c] - hz[k] * (r + (Gx[k, fr] - Gx[k, fl]) / vx[i] +
                                                (Gy[k, fu] - Gy[k, fd]) / vy[j])
        end
        Gz[nz+1, c] = 0.0
    end
    return nothing
end

# ── One stage: reconstruction and face fluxes ────────────────────────────────────────────

# The limited PLM half-increment of sub-cell `i` of a line from its neighbours `qm`, `qp` (the
# face-value form of the design note; `s` the centred-slope factor h_i / (2 (x_{i+1} − x_{i−1}))).
@inline _wt_plm(qi, qm, qp, s) = _wt_bounded_slope(_wt_minmod3(s * (qp - qm), qp - qi, qi - qm), qi)

# The centred-slope factor of sub-cell i of axis `ax` (interior or periodic).
@inline function _wt_plm_s(ax::WTAxis, i::Int)
    @inbounds return 0.5 * ax.h[i] / (ax.dm[i] + ax.dp[i])
end

# (the schemes of the non-lead moments' face ratio: `WT_RATIO_SCHEMES`)
@inline _wt_ratio_second(work) = work.ratio_recon !== :upwind       # a second-order face ratio
@inline _wt_ratio_cont(work) = work.ratio_recon === :continuous

# THE RATIO OF A TRACE NEIGHBOUR. A cell's ratio r = u_m/u_q does not go to anything as its lead mass goes
# to zero, and a hole has none. Under `:limited` a neighbour with ANY lead mass counts in full in the slope,
# the receiver clamp and the bounds, and a hole not at all: the number flux of a cell full of rain jumps
# by a finite amount when 1e-17 kg/m3 arrives next to it. `:continuous`: a cell sees a neighbour through
#     r~ = r_c + w (r_n - r_c),    w = min(1, q_n / (WT_RATIO_TRACE q_c)),
# (`q` the lead's mixing ratios), so a hole is the limit of a trace neighbour (r~ = r_c: no slope, no new
# bound, the `:limited` hole rule) and a neighbour above WT_RATIO_TRACE of the cell counts in full, with
# the bits of `:limited`. r~ lies between r_c and r_n, so every bound of `:limited` holds. WT_RATIO_TRACE is a
# ratio of two cells of the same field: it depends on no grid, species or amount.
const WT_RATIO_TRACE = 0.01
@inline function _wt_ratio_nb(ct::Bool, rc, rn, qc, qn)
    (ct && !isnan(rc)) || return rn
    t = WT_RATIO_TRACE * qc
    qn >= t && return rn
    (isnan(rn) || qn <= 0.0) && return rc
    return rc + (qn / t) * (rn - rc)
end

# The minmod ratio slope of sub-cell i on axis `ax` from its neighbours' ratios (0 at a hole
# neighbour); `rc` the cell's ratio.
@inline function _wt_rslope(ax::WTAxis, i::Int, rc, a, b)
    @inbounds dm_ = ax.dm[i]; @inbounds dp_ = ax.dp[i]
    (isnan(a) || isnan(b)) && return 0.0
    x = (rc - a) / dm_; y = (b - rc) / dp_
    return (x > 0.0 && y > 0.0) ? min(x, y) : (x < 0.0 && y < 0.0) ? max(x, y) : 0.0
end

# Limited PLM half-increments of q along x (dq[k,c]) in the face-value form of the design note.
function _wt_plm_x!(dq::AbstractMatrix, q::AbstractMatrix, g::WTGrid, recon::Symbol)
    nz, nx, ny = g.nz, g.nx, g.ny
    if recon === :upwind
        fill!(dq, 0.0)
        return dq
    end
    ax = g.ax; per = ax.periodic
    @inbounds for i in 1:nx, j in 1:ny
        c = _wt_c(g, i, j)
        if !per && (i == 1 || i == nx)
            for k in 1:nz
                dq[k, c] = 0.0
            end
            continue
        end
        cm = _wt_c(g, i == 1 ? nx : i - 1, j)
        cp = _wt_c(g, i == nx ? 1 : i + 1, j)
        s = _wt_plm_s(ax, i)
        for k in 1:nz
            dq[k, c] = _wt_plm(q[k, c], q[k, cm], q[k, cp], s)
        end
    end
    return dq
end

function _wt_plm_y!(dq::AbstractMatrix, q::AbstractMatrix, g::WTGrid, recon::Symbol)
    nz, nx, ny = g.nz, g.nx, g.ny
    if recon === :upwind
        fill!(dq, 0.0)
        return dq
    end
    ay = g.ay; per = ay.periodic
    @inbounds for i in 1:nx, j in 1:ny
        c = _wt_c(g, i, j)
        if !per && (j == 1 || j == ny)
            for k in 1:nz
                dq[k, c] = 0.0
            end
            continue
        end
        cm = _wt_c(g, i, j == 1 ? ny : j - 1)
        cp = _wt_c(g, i, j == ny ? 1 : j + 1)
        s = _wt_plm_s(ay, j)
        for k in 1:nz
            dq[k, c] = _wt_plm(q[k, c], q[k, cm], q[k, cp], s)
        end
    end
    return dq
end

function _wt_plm_z!(dq::AbstractMatrix, q::AbstractMatrix, g::WTGrid, recon::Symbol)
    nz = g.nz
    if recon === :upwind
        fill!(dq, 0.0)
        return dq
    end
    az = g.az; per = az.periodic
    @inbounds for i in 1:g.ncol
        for k in 1:nz
            if !per && (k == 1 || k == nz)
                dq[k, i] = 0.0
                continue
            end
            km = k == 1 ? nz : k - 1
            kp = k == nz ? 1 : k + 1
            dq[k, i] = _wt_plm(q[k, i], q[km, i], q[kp, i], _wt_plm_s(az, k))
        end
    end
    return dq
end


# ── DG-P2 on the Gauss nodes, as sub-cell fluxes (`reconstruction = :dg`) ─────────────────
#
# Along each grid line the nodal DG-P2 residual of the mixing-ratio form ∂(ρ_d q)/∂t + ∂(G q)/∂x
# is written as sub-cell fluxes by the cumulative-sum identity of the design note (Eq. DG is
# FV), so it fills the same ledger as the FV scheme. The nodal dry-mass fluxes φ_r are the ones
# that make the DG residual of q ≡ 1 reproduce the closure's sub-cell dry-mass fluxes exactly
# (a 3×3 system of rank 2 per element; its one free direction is fixed closest to the mean of
# the node's two sub-face fluxes), so a constant mixing ratio is preserved as exactly by DG as by
# FV. The element-face flux is upwind on the P2 trace. Positivity and the troubled-cell
# treatment are a posteriori (MOOD): a cell runs DG where the Hennemann et al. (2021) modal
# smoothness indicator says its lead moment is smooth AND no sub-cell of it would lose more than
# it holds in the stage; every other cell, and every face it shares, takes the FV ledger.
#
# On the 3-D box the element is the tensor cell of 3x3x3 nodes. With collocated Gauss
# quadrature the nodal DG residual of the tensor element is the sum of its one-dimensional line
# residuals, so the y lines are a third set of `_wt_dg_line!` calls, and the troubled-cell flag
# is per 3-D cell.

using LinearAlgebra: pinv, nullspace, eigen, Symmetric

_wt_dlag(q, η) = sum(prod((r == q || r == m) ? 1.0 :
                          (η - WT_GAUSS_ETA[r]) / (WT_GAUSS_ETA[q] - WT_GAUSS_ETA[r]) for r in 1:3) /
                     (WT_GAUSS_ETA[q] - WT_GAUSS_ETA[m]) for m in 1:3 if m != q)
# D[r, q] = ℓ_q'(η_r)
const WT_DG_D = [_wt_dlag(q, WT_GAUSS_ETA[r]) for r in 1:3, q in 1:3]
# A[q, r] = ω_r ℓ_q'(η_r): the nodal-flux-to-residual map
const WT_DG_A = [WT_GAUSS_W[r] * WT_DG_D[r, q] for q in 1:3, r in 1:3]
const WT_DG_AP = pinv(WT_DG_A)
const WT_DG_V = vec(nullspace(WT_DG_A))
# Legendre P_l(2η − 1) at the nodes, for the modal indicator
const WT_DG_P1 = ntuple(r -> 2 * WT_GAUSS_ETA[r] - 1, 3)
const WT_DG_P2 = ntuple(r -> 6 * WT_GAUSS_ETA[r]^2 - 6 * WT_GAUSS_ETA[r] + 1, 3)
# Hennemann et al. (2021) threshold for N = 2: T = 0.5·10^(−1.8 (N+1)^{1/4})
const WT_DG_TROUBLE = 0.5 * 10.0^(-1.8 * 3.0^0.25)

"""
    _wt_dg_troubled(a, b, c) -> Bool

The modal smoothness indicator of one element's three nodal values: the top (quadratic)
mode's energy share (after Hennemann et al. 2021), against `WT_DG_TROUBLE`.
An element whose values are all zero is smooth. SCALE-INVARIANT: the values are normalized by
their largest magnitude first, so a subnormal element (whose squared modes underflow to zero)
is judged on its shape like any other.
"""
@inline function _wt_dg_troubled(a, b, c)
    s = max(abs(a), abs(b), abs(c))
    s == 0.0 && return false
    a = a / s; b = b / s; c = c / s
    w1 = WT_GAUSS_W[1]; w2 = WT_GAUSS_W[2]; w3 = WT_GAUSS_W[begin+2]
    m0 = w1 * a + w2 * b + w3 * c
    m1 = 3 * (w1 * a * WT_DG_P1[1] + w2 * b * WT_DG_P1[2] + w3 * c * WT_DG_P1[begin+2])
    m2 = 5 * (w1 * a * WT_DG_P2[1] + w2 * b * WT_DG_P2[2] + w3 * c * WT_DG_P2[begin+2])
    e0 = m0^2; e1 = m1^2 / 3; e2 = m2^2 / 5
    tot = e0 + e1 + e2
    tot == 0.0 && return false
    # The top-mode share only. Hennemann et al. also test the (N−1)th mode against the lower
    # ones, which at N = 2 is the slope against the mean: it flags every cell with a resolved
    # gradient (measured: 88-95% fallback on a smooth bump), so it is not used.
    return e2 / tot > WT_DG_TROUBLE
end

"""
    _wt_dg_line!(F, Fe, q, G, nc, per)

DG-P2 sub-cell fluxes `F` (3nc+1) along one line of `nc` elements, from the nodal mixing ratio
`q` (3nc) and the closure's sub-cell dry-mass fluxes `G` (3nc+1). `Fe` (nc+1) receives the
element-face fluxes. A non-periodic end face carries zero.

`e1`, `v1`, `e2`, `v2` (a nest-cut grid, the condensate register): element face `eX > 0` takes the
prescribed flux `vX` (unless `vX` is NaN) in place of its upwind trace flux, before the elements'
sub-cell fluxes are formed, so a delivered inflow enters the element's residual as a face flux.
"""
function _wt_dg_line!(F, Fe, q, G, nc::Int, per::Bool, e1::Int = 0, v1::Float64 = NaN,
                      e2::Int = 0, v2::Float64 = NaN)
    @inbounds for e in 1:(nc+1)
        f = 3 * (e - 1) + 1
        if !per && (e == 1 || e == nc + 1)
            Fe[e] = 0.0
            continue
        end
        el = e == 1 ? nc : e - 1
        er = e == nc + 1 ? 1 : e
        Gf = G[f]
        if Gf >= 0.0
            i0 = 3 * (el - 1)
            tr = WT_LAG_E1[1] * q[i0+1] + WT_LAG_E1[2] * q[i0+2] + WT_LAG_E1[begin+2] * q[i0+3]
        else
            i0 = 3 * (er - 1)
            tr = WT_LAG_E0[1] * q[i0+1] + WT_LAG_E0[2] * q[i0+2] + WT_LAG_E0[begin+2] * q[i0+3]
        end
        Fe[e] = Gf * tr
    end
    (e1 > 0 && !isnan(v1)) && (@inbounds Fe[e1] = v1)
    (e2 > 0 && !isnan(v2)) && (@inbounds Fe[e2] = v2)
    Ap = WT_DG_AP; V = WT_DG_V; D = WT_DG_D
    vv = V[1]^2 + V[2]^2 + V[begin+2]^2
    @inbounds for j in 1:nc
        i0 = 3 * (j - 1)
        g1 = G[i0+1]; g2 = G[i0+2]; g3 = G[i0+3]; g4 = G[i0+4]
        b1 = -(g2 - g1) + g4 * WT_LAG_E1[1] - g1 * WT_LAG_E0[1]
        b2 = -(g3 - g2) + g4 * WT_LAG_E1[2] - g1 * WT_LAG_E0[2]
        b3 = -(g4 - g3) + g4 * WT_LAG_E1[begin+2] - g1 * WT_LAG_E0[begin+2]
        p1 = Ap[1, 1] * b1 + Ap[1, 2] * b2 + Ap[1, begin+2] * b3
        p2 = Ap[2, 1] * b1 + Ap[2, 2] * b2 + Ap[2, begin+2] * b3
        p3 = Ap[begin+2, 1] * b1 + Ap[begin+2, 2] * b2 + Ap[begin+2, begin+2] * b3
        c = (V[1] * (0.5 * (g1 + g2) - p1) + V[2] * (0.5 * (g2 + g3) - p2) +
             V[begin+2] * (0.5 * (g3 + g4) - p3)) / vv
        f1 = (p1 + c * V[1]) * q[i0+1]
        f2 = (p2 + c * V[2]) * q[i0+2]
        f3 = (p3 + c * V[begin+2]) * q[i0+3]
        FL = Fe[j]; FR = Fe[j+1]
        w1 = WT_GAUSS_W[1]; w2 = WT_GAUSS_W[2]; w3 = WT_GAUSS_W[begin+2]
        hR1 = w1 * f1 * D[1, 1] + w2 * f2 * D[2, 1] + w3 * f3 * D[begin+2, 1] -
              (FR * WT_LAG_E1[1] - FL * WT_LAG_E0[1])
        hR2 = w1 * f1 * D[1, 2] + w2 * f2 * D[2, 2] + w3 * f3 * D[begin+2, 2] -
              (FR * WT_LAG_E1[2] - FL * WT_LAG_E0[2])
        F[i0+1] = FL
        F[i0+2] = FL - hR1
        F[i0+3] = F[i0+2] - hR2
        F[i0+4] = FR
    end
    return F
end

# The DG cell geometry of a grid: cells per direction and nodes per cell in y (1 on the slice,
# where a "cell" spans the one y row).
@inline _wt_dg_ncy(g::WTGrid) = g.threeD ? g.ny ÷ WT_NQ : 1
@inline _wt_dg_nqy(g::WTGrid) = g.threeD ? WT_NQ : 1

# The blending flag of a face seen from its cell (cj, cc): an element face takes the smaller of
# its two cells' flags (`cjn`/`ccn` the neighbour cell, 0 = none: a wall or an interior
# sub-face); the blended flux is FL + t (FH − FL).
@inline function _wt_tface(th, cj::Int, cc::Int, cjn::Int, ccn::Int)
    t = th[cj, cc]
    return (cjn == 0 || ccn == 0) ? t : min(t, th[cjn, ccn])
end
@inline _wt_blend(FL, FH, t, r::Int, c::Int) = (fl = FL[r, c]; fl + t * (FH[r, c] - fl))

# The factor θ ∈ [0, 1] of a sub-cell on the DG corrections (F_DG − F_FV) that take water FROM it
# (`dg_limiter = :subcell`; flux-corrected transport, positivity bound only): the FV ledger's
# outflow rate per unit volume `AL`, the corrections' `P`, the content `u`, the family's fastest
# sedimentation outflow fraction `s` in the stage of `dt`. AL + θ P ≤ (1 − 1e-12 − s) u/dt whenever
# the FV ledger alone meets it (θ = 0 otherwise, and in a lead hole). θ P is continuous in u, AL, P
# and s, which the on/off element flag is not.
@inline function _wt_subcell_theta(u, AL, P, s, dt)
    P > 0.0 || return 1.0
    u >= floatmin(Float64) || return 0.0
    B = (1.0 - 1.0e-12 - s) * (u / dt) - AL
    return B <= 0.0 ? 0.0 : B >= P ? 1.0 : B / P
end

# `_wt_dg_lead!`'s last part under `:subcell`: θ of every sub-cell, then each face's correction by
# the θ of its donor. Order-free (no sweep), so mirror-symmetric states stay so.
#
# A NEST CUT (`open`). The correction of an open face is dropped before θ is formed: the face
# carries this patch's FV outflow (bounded, one-signed) or the delivered inflow, as under the
# element flag, so what is booked for the other patch is the flux used here and does not wait for
# the other patch's θ. The faces inside the active range blend up to the cut. The frozen columns
# carry no flux; they are out of the census.
function _wt_dg_subcell!(work::WTWork, fam::WTFamily, U, dt::Float64,
                         open::Union{Nothing,WTOpen} = nothing)
    _wt_dg_subcell_blend!(work, fam, U, dt, open)
    ncy = _wt_dg_ncy(work.grid); ncx = work.grid.nx ÷ WT_NQ
    cis = open === nothing ? (1:ncx) : (((open.ia - 1) ÷ WT_NQ + 1):(open.ib ÷ WT_NQ))
    _wt_dg_subcell_census!(work, fam.moments[1], ((first(cis) - 1) * ncy + 1):(last(cis) * ncy))
    return nothing
end

# the census over the element columns `ccs`: an element with a limited sub-cell counts
function _wt_dg_subcell_census!(work::WTWork, l::Int, ccs::UnitRange{Int})
    th = work.theta[l]; mp = work.dg_map[l]
    nfb = 0
    @inbounds for cc in ccs, cj in axes(th, 1)
        th[cj, cc] < 1.0 && (nfb += 1; mp[cj, cc] += 1.0)
    end
    work.dg_fallback[l] += nfb; work.dg_cells[l] += length(ccs) * size(th, 1)
    return nothing
end

# θ and the blended ledgers. `work.theta[l]` is each element's smallest θ (the census).
function _wt_dg_subcell_blend!(work::WTWork, fam::WTFamily, U, dt::Float64,
                               open::Union{Nothing,WTOpen} = nothing)
    l = fam.moments[1]
    open === nothing || _wt_dg_subcell_cut!(work, l, open)
    _wt_dg_subcell_thetas!(work, fam, U, dt, 1, work.grid.nx ÷ WT_NQ)
    _wt_dg_subcell_faces!(work, l, 1, work.grid.nx + 1)
    return nothing
end

# the open faces of a nest cut carry no correction (before θ is formed)
function _wt_dg_subcell_cut!(work::WTWork, l::Int, open::WTOpen)
    for o in open.faces
        copyto!(view(work.Fx[l], :, o.face), view(work.FxL[l], :, o.face))
    end
    return nothing
end

# θ of every sub-cell of the x elements e1:e2, and each element's smallest
function _wt_dg_subcell_thetas!(work::WTWork, fam::WTFamily, U, dt::Float64, e1::Int, e2::Int)
    g = work.grid
    nz, ny = g.nz, g.ny
    t3 = g.threeD; NQ = WT_NQ
    ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g)
    l = fam.moments[1]; ul = U[l]
    FxL = work.FxL[l]; FzL = work.FzL[l]; Fx = work.Fx[l]; Fz = work.Fz[l]
    FyL = t3 ? work.FyL[l] : FxL; Fy = t3 ? work.Fy[l] : Fx
    θ = work.R[l]; th = work.theta[l]                              # R: scratch, formed after the fluxes
    vx = g.ax.v; vy = g.ay.v; hz = g.az.h; tiny = floatmin(Float64)
    fill!(view(th, :, ((e1 - 1) * ncy + 1):(e2 * ncy)), 1.0)
    @inbounds for c in (NQ * (e1 - 1) * ny + 1):(NQ * e2 * ny), k in 1:nz
        i, j = _wt_ij(g, c)
        fl = _wt_fx(g, i, j); fr = _wt_fx(g, i + 1, j)
        AL = (max(FxL[k, fr], 0.0) + max(-FxL[k, fl], 0.0)) / vx[i] +
             (max(FzL[k+1, c], 0.0) + max(-FzL[k, c], 0.0)) / hz[k]
        P = (max(Fx[k, fr] - FxL[k, fr], 0.0) + max(FxL[k, fl] - Fx[k, fl], 0.0)) / vx[i] +
            (max(Fz[k+1, c] - FzL[k+1, c], 0.0) + max(FzL[k, c] - Fz[k, c], 0.0)) / hz[k]
        if t3
            fd = _wt_fy(g, i, j); fu = _wt_fy(g, i, j + 1)
            AL += (max(FyL[k, fu], 0.0) + max(-FyL[k, fd], 0.0)) / vy[j]
            P += (max(Fy[k, fu] - FyL[k, fu], 0.0) + max(FyL[k, fd] - Fy[k, fd], 0.0)) / vy[j]
        end
        s = 0.0       # over every positive content, subnormal ones too: one left out may fall past its content
        for m in fam.moments
            um = U[m][k, c]
            um > 0.0 && (s = max(s, dt * work.Fs[m][k, c] / (hz[k] * um)))
        end
        θ[k, c] = _wt_subcell_theta(ul[k, c], AL, P, s, dt)
        cj = (k - 1) ÷ NQ + 1; cc = ((i - 1) ÷ NQ) * ncy + (j - 1) ÷ nqy + 1
        th[cj, cc] = min(th[cj, cc], θ[k, c])
    end
    return nothing
end

# the blended ledgers of the x slabs s1:s2 (the x faces of slab s, the y and z faces of its columns)
function _wt_dg_subcell_faces!(work::WTWork, l::Int, s1::Int, s2::Int)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    FxL = work.FxL[l]; FzL = work.FzL[l]; Fx = work.Fx[l]; Fz = work.Fz[l]
    FyL = t3 ? work.FyL[l] : FxL; Fy = t3 ? work.Fy[l] : Fx
    θ = work.R[l]
    @inbounds for f in s1:s2, j in 1:ny
        il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f        # a wall face: D = 0
        fx = _wt_fx(g, f, j); a = _wt_c(g, il, j); b = _wt_c(g, ir, j)
        for k in 1:nz
            D = Fx[k, fx] - FxL[k, fx]
            Fx[k, fx] = FxL[k, fx] + θ[k, D >= 0.0 ? a : b] * D
        end
    end
    t3 && @inbounds for i in s1:min(s2, nx), f in 1:(ny+1)
        jl = f == 1 ? ny : f - 1; jr = f == ny + 1 ? 1 : f
        fy = _wt_fy(g, i, f); a = _wt_c(g, i, jl); b = _wt_c(g, i, jr)
        for k in 1:nz
            D = Fy[k, fy] - FyL[k, fy]
            Fy[k, fy] = FyL[k, fy] + θ[k, D >= 0.0 ? a : b] * D
        end
    end
    @inbounds for c in ((s1 - 1) * ny + 1):(min(s2, nx) * ny), f in 1:(nz+1)
        kl = f == 1 ? nz : f - 1; kr = f == nz + 1 ? 1 : f
        D = Fz[f, c] - FzL[f, c]
        Fz[f, c] = FzL[f, c] + θ[D >= 0.0 ? kl : kr, c] * D
    end
    return nothing
end

# The a posteriori fallback: which elements leave DG for the FV ledger.
#
# THE TEST. No sub-cell may lose more than it holds in the stage -- as an outflow FRACTION of its
# content, the lead's advection plus the FASTEST sedimentation of any moment of the family (a
# non-lead moment loses the lead's advective fraction plus its own fall). A lead hole (not a
# normal positive number) with any outflow at all goes to the fallback. An element fails if any
# of its sub-cells does; its flag θ then falls to 0 and all its faces carry the FV ledger.
#
# WHY IT ITERATES. An element face takes the smaller flag of its two elements, so a fallen
# neighbour replaces the DG flux of the shared face by the FV one, which can be larger or smaller:
# an element that passed may now fail, and one that failed might have passed. Because of the
# second case the set of fallen elements depends on the order the elements are visited in, if
# each sees the flags its predecessors in the same sweep just changed.
#
# ORDER-FREE. Every element of a sweep is therefore tested against the flags of the PREVIOUS
# iterate, θⁿ⁺¹ = θⁿ · pass(θⁿ), and the falls are applied when all are decided. θⁿ⁺¹ is a
# function of θⁿ alone, so no visiting order, element numbering, thread or tile split enters,
# and a mirror-symmetric stage keeps mirror-symmetric flags.
#
# IT ENDS. Flags only fall. A sweep either drops at least one of the N flags or drops none, and
# then the iteration is over: at most N + 1 sweeps, the last one finding nothing.
#
# WHAT IT GUARANTEES. In the last sweep every element still at θ = 1 passed the test on the very
# flags the blended ledger uses; an element at θ = 0 has the FV flux on every face, whose outflow
# the Courant condition of the step bounds. One flux per face, so conservation does not depend
# on the flags at all.

"""
Internal switch (`Ref{Bool}`, default `false`): `true` restores the fallback sweep of the tensor
grids, the tiles and the ring columns as it was before 2026-12-24 -- flags changed in place, in
element order, so the result depends on that order. For bitwise comparison with older results
only; not a configuration option. Read by the process that runs the transport (the loop master).
"""
const WT_DG_SWEEP_IN_PLACE = Ref(false)

"""
    _wt_dg_sweep!(work, fam, U, dt, cis, thn) -> Bool

One a posteriori sweep over the x elements `cis` (every y and z element of each): tests the
elements still at θ = 1 against the flags `work.theta[lead]` and writes their next flag into
`thn`. Returns whether one fell. `thn` is a second array (`work.thetan[lead]`; the caller applies
it with [`_wt_dg_fall!`](@ref)) or `work.theta[lead]` itself, the superseded in-place sweep.
"""
function _wt_dg_sweep!(work::WTWork, fam::WTFamily, U, dt::Float64, cis::AbstractVector{Int},
                       thn::AbstractMatrix)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    NQ = WT_NQ
    ncx = nx ÷ NQ; ncz = nz ÷ NQ; ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g)
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    lead = fam.moments[1]
    ul = U[lead]
    FxL = work.FxL[lead]; FzL = work.FzL[lead]
    FxH = work.Fx[lead]; FzH = work.Fz[lead]
    FyL = t3 ? work.FyL[lead] : FxL; FyH = t3 ? work.Fy[lead] : FxH
    Fs = work.Fs[lead]
    th = work.theta[lead]
    vx = g.ax.v; vy = g.ay.v; hz = g.az.h
    tiny = floatmin(Float64)
    changed = false
    @inbounds for ci in cis, cy in 1:ncy, cj in 1:ncz
        cc = (ci - 1) * ncy + cy
        th[cj, cc] == 0.0 && continue
        i0 = NQ * (ci - 1); k0 = NQ * (cj - 1); y0 = nqy * (cy - 1)
        cl = _wt_left(ci, ncx, perx); cr = _wt_right(ci, ncx, perx)
        cb = _wt_left(cj, ncz, perz); ct = _wt_right(cj, ncz, perz)
        ccl = cl == 0 ? 0 : (cl - 1) * ncy + cy; ccr = cr == 0 ? 0 : (cr - 1) * ncy + cy
        bad = false
        for di in 1:NQ, dy in 1:nqy, dk in 1:NQ
            i = i0 + di; k = k0 + dk; j = y0 + dy
            c = _wt_c(g, i, j)
            fxl = _wt_blend(FxL, FxH, _wt_tface(th, cj, cc, cj, di == 1 ? ccl : 0), k, _wt_fx(g, i, j))
            fxr = _wt_blend(FxL, FxH, _wt_tface(th, cj, cc, cj, di == NQ ? ccr : 0), k, _wt_fx(g, i + 1, j))
            fzb = _wt_blend(FzL, FzH, _wt_tface(th, cj, cc, dk == 1 ? cb : 0, cc), k, c)
            fzt = _wt_blend(FzL, FzH, _wt_tface(th, cj, cc, dk == NQ ? ct : 0, cc), k + 1, c)
            if t3
                cd = _wt_left(cy, ncy, pery); cu = _wt_right(cy, ncy, pery)
                ccd = cd == 0 ? 0 : (ci - 1) * ncy + cd; ccu = cu == 0 ? 0 : (ci - 1) * ncy + cu
                fyd = _wt_blend(FyL, FyH, _wt_tface(th, cj, cc, cj, dy == 1 ? ccd : 0), k, _wt_fy(g, i, j))
                fyu = _wt_blend(FyL, FyH, _wt_tface(th, cj, cc, cj, dy == nqy ? ccu : 0), k, _wt_fy(g, i, j + 1))
                adv = (max(fxr, 0.0) + max(-fxl, 0.0)) / vx[i] +
                      (max(fyu, 0.0) + max(-fyd, 0.0)) / vy[j] +
                      (max(fzt, 0.0) + max(-fzb, 0.0)) / hz[k]
            else
                adv = (max(fxr, 0.0) + max(-fxl, 0.0)) / vx[i] +
                      (max(fzt, 0.0) + max(-fzb, 0.0)) / hz[k]
            end
            u = ul[k, c]
            if u < tiny
                if adv + Fs[k, c] > 0.0
                    bad = true
                    break
                end
                continue
            end
            sfr = Fs[k, c] / (hz[k] * u)
            for mi in 2:length(fam.moments)
                mm = fam.moments[mi]
                um = U[mm][k, c]
                um >= tiny && (sfr = max(sfr, work.Fs[mm][k, c] / (hz[k] * um)))
            end
            if dt * (adv / u + sfr) > 1.0
                bad = true
                break
            end
        end
        thn[cj, cc] = bad ? 0.0 : 1.0
        changed |= bad
    end
    return changed
end

"""
    _wt_dg_fall!(work, fam, cis)

Apply the falls a sweep decided: `θ ← thetan` on the elements of the x elements `cis` still at 1.
"""
function _wt_dg_fall!(work::WTWork, fam::WTFamily, cis::AbstractVector{Int})
    lead = fam.moments[1]
    th = work.theta[lead]; thn = work.thetan[lead]
    ncy = _wt_dg_ncy(work.grid)
    @inbounds for ci in cis, cy in 1:ncy
        cc = (ci - 1) * ncy + cy
        for cj in axes(th, 1)
            th[cj, cc] == 0.0 || (th[cj, cc] = thn[cj, cc])
        end
    end
    return nothing
end

"""
    _wt_dg_fixed_point!(work, fam, U, dt, cis) -> Int

Sweep until no flag falls; returns the number of sweeps (at most the number of elements + 1).
`cis` is every x element of the grid, in any order: the flags do not depend on it.
"""
function _wt_dg_fixed_point!(work::WTWork, fam::WTFamily, U, dt::Float64, cis::AbstractVector{Int})
    lead = fam.moments[1]
    inplace = WT_DG_SWEEP_IN_PLACE[]
    thn = inplace ? work.theta[lead] : work.thetan[lead]
    ns = 1
    while _wt_dg_sweep!(work, fam, U, dt, cis, thn)
        inplace || _wt_dg_fall!(work, fam, cis)
        ns += 1
    end
    return ns
end

"""
    _wt_dg_lead!(work, fam, U, dt)

DG-P2 ledger of a family's lead moment with the a posteriori FV fallback. On entry
`work.Fx/Fy/Fz[lead]` hold the FV (PLM) advective ledger and `work.Fs[lead]` its sedimentation;
on exit they hold the blended advective ledger. `work.theta[lead]` is the per-cell flag.
"""
function _wt_dg_lead!(work::WTWork, fam::WTFamily, U, dt::Float64,
                      open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nx = g.nx; ncx = nx ÷ WT_NQ
    lead = fam.moments[1]
    # the DG ledgers, line by line
    _wt_dg_lines_x!(work, lead, 1, g.nz * g.ny, open)
    _wt_dg_lines_yz!(work, lead, 1, nx)
    # Zhang-Shu or unlimited: the DG ledger as it is (the scaling, if any, acts on the stage
    # result in `_wt_family_stage!`)
    if work.dg_limiter === :zhangshu || work.dg_limiter === :none
        fill!(work.theta[lead], 1.0)
        work.dg_cells[lead] += length(work.theta[lead])
        return nothing
    end
    work.dg_limiter === :subcell && return _wt_dg_subcell!(work, fam, U, dt, open)
    _wt_dg_apriori!(work, lead, 1, ncx)
    # a nest-cut grid: the frozen cells run the fallback, so an open face (the smaller flag of
    # its two cells) always carries the FV ledger -- this patch's bounded PLM outflow, never a
    # DG trace the other patch could not afford to receive, or the delivered inflow
    open === nothing || _wt_open_frozen_theta!(work.theta[lead], open)
    # a posteriori: the outflow test, iterated to its fixed point
    _wt_dg_fixed_point!(work, fam, U, dt, 1:ncx)
    _wt_dg_blend_faces!(work, lead, 1, nx + 1)
    _wt_dg_census!(work, lead, _wt_dg_active(work, open))
    return nothing
end

# The pieces of the lead's DG ledger over a RANGE, each writing only its own elements: the parts
# `_wt_dg_lead!` runs in one piece and the grid-parallel stage (`_wt_stage_dg!`) in one per thread.

# The x lines t1:t2 of the nz·ny lines, t = (jy − 1)·nz + k: the FV ledger kept as the fallback,
# the DG ledger in its place. (On the slice, ny = 1, a range is a band of levels.)
function _wt_dg_lines_x!(work::WTWork, lead::Int, t1::Int, t2::Int, open::Union{Nothing,WTOpen})
    g = work.grid
    nz, ny, ncol = g.nz, g.ny, g.ncol
    ncx = g.nx ÷ WT_NQ; perx = g.ax.periodic
    FxH = work.Fx[lead]; FxL = work.FxL[lead]; Fex = work.Fex[lead]; ql = work.q[lead]; Gx = work.Gx
    nfx = size(FxH, 2); nex = size(Fex, 2)
    for jy in ((t1 - 1) ÷ nz + 1):((t2 - 1) ÷ nz + 1)
        k1 = max(t1 - (jy - 1) * nz, 1); k2 = min(t2 - (jy - 1) * nz, nz)
        @inbounds for f in jy:ny:nfx, k in k1:k2
            FxL[k, f] = FxH[k, f]
        end
        if open === nothing
            @inbounds for k in k1:k2
                _wt_dg_line!(view(FxH, k, jy:ny:nfx), view(Fex, k, jy:ny:nex), view(ql, k, jy:ny:ncol),
                             view(Gx, k, jy:ny:nfx), ncx, perx)
            end
        else
            # a nest-cut grid (the slice): an open face's element flux is the delivered inflow where
            # the mass flux points inward (`_wt_open_dg_fe`)
            @inbounds for k in k1:k2
                e1, v1, e2, v2 = _wt_open_dg_fe(open, Gx, k, lead)
                _wt_dg_line!(view(FxH, k, :), view(Fex, k, :), view(ql, k, :), view(Gx, k, :),
                             ncx, perx, e1, v1, e2, v2)
            end
        end
    end
    return nothing
end

# the y (the box) and z lines of the x slabs s1:s2, likewise
function _wt_dg_lines_yz!(work::WTWork, lead::Int, s1::Int, s2::Int)
    g = work.grid
    nz, ny = g.nz, g.ny
    ncz = nz ÷ WT_NQ; ncy = _wt_dg_ncy(g)
    pery = g.ay.periodic; perz = g.az.periodic
    ql = work.q[lead]
    if g.threeD
        FyH = work.Fy[lead]; FyL = work.FyL[lead]; Fey = work.Fey[lead]; Gy = work.Gy
        @inbounds for i in s1:s2
            fr = ((i-1)*(ny+1)+1):(i*(ny+1)); er = ((i-1)*(ncy+1)+1):(i*(ncy+1)); cr = ((i-1)*ny+1):(i*ny)
            for f in fr, k in 1:nz
                FyL[k, f] = FyH[k, f]
            end
            for k in 1:nz
                _wt_dg_line!(view(FyH, k, fr), view(Fey, k, er), view(ql, k, cr), view(Gy, k, fr), ncy, pery)
            end
        end
    end
    FzH = work.Fz[lead]; FzL = work.FzL[lead]; Fez = work.Fez[lead]; Gz = work.Gz
    @inbounds for i in ((s1 - 1) * ny + 1):(s2 * ny)
        for f in 1:(nz+1)
            FzL[f, i] = FzH[f, i]
        end
        _wt_dg_line!(view(FzH, :, i), view(Fez, :, i), view(ql, :, i), view(Gz, :, i), ncz, perz)
    end
    return nothing
end

# The flags of the x elements e1:e2 before the a posteriori test: the smoothness indicator on every
# line of every cell (`:mood`), 1 (`:mood_outflow`, which keeps the a posteriori test only).
function _wt_dg_apriori!(work::WTWork, lead::Int, e1::Int, e2::Int)
    g = work.grid
    NQ = WT_NQ
    ncz = g.nz ÷ NQ; ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g); t3 = g.threeD
    ql = work.q[lead]; th = work.theta[lead]
    mood = work.dg_limiter === :mood
    @inbounds for ci in e1:e2, cy in 1:ncy, cj in 1:ncz
        bad = false
        if mood
            i0 = NQ * (ci - 1); k0 = NQ * (cj - 1); y0 = nqy * (cy - 1)
            for dy in 1:nqy, d in 1:NQ
                j = y0 + dy
                bad |= _wt_dg_troubled(ql[k0+d, _wt_c(g, i0 + 1, j)], ql[k0+d, _wt_c(g, i0 + 2, j)],
                                       ql[k0+d, _wt_c(g, i0 + NQ, j)])
                c = _wt_c(g, i0 + d, j)
                bad |= _wt_dg_troubled(ql[k0+1, c], ql[k0+2, c], ql[k0+NQ, c])
            end
            if t3
                for dk in 1:NQ, d in 1:NQ
                    bad |= _wt_dg_troubled(ql[k0+dk, _wt_c(g, i0 + d, y0 + 1)],
                                           ql[k0+dk, _wt_c(g, i0 + d, y0 + 2)],
                                           ql[k0+dk, _wt_c(g, i0 + d, y0 + NQ)])
                end
            end
        end
        th[cj, (ci - 1) * ncy + cy] = bad ? 0.0 : 1.0
    end
    return nothing
end

# The blended ledger of the x slabs s1:s2 (the x faces of slab s, the y and z faces of its columns,
# s ≤ nx) from the final flags.
function _wt_dg_blend_faces!(work::WTWork, lead::Int, s1::Int, s2::Int)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    NQ = WT_NQ; t3 = g.threeD
    ncx = nx ÷ NQ; ncz = nz ÷ NQ; ncy = _wt_dg_ncy(g); nqy = _wt_dg_nqy(g)
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    FxL = work.FxL[lead]; FzL = work.FzL[lead]
    FxH = work.Fx[lead]; FzH = work.Fz[lead]
    th = work.theta[lead]
    @inbounds for f in s1:s2, jy in 1:ny, k in 1:nz
        ci = min((f - 1) ÷ NQ + 1, ncx); cy = (jy - 1) ÷ nqy + 1; cj = (k - 1) ÷ NQ + 1
        cc = (ci - 1) * ncy + cy
        left = mod1(f, NQ) == 1 && f <= nx; right = f == nx + 1
        cn = left ? _wt_left(ci, ncx, perx) : right ? _wt_right(ci, ncx, perx) : 0
        fx = _wt_fx(g, f, jy)
        FxH[k, fx] = _wt_blend(FxL, FxH, _wt_tface(th, cj, cc, cj, cn == 0 ? 0 : (cn - 1) * ncy + cy), k, fx)
    end
    if t3
        FyL = work.FyL[lead]; FyH = work.Fy[lead]
        @inbounds for i in s1:min(s2, nx), f in 1:(ny+1), k in 1:nz
            ci = (i - 1) ÷ NQ + 1; cy = min((f - 1) ÷ NQ + 1, ncy); cj = (k - 1) ÷ NQ + 1
            cc = (ci - 1) * ncy + cy
            left = mod1(f, NQ) == 1 && f <= ny; right = f == ny + 1
            cn = left ? _wt_left(cy, ncy, pery) : right ? _wt_right(cy, ncy, pery) : 0
            fy = _wt_fy(g, i, f)
            FyH[k, fy] = _wt_blend(FyL, FyH, _wt_tface(th, cj, cc, cj, cn == 0 ? 0 : (ci - 1) * ncy + cn), k, fy)
        end
    end
    @inbounds for c in ((s1 - 1) * ny + 1):(min(s2, nx) * ny), k in 1:(nz+1)
        i, jy = _wt_ij(g, c)
        ci = (i - 1) ÷ NQ + 1; cy = (jy - 1) ÷ nqy + 1; cj = min((k - 1) ÷ NQ + 1, ncz)
        cc = (ci - 1) * ncy + cy
        bottom = mod1(k, NQ) == 1 && k <= nz; top = k == nz + 1
        cn = bottom ? _wt_left(cj, ncz, perz) : top ? _wt_right(cj, ncz, perz) : 0
        FzH[k, c] = _wt_blend(FzL, FzH, _wt_tface(th, cj, cc, cn, cc), k, c)
    end
    return nothing
end

# the x elements a patch transports: all, or those a nest cut leaves active (the frozen cells are
# not this patch's: out of the fallback census)
_wt_dg_active(work::WTWork, ::Nothing) = 1:(work.grid.nx ÷ WT_NQ)
_wt_dg_active(::WTWork, open::WTOpen) = ((open.ia - 1) ÷ WT_NQ + 1):(open.ib ÷ WT_NQ)

# the fallback census of the x elements `cis` (integers and whole counts: order-free)
function _wt_dg_census!(work::WTWork, lead::Int, cis::UnitRange{Int})
    th = work.theta[lead]; mp = work.dg_map[lead]
    ncy = _wt_dg_ncy(work.grid)
    ccs = ((first(cis) - 1) * ncy + 1):(last(cis) * ncy)
    nfb = 0
    @inbounds for cc in ccs, cj in axes(th, 1)
        th[cj, cc] == 0.0 && (nfb += 1; mp[cj, cc] += 1.0)
    end
    work.dg_fallback[lead] += nfb
    work.dg_cells[lead] += length(ccs) * size(th, 1)
    return nothing
end

"""
    wt_stage_fluxes!(work, U, rhod, W)

The face fluxes of one stage for every moment: `work.Fx[m]` (advective, x), `work.Fy[m]`
(advective, y; the 3-D box), `work.Fz[m]` (net upward: advective minus sedimentation, z) and
`work.Fs[m]` (the downward sedimentation flux alone), from the moment densities `U[m]` at the
stage dry density `rhod`. `W[m]` is the fall speed (≥ 0, downward) of moment `m`, or `nothing`
for a non-sedimenting moment.

This is the whole flux interface: any scheme that fills these ledgers can replace it. The
horizontal and vertical fluxes are formed from the same stage state and summed in one update
(UNSPLIT, dimension by dimension in the reconstruction only).
"""
function _wt_family_fluxes!(work::WTWork, fam::WTFamily, U, rhod::AbstractMatrix, W;
                           dt::Float64 = 0.0, open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nz, nx, ny, ncol = g.nz, g.nx, g.ny, g.ncol
    t3 = g.threeD
    recon = work.reconstruction
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    # mixing ratios; the LEAD's reconstruction (every non-lead flux is built from the lead's)
    for m in fam.moments
        q = work.q[m]; u = U[m]
        @inbounds for i in 1:ncol, k in 1:nz
            q[k, i] = u[k, i] / rhod[k, i]
        end
    end
    let m = fam.moments[1]
        _wt_plm_x!(work.dqx[m], work.q[m], g, recon)
        t3 && _wt_plm_y!(work.dqy[m], work.q[m], g, recon)
        _wt_plm_z!(work.dqz[m], work.q[m], g, recon)
    end
    begin
        lead = fam.moments[1]
        ql = work.q[lead]; dxl = work.dqx[lead]; dyl = work.dqy[lead]; dzl = work.dqz[lead]
        Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]
        ul = U[lead]
        # x faces, lead moment
        @inbounds for f in 1:(nx+1), j in 1:ny
            fx = _wt_fx(g, f, j)
            if !perx && (f == 1 || f == nx + 1)
                for k in 1:nz
                    Fxl[k, fx] = 0.0
                end
                continue
            end
            il = _wt_c(g, f == 1 ? nx : f - 1, j)
            ir = _wt_c(g, f == nx + 1 ? 1 : f, j)
            for k in 1:nz
                G = Gx[k, fx]
                Fxl[k, fx] = G >= 0.0 ? G * _wt_face(ql[k, il], dxl[k, il]) :
                                        G * _wt_face(ql[k, ir], -dxl[k, ir])
            end
        end
        # y faces, lead moment (the 3-D box)
        t3 && @inbounds for i in 1:nx, f in 1:(ny+1)
            fy = _wt_fy(g, i, f)
            if !pery && (f == 1 || f == ny + 1)
                for k in 1:nz
                    Fyl[k, fy] = 0.0
                end
                continue
            end
            jl = _wt_c(g, i, f == 1 ? ny : f - 1)
            jr = _wt_c(g, i, f == ny + 1 ? 1 : f)
            for k in 1:nz
                G = Gy[k, fy]
                Fyl[k, fy] = G >= 0.0 ? G * _wt_face(ql[k, jl], dyl[k, jl]) :
                                        G * _wt_face(ql[k, jr], -dyl[k, jr])
            end
        end
        # z faces, lead moment (advective part)
        @inbounds for i in 1:ncol
            for f in 1:(nz+1)
                if !perz && (f == 1 || f == nz + 1)
                    Fzl[f, i] = 0.0
                    continue
                end
                kl = f == 1 ? nz : f - 1
                kr = f == nz + 1 ? 1 : f
                G = Gz[f, i]
                Fzl[f, i] = G >= 0.0 ? G * _wt_face(ql[kl, i], dzl[kl, i]) :
                                       G * _wt_face(ql[kr, i], -dzl[kr, i])
            end
        end
        # a nest-cut grid: an open face carries the delivered inflow where the mass flux points
        # inward (before DG copies this ledger as its fallback)
        open === nothing || _wt_open_inward!(work, open, lead)
        # DG-P2 with the a posteriori FV fallback replaces the lead's advective ledger; its
        # positivity check needs the sedimentation outflow, so that is formed first.
        if recon === :dg
            _wt_sed_fluxes!(work, fam, rhod, W)
            _wt_dg_lead!(work, fam, U, dt, open)
        end
        # the other moments share the lead's flux through the upwind ratio (the donor is the
        # cell the lead's flux leaves: the same as the mass flux's upwind cell under FV)
        dgr = recon === :dg
        if _wt_ratio_second(work) && length(fam.moments) > 1
            recon === :dg || _wt_sed_fluxes!(work, fam, rhod, W)
            _wt_ratio_fluxes!(work, fam, U, dt, dgr)
        end
        for mi in 2:length(fam.moments)
            _wt_ratio_second(work) && break
            m = fam.moments[mi]
            Fxm = work.Fx[m]; Fym = work.Fy[m]; Fzm = work.Fz[m]; um = U[m]
            @inbounds for f in 1:(nx+1), j in 1:ny
                fx = _wt_fx(g, f, j)
                if !perx && (f == 1 || f == nx + 1)
                    for k in 1:nz
                        Fxm[k, fx] = 0.0
                    end
                    continue
                end
                il = _wt_c(g, f == 1 ? nx : f - 1, j)
                ir = _wt_c(g, f == nx + 1 ? 1 : f, j)
                for k in 1:nz
                    G = Gx[k, fx]
                    fwd = dgr ? Fxl[k, fx] >= 0.0 : G >= 0.0
                    iu = fwd ? il : ir
                    Fxm[k, fx] = _wt_shared_flux(Fxl[k, fx], ul[k, iu], um[k, iu])
                end
            end
            t3 && @inbounds for i in 1:nx, f in 1:(ny+1)
                fy = _wt_fy(g, i, f)
                if !pery && (f == 1 || f == ny + 1)
                    for k in 1:nz
                        Fym[k, fy] = 0.0
                    end
                    continue
                end
                jl = _wt_c(g, i, f == 1 ? ny : f - 1)
                jr = _wt_c(g, i, f == ny + 1 ? 1 : f)
                for k in 1:nz
                    G = Gy[k, fy]
                    fwd = dgr ? Fyl[k, fy] >= 0.0 : G >= 0.0
                    ju = fwd ? jl : jr
                    Fym[k, fy] = _wt_shared_flux(Fyl[k, fy], ul[k, ju], um[k, ju])
                end
            end
            @inbounds for i in 1:ncol
                for f in 1:(nz+1)
                    if !perz && (f == 1 || f == nz + 1)
                        Fzm[f, i] = 0.0
                        continue
                    end
                    kl = f == 1 ? nz : f - 1
                    kr = f == nz + 1 ? 1 : f
                    G = Gz[f, i]
                    fwd = dgr ? Fzl[f, i] >= 0.0 : G >= 0.0
                    ku = fwd ? kl : kr
                    Fzm[f, i] = _wt_shared_flux(Fzl[f, i], ul[ku, i], um[ku, i])
                end
            end
        end
    end
    # sedimentation: each moment at its own speed, from the cell above the face; zero-flux lid,
    # outflow ground (already formed under :dg)
    (recon === :dg || (_wt_ratio_second(work) && length(fam.moments) > 1)) ||
        _wt_sed_fluxes!(work, fam, rhod, W)
    for m in fam.moments
        W[m] === nothing && continue
        Fs = work.Fs[m]; Fz = work.Fz[m]
        @inbounds for i in 1:ncol, f in 1:nz
            Fz[f, i] -= Fs[f, i]
        end
    end
    return work
end

# A non-lead moment's advective face flux. Where the donor holds lead mass it is the donor's
# number (or habit moment) times the lead's OUTFLOW FRACTION through this face, `Fq/ul`, which
# the bounded reconstruction (FV) or the MOOD outflow test (DG) keeps ≤ the donor's content per
# step — so the moment's outflow is bounded by its own content and the ratio of the receiver is a
# convex combination of donors' ratios. A donor hole in the moment (um ≤ 0) sends nothing, and a
# donor whose LEAD MASS is ≤ 0 sends no moment of the family at all: the family is a hole there
# and fills only by inflow. (Number in a mass hole is the debt state the microphysics' overdraw
# leaves; letting it advect on its own flux carried number with no mass into its neighbours and
# broke the receivers' n/q bound, measured.) A SUBNORMAL lead mass is a hole too: its flux
# underflows, `Fq/ul` is then not the outflow fraction (measured: n 1223 -> -49.5 under DG at
# Courant 0.499 with a few-ulp lead), so the family is a hole wherever the lead mass is not a
# normal positive number.
@inline function _wt_shared_flux(Fq, ul, um)
    (ul >= floatmin(Float64) && um > 0.0) || return 0.0
    return um * (Fq / ul)
end

# The candidate face ratio of a non-lead moment at one face (pass 1 of `_wt_ratio_fluxes!`):
# the donor's ratio `rc` plus its slope `s` times the face offset `d`, clamped between the
# donor's and the receiver's ratio `rd` (a hole receiver takes the donor's ratio); NaN for a hole
# donor, which sends nothing.
@inline function _wt_rcand(rc, um_up, s, d, rd)
    (isnan(rc) || um_up <= 0.0) && return NaN
    rf = rc + s * d
    return isnan(rd) ? rc : clamp(rf, min(rc, rd), max(rc, rd))
end

# The candidate with the receiver's ratio as the donor sees it (`_wt_ratio_nb`; `qc`, `qd` the donor's and
# the receiver's lead mixing ratios).
@inline _wt_rcand(rc, um_up, s, d, rd, ct::Bool, qc, qd) =
    _wt_rcand(rc, um_up, s, d, _wt_ratio_nb(ct, rc, rd, qc, qd))

# The face offset of the donor centroid from the face: `xf[f] − xc[iu]`, across the seam on a
# periodic axis.
@inline function _wt_doff(ax::WTAxis, f::Int, iu::Int, fwd::Bool, n::Int)
    @inbounds return fwd ? ax.dof[f] : ax.dob[f]
end

# The margin of a non-lead moment's content bound. Under `:subcell` a limited donor's lead leaves up to
# the fraction 1 − 1e-12, so a moment allowed exactly its content ends at rounding of zero, either
# sign (measured: numbers of -4e-64); 1e-13 keeps it non-negative, far above the ~1e-16 of the face
# sums and below the lead's own 1e-12. 0.0 for every other limiter: their bits are unchanged.
@inline _wt_lambda_margin(work) = _wt_subcell(work) ? 1.0e-13 : 0.0
# whether the DG ledger is blended per sub-cell (the FV transport ignores the DG limiter)
@inline _wt_subcell(work) = work.reconstruction === :dg && work.dg_limiter === :subcell

# The limiter factor λ of one donor (pass 2 of `_wt_ratio_fluxes!`): its outflow sums `A`, `D`,
# its neighbourhood bounds `lo`, `hi`, content `u` (lead), `uM` (moment), its own sedimentation
# outflow fraction `s_m`, and the margin `mg` (`_wt_lambda_margin`) its content bound keeps.
@inline function _wt_lambda(rc, lo, hi, A, D, u, s_m, mg = 0.0)
    λ = 1.0
    if D > 0.0
        λ = min(λ, (rc - lo) * (u - A) / D, rc * (u * (1.0 - s_m) * (1.0 - mg) - A) / D)
    elseif D < 0.0
        λ = min(λ, (rc - hi) * (u - A) / D)
    end
    return max(λ, 0.0)
end

# One donor's limiter factor (pass 2, `_wt_ratio_fluxes!` / `_wt_ph_lambda!`) at sub-cell
# (k, column c = (i, j)): the outflow sums over its x, y (3-D) and z faces in that order, its
# neighbourhood bounds, then `_wt_lambda`. `fwdx(k, f)` etc. say whether the lead's flux at face f
# leaves its LEFT (lower) cell.
@inline function _wt_lambda_cell(g::WTGrid, r, um, ul, Fxl, Fyl, Fzl, Fxm, Fym, Fzm, Fs,
                                 Gx, Gy, Gz, dgr::Bool, k::Int, c::Int, dt::Float64,
                                 mg::Float64, ct::Bool, q)
    nz, nx, ny = g.nz, g.nx, g.ny
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    vx = g.ax.v; vy = g.ay.v; hz = g.az.h
    i, j = _wt_ij(g, c)
    @inbounds begin
        rc = r[k, c]
        (isnan(rc) || um[k, c] <= 0.0) && return 0.0
        A = 0.0; D = 0.0
        # x faces: left face i (outflow when the lead flux leaves leftward), right face i+1
        if perx || i > 1
            f = _wt_fx(g, i, j); Fq = Fxl[k, f]
            if (dgr ? Fq < 0.0 : Gx[k, f] < 0.0)
                a = -dt * Fq / vx[i]; A += a; D += (Fxm[k, f] - rc) * a
            end
        end
        if perx || i < nx
            f = _wt_fx(g, i + 1, j); Fq = Fxl[k, f]
            if (dgr ? Fq >= 0.0 : Gx[k, f] >= 0.0)
                a = dt * Fq / vx[i]; A += a; D += (Fxm[k, f] - rc) * a
            end
        end
        if g.threeD
            if pery || j > 1
                f = _wt_fy(g, i, j); Fq = Fyl[k, f]
                if (dgr ? Fq < 0.0 : Gy[k, f] < 0.0)
                    a = -dt * Fq / vy[j]; A += a; D += (Fym[k, f] - rc) * a
                end
            end
            if pery || j < ny
                f = _wt_fy(g, i, j + 1); Fq = Fyl[k, f]
                if (dgr ? Fq >= 0.0 : Gy[k, f] >= 0.0)
                    a = dt * Fq / vy[j]; A += a; D += (Fym[k, f] - rc) * a
                end
            end
        end
        if perz || k > 1
            Fq = Fzl[k, c]
            if (dgr ? Fq < 0.0 : Gz[k, c] < 0.0)
                a = -dt * Fq / hz[k]; A += a; D += (Fzm[k, c] - rc) * a
            end
        end
        if perz || k < nz
            Fq = Fzl[k+1, c]
            if (dgr ? Fq >= 0.0 : Gz[k+1, c] >= 0.0)
                a = dt * Fq / hz[k]; A += a; D += (Fzm[k+1, c] - rc) * a
            end
        end
        # neighbourhood bounds (itself and its face neighbours with a ratio)
        lo = rc; hi = rc
        il = _wt_left(i, nx, perx); ir = _wt_right(i, nx, perx)
        kb = _wt_left(k, nz, perz); kt = _wt_right(k, nz, perz)
        for (kk, cc) in ((k, il == 0 ? 0 : _wt_c(g, il, j)), (k, ir == 0 ? 0 : _wt_c(g, ir, j)),
                         (kb, c), (kt, c))
            (kk == 0 || cc == 0) && continue
            v = _wt_ratio_nb(ct, rc, r[kk, cc], q[k, c], q[kk, cc])
            isnan(v) && continue
            lo = min(lo, v); hi = max(hi, v)
        end
        if g.threeD
            jd = _wt_left(j, ny, pery); ju = _wt_right(j, ny, pery)
            for cc in (jd == 0 ? 0 : _wt_c(g, i, jd), ju == 0 ? 0 : _wt_c(g, i, ju))
                cc == 0 && continue
                v = _wt_ratio_nb(ct, rc, r[k, cc], q[k, c], q[k, cc])
                isnan(v) && continue
                lo = min(lo, v); hi = max(hi, v)
            end
        end
        u = ul[k, c]; uM = um[k, c]
        s_m = dt * Fs[k, c] / (hz[k] * uM)
        return _wt_lambda(rc, lo, hi, A, D, u, s_m, mg)
    end
end

"""
    _wt_ratio_fluxes!(work, fam, U, dt, dgr)

The advective fluxes of a family's non-lead moments with a SECOND-ORDER, BOUNDED face ratio
(`ratio_reconstruction = :limited`). For a moment `m` with cell ratio `r = u_m/u_q` (the lead's
mass-weighted mean ratio), the face flux is `F_m = r_f F_q`, `F_q` the lead's flux, with

  1. a candidate face ratio `r_c + σ (x_f − x_c)` from the donor's minmod ratio slope (centre
     differences of the neighbours' ratios), clamped between the donor's ratio and the
     receiver's (a hole receiver takes the donor's ratio: no new extremum can enter);
  2. one factor `λ ∈ [0, 1]` per donor scaling all its outgoing deviations `r_f − r_c`, the
     largest for which (i) the donor's REMAINING ratio `(u_m − M)/(u_q − A)` stays inside the
     range of the ratios of itself and its face neighbours and (ii) the moment's outflow plus its
     own sedimentation stays within its content. `A`, `M` are the stage's lead and moment
     advective outflows. `λ = 0` is the donor-ratio flux, which satisfies both, so `λ` exists.
Every receiver's new ratio is then a convex combination of ratios inside its neighbourhood
range, and every moment's outflow is bounded by its content. A donor whose lead mass is not a
normal positive number, or whose moment is ≤ 0, sends nothing (the hole rule). On the 3-D box
the y faces and neighbours enter every step alongside the x ones.

Under `:limited` a neighbour with any lead mass counts in full and a hole not at all, so the moment's
flux is not a continuous function of the lead mass next door. `ratio_reconstruction = :continuous`
(the model's default, `WT_RATIO_DEFAULT`) closes that jump: `_wt_ratio_nb`.
"""
function _wt_ratio_fluxes!(work::WTWork, fam::WTFamily, U, dt::Float64, dgr::Bool)
    g = work.grid
    nz, nx, ny, ncol = g.nz, g.nx, g.ny, g.ncol
    t3 = g.threeD
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    lead = fam.moments[1]; ql = work.q[lead]; ct = _wt_ratio_cont(work)
    ul = U[lead]; Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]
    tiny = floatmin(Float64)
    for mi in 2:length(fam.moments)
        m = fam.moments[mi]
        r = work.rr[m]; sx = work.rsx[m]; sy = work.rsy[m]; sz = work.rsz[m]; lam = work.rlam[m]
        um = U[m]; Fxm = work.Fx[m]; Fym = work.Fy[m]; Fzm = work.Fz[m]; Fs = work.Fs[m]
        # cell ratios (a lead hole has none: NaN keeps it out of every slope and bound)
        @inbounds for i in 1:ncol, k in 1:nz
            r[k, i] = ul[k, i] >= tiny ? max(um[k, i], 0.0) / ul[k, i] : NaN
        end
        # minmod slopes of the ratio in x, y and z (zero at a hole neighbour and at a wall)
        @inbounds for c in 1:ncol, k in 1:nz
            _wt_ratio_slopes!(g, r, sx, sy, sz, k, c, ct, ql)
        end
        # pass 1: candidate face ratios into the flux arrays (as r_f, converted to fluxes below)
        @inbounds for f in 1:(nx+1), j in 1:ny
            fx = _wt_fx(g, f, j)
            if !perx && (f == 1 || f == nx + 1)
                for k in 1:nz
                    Fxm[k, fx] = 0.0
                end
                continue
            end
            il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
            for k in 1:nz
                Fq = Fxl[k, fx]
                fwd = dgr ? Fq >= 0.0 : Gx[k, fx] >= 0.0
                iu = fwd ? il : ir; id = fwd ? ir : il
                cu = _wt_c(g, iu, j); cd = _wt_c(g, id, j)
                Fxm[k, fx] = _wt_rcand(r[k, cu], um[k, cu], sx[k, cu], _wt_doff(g.ax, f, iu, fwd, nx),
                                       r[k, cd], ct, ql[k, cu], ql[k, cd])
            end
        end
        t3 && @inbounds for i in 1:nx, f in 1:(ny+1)
            fy = _wt_fy(g, i, f)
            if !pery && (f == 1 || f == ny + 1)
                for k in 1:nz
                    Fym[k, fy] = 0.0
                end
                continue
            end
            jl = f == 1 ? ny : f - 1; jr = f == ny + 1 ? 1 : f
            for k in 1:nz
                Fq = Fyl[k, fy]
                fwd = dgr ? Fq >= 0.0 : Gy[k, fy] >= 0.0
                ju = fwd ? jl : jr; jd = fwd ? jr : jl
                cu = _wt_c(g, i, ju); cd = _wt_c(g, i, jd)
                Fym[k, fy] = _wt_rcand(r[k, cu], um[k, cu], sy[k, cu], _wt_doff(g.ay, f, ju, fwd, ny),
                                       r[k, cd], ct, ql[k, cu], ql[k, cd])
            end
        end
        @inbounds for i in 1:ncol, f in 1:(nz+1)
            if !perz && (f == 1 || f == nz + 1)
                Fzm[f, i] = 0.0
                continue
            end
            kl = f == 1 ? nz : f - 1; kr = f == nz + 1 ? 1 : f
            Fq = Fzl[f, i]
            fwd = dgr ? Fq >= 0.0 : Gz[f, i] >= 0.0
            ku = fwd ? kl : kr; kd = fwd ? kr : kl
            Fzm[f, i] = _wt_rcand(r[ku, i], um[ku, i], sz[ku, i], _wt_doff(g.az, f, ku, fwd, nz), r[kd, i],
                                  ct, ql[ku, i], ql[kd, i])
        end
        # pass 2: per donor, λ from its outflow sums and its neighbourhood bounds
        @inbounds for i in 1:ncol, k in 1:nz
            lam[k, i] = _wt_lambda_cell(g, r, um, ul, Fxl, Fyl, Fzl, Fxm, Fym, Fzm, Fs, Gx, Gy, Gz,
                                        dgr, k, i, dt, _wt_lambda_margin(work), ct, ql)
        end
        # pass 3: the fluxes, F_m = (r_c + λ_donor (r_f − r_c)) F_q
        @inbounds for f in 1:(nx+1), j in 1:ny, k in 1:nz
            fx = _wt_fx(g, f, j)
            rf = Fxm[k, fx]
            (isnan(rf) || (!perx && (f == 1 || f == nx + 1))) && (Fxm[k, fx] = 0.0; continue)
            il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
            Fq = Fxl[k, fx]
            cu = _wt_c(g, (dgr ? Fq >= 0.0 : Gx[k, fx] >= 0.0) ? il : ir, j)
            rc = r[k, cu]
            Fxm[k, fx] = (rc + lam[k, cu] * (rf - rc)) * Fq
        end
        t3 && @inbounds for i in 1:nx, f in 1:(ny+1), k in 1:nz
            fy = _wt_fy(g, i, f)
            rf = Fym[k, fy]
            (isnan(rf) || (!pery && (f == 1 || f == ny + 1))) && (Fym[k, fy] = 0.0; continue)
            jl = f == 1 ? ny : f - 1; jr = f == ny + 1 ? 1 : f
            Fq = Fyl[k, fy]
            cu = _wt_c(g, i, (dgr ? Fq >= 0.0 : Gy[k, fy] >= 0.0) ? jl : jr)
            rc = r[k, cu]
            Fym[k, fy] = (rc + lam[k, cu] * (rf - rc)) * Fq
        end
        @inbounds for i in 1:ncol, f in 1:(nz+1)
            rf = Fzm[f, i]
            (isnan(rf) || (!perz && (f == 1 || f == nz + 1))) && (Fzm[f, i] = 0.0; continue)
            kl = f == 1 ? nz : f - 1; kr = f == nz + 1 ? 1 : f
            Fq = Fzl[f, i]
            ku = (dgr ? Fq >= 0.0 : Gz[f, i] >= 0.0) ? kl : kr
            rc = r[ku, i]
            Fzm[f, i] = (rc + lam[ku, i] * (rf - rc)) * Fq
        end
    end
    return nothing
end

# The ratio slopes of sub-cell (k, c) in x, y (3-D) and z (zero at a hole neighbour and a wall).
@inline function _wt_ratio_slopes!(g::WTGrid, r, sx, sy, sz, k::Int, c::Int, ct::Bool, q)
    nz, nx, ny = g.nz, g.nx, g.ny
    @inbounds begin
        rc = r[k, c]
        nb(kk, cc) = @inbounds _wt_ratio_nb(ct, rc, r[kk, cc], q[k, c], q[kk, cc])
        if isnan(rc)
            sx[k, c] = 0.0; sz[k, c] = 0.0
            g.threeD && (sy[k, c] = 0.0)
            return nothing
        end
        i, j = _wt_ij(g, c)
        if !g.ax.periodic && (i == 1 || i == nx)
            sx[k, c] = 0.0
        else
            sx[k, c] = _wt_rslope(g.ax, i, rc, nb(k, _wt_c(g, i == 1 ? nx : i - 1, j)),
                                  nb(k, _wt_c(g, i == nx ? 1 : i + 1, j)))
        end
        if g.threeD
            if !g.ay.periodic && (j == 1 || j == ny)
                sy[k, c] = 0.0
            else
                sy[k, c] = _wt_rslope(g.ay, j, rc, nb(k, _wt_c(g, i, j == 1 ? ny : j - 1)),
                                      nb(k, _wt_c(g, i, j == ny ? 1 : j + 1)))
            end
        end
        if !g.az.periodic && (k == 1 || k == nz)
            sz[k, c] = 0.0
        else
            sz[k, c] = _wt_rslope(g.az, k, rc, nb(k == 1 ? nz : k - 1, c), nb(k == nz ? 1 : k + 1, c))
        end
    end
    return nothing
end

function _wt_sed_fluxes!(work::WTWork, fam::WTFamily, rhod::AbstractMatrix, W)
    g = work.grid
    nz = g.nz
    for m in fam.moments
        Fs = work.Fs[m]
        Wm = W[m]
        if Wm === nothing
            fill!(Fs, 0.0)
            continue
        end
        qm = work.q[m]
        # A non-lead moment falls at ITS OWN speed (physical size sorting) but with the lead's
        # face SHAPE: its donor content times the lead's face fraction `face_q/q_q`, so equal
        # speeds keep n/q inside the donors' range and the outflow is ≤ 2 C_sed of its content.
        lead = fam.moments[1]
        ql = work.q[lead]; dzl = work.dqz[lead]
        @inbounds for i in 1:g.ncol
            _wt_sed_col!(Fs, Wm, rhod, qm, ql, dzl, m == lead, nz, i)
        end
    end
    return nothing
end

# One sub-column's sedimentation fluxes of one moment (`_wt_sed_fluxes!`, `_wt_ph_slopes!`).
@inline function _wt_sed_col!(Fs, Wm, rhod, qm, q, dqz, islead::Bool, nz::Int, i::Int)
    tiny = floatmin(Float64)
    @inbounds for f in 1:nz
        k = f                       # the cell above face f
        if !islead
            fq = q[k, i] >= tiny ? _wt_face(q[k, i], -dqz[k, i]) / q[k, i] : 0.0
            Fs[f, i] = Wm[k, i] * rhod[k, i] * (qm[k, i] > 0.0 ? qm[k, i] * fq : 0.0)
        else
            Fs[f, i] = Wm[k, i] * rhod[k, i] * _wt_face(qm[k, i], -dqz[k, i])
        end
    end
    @inbounds Fs[nz+1, i] = 0.0
    return nothing
end

function wt_stage_fluxes!(work::WTWork, U, rhod::AbstractMatrix, W)
    for fam in work.families
        _wt_family_fluxes!(work, fam, U, rhod, W)
    end
    return work
end

# One family's part of one stage: its face fluxes, then the forward-Euler stage update of its
# moments (`stage` 1, 2, 3 of Shu-Osher) and the sedimentation ledger. Families share only
# read-only inputs (the mass fluxes, the stage dry density), so they run in parallel.
function _wt_family_stage!(work::WTWork, fam::WTFamily, Uin, rhod::AbstractMatrix, W, U,
                           stage::Int, dt::Float64, open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nz, ncol = g.nz, g.ncol
    _wt_family_fluxes!(work, fam, Uin, rhod, W; dt, open)
    # a nest-cut grid: the open faces' ledgers (the delivered inflow, the booked outflow)
    open === nothing || _wt_open_faces!(work, open, fam.moments, stage, dt)
    for m in fam.moments
        if g.threeD
            wt_divergence!(work.R[m], work.Fx[m], work.Fy[m], work.Fz[m], g)
        else
            wt_divergence!(work.R[m], work.Fx[m], work.Fz[m], g)
        end
        _wt_stage_update!(work, m, U, stage, dt, 1, ncol)
        # the next stage's input (stages 1, 2) and the step's result (stage 3)
        if work.reconstruction === :dg && work.dg_limiter === :zhangshu
            work.dg_fallback[m] += _wt_zs_limit!(stage == 3 ? U[m] : work.u1[m], g, work.dg_map[m])
        end
    end
    # the frozen sub-columns keep the other patch's state through every stage
    open === nothing || _wt_open_freeze!(work, open, U, stage, fam.moments)
    return nothing
end

# The Shu-Osher stage update of moment m on columns c1:c2 from `work.R[m]`, and its
# sedimentation ledger (RK3 weights 1/6, 1/6, 2/3).
@inline function _wt_stage_update!(work::WTAbstractWork, m::Int, U, stage::Int, dt::Float64, c1::Int, c2::Int)
    nz = work.grid.nz
    u1 = work.u1[m]; u0 = work.u0[m]; R = work.R[m]; u = U[m]
    Fsed = work.Fsed[m]; Fs = work.Fs[m]
    if stage == 1
        @inbounds for i in c1:c2, k in 1:nz
            u1[k, i] = u[k, i] + dt * R[k, i]
        end
        @inbounds for i in c1:c2, f in 1:(nz+1)
            Fsed[f, i] = Fs[f, i] / 6
        end
    elseif stage == 2
        @inbounds for i in c1:c2, k in 1:nz
            u1[k, i] = 0.75 * u0[k, i] + 0.25 * (u1[k, i] + dt * R[k, i])
        end
        @inbounds for i in c1:c2, f in 1:(nz+1)
            Fsed[f, i] += Fs[f, i] / 6
        end
    else
        @inbounds for i in c1:c2, k in 1:nz
            u[k, i] = u0[k, i] / 3 + (2 / 3) * (u1[k, i] + dt * R[k, i])
        end
        @inbounds for i in c1:c2, f in 1:(nz+1)
            Fsed[f, i] += (2 / 3) * Fs[f, i]
        end
    end
    return nothing
end

"""
    _wt_zs_limit!(u, g) -> Int

Zhang & Shu (2010) positivity scaling of the DG-P2 element polynomials of one moment's nodal
densities `u` (nz, nx): in every 3x3 element whose minimum over the nine nodes and the twelve
face traces (each line's P2 polynomial at its two element ends) is negative, the nodes are
pulled toward the element mean, `u ← ū + θ (u − ū)`, `θ = ū/(ū − m)` (θ = 0 when ū ≤ 0, which
leaves the element at a uniform ū). The element mean -- the quadrature total -- is unchanged.
Returns the number of elements scaled. The x-z slice only (refused on the 3-D box by `WTWork`).
"""
function _wt_zs_limit!(u::AbstractMatrix, g::WTGrid, mp = nothing)
    ncx = g.nx ÷ 3; ncz = g.nz ÷ 3
    w = WT_GAUSS_W; E0 = WT_LAG_E0; E1 = WT_LAG_E1
    nlim = 0
    @inbounds for ci in 1:ncx, cj in 1:ncz
        i0 = 3 * (ci - 1); k0 = 3 * (cj - 1)
        mean = 0.0; m = Inf
        for di in 1:3, dk in 1:3
            v = u[k0+dk, i0+di]
            mean += w[di] * w[dk] * v
            m = min(m, v)
        end
        for d in 1:3
            a = u[k0+d, i0+1]; b = u[k0+d, i0+2]; c = u[k0+d, i0+begin+2]
            m = min(m, E0[1] * a + E0[2] * b + E0[begin+2] * c, E1[1] * a + E1[2] * b + E1[begin+2] * c)
            a = u[k0+1, i0+d]; b = u[k0+2, i0+d]; c = u[k0+begin+2, i0+d]
            m = min(m, E0[1] * a + E0[2] * b + E0[begin+2] * c, E1[1] * a + E1[2] * b + E1[begin+2] * c)
        end
        m >= 0.0 && continue
        θ = mean > 0.0 ? mean / (mean - m) : 0.0
        for di in 1:3, dk in 1:3
            v = u[k0+dk, i0+di]
            u[k0+dk, i0+di] = mean + θ * (v - mean)
        end
        nlim += 1
        mp === nothing || (mp[cj, ci] += 1.0)
    end
    return nlim
end

"""
    WT_DG_GRID_POINTS

Sub-cells per thread from which a threaded DG stage is split over the grid (`_wt_stage_dg!`, some 15
parallel phases a stage) and not over the moment families (one, but never more threads than families).
Bitwise the same either way. Measured on slices of 28 to 250 cells (2026-12): the families win below.
"""
const WT_DG_GRID_POINTS = Ref(32768)
_wt_dg_by_family(w::WTWork, threaded::Bool) = threaded && w.grid.nz * w.grid.ncol <
    WT_DG_GRID_POINTS[] * (w.nchunk[] > 0 ? w.nchunk[] : Threads.nthreads())

function _wt_stage_all!(work::WTWork, Uin, rhod, W, U, stage::Int, dt::Float64, threaded::Bool,
                        open::Union{Nothing,WTOpen} = nothing)
    # FV (:plm, :upwind): the grid-parallel stage, bitwise the same at any thread count
    work.reconstruction === :dg ||
        return _wt_stage_grid!(work, Uin, rhod, W, U, stage, dt, threaded, open)
    if work.dg_limiter !== :zhangshu
        _wt_dg_by_family(work, threaded) ||
            return _wt_stage_dg!(work, Uin, rhod, W, U, stage, dt, threaded, open)
        fams = work.families
        Threads.@threads :static for f in eachindex(fams)
            _wt_family_stage!(work, fams[f], Uin, rhod, W, U, stage, dt, open)
        end
        return nothing
    end
    # Zhang-Shu (a measurement option): by family
    for fam in work.families
        _wt_family_stage!(work, fam, Uin, rhod, W, U, stage, dt, open)
    end
    return nothing
end

# ── The grid-parallel FV stage ────────────────────────────────────────────────────────────
#
# The same arithmetic as `_wt_family_stage!` (every element is formed by the identical
# expression from the identical inputs), reorganized into six phases over GRID COLUMNS (the
# sub-columns 1:ncol) or x SLABS (1:nx+1: the x faces of slab s, and the z and y faces of its
# columns, s ≤ nx), for all families at once, each phase reading only what the previous
# phases finished. Each phase is split into one contiguous range per thread; an element is
# written by exactly one thread and no phase sums across the split, so the result is BITWISE
# the serial one at any thread count. On the x-z slice a slab is one column. The phases:
#
#   1. columns  q = ρ_m/ρ_d of every moment; the cell ratios r of the non-lead moments
#   2. columns  the lead's PLM slopes (x, y need q of the neighbour columns: phase 1);
#               every moment's sedimentation flux (column-local); the ratio slopes (r: phase 1)
#   3. slabs    the lead's x-face fluxes of slab s and the z- and y-face fluxes of its columns;
#               the non-lead moments' candidate face ratios (:limited, :continuous) or final fluxes (:upwind)
#   4. columns  :limited, :continuous — each donor's limiter factor λ (its x and y faces: phase 3)
#   5. slabs    :limited, :continuous — the final non-lead fluxes (the donor's λ: phase 4); then every
#               sedimenting moment's net vertical flux F_z − F_s of the slab's columns
#   6. columns  the divergence and the Shu-Osher stage update; the sedimentation ledger

@inline _wt_chunk(c::Int, nt::Int, n::Int) = (div((c - 1) * n, nt) + 1, div(c * n, nt))

# Run `f(work, lo, hi, args...)` over 1:n, split into one contiguous range per thread. (`Vararg{Any,N}`:
# compiled for the arguments' types; a plain `args...` was widened to `Any` at some call sites.)
function _wt_par!(f::F, work::WTAbstractWork, n::Int, threaded::Bool, args::Vararg{Any,N}) where {F,N}
    if threaded
        nt = work.nchunk[] > 0 ? work.nchunk[] : Threads.nthreads()
        Threads.@threads :static for c in 1:nt
            lo, hi = _wt_chunk(c, nt, n)
            lo <= hi && f(work, lo, hi, args...)
        end
    else
        f(work, 1, n, args...)
    end
    return nothing
end

function _wt_stage_grid!(work::WTWork, Uin, rhod, W, U, stage::Int, dt::Float64, threaded::Bool,
                         open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nx = g.nx; ncol = g.ncol
    _wt_par!(_wt_ph_q!, work, ncol, threaded, Uin, rhod)
    _wt_par!(_wt_ph_slopes!, work, ncol, threaded, rhod, W)
    _wt_par!(_wt_ph_faces!, work, nx + 1, threaded, Uin)
    _wt_ratio_second(work) && _wt_par!(_wt_ph_lambda!, work, ncol, threaded, Uin, dt)
    _wt_par!(_wt_ph_final!, work, nx + 1, threaded, W)
    # a nest-cut grid: the open faces' ledgers (serial: a few faces), after every bound was formed
    # from the patch's own fluxes (src/water_transport_nest.jl)
    open === nothing || _wt_open_faces!(work, open, 1:work.nmom, stage, dt)
    _wt_par!(_wt_ph_update!, work, ncol, threaded, U, stage, dt)
    open === nothing || _wt_open_freeze!(work, open, U, stage, 1:work.nmom)
    return nothing
end

# ── The grid-parallel DG stage ─────────────────────────────────────────────────────────────
#
# `_wt_family_stage!` under `:dg`, all families at once, by the FV stage's phases with the DG ledger
# in between, under the same rule: a phase reads only what earlier phases finished, an element is
# written by one thread, nothing is summed across the split. Between the leads' PLM ledgers (phase
# 3) and the non-lead moments (4, 5):
#   3a. x lines    the leads' DG x fluxes (a line is one level and y row; the FV ledger is kept)
#   3b. slabs      their y and z lines
#   3c. elements   the flags: a priori, then the sweeps, each split over the x elements (a sweep
#                  tests against the previous iterate, so its elements are independent), or θ of
#                  `:subcell`
#   3d. slabs      the blended ledgers

function _wt_stage_dg!(work::WTWork, Uin, rhod, W, U, stage::Int, dt::Float64, threaded::Bool,
                       open::Union{Nothing,WTOpen} = nothing)
    _wt_dg_pre!(work, Uin, rhod, W, threaded, open)
    if _wt_dg_flags(work)
        live = work.live
        resize!(live, length(work.families)); live .= eachindex(live)
        cis = 1:(work.grid.nx ÷ WT_NQ)
        inplace = WT_DG_SWEEP_IN_PLACE[]
        while !isempty(live)
            _wt_dg_sweeps!(work, live, Uin, dt, cis, threaded, inplace)
            _wt_dg_still!(work, live)
            (inplace || isempty(live)) || _wt_dg_falls!(work, live, cis)
        end
    end
    # (the unlimited DG of `:none` has no fallback to census: every element counts as evaluated)
    cis = _wt_dg_active(work, work.dg_limiter === :none ? nothing : open)
    _wt_dg_post!(work, Uin, W, U, stage, dt, cis, threaded, open)
    return nothing
end

# Whether the limiter iterates element flags to a fixed point (on tiles: couples them inside a
# stage). The sub-cell blend (`:subcell`) does not: a face needs θ of its two sub-cells, θ needs
# its own sub-cell's faces.
_wt_dg_flags(w::WTWork) = w.reconstruction === :dg && w.dg_limiter in (:mood, :mood_outflow)

# phases 1 to 3b and the flags before the sweeps
function _wt_dg_pre!(work::WTWork, Uin, rhod, W, threaded::Bool, open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nx = g.nx; ncx = nx ÷ WT_NQ
    _wt_par!(_wt_ph_q!, work, g.ncol, threaded, Uin, rhod)
    _wt_par!(_wt_ph_slopes!, work, g.ncol, threaded, rhod, W)
    _wt_par!(_wt_ph_lead_faces!, work, nx + 1, threaded)
    # a nest-cut grid: an open face carries the delivered inflow where the mass flux points inward
    # (before the x lines keep this ledger as the fallback)
    open === nothing || foreach(fam -> _wt_open_inward!(work, open, fam.moments[1]), work.families)
    _wt_par!(_wt_ph_dg_lines_x!, work, g.nz * g.ny, threaded, open)
    _wt_par!(_wt_ph_dg_lines_yz!, work, nx, threaded)
    if _wt_dg_flags(work)
        _wt_par!(_wt_ph_dg_apriori!, work, ncx, threaded)
        open === nothing || foreach(fam -> _wt_open_frozen_theta!(work.theta[fam.moments[1]], open), work.families)
    elseif work.dg_limiter === :none
        foreach(fam -> fill!(work.theta[fam.moments[1]], 1.0), work.families)
    end
    return nothing
end

# phases 3c (`:subcell`) to 6, after the sweeps; `cis` the x elements of the fallback census
function _wt_dg_post!(work::WTWork, Uin, W, U, stage::Int, dt::Float64, cis::UnitRange{Int},
                      threaded::Bool, open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nx = g.nx; ncy = _wt_dg_ncy(g)
    if work.dg_limiter === :subcell
        open === nothing || foreach(fam -> _wt_dg_subcell_cut!(work, fam.moments[1], open), work.families)
        _wt_par!(_wt_ph_dg_thetas!, work, nx ÷ WT_NQ, threaded, Uin, dt)
        ccs = ((first(cis) - 1) * ncy + 1):(last(cis) * ncy)
        for fam in work.families
            _wt_dg_subcell_census!(work, fam.moments[1], ccs)
        end
    else
        foreach(fam -> _wt_dg_census!(work, fam.moments[1], cis), work.families)
    end
    _wt_par!(_wt_ph_dg_faces!, work, nx + 1, threaded, Uin)
    _wt_ratio_second(work) && _wt_par!(_wt_ph_lambda!, work, g.ncol, threaded, Uin, dt, true)
    _wt_par!(_wt_ph_final!, work, nx + 1, threaded, W, true)
    # a nest-cut grid: the open faces' ledgers (the delivered inflow, the booked outflow)
    open === nothing || _wt_open_faces!(work, open, 1:work.nmom, stage, dt)
    _wt_par!(_wt_ph_update!, work, g.ncol, threaded, U, stage, dt)
    # the frozen sub-columns keep the other patch's state through every stage
    open === nothing || _wt_open_freeze!(work, open, U, stage, 1:work.nmom)
    return nothing
end

function _wt_ph_dg_lines_x!(work::WTWork, t1::Int, t2::Int, open)
    for fam in work.families
        _wt_dg_lines_x!(work, fam.moments[1], t1, t2, open)
    end
    return nothing
end
function _wt_ph_dg_lines_yz!(work::WTWork, s1::Int, s2::Int)
    for fam in work.families
        _wt_dg_lines_yz!(work, fam.moments[1], s1, s2)
    end
    return nothing
end
function _wt_ph_dg_apriori!(work::WTWork, e1::Int, e2::Int)
    for fam in work.families
        _wt_dg_apriori!(work, fam.moments[1], e1, e2)
    end
    return nothing
end
function _wt_ph_dg_thetas!(work::WTWork, e1::Int, e2::Int, Uin, dt::Float64)
    for fam in work.families
        _wt_dg_subcell_thetas!(work, fam, Uin, dt, e1, e2)
    end
    return nothing
end

# the blended lead ledgers of the slabs, then the non-lead faces, which read them there only
function _wt_ph_dg_faces!(work::WTWork, s1::Int, s2::Int, Uin)
    for fam in work.families
        l = fam.moments[1]
        if work.dg_limiter === :subcell
            _wt_dg_subcell_faces!(work, l, s1, s2)
        elseif work.dg_limiter !== :none
            _wt_dg_blend_faces!(work, l, s1, s2)
        end
    end
    _wt_ph_rest_faces!(work, s1, s2, Uin, true)
    return nothing
end

# One sweep of the families `fis` (indices) over the x elements `cis`: [`_wt_dg_fell`](@ref) says
# whether a flag of one falls; [`_wt_dg_falls!`](@ref) applies them. `inplace` is the superseded
# order-dependent sweep: one piece.
function _wt_dg_sweeps!(work::WTWork, fis::Vector{Int}, U, dt::Float64, cis::UnitRange{Int},
                        threaded::Bool, inplace::Bool)
    fill!(work.red_fam, 0)
    _wt_par!(_wt_ph_dg_sweep!, work, length(cis), threaded && !inplace, fis, U, dt, first(cis) - 1, inplace)
    return nothing
end
function _wt_ph_dg_sweep!(work::WTWork, e1::Int, e2::Int, fis::Vector{Int}, U, dt::Float64, e0::Int,
                          inplace::Bool)
    slot = Threads.threadid()
    for f in fis
        fam = work.families[f]; l = fam.moments[1]
        _wt_dg_sweep!(work, fam, U, dt, (e0 + e1):(e0 + e2), inplace ? work.theta[l] : work.thetan[l]) &&
            (work.red_fam[f, slot] = 1)
    end
    return nothing
end
_wt_dg_fell(work::WTWork, f::Int) = any(!=(0), view(work.red_fam, f, :))
# the families of `live` that fell stay (`filter!` would give the vector's memory back each time)
function _wt_dg_still!(work::WTWork, live::Vector{Int})
    n = 0
    for f in live
        _wt_dg_fell(work, f) && (live[n += 1] = f)
    end
    resize!(live, n)
    return nothing
end
_wt_dg_falls!(work::WTWork, fis::Vector{Int}, cis::UnitRange{Int}) =
    foreach(f -> _wt_dg_fall!(work, work.families[f], cis), fis)

@inline _wt_limited(work::WTWork, fam::WTFamily) =
    _wt_ratio_second(work) && length(fam.moments) > 1

# phase 1
function _wt_ph_q!(work::WTWork, i1::Int, i2::Int, Uin, rhod)
    nz = work.grid.nz
    tiny = floatmin(Float64)
    for fam in work.families
        for m in fam.moments
            q = work.q[m]; u = Uin[m]
            @inbounds for i in i1:i2, k in 1:nz
                q[k, i] = u[k, i] / rhod[k, i]
            end
        end
        _wt_limited(work, fam) || continue
        ul = Uin[fam.moments[1]]
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            r = work.rr[m]; um = Uin[m]
            @inbounds for i in i1:i2, k in 1:nz
                r[k, i] = ul[k, i] >= tiny ? max(um[k, i], 0.0) / ul[k, i] : NaN
            end
        end
    end
    return nothing
end

# phase 2 (columns c1:c2)
function _wt_ph_slopes!(work::WTWork, c1::Int, c2::Int, rhod, W)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    recon = work.reconstruction
    ax = g.ax; ay = g.ay; az = g.az; perx = ax.periodic; pery = ay.periodic; perz = az.periodic
    for fam in work.families
        lead = fam.moments[1]
        q = work.q[lead]; dqx = work.dqx[lead]; dqy = work.dqy[lead]; dqz = work.dqz[lead]
        # the lead's limited PLM half-increments (`_wt_plm_x!`, `_wt_plm_y!`, `_wt_plm_z!`,
        # column by column)
        @inbounds for c in c1:c2
            i, j = _wt_ij(g, c)
            if recon === :upwind || (!perx && (i == 1 || i == nx))
                for k in 1:nz
                    dqx[k, c] = 0.0
                end
            else
                cm = _wt_c(g, i == 1 ? nx : i - 1, j)
                cp = _wt_c(g, i == nx ? 1 : i + 1, j)
                s = _wt_plm_s(ax, i)
                for k in 1:nz
                    dqx[k, c] = _wt_plm(q[k, c], q[k, cm], q[k, cp], s)
                end
            end
            if t3
                if recon === :upwind || (!pery && (j == 1 || j == ny))
                    for k in 1:nz
                        dqy[k, c] = 0.0
                    end
                else
                    cm = _wt_c(g, i, j == 1 ? ny : j - 1)
                    cp = _wt_c(g, i, j == ny ? 1 : j + 1)
                    s = _wt_plm_s(ay, j)
                    for k in 1:nz
                        dqy[k, c] = _wt_plm(q[k, c], q[k, cm], q[k, cp], s)
                    end
                end
            end
            for k in 1:nz
                if recon === :upwind || (!perz && (k == 1 || k == nz))
                    dqz[k, c] = 0.0
                    continue
                end
                km = k == 1 ? nz : k - 1
                kp = k == nz ? 1 : k + 1
                dqz[k, c] = _wt_plm(q[k, c], q[km, c], q[kp, c], _wt_plm_s(az, k))
            end
        end
        # sedimentation fluxes of every moment (`_wt_sed_fluxes!`, column by column)
        for m in fam.moments
            Fs = work.Fs[m]; Wm = W[m]
            if Wm === nothing
                @inbounds for i in c1:c2, f in 1:(nz+1)
                    Fs[f, i] = 0.0
                end
                continue
            end
            qm = work.q[m]
            @inbounds for i in c1:c2
                _wt_sed_col!(Fs, Wm, rhod, qm, q, dqz, m == lead, nz, i)
            end
        end
        # the non-lead moments' ratio slopes (`_wt_ratio_fluxes!`)
        _wt_limited(work, fam) || continue
        ql = work.q[lead]; ct = _wt_ratio_cont(work)
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            r = work.rr[m]; sx = work.rsx[m]; sy = work.rsy[m]; sz = work.rsz[m]
            @inbounds for c in c1:c2, k in 1:nz
                _wt_ratio_slopes!(g, r, sx, sy, sz, k, c, ct, ql)
            end
        end
    end
    return nothing
end

# The lead's upwind advective flux at one face: `G` the mass flux, (`cl`, `cr`) the cells on the
# low and high side, `d` the lead's PLM half-increments along this direction.
@inline _wt_lead_flux(G, ql, d, k, cl, cr) =
    @inbounds(G >= 0.0 ? G * _wt_face(ql[k, cl], d[k, cl]) : G * _wt_face(ql[k, cr], -d[k, cr]))

# phase 3: slabs s1:s2 (the x faces of slab s, and the z and y faces of its columns, s ≤ nx)
function _wt_ph_faces!(work::WTWork, s1::Int, s2::Int, Uin)
    _wt_ph_lead_faces!(work, s1, s2)
    _wt_ph_rest_faces!(work, s1, s2, Uin, false)
    return nothing
end

# the leads' upwind PLM ledgers
function _wt_ph_lead_faces!(work::WTWork, s1::Int, s2::Int)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    for fam in work.families
        lead = fam.moments[1]
        ql = work.q[lead]; dxl = work.dqx[lead]; dyl = work.dqy[lead]; dzl = work.dqz[lead]
        Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]
        @inbounds for s in s1:s2, j in 1:ny
            f = s
            fx = _wt_fx(g, f, j)
            xwall = !perx && (f == 1 || f == nx + 1)
            il = _wt_c(g, f == 1 ? nx : f - 1, j)
            ir = _wt_c(g, f == nx + 1 ? 1 : f, j)
            # the lead's x face (f, j)
            if xwall
                for k in 1:nz
                    Fxl[k, fx] = 0.0
                end
            else
                for k in 1:nz
                    Fxl[k, fx] = _wt_lead_flux(Gx[k, fx], ql, dxl, k, il, ir)
                end
            end
            # the lead's z faces of column (i = s, j)
            i = s
            col = i <= nx
            c = col ? _wt_c(g, i, j) : 0
            if col
                for fz in 1:(nz+1)
                    if !perz && (fz == 1 || fz == nz + 1)
                        Fzl[fz, c] = 0.0
                        continue
                    end
                    kl = fz == 1 ? nz : fz - 1
                    kr = fz == nz + 1 ? 1 : fz
                    G = Gz[fz, c]
                    Fzl[fz, c] = G >= 0.0 ? G * _wt_face(ql[kl, c], dzl[kl, c]) :
                                            G * _wt_face(ql[kr, c], -dzl[kr, c])
                end
            end
            # the lead's y faces (i, j) and, at the last row, (i, ny + 1)
            if col && t3
                for fyj in (j == ny ? (j, j + 1) : (j, 0))
                    fyj == 0 && continue
                    fy = _wt_fy(g, i, fyj)
                    if !pery && (fyj == 1 || fyj == ny + 1)
                        for k in 1:nz
                            Fyl[k, fy] = 0.0
                        end
                        continue
                    end
                    jl = _wt_c(g, i, fyj == 1 ? ny : fyj - 1)
                    jr = _wt_c(g, i, fyj == ny + 1 ? 1 : fyj)
                    for k in 1:nz
                        Fyl[k, fy] = _wt_lead_flux(Gy[k, fy], ql, dyl, k, jl, jr)
                    end
                end
            end
        end
    end
    return nothing
end

# The ledger whose sign says which cell a face's flux leaves: the mass flux under FV, the lead's own
# flux under DG (its trace may point against the mass flux).
@inline _wt_donor(dgr::Bool, G, F) = dgr ? F : G

# the non-lead moments' faces: candidate face ratios (:limited, :continuous) or final fluxes (:upwind)
function _wt_ph_rest_faces!(work::WTWork, s1::Int, s2::Int, Uin, dgr::Bool)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    for fam in work.families
        length(fam.moments) > 1 || continue
        lead = fam.moments[1]
        Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]; ul = Uin[lead]
        Gx = _wt_donor(dgr, work.Gx, Fxl); Gy = _wt_donor(dgr, work.Gy, Fyl); Gz = _wt_donor(dgr, work.Gz, Fzl)
        ql = work.q[lead]; lim = _wt_limited(work, fam); ct = _wt_ratio_cont(work)
        @inbounds for s in s1:s2, j in 1:ny
            f = s
            fx = _wt_fx(g, f, j)
            xwall = !perx && (f == 1 || f == nx + 1)
            il = _wt_c(g, f == 1 ? nx : f - 1, j)
            ir = _wt_c(g, f == nx + 1 ? 1 : f, j)
            i = s
            col = i <= nx
            c = col ? _wt_c(g, i, j) : 0
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                Fxm = work.Fx[m]; Fym = work.Fy[m]; Fzm = work.Fz[m]; um = Uin[m]
                if lim
                    r = work.rr[m]; sx = work.rsx[m]; sy = work.rsy[m]; sz = work.rsz[m]
                    # candidate face ratio at x face (f, j)
                    if xwall
                        for k in 1:nz
                            Fxm[k, fx] = 0.0
                        end
                    else
                        for k in 1:nz
                            fwd = Gx[k, fx] >= 0.0
                            iu = fwd ? (f == 1 ? nx : f - 1) : (f == nx + 1 ? 1 : f)
                            cu = fwd ? il : ir; cd = fwd ? ir : il
                            Fxm[k, fx] = _wt_rcand(r[k, cu], um[k, cu], sx[k, cu],
                                                   _wt_doff(g.ax, f, iu, fwd, nx), r[k, cd],
                                                   ct, ql[k, cu], ql[k, cd])
                        end
                    end
                    # candidate face ratios at the z faces of column c
                    if col
                        for fz in 1:(nz+1)
                            if !perz && (fz == 1 || fz == nz + 1)
                                Fzm[fz, c] = 0.0
                                continue
                            end
                            kl = fz == 1 ? nz : fz - 1; kr = fz == nz + 1 ? 1 : fz
                            fwd = Gz[fz, c] >= 0.0
                            ku = fwd ? kl : kr; kd = fwd ? kr : kl
                            Fzm[fz, c] = _wt_rcand(r[ku, c], um[ku, c], sz[ku, c],
                                                   _wt_doff(g.az, fz, ku, fwd, nz), r[kd, c],
                                                   ct, ql[ku, c], ql[kd, c])
                        end
                    end
                    if col && t3
                        for fyj in (j == ny ? (j, j + 1) : (j, 0))
                            fyj == 0 && continue
                            fy = _wt_fy(g, i, fyj)
                            if !pery && (fyj == 1 || fyj == ny + 1)
                                for k in 1:nz
                                    Fym[k, fy] = 0.0
                                end
                                continue
                            end
                            jlo = fyj == 1 ? ny : fyj - 1; jhi = fyj == ny + 1 ? 1 : fyj
                            for k in 1:nz
                                fwd = Gy[k, fy] >= 0.0
                                ju = fwd ? jlo : jhi; jd = fwd ? jhi : jlo
                                cu = _wt_c(g, i, ju); cd = _wt_c(g, i, jd)
                                Fym[k, fy] = _wt_rcand(r[k, cu], um[k, cu], sy[k, cu],
                                                       _wt_doff(g.ay, fyj, ju, fwd, ny),
                                                       r[k, cd], ct, ql[k, cu], ql[k, cd])
                            end
                        end
                    end
                else
                    # :upwind: the donor's ratio times the lead's flux, final
                    if xwall
                        for k in 1:nz
                            Fxm[k, fx] = 0.0
                        end
                    else
                        for k in 1:nz
                            cu = Gx[k, fx] >= 0.0 ? il : ir
                            Fxm[k, fx] = _wt_shared_flux(Fxl[k, fx], ul[k, cu], um[k, cu])
                        end
                    end
                    if col
                        for fz in 1:(nz+1)
                            if !perz && (fz == 1 || fz == nz + 1)
                                Fzm[fz, c] = 0.0
                                continue
                            end
                            kl = fz == 1 ? nz : fz - 1
                            kr = fz == nz + 1 ? 1 : fz
                            ku = Gz[fz, c] >= 0.0 ? kl : kr
                            Fzm[fz, c] = _wt_shared_flux(Fzl[fz, c], ul[ku, c], um[ku, c])
                        end
                    end
                    if col && t3
                        for fyj in (j == ny ? (j, j + 1) : (j, 0))
                            fyj == 0 && continue
                            fy = _wt_fy(g, i, fyj)
                            if !pery && (fyj == 1 || fyj == ny + 1)
                                for k in 1:nz
                                    Fym[k, fy] = 0.0
                                end
                                continue
                            end
                            jl = _wt_c(g, i, fyj == 1 ? ny : fyj - 1)
                            jr = _wt_c(g, i, fyj == ny + 1 ? 1 : fyj)
                            for k in 1:nz
                                cu = Gy[k, fy] >= 0.0 ? jl : jr
                                Fym[k, fy] = _wt_shared_flux(Fyl[k, fy], ul[k, cu], um[k, cu])
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# phase 4 (:limited, :continuous): each donor's limiter factor λ, per non-lead moment (columns c1:c2)
function _wt_ph_lambda!(work::WTWork, c1::Int, c2::Int, Uin, dt::Float64, dgr::Bool = false)
    g = work.grid
    nz = g.nz
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    for fam in work.families
        _wt_limited(work, fam) || continue
        lead = fam.moments[1]
        ul = Uin[lead]; Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]
        ql = work.q[lead]; ct = _wt_ratio_cont(work)
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            um = Uin[m]; Fxm = work.Fx[m]; Fym = work.Fy[m]; Fzm = work.Fz[m]; Fs = work.Fs[m]
            r = work.rr[m]; lam = work.rlam[m]
            @inbounds for c in c1:c2, k in 1:nz
                lam[k, c] = _wt_lambda_cell(g, r, um, ul, Fxl, Fyl, Fzl, Fxm, Fym, Fzm, Fs, Gx, Gy,
                                            Gz, dgr, k, c, dt, _wt_lambda_margin(work), ct, ql)
            end
        end
    end
    return nothing
end

# phase 5: the final limited (:limited, :continuous) non-lead fluxes; the net vertical flux of every sedimenting moment
# (slabs s1:s2)
function _wt_ph_final!(work::WTWork, s1::Int, s2::Int, W, dgr::Bool = false)
    g = work.grid
    nz, nx, ny = g.nz, g.nx, g.ny
    t3 = g.threeD
    perx = g.ax.periodic; pery = g.ay.periodic; perz = g.az.periodic
    for fam in work.families
        lead = fam.moments[1]
        Fxl = work.Fx[lead]; Fyl = work.Fy[lead]; Fzl = work.Fz[lead]
        Gx = _wt_donor(dgr, work.Gx, Fxl); Gy = _wt_donor(dgr, work.Gy, Fyl); Gz = _wt_donor(dgr, work.Gz, Fzl)
        if _wt_limited(work, fam)
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                Fxm = work.Fx[m]; Fym = work.Fy[m]; Fzm = work.Fz[m]
                r = work.rr[m]; lam = work.rlam[m]
                @inbounds for s in s1:s2, j in 1:ny
                    f = s
                    fx = _wt_fx(g, f, j)
                    for k in 1:nz
                        rf = Fxm[k, fx]
                        (isnan(rf) || (!perx && (f == 1 || f == nx + 1))) && (Fxm[k, fx] = 0.0; continue)
                        il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
                        Fq = Fxl[k, fx]
                        cu = _wt_c(g, Gx[k, fx] >= 0.0 ? il : ir, j)
                        rc = r[k, cu]
                        Fxm[k, fx] = (rc + lam[k, cu] * (rf - rc)) * Fq
                    end
                    i = s
                    i <= nx || continue
                    c = _wt_c(g, i, j)
                    for fz in 1:(nz+1)
                        rf = Fzm[fz, c]
                        (isnan(rf) || (!perz && (fz == 1 || fz == nz + 1))) && (Fzm[fz, c] = 0.0; continue)
                        kl = fz == 1 ? nz : fz - 1; kr = fz == nz + 1 ? 1 : fz
                        Fq = Fzl[fz, c]
                        ku = Gz[fz, c] >= 0.0 ? kl : kr
                        rc = r[ku, c]
                        Fzm[fz, c] = (rc + lam[ku, c] * (rf - rc)) * Fq
                    end
                    t3 || continue
                    for fyj in (j == ny ? (j, j + 1) : (j, 0))
                        fyj == 0 && continue
                        fy = _wt_fy(g, i, fyj)
                        for k in 1:nz
                            rf = Fym[k, fy]
                            (isnan(rf) || (!pery && (fyj == 1 || fyj == ny + 1))) && (Fym[k, fy] = 0.0; continue)
                            jl = fyj == 1 ? ny : fyj - 1; jr = fyj == ny + 1 ? 1 : fyj
                            Fq = Fyl[k, fy]
                            cu = _wt_c(g, i, Gy[k, fy] >= 0.0 ? jl : jr)
                            rc = r[k, cu]
                            Fym[k, fy] = (rc + lam[k, cu] * (rf - rc)) * Fq
                        end
                    end
                end
            end
        end
        for m in fam.moments
            W[m] === nothing && continue
            Fs = work.Fs[m]; Fz = work.Fz[m]
            @inbounds for s in s1:min(s2, nx), j in 1:ny, fz in 1:nz
                c = _wt_c(g, s, j)
                Fz[fz, c] -= Fs[fz, c]
            end
        end
    end
    return nothing
end

# The flux divergence of one sub-cell: −∇·F from the x, (y,) z ledgers (the metric form).
@inline function _wt_div(g::WTGrid, Fx, Fy, Fz, k::Int, c::Int)
    i, j = _wt_ij(g, c)
    vx = g.ax.v; hz = g.az.h
    @inbounds if g.threeD
        vy = g.ay.v
        return -(Fx[k, _wt_fx(g, i + 1, j)] - Fx[k, _wt_fx(g, i, j)]) / vx[i] -
               (Fy[k, _wt_fy(g, i, j + 1)] - Fy[k, _wt_fy(g, i, j)]) / vy[j] -
               (Fz[k+1, c] - Fz[k, c]) / hz[k]
    else
        return -(Fx[k, c+1] - Fx[k, c]) / vx[c] - (Fz[k+1, c] - Fz[k, c]) / hz[k]
    end
end

# phase 6: the divergence and the Shu-Osher stage update of every moment (columns c1:c2)
function _wt_ph_update!(work::WTWork, c1::Int, c2::Int, U, stage::Int, dt::Float64)
    g = work.grid
    nz = g.nz
    for m in 1:work.nmom
        Fx = work.Fx[m]; Fy = work.Fy[m]; Fz = work.Fz[m]; R = work.R[m]
        @inbounds for c in c1:c2, k in 1:nz
            R[k, c] = _wt_div(g, Fx, Fy, Fz, k, c)
        end
        _wt_stage_update!(work, m, U, stage, dt, c1, c2)
    end
    return nothing
end

"""
    wt_divergence!(R, Fx, Fz, grid)
    wt_divergence!(R, Fx, Fy, Fz, grid)          (the 3-D box)

`R = −∇·F` on the sub-cells from the face ledgers.
"""
function wt_divergence!(R::AbstractMatrix, Fx::AbstractMatrix, Fz::AbstractMatrix, g::WTGrid)
    g.threeD && error("water transport: the 3-D box needs wt_divergence!(R, Fx, Fy, Fz, grid)")
    @inbounds for c in 1:g.ncol, k in 1:g.nz
        R[k, c] = _wt_div(g, Fx, Fx, Fz, k, c)
    end
    return R
end
function wt_divergence!(R::AbstractMatrix, Fx::AbstractMatrix, Fy::AbstractMatrix,
                        Fz::AbstractMatrix, g::WTGrid)
    @inbounds for c in 1:g.ncol, k in 1:g.nz
        R[k, c] = _wt_div(g, Fx, Fy, Fz, k, c)
    end
    return R
end

"""
    wt_courant(work, W, dt) -> c

The largest forward-Euler outflow Courant number of the step, `Δt (Σ outgoing mass flux · area
/ volume)/ρ_d` plus the sedimentation `Δt W/h_z`, over all sub-cells and at the smaller of the
start and end dry densities. Positivity of every moment holds for `c ≤ 1/2` (on the 3-D box the
sum runs over all six faces, so the bound of the slice holds unchanged; it is reached at a
smaller Δt).
"""
function wt_courant(work::WTWork, W, dt::Float64; threaded::Bool = false,
                    open::Union{Nothing,WTOpen} = nothing)
    fill!(work.red_c, 0.0); fill!(work.red_bad, 0)
    if open === nothing
        _wt_par!(_wt_ph_courant!, work, work.grid.ncol, threaded, W, dt)
    else
        # a nest-cut grid: the active sub-columns only (the frozen ones are not transported)
        _wt_par!(_wt_ph_courant!, work, work.grid.ncol, threaded, W, dt, open.ia, open.ib)
    end
    # the first non-positive dry density in (column, k) order: chunks are ordered in columns
    for c in eachindex(work.red_bad)
        b = work.red_bad[c]
        b == 0 && continue
        k = mod1(b, work.grid.nz); i = (b - 1) ÷ work.grid.nz + 1
        rd = min(work.rhod_a[k, i], work.rhod_end[k, i])
        error("water transport: non-positive dry density $(rd) at sub-cell ($(k), $(i))")
    end
    return maximum(work.red_c)
end

# The outflow of one sub-cell per unit volume (the mass fluxes leaving through its faces).
@inline function _wt_outflow(g::WTGrid, Gx, Gy, Gz, k::Int, c::Int)
    vx = g.ax.v; hz = g.az.h
    @inbounds if g.threeD
        i, j = _wt_ij(g, c)
        vy = g.ay.v
        return max(Gx[k, _wt_fx(g, i + 1, j)], 0.0) / vx[i] + max(-Gx[k, _wt_fx(g, i, j)], 0.0) / vx[i] +
               max(Gy[k, _wt_fy(g, i, j + 1)], 0.0) / vy[j] + max(-Gy[k, _wt_fy(g, i, j)], 0.0) / vy[j] +
               max(Gz[k+1, c], 0.0) / hz[k] + max(-Gz[k, c], 0.0) / hz[k]
    else
        i = c
        return max(Gx[k, i+1], 0.0) / vx[i] + max(-Gx[k, i], 0.0) / vx[i] +
               max(Gz[k+1, i], 0.0) / hz[k] + max(-Gz[k, i], 0.0) / hz[k]
    end
end

function _wt_ph_courant!(work::WTWork, i1::Int, i2::Int, W, dt::Float64, lo::Int = 1,
                         hi::Int = typemax(Int))
    g = work.grid
    hz = g.az.h
    Gx = work.Gx; Gy = work.Gy; Gz = work.Gz
    slot = Threads.threadid()
    c = 0.0
    @inbounds for i in max(i1, lo):min(i2, hi), k in 1:g.nz
        out = _wt_outflow(g, Gx, Gy, Gz, k, i)
        rd = min(work.rhod_a[k, i], work.rhod_end[k, i])
        if !(rd > 0.0)
            # recorded, raised by the caller (not inside a task): the first one of the chunk
            work.red_bad[slot] == 0 && (work.red_bad[slot] = (i - 1) * g.nz + k)
            continue
        end
        cc = dt * out / rd
        ws = 0.0
        for m in 1:work.nmom
            Wm = W[m]
            Wm === nothing && continue
            ws = max(ws, Wm[k, i])
        end
        cc += dt * ws / hz[k]
        c = max(c, cc)
    end
    work.red_c[slot] = max(work.red_c[slot], c)
    return nothing
end

"""
    wt_ssprk3!(U, work, W, dt; courant_max = 0.5, threaded = false) -> courant

Advance the moment densities `U[m]` ((nz, ncol) matrices, in place) by one step of SSP-RK3 with
the step-mean mass fluxes installed in `work` (`wt_mass_closure!` or `wt_set_fluxes!`), the
sedimentation speeds `W[m]` (or `nothing`) frozen over the step. `work.Fsed[m]` receives the
step-mean downward sedimentation flux at every z face (the RK3 weights 1/6, 1/6, 2/3), so
`Δt Σ_c A_c Fsed[m][1, c]` (A_c the column's horizontal volume width) is exactly the mass the
moment lost through the ground and the domain total ([`wt_total`](@ref)) changes by exactly
that.

Errors (does not clip, does not cap) if the outflow Courant number exceeds `courant_max`.
`threaded = true` splits the step over the thread pool: the FV reconstructions (`:plm`,
`:upwind`) by grid column and x slab (`_wt_stage_grid!`), DG likewise (`_wt_stage_dg!`) or, on
small grids, by moment family (`WT_DG_GRID_POINTS`). Either way the result is BITWISE the serial one at any thread count (no element is formed differently, nothing
is summed across a split).
"""
function wt_ssprk3!(U, work::WTWork, W, dt::Float64; courant_max::Float64 = 0.5,
                    threaded::Bool = false, open::Union{Nothing,WTOpen} = nothing)
    g = work.grid
    nz, ncol = g.nz, g.ncol
    ra = work.rhod_a; re = work.rhod_end; rs = work.rhod_s
    (length(U) == work.nmom && all(m -> size(U[m]) == (nz, ncol), 1:work.nmom)) ||
        error("water transport: U must hold $(work.nmom) ($(nz), $(ncol)) moment arrays")
    (open !== nothing && work.reconstruction === :dg && work.dg_limiter === :zhangshu) &&
        error("water transport: the :zhangshu DG limiter (a measurement option) is not built " *
              "for a nest-cut grid (the condensate register); use :mood_outflow")
    _wt_par!(_wt_ph_rhoend!, work, ncol, threaded, dt)
    # a nest-cut grid: the frozen sub-columns keep their dry density through the stages
    open === nothing || _wt_open_rhoend!(work, open)
    c = wt_courant(work, W, dt; threaded, open)
    c <= courant_max || error("water transport: outflow Courant number $(c) exceeds $(courant_max); " *
                              "the step is outside the positivity bound (reduce ts)")
    # Zhang-Shu limits every stage's INPUT: the step's own input (the post-physics state, or the
    # initial condition) is scaled here, the later stages' after each stage update
    if work.reconstruction === :dg && work.dg_limiter === :zhangshu
        for m in 1:work.nmom
            work.dg_fallback[m] += _wt_zs_limit!(U[m], g, work.dg_map[m])
        end
    end
    _wt_par!(_wt_ph_copy0!, work, ncol, threaded, U)
    # stage 1: t^n, ρ_d^a; stage 2: t^n + Δt, ρ_d^end; stage 3: t^n + Δt/2, the mean density
    _wt_stage_all!(work, U, ra, W, U, 1, dt, threaded, open)
    _wt_stage_all!(work, work.u1, re, W, U, 2, dt, threaded, open)
    _wt_par!(_wt_ph_rhomean!, work, ncol, threaded)
    _wt_stage_all!(work, work.u1, rs, W, U, 3, dt, threaded, open)
    return c
end

function _wt_ph_rhoend!(work::WTWork, i1::Int, i2::Int, dt::Float64)
    g = work.grid
    vx = g.ax.v; hz = g.az.h
    ra = work.rhod_a; re = work.rhod_end; Gx = work.Gx; Gz = work.Gz
    if g.threeD
        Gy = work.Gy; vy = g.ay.v
        @inbounds for c in i1:i2
            i, j = _wt_ij(g, c)
            fl = _wt_fx(g, i, j); fr = _wt_fx(g, i + 1, j)
            fd = _wt_fy(g, i, j); fu = _wt_fy(g, i, j + 1)
            for k in 1:g.nz
                re[k, c] = ra[k, c] - dt * ((Gx[k, fr] - Gx[k, fl]) / vx[i] +
                                            (Gy[k, fu] - Gy[k, fd]) / vy[j] +
                                            (Gz[k+1, c] - Gz[k, c]) / hz[k])
            end
        end
        return nothing
    end
    @inbounds for i in i1:i2, k in 1:g.nz
        re[k, i] = ra[k, i] - dt * ((Gx[k, i+1] - Gx[k, i]) / vx[i] + (Gz[k+1, i] - Gz[k, i]) / hz[k])
    end
    return nothing
end

function _wt_ph_rhomean!(work::WTAbstractWork, i1::Int, i2::Int)
    ra = work.rhod_a; re = work.rhod_end; rs = work.rhod_s
    @inbounds for i in i1:i2, k in 1:work.grid.nz
        rs[k, i] = 0.5 * (ra[k, i] + re[k, i])
    end
    return nothing
end

function _wt_ph_copy0!(work::WTAbstractWork, i1::Int, i2::Int, U)
    for m in 1:work.nmom
        u0 = work.u0[m]; u = U[m]
        @inbounds for i in i1:i2, k in 1:work.grid.nz
            u0[k, i] = u[k, i]
        end
    end
    return nothing
end

# The FV volume of sub-cell (k, column c): v_x h_z on the slice (exactly as before the box
# existed), v_x v_y h_z on the box.
@inline function _wt_vol(g::WTGrid, k::Int, c::Int)
    @inbounds if g.threeD
        i, j = _wt_ij(g, c)
        return (g.ax.v[i] * g.ay.v[j]) * g.az.h[k]
    else
        return g.ax.v[c] * g.az.h[k]
    end
end
# The horizontal volume width of column c: v_x (slice), v_x v_y (box).
@inline function _wt_colw(g::WTGrid, c::Int)
    @inbounds if g.threeD
        i, j = _wt_ij(g, c)
        return g.ax.v[i] * g.ay.v[j]
    else
        return g.ax.v[c]
    end
end

"""
    wt_trace_floor!(U, work, rhod, i1, i2, ismass, floored, cmass, cnt, cneg)

The NUMERICAL trace floor (user decision 2026-12-04: "anything below machine precision is not
trustworthy anyway") on the sub-cell columns `i1:i2`. A family whose lead moment `l` is
`floored[l]` and holds less than the rounding unit of the air it is carried in,

    |ρ_l| < eps(Float64) · ρ_d        (`rhod`, the dry density the state is consistent with),

has EVERY moment set to zero together (mass, number and habit moments: no number without mass,
no orphan habit). The test is on the lead mass only: number and the a/c volume moments have
other units and no rounding unit of their own, and they are carried as ratios of the lead. It
is symmetric in sign (a tiny negative lead is zeroed) and leaves everything else alone: a lead
at or above the threshold, a negative of any size beyond it (an unclamped diagnostic), a NaN, and
a family that already holds nothing (no write at all, so a `-0.0` stays). At the threshold the
species cannot change the sum ρ_d + ρ_x in floating point.

Ledger, per column `i` (overwritten, so the caller reduces in column order whatever the thread
split): `cmass[i]`, the signed water mass removed (moments with `ismass`), Σ v h_z ρ with the
transport's own sub-cell volumes (r-weighted in the cylindrical metric, v_x v_y h_z on the box,
as `wt_total`); `cnt[l, i]`, the family point-steps zeroed per lead; `cneg[i]`, those whose lead
was negative.
"""
function wt_trace_floor!(U, work::WTAbstractWork, rhod::AbstractMatrix, i1::Int, i2::Int,
                         ismass::AbstractVector{Bool}, floored::AbstractVector{Bool},
                         cmass::AbstractVector{Float64}, cnt::AbstractMatrix{Int},
                         cneg::AbstractVector{Int})
    g = work.grid
    nz = g.nz
    tol = eps(Float64)
    @inbounds for i in i1:i2
        ms = 0.0; nn = 0
        for f in work.families
            mom = f.moments
            lead = mom[1]
            if !floored[lead]
                cnt[lead, i] = 0
                continue
            end
            ul = U[lead]
            c = 0
            for k in 1:nz
                v = ul[k, i]
                abs(v) < tol * rhod[k, i] || continue
                hold = false
                for m in mom
                    U[m][k, i] != 0.0 && (hold = true)
                end
                hold || continue
                vol = _wt_vol(g, k, i)
                for m in mom
                    ismass[m] && (ms += vol * U[m][k, i])
                    U[m][k, i] = 0.0
                end
                c += 1
                v < 0.0 && (nn += 1)
            end
            cnt[lead, i] = c
        end
        cmass[i] = ms
        cneg[i] = nn
    end
    return nothing
end

"""
    wt_total(u, grid) -> Σ v h_z u

The FV domain integral, which is exactly the model's mish quadrature of `u` (per unit length in
y on the slice, per radian of azimuth in the cylindrical metric, where `v_x = h_x r`; the volume
integral on the 3-D box).
"""
function wt_total(u::AbstractMatrix, g::WTAbstractGrid)
    s = 0.0
    @inbounds for c in 1:g.ncol, k in 1:g.nz
        s += _wt_vol(g, k, c) * u[k, c]
    end
    return s
end

"""
    wt_sed_energy_increment!(dE, work, m, e, dt)

The energy increment `dE` (J m⁻³, (nz, ncol), ADDED to) carried by moment `m`'s sedimentation
over the step: each face flux carries the specific energy `e` (J kg⁻¹) of the cell above it (the
upwind cell), so `Σ v h dE = −Δt Σ_c A_c e[1,c] Fsed[1,c]` exactly: the energy that left through
the ground with the mass the ledger says left.
"""
function wt_sed_energy_increment!(dE::AbstractMatrix, work::WTAbstractWork, m::Int, e::AbstractMatrix,
                                  dt::Float64)
    g = work.grid
    hz = g.az.h
    F = work.Fsed[m]
    nz = g.nz
    @inbounds for i in 1:g.ncol, k in 1:nz
        top = k < nz ? e[k+1, i] * F[k+1, i] : 0.0
        dE[k, i] += dt * (top - e[k, i] * F[k, i]) / hz[k]
    end
    return dE
end

# ── Implicit vertical diffusion (the boundary layer's eddy diffusivity) ────────────────────

"""
    wt_vertical_diffusion!(U, work, K, dt; moments = 1:work.nmom, threaded = false)

One backward-Euler step of `∂ρ/∂t = ∂z(K ∂z ρ)` for every moment in `moments`, on each
sub-column, in flux form on the sub-cells, in place on `U[m]` (densities: the mixing is of the
DENSITY, `K ∂z ρ`, as the boundary layer's vapor leg). `K` (nz, ncol) is the eddy diffusivity at
the sub-cell points (the mish: the boundary layer's own K, m² s⁻¹, ≥ 0). `work` must have been
built with `vertical_diffusion = true`.

  * Face diffusivity: `K` linearly interpolated between the two neighbouring points (the mish
    Gauss points, where it lives) to the face — a convex combination, so `K_f ≥ 0`, at any
    resolution. The face gradient is the two-point difference over the CENTROID spacing (the
    values are sub-cell means: exact for a linear profile).
  * Ground and lid: zero flux (no condensate enters or leaves through either by mixing).
  * Each column is the tridiagonal M-matrix `I + Δt A`, `A` the h-weighted symmetric flux
    operator; it is solved by the Thomas algorithm in the form `β_k = 1 + c_k + a_k(1 − γ_{k−1})`
    with every term non-negative, so a non-negative input stays non-negative in floating point,
    for any Δt (no stability or positivity bound on `K Δt/h²`).
  * The factors are formed ONCE per column and applied to every moment: each moment's new state
    is the same non-negative inverse applied to its own input, so a non-lead moment's ratio to its
    lead stays a convex combination of the column's input ratios (where the lead mass is
    positive; a number in a mass hole is not bounded).
  * Conservative: `Σ_k h_k ρ_k` is unchanged (to rounding); `work.Fdif[m]` holds the step's
    face flux `−K_f (ρ_{k+1} − ρ_k)/d_f` of the NEW state (upward positive), so the update IS
    its divergence and the energy partner (`wt_diffusion_energy_increment!`) telescopes.
"""
function wt_vertical_diffusion!(U, work::WTAbstractWork, K::AbstractMatrix, dt::Float64;
                                moments = 1:work.nmom, threaded::Bool = false)
    isempty(work.Fdif) && error("water transport: wt_vertical_diffusion! needs a WTWork built with vertical_diffusion = true")
    _wt_par!(_wt_ph_vdiff!, work, work.grid.ncol, threaded, U, K, dt, moments)
    return nothing
end

function _wt_ph_vdiff!(work::WTAbstractWork, i1::Int, i2::Int, U, K, dt::Float64, moments)
    g = work.grid
    nz = g.nz
    az = g.az; hz = az.h; zc = az.xc; zg = az.xg; zf = az.xf
    Kf = work.dKf; A = work.dA; C = work.dC; G = work.dG; B = work.dB
    @inbounds for i in i1:i2
        # face diffusivities (zero at the ground and the lid)
        Kf[1, i] = 0.0; Kf[nz+1, i] = 0.0
        for f in 2:nz
            k = f - 1
            w = (zf[f] - zg[k]) / (zg[k+1] - zg[k])
            Kf[f, i] = K[k, i] + w * (K[k+1, i] - K[k, i])
        end
        # a_k, c_k: dt K_f / (h_k d_f) at the lower and upper faces of sub-cell k
        for k in 1:nz
            A[k, i] = k > 1 ? dt * Kf[k, i] / (hz[k] * (zc[k] - zc[k-1])) : 0.0
            C[k, i] = k < nz ? dt * Kf[k+1, i] / (hz[k] * (zc[k+1] - zc[k])) : 0.0
        end
        # Thomas factors, shared by every moment
        B[1, i] = 1.0 + C[1, i]
        G[1, i] = C[1, i] / B[1, i]
        for k in 2:nz
            B[k, i] = 1.0 + C[k, i] + A[k, i] * (1.0 - G[k-1, i])
            G[k, i] = C[k, i] / B[k, i]
        end
        for m in moments
            u = U[m]; F = work.Fdif[m]
            # forward sweep (y overwrites u), back substitution
            u[1, i] = u[1, i] / B[1, i]
            for k in 2:nz
                u[k, i] = (u[k, i] + A[k, i] * u[k-1, i]) / B[k, i]
            end
            for k in (nz-1):-1:1
                u[k, i] = u[k, i] + G[k, i] * u[k+1, i]
            end
            # the step's face fluxes of the new state
            F[1, i] = 0.0; F[nz+1, i] = 0.0
            for f in 2:nz
                k = f - 1
                F[f, i] = -Kf[f, i] * (u[k+1, i] - u[k, i]) / (zc[k+1] - zc[k])
            end
        end
    end
    return nothing
end

"""
    wt_diffusion_energy_increment!(dE, work, m, e, dt)

The energy increment `dE` (J m⁻³, ADDED to) carried by moment `m`'s vertical diffusion over the
step: each face flux carries the specific energy `e` (J kg⁻¹) of its DONOR cell (the cell the
mass leaves), as the sedimentation flux carries its upwind cell's
(`wt_sed_energy_increment!`). The fluxes vanish at the ground and the lid, so the column total
of the increment is zero: diffusion moves energy with the mass and makes none.
"""
function wt_diffusion_energy_increment!(dE::AbstractMatrix, work::WTAbstractWork, m::Int,
                                        e::AbstractMatrix, dt::Float64)
    g = work.grid
    @inbounds for i in 1:g.ncol
        _wt_dif_energy_col!(dE, work.Fdif[m], e, g.az.h, g.nz, i, dt)
    end
    return dE
end

@inline function _wt_dif_energy_col!(dE, F, e, hz, nz::Int, i::Int, dt::Float64)
    @inbounds for k in 1:nz
        Fb = F[k, i]; Ft = F[k+1, i]
        eb = k > 1 ? (Fb >= 0.0 ? e[k-1, i] : e[k, i]) : 0.0
        et = k < nz ? (Ft >= 0.0 ? e[k, i] : e[k+1, i]) : 0.0
        dE[k, i] += dt * (eb * Fb - et * Ft) / hz[k]
    end
    return nothing
end

# ── Explicit horizontal diffusion (the horizontal eddy diffusivity on the sub-cells) ────────

"""
    WTHFaces

The fixed geometry of one horizontal direction's sub-cell faces for
[`wt_horizontal_diffusion!`](@ref), face `f = 1..n+1` (face `f` is the left face of sub-cell
`f`): the two sub-cells it joins along the axis (`L[f]`, `R[f]`; 0 at a wall), its area factor
over the centroid spacing `ad[f] = a_f / d_f` (zero at a wall and on the cylinder's axis, where
`a_f = 0`), and the weight `w[f]` of the linear interpolation of a point-valued K from the two
mish points to the face, `K_f = K_L + w (K_R − K_L)`. On a periodic axis faces 1 and n+1 are the
same seam face (L = n, R = 1, the same `ad` and `w`).

The spacing is the CENTROID spacing in the axis's volume coordinate, `d_f = (v_L + v_R)/(2 a_f)`
(the values are sub-cell means): on a Cartesian axis (`a = 1`, `v = h`) the distance between
the two sub-cell midpoints, so the two-point difference is exact for a linear profile. On the
cylinder the volume coordinate is the area `s = r²/2` (`v_i = Δs`, `a_f = r_f`), in which
`(1/r)∂r(r K ∂r ρ) = ∂s(2s K ∂s ρ)` and the face flux `r_f K ∂r ρ = r_f² K ∂s ρ`: the same
two-point difference in `s` is exact for any profile linear in `r²`, which is what a smooth
axisymmetric field is near the axis (even in r). With the r-centroid spacing instead (exact for
profiles linear in r, which are irregular on the axis) the axis sub-cell's flux was 12 % off
for `ρ = 1 − αr²` and its error 5x the rest of the profile (measured, test (g)). The two
agree to `O(Δ²/r²)` away from the axis.
"""
struct WTHFaces
    L::Vector{Int}
    R::Vector{Int}
    ad::Vector{Float64}
    w::Vector{Float64}
end
WTHFaces() = WTHFaces(Int[], Int[], Float64[], Float64[])

function WTHFaces(ax::WTAxis)
    n = ax.n
    xf = ax.xf; xg = ax.xg; a = ax.a; v = ax.v
    L = zeros(Int, n + 1); R = zeros(Int, n + 1)
    ad = zeros(n + 1); w = zeros(n + 1)
    # a_f / d_f with d_f = (v_L + v_R)/(2 a_f): 2 a_f² / (v_L + v_R) (zero on the axis, a_f = 0)
    for f in 2:n
        L[f] = f - 1; R[f] = f
        ad[f] = 2.0 * a[f] * a[f] / (v[f-1] + v[f])
        w[f] = (xf[f] - xg[f-1]) / (xg[f] - xg[f-1])
    end
    if ax.periodic
        # the seam (Cartesian): sub-cell n to sub-cell 1 across xf[n+1] ≡ xf[1]
        gl = xf[n+1] - xg[n]; gr = xg[1] - xf[1]
        for f in (1, n + 1)
            L[f] = n; R[f] = 1
            ad[f] = 2.0 * a[f] * a[f] / (v[n] + v[1])
            w[f] = gl / (gl + gr)
        end
    end
    return WTHFaces(L, R, ad, w)
end

"""
    WT_HDIF_CMAX

The sub-step target of [`wt_horizontal_diffusion!`](@ref): each internal forward-Euler
application keeps `Δt_s max_i D_i ≤ 1/2`, half the positivity bound `Δt D ≤ 1`. At the
positivity bound the update is still a non-negative combination, but the grid-scale (2Δ) mode
is mapped to minus itself (on a uniform axis its amplification is `1 − 2ΔtD`, −1 at `ΔtD = 1`):
it is not damped at all. At 1/2 every mode is damped monotonically (amplification in [0, 1]) and the
positivity has a margin of half the cell's own content, so rounding cannot take a cell below
zero.
"""
const WT_HDIF_CMAX = 0.5

"""
    WTHDiff(grid, nmom)

The work space of [`wt_horizontal_diffusion!`](@ref) on `grid` for `nmom` moments: the face
geometry of each horizontal direction (`fx`, and `fy` on the 3-D box; empty on the slice), the
face conductances `Cx`, `Cy` (`a_f K_f / d_f`, the step's K), the per-application flux scratch
`Sx`, `Sy`, and the per-moment LEDGERS `Fx[m]` (nz, nfx) and `Fy[m]` (nz, nfy): the step-mean
area-weighted face flux `a_f F_f` (kg m⁻² s⁻¹ times the face area factor, positive toward +x,
+y), so the step's update of moment `m` is exactly `−Δt ∇·(Fx[m], Fy[m])` (to rounding) and the
energy partner telescopes. `nsub[]` is the number of forward-Euler applications the last call
took. `nchunk` and `red_c` are the threaded split's chunk count (0 = one per thread) and its
per-thread reduction slots, as in [`WTWork`](@ref).

A separate struct, not fields of `WTWork`: the restart walk (src/restart_state.jl) carries every
`WTWork` field, so new fields there would change every FV restart file; the model coupling
decides where this lives and lists its scratch.
"""
struct WTHDiff
    grid::WTGrid
    nmom::Int
    fx::WTHFaces
    fy::WTHFaces
    Cx::Matrix{Float64}
    Cy::Matrix{Float64}
    Sx::Matrix{Float64}
    Sy::Matrix{Float64}
    Fx::Vector{Matrix{Float64}}
    Fy::Vector{Matrix{Float64}}
    nsub::Base.RefValue{Int}
    nchunk::Base.RefValue{Int}
    red_c::Vector{Float64}
end

function WTHDiff(grid::WTGrid, nmom::Int)
    nmom >= 1 || throw(ArgumentError("WTHDiff needs at least one moment, got $(nmom)"))
    nz = grid.nz; nfx = _wt_nfx(grid); nfy = _wt_nfy(grid)
    return WTHDiff(grid, nmom, WTHFaces(grid.ax), grid.threeD ? WTHFaces(grid.ay) : WTHFaces(),
                   zeros(nz, nfx), zeros(nz, nfy), zeros(nz, nfx), zeros(nz, nfy),
                   [zeros(nz, nfx) for _ in 1:nmom], [zeros(nz, nfy) for _ in 1:nmom],
                   Ref(0), Ref(0), zeros(Threads.maxthreadid()))
end

# Run `f(hd, lo, hi, args...)` over 1:n in contiguous ranges (`_wt_par!`'s split).
function _wt_par!(f::F, hd::WTHDiff, n::Int, threaded::Bool, args...) where {F}
    if threaded
        nt = hd.nchunk[] > 0 ? hd.nchunk[] : Threads.nthreads()
        Threads.@threads :static for c in 1:nt
            lo, hi = _wt_chunk(c, nt, n)
            lo <= hi && f(hd, lo, hi, args...)
        end
    else
        f(hd, 1, n, args...)
    end
    return nothing
end

# K at sub-cell (k, column c): a per-sub-cell field (nz, ncol) or a per-column one (ncol).
@inline _wt_hk(K::AbstractMatrix, k::Int, c::Int) = @inbounds K[k, c]
@inline _wt_hk(K::AbstractVector, k::Int, c::Int) = @inbounds K[c]

"""
    _wt_hdif_flux(C, uL, uR)

THE MIXED VARIABLE, in one place: the area-weighted diffusive flux through a face of
conductance `C = a_f K_f / d_f` between sub-cell means `uL`, `uR` of a moment DENSITY,
`a_f F_f = −a_f K_f (ρ_R − ρ_L)/d_f` — the density is mixed (`K∇ρ`), as both vertical legs mix
it (`wt_vertical_diffusion!`, the boundary layer's vapor). A MIXING-RATIO form
`−a_f K_f ρ_d,f (q_R − q_L)/d_f` (`q = ρ/ρ_d`; it leaves a uniform mixing ratio untouched over a
varying dry density, where this form moves water down the ρ_d gradient) replaces this function
and `_wt_ph_hcond!`'s conductance, with the dry density passed in: the update is then
`Σ C ρ_d,f/ρ_d,nb` on the neighbours' densities, and the bound's `D_i` takes the same factor,
so positivity and the family ratios carry over with that `D_i`.
"""
@inline _wt_hdif_flux(C::Float64, uL::Float64, uR::Float64) = -(C * (uR - uL))

# phase: the face conductances of x faces q1:q2 (q = (f-1)·ny + j) or y faces (q = (i-1)·(ny+1) + f)
function _wt_ph_hcond!(hd::WTHDiff, q1::Int, q2::Int, K, ydir::Bool)
    g = hd.grid
    nz = g.nz; ny = g.ny
    fc = ydir ? hd.fy : hd.fx
    C = ydir ? hd.Cy : hd.Cx
    @inbounds for q in q1:q2
        if ydir
            i = (q - 1) ÷ (ny + 1) + 1; f = q - (i - 1) * (ny + 1)
        else
            f = (q - 1) ÷ ny + 1; j = q - (f - 1) * ny
        end
        l = fc.L[f]; r = fc.R[f]; ad = fc.ad[f]; w = fc.w[f]
        if l == 0 || ad == 0.0          # a wall, or the cylinder's zero-area axis face
            for k in 1:nz
                C[k, q] = 0.0
            end
            continue
        end
        cl = ydir ? _wt_c(g, i, l) : _wt_c(g, l, j)
        cr = ydir ? _wt_c(g, i, r) : _wt_c(g, r, j)
        for k in 1:nz
            kl = _wt_hk(K, k, cl)
            C[k, q] = ad * (kl + w * (_wt_hk(K, k, cr) - kl))
        end
    end
    return nothing
end

# The faces of column c: its x faces (left, right) and, on the box, its y faces.
@inline function _wt_hfaces(g::WTGrid, c::Int)
    i, j = _wt_ij(g, c)
    return i, j, _wt_fx(g, i, j), _wt_fx(g, i + 1, j),
           g.threeD ? _wt_fy(g, i, j) : 0, g.threeD ? _wt_fy(g, i, j + 1) : 0
end

# phase: the largest D_i = Σ_f C_f / v_i of columns c1:c2 into this thread's slot
function _wt_ph_hbound!(hd::WTHDiff, c1::Int, c2::Int)
    g = hd.grid
    vx = g.ax.v; vy = g.ay.v
    Cx = hd.Cx; Cy = hd.Cy
    D = 0.0
    @inbounds for c in c1:c2
        i, j, xl, xr, yl, yr = _wt_hfaces(g, c)
        for k in 1:g.nz
            d = (Cx[k, xl] + Cx[k, xr]) / vx[i]
            g.threeD && (d += (Cy[k, yl] + Cy[k, yr]) / vy[j])
            D = max(D, d)
        end
    end
    slot = Threads.threadid()
    hd.red_c[slot] = max(hd.red_c[slot], D)
    return nothing
end

# phase: one application's face fluxes of moment u on faces q1:q2, and the ledger's share
function _wt_ph_hflux!(hd::WTHDiff, q1::Int, q2::Int, u, F, wgt::Float64, ydir::Bool)
    g = hd.grid
    nz = g.nz; ny = g.ny
    fc = ydir ? hd.fy : hd.fx
    C = ydir ? hd.Cy : hd.Cx
    S = ydir ? hd.Sy : hd.Sx
    @inbounds for q in q1:q2
        if ydir
            i = (q - 1) ÷ (ny + 1) + 1; f = q - (i - 1) * (ny + 1)
        else
            f = (q - 1) ÷ ny + 1; j = q - (f - 1) * ny
        end
        l = fc.L[f]
        if l == 0
            for k in 1:nz
                S[k, q] = 0.0
            end
            continue
        end
        r = fc.R[f]
        cl = ydir ? _wt_c(g, i, l) : _wt_c(g, l, j)
        cr = ydir ? _wt_c(g, i, r) : _wt_c(g, r, j)
        for k in 1:nz
            s = _wt_hdif_flux(C[k, q], u[k, cl], u[k, cr])
            S[k, q] = s
            F[k, q] += wgt * s
        end
    end
    return nothing
end

# phase: one application's update of moment u on columns c1:c2. A sub-cell none of whose faces
# carries a conductance is not written (K = 0 there is the identity, bitwise, -0.0 included).
function _wt_ph_hupdate!(hd::WTHDiff, c1::Int, c2::Int, u, dt::Float64)
    g = hd.grid
    vx = g.ax.v; vy = g.ay.v
    Cx = hd.Cx; Cy = hd.Cy; Sx = hd.Sx; Sy = hd.Sy
    t3 = g.threeD
    @inbounds for c in c1:c2
        i, j, xl, xr, yl, yr = _wt_hfaces(g, c)
        for k in 1:g.nz
            open = Cx[k, xl] != 0.0 || Cx[k, xr] != 0.0 ||
                   (t3 && (Cy[k, yl] != 0.0 || Cy[k, yr] != 0.0))
            open || continue
            r = -(Sx[k, xr] - Sx[k, xl]) / vx[i]
            t3 && (r -= (Sy[k, yr] - Sy[k, yl]) / vy[j])
            u[k, c] += dt * r
        end
    end
    return nothing
end

"""
    wt_horizontal_diffusion_bound(hd, K, dt) -> c

The explicit bound of [`wt_horizontal_diffusion!`](@ref) for the diffusivity `K` and step `dt`:
`c = Δt max_i D_i`, `D_i = Σ_f a_f K_f / (v_i d_f)` over the sub-cell's horizontal faces (both x
faces, and both y faces on the box; walls and the cylinder's axis carry none). One forward-Euler
application writes `ρ_i' = (1 − Δt D_i) ρ_i + Σ_nb (Δt a_f K_f/(v_i d_f)) ρ_nb`, a non-negative
combination exactly when `c ≤ 1` (the positivity and stability bound). On a uniform Cartesian
axis the outer Gauss sub-cell sets it: `D = (18/5)(36/13 + 18/5) K/Δ² ≈ 22.93 K/Δ²` per
horizontal direction. Fills `hd.Cx`, `hd.Cy`.
"""
function wt_horizontal_diffusion_bound(hd::WTHDiff, K, dt::Float64; threaded::Bool = false)
    _wt_hdif_check_K(hd, K)
    _wt_hdif_cond!(hd, K, threaded)
    return dt * _wt_hdif_dmax(hd, threaded)
end

function _wt_hdif_check_K(hd::WTHDiff, K)
    g = hd.grid
    if K isa AbstractVector
        length(K) == g.ncol ||
            error("water transport: a per-column horizontal K must have $(g.ncol) entries, got $(length(K))")
    else
        size(K) == (g.nz, g.ncol) ||
            error("water transport: the horizontal K must be ($(g.nz), $(g.ncol)), got $(size(K))")
    end
    @inbounds for x in K
        (x >= 0.0 && isfinite(x)) ||
            error("water transport: the horizontal diffusivity must be finite and ≥ 0, got $(x)")
    end
    return nothing
end

function _wt_hdif_cond!(hd::WTHDiff, K, threaded::Bool)
    g = hd.grid
    _wt_par!(_wt_ph_hcond!, hd, _wt_nfx(g), threaded, K, false)
    g.threeD && _wt_par!(_wt_ph_hcond!, hd, _wt_nfy(g), threaded, K, true)
    return nothing
end

function _wt_hdif_dmax(hd::WTHDiff, threaded::Bool)
    fill!(hd.red_c, 0.0)
    _wt_par!(_wt_ph_hbound!, hd, hd.grid.ncol, threaded)
    return maximum(hd.red_c)
end

"""
    wt_horizontal_diffusion!(U, hd, K, dt; moments = 1:hd.nmom, threaded = false) -> nsub

Explicit forward-Euler diffusion `∂ρ/∂t = ∇_h·(K ∇_h ρ)` over the step `dt` for every moment in
`moments`, on the sub-cells, in flux form, in place on `U[m]` ((nz, ncol) densities: the mixing
is of the DENSITY, `K∇ρ`, as both vertical legs; [`_wt_hdif_flux`](@ref) is the one place that
choice is made). The horizontal mirror of [`wt_vertical_diffusion!`](@ref):

  * Face flux `a_f F_f = −a_f K_f (ρ_R − ρ_L)/d_f`: the face area factor `a_f` (1 Cartesian, the
    face radius on the cylinder, zero on the axis), the two-point difference over the CENTROID
    spacing `d_f = (v_L + v_R)/(2 a_f)` of the volume coordinate (the values are sub-cell means;
    x on the slice and the box, the area r²/2 on the cylinder: [`WTHFaces`](@ref)), the volume
    widths `v_i` (`r`-weighted on the
    cylinder, `v_x v_y` on the box), so the update is `−Δt Σ (a_f F)/v_i` with no 1/r: the
    advective ledger's metric ([`_wt_div`](@ref)). The 3-D box's y faces use the transport's
    y-face layout (`_wt_fy`).
  * Face diffusivity: `K` (m² s⁻¹, ≥ 0; at the sub-cell points (nz, ncol), or one value per
    column (ncol)) linearly interpolated between the two neighbouring mish points to the face: a
    convex combination, `K_f ≥ 0`. Periodic axes wrap (one seam face); a wall is zero flux.
  * Bound: `c = Δt max_i D_i` ([`wt_horizontal_diffusion_bound`](@ref)), computed here from `K`,
    `dt` and the geometry. The call takes `nsub = max(1, ⌈c / WT_HDIF_CMAX⌉)` equal applications
    of `dt/nsub` ([`WT_HDIF_CMAX`](@ref) = 1/2), so every application is a non-negative
    combination with margin and damps every mode monotonically. It never caps K, never clamps
    the state, and returns `nsub` (also `hd.nsub[]`); `nsub = 0` when every face conductance is
    zero (`K ≡ 0`), and then nothing is written at all.
  * Conservative: each face flux leaves one sub-cell and enters the other with the same area
    factor, so `Σ v ρ` is unchanged to rounding; the ledgers `hd.Fx[m]`, `hd.Fy[m]` hold the
    step-mean flux (the mean over the applications), so the update is their divergence times
    `dt` and the energy partner ([`wt_horizontal_diffusion_energy_increment!`](@ref)) telescopes.
  * Every moment is updated with the same non-negative weights, so a non-lead moment's ratio to
    its lead stays a convex combination of its donors' ratios where the lead is positive (a
    number in a mass hole is not bounded, as in the vertical).
  * A sub-cell none of whose faces carries K is not written: `K = 0` is the identity, bitwise.

Allocation-free. `threaded = true` splits every phase over the thread pool by face range or
column range; the result is bitwise the serial one at any split (no sum crosses a split).
"""
function wt_horizontal_diffusion!(U, hd::WTHDiff, K, dt::Float64; moments = 1:hd.nmom,
                                  threaded::Bool = false)
    g = hd.grid
    nz, ncol = g.nz, g.ncol
    (length(U) == hd.nmom && all(m -> size(U[m]) == (nz, ncol), moments)) ||
        error("water transport: U must hold $(hd.nmom) ($(nz), $(ncol)) moment arrays")
    _wt_hdif_check_K(hd, K)
    _wt_hdif_cond!(hd, K, threaded)
    c = dt * _wt_hdif_dmax(hd, threaded)
    for m in moments
        fill!(hd.Fx[m], 0.0)
        g.threeD && fill!(hd.Fy[m], 0.0)
    end
    if !(c > 0.0)
        hd.nsub[] = 0
        return 0
    end
    nsub = c <= WT_HDIF_CMAX ? 1 : ceil(Int, c / WT_HDIF_CMAX)
    hd.nsub[] = nsub
    dts = dt / nsub
    wgt = 1.0 / nsub
    nfx = _wt_nfx(g); nfy = _wt_nfy(g)
    for _ in 1:nsub
        for m in moments
            u = U[m]
            _wt_par!(_wt_ph_hflux!, hd, nfx, threaded, u, hd.Fx[m], wgt, false)
            g.threeD && _wt_par!(_wt_ph_hflux!, hd, nfy, threaded, u, hd.Fy[m], wgt, true)
            _wt_par!(_wt_ph_hupdate!, hd, ncol, threaded, u, dts)
        end
    end
    return nsub
end

"""
    wt_horizontal_diffusion_energy_increment!(dE, hd, m, e, dt)

The energy increment `dE` (J m⁻³, (nz, ncol), ADDED to) carried by moment `m`'s horizontal
diffusion over the step: each face flux of the ledger carries the specific energy `e` (J kg⁻¹,
(nz, ncol)) of its DONOR sub-cell (the one the mass leaves), as the vertical diffusion's partner
does ([`wt_diffusion_energy_increment!`](@ref)). Every face's energy flux leaves one sub-cell and
enters the other with the same area factor, walls carry none, so the domain total
`Σ v h dE` is zero (to rounding): diffusion moves energy with the mass and makes none.
"""
function wt_horizontal_diffusion_energy_increment!(dE::AbstractMatrix, hd::WTHDiff, m::Int,
                                                   e::AbstractMatrix, dt::Float64)
    g = hd.grid
    @inbounds for c in 1:g.ncol
        _wt_hdif_energy_col!(dE, hd, hd.Fx[m], hd.Fy[m], e, c, dt)
    end
    return dE
end

# the donor-cell energy flux of face q of a direction (faces `fc`), 0 at a wall
@inline function _wt_hdif_eflux(g::WTGrid, fc::WTHFaces, F, e, k::Int, q::Int, f::Int,
                                 i::Int, j::Int, ydir::Bool)
    @inbounds begin
        l = fc.L[f]
        l == 0 && return 0.0
        r = fc.R[f]
        Ff = F[k, q]
        d = Ff >= 0.0 ? l : r
        cd = ydir ? _wt_c(g, i, d) : _wt_c(g, d, j)
        return e[k, cd] * Ff
    end
end

@inline function _wt_hdif_energy_col!(dE, hd::WTHDiff, Fx, Fy, e, c::Int, dt::Float64)
    g = hd.grid
    i, j, xl, xr, yl, yr = _wt_hfaces(g, c)
    vx = g.ax.v; vy = g.ay.v
    @inbounds for k in 1:g.nz
        r = (_wt_hdif_eflux(g, hd.fx, Fx, e, k, xl, i, i, j, false) -
             _wt_hdif_eflux(g, hd.fx, Fx, e, k, xr, i + 1, i, j, false)) / vx[i]
        if g.threeD
            r += (_wt_hdif_eflux(g, hd.fy, Fy, e, k, yl, j, i, j, true) -
                  _wt_hdif_eflux(g, hd.fy, Fy, e, k, yr, j + 1, i, j, true)) / vy[j]
        end
        dE[k, c] += dt * r
    end
    return nothing
end


# ── Model coupling: the tile-side record (defined here because `ModelTile` holds one) ────────

"""
    FVWTile

The tile's part of the finite-volume water transport (`options[:water_transport] = :fv`,
src/water_transport_model.jl). Inactive (`active = false`, empty arrays) on every other
configuration, so the default path carries one Bool and never reads the rest.

`slots[m]` is the model slot of transported moment `m`; `wcol[m]` the column of `cap` holding
its fall speed (0 = does not sediment) and `ecol[m]` the column holding the specific energy its
falling mass carries (0 = carries none: numbers, volume moments, cloud). `cap` is filled by the
column driver at state n (`_fvw_capture_stage!`), one row per tile point. `ref[k, m]` is the
reference profile the slot is carried against (the slot holds `ρ_m − ref`; zero for every
condensate moment, the derived ρ̄_v for the vapor), so the FV state is always the total.
`raw` is the tile's copy of the carried state at n, which the physics also reads (signed)
through `tile.physical`; the forward-Euler sources start from it. `khcol` (> 0 with horizontal
water mixing on) is the column of `cap` the driver writes the horizontal diffusivity into.
"""
struct FVWTile
    active::Bool
    nmom::Int
    slots::Vector{Int}
    wcol::Vector{Int}
    ecol::Vector{Int}
    cap::Matrix{Float64}
    names::Vector{String}
    families::Vector{Vector{Int}}
    ref::Matrix{Float64}
    vapor::Int                 # moment index of the vapor (0 = vapor stays a spline slot)
    raw::Matrix{Float64}       # (tile points, nmom) the carried FV state at n (`fvw_load!`)
    # the column of `cap` holding the horizontal water diffusivity K_water [m² s⁻¹] of the
    # step at state n (`Khdiff_water ≠ 0`: K_smag/Sc_t or the constant), written by the
    # column driver (`_fvw_khh_put!`) and published with the other captures; 0 = horizontal
    # water mixing off (no such column)
    khcol::Int
    # the condensate energy carriage (`options[:condensate_energy_carry]`,
    # src/condensate_energy_carry.jl): the constants c_l, c_i [J/kg] the E_t slot (`iE`) is less
    # by per unit liquid and ice, and per moment (`ecar[m]`); all zero with it off
    cl::Float64
    ci::Float64
    ecar::Vector{Float64}
    iE::Int
    # per moment: 1 a liquid mass, 2 an ice mass, 0 neither (`_fallout_kind`, src/fallout_heating.jl)
    phase::Vector{Int}
end
FVWTile() = FVWTile(false, 0, Int[], Int[], Int[], zeros(0, 0), String[], Vector{Int}[],
                    zeros(0, 0), 0, zeros(0, 0), 0, 0.0, 0.0, Float64[], 0, Int[])

"""
    FVWShared{A}

The patch-level arrays every tile reads and writes, patch mish rows × columns: `state` (the
carried FV moments), `post` (the post-physics moments published in phase A), `aux` (winds and
dry densities, `FVW_*`), `cap` (the captured fall speeds and energies) and `out` (column 1: the
E_t increment; column 2: the step-mean downward surface flux of all water mass at the ground row
of each sub-column, kg m⁻² s⁻¹). `SharedArray`s when tiles live on several processes, plain
`Matrix`es for one tile.
"""
struct FVWShared{A<:AbstractMatrix{Float64}}
    state::A
    post::A
    aux::A
    cap::A
    out::A
end
