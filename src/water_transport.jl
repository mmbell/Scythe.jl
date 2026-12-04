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
# ARRAY LAYOUT. Every field is an (nz, nx) matrix: k (vertical sub-cell) runs fastest, i (horizontal
# sub-cell) is the outer index. This is the RiRk mish row order g = (i-1)*kDim + k, so a mish
# column `v[colstart:colend]` is `reshape(v, kDim, iDim)[:, i]` with no copy.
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

"""
    WTAxis

One direction of the sub-cell grid: `n` sub-cells of widths `h`, faces `xf` (n+1), centroids
`xc`, the Gauss (mish) points `xg`, and whether the direction is periodic; and its metric: the
face area factors `a` (n+1) and the volume widths `v` (n) — `a = 1`, `v = h` (Cartesian), or
`a_f = r_f`, `v_i = ω_q Δ r_i` (`cylindrical`: the radius of an axisymmetric cylinder; see the
constructor). `lf` (3, n+1) holds the P2 interpolation weights of each interior sub-cell face
from its cell's three Gauss values (cylindrical only; 0x0 Cartesian, whose faces sit at the
fixed η = 5/18, 13/18). Only the horizontal axis of a [`WTGrid`](@ref) may be cylindrical.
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
end

const WT_GAUSS_ETA = (0.5 - sqrt(15.0) / 10, 0.5, 0.5 + sqrt(15.0) / 10)
const WT_GAUSS_W = (5.0 / 18, 8.0 / 18, 5.0 / 18)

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

The tensor-product sub-cell grid of the x-z slice or the axisymmetric r-z half-plane: `ax`
horizontal (outer index; Cartesian or cylindrical), `az` vertical (fastest, Cartesian). The
vertical axis's first face is the ground, its last the lid.
"""
struct WTGrid
    ax::WTAxis
    az::WTAxis
    nx::Int
    nz::Int
end
function WTGrid(ax::WTAxis, az::WTAxis)
    az.cylindrical && throw(ArgumentError("the vertical sub-cell axis cannot be cylindrical"))
    return WTGrid(ax, az, ax.n, az.n)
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
    WTWork

Preallocated workspace of one transport problem (one patch). Every array the step touches lives
here, so `wt_ssprk3!` and `wt_mass_closure!` allocate nothing.
"""
struct WTWork
    grid::WTGrid
    nmom::Int
    families::Vector{WTFamily}
    reconstruction::Symbol
    # step-mean dry-air mass fluxes and their first guess
    Gx::Matrix{Float64}        # (nz, nx+1)
    Gz::Matrix{Float64}        # (nz+1, nx)
    Gx0::Matrix{Float64}       # (nz, nx+1)
    rhod_a::Matrix{Float64}    # (nz, nx)  start-of-step dry density
    rhod_end::Matrix{Float64}  # (nz, nx)  ρ_d^a − Δt ∇·G
    rhod_s::Matrix{Float64}    # (nz, nx)  stage dry density
    # per-moment stage storage
    q::Vector{Matrix{Float64}}     # mixing ratio at the stage
    dqx::Vector{Matrix{Float64}}   # PLM half-increments in x
    dqz::Vector{Matrix{Float64}}   # PLM half-increments in z
    Fx::Vector{Matrix{Float64}}    # (nz, nx+1) advective face flux of the stage
    Fz::Vector{Matrix{Float64}}    # (nz+1, nx) net upward vertical face flux of the stage
    Fs::Vector{Matrix{Float64}}    # (nz+1, nx) downward sedimentation face flux of the stage
    Fsed::Vector{Matrix{Float64}}  # (nz+1, nx) step-mean sedimentation flux (the RK3 ledger)
    u0::Vector{Matrix{Float64}}
    u1::Vector{Matrix{Float64}}
    R::Vector{Matrix{Float64}}
    # column work for the closure
    colM::Vector{Float64}      # (nx)  column dry-mass rate
    colU0::Vector{Float64}     # (nx+1)
    colU::Vector{Float64}      # (nx+1)
    # DG-P2 (`reconstruction = :dg`): the FV fallback ledgers of each family's lead, the
    # per-cell blending flag θ (1 = DG, 0 = FV) and the element-face fluxes
    FxL::Vector{Matrix{Float64}}
    FzL::Vector{Matrix{Float64}}
    theta::Vector{Matrix{Float64}}     # (nz÷3, nx÷3), indexed by the family lead
    Fex::Vector{Matrix{Float64}}       # (nz, nx÷3 + 1) element-face x fluxes
    Fez::Vector{Matrix{Float64}}       # (nz÷3 + 1, nx) element-face z fluxes
    dg_fallback::Vector{Int}           # per lead: cell-stages run on the FV fallback (census)
    dg_cells::Vector{Int}              # per lead: cell-stages evaluated
    # DG limiter: :mood_outflow (default since Stage 4: the a posteriori outflow test flags a 3x3
    # cell to its FV fallback), :mood (adds the a priori smoothness indicator; the default before:
    # it flagged 80-97 % of cells on smooth data and cost DG most of its accuracy),
    # :zhangshu (Zhang & Shu 2010
    # positivity scaling of every moment's element polynomial after each stage; no fallback),
    # :none (the unlimited DG, for measurement only). Under :zhangshu `dg_fallback` counts the
    # element-stages the scaling acted on, per moment.
    dg_limiter::Symbol
    # per moment, per 3x3 cell: the cell-stages that ran on the FV fallback (MOOD, the family
    # lead) or that the Zhang-Shu scaling acted on (every moment); accumulated, reset by the
    # caller (the FV sidecar writes and clears it) -- the fallback map by region
    dg_map::Vector{Matrix{Float64}}
    # The non-lead moments' face RATIO (`ratio_reconstruction`): :upwind (the donor's cell ratio,
    # first order) or :limited (a second-order, bounded face ratio; `_wt_ratio_fluxes!`), and the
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
    # 0x0 otherwise): per moment, the step's diffusive face flux (nz+1, nx), upward positive;
    # the face diffusivity (nz+1, nx); the column's lower/upper coefficients and its Thomas
    # factors (nz, nx).
    Fdif::Vector{Matrix{Float64}}
    dKf::Matrix{Float64}
    dA::Matrix{Float64}
    dC::Matrix{Float64}
    dG::Matrix{Float64}
    dB::Matrix{Float64}
end

function WTWork(grid::WTGrid, nmom::Int, families::Vector{WTFamily};
                reconstruction::Symbol = :plm, dg_limiter::Symbol = :mood_outflow,
                ratio_reconstruction::Symbol = :upwind, vertical_diffusion::Bool = false)
    reconstruction in (:plm, :upwind, :dg) ||
        throw(ArgumentError("water transport reconstruction must be :plm, :upwind or :dg, got $(reconstruction)"))
    ratio_reconstruction in (:upwind, :limited) ||
        throw(ArgumentError("ratio reconstruction must be :upwind or :limited, got $(ratio_reconstruction)"))
    dg_limiter in (:mood, :mood_outflow, :zhangshu, :none) ||
        throw(ArgumentError("DG limiter must be :mood, :mood_outflow, :zhangshu or :none, got $(dg_limiter)"))
    # Zhang-Shu scales each element toward its Cartesian Gauss mean; in the cylindrical metric
    # that is not the element's mass, so the scaling would not conserve. (A measurement option.)
    (reconstruction === :dg && dg_limiter === :zhangshu && grid.ax.cylindrical) &&
        throw(ArgumentError("the :zhangshu DG limiter is Cartesian only (its element mean is not the " *
                            "r-weighted mass); use :mood_outflow or :mood in the cylindrical metric"))
    seen = Int[]
    for f in families
        isempty(f.moments) && throw(ArgumentError("empty water-transport family"))
        append!(seen, f.moments)
    end
    sort(seen) == collect(1:nmom) ||
        throw(ArgumentError("water-transport families must partition the moments 1:$(nmom); got $(seen)"))
    nx, nz = grid.nx, grid.nz
    dg = reconstruction === :dg
    M() = zeros(nz, nx)
    vm(f) = [f() for _ in 1:nmom]
    nonleads = Set(m for f in families if length(f.moments) > 1 for m in f.moments[2:end])
    rsc() = [(ratio_reconstruction === :limited && m in nonleads) ? M() : zeros(0, 0) for m in 1:nmom]
    nt = Threads.maxthreadid()
    return WTWork(grid, nmom, families, reconstruction,
                  zeros(nz, nx + 1), zeros(nz + 1, nx), zeros(nz, nx + 1),
                  M(), M(), M(),
                  vm(M), vm(M), vm(M),
                  vm(() -> zeros(nz, nx + 1)), vm(() -> zeros(nz + 1, nx)),
                  vm(() -> zeros(nz + 1, nx)), vm(() -> zeros(nz + 1, nx)),
                  vm(M), vm(M), vm(M),
                  zeros(nx), zeros(nx + 1), zeros(nx + 1),
                  dg ? vm(() -> zeros(nz, nx + 1)) : Matrix{Float64}[],
                  dg ? vm(() -> zeros(nz + 1, nx)) : Matrix{Float64}[],
                  dg ? vm(() -> ones(nz ÷ 3, nx ÷ 3)) : Matrix{Float64}[],
                  dg ? vm(() -> zeros(nz, nx ÷ 3 + 1)) : Matrix{Float64}[],
                  dg ? vm(() -> zeros(nz ÷ 3 + 1, nx)) : Matrix{Float64}[],
                  zeros(Int, nmom), zeros(Int, nmom), dg_limiter,
                  dg ? vm(() -> zeros(nz ÷ 3, nx ÷ 3)) : Matrix{Float64}[],
                  ratio_reconstruction, rsc(), rsc(), rsc(), rsc(),
                  zeros(nt), zeros(Int, nt), zeros(nx), zeros(nx), Ref(0),
                  vertical_diffusion ? vm(() -> zeros(nz + 1, nx)) : Matrix{Float64}[],
                  vertical_diffusion ? zeros(nz + 1, nx) : zeros(0, 0),
                  vertical_diffusion ? M() : zeros(0, 0), vertical_diffusion ? M() : zeros(0, 0),
                  vertical_diffusion ? M() : zeros(0, 0), vertical_diffusion ? M() : zeros(0, 0))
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

"""
    wt_face_values_x!(F, v, grid)

The x-face values `F` (nz, nx+1) of the mish field `v` (nz, nx) by the cell's P2 interpolant
(interior sub-cell faces, at their own positions on a cylindrical axis) and the mean of the two
cells' P2 extrapolations (cell faces). A non-periodic end face takes the one-sided
extrapolation (callers impose wall fluxes themselves).
"""
function wt_face_values_x!(F::AbstractMatrix, v::AbstractMatrix, grid::WTGrid)
    nz, nx = grid.nz, grid.nx
    nc = nx ÷ 3
    per = grid.ax.periodic
    if grid.ax.cylindrical
        # the interior sub-faces sit at their own η (`WTAxis`): per-face weights
        lf = grid.ax.lf
        @inbounds for j in 1:nc
            i0 = 3 * (j - 1)
            for k in 1:nz
                a = v[k, i0+1]; b = v[k, i0+2]; c = v[k, i0+3]
                F[k, i0+2] = lf[1, i0+2] * a + lf[2, i0+2] * b + lf[begin+2, i0+2] * c
                F[k, i0+3] = lf[1, i0+3] * a + lf[2, i0+3] * b + lf[begin+2, i0+3] * c
            end
        end
    else
        @inbounds for j in 1:nc
            i0 = 3 * (j - 1)
            for k in 1:nz
                a = v[k, i0+1]; b = v[k, i0+2]; c = v[k, i0+3]
                F[k, i0+2] = WT_LAG_F1[1] * a + WT_LAG_F1[2] * b + WT_LAG_F1[begin+2] * c
                F[k, i0+3] = WT_LAG_F2[1] * a + WT_LAG_F2[2] * b + WT_LAG_F2[begin+2] * c
            end
        end
    end
    @inbounds for j in 1:(nc+1)
        f = 3 * (j - 1) + 1
        for k in 1:nz
            left = NaN; right = NaN
            jl = j - 1; jr = j
            if per
                jl = jl < 1 ? nc : jl
                jr = jr > nc ? 1 : jr
            end
            if 1 <= jl <= nc
                i0 = 3 * (jl - 1)
                left = WT_LAG_E1[1] * v[k, i0+1] + WT_LAG_E1[2] * v[k, i0+2] +
                       WT_LAG_E1[begin+2] * v[k, i0+3]
            end
            if 1 <= jr <= nc
                i0 = 3 * (jr - 1)
                right = WT_LAG_E0[1] * v[k, i0+1] + WT_LAG_E0[2] * v[k, i0+2] +
                        WT_LAG_E0[begin+2] * v[k, i0+3]
            end
            F[k, f] = isnan(left) ? right : isnan(right) ? left : 0.5 * (left + right)
        end
    end
    return F
end

"""
    wt_face_values_z!(F, v, grid)

The z-face values `F` (nz+1, nx) of `v` (nz, nx), the vertical twin of `wt_face_values_x!`.
"""
function wt_face_values_z!(F::AbstractMatrix, v::AbstractMatrix, grid::WTGrid)
    nz, nx = grid.nz, grid.nx
    nc = nz ÷ 3
    per = grid.az.periodic
    @inbounds for i in 1:nx
        for j in 1:nc
            k0 = 3 * (j - 1)
            a = v[k0+1, i]; b = v[k0+2, i]; c = v[k0+3, i]
            F[k0+2, i] = WT_LAG_F1[1] * a + WT_LAG_F1[2] * b + WT_LAG_F1[begin+2] * c
            F[k0+3, i] = WT_LAG_F2[1] * a + WT_LAG_F2[2] * b + WT_LAG_F2[begin+2] * c
        end
        for j in 1:(nc+1)
            f = 3 * (j - 1) + 1
            left = NaN; right = NaN
            jl = j - 1; jr = j
            if per
                jl = jl < 1 ? nc : jl
                jr = jr > nc ? 1 : jr
            end
            if 1 <= jl <= nc
                k0 = 3 * (jl - 1)
                left = WT_LAG_E1[1] * v[k0+1, i] + WT_LAG_E1[2] * v[k0+2, i] +
                       WT_LAG_E1[begin+2] * v[k0+3, i]
            end
            if 1 <= jr <= nc
                k0 = 3 * (jr - 1)
                right = WT_LAG_E0[1] * v[k0+1, i] + WT_LAG_E0[2] * v[k0+2, i] +
                        WT_LAG_E0[begin+2] * v[k0+3, i]
            end
            F[f, i] = isnan(left) ? right : isnan(right) ? left : 0.5 * (left + right)
        end
    end
    return F
end

# ── The dry-air mass fluxes ───────────────────────────────────────────────────────────────

"""
    wt_set_fluxes!(work, Gx, Gz, rhod_a)

Install given step-mean mass fluxes (no closure) and form `rhod_end = ρ_d^a − Δt∇·G` lazily: the
end density is formed by `wt_ssprk3!` from these fluxes. `Gx` is AREA-WEIGHTED (`a_f ρ_d u`:
`r_f ρ_d u` in the cylindrical metric), `Gz` the flux density `ρ_d w`. Wall and lid faces must
already be zero where the caller wants no flow. Used by the tests to measure what the closure buys.
"""
function wt_set_fluxes!(work::WTWork, Gx::AbstractMatrix, Gz::AbstractMatrix,
                        rhod_a::AbstractMatrix)
    copyto!(work.Gx, Gx)
    copyto!(work.Gz, Gz)
    copyto!(work.rhod_a, rhod_a)
    return work
end

"""
    wt_mass_closure!(work, rhod_a, rhod_b, dt; threaded = false) -> ε

Diagnose the step-mean dry-air mass fluxes `work.Gx`, `work.Gz` whose discrete divergence is the
dry density's actual increment `(ρ_d^b − ρ_d^a)/Δt` on every sub-cell, from the first-guess x-face
flux `work.Gx0` (the dynamics' own ρ_d u at the faces, AREA-WEIGHTED by the caller: `a_f ρ_d u`,
which is `r_f ρ_d u` in the cylindrical metric and `ρ_d u` in x-z). `work.Gx` is area-weighted
like it; the divergence is the metric one (see THE METRIC above).

Two one-dimensional sweeps, no Poisson solve:

1. Horizontal, on column integrals. The column-integrated (area-weighted) x flux U must satisfy
   `U_{i+1/2} − U_{i−1/2} = −v_i Ṁ_i` (Ṁ the column dry-mass rate, `v_i` the volume width). A
   cumulative sum from the left wall or the axis (U = 0), or, periodic, the cumulative sum plus
   the constant closest in least squares to the first guess. The correction `U − U⁰` is spread
   down the face in proportion to the face dry density: a column-uniform correction of `a_f u`
   (of the velocity in x-z), which needs no division by the face area.
2. Vertical, per sub-column: a cumulative sum from the ground (G = 0) closes every sub-cell
   exactly. The lid face then carries the column's mismatch, which step 1 has made zero to
   rounding; it is set to an exact zero.

Exactly solvable only if the domain dry mass is conserved by the increment (walls/periodic). The
global residual is removed as a uniform RELATIVE rate `ε` (returned, s⁻¹): the target is
`(ρ_d^b − ρ_d^a)/Δt − ε ρ_d^a`, so a constant mixing ratio is preserved up to `ε Δt` per step.
"""
function wt_mass_closure!(work::WTWork, rhod_a::AbstractMatrix, rhod_b::AbstractMatrix,
                          dt::Float64; threaded::Bool = false)
    g = work.grid
    nz, nx = g.nz, g.nx
    vx = g.ax.v
    Gx = work.Gx; Gx0 = work.Gx0
    copyto!(work.rhod_a, rhod_a)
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

# ── One stage: reconstruction and face fluxes ────────────────────────────────────────────

# Limited PLM half-increments of q along x (dq[k,i]) in the face-value form of the design note.
function _wt_plm_x!(dq::AbstractMatrix, q::AbstractMatrix, g::WTGrid, recon::Symbol)
    nz, nx = g.nz, g.nx
    if recon === :upwind
        fill!(dq, 0.0)
        return dq
    end
    ax = g.ax; per = ax.periodic
    @inbounds for i in 1:nx
        if !per && (i == 1 || i == nx)
            for k in 1:nz
                dq[k, i] = 0.0
            end
            continue
        end
        im = i == 1 ? nx : i - 1
        ip = i == nx ? 1 : i + 1
        dxm = i == 1 ? (ax.xc[i] - ax.xc[nx] + ax.L) : (ax.xc[i] - ax.xc[im])
        dxp = i == nx ? (ax.xc[1] + ax.L - ax.xc[i]) : (ax.xc[ip] - ax.xc[i])
        s = 0.5 * ax.h[i] / (dxm + dxp)
        for k in 1:nz
            qi = q[k, i]
            dq[k, i] = _wt_bounded_slope(_wt_minmod3(s * (q[k, ip] - q[k, im]), q[k, ip] - qi,
                                                      qi - q[k, im]), qi)
        end
    end
    return dq
end

function _wt_plm_z!(dq::AbstractMatrix, q::AbstractMatrix, g::WTGrid, recon::Symbol)
    nz, nx = g.nz, g.nx
    if recon === :upwind
        fill!(dq, 0.0)
        return dq
    end
    az = g.az; per = az.periodic
    @inbounds for i in 1:nx
        for k in 1:nz
            if !per && (k == 1 || k == nz)
                dq[k, i] = 0.0
                continue
            end
            km = k == 1 ? nz : k - 1
            kp = k == nz ? 1 : k + 1
            dzm = k == 1 ? (az.xc[k] - az.xc[nz] + az.L) : (az.xc[k] - az.xc[km])
            dzp = k == nz ? (az.xc[1] + az.L - az.xc[k]) : (az.xc[kp] - az.xc[k])
            s = 0.5 * az.h[k] / (dzm + dzp)
            qk = q[k, i]
            dq[k, i] = _wt_bounded_slope(_wt_minmod3(s * (q[kp, i] - q[km, i]), q[kp, i] - qk,
                                                      qk - q[km, i]), qk)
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

using LinearAlgebra: pinv, nullspace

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
"""
function _wt_dg_line!(F, Fe, q, G, nc::Int, per::Bool)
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

"""
    _wt_dg_lead!(work, fam, U, dt)

DG-P2 ledger of a family's lead moment with the a posteriori FV fallback. On entry
`work.Fx/Fz[lead]` hold the FV (PLM) advective ledger and `work.Fs[lead]` its sedimentation; on
exit `Fx/Fz[lead]` hold the blended advective ledger. `work.theta[lead]` is the per-cell flag.
"""
function _wt_dg_lead!(work::WTWork, fam::WTFamily, U, dt::Float64)
    g = work.grid
    nz, nx = g.nz, g.nx
    ncx = nx ÷ 3; ncz = nz ÷ 3
    lead = fam.moments[1]
    ql = work.q[lead]; ul = U[lead]
    FxL = work.FxL[lead]; FzL = work.FzL[lead]
    FxH = work.Fx[lead]; FzH = work.Fz[lead]
    Fs = work.Fs[lead]
    th = work.theta[lead]
    copyto!(FxL, FxH); copyto!(FzL, FzH)
    Fex = work.Fex[lead]; Fez = work.Fez[lead]
    # the DG ledgers
    @inbounds for k in 1:nz
        _wt_dg_line!(view(FxH, k, :), view(Fex, k, :), view(ql, k, :), view(work.Gx, k, :),
                     ncx, g.ax.periodic)
    end
    @inbounds for i in 1:nx
        _wt_dg_line!(view(FzH, :, i), view(Fez, :, i), view(ql, :, i), view(work.Gz, :, i),
                     ncz, g.az.periodic)
    end
    # Zhang-Shu or unlimited: the DG ledger as it is (the scaling, if any, acts on the stage
    # result in `_wt_family_stage!`)
    if work.dg_limiter === :zhangshu || work.dg_limiter === :none
        fill!(th, 1.0)
        work.dg_cells[lead] += length(th)
        return nothing
    end
    # a priori: the smoothness indicator on every line of every cell (`:mood`; `:mood_outflow`
    # keeps the a posteriori outflow test only)
    work.dg_limiter === :mood_outflow && fill!(th, 1.0)
    work.dg_limiter === :mood && @inbounds for ci in 1:ncx, cj in 1:ncz
        i0 = 3 * (ci - 1); k0 = 3 * (cj - 1)
        bad = false
        for d in 1:3
            bad |= _wt_dg_troubled(ql[k0+d, i0+1], ql[k0+d, i0+2], ql[k0+d, i0+3])
            bad |= _wt_dg_troubled(ql[k0+1, i0+d], ql[k0+2, i0+d], ql[k0+3, i0+d])
        end
        th[cj, ci] = bad ? 0.0 : 1.0
    end
    # a posteriori: no sub-cell may lose more than it holds in the stage -- as an outflow
    # FRACTION of its content, the lead's advection plus the FASTEST sedimentation of any moment
    # of the family (a non-lead moment loses the lead's advective fraction plus its own fall).
    # A lead hole (not a normal positive number) with any outflow at all goes to the fallback.
    vx = g.ax.v; hz = g.az.h
    tiny = floatmin(Float64)
    for iter in 1:(ncx * ncz + 1)
        changed = false
        @inbounds for ci in 1:ncx, cj in 1:ncz
            th[cj, ci] == 0.0 && continue
            i0 = 3 * (ci - 1); k0 = 3 * (cj - 1)
            bad = false
            for di in 1:3, dk in 1:3
                i = i0 + di; k = k0 + dk
                fxl = _wt_blend_x(FxL, FxH, th, k, i, cj, ci, ncx, g.ax.periodic, di == 1)
                fxr = _wt_blend_x(FxL, FxH, th, k, i + 1, cj, ci, ncx, g.ax.periodic, false, di == 3)
                fzb = _wt_blend_z(FzL, FzH, th, k, i, cj, ci, ncz, g.az.periodic, dk == 1)
                fzt = _wt_blend_z(FzL, FzH, th, k + 1, i, cj, ci, ncz, g.az.periodic, false, dk == 3)
                adv = (max(fxr, 0.0) + max(-fxl, 0.0)) / vx[i] +
                      (max(fzt, 0.0) + max(-fzb, 0.0)) / hz[k]
                u = ul[k, i]
                if u < tiny
                    if adv + Fs[k, i] > 0.0
                        bad = true
                        break
                    end
                    continue
                end
                sfr = Fs[k, i] / (hz[k] * u)
                for mi in 2:length(fam.moments)
                    mm = fam.moments[mi]
                    um = U[mm][k, i]
                    um >= tiny && (sfr = max(sfr, work.Fs[mm][k, i] / (hz[k] * um)))
                end
                if dt * (adv / u + sfr) > 1.0
                    bad = true
                    break
                end
            end
            if bad
                th[cj, ci] = 0.0
                changed = true
            end
        end
        changed || break
    end
    # the blended ledger
    @inbounds for i in 1:(nx+1), k in 1:nz
        ci = min((i - 1) ÷ 3 + 1, ncx); cj = (k - 1) ÷ 3 + 1
        FxH[k, i] = _wt_blend_x(FxL, FxH, th, k, i, cj, ci, ncx, g.ax.periodic,
                                mod1(i, 3) == 1 && i <= nx, i == nx + 1)
    end
    @inbounds for i in 1:nx, k in 1:(nz+1)
        ci = (i - 1) ÷ 3 + 1; cj = min((k - 1) ÷ 3 + 1, ncz)
        FzH[k, i] = _wt_blend_z(FzL, FzH, th, k, i, cj, ci, ncz, g.az.periodic,
                                mod1(k, 3) == 1 && k <= nz, k == nz + 1)
    end
    nfb = 0
    mp = work.dg_map[lead]
    @inbounds for j in eachindex(th)
        th[j] == 0.0 && (nfb += 1; mp[j] += 1.0)
    end
    work.dg_fallback[lead] += nfb
    work.dg_cells[lead] += length(th)
    return nothing
end

# The blended x flux at face `f` of row `k`, seen from cell (cj, ci). An element face (the
# cell's left face when `left`, its right face when `right`) takes the smaller of the two cells'
# flags; an interior sub-face takes the cell's own.
@inline function _wt_blend_x(FL, FH, th, k, f, cj, ci, nc, per, left::Bool, right::Bool = false)
    t = th[cj, ci]
    if left
        cn = ci == 1 ? (per ? nc : 0) : ci - 1
        t = cn == 0 ? t : min(t, th[cj, cn])
    elseif right
        cn = ci == nc ? (per ? 1 : 0) : ci + 1
        t = cn == 0 ? t : min(t, th[cj, cn])
    end
    fl = FL[k, f]
    return fl + t * (FH[k, f] - fl)
end

@inline function _wt_blend_z(FL, FH, th, f, i, cj, ci, nc, per, bottom::Bool, top::Bool = false)
    t = th[cj, ci]
    if bottom
        cn = cj == 1 ? (per ? nc : 0) : cj - 1
        t = cn == 0 ? t : min(t, th[cn, ci])
    elseif top
        cn = cj == nc ? (per ? 1 : 0) : cj + 1
        t = cn == 0 ? t : min(t, th[cn, ci])
    end
    fl = FL[f, i]
    return fl + t * (FH[f, i] - fl)
end

"""
    wt_stage_fluxes!(work, U, rhod, W)

The face fluxes of one stage for every moment: `work.Fx[m]` (advective, x), `work.Fz[m]` (net
upward: advective minus sedimentation, z) and `work.Fs[m]` (the downward sedimentation flux
alone), from the moment densities `U[m]` at the stage dry density `rhod`. `W[m]` is the fall
speed (≥ 0, downward) of moment `m`, or `nothing` for a non-sedimenting moment.

This is the whole flux interface: any scheme that fills these three ledgers can replace it.
"""
function _wt_family_fluxes!(work::WTWork, fam::WTFamily, U, rhod::AbstractMatrix, W;
                           dt::Float64 = 0.0)
    g = work.grid
    nz, nx = g.nz, g.nx
    recon = work.reconstruction
    perx = g.ax.periodic; perz = g.az.periodic
    Gx = work.Gx; Gz = work.Gz
    # mixing ratios; the LEAD's reconstruction (every non-lead flux is built from the lead's)
    for m in fam.moments
        q = work.q[m]; u = U[m]
        @inbounds for i in 1:nx, k in 1:nz
            q[k, i] = u[k, i] / rhod[k, i]
        end
    end
    let m = fam.moments[1]
        _wt_plm_x!(work.dqx[m], work.q[m], g, recon)
        _wt_plm_z!(work.dqz[m], work.q[m], g, recon)
    end
    begin
        lead = fam.moments[1]
        ql = work.q[lead]; dxl = work.dqx[lead]; dzl = work.dqz[lead]
        Fxl = work.Fx[lead]; Fzl = work.Fz[lead]
        ul = U[lead]
        # x faces, lead moment
        @inbounds for f in 1:(nx+1)
            if !perx && (f == 1 || f == nx + 1)
                for k in 1:nz
                    Fxl[k, f] = 0.0
                end
                continue
            end
            il = f == 1 ? nx : f - 1
            ir = f == nx + 1 ? 1 : f
            for k in 1:nz
                G = Gx[k, f]
                Fxl[k, f] = G >= 0.0 ? G * _wt_face(ql[k, il], dxl[k, il]) :
                                       G * _wt_face(ql[k, ir], -dxl[k, ir])
            end
        end
        # z faces, lead moment (advective part)
        @inbounds for i in 1:nx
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
        # DG-P2 with the a posteriori FV fallback replaces the lead's advective ledger; its
        # positivity check needs the sedimentation outflow, so that is formed first.
        if recon === :dg
            _wt_sed_fluxes!(work, fam, rhod, W)
            _wt_dg_lead!(work, fam, U, dt)
        end
        # the other moments share the lead's flux through the upwind ratio (the donor is the
        # cell the lead's flux leaves: the same as the mass flux's upwind cell under FV)
        dgr = recon === :dg
        if work.ratio_recon === :limited && length(fam.moments) > 1
            recon === :dg || _wt_sed_fluxes!(work, fam, rhod, W)
            _wt_ratio_fluxes!(work, fam, U, dt, dgr)
        end
        for mi in 2:length(fam.moments)
            work.ratio_recon === :limited && break
            m = fam.moments[mi]
            Fxm = work.Fx[m]; Fzm = work.Fz[m]; um = U[m]
            @inbounds for f in 1:(nx+1)
                if !perx && (f == 1 || f == nx + 1)
                    for k in 1:nz
                        Fxm[k, f] = 0.0
                    end
                    continue
                end
                il = f == 1 ? nx : f - 1
                ir = f == nx + 1 ? 1 : f
                for k in 1:nz
                    G = Gx[k, f]
                    fwd = dgr ? Fxl[k, f] >= 0.0 : G >= 0.0
                    iu = fwd ? il : ir
                    Fxm[k, f] = _wt_shared_flux(Fxl[k, f], ul[k, iu], um[k, iu])
                end
            end
            @inbounds for i in 1:nx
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
    (recon === :dg || (work.ratio_recon === :limited && length(fam.moments) > 1)) ||
        _wt_sed_fluxes!(work, fam, rhod, W)
    for m in fam.moments
        W[m] === nothing && continue
        Fs = work.Fs[m]; Fz = work.Fz[m]
        @inbounds for i in 1:nx, f in 1:nz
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
normal positive number, or whose moment is ≤ 0, sends nothing (the hole rule).
"""
function _wt_ratio_fluxes!(work::WTWork, fam::WTFamily, U, dt::Float64, dgr::Bool)
    g = work.grid
    nz, nx = g.nz, g.nx
    perx = g.ax.periodic; perz = g.az.periodic
    vx = g.ax.v; hz = g.az.h; xc = g.ax.xc; zc = g.az.xc; xf = g.ax.xf; zf = g.az.xf
    Gx = work.Gx; Gz = work.Gz
    lead = fam.moments[1]
    ul = U[lead]; Fxl = work.Fx[lead]; Fzl = work.Fz[lead]
    tiny = floatmin(Float64)
    ok(k, i) = ul[k, i] >= tiny
    @inline mm(a, b) = (a > 0.0 && b > 0.0) ? min(a, b) : (a < 0.0 && b < 0.0) ? max(a, b) : 0.0
    for mi in 2:length(fam.moments)
        m = fam.moments[mi]
        r = work.rr[m]; sx = work.rsx[m]; sz = work.rsz[m]; lam = work.rlam[m]
        um = U[m]; Fxm = work.Fx[m]; Fzm = work.Fz[m]; Fs = work.Fs[m]
        # cell ratios (a lead hole has none: NaN keeps it out of every slope and bound)
        @inbounds for i in 1:nx, k in 1:nz
            r[k, i] = ok(k, i) ? max(um[k, i], 0.0) / ul[k, i] : NaN
        end
        # minmod slopes of the ratio in x and z (zero at a hole neighbour and at a wall)
        @inbounds for i in 1:nx, k in 1:nz
            rc = r[k, i]
            if isnan(rc)
                sx[k, i] = 0.0; sz[k, i] = 0.0
                continue
            end
            if !perx && (i == 1 || i == nx)
                sx[k, i] = 0.0
            else
                im = i == 1 ? nx : i - 1; ip = i == nx ? 1 : i + 1
                dm_ = i == 1 ? (xc[i] - xc[nx] + g.ax.L) : (xc[i] - xc[im])
                dp_ = i == nx ? (xc[1] + g.ax.L - xc[i]) : (xc[ip] - xc[i])
                a = r[k, im]; b = r[k, ip]
                sx[k, i] = (isnan(a) || isnan(b)) ? 0.0 : mm((rc - a) / dm_, (b - rc) / dp_)
            end
            if !perz && (k == 1 || k == nz)
                sz[k, i] = 0.0
            else
                km = k == 1 ? nz : k - 1; kp = k == nz ? 1 : k + 1
                dm_ = k == 1 ? (zc[k] - zc[nz] + g.az.L) : (zc[k] - zc[km])
                dp_ = k == nz ? (zc[1] + g.az.L - zc[k]) : (zc[kp] - zc[k])
                a = r[km, i]; b = r[kp, i]
                sz[k, i] = (isnan(a) || isnan(b)) ? 0.0 : mm((rc - a) / dm_, (b - rc) / dp_)
            end
        end
        # candidate face ratios into the flux arrays (as r_f, converted to fluxes below), and the
        # donor's outflow sums: A (lead) and D (deviation) in content units
        # pass 1: candidate face ratios, x
        @inbounds for f in 1:(nx+1)
            if !perx && (f == 1 || f == nx + 1)
                for k in 1:nz
                    Fxm[k, f] = 0.0
                end
                continue
            end
            il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
            for k in 1:nz
                Fq = Fxl[k, f]
                fwd = dgr ? Fq >= 0.0 : Gx[k, f] >= 0.0
                iu = fwd ? il : ir; id = fwd ? ir : il
                rc = r[k, iu]
                if isnan(rc) || um[k, iu] <= 0.0
                    Fxm[k, f] = NaN                # hole donor: sends nothing
                    continue
                end
                dx = xf[f] - xc[iu]
                (perx && fwd && f == 1) && (dx = xf[f] + g.ax.L - xc[iu])
                (perx && !fwd && f == nx + 1) && (dx = xf[f] - g.ax.L - xc[iu])
                rf = rc + sx[k, iu] * dx
                rd = r[k, id]
                rf = isnan(rd) ? rc : clamp(rf, min(rc, rd), max(rc, rd))
                Fxm[k, f] = rf
            end
        end
        # pass 1: candidate face ratios, z
        @inbounds for i in 1:nx, f in 1:(nz+1)
            if !perz && (f == 1 || f == nz + 1)
                Fzm[f, i] = 0.0
                continue
            end
            kl = f == 1 ? nz : f - 1; kr = f == nz + 1 ? 1 : f
            Fq = Fzl[f, i]
            fwd = dgr ? Fq >= 0.0 : Gz[f, i] >= 0.0
            ku = fwd ? kl : kr; kd = fwd ? kr : kl
            rc = r[ku, i]
            if isnan(rc) || um[ku, i] <= 0.0
                Fzm[f, i] = NaN
                continue
            end
            dz = zf[f] - zc[ku]
            (perz && fwd && f == 1) && (dz = zf[f] + g.az.L - zc[ku])
            (perz && !fwd && f == nz + 1) && (dz = zf[f] - g.az.L - zc[ku])
            rf = rc + sz[ku, i] * dz
            rd = r[kd, i]
            rf = isnan(rd) ? rc : clamp(rf, min(rc, rd), max(rc, rd))
            Fzm[f, i] = rf
        end
        # pass 2: per donor, λ from its outflow sums and its neighbourhood bounds
        @inbounds for i in 1:nx, k in 1:nz
            rc = r[k, i]
            (isnan(rc) || um[k, i] <= 0.0) && (lam[k, i] = 0.0; continue)
            A = 0.0; D = 0.0
            # x faces: left face i (outflow when the lead flux leaves leftward), right face i+1
            if perx || i > 1
                Fq = Fxl[k, i]
                if (dgr ? Fq < 0.0 : Gx[k, i] < 0.0)
                    a = -dt * Fq / vx[i]; A += a; D += (Fxm[k, i] - rc) * a
                end
            end
            if perx || i < nx
                Fq = Fxl[k, i+1]
                if (dgr ? Fq >= 0.0 : Gx[k, i+1] >= 0.0)
                    a = dt * Fq / vx[i]; A += a; D += (Fxm[k, i+1] - rc) * a
                end
            end
            if perz || k > 1
                Fq = Fzl[k, i]
                if (dgr ? Fq < 0.0 : Gz[k, i] < 0.0)
                    a = -dt * Fq / hz[k]; A += a; D += (Fzm[k, i] - rc) * a
                end
            end
            if perz || k < nz
                Fq = Fzl[k+1, i]
                if (dgr ? Fq >= 0.0 : Gz[k+1, i] >= 0.0)
                    a = dt * Fq / hz[k]; A += a; D += (Fzm[k+1, i] - rc) * a
                end
            end
            # neighbourhood bounds (itself and its face neighbours with a ratio)
            lo = rc; hi = rc
            for (kk, ii) in ((k, i == 1 ? (perx ? nx : 0) : i - 1), (k, i == nx ? (perx ? 1 : 0) : i + 1),
                             (k == 1 ? (perz ? nz : 0) : k - 1, i), (k == nz ? (perz ? 1 : 0) : k + 1, i))
                (kk == 0 || ii == 0) && continue
                v = r[kk, ii]
                isnan(v) && continue
                lo = min(lo, v); hi = max(hi, v)
            end
            u = ul[k, i]; uM = um[k, i]
            s_m = dt * Fs[k, i] / (hz[k] * uM)
            λ = 1.0
            if D > 0.0
                λ = min(λ, (rc - lo) * (u - A) / D, rc * (u * (1.0 - s_m) - A) / D)
            elseif D < 0.0
                λ = min(λ, (rc - hi) * (u - A) / D)
            end
            lam[k, i] = max(λ, 0.0)
        end
        # pass 3: the fluxes, F_m = (r_c + λ_donor (r_f − r_c)) F_q
        @inbounds for f in 1:(nx+1), k in 1:nz
            rf = Fxm[k, f]
            (isnan(rf) || (!perx && (f == 1 || f == nx + 1))) && (Fxm[k, f] = 0.0; continue)
            il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
            Fq = Fxl[k, f]
            iu = (dgr ? Fq >= 0.0 : Gx[k, f] >= 0.0) ? il : ir
            rc = r[k, iu]
            Fxm[k, f] = (rc + lam[k, iu] * (rf - rc)) * Fq
        end
        @inbounds for i in 1:nx, f in 1:(nz+1)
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

function _wt_sed_fluxes!(work::WTWork, fam::WTFamily, rhod::AbstractMatrix, W)
    g = work.grid
    nz, nx = g.nz, g.nx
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
        @inbounds for i in 1:nx
            for f in 1:nz
                k = f                       # the cell above face f
                if m != lead
                    fq = ql[k, i] >= floatmin(Float64) ? _wt_face(ql[k, i], -dzl[k, i]) / ql[k, i] : 0.0
                    Fs[f, i] = Wm[k, i] * rhod[k, i] * (qm[k, i] > 0.0 ? qm[k, i] * fq : 0.0)
                else
                    Fs[f, i] = Wm[k, i] * rhod[k, i] * _wt_face(qm[k, i], -dzl[k, i])
                end
            end
            Fs[nz+1, i] = 0.0
        end
    end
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
                           stage::Int, dt::Float64)
    g = work.grid
    nz, nx = g.nz, g.nx
    _wt_family_fluxes!(work, fam, Uin, rhod, W; dt)
    for m in fam.moments
        wt_divergence!(work.R[m], work.Fx[m], work.Fz[m], g)
        u1 = work.u1[m]; u0 = work.u0[m]; R = work.R[m]; u = U[m]
        Fsed = work.Fsed[m]; Fs = work.Fs[m]
        if stage == 1
            @inbounds for i in 1:nx, k in 1:nz
                u1[k, i] = u[k, i] + dt * R[k, i]
            end
            @inbounds for i in 1:nx, f in 1:(nz+1)
                Fsed[f, i] = Fs[f, i] / 6
            end
        elseif stage == 2
            @inbounds for i in 1:nx, k in 1:nz
                u1[k, i] = 0.75 * u0[k, i] + 0.25 * (u1[k, i] + dt * R[k, i])
            end
            @inbounds for i in 1:nx, f in 1:(nz+1)
                Fsed[f, i] += Fs[f, i] / 6
            end
        else
            @inbounds for i in 1:nx, k in 1:nz
                u[k, i] = u0[k, i] / 3 + (2 / 3) * (u1[k, i] + dt * R[k, i])
            end
            @inbounds for i in 1:nx, f in 1:(nz+1)
                Fsed[f, i] += (2 / 3) * Fs[f, i]
            end
        end
        # the next stage's input (stages 1, 2) and the step's result (stage 3)
        if work.reconstruction === :dg && work.dg_limiter === :zhangshu
            work.dg_fallback[m] += _wt_zs_limit!(stage == 3 ? u : u1, g, work.dg_map[m])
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
Returns the number of elements scaled.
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

function _wt_stage_all!(work::WTWork, Uin, rhod, W, U, stage::Int, dt::Float64, threaded::Bool)
    # FV (:plm, :upwind): the grid-parallel stage, bitwise the same at any thread count
    work.reconstruction === :dg || return _wt_stage_grid!(work, Uin, rhod, W, U, stage, dt, threaded)
    # DG: by family (the a posteriori fallback sweep `_wt_dg_lead!` updates its flags in place
    # in cell order, so splitting it over the grid would change which cells fall back)
    fams = work.families
    if threaded
        Threads.@threads :static for f in eachindex(fams)
            _wt_family_stage!(work, fams[f], Uin, rhod, W, U, stage, dt)
        end
    else
        for f in eachindex(fams)
            _wt_family_stage!(work, fams[f], Uin, rhod, W, U, stage, dt)
        end
    end
    return nothing
end

# ── The grid-parallel FV stage ────────────────────────────────────────────────────────────
#
# The same arithmetic as `_wt_family_stage!` (every element is formed by the identical
# expression from the identical inputs), reorganized into six phases over GRID COLUMNS (or the
# x-face columns 1:nx+1) for all families at once, each phase reading only what the previous
# phases finished. Each phase is split into one contiguous column range per thread; a column
# (face column) is written by exactly one thread and no phase sums across columns, so the
# result is BITWISE the serial one at any thread count. The phases:
#
#   1. columns  q = ρ_m/ρ_d of every moment; the cell ratios r of the non-lead moments
#   2. columns  the lead's PLM slopes (x needs q of the neighbour columns: phase 1);
#               every moment's sedimentation flux (column-local); the ratio slopes (r: phase 1)
#   3. faces    the lead's x-face flux at face f and z-face fluxes of column f; the non-lead
#               moments' candidate face ratios (:limited) or their final fluxes (:upwind)
#   4. columns  :limited — each donor's limiter factor λ (its two x faces: phase 3)
#   5. faces    :limited — the final non-lead fluxes (the donor's λ: phase 4); then every
#               sedimenting moment's net vertical flux F_z − F_s of column f
#   6. columns  the divergence and the Shu-Osher stage update; the sedimentation ledger

@inline _wt_chunk(c::Int, nt::Int, n::Int) = (div((c - 1) * n, nt) + 1, div(c * n, nt))

# Run `f(work, lo, hi, args...)` over 1:n, split into one contiguous range per thread.
function _wt_par!(f::F, work::WTWork, n::Int, threaded::Bool, args...) where {F}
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

function _wt_stage_grid!(work::WTWork, Uin, rhod, W, U, stage::Int, dt::Float64, threaded::Bool)
    nx = work.grid.nx
    _wt_par!(_wt_ph_q!, work, nx, threaded, Uin, rhod)
    _wt_par!(_wt_ph_slopes!, work, nx, threaded, rhod, W)
    _wt_par!(_wt_ph_faces!, work, nx + 1, threaded, Uin)
    work.ratio_recon === :limited && _wt_par!(_wt_ph_lambda!, work, nx, threaded, Uin, dt)
    _wt_par!(_wt_ph_final!, work, nx + 1, threaded, W)
    _wt_par!(_wt_ph_update!, work, nx, threaded, U, stage, dt)
    return nothing
end

@inline _wt_limited(work::WTWork, fam::WTFamily) =
    work.ratio_recon === :limited && length(fam.moments) > 1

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

# phase 2
function _wt_ph_slopes!(work::WTWork, i1::Int, i2::Int, rhod, W)
    g = work.grid
    nz, nx = g.nz, g.nx
    recon = work.reconstruction
    ax = g.ax; az = g.az; perx = ax.periodic; perz = az.periodic
    xc = ax.xc; zc = az.xc
    tiny = floatmin(Float64)
    @inline mm(a, b) = (a > 0.0 && b > 0.0) ? min(a, b) : (a < 0.0 && b < 0.0) ? max(a, b) : 0.0
    for fam in work.families
        lead = fam.moments[1]
        q = work.q[lead]; dqx = work.dqx[lead]; dqz = work.dqz[lead]
        # the lead's limited PLM half-increments (`_wt_plm_x!`, `_wt_plm_z!`, column by column)
        @inbounds for i in i1:i2
            if recon === :upwind || (!perx && (i == 1 || i == nx))
                for k in 1:nz
                    dqx[k, i] = 0.0
                end
            else
                im = i == 1 ? nx : i - 1
                ip = i == nx ? 1 : i + 1
                dxm = i == 1 ? (xc[i] - xc[nx] + ax.L) : (xc[i] - xc[im])
                dxp = i == nx ? (xc[1] + ax.L - xc[i]) : (xc[ip] - xc[i])
                s = 0.5 * ax.h[i] / (dxm + dxp)
                for k in 1:nz
                    qi = q[k, i]
                    dqx[k, i] = _wt_bounded_slope(_wt_minmod3(s * (q[k, ip] - q[k, im]), q[k, ip] - qi,
                                                              qi - q[k, im]), qi)
                end
            end
            for k in 1:nz
                if recon === :upwind || (!perz && (k == 1 || k == nz))
                    dqz[k, i] = 0.0
                    continue
                end
                km = k == 1 ? nz : k - 1
                kp = k == nz ? 1 : k + 1
                dzm = k == 1 ? (zc[k] - zc[nz] + az.L) : (zc[k] - zc[km])
                dzp = k == nz ? (zc[1] + az.L - zc[k]) : (zc[kp] - zc[k])
                s = 0.5 * az.h[k] / (dzm + dzp)
                qk = q[k, i]
                dqz[k, i] = _wt_bounded_slope(_wt_minmod3(s * (q[kp, i] - q[km, i]), q[kp, i] - qk,
                                                          qk - q[km, i]), qk)
            end
        end
        # sedimentation fluxes of every moment (`_wt_sed_fluxes!`, column by column)
        for m in fam.moments
            Fs = work.Fs[m]; Wm = W[m]
            if Wm === nothing
                @inbounds for i in i1:i2, f in 1:(nz+1)
                    Fs[f, i] = 0.0
                end
                continue
            end
            qm = work.q[m]
            @inbounds for i in i1:i2
                for f in 1:nz
                    k = f
                    if m != lead
                        fq = q[k, i] >= tiny ? _wt_face(q[k, i], -dqz[k, i]) / q[k, i] : 0.0
                        Fs[f, i] = Wm[k, i] * rhod[k, i] * (qm[k, i] > 0.0 ? qm[k, i] * fq : 0.0)
                    else
                        Fs[f, i] = Wm[k, i] * rhod[k, i] * _wt_face(qm[k, i], -dqz[k, i])
                    end
                end
                Fs[nz+1, i] = 0.0
            end
        end
        # the non-lead moments' ratio slopes (`_wt_ratio_fluxes!`)
        _wt_limited(work, fam) || continue
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            r = work.rr[m]; sx = work.rsx[m]; sz = work.rsz[m]
            @inbounds for i in i1:i2, k in 1:nz
                rc = r[k, i]
                if isnan(rc)
                    sx[k, i] = 0.0; sz[k, i] = 0.0
                    continue
                end
                if !perx && (i == 1 || i == nx)
                    sx[k, i] = 0.0
                else
                    im = i == 1 ? nx : i - 1; ip = i == nx ? 1 : i + 1
                    dm_ = i == 1 ? (xc[i] - xc[nx] + ax.L) : (xc[i] - xc[im])
                    dp_ = i == nx ? (xc[1] + ax.L - xc[i]) : (xc[ip] - xc[i])
                    a = r[k, im]; b = r[k, ip]
                    sx[k, i] = (isnan(a) || isnan(b)) ? 0.0 : mm((rc - a) / dm_, (b - rc) / dp_)
                end
                if !perz && (k == 1 || k == nz)
                    sz[k, i] = 0.0
                else
                    km = k == 1 ? nz : k - 1; kp = k == nz ? 1 : k + 1
                    dm_ = k == 1 ? (zc[k] - zc[nz] + az.L) : (zc[k] - zc[km])
                    dp_ = k == nz ? (zc[1] + az.L - zc[k]) : (zc[kp] - zc[k])
                    a = r[km, i]; b = r[kp, i]
                    sz[k, i] = (isnan(a) || isnan(b)) ? 0.0 : mm((rc - a) / dm_, (b - rc) / dp_)
                end
            end
        end
    end
    return nothing
end

# phase 3: x faces f1:f2 (and the z faces of the columns f ≤ nx among them)
function _wt_ph_faces!(work::WTWork, f1::Int, f2::Int, Uin)
    g = work.grid
    nz, nx = g.nz, g.nx
    perx = g.ax.periodic; perz = g.az.periodic
    xf = g.ax.xf; xc = g.ax.xc; zf = g.az.xf; zc = g.az.xc
    Gx = work.Gx; Gz = work.Gz
    for fam in work.families
        lead = fam.moments[1]
        ql = work.q[lead]; dxl = work.dqx[lead]; dzl = work.dqz[lead]
        Fxl = work.Fx[lead]; Fzl = work.Fz[lead]; ul = Uin[lead]
        lim = _wt_limited(work, fam)
        @inbounds for f in f1:f2
            # the lead's x face f
            if !perx && (f == 1 || f == nx + 1)
                for k in 1:nz
                    Fxl[k, f] = 0.0
                end
            else
                il = f == 1 ? nx : f - 1
                ir = f == nx + 1 ? 1 : f
                for k in 1:nz
                    G = Gx[k, f]
                    Fxl[k, f] = G >= 0.0 ? G * _wt_face(ql[k, il], dxl[k, il]) :
                                           G * _wt_face(ql[k, ir], -dxl[k, ir])
                end
            end
            # the lead's z faces of column i = f
            i = f
            if i <= nx
                for fz in 1:(nz+1)
                    if !perz && (fz == 1 || fz == nz + 1)
                        Fzl[fz, i] = 0.0
                        continue
                    end
                    kl = fz == 1 ? nz : fz - 1
                    kr = fz == nz + 1 ? 1 : fz
                    G = Gz[fz, i]
                    Fzl[fz, i] = G >= 0.0 ? G * _wt_face(ql[kl, i], dzl[kl, i]) :
                                            G * _wt_face(ql[kr, i], -dzl[kr, i])
                end
            end
            # the non-lead moments
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                Fxm = work.Fx[m]; Fzm = work.Fz[m]; um = Uin[m]
                if lim
                    r = work.rr[m]; sx = work.rsx[m]; sz = work.rsz[m]
                    # candidate face ratio at x face f
                    if !perx && (f == 1 || f == nx + 1)
                        for k in 1:nz
                            Fxm[k, f] = 0.0
                        end
                    else
                        il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
                        for k in 1:nz
                            fwd = Gx[k, f] >= 0.0
                            iu = fwd ? il : ir; id = fwd ? ir : il
                            rc = r[k, iu]
                            if isnan(rc) || um[k, iu] <= 0.0
                                Fxm[k, f] = NaN
                                continue
                            end
                            dx = xf[f] - xc[iu]
                            (perx && fwd && f == 1) && (dx = xf[f] + g.ax.L - xc[iu])
                            (perx && !fwd && f == nx + 1) && (dx = xf[f] - g.ax.L - xc[iu])
                            rf = rc + sx[k, iu] * dx
                            rd = r[k, id]
                            rf = isnan(rd) ? rc : clamp(rf, min(rc, rd), max(rc, rd))
                            Fxm[k, f] = rf
                        end
                    end
                    # candidate face ratios at the z faces of column i
                    if i <= nx
                        for fz in 1:(nz+1)
                            if !perz && (fz == 1 || fz == nz + 1)
                                Fzm[fz, i] = 0.0
                                continue
                            end
                            kl = fz == 1 ? nz : fz - 1; kr = fz == nz + 1 ? 1 : fz
                            fwd = Gz[fz, i] >= 0.0
                            ku = fwd ? kl : kr; kd = fwd ? kr : kl
                            rc = r[ku, i]
                            if isnan(rc) || um[ku, i] <= 0.0
                                Fzm[fz, i] = NaN
                                continue
                            end
                            dz = zf[fz] - zc[ku]
                            (perz && fwd && fz == 1) && (dz = zf[fz] + g.az.L - zc[ku])
                            (perz && !fwd && fz == nz + 1) && (dz = zf[fz] - g.az.L - zc[ku])
                            rf = rc + sz[ku, i] * dz
                            rd = r[kd, i]
                            rf = isnan(rd) ? rc : clamp(rf, min(rc, rd), max(rc, rd))
                            Fzm[fz, i] = rf
                        end
                    end
                else
                    # :upwind: the donor's ratio times the lead's flux, final
                    if !perx && (f == 1 || f == nx + 1)
                        for k in 1:nz
                            Fxm[k, f] = 0.0
                        end
                    else
                        il = f == 1 ? nx : f - 1
                        ir = f == nx + 1 ? 1 : f
                        for k in 1:nz
                            iu = Gx[k, f] >= 0.0 ? il : ir
                            Fxm[k, f] = _wt_shared_flux(Fxl[k, f], ul[k, iu], um[k, iu])
                        end
                    end
                    if i <= nx
                        for fz in 1:(nz+1)
                            if !perz && (fz == 1 || fz == nz + 1)
                                Fzm[fz, i] = 0.0
                                continue
                            end
                            kl = fz == 1 ? nz : fz - 1
                            kr = fz == nz + 1 ? 1 : fz
                            ku = Gz[fz, i] >= 0.0 ? kl : kr
                            Fzm[fz, i] = _wt_shared_flux(Fzl[fz, i], ul[ku, i], um[ku, i])
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# phase 4 (:limited): each donor's limiter factor λ, per non-lead moment
function _wt_ph_lambda!(work::WTWork, i1::Int, i2::Int, Uin, dt::Float64)
    g = work.grid
    nz, nx = g.nz, g.nx
    perx = g.ax.periodic; perz = g.az.periodic
    vx = g.ax.v; hz = g.az.h
    Gx = work.Gx; Gz = work.Gz
    for fam in work.families
        _wt_limited(work, fam) || continue
        lead = fam.moments[1]
        ul = Uin[lead]; Fxl = work.Fx[lead]; Fzl = work.Fz[lead]
        for mi in 2:length(fam.moments)
            m = fam.moments[mi]
            um = Uin[m]; Fxm = work.Fx[m]; Fzm = work.Fz[m]; Fs = work.Fs[m]
            r = work.rr[m]; lam = work.rlam[m]
            @inbounds for i in i1:i2, k in 1:nz
                rc = r[k, i]
                (isnan(rc) || um[k, i] <= 0.0) && (lam[k, i] = 0.0; continue)
                A = 0.0; D = 0.0
                if perx || i > 1
                    Fq = Fxl[k, i]
                    if Gx[k, i] < 0.0
                        a = -dt * Fq / vx[i]; A += a; D += (Fxm[k, i] - rc) * a
                    end
                end
                if perx || i < nx
                    Fq = Fxl[k, i+1]
                    if Gx[k, i+1] >= 0.0
                        a = dt * Fq / vx[i]; A += a; D += (Fxm[k, i+1] - rc) * a
                    end
                end
                if perz || k > 1
                    Fq = Fzl[k, i]
                    if Gz[k, i] < 0.0
                        a = -dt * Fq / hz[k]; A += a; D += (Fzm[k, i] - rc) * a
                    end
                end
                if perz || k < nz
                    Fq = Fzl[k+1, i]
                    if Gz[k+1, i] >= 0.0
                        a = dt * Fq / hz[k]; A += a; D += (Fzm[k+1, i] - rc) * a
                    end
                end
                lo = rc; hi = rc
                for (kk, ii) in ((k, i == 1 ? (perx ? nx : 0) : i - 1), (k, i == nx ? (perx ? 1 : 0) : i + 1),
                                 (k == 1 ? (perz ? nz : 0) : k - 1, i), (k == nz ? (perz ? 1 : 0) : k + 1, i))
                    (kk == 0 || ii == 0) && continue
                    v = r[kk, ii]
                    isnan(v) && continue
                    lo = min(lo, v); hi = max(hi, v)
                end
                u = ul[k, i]; uM = um[k, i]
                s_m = dt * Fs[k, i] / (hz[k] * uM)
                λ = 1.0
                if D > 0.0
                    λ = min(λ, (rc - lo) * (u - A) / D, rc * (u * (1.0 - s_m) - A) / D)
                elseif D < 0.0
                    λ = min(λ, (rc - hi) * (u - A) / D)
                end
                lam[k, i] = max(λ, 0.0)
            end
        end
    end
    return nothing
end

# phase 5: the final :limited non-lead fluxes; the net vertical flux of every sedimenting moment
function _wt_ph_final!(work::WTWork, f1::Int, f2::Int, W)
    g = work.grid
    nz, nx = g.nz, g.nx
    perx = g.ax.periodic; perz = g.az.periodic
    Gx = work.Gx; Gz = work.Gz
    for fam in work.families
        lead = fam.moments[1]
        Fxl = work.Fx[lead]; Fzl = work.Fz[lead]
        if _wt_limited(work, fam)
            for mi in 2:length(fam.moments)
                m = fam.moments[mi]
                Fxm = work.Fx[m]; Fzm = work.Fz[m]
                r = work.rr[m]; lam = work.rlam[m]
                @inbounds for f in f1:f2
                    for k in 1:nz
                        rf = Fxm[k, f]
                        (isnan(rf) || (!perx && (f == 1 || f == nx + 1))) && (Fxm[k, f] = 0.0; continue)
                        il = f == 1 ? nx : f - 1; ir = f == nx + 1 ? 1 : f
                        Fq = Fxl[k, f]
                        iu = Gx[k, f] >= 0.0 ? il : ir
                        rc = r[k, iu]
                        Fxm[k, f] = (rc + lam[k, iu] * (rf - rc)) * Fq
                    end
                    i = f
                    i <= nx || continue
                    for fz in 1:(nz+1)
                        rf = Fzm[fz, i]
                        (isnan(rf) || (!perz && (fz == 1 || fz == nz + 1))) && (Fzm[fz, i] = 0.0; continue)
                        kl = fz == 1 ? nz : fz - 1; kr = fz == nz + 1 ? 1 : fz
                        Fq = Fzl[fz, i]
                        ku = Gz[fz, i] >= 0.0 ? kl : kr
                        rc = r[ku, i]
                        Fzm[fz, i] = (rc + lam[ku, i] * (rf - rc)) * Fq
                    end
                end
            end
        end
        for m in fam.moments
            W[m] === nothing && continue
            Fs = work.Fs[m]; Fz = work.Fz[m]
            @inbounds for i in f1:min(f2, nx), fz in 1:nz
                Fz[fz, i] -= Fs[fz, i]
            end
        end
    end
    return nothing
end

# phase 6: the divergence and the Shu-Osher stage update of every moment
function _wt_ph_update!(work::WTWork, i1::Int, i2::Int, U, stage::Int, dt::Float64)
    g = work.grid
    nz = g.nz
    vx = g.ax.v; hz = g.az.h
    for m in 1:work.nmom
        Fx = work.Fx[m]; Fz = work.Fz[m]
        u1 = work.u1[m]; u0 = work.u0[m]; R = work.R[m]; u = U[m]
        Fsed = work.Fsed[m]; Fs = work.Fs[m]
        @inbounds for i in i1:i2, k in 1:nz
            R[k, i] = -(Fx[k, i+1] - Fx[k, i]) / vx[i] - (Fz[k+1, i] - Fz[k, i]) / hz[k]
        end
        if stage == 1
            @inbounds for i in i1:i2, k in 1:nz
                u1[k, i] = u[k, i] + dt * R[k, i]
            end
            @inbounds for i in i1:i2, f in 1:(nz+1)
                Fsed[f, i] = Fs[f, i] / 6
            end
        elseif stage == 2
            @inbounds for i in i1:i2, k in 1:nz
                u1[k, i] = 0.75 * u0[k, i] + 0.25 * (u1[k, i] + dt * R[k, i])
            end
            @inbounds for i in i1:i2, f in 1:(nz+1)
                Fsed[f, i] += Fs[f, i] / 6
            end
        else
            @inbounds for i in i1:i2, k in 1:nz
                u[k, i] = u0[k, i] / 3 + (2 / 3) * (u1[k, i] + dt * R[k, i])
            end
            @inbounds for i in i1:i2, f in 1:(nz+1)
                Fsed[f, i] += (2 / 3) * Fs[f, i]
            end
        end
    end
    return nothing
end

"""
    wt_divergence!(R, Fx, Fz, grid)

`R = −∇·F` on the sub-cells from the face ledgers.
"""
function wt_divergence!(R::AbstractMatrix, Fx::AbstractMatrix, Fz::AbstractMatrix, g::WTGrid)
    vx = g.ax.v; hz = g.az.h
    @inbounds for i in 1:g.nx, k in 1:g.nz
        R[k, i] = -(Fx[k, i+1] - Fx[k, i]) / vx[i] - (Fz[k+1, i] - Fz[k, i]) / hz[k]
    end
    return R
end

"""
    wt_courant(work, W, dt) -> c

The largest forward-Euler outflow Courant number of the step, `Δt (Σ outgoing mass flux · area
/ volume)/ρ_d` plus the sedimentation `Δt W/h_z`, over all sub-cells and at the smaller of the
start and end dry densities. Positivity of every moment holds for `c ≤ 1/2`.
"""
function wt_courant(work::WTWork, W, dt::Float64; threaded::Bool = false)
    fill!(work.red_c, 0.0); fill!(work.red_bad, 0)
    _wt_par!(_wt_ph_courant!, work, work.grid.nx, threaded, W, dt)
    # the first non-positive dry density in (i, k) order: chunks are ordered in i
    for c in eachindex(work.red_bad)
        b = work.red_bad[c]
        b == 0 && continue
        k = mod1(b, work.grid.nz); i = (b - 1) ÷ work.grid.nz + 1
        rd = min(work.rhod_a[k, i], work.rhod_end[k, i])
        error("water transport: non-positive dry density $(rd) at sub-cell ($(k), $(i))")
    end
    return maximum(work.red_c)
end

function _wt_ph_courant!(work::WTWork, i1::Int, i2::Int, W, dt::Float64)
    g = work.grid
    vx = g.ax.v; hz = g.az.h
    Gx = work.Gx; Gz = work.Gz
    slot = Threads.threadid()
    c = 0.0
    @inbounds for i in i1:i2, k in 1:g.nz
        out = max(Gx[k, i+1], 0.0) / vx[i] + max(-Gx[k, i], 0.0) / vx[i] +
              max(Gz[k+1, i], 0.0) / hz[k] + max(-Gz[k, i], 0.0) / hz[k]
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

Advance the moment densities `U[m]` ((nz, nx) matrices, in place) by one step of SSP-RK3 with the
step-mean mass fluxes installed in `work` (`wt_mass_closure!` or `wt_set_fluxes!`), the
sedimentation speeds `W[m]` (or `nothing`) frozen over the step. `work.Fsed[m]` receives the
step-mean downward sedimentation flux at every z face (the RK3 weights 1/6, 1/6, 2/3), so
`Δt Σ_i v_x Fsed[m][1, i]` is exactly the mass the moment lost through the ground and the domain
total ([`wt_total`](@ref)) changes by exactly that.

Errors (does not clip, does not cap) if the outflow Courant number exceeds `courant_max`.
`threaded = true` splits the step over the thread pool: the FV reconstructions (`:plm`,
`:upwind`) by grid column (`_wt_stage_grid!`), DG by moment family. Either way the result is
BITWISE the serial one at any thread count (no element is formed differently, nothing is summed
across a split).
"""
function wt_ssprk3!(U, work::WTWork, W, dt::Float64; courant_max::Float64 = 0.5,
                    threaded::Bool = false)
    g = work.grid
    nz, nx = g.nz, g.nx
    vx = g.ax.v; hz = g.az.h
    ra = work.rhod_a; re = work.rhod_end; rs = work.rhod_s
    Gx = work.Gx; Gz = work.Gz
    (length(U) == work.nmom && all(m -> size(U[m]) == (nz, nx), 1:work.nmom)) ||
        error("water transport: U must hold $(work.nmom) ($(nz), $(nx)) moment arrays")
    _wt_par!(_wt_ph_rhoend!, work, nx, threaded, dt)
    c = wt_courant(work, W, dt; threaded)
    c <= courant_max || error("water transport: outflow Courant number $(c) exceeds $(courant_max); " *
                              "the step is outside the positivity bound (reduce ts)")
    # Zhang-Shu limits every stage's INPUT: the step's own input (the post-physics state, or the
    # initial condition) is scaled here, the later stages' after each stage update
    if work.reconstruction === :dg && work.dg_limiter === :zhangshu
        for m in 1:work.nmom
            work.dg_fallback[m] += _wt_zs_limit!(U[m], g, work.dg_map[m])
        end
    end
    _wt_par!(_wt_ph_copy0!, work, nx, threaded, U)
    # stage 1: t^n, ρ_d^a; stage 2: t^n + Δt, ρ_d^end; stage 3: t^n + Δt/2, the mean density
    _wt_stage_all!(work, U, ra, W, U, 1, dt, threaded)
    _wt_stage_all!(work, work.u1, re, W, U, 2, dt, threaded)
    _wt_par!(_wt_ph_rhomean!, work, nx, threaded)
    _wt_stage_all!(work, work.u1, rs, W, U, 3, dt, threaded)
    return c
end

function _wt_ph_rhoend!(work::WTWork, i1::Int, i2::Int, dt::Float64)
    g = work.grid
    vx = g.ax.v; hz = g.az.h
    ra = work.rhod_a; re = work.rhod_end; Gx = work.Gx; Gz = work.Gz
    @inbounds for i in i1:i2, k in 1:g.nz
        re[k, i] = ra[k, i] - dt * ((Gx[k, i+1] - Gx[k, i]) / vx[i] + (Gz[k+1, i] - Gz[k, i]) / hz[k])
    end
    return nothing
end

function _wt_ph_rhomean!(work::WTWork, i1::Int, i2::Int)
    ra = work.rhod_a; re = work.rhod_end; rs = work.rhod_s
    @inbounds for i in i1:i2, k in 1:work.grid.nz
        rs[k, i] = 0.5 * (ra[k, i] + re[k, i])
    end
    return nothing
end

function _wt_ph_copy0!(work::WTWork, i1::Int, i2::Int, U)
    for m in 1:work.nmom
        u0 = work.u0[m]; u = U[m]
        @inbounds for i in i1:i2, k in 1:work.grid.nz
            u0[k, i] = u[k, i]
        end
    end
    return nothing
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
split): `cmass[i]`, the signed water mass removed (moments with `ismass`), Σ v_x h_z ρ with the
transport's own sub-cell volumes (r-weighted in the cylindrical metric, as `wt_total`);
`cnt[l, i]`, the family point-steps zeroed per lead; `cneg[i]`, those whose lead was negative.
"""
function wt_trace_floor!(U, work::WTWork, rhod::AbstractMatrix, i1::Int, i2::Int,
                         ismass::AbstractVector{Bool}, floored::AbstractVector{Bool},
                         cmass::AbstractVector{Float64}, cnt::AbstractMatrix{Int},
                         cneg::AbstractVector{Int})
    g = work.grid
    nz = g.nz; vx = g.ax.v; hz = g.az.h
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
                vol = vx[i] * hz[k]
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
    wt_total(u, grid) -> Σ v_x h_z u

The FV domain integral, which is exactly the model's mish quadrature of `u` (per unit length in
y, or per radian of azimuth in the cylindrical metric, where `v_x = h_x r`).
"""
function wt_total(u::AbstractMatrix, g::WTGrid)
    s = 0.0
    @inbounds for i in 1:g.nx, k in 1:g.nz
        s += g.ax.v[i] * g.az.h[k] * u[k, i]
    end
    return s
end

"""
    wt_sed_energy_increment!(dE, work, m, e, dt)

The energy increment `dE` (J m⁻³, (nz, nx), ADDED to) carried by moment `m`'s sedimentation over the
step: each face flux carries the specific energy `e` (J kg⁻¹) of the cell above it (the upwind
cell), so `Σ v h dE = −Δt Σ_i v_x e[1,i] Fsed[1,i]` exactly: the energy that left through the ground
with the mass the ledger says left.
"""
function wt_sed_energy_increment!(dE::AbstractMatrix, work::WTWork, m::Int, e::AbstractMatrix,
                                  dt::Float64)
    g = work.grid
    hz = g.az.h
    F = work.Fsed[m]
    nz = g.nz
    @inbounds for i in 1:g.nx, k in 1:nz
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
DENSITY, `K ∂z ρ`, as the boundary layer's vapor leg). `K` (nz, nx) is the eddy diffusivity at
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
function wt_vertical_diffusion!(U, work::WTWork, K::AbstractMatrix, dt::Float64;
                                moments = 1:work.nmom, threaded::Bool = false)
    isempty(work.Fdif) && error("water transport: wt_vertical_diffusion! needs a WTWork built with vertical_diffusion = true")
    _wt_par!(_wt_ph_vdiff!, work, work.grid.nx, threaded, U, K, dt, moments)
    return nothing
end

function _wt_ph_vdiff!(work::WTWork, i1::Int, i2::Int, U, K, dt::Float64, moments)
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
function wt_diffusion_energy_increment!(dE::AbstractMatrix, work::WTWork, m::Int,
                                        e::AbstractMatrix, dt::Float64)
    g = work.grid
    @inbounds for i in 1:g.nx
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
through `tile.physical`; the forward-Euler sources start from it.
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
end
FVWTile() = FVWTile(false, 0, Int[], Int[], Int[], zeros(0, 0), String[], Vector{Int}[],
                    zeros(0, 0), 0, zeros(0, 0))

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
