using Random: Xoshiro, randn!

"""
    SW_SCRATCH_SLOTS

Names of the reusable work vectors `Twoway_PV_mixing` needs, one full-tile-length
`Vector{Float64}` each. The set used to allocate all of these on every call — 13 heap arrays per
timestep, ~19 MB at `num_cells = 100`, ~230 GB of churn over a 10-hour run.

Keyed by NAME, not by index, for the same reason as [`MC_SCRATCH_SLOTS`](@ref): an index-numbered
pool makes it easy to hand one buffer to two temporaries that are live at once, and the resulting
corruption is silent. A `NamedTuple` cannot hold a duplicate field, so that bug cannot be written.

Note `:W_` and `:w_up` are DIFFERENT arrays and both are live at the same time: `:W_` is the
BL/free-layer momentum exchange term, `:w_up` is the upward-mass-flux limiter `0.5|w| - w`. The
source spells them `W_` and `w_`, which differ by one character — hence the distinct slot names.
"""
const SW_SCRATCH_SLOTS = (:ADV, :DRAG, :COR, :PGF, :W_, :KDIFF,
                          :S_rr, :S_ll, :S_rl, :K_free, :K_bl, :U, :w_up, :eps)

"""
    _allocate_sw_scratch(tile, model)

Work vectors for `Twoway_PV_mixing`; an empty `NamedTuple` for every other equation set.

ONE workspace per tile, not one per thread (unlike `mc_scratch`). `advanceTimestep` only reaches
its `Threads.@threads :static` column loop when `num_columns(tile) > 0`; on an RL grid that is 0,
so it takes the `else` branch and calls the equation set exactly once per timestep, serially, over
the whole tile. There is no concurrency to guard against, and per-thread copies would cost
`maxthreadid()` × 19 MB for nothing. `test/test_allocations.jl` asserts `num_columns == 0` for this
grid so the invariant this relies on cannot silently lapse.

Length is the tile's GRIDPOINT count, not `kDim`: the shallow-water sets have no vertical basis and
treat the entire tile as a single column.

The workspace also carries the tile's stochastic-forcing RNG (see `:S1_sigma` in
[`Twoway_PV_mixing`](@ref)). It is seeded ONCE, here, from `(options[:noise_seed], tile_num)`: per
tile so that each tile of a distributed run draws an independent stream rather than replaying the
same numbers at different radii, and from an explicit seed so a run is exactly reproducible. Note
that reproducibility therefore holds for a fixed (seed, worker count) pair — the tile decomposition
is what decides which stream covers which radii.
"""
function _allocate_sw_scratch(tile::AbstractGrid, model::ModelParameters)
    model.equation_set == "Twoway_PV_mixing" || return NamedTuple()
    n = size(tile.physical, 1)
    vectors = NamedTuple{SW_SCRATCH_SLOTS}(
        ntuple(_ -> zeros(Float64, n), length(SW_SCRATCH_SLOTS)))
    seed = get(model.options, :noise_seed, 0)
    rng = Xoshiro(hash((seed, tile.params.tile_num)))
    return merge(vectors, (rng = rng, sponge = _twoway_sponge(tile, model)))
end

"""
    TwowaySponge

The outer sponge of [`Twoway_PV_mixing`](@ref) on ONE tile, built once by
[`_twoway_sponge`](@ref) (which returns `nothing` when the sponge is off).

- `zone`: the tile's points with ``r > R_s - L`` (a contiguous block: an RL tile holds whole
  rings in order of radius);
- `rings`: the zone's rings, as ranges of tile points;
- `wts[i, :, stage]`: ring `i`'s exponential-AB3 weights MINUS the classical AB3 weights, at the
  integrator's three start-up stages (`stage = min(t, 3)`, Euler / AB2 / AB3):
  `(e^{-x} - 1, b1 - c1, b2 - c2, b3 - c3)` with ``x = Δt\\, s(r)/τ`` and `b` from
  [`etd_step_weights`](@ref);
- `taper`: ``1 - s(r)`` at every tile point when the S1 taper is on, else empty;
- `incr`: work array (zone point, damped variable) for the increment.
"""
struct TwowaySponge
    zone::UnitRange{Int}
    rings::Vector{UnitRange{Int}}
    wts::Array{Float64,3}
    taper::Vector{Float64}
    incr::Matrix{Float64}
end

# Variables the sponge damps, by the set's fixed physical columns (h 1, u 2, v 3: the kernel
# below reads them at these positions): u at every wavenumber, h and v at k >= 1 only.
const _TWOWAY_SPONGE_VARS = (2, 1, 3)
const _TWOWAY_SPONGE_ASYM = (false, true, true)
const _TWOWAY_SPONGE_KEYS = (:sponge_tau, :sponge_radius, :sponge_S1_taper)

"""
    _twoway_sponge(tile, model) -> Union{Nothing, TwowaySponge}

Validate the sponge parameters of [`Twoway_PV_mixing`](@ref) and build the tile's
[`TwowaySponge`](@ref); `nothing` (the sponge is off, and the set is bitwise what it was before
the sponge existed) when `:sponge_width` is absent or `0`.
"""
function _twoway_sponge(tile::AbstractGrid, model::ModelParameters)
    pp = model.physical_params
    L = get(pp, :sponge_width, 0.0)
    if L == 0.0
        for k in _TWOWAY_SPONGE_KEYS
            haskey(pp, k) && error("Twoway_PV_mixing: physical_params[:$k] is set but the sponge " *
                                   "is off (:sponge_width absent or 0); set :sponge_width > 0 or drop :$k")
        end
        return nothing
    end
    (isfinite(L) && L > 0.0) || error("Twoway_PV_mixing: :sponge_width must be a finite width " *
                                      "> 0 [m] (0 or absent = no sponge), got $L")
    for k in (:sponge_tau, :sponge_radius)
        haskey(pp, k) || error("Twoway_PV_mixing: the sponge (:sponge_width = $L m) needs " *
                               "physical_params[:$k]")
    end
    tau = pp[:sponge_tau]; Rs = pp[:sponge_radius]
    (isfinite(tau) && tau > 0.0) || error("Twoway_PV_mixing: :sponge_tau must be a finite time " *
                                          "scale > 0 [s], got $tau")
    (isfinite(Rs) && Rs >= L) || error("Twoway_PV_mixing: :sponge_radius (the outer edge of the " *
                                       "zone, normally the closed wall) must be finite and >= " *
                                       ":sponge_width; got $Rs and $L")
    flag = get(pp, :sponge_S1_taper, 1.0)
    flag in (0.0, 1.0) || error("Twoway_PV_mixing: :sponge_S1_taper is a switch, 1 (default: " *
                                "the mass-sink coupling tapered by 1 - s(r)) or 0; got $flag")

    r = view(getGridpoints(tile), :, 1)
    n = length(r)
    issorted(r) || error("Twoway_PV_mixing sponge: the tile's points are not ordered by radius")
    s_of(x) = x <= Rs - L ? 0.0 : sin(0.5π * min((x - (Rs - L)) / L, 1.0))^2
    # rings: consecutive points of one radius
    starts = [1; findall(i -> r[i] != r[i-1], 2:n) .+ 1]
    rings_all = [starts[k]:(k < length(starts) ? starts[k+1] - 1 : n) for k in eachindex(starts)]
    zrings = [rr for rr in rings_all if s_of(r[first(rr)]) > 0.0]
    zone = isempty(zrings) ? (n + 1:n) : (first(first(zrings)):last(last(zrings)))
    classical = ((1.0, 0.0, 0.0), (1.5, -0.5, 0.0), (23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0))
    wts = zeros(length(zrings), 4, 3)
    for (i, rr) in enumerate(zrings), stage in 1:3
        x = model.ts * s_of(r[first(rr)]) / tau
        (emx, b1, b2, b3) = etd_step_weights(x, stage)
        c = classical[stage]
        wts[i, 1, stage] = emx - 1.0
        wts[i, 2, stage] = b1 - c[1]
        wts[i, 3, stage] = b2 - c[2]
        wts[i, 4, stage] = b3 - c[3]
    end
    taper = flag == 1.0 ? [1.0 - s_of(x) for x in r] : Float64[]
    incr = zeros(length(zone), length(_TWOWAY_SPONGE_VARS))
    return TwowaySponge(zone, zrings, wts, taper, incr)
end

# The damped part of column `v` of `A` on ring `rr`, at point `p`: the value itself (`asym` false)
# or its departure from the ring mean `m` (the exact Fourier k = 0 of the equally spaced ring).
@inline _sponge_part(A, p, v, asym, m) = asym ? A[p, v] - m : A[p, v]

function _ring_mean(A, rr, v)
    s = 0.0
    @inbounds for p in rr
        s += A[p, v]
    end
    return s / length(rr)
end

"""
    _twoway_sponge_stage!(sp, mtile, t)

The sponge's increment to this step's provisional state, from the state `q^n` and the tendency
histories BEFORE `explicit_timestep` shifts them: for every damped variable, on every zone ring,

    Δ = (e^{-x} - 1) D[q^n] + Δt [ (b1 - c1) D[N^n] + (b2 - c2) D[N^{n-1}] + (b3 - c3) D[N^{n-2}] ]

so that classical AB3 + Δ is the exponential AB3 update of ``dq/dt = N - (s/τ) D[q]`` for the
damped part D[q] (D = identity for u, the k >= 1 projection for h and v). See the set's docstring.
"""
function _twoway_sponge_stage!(sp::TwowaySponge, mtile::ModelTile, t::Int64)
    isempty(sp.rings) && return nothing
    q = view(mtile.tile.physical, :, :, 1)
    N0 = mtile.expdot_n; N1 = mtile.expdot_nm1; N2 = mtile.expdot_nm2
    ts = mtile.model.ts
    stage = min(t, 3)
    p0 = first(sp.zone) - 1
    for j in eachindex(_TWOWAY_SPONGE_VARS)
        v = _TWOWAY_SPONGE_VARS[j]; asym = _TWOWAY_SPONGE_ASYM[j]
        begin
            for (i, rr) in enumerate(sp.rings)
                w0 = sp.wts[i, 1, stage]; w1 = sp.wts[i, 2, stage]
                w2 = sp.wts[i, 3, stage]; w3 = sp.wts[i, 4, stage]
                mq = asym ? _ring_mean(q, rr, v) : 0.0
                m0 = asym ? _ring_mean(N0, rr, v) : 0.0
                if stage == 1
                    @inbounds for p in rr
                        sp.incr[p - p0, j] = w0 * _sponge_part(q, p, v, asym, mq) +
                                             ts * (w1 * _sponge_part(N0, p, v, asym, m0))
                    end
                elseif stage == 2
                    m1 = asym ? _ring_mean(N1, rr, v) : 0.0
                    @inbounds for p in rr
                        sp.incr[p - p0, j] = w0 * _sponge_part(q, p, v, asym, mq) +
                            ts * (w1 * _sponge_part(N0, p, v, asym, m0) +
                                  w2 * _sponge_part(N1, p, v, asym, m1))
                    end
                else
                    m1 = asym ? _ring_mean(N1, rr, v) : 0.0
                    m2 = asym ? _ring_mean(N2, rr, v) : 0.0
                    @inbounds for p in rr
                        sp.incr[p - p0, j] = w0 * _sponge_part(q, p, v, asym, mq) +
                            ts * (w1 * _sponge_part(N0, p, v, asym, m0) +
                                  w2 * _sponge_part(N1, p, v, asym, m1) +
                                  w3 * _sponge_part(N2, p, v, asym, m2))
                    end
                end
            end
        end
    end
    return nothing
end

"Add the staged sponge increment to the provisional state `var_np1` (after `explicit_timestep`)."
function _twoway_sponge_apply!(sp::TwowaySponge, mtile::ModelTile)
    isempty(sp.rings) && return nothing
    p0 = first(sp.zone) - 1
    for j in eachindex(_TWOWAY_SPONGE_VARS)
        v = _TWOWAY_SPONGE_VARS[j]
        @inbounds for p in sp.zone
            mtile.var_np1[p, v] += sp.incr[p - p0, j]
        end
    end
    return nothing
end

"""
    Oneway_ShallowWater_Slab(mtile, colstart, colend, t)

One-way coupled shallow water model with a slab boundary layer in r-lambda coordinates.
The free-atmosphere shallow water layer provides the pressure gradient to the BL, but
the BL does not feed back to the shallow water layer.
"""
function Oneway_ShallowWater_Slab(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # One-way Shallow Water model on top of slab BL

    # Local helper variables
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    K = model.physical_params[:K]
    Cd = model.physical_params[:Cd]
    Hfree = model.physical_params[:Hfree]
    Hb = model.physical_params[:Hb]
    f = model.physical_params[:f]

    # Assign local variables with views
    r = view(gridpoints,:,1)

    h = view(grid.physical,:,1,1)
    hr = view(grid.physical,:,1,2)
    hrr = view(grid.physical,:,1,3)
    hl = view(grid.physical,:,1,4)
    hll = view(grid.physical,:,1,5)

    ug = view(grid.physical,:,2,1)
    ugr = view(grid.physical,:,2,2)
    ugrr = view(grid.physical,:,2,3)
    ugl = view(grid.physical,:,2,4)
    ugll = view(grid.physical,:,2,5)

    vg = view(grid.physical,:,3,1)
    vgr = view(grid.physical,:,3,2)
    vgrr = view(grid.physical,:,3,3)
    vgl = view(grid.physical,:,3,4)
    vgll = view(grid.physical,:,3,5)

    ub = view(grid.physical,:,4,1)
    ubr = view(grid.physical,:,4,2)
    ubrr = view(grid.physical,:,4,3)
    ubl = view(grid.physical,:,4,4)
    ubll = view(grid.physical,:,4,5)

    vb = view(grid.physical,:,5,1)
    vbr = view(grid.physical,:,5,2)
    vbrr = view(grid.physical,:,5,3)
    vbl = view(grid.physical,:,5,4)
    vbll = view(grid.physical,:,5,5)

    # Helper arrays to reduce memory allocations
    ADV = similar(r)
    DRAG = similar(r)
    COR = similar(r)
    PGF = similar(r)
    W_ = similar(r)
    KDIFF = similar(r)

    # Parameterized surface wind speed
    sfc_factor = 0.78
    U = similar(ub)
    @turbo U .= @. sfc_factor * sqrt((ub * ub) + (vb * vb))

    # W is diagnostic and is needed first for other calculations
    w = view(grid.physical,:,6,1)
    @turbo w .= @. -Hb * ((ub / r) + ubr + (vbl / r))
    w_ = @. 0.5 * abs(w) - w
    @turbo expdot[:,6] .= 0.0

    # h tendency
    @turbo ADV .= @. (-vg * hl / r) + (-ug * hr) #HADV
    @turbo PGF .= @. (-(Hfree + h) * ((ug / r) + ugr + (vgl / r))) # Divergence but use PGF array to reduce memory allocations
    @turbo expdot[:,1] .= @. ADV + PGF

    # ug tendency
    @turbo ADV .= @. (-vg * ugl / r) + (-ug * ugr) #UGADV
    @turbo PGF .= @. (-g * hr) #UGPGF
    @turbo COR .= @. (vg * (f + (vg / r))) #UCOR
    @turbo expdot[:,2] .= @. ADV + PGF + COR

    # vg tendency
    @turbo ADV .= @. (-vg * vgl / r) + (-ug * vgr) #VGADV
    @turbo PGF .= @. (-g * (hl / r)) #VGPGF
    @turbo COR .= @. (-ug * (f + (vg / r))) #VCOR
    @turbo expdot[:,3] .= @. ADV + PGF + COR

    # ub tendency
    @turbo ADV .= @. (-vb * ubl / r) + (-ub * ubr) #UBADV
    @turbo PGF .= @. (-g * hr) #UBPGF
    @turbo COR .= @. (vb * (f + (vb / r))) #UBCOR
    @turbo DRAG .= @. -(Cd * U * ub / Hb) #UDRAG
    @turbo W_ .= @. w_ * (ug - ub) / Hb #UW
    @turbo KDIFF .= @. K * ((ubr / r) + ubrr - (ub / (r * r)) + (ubll / (r * r)) - (2.0 * vbl / (r * r))) #UKDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #@turbo KDIFF .= @. K * ((ur / r) + urr + (ull / (r * r))) #UKDIFF
    @turbo expdot[:,4] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # vb tendency
    @turbo ADV .= @. (-vb * vbl / r) + (-ub * vbr) #VBADV
    @turbo PGF .= @. (-g * (hl / r)) #VBPGF
    @turbo COR .= @. (-ub * (f + (vb / r))) #VBCOR
    @turbo DRAG .= @. -(Cd * U * vb / Hb) #VDRAG
    @turbo W_ .= @. w_ * (vg - vb) / Hb #VW
    @turbo KDIFF .= @. K * ((vbr / r) + vbrr - (vb / (r * r)) + (vbll / (r * r)) + (2.0 * ubl / (r * r))) #VKDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #@turbo KDIFF .= @. K * ((vr / r) + vrr + (vll / (r * r))) #VKDIFF
    @turbo expdot[:,5] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # Advance the explicit terms
    explicit_timestep(mtile, colstart, colend, t)

end

"""
    Twoway_ShallowWater_Slab(mtile, colstart, colend, t)

Two-way coupled shallow water model with a slab boundary layer in r-lambda coordinates.
Includes mass sink/source feedback from the BL vertical velocity back to the shallow water layer.
"""
function Twoway_ShallowWater_Slab(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Two-way Shallow Water model on top of slab BL
    # This equation set includes feedbacks back to SWM via the mass sink/source

    # Local helper variables
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    K = model.physical_params[:K]
    Cd = model.physical_params[:Cd]
    Hfree = model.physical_params[:Hfree]
    Hb = model.physical_params[:Hb]
    f = model.physical_params[:f]
    S1 = model.physical_params[:S1]

    # Assign local variables with views
    r = view(gridpoints,:,1)

    h = view(grid.physical,:,1,1)
    hr = view(grid.physical,:,1,2)
    hrr = view(grid.physical,:,1,3)
    hl = view(grid.physical,:,1,4)
    hll = view(grid.physical,:,1,5)

    ug = view(grid.physical,:,2,1)
    ugr = view(grid.physical,:,2,2)
    ugrr = view(grid.physical,:,2,3)
    ugl = view(grid.physical,:,2,4)
    ugll = view(grid.physical,:,2,5)

    vg = view(grid.physical,:,3,1)
    vgr = view(grid.physical,:,3,2)
    vgrr = view(grid.physical,:,3,3)
    vgl = view(grid.physical,:,3,4)
    vgll = view(grid.physical,:,3,5)

    ub = view(grid.physical,:,4,1)
    ubr = view(grid.physical,:,4,2)
    ubrr = view(grid.physical,:,4,3)
    ubl = view(grid.physical,:,4,4)
    ubll = view(grid.physical,:,4,5)

    vb = view(grid.physical,:,5,1)
    vbr = view(grid.physical,:,5,2)
    vbrr = view(grid.physical,:,5,3)
    vbl = view(grid.physical,:,5,4)
    vbll = view(grid.physical,:,5,5)

    # Helper arrays to reduce memory allocations
    ADV = similar(r)
    DRAG = similar(r)
    COR = similar(r)
    PGF = similar(r)
    W_ = similar(r)
    KDIFF = similar(r)

    # Parameterized surface wind speed
    sfc_factor = 0.78
    U = similar(ub)
    @turbo U .= @. sfc_factor * sqrt((ub * ub) + (vb * vb))

    # W is diagnostic and is needed first for other calculations
    w = view(grid.physical,:,6,1)
    @turbo w .= @. -Hb * ((ub / r) + ubr + (vbl / r))
    w_ = @. 0.5 * abs(w) - w
    @turbo expdot[:,6] .= 0.0

    # h tendency
    @turbo ADV .= @. (-vg * hl / r) + (-ug * hr) #HADV
    @turbo PGF .= @. (-(Hfree + h) * ((ug / r) + ugr + (vgl / r))) # Divergence but use PGF array 
    # In two-way case, h tendency includes W as mass sink/source
    # S = w * S1
    # Use COR array to reduce memory allocations
    @turbo COR .= @. -(Hfree + h) * w * S1
    @turbo expdot[:,1] .= @. ADV + PGF + COR

    # ug tendency
    @turbo ADV .= @. (-vg * ugl / r) + (-ug * ugr) #UGADV
    @turbo PGF .= @. (-g * hr) #UGPGF
    @turbo COR .= @. (vg * (f + (vg / r))) #UCOR
    @turbo expdot[:,2] .= @. ADV + PGF + COR

    # vg tendency
    @turbo ADV .= @. (-vg * vgl / r) + (-ug * vgr) #VGADV
    @turbo PGF .= @. (-g * (hl / r)) #VGPGF
    @turbo COR .= @. (-ug * (f + (vg / r))) #VCOR
    @turbo expdot[:,3] .= @. ADV + PGF + COR

    # ub tendency
    @turbo ADV .= @. (-vb * ubl / r) + (-ub * ubr) #UBADV
    @turbo PGF .= @. (-g * hr) #UBPGF
    @turbo COR .= @. (vb * (f + (vb / r))) #UBCOR
    @turbo DRAG .= @. -(Cd * U * ub / Hb) #UBDRAG
    @turbo W_ .= @. w_ * (ug - ub) / Hb #UW
    @turbo KDIFF .= @. K * ((ubr / r) + ubrr - (ub / (r * r)) + (ubll / (r * r)) - (2.0 * vbl / (r * r))) #UKDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #@turbo KDIFF .= @. K * ((ur / r) + urr + (ull / (r * r))) #UKDIFF
    @turbo expdot[:,4] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # vb tendency
    @turbo ADV .= @. (-vb * vbl / r) + (-ub * vbr) #VBADV
    @turbo PGF .= @. (-g * (hl / r)) #VBPGF
    @turbo COR .= @. (-ub * (f + (vb / r))) #VBCOR
    @turbo DRAG .= @. -(Cd * U * vb / Hb) #VDRAG
    @turbo W_ .= @. w_ * (vg - vb) / Hb #VW
    @turbo KDIFF .= @. K * ((vbr / r) + vbrr - (vb / (r * r)) + (vbll / (r * r)) + (2.0 * ubl / (r * r))) #VKDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #@turbo KDIFF .= @. K * ((vr / r) + vrr + (vll / (r * r))) #VKDIFF
    @turbo expdot[:,5] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # Advance the explicit terms
    explicit_timestep(mtile, colstart, colend, t)

end

"""
    Twoway_PV_mixing(mtile, colstart, colend, t)

Two-way shallow water model on top of a slab boundary layer with Smagorinsky-style
turbulent diffusion in both layers. Extends [`Twoway_ShallowWater_Slab`](@ref) by adding
flow-dependent horizontal diffusion to the free-atmosphere winds (ug, vg) and replacing
the constant-K diffusion in the boundary layer with a Smagorinsky parameterization.

The diffusion coefficient is ``K = L_s^2 \\, |S|`` where ``L_s`` is a configurable
length scale and ``|S| = \\sqrt{2 S_{ij} S_{ij}}`` is the strain rate magnitude
computed from the full cylindrical strain rate tensor.

# Required physical parameters
- `:Ls_free`: Smagorinsky length scale for the free-atmosphere (SW) layer (m).
- `:Ls_bl`: Smagorinsky length scale for the boundary layer (m).
- `:K_min_free`: lower bound on the free-atmosphere diffusivity ``K`` (m²/s); set `0`
  to make the free atmosphere inviscid where the strain-dependent `K` is small.
- `:K_min_bl`: lower bound on the boundary-layer diffusivity ``K`` (m²/s).
- `:g`, `:Cd`, `:Hfree`, `:Hb`, `:f`, `:S1`: same as `Twoway_ShallowWater_Slab`.

# Optional: stochastic forcing of the mass sink
`:S1` is the diabatic mass-sink coefficient: the `h` tendency carries ``-(H_{free} + h)\\, w_b\\, S_1``,
which removes mass where air leaves the boundary layer and so acts as a material source of potential
vorticity. Held constant, every bit of the forcing's variability comes from ``w_b``.

- `:S1_sigma`: standard deviation of a zero-mean Gaussian perturbation to `S1`, in the same
  (absolute) units as `S1`. Defaults to `0.0`, which takes the deterministic branch and is
  bit-for-bit identical to having no stochastic code at all. With `:S1_sigma > 0`, an independent
  ``\\varepsilon \\sim N(0, \\sigma)`` is drawn at every gridpoint on every timestep and the sink
  becomes ``-(H_{free} + h)\\, w_b\\, (S_1 + \\varepsilon)`` — mimicking variable buoyancy in the
  rising motion.
- `:noise_seed` (in `options`, not `physical_params`): integer seed. Same seed and worker count
  reproduce a run exactly; a new seed is a new ensemble member. Defaults to `0`.

Because the perturbation MULTIPLIES ``w_b``, which is itself low-azimuthal-wavenumber, the forcing is
confined to convergent boundary-layer regions and is reddened by that coupling, even though
``\\varepsilon`` is white. Two consequences worth knowing:

- The noise is white in TIME, so the realized forcing amplitude depends on the timestep (AB3
  integration of white noise gives variance ``\\propto \\Delta t``). ``\\sigma`` is a knob tuned at a
  fixed `ts`, not a timestep-invariant physical constant.
- Nothing clips ``S_1 + \\varepsilon`` at zero. At ``\\sigma = 0.5\\times10^{-5}`` with
  ``S_1 = 10^{-5}`` the sum is negative about 2.3% of the time, locally flipping the sink to a
  source. That is the honest consequence of a zero-mean Gaussian at 50% relative amplitude; clipping
  it would put a positive bias in the mean.

# Optional: outer sponge (a closed domain)
With a closed outer wall (`BCR` `u`, `ub` = `R1T0`: no normal flow; `h`, `v`, `vb`, `wb` free)
nothing leaves the domain, so gravity waves reflect off the wall and return to the core, and the
slab's Ekman inflow is stopped at the wall, where its convergence makes a subsidence ring
``w_b < 0`` that the ``-(H_{free} + h) w_b S_1`` term turns into a mass SOURCE. The sponge treats
both in the zone ``R_s - L < r \\le R_s`` with the ramp

``s(r) = \\sin^2\\!\\left(\\frac{\\pi}{2}\\, \\frac{r - (R_s - L)}{L}\\right)`` (0 inside, 1 at ``R_s``):

``\\partial_t u = \\dots - \\frac{s}{\\tau}\\, u``,
``\\partial_t v = \\dots - \\frac{s}{\\tau}\\, (v - \\overline{v})``,
``\\partial_t h = \\dots - \\frac{s}{\\tau}\\, (h - \\overline{h}) - (H_{free} + h)\\, w_b\\, S_1 (1 - s)``,

where ``\\overline{q}`` is the ring mean (the azimuthal wavenumber 0 of the equally spaced ring
points). So `u` is relaxed toward 0 at every wavenumber, `h` and `v` only at ``k \\ge 1``; the
azimuthal mean of `h` and `v` (a balanced axisymmetric vortex, which with `u = 0` is steady at a
closed wall) is never relaxed. The ``h`` damping has zero ring mean, so the sponge neither creates
nor destroys free-layer mass (to rounding; with `i_weight = :radial` the whole refit conserves it
too). No state is relaxed toward a fixed profile. The slab is not relaxed: the taper ``1 - s``
of the sink's coupling (`:sponge_S1_taper`) is its whole treatment, which removes the wall ring's
mass source; the slab inside ``R_s - L`` and the sink there are unchanged.

The damping is integrated EXACTLY for the relaxation and third order for the rest: the damped part
``D[q]`` (``q`` or ``q - \\overline{q}``) gets the exponential Adams-Bashforth update of
[`etd_step_weights`](@ref), ``D[q]^{n+1} = e^{-x} D[q]^n + Δt \\sum_j b_j D[N]^{n-j}`` with
``x = Δt\\, s/τ`` (``N`` the set's other tendencies), applied as an increment to the classical AB3
step. The factor ``e^{-x} \\in (0, 1]``, so the sponge is stable for any ``τ``, including ``τ``
shorter than the time step, and reduces bitwise to AB3 wherever ``s = 0``.

- `:sponge_width`: ``L`` [m]. Absent or `0` (the default): no sponge, and the set is bitwise what
  it was before the option existed. Any other sponge key without a width is refused.
- `:sponge_tau`: ``τ`` [s], required with a width. Measured on the 0-300 km, 3 km production grid
  (2026-12-19): ``τ = 100`` s with ``L = 60`` km absorbs a gravity-wave pulse to an amplitude
  reflection of 0.04 at ``k \\ge 1`` (closed wall alone: 1.0); ``k = 0`` keeps ~0.5 (only its `u`
  is damped, by design).
- `:sponge_radius`: ``R_s`` [m], the outer edge of the zone (normally the closed wall, the grid's
  `iMax`), required with a width; ``L \\le R_s``. Given in physical radius, not in cells, so the
  zone is the same at any resolution and only touches the patch that reaches it in a nest.
- `:sponge_S1_taper`: `1` (default) or `0`.
"""
function Twoway_PV_mixing(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Local helper variables
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    Ls_free = model.physical_params[:Ls_free]
    Ls_bl = model.physical_params[:Ls_bl]
    K_min_free = model.physical_params[:K_min_free]
    K_min_bl = model.physical_params[:K_min_bl]
    Cd = model.physical_params[:Cd]
    Hfree = model.physical_params[:Hfree]
    Hb = model.physical_params[:Hb]
    f = model.physical_params[:f]
    S1 = model.physical_params[:S1]
    # Zero (the default) selects the deterministic branch of the mass sink below.
    S1_sigma = get(model.physical_params, :S1_sigma, 0.0)

    # Assign local variables with views
    r = view(gridpoints,:,1)

    h = view(grid.physical,:,1,1)
    hr = view(grid.physical,:,1,2)
    hrr = view(grid.physical,:,1,3)
    hl = view(grid.physical,:,1,4)
    hll = view(grid.physical,:,1,5)

    ug = view(grid.physical,:,2,1)
    ugr = view(grid.physical,:,2,2)
    ugrr = view(grid.physical,:,2,3)
    ugl = view(grid.physical,:,2,4)
    ugll = view(grid.physical,:,2,5)

    vg = view(grid.physical,:,3,1)
    vgr = view(grid.physical,:,3,2)
    vgrr = view(grid.physical,:,3,3)
    vgl = view(grid.physical,:,3,4)
    vgll = view(grid.physical,:,3,5)

    ub = view(grid.physical,:,4,1)
    ubr = view(grid.physical,:,4,2)
    ubrr = view(grid.physical,:,4,3)
    ubl = view(grid.physical,:,4,4)
    ubll = view(grid.physical,:,4,5)

    vb = view(grid.physical,:,5,1)
    vbr = view(grid.physical,:,5,2)
    vbrr = view(grid.physical,:,5,3)
    vbl = view(grid.physical,:,5,4)
    vbll = view(grid.physical,:,5,5)

    # Reusable work vectors, allocated once per tile (see `_allocate_sw_scratch`). These used to be
    # `similar(r)` — a fresh heap array per call, per timestep, the whole tile long.
    #
    # Every slot below is the destination of a whole-array `.=` before it is ever read, so the stale
    # contents left by the previous timestep are unobservable.
    sw = mtile.sw_scratch
    ADV = sw.ADV
    DRAG = sw.DRAG
    COR = sw.COR
    PGF = sw.PGF
    W_ = sw.W_
    KDIFF = sw.KDIFF
    S_rr = sw.S_rr
    S_ll = sw.S_ll
    S_rl = sw.S_rl

    # Compute Smagorinsky diffusion coefficient for the free-atmosphere layer
    # Full cylindrical strain rate tensor using (ug, vg)
    @turbo S_rr .= ugr
    @turbo S_ll .= @. (vgl / r) + (ug / r)
    @turbo S_rl .= @. 0.5 * ((ugl / r) + vgr - (vg / r))
    K_free = sw.K_free
    @. K_free = max(Ls_free * Ls_free * sqrt(2.0 * (S_rr * S_rr + S_ll * S_ll + 2.0 * S_rl * S_rl)), K_min_free)

    # Compute Smagorinsky diffusion coefficient for the boundary layer
    # Full cylindrical strain rate tensor using (ub, vb)
    @turbo S_rr .= ubr
    @turbo S_ll .= @. (vbl / r) + (ub / r)
    @turbo S_rl .= @. 0.5 * ((ubl / r) + vbr - (vb / r))
    K_bl = sw.K_bl
    @. K_bl = max(Ls_bl * Ls_bl * sqrt(2.0 * (S_rr * S_rr + S_ll * S_ll + 2.0 * S_rl * S_rl)), K_min_bl)

    # Parameterized surface wind speed
    sfc_factor = 0.78
    U = sw.U
    @turbo U .= @. sfc_factor * sqrt((ub * ub) + (vb * vb))

    # W is diagnostic and is needed first for other calculations
    w = view(grid.physical,:,6,1)
    @turbo w .= @. -Hb * ((ub / r) + ubr + (vbl / r))
    w_ = sw.w_up
    @. w_ = 0.5 * abs(w) - w
    @turbo expdot[:,6] .= 0.0

    # h tendency (no diffusion on height field)
    @turbo ADV .= @. (-vg * hl / r) + (-ug * hr) #HADV
    @turbo PGF .= @. (-(Hfree + h) * ((ug / r) + ugr + (vgl / r))) # Divergence but use PGF array
    # Mass sink S = w * S1, a material source of PV. With :S1_sigma > 0, S1 is perturbed by a
    # zero-mean Gaussian drawn fresh at every gridpoint every timestep — stochastic physics standing
    # in for variable buoyancy in the rising motion. The sigma == 0 branch is the original
    # expression untouched, so the deterministic path stays bit-for-bit what it always was.
    if S1_sigma > 0.0
        eps = sw.eps
        randn!(sw.rng, eps)                       # in place: no allocation
        @turbo COR .= @. -(Hfree + h) * w * (S1 + (S1_sigma * eps))
    else
        @turbo COR .= @. -(Hfree + h) * w * S1
    end
    # Outer sponge (optional; `nothing` = off, and then nothing below changes a bit): the sink's
    # coupling is tapered by 1 - s(r) in the zone, so the slab's convergence at the closed wall
    # is not a mass source there.
    sp = sw.sponge
    if sp !== nothing && !isempty(sp.taper)
        COR .*= sp.taper
    end
    @turbo expdot[:,1] .= @. ADV + PGF + COR

    # ug tendency (with Smagorinsky diffusion)
    @turbo ADV .= @. (-vg * ugl / r) + (-ug * ugr) #UGADV
    @turbo PGF .= @. (-g * hr) #UGPGF
    @turbo COR .= @. (vg * (f + (vg / r))) #UCOR
    @turbo KDIFF .= @. K_free * ((ugr / r) + ugrr - (ug / (r * r)) + (ugll / (r * r)) - (2.0 * vgl / (r * r)))
    @turbo expdot[:,2] .= @. ADV + PGF + COR + KDIFF

    # vg tendency (with Smagorinsky diffusion)
    @turbo ADV .= @. (-vg * vgl / r) + (-ug * vgr) #VGADV
    @turbo PGF .= @. (-g * (hl / r)) #VGPGF
    @turbo COR .= @. (-ug * (f + (vg / r))) #VCOR
    @turbo KDIFF .= @. K_free * ((vgr / r) + vgrr - (vg / (r * r)) + (vgll / (r * r)) + (2.0 * ugl / (r * r)))
    @turbo expdot[:,3] .= @. ADV + PGF + COR + KDIFF

    # ub tendency (with Smagorinsky diffusion)
    @turbo ADV .= @. (-vb * ubl / r) + (-ub * ubr) #UBADV
    @turbo PGF .= @. (-g * hr) #UBPGF
    @turbo COR .= @. (vb * (f + (vb / r))) #UBCOR
    @turbo DRAG .= @. -(Cd * U * ub / Hb) #UBDRAG
    @turbo W_ .= @. w_ * (ug - ub) / Hb #UW
    @turbo KDIFF .= @. K_bl * ((ubr / r) + ubrr - (ub / (r * r)) + (ubll / (r * r)) - (2.0 * vbl / (r * r)))
    @turbo expdot[:,4] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # vb tendency (with Smagorinsky diffusion)
    @turbo ADV .= @. (-vb * vbl / r) + (-ub * vbr) #VBADV
    @turbo PGF .= @. (-g * (hl / r)) #VBPGF
    @turbo COR .= @. (-ub * (f + (vb / r))) #VBCOR
    @turbo DRAG .= @. -(Cd * U * vb / Hb) #VDRAG
    @turbo W_ .= @. w_ * (vg - vb) / Hb #VW
    @turbo KDIFF .= @. K_bl * ((vbr / r) + vbrr - (vb / (r * r)) + (vbll / (r * r)) + (2.0 * ubl / (r * r)))
    @turbo expdot[:,5] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # Advance the explicit terms; the sponge's exponential-AB3 increment is staged from the
    # histories before explicit_timestep shifts them, and added to the provisional state after.
    sp === nothing || _twoway_sponge_stage!(sp, mtile, t)
    explicit_timestep(mtile, colstart, colend, t)
    sp === nothing || _twoway_sponge_apply!(sp, mtile)

end

"""
    LinearShallowWater1D(mtile, colstart, colend, t)

1D linear shallow water equations with diffusion in the radial direction.
"""
function LinearShallowWater1D(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    #Linear shallow water equations in 1D
    grid = mtile.tile
    expdot = mtile.expdot_n
    model = mtile.model

    g = model.physical_params[:g]
    K = model.physical_params[:K]
    H = model.physical_params[:H]

    #h = view(grid.physical,:,1,1)
    h_r = view(grid.physical,:,1,2)
    #hrr = view(grid.physical,:,1,3)
    #u = view(grid.physical,:,2,1)
    u_r = view(grid.physical,:,2,2)
    u_rr = view(grid.physical,:,2,3)

    expdot[:,1] .= @. -H * u_r
    expdot[:,2] .= @. (-g * h_r) + (K * u_rr)

    # Advance the explicit terms
    explicit_timestep(mtile, colstart, colend, t)

end

"""
    LinearShallowWaterRL(mtile, colstart, colend, t)

2D linear shallow water equations in r-lambda polar coordinates with diffusion.
"""
function LinearShallowWaterRL(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    #Linear shallow water equations
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    K = model.physical_params[:K]
    H = model.physical_params[:H]
    
    r = gridpoints[:,1]
    h = grid.physical[:,1,1]
    hr = grid.physical[:,1,2]
    hrr = grid.physical[:,1,3]
    hl = grid.physical[:,1,4]
    hll = grid.physical[:,1,5]
    u = grid.physical[:,2,1]
    ur = grid.physical[:,2,2]
    urr = grid.physical[:,2,3]
    ul = grid.physical[:,2,4]
    ull = grid.physical[:,2,5]
    v = grid.physical[:,3,1]
    vr = grid.physical[:,3,2]
    vrr = grid.physical[:,3,3]
    vl = grid.physical[:,3,4]
    vll = grid.physical[:,3,5]
    
    expdot[:,1] .= -H * ((u ./ r) .+ ur .+ (vl ./ r))
    expdot[:,2] .= (-g .* hr) .+ (K .* ((ur ./ r) .+ urr .+ (ull ./ (r .* r)))) 
    expdot[:,3] .= (-g .* (hl ./ r)) .+ (K .* ((vr ./ r) .+ vrr .+ (vll ./ (r .* r))))

    # Advance the explicit terms
    explicit_timestep(mtile, colstart, colend, t)

end

"""
    ShallowWaterRL(mtile, colstart, colend, t)

Nonlinear shallow water equations in r-lambda polar coordinates with Coriolis, nonlinear
advection, and diffusion.
"""
function ShallowWaterRL(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)
   
    #Nonlinear shallow water equations
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    K = model.physical_params[:K]
    H = model.physical_params[:H]
    f = model.physical_params[:f]
    
    r = gridpoints[:,1]
    h = grid.physical[:,1,1]
    hr = grid.physical[:,1,2]
    hrr = grid.physical[:,1,3]
    hl = grid.physical[:,1,4]
    hll = grid.physical[:,1,5]
    u = grid.physical[:,2,1]
    ur = grid.physical[:,2,2]
    urr = grid.physical[:,2,3]
    ul = grid.physical[:,2,4]
    ull = grid.physical[:,2,5]
    v = grid.physical[:,3,1]
    vr = grid.physical[:,3,2]
    vrr = grid.physical[:,3,3]
    vl = grid.physical[:,3,4]
    vll = grid.physical[:,3,5]
    
    expdot[:,1] .= ((-v .* hl ./ r) .+ (-u .* hr) .+
        (-(H .+ h) .* ((u ./ r) .+ ur .+ (vl ./ r))))

    expdot[:,2] .= ((-v .* ul ./ r) .+ (-u .* ur) .+
        (-g .* hr) .+
        (v .* (f .+ (v ./ r))) .+
        (K .* ((ur ./ r) .+ urr .+ (ull ./ (r .* r)) .- (u ./ (r .* r)))))
    
    expdot[:,3] .= ((-v .* vl ./ r) .+ (-u .* vr) .+
        (-g .* (hl ./ r)) .+
        (-u .* (f .+ (v ./ r))) .+
        (K .* ((vr ./ r) .+ vrr .+ (vll ./ (r .* r)) .- (v ./ (r .* r)))))

end

"""
    Oneway_ShallowWater_HeightResolvedBL(mtile, colstart, colend, t)

One-way coupled shallow water model with a height-resolved boundary layer in r-lambda-z
coordinates. Uses Louis mixing length parameterization for vertical diffusivity and
wind-speed-dependent surface drag.
"""
function Oneway_ShallowWater_HeightResolvedBL(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Height resolved boundary layer with fixed pressure gradient from shallow water layer

    # Local helper variables
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    Kh = model.physical_params[:Kh]
    Cd = model.physical_params[:Cd]
    Hfree = model.physical_params[:Hfree]
    f = model.physical_params[:f]
    Um = model.physical_params[:Um]
    Vm = model.physical_params[:Vm]

    # Assign local variables with views
    r = view(gridpoints,colstart:colend,1)
    lambda = view(gridpoints,colstart:colend,2)
    z = view(gridpoints,colstart:colend,3)
    
    h = view(grid.physical,colstart:colend,1,1)
    hr = view(grid.physical,colstart:colend,1,2)
    hrr = view(grid.physical,colstart:colend,1,3)
    hl = view(grid.physical,colstart:colend,1,4)
    hll = view(grid.physical,colstart:colend,1,5)

    ug = view(grid.physical,colstart:colend,2,1)
    ugr = view(grid.physical,colstart:colend,2,2)
    ugrr = view(grid.physical,colstart:colend,2,3)
    ugl = view(grid.physical,colstart:colend,2,4)
    ugll = view(grid.physical,colstart:colend,2,5)

    vg = view(grid.physical,colstart:colend,3,1)
    vgr = view(grid.physical,colstart:colend,3,2)
    vgrr = view(grid.physical,colstart:colend,3,3)
    vgl = view(grid.physical,colstart:colend,3,4)
    vgll = view(grid.physical,colstart:colend,3,5)

    ub = view(grid.physical,colstart:colend,4,1)
    ubr = view(grid.physical,colstart:colend,4,2)
    ubrr = view(grid.physical,colstart:colend,4,3)
    ubl = view(grid.physical,colstart:colend,4,4)
    ubll = view(grid.physical,colstart:colend,4,5)
    ubz = view(grid.physical,colstart:colend,4,6)
    ubzz = view(grid.physical,colstart:colend,4,7)

    vb = view(grid.physical,colstart:colend,5,1)
    vbr = view(grid.physical,colstart:colend,5,2)
    vbrr = view(grid.physical,colstart:colend,5,3)
    vbl = view(grid.physical,colstart:colend,5,4)
    vbll = view(grid.physical,colstart:colend,5,5)
    vbz = view(grid.physical,colstart:colend,5,6)
    vbzz = view(grid.physical,colstart:colend,5,7)

    # Helper arrays to reduce memory allocations
    zDim = mtile.model.grid_params.kDim
    ADV = similar(r)
    COR = similar(r)
    PGF = similar(r)
    HDIFF = similar(r)
    VDIFF = similar(r)
    
    # Calculate the vertical diffusivity
    # Mixing length based on Louis parameterization
    S = sqrt.((ubz .* ubz) .+ (vbz .* vbz))
    l = 1.0 ./ ((1.0 ./ (0.4 .* z)) .+ (1.0 ./ 80.0))
    Kv = (l.^2) .* S

    # W is diagnostic and is needed first for other calculations
    wb = view(grid.physical,colstart:colend,6,1)

    # Integrate divergence to get W
    # Use h since it doesn't have any boundary conditions in the vertical
    col = deepcopy(mtile.tile.kbasis.data[mtile.model.grid_params.vars["h"]])
    col.uMish .= @. -((ub / r) + ubr + (vbl / r))
    Btransform!(col)
    Atransform!(col)
    wb .= IInttransform(col)
    expdot[colstart:colend,6] .= 0.0

    # h tendency
    ADV .= @. (-vg * hl / r) + (-ug * hr) #HADV
    PGF .= @. (-(Hfree + h) * ((ug / r) + ugr + (vgl / r))) # Divergence but use PGF array to reduce memory allocations
    expdot[colstart:colend,1] .= @. ADV + PGF

    # ug tendency
    ADV .= @. (-vg * ugl / r) + (-ug * ugr) #UGADV
    PGF .= @. (-g * hr) #UGPGF
    COR .= @. (vg * (f + (vg / r))) #UCOR
    expdot[colstart:colend,2] .= @. ADV + PGF + COR

    # vg tendency
    ADV .= @. (-vg * vgl / r) + (-ug * vgr) #VGADV
    PGF .= @. (-g * (hl / r)) #VGPGF
    COR .= @. (-ug * (f + (vg / r))) #VCOR
    expdot[colstart:colend,3] .= @. ADV + PGF + COR

    # ub tendency
    ADV .= @. (-vb * ubl / r) + (-ub * ubr) + (-wb * ubz) #UBADV
    PGF .= @. (-g * hr) #UBPGF
    COR .= @. (vb * (f + (vb / r))) #UBCOR

    # Horizontal diffusion
    HDIFF .= @. Kh * ((ubr / r) + ubrr - (ub / (r * r)) + (ubll / (r * r)) - (2.0 * vbl / (r * r))) #UHDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #HDIFF .= @. K * ((ur / r) + urr + (ull / (r * r))) #UKDIFF

    # Surface wind speed based on storm motion
    sfcu = (Um * cos(lambda[1])) + (Vm * sin(lambda[1]))
    sfcv = (Vm * cos(lambda[1])) - (Um * sin(lambda[1]))

    # Get the 10 meter wind (assuming 10 m @ z == 2)
    u10 = ub[2] + sfcu
    v10 = vb[2] + sfcv
    U10 = sqrt(u10^2 + v10^2)

    # Differentiate Kv * du/dz
    col.uMish .= Kv .* ubz
    
    # Drag applies at z = 0
    # Use a wind speed dependent drag
    if U10 < 5.2
        Cd = 1.0e-3
    elseif U10 < 33.6
        Cd = 4.4e-4 * U10^0.5
    end
    col.uMish[1] = Cd * U10 * u10 #UDRAG

    Btransform!(col)
    Atransform!(col)
    VDIFF .= Ixtransform(col)

    expdot[colstart:colend,4] .= @. ADV + PGF + COR + VDIFF + HDIFF

    # vb tendency
    ADV .= @. (-vb * vbl / r) + (-ub * vbr) + (-wb * vbz)#VBADV
    PGF .= @. (-g * (hl / r)) #VBPGF
    COR .= @. (-ub * (f + (vb / r))) #VBCOR

    # Horizontal diffusion
    HDIFF .= @. Kh * ((vbr / r) + vbrr - (vb / (r * r)) + (vbll / (r * r)) + (2.0 * ubl / (r * r))) #VHDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #HDIFF .= @. K * ((vr / r) + vrr + (vll / (r * r))) #VKDIFF

    # Differentiate Kv * dv/dz
    col.uMish .= Kv .* vbz

    # Drag only applies at z = 0
    col.uMish[1] = Cd * U10 * v10 #VDRAG

    Btransform!(col)
    Atransform!(col)
    VDIFF .= Ixtransform(col)
    
    expdot[colstart:colend,5] .= @. ADV + PGF + COR + VDIFF + HDIFF

    # Advance the explicit terms
    explicit_timestep(mtile, colstart, colend, t)

end

"""
    Oneway_ShallowWater_Slab_Uniform_Flow(mtile, colstart, colend, t)

One-way coupled shallow water model with a slab boundary layer in r-lambda coordinates,
including a uniform environmental flow specified by storm motion parameters (Um, Vm).
"""
function Oneway_ShallowWater_Slab_Uniform_Flow(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # One-way Shallow Water model on top of slab BL

    # Local helper variables
    grid = mtile.tile
    gridpoints = mtile.tilepoints
    expdot = mtile.expdot_n
    model = mtile.model

    # Physical parameters
    g = model.physical_params[:g]
    K = model.physical_params[:K]
    Cd = model.physical_params[:Cd]
    Hfree = model.physical_params[:Hfree]
    Hb = model.physical_params[:Hb]
    f = model.physical_params[:f]
    Um = model.physical_params[:Um]
    Vm = model.physical_params[:Vm]

    # Assign local variables with views
    r = view(gridpoints,:,1)
    lambda = view(gridpoints,:,2)

    h = view(grid.physical,:,1,1)
    hr = view(grid.physical,:,1,2)
    hrr = view(grid.physical,:,1,3)
    hl = view(grid.physical,:,1,4)
    hll = view(grid.physical,:,1,5)

    ug = view(grid.physical,:,2,1)
    ugr = view(grid.physical,:,2,2)
    ugrr = view(grid.physical,:,2,3)
    ugl = view(grid.physical,:,2,4)
    ugll = view(grid.physical,:,2,5)

    vg = view(grid.physical,:,3,1)
    vgr = view(grid.physical,:,3,2)
    vgrr = view(grid.physical,:,3,3)
    vgl = view(grid.physical,:,3,4)
    vgll = view(grid.physical,:,3,5)

    ub = view(grid.physical,:,4,1)
    ubr = view(grid.physical,:,4,2)
    ubrr = view(grid.physical,:,4,3)
    ubl = view(grid.physical,:,4,4)
    ubll = view(grid.physical,:,4,5)

    vb = view(grid.physical,:,5,1)
    vbr = view(grid.physical,:,5,2)
    vbrr = view(grid.physical,:,5,3)
    vbl = view(grid.physical,:,5,4)
    vbll = view(grid.physical,:,5,5)

    # Helper arrays to reduce memory allocations
    ADV = similar(r)
    DRAG = similar(r)
    COR = similar(r)
    PGF = similar(r)
    W_ = similar(r)
    KDIFF = similar(r)

    # Environmental wind speed based on storm motion
    u_env = @. (Um * cos(lambda)) + (Vm * sin(lambda))
    v_env = @. (Vm * cos(lambda)) - (Um * sin(lambda))

    # Parameterized 10-m surface wind speed
    sfc_factor = 0.78
    U10 = similar(ub)
    u10 = ub #+ u_env
    v10 = vb #+ v_env
    @turbo U10 .= @. sfc_factor *  sqrt(u10^2 + v10^2)

    # Parameterized surface wind speed
    #sfc_factor = 0.78
    #U = similar(ub)
    #@turbo U .= @. sfc_factor * sqrt((ub * ub) + (vb * vb))

    # W is diagnostic and is needed first for other calculations
    w = view(grid.physical,:,6,1)
    @turbo w .= @. -Hb * ((ub / r) + ubr + (vbl / r))
    w_ = @. 0.5 * abs(w) - w
    @turbo expdot[:,6] .= 0.0

    # h tendency
    @turbo ADV .= @. (-vg * hl / r) + (-ug * hr) #HADV
    @turbo PGF .= @. (-(Hfree + h) * ((ug / r) + ugr + (vgl / r))) # Divergence but use PGF array to reduce memory allocations
    @turbo expdot[:,1] .= @. ADV + PGF

    # ug tendency
    @turbo ADV .= @. (-vg * ugl / r) + (-ug * ugr) #UGADV
    @turbo PGF .= @. (-g * hr) #UGPGF
    @turbo COR .= @. (vg * (f + (vg / r))) - v_env * f #UCOR
    @turbo expdot[:,2] .= @. ADV + PGF + COR

    # vg tendency
    @turbo ADV .= @. (-vg * vgl / r) + (-ug * vgr) #VGADV
    @turbo PGF .= @. (-g * (hl / r)) #VGPGF
    @turbo COR .= @. (-ug * (f + (vg / r))) + u_env * f #VCOR
    @turbo expdot[:,3] .= @. ADV + PGF + COR

    # ub tendency
    @turbo ADV .= @. (-vb * ubl / r) + (-ub * ubr) #UBADV
    @turbo PGF .= @. (-g * hr) #UBPGF
    @turbo COR .= @. (vb * (f + (vb / r))) - v_env * f #UBCOR
    @turbo DRAG .= @. -(Cd * U10 * ub / Hb) #UDRAG
    @turbo W_ .= @. w_ * (ug - ub) / Hb #UW
    @turbo KDIFF .= @. K * ((ubr / r) + ubrr - (ub / (r * r)) + (ubll / (r * r)) - (2.0 * vbl / (r * r))) #UKDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #@turbo KDIFF .= @. K * ((ur / r) + urr + (ull / (r * r))) #UKDIFF
    @turbo expdot[:,4] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # vb tendency
    @turbo ADV .= @. (-vb * vbl / r) + (-ub * vbr) #VBADV
    @turbo PGF .= @. (-g * (hl / r)) #VBPGF
    @turbo COR .= @. (-ub * (f + (vb / r))) + u_env * f #VBCOR
    @turbo DRAG .= @. -(Cd * U10 * vb / Hb) #VDRAG
    @turbo W_ .= @. w_ * (vg - vb) / Hb #VW
    @turbo KDIFF .= @. K * ((vbr / r) + vbrr - (vb / (r * r)) + (vbll / (r * r)) + (2.0 * ubl / (r * r))) #VKDIFF
    # The following is just the Laplacian term without the curvature terms from Batchelor (1967) and Shapiro (1983)
    #@turbo KDIFF .= @. K * ((vr / r) + vrr + (vll / (r * r))) #VKDIFF
    @turbo expdot[:,5] .= @. ADV + PGF + COR + DRAG + W_ + KDIFF

    # Advance the explicit terms
    explicit_timestep(mtile, colstart, colend, t)

end

