# ── The absorbing lateral zone (options[:lateral_zone], [boundary_conditions.lateral_zone]) ──
#
# A layer of width L beside the lateral boundary in which the flow relaxes toward the state it
# started from, so that gravity waves leaving the interior are absorbed instead of returning from
# the wall (or re-entering through the periodic seam). OPT-IN: without the key nothing here is
# called and the model is bitwise the one without this file. Explicit, like the Rayleigh sponge.
#
# THE MASK. With d the distance to the nearest end of the x axis and q = (L − d)/L the depth into
# the zone (0 at its inner edge, 1 at the wall or the seam),
#
#     σ(x) = S(x)/τ,    S = sin²(π q/2) for 0 < q ≤ 1,  0 inside.                              (1)
#
# The same formula serves both boundaries: against walls it is a zone at each wall, on a periodic
# axis one zone of width 2L straddling the seam.
#
# THE TARGET. u₀, v₀, T₀, p₀, ν_v0: every zone column's OWN initial state as the model holds it
# (after the first fit), not a horizontal mean, so an environment that varies in x is kept too.
# Captured once in `initialize_model`, carried by every checkpoint, and taken from the checkpoint
# on a restart: a chain of segments relaxes toward the one initial state. A checkpoint without it
# is refused.
#
# MOMENTUM, with T, p and the densities held:
#
#     ∂u/∂t = … − σ (u − u₀),   ∂v/∂t = … − σ (v − v₀),   ∂w/∂t = … − σ w,                      (2)
#     ∂E_t/∂t = … + ρ_t (u u̇ + v v̇ + w ẇ),    (·)˙ the zone's own tendency.                     (3)
#
# (3) is the resolved kinetic energy's change. It has either sign: u u̇ = −σ u'² − σ u₀ u', and the
# second part, the work on the target wind, is an energy source where the flow lags the target
# (`wind_forcing`, reported beside the row it is part of, as the sponge's).
#
# TEMPERATURE. The zone is a heating at fixed densities ρ_d, ρ_v, ρ_c, … that relaxes the
# potential temperature. For the departure from the target compare at the SAME pressure,
#
#     θ ∝ T p^(−κ),  κ = R_m/C_pt,      (θ − θ₀)/θ = [T − T₀ (p/p₀)^κ]/T,                      (4)
#
# (κ of the present mixture), and ask for ∂θ/∂t = − σ (θ − θ₀). At fixed densities p ∝ T, so
# d ln θ = (1 − κ) d ln T = (C_vt/C_pt) d ln T, and the heating is
#
#     Ṫ = − σ (C_pt/C_vt) [T − T₀ (p/p₀)^κ].                                                   (5)
#
# θ', not T': a sound or gravity wave's T' at constant θ is its pressure's, and is left to the
# momentum relaxation. Its partners are the complete differentials at fixed densities of the
# equation of state p = (ρ_d R_d + ρ_v R_v) T, of the energy, whose temperature derivative there is
# ρ_d C_vt (`recovered_change_partner`'s derivation), and of Q_ss = ρ_v − ρ_v*(T, p):
#
#     ṗ = ρ_d R_m Ṫ,      Ė_t = ρ_d C_vt Ṫ,      Q̇_ss = − (∂ρ_v*/∂T) Ṫ − (∂ρ_v*/∂p) ṗ,         (6)
#
# so E_t − E_implied(p, densities) does not see the zone. C_vt, R_m and the derivatives of ρ_v* are
# the driver's own columns.
#
# ρ_d IS NOT RELAXED: the zone neither adds nor removes dry air.
#
# THE CENSUS (src/energy_budget.jl). The energy the zone puts into E_t is its own source of the
# domain budget, `lateral_zone`, booked with the time weights `explicit_timestep` gives the
# tendencies it enters by. The rows exist only with the option on.
#
# NOT BUILT: the cylinders (their outer wall is a later stage) and nests; both are refused.

"Allowed `options[:lateral_zone].water` values (config `boundary_conditions.lateral_zone.water`)."
const LATERAL_ZONE_WATER = (:none,)

"The equation sets the lateral zone is built for."
const LATERAL_ZONE_SETS = ("moist_compressible_XZ",)

"""
    LateralZoneTarget

The zone's target on the zone columns (σ > 0) of a patch, or of a tile of it, in patch order:
the levels `z`, each column's coordinates `x`, `y` (0 on the slice), rate `sigma` [s⁻¹], and the
initial `u`, `v`, `T`, `p` and vapor slot `nu` (the control variable's perturbation) as
levels × columns. `vapor` names the vapor slot's transform. Held in
`options[:lateral_zone_target]`.
"""
struct LateralZoneTarget
    z::Vector{Float64}
    x::Vector{Float64}
    y::Vector{Float64}
    sigma::Vector{Float64}
    u::Matrix{Float64}
    v::Matrix{Float64}
    T::Matrix{Float64}
    p::Matrix{Float64}
    nu::Matrix{Float64}
    vapor::String
end
Base.show(io::IO, t::LateralZoneTarget) =
    print(io, "LateralZoneTarget($(length(t.x)) columns, $(length(t.z)) levels)")

"""
    LateralZoneTile

A tile's lateral zone, a concrete field of `ModelTile`: `active`, the target (its columns are
this tile's) and, for each column of the tile, its column in the target (`col`, 0 outside the
zone).
"""
struct LateralZoneTile
    active::Bool
    col::Vector{Int}
    tgt::LateralZoneTarget
end
const EMPTY_LATERAL_ZONE = LateralZoneTile(false, Int[],
    LateralZoneTarget(Float64[], Float64[], Float64[], Float64[], (zeros(0, 0) for _ in 1:5)..., ""))

"""
    lateral_zone(options) -> Union{Nothing,NamedTuple}

`options[:lateral_zone]` as `(; width [m], timescale [s], water)`; `nothing` without the key.
"""
function lateral_zone(o::AbstractDict)
    q = get(o, :lateral_zone, nothing)
    q === nothing && return nothing
    (q isa NamedTuple && haskey(q, :width) && haskey(q, :timescale)) || error(
        "options[:lateral_zone] = $(repr(q)) must be a NamedTuple (; width, timescale, water)")
    bad = setdiff(keys(q), (:width, :timescale, :water))
    isempty(bad) || error("options[:lateral_zone]: unknown entries $(join(bad, ", ")); the " *
                          "entries are width, timescale, water")
    return (; width = Float64(q.width), timescale = Float64(q.timescale),
              water = get(q, :water, :none)::Symbol)
end
lateral_zone_on(o::AbstractDict) = get(o, :lateral_zone, nothing) !== nothing

"The run's captured target (`lateral_zone_setup!`), or `nothing`."
lateral_zone_target(model) =
    get(model.options, :lateral_zone_target, nothing)::Union{Nothing,LateralZoneTarget}

const LATERAL_ZONE_NO_NEST =
    "config boundary_conditions.lateral_zone is not built for nested runs (grid.num_cells with " *
    "more than one patch): only the outermost patch has a lateral boundary to absorb at"

# ── The mask ────────────────────────────────────────────────────────────────────────────

"""
    lateral_zone_shape(x, x0, x1, L) -> S

Equation (1) of this file's header at `x` on the axis [x0, x1]: 0 outside the zone, 1 at the ends.
"""
function lateral_zone_shape(x::Real, x0::Real, x1::Real, L::Real)
    q = (L - min(x - x0, x1 - x)) / L
    return q <= 0.0 ? 0.0 : sinpi(0.5 * min(q, 1.0))^2
end

"The mask S at a column (`y` is ignored on the slice)."
lateral_zone_mask(gp, L::Real, x::Real, y::Real) = lateral_zone_shape(x, gp.iMin, gp.iMax, L)

_lz_periodic(bcs) = any(b -> b isa Springsteel.BoundaryConditions && b.periodic, values(bcs))

# ── Validation ──────────────────────────────────────────────────────────────────────────

"""
    validate_lateral_zone(model) -> Bool

Whether the option is on; an error naming the config key where it cannot run.
"""
function validate_lateral_zone(model)
    lz = lateral_zone(model.options)
    lz === nothing && return false
    k = "config boundary_conditions.lateral_zone"
    o = model.options; gp = model.grid_params
    model.equation_set in LATERAL_ZONE_SETS || error(
        "$k is not built for $(model.equation_set): only " * join(LATERAL_ZONE_SETS, ", ") *
        ". (The cylinders' outer wall needs its own zone; remove the table)")
    lz.water in LATERAL_ZONE_WATER || error(
        "$k.water = $(repr(lz.water)) is not one of " * join(repr.(LATERAL_ZONE_WATER), ", "))
    (isfinite(lz.width) && lz.width > 0.0) || error("$k.width = $(lz.width) must be positive [m]")
    (isfinite(lz.timescale) && lz.timescale > 0.0) || error(
        "$k.timescale = $(lz.timescale) must be positive [s]")
    2.0 * lz.width < gp.iMax - gp.iMin || error(
        "$k.width = $(lz.width) m: a zone at each end does not fit in the domain, x in " *
        "[$(gp.iMin), $(gp.iMax)] m (the width must be less than half of it)")
    # The heating relaxes T at up to C_pt/C_vt ≈ 1.4 times σ; AB3 is stable to 6/11 on the real axis.
    1.4 * model.ts / lz.timescale <= 0.5 || error(
        "$k.timescale = $(lz.timescale) s is too short for the explicit step ts = $(model.ts) s: " *
        "it must be at least $(2.8 * model.ts) s")
    temperature_mode(o) === :eos || error(
        "$k is built for the temperature of the equation of state only " *
        "(numerics.temperature = \"eos\")")
    _lz_periodic(gp.BCL) && error("$k on a periodic boundary is not built")
    return true
end

# ── The target: capture, checkpoint, distribution ───────────────────────────────────────

"The patch columns with σ > 0, as (column, x, y, σ)."
function _lz_columns(model, pts, kDim::Int)
    lz = lateral_zone(model.options); gp = model.grid_params
    out = Tuple{Int,Float64,Float64,Float64}[]
    for c in 1:(size(pts, 1) ÷ kDim)
        g = (c - 1) * kDim + 1
        x = Float64(pts[g, 1]); y = size(pts, 2) > 2 ? Float64(pts[g, 2]) : 0.0
        s = lateral_zone_mask(gp, lz.width, x, y)
        s > 0.0 && push!(out, (c, x, y, s / lz.timescale))
    end
    isempty(out) && error("config boundary_conditions.lateral_zone.width = $(lz.width) m holds no " *
                          "grid column; it must be wider than the grid spacing")
    return out
end

"""
    lateral_zone_setup!(model, patch) -> Union{Nothing,LateralZoneTarget}

ON THE MASTER, once, after the initial conditions are loaded and before the model is sent to the
workers: put the zone's target into `options[:lateral_zone_target]`. From a `.jld2` initial
condition it is the one that checkpoint carries (its columns that this run's zone covers);
otherwise the state in `patch.physical`. Nothing with the option off.
"""
function lateral_zone_setup!(model, patch)
    delete!(model.options, :lateral_zone_target)
    ic = model.initial_conditions
    from_checkpoint = endswith(ic, ".jld2")
    if !validate_lateral_zone(model)
        (from_checkpoint && lateral_zone_archived(ic)) && println(
            "Scythe: $(ic) was written with an absorbing lateral zone; this run has none " *
            "(boundary_conditions.lateral_zone)")
        return nothing
    end
    kDim = model.grid_params.kDim
    pts = getGridpoints(patch)
    cols = _lz_columns(model, pts, kDim)
    z = Float64.(pts[1:kDim, end])
    t = from_checkpoint ? _lz_from_checkpoint(ic, model, cols, z) :
                          _lz_from_state(model, patch, cols, z)
    model.options[:lateral_zone_target] = t
    lz = lateral_zone(model.options)
    println("Scythe: absorbing lateral zone, $(lz.width) m wide at " *
            (_lz_periodic(model.grid_params.BCL) ? "each side of the periodic seam" : "each wall") *
            ", time scale $(lz.timescale) s, water $(lz.water): $(length(cols)) of " *
            "$(size(pts, 1) ÷ kDim) columns relax toward their initial state" *
            (from_checkpoint ? " (carried by $(ic))" : ""))
    return t
end

function _lz_from_state(model, patch, cols, z::Vector{Float64})
    gp = model.grid_params; V = gp.vars; P = patch.physical
    kDim = length(z); n = length(cols)
    ref = build_reference_state(model, z, reference_column(patch, gp))
    dg = mc_reference_diagnostics(ref, z; mc_ref_diag_kwargs(model)...)
    pbar = ref_pressure(ref); rdbar = ref_rho_d(ref)
    vt = vapor_transform_mode(model.options); vmu = vapor_mu(model.physical_params)
    ip = V["p"]; id = V["rho_d"]; iu = V["u"]; iv = get(V, "v", 0); inu = mc_slot(V, "rho_v")
    u, v, T, p, nu = (zeros(kDim, n) for _ in 1:5)
    for (j, (c, _, _, _)) in enumerate(cols), k in 1:kDim
        g = (c - 1) * kDim + k
        u[k, j] = P[g, iu, 1]
        iv > 0 && (v[k, j] = P[g, iv, 1])
        p[k, j] = P[g, ip, 1] + pbar[k, 1]
        nu[k, j] = P[g, inu, 1]
        T[k, j] = eos_temperature(p[k, j], P[g, id, 1] + rdbar[k, 1],
                                  recover_rho_v(nu[k, j], dg.nu_vbar[k], vt, vmu))
    end
    return LateralZoneTarget(z, [q[2] for q in cols], [q[3] for q in cols], [q[4] for q in cols],
                             u, v, T, p, nu, String(vt))
end

const _LZ_ARCHIVE = (:z, :x, :y, :sigma, :u, :v, :T, :p, :nu, :vapor)

"Whether the checkpoint `path` carries a lateral zone target."
lateral_zone_archived(path::AbstractString) =
    JLD2.jldopen(f -> haskey(f, "lateral_zone_target"), path, "r")

"The lateral zone target the checkpoint `path` carries, or `nothing`."
lateral_zone_archive(path::AbstractString) = JLD2.jldopen(path, "r") do f
    haskey(f, "lateral_zone_target") || return nothing
    return LateralZoneTarget((f["lateral_zone_target/$q"] for q in _LZ_ARCHIVE)...)
end

"""
    lateral_zone_record!(path, model)

Add the target to the checkpoint `path` (`lateral_zone_target/…`); nothing with the option off.
"""
function lateral_zone_record!(path::AbstractString, model)
    t = lateral_zone_target(model)
    t === nothing && return nothing
    JLD2.jldopen(path, "r+") do f
        for q in _LZ_ARCHIVE
            f["lateral_zone_target/$q"] = getfield(t, q)
        end
    end
    return nothing
end

# The checkpoint's target on this run's zone columns, with this run's σ (the width and the time
# scale may change at a restart; the state may not).
function _lz_from_checkpoint(ic, model, cols, z)
    k = "config boundary_conditions.lateral_zone"
    a = lateral_zone_archive(ic)
    a === nothing && error(
        "$k: the checkpoint $(ic) carries no lateral zone target (it was written with the option " *
        "off, or before it existed), and the state at a restart is not the initial state. Start " *
        "from the physical state (a CSV initial condition), or remove the table")
    a.z == z || error("$k: the target in $(ic) is on other levels than this grid's")
    vt = String(vapor_transform_mode(model.options))
    a.vapor == vt || error("$k: the target in $(ic) was written with vapor_transform = " *
                           "\"$(a.vapor)\", this run has \"$(vt)\"")
    at = Dict((a.x[j], a.y[j]) => j for j in eachindex(a.x))
    idx = [get(at, (q[2], q[3]), 0) for q in cols]
    all(>(0), idx) || error(
        "$k: the target in $(ic) does not cover $(count(==(0), idx)) of this run's " *
        "$(length(cols)) zone columns (a wider zone, or another grid, than the checkpoint's)")
    return LateralZoneTarget(z, [q[2] for q in cols], [q[3] for q in cols], [q[4] for q in cols],
                             a.u[:, idx], a.v[:, idx], a.T[:, idx], a.p[:, idx], a.nu[:, idx], vt)
end

"The target's columns `js`."
_lz_select(t::LateralZoneTarget, js) = length(js) == length(t.x) ? t :
    LateralZoneTarget(t.z, t.x[js], t.y[js], t.sigma[js], t.u[:, js], t.v[:, js], t.T[:, js],
                      t.p[:, js], t.nu[:, js], t.vapor)

"""
    lateral_zone_worker_model(model, x0, x1) -> ModelParameters

The model as sent to the worker whose tile spans [x0, x1]: its target holds only that tile's
columns (a 3-D box's whole target is gigabytes). `model` itself with the option off.
"""
function lateral_zone_worker_model(model, x0::Real, x1::Real)
    t = lateral_zone_target(model)
    t === nothing && return model
    o = copy(model.options)
    o[:lateral_zone_target] = _lz_select(t, findall(x -> x0 <= x <= x1, t.x))
    return ModelParameters(; (f => (f === :options ? o : getfield(model, f))
                              for f in fieldnames(ModelParameters))...)
end

"""
    lateral_zone_tile(model, tilepoints) -> LateralZoneTile

`createModelTile`'s zone: each of the tile's zone columns matched to its target column.
"""
function lateral_zone_tile(model, tilepoints)
    validate_lateral_zone(model) || return EMPTY_LATERAL_ZONE
    t = lateral_zone_target(model)
    t === nothing && error("options[:lateral_zone] is set but its target was not captured: call " *
                           "lateral_zone_setup!(model, patch) after the initial conditions are " *
                           "loaded (initialize_model does)")
    kDim = model.grid_params.kDim
    t.z == Float64.(tilepoints[1:kDim, end]) ||
        error("options[:lateral_zone]: the target is on other levels than this tile's")
    # (a tile's points are the patch's to rounding: the match has a tolerance)
    n = size(tilepoints, 1) ÷ kDim
    tx = [Float64(tilepoints[(c-1)*kDim+1, 1]) for c in 1:n]
    ty = [size(tilepoints, 2) > 2 ? Float64(tilepoints[(c-1)*kDim+1, 2]) : 0.0 for c in 1:n]
    tol = 1.0e-9 * (model.grid_params.iMax - model.grid_params.iMin)
    js = findall(x -> tx[1] - tol <= x <= tx[end] + tol, t.x)
    tt = _lz_select(t, js)
    col = zeros(Int, n)
    j = 1
    for c in 1:n
        j > length(js) && break
        if abs(tx[c] - tt.x[j]) <= tol && abs(ty[c] - tt.y[j]) <= tol
            col[c] = j; j += 1
        end
    end
    j == length(js) + 1 || error("options[:lateral_zone]: $(length(js) + 1 - j) target columns " *
                                 "within this tile match none of its columns")
    L = lateral_zone(model.options).width
    for c in 1:n
        (col[c] == 0 && lateral_zone_mask(model.grid_params, L, tx[c], ty[c]) > 1.0e-12) &&
            error("options[:lateral_zone]: the target has no column at x = $(tx[c]), y = $(ty[c])")
    end
    return LateralZoneTile(true, col, tt)
end

# ── The tendencies of one column ────────────────────────────────────────────────────────

"""
    lateral_zone_apply!(lz, expdot, phys, vars, colstart, z, S, eb)

The zone's tendencies of one column at state n, equations (2), (3), (5) and (6) of this file's header, added
to `expdot`, and their column integrals [W/m²] into the census's rate rows
(`energy_source_census!` books them). `S` is the driver's column state. Nothing in a column outside the zone; exactly zero momentum
tendency where the wind is the target.
"""
@noinline function lateral_zone_apply!(lz::LateralZoneTile, expdot::Matrix{Float64},
                                       phys::Array{Float64,3}, vars::Dict{String,Int},
                                       colstart::Int, z::AbstractVector{Float64},
                                       S, eb::EnergyBudget)
    ci = (colstart - 1) ÷ length(z) + 1
    j = @inbounds lz.col[ci]
    j == 0 && return nothing
    tg = lz.tgt
    sg = @inbounds tg.sigma[j]
    iu = vars["u"]; iw = vars["w"]; iEt = vars["E_t"]; iv = get(vars, "v", 0)
    ip = vars["p"]; iq = vars["Q_ss"]
    rho_t = S.rho_t; rho_d = S.rho_d; p = S.p; Tk = S.Tk
    R_m = S.R_m; C_vt = S.C_vt; C_pt = S.C_pt; drvs_dT = S.drvs_dT; drvs_dp = S.drvs_dp
    cen = eb.lz0 > 0
    a_ke = 0.0; a_f = 0.0; a_th = 0.0
    @inbounds for k in eachindex(z)
        g = colstart + k - 1
        u = phys[g, iu, 1]; w = phys[g, iw, 1]
        du = -sg * (u - tg.u[k, j]); dw = -sg * w
        work = u * du + w * dw
        force = tg.u[k, j] * du
        expdot[g, iu] += du
        expdot[g, iw] += dw
        if iv > 0
            v = phys[g, iv, 1]
            dv = -sg * (v - tg.v[k, j])
            work += v * dv
            force += tg.v[k, j] * dv
            expdot[g, iv] += dv
        end
        e_ke = rho_t[k] * work
        # the heating at fixed densities, (5), and its partners, (6)
        Td = -(sg * (C_pt[k] / C_vt[k])) *
             (Tk[k] - tg.T[k, j] * (p[k] / tg.p[k, j])^(R_m[k] / C_pt[k]))
        pd = (rho_d[k] * R_m[k]) * Td
        e_th = (rho_d[k] * C_vt[k]) * Td
        expdot[g, ip] += pd
        expdot[g, iq] -= drvs_dT[k] * Td + drvs_dp[k] * pd
        expdot[g, iEt] += e_ke + e_th
        if cen
            wz = eb.wz[k]
            a_ke += wz * e_ke; a_f += wz * (rho_t[k] * force); a_th += wz * e_th
        end
    end
    if cen
        @inbounds begin
            eb.esrc_n[eb.lz0+LZ_KE, ci] = a_ke
            eb.esrc_n[eb.lz0+LZ_FORCE, ci] = a_f
            eb.esrc_n[eb.lz0+LZ_THERMAL, ci] = a_th
        end
    end
    return nothing
end
