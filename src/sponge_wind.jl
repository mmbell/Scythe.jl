# ── The Rayleigh sponge toward the initial wind profile (options[:sponge_wind_target]) ───────
#
# The sponge (`mc_sponge!`, src/mc_geometry.jl) relaxes u, v and w to rest, which is what the
# resting reference state asks for. A sheared environment (a squall-line sounding with u(z)) is
# carried by the prognostic total wind, not by the reference, so that sponge removes the
# environment's own wind above z_damp. With `options[:sponge_wind_target] = :initial` (config
# `physics.sponge.wind_target = "initial"`) the horizontal wind relaxes toward the profile
# U_s(z), V_s(z) the run started with; w still relaxes to zero, and the coefficient τ(z)
# (`Rayleigh_damping`, Durran and Klemp 1983) is untouched. The key absent, or `:zero`, is the
# code without the option, bitwise: the driver then calls `mc_sponge!` as before.
#
# THE TARGET. U_s(z_k), V_s(z_k) = the horizontal quadrature mean, level by level, of the patch's
# initial u, v as the model holds them (after the first fit). Captured once, in
# `initialize_model`, before the model goes to the workers; every tile of the patch reads the
# same profile. It is written into every checkpoint and a run started from a checkpoint takes the
# checkpoint's profile, never the wind at the restart: a chain of segments relaxes toward the one
# initial wind. A checkpoint without the profile is refused with the option on.
#
# In a nest every patch takes the mean over ITSELF (its `initial_conditions`). For a
# horizontally uniform environment these are the same profile to rounding; a horizontally
# varying initial wind would give the patches different targets.
#
# THE CYLINDERS ARE REFUSED. The ring mean of a tangential wind is a vortex: the option would hold
# the initial vortex up in the sponge, a different model from the one the TC cases run.
#
# THE ENERGY. With T, p and the densities held (the sponge acts on momentum only), the change of
# E_t is that of the resolved kinetic energy, ρ_t ke, ke = (u² + v² + w²)/2. With
#
#     ∂u/∂t = … + τ (u − U_s),   ∂v/∂t = … + τ (v − V_s),   ∂w/∂t = … + τ w,     τ(z) ≤ 0,
#
#     ∂E_t/∂t = … + ρ_t (u ∂u/∂t + v ∂v/∂t + w ∂w/∂t)
#             = … + ρ_t τ [ u (u − U_s) + v (v − V_s) + w² ]                                 (1)
#
# and with u = U_s + u', v = V_s + v',
#
#     (1) = ρ_t τ (u'² + v'² + w²)  +  ρ_t τ (U_s u' + V_s v').                              (2)
#
# The first term of (2) is ≤ 0: the kinetic energy of the departure, removed, as in `mc_sponge!`.
# The second is the work of the force ρ_t τ (u', v') on the target wind. It has either sign:
# where the flow lags the target the sponge pushes it and PUTS energy in. The sponge is then an
# external momentum forcing, and its energy comes from (goes to) outside the model, like the
# first term's. U_s = V_s = 0 recovers 2 ρ_t τ ke. Nothing is clamped.
#
# The census books (1) in its `sponge` row, exactly what `E_t` was given, so the budget closes as
# it does without the option; the second term of (2) is reported beside it
# (`sponge_wind_forcing`), a part of the row and not a source of its own. `sponge −
# sponge_wind_forcing` is the damping of the departure.

"Allowed `options[:sponge_wind_target]` values: `:zero` (the default) or `:initial`."
const SPONGE_WIND_TARGETS = (:zero, :initial)

"The equation sets `options[:sponge_wind_target] = :initial` is built for (the Cartesian ones)."
const SPONGE_WIND_SETS = ("moist_compressible_XZ", "moist_compressible_RRR")

"""
    SpongeWindTarget(z, U, V)

The wind profile the sponge relaxes u and v toward, on the vertical mish `z` [m]: `U`, `V` [m/s]
(`V` zero on the x-z slice, which has no v). Held in `options[:sponge_wind_profile]`.
"""
struct SpongeWindTarget
    z::Vector{Float64}
    U::Vector{Float64}
    V::Vector{Float64}
end

"""
    sponge_wind_target_mode(options) -> Symbol

`options[:sponge_wind_target]`: `:zero` (absent, the default) or `:initial`; anything else errors.
"""
function sponge_wind_target_mode(o::AbstractDict)
    m = get(o, :sponge_wind_target, :zero)
    m in SPONGE_WIND_TARGETS || error("options[:sponge_wind_target] = $(repr(m)) is not one of " *
                                      join(repr.(SPONGE_WIND_TARGETS), ", "))
    return m::Symbol
end

"The run's captured target (`sponge_wind_target_setup!`), or `nothing` with the option off."
@inline sponge_wind_profile(model) =
    get(model.options, :sponge_wind_profile, nothing)::Union{Nothing,SpongeWindTarget}

"""
    validate_sponge_wind_target(model) -> Bool

Whether the option is on; an error where it is not defined (the cylinders, whose ring-mean wind
is a vortex; the sets without this sponge).
"""
function validate_sponge_wind_target(model)
    sponge_wind_target_mode(model.options) === :zero && return false
    model.equation_set in SPONGE_WIND_SETS || error(
        "options[:sponge_wind_target] = :initial (config physics.sponge.wind_target = " *
        "\"initial\") is not defined for $(model.equation_set): it is built for " *
        join(SPONGE_WIND_SETS, " and ") * ". On a cylinder the ring mean of the initial wind is " *
        "the vortex itself, and the sponge would hold it. Use \"zero\"")
    return true
end

"""
    sponge_wind_target_setup!(model, patch) -> Union{Nothing,SpongeWindTarget}

ON THE MASTER, once, after the initial conditions are loaded and before the model is sent to the
workers: put the run's target into `options[:sponge_wind_profile]`. From a `.jld2` initial
condition it is the profile that checkpoint carries; otherwise the horizontal mean of
`patch.physical`. Nothing with the option off.
"""
function sponge_wind_target_setup!(model, patch)
    delete!(model.options, :sponge_wind_profile)
    ic = model.initial_conditions
    from_checkpoint = endswith(ic, ".jld2")
    if !validate_sponge_wind_target(model)
        (from_checkpoint && sponge_wind_archive(ic) !== nothing) && println(
            "Scythe: $(ic) was written with the sponge relaxing toward the initial wind; this " *
            "run relaxes toward rest (physics.sponge.wind_target = \"zero\")")
        return nothing
    end
    pts = getGridpoints(patch)
    kDim = model.grid_params.kDim
    z = Float64.(pts[1:kDim, end])
    if from_checkpoint
        t = sponge_wind_archive(ic)
        t === nothing && error(
            "options[:sponge_wind_target] = :initial (config physics.sponge.wind_target): the " *
            "checkpoint $(ic) carries no target wind profile (it was written with the option " *
            "off, or before it existed), and the wind at a restart is not the initial wind. " *
            "Start from the physical state (a CSV initial condition), or use \"zero\"")
        t.z == z || error("options[:sponge_wind_target] = :initial: the target wind profile of " *
                          "$(ic) is on other levels than this grid's")
    else
        t = sponge_wind_mean(model, patch, pts, z)
    end
    model.options[:sponge_wind_profile] = t
    println("Scythe: the sponge relaxes u, v toward the initial wind profile " *
            "($(from_checkpoint ? "carried by $(ic)" : "horizontal mean of the initial state")): " *
            "U in $(round.(extrema(t.U); digits = 3)), V in $(round.(extrema(t.V); digits = 3)) m/s")
    return t
end

# The horizontal quadrature mean of u and v at each level (the census's column weights).
function sponge_wind_mean(model, patch, pts, z::Vector{Float64})
    gp = model.grid_params
    kDim = length(z)
    P = patch.physical
    iu = gp.vars["u"]; iv = get(gp.vars, "v", 0)
    U = zeros(kDim); V = zeros(kDim); W = 0.0
    for c in 1:(size(P, 1) ÷ kDim)
        g0 = (c - 1) * kDim
        x = Float64(pts[g0 + 1, 1])
        w = size(pts, 2) > 2 ? _eb_horizontal_weight(gp, x, Float64(pts[g0 + 1, 2]), false) :
                               _eb_horizontal_weight(gp, x, false)
        W += w
        for k in 1:kDim
            U[k] += w * P[g0 + k, iu, 1]
            iv > 0 && (V[k] += w * P[g0 + k, iv, 1])
        end
    end
    return SpongeWindTarget(copy(z), U ./ W, V ./ W)
end

"""
    check_sponge_wind_tile(model, z)

`createModelTile`'s check: with the option on, the captured target exists and is on the tile's
levels `z` (a tile without one would have no sponge to apply).
"""
function check_sponge_wind_tile(model, z::AbstractVector)
    validate_sponge_wind_target(model) || return nothing
    t = sponge_wind_profile(model)
    t === nothing && error("options[:sponge_wind_target] = :initial, but the target was not " *
                           "captured: call sponge_wind_target_setup!(model, patch) after the " *
                           "initial conditions are loaded (initialize_model does)")
    t.z == z || error("options[:sponge_wind_target] = :initial: the target profile is on other " *
                      "levels than this tile's")
    return nothing
end

"""
    sponge_wind_record!(path, model)

Add the target profile to the checkpoint `path` (`sponge_wind_target/z`, `/U`, `/V`); nothing with
the option off, so those checkpoints are unchanged.
"""
function sponge_wind_record!(path::AbstractString, model)
    t = sponge_wind_profile(model)
    t === nothing && return nothing
    JLD2.jldopen(path, "r+") do f
        f["sponge_wind_target/z"] = t.z
        f["sponge_wind_target/U"] = t.U
        f["sponge_wind_target/V"] = t.V
    end
    return nothing
end

"The target profile a checkpoint carries, or `nothing`."
function sponge_wind_archive(path::AbstractString)
    return JLD2.jldopen(path, "r") do f
        haskey(f, "sponge_wind_target") || return nothing
        return SpongeWindTarget(f["sponge_wind_target/z"], f["sponge_wind_target/U"],
                                f["sponge_wind_target/V"])
    end
end

"""
    mc_sponge_target!(expdot, phys, vars, colstart, tgt, alpha, z_damp, z, rho_t)

The sponge of one column toward the target wind `tgt`: `u̇ += τ (u − U_s)`, `v̇ += τ (v − V_s)`
(where the set has a v), `ẇ += τ w`, and `Ė_t` the kinetic energy's change, equation (1) of this
file's header. In the place of `mc_sponge!`, which is this with a zero target. Where the wind is the target
the tendencies are exactly zero.
"""
@noinline function mc_sponge_target!(expdot::Matrix{Float64}, phys::Array{Float64,3},
                                     vars::Dict{String,Int}, colstart::Int, tgt::SpongeWindTarget,
                                     alpha::Float64, z_damp::Float64, z::AbstractVector{Float64},
                                     rho_t::AbstractVector{Float64})
    alpha > 0.0 || return nothing
    iu = vars["u"]; iw = vars["w"]; iEt = vars["E_t"]; iv = get(vars, "v", 0)
    z_top = z[end]
    @inbounds for k in eachindex(z)
        ray = Rayleigh_damping(alpha, z[k], z_damp, z_top)
        ray == 0.0 && continue
        g = colstart + k - 1
        u = phys[g, iu, 1]; w = phys[g, iw, 1]
        du = u - tgt.U[k]
        work = (u * du) + (w * w)
        expdot[g, iu] += ray * du
        expdot[g, iw] += ray * w
        if iv > 0
            v = phys[g, iv, 1]
            dv = v - tgt.V[k]
            work += v * dv
            expdot[g, iv] += ray * dv
        end
        expdot[g, iEt] += rho_t[k] * ray * work
    end
    return nothing
end

"""
    sponge_target_work(wz, phys, colstart, iu, iv, iw, tgt, alpha, z_damp, z, rho_t)
        -> (total, forcing)

The column integrals [W/m²] of equation (1) of this file's header (what `mc_sponge_target!` puts
into `E_t`) and of the second term of (2), the work on the target wind, for the energy census.
"""
@noinline function sponge_target_work(wz::Vector{Float64}, phys::Array{Float64,3}, colstart::Int,
                                      iu::Int, iv::Int, iw::Int, tgt::SpongeWindTarget,
                                      alpha::Float64, z_damp::Float64, z::Vector{Float64},
                                      rho_t::Vector{Float64})
    total = 0.0; forcing = 0.0
    alpha > 0.0 || return (total, forcing)
    z_top = z[end]
    @inbounds for k in eachindex(z)
        ray = Rayleigh_damping(alpha, z[k], z_damp, z_top)
        g = colstart + k - 1
        u = phys[g, iu, 1]; w = phys[g, iw, 1]
        du = u - tgt.U[k]
        work = (u * du) + (w * w)
        force = tgt.U[k] * du
        if iv > 0
            v = phys[g, iv, 1]
            dv = v - tgt.V[k]
            work += v * dv
            force += tgt.V[k] * dv
        end
        total += wz[k] * (rho_t[k] * ray * work)
        forcing += wz[k] * (rho_t[k] * ray * force)
    end
    return (total, forcing)
end
