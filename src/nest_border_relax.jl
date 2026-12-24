# Relaxed child border for nested patches (OPT-IN: `options[:nest_border_relax]`,
# `numerics.nest_border_relax` = a in [0, 1)). DEFAULT 0 = the per-step RESET of the child's
# border trio to the parent's payload, the model before the option, bitwise (no key, no code
# path: `nest_border_relax_setup` returns `nothing` and `run_nested_patch` applies the parent's
# payload as before).
#
# WHY (reference/session_2026-11_psd_aerosol/nest_interface_stage0/interface_error/RESULTS.txt).
# The child's refit pins its R3X border trio (the basis functions m = -1, 0, 1 at the interface)
# to the parent's trio every step. That RESETS what the child's own dynamics did at its border
# during the step: PART 1 measured the child's pin error "Pin" to be that reset (76-100 % of its
# variance before the convective phase), not a staging or filter error. PART 2/3 (hook level,
# tools/hydrometeor_transport_proto/nest_interface/ie_p2_relax.jl) replaced the reset by
#     border trio <- (1 - a) * payload + a * (the child's own FREE-fit trio of this step's B)
# and measured, 5-9 h of the coarse TC against a moved-interface reference (zone 120-170 km,
# distance / the reset's): a = 0.5 0.96, 0.9 0.80, 0.97 0.73 (3-5x the interface wave noise),
# 0.99 UNSTABLE (x10 per half hour); a = 0.9 on the 5|10|20 km nest 0.78. Not conservative on
# its own: it trades the child's pin error for the parent's collar transfer (domain dry mass
# +3.4e-6 at 0.9 vs +2.7e-5 reset, but nest 1 +2.3e-4 vs +1.8e-4); with
# `nest_mass_refit = profile` every patch's REFIT closes to rounding and the benefit is unchanged
# (0.804).
#   MEASURED IN THE BUILD (reference/session_2026-11_psd_aerosol/nest_border_relax_build/
# RESULTS.txt, the 2-patch axisymmetric and x-z nests of test/test_nest_border_relax.jl):
#   * a relaxed border also makes the DYNAMICS non-conservative across the interface: the nest's
#     end-state change per step, which is rounding at a = 0 (<= 5e-16 of the nest), is 1.6e-10
#     (axi) / 2e-9 (x-z) at a = 0.9. `profile` closes the refit part only, so a = 0.9 + profile
#     leaves exactly that dynamics part (100-300x below a = 0.9 alone; not rounding). INFERRED
#     cause: the patches' interface fluxes cancel only when the child's border equals the
#     parent's field at the interface, which the reset guarantees and the relaxation gives up.
#   * 30 min: a = 0.9 bounded (2-dx interface noise 1.0-1.75x the reset's, x-z falling 1.75 ->
#     1.15); a = 0.97 GROWING on x-z (3 -> 7.8x); a = 0.99 blew up (axi, x-z; a sub-cycled child
#     at ts 0.25 survived 30 min at 5.7x).
#
# THE FORM. At every refit of a child patch (every child step, sub-cycled or not), for every R3X
# side, every slot (state column) v and every vertical block l (the k-modes of RiRk, the single
# block of R):
#     ahat_trio <- (1 - a) * P + a * F
#   P = the parent's trio for this step (the R3X basis conversion of the parent's border
#       coefficients, `lerp_payload!`-interpolated in time as before when the child sub-cycles)
#   F = the border trio of a = SA(B_l,v) on the FREE spline: the child's own spline of slot v
#       (same cells, quadrature, filter l_q, radial weight, and the BC of the non-interface
#       side) with every R3X side replaced by R0, B_l,v this step's B (the dynamics' end state
#       after the halo accumulation, before the mass constraint when that is on)
# The blended trio is written as an `InterfacePayload` and applied through Springsteel's
# `apply_interface_payload!` on EVERY worker of the child's group, exactly as the parent's
# payload is: the R3X basis conversion, the workers' b -> a solve honouring ahat, the trio
# donated to a grandchild, the collar evaluation sent up (child -> parent overwrite) and the
# mass constraint (`nest_mass_refit`, which then measures the pin error of the relaxed trio) all
# see the one relaxed trio. Only the per-step reset changes.
#   a is the CHILD'S OWN WEIGHT PER REFIT: the fraction of its own one-step border change the
# child keeps. The border relaxes toward the parent with an e-folding of 1/(1 - a) refits, i.e.
# tau = ts_child / (1 - a) (ts 0.5 s: a 0.5 -> 1 s, 0.9 -> 5 s, 0.97 -> 17 s, 0.99 -> 50 s).
# It is given per refit, not as a time scale, because the measured benefit tracked the number
# of refits per e-folding better than tau (PART 3 section 2: at equal tau 5 s, ts 0.5/0.25 gave
# 0.871/0.710; at equal a 0.9, 0.871/0.828). Halving the child's ts at fixed a halves tau.
#   A child with two R3X sides frees BOTH in F (the child's own fit of the step; the hook's
# definition); with one R3X side F frees that side only. On the nests `build_nest` makes every
# child has one R3X side.
#
# START AND RESTART. The relaxation carries no state of its own: P comes from the parent's
# current state (as before) and F from the child's current B, which is the checkpointed state.
#   * a COLD start (initial conditions from a CSV) pins the trio to the parent's at t = 0 as
#     before: there is no child border change yet to keep, and the hook study started that way.
#   * a RESTART from a `.jld2` checkpoint blends at t = 0 too, with F the free fit of the
#     checkpointed B: the restarted child starts from (nearly) the trio its uninterrupted run
#     used at that step, instead of a one-off reset. Nested restarts remain WARM (Euler start,
#     `run_nested_patch` carries no integrator state), as without the option.
# `a` is recorded in each patch's checkpoints and NetCDF attributes (`nest_border_relax`, only
# when the key is present, so a = 0 files are unchanged); a restart under another `a` is
# allowed and logged.
#
# SCOPE (refused, not run unverified):
#   * geometry R and RiRk (XZ and axisymmetric; this file, Springsteel's `:per_mode` payloads) and
#     RLR (per azimuthal wavenumber up to the ring-coupling cap; src/nest_border_relax_rlr.jl,
#     `:reused_3d`). RL (the 2-D rings) is REFUSED: not built.
#   * `exact_si` is REFUSED: the nested exact-SI solve imposes the R3X freeze-parent condition
#     (delta u = 0 at the interface) that assumes the pinned trio; not verified with a relaxed one.
#   * a >= 1 (no coupling of the child's border to the parent) and a < 0 are refused. a above
#     NEST_BORDER_RELAX_ADVISORY prints a one-time advisory (0.99 measured unstable); nothing
#     below 1 is capped.

"""
    NEST_BORDER_RELAX_ADVISORY

`numerics.nest_border_relax` above this value prints a one-time advisory at start-up: the
measured stable range on the coarse TC nest is a = 0.9 (stable) and 0.97 (stable, 3-5x the
interface wave noise), and a = 0.99 was UNSTABLE (interface noise x10 per half hour from 0.5 h;
interface_error/RESULTS.txt PART 3 section 1). Advisory only: nothing below 1 is refused.
"""
const NEST_BORDER_RELAX_ADVISORY = 0.95

"""
    nest_border_relax(options) -> Float64

The child's own weight per refit `a` (`options[:nest_border_relax]`; absent = 0, the per-step
reset, the default).
"""
nest_border_relax(o::AbstractDict) = Float64(get(o, :nest_border_relax, 0.0)::Real)

"""
    nest_border_relax_efold(a, ts) -> Float64

The e-folding time of the child's border toward the parent's payload, `ts / (1 - a)` (`ts` the
child's step); `ts` at a = 0 (the reset).
"""
nest_border_relax_efold(a::Real, ts::Real) = ts / (1 - a)

"""
    validate_nest_border_relax(models, metas)

Refuse an unsupported `options[:nest_border_relax]` at `build_nest`: not a finite number in
[0, 1); with a > 0, a geometry other than R/RiRk/RLR, `exact_si`, or a child interface whose
Springsteel payload scheme is not the geometry's (`:per_mode`; `:reused_3d` on RLR). `metas` are the interface metadata of the nest.
Inert at a = 0 (the default).
"""
function validate_nest_border_relax(models, metas)
    o = models[1].options
    raw = get(o, :nest_border_relax, 0.0)
    raw isa Real && isfinite(raw) || throw(ArgumentError(
        "options[:nest_border_relax] = $(repr(raw)): must be a finite number in [0, 1)"))
    a = Float64(raw)
    a < 0 && throw(ArgumentError(
        "options[:nest_border_relax] = $(a): must be in [0, 1) (the child's own weight per refit; " *
        "0 = the per-step reset to the parent's trio)"))
    a >= 1 && throw(ArgumentError(
        "options[:nest_border_relax] = $(a): must be < 1. a = 1 never relaxes the child's border " *
        "toward the parent (the border is decoupled); a = 0.99 was measured UNSTABLE on the coarse " *
        "TC nest (interface_error/RESULTS.txt PART 3)"))
    a == 0 && return nothing
    geom = models[1].grid_params.geometry
    geom in ("R", "RiRk", "RLR") || throw(ArgumentError(
        "options[:nest_border_relax] = $(a) is built for the R, RiRk (XZ, axisymmetric) and RLR " *
        "nests, got geometry \"$(geom)\". Use 0 (the reset)"))
    want = geom == "RLR" ? :reused_3d : :per_mode
    for (i, m) in enumerate(models)
        get(m.options, :exact_si, false) === true && throw(ArgumentError(
            "options[:nest_border_relax] = $(a) is not verified with exact_si (patch $(i)): the " *
            "nested exact-SI solve's interface condition assumes the pinned trio. Use 0 (the reset)"))
    end
    for meta in metas
        meta.scheme === want || throw(ArgumentError(
            "options[:nest_border_relax] = $(a): interface payload scheme :$(meta.scheme) " *
            "is not :$(want) (geometry $(geom))"))
    end
    return nothing
end

"""
    nest_border_relax_notice(models) -> Vector{String}

The one-time start-up lines of a nested run with `a > 0` (printed once by
`integrate_nested_model`; none at a = 0): the setting with its e-folding per child patch, an
ADVISORY when `a > NEST_BORDER_RELAX_ADVISORY`, and a NOTE when `nest_mass_refit` is off (the
relaxation alone does not conserve).
"""
function nest_border_relax_notice(models)
    a = nest_border_relax(models[1].options)
    a == 0 && return String[]
    lines = String[]
    ef = join(["patch $(i) $(round(nest_border_relax_efold(a, m.ts); sigdigits = 3)) s" for (i, m) in enumerate(models)
               if i < length(models)], ", ")
    push!(lines, "Scythe: numerics.nest_border_relax = $(a): the child's border trio is relaxed " *
                 "toward the parent's payload, keeping $(a) of its own free-fit trio per refit " *
                 "(e-folding 1/(1 - a) = $(round(1 / (1 - a); sigdigits = 3)) refits; child " *
                 "e-folding time ts/(1 - a): $(ef))")
    a > NEST_BORDER_RELAX_ADVISORY && push!(lines,
        "Scythe: ADVISORY: numerics.nest_border_relax = $(a) is above $(NEST_BORDER_RELAX_ADVISORY). " *
        "Measured on the coarse TC nest (interface_error/RESULTS.txt PART 3): a = 0.9 stable, " *
        "0.97 stable with 3-5x the interface wave noise, 0.99 UNSTABLE (interface noise x10 per " *
        "half hour from 0.5 h). Not refused below 1")
    # (no note when the conservative interface bookings are on: they close the books themselves)
    (nest_mass_refit_mode(models[1].options) === :off &&
     nest_interface_bookings_mode(models[1].options) === :off) && push!(lines,
        "Scythe: NOTE: numerics.nest_border_relax = $(a) with nest_mass_refit = off: the " *
        "relaxation does not conserve on its own (it trades the child's pin error for the " *
        "parent's collar transfer). Measured: nest_mass_refit = \"profile\" closes every patch's " *
        "refit to rounding with the same benefit (the smaller interface-flux mismatch of the " *
        "relaxed border's dynamics remains)")
    return lines
end

"The relaxed border of a child patch: [`NestBorderRelax`](@ref) (R, RiRk), `NestRingBorderRelax` (RLR)."
abstract type AbstractNestBorderRelax end

"""One child patch's relaxed-border data, built on the group master by [`nest_border_relax_setup`](@ref)."""
struct NestBorderRelax <: AbstractNestBorderRelax
    a::Float64
    free::Vector{CubicBSpline.Spline1D}   # per state column v: the FREE spline (R3X sides -> R0)
    sides::Vector{Symbol}                 # per parent link: the R3X side it writes
    bI::Int
    nz::Int
    nv::Int
    trio::Array{Float64,4}                # [j, l, v, link]: this step's free-fit trio
    out::Vector{InterfacePayload}         # per parent link: the blended payload
end

"""
    nest_border_free_spline(sp, freeL, freeR) -> Spline1D

The child's own spline `sp` with its left / right BC replaced by R0 (`freeL` / `freeR`): every
other parameter (cells, quadrature, filter, weight, ...) copied field by field, so the free fit
differs from the child's refit only in the freed sides.
"""
function nest_border_free_spline(sp, freeL::Bool, freeR::Bool)
    p = sp.params
    T = typeof(p)
    q = T(; (f => (f === :BCL && freeL ? CubicBSpline.R0 :
                   f === :BCR && freeR ? CubicBSpline.R0 : getfield(p, f)) for f in fieldnames(T))...)
    return CubicBSpline.Spline1D(q)
end

"""
    nest_border_relax_build(patch, a, metas[, kcs]) -> AbstractNestBorderRelax

Precompute the free splines and buffers of a child patch whose parent links carry the interface
metadata `metas` (one per R3X side). Every block of a slot must share one spline parameter set
(true of R/RiRk), the side each link writes must be R3X for every slot, and the payload layout
must be `:per_mode` with one slot per vertical block. `kcs` are the links' ring-coupling caps
(`couple_kmax`), read on RLR (src/nest_border_relax_rlr.jl).
"""
nest_border_relax_build(patch, a::Float64, metas, ::Vector{Int}) = nest_border_relax_build(patch, a, metas)
function nest_border_relax_build(patch, a::Float64, metas)
    data = patch.ibasis.data
    ndims(data) == 2 || error("nest_border_relax: the patch's i-basis is not (block x slot)")
    nz, nv = size(data)
    bI = length(data[1, 1].b)
    sides = Symbol[m.secondary_side for m in metas]
    for m in metas
        m.scheme === :per_mode || error("nest_border_relax: payload scheme :$(m.scheme) is not :per_mode")
        (m.nvars == nv && m.n_slots == nz) || error(
            "nest_border_relax: payload layout ($(m.n_slots) slots x $(m.nvars) vars) is not the " *
            "patch's ($(nz) blocks x $(nv) slots)")
    end
    freeL = :left in sides
    freeR = :right in sides
    free = CubicBSpline.Spline1D[]
    for v in 1:nv
        p = data[1, v].params
        for l in 2:nz
            data[l, v].params == p || error("nest_border_relax: slot $v block $l has other spline parameters than block 1")
            length(data[l, v].b) == bI || error("nest_border_relax: slot $v block $l has another coefficient count")
        end
        length(data[1, v].b) == bI || error("nest_border_relax: slot $v has another coefficient count")
        (freeL && !haskey(p.BCL, "R3X")) && error("nest_border_relax: slot $v's left side is not R3X")
        (freeR && !haskey(p.BCR, "R3X")) && error("nest_border_relax: slot $v's right side is not R3X")
        push!(free, nest_border_free_spline(data[1, v], freeL, freeR))
    end
    return NestBorderRelax(a, free, sides, bI, nz, nv, zeros(3, nz, nv, length(sides)),
                           [Springsteel._allocate_payload(m) for m in metas])
end

"""
    nest_border_relax_setup(patch, model, parent_links) -> AbstractNestBorderRelax or nothing

Build the relaxed border of one nest patch inside `run_nested_patch` (on the group master), or
`nothing` when `a = 0` (the default: the model without the option, bitwise) or the patch is no
child.
"""
function nest_border_relax_setup(patch, model, parent_links)
    a = nest_border_relax(model.options)
    (a == 0 || isempty(parent_links)) && return nothing
    nbr = nest_border_relax_build(patch, a, [pl.meta for pl in parent_links],
                                  Int[pl.couple_kmax for pl in parent_links])
    println("nest_border_relax: a = $(a) (child's own weight per refit), R3X sides " *
            join(string.(nbr.sides), ", ") * ", $(nbr.nv) slots x $(nest_border_relax_blocks(nbr)), " *
            "e-folding ts/(1 - a) = $(nest_border_relax_efold(a, model.ts)) s")
    return nbr
end

nest_border_relax_blocks(nbr::NestBorderRelax) = "$(nbr.nz) blocks"

"""
    nest_border_relax_free!(nbr, B)

This step's free-fit trios: for every slot v and block l, `a = SA(B_l,v)` on the free spline
and its border trio on every R3X side, into `nbr.trio`. `B` is the patch's B-array (the shared
spectral array after the halo accumulation, or the patch's spectral at t = 0). Allocation-free.
"""
@noinline function nest_border_relax_free!(nbr::NestBorderRelax, B::AbstractMatrix{Float64})
    bI = nbr.bI
    @inbounds for v in 1:nbr.nv
        sp = nbr.free[v]
        for l in 1:nbr.nz
            r0 = (l - 1) * bI
            for m in 1:bI
                sp.b[m] = B[r0 + m, v]
            end
            CubicBSpline.SAtransform!(sp)
            for (k, side) in enumerate(nbr.sides)
                o = side === :left ? 0 : bI - 3
                for j in 1:3
                    nbr.trio[j, l, v, k] = sp.a[o + j]
                end
            end
        end
    end
    return nothing
end

"""
    nest_border_relax_blend!(dest, src, nbr, k) -> dest

`dest.border = (1 - a) src.border + a trio_k` (per trio entry, slot and block), `src` the
parent's (time-interpolated) payload of link `k`, `trio_k` that side's free-fit trio from
[`nest_border_relax_free!`](@ref). Allocation-free.
"""
@noinline function nest_border_relax_blend!(dest::InterfacePayload, src::InterfacePayload,
                                            nbr::NestBorderRelax, k::Int)
    a = nbr.a
    D = dest.border; S = src.border; F = nbr.trio
    @inbounds for v in 1:nbr.nv, l in 1:nbr.nz, j in 1:3
        D[j, l, v] = (1 - a) * S[j, l, v] + a * F[j, l, v, k]
    end
    return dest
end

"Record `a` in a checkpoint `write_restart` just wrote (only where the options carry the key)."
function nest_border_relax_record!(path::AbstractString, o::AbstractDict)
    haskey(o, :nest_border_relax) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["nest_border_relax"] = nest_border_relax(o)
    end
    return nothing
end

"""
    nest_border_relax_archive(checkpoint) -> Float64

The `a` recorded in a nest patch's `.jld2` checkpoint; 0 (the reset) for a checkpoint without
the key (written with the option off or before it existed).
"""
function nest_border_relax_archive(path::AbstractString)
    JLD2.jldopen(path, "r") do f
        haskey(f, "nest_border_relax") ? Float64(f["nest_border_relax"]) : 0.0
    end
end

"""
    nest_border_relax_restart_note(checkpoint, a, patch) -> Union{String,Nothing}

A restart of nest patch `patch` from `checkpoint` under `a`: `nothing` when the archive ran the
same `a` (or the initial condition is not a `.jld2` checkpoint), else the one line
`integrate_nested_model` prints. Allowed: the relaxation carries no state (see the file header).
"""
function nest_border_relax_restart_note(path::AbstractString, a::Float64, patch::Int)
    (endswith(path, ".jld2") && isfile(path)) || return nothing
    was = nest_border_relax_archive(path)
    was == a && return nothing
    return "Scythe: nest $(patch) restarts from $(path), written under nest_border_relax = $(was); " *
           "this run applies $(a) from its first step. Allowed: the relaxation carries no state " *
           "(the trio is formed from the current B and the parent's payload every refit)"
end

"Does a patch start from a checkpoint (a restart), so the t = 0 exchange blends too?"
nest_border_relax_is_restart(model) = endswith(model.initial_conditions, ".jld2")
