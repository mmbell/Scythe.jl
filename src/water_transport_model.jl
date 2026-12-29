# water_transport_model.jl -- coupling of the sub-cell finite-volume water transport
# (src/water_transport.jl) to the moist-compressible model, `options[:water_transport] = :fv`.
#
# THE CARRIED STATE. Under :fv every transported water moment is carried as its sub-cell mean
# density on the mish, persistently, in a patch-level array (`FVWShared.state`). Its slot in
# the spline state survives only as the PROJECTED COPY: the FV state is written into `var_np1`
# at the end of each step, refitted with everything else, and the next step's `tileTransform!`
# gives its spline derivatives (the loading gradient ρ_{t,z} the dynamics read). The VALUE in
# `tile.physical` is overwritten with the FV state right after `tileTransform!`
# (`fvw_load!`), so the physics, the anchor ρ_t, the buoyancy and every census read the FV
# state; nothing is ever written back from the copy.
#
# THE STEP. Dynamics first. The column driver integrates everything as before, except that the
# FV slots' explicit tendency carries the microphysical SOURCES only (no advection, no
# divergence, no sedimentation; `_fvw_source_stage!`), and the sedimentation energy flux is
# taken out of E_t (`_fvw_capture_stage!`, which also records each moment's fall speed and
# the specific energy its falling mass carries, at state n). `var_np1` of an FV slot is then
# the post-physics state ρⁿ + Δρ_phys (Lie splitting). After every column of every tile:
#   phase A  each tile publishes ρⁿ + Δρ_phys, uⁿ, wⁿ, u^{n+1}, w^{n+1}, ρ_dⁿ, ρ_d^{n+1} and the
#            captured fall speeds/energies at its patch rows (`fvw_publish!`);
#   patch    one process diagnoses the dry-air mass fluxes from the dry density's actual
#            increment (`wt_mass_closure!`) and runs SSP-RK3 over the whole patch
#            (`fvw_transport!`); no halo is needed because the patch arrays are shared; at the
#            end of it (after advection, sedimentation and the implicit diffusion) the numerical
#            trace floor (`options[:wt_trace_floor]`, default on; `wt_trace_floor!`) zeroes every
#            condensate family whose lead is below eps(Float64)·ρ_d^{n+1}, so the carried state
#            never holds sub-machine-precision condensate (2026-12-04);
#   phase B  each tile writes the new FV state into `var_np1`, adds the sedimentation energy
#            increment to E_t and books the surface water flux in the census (`fvw_store!`),
#            then the spline refit runs as before.
#
# THE GEOMETRY. The Cartesian x-z slice (`moist_compressible_XZ`) and the axisymmetric r-z
# cylinder (`moist_compressible_axisym`, the RiRk grid read as radius-height). The cylinder runs
# the same kernels in the cylindrical metric (`WTAxis(...; cylindrical = true)`: volumes
# ω_q Δ r h_k per radian, radial face areas r_f h_k, zero on the axis), so the closure, the
# transport, the sedimentation and the census totals are r-weighted exactly as the model's own
# quadrature (`_eb_horizontal_weight`). The 3-D Cartesian box (`moist_compressible_RRR`, the RRR
# grid) runs the tensor x-y-z sub-cells (`WTGrid(ax, ay, az)`): the patch rows are the RRR mish
# order, so the tile windows, the publish/store maps and every per-row loop are unchanged; the
# aux array gains the y wind at n and n+1 (`FVW_V0`, `FVW_V1`) for the y first guess. The 3-D
# cylinder (`moist_compressible_RLR`, condensate modes only) runs the ring-wise grid of
# src/water_transport_rlr.jl
# (`WTRingGrid`: the mish columns are the cells, WENO-Z on the rings, the mortar in radius, DG-P2
# or FV in z), its rows the RLR mish order (z, then the ring's points, then r), the aux array
# with the azimuthal wind for the azimuthal first guess.
#
# THE DRY-DENSITY REFERENCE. The closure's increment is ρ_d^{n+1,pre} − ρ_d^{n,pre}, between
# successive PRE-refit dry densities, so the FV transport tracks the sequence of pre-refit dry
# densities exactly and the refit of ρ_d is included (design note, "including the refit"). The
# physics then reads q = ρ_k/ρ_d^{post}: a fixed one-refit offset, not an accumulating drift.

"""
    water_transport_mode(options) -> Symbol

`options[:water_transport]`:

* `:spline` — the default: every water slot is a spline slot with the per-step refit.
* `:fv_condensate` — **the working configuration**: the condensate moments (cloud, rain mass and
  number, the twelve ice moments) carried by sub-cell finite volume; the vapor stays a spline
  slot with Q_ss and the dry dynamics.
* `:dg_condensate` — the same with DG-P2 sub-cell fluxes and the a posteriori FV fallback.
* `:fv`, `:dg` — EXPERIMENTAL: all water, the vapor included, on FV / DG. The prognostic Q_ss
  (still a spline slot, transported with the thermodynamics) then decouples from the FV vapor's
  supersaturation: max |Q_ss − (ρ_v − ρ_vs)| measured 2–4e-3 kg/m³ against 1e-4 with the vapor
  on splines (2-h O01, RH up to 1.39 where Q_ss says subsaturated), and the condensation
  closure reads Q_ss. A one-time warning is issued at setup.

Anything else is an error.
"""
function water_transport_mode(options)
    m = get(options, :water_transport, :spline)
    m isa AbstractString && (m = Symbol(m))
    m === :spline && return :spline
    m === :fv && return :fv
    m === :fv_condensate && return :fv_condensate
    m === :dg && return :dg
    m === :dg_condensate && return :dg_condensate
    error("options[:water_transport] must be :spline, :fv_condensate, :dg_condensate, :fv or :dg " *
          "(the last two experimental), got $(repr(m))")
end

"""
    water_transport_fv(options) -> Bool

True when any water is carried by the finite-volume transport (`:fv`, all water including the
vapor, experimental), or `:fv_condensate`/`:dg_condensate` (the condensate moments only, the
vapor a spline slot; the working configuration).
"""
water_transport_fv(options) = water_transport_mode(options) !== :spline

"""
    water_transport_default(equation_set, geometry, npatches[, options, physical_params];
                            keyname = k -> "options[:\$k]") -> (mode, reasons)

The v2.0.0 DEFAULT condensate transport (author's decision of 2026-12-06: DG is the default;
the spline water is not for realistic simulations): `:dg_condensate` wherever the FV/DG
transport is implemented -- `moist_compressible_XZ` or `_axisym` on RiRk or
`moist_compressible_RLR` on RLR (one patch, or a nest: the FV/DG condensate crosses the
interfaces through the nest condensate register, [`nest_fvw_refusals`](@ref)), or
`moist_compressible_RRR` on RRR, one patch -- and, when `options`/`physical_params` are given,
nothing in them is refused with it ([`fvw_option_refusals`](@ref) evaluated as if
`options[:water_transport] = :dg_condensate`). Otherwise `:spline`, with `reasons` naming every
cause (`keyname` spells an option key the way the caller's user sees it). The RLR cylinder is on
the default on one patch as on a nest, horizontal water mixing included (one patch was opt-in, its
`auto` the spline water, until 2026-12-22; a checkpoint of such a run needs
`water_transport = "spline"`, [`condensate_checkpoint_check`](@ref)). The spline fallback is a
stopgap.

This resolves a DEFAULT only: an explicit `:dg_condensate`/`:fv_condensate` request where the
transport is not built is still refused (`validate_water_transport`, `mc_fvw_tile`). The library
`options` default stays `:spline` ([`water_transport_mode`](@ref)); the run configuration's
`numerics.water_transport = "auto"` and the O01 benchmarks call this.
"""
function water_transport_default(equation_set::AbstractString, geometry::AbstractString,
                                 npatches::Integer, options = nothing,
                                 physical = Dict{Symbol,Float64}();
                                 keyname = k -> "options[:$(k)]")
    reasons = String[]
    rings = fvw_rings(equation_set)
    (equation_set == "moist_compressible_XZ" || fvw_cylindrical(equation_set) ||
     fvw_threeD(equation_set) || rings) ||
        push!(reasons, "equation set $(equation_set): the FV/DG condensate transport is built for " *
              "moist_compressible_XZ, moist_compressible_axisym, moist_compressible_RRR and " *
              "moist_compressible_RLR only")
    (geometry == "RiRk" || (geometry == "RRR" && fvw_threeD(equation_set)) || (geometry == "RLR" && rings)) ||
        push!(reasons, "grid geometry $(geometry): the sub-cells are the B-spline mish in every " *
              "direction (RiRk, or RRR for the 3-D box) or in radius and height (RLR for the 3-D cylinder)")
    # nests: the FV/DG condensate crosses the interfaces through the nest condensate register
    # (src/water_transport_nest.jl) on the slice and the cylinder; what it does not build is
    # named by `nest_fvw_refusals`
    if npatches > 1
        o = options === nothing ? Dict{Symbol,Any}() : Dict{Symbol,Any}(options)
        o[:water_transport] = :dg_condensate
        for (k, why) in nest_fvw_refusals(equation_set, geometry, o, physical)
            push!(reasons, "$(npatches) patches" * (k === :water_transport ? "" : ", $(keyname(k))") *
                  ": $(why)")
        end
    end
    if options !== nothing
        trial = merge(Dict{Symbol,Any}(options), Dict{Symbol,Any}(:water_transport => :dg_condensate))
        for (k, why) in fvw_option_refusals(equation_set, trial, physical)
            k === :water_transport && continue          # the equation set, said above
            push!(reasons, "$(keyname(k)): $(why)")
        end
    end
    return (mode = isempty(reasons) ? :dg_condensate : :spline, reasons = reasons)
end

"""
    fvw_option_refusals(equation_set, options, physical_params) -> Vector{Pair{Symbol,String}}

Every reason the FV water path cannot run the configuration `options`/`physical_params` of
`equation_set`, as `option key => reason` pairs (empty = runnable, and empty under `:spline`).
ONE list for both places that refuse: the tile setup (`mc_fvw_tile`, which also checks what
only a built tile can show: the grid type and the reference cloud) and the config build
(`validate_water_transport`, which names the config field that owns each key), so the two
cannot disagree about what is supported.
"""
function fvw_option_refusals(equation_set::AbstractString, o, pp)
    r = Pair{Symbol,String}[]
    mode = water_transport_mode(o)
    mode === :spline && return r
    fv_vapor = mode === :fv || mode === :dg
    fvw_cylindrical(equation_set) || equation_set == "moist_compressible_XZ" ||
        equation_set == "moist_compressible_RRR" || fvw_rings(equation_set) ||
        push!(r, :water_transport => "only the Cartesian x-z set moist_compressible_XZ, the " *
              "axisymmetric set moist_compressible_axisym, the 3-D Cartesian box " *
              "moist_compressible_RRR and the 3-D cylinder moist_compressible_RLR are supported " *
              "(got $(equation_set))")
    # The RLR cylinder carries the condensate only (the vapor stays a spline slot).
    (fvw_rings(equation_set) && fv_vapor) &&
        push!(r, :water_transport => "on moist_compressible_RLR only the condensate is carried by " *
              "the ring-wise transport (use :$(mode === :dg ? "dg_condensate" : "fv_condensate"))")
    condensate_transform_mode(o) === :none ||
        push!(r, :condensate_transform => "needs options[:condensate_transform] = :none (the FV slot IS the density)")
    rain_transform_mode(o) === :none || push!(r, :rain_transform => "needs options[:rain_transform] = :none")
    get(o, :rain_moments, 1) == 2 && rain_number_transform_mode(o) !== :none &&
        push!(r, :rain_number_transform => "needs options[:rain_number_transform] = :none")
    ice_microphysics(o) === :ishmael && ice_transform_mode(o) !== :none &&
        push!(r, :ice_transform => "needs options[:ice_transform] = :none")
    get(o, :si_water_slots, :none) === :none ||
        push!(r, :si_water_slots => "needs options[:si_water_slots] = :none (the FV transport carries the full vertical flux)")
    get(o, :horizontal_semiimplicit, false) === true &&
        push!(r, :horizontal_semiimplicit => "horizontal SI is not supported")
    get(o, :exact_si, false) === true && push!(r, :exact_si => "exact SI is not supported")
    get(o, :lobe_relaxation, false) === true &&
        push!(r, :lobe_relaxation => "lobe relaxation has no meaning without a transform")
    # Horizontal water mixing: the FV/DG condensate is mixed by the sub-cell face-flux diffusion
    # inside the patch step (`wt_horizontal_diffusion!`), the spline vapor by its own leg. With
    # the vapor on FV/DG as well (experimental :fv/:dg) the vapor has no horizontal leg.
    fv_vapor && get(pp, :Khdiff_water, 0.0) != 0.0 &&
        push!(r, :Khdiff_water => "horizontal water mixing with the vapor on FV/DG is not built " *
              "(the FV horizontal diffusion carries the condensate only; use :$(mode === :dg ?
              "dg_condensate" : "fv_condensate"))")
    get(o, :louis_bl, false) === true &&
        push!(r, :louis_bl => "the Louis boundary layer is not coupled to the FV water")
    # MYNN: its eddy diffusivity mixes the FV condensate by the implicit vertical diffusion
    # inside the patch step (`wt_vertical_diffusion!`); MYNN keeps the vapor leg and skips
    # its condensate legs. Every moment of a family is mixed with the one K.
    if get(o, :mynn, false) === true
        fv_vapor &&
            push!(r, :mynn => "MYNN is coupled to the FV condensate only; with the vapor on FV " *
                  "(:$(mode)) its vapor leg would act on the projected copy (use :fv_condensate)")
        get(o, :mynn_edmf, 0) == 1 &&
            push!(r, :mynn_edmf => "the MYNN mass-flux plumes are not coupled to the FV water " *
                  "(their cloud leg would act on the projected copy)")
        get(o, :mynn_mix_numbers, true) === false &&
            push!(r, :mynn_mix_numbers => "the FV diffusion mixes every moment of a family with " *
                  "one K (mixing the rain mass without its number would move the mean drop size)")
        mynn_wc = get(o, :mynn_water_carry, :flux)
        mynn_wc isa AbstractString && (mynn_wc = Symbol(mynn_wc))
        mynn_wc === :flux ||
            push!(r, :mynn_water_carry => "needs options[:mynn_water_carry] = :flux (the FV " *
                  "condensate's energy is carried by its own face fluxes)")
    end
    get(o, :water_budget_trace, 0) != 0 &&
        push!(r, :water_budget_trace => "water_budget_trace reads the spline advection")
    get(o, :rain_number_budget, 0) != 0 &&
        push!(r, :rain_number_budget => "rain_number_budget reads the spline advection")
    fv_vapor && vapor_transform_mode(o) !== :none &&
        push!(r, :vapor_transform => "needs options[:vapor_transform] = :none (the FV vapor IS " *
              "the density); or use :fv_condensate to keep the vapor a spline slot")
    return r
end

"""
    nest_fvw_refusals(equation_set, geometry, options, physical_params) -> Vector{Pair{Symbol,String}}

What the nest condensate register (src/water_transport_nest.jl) does not build, for a NESTED run
whose `options[:water_transport]` is FV/DG, as `option key => reason` pairs (empty = runnable;
empty under `:spline`). On top of [`fvw_option_refusals`](@ref), which every patch's tile setup
applies as on one patch: the register is built for the x-z slice and the axisymmetric cylinder
on RiRk and for the 3-D cylinder on RLR, there per mortar segment (src/water_transport_rlr_nest_model.jl),
horizontal water mixing included (src/water_transport_nest_mix.jl, src/water_transport_rlr_nest_mix.jl);
RRR is not nested; and the experimental all-water modes (the vapor on FV/DG) are not taken across nests.
"""
function nest_fvw_refusals(equation_set::AbstractString, geometry::AbstractString, o, pp)
    r = Pair{Symbol,String}[]
    mode = water_transport_mode(o)
    mode === :spline && return r
    tensor = (equation_set == "moist_compressible_XZ" || fvw_cylindrical(equation_set)) && geometry == "RiRk"
    rings = fvw_rings(equation_set) && geometry == "RLR"
    (tensor || rings) ||
        push!(r, :water_transport => "the nest condensate register (FV/DG condensate across nest " *
              "interfaces) is built for moist_compressible_XZ and moist_compressible_axisym on " *
              "RiRk and for moist_compressible_RLR on RLR only (got $(equation_set) on $(geometry))")
    (mode === :fv || mode === :dg) &&
        push!(r, :water_transport => "the experimental all-water :$(mode) (the vapor on FV/DG) is " *
              "not taken across nest interfaces; use :$(mode === :dg ? "dg" : "fv")_condensate")
    return r
end

"""
    fvw_cylindrical(equation_set) -> Bool

True for the axisymmetric set, whose FV water runs in the cylindrical metric (the RiRk grid's
first direction is the radius).
"""
fvw_cylindrical(equation_set::AbstractString) = equation_set == "moist_compressible_axisym"

"""
    fvw_rings(equation_set) -> Bool

True for the 3-D cylinder (`moist_compressible_RLR`), whose condensate runs on the ring-wise
sub-cell grid ([`WTRingGrid`](@ref), src/water_transport_rlr.jl).
"""
fvw_rings(equation_set::AbstractString) = equation_set == "moist_compressible_RLR"

"""
    mc_fvw_tile(model, tile, ref_state) -> FVWTile

Setup path. The tile's FV water record under `options[:water_transport] = :fv`, an inactive
`FVWTile()` otherwise. Refuses every configuration the FV path does not support rather than
running it wrongly ([`fvw_option_refusals`](@ref), plus the grid type and the reference cloud).
"""
function mc_fvw_tile(model::ModelParameters, tile, ref_state, ref_diag = nothing)
    uses_pressure_reference(model.equation_set) || return FVWTile()
    mode = water_transport_mode(model.options)
    fallout_heating_on(model.options)      # refuses an explicit `true` on spline water
    mode === :spline && return FVWTile()
    fv_vapor = mode === :fv || mode === :dg
    fv_vapor && @warn("options[:water_transport] = :$(mode) is EXPERIMENTAL: the vapor on FV " *
                      "decouples from the spline-carried Q_ss the condensation reads (measured " *
                      "max |Q_ss - (rho_v - rho_vs)| 2-4e-3 kg/m3 against 1e-4 with the vapor on " *
                      "splines). The working configuration is :fv_condensate (or :dg_condensate).",
                      maxlog = 1)
    o = model.options
    refuse(msg) = error("options[:water_transport] = :$(water_transport_mode(o)): " * msg)
    rs = fvw_option_refusals(model.equation_set, o, model.physical_params)
    isempty(rs) || refuse(join(last.(rs), "; "))
    (tile isa RiRk_Grid || tile isa RRR_Grid || (tile isa RLR_Grid && fvw_rings(model.equation_set))) ||
        refuse("only the RiRk grid, the RRR box and the RLR cylinder are supported (got $(typeof(tile)))")
    rho_cbar = view(Springsteel.ref_rho_c(ref_state), :, 1)
    all(iszero, rho_cbar) || refuse("needs a zero reference cloud ρ̄_c (the FV cloud is a total)")
    vars = model.grid_params.vars
    IS = mc_slots(model)
    slots = Int[]; names = String[]; families = Vector{Int}[]
    push!(slots, mc_slot(vars, "rho_c")); push!(names, "rho_c"); push!(families, [1])
    push!(slots, mc_slot(vars, "rho_r")); push!(names, "rho_r")
    if IS.n_r > 0
        push!(slots, IS.n_r); push!(names, "n_r"); push!(families, [2, 2 + 1])
    else
        push!(families, [2])
    end
    if ice_registered(IS)
        for k in 1:3
            sl = ice_slots(IS, k)
            m0 = length(slots)
            for (j, nm) in enumerate(("q", "n", "a", "c"))
                push!(slots, sl[j]); push!(names, "i$(k)_$(nm)")
            end
            push!(families, collect((m0 + 1):(m0 + 4)))
        end
    end
    vap = 0
    if fv_vapor
        ref_diag === nothing && refuse("the vapor needs the reference diagnostics (rho_vbar)")
        push!(slots, IS.rho_v); push!(names, "rho_v"); vap = length(slots)
        push!(families, [vap])
    end
    nmom = length(slots)
    kDim = model.grid_params.kDim
    ref = zeros(kDim, nmom)
    vap > 0 && (ref[:, vap] .= ref_diag.rho_vbar)
    # capture columns: a fall speed for every sedimenting moment, then the liquid and ice
    # specific energies
    wcol = zeros(Int, nmom); ecol = zeros(Int, nmom)
    nc = 0
    for m in 2:nmom                       # cloud (m = 1) and vapor do not fall
        m == vap && continue
        nc += 1; wcol[m] = nc
    end
    e_liq = nc + 1; e_ice = nc + 2
    ecol[2] = e_liq
    for m in 1:nmom
        (startswith(names[m], "i") && endswith(names[m], "_q")) && (ecol[m] = e_ice)
    end
    # horizontal water mixing: one more capture column, the diffusivity of the step
    khcol = get(model.physical_params, :Khdiff_water, 0.0) != 0.0 ? e_ice + 1 : 0
    cap = zeros(size(tile.physical, 1), max(e_ice, khcol))
    cl, ci = cec_constants(o)
    return FVWTile(true, nmom, slots, wcol, ecol, cap, names, families, ref, vap,
                   zeros(size(tile.physical, 1), nmom), khcol, cl, ci,
                   [_cec_moment(nm, cl, ci) for nm in names], vars["E_t"], _fallout_kind.(names))
end

"""
    _fvw_capture_stage!(fv, colstart, z, precipitation, rain_2m, ice_on, Tk, ke, Vt, Vtn,
                        Vice, sedz) -> nothing

Column stage, after `_ice_stage!`. Records every moment's fall speed (positive downward; the
model's columns hold the signed, upward-positive speeds) and the specific energies
`C_pv T − L + ke + gz` carried by falling liquid and ice, at state n, into `fv.cap` (less the
constants `c_l`, `c_i` the condensate energy carriage takes off the E_t slot, so that every energy
ledger formed with them is the slot's); then zeroes
the fitted sedimentation divergences and their energy partners so that neither the FV slots nor
E_t receive a spline sedimentation term (the FV transport applies both, from one ledger).
"""
@noinline function _fvw_capture_stage!(fv::FVWTile, colstart::Int, z,
                                       precipitation::Bool, rain_2m::Bool, ice_on::Bool,
                                       Tk::Vector{Float64}, ke::Vector{Float64},
                                       Vt::Vector{Float64}, Vtn::Vector{Float64},
                                       Vice::NTuple{6,Vector{Float64}},
                                       sedz::NTuple{4,Vector{Float64}})
    cap = fv.cap
    n = length(Tk)
    g0 = colstart - 1
    nm = fv.nmom
    cl = fv.cl; ci = fv.ci
    @inbounds for k in 1:n
        T = Tk[k]; kz = ke[k] + gravity * z[k]
        cap[g0+k, fv.ecol[2]] = ((Cpv * T) - L_v(T) + kz) - cl
        ice_on && (cap[g0+k, fv.ecol[2]+1] = ((Cpv * T) - L_s(T) + kz) - ci)
    end
    # rain
    _fvw_put_speed!(cap, fv.wcol[2], g0, precipitation ? Vt : nothing, n)
    m = 3
    if rain_2m
        _fvw_put_speed!(cap, fv.wcol[m], g0, precipitation ? Vtn : nothing, n)
        m += 1
    end
    if ice_on
        for (Vm, Vn) in ((Vice[1], Vice[2]), (Vice[begin+2], Vice[4]), (Vice[5], Vice[6]))
            _fvw_put_speed!(cap, fv.wcol[m], g0, Vm, n)       # mass
            _fvw_put_speed!(cap, fv.wcol[m+1], g0, Vn, n)     # number
            _fvw_put_speed!(cap, fv.wcol[m+2], g0, Vm, n)     # a (mass-weighted)
            _fvw_put_speed!(cap, fv.wcol[m+2+1], g0, Vm, n)   # c (mass-weighted)
            m += 4
        end
    end
    m - 1 == nm - (fv.vapor > 0) || error("FV water capture: moment count mismatch ($(m - 1) vs $(nm))")
    fill!(sedz[1], 0.0); fill!(sedz[2], 0.0)
    if ice_on
        fill!(sedz[begin+2], 0.0); fill!(sedz[4], 0.0)
    end
    return nothing
end

"""
    _fvw_khh_put!(cap, khcol, colstart, K, Sc_t) -> nothing

Column stage, in the horizontal water-mixing block of `mc_driver!`: the horizontal water
diffusivity of this column at state n, `K/Sc_t` (`K` the Smagorinsky vector of the column, or
the constant, already divided, with `Sc_t = 1.0`), into the capture column `khcol` of `cap`.
The patch step reads it as the face-flux diffusion's K ([`wt_horizontal_diffusion!`](@ref)).
Plain arrays across the call (the `mc_water_mixing!` compile-cost rule).
"""
@noinline function _fvw_khh_put!(cap::Matrix{Float64}, khcol::Int, colstart::Int,
                                 K::Vector{Float64}, Sc_t::Float64)
    g0 = colstart - 1
    @inbounds for k in eachindex(K)
        cap[g0+k, khcol] = K[k] / Sc_t
    end
    return nothing
end
@noinline function _fvw_khh_put!(cap::Matrix{Float64}, khcol::Int, colstart::Int,
                                 K::Float64, Sc_t::Float64, n::Int)
    g0 = colstart - 1
    @inbounds for k in 1:n
        cap[g0+k, khcol] = K / Sc_t
    end
    return nothing
end

@inline function _fvw_put_speed!(cap, c::Int, g0::Int, V, n::Int)
    if V === nothing
        @inbounds for k in 1:n
            cap[g0+k, c] = 0.0
        end
        return nothing
    end
    @inbounds for k in 1:n
        w = -V[k]
        w >= 0.0 || error("FV water: a fall speed is upward ($(V[k]) m/s at level $(k)); " *
                          "the model's sign convention is negative-downward")
        cap[g0+k, c] = w
    end
    return nothing
end

"""
    _fvw_source_stage!(expdot, fv, colstart, ice_on, rain_2m, AUTO_COLL, ICE_C, ICE_R, NR_SRC,
                       ICE_NR, srcs) -> nothing

Column stage, after the water slots are assembled. Replaces each FV slot's explicit tendency by
its microphysical sources alone — what the slot's equation has once advection, divergence and
sedimentation have moved to the FV transport. Transforms are refused under :fv, so every
Jacobian is 1 and the sources enter unscaled.
"""
@noinline function _fvw_source_stage!(expdot::Matrix{Float64}, fv::FVWTile, colstart::Int,
                                      ice_on::Bool, rain_2m::Bool, AUTO_COLL::Vector{Float64},
                                      ICE_C::Vector{Float64}, ICE_R::Vector{Float64},
                                      NR_SRC::Vector{Float64}, ICE_NR::Vector{Float64},
                                      srcs::NTuple{12,Vector{Float64}})
    n = length(AUTO_COLL)
    g0 = colstart - 1
    sc = fv.slots[1]; sr = fv.slots[2]
    @inbounds for k in 1:n
        expdot[g0+k, sc] = -AUTO_COLL[k] + (ice_on ? ICE_C[k] : 0.0)
        expdot[g0+k, sr] = AUTO_COLL[k] + (ice_on ? ICE_R[k] : 0.0)
    end
    m = 3
    if rain_2m
        snr = fv.slots[m]
        @inbounds for k in 1:n
            expdot[g0+k, snr] = NR_SRC[k] + (ice_on ? ICE_NR[k] : 0.0)
        end
        m += 1
    end
    if ice_on
        for j in 1:12
            sl = fv.slots[m+j-1]; src = srcs[j]
            @inbounds for k in 1:n
                expdot[g0+k, sl] = src[k]
            end
        end
    end
    # The vapor (`:fv`): what is left of its explicit tendency once advection and divergence
    # moved to the FV transport is nothing, in the configurations :fv admits. The only other
    # writers of `expdot[rv]` are the boundary layers (refused under :fv); the phase changes
    # reach the vapor as the exponential integrator's direct increment (`etd_dv`, added to
    # `var_np1` after `_fvw_euler_sources!`); and the exchange/refit-partner closures that
    # `explicit_timestep` writes into `var_np1[rv]` act on transform gaps that are zero with every
    # transform :none — and `_fvw_euler_sources!` re-forms `var_np1[rv]` after them, so a
    # non-zero one would be dropped. Measured: the O01 domain water budget under :fv closes to
    # 1e-12 relative over 1-2 h (the census line), which it could not if any vapor source were
    # dropped here.
    if fv.vapor > 0
        sv = fv.slots[fv.vapor]
        @inbounds for k in 1:n
            expdot[g0+k, sv] = 0.0
        end
    end
    return nothing
end

"""
    _fvw_euler_sources!(var_np1, physical, expdot, fv, colstart, colend, ts) -> nothing

After `explicit_timestep`: every FV slot's `var_np1` is re-formed as `ρⁿ + Δt·Sⁿ` from the
source-only tendency `_fvw_source_stage!` assembled, replacing the AB3 combination. `ρⁿ` is the
carried state (`fv.raw`, the value the rates were computed from). The
microphysical sinks are REALIZED rates (the J₀ donor realization of each donor's shared
conductance), so one forward-Euler step of them, plus the exponential-integrator increments
`relaxation_adjustment_qss!` applies next, cannot overdraw a donor; the AB3 combination of the
same rates can (its −16/12 weight carries an older, larger sink onto a donor that transport has
since depleted). The p and E_t legs of the same processes keep their AB3 integration, an
O(Δt²) per-step mismatch documented in the implementation note.

Under the condensate energy carriage the E_t slot takes `−Σ_k c_k (ρ_k* − ρ_k^n)` of the same
realized increments, so the total energy is what the explicit step made it.
"""
@noinline function _fvw_euler_sources!(var_np1::AbstractMatrix, physical::AbstractArray,
                                       expdot::AbstractMatrix, fv::FVWTile, colstart::Int,
                                       colend::Int, ts::Float64)
    kDim = size(fv.ref, 1)
    @inbounds for m in 1:fv.nmom
        s = fv.slots[m]
        for g in colstart:colend
            var_np1[g, s] = fvw_euler_value(fv.raw[g, m], fv.ref[mod1(g, kDim), m],
                                            expdot[g, s], ts)
        end
    end
    if fv.cl != 0.0
        ie = fv.iE
        @inbounds for m in 1:fv.nmom
            c = fv.ecar[m]
            c == 0.0 && continue
            s = fv.slots[m]
            for g in colstart:colend
                d = var_np1[g, s] - (fv.raw[g, m] - fv.ref[mod1(g, kDim), m])
                d == 0.0 || (var_np1[g, ie] -= c * d)
            end
        end
    end
    return nothing
end

"""
    fvw_euler_value(raw, ref, S, ts) -> Float64

One FV slot's forward-Euler source step in the slot's own arithmetic, `(raw − ref) + ts·S`
(the `var_np1` convention; the post-physics value is that plus `ref`). Bitwise that, except
where a non-negative carried `raw` would land below zero through the LAST ROUNDINGS of a sink
that takes the whole reservoir (a saturated `J₀`, κΔt ≫ 1: measured on the FV RCE run, a rain
of 7.1e-12 taken to −8.1e-28 by an ice stage that converted all of it): then the source RATE
is moved toward zero by ulps (at most 8, as [`reservoir_ulp_guard`](@ref)) until the value is
`≥ 0`. A draw past the reservoir by more than rounding, a carried negative, and every source
are left exactly as they are. The ice stage's own guard (`ice_stage_ulp_scale`) cannot see
this arithmetic — it is formed on `ρ_d·q` and before the fold — so the completion sits where
the update is formed. (The E_t and p partners keep their AB3 integration of the unmoved rate,
the O(Δt²) mismatch documented above; this moves it by at most 8 ulps of the rate.)
"""
@inline function fvw_euler_value(raw::Float64, ref::Float64, src::Float64, ts::Float64)
    v = (raw - ref) + ts * src
    (raw >= 0.0 && src < 0.0 && v + ref < 0.0) || return v
    s = src
    for _ in 1:8
        s = nextfloat(s)
        w = (raw - ref) + ts * s
        w + ref >= 0.0 && return w
    end
    return v
end

# ── The patch-level state ─────────────────────────────────────────────────────────────────

_fvw_is_mass(name) = name == "rho_v" || name == "rho_c" || name == "rho_r" || endswith(name, "_q")

# aux columns
const FVW_U0 = 1
const FVW_W0 = 2
const FVW_U1 = 3
const FVW_W1 = 4
const FVW_RD0 = 5
const FVW_RD1 = 6
const FVW_KH = 7        # the boundary layer's eddy diffusivity K_h at n (0 without MYNN)
const FVW_NAUX = 7
# the 3-D box only (its aux has FVW_NAUX3 columns; the slice's keeps FVW_NAUX)
const FVW_V0 = 8
const FVW_V1 = 9
const FVW_NAUX3 = 9

"""
    fvw_threeD(equation_set) -> Bool

True for the 3-D Cartesian box (`moist_compressible_RRR`), whose FV water runs on the tensor
x-y-z sub-cells (`WTGrid(ax, ay, az)`).
"""
fvw_threeD(equation_set::AbstractString) = equation_set == "moist_compressible_RRR"


"""
    FVWNestLink

One nest interface of a nested patch's FV/DG condensate (the register's model side;
src/water_transport_nest.jl). `role` is this patch's role there: `:parent` (its collar is frozen
and holds the child's state restricted onto it, `coll`; its face's mass flux is decided here;
`adj` are its sub-columns of the cell next to the interface, sent down as the child's ghost) or
`:child` (one ghost cell of its own resolution is frozen, prolonged from the parent's adjacent cell
at the window's start `blk0` and end `blk1` through `ovg`; `ovr` restricts this patch onto the
parent's collar). `sent`/`received` are the content (mass moments, per metre of y or per radian)
booked out of and delivered into this patch through the face since the run started, `lastsent`
the content of the latest message sent (a child's: in transit until its parent's next step).
"""
mutable struct FVWNestLink
    role::Symbol
    side::Symbol
    face::WTOpenFace
    blk0::Array{Float64,3}
    blk1::Array{Float64,3}
    scr::Array{Float64,3}
    ovg::Union{Nothing,WTOverlap}
    ovr::Union{Nothing,WTOverlap}
    coll::Array{Float64,3}
    adj::UnitRange{Int}
    sent::Float64
    received::Float64
    lastsent::Float64
    # the horizontal water mixing's exchange at this face (`nothing` with the mixing off)
    mix::Union{Nothing,FVWNestMix}
end

"""
    FVWNest

The nest cut of a patch's FV/DG condensate grid: the kernel's cut `op` ([`WTOpen`](@ref)), the
interfaces `links` (in the order of the nested driver's parent links, then its child links), the
ghost sub-columns left of the patch's own (`col0`; FV column = patch column + `col0`), the FV-sized
start and end dry densities of the closure (`raf`, `rbf`, frozen columns included), the child's
window fraction `theta` at the start of its current step, and the content in transit TO this
patch (a parent: the child's outflow it delivers over its next step), at the latest receipt.
"""
mutable struct FVWNest
    op::WTOpen
    links::Vector{FVWNestLink}
    col0::Int
    raf::Matrix{Float64}
    rbf::Matrix{Float64}
    theta::Float64
    transit::Float64
    ismass::Vector{Bool}
    # the patch transport's own water budget through the register, per step: the active
    # columns' water after the step minus before (post-physics), less the delivered inflow and
    # plus the booked outflow, the ground flux and the trace floor's removal; its largest
    # magnitude relative to the patch's water (`res_max`) -- rounding when the register closes
    pre::Float64
    io0::Float64
    res_max::Float64
    # the links' diffusive exchanges, in the order of `op.faces` (empty with water mixing off)
    mixes::Vector{WTNestMix}
end

"""
    FVWRingNestLink

[`FVWNestLink`](@ref) on the RLR cylinder (src/water_transport_rlr_nest_model.jl): the face's books are
per mortar segment ([`WTRingOpenFace`](@ref)). The FV grid's frozen row next to the junction carries the
OTHER patch's ring, so a parent holds two restrictions of its child: `coll` onto that row (the
limiter neighbour) and `mcoll` onto its own collar rings, the patch columns `mcols` (what its physics
and projected copy read). `adj` are a parent's active columns of the cell next to the junction, sent
down as the child's ghost source; `fw` its first-guess weights at the face from its own rings, the patch
columns `gcols`, whose dry mass flux `rhou` holds. A child's `ovg`, `ovr`, `ovm` remap the parent's cell
onto its ghost row and its own state onto the parent's frozen row and collar rings. `mix` is the
horizontal water mixing's exchange there (src/water_transport_rlr_nest_mix.jl), `nothing` with it off.
"""
mutable struct FVWRingNestLink
    role::Symbol
    side::Symbol
    face::WTRingOpenFace
    blk0::Array{Float64,3}
    blk1::Array{Float64,3}
    scr::Array{Float64,3}
    ovg::Union{Nothing,WTOverlap}
    ovr::Union{Nothing,WTOverlap}
    ovm::Union{Nothing,WTOverlap}
    fcols::UnitRange{Int}
    coll::Array{Float64,3}
    mcols::UnitRange{Int}
    mcoll::Array{Float64,3}
    adj::UnitRange{Int}
    fw::Union{Nothing,WTRingFaceWeights}
    gcols::UnitRange{Int}
    rhou::Matrix{Float64}
    sent::Float64
    received::Float64
    lastsent::Float64
    mix::Union{Nothing,FVWRingNestMix}
end

"""
    FVWRingNest

[`FVWNest`](@ref) on the RLR cylinder. Every frozen FV column is on the other patch's ring and is no
patch column; an ACTIVE FV column `i` is patch column `i - col0` (`col0` is negative when the
patch's own collar rings inside its active ones hold more points than the frozen cell).
"""
mutable struct FVWRingNest
    op::WTRingOpen
    links::Vector{FVWRingNestLink}
    col0::Int
    raf::Matrix{Float64}
    rbf::Matrix{Float64}
    theta::Float64
    transit::Float64
    ismass::Vector{Bool}
    pre::Float64
    io0::Float64
    res_max::Float64
    mixes::Vector{WTRingNestMix}
end

"""
    FVWPatch

The patch-level transport problem, held by the one process that runs it: the sub-cell grid,
the workspace, the shared arrays, the previous pre-refit dry density and the run's census.
"""
mutable struct FVWPatch{A,WK<:WTAbstractWork}
    sh::FVWShared{A}
    ref::Matrix{Float64}          # (kDim, nmom) the slots' reference profiles (FVWTile.ref)
    work::WK
    nmom::Int
    slots::Vector{Int}
    names::Vector{String}
    wcol::Vector{Int}
    ecol::Vector{Int}
    kDim::Int
    iDim::Int                     # the number of sub-COLUMNS (iDim on the slice, iDim*jDim on the box)
    U::Vector{Matrix{Float64}}
    W::Vector{Union{Nothing,Matrix{Float64}}}
    tmp::Matrix{Float64}
    rhod_prev::Matrix{Float64}
    started::Bool
    # census
    eps_max::Float64
    courant_max::Float64
    sfc_mass::Float64          # time-integrated water mass through the ground [kg per m of y, or per radian]
    steps::Int
    seconds::Float64
    phys_neg_pts::Int             # post-physics negative point-steps (microphysics overdraw)
    phys_neg_min::Vector{Float64} # most negative post-physics value per moment
    trans_new_neg::Int            # point-steps where the transport made a negative (must be 0)
    refit_offset_max::Float64     # max |ρ_d^{post}/ρ_d^{pre} − 1| (the refit's q offset)
    carried_neg_pts::Vector{Int}  # per moment: points of the carried state below zero (latest step)
    carried_neg::Vector{Float64}  # per moment: their integral (latest step), per m of y
    water0::Float64               # domain FV water mass at the first step [kg per m of y]
    water::Float64                # domain FV water mass after the latest step
    gz_rel_max::Float64           # max rel. L2 of the closure's vertical flux against ρ_d w
    gzw::Matrix{Float64}          # (kDim+1, iDim) its scratch: ρ_d w at the z faces
    # the step runs on the master's thread pool when it has more than one thread
    # (`wt_ssprk3!`, `wt_mass_closure!` and the loops here, split by grid column; bitwise the
    # serial result at any thread count)
    threaded::Bool
    # per-column partials of the census reductions, so every total is formed in column order
    # whatever the split: counts (nmom, iDim), mins/sums (nmom, iDim), and two per-column scalars
    cn::Matrix{Int}
    cm::Matrix{Float64}
    cn2::Matrix{Int}
    cm2::Matrix{Float64}
    cc::Vector{Float64}
    ct::Vector{Int}
    # the boundary layer's implicit vertical diffusion of the condensate (MYNN on): the eddy
    # diffusivity of the step on the sub-cells, and per moment the capture column of the
    # specific energy its diffused mass carries (liquid for cloud and rain, ice for the ice
    # masses, 0 for numbers and habit moments)
    diffuse::Bool
    K::Matrix{Float64}
    dcol::Vector{Int}
    # the numerical trace floor (`options[:wt_trace_floor]`, default on; `wt_trace_floor!`): on,
    # per moment whether the family it leads is floored (the condensate leads; never the vapor)
    # and whether it is water mass; the ledger (cumulative signed water mass removed [kg per m of
    # y, or per radian], the latest step's, family point-steps zeroed in all and per lead, those
    # with a negative lead) and its per-column partials
    const floor::Bool
    floored::Vector{Bool}
    ismass::Vector{Bool}
    floor_mass::Float64
    floor_mass_step::Float64
    floor_pts::Int
    floor_neg_pts::Int
    floor_fam_pts::Vector{Int}
    fl_cm::Vector{Float64}
    fl_cn::Matrix{Int}
    fl_cneg::Vector{Int}
    # the 3-D box: the first-guess y mass flux's mish values (kDim, ncol); 0x0 on the slice
    tmpy::Matrix{Float64}
    # the transport sub-steps (`options[:wt_substeps]`, `_fvw_nsub`, `_fvw_substeps!`): the
    # configured m (1 = one SSP-RK3 step, the code without the option; m > 1 fixed; 0 = auto),
    # the auto mode's cap and its target sub-step Courant number; the accumulator of the
    # sub-steps' sedimentation fluxes (one matrix per moment shaped like `work.Fsed[m]`, empty
    # when m = 1; work space written by the first sub-step before anything reads it); the m of
    # the latest step (the log line is printed when it changes) and the largest m taken
    const substeps::Int
    const substeps_max::Int
    const substeps_target::Float64
    sub_acc::Vector{Matrix{Float64}}
    nsub_last::Int
    nsub_peak::Int
    # horizontal water mixing (`Khdiff_water ≠ 0`, the tile record's `khcol > 0`): the sub-cell
    # face-flux diffusion's work space (`nothing` when off, so the restart walk of every FV run
    # without it is unchanged), the step's diffusivity on the sub-cells (kDim, iDim; 0x0 when
    # off; read from the published capture column `khcol`)
    hd::Union{Nothing,WTHDiff,WTRingHDiff}
    KH::Matrix{Float64}
    const khcol::Int
    # a nested patch (the condensate register, `FVWNest`): `nothing` on one patch, so the restart
    # walk and every loop of a single patch are unchanged; `npc` the patch's own sub-columns
    # (`iDim` counts the FV grid's, the child's ghost cells included)
    npc::Int
    nest::Union{Nothing,FVWNest,FVWRingNest}
    # the condensate energy carriage's constant of each moment (`FVWTile.ecar`; zeros when off)
    ecar::Vector{Float64}
end

# the FV column of patch sub-column `pc`, and the patch sub-column of FV column `i` (0 when `i` is
# a child's ghost column, which is no patch row)
@inline function _fvw_col0(fp)
    nst = fp.nest
    nst === nothing && return 0
    return nst isa FVWNest ? nst.col0 : nst.col0
end
@inline function _fvw_pc(fp, i::Int)
    # a ring nest's frozen columns are on the other patch's ring: none is a patch column
    (fp.nest isa FVWRingNest && !_fvw_active(fp, i)) && return 0
    pc = i - _fvw_col0(fp)
    return (1 <= pc <= fp.npc) ? pc : 0
end
# the active sub-columns of a cut grid
@inline _fvw_acols(op::WTOpen) = op.ia:op.ib
@inline _fvw_acols(op::WTRingOpen) = op.ca:op.cb
# whether FV column `i` is transported (single patch: every column)
# (one branch per nest type: the union of their cuts would be boxed at every call)
@inline function _fvw_active(fp, i::Int)
    nst = fp.nest
    nst === nothing && return true
    nst isa FVWNest && return nst.op.ia <= i <= nst.op.ib
    return nst.op.ca <= i <= nst.op.cb
end

"""
    fvw_trace_floor_on(options) -> Bool

`options[:wt_trace_floor]` (default `true`): the numerical trace floor of the FV/DG condensate
transport (`wt_trace_floor!`, applied by `fvw_transport!` at the end of the patch step). `false`
gives the transport bitwise as it was before the floor existed (development f86a5ef).
"""
fvw_trace_floor_on(options) = Bool(get(options, :wt_trace_floor, true))

"""
    wt_substeps(options) -> Int | :auto

`options[:wt_substeps]` (config `numerics.wt_substeps`; default `1`): the number of SSP-RK3
steps the FV/DG condensate transport takes inside one model step (`_fvw_substeps!`). `1` is the
code without the option, bitwise. An integer `m > 1` runs `m` steps of `Δt/m` on the ONE
dry-air mass flux the closure diagnosed for the whole step: the transport half of a split time
step (dynamics long, transport short). `:auto` (or `"auto"`) chooses `m` every step
([`_fvw_nsub`](@ref)): the smallest `m` that brings the sub-step's outflow Courant number to
[`wt_substeps_courant`](@ref) or below, capped by [`wt_substeps_max`](@ref); `m = 1` is then
the unsplit step, bitwise. The microphysics is not sub-stepped by it. Anything else (an integer
`< 1`, a non-integer) is an error. Spline water (no FV/DG transport) ignores it.
"""
function wt_substeps(options)
    v = get(options, :wt_substeps, 1)
    (v === :auto || v == "auto") && return :auto
    (v isa Real && !(v isa Bool) && isinteger(v) && v >= 1) ||
        error("options[:wt_substeps] must be an integer >= 1 or \"auto\", got $(repr(v))")
    return Int(v)
end

"""
    wt_substeps_max(options) -> Int

`options[:wt_substeps_max]` (config `numerics.wt_substeps_max`; default `8`): the largest `m`
the `:auto` sub-stepping may take. A step that would need more stops with the transport's
Courant error (the number, the `m` it needed, the sub-cell). Inert for a fixed integer `m`.
"""
function wt_substeps_max(options)
    v = get(options, :wt_substeps_max, 8)
    (v isa Real && !(v isa Bool) && isinteger(v) && v >= 1) ||
        error("options[:wt_substeps_max] must be an integer >= 1, got $(repr(v))")
    return Int(v)
end

"""
    wt_substeps_courant(options) -> Float64

`options[:wt_substeps_courant]` (config `numerics.wt_substeps_courant`; default `0.4`): the
target outflow Courant number of one sub-step under `:auto` sub-stepping, in `(0, 0.5]` (`0.5`
is the positivity bound `wt_ssprk3!` enforces on every sub-step, whatever the target). Inert
for a fixed integer `m`.
"""
function wt_substeps_courant(options)
    v = get(options, :wt_substeps_courant, 0.4)
    (v isa Real && !(v isa Bool) && 0.0 < v <= 0.5) ||
        error("options[:wt_substeps_courant] must be a number in (0, 0.5], got $(repr(v))")
    return Float64(v)
end

"""
    fvw_patch(patch, model, fvt::FVWTile; shared = false, census = false) -> FVWPatch

Setup path: the patch-level problem for the configuration whose tile record is `fvt` (any
tile's: the slot layout is the patch's). `shared = true` allocates the patch arrays as
`SharedArray`s for multi-process tiles. `census = true` (only where [`fvw_tiles_refusal`](@ref)
is `nothing`): the problem's step runs as tiles on the workers, and this record keeps what the
loop master uses of it: the carried state and previous dry density (gathered for output and
checkpoints), the closure's column arrays and the census.
"""
function fvw_patch(patch, model::ModelParameters, fvt::FVWTile; shared::Bool = false,
                   nest = nothing, census::Bool = false)
    census && let why = fvw_tiles_refusal(model, fvt, nest)
        why === nothing || error("fvw_patch: census = true, but the transport runs on the loop master ($(why))")
    end
    if fvw_rings(model.equation_set)
        return _fvw_patch_rings(patch, model, fvt; shared, nest)
    end
    gp = model.grid_params
    kDim = gp.kDim
    iDim = size(patch.physical, 1) ÷ kDim       # sub-columns (iDim*jDim on the box)
    npc = iDim
    t3 = fvw_threeD(model.equation_set)
    isb = first(patch.ibasis.data)
    ksb = first(patch.kbasis.data)
    per = isb.params.BCL == Springsteel.CubicBSpline.PERIODIC
    cyl = fvw_cylindrical(model.equation_set)
    # a nested patch (`nest`: its interfaces, src/nesting.jl): a child side adds one ghost cell of
    # this patch's own resolution beyond its edge to the FV grid (the frozen limiter neighbour); a
    # parent side's frozen cell is its collar, already in the grid
    nl = 0; nr = 0
    if nest !== nothing
        (t3 || per) && error("FV water: a nested patch must be the slice or the cylinder, not periodic")
        for l in nest
            l.role === :child || continue
            l.side === :left ? (nl += 1) : (nr += 1)
        end
        (nl <= 1 && nr <= 1) || error("FV water: at most one interface per side")
    end
    dxc = (isb.params.xmax - isb.params.xmin) / isb.params.num_cells
    ax = (nl + nr) == 0 ?
        WTAxis(isb.params.xmin, isb.params.xmax, isb.params.num_cells; periodic = per, cylindrical = cyl) :
        WTAxis(isb.params.xmin - nl * dxc, isb.params.xmax + nr * dxc, isb.params.num_cells + nl + nr;
               cylindrical = cyl)
    az = WTAxis(ksb.params.xmin, ksb.params.xmax, ksb.params.num_cells)
    col0 = WT_NQ * nl
    maximum(abs.(view(ax.xg, (col0 + 1):(col0 + length(isb.mishPoints))) .- isb.mishPoints)) <
        1e-6 * (isb.params.xmax - isb.params.xmin) ||
        error("FV water: the i mish is not the uniform 3-point Gauss rule the sub-cells assume")
    maximum(abs.(az.xg .- ksb.mishPoints)) < 1e-6 * az.L ||
        error("FV water: the k mish is not the uniform 3-point Gauss rule the sub-cells assume")
    if t3
        jsb = first(patch.jbasis.data)
        ay = WTAxis(jsb.params.xmin, jsb.params.xmax, jsb.params.num_cells;
                    periodic = jsb.params.BCL == Springsteel.CubicBSpline.PERIODIC)
        maximum(abs.(ay.xg .- jsb.mishPoints)) < 1e-6 * ay.L ||
            error("FV water: the j mish is not the uniform 3-point Gauss rule the sub-cells assume")
        # every column of the box must carry the same j and k mish (the tensor sub-cells)
        for b in patch.jbasis.data
            b.mishPoints == jsb.mishPoints || error("FV water: the RRR j mish varies between columns")
        end
        for b in patch.kbasis.data
            b.mishPoints == ksb.mishPoints || error("FV water: the RRR k mish varies between columns")
        end
        g = WTGrid(ax, ay, az)
    else
        g = WTGrid(ax, az)
    end
    iDim = g.ncol                               # FV sub-columns (the patch's, plus ghost columns)
    (g.ncol == npc + WT_NQ * (nl + nr) && g.nz == kDim) || error("FV water: grid size mismatch")
    nmom = fvt.nmom
    recon = water_transport_mode(model.options) in (:dg, :dg_condensate) ? :dg : :plm
    lim = get(model.options, :dg_limiter, :mood_outflow)
    lim isa AbstractString && (lim = Symbol(lim))
    rat = get(model.options, :wt_ratio_reconstruction, :limited)
    rat isa AbstractString && (rat = Symbol(rat))
    diffuse = get(model.options, :mynn, false) === true
    work = WTWork(g, nmom, [WTFamily(f) for f in fvt.families]; reconstruction = recon,
                  dg_limiter = lim, ratio_reconstruction = rat, vertical_diffusion = diffuse, census)
    e_liq = fvt.ecol[2]                                  # rain's column: the liquid energy
    dcol = [(nm == "rho_c" || nm == "rho_r") ? e_liq :
            (startswith(nm, "i") && endswith(nm, "_q")) ? fvt.ecol[m] : 0
            for (m, nm) in enumerate(fvt.names)]
    npts = kDim * npc
    mk(n) = shared ? SharedArray{Float64,2}((npts, n)) : zeros(npts, n)
    # the per-step publications (0 rows in a census record: only their widths are used)
    pub(n) = census ? (shared ? SharedArray{Float64,2}((0, n)) : zeros(0, n)) : mk(n)
    Z(a, b) = census ? zeros(0, 0) : zeros(a, b)
    sh = FVWShared(mk(nmom), pub(nmom), pub(t3 ? FVW_NAUX3 : FVW_NAUX), pub(size(fvt.cap, 2)),
                   pub(fvw_nout(model.options)))
    fill!(sh.state, 0.0); fill!(sh.post, 0.0); fill!(sh.aux, 0.0); fill!(sh.cap, 0.0)
    fill!(sh.out, 0.0)
    U = [Z(kDim, iDim) for _ in 1:nmom]
    W = Union{Nothing,Matrix{Float64}}[fvt.wcol[m] > 0 ? Z(kDim, iDim) : nothing for m in 1:nmom]
    # the transport sub-steps: m = 1 allocates nothing new; auto and m > 1 their accumulator
    nsub = wt_substeps(model.options)
    nsub_code = nsub === :auto ? 0 : nsub
    sub_acc = nsub_code == 1 ? Matrix{Float64}[] : [zeros(size(F)) for F in work.Fsed]
    return FVWPatch(sh, copy(fvt.ref), work, nmom, copy(fvt.slots), copy(fvt.names), copy(fvt.wcol),
                    copy(fvt.ecol), kDim, iDim, U, W, Z(kDim, iDim), zeros(kDim, iDim),
                    false, 0.0, 0.0, 0.0, 0, 0.0, 0, zeros(nmom), 0, 0.0, zeros(Int, nmom), zeros(nmom), NaN, NaN, 0.0,
                    Z(kDim + 1, iDim), Threads.nthreads() > 1,
                    zeros(Int, nmom, iDim), zeros(nmom, iDim), zeros(Int, nmom, iDim),
                    zeros(nmom, iDim), zeros(iDim), zeros(Int, iDim),
                    diffuse, diffuse ? Z(kDim, iDim) : zeros(0, 0), dcol,
                    fvw_trace_floor_on(model.options),
                    Bool[nm != "rho_v" for nm in fvt.names], Bool[_fvw_is_mass(nm) for nm in fvt.names],
                    0.0, 0.0, 0, 0, zeros(Int, nmom), zeros(iDim), zeros(Int, nmom, iDim),
                    zeros(Int, iDim), t3 ? Z(kDim, iDim) : zeros(0, 0),
                    nsub_code, wt_substeps_max(model.options),
                    wt_substeps_courant(model.options), sub_acc, 0, 0,
                    fvt.khcol > 0 ? WTHDiff(g, nmom) : nothing,
                    fvt.khcol > 0 ? zeros(kDim, iDim) : zeros(0, 0), fvt.khcol,
                    npc, nest === nothing ? nothing :
                         _fvw_nest_build(g, nmom, nest, col0, fvt.names; mixing = fvt.khcol > 0),
                    copy(fvt.ecar))
end

"""
    _fvw_nest_build(g, nmom, links, col0, names) -> FVWNest

The register state of a nested patch whose FV grid is `g` (the child's ghost cells included,
`col0` of them on the left). `links` are the patch's interfaces in the nested driver's order, each
`(; role, side, other)`: this patch's role (`:parent`, `:child`), the side of this patch the
interface is on, and the other patch's FV axis description `other = (; xmin, xmax, num_cells)` (its
own patch grid, collar included; never ghost-extended), from which the child builds the two
overlap remaps. `mixing`: each link carries the horizontal water mixing's exchange too.
"""
function _fvw_nest_build(g::WTGrid, nmom::Int, links, col0::Int, names; mixing::Bool = false)
    nz = g.nz; nx = g.nx
    NQ = WT_NQ
    cutL = any(l -> l.side === :left, links); cutR = any(l -> l.side === :right, links)
    ia = cutL ? NQ + 1 : 1
    ib = cutR ? nx - NQ : nx
    out = FVWNestLink[]
    for l in links
        face = WTOpenFace(g, nmom, l.side, NQ; free = l.role === :parent)
        oth = WTAxis(l.other.xmin, l.other.xmax, l.other.num_cells; cylindrical = g.ax.cylindrical)
        blk() = zeros(nz, NQ, nmom + 1)
        ovg = nothing; ovr = nothing; adj = 1:0
        if l.role === :child
            # the parent's cell next to the interface (its first nominal cell inside its collar)
            # and its collar, in the parent's own sub-column numbering
            padj = l.side === :right ? ((NQ + 1):(2NQ)) : ((oth.n - 2NQ + 1):(oth.n - NQ))
            pcol = l.side === :right ? (1:NQ) : ((oth.n - NQ + 1):oth.n)
            ovg = wt_overlap(oth, padj, g.ax, collect(face.frozen); local_src = true)
            ovr = wt_overlap(g.ax, ia:ib, oth, collect(pcol))
        else
            adj = l.side === :left ? ((NQ + 1):(2NQ)) : ((nx - 2NQ + 1):(nx - NQ))
        end
        push!(out, FVWNestLink(l.role, l.side, face, blk(), blk(), blk(), ovg, ovr, blk(), adj,
                               0.0, 0.0, 0.0,
                               mixing ? _fvw_nest_mix_build(face, g, oth, l.role, l.side, nmom) : nothing))
    end
    op = wt_open_check(g, WTOpen(ia, ib, [l.face for l in out]), nmom)
    return FVWNest(op, out, col0, zeros(nz, nx), zeros(nz, nx), 0.0, 0.0,
                   Bool[_fvw_is_mass(nm) for nm in names], 0.0, 0.0, 0.0,
                   mixing ? WTNestMix[l.mix.x for l in out] : WTNestMix[])
end

"""
    fvw_ring_grid(patch, model) -> WTRingGrid

The ring-wise sub-cell grid of an RLR patch: the radial and vertical spline axes, and each
ring's point count and first-point azimuth READ from the patch's Fourier rings (whatever ring
rule built them), a disc from the axis or a nested patch's annulus, its collar included. Refuses a
mish the sub-cells do not match. The grid a nested patch's transport RUNS on is `_fvw_ring_nest_grid`'s.
"""
function fvw_ring_grid(patch, model::ModelParameters)
    gp = model.grid_params
    isb = first(patch.ibasis.data)
    ksb = first(patch.kbasis.data)
    nr = length(isb.mishPoints)
    N = [patch.jbasis.data[i, 1].params.yDim for i in 1:nr]
    org = [patch.jbasis.data[i, 1].params.ymin for i in 1:nr]
    az = WTAxis(ksb.params.xmin, ksb.params.xmax, ksb.params.num_cells)
    g = WTRingGrid(isb.params.xmin, isb.params.xmax, isb.params.num_cells, N, org, az)
    maximum(abs.(g.ar.xg .- isb.mishPoints)) < 1e-6 * g.ar.L ||
        error("FV water: the RLR radial mish is not the uniform 3-point Gauss rule the sub-cells assume")
    maximum(abs.(az.xg .- ksb.mishPoints)) < 1e-6 * az.L ||
        error("FV water: the RLR vertical mish is not the uniform 3-point Gauss rule the sub-cells assume")
    for b in patch.kbasis.data
        b.mishPoints == ksb.mishPoints || error("FV water: the RLR vertical mish varies between variables")
    end
    for i in 1:nr
        pts = patch.jbasis.data[i, 1].mishPoints
        maximum(abs(pts[m] - g.lam[g.off[i]+m]) for m in 1:N[i]) < 1e-9 ||
            error("FV water: ring $(i)'s points are not uniform from its origin")
    end
    g.ncol * gp.kDim == size(patch.physical, 1) || error("FV water: RLR grid size mismatch")
    return g
end

"""
    fvw_tile_rowstart(patch, model, x1) -> Int

The patch row of a tile's first mish point, the tile starting at the radial (x) mish point
nearest `x1`: `(i1 − 1)·rows` on the tensor grids (kDim rows per x point on the slice,
jDim·kDim on the box), `kDim · Σ_{i<i1} N_i` on the RLR cylinder (its rings differ in length).
"""
function fvw_tile_rowstart(patch, model::ModelParameters, x1::Real)
    xpatch = first(patch.ibasis.data).mishPoints
    i1 = argmin(abs.(xpatch .- x1))
    if fvw_rings(model.equation_set)
        n = 0
        for i in 1:(i1-1)
            n += patch.jbasis.data[i, 1].params.yDim
        end
        return model.grid_params.kDim * n + 1
    end
    rows_i = size(patch.physical, 1) ÷ length(xpatch)
    return (i1 - 1) * rows_i + 1
end

# `fvw_patch` on the RLR cylinder: the ring grid (`fvw_ring_grid`), the ring work space, the
# aux with the azimuthal wind (FVW_NAUX3 columns, as the box's y wind).
function _fvw_patch_rings(patch, model::ModelParameters, fvt::FVWTile; shared::Bool = false,
                          nest = nothing)
    gp = model.grid_params
    kDim = gp.kDim
    gm = fvw_ring_grid(patch, model)
    (nest !== nothing || gm.ar.xf[1] == 0.0) ||
        error("FV water on RLR: a single patch must start at the axis (r = 0), got r_min = $(gm.ar.xf[1])")
    # a nested patch transports on its active rings plus one frozen cell on the neighbour's ring at
    # each junction (src/water_transport_rlr_nest_model.jl); its patch rows stay the mish
    g = nest === nothing ? gm : _fvw_ring_nest_grid(gm, nest)
    npc = gm.ncol
    iDim = g.ncol
    nmom = fvt.nmom
    recon = water_transport_mode(model.options) in (:dg, :dg_condensate) ? :dg : :plm
    lim = get(model.options, :dg_limiter, :mood_outflow)
    lim isa AbstractString && (lim = Symbol(lim))
    rat = get(model.options, :wt_ratio_reconstruction, :limited)
    rat isa AbstractString && (rat = Symbol(rat))
    azs = get(model.options, :wt_azimuthal, :wenoz)
    azs isa AbstractString && (azs = Symbol(azs))
    diffuse = get(model.options, :mynn, false) === true
    rmix = get(model.options, :wt_ring_mixing, :linear)
    rmix isa AbstractString && (rmix = Symbol(rmix))
    work = WTRingWork(g, nmom, [WTFamily(f) for f in fvt.families]; reconstruction = recon,
                      dg_limiter = lim, ratio_reconstruction = rat, azimuthal = azs,
                      vertical_diffusion = diffuse)
    e_liq = fvt.ecol[2]
    dcol = [(nm == "rho_c" || nm == "rho_r") ? e_liq :
            (startswith(nm, "i") && endswith(nm, "_q")) ? fvt.ecol[m] : 0
            for (m, nm) in enumerate(fvt.names)]
    npts = kDim * npc
    mk(n) = shared ? SharedArray{Float64,2}((npts, n)) : zeros(npts, n)
    sh = FVWShared(mk(nmom), mk(nmom), mk(FVW_NAUX3), mk(size(fvt.cap, 2)), mk(fvw_nout(model.options)))
    fill!(sh.state, 0.0); fill!(sh.post, 0.0); fill!(sh.aux, 0.0); fill!(sh.cap, 0.0)
    fill!(sh.out, 0.0)
    U = [zeros(kDim, iDim) for _ in 1:nmom]
    W = Union{Nothing,Matrix{Float64}}[fvt.wcol[m] > 0 ? zeros(kDim, iDim) : nothing for m in 1:nmom]
    nsub = wt_substeps(model.options)
    nsub_code = nsub === :auto ? 0 : nsub
    sub_acc = nsub_code == 1 ? Matrix{Float64}[] : [zeros(size(F)) for F in work.Fsed]
    mixing = fvt.khcol > 0
    nst = nest === nothing ? nothing :
          _fvw_ring_nest_build(gm, g, nmom, nest, fvt.names; mixing = mixing ? rmix : nothing)
    hd = !mixing ? nothing : nst === nothing ? WTRingHDiff(g, nmom; mixing = rmix) :
         wt_ring_nest_hdiff(g, nmom, nst.op, nst.mixes; mixing = rmix)
    return FVWPatch(sh, copy(fvt.ref), work, nmom, copy(fvt.slots), copy(fvt.names), copy(fvt.wcol),
                    copy(fvt.ecol), kDim, iDim, U, W, zeros(kDim, iDim), zeros(kDim, iDim),
                    false, 0.0, 0.0, 0.0, 0, 0.0, 0, zeros(nmom), 0, 0.0, zeros(Int, nmom), zeros(nmom), NaN, NaN, 0.0,
                    zeros(kDim + 1, iDim), Threads.nthreads() > 1,
                    zeros(Int, nmom, iDim), zeros(nmom, iDim), zeros(Int, nmom, iDim),
                    zeros(nmom, iDim), zeros(iDim), zeros(Int, iDim),
                    diffuse, diffuse ? zeros(kDim, iDim) : zeros(0, 0), dcol,
                    fvw_trace_floor_on(model.options),
                    Bool[nm != "rho_v" for nm in fvt.names], Bool[_fvw_is_mass(nm) for nm in fvt.names],
                    0.0, 0.0, 0, 0, zeros(Int, nmom), zeros(iDim), zeros(Int, nmom, iDim),
                    zeros(Int, iDim), zeros(kDim, iDim),
                    nsub_code, wt_substeps_max(model.options),
                    wt_substeps_courant(model.options), sub_acc, 0, 0,
                    hd, mixing ? zeros(kDim, iDim) : zeros(0, 0), fvt.khcol, npc, nst,
                    copy(fvt.ecar))
end

"""
    fvw_init_state!(fp, physical)

Initial FV state from the patch's materialized initial condition `physical` (rows × vars ×
derivs). A negative initial moment is refused: the FV transport keeps a non-negative state
non-negative and cannot repair a negative one.
"""
function fvw_init_state!(fp::FVWPatch, physical::AbstractArray, model = nothing)
    if model !== nothing && endswith(model.initial_conditions, ".jld2")
        side = fvw_sidecar_path(model.initial_conditions)
        isfile(side) || error("FV water: restart archive $(model.initial_conditions) has no FV " *
                              "sidecar $(side); the spline copy is not the model's water and " *
                              "cannot seed the FV state. A checkpoint without one was written " *
                              "by a run on the spline water: continue it with " *
                              "numerics.water_transport = \"spline\"")
        d = JLD2.load(side)
        d["names"] == fp.names || error("FV water: sidecar $(side) moments $(d["names"]) do not " *
                                        "match the model's $(fp.names)")
        fp.sh.state .= d["state"]
        fp.rhod_prev .= d["rhod_prev"]
        fp.started = d["started"]
        return fp
    end
    # A PHYSICAL-VALUE FILE IC (`.csv`): the condensate moments start from the file's own
    # values, not from the spline fit of them. The file holds the value at every mish point in
    # the patch's row order g = (i-1)*kDim + k, and the FV state reads that value as the mean
    # of the sub-cell the point belongs to (the identification the fixtures use), so the seeded
    # total Σ h_x h_z ρ IS the file's mish quadrature. The fit's undershoot of a compact profile
    # belongs to the spline slots, which keep it as before; the FV state is not a spline field.
    # The vapor under the experimental :fv/:dg keeps the fitted value.
    filevals = nothing
    vname = Dict{Int,String}()
    if model !== nothing && endswith(model.initial_conditions, ".csv")
        filevals = CSV.read(model.initial_conditions, DataFrame; header = 1)
        nrow(filevals) == size(physical, 1) ||
            error("FV water: $(model.initial_conditions) has $(nrow(filevals)) rows, the patch $(size(physical, 1))")
        vname = Dict(v => k for (k, v) in model.grid_params.vars)
    end
    for m in 1:fp.nmom
        col = (filevals !== nothing && fp.names[m] != "rho_v") ?
              Float64.(filevals[!, vname[fp.slots[m]]]) : view(physical, :, fp.slots[m], 1)
        st = view(fp.sh.state, :, m)
        @inbounds for g in eachindex(col)
            st[g] = col[g] + fp.ref[mod1(g, fp.kDim), m]
        end
        mn = minimum(st)
        mn >= 0.0 || error("FV water: initial $(fp.names[m]) is negative (min $(mn)); the " *
                           "FV state must start non-negative")
    end
    return fp
end

"""
    fvw_patch_physical!(physical, fp)

Overwrite the FV slots' VALUE in a materialized patch `physical` (output, restart, the final
state) with the carried FV state: the spline copy is not the model's water.
"""
function fvw_patch_physical!(physical::AbstractArray, fp::FVWPatch)
    for m in 1:fp.nmom
        col = view(physical, :, fp.slots[m], 1)
        st = view(fp.sh.state, :, m)
        @inbounds for g in eachindex(col)
            col[g] = st[g] - fp.ref[mod1(g, fp.kDim), m]
        end
    end
    return physical
end

"""
    fvw_load!(mtile, sh, rowstart)

After `tileTransform!`: the FV state replaces the spline value of every FV slot in
`tile.physical` (the derivative slots keep the projected copy's).
"""
function fvw_load!(mtile, sh::FVWShared, rowstart::Int)
    fv = mtile.fvw
    ph = mtile.tile.physical
    n = size(ph, 1)
    r0 = rowstart - 1
    kDim = size(fv.ref, 1)
    _tile_rows!(_fvw_load_rows!, n, ph, fv.raw, sh.state, fv.ref, fv.slots, r0, kDim)
    return nothing
end

function _fvw_load_rows!(g1::Int, g2::Int, ph, raw, state, ref, slots, r0::Int, kDim::Int)
    @inbounds for m in eachindex(slots)
        s = slots[m]
        for g in g1:g2
            v = state[r0+g, m]
            raw[g, m] = v
            # The physics reads the carried state itself, signed: a microphysics overdraw (a
            # rare, rounding-scale negative once the fluxes are bounded) is read as it is,
            # never clipped, and censused in `fvw_transport!`. (A read-side max(ρ, 0) existed
            # until the flux fix made it immaterial: the quick O01 ice arm was identical to four
            # digits without it; removed by the author's decision, 2026-11-25.)
            ph[g, s, 1] = v - ref[mod1(g, kDim), m]
        end
    end
    return nothing
end

# The carried FV state of a tile's slots into `ph` exactly as `fvw_load!` loads it into
# `tile.physical` (value slice; the spline derivative slices stay), without touching the tile or
# the FV scratch: the end-of-run census record (`census_final_record!`).
function _fvw_carried_values!(ph::AbstractArray, fv, sh::FVWShared, rowstart::Int)
    n = size(ph, 1)
    r0 = rowstart - 1
    kDim = size(fv.ref, 1)
    @inbounds for m in 1:fv.nmom
        s = fv.slots[m]
        for g in 1:n
            ph[g, s, 1] = sh.state[r0+g, m] - fv.ref[mod1(g, kDim), m]
        end
    end
    return ph
end

function _fvw_post_rows!(g1::Int, g2::Int, post, vn, ref, slots, r0::Int, kDim::Int)
    @inbounds for m in eachindex(slots)
        s = slots[m]
        for g in g1:g2
            post[r0+g, m] = vn[g, s] + ref[mod1(g, kDim), m]
        end
    end
    return nothing
end

function _fvw_aux_rows!(g1::Int, g2::Int, sh, ph, vn, rdbar, iu::Int, iw::Int, id::Int, r0::Int, kDim::Int)
    @inbounds for g in g1:g2
        k = mod1(g, kDim)
        sh.aux[r0+g, FVW_U0] = ph[g, iu, 1]
        sh.aux[r0+g, FVW_W0] = ph[g, iw, 1]
        sh.aux[r0+g, FVW_U1] = vn[g, iu]
        sh.aux[r0+g, FVW_W1] = vn[g, iw]
        sh.aux[r0+g, FVW_RD0] = ph[g, id, 1] + rdbar[k]
        sh.aux[r0+g, FVW_RD1] = vn[g, id] + rdbar[k]
    end
    return nothing
end

function _fvw_cap_rows!(g1::Int, g2::Int, out, cap, r0::Int)
    @inbounds for c in axes(cap, 2), g in g1:g2
        out[r0+g, c] = cap[g, c]
    end
    return nothing
end

function _fvw_store_rows!(g1::Int, g2::Int, vn, state, out, ref, slots, ie::Int, r0::Int, kDim::Int)
    @inbounds for m in eachindex(slots)
        s = slots[m]
        for g in g1:g2
            vn[g, s] = state[r0+g, m] - ref[mod1(g, kDim), m]
        end
    end
    @inbounds for g in g1:g2
        vn[g, ie] += out[r0+g, 1]
    end
    return nothing
end

"""
    fvw_publish!(mtile, sh, rowstart)

Phase A, after every column of the tile: the post-physics FV moments (`var_np1`), the winds
and dry densities at n (from `tile.physical`) and n+1 (pre-refit, `var_np1`), and the captured
fall speeds/energies, at the tile's patch rows.
"""
function fvw_publish!(mtile, sh::FVWShared, rowstart::Int)
    fvw_trap_on(mtile.model) && fvw_trap(mtile.var_np1, mtile, "after the columns (var_np1)")
    fv = mtile.fvw
    ph = mtile.tile.physical
    vn = mtile.var_np1
    vars = mtile.model.grid_params.vars
    iu = vars["u"]; iw = vars["w"]; id = vars["rho_d"]
    kDim = mtile.model.grid_params.kDim
    rdbar = view(ref_rho_d(mtile.ref_state), :, 1)
    n = size(ph, 1)
    r0 = rowstart - 1
    _tile_rows!(_fvw_post_rows!, n, sh.post, vn, fv.ref, fv.slots, r0, kDim)
    _tile_rows!(_fvw_aux_rows!, n, sh, ph, vn, rdbar, iu, iw, id, r0, kDim)
    # the 3-D box: the y wind at n and n+1 (the y first guess)
    if size(sh.aux, 2) >= FVW_NAUX3
        iv = vars["v"]
        @inbounds for g in 1:n
            sh.aux[r0+g, FVW_V0] = ph[g, iv, 1]
            sh.aux[r0+g, FVW_V1] = vn[g, iv]
        end
    end
    # the boundary layer's eddy diffusivity of this step (MYNN's K_h at the mish, formed in the
    # columns just run from the held closure and the current TKE): the FV diffusion's K
    MY = mtile.mynn
    if MY.active
        @inbounds for g in 1:n
            sh.aux[r0+g, FVW_KH] = MY.K_h[g]
        end
    end
    _tile_rows!(_fvw_cap_rows!, n, sh.cap, fv.cap, r0)
    return nothing
end

"""
    fvw_transport!(fp, dt) -> nothing

The patch-level step: the dry-air mass closure on the published dry densities, then SSP-RK3 of
every FV moment from its post-physics state, the sedimentation energy increment and the surface
ledger. Writes `sh.state` (the new carried state) and `sh.out`. Under `options[:wt_substeps]`
(`fp.substeps`) the SSP-RK3 step is `m` steps of `dt/m` on the same closure
(`_fvw_substeps!`), `m` fixed or chosen for this step by [`_fvw_nsub`](@ref); `m = 1` is the
single step, bitwise. The whole patch takes one `m` (the step runs here, on the master, for
every tile at once).
"""
function fvw_transport!(fp::FVWPatch, dt::Float64)
    t0 = time_ns()
    sh = fp.sh; work = fp.work; g = work.grid
    kD, iD = fp.kDim, fp.iDim
    R(v) = reshape(v, kD, fp.npc)
    thr = fp.threaded
    nst = fp.nest
    op = nst === nothing ? nothing : nst.op
    rd0 = R(view(sh.aux, :, FVW_RD0)); rd1 = R(view(sh.aux, :, FVW_RD1))
    # the post-physics moments and the fall speeds into the step's arrays, the first-guess
    # mass flux's mish values, the post-physics negative census and the refit offset, by column
    _wt_par!(_fvw_k_load!, work, iD, thr, fp)
    # a nested patch: the frozen columns (the collar's restricted state, the ghost cell's
    # prolonged one), their dry densities, and the FV-sized dry densities of the closure
    if nst !== nothing
        _fvw_nest_prepare!(fp, rd0, rd1)
        nst.pre = _fvw_nest_water(fp)
        nst.io0 = _fvw_nest_io(fp)
    end
    # A negative post-physics moment is a microphysics overdraw (the transport cannot make
    # one: see `fvw_census_line`). It is CARRIED, never clipped, and counted.
    @inbounds for m in 1:fp.nmom
        nn = 0; mn = 0.0
        for i in 1:iD
            nn += fp.cn[m, i]; mn = min(mn, fp.cm[m, i])
        end
        if nn > 0
            fp.phys_neg_pts += nn
            fp.phys_neg_min[m] = min(fp.phys_neg_min[m], mn)
        end
    end
    tmp = fp.tmp
    _fvw_first_guess!(work, fp, thr)
    # The refit's change of the dry density between this step's start (post-refit, what the
    # physics read) and the previous step's end (pre-refit, what the closure tracked): the
    # mixing-ratio offset the physics sees, which does not accumulate.
    fp.started && (fp.refit_offset_max = max(fp.refit_offset_max, maximum(fp.cc)))
    # the closure, the SSP-RK3 step(s), the column diffusion and the trace floor: behind a
    # function barrier so each path is type-stable (one patch: the patch arrays, no cut)
    if nst === nothing
        ra = fp.started ? fp.rhod_prev : rd0
        copyto!(tmp, ra)            # wt_mass_closure! copies ra into work.rhod_a
        ε, c = _fvw_step_core!(fp, tmp, rd1, dt, thr, nothing)
        copyto!(fp.rhod_prev, rd1)
    else
        ε, c = _fvw_step_core!(fp, nst.raf, nst.rbf, dt, thr, nst.op)
        copyto!(fp.rhod_prev, nst.rbf)
    end
    fp.started = true
    # the new state out; the transport-made and carried negative census; the sedimentation
    # energy increment and the surface ledger; the domain water, by column
    _wt_par!(_fvw_k_store!, work, iD, thr, fp, dt)
    # ... and the energy of the mixing across the nest interfaces
    nst === nothing || _fvw_nest_mix_energy!(fp, dt)
    @inbounds for m in 1:fp.nmom
        nneg = 0; mneg = 0.0
        for i in 1:iD
            fp.trans_new_neg += fp.cn[m, i]
            nneg += fp.cn2[m, i]; mneg += fp.cm2[m, i]
        end
        fp.carried_neg_pts[m] = nneg; fp.carried_neg[m] = mneg
    end
    @inbounds for m in 1:fp.nmom
        fp.ecol[m] == 0 && continue
        F = work.Fsed[m]
        for i in 1:iD
            _fvw_active(fp, i) || continue
            fp.sfc_mass += dt * _wt_colw(g, i) * F[1, i]
        end
    end
    # The DOMAIN water budget of the FV moments that are mass (the energy census's water anchor
    # is per tile, so horizontal exchange between tiles appears in it): the change of the total
    # since the first step against what left through the ground.
    if isnan(fp.water0)
        w0 = 0.0
        for m in 1:fp.nmom
            _fvw_is_mass(fp.names[m]) || continue
            w0 += nst === nothing ? wt_total(R(view(sh.post, :, m)), g) :
                  _fvw_nest_total(fp, view(sh.post, :, m))
        end
        fp.water0 = w0
    end
    wn = 0.0
    @inbounds for i in 1:iD
        wn += fp.cc[i]
    end
    fp.water = wn
    if nst !== nothing
        sfc = 0.0
        @inbounds for m in 1:fp.nmom
            fp.ecol[m] == 0 && continue
            F = work.Fsed[m]
            for i in _fvw_acols(nst.op)
                sfc += dt * _wt_colw(g, i) * F[1, i]
            end
        end
        dio = _fvw_nest_io(fp) - nst.io0
        res = (wn - nst.pre) - dio + sfc + fp.floor_mass_step
        # relative to the largest term of the budget (a patch still dry has no water to scale by)
        sc = max(abs(wn), abs(nst.pre), abs(dio), abs(sfc), abs(fp.floor_mass_step))
        sc > 0.0 && (nst.res_max = max(nst.res_max, abs(res) / sc))
    end
    # P1 diagnostic, every 400 steps: the diagnosed vertical mass flux against the dynamics'
    # own (ρ_d w at the faces, time mean of n and n+1), relative L2 over the interior faces.
    if fp.steps % 400 == 0 && nst === nothing
        w0 = R(view(sh.aux, :, FVW_W0)); w1 = R(view(sh.aux, :, FVW_W1))
        @inbounds for i in 1:iD, k in 1:kD
            tmp[k, i] = 0.5 * (rd0[k, i] * w0[k, i] + rd1[k, i] * w1[k, i])
        end
        Fw = fp.gzw
        wt_face_values_z!(Fw, tmp, g)
        num = 0.0; den = 0.0
        @inbounds for i in 1:iD, f in 2:kD
            num += (work.Gz[f, i] - Fw[f, i])^2; den += Fw[f, i]^2
        end
        den > 0.0 && (fp.gz_rel_max = max(fp.gz_rel_max, sqrt(num / den)))
    end
    fp.eps_max = max(fp.eps_max, abs(ε))
    fp.courant_max = max(fp.courant_max, c)
    fp.steps += 1
    fp.seconds += (time_ns() - t0) * 1e-9
    return nothing
end

# `fvw_transport!`'s middle: the closure on (ra, rb), the SSP-RK3 step or sub-steps, the column
# and horizontal diffusion and the trace floor; `op` the nest cut or `nothing`. Returns (ε, c).
function _fvw_step_core!(fp::FVWPatch, ra::AbstractMatrix, rb::AbstractMatrix, dt::Float64,
                         thr::Bool, op)
    work = fp.work; iD = fp.iDim
    ε = wt_mass_closure!(work, ra, rb, dt; threaded = thr, open = op)
    nsub = fp.substeps == 1 ? 1 : _fvw_nsub(fp, dt, thr, op)
    c = nsub == 1 ? wt_ssprk3!(fp.U, work, fp.W, dt; threaded = thr, open = op) :
                    _fvw_substeps!(fp, dt, nsub, thr, op)
    # the boundary layer's mixing of the condensate: backward-Euler vertical diffusion of every
    # moment on every sub-column with MYNN's K_h of the step (Lie-split after the advection)
    fp.diffuse && wt_vertical_diffusion!(fp.U, work, fp.K, dt; threaded = thr)
    # the horizontal water mixing of the condensate: explicit flux-form diffusion of every
    # moment's density on the sub-cells with the step's K_water (K_smag/Sc_t or the constant,
    # published by the columns), Lie-split after the vertical; its energy partner is formed in
    # the store below from the same face ledgers
    hd = fp.hd
    # (a nested patch: with the exchange at its interfaces, src/water_transport_nest_mix.jl)
    if hd !== nothing
        op === nothing ? wt_horizontal_diffusion!(fp.U, hd, fp.KH, dt; threaded = thr) :
                         _fvw_nest_mix_step!(fp, hd, dt, thr, op)
    end
    # the numerical trace floor: a condensate family whose lead is below eps * rho_d (the dry
    # density the step carried the state to) is zeroed, all its moments together; the removed
    # water is dropped and booked (reduced in column order: bitwise at any thread split)
    fp.floor_mass_step = 0.0
    if fp.floor
        _wt_par!(_fvw_k_floor!, work, iD, thr, fp, rb)
        ms = 0.0
        @inbounds for i in 1:iD
            ms += fp.fl_cm[i]
            fp.floor_neg_pts += fp.fl_cneg[i]
            for f in work.families
                l = f.moments[1]
                n = fp.fl_cn[l, i]
                fp.floor_pts += n
                fp.floor_fam_pts[l] += n
            end
        end
        fp.floor_mass_step = ms
        fp.floor_mass += ms
    end
    return ε, c
end
# The closure's first guess from the published time-mean ρ_d u (`fp.tmp`) and ρ_d v (`fp.tmpy`,
# the box and the cylinder). Tensor grids: the face values of the mish field, area-weighted
# (r_f ρ_d u in the cylindrical metric, zero on the axis face; the x-z slice's areas are 1 and its
# first guess is used as it is).
function _fvw_first_guess!(work::WTWork, fp::FVWPatch, thr::Bool)
    g = work.grid
    kD, iD = fp.kDim, fp.iDim
    wt_face_values_x!(work.Gx0, fp.tmp, g)
    g.threeD && wt_face_values_y!(work.Gy0, fp.tmpy, g)
    if g.ax.cylindrical
        a = g.ax.a
        @inbounds for f in 1:(iD+1), k in 1:kD
            work.Gx0[k, f] *= a[f]
        end
    end
    return nothing
end
# the ring grid: the segment and azimuthal-face integrals of the radial and azimuthal mass fluxes
function _fvw_first_guess!(work::WTRingWork, fp::FVWPatch, thr::Bool)
    wt_ring_first_guess!(work, fp.tmp, fp.tmpy; threaded = thr)
    # a nested patch's own junctions: from its own collar rings (`_fvw_ring_nest_guess!`)
    fp.nest isa FVWRingNest && _fvw_ring_nest_guess!(work, fp, fp.nest)
    return nothing
end

"""
    _fvw_substeps!(fp, dt, nsub, threaded) -> courant

`options[:wt_substeps]` with `nsub > 1` (fixed, or chosen by [`_fvw_nsub`](@ref)): `nsub` SSP-RK3
steps of `dt/nsub` inside one model step, in place of the one step of `dt`.

  * THE MASS FLUX is the one `wt_mass_closure!` just diagnosed: the step mean over `dt`, held.
    The dry density of sub-step `j` starts where sub-step `j − 1` ended
    (`ρ_d^{(j)} = ρ_d^{(j−1)} − (dt/nsub) ∇·G`), so it runs linearly from `ρ_d^a` to the closure's
    target over the step and a constant mixing ratio is exact through every stage of every
    sub-step, as it is through the stages of the single step.
  * THE FALL SPEEDS and the carried specific energies are the ones captured at state `n`, held
    over the whole step as they are in the single step.
  * THE LEDGER. `work.Fsed[m]` leaves holding the MEAN of the sub-steps' step-mean sedimentation
    fluxes, so `dt·Fsed` is exactly the mass that crossed each face over the model step: the
    surface water, the sedimentation energy increment and the census read it unchanged.
  * The outflow Courant bound is tested on every sub-step (at `dt/nsub`, `wt_ssprk3!`); the
    largest is returned.

The accumulator is `fp.sub_acc` (allocated with the patch problem): the first sub-step copies
its fluxes in, so nothing of a previous step is read and the step allocates nothing.
"""
function _fvw_substeps!(fp::FVWPatch, dt::Float64, nsub::Int, threaded::Bool, op = nothing)
    work = fp.work
    h = dt / nsub
    acc = fp.sub_acc
    c = 0.0
    for j in 1:nsub
        c = max(c, wt_ssprk3!(fp.U, work, fp.W, h; threaded, open = op))
        for m in eachindex(acc)
            j == 1 ? copyto!(acc[m], work.Fsed[m]) : (acc[m] .+= work.Fsed[m])
        end
        j < nsub && copyto!(work.rhod_a, work.rhod_end)
    end
    for m in eachindex(acc)
        work.Fsed[m] .= acc[m] ./ nsub
    end
    return c
end

"""
    _fvw_nsub(fp, dt, threaded) -> m

The number of transport sub-steps of this model step. A fixed `options[:wt_substeps] = m`
returns `m`. Under `:auto` (`fp.substeps == 0`): the outflow Courant number `C` of the WHOLE
step, the measure `wt_ssprk3!` tests (`wt_courant`: the outflow of each sub-cell over the dry
density, the lesser of its start and end value, plus the fastest fall speed over the cell
height), formed here from the closure just diagnosed, before any transport of the step; then

    m = 1                          if C <= target,
    m = the smallest m with C/m <= target   otherwise.

THE BOUND. The sub-steps run on the step's one mass flux with the dry density linear in time,
so each sub-step's Courant number is at most `C/m` sub-cell by sub-cell (the lesser end density
of a sub-interval is at least the lesser end density of the whole step; the outflow and the fall
speed terms scale with `dt/m`), so the sub-steps meet the target to rounding; `wt_ssprk3!`
still enforces the 0.5 positivity bound on every sub-step. `m = 1` writes nothing the single
step does not write again identically (the end density and the Courant reduction), so the step
that follows is bitwise the unsplit one.

THE CAP. `m > fp.substeps_max` stops the run with the transport's Courant error, naming the
number, the `m` it needed and the sub-cell (found by a serial scan, on that path only).
The log gets one line whenever `m` changes from the previous step's.
"""
function _fvw_nsub(fp::FVWPatch, dt::Float64, threaded::Bool, op = nothing)
    m = fp.substeps
    if m == 0
        work = fp.work
        tgt = fp.substeps_target
        _wt_par!(_wt_ph_rhoend!, work, work.grid.ncol, threaded, dt)
        op === nothing || _wt_open_rhoend!(work, op)
        c = wt_courant(work, fp.W, dt; threaded, open = op)
        if !(c <= tgt)
            m = isfinite(c) ? max(2, ceil(Int, min(c / tgt, 1.0e9))) : typemax(Int)
            while isfinite(c) && c / m > tgt
                m += 1
            end
            if m > fp.substeps_max
                k, col = _fvw_courant_argmax(work, fp.W, dt, op)
                error("water transport: outflow Courant number $(c) of the step (ts = $(dt) s) " *
                      "needs m = $(isfinite(c) ? m : "∞") transport sub-steps for the sub-step " *
                      "target $(tgt), more than numerics.wt_substeps_max = $(fp.substeps_max) " *
                      "(largest at sub-cell k = $(k), column $(col)); the step is outside the " *
                      "positivity bound (reduce ts or raise wt_substeps_max)")
            end
        else
            m = 1
        end
    end
    if m != fp.nsub_last
        println("Scythe: FV water transport: $(m) sub-step(s) per model step" *
                (fp.substeps == 0 ? " (auto, step $(fp.steps + 1))" : ""))
        fp.nsub_last = m
    end
    fp.nsub_peak = max(fp.nsub_peak, m)
    return m
end

# The sub-cell of the largest outflow Courant number of a step of `dt` (the `wt_courant`
# measure, serially): the location of `_fvw_nsub`'s cap error.
function _fvw_courant_argmax(work::WTWork, W, dt::Float64, op = nothing)
    g = work.grid
    hz = g.az.h
    best = -Inf; kb = 0; cb = 0
    cols = op === nothing ? (1:g.ncol) : (op.ia:op.ib)
    @inbounds for i in cols, k in 1:g.nz
        out = _wt_outflow(g, work.Gx, work.Gy, work.Gz, k, i)
        rd = min(work.rhod_a[k, i], work.rhod_end[k, i])
        ws = 0.0
        for m in 1:work.nmom
            W[m] === nothing || (ws = max(ws, W[m][k, i]))
        end
        cc = rd > 0.0 ? dt * out / rd + dt * ws / hz[k] : Inf
        cc > best && (best = cc; kb = k; cb = i)
    end
    return kb, cb
end

# whether the first guess reads the second horizontal wind (the box's y wind, the cylinder's
# azimuthal wind)
_fvw_needs_v(work::WTWork) = work.grid.threeD
_fvw_needs_v(::WTRingWork) = true

# columns i1:i2 of the step's inputs (see `fvw_transport!`)
function _fvw_k_load!(work::WTAbstractWork, i1::Int, i2::Int, fp::FVWPatch)
    sh = fp.sh; kD = fp.kDim
    post = sh.post; cap = sh.cap; aux = sh.aux
    tmp = fp.tmp
    @inbounds for i in i1:i2
        # a nested child's ghost column is no patch row: the register fills it
        # (`_fvw_nest_prepare!`); on one patch `pc == i`
        pc = _fvw_pc(fp, i)
        if pc == 0
            for m in 1:fp.nmom
                fp.cn[m, i] = 0; fp.cm[m, i] = 0.0
            end
            for k in 1:kD
                tmp[k, i] = 0.0
            end
            fp.cc[i] = 0.0
            continue
        end
        r0 = (pc - 1) * kD
        for m in 1:fp.nmom
            u = fp.U[m]
            nn = 0; mn = 0.0
            for k in 1:kD
                v = post[r0+k, m]
                u[k, i] = v
                if v < 0.0
                    nn += 1; mn = min(mn, v)
                end
            end
            fp.cn[m, i] = nn; fp.cm[m, i] = mn
            Wm = fp.W[m]
            if Wm !== nothing
                c = fp.wcol[m]
                for k in 1:kD
                    Wm[k, i] = cap[r0+k, c]
                end
            end
        end
        if fp.diffuse
            for k in 1:kD
                fp.K[k, i] = aux[r0+k, FVW_KH]
            end
        end
        if fp.khcol > 0
            for k in 1:kD
                fp.KH[k, i] = cap[r0+k, fp.khcol]
            end
        end
        off = 0.0
        for k in 1:kD
            g = r0 + k
            rd0 = aux[g, FVW_RD0]; rd1 = aux[g, FVW_RD1]
            tmp[k, i] = 0.5 * (rd0 * aux[g, FVW_U0] + rd1 * aux[g, FVW_U1])
            (fp.started && _fvw_active(fp, i)) && (off = max(off, abs(rd0 / fp.rhod_prev[k, i] - 1.0)))
        end
        if _fvw_needs_v(work)
            for k in 1:kD
                g = r0 + k
                fp.tmpy[k, i] = 0.5 * (aux[g, FVW_RD0] * aux[g, FVW_V0] + aux[g, FVW_RD1] * aux[g, FVW_V1])
            end
        end
        fp.cc[i] = off
    end
    return nothing
end

# columns i1:i2 of the trace floor (see `fvw_transport!`, `wt_trace_floor!`)
function _fvw_k_floor!(work::WTAbstractWork, i1::Int, i2::Int, fp::FVWPatch, rd1)
    fp.nest === nothing &&
        return wt_trace_floor!(fp.U, work, rd1, i1, i2, fp.ismass, fp.floored, fp.fl_cm, fp.fl_cn, fp.fl_cneg)
    # a nested patch: the active columns only (a frozen column's state is the other patch's)
    op = fp.nest.op
    ac = _fvw_acols(op)
    @inbounds for i in i1:i2
        (i in ac) && continue
        fp.fl_cm[i] = 0.0; fp.fl_cneg[i] = 0
        for f in work.families
            fp.fl_cn[f.moments[1], i] = 0
        end
    end
    lo = max(i1, first(ac)); hi = min(i2, last(ac))
    lo <= hi && wt_trace_floor!(fp.U, work, rd1, lo, hi, fp.ismass, fp.floored, fp.fl_cm, fp.fl_cn, fp.fl_cneg)
    return nothing
end

# columns i1:i2 of the step's outputs (see `fvw_transport!`)
function _fvw_k_store!(work::WTAbstractWork, i1::Int, i2::Int, fp::FVWPatch, dt::Float64)
    sh = fp.sh; kD = fp.kDim
    g = work.grid; hz = g.az.h
    state = sh.state; post = sh.post; cap = sh.cap; out = sh.out
    fall = size(out, 2) >= FVW_OUT_HEAT          # options[:fallout_heating] (src/fallout_heating.jl)
    @inbounds for i in i1:i2
        pc = _fvw_pc(fp, i)
        if pc == 0 || !_fvw_active(fp, i)
            # a nested patch's frozen column: a child's ghost column is no patch row; a parent's
            # collar row keeps the child's restricted state (the projected copy and the physics
            # there read it), out of every census and with no energy increment
            for m in 1:fp.nmom
                fp.cn[m, i] = 0; fp.cn2[m, i] = 0; fp.cm2[m, i] = 0.0
            end
            fp.cc[i] = 0.0
            pc == 0 && continue
            r0 = (pc - 1) * kD
            for m in 1:fp.nmom
                u = fp.U[m]
                for k in 1:kD
                    state[r0+k, m] = u[k, i]
                end
            end
            for k in 1:kD
                out[r0+k, 1] = 0.0
                out[r0+k, 2] = 0.0
            end
            fall && fill!(view(out, (r0+1):(r0+kD), FVW_OUT_HEAT), 0.0)
            continue
        end
        r0 = (pc - 1) * kD
        wcol = 0.0
        for m in 1:fp.nmom
            u = fp.U[m]
            tn = 0; nneg = 0; mneg = 0.0; tot = 0.0
            for k in 1:kD
                v = u[k, i]
                state[r0+k, m] = v
                # per point: a point that entered the transport non-negative must leave it so
                (post[r0+k, m] >= 0.0 && v < 0.0) && (tn += 1)
                vol = _wt_vol(g, k, i)
                if v < 0.0
                    nneg += 1; mneg += vol * v
                end
                tot += vol * v
            end
            fp.cn[m, i] = tn; fp.cn2[m, i] = nneg; fp.cm2[m, i] = mneg
            _fvw_is_mass(fp.names[m]) && (wcol += tot)
        end
        fp.cc[i] = wcol
        # the sedimentation energy increment (`wt_sed_energy_increment!`, by column, the
        # moments in order) and the step-mean surface flux of all water mass
        for k in 1:kD
            out[r0+k, 1] = 0.0
            out[r0+k, 2] = 0.0
        end
        fall && fill!(view(out, (r0+1):(r0+kD), FVW_OUT_HEAT), 0.0)
        for m in 1:fp.nmom
            fp.ecol[m] == 0 && continue
            F = work.Fsed[m]; ce = fp.ecol[m]
            fall && _fallout_heat_col!(out, cap, F, ce, r0, i, hz, kD, dt)
            for k in 1:kD
                top = k < kD ? cap[r0+k+1, ce] * F[k+1, i] : 0.0
                out[r0+k, 1] += dt * (top - cap[r0+k, ce] * F[k, i]) / hz[k]
            end
            out[r0+1, 2] += F[1, i]
            # the ENERGY that flux carries through the ground (the census's
            # `ECEN_A_FVSED`), in the column's otherwise unused second row of `out[:, 2]`: of
            # the TOTAL energy, so with the c_m the capture is less by
            out[r0+2, 2] += (cap[r0+1, ce] + fp.ecar[m]) * F[1, i]
        end
        # the energy the diffused condensate carries, donor cell (`wt_diffusion_energy_increment!`),
        # into the same E_t increment as the sedimentation's
        if fp.diffuse
            for m in 1:fp.nmom
                fp.dcol[m] == 0 && continue
                F = work.Fdif[m]; ce = fp.dcol[m]
                for k in 1:kD
                    Fb = F[k, i]; Ft = F[k+1, i]
                    eb = k > 1 ? (Fb >= 0.0 ? cap[r0+k-1, ce] : cap[r0+k, ce]) : 0.0
                    et = k < kD ? (Ft >= 0.0 ? cap[r0+k, ce] : cap[r0+k+1, ce]) : 0.0
                    out[r0+k, 1] += dt * (eb * Fb - et * Ft) / hz[k]
                end
            end
        end
        # the energy the horizontally diffused condensate carries, donor sub-cell, from the
        # face ledgers of `wt_horizontal_diffusion!` (the horizontal mirror of the above)
        hd = fp.hd
        if hd !== nothing
            for m in 1:fp.nmom
                fp.dcol[m] == 0 && continue
                fp.nest === nothing ? _fvw_hdif_energy_col!(out, cap, hd, m, fp.dcol[m], i, kD, dt) :
                    _fvw_nest_hdif_energy_col!(out, cap, fp, hd, m, fp.dcol[m], i, dt)
            end
        end
    end
    return nothing
end

"""
    _fvw_hdif_energy_col!(out, cap, hd, m, ce, c, kD, dt)

The E_t increment (J m⁻³, added to `out[:, 1]` at sub-column `c`) carried by moment `m`'s
horizontal diffusion over the step: every face flux of the step-mean ledgers `hd.Fx[m]`,
`hd.Fy[m]` carries the specific energy (capture column `ce` of the patch `cap`) of its DONOR
sub-cell, as the vertical diffusion's partner does. Each face's energy flux leaves one sub-cell
and enters the other with the same area factor (walls and the cylinder's axis carry none), so
`Σ v out` is unchanged by it to rounding. [`wt_horizontal_diffusion_energy_increment!`](@ref)
on the patch's row layout.
"""
@inline function _fvw_hdif_energy_col!(out, cap, hd::WTHDiff, m::Int, ce::Int, c::Int,
                                       kD::Int, dt::Float64)
    g = hd.grid
    i, j, xl, xr, yl, yr = _wt_hfaces(g, c)
    vx = g.ax.v; vy = g.ay.v
    Fx = hd.Fx[m]; Fy = hd.Fy[m]
    r0 = (c - 1) * kD
    @inbounds for k in 1:kD
        r = (_fvw_hdif_eflux(g, hd.fx, Fx, cap, ce, kD, k, xl, i, j, false) -
             _fvw_hdif_eflux(g, hd.fx, Fx, cap, ce, kD, k, xr, i + 1, j, false)) / vx[i]
        if g.threeD
            r += (_fvw_hdif_eflux(g, hd.fy, Fy, cap, ce, kD, k, yl, j, i, true) -
                  _fvw_hdif_eflux(g, hd.fy, Fy, cap, ce, kD, k, yr, j + 1, i, true)) / vy[j]
        end
        out[r0+k, 1] += dt * r
    end
    return nothing
end

# the ring grid: the same partner on the azimuthal faces and the radial segments
@inline function _fvw_hdif_energy_col!(out, cap, hd::WTRingHDiff, m::Int, ce::Int, c::Int,
                                       kD::Int, dt::Float64)
    r0 = (c - 1) * kD
    _wtr_hdif_energy_col!((k, v) -> (@inbounds out[r0+k, 1] += v), hd, m,
                          (k, cc) -> (@inbounds cap[(cc-1)*kD+k, ce]), c, dt)
    return nothing
end

# the donor-cell energy flux of face q (face number f of its direction), 0 at a wall; `o` is
# the column's index along the other horizontal direction (j for an x face, i for a y face)
@inline function _fvw_hdif_eflux(g::WTGrid, fc::WTHFaces, F, cap, ce::Int, kD::Int, k::Int,
                                 q::Int, f::Int, o::Int, ydir::Bool)
    @inbounds begin
        l = fc.L[f]
        l == 0 && return 0.0
        Ff = F[k, q]
        d = Ff >= 0.0 ? l : fc.R[f]
        cd = ydir ? _wt_c(g, o, d) : _wt_c(g, d, o)
        return cap[(cd-1)*kD+k, ce] * Ff
    end
end

"""
    fvw_store!(mtile, sh, rowstart)

Phase B: the new FV state into `var_np1` (so the refit makes the projected copy), the
sedimentation energy increment into E_t, and the surface water flux into the domain water
census (`MC_W_SRC`), whose spline sedimentation term `_fvw_capture_stage!` zeroed.
"""
function fvw_store!(mtile, sh::FVWShared, rowstart::Int)
    fv = mtile.fvw
    vn = mtile.var_np1
    vars = mtile.model.grid_params.vars
    ie = vars["E_t"]
    kDim = mtile.model.grid_params.kDim
    n = size(vn, 1)
    r0 = rowstart - 1
    _tile_rows!(_fvw_store_rows!, n, vn, sh.state, sh.out, fv.ref, fv.slots, ie, r0, kDim)
    fallout_store!(mtile, sh.out, r0)       # the fallout's heat into p and Q_ss; a no-op with the option off
    fvw_trap_on(mtile.model) && fvw_trap(vn, mtile, "after the FV store (var_np1)")
    st = mtile.mc_water_stats
    eb = mtile.ebudget
    if size(st, 2) > 0 && length(eb.wxn) > 0
        ts = mtile.model.ts
        @inbounds for c in 1:(n ÷ kDim)
            st[MC_W_SRC, 1] -= eb.wxn[c] * ts * sh.out[r0+(c-1)*kDim+1, 2]
        end
        # the total-energy census: the energy the ledger took off E_t through the ground
        if !isempty(eb.wnom)
            @inbounds for c in 1:(n ÷ kDim)
                eb.ecen[ECEN_A_FVSED, 1] -= eb.wnom[c] * ts * sh.out[r0+(c-1)*kDim+2, 2]
                eb.ecen[ECEN_A_WSRC, 1] -= eb.wnom[c] * ts * sh.out[r0+(c-1)*kDim+1, 2]
            end
        end
    end
    return nothing
end

"""
    fvw_census_line(fp) -> String

One line for the log: steps, the largest closure residual |ε|, the largest outflow Courant
number, the water mass that left through the ground, and the patch transport time.
"""
function fvw_census_line(fp::FVWPatch)
    neg = join(["$(fp.names[m])=$(fp.phys_neg_min[m])" for m in 1:fp.nmom
                if fp.phys_neg_min[m] < 0.0], ",")
    dgs = fp.work.reconstruction === :dg ?
        "; DG ($(fp.work.dg_limiter)) " * (fp.work.dg_limiter === :zhangshu ? "scaled element share " :
            fp.work.dg_limiter === :subcell ? "limited cell share " : "fallback cell share ") * join(["$(fp.names[f.moments[1]])=" *
            string(round(fp.work.dg_fallback[f.moments[1]] / max(fp.work.dg_cells[f.moments[1]], 1); digits = 3))
            for f in fp.work.families], ",") : ""
    # the trace floor's removed water leaves the budget like the surface flux does
    wbud = fp.water - fp.water0 + fp.sfc_mass + fp.floor_mass
    fls = fp.floor ? "; trace floor (|lead| < eps*rho_d zeroes the family): $(fp.floor_pts) family point-steps " *
        "($(fp.floor_neg_pts) negative leads), removed $(fp.floor_mass) $(_fvw_unit(fp))" *
        " (by lead: " * join(["$(fp.names[f.moments[1]])=$(fp.floor_fam_pts[f.moments[1]])"
                              for f in fp.work.families if fp.floored[f.moments[1]]], ",") * ")" :
        "; trace floor off"
    # totals are per metre of y on the x-z slice, per radian of azimuth on the cylinder
    un = _fvw_unit(fp)
    # The budget closes over the FV moments alone only when the vapor is one of them; with the
    # vapor a spline slot (:fv_condensate/:dg_condensate) the FV moments exchange with it.
    closed = "rho_v" in fp.names
    btxt = closed ? "budget (W - W0 + surface + floor) $(wbud) $(un) (rel $(wbud / fp.water0))" :
                    "budget N/A (the vapor is a spline slot; the FV moments exchange with it)"
    hds = fp.hd === nothing ? "" :
        "; horizontal mixing: $(fp.hd.nsub[]) forward-Euler application(s) the latest step"
    fp.hd isa WTRingHDiff && (hds *= "; " * wt_ring_mixing_summary(fp.hd))
    hds *= _fvw_ring_census(fp.work, fp)
    return "Scythe: FV water: $(fp.steps) steps, domain FV water $(fp.water) $(un), $(btxt), " *
           "max |eps| $(fp.eps_max) 1/s, closure Gz vs rho_d w (rel L2, max) $(fp.gz_rel_max), max Courant " *
           "$(fp.courant_max), max dry-density refit offset $(fp.refit_offset_max), surface water $(fp.sfc_mass) $(un), transport " *
           "$(round(fp.seconds; digits = 2)) s on $(fp.threaded ? Threads.nthreads() : 1) thread(s) of process $(myid()); transport-made negatives $(fp.trans_new_neg); " *
           "negative post-physics point-steps $(fp.phys_neg_pts)" *
           (isempty(neg) ? "" : " (min $(neg))") *
           "; carried negatives now: " *
           join(["$(fp.names[m])=$(fp.carried_neg_pts[m]) pts/$(fp.carried_neg[m])" for m in 1:fp.nmom
                 if fp.carried_neg_pts[m] > 0], ",") * dgs * fls * hds *
           (fp.substeps == 1 ? "" :
            "; transport sub-steps " * (fp.substeps == 0 ? "auto (target Courant " *
                "$(fp.substeps_target), cap $(fp.substeps_max))" : "$(fp.substeps)") *
            ", max m this run $(fp.nsub_peak)") * _fvw_nest_line(fp)
end

# the nest register's clause of the census line (empty on one patch)
function _fvw_nest_line(fp)
    nst = fp.nest
    nst === nothing && return ""
    un = _fvw_unit(fp)
    parts = String[]
    for l in nst.links
        push!(parts, "$(l.role) side $(l.side): sent $(l.sent) $(un), delivered $(l.received) $(un), " *
                     "latest message $(l.lastsent) $(un)")
    end
    return "; nest register (" * join(parts, "; ") * "; in transit to this patch $(nst.transit) $(un); " *
           "transport budget through the register max |res| $(nst.res_max) of the patch water per step (relative to the budget's largest term))" *
           _fvw_nest_mix_line(fp)
end

# ── The nest register's model side (src/nesting.jl drives it) ────────────────────────────────

"""
    FVWNestDown

Parent to child, once per parent step (and once at `t = 0`): the face's decided dry-air mass
flux `G` (nz, area-weighted), the parent's booked outflow of the step as a rate `rate`
(nz, nmom; the child delivers it over its sub-steps of the same window), and the parent's cell
next to the interface at the step's end `blk` (`wt_nest_pack!`), the child's ghost source.
"""
struct FVWNestDown
    G::Vector{Float64}
    rate::Matrix{Float64}
    blk::Array{Float64,3}
    mix::Union{Nothing,FVWNestDownMix}     # the horizontal water mixing's (`nothing` when off)
end

"""
    FVWNestUp

Child to parent, at the end of the child's cycle (and once at `t = 0`): the child's booked
outflow integrated over the window `mout` (nz, nmom; the parent delivers it as a rate over its
next step), and the child's state restricted onto the parent's collar `coll`.
"""
struct FVWNestUp
    mout::Matrix{Float64}
    coll::Array{Float64,3}
    mix::Union{Nothing,FVWNestUpMix}       # the horizontal water mixing's (`nothing` when off)
end

# Σ over the active columns of v h_z u for a patch-row vector u (the patch's own water, the
# frozen columns excluded)
function _fvw_nest_total(fp::FVWPatch, u::AbstractVector)
    op = fp.nest.op; c0 = fp.nest.col0; kD = fp.kDim; g = fp.work.grid
    s = 0.0
    @inbounds for i in _fvw_acols(op)
        r0 = (i - c0 - 1) * kD
        for k in 1:kD
            s += _wt_vol(g, k, i) * u[r0+k]
        end
    end
    return s
end

"""
    _fvw_nest_prepare!(fp, rd0, rd1)

A nested patch's step, after the moments are loaded: the FV-sized start and end dry densities of
the closure (`raf`, `rbf`; the patch columns as on one patch), and every frozen column: a
parent's collar takes the child's restricted state (`coll`, moments and dry density), a child's
ghost cell the parent's adjacent cell interpolated to the window fraction `theta` and prolonged
(`wt_nest_ghost!`); nothing falls out of or diffuses in a frozen column, and none of its numbers
enter this patch's census.
"""
function _fvw_nest_prepare!(fp::FVWPatch, rd0, rd1)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_prepare!(fp, fp.nest, rd0, rd1)
    nst = fp.nest; kD = fp.kDim; c0 = nst.col0
    raf = nst.raf; rbf = nst.rbf
    @inbounds for pc in 1:fp.npc
        i = pc + c0
        for k in 1:kD
            raf[k, i] = fp.started ? fp.rhod_prev[k, i] : rd0[k, pc]
            rbf[k, i] = rd1[k, pc]
        end
    end
    for l in nst.links
        f = l.face
        if l.role === :parent
            wt_nest_unpack!(fp.U, raf, f.frozen, l.coll)
        else
            wt_nest_ghost!(fp.U, raf, l.blk0, l.blk1, nst.theta, l.ovg, l.scr)
        end
        @inbounds for c in f.frozen
            for k in 1:kD
                rbf[k, c] = raf[k, c]
            end
            for m in 1:fp.nmom
                Wm = fp.W[m]
                Wm === nothing || (for k in 1:kD; Wm[k, c] = 0.0; end)
                fp.cn[m, c] = 0; fp.cm[m, c] = 0.0
            end
            fp.diffuse && (for k in 1:kD; fp.K[k, c] = 0.0; end)
            fp.cc[c] = 0.0
        end
    end
    return nothing
end

# the patch's own water (mass moments) on the active columns of the step arrays
function _fvw_nest_water(fp::FVWPatch)
    op = fp.nest.op; g = fp.work.grid; im = fp.nest.ismass
    s = 0.0
    for m in 1:fp.nmom
        im[m] || continue
        s += wt_total_active(fp.U[m], g, first(_fvw_acols(op)), last(_fvw_acols(op)))
    end
    return s
end
# the books' net content into the patch so far (inflow applied minus outflow booked)
function _fvw_nest_io(fp::FVWPatch)
    s = 0.0
    for l in fp.nest.links
        s += _fvw_nest_content(fp, l.face.min) - _fvw_nest_content(fp, l.face.mout)
        l.mix === nothing ||
            (s += _fvw_nest_content(fp, l.mix.x.min) - _fvw_nest_content(fp, l.mix.x.mout))
    end
    return s
end

# the content (mass moments, Σ_k h_k) of an (nz, nmom) register matrix
function _fvw_nest_content(fp::FVWPatch, M::AbstractMatrix)
    hz = fp.work.grid.az.h; im = fp.nest.ismass
    s = 0.0
    @inbounds for m in axes(M, 2)
        im[m] || continue
        for k in axes(M, 1)
            s += hz[k] * M[k, m]
        end
    end
    return s
end

"""
    fvw_nest_load_state!(fp, physical, rdbar, rd_slot)

Fill the FV step arrays from the carried state outside a step (start-up): every patch column of
`fp.U` from `sh.state`, and of the end dry density `rbf` from `physical` (the materialized patch:
`ρ_d' + ρ̄_d`), so the first messages (`fvw_nest_down_msg`, `fvw_nest_up_msg`) can be formed.
"""
function fvw_nest_load_state!(fp::FVWPatch, physical::AbstractArray, rdbar::AbstractVector,
                              rd_slot::Int)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_load!(fp, fp.nest, physical, rdbar, rd_slot)
    nst = fp.nest; kD = fp.kDim; c0 = nst.col0
    @inbounds for pc in 1:fp.npc
        i = pc + c0; r0 = (pc - 1) * kD
        for m in 1:fp.nmom
            u = fp.U[m]
            for k in 1:kD
                u[k, i] = fp.sh.state[r0+k, m]
            end
        end
        for k in 1:kD
            nst.rbf[k, i] = physical[r0+k, rd_slot, 1] + rdbar[k]
        end
    end
    return nothing
end

"""
    fvw_nest_down_msg(fp, li, dt; initial = false) -> FVWNestDown

The parent's window for the child at link `li`, after its step of `dt` (or, `initial`, at
`t = 0`: the adjacent cell only): the face's decided mass flux, its booked outflow as a rate
(`mout/dt`, then the face's books are reset), its adjacent cell from the step's result. Books the
content sent.
"""
function fvw_nest_down_msg(fp::FVWPatch, li::Int, dt::Float64; initial::Bool = false)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_down(fp, fp.nest, li, dt, initial)
    nst = fp.nest; l = nst.links[li]
    l.role === :parent || error("nest register: link $(li) is not a parent link")
    f = l.face
    blk = zeros(size(l.blk1))
    wt_nest_pack!(blk, fp.U, nst.rbf, l.adj)
    if initial
        return FVWNestDown(zeros(length(f.G)), zeros(size(f.mout)), blk, nothing)
    end
    c = _fvw_nest_content(fp, f.mout)
    l.sent += c; l.lastsent = c
    msg = FVWNestDown(copy(f.G), f.mout ./ dt, blk, _fvw_nest_mix_down(fp, l, dt))
    return msg
end

"""
    fvw_nest_up_msg(fp, li; mout = nothing, mix = nothing) -> FVWNestUp

The child's message to the parent at link `li` at the end of its cycle: the outflow booked over
the window (or, at start-up, `mout` and the mixing's `mix`: zero, or a restart's pending
delivery) and its state
restricted onto the parent's collar. Books the content sent.
"""
function fvw_nest_up_msg(fp::FVWPatch, li::Int; mout = nothing, mix = nothing)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_up(fp, fp.nest, li, mout, mix)
    nst = fp.nest; l = nst.links[li]
    l.role === :child || error("nest register: link $(li) is not a child link")
    coll = zeros(size(l.coll))
    wt_nest_restrict!(coll, fp.U, nst.rbf, l.ovr)
    M = mout === nothing ? copy(l.face.mout) : copy(mout)
    c = _fvw_nest_content(fp, M)
    l.lastsent = c
    if mout === nothing
        # the window's books: the outflow sent, and the parent's outflow delivered here
        l.sent += c
        l.received += _fvw_nest_content(fp, l.face.min)
    end
    return FVWNestUp(M, coll, _fvw_nest_mix_up(fp, l, mix))
end

"""
    fvw_nest_take_down!(fp, li, msg; initial = false)

The child at link `li` takes the parent's window: the ghost source rolls (`blk0 ← blk1`,
`blk1 ← msg.blk`), the face's imposed mass flux and the inflow rate are the parent's. At start-up
(`initial`) both ghost blocks are the parent's initial cell.
"""
function fvw_nest_take_down!(fp::FVWPatch, li::Int, msg::FVWNestDown; initial::Bool = false)
    l = fp.nest.links[li]
    l.role === :child || error("nest register: link $(li) is not a child link")
    initial ? copyto!(l.blk0, msg.blk) : copyto!(l.blk0, l.blk1)
    copyto!(l.blk1, msg.blk)
    copyto!(l.face.G, msg.G)
    copyto!(l.face.rin, msg.rate)
    _fvw_nest_mix_take_down!(l, msg.mix)
    return nothing
end

"""
    fvw_nest_take_up!(fp, li, msg, dt)

The parent at link `li` takes the child's message at the start of its step of `dt`: the collar's
restricted state, and the child's booked outflow delivered as a rate over this step. The content
delivered is booked, and the patch's in-transit content (what this step delivers) recorded.
"""
function fvw_nest_take_up!(fp::FVWPatch, li::Int, msg::FVWNestUp, dt::Float64)
    nst = fp.nest; l = nst.links[li]
    l.role === :parent || error("nest register: link $(li) is not a parent link")
    copyto!(l.coll, msg.coll)
    l.face.rin .= msg.mout ./ dt
    c = _fvw_nest_content(fp, msg.mout)
    l.received += c
    # the mixing's delivery is content in transit to this patch too
    return c + _fvw_nest_mix_take_up!(fp, l, msg.mix, dt)
end

"The register content of a child's message `msg` (what `fvw_nest_take_up!` returns), read only."
fvw_nest_up_content(fp::FVWPatch, msg::FVWNestUp) =
    _fvw_nest_content(fp, msg.mout) + (msg.mix === nothing ? 0.0 : _fvw_nest_content(fp, msg.mix.mout))

"""
    fvw_nest_write_collar!(fp)

A parent's collar rows of the carried state `sh.state` take the child's restricted state (so the
tiles' `fvw_load!` gives the physics and the projected copy the child's water there).
"""
function fvw_nest_write_collar!(fp::FVWPatch)
    fp.nest isa FVWRingNest && return _fvw_ring_nest_collar!(fp, fp.nest)
    nst = fp.nest; kD = fp.kDim; c0 = nst.col0
    for l in nst.links
        l.role === :parent || continue
        @inbounds for (j, c) in enumerate(l.face.frozen)
            r0 = (c - c0 - 1) * kD
            for m in 1:fp.nmom, k in 1:kD
                fp.sh.state[r0+k, m] = l.coll[k, j, m]
            end
        end
    end
    return nothing
end

"""
    fvw_nest_reset!(fp, role)

Zero the books of every face where this patch has `role` (`:parent`: at each of its steps;
`:child`: at the start of each window).
"""
function fvw_nest_reset!(fp::FVWPatch, role::Symbol)
    for l in fp.nest.links
        l.role === role || continue
        wt_open_reset!(l.face)
        l.mix === nothing || wt_nest_mix_reset!(l.mix.x)
    end
    return nothing
end

# the ring grid's own census: the azimuthal scheme and the share of cell-stages the outflow net
# and the Zhang-Shu scaling touched, per family lead
_fvw_ring_census(::WTWork, fp) = ""
function _fvw_ring_census(w::WTRingWork, fp)
    sh(v) = join(["$(fp.names[f.moments[1]])=" *
                  string(round(v[f.moments[1]] / max(w.cell_stages[f.moments[1]], 1); sigdigits = 3))
                  for f in w.families], ",")
    return "; RLR rings (azimuth $(w.azimuthal), radial PLM + profile mortar): net-scaled cell share " *
           sh(w.net_cells) * ", Zhang-Shu-scaled cell share " * sh(w.zs_cells)
end

# the census unit of the FV totals: per metre of y (slice), per radian (cylinder), kg (box)
_fvw_unit(fp) = _fvw_unit(fp.work.grid)
_fvw_unit(g::WTGrid) = g.threeD ? "kg" : g.ax.cylindrical ? "kg/rad" : "kg/m"
_fvw_unit(::WTRingGrid) = "kg"

"""
    fvw_sidecar_path(checkpoint) -> String

The FV water sidecar of a restart checkpoint: `<checkpoint without .jld2>_fvw.jld2`.
"""
fvw_sidecar_path(cp::AbstractString) = (endswith(cp, ".jld2") ? cp[1:end-5] : cp) * "_fvw.jld2"

"""
    fvw_write_restart(model, t, fp)

Write the FV sidecar beside `write_restart`'s checkpoint for time `t`: the carried moments, the
previous pre-refit dry density the next closure starts from, and the moment names.
"""
function fvw_write_restart(model, t::Float64, fp::FVWPatch)
    path = fvw_sidecar_path(checkpoint_path(model.output_dir, t))
    # DG: the fallback (MOOD) / scaled (Zhang-Shu) cell-stage map since the last checkpoint, per
    # moment (3x3 cells), written beside the state and cleared -- the by-region diagnostic
    dgm = [copy(m) for m in fp.work.dg_map]
    if fp.nest === nothing
        JLD2.jldsave(path; state = Matrix(fp.sh.state), rhod_prev = copy(fp.rhod_prev),
                     started = fp.started, names = fp.names, dg_map = dgm,
                     dg_limiter = String(fp.work.dg_limiter), _cec_sidecar(fp)...)
    else
        # a nested patch: the register's delivery in transit, held by the child (its last
        # window's booked outflow, which its parent delivers over its next step), per child link
        # (empty matrices at parent links); and the books
        nm = [l.role === :child ? copy(l.face.mout) : zeros(ntuple(_ -> 0, ndims(l.face.mout))) for l in fp.nest.links]
        JLD2.jldsave(path; state = Matrix(fp.sh.state), rhod_prev = copy(fp.rhod_prev),
                     started = fp.started, names = fp.names, dg_map = dgm,
                     dg_limiter = String(fp.work.dg_limiter), nest_mout = nm,
                     nest_roles = [String(l.role) for l in fp.nest.links],
                     nest_sides = [String(l.side) for l in fp.nest.links],
                     _fvw_nest_mix_sidecar(fp)..., _cec_sidecar(fp)...)
    end
    foreach(m -> fill!(m, 0.0), fp.work.dg_map)
    return nothing
end

"""
    fvw_nest_pending(model, fp) -> Vector

Per link of a nested patch's register: the delivery in transit at start-up, i.e. a child link's
`nest_mout` from the restart sidecar (the outflow of the window that ended at the checkpoint,
which its parent had not yet delivered), or zeros (a cold start; and at every parent link). A
checkpoint written without a register (spline water) has none: zeros.
"""
function fvw_nest_pending(model, fp::FVWPatch)
    nst = fp.nest
    out = [zeros(size(l.face.mout)) for l in nst.links]
    endswith(model.initial_conditions, ".jld2") || return out
    side = fvw_sidecar_path(model.initial_conditions)
    isfile(side) || return out
    d = JLD2.load(side)
    haskey(d, "nest_mout") || return out
    roles = d["nest_roles"]; sides = d["nest_sides"]
    (length(roles) == length(nst.links) &&
     all(i -> roles[i] == String(nst.links[i].role) && sides[i] == String(nst.links[i].side),
         eachindex(roles))) ||
        error("FV water: the restart sidecar $(side) holds a nest register of other interfaces " *
              "($(roles), $(sides)) than this patch's")
    for (i, l) in enumerate(nst.links)
        l.role === :child || continue
        size(d["nest_mout"][i]) == size(out[i]) ||
            error("FV water: the restart sidecar $(side) holds a delivery of shape $(size(d["nest_mout"][i])) " *
                  "at link $(i), this patch's face books $(size(out[i])) (another grid or ring rule)")
        copyto!(out[i], d["nest_mout"][i])
    end
    return out
end

"""
    fvw_fv_slots(model) -> Vector{Int}

The slots the FV transport carries under the run's `options[:water_transport]` (none under
`:spline`): every condensate moment, and the vapor under `:fv`/`:dg`.
"""
function fvw_fv_slots(model)
    water_transport_fv(model.options) || return Int[]
    vars = model.grid_params.vars
    s = Int[mc_slot(vars, "rho_c"), mc_slot(vars, "rho_r")]
    nr = mc_optional_slot(vars, "n_r"); nr > 0 && push!(s, nr)
    for i in mc_ice_slot_indices(vars)
        i > 0 && push!(s, i)
    end
    water_transport_mode(model.options) in (:fv, :dg) && push!(s, mc_slot(vars, "rho_v"))
    return s
end

"""
    fvw_regular_overwrite!(reg_phys, reg_pts, grid, model)

The regular-grid output of an FV run: the spline evaluation `reg_phys` of an FV slot is the
projected copy, not the model's water, so its value column is replaced by the carried FV state
of the sub-cell that contains each regular point (read from `grid.physical`, which holds the FV
state on the mish at every output). Piecewise constant, so a non-negative state stays
non-negative in the file. A no-op under `:spline`.
"""
function fvw_regular_overwrite!(reg_phys::AbstractArray, reg_pts::AbstractMatrix, grid, model)
    slots = fvw_fv_slots(model)
    isempty(slots) && return reg_phys
    if fvw_rings(model.equation_set)
        # the RLR cylinder: the regular point (r, λ, z) lies in radial row i, in the sector of
        # ring i centred nearest λ, and in vertical sub-cell k
        g = fvw_ring_grid(grid, model)
        kDim = g.nz
        for r in 1:size(reg_pts, 1)
            i = clamp(searchsortedlast(g.ar.xf, reg_pts[r, 1]), 1, g.nr)
            m = _wtr_cellidx(reg_pts[r, 2], g.N[i], g.org[i])
            k = clamp(searchsortedlast(g.az.xf, reg_pts[r, end]), 1, kDim)
            gg = (g.off[i] + m - 1) * kDim + k
            for s in slots
                reg_phys[r, s, 1] = grid.physical[gg, s, 1]
            end
        end
        return reg_phys
    end
    isb = first(grid.ibasis.data); ksb = first(grid.kbasis.data)
    ax = WTAxis(isb.params.xmin, isb.params.xmax, isb.params.num_cells;
                cylindrical = fvw_cylindrical(model.equation_set))
    az = WTAxis(ksb.params.xmin, ksb.params.xmax, ksb.params.num_cells)
    kDim = az.n
    t3 = fvw_threeD(model.equation_set)
    ay = t3 ? (jsb = first(grid.jbasis.data);
               WTAxis(jsb.params.xmin, jsb.params.xmax, jsb.params.num_cells)) : WT_UNIT_AXIS
    for r in 1:size(reg_pts, 1)
        i = clamp(searchsortedlast(ax.xf, reg_pts[r, 1]), 1, ax.n)
        k = clamp(searchsortedlast(az.xf, reg_pts[r, end]), 1, kDim)
        j = t3 ? clamp(searchsortedlast(ay.xf, reg_pts[r, 2]), 1, ay.n) : 1
        g = ((i - 1) * ay.n + (j - 1)) * kDim + k
        for s in slots
            reg_phys[r, s, 1] = grid.physical[g, s, 1]
        end
    end
    return reg_phys
end

"""
    fvw_trap_on(model) -> Bool

`options[:fv_nonfinite_trap]` (default false): a diagnostic. Every FV step checks the tile's
`var_np1` after the columns and after the FV store, and the patch state after the transport,
and stops at the first non-finite value naming the stage, the slot(s), the point and the
values of every slot there — the attribution a bare "non-finite spectral coefficient" lacks.
"""
fvw_trap_on(model) = get(model.options, :fv_nonfinite_trap, false)::Bool

function fvw_trap(A::AbstractMatrix, mtile, stage::String)
    @inbounds for g in axes(A, 1), s in axes(A, 2)
        isfinite(A[g, s]) && continue
        names = Dict(v => k for (k, v) in mtile.model.grid_params.vars)
        bad = [names[j] for j in axes(A, 2) if !isfinite(A[g, j])]
        pt = mtile.tilepoints
        vals = join(["$(names[j])=$(A[g, j]) (n: $(mtile.tile.physical[g, j, 1]))" for j in axes(A, 2)], ", ")
        error("FV non-finite trap $(stage): slot(s) $(join(bad, ",")) at tile row $(g) " *
              "(x = $(pt[g, 1]), z = $(pt[g, end])); all slots there: $(vals)")
    end
    return nothing
end

function fvw_trap_state(fp, model)
    sh = fp.sh
    @inbounds for m in 1:fp.nmom, g in axes(sh.state, 1)
        isfinite(sh.state[g, m]) && continue
        isempty(sh.post) && error("FV non-finite trap after the transport: $(fp.names[m]) at " *
            "patch row $(g) = $(sh.state[g, m]) (the post-physics values are on the tiles)")
        error("FV non-finite trap after the transport: $(fp.names[m]) at patch row $(g) " *
              "= $(sh.state[g, m]); post-physics there $(sh.post[g, m]); " *
              "all post moments: " * join(["$(fp.names[j])=$(sh.post[g, j])" for j in 1:fp.nmom], ", "))
    end
    return nothing
end
