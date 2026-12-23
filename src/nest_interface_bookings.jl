# Conservative interface bookings of nested patches (OPT-IN: `options[:nest_interface_bookings]`,
# `numerics.nest_interface_bookings` = off | conservative). DEFAULT `:off`: no key, no code path
# (`nest_books_setup` returns `nothing`, no channel is created), the model before the option, bitwise.
#
# WHY (reference/Scythe_hydrometeor_transport_implementation.tex, sections nestcons* and the
# build section that follows them; reference/session_2026-11_psd_aerosol/
# nest_conservative_relax_study and nest_conservative_relax_build). Each patch's spline dynamics
# integrate exactly the face flux of ITS OWN spline at the junction x_I,
#     Phi_z = c_I sum_k S_zk [(qbar + q') u](x_I, z_k)         (E_t with its work term: E_t + p),
# with the AB3 weights of the step. Under the per-step reset of the child's border the two
# patches' splines agree at x_I in value, slope and curvature and the two face fluxes cancel; the
# domain's residual is then the two refit errors at the interface, the child's pin error Pin and
# the parent's collar transfer T. Under the relaxed border (`nest_border_relax = a > 0`) the
# fluxes stop cancelling as well (face mismatch a times the child's free-fit departure). The study
# measured all three terms and selected, among a dozen constructions, the one that conserves by
# construction without touching the child (variant "K5p"):
#   * the child's border is the plain relaxed blend (or the reset at a = 0): nothing here writes it;
#   * the parent's collar transfer T is removed on the parent's own interface zone, where it is made;
#   * the child's agreed face flux M_c (its face contributions summed over the parent's step) and
#     its pin error Pin_c are booked on the parent's interface zone ONE WINDOW LATE, replacing the
#     parent's own face contribution of that step: the parent takes  G = -M_c - Pin_c - ff_p
#     (the condensate register's pattern: one agreed flux, delivered to the other patch as a
#     rate one window late; what is in transit is booked by the census);
#   * every booking of the conserved slots (rho_d, E_t, the vapor slot and, with MYNN, the TKE
#     slot) is a B-space increment lambda_z D_z along the `:local` directions of
#     src/nest_mass_refit.jl (the minimum-norm shape on the NEST_MASS_LOCAL_COEFFS free
#     coefficients next to the interface), exact in the nominal books;
#   * the bookings carry their PARTNER in p and Q_ss: the pointwise increments that hold
#     R = E_t - E_implied(T_eos, ...), the model's rule for every operator that changes the
#     readings differently from the anchors (`nest_booking_partner`; the derivation is in the
#     implementation record). Without it a density booked at unchanged p moves T_eos by
#     -T drho/rho (measured: the zone temperature error 2.86 K against 1.88 K).
# Conservative to rounding plus what is in transit (the census adds it, `nest_books_transit!`).
#
# DESIGN RULES KEPT. The child's border comes from the parent and the parent's collar from the
# child (Ooyama/DeMaria); nothing writes the parent's border or the child's trio. No post-hoc
# correction is spread over a patch: every booking lives within NEST_MASS_LOCAL_COEFFS + 3 own
# cells of the interface. Negative water is never clamped and no state is capped. Numerics are
# per patch and per interface, in the patch's own coefficients: any nest depth (a middle patch
# is a child on one side and a parent on the other), a sub-cycled child (its window sums its
# steps), the axisymmetric cylinder (c_I = x_I) and the x-z slice.
#
# SCOPE (refused, not run unverified): RiRk (this file) and RLR (src/nest_interface_bookings_rlr.jl);
# `exact_si` (the nested exact-SI interface condition); one patch; a patch that is a child on
# both sides; spline water (the spline condensate's interface terms are not booked: use the
# FV/DG condensate, the default on nests, which crosses through the conservative register);
# `nest_mass_refit` or `nest_water_refit` not off (they correct the same refit errors a second
# time; the bookings make them unnecessary).
#
# RESTART. The bookings in transit at a checkpoint (the child's last window, the parent's own last
# face contribution) are stored in the checkpoint (`nest_books_record!`) and restored at the
# restart, so the books close across it; a restart from a checkpoint without them starts the
# transit at zero (a one-window gap, printed).

"The values of `options[:nest_interface_bookings]` (absent = `:off`)."
const NEST_INTERFACE_BOOKINGS_MODES = (:off, :conservative)

"""
    nest_interface_bookings_mode(options) -> Symbol

`options[:nest_interface_bookings]`, `:off` when the key is absent (the default).
"""
nest_interface_bookings_mode(o::AbstractDict) = get(o, :nest_interface_bookings, :off)::Symbol

"""
    nest_books_names(model) -> Vector{String}

The conserved slots the bookings carry, in order: `rho_d`, `E_t`, the prognostic vapor
(`vapor_var_name`) and, with the MYNN closure, its TKE slot (`tke_var_name`; part of the census
energy).
"""
function nest_books_names(model)
    o = model.options
    names = ["rho_d", "E_t", vapor_var_name(o)]
    get(o, :mynn, false) === true && push!(names, tke_var_name(o))
    return names
end

"""
    validate_nest_interface_bookings(models, r3x_sides)

Refuse an unsupported request at `build_nest` (see the file header). `r3x_sides[i]` is the number
of child (R3X) sides of patch `i`. Inert when off.
"""
function validate_nest_interface_bookings(models, r3x_sides::Vector{Int})
    o = models[1].options
    mode = get(o, :nest_interface_bookings, :off)
    mode isa Symbol && mode in NEST_INTERFACE_BOOKINGS_MODES || throw(ArgumentError(
        "options[:nest_interface_bookings] = $(repr(mode)): must be one of $(NEST_INTERFACE_BOOKINGS_MODES)"))
    mode === :off && return nothing
    geom = models[1].grid_params.geometry
    geom in ("RiRk", "RLR") || throw(ArgumentError(
        "options[:nest_interface_bookings] = :$(mode) is built for RiRk (x-z, axisymmetric) and RLR " *
        "nests only, got geometry \"$(geom)\""))
    nest_mass_refit_mode(o) === :off || throw(ArgumentError(
        "options[:nest_interface_bookings] = :$(mode) with nest_mass_refit = :$(nest_mass_refit_mode(o)): " *
        "the bookings remove the parent's collar transfer and book the child's pin error " *
        "themselves; the refit constraint would correct them a second time. Set nest_mass_refit = off"))
    nest_water_refit_mode(o) === :off || throw(ArgumentError(
        "options[:nest_interface_bookings] = :$(mode) with nest_water_refit = :$(nest_water_refit_mode(o)): " *
        "the bookings carry the vapor slot's interface terms themselves; the vapor constraint " *
        "would correct them a second time. Set nest_water_refit = off"))
    for (i, m) in enumerate(models)
        get(m.options, :exact_si, false) === true && throw(ArgumentError(
            "options[:nest_interface_bookings] = :$(mode) is not verified with exact_si (patch $(i)): " *
            "the nested exact-SI interface condition is not the explicit face flux the bookings book"))
        uses_pressure_reference(m.equation_set) || throw(ArgumentError(
            "options[:nest_interface_bookings] = :$(mode): equation set $(m.equation_set) (patch $(i)) " *
            "has no pressure reference; the bookings are built for the moist-compressible sets"))
        wm = water_transport_mode(m.options)
        (wm === :fv_condensate || wm === :dg_condensate) || throw(ArgumentError(
            "options[:nest_interface_bookings] = :$(mode) with water_transport = :$(wm) (patch $(i)): " *
            "the spline condensate's interface exchange is not booked (and the all-water FV/DG " *
            "carries no spline vapor). Use the FV/DG condensate (dg_condensate, the default on nests), " *
            "which crosses the interfaces through the conservative register"))
        r3x_sides[i] > 1 && throw(ArgumentError(
            "options[:nest_interface_bookings] = :$(mode): patch $(i) is a child on both sides; " *
            "splitting its pin error between two interfaces is not built"))
        vars = m.grid_params.vars
        for n in vcat(nest_books_names(m), ["p", "Q_ss", "u", "w"])
            haskey(vars, n) || throw(ArgumentError(
                "options[:nest_interface_bookings]: slot \"$(n)\" is not a variable of patch $(i)"))
        end
        for n in nest_books_names(m)
            spec = get(m.grid_params.positivity, n, nothing)
            (spec !== nothing && haskey(spec, :i)) && throw(ArgumentError(
                "options[:nest_interface_bookings]: slot \"$(n)\" carries an i-direction positivity " *
                "bound on patch $(i) (a nonlinear fit); a linear booking cannot act on it"))
        end
    end
    return nothing
end

"""
    nest_interface_bookings_notice(models) -> Union{String,Nothing}

The start-up line of a nested run with the bookings on; `nothing` when off.
"""
function nest_interface_bookings_notice(models)
    mode = nest_interface_bookings_mode(models[1].options)
    mode === :off && return nothing
    return "Scythe: numerics.nest_interface_bookings = $(mode) (explicit): every parent removes its " *
           "collar transfer on its interface zone and books its child's face flux and pin error " *
           "one window late, with the EOS partner in p and Q_ss; slots " *
           join(nest_books_names(models[1]), ", ") * "; what is in transit is in the census"
end

"Record the mode in a checkpoint `write_restart` just wrote (only where the options carry the key)."
function nest_interface_bookings_record!(path::AbstractString, o::AbstractDict, dir::AbstractString = "")
    haskey(o, :nest_interface_bookings) || return nothing
    JLD2.jldopen(path, "r+") do f
        f["nest_interface_bookings"] = String(o[:nest_interface_bookings]::Symbol)
    end
    # the bookings in transit of the patch writing to `dir`, when it runs on this process
    nb = get(NEST_BOOKS_LIVE, dir, nothing)
    nb === nothing || nest_books_record!(path, nb)
    return nothing
end

# ── The partner ──────────────────────────────────────────────────────────────────────────────

"""
    nest_booking_partner(drho_d, drho_v, drho_t, dE_t, Tk, rho_d, rho_v, geo, drvs_dT, drvs_dp;
                         cl = 0.0, hold = :R) -> (dp, dq, dT)

The pressure and `Q_ss` increments that hold `R = E_t − E_implied(T_eos, ρ_d, ρ_v, ρ_l, ρ_i, ρ_t,
geo)` ([`implied_total_energy`](@ref)) when a booking changes the dry density by `drho_d`, the
RECOVERED vapor by `drho_v`, the derived total density by `drho_t` (`drho_d + α_v dν_v`: the water
anchor) and the total energy by `dE_t`, at fixed condensate and velocity. With
`∂E_implied/∂T = ρ_d C_vt` (`cl` = `ρ_l C_l + ρ_i C_i`, the condensate's share, 0 when not read),

    ρ_d C_vt dT = dE_t − C_vd T drho_d − C_vv T drho_v − geo drho_t,
    dp = T (R_d drho_d + R_v drho_v) + (ρ_d R_d + ρ_v R_v) dT          (p = (ρ_d R_d + ρ_v R_v) T),
    dq = drho_v − (∂ρ_v*/∂T dT + ∂ρ_v*/∂p dp).

When `dE_t` is the energy the added masses carry at the local temperature
(`(C_vd T + geo) drho_d + C_vv T drho_v + geo α_v dν_v`), `dT = 0` and `dp = T (R_d drho_d + R_v
drho_v)`: the fixed-temperature booking. Linear at the frozen coefficients (the residual it
leaves is second order in the booked masses), as every partner of the model.

`hold = :T` sets `dT = 0` whatever `dE_t` is: the FIXED-TEMPERATURE booking (the masses enter at
the local temperature; `R` then changes by `dE_t` minus their fixed-temperature energy). That is
what the bookings use ([`NEST_BOOKS_HOLD`](@ref)): measured on the storm crossing, holding `R`
instead put the parent's E_t booking (whose collar-transfer and pin parts are refit errors of the
E_t field, not the energy of the booked masses) into the temperature, and the zone error grew past
the plain relaxation's, while the fixed-temperature form kept the study's accuracy.
"""
@inline function nest_booking_partner(drho_d, drho_v, drho_t, dE_t, Tk, rho_d, rho_v, geo,
                                      drvs_dT, drvs_dp; cl::Float64 = 0.0, hold::Symbol = :R)
    rRm = (rho_d * Rd) + (rho_v * Rv)
    rCv = ((rho_d * Cvd) + (rho_v * Cvv)) + cl
    dT = hold === :T ? 0.0 :
         (((dE_t - ((Cvd * Tk) * drho_d)) - ((Cvv * Tk) * drho_v)) - (geo * drho_t)) / rCv
    dp = (Tk * ((Rd * drho_d) + (Rv * drho_v))) + (rRm * dT)
    dq = drho_v - ((drvs_dT * dT) + (drvs_dp * dp))
    return dp, dq, dT
end

"""
    NEST_BOOKS_HOLD

What the bookings' partner holds: `:T`, the temperature (`dp = T (R_d drho_d + R_v drho_v)`, `dQ_ss =
drho_v - ∂ρ_v*/∂p dp`; the booked E_t moves R = E_t - E_implied by its departure from the masses'
fixed-temperature energy; under the default `temperature = eos` nothing in the dynamics reads E_t).
The alternative `:R` (hold R, move T) was measured worse than the plain relaxation in the storm
crossing (nest_conservative_relax_build/RESULTS.txt, stage 1).
"""
const NEST_BOOKS_HOLD = :T

# ── Per-patch data ───────────────────────────────────────────────────────────────────────────

"""One interface side of a patch, as the bookings see it."""
struct NBSide
    kind::Symbol      # :pin (this patch the child) or :collar (this patch the parent)
    xI::Float64       # the nominal junction
    sgn::Float64      # -1: x_I is the right edge of this patch's nominal books; +1: the left edge
    fac::Float64      # x_I on the radially weighted spline, else 1
    link::Int         # index into parent_links (:pin) or child_links (:collar)
    nmr::Int          # index into the side list of `NestBooks.nmr`
end

"The bookings of one nest patch: `NestBooks` (RiRk), `NestRingBooks` (RLR, src/nest_interface_bookings_rlr.jl)."
abstract type AbstractNestBooks end

"""
    NestBooks

One patch's bookings (built on the group master by [`nest_books_setup`](@ref)). Indices `[z, s,
side]` are vertical block, booked slot and interface side; `win`/`last_up` are per parent link
(this patch the child), `recv`/`own_prev` per child link (this patch the parent).
"""
mutable struct NestBooks <: AbstractNestBooks
    names::Vector{String}
    slots::Vector{Int}
    cat::Vector{Symbol}               # per booked slot: :dry, :energy or :water (the census row)
    cfac::Vector{Float64}             # per booked slot: its census factor (alpha of a bhyp slot)
    work::Vector{Bool}                # per booked slot: its face flux carries p (E_t)
    qbar::Matrix{Float64}             # [k, s] the reference column of each booked slot (E_t: E_tbar + pbar)
    vu::Int; vw::Int; vvt::Int; vp::Int; vq::Int; vd::Int; vv::Int; vE::Int
    sd::Int; sv::Int; sE::Int         # booked-slot indices of rho_d, the vapor and E_t
    pbar::Vector{Float64}; rdbar::Vector{Float64}; nvbar::Vector{Float64}; zk::Vector{Float64}
    vtr::Symbol; vmu::Float64; alpha_v::Float64
    sides::Vector{NBSide}
    nmr::NestMassRefit                # mode :off, :local directions: the side errors and the shapes
    nz::Int; bI::Int; kD::Int
    ts::Float64
    evals::Vector{Int}                # the state columns evaluated at x_I (u, p, the booked slots)
    hsp::Vector{CubicBSpline.Spline1D}   # per evals entry: scratch i-spline (the slot's parameters)
    ksp::Vector{CubicBSpline.Spline1D}   # per evals entry: scratch k-spline
    col::Matrix{Float64}              # [k, evals entry] the column at x_I
    Phi::Array{Float64,3}             # [z, s, side] of the state that starts the next step
    hist::Array{Float64,4}            # [z, s, side, j]: Phi(t - j), j = 1..3
    ff::Array{Float64,3}              # [z, s, side] this step's face contribution s dt AB3(Phi)
    nstep::Int
    win::Array{Float64,4}             # [z, s, plink, 1:2]: this window's face / Pin sums (child)
    last_up::Array{Float64,4}         # [z, s, plink, 1:2]: the last window sent up (restart record)
    recv::Array{Float64,4}            # [z, s, clink, 1:2]: the child's last window (parent)
    own_prev::Array{Float64,3}        # [z, s, clink]: the parent's own face contribution, last step
    add::Array{Float64,3}             # [z, s, side] the booking of this step
    zones::Vector{Any}                # per collar side: the partner's columns, shapes and load maps
    kop::Vector{Matrix{Float64}}      # per booked slot: vertical fit-and-evaluate operator (kD x nz)
    tns::Vector{Float64}              # wall time [face flux, bookings, partner] in ns
end

# the cost counters of `NestBooks.tns` (ns): face flux, bookings, partner
const NB_T_FACE = 1
const NB_T_BOOK = 2
const NB_T_PARTNER = 3

_nb_ab3(t::Int) = t == 1 ? (1.0, 0.0, 0.0) : t == 2 ? (1.5, -0.5, 0.0) : (23 / 12, -16 / 12, 5 / 12)

# The booked slots, their census rows and factors, and the reference columns (both geometries).
function _nb_reference(model, workerids)
    o = model.options
    vars = model.grid_params.vars
    names = nest_books_names(model)
    slots = [vars[n] for n in names]
    w1 = workerids[1]
    rd = get_val_from(w1, :(collect(view(Scythe.ref_rho_d(mtile.ref_state), :, 1))))
    et = get_val_from(w1, :(collect(view(Scythe.ref_total_energy(mtile.ref_state), :, 1))))
    pb = get_val_from(w1, :(collect(view(Scythe.ref_pressure(mtile.ref_state), :, 1))))
    nvb = get_val_from(w1, :(collect(Float64, Scythe.mc_nu_vbar(mtile))))
    vname = vapor_var_name(o)
    qbar = zeros(model.grid_params.kDim, length(names))
    cat = Symbol[]; cfac = Float64[]; work = Bool[]
    vtr = vapor_transform_mode(o)
    alpha_v = vtr === :none ? 1.0 : 2.0
    for (si, n) in enumerate(names)
        if n == "rho_d"
            qbar[:, si] .= rd; push!(cat, :dry); push!(cfac, 1.0); push!(work, false)
        elseif n == "E_t"
            qbar[:, si] .= et .+ pb; push!(cat, :energy); push!(cfac, 1.0); push!(work, true)
        elseif n == vname
            qbar[:, si] .= nvb; push!(cat, :water); push!(cfac, alpha_v); push!(work, false)
        else                                   # the MYNN TKE slot: a total (reference 0)
            push!(cat, :energy); push!(cfac, tke_transform_mode(o) === :none ? 1.0 : 2.0); push!(work, false)
        end
    end
    return (; names, slots, qbar, cat, cfac, work, vtr, vmu = vapor_mu(model.physical_params), alpha_v,
            pbar = pb, rdbar = rd, nvbar = nvb, vv = vars[vname],
            sd = findfirst(==("rho_d"), names), sv = findfirst(==(vname), names))
end

"""
    nest_books_setup(patch, model, parent_links, child_links, inj_maps, workerids) -> NestBooks or nothing

Build the bookings of one nest patch inside `run_nested_patch` (on the group master), or
`nothing` when off (the default: the loop is the model without the option).
"""
function nest_books_setup(patch, model, parent_links, child_links, inj_maps, workerids)
    o = model.options
    nest_interface_bookings_mode(o) === :off && return nothing
    (isempty(parent_links) && isempty(child_links)) && return nothing
    model.grid_params.geometry == "RLR" &&
        return _nest_ring_books_setup(patch, model, parent_links, child_links, inj_maps, workerids)
    gp = model.grid_params
    vars = gp.vars
    ref = _nb_reference(model, workerids)
    names, slots = ref.names, ref.slots
    nmr = nest_mass_refit_setup(patch, model, parent_links, child_links, inj_maps, workerids;
                                kind = :books)
    nmr.names == names || error("nest_interface_bookings: the side errors' slots $(nmr.names) are not $(names)")
    data = patch.ibasis.data
    nz = size(data, 1)
    bI = length(data[1, slots[1]].b)
    kD = gp.kDim
    ns = length(names)
    radial = data[1, slots[1]].params.weight === :radial
    sides = NBSide[]
    for (li, pl) in enumerate(parent_links)
        side = pl.meta.secondary_side
        x = side === :right ? gp.iMax : gp.iMin
        d = findfirst(s -> s.kind === :pin && s.side === side, nmr.sides)
        d === nothing && error("nest_interface_bookings: no pin side $(side) in the side errors")
        push!(sides, NBSide(:pin, x, side === :right ? -1.0 : 1.0, radial ? x : 1.0, li, d))
    end
    kDe = gp.kDim
    for (li, cl) in enumerate(child_links)
        cols = sort(unique([(r - 1) ÷ kDe + 1 for r in cl.collar_rows]))
        d = findfirst(s -> s.kind === :collar && s.cols == cols, nmr.sides)
        d === nothing && error("nest_interface_bookings: no collar side for child link $(li)")
        s = nmr.sides[d]
        push!(sides, NBSide(:collar, s.x_interface, s.side === :left ? 1.0 : -1.0,
                            radial ? s.x_interface : 1.0, li, d))
    end
    evals = unique(vcat([vars["u"], vars["p"]], slots))
    for v in evals, z in 2:nz
        data[z, v].params == data[1, v].params || error(
            "nest_interface_bookings: slot $(v) block $(z) has other spline parameters than block 1")
    end
    hsp = [CubicBSpline.Spline1D(data[1, v].params) for v in evals]
    ksp = [CubicBSpline.Spline1D(patch.kbasis.data[v].params) for v in evals]
    np = max(length(parent_links), 1); nc = max(length(child_links), 1); nsd = length(sides)
    nb = NestBooks(names, slots, ref.cat, ref.cfac, ref.work, ref.qbar,
                   vars["u"], vars["w"], haskey(vars, "v") ? vars["v"] : 0, vars["p"], vars["Q_ss"],
                   vars["rho_d"], ref.vv, vars["E_t"],
                   ref.sd, ref.sv, findfirst(==("E_t"), names),
                   ref.pbar, ref.rdbar, ref.nvbar, collect(Float64, patch.kbasis.data[vars["p"]].mishPoints),
                   ref.vtr, ref.vmu, ref.alpha_v,
                   sides, nmr, nz, bI, kD, model.ts, evals, hsp, ksp, zeros(kD, length(evals)),
                   zeros(nz, ns, nsd), zeros(nz, ns, nsd, 3), zeros(nz, ns, nsd), 0,
                   zeros(nz, ns, np, 2), zeros(nz, ns, np, 2), zeros(nz, ns, nc, 2), zeros(nz, ns, nc),
                   zeros(nz, ns, nsd), Any[], Matrix{Float64}[], zeros(3))
    _nb_zones!(nb, patch)
    _nb_restore!(nb, model)
    println("nest_interface_bookings: slots $(join(names, ", ")), sides " *
            join(["$(s.kind)@x=$(s.xI)" for s in sides], ", ") *
            (isempty(nb.zones) ? "" : "; partner columns " * join([string(length(zn.cols)) for zn in nb.zones], ", ")))
    return nb
end

# The partner's columns of every collar side: the mish columns where a booked slot's shape is not
# zero, with each slot's shape g_{z,s}(x) = SA_x(D_z, 0) there.
function _nb_zones!(nb::NestBooks, patch)
    data = patch.ibasis.data
    nmr = nb.nmr
    xs = data[1, nb.slots[1]].mishPoints
    iD = length(xs)
    for (d, s) in enumerate(nb.sides)
        s.kind === :collar || continue
        G = Matrix{Float64}[]
        mask = falses(iD)
        for (si, v) in enumerate(nb.slots)
            g = zeros(iD, nb.nz)
            for z in 1:nb.nz
                a = _nmr_sa0(data[z, v], collect(view(nmr.D, :, s.nmr, z, si)))
                g[:, z] .= CubicBSpline.SItransform(data[z, v].params, a)
            end
            push!(G, g)
            mask .|= vec(any(!iszero, g; dims = 2))
        end
        cols = findall(mask)
        # the horizontal loads of a unit value at each zone column, for p and Q_ss: [m, col]
        Hx(v) = (M = zeros(nb.bI, length(cols));
                 for (q, c) in enumerate(cols)
                     e = zeros(iD); e[c] = 1.0
                     M[:, q] .= CubicBSpline.SBtransform(data[1, v].params, e)
                 end; M)
        push!(nb.zones, (; side = d, cols = cols, g = [g[cols, :] for g in G], hp = Hx(nb.vp), hq = Hx(nb.vq)))
    end
    # the vertical operator of each booked slot: mish values [k] of the vertical fit (zero border
    # data) of a vertical load vector [z], as a matrix (kD x nz)
    for v in nb.slots
        push!(nb.kop, _nb_kop(patch.kbasis.data[v], nb.kD, nb.nz))
    end
    return nb
end

# the vertical fit (zero border data) and evaluation at the mish of a load vector, as a matrix [k, z]
function _nb_kop(kcol, kD::Int, nz::Int)
    K = zeros(kD, nz)
    for z in 1:nz
        b = zeros(nz); b[z] = 1.0
        K[:, z] .= CubicBSpline.SItransform(kcol.params, _nmr_sa0(kcol, b))
    end
    return K
end

"Side `d`'s refit error of this step per block and booked slot: Pin (a child side), T (a parent side)."
_nb_side_error(nb::NestBooks, d::Int) = view(nb.nmr.Eside, :, :, nb.sides[d].nmr)

"Whether the bookings read the patch's `physical` every step (the RLR ones evaluate their zone's rings)."
nest_books_need_physical(::NestBooks) = true

"This step's collar share of the end state from the workers that own the collar columns."
nest_books_gather!(nb::NestBooks) =
    (isempty(nb.nmr.share_jobs) || nest_mass_gather!(nb.nmr); nb)

# ── The face flux ────────────────────────────────────────────────────────────────────────────

# The column at x of state column v from the B `B` (the patch's own splines' parameters and
# border data, ahat honoured), into nb.col[:, e]. Scratch splines only: the model's are untouched.
function _nb_column!(nb::NestBooks, patch, B::AbstractMatrix{Float64}, e::Int, x::Float64)
    v = nb.evals[e]
    data = patch.ibasis.data
    hs = nb.hsp[e]; ks = nb.ksp[e]
    bI = nb.bI
    @inbounds for z in 1:nb.nz
        r0 = (z - 1) * bI
        for m in 1:bI
            hs.b[m] = B[r0 + m, v]
        end
        copyto!(hs.ahat, data[z, v].ahat)
        CubicBSpline.SAtransform!(hs)
        ks.b[z] = CubicBSpline.SItransform(hs.params, hs.a, x, 0)
    end
    copyto!(ks.ahat, patch.kbasis.data[v].ahat)
    CubicBSpline.SAtransform!(ks)
    CubicBSpline.SItransform!(ks)
    @inbounds for k in 1:nb.kD
        nb.col[k, e] = ks.uMish[k]
    end
    return nothing
end

"""
    nest_books_phi!(nb, patch, B)

`Phi[z, s, side]` of the state the refit of `B` represents: per side and booked slot, the vertical
load (`S_zk`, the slot's own k-quadrature) of the column `(qbar + q') u` at x_I (`E_t`: `+ p`),
times `c_I`.
"""
function nest_books_phi!(nb::NestBooks, patch, B::AbstractMatrix{Float64})
    t0 = time_ns()
    eu = findfirst(==(nb.vu), nb.evals); ep = findfirst(==(nb.vp), nb.evals)
    g = zeros(nb.kD)
    for (d, s) in enumerate(nb.sides)
        for e in eachindex(nb.evals)
            _nb_column!(nb, patch, B, e, s.xI)
        end
        for (si, v) in enumerate(nb.slots)
            e = findfirst(==(v), nb.evals)
            @inbounds for k in 1:nb.kD
                q = nb.qbar[k, si] + nb.col[k, e]
                nb.work[si] && (q += nb.col[k, ep])
                g[k] = q * nb.col[k, eu]
            end
            S = patch.kbasis.data[v]._sb_matrix
            Phi = S * g
            @inbounds for z in 1:nb.nz
                nb.Phi[z, si, d] = s.fac * Phi[z]
            end
        end
    end
    nb.tns[NB_T_FACE] += time_ns() - t0
    return nb
end

"The initial state (t = 0): the flux history starts with its Phi."
function nest_books_init!(nb::AbstractNestBooks, patch, B)
    nest_books_phi!(nb, patch, B)
    fill!(nb.hist, 0.0)
    @views nb.hist[:, :, :, 1] .= nb.Phi
    return nb
end

"Start of step t: this step's face contribution ff from the flux history (the model's AB3 weights)."
function nest_books_step_start!(nb::AbstractNestBooks, t::Int)
    nb.nstep = t
    w = _nb_ab3(t)
    @inbounds for (d, s) in enumerate(nb.sides), si in eachindex(nb.slots), z in axes(nb.ff, 1)
        f = 0.0
        for j in 1:3
            f += w[j] * nb.hist[z, si, d, j]
        end
        nb.ff[z, si, d] = s.sgn * nb.ts * f
    end
    fill!(nb.add, 0.0)
    return nb
end

"A parent's message from child link `li` (its last window: face, Pin)."
nest_books_take!(nb::AbstractNestBooks, li::Int, msg::Array{Float64,3}) =
    (_nb_put_recv!(nb, nb.recv, li, msg); nb)
_nb_put_recv!(nb::NestBooks, recv, li::Int, msg::Array{Float64,3}) =
    (@views recv[:, :, li, :] .= msg; recv)

"`nest_books_transit` with the children's messages `msgs` (one per child link) in place of the ones taken."
function nest_books_transit_of(nb::AbstractNestBooks, msgs)
    recv = copy(nb.recv)
    for (li, m) in enumerate(msgs)
        _nb_put_recv!(nb, recv, li, m)
    end
    return nest_books_transit(nb, recv)
end

"""
    nest_books_transit(nb, recv = nb.recv) -> (dry, energy, water)

What is in transit to this parent at the start of its step (after the children's messages are
taken; `recv` in place of `nb.recv`: the end-of-run census reads the children's last messages
without taking them): the bookings it is about to make for its children's last windows and its own last face
contribution, `−(M_c + Pin_c + ff_p)` summed over blocks, in the census rows (the raw integrals
of the census; the vapor slot times alpha, the TKE slot times alpha_e).
"""
function nest_books_transit(nb::NestBooks, recv::AbstractArray{Float64,4} = nb.recv)
    out = Dict(:dry => 0.0, :energy => 0.0, :water => 0.0)
    for s in nb.sides
        s.kind === :collar || continue
        li = s.link
        for si in eachindex(nb.slots)
            a = 0.0
            for z in 1:nb.nz
                a -= (recv[z, si, li, 1] + recv[z, si, li, 2]) + nb.own_prev[z, si, li]
            end
            out[nb.cat[si]] += nb.cfac[si] * a
        end
    end
    return (out[:dry], out[:energy], out[:water])
end

"""
    nest_books_apply!(nb, shared, patch, t)

The bookings of step t on the merged B (after the parent trio, before the workers' refit): the
side errors (`nest_mass_refit!` in mode `:off`), then on every collar side, per booked slot and
block, `add = −T − M_c − Pin_c − ff_p(t − 1)` along the side's `:local` direction, and the
partner of the bookings in `p` and `Q_ss`.
"""
function nest_books_apply!(nb::NestBooks, shared::AbstractMatrix{Float64}, patch, t::Int)
    nmr = nb.nmr
    nest_mass_refit!(nmr, shared, patch, t)
    t0 = time_ns()
    bI = nb.bI
    @inbounds for (d, s) in enumerate(nb.sides)
        s.kind === :collar || continue
        li = s.link
        dn = s.nmr
        for (si, v) in enumerate(nb.slots), z in 1:nb.nz
            add = -nmr.Eside[z, si, dn] - (nb.recv[z, si, li, 1] + nb.recv[z, si, li, 2]) - nb.own_prev[z, si, li]
            nb.add[z, si, d] = add
            lam = add / nmr.Fg[dn, z, si]
            r0 = (z - 1) * bI
            for m in 1:bI
                shared[r0 + m, v] += lam * nmr.D[m, dn, z, si]
            end
        end
    end
    nb.tns[NB_T_BOOK] += time_ns() - t0
    t1 = time_ns()
    _nb_partner!(nb, shared, patch)
    nb.tns[NB_T_PARTNER] += time_ns() - t1
    return nothing
end

# The pointwise increment [col, k] of booked slot si on a zone: delta b_z(x_q) = lambda_z g_z(x_q),
# the vertical fit with zero border data, its mish values (the precomputed operator kop).
function _nb_incr(nb::NestBooks, zn, d::Int, si::Int)
    nmr = nb.nmr
    dn = nb.sides[d].nmr
    g = zn.g[si]::Matrix{Float64}
    lam = [nb.add[z, si, d] / nmr.Fg[dn, z, si] for z in 1:nb.nz]
    return (g .* transpose(lam)) * transpose(nb.kop[si])          # [col, k]
end

# Add the B (loads) of the pointwise field f[col, k] (zero outside the zone's columns) to slot v:
# the vertical loads per column, then the horizontal loads of the zone columns (Hx, [m, col]).
function _nb_load!(shared, patch, v::Int, Hx::Matrix{Float64}, f::Matrix{Float64}, bI::Int)
    L = f * transpose(patch.kbasis.data[v]._sb_matrix)        # [col, z]
    Bz = Hx * L                                                # [m, z]
    @inbounds for z in axes(Bz, 2)
        r0 = (z - 1) * bI
        for m in 1:bI
            shared[r0 + m, v] += Bz[m, z]
        end
    end
    return nothing
end

"""
    _nb_partner!(nb, shared, patch)

The partner of this step's bookings on every collar side ([`nest_booking_partner`](@ref)), at the
zone's mish points, with the coefficients frozen at the state that starts the step (the parent's
`patch.physical`, refreshed every step on a parent), loaded into the B of `p` and `Q_ss`. The
condensate's heat capacity is not read (`cl = 0`): a relative error of order ρ_l C_l/(ρ_d C_vt)
in the partner's dT, second order in the booking.
"""
function _nb_partner!(nb::NestBooks, shared, patch)
    ph = patch.physical
    for zn in nb.zones
        d = zn.side
        all(iszero, view(nb.add, :, :, d)) && continue
        dd = _nb_incr(nb, zn, d, nb.sd)
        dn = _nb_incr(nb, zn, d, nb.sv)
        # the booked E_t enters only when R is held (NEST_BOOKS_HOLD = :R); at fixed T it is not read
        dE = NEST_BOOKS_HOLD === :R ? _nb_incr(nb, zn, d, nb.sE) : zeros(size(dd))
        DP = zeros(size(dd)); DQ = zeros(size(dd))
        _nb_partner_points!(DP, DQ, ph, zn.cols::Vector{Int}, dd, dn, dE, nb)
        _nb_load!(shared, patch, nb.vp, zn.hp::Matrix{Float64}, DP, nb.bI)
        _nb_load!(shared, patch, nb.vq, zn.hq::Matrix{Float64}, DQ, nb.bI)
    end
    return nothing
end

# The pointwise partner (a function barrier: the zone's fields arrive with concrete types).
@noinline function _nb_partner_points!(DP::Matrix{Float64}, DQ::Matrix{Float64}, ph::AbstractArray{Float64,3},
                                       cols::Vector{Int}, dd::Matrix{Float64}, dn::Matrix{Float64},
                                       dE::Matrix{Float64}, nb::NestBooks)
    kD = nb.kD
    vp = nb.vp; vd = nb.vd; vv = nb.vv; vu = nb.vu; vw = nb.vw; vvt = nb.vvt
    pbar = nb.pbar; rdbar = nb.rdbar; nvbar = nb.nvbar; zk = nb.zk
    vtr = nb.vtr; vmu = nb.vmu; av = nb.alpha_v
    @inbounds for (q, c) in enumerate(cols), k in 1:kD
        r = (c - 1) * kD + k
        p = pbar[k] + ph[r, vp, 1]
        rho_d = rdbar[k] + ph[r, vd, 1]
        slot = ph[r, vv, 1]
        rho_v = recover_rho_v(slot, nvbar[k], vtr, vmu)
        Tk = eos_temperature(p, rho_d, rho_v)
        u = ph[r, vu, 1]; w = ph[r, vw, 1]
        vt = vvt == 0 ? 0.0 : ph[r, vvt, 1]
        geo = (0.5 * ((u * u + w * w) + vt * vt)) + (gravity * zk[k])
        drv = recover_rho_v(slot + dn[q, k], nvbar[k], vtr, vmu) - rho_v
        drt = dd[q, k] + av * dn[q, k]
        ph_hPa = p / 100.0
        dp, dq, _ = nest_booking_partner(dd[q, k], drv, drt, dE[q, k], Tk, rho_d, rho_v, geo,
                                         drho_vsat_dT(Tk, ph_hPa), drho_vsat_dp(Tk, ph_hPa);
                                         hold = NEST_BOOKS_HOLD)
        DP[q, k] = dp
        DQ[q, k] = dq
    end
    return nothing
end

"""
    nest_books_after_refit!(nb, patch, B)

After the workers' refit of step t: a child adds this step's face contribution and its pin error
to the window; a parent keeps its own face contribution for the next step's booking; then Phi of
the new state enters the history.
"""
function nest_books_after_refit!(nb::AbstractNestBooks, patch, B)
    for (d, s) in enumerate(nb.sides)
        li = s.link
        if s.kind === :pin
            E = _nb_side_error(nb, d)
            @inbounds for si in eachindex(nb.slots), z in axes(nb.ff, 1)
                nb.win[z, si, li, 1] += nb.ff[z, si, d]
                nb.win[z, si, li, 2] += E[z, si]
            end
        else
            @views nb.own_prev[:, :, li] .= nb.ff[:, :, d]
        end
    end
    nest_books_phi!(nb, patch, B)
    @inbounds for j in 3:-1:2
        @views nb.hist[:, :, :, j] .= nb.hist[:, :, :, j - 1]
    end
    @views nb.hist[:, :, :, 1] .= nb.Phi
    return nb
end

"Child -> parent link `li` at the window's end: the window's face and Pin sums ([z, s, 1:2]); the window restarts."
function nest_books_up_msg!(nb::NestBooks, li::Int)
    out = nb.win[:, :, li, :]
    @views nb.last_up[:, :, li, :] .= out
    @views nb.win[:, :, li, :] .= 0.0
    return out
end

"The message a child sends at t = 0: the window in transit at its restart checkpoint, else zero."
nest_books_initial_msg(nb::NestBooks, li::Int) = nb.last_up[:, :, li, :]

"""
The live bookings of the nest patches run on this process, by output directory: `write_restart`
(a periodic checkpoint inside the loop, and the final one `finalize_model` writes after it) records
their transit from here (`nest_interface_bookings_record!`).
"""
const NEST_BOOKS_LIVE = Dict{String,Any}()

"""
    nest_books_record!(path, nb)

Store the bookings in transit in the checkpoint `write_restart` just wrote: the child's last
window per parent link and the parent's own last face contribution per child link, with the slot
names and the side kinds (checked at the restart).
"""
function nest_books_record!(path::AbstractString, nb::AbstractNestBooks)
    JLD2.jldopen(path, "r+") do f
        f["nest_books_names"] = nb.names
        f["nest_books_sides"] = [String(s.kind) for s in nb.sides]
        f["nest_books_last_up"] = copy(nb.last_up)
        f["nest_books_own_prev"] = copy(nb.own_prev)
    end
    return nothing
end

# A restart from a checkpoint that holds the bookings in transit: restore them.
function _nb_restore!(nb::AbstractNestBooks, model)
    path = model.initial_conditions
    (endswith(path, ".jld2") && isfile(path)) || return nothing
    ok = JLD2.jldopen(path, "r") do f
        haskey(f, "nest_books_last_up") || return false
        (f["nest_books_names"] == nb.names &&
         f["nest_books_sides"] == [String(s.kind) for s in nb.sides]) || error(
            "nest_interface_bookings: the checkpoint $(path) holds bookings of other slots or sides " *
            "($(f["nest_books_names"]), $(f["nest_books_sides"])) than this patch's")
        lu = f["nest_books_last_up"]; op = f["nest_books_own_prev"]
        (size(lu) == size(nb.last_up) && size(op) == size(nb.own_prev)) ||
            error("nest_interface_bookings: the checkpoint's bookings in transit have another shape")
        nb.last_up .= lu
        nb.own_prev .= op
        return true
    end
    println(ok ? "nest_interface_bookings restart: the bookings in transit at $(path) are restored" :
                 "nest_interface_bookings restart: $(path) holds no bookings in transit (written " *
                 "with the option off); the first window's are zero, so the books do not close " *
                 "across this restart")
    return nothing
end

"The cost line printed at the end of a patch's run."
function nest_books_close!(nb)
    nb === nothing && return nothing
    n = max(nb.nstep, 1)
    println("nest_interface_bookings cost over $(n) steps: face flux $(round(nb.tns[NB_T_FACE] / n / 1e3; digits = 1)) us/step, " *
            "bookings $(round(nb.tns[NB_T_BOOK] / n / 1e3; digits = 1)) us/step, partner $(round(nb.tns[NB_T_PARTNER] / n / 1e3; digits = 1)) us/step")
    return nothing
end
