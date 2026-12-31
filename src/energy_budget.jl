# ── The per-operator energy and partition-gap budget (options[:energy_budget]) ──────────
#
# A permanent, option-gated re-creation of the closed per-stage budget that drove the 2026-10
# energy partners (the scratchpad "ebudget" instrument, lost with the session scratchpad; see
# reference/HANDOFF_2026-10-15_ENERGY_WATER_CONSISTENCY.md §7-8). It books, per column and per
# step, the change every stage of the column step makes to the two bookkeeping residuals of
# the moist-compressible set,
#
#     R = E_t − E_implied(T_eos, ρ_d, ρ_v, ρ_liq, ρ_ice, ρ_t·geo)        [J/m³]
#     X = ρ_t − ρ_d − ρ_v − ρ_liq − ρ_ice = ρ_w − Σ_k ρ_k                [kg/m³]
#
# with ρ_t the derived total ρ_d + ρ_w, ρ_w = Σ_k α_k ν_k (the water anchor; the prognostic ρ_t
# slot went at Stage 4 of the ρ_t retirement)
#
# (`implied_total_energy`, the netCDF `E_residual`), integrated over the column with the
# mish's Gauss weights. Each stage is a FINITE DIFFERENCE of the column integral over the
# increment that stage wrote, the stages are taken in the order the column step applies them,
# and so their sum telescopes to the actual change of the column integral between two output
# times — to rounding. That sum is the instrument's own test (the `closure` row).
#
# LIMITS, stated rather than hidden. Under NESTING the exchange between steps (the parent's
# collar injection, `refit_reference_after_exchange!`'s re-take of `var_np1`) is not a marked
# stage: what it moves lands in the `refit` row, and what it writes into `var_np1` after the
# last mark shows in the `closure` row. `options[:exact_si]` is refused (its column step ends in
# phase B, outside the marked driver). Explicit operators that are assembled inline with the
# dynamics (advection, the work terms, horizontal heat diffusion, the explicit microphysics and
# sedimentation, the cylinders' `v` equation including its horizontal diffusion) are not
# isolated: they are the `explicit:dyn` row.
#
# This file is a LEAF in the include order (before semiimplicit.jl, because `ModelTile`
# carries an `EnergyBudget` concretely, like `SurfaceDiag`); the functions it calls from
# moist_compressible.jl are resolved at call time.

"""
The stages of [`EnergyBudget`](@ref), in the order of the column step. Rows with a `:` are
SUB-ROWS: a split of the stage named before the colon, not stages of their own; the top-level
rows ([`EB_TOP`](@ref)) are the ones that telescope.

| row | what it books |
|---|---|
| `refit` | the per-step refit between the column step's end and the next step's state `n`: the spline fit (`calcTendency`), the patch merge and halo, any horizontal-SI sweep, and the next `tileTransform!` |
| `explicit` | the AB3 (AB2/Euler at startup) explicit advance, `explicit_timestep` |
| `explicit:dyn` | everything in the explicit tendency not isolated below (advection, compressibility and work terms, buoyancy, the PGF remainder, horizontal heat diffusion, explicit microphysics, sedimentation, Coriolis/curvature, the `v` equation) |
| `explicit:rad` | radiative heating (`q_lw + sw_scale q_sw` into `p` and `E_t`) |
| `explicit:hmom` | horizontal momentum diffusion of `u`, `w` and its `FRIC_KE` (the cylinders' `v` diffusion is in `dyn`) |
| `explicit:sponge` | the Rayleigh sponge (`mc_sponge!`, `mc_sponge_target!`) |
| `explicit:bl` | the boundary layer (MYNN or Louis), less its surface exchange |
| `explicit:sfc` | the surface exchange: drag, sensible and moisture fluxes on the surface-layer profile |
| `explicit:hwater` | horizontal water mixing (`Khdiff_water`) |
| `explicit:wexch` | the multistep exchange and sedimentation closures of the vapor and their partners (`_water_exchange_multistep!`) |
| `explicit:nonlin` | `explicit` minus the eight rows above: the cross terms of a nonlinear R |
| `etd` | the ETD phase-change increments landing (`relaxation_adjustment_qss!`), refit partner included |
| `etd:refit_partner` | the refit partner's own increments (its `p` and `Q_ss` booking, `_refit_partner_defect!`), at the post-explicit state |
| `etd:phase` | `etd` minus `etd:refit_partner` |
| `exch_real` | the exchange realization (`_etd_exchange_realization!`) |
| `lobe_relax` | the lobe relaxation (Stage L) |
| `hsi_hist` | the horizontal acoustic AI2* history levels (`horizontal_si_history!`) |
| `acoustic_si` | the vertical acoustic semi-implicit solve (`semiimplicit_adjustment_p`) |
| `vdiff` | the implicit vertical diffusion (`diffusion_timestep_mc`) |
| `clamp` | `clamp_water!` |

Each `explicit:<op>` row is `R(xⁿ + δ_op) − R(xⁿ)` with `δ_op` the operator's own AB3-weighted
increment (its tendency history kept here, rotated as `explicit_timestep` rotates `expdot`), so
the rows are evaluated with the state-`n` coefficients and do not telescope; `dyn`'s increment
is the actual increment minus the isolated ones, so the eight increments sum to the actual one
and `nonlin` is the interaction of a nonlinear `R` only. (Stage 3's `explicit:vrec` row, the
vapor reconciliation nudge, went with the nudge's code at Stage 4.)
"""
const EB_STAGES = ("refit", "explicit", "explicit:dyn", "explicit:rad", "explicit:hmom",
                   "explicit:sponge", "explicit:bl", "explicit:sfc",
                   "explicit:hwater", "explicit:wexch", "explicit:nonlin", "etd",
                   "etd:refit_partner",
                   "etd:phase", "exch_real", "lobe_relax", "hsi_hist", "acoustic_si",
                   "vdiff", "clamp")
const EB_REFIT = 1
const EB_EXPLICIT = 2
const EB_X_DYN = 3
const EB_X_NONLIN = 11
const EB_ETD = 12
const EB_ETD_PARTNER = 13
const EB_ETD_PHASE = 14
const EB_EXCH = 15
const EB_LOBE = 16
const EB_HSI = 17
const EB_SI = 18
const EB_VDIFF = 19
const EB_CLAMP = 20
const EB_NSTAGE = length(EB_STAGES)
"The top-level rows of [`EB_STAGES`](@ref): the ones that telescope to the actual change."
const EB_TOP = (EB_REFIT, EB_EXPLICIT, EB_ETD, EB_EXCH, EB_LOBE, EB_HSI, EB_SI, EB_VDIFF,
                EB_CLAMP)

# The isolated explicit operators: their index in the tendency history and their row.
const EB_OP_RAD = 1
const EB_OP_HMOM = 2
const EB_OP_SPONGE = 3
const EB_OP_BL = 4
const EB_OP_SFC = 5
const EB_OP_HWATER = 6
const EB_OP_WEXCH = 7
const EB_NOP = 7
"Row of [`EB_STAGES`](@ref) for each isolated explicit operator `EB_OP_*`."
const EB_OP_ROW = (4, 5, 6, 7, 8, 9, 10)

"""
    EnergyBudget

The tile's budget state: the column geometry and reference profiles the residuals are
evaluated with (ALWAYS allocated for a moist-compressible tile with a reference, because the
`MC_REFIT_DR`/`MC_LOBE_*`/`MC_XGAP_*` census rows read them too), and — only when
`options[:energy_budget]` is on (`active`) — the per-column accumulators, the isolated
operators' tendency histories and the per-thread work columns.

A `mutable struct` on purpose: the hooks that receive it are called from the middle of
`mc_driver!`, and what costs LLVM time there is handing a large IMMUTABLE struct (the tile,
the grid, the view NamedTuples) to an opaque call (the `mc_water_mixing!` measurement). A
mutable struct crosses as one pointer, like the `Matrix` arguments beside it. It is held by
the tile (`mtile.ebudget`) and adds nothing to `MC_SCRATCH_SLOTS`.

`rs` lists the slots `R` and `X` read (`p, ρ_d, u, w, E_t, ρ_v, [v], cloud, rain, [the
three ice masses]`); the tendency histories and the work columns carry only those, and
`j*` is each role's position in `rs`.
"""
mutable struct EnergyBudget
    const active::Bool
    const kDim::Int
    const nvars::Int
    # Column quadrature: Gauss weights of the vertical mish [m], and per column the horizontal
    # weight (Gauss weight of the i-mish x the radius on the cylinders) — RAW (`wx`) for the
    # domain mean across tiles and normalized over this tile (`wxn`) for the census.
    const wz::Vector{Float64}
    const z::Vector{Float64}
    const wx::Vector{Float64}
    const wxn::Vector{Float64}
    # Reference profiles of the perturbation slots (kDim).
    const pbar::Vector{Float64}
    const rho_dbar::Vector{Float64}
    const E_tbar::Vector{Float64}
    const rho_vbar::Vector{Float64}
    const rho_cbar::Vector{Float64}
    const nu_cbar::Vector{Float64}
    # Slot indices (0 = absent).
    const ip::Int; const ird::Int; const iu::Int; const iw::Int
    const iEt::Int; const irv::Int; const iv::Int; const irc::Int; const irr::Int
    const ii1::Int; const ii2::Int; const ii3::Int
    const rs::Vector{Int}
    const jp::Int; const ju::Int; const jw::Int; const jv::Int
    const jEt::Int; const jrv::Int
    # Transforms and the thermodynamic reading of the condensate.
    const ctr::Symbol; const cmu::Float64
    const rtr::Symbol; const rmu::Float64
    const itr::Symbol; const imu::Float64
    const cond_floor::Bool
    # The vapor control variable (`options[:vapor_transform]`): under `:bhyp` the vapor slot
    # is ν_v' against `nu_vbar` and the recovered `ahyp(ν_v)` is what R and X read.
    const vtr::Symbol; const vmu::Float64
    const nu_vbar::Vector{Float64}
    # ...its vertical gradient, and the derived total reference ρ̄_d + Σ α_k ν̄_k of the ρ_t
    # retirement (`mc_reference_diagnostics`). These four are the TILE's
    # copies, read through `mc_nu_vbar` & co. by every consumer: they live here and not in
    # `ModelTile.mc_ref_diag` because widening that NamedTuple tips `moist_compressible_SLR`
    # over the LLVM compile cliff (measured 2026-10-20), and this struct already carries the
    # tile's reference profiles.
    const nu_vbar_z::Vector{Float64}
    const rho_tbar_w::Vector{Float64}
    const rho_tbar_w_z::Vector{Float64}
    # The derived water anchor's total-density reference `rho_tbar_ref` = (ρ̄_t^w, ∂z ρ̄_t^w,
    # Springsteel's ∂zz) — the matrix `mc_rho_tbar_ref` hands out to every reader (ρ_t =
    # ρ_d + Σ α_k ν_k, the only anchor since Stage 4; `R`'s mechanical term reads it too).
    const rho_tbar_ref::Matrix{Float64}
    # Whether the boundary layer is MYNN (a `rho_e` slot) rather than Louis: under the derived
    # anchor the two closures split the surface moisture flux's energy between `E_t` and `p`
    # differently, and `eb_sfc!` mirrors whichever one ran (row labels only).
    const mynn::Bool
    # Accumulators, per column (active only).
    const dR::Matrix{Float64}          # (EB_NSTAGE, ncol) J/m^2 summed over steps
    const dX::Matrix{Float64}          # (EB_NSTAGE, ncol) kg/m^2 summed over steps
    const Rcur::Vector{Float64}        # column integral at the last mark
    const Xcur::Vector{Float64}
    const Rref::Vector{Float64}        # ... at the last flush (the closure's baseline)
    const Xref::Vector{Float64}
    const nsteps::Vector{Int}          # completed column steps since the last flush
    const init::Vector{Bool}           # the column has a baseline
    # Isolated-operator tendency histories (npts, length(rs), EB_NOP), three levels.
    const tn::Array{Float64,3}
    const tnm1::Array{Float64,3}
    const tnm2::Array{Float64,3}
    # Per-thread work: a full-width column for evaluating R(base + δ), the post-explicit
    # column (the refit partner's base), the expdot snapshot, and the partner's increments.
    const tmp::Array{Float64,3}        # (kDim, nvars, nthreads)
    const pre::Array{Float64,3}        # (kDim, nvars, nthreads)
    const snap::Array{Float64,3}       # (kDim, length(rs), nthreads)
    const pd1::Matrix{Float64}         # (kDim, nthreads)
    const pdv::Matrix{Float64}         # (kDim, nthreads)
    # The water census's surface-source history, per column (always, with the census):
    # `S^{n-1}` and `S^{n-2}`, `S = F_q − ∫∂z F_sed dz` [kg/m²/s], rotated as
    # `explicit_timestep` rotates `expdot` (`water_source_census!`). Carried by the restart
    # state with every other array of this struct.
    const wsrc_nm1::Vector{Float64}
    const wsrc_nm2::Vector{Float64}
    # The DRY-MASS and TOTAL-ENERGY census (`ECEN_*`, [`census_record!`](@ref), [`census_domain_report!`](@ref)), always
    # with the census. `wnom` is the RAW horizontal weight of each column over the patch's
    # nominal region (`wx`, with a nest parent's collar columns zeroed by
    # [`census_exclude_columns!`](@ref)). `esrc_n` holds this step's column-integrated source
    # rates (`ECEN_NAB` rows, W/m² per column), `esrc_nm1`/`esrc_nm2` the two previous levels,
    # rotated as `explicit_timestep` rotates `expdot`. `ecen` holds the per-thread
    # accumulators of the booked sources (raw: `Σ_c wnom_c × J/m²`) and, in thread column 1,
    # the report state. `ire` is the MYNN TKE slot (0 = none), `etr`/`emu` its transform.
    const wnom::Vector{Float64}
    const esrc_n::Matrix{Float64}
    const esrc_nm1::Matrix{Float64}
    const esrc_nm2::Matrix{Float64}
    const ecen::Matrix{Float64}
    const ire::Int
    const etr::Symbol
    const emu::Float64
    # the tile's census records not yet taken by the master (`CREC_N` each; `census_take!`)
    const crec::Vector{Float64}
    # the condensate energy carriage (src/condensate_energy_carry.jl): the constants c_l, c_i the
    # E_t slot is less by per unit liquid and ice (0 when off); every reader of the total adds them
    const ecl::Float64
    const eci::Float64
    # the lateral zone's rows (src/lateral_zone.jl): its row j is `esrc_*[lz0 + j]` (j <= LZ_NAB)
    # and `ecen[lz0 + ECEN_NROW - ECEN_NAB + j]` (j <= LZ_NROW); 0, and no rows, with it off
    const lz0::Int
end

"""
    EMPTY_ENERGY_BUDGET

The inactive [`EnergyBudget`](@ref) with no geometry: the value of every tile that is not a
moist-compressible one with a reference state. Concrete, not `nothing`, for the
`SurfaceDiag` reason: the driver reads `mtile.ebudget.active` once per column.
"""
const EMPTY_ENERGY_BUDGET = EnergyBudget(false, 0, 0, Float64[], Float64[], Float64[],
    Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Int[], 0, 0, 0, 0, 0, 0,
    :none, 1.0, :none, 1.0, :none, 1.0, false, :none, 1.0, Float64[], Float64[], Float64[],
    Float64[], zeros(0, 0), false,
    zeros(0, 0), zeros(0, 0), Float64[], Float64[], Float64[], Float64[], Int[], Bool[],
    zeros(0, 0, 0), zeros(0, 0, 0), zeros(0, 0, 0), zeros(0, 0, 0), zeros(0, 0, 0),
    zeros(0, 0, 0), zeros(0, 0), zeros(0, 0), Float64[], Float64[],
    Float64[], zeros(0, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0), 0, :none, 1.0, Float64[], 0.0, 0.0, 0)

"Whether `options[:energy_budget]` is on (absent = off)."
energy_budget_on(options) = get(options, :energy_budget, false) === true

"""
    _eb_column_weights(gp, kDim, z) -> Vector{Float64}

The vertical quadrature of one column of the mish: the B-spline cell's Gauss rule times the
cell depth when the k-mish is one Gauss rule per cell (`kDim == num_cells_k·mubar`, the RiRk /
RLR / RRR vertical; the `mc_mynn_state` construction), otherwise the trapezoid rule on the
points (a Chebyshev column; adequate for a census, not exact).
"""
function _eb_column_weights(gp, kDim::Int, z::Vector{Float64})
    nk = gp.num_cells_k
    if nk > 0 && kDim == nk * gp.mubar
        dz_cell = (gp.kMax - gp.kMin) / nk
        qw = Springsteel.CubicBSpline._quadrature_rule(gp.mubar, gp.quadrature)[2]
        return repeat(qw .* dz_cell, outer = nk)
    end
    w = zeros(Float64, kDim)
    for k in 1:(kDim - 1)
        h = 0.5 * (z[k + 1] - z[k])
        w[k] += h; w[k + 1] += h
    end
    return w
end

"""
    _eb_horizontal_weight(gp, x, cyl) -> Float64

The horizontal quadrature weight of the column at `x`: the i-mish point's Gauss weight times
the cell width when the i-direction is a B-spline (one Gauss rule per cell), else 1; times
`x` (the radius) on the cylinders, so the domain mean is an area mean.
"""
function _eb_horizontal_weight(gp, x::Float64, cyl::Bool)
    w = _eb_axis_weight(gp, x, gp.iMin, gp.iMax, gp.num_cells)
    return cyl ? w * x : w
end

# The Gauss weight times the cell width of the mish point at `x` on a uniform B-spline axis of
# `nc` cells over [lo, hi]; 1 when the axis has no cells.
function _eb_axis_weight(gp, x::Float64, lo, hi, nc::Int)
    w = 1.0
    if nc > 0 && hi > lo
        dx = (hi - lo) / nc
        nodes, qw = Springsteel.CubicBSpline._quadrature_rule(gp.mubar, gp.quadrature)
        xi = (x - lo) / dx
        xi = xi - clamp(floor(xi), 0.0, nc - 1.0)
        j = argmin(abs.(nodes .- xi))
        w = qw[j] * dx
    end
    return w
end

"""
    _eb_horizontal_weight(gp, x, y, cyl) -> Float64

The column weight on a grid with a second horizontal B-spline axis (the 3-D Cartesian box,
RRR: `gp.geometry == "RRR"`): the x weight times the y Gauss weight times the cell width in y,
so `Σ_c w_c f(x_c, y_c)` is the tensor quadrature of the area integral. Every other geometry
takes the x-only method (bitwise its old value): on the slice and the cylinders the second
direction is per unit length / per radian, and RLR's azimuth is a Fourier ring whose points the
census weights equally (not changed here).
"""
function _eb_horizontal_weight(gp, x::Float64, y::Float64, cyl::Bool)
    w = _eb_horizontal_weight(gp, x, cyl)
    String(gp.geometry) == "RRR" || return w
    return w * _eb_axis_weight(gp, y, gp.jMin, gp.jMax, gp.num_cells_j)
end

"""
    _eb_ring_weights!(wx, tilepoints, kDim) -> wx

Scale every column weight of an RLR tile by its ring's Parseval weight `2π/N`, `N` the number of
columns of the tile at that radius (a tile holds whole rings: the RLR grid is tiled in r).
"""
function _eb_ring_weights!(wx::Vector{Float64}, tilepoints, kDim::Int)
    r = [Float64(tilepoints[(c - 1) * kDim + 1, 1]) for c in eachindex(wx)]
    n = Dict{Float64,Int}()
    for x in r
        n[x] = get(n, x, 0) + 1
    end
    for c in eachindex(wx)
        wx[c] *= 2π / n[r[c]]
    end
    return wx
end

"""
    mc_energy_budget(model, tile, tilepoints, ref_state, mc_ref_diag) -> EnergyBudget

The tile's [`EnergyBudget`](@ref), built once in `createModelTile`. Its geometry and reference
part exists for every moist-compressible tile with a reference (the census reads it); the
accumulators are allocated only under `options[:energy_budget] = true`, which is refused with
the exact (unsplit) semi-implicit option — its column step finishes in phase B, outside the
driver whose stages are marked here, so the budget could not close.
"""
function mc_energy_budget(model, tile, tilepoints, ref_state, mc_ref_diag)
    uses_pressure_reference(model.equation_set) || return EMPTY_ENERGY_BUDGET
    isempty(mc_ref_diag.rho_vbar) && return EMPTY_ENERGY_BUDGET
    opts = model.options
    pp = model.physical_params
    gp = model.grid_params
    vars = gp.vars
    kDim = gp.kDim
    nvars = length(vars)
    active = energy_budget_on(opts)
    active && get(opts, :exact_si, false) === true && error(
        "options[:energy_budget] = true is not supported with options[:exact_si] = true: the " *
        "unsplit solve completes the column step in phase B (exact_si_apply_column!), " *
        "outside the stages the budget marks, so the budget could not close. Run the budget " *
        "on the vertical-only semi-implicit path.")
    z = collect(Float64, tilepoints[1:kDim, end])
    wz = _eb_column_weights(gp, kDim, z)
    ncol = num_columns(tile)
    ncol = ncol > 0 ? ncol : 1
    cyl = endswith(model.equation_set, "_axisym") || endswith(model.equation_set, "_RLR")
    # the 3-D box's columns carry the y weight too (`_eb_horizontal_weight(gp, x, y, cyl)`)
    rrr = String(gp.geometry) == "RRR"
    wx = [rrr ? _eb_horizontal_weight(gp, Float64(tilepoints[(c - 1) * kDim + 1, 1]),
                                      Float64(tilepoints[(c - 1) * kDim + 1, 2]), cyl) :
                _eb_horizontal_weight(gp, Float64(tilepoints[(c - 1) * kDim + 1, 1]), cyl)
          for c in 1:ncol]
    # The RLR cylinder: each ring is a uniform periodic line of N points (4 + 4i, or the ring
    # cap; counted per radius from the points themselves), so a point
    # carries the ring's Parseval weight 2π/N on top of w(r) r, and the census integrates over
    # the disc (`_eb_ring_weights!`). The axisymmetric set (no azimuth) keeps w(r) r per radian.
    String(gp.geometry) == "RLR" && _eb_ring_weights!(wx, tilepoints, kDim)
    wxn = wx ./ sum(wx)
    ctr = condensate_transform_mode(opts)
    cmu = get(pp, :condensate_mu, 1.0e-7)
    rtr = rain_transform_mode(opts)
    rmu = get(pp, :rain_mu, 1.0e-7)
    IS = mc_slots(model)
    ice = ice_registered(IS)
    itr = ice ? ice_transform_mode(opts) : :none
    imu = ice ? ice_mu(pp, 1) : 1.0
    rho_cbar = collect(Float64, view(Springsteel.ref_rho_c(ref_state), :, 1))
    nu_cbar = ctr === :none ? copy(rho_cbar) : bhyp.(rho_cbar, cmu)
    ip = vars["p"]; ird = vars["rho_d"]; iu = vars["u"]
    iw = vars["w"]; iEt = vars["E_t"]; irv = IS.rho_v; iv = get(vars, "v", 0)
    irc = mc_slot(vars, "rho_c"); irr = mc_slot(vars, "rho_r")
    ii1 = ice ? IS.i1_q : 0; ii2 = ice ? IS.i2_q : 0; ii3 = ice ? IS.i3_q : 0
    rs = Int[ip, ird, iu, iw, iEt, irv]
    iv > 0 && push!(rs, iv)
    push!(rs, irc, irr)
    ice && push!(rs, ii1, ii2, ii3)
    pos(s) = s == 0 ? 0 : findfirst(==(s), rs)
    nrs = length(rs)
    nt = Threads.maxthreadid()
    # The derived water anchor's reference matrix (`mc_rho_tbar_ref`).
    water_anchor_mode(opts)
    rtref = copy(ref_rho_t(ref_state))
    rtref[:, 1] .= mc_ref_diag.rho_tbar_w
    rtref[:, 2] .= mc_ref_diag.rho_tbar_w_z
    npts = size(tile.physical, 1)
    na = active ? 1 : 0                # zero-size accumulators when inactive
    # one more census row, the sponge's work on its target wind, only with that option on (so
    # every other run's arrays, and its restart state, are what they were)
    nsw = sponge_wind_target_mode(opts) === :zero ? 0 : 1
    # then the lateral zone's rows, likewise only with it on
    lzon = lateral_zone_on(opts)
    na1 = ECEN_NAB + nsw + (lzon ? LZ_NAB : 0)
    nr1 = ECEN_NROW + nsw + (lzon ? LZ_NROW : 0)
    return EnergyBudget(active, kDim, nvars, wz, z, wx, wxn,
        collect(Float64, view(ref_pressure(ref_state), :, 1)),
        collect(Float64, view(ref_rho_d(ref_state), :, 1)),
        collect(Float64, view(ref_total_energy(ref_state), :, 1)),
        copy(mc_ref_diag.rho_vbar), rho_cbar, nu_cbar,
        ip, ird, iu, iw, iEt, irv, iv, irc, irr, ii1, ii2, ii3, rs,
        pos(ip), pos(iu), pos(iw), pos(iv), pos(iEt), pos(irv),
        ctr, cmu, rtr, rmu, itr, imu, condensate_floor_mode(opts),
        vapor_transform_mode(opts), vapor_mu(pp), copy(mc_ref_diag.nu_vbar),
        copy(mc_ref_diag.nu_vbar_z), copy(mc_ref_diag.rho_tbar_w),
        copy(mc_ref_diag.rho_tbar_w_z), rtref,
        mc_optional_slot(model.grid_params.vars, "rho_e") > 0,
        zeros(EB_NSTAGE * na, ncol * na), zeros(EB_NSTAGE * na, ncol * na),
        zeros(ncol * na), zeros(ncol * na), zeros(ncol * na), zeros(ncol * na),
        zeros(Int, ncol * na), fill(false, ncol * na),
        zeros(npts * na, nrs * na, EB_NOP * na), zeros(npts * na, nrs * na, EB_NOP * na),
        zeros(npts * na, nrs * na, EB_NOP * na),
        zeros(kDim * na, nvars * na, nt * na), zeros(kDim * na, nvars * na, nt * na),
        zeros(kDim * na, nrs * na, nt * na), zeros(kDim * na, nt * na),
        zeros(kDim * na, nt * na), zeros(length(wxn)), zeros(length(wxn)),
        copy(wx), zeros(na1, ncol), zeros(na1, ncol),
        zeros(na1, ncol), zeros(nr1, nt), mc_optional_slot(vars, "rho_e"), tke_transform_mode(opts),
        tke_mu(pp), Float64[], cec_constants(opts)..., lzon ? ECEN_NAB + nsw : 0)
end

# ── The residuals at one point and over one column ──────────────────────────────────────

@inline _eb_get(A::Matrix{Float64}, g::Int, v::Int, l::Int) = @inbounds A[g, v]
@inline _eb_get(A::Array{Float64,3}, g::Int, v::Int, l::Int) = @inbounds A[g, v, l]

"""
    _eb_point_RX(eb, A, g, l, k) -> (R, X, Λ)

`R`, `X` and the lobe pool `Λ = Σ_k 2 min(ν_k, 0)` (over the `:bhyp` mass slots, the vapor's
included under `vapor_transform = :bhyp`) at row `g`
of the state `A` (`var_np1`, `tile.physical` with `l = 1`, or a work column with `l` the
thread), level `k`. The definitions are the netCDF writer's (`mc_derived_fields`): the
recovered condensate as the thermodynamics reads it (floored under
`options[:condensate_floor] = :diagnostic`), `T_eos` from the raw vapor, the derived
`ρ_t = ρ_d + ρ_w` in the mechanical term.
"""
@inline function _eb_point_RX(eb::EnergyBudget, A, g::Int, l::Int, k::Int)
    @inbounds begin
        p = _eb_get(A, g, eb.ip, l) + eb.pbar[k]
        rd = _eb_get(A, g, eb.ird, l) + eb.rho_dbar[k]
        Et = _eb_get(A, g, eb.iEt, l) + eb.E_tbar[k]
        rv = eb.vtr === :none ? _eb_get(A, g, eb.irv, l) + eb.rho_vbar[k] :
                                ahyp(_eb_get(A, g, eb.irv, l) + eb.nu_vbar[k], eb.vmu)
        u = _eb_get(A, g, eb.iu, l)
        w = _eb_get(A, g, eb.iw, l)
        v = eb.iv > 0 ? _eb_get(A, g, eb.iv, l) : 0.0
        sc = _eb_get(A, g, eb.irc, l)
        sr = _eb_get(A, g, eb.irr, l)
        rc = recover_rho_c(sc, eb.rho_cbar[k], eb.ctr, eb.cmu)
        rr = recover_rho_r(sr, eb.rtr, eb.rmu)
        lam = 0.0
        eb.ctr === :bhyp && (lam += 2.0 * min(sc + eb.nu_cbar[k], 0.0))
        eb.rtr === :bhyp && (lam += 2.0 * min(sr, 0.0))
        ri = 0.0
        if eb.ii1 > 0
            s1 = _eb_get(A, g, eb.ii1, l); s2 = _eb_get(A, g, eb.ii2, l)
            s3 = _eb_get(A, g, eb.ii3, l)
            ri = (recover_total(s1, eb.itr, eb.imu) + recover_total(s2, eb.itr, eb.imu)) +
                 recover_total(s3, eb.itr, eb.imu)
            eb.itr === :bhyp &&
                (lam += 2.0 * ((min(s1, 0.0) + min(s2, 0.0)) + min(s3, 0.0)))
        end
        # ...and the VAPOR's lobe under the vapor control variable: X contains it too, so the
        # pool stays an honest partition of X (an exact no-op under `:none`).
        eb.vtr === :bhyp && (lam += 2.0 * min(_eb_get(A, g, eb.irv, l) + eb.nu_vbar[k], 0.0))
        # the TOTAL energy (the condensate energy carriage takes c_k ρ_k off the slot)
        eb.ecl != 0.0 && (Et += (eb.ecl * (rc + rr)) + (eb.eci * ri))
        rl = eb.cond_floor ? max(rc, 0.0) + max(rr, 0.0) : rc + rr
        T = eos_temperature(p, rd, rv)
        geo = (0.5 * (((u * u) + (v * v)) + (w * w))) + (gravity * eb.z[k])
        # THE DERIVED WATER ANCHOR (plan E9): the mechanical term reads `ρ_d + ρ_w`,
        # `ρ_w = Σ α_k ν_k`, and the partition gap is `X = ρ_w − Σ_k ρ_k = B + Λ`.
        W = _eb_W(eb, A, g, l, k)
        R = Et - implied_total_energy(T, rd, rv, rl, ri, rd + W, geo)
        X = ((W - rv) - rl) - ri
    end
    return R, X, lam
end

# The water anchor's member weights (`_water_member_set`): 2 for a transformed slot, 1 for a
# density slot — read off the budget's own transform record.
@inline _eb_alpha(tr::Symbol) = tr === :none ? 1.0 : 2.0

"""
    _eb_W(eb, A, g, l, k) -> Float64

The water anchor `ρ_w = Σ_k α_k ν_k` of the TOTALS at row `g` of `A` (level `k`), in the fixed
member order of `_siw_W` (vapor against `nu_vbar`, cloud against `nu_cbar`, rain, the three ice
masses; first term assigned) — the doubles the driver's `_anchor_stage!` forms.
"""
@inline function _eb_W(eb::EnergyBudget, A, g::Int, l::Int, k::Int)
    @inbounds begin
        W = _eb_alpha(eb.vtr) * (_eb_get(A, g, eb.irv, l) + eb.nu_vbar[k])
        W = W + (_eb_alpha(eb.ctr) * (_eb_get(A, g, eb.irc, l) + eb.nu_cbar[k]))
        W = W + (_eb_alpha(eb.rtr) * _eb_get(A, g, eb.irr, l))
        if eb.ii1 > 0
            ai = _eb_alpha(eb.itr)
            W = W + (ai * _eb_get(A, g, eb.ii1, l))
            W = W + (ai * _eb_get(A, g, eb.ii2, l))
            W = W + (ai * _eb_get(A, g, eb.ii3, l))
        end
    end
    return W
end

"""
    _eb_Wp(eb, A, g, l) -> Float64

The same sum over the SLOTS as carried (`W' = Σ α_k ν_k'`), for the derived perturbation
`ρ_t' = ρ_d' + W'` (`anchor_Wp`'s member order).
"""
@inline function _eb_Wp(eb::EnergyBudget, A, g::Int, l::Int)
    @inbounds begin
        W = _eb_alpha(eb.vtr) * _eb_get(A, g, eb.irv, l)
        W = W + (_eb_alpha(eb.ctr) * _eb_get(A, g, eb.irc, l))
        W = W + (_eb_alpha(eb.rtr) * _eb_get(A, g, eb.irr, l))
        if eb.ii1 > 0
            ai = _eb_alpha(eb.itr)
            W = W + (ai * _eb_get(A, g, eb.ii1, l))
            W = W + (ai * _eb_get(A, g, eb.ii2, l))
            W = W + (ai * _eb_get(A, g, eb.ii3, l))
        end
    end
    return W
end

"""
    _eb_water_column(eb, A, g0, l) -> (∫ρ_w, ∫Σα min(ν,0), n(ρ_w<0))

The water-anchor census of one column (`MC_W_*`): the anchor `ρ_w` (`_eb_W`), the members'
negative water `Σ_k α_k min(ν_k, 0)` and the points with `ρ_w < 0`, integrated with the mish's
Gauss weights. (Stage 3's shadow gap of slot 3 went with the slot at Stage 4.)
"""
@inline function _eb_water_column(eb::EnergyBudget, A, g0::Int, l::Int)
    Wi = 0.0; Ni = 0.0; nn = 0
    av = _eb_alpha(eb.vtr); ac = _eb_alpha(eb.ctr); ar = _eb_alpha(eb.rtr)
    ai = _eb_alpha(eb.itr)
    @inbounds for k in 1:eb.kDim
        g = g0 + k
        wz = eb.wz[k]
        W = _eb_W(eb, A, g, l, k)
        Wi += wz * W
        W < 0.0 && (nn += 1)
        neg = (av * min(_eb_get(A, g, eb.irv, l) + eb.nu_vbar[k], 0.0)) +
              (ac * min(_eb_get(A, g, eb.irc, l) + eb.nu_cbar[k], 0.0)) +
              (ar * min(_eb_get(A, g, eb.irr, l), 0.0))
        if eb.ii1 > 0
            neg += ai * ((min(_eb_get(A, g, eb.ii1, l), 0.0) +
                          min(_eb_get(A, g, eb.ii2, l), 0.0)) +
                         min(_eb_get(A, g, eb.ii3, l), 0.0))
        end
        Ni += wz * neg
    end
    return Wi, Ni, nn
end

"""
    water_source_census!(eb, st, tid, colstart, t, ts, sd, Fr_z, Fi_z, ice)

`MC_W_SRC`: this column's surface water source over step `t`, AS THE MODEL INTEGRATES IT. With
`S = F_q − ∫∂z F_sed dz` [kg/m²/s] — the moisture flux and the spline sedimentation flux leaving
through the ground (`Fsed_z` the summed fitted rain and ice mass-flux divergences, integrated
with the mish's Gauss weights, so a zero-flux lid leaves the ground flux) — both terms reach the
water anchor through the slots' explicit tendencies (`F_q g(z)/α_v` on the vapor's ν; the
sedimentation as `Σ_k α_k ν̇_k = −Σ_k F_{k,z}`, closed on the vapor by
`sedimentation_knee_closure`), which `explicit_timestep` advances with the Adams–Bashforth
weights. The anchor therefore gains

    Δt S¹                                  (t = 1, Euler)
    Δt (3 Sⁿ − Sⁿ⁻¹)/2                     (t = 2, AB2)
    Δt (23 Sⁿ − 16 Sⁿ⁻¹ + 5 Sⁿ⁻²)/12       (t ≥ 3, AB3)

and that, not `Δt Sⁿ`, is what is booked (weighted by the column's share of the tile; kg/m²,
tile mean). `t` is the step index `explicit_timestep` branches on (the global step of a bitwise
restart, 1 again on a warm one), and `eb.wsrc_nm1`/`eb.wsrc_nm2` are rotated exactly as it
rotates `expdot_nm1`/`expdot_nm2`, so the start-up and a restart are booked as they are
integrated. Under the FV/DG water transport the fitted divergences are zero here
(`_fvw_capture_stage!`): that sedimentation leaves through the ground inside the SSP-RK3
transport step and `fvw_store!` books its step-mean ground flux, exactly.
"""
@noinline function water_source_census!(eb::EnergyBudget, st::Matrix{Float64}, tid::Int,
                                        colstart::Int, t::Int, ts::Float64, sd::SurfaceDiag,
                                        Fr_z::Vector{Float64}, Fi_z::Vector{Float64},
                                        ice::Bool)
    length(eb.wz) == length(Fr_z) || return nothing
    ci = _eb_col(eb, colstart)
    F_q = sd.active ? (@inbounds sd.F_q[ci]) : 0.0
    sed = 0.0
    @inbounds for k in eachindex(Fr_z)
        f = ice ? Fr_z[k] + Fi_z[k] : Fr_z[k]
        sed += eb.wz[k] * f
    end
    s = F_q - sed
    h1 = eb.wsrc_nm1; h2 = eb.wsrc_nm2
    @inbounds begin
        if t == 1
            b = ts * s
        elseif t == 2
            b = (0.5 * ts) * ((3.0 * s) - h1[ci])
            h2[ci] = h1[ci]
        else
            b = (ts / 12.0) * ((23.0 * s) - (16.0 * h1[ci]) + (5.0 * h2[ci]))
            h2[ci] = h1[ci]
        end
        h1[ci] = s
        st[MC_W_SRC, tid] += eb.wxn[ci] * b
        # ...and for the DOMAIN census, with the raw nominal weight (`ECEN_A_WSRC`)
        isempty(eb.wnom) || (eb.ecen[ECEN_A_WSRC, tid] += eb.wnom[ci] * b)
    end
    return nothing
end

"""
    _eb_column_RX(eb, A, g0, l) -> (∫R dz, ∫X dz, max|X|, ∫Λ dz)

[`_eb_point_RX`](@ref) over the column whose level `k` is row `g0 + k` of `A`, integrated
with the mish's Gauss weights `eb.wz` [J/m², kg/m², kg/m³, kg/m²].
"""
@inline function _eb_column_RX(eb::EnergyBudget, A, g0::Int, l::Int)
    Ri = 0.0; Xi = 0.0; Xm = 0.0; Li = 0.0
    @inbounds for k in 1:eb.kDim
        r, x, lam = _eb_point_RX(eb, A, g0 + k, l, k)
        w = eb.wz[k]
        Ri += w * r; Xi += w * x; Li += w * lam
        ax = abs(x)
        ax > Xm && (Xm = ax)
    end
    return Ri, Xi, Xm, Li
end

@inline _eb_col(eb::EnergyBudget, colstart::Int) = div(colstart - 1, eb.kDim) + 1

# ── The hooks. Every one is @noinline and takes the budget (one pointer) and plain arrays;
#    mc_driver! calls them only behind `eb.active`, read once per column. ────────────────

"""
    eb_begin!(eb, colstart)

Zero this column's isolated-operator tendencies for the step about to be assembled.
"""
@noinline function eb_begin!(eb::EnergyBudget, colstart::Int)
    tn = eb.tn
    @inbounds for op in 1:EB_NOP, j in axes(tn, 2), k in 1:eb.kDim
        tn[colstart + k - 1, j, op] = 0.0
    end
    return nothing
end

"""
    eb_put!(eb, op, j, colstart, vec)

Add a tendency column `vec` (kDim) to operator `op`'s rs-slot `j` (`j = 0` is a no-op).
"""
@noinline function eb_put!(eb::EnergyBudget, op::Int, j::Int, colstart::Int,
                           vec::AbstractVector{Float64})
    j == 0 && return nothing
    tn = eb.tn
    @inbounds for k in 1:eb.kDim
        tn[colstart + k - 1, j, op] += vec[k]
    end
    return nothing
end

"""
    eb_rad!(eb, colstart, q_lw, q_sw, sw_s, R_m, C_vt)

The radiative heating's tendency: `(R_m/C_vt) q` in `p` and `q` in `E_t`, `q = q_lw + sw_s q_sw`
(the `QDOT_TH` route; its `Q_ss` share is not read by `R` or `X`).
"""
@noinline function eb_rad!(eb::EnergyBudget, colstart::Int, q_lw::Vector{Float64},
                           q_sw::Vector{Float64}, sw_s::Float64, R_m::Vector{Float64},
                           C_vt::Vector{Float64})
    tn = eb.tn
    @inbounds for k in 1:eb.kDim
        g = colstart + k - 1
        q = q_lw[g] + sw_s * q_sw[g]
        tn[g, eb.jp, EB_OP_RAD] += (R_m[k] / C_vt[k]) * q
        tn[g, eb.jEt, EB_OP_RAD] += q
    end
    return nothing
end

"""
    eb_snap!(eb, expdot, colstart)

Snapshot this column's `expdot` (the rs slots) before an operator that adds to it in place.
"""
@noinline function eb_snap!(eb::EnergyBudget, expdot::Matrix{Float64}, colstart::Int)
    sn = eb.snap
    tid = Threads.threadid()
    rs = eb.rs
    @inbounds for j in eachindex(rs), k in 1:eb.kDim
        sn[k, j, tid] = expdot[colstart + k - 1, rs[j]]
    end
    return nothing
end

"""
    eb_take!(eb, op, expdot, colstart)

Book `expdot − snapshot` (the operator's addition) as operator `op`'s tendency.
"""
@noinline function eb_take!(eb::EnergyBudget, op::Int, expdot::Matrix{Float64},
                            colstart::Int)
    sn = eb.snap
    tn = eb.tn
    tid = Threads.threadid()
    rs = eb.rs
    @inbounds for j in eachindex(rs), k in 1:eb.kDim
        g = colstart + k - 1
        tn[g, j, op] += expdot[g, rs[j]] - sn[k, j, tid]
    end
    return nothing
end

"""
    eb_sfc!(eb, phys, colstart, u1, v1, T1, rd1, rt1, rv1, p1, sfc, rho_t, Tk, R_m, C_vt, ke)

The surface exchange's share of the boundary layer's tendency, rebuilt from the same pure
`surface_exchange` call both closures make (identical inputs, identical outputs), on the
same surface profile `g(z) = 2/δ (1 − z/δ)`, `δ = 2 z₂`: drag `−τ g/ρ_t` on `u` (and `v`) and
its work `−(τ_u u + τ_v v) g` in `E_t`; the sensible flux `F_sh g` in `E_t` and `(R_m/C_vt)F_sh g`
in `p`; the moisture flux `F_q g` in `ρ_t` and `ρ_v`, its energy `(C_vv T + ke + gz) F_q g` in
`E_t` (the closures' `c_w + c_v`) and `R_v T F_q g` in `p` (as each closure books it on the
vapor's recovered rate, below). It is moved from the `bl` row to
the `sfc` row (the closures write it inside their own loop). Under MYNN's `:pdk1` deviation the
drag-work-minus-production heat stays in `bl`.
"""
@noinline function eb_sfc!(eb::EnergyBudget, phys::Array{Float64,3}, colstart::Int,
                           u1::Float64, v1::Float64, T1::Float64, rd1::Float64, rt1::Float64,
                           rv1::Float64, p1::Float64, sfc, rho_t::Vector{Float64},
                           Tk::Vector{Float64}, R_m::Vector{Float64}, C_vt::Vector{Float64},
                           ke::Vector{Float64}, J_v::Vector{Float64})
    z = eb.z
    sx = surface_exchange(u1, v1, T1, rd1, rt1, rv1, p1, z[1], sfc.SST, sfc)
    F_sh = sx.F_sh; F_q = sx.F_q; tau_u = sx.tau_u; tau_v = sx.tau_v
    delta = 2.0 * z[2]
    inv_delta = 1.0 / delta
    tn = eb.tn
    @inbounds for k in 1:eb.kDim
        z[k] < delta || continue
        g = colstart + k - 1
        gz = 2.0 * inv_delta * (1.0 - (z[k] * inv_delta))
        u = phys[g, eb.iu, 1]
        v = eb.iv > 0 ? phys[g, eb.iv, 1] : 0.0
        geo = ke[k] + (gravity * z[k])
        cwv = (Cvv * Tk[k]) + geo
        su = -(tau_u * gz) / rho_t[k]
        sq = F_q * gz
        # Both closures put `F_q g/α_v` on the vapor's ν and carry its energy on the vapor's
        # RECOVERED rate (linearized here, `ν̇/J_v`; review B3); Louis writes
        # `C_vv T ρ̇_v + geo F_q g` into `E_t` and `R_v T ρ̇_v` into `p`, MYNN the flux-form
        # `(C_vv T + geo) F_q g` into `E_t` and the thermal remainder `C_vv T (F_q g − ρ̇_v)`
        # with `R_v T ρ̇_v` into `p`.
        sv = sq / _eb_alpha(eb.vtr)
        rec = eb.vtr === :none ? sv : sv / J_v[k]
        ct = Cvv * Tk[k]
        if eb.mynn
            sE = (-((tau_u * u) + (tau_v * v)) * gz) + (F_sh * gz) + (cwv * sq)
            sp = ((R_m[k] / C_vt[k]) * ((F_sh * gz) + (ct * (sq - rec)))) +
                 (Rv * Tk[k] * rec)
        else
            sE = (-((tau_u * u) + (tau_v * v)) * gz) + (F_sh * gz) + ((ct * rec) + (geo * sq))
            sp = ((R_m[k] / C_vt[k]) * F_sh * gz) + (Rv * Tk[k] * rec)
        end
        for (j, s) in ((eb.ju, su), (eb.jEt, sE), (eb.jp, sp), (eb.jrv, sv))
            tn[g, j, EB_OP_SFC] += s
            tn[g, j, EB_OP_BL] -= s
        end
        if eb.jv > 0
            sv = -(tau_v * gz) / rho_t[k]
            tn[g, eb.jv, EB_OP_SFC] += sv
            tn[g, eb.jv, EB_OP_BL] -= sv
        end
    end
    return nothing
end

"""
    eb_partner_snap!(eb, d1, dv) / eb_partner_take!(eb, d1, dv)

Around the refit partner (`_refit_partner_defect!`): its own `p` and vapor increments,
`after − before` of the ETD columns it books into.
"""
@noinline function eb_partner_snap!(eb::EnergyBudget, d1::Vector{Float64},
                                    dv::Vector{Float64})
    tid = Threads.threadid()
    @inbounds for k in 1:eb.kDim
        eb.pd1[k, tid] = d1[k]
        eb.pdv[k, tid] = dv[k]
    end
    return nothing
end

@doc (@doc eb_partner_snap!)
@noinline function eb_partner_take!(eb::EnergyBudget, d1::Vector{Float64},
                                    dv::Vector{Float64})
    tid = Threads.threadid()
    @inbounds for k in 1:eb.kDim
        eb.pd1[k, tid] = d1[k] - eb.pd1[k, tid]
        eb.pdv[k, tid] = dv[k] - eb.pdv[k, tid]
    end
    return nothing
end

"Book the mark `(R, X)` into `stage` of column `ci` and make it the current state."
@inline function _eb_book!(eb::EnergyBudget, stage::Int, ci::Int, R::Float64, X::Float64)
    @inbounds begin
        eb.dR[stage, ci] += R - eb.Rcur[ci]
        eb.dX[stage, ci] += X - eb.Xcur[ci]
        eb.Rcur[ci] = R
        eb.Xcur[ci] = X
    end
    return nothing
end

"""
    eb_refit!(eb, phys, colstart)

The column step's first mark, at state `n` (the post-refit slots). With a baseline it books
the `refit` row — state `n` minus the previous step's last mark, which is the pre-refit
`var_np1` the previous step left — otherwise (the first step of a run) it takes state `n`
as the closure's baseline and books nothing (`var_np1` holds no fitted state at `t = 1`).
"""
@noinline function eb_refit!(eb::EnergyBudget, phys::Array{Float64,3}, colstart::Int)
    ci = _eb_col(eb, colstart)
    R, X, _, _ = _eb_column_RX(eb, phys, colstart - 1, 1)
    @inbounds if eb.init[ci]
        _eb_book!(eb, EB_REFIT, ci, R, X)
    else
        eb.Rcur[ci] = R; eb.Xcur[ci] = X
        eb.Rref[ci] = R; eb.Xref[ci] = X
        eb.init[ci] = true
    end
    return nothing
end

"""
    eb_explicit!(eb, vnp1, phys, colstart, t, ts)

After `explicit_timestep`: books `explicit` (the actual advance), splits it over the isolated
operators — each `R(xⁿ + δ_op) − R(xⁿ)` with `δ_op` its AB3-weighted increment (Euler at
`t = 1`, AB2 at `t = 2`, exactly `explicit_timestep`'s startup), `dyn` on the actual increment
less the isolated ones, `nonlin` the remainder — rotates the operators' histories as
`explicit_timestep` rotates `expdot`, and keeps the post-explicit column as the refit
partner's base.
"""
@noinline function eb_explicit!(eb::EnergyBudget, vnp1::Matrix{Float64},
                                phys::Array{Float64,3}, colstart::Int, t::Int, ts::Float64)
    ci = _eb_col(eb, colstart)
    tid = Threads.threadid()
    kDim = eb.kDim
    rs = eb.rs
    tmp = eb.tmp; pre = eb.pre
    tn = eb.tn; tnm1 = eb.tnm1; tnm2 = eb.tnm2
    Rn = @inbounds eb.Rcur[ci]; Xn = @inbounds eb.Xcur[ci]
    R1, X1, _, _ = _eb_column_RX(eb, vnp1, colstart - 1, 1)
    dRt = R1 - Rn; dXt = X1 - Xn
    a1, a2, a3 = t == 1 ? (ts, 0.0, 0.0) :
                 t == 2 ? (1.5 * ts, -0.5 * ts, 0.0) :
                          ((23.0 / 12.0) * ts, (-16.0 / 12.0) * ts, (5.0 / 12.0) * ts)
    sR = 0.0; sX = 0.0
    @inbounds begin
        # dyn first: the actual increment less every isolated one, on top of state n.
        for j in eachindex(rs), k in 1:kDim
            g = colstart + k - 1
            s = rs[j]
            d = vnp1[g, s] - phys[g, s, 1]
            for op in 1:EB_NOP
                d -= ((a1 * tn[g, j, op]) + (a2 * tnm1[g, j, op])) + (a3 * tnm2[g, j, op])
            end
            tmp[k, s, tid] = phys[g, s, 1] + d
        end
        r, x, _, _ = _eb_column_RX(eb, tmp, 0, tid)
        eb.dR[EB_X_DYN, ci] += r - Rn; eb.dX[EB_X_DYN, ci] += x - Xn
        sR += r - Rn; sX += x - Xn
        for op in 1:EB_NOP
            for j in eachindex(rs), k in 1:kDim
                g = colstart + k - 1
                s = rs[j]
                tmp[k, s, tid] = phys[g, s, 1] +
                    (((a1 * tn[g, j, op]) + (a2 * tnm1[g, j, op])) + (a3 * tnm2[g, j, op]))
            end
            r, x, _, _ = _eb_column_RX(eb, tmp, 0, tid)
            row = EB_OP_ROW[op]
            eb.dR[row, ci] += r - Rn; eb.dX[row, ci] += x - Xn
            sR += r - Rn; sX += x - Xn
        end
        eb.dR[EB_X_NONLIN, ci] += dRt - sR
        eb.dX[EB_X_NONLIN, ci] += dXt - sX
        # Rotate, as explicit_timestep rotates expdot.
        for op in 1:EB_NOP, j in eachindex(rs), k in 1:kDim
            g = colstart + k - 1
            if t == 1
                tnm1[g, j, op] = tn[g, j, op]
            else
                tnm2[g, j, op] = tnm1[g, j, op]
                tnm1[g, j, op] = tn[g, j, op]
            end
        end
        for s in rs, k in 1:kDim
            pre[k, s, tid] = vnp1[colstart + k - 1, s]
        end
    end
    _eb_book!(eb, EB_EXPLICIT, ci, R1, X1)
    return nothing
end

"""
    eb_etd!(eb, vnp1, colstart)

After the ETD increments land (`relaxation_adjustment_qss!`, before the exchange
realization): books `etd`, and splits off the refit partner's own increments evaluated on
the post-explicit column (`etd:refit_partner`; `etd:phase` is the rest).
"""
@noinline function eb_etd!(eb::EnergyBudget, vnp1::Matrix{Float64}, colstart::Int)
    ci = _eb_col(eb, colstart)
    tid = Threads.threadid()
    kDim = eb.kDim
    tmp = eb.tmp; pre = eb.pre
    R0 = @inbounds eb.Rcur[ci]; X0 = @inbounds eb.Xcur[ci]
    R2, X2, _, _ = _eb_column_RX(eb, vnp1, colstart - 1, 1)
    @inbounds begin
        for s in eb.rs, k in 1:kDim
            tmp[k, s, tid] = pre[k, s, tid]
        end
        for k in 1:kDim
            tmp[k, eb.ip, tid] += eb.pd1[k, tid]
            tmp[k, eb.irv, tid] += eb.pdv[k, tid]
        end
        rp, xp, _, _ = _eb_column_RX(eb, tmp, 0, tid)
        eb.dR[EB_ETD_PARTNER, ci] += rp - R0; eb.dX[EB_ETD_PARTNER, ci] += xp - X0
        eb.dR[EB_ETD_PHASE, ci] += (R2 - R0) - (rp - R0)
        eb.dX[EB_ETD_PHASE, ci] += (X2 - X0) - (xp - X0)
        # The partner's increments are this step's: clear them for a step that has none.
        for k in 1:kDim
            eb.pd1[k, tid] = 0.0; eb.pdv[k, tid] = 0.0
        end
    end
    _eb_book!(eb, EB_ETD, ci, R2, X2)
    return nothing
end

"""
    eb_mark!(eb, stage, vnp1, colstart)

Book `stage` as the change of the column integral since the last mark. With
`stage == EB_CLAMP` it is the column step's last mark, and the step is counted.
"""
@noinline function eb_mark!(eb::EnergyBudget, stage::Int, vnp1::Matrix{Float64},
                            colstart::Int)
    ci = _eb_col(eb, colstart)
    R, X, _, _ = _eb_column_RX(eb, vnp1, colstart - 1, 1)
    _eb_book!(eb, stage, ci, R, X)
    stage == EB_CLAMP && (@inbounds eb.nsteps[ci] += 1)
    return nothing
end

# ── The census rows (P4): always measured, plain arrays ─────────────────────────────────

"""
    refit_dr_census!(eb, st, tid, vnp1, phys, colstart, booked)

`MC_REFIT_DR` and `MC_REFIT_BOOKED`: the column-integrated change of `R` across the per-step
refit — `(E_t⁺ − E_t⁻) − (E_implied⁺ − E_implied⁻)`, `⁻` the pre-refit `var_np1`, `⁺` the
post-refit slots — and the energy the refit partner booked for it (`booked`, the column
integral of `δp·C_vt/R_m` the partner folded into `p`; 0 with the partner off), each weighted by
the column's share of the tile's horizontal quadrature, so the rows hold the tile-mean column
integral [J/m²] summed over steps.
"""
@noinline function refit_dr_census!(eb::EnergyBudget, st::Matrix{Float64}, tid::Int,
                                    vnp1::Matrix{Float64}, phys::Array{Float64,3},
                                    colstart::Int, booked::Float64)
    ci = _eb_col(eb, colstart)
    Rp, _, _, _ = _eb_column_RX(eb, phys, colstart - 1, 1)
    Rm, _, _, _ = _eb_column_RX(eb, vnp1, colstart - 1, 1)
    @inbounds begin
        st[MC_REFIT_DR, tid] += eb.wxn[ci] * (Rp - Rm)
        st[MC_REFIT_BOOKED, tid] += eb.wxn[ci] * booked
    end
    return nothing
end

"""
    _eb_vapor_negative_points(eb, phys) -> (Int, Float64)

The `MC_VNEG` / `MC_VNEG_MASS` census: how many gridpoints of the state `phys`
(`tile.physical`) carry a negative vapor CONTROL variable, `ν_v' + ν̄_v < 0` (under `:none`
that is the density `ρ_v' + ρ̄_v`, since `nu_vbar ≡ rho_vbar` there), and — under
`vapor_transform = :bhyp` only — the vapor lobe's water, the tile-mean column integral of
`2 min(ν_v, 0)` [kg/m²], the vapor share of `MC_XGAP_POOL` (`0.0` under `:none`, where there is
no transform and so no lobe).
"""
@noinline function _eb_vapor_negative_points(eb::EnergyBudget, phys::Array{Float64,3})
    n = 0
    m = 0.0
    kDim = eb.kDim
    bh = eb.vtr === :bhyp
    @inbounds for g in axes(phys, 1)
        k = mod1(g, kDim)
        nu = phys[g, eb.irv, 1] + eb.nu_vbar[k]
        if nu < 0.0
            n += 1
            bh && (m += eb.wxn[div(g - 1, kDim) + 1] * (eb.wz[k] * (2.0 * nu)))
        end
    end
    return n, m
end

"""
    _eb_tke_negative_points(eb, phys, re, alpha) -> (Int, Float64)

The TKE lobe census (the vapor's `MC_VNEG`/`MC_VNEG_MASS` pair for the MYNN slot): how many
gridpoints of the state `phys` carry a negative TKE slot `re` (the density `ρ_e` under
`tke_transform = :none`, the control variable `ν_e` under `:bhyp`; `ρ̄_e ≡ 0`, so the slot is a
total either way), and the lobe's energy, the tile-mean column integral of `alpha min(slot, 0)`
[J/m²] (`alpha` = 1 for the density, 2 for the control variable, the weight that makes `2ν ≈ ρ`
on the linear branch). Held on the tile's `MYNNState` (`n_eneg_pts`, `eneg_mass`), not as rows
of `mc_water_stats`.
"""
@noinline function _eb_tke_negative_points(eb::EnergyBudget, phys::Array{Float64,3}, re::Int,
                                           alpha::Float64)
    n = 0
    m = 0.0
    kDim = eb.kDim
    @inbounds for g in axes(phys, 1)
        k = mod1(g, kDim)
        x = phys[g, re, 1]
        if x < 0.0
            n += 1
            m += eb.wxn[div(g - 1, kDim) + 1] * (eb.wz[k] * (alpha * x))
        end
    end
    return n, m
end

# ── Master side: gather, assemble, write ────────────────────────────────────────────────

"""
    energy_budget_snapshot!(mtile) -> NamedTuple or nothing

ON THE WORKER: this tile's accumulated budget since the last snapshot, as plain arrays, and
the accumulators reset (the next interval starts at the current marks). `nothing` when the
budget is off or no column has stepped. `actualR`/`actualX` are each column's change of the
integral between the two snapshots (its last mark minus the previous snapshot's), the
`closure` row's reference.
"""
function energy_budget_snapshot!(mtile)
    eb = mtile.ebudget
    eb.active || return nothing
    nmax = isempty(eb.nsteps) ? 0 : maximum(eb.nsteps)
    nmax > 0 || return nothing
    out = (; offset = mtile.tile.params.patchOffsetL, dR = copy(eb.dR), dX = copy(eb.dX),
             actualR = eb.Rcur .- eb.Rref, actualX = eb.Xcur .- eb.Xref, wx = copy(eb.wx),
             nsteps = copy(eb.nsteps), ts = mtile.model.ts)
    fill!(eb.dR, 0.0); fill!(eb.dX, 0.0)
    eb.Rref .= eb.Rcur; eb.Xref .= eb.Xcur
    fill!(eb.nsteps, 0)
    return out
end

"`energy_budget_snapshot!` on every worker (master side; the `gather_physics` pattern)."
gather_energy_budget(workerids::Vector{Int64}) =
    [get_val_from(w, :(Scythe.energy_budget_snapshot!(mtile))) for w in workerids]

"""
    energy_budget_rows(snaps) -> Vector{NamedTuple}

Assemble per-tile snapshots into the CSV rows of one output time: per stage of
[`EB_STAGES`](@ref), then `total` (the sum of the top-level rows), `actual` (the change of
the column integral between the two output times) and `closure` (`actual − total`, the
instrument's own test: rounding). Each row is
`(stage, dR_dt_Wm2, dX_dt_kgm2h, dR_dt_colmax_Wm2, dX_dt_colmax_kgm2h)`: the domain mean
(horizontal quadrature weights; area weights on the cylinders) of the column rate, and the
signed column rate of largest magnitude. `R` in W/m² (J/m² per second), `X` in kg/m² per hour.
"""
function energy_budget_rows(snaps::AbstractVector)
    ss = [s for s in snaps if s !== nothing]
    isempty(ss) && return NamedTuple[]
    dR = reduce(hcat, (s.dR for s in ss))
    dX = reduce(hcat, (s.dX for s in ss))
    aR = reduce(vcat, (s.actualR for s in ss))
    aX = reduce(vcat, (s.actualX for s in ss))
    wx = reduce(vcat, (s.wx for s in ss))
    secs = maximum(maximum(s.nsteps) for s in ss) * ss[1].ts
    W = sum(wx)
    hours = secs / 3600.0
    function row(name, r, x)
        mr = sum(wx .* r) / W / secs
        mx = sum(wx .* x) / W / hours
        ir = argmax(abs.(r)); ix = argmax(abs.(x))
        return (; stage = name, dR_dt_Wm2 = mr, dX_dt_kgm2h = mx,
                  dR_dt_colmax_Wm2 = r[ir] / secs, dX_dt_colmax_kgm2h = x[ix] / hours)
    end
    rows = [row(EB_STAGES[s], dR[s, :], dX[s, :]) for s in 1:EB_NSTAGE]
    tR = vec(sum(dR[collect(EB_TOP), :]; dims = 1))
    tX = vec(sum(dX[collect(EB_TOP), :]; dims = 1))
    push!(rows, row("total", tR, tX))
    push!(rows, row("actual", aR, aX))
    push!(rows, row("closure", aR .- tR, aX .- tX))
    return rows
end

"The header of `energy_budget.csv`."
const EB_CSV_HEADER = "time,stage,dR_dt_Wm2,dX_dt_kgm2h,dR_dt_colmax_Wm2,dX_dt_colmax_kgm2h"

"""
    write_energy_budget(dir, t, rows)

Append one output time's [`energy_budget_rows`](@ref) to `dir/energy_budget.csv` (the header
is written when the file is new), and print the one-line summary into the run log.
"""
function write_energy_budget(dir::AbstractString, t::Float64, rows)
    isempty(rows) && return nothing
    path = joinpath(dir, "energy_budget.csv")
    fresh = !isfile(path)
    open(path, "a") do io
        fresh && println(io, EB_CSV_HEADER)
        for r in rows
            println(io, t, ",", r.stage, ",", r.dR_dt_Wm2, ",", r.dX_dt_kgm2h, ",",
                    r.dR_dt_colmax_Wm2, ",", r.dX_dt_colmax_kgm2h)
        end
    end
    get1(n) = (i = findfirst(r -> r.stage == n, rows); i === nothing ? NaN : rows[i].dR_dt_Wm2)
    f(x) = round(x; sigdigits = 4)
    println("Scythe: energy budget t=$(t) s: dR/dt total=$(f(get1("total"))) W/m2 " *
            "(closure $(f(get1("closure")))), refit=$(f(get1("refit"))), " *
            "explicit=$(f(get1("explicit"))) [dyn=$(f(get1("explicit:dyn"))), " *
            "bl=$(f(get1("explicit:bl"))), sfc=$(f(get1("explicit:sfc")))], " *
            "etd=$(f(get1("etd"))) [refit_partner=$(f(get1("etd:refit_partner")))], " *
            "exch_real=$(f(get1("exch_real"))), acoustic_si=$(f(get1("acoustic_si"))); " *
            "rows in $(path)")
    return nothing
end

"""
    energy_census_trace(mtile, t)

Report and reset the energy / partition census ([`MC_REFIT_DR`](@ref) and its rows) at the
output cadence: called once per step from the single-threaded pre-column-loop slot of
`advanceTimestep` (beside [`mc_stiffness_trace`](@ref)), it counts the completed steps and,
when step `t − 1` was an output step, takes the partition-gap rows from `tile.physical` (the
output state, already refit) and prints one line:

    Scythe: energy census t=… s: refit dR/dt=… W/m2, refit partner booked=… W/m2,
    Stage L dnu per step (c, r, i1, i2, i3)=… kg/m2, max|X|=… kg/m3, int X=… kg/m2,
    pool=… kg/m2

the refit rows as tile-mean rates over the interval, the Stage L rows as tile-mean column
integrals per step, the `X` rows at the output state. Then the accumulating rows are zeroed.
Nothing is printed for a tile with no reference (`mtile.ebudget` empty).
"""
function energy_census_trace(mtile, t::Int64)
    st = mtile.mc_water_stats
    eb = mtile.ebudget
    (size(st, 2) == 0 || isempty(eb.wz)) && return nothing
    # The dry-mass / total-energy rows take their baseline at the initial state (step 1),
    # so the domain census's first interval starts there (`census_record!`).
    t == 1 && _ecen_baseline!(mtile)
    t > 1 || return nothing
    model = mtile.model
    st[MC_ECEN_STEPS, 1] += 1.0
    out_int = max(1, round(Int, model.output_interval / model.ts))
    mod(t - 1, out_int) == 0 || return nothing
    nst = st[MC_ECEN_STEPS, 1]
    # The partition gap of the output state, over the tile.
    phys = mtile.tile.physical
    kDim = eb.kDim
    xm = 0.0; xi = 0.0; li = 0.0
    for ci in eachindex(eb.wxn)
        _, X, Xm, L = _eb_column_RX(eb, phys, (ci - 1) * kDim, 1)
        xm = max(xm, Xm); xi += eb.wxn[ci] * X; li += eb.wxn[ci] * L
    end
    fill!(view(st, MC_XGAP_MAX:MC_XGAP_POOL, :), 0.0)
    st[MC_XGAP_MAX, 1] = xm; st[MC_XGAP_INT, 1] = xi; st[MC_XGAP_POOL, 1] = li
    # MC_VNEG: the vapor control variable's negative points at the output state.
    nneg, vlobe = _eb_vapor_negative_points(eb, phys)
    fill!(view(st, MC_VNEG:MC_VNEG_MASS, :), 0.0)
    st[MC_VNEG, 1] = Float64(nneg)
    st[MC_VNEG_MASS, 1] = vlobe
    # The TKE lobe census, with MYNN only (held on the MYNNState; see
    # `_eb_tke_negative_points`), and its clause of the line below.
    MY = mtile.mynn
    tke_line = ""
    if MY.active && mtile.mc_slots.rho_e > 0
        etr = MY.tke_transform
        ne, elobe = _eb_tke_negative_points(eb, phys, mtile.mc_slots.rho_e,
                                            etr === :none ? 1.0 : 2.0)
        MY.n_eneg_pts = ne
        MY.eneg_mass = elobe
        tke_line = ", $(etr === :none ? "rho_e" : "nu_e")<0 points=$(ne) " *
                   "($(round(100.0 * ne / max(size(phys, 1), 1); sigdigits = 4)) %), " *
                   "TKE lobe=$(round(elobe; sigdigits = 4)) J/m2"
    end
    # The water-anchor rows (MC_W_*), at the output state.
    wi = 0.0; ni = 0.0; nwn = 0
    for ci in eachindex(eb.wxn)
        a, b, c = _eb_water_column(eb, phys, (ci - 1) * kDim, 1)
        wi += eb.wxn[ci] * a; ni += eb.wxn[ci] * b; nwn += c
    end
    src = sum(view(st, MC_W_SRC, :))
    seen = st[MC_W_SEEN, 1] > 0.0
    budget = seen ? (wi - st[MC_W_INT, 1]) - src : 0.0
    fill!(view(st, MC_W_PART:MC_W_SEEN, :), 0.0)
    st[MC_W_PART, 1] = xi; st[MC_W_NEG, 1] = ni; st[MC_W_NEG_PTS, 1] = Float64(nwn)
    st[MC_W_INT, 1] = wi; st[MC_W_BUDGET, 1] = budget; st[MC_W_SEEN, 1] = 1.0
    npts = size(phys, 1)
    secs = nst * model.ts
    s(r) = sum(view(st, r, :))
    f(x) = round(x; sigdigits = 4)
    println("Scythe: energy census t=$(round((t - 1) * model.ts; digits = 2)) s: " *
            "refit dR/dt=$(f(s(MC_REFIT_DR) / secs)) W/m2, " *
            "refit partner booked=$(f(s(MC_REFIT_BOOKED) / secs)) W/m2, " *
            "Stage L dnu per step (c, r, i1, i2, i3)=($(f(s(MC_LOBE_C) / nst)), " *
            "$(f(s(MC_LOBE_R) / nst)), $(f(s(MC_LOBE_I1) / nst)), $(f(s(MC_LOBE_I2) / nst)), " *
            "$(f(s(MC_LOBE_I3) / nst))) kg/m2, max|X|=$(f(xm)) kg/m3, int X=$(f(xi)) kg/m2, " *
            "pool=$(f(li)) kg/m2, nu_v<0 points=$(nneg) " *
            "($(f(100.0 * nneg / max(npts, 1))) %), vapor lobe=$(f(vlobe)) kg/m2; " *
            "tile water (this tile only: its budget includes the water exchanged with the " *
            "neighbouring tiles; the domain budget is the domain census line): " *
            "int rho_w=$(f(wi)) kg/m2, " *
            "budget=$(f(budget)) kg/m2 (src=$(f(src)), rel " *
            "$(f(budget / max(abs(wi), eps())))), neg water=$(f(ni)) kg/m2, " *
            "rho_w<0 points=$(nwn)" * tke_line)
    fill!(view(st, MC_REFIT_DR:MC_LOBE_I3, :), 0.0)
    st[MC_ECEN_STEPS, 1] = 0.0
    # The DOMAIN census's record of this tile (raw integrals and the interval's booked sources),
    # held for the master, which combines the tiles at the output time (`census_domain_report!`).
    census_record!(mtile, (t - 1) * model.ts, Int(nst))
    return nothing
end

# ── The DRY-MASS and TOTAL-ENERGY census (ECEN) ─────────────────────────────────────────
#
# Rows of the model's own census: the domain integral of the dry-air density and of the
# prognostic total energy (`E_t`, plus the MYNN TKE `α_e × slot` when the closure runs: the
# closure's column books close on `E_t + ρ_e`, src/mc_mynn_bl.jl), each with its change over
# the report interval and its BUDGET, the change minus every source the model applies. The
# sources are booked as the model applies them: each explicit source's column-integrated
# tendency, with the Adams-Bashforth weights `explicit_timestep` applies to it (the water
# census's rule, c28cd67), and the two sources that are not AB tendencies (the FV/DG
# sedimentation ledger, the implicit vertical diffusion) as their applied increments.
# Everything is a quadrature on the mish (`eb.wz`, `eb.wnom`): no fit, no allocation in the
# step, the integrals only at the report.

"""
The source rows of the total-energy census (`EnergyBudget.esrc_*`, `ecen` rows `1:ECEN_NAB`
of every thread), each the column integral `Σ_k w_z,k (·)` of what the operator puts into
`E_t` (and, with MYNN, `ρ_e`) [W/m²], booked with the explicit step's AB weights:

| row | source |
|---|---|
| `ECEN_SENS`   | the surface sensible heat flux, `F_sh g(z)` on the surface profile |
| `ECEN_MOIST`  | the energy the surface moisture flux carries, as the closure books it (MYNN `(C_vv T + ke + gz) F_q g`, Louis `C_vv T ρ̇_v + (ke + gz) F_q g`) |
| `ECEN_DRAG`   | the surface drag work `−(τ_u u + τ_v v) g`. Booked (subtracted) under Louis, where the resolved KE it removes leaves the system; under MYNN it is NOT an external source (the drag's KE goes to the TKE, `P_sfc`, which is inside the census energy) and is reported only |
| `ECEN_BL`     | the rest of the boundary layer's applied increment: its whole `Σ w_z (Ė_t + α_e ν̇_e)` less the three rows above. Under MYNN the closure's interior exchanges cancel (the D3 identity), so this is its boundary terms and the TKE taper seed; under Louis it is also the interior momentum mixing's KE sink (no dissipative heating, by design) |
| `ECEN_RAD`    | radiative heating `q_lw + sw_scale q_sw` |
| `ECEN_SPONGE` | the Rayleigh sponge, `2 ρ_t ray ke` (a KE sink: `E_t` follows the KE); under `options[:sponge_wind_target] = :initial` `ρ_t ray [u (u − U_s) + v (v − V_s) + w²]`, which can be a source (src/sponge_wind.jl) |
| `ECEN_FRIC`   | the strong-form horizontal momentum diffusion's `FRIC_KE` (a KE sink by design; an exact 0 on the weak-form grids) |
| `ECEN_SED`    | the spline sedimentation's energy, `−(E_sed,z + E_sed,i,z)`: the energy leaving with precipitation through the ground (0 under the FV/DG transport, whose ledger books it below) |

and two applied increments, not AB tendencies: `ECEN_A_FVSED` (the FV/DG transport's ground
energy flux `−Δt Σ_m e_1 S_{1/2}`, exactly what its ledger takes off `E_t`; `fvw_store!`) and
`ECEN_A_VDIFF` (the implicit vertical diffusion's change of `∫E_t`, `options` `Kvdiff`/
`Kvdiff_heat`: the momentum leg's KE sink by design plus whatever the heat leg does not
conserve, booked as applied; `diffusion_timestep_mc`).

Under `options[:sponge_wind_target] = :initial` the arrays hold one row more (`ECEN_NAB + 1` of
`esrc_*`, `ECEN_NROW + 1` of `ecen`): the work the sponge does on its target wind, `ρ_t ray [U_s (u −
U_s) + V_s (v − V_s)]`, with the same AB weights. It is a PART of `ECEN_SPONGE`, reported beside it
(`sponge_wind_forcing`) and never added to the booked sources.

After that row, under `options[:lateral_zone]`, the lateral zone's rows (`LZ_ROW_NAMES`, from
`eb.lz0`): its energy is a source of its own (`lateral_zone`), in none of the rows above.
"""
const ECEN_SENS = 1
@doc (@doc ECEN_SENS)
const ECEN_MOIST = 2
@doc (@doc ECEN_SENS)
const ECEN_DRAG = 3
@doc (@doc ECEN_SENS)
const ECEN_BL = 4
@doc (@doc ECEN_SENS)
const ECEN_RAD = 5
@doc (@doc ECEN_SENS)
const ECEN_SPONGE = 6
@doc (@doc ECEN_SENS)
const ECEN_FRIC = 7
@doc (@doc ECEN_SENS)
const ECEN_SED = 8
@doc (@doc ECEN_SENS)
const ECEN_NAB = 8
@doc (@doc ECEN_SENS)
const ECEN_A_FVSED = 9
@doc (@doc ECEN_SENS)
const ECEN_A_VDIFF = 10
"""
`ECEN_A_WSRC`: the water census's surface source (`water_source_census!`, `fvw_store!`) booked
again with the RAW nominal weights `wnom`, so the master can form the DOMAIN water budget.
"""
const ECEN_A_WSRC = 11
const ECEN_NROW = 11

"""
The lateral zone's census rows (src/lateral_zone.jl), present only with `options[:lateral_zone]`.
Rows `1:LZ_NAB` are rates booked with the Adams–Bashforth weights. `LZ_KE` is the kinetic energy's
change by the momentum relaxation, a source of `E_t`; `LZ_FORCE` the part of `LZ_KE` that is work on
the target wind, reported and not booked again; `LZ_THERMAL` the heating's energy;
`LZ_VAPOR_E`, `LZ_VAPOR_MASS` the vapor relaxation's energy and water. `LZ_COND_E`, `LZ_COND_MASS`, the
condensate sink's, are booked as applied. The two masses are also in the water source `ECEN_A_WSRC`.
"""
const LZ_KE = 1
@doc (@doc LZ_KE)
const LZ_FORCE = 2
@doc (@doc LZ_KE)
const LZ_THERMAL = 3
@doc (@doc LZ_KE)
const LZ_VAPOR_E = 4
@doc (@doc LZ_KE)
const LZ_VAPOR_MASS = 5
@doc (@doc LZ_KE)
const LZ_NAB = 5
@doc (@doc LZ_KE)
const LZ_COND_E = 6
@doc (@doc LZ_KE)
const LZ_COND_MASS = 7
"Names of the lateral zone's census rows, in order."
const LZ_ROW_NAMES = (:KE, :wind_forcing, :thermal, :vapor_E, :vapor_mass, :condensate_E, :condensate_mass)
const LZ_NROW = length(LZ_ROW_NAMES)
"The rows that are energy put into `E_t`: their sum is the domain budget's `lateral_zone` source."
const LZ_ENERGY = (LZ_KE, LZ_THERMAL, LZ_VAPOR_E, LZ_COND_E)
const LZ_MASS = (LZ_VAPOR_MASS, LZ_COND_MASS)

"""
The layout of one tile's census RECORD (`census_record!`, a `Vector{Float64}` of `CREC_N`):
the report time, the steps since the last record, the raw weight `W = Σ wnom`, the raw
integrals of `ρ_d`, `E_t`, the TKE term and the water anchor `ρ_w`, the interval's booked
energy sources (`CREC_SRC + s`, `s = 1:ECEN_A_VDIFF`) and water source (`CREC_WSRC`), the raw
integral of the energy residual `R = E_t − E_implied(T_eos)` (`CREC_RES`, `_eb_point_RX`), and two
flags (MYNN on: the drag work is not booked; a TKE term present), then the sponge's work on its
target wind (`CREC_SPW`, part of the sponge source) and whether that option is on, then the
lateral zone's rows (`CREC_LZ + j`, `LZ_ROW_NAMES`) and whether it is on. Fields
`CREC_W:CREC_RES`, `CREC_SPW` and the zone's rows ADD across tiles and patches.
"""
const CREC_TIME = 1
const CREC_STEPS = 2
const CREC_W = 3
const CREC_MD = 4
const CREC_ET = 5
const CREC_TKE = 6
const CREC_WI = 7
const CREC_SRC = 7
const CREC_WSRC = CREC_SRC + 10 + 1
const CREC_RES = CREC_WSRC + 1
const CREC_MYNN = CREC_RES + 1
const CREC_HASTKE = CREC_RES + 2
const CREC_SPW = CREC_RES + 3
const CREC_SPW_ON = CREC_RES + 4
const CREC_LZ = CREC_SPW_ON
const CREC_LZ_ON = CREC_LZ + LZ_NROW + 1
const CREC_N = CREC_LZ_ON

"Names of the source rows `1:ECEN_A_VDIFF`, in order (the NetCDF variables are `src_<name>`)."
const ECEN_SRC_NAMES = ("sfc_sensible", "sfc_moisture_energy", "sfc_drag_work", "bl_other",
                        "radiation", "sponge", "friction_ke", "precip_spline", "precip_fv",
                        "vertical_diffusion")

# Adams-Bashforth booking of one source (the weights and history rotation of
# `explicit_timestep`, and of `water_source_census!`).
@inline function _ecen_ab(s::Float64, h1::Float64, h2::Float64, t::Int, ts::Float64)
    if t == 1
        return ts * s
    elseif t == 2
        return (0.5 * ts) * ((3.0 * s) - h1)
    else
        return (ts / 12.0) * ((23.0 * s) - (16.0 * h1) + (5.0 * h2))
    end
end

# Σ_k w_z (Ė_t + α_e ν̇_e) of the column's current `expdot`: the TKE term is LINEAR in the
# slot (`_ecen_tke_alpha`), so the AB booking of its rate is exact.
@inline function _ecen_tend_integral(eb::EnergyBudget, expdot::Matrix{Float64}, colstart::Int)
    s = 0.0
    @inbounds for k in 1:eb.kDim
        s += eb.wz[k] * expdot[colstart + k - 1, eb.iEt]
    end
    if eb.ire > 0
        a = _ecen_tke_alpha(eb)
        @inbounds for k in 1:eb.kDim
            s += eb.wz[k] * (a * expdot[colstart + k - 1, eb.ire])
        end
    end
    return s
end

"""
    _ecen_tke_alpha(eb) -> Float64

The weight of the MYNN TKE slot in the census energy: 1 under `tke_transform = :none` (the
slot is the density `ρ_e`), 2 under `:bhyp` (the slot is `ν_e = bhyp(ρ_e)` and `2ν_e` is its
energy on the linear branch, the weight of the TKE lobe census). Linear in the slot on
purpose: the explicit step advances `ν_e` with AB weights, so `Σ w_z 2ν_e` changes by exactly
the booked `2 ν̇_e` increments, while `∫ahyp(ν_e)` would not (the cold-start seed is a jump
from `ν_e = 0`, where `J_e = 1` but `ahyp(ν) ≈ 2ν`; and the lobes `ν_e < 0` recover zero).
`Σ 2ν_e` differs from `∫ahyp(ν_e)` by the TKE lobe (the census line's `TKE lobe`) and by
`O(μ_e)` per point.
"""
@inline _ecen_tke_alpha(eb::EnergyBudget) = eb.etr === :none ? 1.0 : 2.0

"""
    census_bl_before!(eb, expdot, colstart)

Before the boundary layer adds into `expdot`: hold the column's `Σ w_z (Ė_t + α_e ν̇_e)`.
"""
@noinline function census_bl_before!(eb::EnergyBudget, expdot::Matrix{Float64},
                                     colstart::Int)
    isempty(eb.wnom) && return nothing
    @inbounds eb.esrc_n[ECEN_BL, _eb_col(eb, colstart)] =
        _ecen_tend_integral(eb, expdot, colstart)
    return nothing
end

"""
    census_bl_after!(eb, expdot, phys, colstart, u1, v1, T1, rd1, rt1, rv1, p1, sfc,
                     rho_t, Tk, ke, J_v)

After the boundary layer: its applied `Σ w_z (Ė_t + α_e ν̇_e)` ([`_ecen_tke_alpha`](@ref)), split into the surface rows
(`ECEN_SENS`, `ECEN_MOIST`, `ECEN_DRAG`, rebuilt from the same pure `surface_exchange` call the
closures make, on the same surface profile — `eb_sfc!`'s terms) and the remainder `ECEN_BL`.
"""
@noinline function census_bl_after!(eb::EnergyBudget, expdot::Matrix{Float64},
                                    phys::Array{Float64,3}, colstart::Int, u1::Float64,
                                    v1::Float64, T1::Float64, rd1::Float64, rt1::Float64,
                                    rv1::Float64, p1::Float64, sfc, rho_t::Vector{Float64},
                                    Tk::Vector{Float64}, ke::Vector{Float64},
                                    J_v::Vector{Float64})
    isempty(eb.wnom) && return nothing
    ci = _eb_col(eb, colstart)
    applied = _ecen_tend_integral(eb, expdot, colstart) - (@inbounds eb.esrc_n[ECEN_BL, ci])
    z = eb.z
    sx = surface_exchange(u1, v1, T1, rd1, rt1, rv1, p1, z[1], sfc.SST, sfc)
    F_sh = sx.F_sh; F_q = sx.F_q; tau_u = sx.tau_u; tau_v = sx.tau_v
    delta = 2.0 * z[2]
    inv_delta = 1.0 / delta
    sens = 0.0; moist = 0.0; drag = 0.0
    @inbounds for k in 1:eb.kDim
        z[k] < delta || continue
        g = colstart + k - 1
        gz = 2.0 * inv_delta * (1.0 - (z[k] * inv_delta))
        u = phys[g, eb.iu, 1]
        v = eb.iv > 0 ? phys[g, eb.iv, 1] : 0.0
        geo = ke[k] + (gravity * z[k])
        sq = F_q * gz
        sv = sq / _eb_alpha(eb.vtr)
        rec = eb.vtr === :none ? sv : sv / J_v[k]
        wz = eb.wz[k]
        sens += wz * (F_sh * gz)
        drag += wz * (-((tau_u * u) + (tau_v * v)) * gz)
        moist += wz * (eb.mynn ? ((Cvv * Tk[k]) + geo) * sq : ((Cvv * Tk[k]) * rec) + (geo * sq))
    end
    @inbounds begin
        eb.esrc_n[ECEN_SENS, ci] = sens
        eb.esrc_n[ECEN_MOIST, ci] = moist
        eb.esrc_n[ECEN_DRAG, ci] = drag
        eb.esrc_n[ECEN_BL, ci] = ((applied - sens) - moist) - (eb.mynn ? 0.0 : drag)
    end
    return nothing
end

"""
    energy_source_census!(eb, tid, colstart, t, ts, rad_on, q_lw, q_sw, sw_s, fric, E_sed_z,
                          E_sed_i_z, ice, alpha, z_damp, rho_t, ke, swt, phys)

The column's remaining source rates (`ECEN_RAD`, `ECEN_SPONGE`, `ECEN_FRIC`, `ECEN_SED`; the
boundary layer's were set by [`census_bl_after!`](@ref)), then every `ECEN_NAB` row booked with
the time weights `explicit_timestep` is about to apply (Euler, AB2, AB3 on `t = 1, 2, ≥ 3`),
weighted by the column's raw nominal weight `wnom`, and the histories rotated. Called once per
column per step, beside `water_source_census!`, before `explicit_timestep`. `swt` is the
sponge's wind target or `nothing` (`sponge_wind_profile`), `phys` the state its work is read from.
"""
@noinline function energy_source_census!(eb::EnergyBudget, tid::Int, colstart::Int, t::Int,
                                         ts::Float64, rad_on::Bool, q_lw::Vector{Float64},
                                         q_sw::Vector{Float64}, sw_s::Float64,
                                         fric::Vector{Float64}, E_sed_z::Vector{Float64},
                                         E_sed_i_z::Vector{Float64}, ice::Bool,
                                         alpha::Float64, z_damp::Float64,
                                         rho_t::Vector{Float64}, ke::Vector{Float64},
                                         swt, phys::Array{Float64,3})
    isempty(eb.wnom) && return nothing
    ci = _eb_col(eb, colstart)
    kD = eb.kDim
    wz = eb.wz
    rad = 0.0; fr = 0.0; sed = 0.0; sp = 0.0
    @inbounds for k in 1:kD
        g = colstart + k - 1
        rad_on && (rad += wz[k] * (q_lw[g] + sw_s * q_sw[g]))
        fr += wz[k] * fric[k]
        sed -= wz[k] * (ice ? E_sed_z[k] + E_sed_i_z[k] : E_sed_z[k])
    end
    if swt !== nothing
        sp, force = sponge_target_work(wz, phys, colstart, eb.iu, eb.iv, eb.iw, swt, alpha,
                                       z_damp, eb.z, rho_t)
        @inbounds eb.esrc_n[ECEN_NAB + 1, ci] = force
    elseif alpha > 0.0
        z = eb.z
        z_top = z[end]
        @inbounds for k in 1:kD
            ray = Rayleigh_damping(alpha, z[k], z_damp, z_top)
            sp += wz[k] * (2.0 * rho_t[k] * ray * ke[k])
        end
    end
    en = eb.esrc_n; h1 = eb.esrc_nm1; h2 = eb.esrc_nm2
    @inbounds begin
        en[ECEN_RAD, ci] = rad
        en[ECEN_SPONGE, ci] = sp
        en[ECEN_FRIC, ci] = fr
        en[ECEN_SED, ci] = sed
        w = eb.wnom[ci]
        for s in 1:size(en, 1)
            v = en[s, ci]
            # (the sponge's target row and the lateral zone's, when they exist, sit after the
            # applied increments)
            eb.ecen[s <= ECEN_NAB ? s : s - ECEN_NAB + ECEN_NROW, tid] += w * _ecen_ab(v, h1[s, ci], h2[s, ci], t, ts)
            t == 1 || (h2[s, ci] = h1[s, ci])
            h1[s, ci] = v
        end
    end
    return nothing
end

"""
    census_column_energy(eb, A, colstart, slot) -> Float64

`Σ_k w_z,k A[g, slot]` over the column (a `var_np1`-layout matrix): the hook pair around an
increment applied in place (`diffusion_timestep_mc`).
"""
@inline function census_column_energy(eb::EnergyBudget, A::Matrix{Float64}, colstart::Int)
    s = 0.0
    @inbounds for k in 1:eb.kDim
        s += eb.wz[k] * A[colstart + k - 1, eb.iEt]
    end
    return s
end

"""
    census_exclude_columns!(mtile, xs) -> Int

Zero the census weight `wnom` of every column of the tile whose horizontal coordinate (the
radius on the cylinders) is one of `xs`: a nest PARENT's collar columns, which the child
overwrites every step, so the patch's rows cover its nominal region only and the patches' rows
add up to the whole domain. Returns the number of columns excluded. Called once per worker by
`run_nested_patch`.
"""
function census_exclude_columns!(mtile, xs::AbstractVector{<:Real})
    eb = mtile.ebudget
    isempty(eb.wnom) && return 0
    kDim = eb.kDim
    n = 0
    for c in eachindex(eb.wnom)
        x = Float64(mtile.tilepoints[(c - 1) * kDim + 1, 1])
        if any(xc -> abs(x - xc) <= 1.0e-9 * max(1.0, abs(x)), xs)
            eb.wnom[c] = 0.0
            n += 1
        end
    end
    return n
end

# The raw column integrals of a tile (Σ_c wnom_c Σ_k w_z,k ·): dry mass, E_t, the TKE term
# (`_ecen_tke_alpha` × slot) and the water anchor ρ_w (`_eb_W`). E_t is the TOTAL energy: under the
# condensate energy carriage (FV/DG densities, no reference condensate) the slot plus Σ c_k ρ_k.
function _ecen_integrals(eb::EnergyBudget, phys::Array{Float64,3})
    kD = eb.kDim
    md = 0.0; et = 0.0; ee = 0.0; wi = 0.0
    a = _ecen_tke_alpha(eb)
    @inbounds for c in eachindex(eb.wnom)
        w = eb.wnom[c]
        g0 = (c - 1) * kD
        m = 0.0; e = 0.0; r = 0.0; q = 0.0
        for k in 1:kD
            g = g0 + k
            m += eb.wz[k] * (phys[g, eb.ird, 1] + eb.rho_dbar[k])
            e += eb.wz[k] * (phys[g, eb.iEt, 1] + eb.E_tbar[k])
            if eb.ecl != 0.0
                e += eb.wz[k] * (eb.ecl * (phys[g, eb.irc, 1] + phys[g, eb.irr, 1]))
                eb.ii1 > 0 && (e += eb.wz[k] * (eb.eci * ((phys[g, eb.ii1, 1] + phys[g, eb.ii2, 1]) +
                                                          phys[g, eb.ii3, 1])))
            end
            eb.ire > 0 && (r += eb.wz[k] * (a * phys[g, eb.ire, 1]))
            q += eb.wz[k] * _eb_W(eb, phys, g, 1, k)
        end
        md += w * m; et += w * e; ee += w * r; wi += w * q
    end
    return md, et, ee, wi
end

# Σ_c wnom_c ∫R dz, `R = E_t − E_implied(T_eos)` (the energy budget's residual, `_eb_column_RX`)
function _ecen_residual(eb::EnergyBudget, phys::Array{Float64,3})
    s = 0.0
    @inbounds for c in eachindex(eb.wnom)
        eb.wnom[c] == 0.0 && continue
        s += eb.wnom[c] * _eb_column_RX(eb, phys, (c - 1) * eb.kDim, 1)[1]
    end
    return s
end

"""
    census_record!(mtile, time, nsteps) -> Vector{Float64} or nothing

ON THE WORKER, at a census report (`energy_census_trace`, the output state `tile.physical`):
this tile's record (`CREC_*`): the raw integrals and the booked sources since its previous
record, which are then reset. The record is appended to `eb.crec` for the master
([`census_take!`](@ref)) and returned. A record is also taken at step 1 (the initial state,
no sources): the domain census's baseline, and one at the end of the run
([`census_final_record!`](@ref), which passes the state as `physical`).
"""
function census_record!(mtile, time::Float64, nsteps::Int;
                        physical::AbstractArray = mtile.tile.physical)
    eb = mtile.ebudget
    isempty(eb.wnom) && return nothing
    md, et, ee, wi = _ecen_integrals(eb, physical)
    rec = zeros(CREC_N)
    rec[CREC_TIME] = time; rec[CREC_STEPS] = nsteps; rec[CREC_W] = sum(eb.wnom)
    rec[CREC_MD] = md; rec[CREC_ET] = et; rec[CREC_TKE] = ee; rec[CREC_WI] = wi
    for s in 1:ECEN_A_VDIFF
        rec[CREC_SRC + s] = sum(view(eb.ecen, s, :))
    end
    rec[CREC_WSRC] = sum(view(eb.ecen, ECEN_A_WSRC, :))
    rec[CREC_RES] = _ecen_residual(eb, physical)
    rec[CREC_MYNN] = eb.mynn ? 1.0 : 0.0
    rec[CREC_HASTKE] = eb.ire > 0 ? 1.0 : 0.0
    if (eb.lz0 > 0 ? eb.lz0 : size(eb.esrc_n, 1)) > ECEN_NAB
        rec[CREC_SPW] = sum(view(eb.ecen, ECEN_NROW + 1, :)); rec[CREC_SPW_ON] = 1.0
    end
    if eb.lz0 > 0
        for j in 1:LZ_NROW
            rec[CREC_LZ + j] = sum(view(eb.ecen, eb.lz0 + ECEN_NROW - ECEN_NAB + j, :))
        end
        rec[CREC_LZ_ON] = 1.0
    end
    fill!(eb.ecen, 0.0)
    append!(eb.crec, rec)
    return rec
end

# The baseline record (step 1): nothing booked before it.
function _ecen_baseline!(mtile)
    eb = mtile.ebudget
    isempty(eb.wnom) && return nothing
    fill!(eb.ecen, 0.0)
    census_record!(mtile, 0.0, 0)
    return nothing
end

"""
    census_final_record!(mtile, sharedSpectral, time, sh = nothing, rowstart = 0) -> Vector{Float64} or nothing

ON THE WORKER, once, after the run's last step (`model_loop`, `run_nested_patch`): the census
record of the FINAL state, which no step start records (`energy_census_trace` records the state
a step starts from, and no step follows the last). The state is the one the next step would
start from: the tile's transform of its refitted coefficients `mtile.tile.spectral` (set by the
last step's `splineTransform!`) and, under the FV/DG water, the carried state `sh.state` from
the tile's first patch row `rowstart`, as `fvw_load!` loads it. Both go into a scratch array:
`tile.physical` and the FV scratch are not written. The record holds the sources booked since
the previous record and the steps since it (the trace's counter, plus the last step, which no
trace counted). Reported by `finalize_model`'s `write_output`. Nothing on a tile without a census.
(The wall update a step start makes with a finite `wall_bc_tau` is not repeated: it is a
boundary condition of the next step's fit, not part of the state.)
"""
function census_final_record!(mtile, sharedSpectral, time::Float64, sh = nothing, rowstart::Int = 0)
    st = mtile.mc_water_stats
    eb = mtile.ebudget
    (size(st, 2) == 0 || isempty(eb.wz) || isempty(eb.wnom)) && return nothing
    phys = similar(mtile.tile.physical)
    tileTransform!(sharedSpectral, mtile.tile, phys, mtile.tile.spectral)
    sh === nothing || _fvw_carried_values!(phys, mtile.fvw, sh, rowstart)
    nst = round(Int, st[MC_ECEN_STEPS, 1]) + 1
    st[MC_ECEN_STEPS, 1] = 0.0
    return census_record!(mtile, time, nst; physical = phys)
end

"""
    census_take!(mtile) -> Matrix{Float64}

ON THE WORKER: the records held since the last take (`CREC_N × n`, oldest first), and the
buffer emptied. `get_val_from(w, :(Scythe.census_take!(mtile)))` on the master.
"""
function census_take!(mtile)
    eb = mtile.ebudget
    n = length(eb.crec) ÷ CREC_N
    out = reshape(copy(eb.crec), CREC_N, n)
    empty!(eb.crec)
    return out
end

"""
    census_combine(recs) -> Vector{Float64}

The DOMAIN record of tiles' records of one report time: the additive fields
(`CREC_W:CREC_RES`, `CREC_SPW`, the lateral zone's rows) summed in the order given, the time, steps and flags of the first. Tiles
whose times disagree are an error.
"""
function census_combine(recs::AbstractVector)
    r = copy(recs[1])
    for q in recs[2:end]
        q[CREC_TIME] == r[CREC_TIME] ||
            error("census: tile records of different times ($(q[CREC_TIME]) and $(r[CREC_TIME]))")
        for f in CREC_W:CREC_RES
            r[f] += q[f]
        end
        r[CREC_SPW] += q[CREC_SPW]
        for f in (CREC_LZ + 1):(CREC_LZ + LZ_NROW)
            r[f] += q[f]
        end
    end
    return r
end

"""
    CensusDomain

The master's state of one patch's domain census: the previous and the baseline records and the
budgets summed since the baseline. One per output directory (`CENSUS_DOMAIN`).
"""
mutable struct CensusDomain
    prev::Vector{Float64}
    base::Vector{Float64}
    cum_w::Float64
    cum_md::Float64
    cum_e::Float64
    ntiles::Int
end
CensusDomain() = CensusDomain(Float64[], Float64[], 0.0, 0.0, 0.0, 0)

"The master's domain-census states, by output directory (one per patch)."
const CENSUS_DOMAIN = Dict{String,CensusDomain}()

"""
The nest condensate register's content in transit to a nest PARENT (src/water_transport_nest.jl),
by output directory and census record time: the child's booked outflow of the window ending at
that time, which the parent delivers over its next step, and the energy the horizontal water
mixing's part of it carries (its advective part books none, as inside a patch).
`census_domain_report!` adds them to the parent's water anchor and total energy of the record of
that time, so the patches' rows add up to the domain's.
"""
const NEST_REGISTER_TRANSIT = Dict{String,Dict{Float64,NTuple{2,Float64}}}()

"""
    nest_register_transit!(dir, time, content, energy = 0.0)

Record the register's content in transit, and its energy, to the nest parent writing to `dir` at
census time `time` (raw: per metre of y on the slice, per radian on the cylinder, as the census
integrals).
"""
nest_register_transit!(dir::AbstractString, time::Float64, c::Float64, e::Float64 = 0.0) =
    (get!(Dict{Float64,NTuple{2,Float64}}, NEST_REGISTER_TRANSIT, dir)[time] = (c, e); nothing)

"""
The conservative interface bookings in transit to a nest PARENT (src/nest_interface_bookings.jl),
by output directory and census record time: `(dry, energy, water)`, what the parent books at its
next step for its children's last windows and its own last face contribution. Added to the
parent's dry-mass, total-energy and water rows by `census_domain_report!`, so the patches' rows add
up to the conserved domain integrals.
"""
const NEST_BOOKS_TRANSIT = Dict{String,Dict{Float64,NTuple{3,Float64}}}()

"""
    nest_books_transit!(dir, time, (dry, energy, water))

Record the bookings in transit to the nest parent writing to `dir` at census time `time` (raw, as
the census integrals).
"""
nest_books_transit!(dir::AbstractString, time::Float64, v::NTuple{3,Float64}) =
    (get!(Dict{Float64,NTuple{3,Float64}}, NEST_BOOKS_TRANSIT, dir)[time] = v; nothing)

"""
    census_domain_step!(st, rec; ntiles = 1) -> NamedTuple

The DOMAIN budgets of one combined record against the previous one (`st.prev`), RAW (divide
by `W` for the domain mean per unit area):

  * water:  `ΔW_w − S_w` (`S_w` the surface source, the census's `MC_W_SRC` with raw weights, plus the water
    the lateral zone adds and removes);
  * dry mass: `Δ∫ρ_d` (no source);
  * energy: `Δ∫(E_t + α_e ν_e) − Σ booked sources` (the drag work only without MYNN).

Beside them, in no budget, the integral of the energy residual `R = E_t − E_implied(T_eos)`: the
energy E_t holds that the prognostic pressure and the densities do not (`R_int`), its change over
the interval (`d_R`) and since the baseline (`d_R_cum`); and `sponge_wind_forcing`, the part of
the sponge's source that is its work on the target wind (`nothing` unless
`options[:sponge_wind_target] = :initial`); and `lateral_zone`, the lateral zone's rows by name with
their energy `E`, which IS a source of the energy budget (`nothing` without the zone). In a nest it is the residual of the
patches' own states; the content in transit between them has none.

The first record (no previous one: the run's baseline, or the first after a restart) has
budgets 0. Budgets and changes are those of the interval ending at `rec`.
"""
function census_domain_step!(st::CensusDomain, rec::Vector{Float64}; ntiles::Int = 1)
    first = isempty(st.prev)
    first && (st.base = copy(rec))
    p = first ? rec : st.prev
    mynn = rec[CREC_MYNN] == 1.0
    src = ntuple(s -> first ? 0.0 : rec[CREC_SRC + s], ECEN_A_VDIFF)
    booked = 0.0
    for s in 1:ECEN_A_VDIFF
        (s == ECEN_DRAG && mynn) && continue
        booked += src[s]
    end
    lz = nothing
    if rec[CREC_LZ_ON] == 1.0
        v = NamedTuple{LZ_ROW_NAMES}(ntuple(j -> first ? 0.0 : rec[CREC_LZ + j], LZ_NROW))
        lz = (; E = sum(v[j] for j in LZ_ENERGY), v...)
        booked += lz.E
    end
    wsrc = first ? 0.0 : rec[CREC_WSRC]
    E = rec[CREC_ET] + rec[CREC_TKE]
    Ep = p[CREC_ET] + p[CREC_TKE]
    dw = rec[CREC_WI] - p[CREC_WI]; dmd = rec[CREC_MD] - p[CREC_MD]; de = E - Ep
    wb = dw - wsrc; eb = de - booked
    st.cum_w += wb; st.cum_md += dmd; st.cum_e += eb
    st.prev = copy(rec); st.ntiles = ntiles
    return (; time = rec[CREC_TIME], t0 = st.base[CREC_TIME], nsteps = Int(rec[CREC_STEPS]),
              W = rec[CREC_W], ntiles, tke = rec[CREC_HASTKE] == 1.0, drag_booked = !mynn,
              rho_w = rec[CREC_WI], d_rho_w = dw, w_src = wsrc, w_budget = wb, w_budget_cum = st.cum_w,
              rho_d = rec[CREC_MD], d_rho_d = dmd, rho_d_budget = dmd, rho_d_budget_cum = st.cum_md,
              E, E_t = rec[CREC_ET], rho_e = rec[CREC_TKE], d_E = de, src, src_total = booked,
              sponge_wind_forcing = rec[CREC_SPW_ON] == 1.0 ? (first ? 0.0 : rec[CREC_SPW]) : nothing,
              lateral_zone = lz,
              E_budget = eb, E_budget_cum = st.cum_e,
              R_int = rec[CREC_RES], d_R = rec[CREC_RES] - p[CREC_RES],
              d_R_cum = rec[CREC_RES] - st.base[CREC_RES])
end

"""
    census_domain_line(r) -> String

The log line of one domain report (domain means per unit area: the raw rows over `W`):

    Scythe: domain census t=… s: N tiles; water anchor: int rho_w=… kg/m2, budget=… kg/m2
    (src=…, rel …), since t0: …; dry mass: int rho_d=… kg/m2, budget=… kg/m2 (rel …), since t0:
    … kg/m2 (rel …); total energy: int E=… J/m2 (E_t=…, TKE=…), dE=… J/m2, sources=… J/m2
    [sfc_sensible=…, …], budget=… J/m2 (rel …), since t0: … J/m2 (rel …); energy residual:
    int R=… J/m2, dR=… J/m2, since t0: … J/m2

The water clause keeps the `energy census` line's format (`int rho_w=… kg/m2, budget=… kg/m2
(src=…, rel …)`, 4 significant digits), so a parser of the old water rows reads it unchanged;
the rest prints 6 digits. `sfc_drag_work` is followed by `(booked)` or `(internal: to TKE, not
booked)`.
"""
function census_domain_line(r)
    W = r.W > 0.0 ? r.W : 1.0
    f(x) = round(x / W; sigdigits = 6)
    f4(x) = round(x / W; sigdigits = 4)
    g(x) = round(x; sigdigits = 4)
    rel(x, y) = g(x / max(abs(y), floatmin()))
    parts = String[]
    for (s, nm) in enumerate(ECEN_SRC_NAMES)
        lab = s == ECEN_DRAG ? (r.drag_booked ? " (booked)" : " (internal: to TKE, not booked)") : ""
        (s == ECEN_SPONGE && r.sponge_wind_forcing !== nothing) &&
            (lab = " (of which on the wind target $(f(r.sponge_wind_forcing)))")
        push!(parts, "$(nm)=$(f(r.src[s]))$(lab)")
    end
    r.lateral_zone === nothing || push!(parts, "lateral_zone=$(f(r.lateral_zone.E)) (" *
        join(("$(n)=$(f(r.lateral_zone[n]))" for n in LZ_ROW_NAMES), ", ") * ")")
    tke = r.tke ? ", TKE=$(f(r.rho_e))" : ""
    return "Scythe: domain census t=$(round(r.time; digits = 2)) s: $(r.ntiles) " *
           "tile$(r.ntiles == 1 ? "" : "s"); water anchor: int rho_w=$(f4(r.rho_w)) kg/m2, " *
           "budget=$(f4(r.w_budget)) kg/m2 (src=$(f4(r.w_src)), rel $(rel(r.w_budget, r.rho_w))), " *
           "since t0=$(round(r.t0; digits = 2)) s: $(f(r.w_budget_cum)) kg/m2 " *
           "(rel $(rel(r.w_budget_cum, r.rho_w))); " *
           "dry mass: int rho_d=$(f(r.rho_d)) kg/m2, budget=$(f(r.rho_d_budget)) kg/m2 " *
           "(rel $(rel(r.rho_d_budget, r.rho_d))), since t0: " *
           "$(f(r.rho_d_budget_cum)) kg/m2 (rel $(rel(r.rho_d_budget_cum, r.rho_d))); " *
           "total energy: int E=$(f(r.E)) J/m2 (E_t=$(f(r.E_t))$(tke)), dE=$(f(r.d_E)) J/m2, " *
           "sources=$(f(r.src_total)) J/m2 [" * join(parts, ", ") * "], " *
           "budget=$(f(r.E_budget)) J/m2 (rel $(rel(r.E_budget, r.E))), " *
           "since t0: $(f(r.E_budget_cum)) J/m2 (rel $(rel(r.E_budget_cum, r.E))); " *
           "energy residual: int R=$(f(r.R_int)) J/m2, dR=$(f(r.d_R)) J/m2, " *
           "since t0: $(f(r.d_R_cum)) J/m2"
end

"Whether the census time series is written (the `:netcdf` output format is on)."
_ecen_netcdf_on(model) = :netcdf in get(model.options, :output_formats, [:netcdf])

"""
    census_record_is_new(st, rec) -> Bool

Whether the domain record `rec` is later than the last one reported (`st.prev`): a record time
is reported once (the end-of-run record never repeats one the run already reported).
"""
census_record_is_new(st::CensusDomain, rec::AbstractVector{Float64}) =
    isempty(st.prev) || rec[CREC_TIME] > st.prev[CREC_TIME]

"The domain census time series of a patch: `<output_dir>/census_domain.nc`."
census_netcdf_path(dir::AbstractString) = joinpath(dir, "census_domain.nc")

"""
    census_domain_report!(model, workerids) -> Vector{NamedTuple}

ON THE MASTER, at the output cadence (`write_output`): every tile's held records
(`census_take!`), combined per report time into the DOMAIN record (`census_combine`), stepped
through the patch's [`CensusDomain`](@ref) (`census_domain_step!`), printed as one
`Scythe: domain census` line each and appended to `census_domain.nc` (with the `:netcdf`
format). The census reports a state at the start of the next step, so the line written at
output time `T` is the report of `T − output_interval` (the initial state at the first output
time); the run's final state is recorded after the last step ([`census_final_record!`](@ref))
and reported by `finalize_model`'s `write_output`, so the series runs from the start to the end
of the run (or segment) at the output interval: a 24 h run with hourly output has 25 rows. A
record time is reported once ([`census_record_is_new`](@ref)). No workers: nothing.

Under NESTING each patch's master reports its patch over its NOMINAL region (a parent's
collar columns, overwritten by the child, carry no weight); its budget contains what crossed
its interfaces (the parent's collar transfer, the child's pinned trio and the exchange of the
coupling), and the patches' raw rows add to the whole domain ([`read_census`](@ref) over the
patch directories), where only the nest's own non-conservation is left.
"""
function census_domain_report!(model, workerids::AbstractVector)
    isempty(workerids) && return NamedTuple[]
    recs = [get_val_from(w, :(Scythe.census_take!(mtile))) for w in workerids]
    recs = [r for r in recs if r isa AbstractMatrix && size(r, 2) > 0]
    isempty(recs) && return NamedTuple[]
    n = minimum(r -> size(r, 2), recs)
    all(r -> size(r, 2) == n, recs) ||
        @warn "census: the tiles hold different numbers of records; the extra ones are dropped"
    st = get!(CensusDomain, CENSUS_DOMAIN, model.output_dir)
    tr = get(NEST_REGISTER_TRANSIT, model.output_dir, nothing)
    tb = get(NEST_BOOKS_TRANSIT, model.output_dir, nothing)
    out = NamedTuple[]
    for j in 1:n
        rec = census_combine([Vector(q[:, j]) for q in recs])
        # a nest parent: the condensate in transit to it through the register at this time (the
        # child booked it out, this patch delivers it over its next step) is domain water
        if tr !== nothing
            (wi, et) = pop!(tr, rec[CREC_TIME], (0.0, 0.0))
            rec[CREC_WI] += wi; rec[CREC_ET] += et
        end
        # ... and the conservative interface bookings in transit to it (dry mass, energy, water)
        if tb !== nothing
            (md, et, wi) = pop!(tb, rec[CREC_TIME], (0.0, 0.0, 0.0))
            rec[CREC_MD] += md; rec[CREC_ET] += et; rec[CREC_WI] += wi
        end
        census_record_is_new(st, rec) || continue
        r = census_domain_step!(st, rec; ntiles = length(recs))
        println(census_domain_line(r))
        _ecen_netcdf_on(model) && write_census_netcdf(model, r)
        push!(out, r)
    end
    return out
end

"""
    write_census_netcdf(model, r)

Append one domain report to `census_domain.nc` in `model.output_dir` (created on the first
report): an unlimited `time` dimension and the RAW rows (`weight` = `W`; divide by it for the
domain mean per unit area). The files of a nest's patches add ([`read_census`](@ref)).
"""
function write_census_netcdf(model, r)
    dir = model.output_dir
    isdir(dir) || mkpath(dir)
    path = census_netcdf_path(dir)
    vars = _census_nc_values(r)
    if !isfile(path)
        NCDatasets.NCDataset(path, "c") do ds
            NCDatasets.defDim(ds, "time", Inf)
            ds.attrib["title"] = "Scythe domain census: water, dry mass and total energy"
            ds.attrib["equation_set"] = model.equation_set
            ds.attrib["measure"] = "raw sums over the patch's nominal columns: per metre of y on " *
                "the x-z slice, per radian on the axisymmetric cylinder, total on RRR and RLR; " *
                "divide by `weight` for the mean per unit area"
            ds.attrib["drag_booked"] = r.drag_booked ? 1 : 0
            ds.attrib["E_definition"] = r.tke ? "E_t + alpha_e * (MYNN TKE slot): alpha_e = 1 " *
                "for the density rho_e (tke_transform none), 2 for nu_e (bhyp; 2 nu_e is the " *
                "energy on the linear branch, the TKE lobe included)" : "E_t"
            ds.attrib["budgets"] = "each row is the interval ending at `time` (0 at the first " *
                "row): rho_w_budget = d_rho_w - w_src; rho_d_budget = d_rho_d (no sources); " *
                "E_budget = d_E - src_total, src_total = sum of src_* (src_sfc_drag_work only " *
                "when drag_booked = 1). R_int is no budget: the integral of the energy residual " *
                "R = E_t - E_implied(p, densities, winds; T_eos), d_R its change"
            for (nm, _, u) in vars
                v = NCDatasets.defVar(ds, nm, Float64, ("time",))
                v.attrib["units"] = u
            end
        end
    end
    NCDatasets.NCDataset(path, "a") do ds
        n = ds.dim["time"] + 1
        for (nm, val, u) in vars
            # a file begun before a row existed: the row starts here (fill values before)
            haskey(ds, nm) || (NCDatasets.defVar(ds, nm, Float64, ("time",)).attrib["units"] = u)
            ds[nm][n] = val
        end
    end
    return nothing
end

function _census_nc_values(r)
    v = Tuple{String,Float64,String}[
        ("time", r.time, "s"), ("steps", Float64(r.nsteps), "1"), ("tiles", Float64(r.ntiles), "1"),
        ("weight", r.W, "m2 per unit measure"),
        ("rho_w_int", r.rho_w, "kg"), ("d_rho_w", r.d_rho_w, "kg"), ("w_src", r.w_src, "kg"),
        ("rho_w_budget", r.w_budget, "kg"),
        ("rho_d_int", r.rho_d, "kg"), ("d_rho_d", r.d_rho_d, "kg"),
        ("rho_d_budget", r.rho_d_budget, "kg"),
        ("E_int", r.E, "J"), ("E_t_int", r.E_t, "J"), ("tke_int", r.rho_e, "J"),
        ("d_E", r.d_E, "J"), ("src_total", r.src_total, "J"), ("E_budget", r.E_budget, "J"),
        ("R_int", r.R_int, "J"), ("d_R", r.d_R, "J")]
    for (s, nm) in enumerate(ECEN_SRC_NAMES)
        push!(v, ("src_" * nm, r.src[s], "J"))
    end
    # part of src_sponge, not a source of its own (only with options[:sponge_wind_target])
    r.sponge_wind_forcing === nothing || push!(v, ("sponge_wind_forcing", r.sponge_wind_forcing, "J"))
    # the lateral zone's source and its parts (only with options[:lateral_zone])
    if r.lateral_zone !== nothing
        push!(v, ("src_lateral_zone", r.lateral_zone.E, "J"))
        for n in LZ_ROW_NAMES
            push!(v, ("lateral_zone_$(n)", r.lateral_zone[n], endswith(String(n), "mass") ? "kg" : "J"))
        end
    end
    return v
end

"""
    read_census(dir) -> NamedTuple
    read_census(dirs::AbstractVector) -> NamedTuple

The domain census time series (`census_domain.nc`) of a run directory, or the SUM over several
(a nest's patch directories: the whole domain, each patch over its nominal region). Every
field is a vector over the report times; `weight` sums likewise, so `x ./ weight` is the mean
per unit area. The directories' report times must agree.
"""
read_census(dir::AbstractString) = read_census([dir])
function read_census(dirs::AbstractVector)
    acc = Dict{String,Vector{Float64}}()
    time = Float64[]
    for d in dirs
        f = census_netcdf_path(d)
        isfile(f) || error("no census_domain.nc in $(d)")
        NCDatasets.NCDataset(f) do ds
            t = Float64.(ds["time"][:])
            if isempty(time)
                append!(time, t)
            else
                n = min(length(time), length(t))
                time[1:n] == t[1:n] || error("census files disagree in time: $(f)")
                resize!(time, n)
            end
            for k in keys(ds)
                k in ("time", "steps", "tiles") && continue
                a = Float64.(ds[k][:])
                if haskey(acc, k)
                    n = min(length(acc[k]), length(a))
                    acc[k] = acc[k][1:n] .+ a[1:n]
                else
                    acc[k] = a
                end
            end
        end
    end
    n = minimum(length, values(acc); init = length(time))
    return (; time = time[1:n], (Symbol(k) => v[1:n] for (k, v) in acc)...)
end
