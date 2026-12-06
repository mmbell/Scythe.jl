# Shared diagnostic helpers for benchmark verification.
#
# These reconstruct thermodynamic fields from a model output CSV plus the same
# reference state the model used, mirroring the analysis cells of the original
# benchmark notebooks.

using CSV
using DataFrames

# `using Scythe` alone (the post-run table of simulations/*/run.jl, which includes
# benchmarks/ocean_warm_bubble.jl) binds neither the Springsteel module nor its `createGrid`
# here; the benchmark scripts bind both (`@everywhere using Springsteel`). Every Springsteel
# function below is therefore called qualified, through Scythe's own binding when needed.
isdefined(@__MODULE__, :Springsteel) || (const Springsteel = Scythe.Springsteel)

# Internal-energy latent reference constant (Bryan & Fritsch 2002). The total-energy budget
# of this compressible EOS uses each species' own sensible heat (Cvd/Cvv/Cl) plus a CONSTANT
# latent offset on the vapor density: the temperature dependence of L_v(T) is carried by the
# Cvv vs Cl heat-capacity difference, so the conserved internal energy is
#   ρ_d·Cvd·T + ρ_v·Cvv·T + ρ_c·Cl·T + ρ_v·L_const ,   L_const = L_v0 − (Cpv − Cl)·T_0 .
# Using the enthalpy form −L_v(T)·q_l instead double-counts that dependence and drifts
# spuriously (positive, condensation-driven) as condensate forms — see the single-column
# closure test in test/test_partial_density.jl.
const L_const = Scythe.L_v0 - (Scythe.Cpv - Scythe.Cl) * Scythe.T_0

"""
    rebuild_reference(model) -> (ref, z, kDim)

Rebuild the reference state exactly as `createModelTile` does, from the model
configuration. Used to reconstruct total fields from perturbation output.
"""
function rebuild_reference(model)
    patch = Springsteel.createGrid(model.grid_params)
    gridpoints = Scythe.getGridpoints(patch)
    kDim = model.grid_params.kDim
    z = gridpoints[1:kDim, 2]
    column = Scythe.reference_column(patch, model.grid_params)
    if Scythe.uses_pressure_reference(model.equation_set)
        # Total-energy stage: pressure-based reference (p, densities, E_t, Q_ss)
        ref = Springsteel.exact_pressure_reference_state(model.ref_state_file, z, column)
    elseif Scythe.uses_physical_reference(model.equation_set)
        # Partial-density / entropy-density stage: physical condensate-bearing reference
        ref = Springsteel.exact_reference_state(model.ref_state_file, z, column)
    elseif model.options[:exact_reference_state]
        ref = Scythe.exact_reference_state(model, z, column)
    else
        ref = Scythe.calculate_reference_state(model, z, column)
    end
    return ref, z, kDim
end

"""
    read_final_output(model) -> DataFrame

Read the physical output CSV at the final integration time.
"""
function read_final_output(model)
    tag = string(round(model.integration_time; digits=2))
    path = joinpath(model.output_dir, "$(tag)_physical.csv")
    return CSV.read(path, DataFrame)
end

"""
    water_column(df, role) -> (values, transformed::Bool)

Fetch a water species' output column by ROLE (`"rho_c"` or `"rho_r"`), accepting either the
density name or its transformed alias (`nu_c` / `nu_r`), and report which one was found.

The output columns are the ONLY thing a postprocessor sees — Springsteel builds the CSV header
straight from `GridParameters.vars` — so under a transform the name is what says the column
holds a control variable rather than a density. Reading it raw is silently wrong by a factor of
two in the linear regime and shows spurious negative lobes where the run's own diagnostics
record a minimum of exactly zero. That is not hypothetical: it is what `o01_movie.jl` did.
"""
function water_column(df, role::AbstractString)
    cols = names(df)
    role in cols && return (df[!, role], false)
    alias = role == "rho_c" ? "nu_c" : role == "rho_r" ? "nu_r" : ""
    (alias != "" && alias in cols) && return (df[!, alias], true)
    error("no column \"$role\"" * (alias == "" ? "" : " or \"$alias\"") *
          " in this output (it has $(cols))")
end

"""
    detect_transforms(dir) -> (ctrans, cmu, rtrans, rmu)

Recover a completed run's water-transform configuration from its output directory.

There is no manifest file: the only machine-readable record of a run's options is line 2 of
`scythe_out.log`, which is a `show` of the whole `ModelParameters` (written by
`semiimplicit.jl`). This regexes the four keys out of it, falling back to the model's own
defaults (`:none`, `1e-7`) for anything absent — including the case of no log at all, which is
the pre-transform state of every archived run.

The COLUMN NAMES remain the authority on whether a transform is on; this only supplies the
variant (`:bhyp` vs `:bhyp_smooth`) and the bias, which the names cannot carry. Consumers
should cross-check the two, which `mc_water` does.
"""
function detect_transforms(dir::AbstractString)
    ctrans, rtrans, nrtrans = :none, :none, :none
    cmu, rmu = 1.0e-7, 1.0e-7
    nrmu = 1.0                  # mu_rain_n default [#/m^3], see rain_number_transform_mode
    vmu = Scythe.VAPOR_MU_DEFAULT   # vapor_mu default [kg/m^3], see vapor_transform_mode
    log = joinpath(dir, "scythe_out.log")
    if isfile(log)
        txt = try
            read(log, String)
        catch
            ""
        end
        m = match(r":condensate_transform\s*=>\s*:(\w+)", txt)
        m === nothing || (ctrans = Symbol(m.captures[1]))
        m = match(r":rain_transform\s*=>\s*:(\w+)", txt)
        m === nothing || (rtrans = Symbol(m.captures[1]))
        m = match(r":condensate_mu\s*=>\s*([0-9.eE+-]+)", txt)
        m === nothing || (cmu = parse(Float64, m.captures[1]))
        m = match(r":rain_mu\s*=>\s*([0-9.eE+-]+)", txt)
        m === nothing || (rmu = parse(Float64, m.captures[1]))
        m = match(r":rain_number_transform\s*=>\s*:(\w+)", txt)
        m === nothing || (nrtrans = Symbol(m.captures[1]))
        m = match(r":mu_rain_n\s*=>\s*([0-9.eE+-]+)", txt)
        m === nothing || (nrmu = parse(Float64, m.captures[1]))
        m = match(r":vapor_mu\s*=>\s*([0-9.eE+-]+)", txt)
        m === nothing || (vmu = parse(Float64, m.captures[1]))
    end
    return (ctrans = ctrans, cmu = cmu, rtrans = rtrans, rmu = rmu,
            nrtrans = nrtrans, nrmu = nrmu, vmu = vmu)
end

"""
    detect_ice_transform(dir) -> (itrans, imu)

Recover a completed run's ISHMAEL ice-mass transform configuration from its output
directory, mirroring [`detect_transforms`](@ref). The twelve ice slots share ONE
transform-family key (`options[:ice_transform]`), and — for the MASS moment specifically
(the first of `Scythe.MC_ICE_VARS`' four per species) — ONE width key: `Scythe.MC_ICE_MU_KEYS`
is `:mu_ice` at positions 1, 5 and 9 (`rho_i1`/`rho_i2`/`rho_i3`), so a single `mu` recovers
all three mass columns; the number and volume moments are not read by this script (see
`benchmarks/o01_movie.jl`'s ice view, which draws mass only). Falls back to `:none` /
`Scythe.MC_ICE_MU_DEFAULTS[1]` (1e-12) for anything absent from the log, including no log
at all.
"""
function detect_ice_transform(dir::AbstractString)
    itrans = :none
    imu = Scythe.MC_ICE_MU_DEFAULTS[1]
    log = joinpath(dir, "scythe_out.log")
    if isfile(log)
        txt = try
            read(log, String)
        catch
            ""
        end
        m = match(r":ice_transform\s*=>\s*:(\w+)", txt)
        m === nothing || (itrans = Symbol(m.captures[1]))
        m = match(r":mu_ice\s*=>\s*([0-9.eE+-]+)", txt)
        m === nothing || (imu = parse(Float64, m.captures[1]))
    end
    return (itrans = itrans, imu = imu)
end

"""
    mc_water(df, rho_cbar, ncols; ctrans, cmu, rtrans, rmu) -> (rho_c, rho_r)

The recovered cloud and rain DENSITIES from an output DataFrame, whatever control variable the
run carried. This is the one place the inverse maps are applied on the postprocessing side;
every consumer of a water column should come through here rather than reading `df.rho_c`.

The two disagreements are not symmetric, and are handled differently.

A `nu_*` column with the mode `:none` is **refused**: the file says it holds a control
variable and the caller intends to read it as a density, which is the exact failure this
plumbing exists to prevent, and there is no evidence available to break the tie.

A `rho_*` column with a transformed mode is **accepted with a warning**: that is the LEGACY
layout, produced by every run made between the transform shipping and the slots being renamed,
where the column kept the density name while holding the control variable. The run's own
options record is the better evidence there, and refusing would make those archived runs
unreadable.
"""
function mc_water(df, rho_cbar, ncols::Int;
                  ctrans::Symbol = :none, cmu = 1.0e-7,
                  rtrans::Symbol = :none, rmu = 1.0e-7)
    craw, cnamed = water_column(df, "rho_c")
    rraw, rnamed = water_column(df, "rho_r")
    for (role, ctrl, named, mode) in (("cloud", "nu_c", cnamed, ctrans),
                                      ("rain", "nu_r", rnamed, rtrans))
        if named && mode === :none
            error("the $role column is named \"$ctrl\", so it holds a control variable, but " *
                  "the transform mode passed here is :none — it would be read as a density " *
                  "and be wrong by a factor of two in the linear regime. Pass the run's own " *
                  "mode (`detect_transforms` reads it from scythe_out.log).")
        elseif !named && mode !== :none
            @warn "$role column carries the density name while the run declares a " *
                  "transform (:$(mode)) — reading it as a control variable. This is the " *
                  "pre-rename output layout; runs made since carry the nu_* name." maxlog = 1
        end
    end
    rho_c = Scythe.recover_rho_c.(craw, repeat(rho_cbar, ncols), ctrans, cmu)
    rho_r = Scythe.recover_rho_r.(rraw, rtrans, rmu)
    return rho_c, rho_r
end

"""
    mc_ice(df; itrans, imu) -> (rho_i1, rho_i2, rho_i3)

The recovered ISHMAEL ice-mass densities [kg/m³] for the three species — planar, columnar,
aggregate — whatever control variable the run carries. Mirrors [`mc_water`](@ref): the column
NAME (`rho_i1`/`nu_i1`, etc.) decides whether a transform is on, and the same two
disagreements are handled the same way — a `nu_*` column read with `itrans = :none` is
refused (would be read as a control variable), a `rho_*` column read under a declared
transform is accepted with a warning (a pre-rename layout, mirroring the legacy cloud/rain
case, should one ever exist for ice).

Unlike cloud, the ice mass slots are TOTALS — `f̄ ≡ 0`, no reference profile exists for a
crystal population — so recovery is `Scythe.recover_total` alone (the same pair rain and rain
number use), with no `rho_cbar`-style background to add back.
"""
function mc_ice(df; itrans::Symbol = :none, imu = 1.0e-12)
    cols = names(df)
    species = ntuple(3) do s
        role, alias = "rho_i$s", "nu_i$s"
        raw, named = role in cols ? (df[!, role], false) :
                     alias in cols ? (df[!, alias], true) :
                     error("no column \"$role\" or \"$alias\" in this output (it has $cols)")
        if named && itrans === :none
            error("the ice-$s (mass) column is named \"$alias\", so it holds a control " *
                  "variable, but the transform mode passed here is :none — it would be read " *
                  "as a density and be wrong by construction. Pass the run's own mode " *
                  "(`detect_ice_transform` reads it from scythe_out.log).")
        elseif !named && itrans !== :none
            @warn "ice-$s column carries the density name while the run declares a " *
                  "transform (:$(itrans)) — reading it as a control variable. This is the " *
                  "pre-rename layout, if one ever exists for ice." maxlog = 1
        end
        Scythe.recover_total.(raw, itrans, imu)
    end
    return species
end

"""
    mc_water_anchor(df, ref, ncols; ctrans, cmu, vapor_mu) -> rho_w

The model's TOTAL WATER `rho_w = sum_k alpha_k nu_k` (totals, z fastest) rebuilt from the
water-mass columns of an output DataFrame -- the derived water anchor every reader in the model
takes since Stage 4 of the rho_t retirement deleted the prognostic `rho_t` slot (slot 3 is the
vapor now). Exactly `Scythe.anchor_W_value` / `mc_derived_fields` (src/netcdf_output.jl), in the
same member order: vapor, cloud, rain, the three ice masses; `alpha_k = 2` for a transformed
slot (`nu_*` column), 1 for a density (`rho_*`). The vapor and cloud columns are PERTURBATIONS
and get their references back -- `nu_vbar = bhyp(rho_vbar)` (or `rho_vbar`) with the derived
`rho_vbar = rho_tbar - rho_dbar - rho_cbar`, and `bhyp(rho_cbar)` (or `rho_cbar`) -- while rain
and ice are totals. The total density is `rho_t = rho_d + rho_w`.

`ctrans`/`rtrans` are the run's cloud and rain transform modes (as for [`mc_water`](@ref),
which validates the column names against them; `nothing` = read the mode off the column name)
and `cmu` the cloud width; the vapor and ice alphas follow the column names.
Under a transform `rho_w` is the anchor's LINEAR sum `2 nu`, not the recovered densities' sum:
that is the quantity the model conserves and reads, so a budget built on it closes.
"""
function mc_water_anchor(df, ref, ncols::Int; ctrans = nothing, cmu = 1.0e-7,
                         rtrans = nothing, vapor_mu = Scythe.VAPOR_MU_DEFAULT)
    rho_dbar = Springsteel.ref_rho_d(ref)[:, 1]
    rho_cbar = Springsteel.ref_rho_c(ref)[:, 1]
    rho_vbar = (Springsteel.ref_rho_t(ref)[:, 1] .- rho_dbar) .- rho_cbar
    cols = names(df)
    rho_w = if "nu_v" in cols
        2.0 .* (df.nu_v .+ repeat(Scythe.bhyp.(rho_vbar, vapor_mu), ncols))
    elseif "rho_v" in cols
        df.rho_v .+ repeat(rho_vbar, ncols)
    else
        error("no vapor column (\"rho_v\" or \"nu_v\") in this output (it has $(cols))")
    end
    # The cloud and rain: transformed by the run's mode when given, else by the column name.
    craw, cnamed = water_column(df, "rho_c")
    ctr = ctrans === nothing ? cnamed : ctrans !== :none
    rho_w = rho_w .+ (ctr ? 2.0 .* (craw .+ repeat(Scythe.bhyp.(rho_cbar, cmu), ncols)) :
                      craw .+ repeat(rho_cbar, ncols))
    rraw, rnamed = water_column(df, "rho_r")
    rtr = rtrans === nothing ? rnamed : rtrans !== :none
    rho_w = rho_w .+ ((rtr ? 2.0 : 1.0) .* rraw)
    for s in 1:3
        if "nu_i$s" in cols
            rho_w = rho_w .+ (2.0 .* df[!, "nu_i$s"])
        elseif "rho_i$s" in cols
            rho_w = rho_w .+ df[!, "rho_i$s"]
        end
    end
    return rho_w
end

"""
    mc_water_anchor(df, ref, ncols, model) -> rho_w

[`mc_water_anchor`](@ref) with the transforms and widths read off `model`.
"""
mc_water_anchor(df, ref, ncols::Int, model) =
    mc_water_anchor(df, ref, ncols;
                    ctrans = Scythe.condensate_transform_mode(model.options),
                    cmu = get(model.physical_params, :condensate_mu, 1.0e-7),
                    rtrans = Scythe.rain_transform_mode(model.options),
                    vapor_mu = Scythe.vapor_mu(model.physical_params))

"""
    mc_state(df, ref, kDim, ncols)

Reconstruct the thermodynamic state of the total-energy set (moist_compressible) from a
perturbation output DataFrame: the closed-form temperature retrieval from the prognostic
condensate, and the vapor read off its own prognostic slot.
Returns `(Tk, p, rho_d, rho_v, rho_c, rho_t)` as flat vectors (z fastest), with p
in Pa. `transform`/`rain_transform` must be the run's `options[:condensate_transform]` /
`options[:rain_transform]`: the corresponding slot then holds a control variable rather than a
density, and reading it raw would be silently wrong by a factor of two in the linear regime.
Returns the recovered `rho_r` alongside, so callers never have to touch the raw column.

**The vapor comes from the `rho_v` COLUMN**, added to the DERIVED reference
`rho_tbar - rho_dbar - rho_cbar` the slot is carried against (`Scythe.vapor_slot`).

**The total density is DERIVED**: `rho_t = rho_d + rho_w` with `rho_w` the anchor sum of
[`mc_water_anchor`](@ref), as the model reads it since Stage 4 of the rho_t retirement deleted
the prognostic `rho_t` slot. A pre-Stage-4 file still carries its `rho_t` column, and for those
the column is read as before (and, for output older than the prognostic vapor, the vapor falls
back to the residual `rho_t - rho_d - rho_liq`); convert such runs with
tools/convert_rho_t_checkpoint.jl to read them the new way.
"""
function mc_state(df, ref, kDim, ncols; transform::Symbol = :none, mu = 1.0e-7,
                  rain_transform::Symbol = :none, rain_mu = 1.0e-7,
                  vapor_mu = Scythe.VAPOR_MU_DEFAULT)
    pbar = Springsteel.ref_pressure(ref)[:, 1]
    rho_dbar = Springsteel.ref_rho_d(ref)[:, 1]
    rho_tbar = Springsteel.ref_rho_t(ref)[:, 1]
    rho_cbar = Springsteel.ref_rho_c(ref)[:, 1]
    E_tbar = Springsteel.ref_total_energy(ref)[:, 1]
    p = df.p .+ repeat(pbar, ncols)
    rho_d = df.rho_d .+ repeat(rho_dbar, ncols)
    E_t = df.E_t .+ repeat(E_tbar, ncols)
    # Slots 8 and 9 are not necessarily densities: under a transform the output column holds
    # the CONTROL variable and the density has to be recovered, exactly as the kernel does.
    # `:none` is the plain add / plain read, bit for bit.
    rho_c, rho_r = mc_water(df, rho_cbar, ncols; ctrans = transform, cmu = mu,
                            rtrans = rain_transform, rmu = rain_mu)
    # The derived total density (the model's own since Stage 4), or a legacy file's column.
    legacy = "rho_t" in names(df)
    rho_t = legacy ? df.rho_t .+ repeat(rho_tbar, ncols) :
            rho_d .+ mc_water_anchor(df, ref, ncols; ctrans = transform, cmu = mu,
                                     rtrans = rain_transform, vapor_mu = vapor_mu)
    ke = 0.5 .* (df.u .^ 2 .+ df.w .^ 2)
    M = p .+ E_t .- (rho_t .* (ke .+ Scythe.gravity .* df.z))
    rho_liq = rho_c .+ rho_r
    Tk = Scythe.retrieve_temperature.(M, rho_d, rho_t, rho_liq)
    # The vapor is a prognostic slot; see the docstring for the legacy (pre-Stage-A) fallback.
    # Under `options[:vapor_transform] = :bhyp` the column is the CONTROL variable `nu_v`
    # (`Scythe.vapor_slot`), recovered exactly as the kernel does against bhyp of the same
    # derived reference; `vapor_mu` must be the run's (`physical_params[:vapor_mu]`).
    rho_vbar_d = rho_tbar .- rho_dbar .- rho_cbar
    rho_v = "rho_v" in names(df) ? df.rho_v .+ repeat(rho_vbar_d, ncols) :
            "nu_v" in names(df) ?
                Scythe.ahyp.(df.nu_v .+ repeat(Scythe.bhyp.(rho_vbar_d, vapor_mu), ncols),
                             vapor_mu) :
            legacy ? rho_t .- rho_d .- rho_liq :
            error("no vapor column (\"rho_v\" or \"nu_v\") in this output")
    return Tk, p, rho_d, rho_v, rho_c, rho_t, rho_r
end

"""
    mc_temperature_eos(p, rho_d, rho_v)

The MODEL's temperature since 2026-10-14 (`options[:temperature] = :eos`, the default):
`Scythe.eos_temperature(p, rho_d, rho_v)`. `mc_state` still returns the closed-form ENERGY
retrieval (`Scythe.retrieve_temperature`, the pre-2026-10-14 model temperature) as `Tk`, so
every existing diagnostic and reference window is unchanged; the `*_teos` diagnostics beside
them are computed with this instead. `p` and `rho_v` are the `mc_state` outputs (total, with
the reference added back; `rho_v` signed and unfloored, as the model reads it).
"""
mc_temperature_eos(p, rho_d, rho_v) = Scythe.eos_temperature.(p, rho_d, rho_v)

"""
    theta_perturbation(df, ref, kDim)

Compute the potential temperature perturbation field from output entropy and
log-density perturbations plus the reference profile. Returns (theta_p, ncols)
where theta_p is a (kDim, ncols) matrix with z varying fastest, matching the
output ordering.
"""
function theta_perturbation(df::DataFrame, ref, kDim::Int;
                            transform::Symbol = :none, mu = 1.0e-7,
                            rain_transform::Symbol = :none, rain_mu = 1.0e-7,
                            temperature::Symbol = :energy,
                            vapor_mu = Scythe.VAPOR_MU_DEFAULT)
    npts = nrow(df)
    ncols = div(npts, kDim)

    # Total-energy set (moist_compressible): retrieve T from the prognostic
    # (p, E_t, Q_ss, densities), then θ = T·(p_0/p)^(Rd/Cpd) directly.
    if "E_t" in names(df)
        Tk, p, rho_d_, rho_v_, _, _, _ = mc_state(df, ref, kDim, ncols;
                                        transform = transform, mu = mu,
                                        rain_transform = rain_transform, rain_mu = rain_mu,
                                        vapor_mu = vapor_mu)
        # `temperature = :energy` (default) is the retrieval `mc_state` returns, unchanged;
        # `:eos` is the model's own T (mc_temperature_eos).
        temperature in (:energy, :eos) || error("temperature must be :energy or :eos")
        temperature === :eos && (Tk = mc_temperature_eos(p, rho_d_, rho_v_))
        theta = Tk .* ((Scythe.p_0 .* 100.0) ./ p) .^ (Scythe.Rd / Scythe.Cpd)
        Tbar = Springsteel.reference_temperature(ref)
        pbar = Springsteel.ref_pressure(ref)[:, 1]
        theta0 = Tbar .* ((Scythe.p_0 .* 100.0) ./ pbar) .^ (Scythe.Rd / Scythe.Cpd)
        return reshape(theta .- repeat(theta0, ncols), kDim, ncols), ncols
    end

    # Physical-density sets (pd / sigma) store rho_v and use a Springsteel
    # reference; reconstruct θ = T·(p_0/p)^(Rd/Cpd) from the densities and (s or σ).
    if "rho_v" in names(df)
        rho_dbar = Springsteel.ref_rho_d(ref)[:, 1]
        rho_d = df.rho_d .+ repeat(rho_dbar, ncols)
        if "sigma" in names(df)
            sigmabar = rho_dbar .* Springsteel.ref_entropy(ref)[:, 1]
            s = (df.sigma .+ repeat(sigmabar, ncols)) ./ rho_d
        else
            s = df.s .+ repeat(Springsteel.ref_entropy(ref)[:, 1], ncols)
        end
        rvbar = Springsteel.ref_rho_v(ref)
        rho_vbar = rvbar === 0.0 ? zeros(kDim) : rvbar[:, 1]
        q_v = (df.rho_v .+ repeat(rho_vbar, ncols)) ./ rho_d
        θ(s_, rd_, qv_) = Scythe.temperature(s_, rd_, qv_) *
            (Scythe.p_0 / Scythe.pressure(s_, rd_, qv_))^(Scythe.Rd / Scythe.Cpd)
        theta = θ.(s, rho_d, q_v)
        theta0 = θ.(repeat(Springsteel.ref_entropy(ref)[:, 1], ncols),
                    repeat(rho_dbar, ncols), repeat(rho_vbar ./ rho_dbar, ncols))
        return reshape(theta .- theta0, kDim, ncols), ncols
    end

    sbar = repeat(ref.sbar[:, 1], ncols)
    xibar = repeat(ref.xibar[:, 1], ncols)
    mubar = repeat(ref.mubar[:, 1], ncols)
    # The PE rho_d stage carries linear rho_d'; reconstruct xi = ln(rho_d/rho_0)
    xi = "rho_d" in names(df) ?
        Scythe.log_dry_density.(df.rho_d .+ repeat(ref.rhobar[:, 1], ncols)) :
        df.xi .+ xibar
    theta = Scythe.potential_temperature.(df.s .+ sbar, xi, df.mu .+ mubar)
    theta0 = Scythe.potential_temperature.(sbar, xibar, mubar)
    theta_p = reshape(theta .- theta0, kDim, ncols)
    return theta_p, ncols
end

"""
    gauss_cell_weights(npts, ncells, length, mubar, quadrature) -> Vector

Physical Gauss-quadrature weights for a field sampled on `npts = ncells*mubar`
mish points (cell-by-cell Gauss nodes) spanning `length`. The dot product of
these weights with the mish values is the exact integral of the cubic-spline
representation — the same quadrature the model's Galerkin solver uses.
"""
function gauss_cell_weights(npts::Int, ncells::Int, length::Float64,
                            mubar::Int, quadrature::Symbol)
    @assert npts == ncells * mubar "mish count $npts ≠ ncells*mubar $(ncells*mubar)"
    DX = length / ncells
    _, qw = CubicBSpline._quadrature_rule(mubar, quadrature)
    return repeat(qw .* DX, outer = ncells)              # length npts
end

"""
    horizontal_cell_weights(gp, ncols) -> Vector{Float64}

The horizontal Gauss weights of the `ncols` mish columns: the i-direction rule (mubar_i
inferred from the column count) on the slice and the cylinders; on the 3-D Cartesian box (RRR)
the tensor rule `w_x(i) w_y(j)` in the RRR column order c = (i-1) jDim + j.
"""
function horizontal_cell_weights(gp, ncols::Int)
    if String(gp.geometry) == "RRR"
        Wx = gauss_cell_weights(gp.iDim, gp.num_cells, gp.iMax - gp.iMin, gp.mubar, gp.quadrature)
        Wy = gauss_cell_weights(gp.jDim, gp.num_cells_j, gp.jMax - gp.jMin, gp.mubar, gp.quadrature)
        ncols == gp.iDim * gp.jDim || error("horizontal_cell_weights: $(ncols) columns on a " *
                                            "$(gp.iDim) x $(gp.jDim) box")
        return vec([Wy[j] * Wx[i] for j in 1:gp.jDim, i in 1:gp.iDim])
    end
    if String(gp.geometry) == "RLR"
        # the cylinder: radial Gauss weight x r x the ring's Parseval weight 2π/N (N points on
        # the ring), so the horizontal integral is over the disc
        pts = Scythe.getGridpoints(Springsteel.createGrid(gp))
        r = pts[1:gp.kDim:end, 1]
        length(r) == ncols || error("horizontal_cell_weights: $(ncols) columns, the RLR grid has $(length(r))")
        Wr = gauss_cell_weights(gp.iDim, gp.num_cells, gp.iMax - gp.iMin, gp.mubar, gp.quadrature)
        rm = sort(unique(r))
        nring = Dict(x => count(==(x), r) for x in rm)
        ir = Dict(x => i for (i, x) in enumerate(rm))
        return [Wr[ir[x]] * x * 2π / nring[x] for x in r]
    end
    return gauss_cell_weights(ncols, gp.num_cells, gp.iMax - gp.iMin,
                              ncols ÷ gp.num_cells, gp.quadrature)
end

"""
    domain_integral(field, model) -> Float64

Integrate a `(kDim, ncols)` field over the 2-D domain: a vertical integral in z
for each column, then a horizontal integral across columns.

The mish points are Gauss quadrature nodes in **both** directions, so the
integral uses the **Gauss-weight quadrature on those nodes** directly — exact for
the model's spline representation and consistent with its Galerkin solver.
Refitting the data to a non-interpolating spline (`b_kDim = num_cells+3 < kDim/
ncols` coefficients) and integrating its antiderivative, as before, introduced a
shape-dependent ~0.5% error that oscillated with the field and masqueraded as a
mass/energy conservation drift; the Gauss-weight integral removes it (apparent
RiRk drift ~30× smaller). The RZ (Chebyshev) vertical integral is spectrally
exact and unchanged; both grids share the spline horizontal direction, so the
horizontal Gauss-weight integral tightens RZ as well.
"""
function domain_integral(field::AbstractMatrix, model)
    gp = model.grid_params
    # the B-spline verticals: the slice/cylinder (RiRk), the 3-D box (RRR), the RLR cylinder
    spline_vertical = String(gp.geometry) in ("RiRk", "RRR", "RLR")
    ncols = size(field, 2)
    colints = zeros(ncols)

    # Vertical integral per column
    if spline_vertical
        Wv = gauss_cell_weights(gp.kDim, gp.num_cells_k, gp.kMax - gp.kMin,
                                gp.mubar, gp.quadrature)
        for c in 1:ncols
            colints[c] = sum(Wv .* @view(field[:, c]))
        end
    else
        zcol = Chebyshev1D(ChebyshevParameters(
            zmin = gp.kMin, zmax = gp.kMax,
            zDim = gp.kDim, bDim = gp.b_kDim,
            BCB = Chebyshev.R0, BCT = Chebyshev.R0))
        for c in 1:ncols
            zcol.uMish .= field[:, c]
            Btransform!(zcol)
            Atransform!(zcol)
            colints[c] = IInttransform(zcol, 0.0)[end]
        end
    end

    # Horizontal integral across columns (spline-i for both RZ and RiRk): Gauss
    # weights on the i mish points (mubar_i inferred from the output column count); the
    # tensor x-y rule on the 3-D box.
    Wh = horizontal_cell_weights(gp, ncols)
    return sum(Wh .* colints)
end

"""
    domain_integral(field, model, col_mask) -> Float64

Column-masked variant for nested runs: only columns with `col_mask[c] == true`
contribute to the horizontal integral. Used to restrict a nest patch to its
NOMINAL region (its collar cells duplicate the child's territory and must be
excluded so abutting patches partition the domain exactly; collars occupy
whole cells, so a column mask loses no accuracy).
"""
function domain_integral(field::AbstractMatrix, model, col_mask::AbstractVector{Bool})
    gp = model.grid_params
    ncols = size(field, 2)
    length(col_mask) == ncols || error("col_mask length $(length(col_mask)) ≠ ncols $ncols")
    masked = field .* reshape(Float64.(col_mask), 1, ncols)
    return domain_integral(masked, model)
end

"""
    nominal_col_mask(model, xlo, xhi) -> Vector{Bool}

Column mask selecting the mish columns of `model`'s grid whose x lies in the
nominal region `[xlo, xhi]` (excluding this patch's collar cells).
"""
function nominal_col_mask(model, xlo::Float64, xhi::Float64)
    patch = Springsteel.createGrid(model.grid_params)
    pts = Scythe.getGridpoints(patch)
    kDim = model.grid_params.kDim
    x = kDim > 0 && String(model.grid_params.geometry) != "R" ?
        pts[1:kDim:end, 1] : vec(pts)
    return [xlo - 1e-9 <= xi <= xhi + 1e-9 for xi in x]
end

"""
    conservation_drift(model, ref; liquid_var=nothing) -> Dict

Percent drift of the domain-integrated total mass, total energy, and total
entropy between the initial and final output times (cf. Bryan & Fritsch 2002,
eqs. 28-29, who report ~1e-4 % drift for their benchmark).

The prognostic entropy is dry air + vapor only, so condensation acts as a
source/sink on it; the total entropy integrated here adds the condensate
entropy `q_l*Cl*log(T/T_0)` and should be conserved even in the moist case.
Set `liquid_vars` to the liquid water variable names (e.g. `["mu_l"]` for the
legacy BF02 set or `["mu_c", "mu_r"]` for the primitive equations); an empty
list treats the run as dry. The linear mu transform makes the sum of
transformed variables equal the transform of the summed mixing ratios.
"""
function conservation_drift(model, ref; liquid_vars::Vector{String}=String[])
    kDim = model.grid_params.kDim

    # Partial-density runs store moisture as the densities rho_v/rho_c/rho_r and use
    # a physical (CondensateReferenceState) reference accessed through the generic
    # Springsteel accessors rather than the legacy sbar/mubar/rhobar fields. The
    # sigma (entropy-density) set additionally stores slot 1 as sigma = rho_d*s.
    pd = Scythe.uses_physical_reference(model.equation_set)
    # The total-energy set (moist_compressible) integrates its extensive prognostics
    # directly: mass from rho_d and the derived rho_t = rho_d + rho_w (mc_water_anchor), and
    # energy from E_t itself, which IS the corrected total-energy diagnostic E_t = ρ_d e_i + ρ_t(ke + gz) of
    # reference/Scythe_moist_compressible.tex.
    mc = Scythe.uses_pressure_reference(model.equation_set)

    function integrals(tag)
        df = CSV.read(joinpath(model.output_dir, "$(tag)_physical.csv"), DataFrame)
        ncols = div(nrow(df), kDim)

        if mc
            Tk, p, rho_d, rho_v, rho_c, rho_t, rho_r = mc_state(df, ref, kDim, ncols;
                transform = Scythe.condensate_transform_mode(model.options),
                mu = get(model.physical_params, :condensate_mu, 1.0e-7),
                rain_transform = Scythe.rain_transform_mode(model.options),
                rain_mu = get(model.physical_params, :rain_mu, 1.0e-7),
                vapor_mu = Scythe.vapor_mu(model.physical_params))
            E_t = df.E_t .+ repeat(Springsteel.ref_total_energy(ref)[:, 1], ncols)
            # Clamp for the entropy diagnostic: in dry air the residual vapor sits at
            # 0 ± roundoff, and entropy() takes log(q_v).
            q_v = max.(rho_v, 0.0) ./ rho_d
            q_l = (max.(rho_c, 0.0) .+ rho_r) ./ rho_d
            water_mass = rho_t .- rho_d
            # Total entropy (informational; NOT conserved under finite-τ condensation —
            # the second-law production ∫ρ_d R_v ln(H) q̇_cond ≥ 0 makes it rise while
            # E_t stays flat; see the entropy budget subsection of the TeX).
            s = Scythe.entropy.(Tk, rho_d, q_v)
            total_entropy = rho_d .* (s .+ (q_l .* Scythe.Cl .* log.(Tk ./ Scythe.T_0)))
            # T_eos twin (the model's temperature since 2026-10-14); `entropy` above stays on
            # the energy retrieval so the existing column is unchanged.
            Te = mc_temperature_eos(p, rho_d, rho_v)
            total_entropy_teos = rho_d .* (Scythe.entropy.(Te, rho_d, q_v) .+
                                           (q_l .* Scythe.Cl .* log.(Te ./ Scythe.T_0)))
            return (dry_mass = domain_integral(reshape(rho_d, kDim, ncols), model),
                    entropy_teos = domain_integral(reshape(total_entropy_teos, kDim, ncols), model),
                    water_mass = domain_integral(reshape(water_mass, kDim, ncols), model),
                    mass = domain_integral(reshape(rho_t, kDim, ncols), model),
                    energy = domain_integral(reshape(E_t, kDim, ncols), model),
                    entropy = domain_integral(reshape(total_entropy, kDim, ncols), model))
        end

        if pd
            rho_d = df.rho_d .+ repeat(Springsteel.ref_rho_d(ref)[:, 1], ncols)
            # Recover specific entropy s: directly (s set) or from the entropy density
            # sigma = rho_d*s carried by the moist_compressible set (s = (sigma'+sigmabar)/rho_d).
            if "sigma" in names(df)
                sigmabar = Springsteel.ref_rho_d(ref)[:, 1] .* Springsteel.ref_entropy(ref)[:, 1]
                s = (df.sigma .+ repeat(sigmabar, ncols)) ./ rho_d
            else
                s = df.s .+ repeat(Springsteel.ref_entropy(ref)[:, 1], ncols)
            end
            rho_v = df.rho_v .+ repeat(Springsteel.ref_rho_v(ref)[:, 1], ncols)
            rcbar = Springsteel.ref_rho_c(ref)
            rho_cbar = rcbar === 0.0 ? zeros(kDim) : rcbar[:, 1]
            rho_c = df.rho_c .+ repeat(rho_cbar, ncols)
            rho_r = df.rho_r                         # rho_rbar = 0
            q_v = rho_v ./ rho_d
            q_l = (rho_c .+ rho_r) ./ rho_d
            Tk = Scythe.temperature.(s, rho_d, q_v)
            q_t = q_v .+ q_l
            ke = 0.5 .* (df.u .^ 2 .+ df.w .^ 2)
            # Water mass is the integral of the partial densities directly — the
            # quantity the pd formulation conserves exactly under spline smoothing.
            water_mass = rho_v .+ rho_c .+ rho_r
            dry_mass = rho_d
            mass = rho_d .+ water_mass
            energy = rho_d .* ((Scythe.Cvd .* Tk) .+ (q_v .* Scythe.Cvv .* Tk) .+
                               (q_l .* Scythe.Cl .* Tk) .+ (q_v .* L_const) .+
                               ((1.0 .+ q_t) .* ke) .+
                               ((1.0 .+ q_t) .* Scythe.gravity .* df.z))
            total_entropy = rho_d .* (s .+ (q_l .* Scythe.Cl .* log.(Tk ./ Scythe.T_0)))
            return (dry_mass = domain_integral(reshape(dry_mass, kDim, ncols), model),
                    water_mass = domain_integral(reshape(water_mass, kDim, ncols), model),
                    mass = domain_integral(reshape(mass, kDim, ncols), model),
                    energy = domain_integral(reshape(energy, kDim, ncols), model),
                    entropy = domain_integral(reshape(total_entropy, kDim, ncols), model))
        end

        sbar = repeat(ref.sbar[:, 1], ncols)
        mubar = repeat(ref.mubar[:, 1], ncols)
        s = df.s .+ sbar
        mu = df.mu .+ mubar
        # Recover total dry density from whichever control variable the run stored:
        # the linear "rho_d" (rho_d') or the log-density "xi".
        if "rho_d" in names(df)
            rho_d = df.rho_d .+ repeat(ref.rhobar[:, 1], ncols)
        else
            rho_d = Scythe.dry_density.(df.xi .+ repeat(ref.xibar[:, 1], ncols))
        end
        thermo = Scythe.thermodynamic_tuple_rhod.(s, rho_d, mu)
        q_v = [x[1] for x in thermo]
        Tk = [x[3] for x in thermo]
        q_l = zero(q_v)
        for lv in liquid_vars
            q_l = q_l .+ Scythe.inv_mu_transform.(df[!, lv])
        end
        q_t = q_v .+ q_l
        ke = 0.5 .* (df.u .^ 2 .+ df.w .^ 2)
        dry_mass = rho_d
        water_mass = rho_d .* q_t
        mass = rho_d .* (1.0 .+ q_t)
        energy = rho_d .* ((Scythe.Cvd .* Tk) .+ (q_v .* Scythe.Cvv .* Tk) .+
                           (q_l .* Scythe.Cl .* Tk) .- (Scythe.L_v.(Tk) .* q_l) .+
                           ((1.0 .+ q_t) .* ke) .+
                           ((1.0 .+ q_t) .* Scythe.gravity .* df.z))
        total_entropy = rho_d .* (s .+ (q_l .* Scythe.Cl .* log.(Tk ./ Scythe.T_0)))

        return (dry_mass = domain_integral(reshape(dry_mass, kDim, ncols), model),
                water_mass = domain_integral(reshape(water_mass, kDim, ncols), model),
                mass = domain_integral(reshape(mass, kDim, ncols), model),
                energy = domain_integral(reshape(energy, kDim, ncols), model),
                entropy = domain_integral(reshape(total_entropy, kDim, ncols), model))
    end

    init = integrals("0.0")
    final = integrals(string(round(model.integration_time; digits=2)))
    pct_change = Dict(
        "dry_mass_drift_pct" => 100.0 * (final.dry_mass - init.dry_mass) / abs(init.dry_mass),
        "mass_drift_pct" => 100.0 * (final.mass - init.mass) / abs(init.mass),
        "energy_drift_pct" => 100.0 * (final.energy - init.energy) / abs(init.energy),
        "entropy_drift_pct" => 100.0 * (final.entropy - init.entropy) / abs(init.entropy),
    )
    if mc
        pct_change["entropy_drift_pct_teos"] =
            100.0 * (final.entropy_teos - init.entropy_teos) / abs(init.entropy_teos)
    end
    # Check if any water mass exists before dividing by zero
    if abs(init.water_mass) > 0.0
        pct_change["water_mass_drift_pct"] = 100.0 * (final.water_mass - init.water_mass) / abs(init.water_mass)
    else
        pct_change["water_mass_drift_pct"] = 0.0
    end
    if mc
        sprod, n_neg_v = mc_entropy_production(model, ref)
        pct_change["entropy_prod_rate"] = sprod
        pct_change["entropy_prod_rate_teos"] = mc_entropy_production(model, ref; temperature = :eos)[1]
        # The companion the rate cannot be read without: `entropy_prod_rate` is now summed
        # only over rho_v > 0, so a run with many negative-vapor points reports a rate for a
        # shrinking fraction of the domain. See mc_entropy_production.
        pct_change["neg_rho_v_points"] = float(n_neg_v)
    end
    return pct_change
end

"""
    mc_entropy_production(model, ref) -> (rate, n_neg_rho_v)

Second-law diagnostic for the total-energy set: the domain-integrated
instantaneous entropy production rate ∫ρ_d R_v ln(H) q̇_cond dV [J/(K s)] at the
final output time, summed ONLY over the points where the vapor is positive and the
quantity therefore exists. Positive-definite for irreversible phase change
(supersaturated condensation or subsaturated evaporation); zero for a
saturation-adjustment scheme. The domain total entropy should rise at roughly this
rate while the total energy stays constant.

Also returns the number of points EXCLUDED (rho_v <= 0). Read the two together: a
falling rate that comes with a rising exclusion count is not an improvement in
irreversibility, it is a shrinking domain.
"""
function mc_entropy_production(model, ref; temperature::Symbol = :energy)
    kDim = model.grid_params.kDim
    tag = string(round(model.integration_time; digits=2))
    df = CSV.read(joinpath(model.output_dir, "$(tag)_physical.csv"), DataFrame)
    ncols = div(nrow(df), kDim)
    Tk, p, rho_d, rho_v, rho_c, rho_t, rho_r = mc_state(df, ref, kDim, ncols;
        transform = Scythe.condensate_transform_mode(model.options),
        mu = get(model.physical_params, :condensate_mu, 1.0e-7),
        rain_transform = Scythe.rain_transform_mode(model.options),
        rain_mu = get(model.physical_params, :rain_mu, 1.0e-7),
        vapor_mu = Scythe.vapor_mu(model.physical_params))
    temperature in (:energy, :eos) || error("temperature must be :energy or :eos")
    temperature === :eos && (Tk = mc_temperature_eos(p, rho_d, rho_v))
    rho_vs = Springsteel.Thermodynamics.rho_v_sat.(Tk, p ./ 100.0)
    q_v = rho_v ./ rho_d
    q_l = (max.(rho_c, 0.0) .+ rho_r) ./ rho_d
    Q_ssbar = Springsteel.ref_qss(ref)[:, 1]
    Q_ss = df.Q_ss .+ repeat(Q_ssbar, ncols)
    H = max.(rho_v, 1.0e-12) ./ rho_vs
    Q_s = Scythe.Q_s_energy.(Tk, p, rho_d, q_v, q_l)
    Qdot = Scythe.qss_condensation_rate.(Q_ss, rho_v, max.(rho_c, 0.0), rho_d,
                                         Tk, p ./ 100.0, Q_s, model.ts)
    sprod = Scythe.Rv .* log.(H) .* Qdot
    # RESTRICT TO THE POINTS WHERE THE QUANTITY EXISTS. `ln(H)` is undefined for rho_v <= 0,
    # and the `max(rho_v, 1e-12)` above turns each such point into ln(1e-12/rho_vs) ~ -30 --
    # a large, entirely artificial contribution. Measured 2026-07-30 on the o01 quick runs:
    # the clamped points supply 0 % of the total on the healthy configurations but 31 % under
    # POSITIVITY=ck, 63 % under POSITIVITY=1, and 94-95 % on the NOPRECIP storm. Reporting
    # the unrestricted sum made a run's entropy production track its NEGATIVE-VAPOR COUNT
    # rather than its irreversibility, and two conclusions were drawn from it before the
    # artifact was found (the corrected factors are in
    # reference/FINDINGS_CONDENSATE_STAGE1.md §4).
    #
    # The excluded points are not a physical loss: no phase change there has a defined
    # entropy production. Their COUNT is the diagnostic that matters, and it is reported
    # separately as `neg_rho_v_points`.
    ok = rho_v .> 0.0
    sprod[.!ok] .= 0.0
    return domain_integral(reshape(sprod, kDim, ncols), model), count(.!ok)
end

"""
    front_location(r, row; threshold=-1.0)

Locate a density current front: the largest radius where `row` crosses
`threshold`, linearly interpolated. `r` and `row` are values along one height
level, ordered by increasing r. Returns NaN if the threshold is never reached.
"""
function front_location(r::AbstractVector, row::AbstractVector; threshold=-1.0)
    front = NaN
    for i in 1:(length(r) - 1)
        below = row[i] <= threshold
        above = row[i+1] > threshold
        if below && above
            frac = (threshold - row[i]) / (row[i+1] - row[i])
            front = r[i] + frac * (r[i+1] - r[i])
        end
    end
    # Threshold reached at the last point: front is at or beyond the boundary
    if isnan(front) && !isempty(row) && row[end] <= threshold
        front = r[end]
    end
    return front
end
