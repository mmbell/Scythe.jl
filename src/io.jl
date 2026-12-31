#Functions for I/O

"""
    write_output(grid::AbstractGrid, model::ModelParameters, t::Float64;
                 ctx = nothing, workerids::Vector{Int64} = Int64[])

Write the current grid state to the output directory specified in `model.output_dir`,
using a time-stamped filename stem (`round(t; digits=2)`).

The set of ANALYSIS formats is selected by `model.options[:output_formats]`, a
list of symbols (default `[:netcdf]`). Each listed format writes its own file(s),
all sharing the time stem:

| Symbol        | Writer                          | Files                                              |
|:------------- |:------------------------------- |:-------------------------------------------------- |
| `:netcdf`     | [`write_netcdf_comprehensive`](@ref) | `<t>.nc` — ONE comprehensive file: primes, totals, hydrometeors, derived thermodynamics, radar/precipitation products, column integrals and the reference profiles |
| `:csv`        | `write_grid`                    | `<t>_spectral.csv`, `<t>_physical.csv`, `<t>_gridded.csv` |
| `:netcdf_raw` | Springsteel `write_netcdf`      | `<t>_raw.nc` — the legacy prognostic-slot-only gridded file |

`:netcdf` writes the comprehensive file only for the runs it is defined for: a
pressure-reference (`moist_compressible`) equation set on a 2-D k-active grid, with a
reference state to add back ([`comprehensive_netcdf_eligible`](@ref)). Every other run —
the legacy equation sets, the 3-D moist-compressible grids — gets
[`write_netcdf_prognostic`](@ref) under the same `<t>.nc` name, which is Springsteel's
prognostic layout with real coordinate units and a `scythe_file_kind` marker. A reader can
always tell which it has from that global attribute.

For `:netcdf_raw`, `model.options[:netcdf_derivatives]::Bool` (default `false`) controls
whether derivative slots are written alongside the field values. It does NOT apply to
`:netcdf`: the comprehensive file's variables are derived products, which have no spline
derivative slots.

With an FV/DG `options[:water_transport]` the condensate in `:netcdf` is the conservative cell
mean of the transport's sub-cells ([`fvw_regular_overwrite!`](@ref)); `options[:netcdf_subcells]`
adds the sub-cells themselves. `<t>_physical.csv` holds every sub-cell (the mish values), but
`<t>_gridded.csv` and `:netcdf_raw` evaluate the SPLINES on the regular grid, and an FV slot's
spline is only a fitted copy of the water (it can be negative): do not take water from those two.

JLD2 is NOT an analysis format: it is the restart/checkpoint format, written by
[`write_restart`](@ref) at `model.restart_interval`, not here. Passing
`:jld2` in `:output_formats` errors and points at `restart_interval` — set
`restart_interval = output_interval` to checkpoint every analysis step.

!!! note "CSV is opt-in; benchmarks pin it"
    The ICs reader (`read_physical_grid`), the regression references, and the benchmark
    harnesses all parse `<t>_physical.csv` / `<t>_spectral.csv`, so every benchmark under
    `benchmarks/` pins `:output_formats => [:csv]` explicitly rather than relying on the
    default. A NEW run that must feed one of those consumers has to list `:csv` itself;
    the default no longer does it for you.

# Arguments
- `grid::AbstractGrid`: the Springsteel grid containing the current model state.
- `model::ModelParameters`: model configuration providing the output directory
  and (via `options`) the output format selection.
- `t::Float64`: current simulation time [s], used to label the output file.

# Keywords
- `ctx`: the [`NetCDFOutputContext`](@ref) built once per patch by the driver. `nothing`
  (the default) builds one HERE, which costs a reference-state construction per call — fine
  for a test or a REPL call, wrong for a run, which is why `run_model`, `model_loop`,
  `finalize_model` and `run_nested_patch` all thread one through.
- `workerids`: the workers holding this patch's tiles. `:netcdf` asks each of them for its
  held physics diagnostics ([`gather_physics`](@ref)) and writes the assembled BL /
  radiation / surface groups into the comprehensive file. Empty (the default) writes the
  file with no physics groups, which is what an in-process caller gets.
"""
function write_output(grid::AbstractGrid, model::ModelParameters, t::Float64;
                      ctx = nothing, workerids::Vector{Int64} = Int64[])

    validate_output_options(model)

    tag = string(round(t; digits=2))
    isdir(model.output_dir) || mkpath(model.output_dir)

    formats = get(model.options, :output_formats, [:netcdf])
    include_derivs = get(model.options, :netcdf_derivatives, false)::Bool

    for fmt in formats
        if fmt === :csv
            cec_with_total(grid, model) do
                write_grid(grid, model.output_dir, tag)
            end
        elseif fmt === :netcdf
            # Lazy context so an in-process caller (test, REPL) needs no setup. The drivers
            # pass one in; see the docstring.
            ctx === nothing && (ctx = netcdf_output_context(grid, model))
            path = joinpath(model.output_dir, "$(tag).nc")
            if ctx.active
                # The physics groups (BL, radiation, surface) live on the WORKERS, on
                # each tile's own mish. Ask for them HERE, at the output cadence and
                # nowhere else, and stitch the tiles back together
                # (src/netcdf_output.jl). An in-process caller with no workers (a test,
                # the REPL) passes none and gets a file with no physics groups.
                # (Not on a 3-D grid: the writer does not lay the groups out there yet.)
                physics = (isempty(workerids) || _comprehensive_3d_names(grid) !== nothing) ?
                          nothing : assemble_physics(gather_physics(workerids))
                write_netcdf_comprehensive(path, grid, model, t, ctx, physics)
            else
                cec_with_total(grid, model) do
                    write_netcdf_prognostic(path, grid, model, t)
                end
            end
        elseif fmt === :netcdf_raw
            cec_with_total(grid, model) do
                write_netcdf(joinpath(model.output_dir, "$(tag)_raw.nc"), grid;
                             include_derivatives = include_derivs, time = t)
            end
        elseif fmt === :jld2
            error("`:jld2` is not an analysis output format — it is the restart " *
                  "format, written at model.restart_interval by write_restart. " *
                  "Set restart_interval (e.g. = output_interval) instead of listing " *
                  ":jld2 in options[:output_formats].")
        else
            error("Unknown output format $(fmt) in options[:output_formats]; " *
                  "supported: :csv, :netcdf, :netcdf_raw")
        end
    end

    # The per-operator energy budget (options[:energy_budget], src/energy_budget.jl): the
    # workers' accumulators since the last output time, gathered and reset HERE, at the
    # output cadence and nowhere else, and appended to `energy_budget.csv` beside the
    # analysis files. Independent of the format list. An in-process caller with no workers
    # writes nothing (it can call `energy_budget_snapshot!`/`energy_budget_rows` itself).
    # The DOMAIN census (water, dry mass, total energy): the tiles' records gathered and
    # combined here, one line per report and `census_domain.nc` (src/energy_budget.jl).
    uses_pressure_reference(model.equation_set) && census_domain_report!(model, workerids)

    if energy_budget_on(model.options) && !isempty(workerids)
        write_energy_budget(model.output_dir, t,
                            energy_budget_rows(gather_energy_budget(workerids)))
    end

    return nothing
end

"""
    checkpoint_path(dir::AbstractString, t::Real) -> String

Path of the restart checkpoint for model time `t` [s] in `dir`:
`joinpath(dir, string(round(t; digits = 2)) * ".jld2")`, e.g. `3600.0.jld2`.
This is the single naming rule shared by [`write_restart`](@ref) and every
reader (segment chaining, restart discovery), so the two cannot drift.
"""
checkpoint_path(dir::AbstractString, t::Real) =
    joinpath(dir, string(round(t; digits = 2)) * ".jld2")

"The physical array above which a checkpoint stores it uncompressed [bytes]."
const CHECKPOINT_COMPRESS_MAX = 2^30

"""
    _save_checkpoint_grid(path, grid; compress_max = CHECKPOINT_COMPRESS_MAX)

Springsteel's `save_grid(path, grid)`, the same datasets, except that a physical array larger
than `compress_max` is written uncompressed: `save_grid` deflates it in one piece on one thread,
which on the 3-D box (tens of GB) takes a quarter of an hour per checkpoint and a second copy of
the array in memory. `load_grid` reads either.
"""
function _save_checkpoint_grid(path::String, grid::AbstractGrid; compress_max::Int = CHECKPOINT_COMPRESS_MAX)
    sizeof(grid.physical) <= compress_max && return save_grid(path, grid)
    JLD2.jldopen(path, "w"; compress = true) do f
        f["format_version"] = "1.1"
        f["params"]         = grid.params
        f["spectral"]       = grid.spectral
        write(f, "physical", grid.physical; compress = false)
    end
    return nothing
end

"""
    write_restart(grid::AbstractGrid, model::ModelParameters, t::Float64)

Write a restart checkpoint of `grid` to `model.output_dir/<t>.jld2` (named by
[`checkpoint_path`](@ref)) via Springsteel's
[`save_grid`](@ref) (params + spectral + physical, reloaded exactly
by `load_grid`). Called at `model.restart_interval` and once more at the end of
the run; a run with `restart_interval == 0` writes no checkpoints.

A `.jld2` checkpoint is a valid `initial_conditions` for a later run: the loader
([`load_initial_conditions!`](@ref)) copies the archived spectral coefficients
directly. The grid alone restarts WARM: the integrator's tendency histories, the step
counter, the held physics and the wall data live in the per-tile `ModelTile`s and on
the master. A single-patch run therefore also writes `<t>_state.jld2` beside each
checkpoint ([`write_restart_state`](@ref), src/restart_state.jl, from `model_loop`), and a
restart that finds it (same tiling and time step) is BIT FOR BIT the uninterrupted run. A
checkpoint without it (older runs, nested runs) restarts warm as before — step 1, Euler
start-up, a ~0.1-0.3% transient that decays — with a log line saying so. (Stochastic
shallow-water runs additionally resume with a fresh noise stream — the per-tile RNG
re-seeds at init; the moist-compressible sets draw no random numbers after the initial
condition.)
"""
function write_restart(grid::AbstractGrid, model::ModelParameters, t::Float64)
    isdir(model.output_dir) || mkpath(model.output_dir)
    path = checkpoint_path(model.output_dir, t)
    _save_checkpoint_grid(path, grid)
    # a nest patch's mass-constrained refit mode (`nest_mass_refit_restart_note` reads it at
    # the next restart); nothing where the options do not carry the key (every single-patch run
    # built from a config or the library defaults), so those checkpoints are unchanged
    nest_mass_refit_record!(path, model.options)
    # likewise the relaxed child border's weight (only where the options carry the key, a > 0)
    nest_border_relax_record!(path, model.options)
    # and the nest vapor constraint (only where the options carry the key, i.e. when on)
    nest_water_refit_record!(path, model.options)
    # and the conservative interface bookings' mode (only where the options carry the key; the
    # bookings in transit of a live nest patch writing here are recorded with it, `NEST_BOOKS_LIVE`)
    nest_interface_bookings_record!(path, model.options, model.output_dir)
    # and the vapor slot's refit (only where the options carry the key)
    vapor_refit_record!(path, model.options)
    # and the constants the E_t slot is less the condensate energy by (only with the carriage on:
    # a checkpoint without the key holds the total energy)
    cec_record!(path, model)
    fallout_record!(path, model)
    # and the sponge's target wind profile (only with options[:sponge_wind_target] = :initial)
    sponge_wind_record!(path, model)
    # and the lateral zone's target state (only with options[:lateral_zone])
    lateral_zone_record!(path, model)
    return nothing
end

"""
    netcdf_attr_value(v) -> v′

The value to hand NCDatasets for a global attribute. NCDatasets writes every Int64 attribute
as NC_INT (Int32) for NetCDF portability and throws `InexactError` past 2^31 — which is how a
16-hour RCE segment died on a MYNN census counter of 2.27e9. The cumulative counters are
Float64 at their source (`MYNN_COUNTER_ATTRS`, `RADIATION_COUNTER_ATTRS`); this is the safety
net for any other integer attribute: an Int64 outside the Int32 range becomes a Float64
(exact to 2^53) instead of an error. Everything else passes through unchanged.
"""
netcdf_attr_value(v) = v
netcdf_attr_value(v::Bool) = v
netcdf_attr_value(v::Integer) =
    (typemin(Int32) <= v <= typemax(Int32)) ? v : Float64(v)
