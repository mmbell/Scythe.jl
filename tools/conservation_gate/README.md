# Conservation gate

One small model case per geometry, one table of conservation residuals. Run it before a long
cluster launch; it takes minutes, not hours.

```
julia --project=<env> tools/conservation_gate/run_gate.jl --out <fresh dir>
      [--members xz_rirk_ice,rlr_bubble] [--threads 2] [--list] [--strict]
      [--post-only] [--simulations <dir>] [--project <env>]
```

- `--out` is a fresh output root; each member runs in `<out>/<member>/` (a copy of the case's
  `run.jl` and config, run as `run.jl --set ...`). The gate refuses a member directory that
  already holds a run; model output is never overwritten or deleted.
- `--threads` is the Julia thread count of a member (default 2): the single worker's threads,
  or split between a nest's one-worker-per-patch workers. No resource settings live in the
  case configs. The same command works on a workstation and on a SLURM node (run
  it inside an allocation; it starts local workers only, so one node suffices).
  `--project` and `--simulations` default to the checkout the script lives in.
- Exit status: 0 when every member ran and everything is finite; 1 when a member failed to
  run or produced a non-finite value; with `--strict`, 3 when only a PROVISIONAL threshold is
  exceeded.

## What each column reads

Every conservation number is the model's own DOMAIN census (src/energy_budget.jl): the
`Scythe: domain census` line in the log and its time series `census_domain.nc`, read with
`Scythe.read_census` (over `seg_01/nest1..n` for a nest, which sums the patches' nominal
regions to the whole domain). The gate does no quadrature of its own and writes no CSV.

| column | source | definition |
|---|---|---|
| `window_s` | `census_domain.nc` | the time the census covers: a row at every output time and one at the run's end (the final state is recorded after the last step), so each member runs its nominal duration and the window is `[0, duration]`. Until 2026-12-16 the last output interval had no row and members ran one interval longer to cover the same window |
| `dry_mass` | `census_domain.nc`: `rho_d_budget`, `rho_d_int` | sum over the report intervals of the change of int rho_d (no source exists) / final int rho_d |
| `water_bud` | single patch: the domain census line in `scythe_out.log`; nest: `rho_w_budget`, `rho_w_int` of `census_domain.nc` summed over the nests (each patch's line covers its own nominal region only) | \|sum over intervals of (change of the domain water anchor - surface source: moisture flux and sedimentation through the ground)\| / final domain water. On a single patch the gate checks the NetCDF rows give the same number |
| `energy` | `census_domain.nc`: `E_budget`, `E_int` | sum over intervals of the budget residual, change of int(E_t + alpha_e TKE) minus every booked source (surface sensible and moisture energy, drag work where booked, BL, radiation, sponge, friction, precipitation energy, vertical diffusion) / final int E. A residual on every geometry |
| `min_rho_*` | comprehensive NetCDF (regular grid, every patch), minimum over all snapshots | signed vapor, cloud, rain and total ice density, kg m-3 |
| `rain` | NetCDF `precip_rate` | whether any snapshot has a positive surface precipitation rate |
| `trans` | the run log | `dg` when the DG condensate transport ran (every member at the shipped defaults: single patches and nests, RLR included), `spline` for the spline water |

Below the table the gate prints, per member, the worst single interval of each budget, the
window sums per unit area (dry mass kg/m2, energy residual and booked sources J/m2), the number
of census records and, on a single patch, the agreement of the log line with the NetCDF rows.

On a nest the whole-domain budgets contain the nest's own non-conservation (the parent's refit
over the collar, the child's pinned border trio): `numerics.nest_mass_refit` and
`numerics.nest_border_relax` change them; the gate runs the shipped defaults (both off). Since the
condensate nest register (src/water_transport_nest.jl) the DG condensate crosses the interfaces
conservatively (its own books close to rounding, per step and per patch, in the FV census line);
the water budget left on a nest is the SPLINE VAPOR's share of that exchange (measured: the tiny
nests give the same water residual with condensation and precipitation off).

## Measured (2026-12-14, 2 threads per member, shared laptop under load, one run per member)

| member | grid / census window | wall | rain at sfc | dry mass | water budget | energy residual |
|---|---|---|---|---|---|---|
| xz_rirk_ice | 150 km x 25 km, 25x50, ts 1 s, 0-3600 s | 250 s | yes | +3.2e-16 | 7.6e-13 | -1.8e-15 |
| axisym | 48 km, 8x50, ts 1 s, 0-1800 s | 167 s | yes | +4.2e-10 | 1.4e-8 | +2.0e-10 |
| axisym_nest | 0-48-96 km, 8+4 cells x 50, ts 1 s, 0-1800 s | 265 s | yes | +1.4e-5 | 4.3e-4 | -6.0e-6 |
| axisym_nest (DG through the condensate nest register, the new `auto`) | same | 300 s | yes | +5.6e-6 | 9.2e-5 | -8.2e-6 |
| rrr_box | 60 km, 8x8x40, ts 1 s, 0-600 s | 290 s | no | +4.3e-16 | 4.2e-15 | -6.1e-17 |
| rlr_bubble | 48 km, 8x40, ts 1 s, 0-600 s (measured on the spline water, the RLR default then) | 424 s | no | +1.2e-10 | 2.8e-9 | +1.6e-11 |
| rlr_bubble (DG, the default since 2026-12-22; measured that day with one worker of 2 threads, the segment's wall time) | same | 325 s | no | +1.2e-10 | 2.8e-9 | +1.6e-11 |
| rlr_nest | 0-48-96 km, 8+4 cells x 40, ts 1 s, 0-300 s (measured on the spline water, the RLR default then) | 757 s | no | -3.0e-6 | 1.7e-4 | +2.4e-7 |

Wall times include a cold JIT compile of about two to three minutes per member and the extra
output interval the members then ran (no longer run since the census records the run's end). The single-patch dry-mass figures equal the first version's CSV quadrature
(axisym +4.2e-10 both ways); the x-z energy column was the benchmark's +1.3e-4 (its
precipitation-energy trapezoid), it is now the census residual at rounding. The two nests are
four to five orders above their single-patch members: that is the nest's own
non-conservation at the shipped defaults (no mass-constrained refit), not the census. The
rows marked spline water, and the first `axisym_nest` row, were measured when that was the
default there; every member now resolves to the DG condensate.

## Thresholds

All thresholds are in the `THRESHOLDS` table at the top of `run_gate.jl` and are PROVISIONAL
(`axisym_nest` re-set on 2026-12-14 from its DG run through the register, dry mass and water at
>= 30x, energy kept)
(set from the measurements above with the rule the first version used: dry mass and water at
>= 30x, energy at 3-5x, a rounding floor where the value is at rounding; the
author sets the final ones).

## Members (data: `MEMBERS` in run_gate.jl)

`--list` prints them. A member is a named tuple (case, config, `--set` overrides, duration,
output interval, number of patches, geometry tag). A nest (`patches = n`) runs one worker per
patch with the member's threads split between them, and the gate reads its census over
`seg_01/nest1..n`.

`rlr_nest` is the shipped `rlr_smoke` case with only the grid made a 2-patch nest; it runs at
the shipped defaults (nest_mass_refit does not exist on RLR). The shipped 3-nest RLR TC
(`tc_axisym/examples/rlr.toml`) is not a member: 3+ patch chains on Fourier-azimuth grids
need a Springsteel payload fix that is not released.
