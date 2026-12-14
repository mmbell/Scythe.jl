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
- `--threads` is the Julia thread count of the model worker (default 2). No resource settings
  live in the case configs. The same command works on a workstation and on a SLURM node (run
  it inside an allocation; it starts one local worker per member, so one node suffices).
  `--project` and `--simulations` default to the checkout the script lives in, which must be
  a Scythe checkout (the gate uses `benchmarks/common/`).
- Exit status: 0 when every member ran and everything is finite; 1 when a member failed to
  run or produced a non-finite value; with `--strict`, 3 when only a PROVISIONAL threshold is
  exceeded.

## What each column reads

| column | source | definition |
|---|---|---|
| `dry_mass` | CSV output at first and last time, `mc_state` + `domain_integral` (benchmarks/common/diagnostics.jl) | (M1 - M0) / M0 of the integral of rho_d; r-weighted on the axisymmetric member |
| `water_bud` | the model's energy census line in `scythe_out.log` | sum over output intervals of (change of the domain water anchor, minus the surface source: moisture flux and sedimentation through the ground) / final water. The first census report only sets the baseline, so the first output interval is not covered |
| `energy` | x-z: `owb_diagnostics` (benchmarks/ocean_warm_bubble.jl); other geometries: same integral as dry mass of E_t | x-z: energy drift minus the surface sensible, latent, drag-work and precipitation-energy input (a budget residual, `r`); others: the drift (`d`), which still contains the real surface input |
| `min_rho_*` | comprehensive NetCDF (regular grid), minimum over all snapshots | signed vapor, cloud, rain and total ice density, kg m-3 |
| `rain` | NetCDF `precip_rate` | whether any snapshot has a positive surface precipitation rate |
| `trans` | the run log | `dg` when the DG condensate transport ran, `spline` for the spline-water fallback |

The model writes no dry-mass or total-energy census (its census carries water, the energy
and water-partition residuals R and X, and the refit rows); dry mass and energy therefore use
the repo's own benchmark quadrature. That quadrature weights an axisymmetric RiRk cylinder as
a Cartesian slice, so the gate multiplies by r there.

## What the model's own log reports, per geometry

- Every moist-compressible geometry prints the `Scythe: energy census` line (energy_budget.jl
  `energy_census_trace`) with the water-anchor rows `int rho_w`, `budget`, `src`. Its weights
  are the tile's own (cylinder r weight, the RLR ring Parseval weight, the box's y weight),
  and it is the only conservation budget the model reports for all four geometries. The gate
  checks its quadrature against that number: the gate's mean of rho_t - rho_d at the census
  time agrees with the census `int rho_w` to 1e-5 .. 6e-5 on all four members (the census
  prints 4 significant digits), including the r-weighted axisymmetric cylinder, the RLR disc
  and the RRR box.
- The rest of that line (refit dR/dt, Stage L, X gap, vapor and TKE lobes) and
  `options[:energy_budget]` (R = E_t - E_implied per operator, `energy_budget.csv`) are
  residuals of the energy / water-partition bookkeeping, not total-energy conservation, so
  the gate does not use them.
- The `FV water` census line (water_transport_model.jl) is printed for DG members; with the
  vapor a spline slot (the default `dg_condensate`) it says `budget N/A`. Its `surface water`
  is already inside the energy census `src`.
- Nothing in the log gives dry mass or total energy: those two columns are the gate's own
  (labelled by the `d`/`r` prefix and this section).
- GAP: axisym, RRR and RLR have no closing total-energy budget. The only surface-energy
  source code is the x-z benchmark's. Their `energy` column is the drift of the integral of
  E_t, which still contains the real surface fluxes, so it is bounded by physics, not by a
  rounding-level residual.

## Measured (2026-12-13, 2 threads, shared laptop under load, one run per member)

| member | grid / duration | wall | rain at sfc | dry mass | water budget | energy |
|---|---|---|---|---|---|---|
| xz_rirk_ice | 150 km x 25 km, 25x50, ts 1 s, 3600 s | 324 s | yes (1.37 mm) | -1.6e-16 | 4.5e-13 | r +1.28e-4 |
| axisym | 48 km, 8x50, ts 1 s, 1800 s | 234 s | yes | +4.2e-10 | 7.0e-9 | d +8.4e-5 |
| rrr_box | 60 km, 8x8x40, ts 1 s, 600 s | 376 s | no | -4.3e-16 | 6.7e-15 | d +6.1e-6 |
| rlr_bubble | 48 km, 8x40, ts 1 s, 600 s (spline water) | 539 s | no | +1.2e-10 | 1.1e-9 | d +6.4e-6 |

Wall times include a cold JIT compile of about two to three minutes per member.

## Thresholds

All thresholds are in the `THRESHOLDS` table at the top of `run_gate.jl` and are PROVISIONAL
(set from the measurements above: dry mass and water at >= 30x, energy at 3-5x, a rounding floor where the value is at rounding; the author sets the final ones).

## Members (data: `MEMBERS` in run_gate.jl)

`--list` prints them. A member is a named tuple (case, config, `--set` overrides, extra
`run.jl` flags, geometry tag). To add the nested axisymmetric and nested RLR members append
two entries with `launch = ["--workers-per-patch", "1,1"]`-style flags, a multi-patch grid
in `sets`, and a `THRESHOLDS` row; the nested members additionally need the post-processing
to read `nest{i}/` snapshots (not done here: the water and mass integrals above read the
root patch only).
