# Axisymmetric tropical cyclone (`tc_axisym`)

A 3-nest axisymmetric (radius-height, RiRk B-spline) tropical cyclone on an f-plane at
15 N over a 29.5 C ocean: a Rotunno & Emanuel (1987) eq. (37) vortex, gradient-wind and
hydrostatically balanced on the model's own grid, with a moistened inner core, spun up by
surface fluxes under the full production physics — ISHMAEL ice with two-moment rain,
MYNN level-2.5 boundary layer (`scythe` fidelity, EDMF off), Monin-Obukhov surface layer
with Komori drag, diurnal all-sky RRTMGP radiation, horizontal Smagorinsky mixing, the
DK83 sponge, and the state-dependent vertical semi-implicit solver.

| file | what |
|---|---|
| `scythe_config.toml` | the case: coarse grid (10/20/40 km radial x 500 m vertical, nests at 150/450/1050 km, 25 km lid), ts 0.5 s, 5 days in 1-day segments. The case definition is spelled out in full with the physical reasons for each value; physics is delta-only |
| `examples/fine.toml` | example alternate grid: the original fine grid, 3/6/12 km radial x 300 m vertical, ts 0.25 s (structure runs; ~1x real time) |
| `examples/rlr.toml` | example alternate grid: the 3-D cylindrical RLR geometry on the coarse grid (nests at 160/480/1120 km: RLR needs each junction a whole number of parent cells from the origin) |
| `examples/fine_bookings.toml` | a COMPLETE config (not sections to paste): this case with 75 / 50 / 45 radial cells (3/6/12 km, nests to 225/525/1065 km, vertical unchanged at 500 m), ts 0.5 s, and the conservative nest coupling (`nest_border_relax = 0.9`, `nest_interface_bookings = "conservative"`); run it with `--config`, or `TC_CONFIG=examples/fine_bookings.toml` for the sbatch scripts. See "Fine grid with the conservative nest bookings" below |
| `examples/rlr_bookings.toml` | a COMPLETE config: `examples/rlr.toml`'s 3-D cylindrical grid with the conservative nest coupling (`nest_border_relax = 0.9`, `nest_interface_bookings = "conservative"`), the RLR counterpart of `fine_bookings.toml`; run it with `--config` or `TC_CONFIG`. See "The 3-D cylindrical TC with the same nest coupling" below |
| `examples/single_patch.toml` | example alternate grid: ONE patch, 35 radial cells of 30 km to 1050 km x 50 vertical cells of 500 m, ts 0.5 s (no nest: run with `--workers-per-patch 1`, or 2 workers on the patch) |
| `run.jl` | launcher (`using Scythe` + the launcher call; runs from any directory) |
| `scythe_tc.sbatch` | SLURM, one 20-core node; workers per patch from `TC_WORKERS_PER_PATCH` (default `1,1,1`: 3 workers x 6 threads) |
| `scythe_tc_multinode.sbatch` | SLURM, node per patch (3 nodes), 18 threads per worker |
| `tc_movie.jl`, `tc_bl_assess.jl`, `tc_postprocess.jl`, `tc_run_io.jl` | output readers (below) |

The full configuration reference (every key, default and allowed value) is
[`../README.md`](../README.md).

## Running

`run.jl` is `using Scythe` plus the launcher call, so it runs from any directory under any
Julia environment where Scythe is installed (`<env>`; the Scythe checkout itself works).
Radiation is on, and RRTMGP is part of Scythe: no special environment. The nest needs one
worker group per patch: `--workers-per-patch 1,1,1` (the RLR example is the same three
patches).

A run is ONE config file. `examples/fine.toml` and `examples/rlr.toml` are NOT command-line
overlays: to run one, copy the case (`scythe_config.toml` + `run.jl`) to a directory, paste
the example's sections over the matching keys of that `scythe_config.toml`, and run the
copy. Every physics change below is likewise an edit of the copy, so the resolved
`scythe_config.toml` written into the run root is the whole record. `--set` is for run
control only (`output.dir`, `run.integration_time`, `--resume`), and is recorded in the
resolved config's header.

### Laptop

From the repository root (`R` is the case directory; any copied directory works the same):

```
R=simulations/tc_axisym
# the production 5-day run, into simulations/tc_axisym/output (gitignored)
julia --project=. $R/run.jl --workers-per-patch 1,1,1 --worker-threads 4

# a named 24 h run
julia --project=. $R/run.jl --workers-per-patch 1,1,1 --worker-threads 4 \
      --set run.integration_time=86400 --set output.dir=$R/output/tc_ice_24h

# continue it after a failure or a kill (runs every segment not recorded `done`)
julia --project=. $R/run.jl --workers-per-patch 1,1,1 --worker-threads 4 \
      --resume --set output.dir=$R/output/tc_ice_24h

# extend it to 48 h (only run.integration_time may change on --resume)
julia --project=. $R/run.jl --workers-per-patch 1,1,1 --worker-threads 4 \
      --resume --set output.dir=$R/output/tc_ice_24h --set run.integration_time=172800

# an arm: its own copy of the case, edited, run where it lives
mkdir -p ~/runs/tc_fine && cp $R/scythe_config.toml $R/run.jl ~/runs/tc_fine
#   ... paste examples/fine.toml's [grid] and [timestep] into ~/runs/tc_fine/scythe_config.toml
cd ~/runs/tc_fine && julia --project=<env> run.jl --workers-per-patch 1,1,1 --worker-threads 4
```

A fresh start refuses a tree that already holds a run. Model output is experimental data:
`mv` an old tree aside, never delete it. Run one heavy job at a time on a laptop.

Laptop cost (coarse, 3 workers x 2 threads, 2026-09-25, this configuration): ~6 min wall
per 10 simulated minutes, i.e. ~36x slower than real time on a shared machine; the 5-day
run is a cluster job.

### Cluster

```
sbatch simulations/tc_axisym/scythe_tc.sbatch                       # 5 days, coarse, 1 node
sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch             # 5 days, node per patch
sbatch simulations/tc_axisym/scythe_tc.sbatch --config /path/to/arm/scythe_config.toml \
       --set run.integration_time=86400                             # 1 day, an edited copy
sbatch simulations/tc_axisym/scythe_tc.sbatch --resume \
       --set output.dir=$PWD/simulations/tc_axisym/output/tc_12345   # continue job 12345's tree
```

The scripts run `julia --project=${SCYTHE_PROJECT:-$SCYTHE} $SCYTHE/simulations/tc_axisym/run.jl
--config $SCYTHE/simulations/tc_axisym/scythe_config.toml ...`; `SCYTHE` (from `SCYTHE_DIR`)
is the checkout, `SCYTHE_PROJECT` any environment where Scythe is installed. A later
`--config` in the arguments (an arm's own edited copy) replaces the case file. Each fresh
job writes `simulations/tc_axisym/output/tc_<jobid>` (`tc_mn_<jobid>` for the multinode
shape) unless `--set output.dir=...` names a tree. `run_simulation`'s preflight
(Springsteel version, the config validates, RRTMGP lookup tables present) runs before
anything is written -- run `julia --project=<env> tools/rrtmgp_prewarm.jl` once on a login
node; compute nodes have no network. All output is tee'd to `<run root>/job_stdout.log`
after a provenance header. Before a 5-day multinode run, measure a 1 h job against the
single-node shape: at 15 x 50 cells per coarse patch the cross-node exchange may not
amortize.

`scythe_tc.sbatch` passes `--workers-per-patch $TC_WORKERS_PER_PATCH` (default `1,1,1`, one
worker per patch of the 3-nest grid; one entry per patch of the config's grid). Unless
`JULIA_NUM_THREADS` is set, each worker gets `(cores - 2) / workers` threads (at least 1;
cores = `SLURM_CPUS_PER_TASK`, 20), so workers x threads stays within cores - 2: `1,1,1` -> 6,
`1` -> 18, `2` -> 9.

`TC_WORKERS_PER_PATCH=auto:N` (`--workers-per-patch auto:N` on `run.jl`) asks for N workers in
all instead: they are split over the patches in proportion to their columns (radial points on
the axisymmetric grid, ring points on RLR; times the substeps where `ts_per_patch` differs),
every patch getting at least one and no more than it has tiles (3 radial cells each; one under
`exact_si` on RLR). The layout and weights are printed at the top of the run and recorded in
the resolved config's header, and the script counts N in its threads-per-worker rule. The fine
grid's `auto:7` is `3,2,2`; the RLR example's `auto:6` is `1,2,3`. A single-patch job (an edited copy holding `examples/single_patch.toml`'s
sections):

```
TC_WORKERS_PER_PATCH=1 sbatch simulations/tc_axisym/scythe_tc.sbatch \
       --config /path/to/single_patch_copy/scythe_config.toml        # 1 worker x 18 threads
TC_WORKERS_PER_PATCH=2 sbatch simulations/tc_axisym/scythe_tc.sbatch \
       --config /path/to/single_patch_copy/scythe_config.toml        # 2 workers x 9 threads
```

The nested RLR TC (a COMPLETE copy of `scythe_config.toml` with `examples/rlr.toml`'s sections
pasted in) takes several workers per patch too: a tile is a range of whole rings, at least 3
cells each (the example's 16 cells per patch allow up to 5 workers per patch); `exact_si` keeps
one worker per patch. K = 2 workers per patch, one 18-thread worker per node, or two 10-thread
workers per node:

```
WORKERS_PER_PATCH=2,2,2 TC_CONFIG=/path/to/rlr_copy/scythe_config.toml \
       sbatch -N 6 simulations/tc_axisym/scythe_tc_multinode.sbatch
WORKERS_PER_PATCH=2,2,2 JULIA_NUM_THREADS=10 TC_CONFIG=/path/to/rlr_copy/scythe_config.toml \
       sbatch -N 3 --ntasks-per-node=2 -c 10 simulations/tc_axisym/scythe_tc_multinode.sbatch
```

`WORKERS_PER_PATCH=auto:6` in place of `2,2,2` splits the same six workers by patch cost
(`1,2,3` on the RLR example); the allocation's task count must equal N, as for a list.

A patch whose workers sit on different nodes gets the remote spectral transport (automatic;
the driver prints each patch's transport). Not yet run on a cluster: every multi-worker nested
path (RiRk and RLR) has been exercised only with the remote transport forced between workers
on one machine. A different tiling is not bitwise the untiled run (~1e-13 relative: the tiles'
halo sums reach the B-array in another order), so check a short K = 2 job against
`WORKERS_PER_PATCH=1,1,1` to that level, and a remote against a shared K = 2 job bitwise. More
workers shorten only the tiled advance of a step; the step split is in
`reference/session_2026-11_psd_aerosol/rlr_nest_parallel/RESULTS.txt`.

The 1-day segments are the restart granularity (`run.segment_length`); checkpoints are
written every 6 h (`output.restart_interval`). A walltime-killed job is continued with
`--resume` on the same tree, from the start of the segment it was in.

`TC_CONFIG` (both scripts) names the run's one config file instead of the shipped
`scythe_config.toml`: an absolute path, or a path relative to `simulations/tc_axisym/`. It
must be a COMPLETE config (as `examples/fine_bookings.toml` is); the resolved copy written to
the run root is the record. On `--resume` the root's own `scythe_config.toml` is used whatever
`TC_CONFIG` names.

### Fine grid with the conservative nest bookings

`examples/fine_bookings.toml` is this case on 75 | 50 | 45 radial cells (3 | 6 | 12 km, nests to 225 | 525 | 1065 km; the
vertical stays 50 x 500 m) with the relaxed child border and the conservative interface
bookings, ts 0.5 s on every patch. Measured locally (2026-12-17, cold start, 3 workers x 2
threads, `reference/session_2026-11_psd_aerosol/tc_fine_bookings_prep/` in the main checkout):

- ts 0.25, 0.5, 0.75 and 1.0 s each ran 60 min clean; the dry-mass, water and energy census
  closed to 1e-16 / 3e-14 / 1e-15 per 10 min (relative) at every ts; ts 0.5 and 0.25 agree to
  1.6 mm/s in w and 1e-3 m/s in u at 1 h. The start-up advisory puts the explicit horizontal
  acoustic limit of the 3 km patch at ts ~ 1.0 s (Co 0.25 of 0.5 at ts 0.5). A cold start has
  no convection: the ceiling in deep convection is not measured here and has been lower than
  the resting one before, hence 0.5 s (the coarse value, which ran 24 h of convection) and
  not 1.0.
- A 2-segment run (900 s, then `--resume` extending it to 1800 s) restarted with the domain
  integrals continuous to the last bit across the segment boundary (the bookings in transit
  are in the checkpoint) and the books closed in both segments. The restart is warm (AB3
  rebuilt, Euler start-up): 15 min after it, w differed from the continuous run by up to
  2 cm/s on the resting state (u 4e-4 m/s, T 4 mK, p 1 Pa).
- Cost: 4.4-5.5 steps/s on the fine grid vs 11.7-13.2 on the coarse one (same machine, 3
  workers x 2 threads, bookings on; a shared laptop, so the spread is load): the fine grid
  costs ~2.1-3.0x the coarse per step. Threads barely help: 3 workers x 4 threads gave 5.1-5.3
  steps/s; workers do: `--workers-per-patch 2,2,2` x 2 threads (the same 12 threads) gave
  7.9-8.1 steps/s, with the books still closed to rounding.

Layout 75 | 50 | 44 (the previous grid of the file; the 3 km nest reaches 225 km): a 30 min cold-start
smoke run (2,2,2 workers x 2 threads, ts 0.5 s, 2026-12-18) completed clean at 4.84 steps/s
including start-up (3600 steps in 744 s), ~1.65x the cost per step of the 50 | 50 | 50 layout
(7.9-8.1 steps/s above); the figures below are for 50 | 50 | 50 and scale by ~1.5-1.65.

Cluster estimate (inferred, not measured on the cluster): the coarse bookings run did 4.71
steps/s on one node with 3 workers x 6 threads, so the fine grid in that shape is ~1.6-2.2
steps/s, ~22-30 h of wall per simulated day; with 2 workers per patch (~1.6x, measured
locally) ~2.5-3.5 steps/s, ~14-19 h per day, so a 72 h job holds 3-5 days and a 5-day run
takes two jobs. The config's 12 h segments (~7-15 h of wall each) lose at most one segment's
work at the wall. The node-per-patch script gives each patch ONE worker with 18 threads, the
shape that scales worst here; measure it against the single-node worker shapes in 1 h jobs
before committing:

```
C=examples/fine_bookings.toml
O=$PWD/simulations/tc_axisym/output
# 1 h calibration of three shapes (2,2,2 -> 3 threads per worker; 3,3,3 -> 2)
for w in 2,2,2 3,3,3; do
  TC_CONFIG=$C TC_WORKERS_PER_PATCH=$w sbatch simulations/tc_axisym/scythe_tc.sbatch \
         --set run.integration_time=3600 --set output.dir=$O/tc_fine_cal_${w//,/}
done
TC_CONFIG=$C sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch \
       --set run.integration_time=3600 --set output.dir=$O/tc_fine_cal_mn
# the run (5 days, the config's own integration_time), in the fastest shape, e.g.
TC_CONFIG=$C TC_WORKERS_PER_PATCH=2,2,2 sbatch simulations/tc_axisym/scythe_tc.sbatch \
       --set output.dir=$O/tc_fine_bookings_5d
# after a walltime kill: continue the same tree (repeat until segments.csv is all done);
# the tree's own scythe_config.toml is used, the worker shape may differ
TC_WORKERS_PER_PATCH=2,2,2 sbatch simulations/tc_axisym/scythe_tc.sbatch --resume \
       --set output.dir=$O/tc_fine_bookings_5d
```

`job_stdout.log` in each calibration tree has the per-segment wall clock; steps/s =
7200 / (wall - start-up).

### The 3-D cylindrical TC with the same nest coupling

`examples/rlr_bookings.toml` is the case on the 3-D cylinder (RLR, `examples/rlr.toml`'s 16 | 16 | 16
cells of 10 | 20 | 40 km, nests to 160 | 480 | 1120 km) with the coupling of `fine_bookings.toml`:
`nest_border_relax = 0.9` and `nest_interface_bookings = "conservative"`, per azimuthal wavenumber up
to each junction's ring-coupling cap (k <= 22 and k <= 34). `examples/rlr.toml` itself keeps the
reset border without bookings. `water_transport` must be the DG condensate (`auto` resolves to it).
Keep the border weight at or below 0.9: its stability limit falls as the acoustic Courant number of
the nest rises (`reference/session_2026-11_psd_aerosol/rlr_nest_border_relax/RESULTS.txt`).

## From the old environment variables

`tc/tc_run_axisym.jl` was configured by `SCYTHE_TC_*` environment variables and the
`tc/` sbatch knobs. None of them are read any more. Run control is a `--set`; everything
else is a key in (a copy of) `scythe_config.toml`, written below as `section.key = value`:

| old | now |
|---|---|
| `SCYTHE_TC_RES=fine` | paste `examples/fine.toml` into the config |
| RLR geometry | paste `examples/rlr.toml` into the config |
| `SCYTHE_TC_TS_SCALE=s` | `timestep.scale = s` |
| `SCYTHE_TC_OUTDIR=p` | `--set output.dir=p` |
| positional `integration_time` | `--set run.integration_time=s` |
| `RESTART_T=t` (+ `SCYTHE_TC_OUTDIR`) | `--resume --set output.dir=<tree>` (restarts at segment boundaries) |
| `CSV=1` / `--csv` | `output.formats = ["netcdf", "csv"]` |
| `TRACE=n` / `--trace n` | `diagnostics.state_minima_trace = n` |
| `SCYTHE_TC_SIDECARS=1` | `output.sidecars = true` |
| `SCYTHE_TC_SOUNDING=p` | `reference_state.sounding = "p"` |
| `SCYTHE_TC_CTRANS` / `SCYTHE_TC_RTRANS` | `physics.microphysics.condensate_transform = ...` / `rain_transform = ...` |

### Debug restart from a checkpoint

`tc/tc_debug_restart.jl` (warm-restarting each nest from a crashed run's mid-run CSV state,
with a short trace cadence) is gone; its use case is `initial_conditions.method = "file"`
in a copy of the config, with a short `integration_time`, pointed at the per-nest
checkpoint or CSV snapshot, one path per patch, in nest order. In the copy's
`scythe_config.toml` (`R` = the tree that crashed/stopped):

```toml
[diagnostics]
state_minima_trace = 40

[initial_conditions]
method = "file"

[initial_conditions.file]
paths = ["/abs/R/seg_01/nest1/18000.0.jld2", "/abs/R/seg_01/nest2/18000.0.jld2",
         "/abs/R/seg_01/nest3/18000.0.jld2"]     # relative paths resolve against this file
```

then run it with `--set run.integration_time=3600 --set output.dir=<a new tree>`.
A `.jld2` checkpoint of this NESTED case gives a warm restart (the AB3 tendency history is
rebuilt, a small transient; the bitwise restart state, `src/restart_state.jl`, is written and
read by single-patch runs only); a `<t>_physical.csv` snapshot works too (cold restart from that state). The
reference state (`<R>/reference.ref`) is still required and is written automatically for
`method = "file"`, so nothing needs to be copied by hand.

### Boundary layer (was `tc/MYNN_RUNS.md`)

| old | now |
|---|---|
| `SCYTHE_TC_BL=mynn` | the default (`physics.boundary_layer.scheme = "mynn"`) |
| `SCYTHE_TC_BL=louis` | `physics.boundary_layer.scheme = "louis"` and `physics.microphysics.ice = "none"` (Louis is refused with ice: it books the ice flux as vapour) |
| `SCYTHE_TC_MYNN_INTERVAL=s` | `physics.boundary_layer.mynn_interval = s` |
| `SCYTHE_TC_MYNN_EDMF=1` | `physics.boundary_layer.mynn_edmf = true` |
| `SCYTHE_TC_MYNN_FIDELITY=x` | `physics.boundary_layer.mynn_fidelity = "x"` (`scythe` is the default; `fortran`, or a comma list such as `gtr_local,pdk1`) |
| `SCYTHE_TC_SFC=gfdl_v7` / `charnock` | `physics.surface.roughness = "gfdl_v7"` (default `komori`) |
| `SCYTHE_TC_SFC_STAB=0` | `physics.surface.stability = false` (stability is ON by default now; the old TC default was off) |

MYNN knobs without a typed key (`:mynn_edmf_mom`, `:mynn_mix_numbers`,
`:mynn_water_carry`, ...) go in `[extra.options]` of the config file.

The `scythe` fidelity is the bundle `gtr_local, exner_single, pdk1` plus `rmol_sfc`
whenever the stability option is on (it is, by default). It became the model default on
2026-09-23 after the coarse 12 h hurricane pair (near-surface TKE −80 %, peak K −70 %,
spin-up unchanged); a verbatim-Fortran control is `mynn_fidelity=fortran`. EDMF plumes
fire only where the boundary layer is unstable AND the first model layer is thinner than
~300 m; the S10 assessment found them a no-op on the TC, so EDMF stays off.

The S10 definitive-pair arms (was `tc/submit_s10_pair.sh`), node-per-patch, fine grid,
24 h, CSV for the replay-harness anchor. Radiation was off in S10; set
`physics.radiation.scheme = "none"` to reproduce that. Each arm is its own copy of the
case with `examples/fine.toml` pasted in, `output.formats = ["netcdf", "csv"]`, and the
arm's keys:

| arm | keys in its `scythe_config.toml` |
|---|---|
| `louis` | `physics.boundary_layer.scheme = "louis"`, `physics.microphysics.ice = "none"` |
| `mynn` | `physics.boundary_layer.mynn_fidelity = "fortran"`, `physics.surface.stability = false` |
| `mynn_edmf` | as `mynn`, plus `physics.boundary_layer.mynn_edmf = true` |
| `mynn_scythe` | (none: the defaults) |

Run the 1 h calibration first and measure the per-simulated-hour cost:

```
M=simulations/tc_axisym/scythe_tc_multinode.sbatch
A=/path/to/arms                 # A/<arm>/scythe_config.toml, one edited copy per arm
O=$PWD/simulations/tc_axisym/output
# 1 h fine calibration
sbatch $M --config $A/mynn_scythe/scythe_config.toml --set run.integration_time=3600 \
       --set output.dir=$O/tc_s10_fine_cal
# the arms
for arm in louis mynn mynn_edmf mynn_scythe; do
  sbatch $M --config $A/$arm/scythe_config.toml --set run.integration_time=86400 \
         --set output.dir=$O/tc_s10_24h_$arm
done
```

(The old arms ran without ice; set `physics.microphysics.ice = "none"` in every arm for
a like-for-like repeat.) Wall time: the coarse 6 h pair took 40/52 min (Louis/MYNN)
at 4 threads on a laptop without ice or radiation; fine is ~11x the per-simulated-hour
cost of coarse.

### Radiation (was `tc/RADIATION_RUNS.md`)

Radiation is on by default: RRTMGP all-sky with the diurnal sun at 20 N, day 240, the
run starting at local midnight at longitude 0 (so sunrise near h12 puts both halves of
the diurnal cycle in the first day). The SST (302.65 K) is the radiative surface
temperature. The held heating is tapered to zero at the DK83 sponge onset
(`radiation.z_max = 0` means `physics.sponge.z_damp`, 17 km), so radiation does not fight
the sponge.

| old `SCYTHE_TC_RAD` | now (keys in the config) |
|---|---|
| unset / `0` | `physics.radiation.scheme = "none"` |
| `lw` | `physics.radiation.method = "clearsky"`, `physics.radiation.solar = "none"` |
| `allsky` | `physics.radiation.solar = "none"` |
| `diurnal` | the default |
| `SCYTHE_TC_RAD_FORCING=anomaly` | `physics.radiation.forcing = "anomaly"` |
| `SCYTHE_TC_RAD_INTERVAL=s` | `physics.radiation.interval = s` |
| `SCYTHE_TC_RAD_ZMAX=z` | `physics.radiation.z_max = z` |
| per-step SW trace | `diagnostics.radiation_trace_sw = true` |

Gas concentrations take the radiation defaults (420 ppm CO2, ...); override them with
`[extra.physical_params]` (`co2_ppm`, `ch4_ppb`, ...). Across segments the solar clock is
carried: segment k runs with `start_hour = physics.radiation.start_hour + t_offset/3600`.
If radiation cost becomes material, `[extra.options] radiation_layer_stride = 3` is the
lever (untested on the TC).

What to look at: OLR in the low/mid 260s W/m² in the clear environment, drifting slowly
as the vortex moistens or dries columns; `cos_zenith = 0` and zero SW for the first
~12 h, then SW heating turning on at sunrise; the state above 17 km with radiation on vs
off (the taper exists so the sponge layer does not drift); per-call cost (~80-160 ms per
nest at 45 columns x 150 layers at the 300 s cadence in S6); `anomaly` forcing should read
near machine-zero heating in the undisturbed far field (the vortex vanishes at r_0 =
800 km).

## Output

```
<root>/scythe_config.toml     resolved config (every field) + provenance header
<root>/reference.ref          the reference column (z p rho_d rho_v rho_c)
<root>/nest{1,2,3}_ics.csv    initial conditions
<root>/segments.csv           one row per segment: dir, t_offset_s, integration_time_s,
                              status, ts_actual, start_hour, workers, threads, host, ...
<root>/job_stdout.log         (sbatch only)
<root>/seg_NN/scythe_config.toml  the segment's values in the header (t_offset, start_hour, ICs)
<root>/seg_NN/segment_stdout.log
<root>/seg_NN/nest{i}/<t>.nc  comprehensive NetCDF (t local to the segment)
<root>/seg_NN/nest{i}/<t>.jld2, scythe_{out,err}.log
```

Each `<t>.nc` is the comprehensive file: primes, totals, retrieved thermodynamics,
hydrometeors (cloud, rain, and the ice species), reflectivity and precipitation,
column integrals, and the physics groups the run carries (MYNN `K_m, K_h, e, mynn_*`,
radiation, surface), listed in the global attribute `physics_groups`. The per-tile
`<t>_mynn_i*.nc` / `<t>_radiation_i*.nc` sidecars are opt-in (`output.sidecars = true`).
The condensate and what is derived from it (reflectivity, rain rates, column water) are the means
of the transport's sub-cells over the output cells: see "Condensate in `<t>.nc`" in
[`simulations/README.md`](../README.md).
Segment k > 1 starts from `seg_{k-1}/nest{i}/<D>.jld2` for every nest and writes its own
t = 0 file, a duplicate of the previous segment's last one; the readers drop it.

## Readers

All three take a run ROOT, stitch the segments onto one time axis
(`t = t_offset_s + t_local`, via `tc_run_io.jl`), read the number of nests from
`<root>/scythe_config.toml` (`config.toml` in trees written before the rename), and still read a legacy `tc/tc_run_axisym.jl` tree
(`<root>/nest{i}/<t>.nc`, `tc_exact.ref`) as one segment. They run in the ROOT project,
which carries CairoMakie and NCDatasets:

```
# radius-height movie: reflectivity, v contours, (u,w) vectors, all nests overlaid
julia --project=. simulations/tc_axisym/tc_movie.jl --root <root> [--rad | --bl] [--fps 4]
# -> <root>/<name>_rz[_rad|_bl].mp4 and a _late.png still

# boundary-layer assessment: hourly nest table, provenance (config header, segments,
# per-segment wall clock), and with two or more roots a config diff + final-time table
julia --project=. simulations/tc_axisym/tc_bl_assess.jl --root <A> [--root <B>] [--nest 1] [--out report.md]

# LEGACY: derived products from raw prognostic-only snapshots (<t>_raw.nc from
# output.formats "netcdf_raw", or an old tree's <t>.nc); refuses comprehensive files
julia --project=. simulations/tc_axisym/tc_postprocess.jl --root <root>
```

The RCE-derived sounding (`rce_sounding.jl`, see `simulations/ocean_2D_rce/`) is used
by setting `reference_state.sounding = "<path>"` in the config; the written `theta` is rebuilt from `(T, p)`
as `calculate_pressure_reference_state` assumes. Check SST − T_air at the surface is
positive for a new sounding: the vortex's own warm anomaly must not reverse the air-sea
fluxes.
