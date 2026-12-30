#!/bin/bash
# Single-node TC production run (job shape 1: lowest risk). Every nest patch runs as local
# Distributed workers on one 20-core node (TC_WORKERS_PER_PATCH, below; one per patch by
# default); threads handle the per-column loops inside each patch.
#
#   sbatch simulations/tc_axisym/scythe_tc.sbatch [--set key.path=value ...] [--resume]
#
# A run is ONE config file, $SCYTHE/simulations/tc_axisym/scythe_config.toml: an alternate
# grid (examples/fine.toml, examples/rlr.toml, examples/single_patch.toml) is copied into it
# by hand, never layered on the command line. Everything after the script name goes to
# simulations/tc_axisym/run.jl unchanged: `--set` for run control (output.dir,
# run.integration_time) and --resume. The env knobs of the old tc/ wrappers are gone:
#
#   RESTART_T=<s> + SCYTHE_TC_OUTDIR   ->  --resume --set output.dir=<that run's root>
#   <integration_time> positional       ->  --set run.integration_time=<s>
#   SCYTHE_TC_RES=fine                  ->  copy examples/fine.toml into scythe_config.toml
#   CSV=1                               ->  output.formats = ["netcdf", "csv"] in the config
#   TRACE=<n>                           ->  diagnostics.state_minima_trace = <n> in the config
#   SCYTHE_TC_OUTDIR=<path>             ->  --set output.dir=<path>
#
# Workers: TC_WORKERS_PER_PATCH (default 1,1,1: one worker per nest patch of the shipped
# 3-nest grid) is passed to run.jl as --workers-per-patch and must have one entry per patch
# of the config's grid: 1 (or 2, ...) for a single-patch grid such as
# examples/single_patch.toml, e.g.
#   TC_WORKERS_PER_PATCH=2 sbatch simulations/tc_axisym/scythe_tc.sbatch --config <copy>
# TC_WORKERS_PER_PATCH=auto:N asks for N workers in all, which run.jl splits over the patches
# in proportion to their columns (the chosen layout is printed in the run header), e.g.
#   TC_WORKERS_PER_PATCH=auto:7 sbatch simulations/tc_axisym/scythe_tc.sbatch
# Threads per worker: JULIA_NUM_THREADS if set, else (cores - 2) / workers, at least 1, so
# workers x threads <= cores - 2 (the master and the OS keep two cores); cores is
# SLURM_CPUS_PER_TASK (-c below, 20), or nproc outside SLURM. 1,1,1 on 20 cores -> 6
# threads; 1 -> 18; 2 -> 9.
#
# Environment: SCYTHE (from SCYTHE_DIR, default $HOME/Development/Scythe.jl) is the Scythe
# checkout -- or any run directory laid out as simulations/<case>/ -- holding run.jl and
# scythe_config.toml; SCYTHE_PROJECT is any Julia environment where Scythe is installed
# (default: $SCYTHE itself, i.e. the checkout's own project). Radiation (RRTMGP) is part of
# Scythe and needs no special environment. Scythe's preflight checks (Springsteel version,
# RRTMGP lookup tables when radiation is on) run inside run_simulation before anything is
# written; run tools/rrtmgp_prewarm.jl on a login node once before a radiating job.
#
# Every fresh job writes its OWN tree, simulations/tc_axisym/output/tc_<jobid>, unless a
# --set output.dir is given (a later --set wins over the default injected here). Model
# output is experimental data: move old trees aside, never delete them. A resumed job
# must name its tree with --set output.dir (the default per-job tree would be empty).
#
# stdout/stderr are tee'd to <run root>/job_stdout.log (in addition to the %j.log this
# SBATCH -o writes in the submit cwd), preceded by a provenance header; the run root also
# gets scythe_config.toml (resolved config + provenance) and segments.csv from the driver.
#
# Config: TC_CONFIG (default scythe_config.toml; relative paths are relative to the case
# directory) names the run's one COMPLETE config file, e.g. the fine 3|6|12 km grid with the
# conservative nest bookings:
#   TC_CONFIG=examples/fine_bookings.toml sbatch simulations/tc_axisym/scythe_tc.sbatch
#
# Examples (from the repository root):
#   sbatch simulations/tc_axisym/scythe_tc.sbatch                                  # 5-day coarse
#   sbatch simulations/tc_axisym/scythe_tc.sbatch --set run.integration_time=86400      # 1-day run
#   sbatch simulations/tc_axisym/scythe_tc.sbatch --resume \
#          --set output.dir=$PWD/simulations/tc_axisym/output/tc_12345             # continue
#
#SBATCH -J scythe_tc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -t 72:00:00
#SBATCH -o scythe_tc_%j.log
#SBATCH -p all
# Need to set this for some Slurm configurations to explicitly use PMI2 for worker communication
export SLURM_MPI_TYPE=pmi2

set -uo pipefail

# Workers per nest patch (one entry per patch of the config's grid) and threads per worker:
# JULIA_NUM_THREADS wins when set; otherwise workers x threads <= cores - 2.
TC_WORKERS_PER_PATCH=${TC_WORKERS_PER_PATCH:-1,1,1}
# "a,b,c" (the sum is the worker count) or "auto:N" (N workers in all).
case "$TC_WORKERS_PER_PATCH" in
  auto:*) COUNTS=${TC_WORKERS_PER_PATCH#auto:}
          case "$COUNTS" in *[!0-9]*) COUNTS=bad ;; esac ;;
  *)      COUNTS=$TC_WORKERS_PER_PATCH ;;
esac
case "$COUNTS" in
  *[!0-9,]*|,*|*,|*,,*|"")
    echo "TC_WORKERS_PER_PATCH=$TC_WORKERS_PER_PATCH: give comma-separated worker counts, one per patch (e.g. 1,1,1 or 2), or auto:N" >&2
    exit 2 ;;
esac
NWORKERS=0
for n in ${COUNTS//,/ }; do NWORKERS=$((NWORKERS + 10#$n)); done
if [ "$NWORKERS" -lt 1 ]; then
  echo "TC_WORKERS_PER_PATCH=$TC_WORKERS_PER_PATCH has no workers" >&2
  exit 2
fi
CORES=${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 20)}
DEFAULT_THREADS=$(( (CORES - 2) / NWORKERS ))
[ "$DEFAULT_THREADS" -ge 1 ] || DEFAULT_THREADS=1
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-$DEFAULT_THREADS}

SCYTHE=${SCYTHE_DIR:-/bell-scratch/mmbell/scythe_2.0/Scythe.jl}
PROJECT=${SCYTHE_PROJECT:-$SCYTHE}
CASE=$SCYTHE/simulations/tc_axisym
# The run's ONE config file: the shipped case unless TC_CONFIG names another COMPLETE config
# file -- an absolute path, or a path relative to the case directory, e.g.
# TC_CONFIG=examples/fine_bookings.toml. A --config after the script name still wins (the
# launcher takes the last one). On --resume the tree's own resolved scythe_config.toml is
# authoritative whatever this names (only output.dir/run.integration_time may be --set).
TC_CONFIG=${TC_CONFIG:-scythe_config.toml}
case "$TC_CONFIG" in /*) ;; *) TC_CONFIG=$CASE/$TC_CONFIG ;; esac
if [ ! -f "$TC_CONFIG" ]; then
  echo "TC_CONFIG=$TC_CONFIG: no such file" >&2
  exit 2
fi
JULIA=${JULIA_BIN:-julia}

# Default per-job tree for a fresh start; a user --set output.dir later in "$@" wins.
DEFAULT_SET=()
case " $* " in
  *" --resume "*) ;;
  *) DEFAULT_SET=(--set "output.dir=$CASE/output/tc_${SLURM_JOB_ID:-manual}") ;;
esac
RUN_ARGS=(--config "$TC_CONFIG" --workers-per-patch "$TC_WORKERS_PER_PATCH"
          --worker-threads "$JULIA_NUM_THREADS" ${DEFAULT_SET[@]+"${DEFAULT_SET[@]}"} "$@")

# The run root, resolved by Scythe itself from the SAME arguments run.jl gets (a relative
# --set output.dir resolves against the submit directory, exactly as run.jl will see it),
# so job_stdout.log lands in the tree. Also fails fast, in seconds, on a config that does
# not load. The full preflight (Springsteel version, RRTMGP lookup tables) runs inside
# run_simulation before anything is written.
ROOT_OUT=$("$JULIA" --project="$PROJECT" -e \
  'using Scythe; a = Scythe.parse_launcher_args(ARGS); println(load_config(a.config_path; set = a.set).output.dir)' \
  -- "${RUN_ARGS[@]}" 2>&1)
ROOT=$(echo "$ROOT_OUT" | tail -1)
case "$ROOT" in
  /*) ;;
  *) echo "$ROOT_OUT" >&2
     echo "could not resolve the run root from: ${RUN_ARGS[*]} - not starting the run." >&2
     exit 3 ;;
esac
mkdir -p "$ROOT"

# Redirect ALL stdout/stderr into the run tree from here on: `-o` above lands in the
# SUBMIT cwd, which is easy to lose track of once a job is resubmitted elsewhere.
exec > >(tee -a "$ROOT/job_stdout.log") 2>&1

echo "=== provenance ====================================================="
echo "  date        : $(date)"
echo "  job         : ${SLURM_JOB_ID:-manual} on $(hostname)"
echo "  git HEAD    : $(cd "$SCYTHE" && git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "  git dirty   : $(cd "$SCYTHE" && git status --porcelain 2>/dev/null | wc -l | tr -d ' ') file(s)"
echo "  workers/patch : $TC_WORKERS_PER_PATCH ($NWORKERS worker(s), $CORES cores)"
echo "  JULIA_NUM_THREADS : $JULIA_NUM_THREADS"
echo "  config      : $TC_CONFIG"
echo "  run root    : $ROOT"
echo "  run.jl args : ${RUN_ARGS[*]}"
echo "====================================================================="
echo "  started     : $(date)"

"$JULIA" --project="$PROJECT" "$CASE/run.jl" "${RUN_ARGS[@]}"
status=$?

echo "=== finished: $(date) (exit $status) ==="
exit $status
