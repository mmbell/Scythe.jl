#!/bin/bash
# Node-per-patch TC production run (job shape 2: the distributed-memory intent of the
# multi-patch design). Each nest's worker lands on its own 20-core node via
# SlurmClusterManager (run.jl --slurm; one worker per SLURM task) and threads the per-column loops across
# the node; the R3X/collar payloads cross nodes over RemoteChannels once per parent step.
#
# Before committing a 5-day run, verify with a 1-h test job that (a) the cross-node
# payload exchange is amortized and (b) thread scaling inside a patch actually uses ~18
# threads (measure, don't assume). On the coarse grid each patch is only 15 x 50 cells, so
# the per-patch work may be too small to amortize the exchange -- COMPARE against the
# single-node scythe_tc.sbatch before assuming this shape is faster.
#
#   sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch [--set key.path=value ...] [--resume]
#
# WORKERS_PER_PATCH=auto:N asks for N workers in all, split over the patches in proportion to
# their columns (printed in the run header); the allocation must then hold N tasks, e.g.
#   WORKERS_PER_PATCH=auto:6 sbatch -N 6 simulations/tc_axisym/scythe_tc_multinode.sbatch
#
# SEVERAL WORKERS PER PATCH (WORKERS_PER_PATCH, default 1,1,1 = node-per-patch): the worker
# groups are consecutive runs of the workers in pid order, and SLURM assigns pids in the order the
# workers report, not node order, so a patch's workers may land on different nodes. The default
# --spectral-transport auto then gives that patch the REMOTE transport (its tiles exchange the
# spectral state by remote calls; bitwise the same model), and a patch whose workers share a node
# the shared one; the driver prints the transport of every patch. SLURM_NTASKS must equal the sum:
#   WORKERS_PER_PATCH=2,2,2 JULIA_NUM_THREADS=10 sbatch -N 3 --ntasks-per-node=2 -c 10 \
#       simulations/tc_axisym/scythe_tc_multinode.sbatch
#   WORKERS_PER_PATCH=2,2,2 sbatch -N 6 simulations/tc_axisym/scythe_tc_multinode.sbatch
# A patch needs >= 3 cells per tile. RLR nests (examples/rlr.toml pasted into a COMPLETE copy of
# the config, named by TC_CONFIG) take several workers per patch as well: a tile is a range of
# whole rings (16 cells per patch -> at most 5 workers per patch); exact_si stays at one worker
# per patch (refused at start). E.g. the RLR nest with 2 workers per patch on 6 nodes:
#   WORKERS_PER_PATCH=2,2,2 TC_CONFIG=/path/to/rlr_copy/scythe_config.toml \
#       sbatch -N 6 simulations/tc_axisym/scythe_tc_multinode.sbatch
# NOT YET RUN ON THE CLUSTER with K > 1 (RiRk or RLR; the tests force the remote path between
# local workers only): compare a short K = 2 job against the same job with WORKERS_PER_PATCH=1,1,1
# first (a different tiling is not bitwise: the tiles' halo sums reach the B-array in another
# order, ~1e-13 relative; identical checkpoints are expected only for the same tiling: compare
# K = 2 remote against K = 2 shared, i.e. SPECTRAL_TRANSPORT=remote on -N 3 --ntasks-per-node=2
# vs one node). More workers per patch shorten only the tiled advance of a step
# (reference/session_2026-11_psd_aerosol/rlr_nest_parallel/RESULTS.txt).
#
# A run is ONE config file, $SCYTHE/simulations/tc_axisym/scythe_config.toml: an alternate
# grid (examples/fine.toml, examples/rlr.toml) is copied into it by hand, never layered on
# the command line. Everything after the script name goes to simulations/tc_axisym/run.jl
# unchanged: `--set` for run control (output.dir, run.integration_time) and --resume. The
# env knobs of the old tc/ wrappers are gone:
#
#   RESTART_T=<s> + SCYTHE_TC_OUTDIR   ->  --resume --set output.dir=<that run's root>
#   <integration_time> positional       ->  --set run.integration_time=<s>
#   SCYTHE_TC_RES=fine                  ->  copy examples/fine.toml into scythe_config.toml
#   CSV=1                               ->  output.formats = ["netcdf", "csv"] in the config
#   TRACE=<n>                           ->  diagnostics.state_minima_trace = <n> in the config
#   SCYTHE_TC_OUTDIR=<path>             ->  --set output.dir=<path>
#
# Environment: SCYTHE (from SCYTHE_DIR, default $HOME/Development/Scythe.jl) is the Scythe
# checkout -- or any run directory laid out as simulations/<case>/ -- holding run.jl and
# scythe_config.toml; SCYTHE_PROJECT is any Julia environment where Scythe is installed
# (default: $SCYTHE itself, i.e. the checkout's own project). Radiation (RRTMGP) is part of
# Scythe and needs no special environment. Scythe's preflight checks (Springsteel version,
# RRTMGP lookup tables when radiation is on) run inside run_simulation before anything is
# written; run tools/rrtmgp_prewarm.jl on a login node once before a radiating job.
#
# Every fresh job writes its OWN tree, simulations/tc_axisym/output/tc_mn_<jobid>, unless a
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
#   TC_CONFIG=examples/fine_bookings.toml sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch
#
# Examples (from the repository root):
#   sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch                                  # 5-day coarse
#   sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch --set run.integration_time=86400      # 1-day run
#   sbatch simulations/tc_axisym/scythe_tc_multinode.sbatch --resume \
#          --set output.dir=$PWD/simulations/tc_axisym/output/tc_mn_12345             # continue
#
#SBATCH -J scythe_tc
#SBATCH -N 3
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH -t 72:00:00
#SBATCH -o scythe_tc_%j.log
#SBATCH -p all
# Need to set this for some Slurm configurations to explicitly use PMI2 for worker communication
export SLURM_MPI_TYPE=pmi2

set -uo pipefail

# Slurm >= 22.05 no longer hands sbatch's -c to the srun steps a job starts: without this the
# worker step gets one core per task and each worker's threads share it. Harmless on older
# Slurm. (The pid/host/threads/cpus table the driver prints shows what each worker was given.)
[ -n "${SLURM_CPUS_PER_TASK:-}" ] && export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

# one worker per node (per nest) x 18 threads; the master runs on the first node
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-18}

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
  *) DEFAULT_SET=(--set "output.dir=$CASE/output/tc_mn_${SLURM_JOB_ID:-manual}") ;;
esac
WORKERS_PER_PATCH=${WORKERS_PER_PATCH:-1,1,1}
SPECTRAL_TRANSPORT=${SPECTRAL_TRANSPORT:-auto}
RUN_ARGS=(--config "$TC_CONFIG" --workers-per-patch "$WORKERS_PER_PATCH" --slurm
          --worker-threads "$JULIA_NUM_THREADS" --spectral-transport "$SPECTRAL_TRANSPORT"
          ${DEFAULT_SET[@]+"${DEFAULT_SET[@]}"} "$@")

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
echo "  nodes       : ${SLURM_JOB_NODELIST:-unknown}"
echo "  git HEAD    : $(cd "$SCYTHE" && git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "  git dirty   : $(cd "$SCYTHE" && git status --porcelain 2>/dev/null | wc -l | tr -d ' ') file(s)"
echo "  JULIA_NUM_THREADS : $JULIA_NUM_THREADS"
echo "  config      : $TC_CONFIG"
echo "  workers     : per patch $WORKERS_PER_PATCH, spectral transport $SPECTRAL_TRANSPORT"
echo "  run root    : $ROOT"
echo "  run.jl args : ${RUN_ARGS[*]}"
echo "====================================================================="
echo "  started     : $(date)"

"$JULIA" --project="$PROJECT" "$CASE/run.jl" "${RUN_ARGS[@]}"
status=$?

echo "=== finished: $(date) (exit $status) ==="
exit $status
