#!/bin/bash
# The 3-D ocean warm bubble production run (simulations/ocean_warm_bubble_3d/run.jl): the RRR
# box, 300 km x 300 km x 25 km, 150 x 150 x 50 cells (2 km x 500 m; 450 x 450 = 202,500 columns
# x 150 levels), limited vapor refit, four 1800 s segments. 11 workers, one per 20-core node
# (SlurmClusterManager through run.jl --slurm), each holding one x tile of the box (150 cells:
# ten tiles of 14 cells and one of 10) and threading its per-column loop across the node; the
# tiles exchange their 3-row spectral halos once per step. Close-out Stream C2, stage R2e; NOT
# for the Mac (rrr_120km.toml is the Mac size).
#
# COST, AN ESTIMATE (not measured on the cluster; checklist step (b) replaces it):
# about 20 to 50 h of wall time for the 2 h run. Assumptions: 202,500 columns x 14,400 steps on
# 220 threads at 1.8e-3 (the 2026-12-27 laptop pre-flight, quiescent state) to 4.5e-3 (the 3 km
# Mac pair) thread-seconds per column-step, a cluster core taken as 3x slower than the laptop's.
# NOT included: tile imbalance (~3 %), the serial patch solve and gather on the time-loop worker
# (a very uncertain extrapolation of 24 x 24-cell timings gives up to ~5 s per step, i.e. up to
# ~20 h more), ~0.68 GB of halos per interior node per step, and microphysics cost that rises
# with cloud. The 24 h limit below is therefore NOT expected to cover the run: resubmit with
# --resume (step (c)). Each segment ends with a checkpoint; a killed job loses the unfinished
# segment.
#
# MEMORY (estimate from small Mac boxes, live arrays only, garbage-collector slack not
# measured): node 1 (time-loop worker, launcher and segment parent) ~83 GB steady, ~96 GB at a
# restart; every other node ~35 GB steady, ~49 GB at a restart. Hence --mem=0.
#
# CHECKPOINTS are per tile and need a FILESYSTEM SHARED BY ALL NODES: each worker writes, and on
# a restart reads, its own <t>_state_tile<n>.jld2 in the segment directory, beside <t>.jld2,
# <t>_fvw.jld2 and <t>_state.jld2 (written by the time-loop worker). So output.dir must be on
# shared scratch. Estimated ~75 to 120 GB per checkpoint (four in the production run), plus
# ~6 GB for the initial ics.csv.
#
# ONE PATCH TILED ACROSS NODES: the tiles of the box sit on different nodes, so the patch's
# spectral state cannot live in a SharedArray (one host only). run.jl's --spectral-transport
# (default auto) resolves this layout to the REMOTE transport: each step the time-loop worker
# (the first worker) gathers every tile's B rows, solves the patch once and sends each worker
# its tile's window. The DG condensate is transported TILE-LOCAL: each worker transports its own
# x range with a 9-column halo pulled from its neighbours every step (and 6 columns every stage),
# so the patch's FV arrays no longer pass through the time-loop worker (it keeps only the dry-mass
# closure's column sums and the census). Bitwise the same model as the one-node shared transport
# (tested between local workers only). The log ends with the measured traffic
# ("Spectral transport (remote, lean): ..." and "FV water tiles: ... MiB ... per step").
#   SPECTRAL_TRANSPORT=remote_reference  the reference form (every worker solves the merged
#                                        patch; more traffic), for a cross-check on the cluster
#   SPECTRAL_TRANSPORT=shared            refused here (the patch spans nodes)
#
# NOT YET RUN ON THE CLUSTER. BEFORE THE FULL JOB, IN THIS ORDER (from the checkout directory,
# on shared scratch):
#
# (a) 2 nodes (remote transport) against 1 node (shared transport), 60 s in two 30 s segments on
#     a reduced box (96 km x 96 km, 48 x 48 cells at 2 km, bubble in its centre), both arms with
#     2 workers x 10 threads. Submit both:
#
#       BOX="--set grid.boundaries=[0.0,96.0e3] --set grid.num_cells=[48] \
#         --set grid.boundaries_j=[0.0,96.0e3] --set grid.num_cells_j=[48] \
#         --set initial_conditions.temperature_bubble.xc=48.0e3 \
#         --set initial_conditions.temperature_bubble.yc=48.0e3 \
#         --set run.integration_time=60 --set run.segment_length=30 \
#         --set output.interval=30 --set output.restart_interval=30"
#       OUT=$PWD/simulations/ocean_warm_bubble_3d/output
#       JULIA_NUM_THREADS=10 sbatch -N 2 --mem=0 -t 01:00:00 \
#         simulations/ocean_warm_bubble_3d/scythe_owb3d.sbatch $BOX --set output.dir=$OUT/check_2node
#       JULIA_NUM_THREADS=10 sbatch -N 1 --ntasks-per-node=2 -c 10 --mem=0 -t 01:00:00 \
#         simulations/ocean_warm_bubble_3d/scythe_owb3d.sbatch $BOX --set output.dir=$OUT/check_1node
#
#     (bash syntax; the brackets must reach run.jl unchanged). When both have finished, compare;
#     the last line must read BITWISE (exit status 0):
#
#       julia --project=. simulations/ocean_warm_bubble_3d/compare_checkpoints.jl \
#         $OUT/check_2node $OUT/check_1node
#
# (b) The full-size box on 11 nodes, 20 s in two 10 s segments (cold start, checkpoint,
#     restart). It writes two full-size checkpoints (~150 to 240 GB of scratch):
#
#       sbatch -N 11 --mem=0 -t 04:00:00 simulations/ocean_warm_bubble_3d/scythe_owb3d.sbatch \
#         --set run.integration_time=20 --set run.segment_length=10 \
#         --set output.interval=10 --set output.restart_interval=10 \
#         --set output.dir=$OUT/bench_20s
#       sinfo -N -o "%N %c %m %e %t"
#       sacct -j <jobid> --units=G \
#         --format=JobID,JobName,NNodes,NTasks,MaxRSS,MaxRSSNode,MaxRSSTask,AveRSS,Elapsed,State
#
#     Compare MaxRSS with the estimate above (~96 GB on node 1, ~49 GB on the others) and with
#     the node memory sinfo reports, and segments.csv (started / finished) with the cost
#     estimate. seg_02/scythe_out.log must say "BITWISE restart from".
#
# (c) Production, then resume as often as needed with the SAME node count, until segments.csv
#     shows four segments done:
#
#       sbatch simulations/ocean_warm_bubble_3d/scythe_owb3d.sbatch        # output/owb3d_<jobid>
#       sbatch simulations/ocean_warm_bubble_3d/scythe_owb3d.sbatch --resume \
#         --set output.dir=$PWD/simulations/ocean_warm_bubble_3d/output/owb3d_<jobid>
#
#     --resume reads the configuration from the tree: it refuses grid and refit overrides (only
#     output.dir and run.integration_time may be --set).
#
#   sbatch simulations/ocean_warm_bubble_3d/scythe_owb3d.sbatch [--set key.path=value ...] [--resume]
#
# The node count is the worker count (one tile per node); sbatch's own -N overrides the line
# below.
#
# A run is ONE config file, $SCYTHE/simulations/ocean_warm_bubble_3d/scythe_config.toml;
# everything after the script name goes to run.jl unchanged (--set for run control,
# --resume). Every fresh job writes its OWN tree, output/owb3d_<jobid>, unless a --set
# output.dir is given; a resumed job must name its tree with --set output.dir. Model output
# is experimental data: move old trees aside, never delete them.
#
# Environment: SCYTHE (from SCYTHE_DIR, default /bell-scratch/mmbell/scythe_2.0/Scythe.jl) is the Scythe
# checkout holding simulations/ocean_warm_bubble_3d/; SCYTHE_PROJECT is any Julia
# environment where Scythe is installed (default: $SCYTHE itself). Scythe's preflight
# (Springsteel version and its RRR tiling methods) runs inside run_simulation before
# anything is written.
#
# stdout/stderr are tee'd to <run root>/job_stdout.log, preceded by a provenance header;
# the run root also gets scythe_config.toml (resolved config + provenance) and segments.csv.
#
#SBATCH -J scythe_owb3d
#SBATCH -N 11
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
# all the memory of each node: node 1 is estimated at ~96 GB, above a per-CPU default share
#SBATCH --mem=0
#SBATCH -t 24:00:00
#SBATCH -o scythe_owb3d_%j.log
#SBATCH -p all
# Need to set this for some Slurm configurations to explicitly use PMI2 for worker communication
export SLURM_MPI_TYPE=pmi2

set -uo pipefail

# Slurm >= 22.05 no longer hands sbatch's -c to the srun steps a job starts: without this the
# worker step gets one core per task and each worker's threads share it. Harmless on older
# Slurm. (The pid/host/threads/cpus table the driver prints shows what each worker was given.)
[ -n "${SLURM_CPUS_PER_TASK:-}" ] && export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

# one worker per node (one x tile each) x 20 threads; the master runs on the first node
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-20}
# the patch's spectral transport (auto -> remote for this layout; see the header)
SPECTRAL_TRANSPORT=${SPECTRAL_TRANSPORT:-auto}
# one worker per SLURM task: the worker count is the allocation's task count
NWORKERS=${SLURM_NTASKS:-11}

SCYTHE=${SCYTHE_DIR:-/bell-scratch/mmbell/scythe_2.0/Scythe.jl}
PROJECT=${SCYTHE_PROJECT:-$SCYTHE}
CASE=$SCYTHE/simulations/ocean_warm_bubble_3d
JULIA=${JULIA_BIN:-julia}

# Default per-job tree for a fresh start; a user --set output.dir later in "$@" wins.
DEFAULT_SET=()
case " $* " in
  *" --resume "*) ;;
  *) DEFAULT_SET=(--set "output.dir=$CASE/output/owb3d_${SLURM_JOB_ID:-manual}") ;;
esac
RUN_ARGS=(--config "$CASE/scythe_config.toml" --workers "$NWORKERS" --slurm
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
echo "  workers     : $NWORKERS, spectral transport $SPECTRAL_TRANSPORT"
echo "  run root    : $ROOT"
echo "  run.jl args : ${RUN_ARGS[*]}"
echo "====================================================================="
echo "  started     : $(date)"

"$JULIA" --project="$PROJECT" "$CASE/run.jl" "${RUN_ARGS[@]}"
status=$?

echo "=== finished: $(date) (exit $status) ==="
exit $status
