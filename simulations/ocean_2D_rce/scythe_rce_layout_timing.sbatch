#!/bin/bash
# Time the 2-D RCE case in several worker layouts on ONE node, to pick RCE_WORKERS for
# scythe_rce.sbatch. Each layout runs the case's own scythe_config.toml for a short stretch
# (default 1000 s = 2000 steps at ts 0.5) with output every quarter of it, and the rate is
# taken between the FIRST and LAST output files of the stretch, so start-up and compilation
# (which end before the first output) are not in it.
#
#   sbatch simulations/ocean_2D_rce/scythe_rce_layout_timing.sbatch
#   RCE_LAYOUTS="1x18 2x9 4x5" RCE_TIMING_SECONDS=500 sbatch ...     # other layouts / length
#
# A layout is WORKERSxTHREADS. The 50-cell grid tiles into at most 5 workers. Each layout
# writes its own tree, output/layout_timing_<jobid>/<layout>/ (small: 4 output files and one
# restart); the table is printed at the end and written to .../layout_timing.txt. These are
# timing trees, not science: move them aside afterwards if they are in the way.
#
#SBATCH -J scythe_rce_timing
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -t 04:00:00
#SBATCH -o scythe_rce_timing_%j.log
#SBATCH -p all

set -uo pipefail

LAYOUTS=${RCE_LAYOUTS:-"1x18 2x9 2x10 4x5 5x4"}
T_RUN=${RCE_TIMING_SECONDS:-1000}
T_OUT=$(( T_RUN / 4 ))

SCYTHE=${SCYTHE_DIR:-/bell-scratch/mmbell/scythe_2.0/Scythe.jl}
PROJECT=${SCYTHE_PROJECT:-$SCYTHE}
CASE_DIR="$SCYTHE/simulations/ocean_2D_rce"
JULIA=${JULIA_BIN:-julia}
TOP="$CASE_DIR/output/layout_timing_${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$TOP"

echo "=== RCE layout timing: $(date) on $(hostname) ==="
echo "  git HEAD : $(cd "$SCYTHE" && git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "  layouts  : $LAYOUTS"
echo "  stretch  : ${T_RUN} s simulated, output every ${T_OUT} s"
echo "  trees    : $TOP"

cd "$CASE_DIR" || exit 3
for L in $LAYOUTS; do
    W=${L%x*}; T=${L#*x}
    echo "--- layout $L: $W worker(s) x $T thread(s), started $(date) ---"
    JULIA_NUM_THREADS=$T "$JULIA" --project="$PROJECT" "$CASE_DIR/run.jl" \
        --workers "$W" --worker-threads "$T" \
        --set "output.dir=$TOP/$L" \
        --set "run.integration_time=$T_RUN" --set "run.segment_length=$T_RUN" \
        --set "output.interval=$T_OUT" --set "output.restart_interval=$T_RUN" \
        > "$TOP/$L.log" 2>&1
    echo "    exit $? (log: $TOP/$L.log)"
done

# The rate between the first and last output file of each layout (mtime), in Julia so it does
# not depend on the platform's stat.
"$JULIA" --startup-file=no -e '
    top, t_run, t_out = ARGS[1], parse(Float64, ARGS[2]), parse(Float64, ARGS[3])
    ts_line(dir) = begin
        cfg = joinpath(dir, "scythe_config.toml")
        isfile(cfg) || return NaN
        m = nothing
        for l in eachline(cfg)
            m = match(r"^\s*ts\s*=\s*\[?\s*([0-9.eE+-]+)", l)
            m === nothing || break
        end
        m === nothing ? NaN : parse(Float64, m[1])
    end
    rows = String[]
    push!(rows, rpad("layout", 8) * lpad("steps/s", 10) * lpad("s/step", 10) *
                lpad("wall s", 10) * lpad("20-day h", 10) * "   (between first and last output)")
    for L in split(ARGS[4])
        seg = joinpath(top, L, "seg_01")
        ncs = isdir(seg) ? filter(f -> endswith(f, ".nc"), readdir(seg)) : String[]
        t(f) = tryparse(Float64, replace(f, r"\.nc$" => ""))
        files = sort([(t(f), joinpath(seg, f)) for f in ncs if t(f) !== nothing && t(f) > 0])
        if length(files) < 2
            push!(rows, rpad(L, 8) * "   no timing (fewer than 2 output files; see $(joinpath(top, L)).log)")
            continue
        end
        dt_sim = files[end][1] - files[1][1]
        wall = mtime(files[end][2]) - mtime(files[1][2])
        ts = ts_line(joinpath(top, L))
        steps = dt_sim / ts
        rate = steps / wall
        full = 20 * 86400 / ts / rate / 3600
        f1(x) = string(round(x; digits = 2))
        push!(rows, rpad(L, 8) * lpad(f1(rate), 10) * lpad(string(round(1 / rate; digits = 4)), 10) *
                    lpad(f1(wall), 10) * lpad(f1(full), 10))
    end
    out = join(rows, "\n")
    println(out)
    write(joinpath(top, "layout_timing.txt"), out * "\n")
' "$TOP" "$T_RUN" "$T_OUT" "$LAYOUTS"
echo "=== finished: $(date) ==="
