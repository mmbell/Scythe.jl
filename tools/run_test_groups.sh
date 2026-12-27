#!/usr/bin/env bash
# Run the Scythe test groups side by side, one Julia process per group.
#
#   tools/run_test_groups.sh                    # every group, at most 5 at once
#   JOBS=3 tools/run_test_groups.sh             # at most 3 at once
#   tools/run_test_groups.sh nesting io         # only these groups (`nesting` = its three)
#   LOGDIR=/some/dir tools/run_test_groups.sh   # where the per-group logs go
#
# Each group is `GROUP=<name> julia --project=. -t 1 test/runtests.jl` (test/test_groups.jl),
# so the tests and their order within a group are those of the serial suite. The script waits
# only on the processes it started, prints each group's summary line and wall time, and exits
# non-zero if any group failed or printed no summary. The totals are the sums over the groups.
#
# Longest first, so that a long group does not start last. Five at once: the three nesting
# groups and physics are the long ones, and the fifth slot takes the short groups in turn.
set -u
cd "$(dirname "$0")/.."

NESTING_GROUPS=(nesting_driver nesting_rlr nesting_coupling)
ALL_GROUPS=("${NESTING_GROUPS[@]}" physics moist allocations core io parity)
if [ "$#" -gt 0 ]; then
    GROUPS_TO_RUN=()
    for g in "$@"; do   # the alias `nesting` runs as its three groups, side by side
        if [ "$g" = nesting ]; then GROUPS_TO_RUN+=("${NESTING_GROUPS[@]}"); else GROUPS_TO_RUN+=("$g"); fi
    done
else
    GROUPS_TO_RUN=("${ALL_GROUPS[@]}")
fi
JOBS="${JOBS:-5}"
LOGDIR="${LOGDIR:-$(mktemp -d "${TMPDIR:-/tmp}/scythe_tests.XXXXXX")}"
mkdir -p "$LOGDIR"
JULIA="${JULIA:-julia}"

echo "Scythe test groups: ${GROUPS_TO_RUN[*]} (at most $JOBS at once); logs in $LOGDIR"
t0=$(date +%s)

pids=()      # running process ids
names=()     # their groups
started=()   # their start times

reap() {     # wait for whichever running group finishes first, report it and free its slot
    local i
    while :; do
        for i in "${!pids[@]}"; do
            kill -0 "${pids[$i]}" 2>/dev/null && continue
            local name="${names[$i]}" s="${started[$i]}"
            wait "${pids[$i]}"; local rc=$?
            local dt=$(( $(date +%s) - s ))
            printf '%s\t%s\t%s\n' "$name" "$rc" "$dt" >> "$LOGDIR/status.tsv"
            echo "  finished $name: exit $rc, $((dt / 60)) min $((dt % 60)) s"
            unset "pids[$i]" "names[$i]" "started[$i]"
            pids=(${pids[@]+"${pids[@]}"}); names=(${names[@]+"${names[@]}"}); started=(${started[@]+"${started[@]}"})
            return
        done
        sleep 5
    done
}

: > "$LOGDIR/status.tsv"
for g in "${GROUPS_TO_RUN[@]}"; do
    while [ "${#pids[@]}" -ge "$JOBS" ]; do reap; done
    GROUP="$g" "$JULIA" --project=. -t 1 test/runtests.jl > "$LOGDIR/$g.log" 2>&1 &
    pids+=("$!"); names+=("$g"); started+=("$(date +%s)")
    echo "  started $g (pid $!)"
done
while [ "${#pids[@]}" -gt 0 ]; do reap; done

echo
echo "group              pass   fail  error broken   wall"
bad=0; tp=0; tf=0; te=0; tb=0
while IFS=$'\t' read -r name rc dt; do
    # The top-level summary row: "Scythe.jl | Pass [Fail] [Error] [Broken] Total Time"; the
    # header line above it says which of the optional columns are present.
    hdr=$(grep -m1 '^Test Summary:' "$LOGDIR/$name.log")
    row=$(grep -m1 '^Scythe.jl ' "$LOGDIR/$name.log")
    if [ -z "$hdr" ] || [ -z "$row" ]; then
        printf '%-17s  no summary (exit %s): see %s\n' "$name" "$rc" "$LOGDIR/$name.log"
        bad=1; continue
    fi
    read -r p f e b <<< "$(awk -v hdr="$hdr" -v row="$row" 'BEGIN {
        n = split(hdr, h, "|"); m = split(row, r, "|");
        nc = split(h[2], cols, " "); split(r[2], vals, " ");
        p = 0; f = 0; e = 0; b = 0;
        for (i = 1; i <= nc; i++) {
            if (cols[i] == "Pass") p = vals[i];
            if (cols[i] == "Fail") f = vals[i];
            if (cols[i] == "Error") e = vals[i];
            if (cols[i] == "Broken") b = vals[i];
        }
        print p, f, e, b }')"
    printf '%-17s %6s %6s %6s %6s   %d min\n' "$name" "$p" "$f" "$e" "$b" "$((dt / 60))"
    tp=$((tp + p)); tf=$((tf + f)); te=$((te + e)); tb=$((tb + b))
    if [ "$rc" -ne 0 ] || [ "$f" -ne 0 ] || [ "$e" -ne 0 ]; then bad=1; fi
done < "$LOGDIR/status.tsv"
printf '%-17s %6s %6s %6s %6s   %d min wall\n' "total" "$tp" "$tf" "$te" "$tb" "$(( ($(date +%s) - t0) / 60 ))"
exit "$bad"
