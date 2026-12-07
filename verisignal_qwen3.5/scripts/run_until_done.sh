#!/bin/bash
# Keep one method's run going until every (pair, cut-off) task has a result.
#
#   scripts/run_until_done.sh single          # or multi, no_tools, stats, single_blind, multi_blind
#   MAX_ATTEMPTS=8 STALL_MINUTES=30 scripts/run_until_done.sh multi
#
# Each attempt resumes where the last stopped and retries failed tasks. A watchdog restarts the run if no new
# result is written for STALL_MINUTES. On a Mac, caffeinate keeps it from idle-sleeping (a closed lid still sleeps).
# Also runs on Linux (e.g. NRP JupyterHub), where caffeinate is skipped.
# Progress goes to results/<method>_run.log; the final line starts with "FINISHED" or "GAVE UP".
set -u
cd "$(dirname "$0")/.."

method=${1:-single}
max_attempts=${MAX_ATTEMPTS:-6}
stall_minutes=${STALL_MINUTES:-20}
log=results/${method}_run.log
out=results/${method}.jsonl

note() { echo "== $(date '+%Y-%m-%d %H:%M:%S') $*" >> "$log"; }
count_done() { uv run python -c "from verisignal.evaluate import _done; print(len(_done('$method')))"; }
# Mac-only tools: use them when present, fall back to the Linux forms otherwise.
if command -v caffeinate >/dev/null 2>&1; then awake="caffeinate -i"; else awake=""; fi
mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }  # GNU first: GNU "stat -f" means something else
stop_run() {
    pkill -f "verisignal run ${method}( |$)" 2>/dev/null  # anchored: "single" must not stop "single_blind"
    pkill -f "verisignal.mcp_server" 2>/dev/null
}
trap 'stop_run; note "supervisor stopped"; exit 1' INT TERM

total=$(uv run python -c "from verisignal import reference; print(len(reference.tasks()))")

for attempt in $(seq 1 "$max_attempts"); do
    n=$(count_done)
    if [ "$n" -ge "$total" ]; then break; fi
    note "attempt $attempt of $max_attempts: $n of $total done"
    start=$(date +%s)
    $awake uv run verisignal run "$method" >> "$log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 60
        last=$(mtime "$out")
        [ "$last" -lt "$start" ] && last=$start
        if [ $(( ($(date +%s) - last) / 60 )) -ge "$stall_minutes" ]; then
            note "no new result for $stall_minutes minutes; restarting"
            stop_run
            break
        fi
    done
    wait "$pid" 2>/dev/null
done

n=$(count_done)
if [ "$n" -ge "$total" ]; then
    note "FINISHED: $n of $total done"
else
    note "GAVE UP after $max_attempts attempts: $n of $total done"
fi
