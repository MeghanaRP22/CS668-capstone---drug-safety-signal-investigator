#!/bin/bash
# 2026-11-17: re-run the 87 zero-report single-agent tasks with the fixed report_counts tool, then the blinded
# single agent on all 411 tasks, then the drug-guess leak check. Each step resumes if restarted.
cd "$(dirname "$0")/.."
scripts/run_until_done.sh single
scripts/run_until_done.sh single_blind
caffeinate -i uv run verisignal guess single_blind >> results/single_blind_guess.log 2>&1
echo "== $(date '+%Y-%m-%d %H:%M:%S') ALL DONE" >> results/single_blind_guess.log
