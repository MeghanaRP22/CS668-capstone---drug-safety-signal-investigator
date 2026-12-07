#!/bin/bash
# Draft #2 runs on the NRP A10, in priority order. Every run resumes where it stopped, so after a disconnect or the
# 6-hour limit just start this script again (after scripts/nrp_setup.sh in a new server).
#
#   cd ~/verisignal && source .nrp_env && nohup bash scripts/a10_draft2.sh > results/a10_draft2.log 2>&1 &
#
# 1-3: the stratified pilot (30 true warnings + 30 negative controls at 12 months, seed 7), the same sample as on
#      the laptop: multi-agent, single agent and the model alone, so all three share one GPU and one model file.
# 4-5: then the rest of the 137 pairs at 12 months, multi-agent first.
set -u
cd "$(dirname "$0")/.."
step() { echo "== $(date '+%H:%M:%S') $*"; }

step "1/5 multi-agent, pilot sample";  uv run verisignal run multi    --months 12 --sample 30
step "2/5 single agent, pilot sample"; uv run verisignal run single   --months 12 --sample 30
step "3/5 model alone, pilot sample";  uv run verisignal run no_tools --months 12 --sample 30
step "4/5 multi-agent, all pairs at 12 months"; uv run verisignal run multi  --months 12
step "5/5 single agent, all pairs at 12 months"; uv run verisignal run single --months 12
step "done"
