#!/bin/bash
# Build verisignal-ft and verisignal-base and import them into Ollama on one machine (only where there is about 40 GB of
# free disk, e.g. NRP once the home folder has been enlarged; otherwise build on Colab and use test_models.sh):
#
#   bash scripts/finetune/export_ollama.sh
#
# Builds both model files with build_gguf.sh, imports them with import_model.sh, then runs one task with each
# through the real pipeline (tool calls must work). Needs ollama serve running (scripts/nrp_setup.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
FT=${FT_DIR:-/tmp/ft}
OUT="$FT" bash scripts/finetune/build_gguf.sh
for arm in ft base; do
    bash scripts/finetune/import_model.sh "$arm" "$FT/$arm-q4_k_m.gguf"
done

echo "== 4. Smoke test: one task each, through the real pipeline (tool calls must work)"
for arm in ft base; do
    out="$FT/smoke-$arm"; rm -rf "$out"
    VERISIGNAL_MODEL="verisignal-$arm" VERISIGNAL_RESULTS_DIR="$out" uv run verisignal run single --months 12 --limit 1 | tail -1
    uv run python -c "import json,sys; r=json.loads(open('$out/single.jsonl').readline()); sys.exit('verisignal-$arm: FAILED ' + str(r.get('error'))) if r.get('error') or not r.get('tool_calls') else print('verisignal-$arm: OK,', r['tool_calls'], 'tool calls, verdict', r['report']['verdict'])"
done
echo "== done. Evaluate with: FULL=1 bash scripts/run_model.sh ft verisignal-ft single multi"
