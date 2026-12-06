#!/bin/bash
# Run VeriSignal methods with another model on the 60-task pilot sample, keeping its results in their own folder.
#
#   bash scripts/run_model.sh LABEL OLLAMA_TAG [METHOD ...]        (default methods: single multi)
#
#   bash scripts/run_model.sh qwen25_3b    qwen2.5:3b
#   bash scripts/run_model.sh qwen25_3b_ft dsi-qwen25-3b-ft         (Meghana's fine-tuned model, once registered)
#
# Results go to results/models/LABEL/<method>.jsonl, so they never mix with the main results. The statistics
# baseline is copied in, so every folder can be analysed on its own. Same sample as every other pilot arm:
# 30 true warnings + 30 negative controls at 12 months, seed 7. Runs resume where they stopped.
#
# FULL=1 runs all 137 pairs at 12 months instead of the 60-task sample (used for the fine-tuning comparison:
#   FULL=1 bash scripts/run_model.sh ft   verisignal-ft   single multi
#   FULL=1 bash scripts/run_model.sh base verisignal-base single multi).
set -eu
cd "$(dirname "$0")/.."
label=$1; tag=$2; shift 2
methods=${*:-single multi}
scope=(--sample 30)
[ "${FULL:-0}" = 1 ] && scope=()
out=results/models/$label
mkdir -p "$out"
cp -n results/stats.jsonl "$out/" 2>/dev/null || true
ollama show "$tag" >/dev/null 2>&1 || { echo "Ollama has no model '$tag'. Pull or create it first." >&2; exit 1; }
echo "model: $tag  id: $(ollama list | awk -v m="$tag" '$1==m {print $2}')  $(date -u '+%Y-%m-%d %H:%M UTC')" >> "$out/model.txt"
for m in $methods; do
    echo "== $(date '+%H:%M:%S') $label: $m"
    VERISIGNAL_MODEL="$tag" VERISIGNAL_RESULTS_DIR="$out" uv run verisignal run "$m" --months 12 "${scope[@]}"
done
echo "== done: $out"
