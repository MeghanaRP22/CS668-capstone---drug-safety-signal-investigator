#!/bin/bash
# Test runs of the fine-tuned model and its base-model control: all 137 test pairs at 12 months, single agent then
# multi-agent, for verisignal-ft and verisignal-base. Both arms always run on the same machine (equal hardware).
#
#   On Colab (plenty of disk; both arms at once):
#     PARALLEL_ARMS=1 FT_GGUF=/path/ft-q4_k_m.gguf BASE_GGUF=/path/base-q4_k_m.gguf bash scripts/finetune/test_models.sh
#   On NRP (5 GB of /tmp: one arm at a time; the model files are downloaded from Google Drive share links):
#     FT_GGUF="<Drive link>" BASE_GGUF="<Drive link>" bash scripts/finetune/test_models.sh
#
# The model files are built on Colab (VeriSignal_Colab_train.ipynb). On NRP only one model fits in /tmp, so each arm
# is imported just before its runs, after every other model is removed from Ollama. Each method runs in SHARDS
# processes at once (default 2; Ollama must allow that many requests per model, times the arms run at once:
# OLLAMA_NUM_PARALLEL). Everything resumes where it stopped (on NRP the model is downloaded again in a new session).
# Results: results/models/<arm>/<method>.jsonl (shards in results/models/<arm>/s<k>/), as run_model.sh writes them,
# so compare_models.py reads them the same way.
set -euo pipefail
cd "$(dirname "$0")/../.."
SHARDS=${SHARDS:-2}
ARMS=${ARMS:-ft base}
PARALLEL_ARMS=${PARALLEL_ARMS:-0}
links=results/finetune/gguf_links.txt
mkdir -p results/finetune
# Links given once are remembered for later sessions.
{ [ -n "${FT_GGUF:-}" ] && echo "ft $FT_GGUF"; [ -n "${BASE_GGUF:-}" ] && echo "base $BASE_GGUF"; [ -f "$links" ] && cat "$links"; true; } \
    | awk '!seen[$1]++' > "$links.new" && mv "$links.new" "$links"
n_tasks=$(uv run python -c "from verisignal import reference; print(len(reference.tasks((12,))))")

done_count() {   # tasks of this arm and method with a successful result, over all shards
    cat results/models/"$1"/s*/"$2".jsonl 2>/dev/null \
        | python3 -c "import sys, json; print(len({r['pair'] for r in map(json.loads, sys.stdin) if not r.get('error')}))"
}

run_arm() {
    local arm=$1 name=verisignal-$1 out=results/models/$1 link method k
    if [ "$(done_count $arm single)" -ge "$n_tasks" ] && [ "$(done_count $arm multi)" -ge "$n_tasks" ]; then
        echo "== $arm: all $n_tasks tasks done for both methods"; return 0
    fi
    link=$(awk -v a=$arm '$1 == a {print $2}' "$links")
    if [ "$PARALLEL_ARMS" = 1 ]; then
        ollama show "$name" >/dev/null 2>&1 || bash scripts/finetune/import_model.sh "$arm" "$link"
    elif ! ollama show "$name" >/dev/null 2>&1; then
        [ -n "$link" ] || { echo "No file or link for $arm-q4_k_m.gguf: set ${arm^^}_GGUF (see the notebook)." >&2; exit 1; }
        if pgrep -f "verisignal run" > /dev/null; then
            echo "Other VeriSignal runs are using Ollama; not removing models under them. Try again when they finish." >&2
            exit 1
        fi
        # Read qwen3.5:4b-q4_K_M's settings while it is still there, then make room.
        [ -s results/finetune/ollama_settings.txt ] || bash scripts/finetune/import_model.sh --settings-only
        for m in $(ollama list | awk 'NR > 1 {print $1}'); do echo "removing $m from Ollama to make room"; ollama rm "$m"; done
        bash scripts/finetune/import_model.sh "$arm" "$link"
    fi
    mkdir -p "$out"
    cp -n results/stats.jsonl "$out/" 2>/dev/null || true
    echo "model: $name  id: $(ollama list | awk -v m="$name:latest" '$1==m {print $2}')  $(date -u '+%Y-%m-%d %H:%M UTC')" >> "$out/model.txt"
    for method in single multi; do
        echo "== $(date '+%H:%M:%S') $arm $method: $(done_count $arm $method) of $n_tasks done"
        for k in $(seq 0 $((SHARDS - 1))); do
            mkdir -p "$out/s$k"
            VERISIGNAL_MODEL="$name" VERISIGNAL_RESULTS_DIR="$out/s$k" \
                uv run verisignal run "$method" --months 12 --shard "$k/$SHARDS" >> "$out/s$k/$method.log" 2>&1 &
        done
        wait
        cat "$out"/s*/"$method".jsonl > "$out/$method.jsonl"   # one file per method, for compare_models.py
        echo "== $(date '+%H:%M:%S') $arm $method: $(done_count $arm $method) of $n_tasks done"
    done
}

if [ "$PARALLEL_ARMS" = 1 ]; then
    for arm in $ARMS; do run_arm "$arm" & done
    wait
else
    for arm in $ARMS; do run_arm "$arm"; done
fi
echo "== test runs done"
