#!/bin/bash
# Run the teacher model on the training pairs and record every model call (step 1 of fine-tuning).
#
#   bash scripts/finetune/run_teacher.sh single            # all 467 training pairs, single agent
#   LIMIT=80 bash scripts/finetune/run_teacher.sh multi    # multi-agent on the first 80 pairs
#   SHARDS=3 bash scripts/finetune/run_teacher.sh single   # 3 processes in parallel (needs OLLAMA_NUM_PARALLEL>=3
#                                                          # when ollama serve starts, and spare CPU cores)
#
# The teacher is the larger Qwen3.5-9B (same family, same 4-bit build type as the 4B runs), using exactly the same
# prompts and date-locked tools as the evaluation. The training pairs come from the OMOP and EU-ADR reference sets
# with every test drug removed (scripts/finetune/build_train_pairs.py); reference.py refuses the list otherwise.
# Results and recordings go to results/finetune/teacher_s<k>/. Runs resume where they stopped.
set -eu
cd "$(dirname "$0")/../.."
method=${1:-single}
TEACHER=${TEACHER:-qwen3.5:9b-q4_K_M}
SHARDS=${SHARDS:-1}
# NRP allows 5 GB of temporary disk (/tmp) per server. Ollama (about 2 GB) plus this 6.6 GB teacher is already more
# (the teacher runs of 2026-12-02 used 8.5 GB and finished, but a server above the limit can be stopped at any time),
# so unless Ollama's models are kept in a large home folder, every other model is removed first.
if [ "${FREE_DISK:-1}" = 1 ] && [[ "${OLLAMA_MODELS:-/tmp}" == /tmp/* ]]; then
    for m in $(ollama list | awk 'NR > 1 {print $1}'); do
        [ "$m" = "$TEACHER" ] || { echo "removing $m from Ollama to make room for the teacher"; ollama rm "$m"; }
    done
fi
ollama show "$TEACHER" >/dev/null 2>&1 || ollama pull "$TEACHER"
extra=()
[ -n "${LIMIT:-}" ] && extra+=(--limit "$LIMIT")
for k in $(seq 0 $((SHARDS - 1))); do
    out=results/finetune/teacher_s$k
    mkdir -p "$out"
    echo "teacher: $TEACHER  $(date -u '+%Y-%m-%d %H:%M UTC')  shard $k/$SHARDS  method $method" >> "$out/model.txt"
    VERISIGNAL_PAIRS=data/finetune/train_pairs.csv VERISIGNAL_MODEL="$TEACHER" VERISIGNAL_RESULTS_DIR="$out" \
    VERISIGNAL_TRACE="$out/trace.jsonl" \
        uv run verisignal run "$method" --months 0 --shard "$k/$SHARDS" "${extra[@]}" > "$out/$method.log" 2>&1 &
done
echo "== $SHARDS teacher process(es) started; follow with: tail -f results/finetune/teacher_s0/$method.log"
wait
echo "== teacher done: $(cat results/finetune/teacher_s*/"$method".jsonl 2>/dev/null | grep -vc '"error"') results"
