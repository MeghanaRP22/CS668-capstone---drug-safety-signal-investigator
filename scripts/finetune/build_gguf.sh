#!/bin/bash
# Build the two model files for Ollama from the Hugging Face weights of Qwen/Qwen3.5-4B (on Colab, or any GPU machine
# with about 40 GB of free disk):
#
#   ADAPTER=path/to/lora/adapter OUT=path/to/output bash scripts/finetune/build_gguf.sh
#
#   ft-q4_k_m.gguf    base + our LoRA adapter, merged      (becomes verisignal-ft in Ollama)
#   base-q4_k_m.gguf  base alone, the control              (becomes verisignal-base)
#
# Both go through exactly the same steps: load and save with transformers, convert to GGUF with llama.cpp (pinned
# release), quantize to Q4_K_M. So "fine-tuned vs base" differs only in the adapter. (Ollama's own qwen3.5:4b-q4_K_M
# may be quantized slightly differently, so the earlier A100 runs are not the control for this comparison.)
# A file already in OUT is not built again if export_log.txt says it was built with this llama.cpp version; otherwise
# it is rebuilt. OUT/export_log.txt records each file's date, adapter, llama.cpp version and SHA-256 checksum.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/finetune/ft_env.sh
FT=${FT_DIR:-/tmp/ft}
ADAPTER=${ADAPTER:-results/finetune/lora/adapter}
OUT=${OUT:-$FT}
# The converter must be the llama.cpp version that Ollama itself runs (Ollama 0.40.16 builds llama.cpp b12177: its
# LLAMA_CPP_VERSION file). Newer converters write Qwen3.5's linear-attention weights in a fused layout
# (ssm_beta_alpha, attn_qkv_gate) that Ollama 0.40.16 cannot load ("tensor 'blk.0.ssm_beta.weight' not found").
LLAMA_TAG=${LLAMA_TAG:-b12177}
mkdir -p "$OUT"

[ -f "$ADAPTER/adapter_config.json" ] || { echo "No adapter at $ADAPTER. Train first (train_lora.py train)." >&2; exit 1; }

echo "== 1. Base weights (Qwen/Qwen3.5-4B, about 9 GB)"
[ -f "$FT/base/config.json" ] || hf download Qwen/Qwen3.5-4B --local-dir "$FT/base"

echo "== 2. llama.cpp $LLAMA_TAG (converter and quantizer)"
LLAMA_SRC="$FT/llama.cpp-$LLAMA_TAG" LLAMA_BIN="$FT/llama-bin-$LLAMA_TAG"
if [ ! -d "$LLAMA_SRC" ]; then
    git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
fi
if [ ! -d "$LLAMA_BIN" ]; then
    mkdir -p "$LLAMA_BIN"
    curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz" \
        | tar -xz -C "$LLAMA_BIN"
fi
QUANT=$(find "$LLAMA_BIN" -name llama-quantize -type f | head -1)
export LD_LIBRARY_PATH="$(dirname "$QUANT"):${LD_LIBRARY_PATH:-}"

for arm in ft base; do
    if [ -s "$OUT/$arm-q4_k_m.gguf" ] && tail -1 <(grep "^$arm-q4_k_m.gguf:" "$OUT/export_log.txt" 2>/dev/null) \
            | grep -q "llama.cpp=$LLAMA_TAG "; then
        echo "== 3. $arm: already built with llama.cpp $LLAMA_TAG ($OUT/$arm-q4_k_m.gguf)"; continue
    fi
    adapter=$([ "$arm" = ft ] && echo "$ADAPTER" || echo none)
    echo "== 3. $arm: merge, convert, quantize"
    rm -rf "$FT/merged-$arm"
    python scripts/finetune/train_lora.py merge --base "$FT/base" --adapter "$adapter" --out "$FT/merged-$arm"
    python "$LLAMA_SRC/convert_hf_to_gguf.py" "$FT/merged-$arm" --outtype bf16 --outfile "$FT/$arm-bf16.gguf"
    "$QUANT" "$FT/$arm-bf16.gguf" "$FT/$arm-q4_k_m.gguf" Q4_K_M > "$FT/$arm-quantize.log" 2>&1
    rm -rf "$FT/merged-$arm" "$FT/$arm-bf16.gguf"   # about 17 GB per model, no longer needed
    sha=$(sha256sum "$FT/$arm-q4_k_m.gguf" | cut -d' ' -f1)
    if ! [ "$OUT" -ef "$FT" ]; then
        mv "$FT/$arm-q4_k_m.gguf" "$OUT/$arm-q4_k_m.gguf.part"
        mv "$OUT/$arm-q4_k_m.gguf.part" "$OUT/$arm-q4_k_m.gguf"   # complete files only
        sync
        # The copy must be byte-for-byte the file just built (on Google Drive, a copy read back too early once was not).
        copied=$(sha256sum "$OUT/$arm-q4_k_m.gguf" | cut -d' ' -f1)
        if [ "$copied" != "$sha" ]; then
            echo "ERROR: $OUT/$arm-q4_k_m.gguf is not the file just built (sha256 ${copied:0:12} instead of ${sha:0:12})." \
                 "Delete it and run this again." >&2
            exit 1
        fi
    fi
    echo "$arm-q4_k_m.gguf: $(date -u '+%Y-%m-%d %H:%M UTC') adapter=$adapter llama.cpp=$LLAMA_TAG sha256=$sha" \
        | tee -a "$OUT/export_log.txt"
done
ls -lh "$OUT"/*-q4_k_m.gguf
