#!/bin/bash
# Import a model file built by build_gguf.sh into Ollama as verisignal-ARM, with the same renderer, parser and
# parameters as qwen3.5:4b-q4_K_M (so the only difference from the earlier runs is the weights).
#
#   bash scripts/finetune/import_model.sh ft   "<Google Drive share link to ft-q4_k_m.gguf>"
#   bash scripts/finetune/import_model.sh base /path/to/base-q4_k_m.gguf
#   bash scripts/finetune/import_model.sh --settings-only      (only save the settings below, while the model is there)
#
# A link is downloaded straight into Ollama's model store under the name Ollama gives a file with that checksum, so
# "ollama create" finds it already there and makes no second copy: a 2.7 GB model needs 2.7 GB of /tmp, not 5.4 GB
# (NRP allows 5 GB). A local file is imported the ordinary way (Ollama copies it).
# The renderer, parser and parameters are read from qwen3.5:4b-q4_K_M once and kept in
# results/finetune/ollama_settings.txt, so that model can be removed from Ollama afterwards to make room.
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=$1 src=${2:-}
name=verisignal-$arm
BASE_TAG=${BASE_TAG:-qwen3.5:4b-q4_K_M}
settings=results/finetune/ollama_settings.txt
mkdir -p results/finetune

if [ ! -s "$settings" ]; then
    ollama show "$BASE_TAG" >/dev/null 2>&1 || ollama pull "$BASE_TAG"
    ollama show "$BASE_TAG" --modelfile | grep -E '^(RENDERER|PARSER|PARAMETER) ' > "$settings"
fi
[ -s "$settings" ] || { echo "Could not read the settings of $BASE_TAG." >&2; exit 1; }
[ "$arm" = --settings-only ] && exit 0

if [ -f "$src" ]; then
    file=$src
    sha=$(sha256sum "$file" | cut -d' ' -f1)
else
    blobs="${OLLAMA_MODELS:?run scripts/nrp_setup.sh first}/blobs"
    mkdir -p "$blobs"
    part="$blobs/incoming-$arm.part"
    echo "== downloading $arm-q4_k_m.gguf from Google Drive"
    uvx --quiet gdown@5.2.0 --fuzzy "$src" -O "$part"
    if [ "$(head -c 4 "$part")" != GGUF ]; then
        echo "The download is not a GGUF model file (is the link shared as 'Anyone with the link'?)." >&2
        head -c 300 "$part" >&2; echo >&2; rm -f "$part"; exit 1
    fi
    sha=$(sha256sum "$part" | cut -d' ' -f1)
    file="$blobs/sha256-$sha"
    mv "$part" "$file"
fi
{ echo "FROM $file"; cat "$settings"; } > "results/finetune/Modelfile.$arm"
ollama create "$name" -f "results/finetune/Modelfile.$arm"
echo "$name: $(date -u '+%Y-%m-%d %H:%M UTC') sha256=$sha size=$(du -h "$file" | cut -f1)" | tee -a results/finetune/import_log.txt
if [[ "${OLLAMA_MODELS:-}" == /tmp/* ]]; then echo "== /tmp in use: $(du -sh /tmp 2>/dev/null | cut -f1) (NRP allows 5 GB)"; fi
