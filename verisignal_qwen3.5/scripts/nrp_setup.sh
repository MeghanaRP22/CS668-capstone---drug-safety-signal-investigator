#!/bin/bash
# Set up VeriSignal on an NRP JupyterHub GPU server (Linux, no admin rights needed).
# Run it from a JupyterHub terminal at the start of every session:
#
#   cd ~/verisignal && bash scripts/nrp_setup.sh
#
# What it does:
#   1. Installs uv (Python tool) into ~/.local/bin if it is missing. This stays between sessions.
#   2. Installs Ollama, pinned to the version used on the Mac, into a scratch folder (default /tmp/ollama).
#      Ollama plus the 4 GB model do not fit in the 5 GB persistent home folder, so they live on the
#      server's temporary disk and are reinstalled each session (a few minutes).
#   3. Starts "ollama serve" in the background and pulls the model.
#   4. Checks the model runs on the GPU (not the CPU) and records the GPU, Ollama version and model ID in
#      results/nrp_hardware.txt, for the paper.
#   5. Installs the Python packages from uv.lock and writes .nrp_env, which every new terminal sources.
#
# Model: the Mac's qwen3.5:4b is in NVFP4, a 4-bit format that needs a Blackwell GPU. NRP's A10 is an Ampere GPU,
# where Ollama would fall back to the CPU, so the default here is the standard 4-bit build, qwen3.5:4b-q4_K_M.
# Use one tag for every method. For the 8-bit quantization check: VERISIGNAL_MODEL=qwen3.5:4b-q8_0.
#
# Settings you can override: OLLAMA_VERSION, SCRATCH, OLLAMA_DIR, FT_DIR, VERISIGNAL_MODEL.
set -euo pipefail
cd "$(dirname "$0")/.."

OLLAMA_VERSION=${OLLAMA_VERSION:-0.40.16}
# Scratch space for Ollama and its models (and for fine-tuning files, if this server ever has room for them). NRP allows
# 5 GB of temporary disk (/tmp) per server and asks for anything larger to go in the home folder. Ollama (about 2 GB)
# plus the 4B model (3.4 GB) is slightly more, so step 3 removes the GPU libraries Ollama does not use. Once NRP has
# enlarged the home folder (15 GB or more free), everything goes to ~/scratch instead and stays between sessions.
home_free_gb=$(( $(df -Pk "$HOME" | awk 'NR == 2 {print $4}') / 1048576 ))
if [ -z "${SCRATCH:-}" ]; then
    if [ -d "$HOME/scratch" ] || [ "$home_free_gb" -ge 15 ]; then SCRATCH="$HOME/scratch"; else SCRATCH=/tmp; fi
fi
OLLAMA_DIR=${OLLAMA_DIR:-$SCRATCH/ollama}
FT_DIR=${FT_DIR:-$SCRATCH/ft}
MODEL=${VERISIGNAL_MODEL:-qwen3.5:4b-q4_K_M}
export OLLAMA_MODELS="$OLLAMA_DIR/models"
export OLLAMA_HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}   # with http://, as config.py passes it to ChatOllama
export PATH="$HOME/.local/bin:$OLLAMA_DIR/bin:$PATH"
# Ollama's own default context length grows with the GPU's memory (very large on an 80 GB A100). Our runs always ask
# for VERISIGNAL_NUM_CTX tokens, so make that the default too: a request without num_ctx (like the test reply below)
# then cannot load the model with a much larger context, whose cache may spill into the server's 16 GB of memory.
export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-${VERISIGNAL_NUM_CTX:-16384}}

say() { echo "== $*"; }

say "GPU check"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "No nvidia-smi found. Restart the server and choose 1 GPU on the JupyterHub start page." >&2
    exit 1
fi

say "Free space: home and $(dirname "$OLLAMA_DIR")"
df -h "$HOME" "$(dirname "$OLLAMA_DIR")" | sed 1d

# 1. uv
if ! command -v uv >/dev/null 2>&1; then
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# 2. Ollama (official GitHub release archive; recent releases ship .tar.zst, older ones .tgz)
if [ ! -x "$OLLAMA_DIR/bin/ollama" ] || ! "$OLLAMA_DIR/bin/ollama" --version 2>/dev/null | grep -q "$OLLAMA_VERSION"; then
    say "Installing Ollama $OLLAMA_VERSION into $OLLAMA_DIR"
    mkdir -p "$OLLAMA_DIR"
    base="https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/ollama-linux-amd64"
    if curl -fsLI "$base.tar.zst" >/dev/null; then
        curl -fL -o "$OLLAMA_DIR/ollama.tar.zst" "$base.tar.zst"
        if command -v zstd >/dev/null 2>&1; then
            zstd -dc "$OLLAMA_DIR/ollama.tar.zst" | tar -x -C "$OLLAMA_DIR"
        else   # no zstd tool on the server: unpack with Python's zstandard package instead
            uv run --no-project --with zstandard python -c "import sys,zstandard,tarfile; f=open(sys.argv[1],'rb'); tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f),mode='r|').extractall(sys.argv[2])" "$OLLAMA_DIR/ollama.tar.zst" "$OLLAMA_DIR"
        fi
        rm -f "$OLLAMA_DIR/ollama.tar.zst"
    elif curl -fsLI "$base.tgz" >/dev/null; then
        curl -fL "$base.tgz" | tar -xz -C "$OLLAMA_DIR"
    else
        echo "Could not find Ollama $OLLAMA_VERSION for Linux. Set OLLAMA_VERSION to another release." >&2
        exit 1
    fi
fi
ollama --version

# 3. Start the server once, then pull the model.
# It must run in its own session (setsid). Started from a notebook cell, it would otherwise share the kernel's process
# group, and stopping a cell or restarting the kernel sends that whole group SIGINT: Ollama then shuts down, together
# with any model download in progress. An Ollama started the old way is restarted in its own session.
pid=$(pgrep -f "ollama serve" | head -1 || true)
if [ -n "$pid" ] && [ "$(ps -o sid= -p "$pid" | tr -d ' ')" != "$pid" ]; then
    say "Restarting ollama serve in its own session (so stopping a notebook cell cannot stop it)"
    kill "$pid"
    for _ in $(seq 1 20); do curl -fs "$OLLAMA_HOST/api/version" >/dev/null 2>&1 || break; sleep 1; done
fi
if ! curl -fs "$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
    say "Starting ollama serve (log: $OLLAMA_DIR/serve.log)"
    setsid nohup ollama serve > "$OLLAMA_DIR/serve.log" 2>&1 < /dev/null &
    for _ in $(seq 1 30); do
        curl -fs "$OLLAMA_HOST/api/version" >/dev/null 2>&1 && break
        sleep 1
    done
fi
say "Pulling $MODEL"
ollama pull "$MODEL"

# 4. Does it run on the GPU? Record the hardware.
say "Test reply (first load takes a moment)"
curl -fs "$OLLAMA_HOST/api/generate" -d "{\"model\": \"$MODEL\", \"prompt\": \"Say OK.\", \"stream\": false,
    \"think\": false, \"options\": {\"num_predict\": 64, \"num_ctx\": $OLLAMA_CONTEXT_LENGTH}}" \
    | python3 -c "import sys,json; r=json.load(sys.stdin); print('reply:', r['response'].strip()[:60]); print(f\"speed: {r['eval_count']/r['eval_duration']*1e9:.0f} tokens/s\")"
ollama ps
if ollama ps | grep -q "CPU"; then
    echo "WARNING: the model is (partly) on the CPU, so runs will be slow. Try another tag, e.g." >&2
    echo "  VERISIGNAL_MODEL=qwen3.5:4b-q8_0 bash scripts/nrp_setup.sh" >&2
fi
# Ollama's download carries GPU libraries for more than one CUDA version, but the running model loaded only one set.
# In /tmp (5 GB allowed), remove the sets it did not load, read from the files the model's runner has open. If that
# cannot be read (or the model is not on the GPU), nothing is removed.
if [[ "$OLLAMA_DIR" == /tmp/* ]]; then
    used=$(for p in $(pgrep -f "llama-server|ollama runner"); do cat "/proc/$p/maps" 2>/dev/null; done \
        | grep -o "$OLLAMA_DIR/lib/ollama/[^/ ]*/" | sort -u || true)
    if [ -n "$used" ]; then
        for d in "$OLLAMA_DIR"/lib/ollama/*/; do
            grep -qxF "$d" <<< "$used" || { say "Removing unused GPU library $(basename "$d") ($(du -sh "$d" | cut -f1))"; rm -rf "$d"; }
        done
    fi
    say "/tmp in use: $(du -sh /tmp 2>/dev/null | cut -f1) (NRP allows 5 GB)"
fi
id=$(ollama list | awk -v m="$MODEL" '$1==m {print $2}')
mkdir -p results
{
    echo "date: $(date -u '+%Y-%m-%d %H:%M UTC')"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
    echo "ollama: $(ollama --version 2>&1 | tail -1)"
    echo "model: $MODEL  id: $id"
    echo "memory limit: $(awk '{printf "%.1f GB", $1/2^30}' /sys/fs/cgroup/memory.max 2>/dev/null)  cpus: $(nproc)  context: $OLLAMA_CONTEXT_LENGTH"
    echo "scratch: $SCRATCH (home free: $home_free_gb GB)"
    ollama ps | sed 1d | awk '{print "loaded: " $0}'
} | tee -a results/nrp_hardware.txt

# 5. Python packages
say "Installing Python packages"
uv sync --frozen

cat > .nrp_env <<ENV
export PATH="\$HOME/.local/bin:$OLLAMA_DIR/bin:\$PATH"
export OLLAMA_HOST=$OLLAMA_HOST OLLAMA_MODELS=$OLLAMA_MODELS VERISIGNAL_MODEL=$MODEL FT_DIR=$FT_DIR
ENV
say "Ready. In every terminal (this one included), first run:"
echo "  cd ~/verisignal && source .nrp_env"
echo "Then start a run, for example:"
echo "  bash scripts/run_until_done.sh multi"
