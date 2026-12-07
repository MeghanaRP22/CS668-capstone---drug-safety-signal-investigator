# Python environment for training and model conversion (source it: `source scripts/finetune/ft_env.sh`).
# It lives in $FT_DIR: /content/ft on Google Colab; on NRP, ~/scratch once the home folder has been enlarged.
#
# It has its own Python 3.12 and PyTorch, not the server's: the server image has PyTorch 2.5.1, but transformers 5
# (needed for Qwen3.5) requires PyTorch 2.6 or newer and flash-linear-attention (fast kernels for Qwen3.5's linear
# attention layers) 2.7 or newer. The download caches go to $FT_DIR as well, since PyTorch alone is about 3 GB.
FT=${FT_DIR:-/tmp/ft}
if [[ "$FT" == /tmp/* ]] && [ -z "${ALLOW_TMP:-}" ]; then
    echo "ERROR: not enough scratch space. Training and model conversion need about 60 GB, but NRP allows only 5 GB" \
         "in /tmp. Train on Google Colab instead (VeriSignal_Colab_train.ipynb), or ask NRP support to enlarge" \
         "your home folder to 100 GB and run cell 2 again: the files then go to ~/scratch." >&2
    return 1 2>/dev/null || exit 1
fi
mkdir -p "$FT"
export HF_HOME="$FT/hf"   # Hugging Face download caches: keep the 9 GB base-model download out of the home folder
if [ ! -f "$FT/env/.ready" ]; then
    echo "== Building the training environment in $FT/env (about 3 GB download)"
    rm -rf "$FT/env"
    export UV_CACHE_DIR="$FT/uv-cache"
    uv venv -q --python 3.12 "$FT/env"
    uv pip install -q --python "$FT/env/bin/python" "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu126
    uv pip install -q --python "$FT/env/bin/python" "transformers==5.22.1" "peft==0.22.0" "accelerate>=1.10" \
        "huggingface_hub[cli]>=1.0" "flash-linear-attention==0.6.0" sentencepiece safetensors numpy \
        protobuf pyyaml tqdm requests   # the last four for llama.cpp's converter
    unset UV_CACHE_DIR
    # The GPU must work with this PyTorch build before anything else runs.
    "$FT/env/bin/python" -c "import torch; x = torch.randn(256, 256, device='cuda'); assert torch.isfinite(x @ x).all()" \
        && touch "$FT/env/.ready" || echo "ERROR: PyTorch $("$FT/env/bin/python" -c 'import torch; print(torch.__version__)') cannot use the GPU here" >&2
fi
export PATH="$FT/env/bin:$PATH"
python -c "import torch, transformers, peft, importlib.util as u; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| fast kernels', bool(u.find_spec('fla')), '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
