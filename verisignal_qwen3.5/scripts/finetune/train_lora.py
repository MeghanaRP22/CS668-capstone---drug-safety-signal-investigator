"""LoRA fine-tuning of Qwen3.5-4B on the checked teacher examples, and merging the result (on a GPU: Colab or NRP).

    python scripts/finetune/train_lora.py train --base $FT_DIR/base --data data/finetune/sft --out results/finetune/lora
    python scripts/finetune/train_lora.py merge --base $FT_DIR/base --adapter results/finetune/lora/adapter --out $FT_DIR/merged-ft
    python scripts/finetune/train_lora.py merge --base $FT_DIR/base --adapter none --out $FT_DIR/merged-base

16-bit LoRA, not QLoRA: Unsloth's Qwen3.5 guide advises against 4-bit (QLoRA) training for this model family
because its quantization error is higher than usual. Only small adapter matrices are trained (rank 16) on the
language model's attention and feed-forward projections; the original weights and the vision encoder stay frozen.
Loss is computed on the model's replies only, and the output layer is applied only where a reply token is predicted
(see reply_loss), so a 24 GB GPU is enough as well as an A100.

Training computes in bfloat16, which needs an Ampere or newer GPU (A100, L4, A10, L40S, H100). On an older GPU without
it (Colab's free T4) it falls back to float16 with loss scaling, the usual way to keep small gradients from rounding
to zero; this fallback is untested with Qwen3.5. Merging always uses bfloat16, the format the weights are published in.

"merge" folds the adapter into the weights and saves a full model for conversion to Ollama. With --adapter none it
loads and saves the base model through exactly the same code, so the base-model control arm goes through the same
conversion and quantization as the fine-tuned model.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_format import encode  # noqa: E402

TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def load_base(path: str, device: str = "cuda", dtype=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype or torch.bfloat16, device_map={"": device})
    return tok, model


def compute_dtype():
    """bfloat16 on GPUs that support it natively (compute capability 8.0 or newer), otherwise float16."""
    import torch
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def reply_loss(model, x, y):
    """Mean next-token loss over the reply tokens: the same value as the model's own loss with labels=y (shifted by
    one, prompt positions ignored), but the output layer is applied only at the positions that predict a reply token.
    With Qwen3.5's 248,320-token vocabulary, scores for every position of an 8,192-token example would take about
    8 GB on their own; the replies are a few hundred tokens. Returns (loss, number of tokens scored)."""
    import torch.nn.functional as F
    dev = next(model.parameters()).device
    x, y = x.to(dev), y.to(dev)
    pos = (y[0, 1:] != -100).nonzero(as_tuple=True)[0]           # position p predicts the reply token at p + 1
    logits = model(input_ids=x, logits_to_keep=pos).logits[0]      # (len(pos), vocabulary)
    return F.cross_entropy(logits.float(), y[0, pos + 1]), len(pos)


def train(a) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    torch.manual_seed(a.seed)
    dtype = compute_dtype()
    print(f"GPU {torch.cuda.get_device_name(0)}: computing in {str(dtype).replace('torch.', '')}", flush=True)
    tok, model = load_base(a.base, dtype=dtype)
    if dtype == torch.float16:   # values beyond float16's range would have become infinite when loading
        bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
        if bad:
            raise SystemExit(f"{len(bad)} weight tensors overflow float16 (e.g. {bad[0]}): use a GPU with bfloat16.")
    rows = {s: [json.loads(l) for l in (Path(a.data) / f"{s}.jsonl").read_text().splitlines()] for s in ("train", "val")}
    data, skipped = {}, {}
    for s, rs in rows.items():
        enc = [encode(tok, r, a.max_len) for r in rs]
        data[s] = [(torch.tensor([ids]), torch.tensor([lab])) for e in enc if e for ids, lab in [e]]
        skipped[s] = sum(e is None for e in enc)
    print(f"examples: train {len(data['train'])}, validation {len(data['val'])} "
          f"(longer than {a.max_len} tokens, skipped: {skipped})", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none",
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        raise SystemExit("LoRA matched no layers; check the module names with model.named_modules().")
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)   # loss scaling: float16 only
    steps = math.ceil(len(data["train"]) / a.accum) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)

    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for x, y in data["val"]:
                with torch.autocast("cuda", dtype=dtype):
                    loss, k = reply_loss(model, x, y)
                tot, n = tot + loss.item() * k, n + k   # weighted by the tokens scored in each example
        model.train()
        return tot / max(n, 1)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {"config": vars(a), "examples": {k: len(v) for k, v in data.items()}, "skipped": skipped,
           "lora_layers": n_lora, "epochs": []}
    # Before training, on the shortest example (full scores for one short example fit anywhere): reply_loss must
    # equal the model's own loss with labels, or the training objective is not what it should be.
    x, y = min(data["val"] or data["train"], key=lambda e: e[0].shape[1])
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        mine = reply_loss(model, x, y)[0].item()
        ref = model(input_ids=x.cuda(), labels=y.cuda()).loss.item()
    model.train()
    log["loss_check"] = {"reply_loss": mine, "model_loss": ref, "tokens": int(x.shape[1])}
    print(f"loss check on a {x.shape[1]}-token example: reply_loss {mine:.5f}, model's own loss {ref:.5f}", flush=True)
    if abs(mine - ref) > 1e-3 * max(1.0, abs(ref)):
        raise SystemExit("reply_loss differs from the model's own loss: not training.")
    best = val_loss()
    log["val_loss_before"] = best
    print(f"before training: validation loss {best:.4f}", flush=True)
    best_epoch, rng, t0 = 0, random.Random(a.seed), time.time()
    model.train()
    for epoch in range(1, a.epochs + 1):
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        run = 0.0
        for i, j in enumerate(order, 1):
            x, y = data["train"][j]
            with torch.autocast("cuda", dtype=dtype):
                loss, _ = reply_loss(model, x, y)
            scaler.scale(loss / a.accum).backward()
            run += loss.item()
            if i % a.accum == 0 or i == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad()
            if i % 100 == 0:
                print(f"  epoch {epoch} {i}/{len(order)} train loss {run / i:.4f} {(time.time() - t0) / 60:.1f} min",
                      flush=True)
        vl = val_loss()
        log["epochs"].append({"epoch": epoch, "train_loss": run / len(order), "val_loss": vl,
                              "minutes": round((time.time() - t0) / 60, 1)})
        print(f"epoch {epoch}: train loss {run / len(order):.4f}, validation loss {vl:.4f}", flush=True)
        model.save_pretrained(out / f"epoch{epoch}")
        if vl < best:
            best, best_epoch = vl, epoch
            model.save_pretrained(out / "adapter")
    # The adapter kept is the epoch with the lowest validation loss (validation drugs only, never test drugs).
    log["chosen_epoch"] = best_epoch
    if best_epoch == 0:
        print("WARNING: no epoch beat the untrained model on validation loss; saving the last epoch anyway.")
        model.save_pretrained(out / "adapter")
        log["chosen_epoch"] = a.epochs
    tok.save_pretrained(out / "adapter")
    import peft
    import transformers
    log["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                       "gpu": torch.cuda.get_device_name(0), "dtype": str(dtype).replace("torch.", "")}
    (out / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(f"chosen epoch {log['chosen_epoch']}; adapter in {out / 'adapter'}; log in {out / 'train_log.json'}")


def merge(a) -> None:
    import shutil
    tok, model = load_base(a.base, device="cuda")   # on the GPU: a 12-16 GB machine has no room for 9 GB of weights in RAM
    if a.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    out = Path(a.out)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    for f in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        if (Path(a.base) / f).exists() and not (out / f).exists():
            shutil.copy(Path(a.base) / f, out / f)
    print(f"saved {'merged fine-tuned' if a.adapter != 'none' else 'base (control)'} model to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--base", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=int, default=32)
    t.add_argument("--accum", type=int, default=16, help="examples per optimizer step")
    t.add_argument("--max-len", type=int, default=8192)
    t.add_argument("--seed", type=int, default=7)
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--adapter", required=True, help="adapter folder, or 'none' for the base-model control")
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else merge(a)


if __name__ == "__main__":
    main()
