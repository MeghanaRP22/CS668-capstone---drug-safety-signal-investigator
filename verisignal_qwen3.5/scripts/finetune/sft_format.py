"""One training example = one recorded model call: everything the model was sent, and the reply it gave.

Shared by make_sft_data.py (which checks the rendering) and train_lora.py (which trains on it), so both use exactly
the same text. The prompt is rendered with the model's own chat template, thinking off, as Ollama sends it
(reasoning=False in agents/common.py); the model learns only the reply.
"""
from __future__ import annotations


def hf_message(m: dict) -> dict:
    """An Ollama chat message in the form the Hugging Face chat template expects."""
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [{"type": "function", "function": {"name": t["function"]["name"],
                                                               "arguments": t["function"].get("arguments") or {}}}
                             for t in m["tool_calls"]]
    if m["role"] == "tool" and m.get("tool_name"):
        out["name"] = m["tool_name"]
    return out


EMPTY_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def render(tok, ex: dict) -> tuple[str, str]:
    """(prompt, reply) text for one example, the prompt exactly as Ollama renders it. Raises ValueError if the
    template does not split cleanly."""
    kw = {"tools": ex.get("tools") or None, "tokenize": False, "enable_thinking": False}
    prompt = tok.apply_chat_template(ex["messages"], add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(ex["messages"] + [ex["response"]], **kw)
    if not full.startswith(prompt) or not prompt.endswith(EMPTY_THINK):
        raise ValueError("the rendered reply does not extend the rendered prompt")
    reply = full[len(prompt):].rstrip("\n")
    # With thinking off, Ollama's Qwen3.5 renderer writes earlier assistant turns (the agent's own tool calls)
    # without the empty think block that the Hugging Face template adds; only the final prompt keeps it. Train on
    # what the model actually sees in the runs (checked against Ollama's prompt token counts in make_sft_data.py).
    head = prompt[: -len(EMPTY_THINK)]
    return head.replace(EMPTY_THINK, "<|im_start|>assistant\n") + EMPTY_THINK, reply


def encode(tok, ex: dict, max_len: int) -> tuple[list[int], list[int]] | None:
    """Token IDs and labels (-100 on the prompt, so only the reply is learned). None if longer than max_len."""
    prompt, reply = render(tok, ex)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    r = tok(reply, add_special_tokens=False)["input_ids"]
    if len(p) + len(r) > max_len:
        return None
    return p + r, [-100] * len(p) + r
