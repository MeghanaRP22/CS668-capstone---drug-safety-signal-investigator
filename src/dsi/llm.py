"""Talk to the language model (Qwen2.5-3B running in Ollama on this laptop) - DSI-35.

Every agent uses these two functions:
    ask(prompt)                      -> plain text answer
    ask_json(prompt, required=[...]) -> answer as a Python dict (checked, retried if broken)

Why our own small helper instead of a big library?
    - One place to set the rules for EVERY agent: temperature 0 (same question -> same answer),
      fixed seed, time limit, retries.
    - Easy to swap the model later: the fine-tuned model is just DSI_MODEL=dsi-qwen.

Quick check:   python -m dsi.llm
"""
from __future__ import annotations

import json
import os
import time

import requests

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"   # Ollama listens here on your Mac


class LLMError(RuntimeError):
    """The model could not give a usable answer."""


def model_name() -> str:
    return os.getenv("DSI_MODEL", DEFAULT_MODEL)


def host() -> str:
    return os.getenv("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")


def is_available() -> bool:
    """True if Ollama is running and our model is downloaded."""
    try:
        r = requests.get(f"{host()}/api/tags", timeout=5)
        names = [m["name"] for m in r.json().get("models", [])]
        return any(n == model_name() or n.startswith(model_name() + ":") for n in names)
    except requests.RequestException:
        return False


def chat(messages: list[dict], json_mode: bool = False, timeout: int = 300) -> str:
    """Send a conversation to the model and return its reply text.

    messages look like: [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
    """
    body = {
        "model": model_name(),
        "messages": messages,
        "stream": False,                       # wait for the full answer
        "options": {"temperature": 0,          # no randomness: repeatable experiments
                    "seed": 42,
                    "num_ctx": 4096},          # how much text it can read at once (fits 8 GB)
    }
    if json_mode:
        body["format"] = "json"                # Ollama forces the reply to be valid JSON
    try:
        r = requests.post(f"{host()}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
    except requests.RequestException as exc:
        raise LLMError(f"Could not reach Ollama at {host()} - is the llama app running? ({exc})") from exc
    return r.json()["message"]["content"]


def ask(prompt: str, system: str | None = None) -> str:
    """One question -> one plain-text answer."""
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    return chat(messages).strip()


def ask_json(prompt: str, system: str | None = None, required: list[str] | None = None,
             retries: int = 2) -> dict:
    """One question -> answer as a dict. Retries if the JSON is broken or a key is missing.

    Small models sometimes forget a field. Instead of crashing, we tell the model what was
    wrong and ask again (at most `retries` extra times).
    """
    required = required or []
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    problem = ""
    for attempt in range(retries + 1):
        reply = chat(messages, json_mode=True)
        try:
            data = json.loads(reply)
            if not isinstance(data, dict):
                raise ValueError("the answer must be a JSON object { ... }")
            missing = [k for k in required if k not in data]
            if missing:
                raise ValueError(f"missing keys: {missing}")
            return data
        except ValueError as exc:            # json.JSONDecodeError is a ValueError too
            problem = str(exc)
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"That answer was not usable ({problem}). "
                                            f"Reply again with ONLY a JSON object containing: {required}."},
            ]
            time.sleep(0.5 * attempt)
    raise LLMError(f"No usable JSON after {retries + 1} tries: {problem}")


if __name__ == "__main__":
    print("Model:", model_name(), "| Ollama running with this model:", is_available())

    print("\n1) Plain text:")
    print(ask("In one sentence, what is a drug safety signal?"))

    print("\n2) JSON (what our agents will use):")
    answer = ask_json(
        "A drug has 42 adverse event reports for aortic aneurysm, ROR 1.83 (95% CI 1.35-2.47). "
        "Is the lower confidence limit above 1? Give a short reason.",
        system="You are a careful drug safety analyst. Answer in JSON.",
        required=["lower_limit_above_1", "reason"],
    )
    print(answer)