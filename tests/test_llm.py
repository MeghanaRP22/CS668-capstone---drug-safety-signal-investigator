"""Tests for the LLM helper (DSI-35). They do NOT need Ollama: we fake its answers."""
import json

import pytest

from dsi import llm


class FakeResponse:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"role": "assistant", "content": self._content}}


def fake_post(replies, seen):
    """Returns a fake requests.post that gives the replies one by one and remembers the requests."""
    replies = list(replies)

    def post(url, json=None, timeout=None):
        seen.append(json)
        return FakeResponse(replies.pop(0))
    return post


def test_ask_returns_text_and_uses_temperature_zero(monkeypatch):
    seen = []
    monkeypatch.setattr(llm.requests, "post", fake_post(["  A signal is a possible new risk.  "], seen))
    assert llm.ask("What is a signal?") == "A signal is a possible new risk."
    assert seen[0]["options"]["temperature"] == 0
    assert seen[0]["model"] == llm.model_name()
    assert "format" not in seen[0]


def test_ask_json_parses_answer(monkeypatch):
    seen = []
    monkeypatch.setattr(llm.requests, "post", fake_post([json.dumps({"flag": True, "reason": "CI above 1"})], seen))
    out = llm.ask_json("Is it flagged?", required=["flag", "reason"])
    assert out == {"flag": True, "reason": "CI above 1"}
    assert seen[0]["format"] == "json"


def test_ask_json_retries_when_key_missing(monkeypatch):
    seen = []
    replies = [json.dumps({"flag": True}), json.dumps({"flag": True, "reason": "ok"})]
    monkeypatch.setattr(llm.requests, "post", fake_post(replies, seen))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    out = llm.ask_json("Is it flagged?", required=["flag", "reason"])
    assert out["reason"] == "ok"
    assert len(seen) == 2                                    # asked twice
    assert "missing keys" in seen[1]["messages"][-1]["content"]  # told the model what was wrong


def test_ask_json_gives_up_after_retries(monkeypatch):
    seen = []
    monkeypatch.setattr(llm.requests, "post", fake_post(["not json"] * 3, seen))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(llm.LLMError, match="No usable JSON"):
        llm.ask_json("Is it flagged?", required=["flag"], retries=2)
    assert len(seen) == 3


def test_model_can_be_switched_for_fine_tuned_version(monkeypatch):
    monkeypatch.setenv("DSI_MODEL", "dsi-qwen")
    assert llm.model_name() == "dsi-qwen"