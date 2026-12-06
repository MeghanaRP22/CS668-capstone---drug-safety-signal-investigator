"""Record every model call, for building fine-tuning data (set VERISIGNAL_TRACE to a JSONL path).

A small proxy sits between the agents and Ollama. It forwards each request unchanged and writes one line per chat
call: the run ID, the messages and tool definitions exactly as sent to the model, the output format (for structured
replies), and the model's reply (text and tool calls). Because it records the traffic itself, every role is
captured the same way: the single agent, the Orchestrator, the specialists, the report writer, the Critic and the
Assessor. With VERISIGNAL_TRACE unset, nothing here runs and the agents talk to Ollama directly, as before.
"""
from __future__ import annotations

import contextvars
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from .config import OLLAMA_URL, TRACE_FILE

RUN_HEADER = "X-VeriSignal-Run"
CURRENT_RUN: contextvars.ContextVar[str] = contextvars.ContextVar("verisignal_run", default="")

_url: str | None = None
_lock = threading.Lock()


def _reply(body: bytes) -> dict:
    """Join a streamed (one JSON object per line) or single reply into one assistant message."""
    content, tool_calls, last = [], [], {}
    for line in body.decode().splitlines():
        if not line.strip():
            continue
        part = json.loads(line)
        msg = part.get("message") or {}
        content.append(msg.get("content") or "")
        tool_calls += msg.get("tool_calls") or []
        last = part
    out = {"role": "assistant", "content": "".join(content)}
    if tool_calls:
        out["tool_calls"] = tool_calls
    return {"message": out, "done_reason": last.get("done_reason"), "prompt_tokens": last.get("prompt_eval_count"),
            "reply_tokens": last.get("eval_count")}


class _Handler(BaseHTTPRequestHandler):
    upstream = OLLAMA_URL.rstrip("/")
    out = Path(TRACE_FILE) if TRACE_FILE else None

    def log_message(self, *args):  # keep the run's console output clean
        pass

    def _relay(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        r = httpx.request(self.command, self.upstream + self.path, content=body, timeout=None,
                          headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        data = r.content
        if self.path.startswith("/api/chat") and r.status_code == 200 and self.out is not None:
            req = json.loads(body)
            rec = {"run": self.headers.get(RUN_HEADER, ""), "time": round(time.time(), 2), "model": req.get("model"),
                   "messages": req.get("messages"), "tools": req.get("tools"), "format": req.get("format"),
                   "think": req.get("think"), "options": req.get("options"), **_reply(data)}
            with _lock, self.out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        self.send_response(r.status_code)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_HEAD = _relay


def start() -> str | None:
    """Start the recording proxy once (when VERISIGNAL_TRACE is set) and return its URL."""
    global _url
    if not TRACE_FILE:
        return None
    if _url is None:
        Path(TRACE_FILE).parent.mkdir(parents=True, exist_ok=True)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        _url = f"http://127.0.0.1:{server.server_address[1]}"
    return _url
