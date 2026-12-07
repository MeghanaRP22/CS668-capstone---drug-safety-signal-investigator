"""Connect the agents to our 3 real MCP servers (DSI-36).

What happens:
    1. We start the 3 MCP servers (faers, labels, literature) as separate programs,
       each locked to the investigation date with DSI_AS_OF (the time lock).
    2. We keep the connections open for the whole investigation (starting them once is faster).
    3. call(tool, args) sends one request to the right server and returns its answer as a dict.
    4. close() stops the servers.

Why a "background thread"?
    The MCP library is asynchronous (async/await). Our agents are normal Python.
    So the async part runs in a small helper thread, and call() simply waits for the answer.
    The agents never have to deal with async.

Use it with "with", so the servers are always stopped:
    with McpTools("20171231") as mcp:
        mcp.call("faers_2x2", {"drug": "ciprofloxacin", "event_terms": ["AORTIC ANEURYSM"]})
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SRC_DIR = Path(__file__).resolve().parents[2]       # .../src, so the servers can import dsi
SERVERS = ("faers", "labels", "literature")
SERVER_OF = {                                       # which server owns which tool
    "faers_2x2": "faers", "faers_by_year": "faers", "faers_top": "faers",
    "label_on_date": "labels",
    "literature_search": "literature",
}


class McpTools:
    def __init__(self, as_of: str, cwd: str | None = None, timeout: int = 300):
        self.as_of = as_of                 # the time lock given to every server
        self.cwd = cwd                     # folder the servers run in (where cache/ is)
        self.timeout = timeout
        self.sessions: dict[str, ClientSession] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._job = None

    # ------------------------------------------------------------------ #
    # Start / stop
    # ------------------------------------------------------------------ #
    def start(self) -> "McpTools":
        self._thread.start()
        self._job = asyncio.run_coroutine_threadsafe(self._run_servers(), self._loop)
        while not self._ready.wait(0.2):           # wait for "ready", or for a start-up error
            if self._job.done():
                self.close()
                raise RuntimeError(f"Could not start the MCP servers: {self._job.exception()}")
        return self

    async def _run_servers(self) -> None:
        """Start the 3 servers, stay connected until close(), then stop them cleanly."""
        self._stop = asyncio.Event()
        env = {**os.environ, "DSI_AS_OF": self.as_of,
               "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_DIR), os.getenv("PYTHONPATH")]))}
        async with AsyncExitStack() as stack:
            for name in SERVERS:
                params = StdioServerParameters(command=sys.executable, args=["-m", "dsi.mcp_servers", name],
                                               env=env, cwd=self.cwd)
                read, write = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()          # the MCP "hello"
                self.sessions[name] = session
            self._ready.set()
            await self._stop.wait()                 # keep the servers running

    def close(self) -> None:
        if self._stop is not None and not self._job.done():
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._job.result(timeout=30)
            except Exception:  # noqa: BLE001 - we are shutting down anyway
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self) -> "McpTools":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Using the tools
    # ------------------------------------------------------------------ #
    def _wait(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=self.timeout)

    def call(self, tool: str, args: dict) -> dict:
        """Ask one tool over MCP; return its answer as a dict (errors come back as {"error": ...})."""
        if tool not in SERVER_OF:
            return {"error": f"unknown tool '{tool}'"}
        args = {k: v for k, v in args.items() if v is not None}
        result = self._wait(self.sessions[SERVER_OF[tool]].call_tool(tool, args))
        text = result.content[0].text if result.content else ""
        if result.isError:
            return {"error": text or "MCP tool error"}
        return json.loads(text)

    def tool_names(self) -> list[str]:
        names = []
        for session in self.sessions.values():
            names += [t.name for t in self._wait(session.list_tools()).tools]
        return sorted(names)