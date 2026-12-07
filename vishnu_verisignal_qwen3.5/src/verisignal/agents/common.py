"""Model factory, MCP session helper and prompts shared by the agent methods."""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from datetime import date

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama

from .. import trace
from ..config import MODEL, NUM_CTX, OLLAMA_URL, ROOT


# A reply longer than this is a runaway generation (normal replies are a few hundred tokens). Without the cap and
# the timeout, one runaway reply stalls the whole run; with them it becomes an error that is retried next run.
MAX_TOKENS = 2048
TIMEOUT_SECONDS = 300


def llm(**kw) -> ChatOllama:
    # Thinking mode off: faster, and the same setting for every method. Temperature 0 for repeatability.
    base_url, client_kwargs = OLLAMA_URL, {"timeout": TIMEOUT_SECONDS}
    if url := trace.start():  # fine-tuning data: send through the recording proxy, labelled with the run ID
        base_url, client_kwargs = url, client_kwargs | {"headers": {trace.RUN_HEADER: trace.CURRENT_RUN.get()}}
    return ChatOllama(model=MODEL, base_url=base_url, temperature=0, seed=7, reasoning=False, num_ctx=NUM_CTX,
                      num_predict=MAX_TOKENS, client_kwargs=client_kwargs, **kw)


def structured(schema):
    return llm().with_structured_output(schema, method="json_schema")


@asynccontextmanager
async def date_locked_tools(cutoff: date, run_id: str, blind: tuple[str, str] | None = None):
    """Start the MCP tool server for one cut-off date and yield its tools as LangChain tools.
    `blind` = (real drug, code) starts a blinded server: the agents only ever see the code."""
    env = dict(os.environ, VERISIGNAL_CUTOFF=cutoff.isoformat(), VERISIGNAL_RUN_ID=run_id)
    env.pop("VERISIGNAL_BLIND_DRUG", None)
    env.pop("VERISIGNAL_BLIND_CODE", None)
    if blind:
        env |= {"VERISIGNAL_BLIND_DRUG": blind[0], "VERISIGNAL_BLIND_CODE": blind[1]}
    client = MultiServerMCPClient({
        "tools": {"command": sys.executable, "args": ["-m", "verisignal.mcp_server"], "transport": "stdio",
                  "env": env, "cwd": str(ROOT)}
    })
    async with client.session("tools") as session:
        tools = await load_mcp_tools(session)
        yield {t.name: t for t in tools}


def task_text(drug: str, event: str, cutoff: date) -> str:
    return (f"Drug: {drug}\nAdverse event: {event}\nToday's date is {cutoff.isoformat()}. "
            f"Only information available on or before this date exists.")


RULES = (
    "Rules: use only facts returned by your tools. Never use outside knowledge about what happened later. "
    "Every fact you report must cite the evidence ID the tool returned, written like [E1]. "
    "A reporting odds ratio (ROR) whose 95% confidence interval lower bound is above 1 means the event is "
    "reported more often with this drug than with other drugs; it is a statistical signal, not proof of harm."
)

REPORT_GUIDE = (
    "Decide the verdict: 'known' if the label in force at the date already mentions the event; "
    "'new signal' if the event is not in the label AND there is positive evidence of an association, meaning the "
    "report data show a statistical signal (ROR lower bound above 1) or published articles describe the drug "
    "being linked to the event; 'insufficient' otherwise. The event being absent from the label is not evidence "
    "on its own, and neither is a non-zero number of reports. "
    "Give a score from 0 to 1 for how likely this is a real, new safety signal. "
    "List short factual claims, each with the evidence IDs that support it."
)
