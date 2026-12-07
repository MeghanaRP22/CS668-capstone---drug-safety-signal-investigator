"""Two simpler LLM methods: the model alone (no tools) and one agent that holds every tool."""
from __future__ import annotations

import json
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from .. import evidence
from .common import REPORT_GUIDE, RULES, date_locked_tools, llm, structured, task_text
from .schema import Report


async def no_tools(drug: str, event: str, cutoff: date, run_id: str) -> dict:
    """Memory-only check: the same model with no data. If agents cannot beat it, their gains may come from
    what the model memorized in training rather than from the date-limited evidence."""
    msgs = [SystemMessage("You are a drug safety reviewer. You have no access to data or tools. "
                          "Answer from your own knowledge as it would have been on the given date. " + REPORT_GUIDE),
            HumanMessage(task_text(drug, event, cutoff))]
    rep: Report = await structured(Report).ainvoke(msgs)
    return {"report": rep.model_dump(), "tool_calls": 0}


SINGLE_PROMPT = ("You are a drug safety reviewer. Investigate whether the drug and adverse event form a new safety "
                 "signal. Call report_counts, label_at_cutoff and search_literature, and report_trend if useful. "
                 + RULES)


async def single_agent(drug: str, event: str, cutoff: date, run_id: str, real_drug: str | None = None) -> dict:
    """With `real_drug`, the run is blinded: `drug` is the code, the only name the agent ever sees."""
    async with date_locked_tools(cutoff, run_id, (real_drug, drug) if real_drug else None) as tools:
        use = [tools[n] for n in ("report_counts", "report_trend", "label_at_cutoff", "search_literature")]
        agent = create_react_agent(llm(), use, prompt=SINGLE_PROMPT)
        out = await agent.ainvoke({"messages": [HumanMessage(task_text(drug, event, cutoff))]},
                                  {"recursion_limit": 16})
    msgs = out["messages"]
    n_calls = sum(len(getattr(m, "tool_calls", []) or []) for m in msgs)
    rep = await write_report(drug, event, cutoff, run_id, msgs[-1].content)
    return {"report": rep.model_dump(), "tool_calls": n_calls, "notes": {"agent": msgs[-1].content}}


def evidence_text(run_id: str) -> str:
    """Every tool result stored for the run, one line each, as the report writer sees them."""
    ev = evidence.all_for(run_id)
    return "\n".join(f"[{e['eid']}] {e['tool']}: {json.dumps(e['result'])[:1500]}" for e in ev) or "(no evidence)"


async def write_report(drug: str, event: str, cutoff: date, run_id: str, findings: str) -> Report:
    """Turn free-text findings plus the stored evidence into the structured report."""
    ev_text = evidence_text(run_id)
    return await structured(Report).ainvoke([
        SystemMessage("Write the final structured report. " + REPORT_GUIDE + " " + RULES
                      + " Include 2 to 6 claims and a summary."),
        HumanMessage(task_text(drug, event, cutoff) + f"\n\nEvidence:\n{ev_text}\n\nInvestigator's findings:\n{findings}")])
