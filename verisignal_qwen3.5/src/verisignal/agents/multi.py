"""The multi-agent system (Stage 2 in the figure), built with LangGraph.

    orchestrator <-> data / label / literature agents -> orchestrator (draft) -> critic -> orchestrator (final)

One Orchestrator agent runs the review. It has no data tools of its own: its only tools are the three specialist
agents, which it calls by asking each one a question. After every answer it decides whom to ask next, can ask a
follow-up, and stops when it has enough. Each specialist is a small tool-using agent with only its own date-locked
tools. The Orchestrator then drafts the report. The Critic, which is independent of the Orchestrator, re-reads the
stored evidence behind every claim and removes claims that the evidence does not support; the Orchestrator then
re-scores if anything was removed.

Critique-and-revise (method multi_revise) adds a loop between the Critic and the last step:

    ... -> critic -> orchestrator repairs -> critic -> orchestrator repairs -> critic -> assessor
                     (only while the Critic has rejected something, at most MAX_REVISIONS rounds)

Instead of only losing a removed claim, the Orchestrator gets it back with the Critic's reason and the stored
evidence, and writes a corrected claim (what the evidence actually shows) or none. The Critic checks each corrected
claim like any other; claims it already passed stay as they are. No tools are called again: the repair works from
the evidence already gathered. The Orchestrator only repairs claims; the verdict and score are then decided by the
same Assessor step as in the plain multi-agent system, from all the claims the Critic passed. So multi and
multi_revise differ in one thing only: whether repaired claims reach the Assessor. (A first version let the
Orchestrator re-decide the verdict while revising; on a pilot run it gave "new signal" with a score of 0 and no
supporting claim, so the decision stays with the Assessor.)
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import create_react_agent

from .. import evidence
from .common import REPORT_GUIDE, RULES, date_locked_tools, llm, structured, task_text
from .rules import apply_verdict_rule
from .schema import ClaimCheck, ClaimList, Report
from .single import evidence_text, write_report

SPECIALISTS = {
    "data": (("report_counts", "report_trend"),
             "You are the Data agent. Use report_counts (and report_trend if useful) to describe how often the event "
             "is reported with this drug compared with other drugs. Report a, the ROR and its 95% CI. "),
    "label": (("label_at_cutoff",),
              "You are the Label agent. Use label_at_cutoff to check whether the drug's label, as it stood on the date, "
              "already mentions the event, and in which section. "),
    "literature": (("search_literature",),
                   "You are the Literature agent. Use search_literature to find published articles on the drug and "
                   "event up to the date. Report how many there are and what the titles suggest. "),
}

# What the Orchestrator is told about each specialist (the description of its tool).
ASK = {
    "data": "Ask the Data agent a question. It looks up FDA adverse event report counts for the drug and event up to "
            "the date: the number of reports, the reporting odds ratio (ROR) with its 95% CI, and the trend over time.",
    "label": "Ask the Label agent a question. It reads the drug's label as it stood on the date and says whether, and "
             "in which section, it already mentions the event.",
    "literature": "Ask the Literature agent a question. It searches PubMed for articles on the drug and event "
                  "published up to the date.",
}

MAX_ASKS_PER_AGENT = 2   # one question plus one follow-up
ORCHESTRATOR_STEPS = 16  # LangGraph steps; each question to a specialist takes two

ORCHESTRATOR_PROMPT = (
    "You are the Orchestrator of a drug safety review team. You have no data yourself. You direct three specialist "
    "agents through your tools: ask_data_agent, ask_label_agent and ask_literature_agent. Start with the Data agent. "
    "Then decide, from each answer, whom to ask next: the Label agent, to learn whether the event is already known, "
    "and the Literature agent, to look for published reports of the link. Ask one agent at a time. You may ask an "
    "agent one follow-up question if its answer is unclear or incomplete. When you have enough, stop calling tools "
    "and write your findings: the key facts, each with the evidence IDs the agents cited, and the verdict they point "
    "to. "
)

GLOSSARY = (
    "Evidence fields: a = reports with the drug and the event; b = drug without the event; c = event with other "
    "drugs; d = neither; ror = reporting odds ratio; ror_lo and ror_hi = lower and upper bounds of its 95% "
    "confidence interval; prr = proportional reporting ratio; chi2 = chi-squared statistic; ror_signal = true when "
    "ror_lo > 1; cutoff_date = the last date of data allowed; event_in_label = whether the label in force at the "
    "cut-off mentions the event; published = date that label version was published; total = number of PubMed "
    "articles found."
)

_NUM = re.compile(r"(?<![A-Za-z\d.])\d+(?:,\d{3})*(?:\.\d+)?")


def _nums(text: str) -> list[str]:
    return [m.replace(",", "") for m in _NUM.findall(text)]


def unmatched_numbers(claim: str, evidence_text: str) -> list[str]:
    """Numbers in the claim that match no number in the evidence, allowing for the claim's own rounding."""
    ev = [float(x) for x in _nums(evidence_text)]
    # Reference values that name a threshold rather than report a measurement.
    thresholds = {"95"} | ({"1"} if re.search(r"\b(above|below|greater than|less than|exceeds?|under|over) 1\b", claim) else set())
    bad = []
    for raw in _nums(claim):
        x = float(raw)
        if raw in thresholds:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** -decimals + 1e-9
        if not any(abs(x - y) <= tol or (y and abs(x - y) / abs(y) < 0.01) for y in ev):
            bad.append(raw)
    return bad


def derivable_numbers(results: list[dict]) -> set[float]:
    """Numbers an answer may correctly derive from tool results by simple arithmetic: totals over any run of
    consecutive years in a report trend, and sums of cells of the 2x2 table."""
    vals: set[float] = set()
    for res in results:
        per_year = res.get("reports_per_year")
        if isinstance(per_year, dict):
            ys = [per_year[k] for k in sorted(per_year)]
            for i in range(len(ys)):
                for j in range(i + 1, len(ys) + 1):
                    vals.add(float(sum(ys[i:j])))
        if all(k in res for k in "abcd"):
            a, b, c, d = (res[k] for k in "abcd")
            vals |= {float(x) for x in (a + b, a + c, b + d, c + d, a + b + c + d)}
    return vals


def check_numbers(answer: str, results: list[dict]) -> list[str]:
    """Specialist guardrail: numbers in an answer that are neither in the agent's own tool results nor simple
    totals of them."""
    ok = derivable_numbers(results)
    return [x for x in unmatched_numbers(answer, json.dumps(results)) if float(x) not in ok]


FIX_PROMPT = (
    "Your answer states numbers that are not in your tool results: {bad}. Rewrite your answer using only numbers "
    "that appear in the tool results below, and cite their evidence IDs. Do not call any tools.\n\n"
    "Tool results:\n{results}\n\nYour answer:\n{answer}"
)

CRITIC_PROMPT = (
    "You are the Critic. Decide whether the cited evidence supports the claim. The numbers have already been "
    "checked. Judge only the meaning: supported if the evidence states it or it follows directly from the fields. "
    "Wording does not need to match. " + GLOSSARY
)

MAX_REVISIONS = 2  # multi_revise: at most this many rounds of Orchestrator repair and Critic re-check

REVISE_PROMPT = (
    "You are the Orchestrator. The Critic, an independent checker, removed claims from your report because the "
    "stored evidence does not support them as written. Its reason is given with each removed claim. Repair them. For "
    "each removed claim, read the Critic's reason and the cited evidence, and write one corrected claim that states "
    "what the evidence actually shows, with the right numbers and evidence IDs, even if that is the opposite of the "
    "original claim. Write no claim for it only if the evidence says nothing about it. Do not repeat the verified "
    "claims and do not add facts that are not in the evidence. Return only the corrected claims. "
)


def _key(claim: dict) -> tuple:
    return claim["text"], tuple(claim["evidence_ids"])


async def check_claims(run_id: str, claims: list[dict], verified: set | None = None) -> tuple[list[dict], list[dict]]:
    """The Critic: split claims into (kept, removed), each removed claim with the reason in "why". Claims in
    `verified` (same text and evidence IDs as a claim the Critic already passed) are kept without a second check."""
    kept, removed = [], []
    checker = structured(ClaimCheck)
    for c in claims:
        if verified and _key(c) in verified:
            kept.append(c)
            continue
        items = [evidence.get(run_id, e) for e in c["evidence_ids"]]
        items = [i for i in items if i]
        if not items:
            removed.append({**c, "why": "cites no valid evidence ID"})
            continue
        # Deterministic check first: every number in the claim must appear in the cited evidence.
        bad = unmatched_numbers(c["text"], json.dumps([i["result"] for i in items]))
        if bad:
            removed.append({**c, "why": f"numbers not found in cited evidence: {bad}"})
            continue
        v: ClaimCheck = await checker.ainvoke([
            SystemMessage(CRITIC_PROMPT),
            HumanMessage(f"Claim: {c['text']}\n\nEvidence:\n" + "\n".join(json.dumps(i["result"]) for i in items))])
        (kept if v.supported else removed).append(c if v.supported else {**c, "why": v.reason})
    return kept, removed


def _claim_lines(claims: list[dict]) -> str:
    return "\n".join(f"- {c['text']} {c['evidence_ids']}" for c in claims) or "(none)"


async def repair_claims(drug: str, event: str, cutoff: date, run_id: str,
                        kept: list[dict], removed: list[dict]) -> list[dict]:
    """One repair by the Orchestrator: it sees the verified claims, the removed claims with the Critic's reasons and
    all the stored evidence of the run, and returns corrected claims (at most one per removed claim)."""
    removed_text = "\n".join(f"- {c['text']} {c['evidence_ids']}\n  Critic's reason: {c['why']}" for c in removed)
    out: ClaimList = await structured(ClaimList).ainvoke([
        SystemMessage(REVISE_PROMPT + RULES + " " + GLOSSARY),
        HumanMessage(task_text(drug, event, cutoff) + f"\n\nEvidence:\n{evidence_text(run_id)}\n\n"
                     f"Verified claims:\n{_claim_lines(kept)}\n\nRemoved claims:\n{removed_text}")])
    return [c.model_dump() for c in out.claims][:len(removed)]


async def critique_and_revise(drug: str, event: str, cutoff: date, run_id: str,
                              kept: list[dict], removed: list[dict],
                              rounds: int = MAX_REVISIONS) -> tuple[list[dict], list[dict], list[dict]]:
    """Start from the Critic's first pass (its kept and removed claims). While the Critic has rejected something and
    rounds remain, the Orchestrator repairs the rejected claims and the Critic checks the repairs.
    Returns (all claims the Critic passed, claims rejected in the last pass, log of the rounds)."""
    seen = {_key(c) for c in kept}
    log: list[dict] = []
    for r in range(1, rounds + 1):
        if not removed:
            break
        fixes = await repair_claims(drug, event, cutoff, run_id, kept, removed)
        passed, removed = await check_claims(run_id, fixes, seen)
        new = [c for c in passed if _key(c) not in seen]
        kept = kept + new
        seen |= {_key(c) for c in new}
        log.append({"round": r, "proposed": fixes, "accepted": new, "removed": removed})
    return kept, removed, log


async def finish(drug: str, event: str, cutoff: date, run_id: str, draft: dict, removed: list[dict], before: dict,
                 revisions: list[dict] | None = None, rule: bool = False) -> dict:
    """The last step. If the Critic removed claims (in multi_revise: if any repair round ran), the Assessor
    re-decides the verdict and score from the claims the Critic passed; otherwise the draft stands. `before` holds
    the first draft's verdict and score, logged in every run, so "the same system without its verifier" is scored
    from the same runs (a paired ablation that needs no extra model calls)."""
    if not removed and not revisions:
        return _with_rule({**draft, **before}, run_id, rule)
    rep: Report = await structured(Report).ainvoke([
        SystemMessage("You are the Assessor. The Critic removed claims that the evidence did not support. "
                      "Re-decide the verdict and score using only the remaining verified claims. " + REPORT_GUIDE),
        HumanMessage(task_text(drug, event, cutoff) + "\n\nVerified claims:\n" + _claim_lines(draft["claims"]))])
    out = rep.model_dump()
    out["claims"] = draft["claims"]  # keep only verified claims, whatever the model rewrote
    out["summary"] = out["summary"] or draft.get("summary", "")
    out |= before
    return _with_rule(out, run_id, rule)


def _with_rule(report: dict, run_id: str, rule: bool) -> dict:
    """Verdict rule, last step of every run when switched on; any change is logged in report["verdict_rule"]."""
    if not rule:
        return report
    report, fix = apply_verdict_rule(report, [e["result"] for e in evidence.all_for(run_id)])
    return {**report, "verdict_rule": fix}


class State(TypedDict, total=False):
    drug: str
    event: str
    cutoff: date
    run_id: str
    asks: list[dict]
    notes: dict[str, str]
    findings: str
    tool_calls: int
    draft: dict
    before: dict
    removed: list[dict]
    first_removed: list[dict]
    revisions: list[dict]
    report: dict


def build_graph(tools: dict, guard: bool = False, rule: bool = False, revise: bool = False):
    """guard=True adds the specialist number check: after each specialist answer, every number must appear in that
    agent's own tool results (or be a simple total of them); if not, the agent rewrites its answer once, and any
    number still unverified is flagged to the Orchestrator.
    rule=True applies the verdict rule (agents/rules.py) as the last step of every run.
    revise=True adds critique-and-revise between the Critic and the last step (see the module docstring)."""
    model = llm()

    def make_specialist(name: str):
        tool_names, role = SPECIALISTS[name]
        return create_react_agent(model, [tools[t] for t in tool_names], prompt=role + RULES)

    specialists = {n: make_specialist(n) for n in SPECIALISTS}

    async def orchestrate(s: State) -> State:
        task = task_text(s["drug"], s["event"], s["cutoff"])
        asks: list[dict] = []
        failed: list[BaseException] = []
        lock = asyncio.Lock()  # one specialist at a time, even if the model asks for several at once

        async def ask(name: str, question: str) -> str:
            async with lock:
                if sum(a["agent"] == name for a in asks) >= MAX_ASKS_PER_AGENT:
                    return f"The {name} agent has already answered {MAX_ASKS_PER_AGENT} times. Use what you have."
                earlier = [a["answer"] for a in asks if a["agent"] == name]
                context = f"\n\nYour earlier answer:\n{earlier[-1]}" if earlier else ""  # follow-ups see it
                seen = {e["eid"] for e in evidence.all_for(s["run_id"])} if guard else set()
                try:
                    out = await specialists[name].ainvoke(
                        {"messages": [HumanMessage(f"{task}{context}\n\nThe Orchestrator asks: {question}")]},
                        {"recursion_limit": 10})
                except Exception as e:  # LangGraph would hand this to the model as text; record it instead
                    failed.append(e)
                    raise
                calls = sum(len(getattr(m, "tool_calls", []) or []) for m in out["messages"])
                answer = (out["messages"][-1].content if calls
                          else "No tool was called, so there is no evidence from this agent.")
                entry = {"agent": name, "question": question, "answer": answer, "tool_calls": calls}
                if guard and calls:
                    mine = [e for e in evidence.all_for(s["run_id"]) if e["eid"] not in seen]
                    results = [e["result"] for e in mine]
                    bad = check_numbers(answer, results) if results else []
                    entry["number_check"] = {"bad": bad}
                    if bad:
                        shown = "\n".join(f"[{e['eid']}] {json.dumps(e['result'])[:1500]}" for e in mine)
                        tools_, role = SPECIALISTS[name]
                        fixed = (await model.ainvoke([
                            SystemMessage(role + RULES),
                            HumanMessage(FIX_PROMPT.format(bad=", ".join(bad), results=shown, answer=answer))])).content
                        still = check_numbers(fixed, results)
                        entry["number_check"] |= {"first_answer": answer, "bad_after_fix": still}
                        answer = fixed if not still else (
                            fixed + "\n\nNumber check: these numbers could not be verified against the tool results "
                            f"and must not be used: {', '.join(still)}.")
                        entry["answer"] = answer
                asks.append(entry)
                return answer

        def as_tool(name: str) -> StructuredTool:
            async def run(question: str) -> str:
                return await ask(name, question)
            return StructuredTool.from_function(coroutine=run, name=f"ask_{name}_agent", description=ASK[name])

        orchestrator = create_react_agent(model, [as_tool(n) for n in SPECIALISTS], prompt=ORCHESTRATOR_PROMPT + RULES)
        try:
            out = await orchestrator.ainvoke({"messages": [HumanMessage(task)]},
                                             {"recursion_limit": ORCHESTRATOR_STEPS})
            findings = out["messages"][-1].content if not getattr(out["messages"][-1], "tool_calls", None) else ""
        except GraphRecursionError:  # the Orchestrator kept asking: keep what the agents found and move on
            findings = ""
        if failed:  # a specialist failed (e.g. a model timeout): fail the task so the next run retries it
            raise failed[0]
        if not any(a["agent"] == "data" for a in asks):  # report data is always required
            await ask("data", "How often is this event reported with this drug compared with other drugs?")
            # recorded with forced=True so the logs show the Orchestrator skipped it
            asks[-1]["forced"] = True
        notes: dict[str, str] = {}
        for a in asks:
            notes[a["agent"]] = (notes.get(a["agent"], "") + "\n\n" + a["answer"]).strip()
        return {"asks": asks, "notes": notes, "findings": findings,
                "tool_calls": sum(a["tool_calls"] for a in asks)}

    async def draft(s: State) -> State:
        notes = "\n\n".join(f"{k.upper()} AGENT:\n{v}" for k, v in s["notes"].items())
        if s["findings"]:
            notes += f"\n\nORCHESTRATOR'S FINDINGS:\n{s['findings']}"
        rep = (await write_report(s["drug"], s["event"], s["cutoff"], s["run_id"], notes)).model_dump()
        return {"draft": rep, "before": {"score_before_critic": rep["score"], "verdict_before_critic": rep["verdict"]}}

    async def critic(s: State) -> State:
        kept, removed = await check_claims(s["run_id"], s["draft"]["claims"])
        return {"draft": {**s["draft"], "claims": kept}, "removed": removed, "first_removed": removed}

    async def revise_node(s: State) -> State:
        kept, removed, log = await critique_and_revise(s["drug"], s["event"], s["cutoff"], s["run_id"],
                                                       s["draft"]["claims"], s["removed"])
        return {"draft": {**s["draft"], "claims": kept}, "removed": removed, "revisions": log}

    async def final(s: State) -> State:
        return {"report": await finish(s["drug"], s["event"], s["cutoff"], s["run_id"], s["draft"], s["removed"],
                                       s["before"], s.get("revisions"), rule)}

    g = StateGraph(State)
    g.add_node("orchestrate", orchestrate)
    g.add_node("draft", draft)
    g.add_node("critic", critic)
    g.add_node("final", final)
    g.set_entry_point("orchestrate")
    g.add_edge("orchestrate", "draft")
    g.add_edge("draft", "critic")
    if revise:
        g.add_node("revise", revise_node)
        g.add_edge("critic", "revise")
        g.add_edge("revise", "final")
    else:
        g.add_edge("critic", "final")
    g.add_edge("final", END)
    return g.compile()


async def multi_agent(drug: str, event: str, cutoff: date, run_id: str, real_drug: str | None = None,
                      guard: bool = False, rule: bool = False, revise: bool = False) -> dict:
    """With `real_drug`, the run is blinded: `drug` is the code, the only name any agent ever sees.
    With `guard`, the specialist number check is on (method multi_guard); with `rule`, the verdict rule
    (method multi_rule); with `revise`, critique-and-revise (method multi_revise)."""
    async with date_locked_tools(cutoff, run_id, (real_drug, drug) if real_drug else None) as tools:
        graph = build_graph(tools, guard=guard, rule=rule, revise=revise)
        s = await graph.ainvoke({"drug": drug, "event": event, "cutoff": cutoff, "run_id": run_id},
                                {"recursion_limit": 10})
    # "plan" = the specialists consulted, in the order the Orchestrator first asked them.
    plan = list(dict.fromkeys(a["agent"] for a in s["asks"]))
    out = {"report": s["report"], "tool_calls": s["tool_calls"], "plan": plan, "asks": s["asks"],
           "findings": s["findings"], "removed_claims": s["first_removed"], "notes": s["notes"]}
    if revise:
        out["revisions"] = s.get("revisions", [])
    return out


async def revise_stored(rec: dict, rule: bool = False) -> dict:
    """multi_revise from a stored multi run, without running it again: the same draft, the same evidence and the
    same first Critic pass, then the repair rounds and the Assessor. This is what a live multi_revise run gives
    whenever its first Critic pass matches the stored one (everything before it is the same pipeline). Runs where
    the Critic removed nothing are unchanged; so are runs where no repair passed the Critic, since the Assessor then
    sees exactly the claims it saw in the stored run. Returns the fields that differ from `rec`."""
    removed = rec.get("removed_claims") or []
    if not removed:
        return {"revisions": []}
    rep = rec["report"]
    kept = rep["claims"]  # in a stored run the final claims are exactly those the Critic passed
    cutoff = date.fromisoformat(rec["cutoff"])
    claims, last_removed, log = await critique_and_revise(rec["drug"], rec["event"], cutoff, rec["run_id"],
                                                          kept, removed)
    if len(claims) == len(kept):
        return {"revisions": log}
    before = {"score_before_critic": rep["score_before_critic"], "verdict_before_critic": rep["verdict_before_critic"]}
    draft = {"verdict": rep["verdict_before_critic"], "score": rep["score_before_critic"], "claims": claims,
             "summary": rep.get("summary", "")}
    final = await finish(rec["drug"], rec["event"], cutoff, rec["run_id"], draft, last_removed, before, log, rule)
    return {"report": final, "flagged": final["verdict"] == "new signal", "score": final["score"], "revisions": log}
