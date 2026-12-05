"""B4: single-agent baseline (DSI-44) - the same model and the same data, but ONE agent does everything.

Why this exists: the multi-agent system splits the work into Label, Data, Literature, Supervisor and
Critic, with code deciding and checking at every step. To show what that design adds, we compare it
with the simplest alternative a team would build first:

    one agent  ->  gets ALL the evidence from the same time-locked tools
               ->  ONE model call: reads everything, decides the label status, decides if there
                   is a signal, picks the category and writes the cited report
               ->  no code rule, no Critic, no revision, no fallback

What is kept the same, so the comparison is fair:
    - the same model (DSI_MODEL), temperature 0, JSON mode
    - the same tools, through the same ToolBox and MCP servers, locked to the same cut-off date T
    - the same evidence IDs [E1], [E2], ... and the same 5 PubMed papers
    - the same signal thresholds, written in the prompt instead of computed in code
    - the same scoring: category == "new_signal" -> flagged

What we measure afterwards (code looks, but changes nothing):
    - flag / category                -> sensitivity, specificity, McNemar against the agents
    - label_correct                  -> did the model read the label tool result correctly?
    - report_ok + report_problems    -> would the Critic's code checks have passed this report?
                                        (uncited sentence, number not in the evidence, causal words)
"""
from __future__ import annotations

from dsi import llm
from dsi.agents.critic_agent import CATEGORIES, code_checks
from dsi.agents.label_agent import STATUSES, expected_status
from dsi.agents.supervisor_agent import tidy_citations
from dsi.state import InvestigationState

AGENT = "supervisor"          # the only role allowed to use every tool (see ALLOWED_TOOLS)
ABSTRACT_CHARS = 400          # first part of each abstract; keeps the prompt within a small model's context

SYSTEM = (
    "You are a drug safety investigator working alone. You receive evidence from tools and you must "
    "do the whole investigation yourself: check the label, judge the reports, judge the papers, "
    "choose a category and write a short cited report. Use ONLY the evidence given - never outside "
    "knowledge. Every sentence of the report must end with the evidence IDs it uses, like [E1]. "
    "Copy numbers exactly. Never write 'causes', 'proves' or 'confirms'. Answer in JSON."
)

PROMPT = """Drug: {drug}
Side effect: {event}
Date: {as_of} (all evidence below was available on or before this date)

Evidence:
{evidence}

How to decide:
- label_status: "on_label" if the label in force on the date lists the side effect, "not_on_label" if
  it does not, "no_label" if no label version was found.
- The reports are a statistical signal if PRR >= 2 with at least 3 reports and chi-square >= 4,
  or if the lower 95% confidence limit of the ROR is above 1 with at least 3 reports.
- A paper is relevant only if it is about this drug (or its drug class) AND this side effect.
- category:
    "known"                 - the side effect is already on the label in force on the date
    "new_signal"            - not on the label, and the reports or relevant papers point to a possible risk
    "insufficient_evidence" - not enough evidence to call it a new signal

Reply with JSON only:
{{"label_status": "on_label" | "not_on_label" | "no_label",
  "reports_signal": true or false,
  "relevant_papers": true or false,
  "category": "new_signal" | "known" | "insufficient_evidence",
  "report": "2 to 5 sentences, each ending with evidence IDs like [E1]"}}"""


def gather(state: InvestigationState, box) -> dict:
    """Call every tool once, as one agent. Returns the raw tool answers (the evidence is in the state)."""
    return {"label": box.call(AGENT, "label_on_date"),
            "faers": box.call(AGENT, "faers_2x2"),
            "trend": box.call(AGENT, "faers_by_year"),
            "papers": box.call(AGENT, "literature_search")}


def evidence_block(state: InvestigationState) -> str:
    """Every evidence item with its ID; papers also get the start of their abstract."""
    lines = []
    for e in state.evidence:
        line = f"[{e.id}] {e.summary}"
        abstract = (e.data or {}).get("abstract") if e.kind == "literature" else None
        if abstract:
            line += f"\n      Abstract: {abstract[:ABSTRACT_CHARS]}{'...' if len(abstract) > ABSTRACT_CHARS else ''}"
        lines.append(line)
    return "\n".join(lines) or "(no evidence)"


def investigate(state: InvestigationState, box, ask_json=llm.ask_json) -> dict:
    """Run the single agent on one case. Returns a dict for the backtest row."""
    raw = gather(state, box)
    prompt = PROMPT.format(drug=state.drug, event=state.event,
                           as_of=f"{state.as_of[:4]}-{state.as_of[4:6]}-{state.as_of[6:]}",
                           evidence=evidence_block(state))
    answer = ask_json(prompt, system=SYSTEM, required=["category", "report"])

    category = answer.get("category")
    report = tidy_citations(str(answer.get("report") or ""))
    state.draft, state.category = report, (category if category in CATEGORIES else None)

    # ---- afterwards: code LOOKS at the answer, but changes nothing ---------------------------- #
    truth_label = expected_status(raw["label"]) if "error" not in raw["label"] else "error"
    said_label = answer.get("label_status")
    # Critic's code checks, except the category rule (that rule is exactly what this baseline lacks)
    problems = [p for p in code_checks(state, report, category, {}) if not p.startswith("category")]
    if category not in CATEGORIES:
        problems.append(f"category must be one of {CATEGORIES}, got {category!r}")
    return {"flag": category == "new_signal",
            "category": category,
            "label_status": truth_label,
            "said_label_status": said_label if said_label in STATUSES else str(said_label),
            "label_correct": int(said_label == truth_label) if truth_label != "error" else "",
            "reports_signal": answer.get("reports_signal"),
            "relevant_papers": answer.get("relevant_papers"),
            "report_ok": int(not problems),
            "report_problems": " | ".join(problems)[:500]}
