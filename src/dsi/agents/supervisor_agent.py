"""Supervisor agent (DSI-41): "What do the three agents' findings mean together?"

Why this matters: each evidence agent answers ONE question (label? reports? papers?). The
Supervisor combines their checked findings into one short, cited report and a category:
    new_signal            - not on the label, and the reports or the papers point to a possible risk
    known                 - already on the label in force at date T
    insufficient_evidence - not enough to say either

Same 5-step pattern as the other agents:
    1. GET FACTS  - no tool calls of its own: reads the three agents' findings (already checked
                    by code, each with evidence IDs) and their statuses from the shared state.
    2. DECIDE     - CODE works out which categories the facts allow (the same rule the Critic uses).
                    If only one category is allowed, code fixes it.
    3. WRITE      - Qwen writes a 2-5 sentence report from the findings ONLY, every sentence cited,
                    and picks a category from the allowed list. The prompt shows which evidence IDs
                    each finding uses and a worked example. On a revision, Qwen also sees its
                    previous draft and the Critic's problems. Code then tidies citation FORMAT only
                    ("(E2)", "E2", "[E2, E3]" -> "[E2]", "[E2] [E3]"); it never adds or changes facts.
    4. CHECK      - done by the Critic agent (separate node in the LangGraph workflow).
    5. SAVE       - the draft and category go into the shared state (state.draft, state.category).

If Qwen cannot give a usable answer, or the Critic still blocks after 3 revisions, code writes a
FALLBACK report: the agents' own checked findings joined together, and a conservative category.
"""
from __future__ import annotations

import re

from dsi import llm
from dsi.agents.critic_agent import allowed_category
from dsi.state import InvestigationState

MEANING = {
    "new_signal": "not on the label, and the reports or papers point to a possible new risk",
    "known": "already on the label in force on the date",
    "insufficient_evidence": "not enough evidence to call it a new signal",
}

SYSTEM = (
    "You are the Supervisor of a drug safety team. You write a short report from your agents' "
    "findings ONLY - never add outside knowledge. Every sentence must end with the evidence IDs it "
    "uses, copied exactly from the findings, like [E1]. Copy numbers exactly. Write about the drug "
    "and the side effect, not about the agents. Never write 'causes', 'proves' or 'confirms': "
    "spontaneous reports show association, not causation. Answer in JSON."
)

PROMPT = """Drug: {drug}
Side effect: {event}
Date (only information available on this date was used): {as_of}

Your agents' findings (already checked):
{findings}

Allowed categories for this case:
{categories}

Write a report of 2 to 5 sentences that combines these findings, and choose ONE allowed category.
Every sentence must END with the evidence IDs of the finding it comes from, in square brackets.
Example of the format (different drug):
"Hepatotoxicity was not on the label in force on the date [E1]. There were 15 reports, ROR 2.10 (95% CI 1.20-3.60), and reports were rising [E2][E3]. One 2012 cohort study reported liver injury with the drug [E5]."{revision}
Reply with JSON only: {{"report": "...", "category": "..."}}"""

REVISION = """

Your previous report was REJECTED by the Critic:
{draft}
Problems to fix:
{problems}
Write a corrected report."""


def _date(as_of: str) -> str:
    return f"{as_of[:4]}-{as_of[4:6]}-{as_of[6:]}" if len(as_of) == 8 and as_of.isdigit() else as_of


def findings_block(state: InvestigationState, facts: dict) -> str:
    lines = []
    for agent in ("label", "data", "literature"):
        found = [f for f in state.findings if f.agent == agent]
        status = facts.get(agent) or "no result"
        ids = sorted({i for f in found for i in f.evidence_ids}, key=lambda x: int(x[1:]))
        cite = f" (cite: {''.join(f'[{i}]' for i in ids)})" if ids else ""
        lines.append(f"- {agent.capitalize()} agent (status: {status}){cite}: "
                     + (" ".join(f.text for f in found) or "no finding"))
    return "\n".join(lines)


def tidy_citations(text: str) -> str:
    """Format only: "(E2)", "(E2, E3)", "[E2, E3]", "[E2; E3]" and a bare "E2" become "[E2]" / "[E2] [E3]"."""
    def bracket(m):
        return " ".join(f"[E{n}]" for n in re.findall(r"E(\d+)", m.group(0)))
    text = re.sub(r"[\[(]\s*E\d+(?:\s*[,;]\s*E\d+)*\s*[\])]", bracket, text)
    return re.sub(r"(?<![\[\w])E(\d+)\b(?!\])", r"[E\1]", text)


def write_report(state: InvestigationState, facts: dict, ask_json=llm.ask_json,
                 problems: list[str] | None = None) -> dict:
    """Steps 1-3 and 5. Returns {"ok": bool, "report", "category", "error"}."""
    allowed = sorted(allowed_category(facts))
    revision = ""
    if problems:
        revision = REVISION.format(draft=state.draft, problems="\n".join(f"- {p}" for p in problems))
    prompt = PROMPT.format(drug=state.drug, event=state.event, as_of=_date(state.as_of),
                           findings=findings_block(state, facts),
                           categories="\n".join(f"- {c}: {MEANING[c]}" for c in allowed),
                           revision=revision)
    try:
        answer = ask_json(prompt, system=SYSTEM, required=["report", "category"])
    except llm.LLMError as exc:
        return {"ok": False, "report": None, "category": None, "error": str(exc)}
    report = answer.get("report")
    if not isinstance(report, str) or not report.strip():
        return {"ok": False, "report": None, "category": None, "error": "empty report"}
    category = str(answer.get("category", "")).strip().lower()
    if len(allowed) == 1:
        category = allowed[0]                     # 2. DECIDE: only one choice -> code fixes it
    state.draft, state.category = tidy_citations(report.strip()), category
    return {"ok": True, "report": state.draft, "category": category, "error": None}


def fallback_category(facts: dict) -> str:
    """Conservative category written by code: new_signal only if BOTH reports and papers support it."""
    allowed = allowed_category(facts)
    if allowed == {"known"}:
        return "known"
    if "new_signal" in allowed and facts.get("data") == "flagged" and facts.get("literature") == "relevant_papers":
        return "new_signal"
    return "insufficient_evidence"


def fallback_report(state: InvestigationState, facts: dict) -> dict:
    """Code-written report: the agents' own checked findings, in a fixed order."""
    parts = [f.text.strip() for agent in ("label", "data", "literature")
             for f in state.findings if f.agent == agent]
    state.draft = " ".join(parts) or "No agent produced a finding."
    state.category = fallback_category(facts)
    return {"ok": True, "report": state.draft, "category": state.category, "error": None}