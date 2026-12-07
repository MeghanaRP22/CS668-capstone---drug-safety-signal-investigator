"""Label agent (DSI-37): "Was this side effect already on the drug label on the as-of date?"

Why this matters: if the risk is already on the label, it is a KNOWN risk, not a new signal.

How the agent works (the pattern every agent will follow):
    1. GET FACTS   - call the label tool through the ToolBox (MCP, time-locked) -> evidence E#
    2. DECIDE      - the yes/no answer is read from the tool result IN CODE (no guessing)
    3. WRITE       - Qwen writes a one-sentence finding that cites the evidence [E#]
    4. CHECK       - code checks Qwen's answer: right status? cites the right evidence?
                     If not, we use a safe template sentence instead (and record that we did)
    5. SAVE        - the finding goes into the shared state, linked to its evidence

So: facts come from tools, decisions from code, wording from the model, and code checks the model.
"""
from __future__ import annotations

import re

from dsi import llm
from dsi.agents.tools import ToolBox
from dsi.state import InvestigationState

STATUSES = ("on_label", "not_on_label", "no_label")

SYSTEM = (
    "You are the Label agent in a drug safety team. You report ONLY what the label evidence says. "
    "Never guess, never use outside knowledge, never say a drug 'causes' an event. "
    "Answer in JSON."
)

PROMPT = """Drug: {drug}
Side effect: {event}
Date (as of): {as_of}

Evidence from the drug label tool:
{evidence}

Task: Was the side effect on the label in force on that date?
Reply with JSON only:
{{"status": one of "on_label", "not_on_label", "no_label",
  "finding": one sentence stating the label status on that date, ending with the citation {cite}}}"""


def expected_status(tool_result: dict) -> str:
    """The correct answer, read from the tool result by code (not by the model)."""
    if not tool_result.get("label_found"):
        return "no_label"
    return "on_label" if any(t["on_label"] for t in tool_result["terms"]) else "not_on_label"


def template_finding(status: str, state: InvestigationState, cite: str) -> str:
    """Safe fallback sentence, used when the model's answer fails the checks."""
    date = f"{state.as_of[:4]}-{state.as_of[4:6]}-{state.as_of[6:]}"
    text = {"on_label": f"{state.event.capitalize()} was already on the {state.drug} label in force on {date}",
            "not_on_label": f"{state.event.capitalize()} was not on the {state.drug} label in force on {date}",
            "no_label": f"No {state.drug} label version was found in force on {date}"}[status]
    return f"{text} {cite}."


def check_answer(answer: dict, expected: str, evidence_ids: list[str]) -> list[str]:
    """Problems with the model's answer (empty list = answer is fine)."""
    problems = []
    status = answer.get("status")
    if status not in STATUSES:
        problems.append(f"status must be one of {STATUSES}, got {status!r}")
    elif status != expected:
        problems.append(f"status {status!r} contradicts the label tool ({expected!r})")
    finding = answer.get("finding")
    if not isinstance(finding, str) or not finding.strip():
        problems.append("finding is empty")
    else:
        cited = set(re.findall(r"\[(E\d+)\]", finding))
        if not cited:
            problems.append("finding does not cite the evidence")
        elif not cited <= set(evidence_ids):
            problems.append(f"finding cites evidence it was not given: {sorted(cited - set(evidence_ids))}")
    return problems


def run_label_agent(state: InvestigationState, box: ToolBox, ask_json=llm.ask_json) -> dict:
    """Run the Label agent once. Returns what it found; also writes the finding into `state`."""
    # 1. GET FACTS
    out = box.call("label", "label_on_date")
    if out.get("error"):
        return {"status": "error", "error": out["error"], "finding": None, "evidence_ids": []}
    ids = out["evidence_ids"]
    cite = "".join(f"[{i}]" for i in ids)

    # 2. DECIDE (code)
    expected = expected_status(out)

    # 3. WRITE (model)
    evidence_lines = "\n".join(f"[{i}] {state.get_evidence(i).summary}" for i in ids)
    prompt = PROMPT.format(drug=state.drug, event=state.event, as_of=state.as_of,
                           evidence=evidence_lines, cite=cite)
    problems: list[str]
    try:
        answer = ask_json(prompt, system=SYSTEM, required=["status", "finding"])
        # 4. CHECK (code)
        problems = check_answer(answer, expected, ids)
    except llm.LLMError as exc:
        answer, problems = {}, [f"model gave no usable answer: {exc}"]

    used_model = not problems
    finding = answer["finding"].strip() if used_model else template_finding(expected, state, cite)

    # 5. SAVE
    state.add_finding("label", finding, ids)
    return {"status": expected, "finding": finding, "evidence_ids": ids,
            "used_model_text": used_model, "model_problems": problems}


if __name__ == "__main__":
    # Live demo: needs internet + Ollama running. Two cases as of 2017-12-31:
    #   aortic aneurysm  -> NOT yet on the label (FDA added it in Dec 2018)  -> could be a new signal
    #   tendon rupture   -> already on the label (boxed warning since 2008)   -> known risk
    for event, terms in [("aortic aneurysm", ["AORTIC ANEURYSM"]), ("tendon rupture", ["TENDON RUPTURE"])]:
        s = InvestigationState(drug="ciprofloxacin", event=event, event_terms=terms, as_of="20171231")
        with ToolBox(s) as box:
            result = run_label_agent(s, box)
        print(f"\n=== ciprofloxacin + {event} (as of 2017-12-31)")
        print("status          :", result["status"])
        print("finding         :", result["finding"])
        print("written by Qwen :", result.get("used_model_text"), result.get("model_problems") or "")
        print("evidence        :", s.evidence_table())