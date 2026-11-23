"""Critic agent (DSI-40): "Is every claim in the Supervisor's report supported by stored evidence?"

Why this matters: the Supervisor writes the final report from the three agents' findings. A small
model can still add a wrong number, cite the wrong evidence, claim causation, or pick a category the
facts do not allow. The Critic catches this BEFORE the report reaches the user. It has NO tools
(least privilege): it can only judge what is already in the evidence store.

Same 5-step pattern as the other agents:
    1. GET FACTS  - no tool calls. Reads the draft, the evidence store, the agents' findings and
                    the agents' statuses (label / data / literature) from the shared state.
    2. DECIDE     - CODE checks (deterministic, always run):
                      a. the draft is not empty and at most 200 words
                      b. every sentence cites evidence [E#]
                      c. every cited E# exists in the evidence store
                      d. every number in a sentence appears in its cited evidence or the agents'
                         findings (years such as 2017 are skipped)
                      e. no causal wording ("causes", "proves", "confirms"; negations allowed)
                      f. the category is allowed by the facts:
                           known       -> only if the Label agent found it ON the label
                           new_signal  -> only if NOT on the label AND (Data agent flagged OR
                                          Literature agent found side-effect papers)
    3. WRITE      - Qwen checks ONE sentence at a time against ITS cited evidence (a small model is
                    more reliable with one simple question). It first copies the evidence words
                    that match ("quote"), then answers supported true/false with a short reason.
                    This is the meaning-level check code cannot do.
    4. CHECK      - code checks each answer (supported must be true/false). An unusable answer
                    skips that sentence's model check (noted).
    5. SAVE       - a verdict is added to the shared state.
                      * CODE problems BLOCK the report (passed = False, revision counter +1;
                        the Supervisor may revise at most 3 times).
                      * Qwen's "not supported" opinions are WARNINGS: shown to the Supervisor and
                        the user, but they do not block. Why: in live tests the 3B model sometimes
                        rejected correct sentences ("linked to" vs "associated with"), so a model
                        opinion alone must never stop a report that passed every code check.
"""
from __future__ import annotations

import re

from dsi import llm
from dsi.agents.data_agent import causal_claim
from dsi.state import InvestigationState

MAX_REPORT_WORDS = 200
CITE = re.compile(r"\[(E\d+)\]")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
CATEGORIES = ("new_signal", "known", "insufficient_evidence")

SYSTEM = (
    "You are the Critic in a drug safety team. You check whether each sentence of a report is "
    "supported by the evidence cited next to it. Use ONLY the evidence shown, never outside "
    "knowledge. Different words with the same meaning count as supported (for example 'linked to' "
    "and 'associated with', 'not on the label' and 'NOT on the label'). A sentence is unsupported "
    "only if it states something the evidence does not say or contradicts it. Answer in JSON."
)

PROMPT = """Drug: {drug}
Side effect: {event}

Sentence from the report:
{sentence}

The evidence this sentence cites:
{evidence}

Step 1: copy the words from the evidence that match the sentence ("" if none).
Step 2: is everything the sentence says supported by this evidence?
Reply with JSON only: {{"quote": "...", "supported": true, "reason": "short reason"}}"""


def sentences(text: str) -> list[str]:
    """Split a report into sentences. '1.83' is not split because no space follows the dot."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def numbers_in(text: str) -> set[str]:
    """Numbers in a text, ignoring evidence IDs like [E12]; '1.830' and '1.83' count as the same."""
    found = set()
    for n in NUMBER.findall(CITE.sub(" ", text)):
        found.add(n.rstrip("0").rstrip(".") if "." in n else n.lstrip("0") or "0")
    return found


def is_year(n: str) -> bool:
    return n.isdigit() and 1990 <= int(n) <= 2035


def evidence_text(state: InvestigationState, ids: list[str]) -> str:
    """Everything the cited evidence says: its summary and its raw data."""
    parts = []
    for i in ids:
        ev = state.get_evidence(i)
        if ev:
            parts.append(f"{ev.summary} {ev.data}")
    return " ".join(parts)


def allowed_category(facts: dict) -> set[str]:
    """Which categories the agents' statuses allow. facts = {"label": ..., "data": ..., "literature": ...}"""
    label, data, lit = facts.get("label"), facts.get("data"), facts.get("literature")
    if label == "on_label":
        return {"known"}
    allowed = {"insufficient_evidence"}
    if data == "flagged" or lit == "relevant_papers":
        allowed.add("new_signal")
    return allowed


def code_checks(state: InvestigationState, draft: str, category: str | None, facts: dict) -> list[str]:
    """Deterministic checks (step 2). Returns problems; empty list = fine."""
    if not draft or not draft.strip():
        return ["the report is empty"]
    problems = []
    if len(draft.split()) > MAX_REPORT_WORDS:
        problems.append(f"the report is longer than {MAX_REPORT_WORDS} words")

    unknown = state.unknown_citations(draft)
    if unknown:
        problems.append(f"the report cites evidence that does not exist: {unknown}")

    findings_text = " ".join(f.text for f in state.findings)
    for n, sent in enumerate(sentences(draft), 1):
        cited = CITE.findall(sent)
        if not cited:
            problems.append(f"sentence {n} cites no evidence: '{sent[:80]}'")
            continue
        known = numbers_in(evidence_text(state, cited) + " " + findings_text)
        wrong = sorted(x for x in numbers_in(sent) - known if not is_year(x))
        if wrong:
            problems.append(f"sentence {n} has numbers not found in its evidence: {wrong}")

    claim = causal_claim(draft)
    if claim:
        problems.append(f"causal wording not allowed: '{claim}'")

    if category not in CATEGORIES:
        problems.append(f"category must be one of {CATEGORIES}, got {category!r}")
    else:
        allowed = allowed_category(facts)
        if category not in allowed:
            problems.append(f"category '{category}' does not fit the facts {facts}; allowed: {sorted(allowed)}")
    return problems


def evidence_lines(state: InvestigationState, sentence: str) -> str:
    return "\n".join(f"[{i}] {state.get_evidence(i).summary}" for i in CITE.findall(sentence)
                     if state.get_evidence(i)) or "(no evidence cited)"


def read_verdict(answer: dict) -> bool | None:
    """Step 4: Qwen's verdict for one sentence: True, False, or None if unusable."""
    sup = answer.get("supported") if isinstance(answer, dict) else None
    if isinstance(sup, str):
        sup = {"true": True, "false": False, "yes": True, "no": False}.get(sup.strip().lower())
    return sup if isinstance(sup, bool) else None


def run_critic_agent(state: InvestigationState, facts: dict, ask_json=llm.ask_json,
                     use_model: bool = True) -> dict:
    """Check state.draft and state.category. facts = the agents' statuses, e.g.
    {"label": "not_on_label", "data": "flagged", "literature": "relevant_papers"}."""
    draft, category = state.draft, state.category

    # 2. DECIDE: code checks
    code_problems = code_checks(state, draft, category, facts)

    # 3-4. WRITE + CHECK: Qwen checks one sentence at a time (only if the citations are real)
    model_problems, notes, checked = [], [], 0
    sents = sentences(draft or "")
    if use_model and sents and not state.unknown_citations(draft):
        for n, sent in enumerate(sents, 1):
            if not CITE.findall(sent):
                continue                                  # already a code problem
            prompt = PROMPT.format(drug=state.drug, event=state.event, sentence=sent,
                                   evidence=evidence_lines(state, sent))
            try:
                answer = ask_json(prompt, system=SYSTEM, required=["supported"])
            except llm.LLMError as exc:
                notes.append(f"sentence {n}: model check skipped ({exc})")
                continue
            verdict = read_verdict(answer)
            if verdict is None:
                notes.append(f"sentence {n}: model check skipped (supported was {answer.get('supported')!r})")
                continue
            checked += 1
            if not verdict:
                reason = str(answer.get("reason", "")).strip()
                model_problems.append(f"sentence {n} not supported by its evidence" + (f": {reason}" if reason else ""))
    used_model = checked > 0
    model_note = "; ".join(notes) or None

    # 5. SAVE: code problems block; model opinions are warnings
    passed = not code_problems
    warnings = [f"warning: {w}" for w in model_problems]
    state.add_verdict(passed, code_problems + warnings)
    return {"passed": passed, "problems": code_problems, "warnings": warnings,
            "code_problems": code_problems, "model_problems": model_problems, "used_model": used_model,
            "model_note": model_note, "revisions": state.revisions, "can_revise": state.can_revise()}


if __name__ == "__main__":
    # Demo with a hand-written draft (the Supervisor is not built yet). Needs Ollama, no internet.
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    e1 = s.add_evidence("FAERS:cipro|AORTIC ANEURYSM|20171231", "faers",
                        "42 FAERS reports of ciprofloxacin + AORTIC ANEURYSM by 20171231; "
                        "PRR 1.82, ROR 1.83 (95% CI 1.35-2.47), chi-square 15.6", "data")
    e2 = s.add_evidence("LABEL:cipro:v31", "label",
                        "Label in force on 20171231: AORTIC ANEURYSM NOT on the label", "label")
    e3 = s.add_evidence("PMID:29000000", "literature",
                        "Aortic Dissection and Aortic Aneurysms Associated with Fluoroquinolones: "
                        "A Systematic Review and Meta-Analysis (J, 2017)", "literature")
    facts = {"label": "not_on_label", "data": "flagged", "literature": "relevant_papers"}

    good = (f"By the end of 2017 there were 42 reports, ROR 1.83 (95% CI 1.35-2.47) [{e1}]. "
            f"Aortic aneurysm was not on the label [{e2}]. "
            f"A 2017 meta-analysis linked fluoroquinolones to aortic aneurysm [{e3}].")
    bad = (f"There were 52 reports [{e1}]. Ciprofloxacin causes aortic aneurysm [{e3}]. "
           f"It was already a known risk.")

    for name, draft, cat in (("GOOD draft", good, "new_signal"), ("BAD draft", bad, "known")):
        s.draft, s.category = draft, cat
        r = run_critic_agent(s, facts)
        print(f"\n{name}: passed={r['passed']}  model used={r['used_model']}  {r['model_note'] or ''}")
        for p in r["problems"]:
            print("  - BLOCKS :", p)
        for w in r["warnings"]:
            print("  - WARNING:", w)
    print("\nRevisions so far:", s.revisions, "| can revise again:", s.can_revise())