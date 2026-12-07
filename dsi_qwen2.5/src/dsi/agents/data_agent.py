"""Data agent (DSI-38): "How strong is the signal in FAERS, and is it growing?"

It uses 3 tools of the FAERS MCP server (time-locked):
    faers_2x2     -> case count, PRR, ROR with 95% CI, chi-square, B1/B2 flags   (how strong?)
    faers_by_year -> reports per year                                          (growing?)
    faers_top     -> the drug's most reported side effects                     (context)

Same 5-step pattern as the Label agent:
    1. GET FACTS  - 3 tool calls through the ToolBox -> evidence E#
    2. DECIDE     - code computes: flagged? trend rising/stable/falling? rank among top events?
    3. WRITE      - Qwen writes a 2-3 sentence finding with the numbers and citations,
                    plus up to 3 caveats (things that could also explain the reports)
    4. CHECK      - code checks: cites the evidence? case count and ROR written correctly?
                    no causal words ("causes", "proves")?  If not -> safe template sentence
    5. SAVE       - finding stored in the shared state with its evidence
"""
from __future__ import annotations

import re

from dsi import llm
from dsi.agents.tools import ToolBox
from dsi.state import InvestigationState

CAUSAL = re.compile(r"\b(causes?|caused|causing|proves?|proven|confirms?|confirmed)\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(not|no|cannot|can't|doesn't|don't|without|neither|nor)\b(\W+\w+){0,3}\W*$", re.IGNORECASE)


def causal_claim(text: str) -> str | None:
    """The first causal word used as a CLAIM, or None.

    "the drug causes aneurysm"           -> "causes"  (a claim: not allowed)
    "this does not prove causation"      -> None      (a careful hedge: allowed)
    """
    for m in CAUSAL.finditer(text):
        if not NEGATION.search(text[:m.start()]):
            return m.group(0)
    return None


SYSTEM = (
    "You are the Data agent in a drug safety team. You describe what FAERS report counts show. "
    "Use ONLY the numbers in the evidence. Reports show an association, never proof: "
    "never write 'causes', 'proves' or 'confirms'. Answer in JSON."
)

PROMPT = """Drug: {drug}
Side effect: {event}
Date (as of): {as_of}

Evidence from FAERS:
{evidence}

Computed by code (trust these):
- Flagged by baseline B1 (Evans: PRR>=2, chi-square>=4, >=3 reports): {b1}
- Flagged by baseline B2 (lower 95% CI of ROR > 1, >=3 reports): {b2}
- Trend in recent years: {trend}
- Rank of this side effect among the drug's most reported events: {rank}

Task: Summarise how strong the reporting signal is and whether it is growing.
Reply with JSON only:
{{"finding": "2-3 sentences. Must state the number of reports ({a}) and the ROR with its 95% CI \
({ror_text}). Put the citation right after each fact, e.g. \
'There were {a} reports, ROR {ror_short} [{main_id}]. Reports were {trend_word} in recent years [{trend_id}].'",
  "caveats": ["up to 3 short reasons the reports might NOT mean a real risk, e.g. confounding by \
the disease being treated, other drugs taken, media attention, duplicate reports"]}}"""


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def trend_of(by_year: list[dict]) -> str:
    """Compare the last 2 years with the 2 years before (decided by code)."""
    counts = [y["reports"] for y in by_year]
    if sum(counts) < 3 or len(counts) < 4:
        return "too few reports to judge"
    recent, before = sum(counts[-2:]), sum(counts[-4:-2])
    if before == 0:
        return "rising (new reports in the last 2 years)" if recent > 0 else "too few reports to judge"
    ratio = recent / before
    if ratio >= 1.5:
        return f"rising ({before} -> {recent} reports, last 2 years vs the 2 before)"
    if ratio <= 0.67:
        return f"falling ({before} -> {recent} reports, last 2 years vs the 2 before)"
    return f"stable ({before} -> {recent} reports, last 2 years vs the 2 before)"


def rank_of(event_terms: list[str], top_events: list[dict]) -> str:
    names = [e["event"].upper() for e in top_events]
    for term in event_terms:
        if term.upper() in names:
            return f"#{names.index(term.upper()) + 1} of the top {len(names)}"
    return f"not in the top {len(names)}"


def check_answer(answer: dict, a: int, ror: float | None, evidence_ids: list[str], main_id: str) -> list[str]:
    """Problems with the model's answer (empty list = fine)."""
    problems = []
    finding = answer.get("finding")
    if not isinstance(finding, str) or not finding.strip():
        return ["finding is empty"]
    cited = set(re.findall(r"\[(E\d+)\]", finding))
    if main_id not in cited:
        problems.append(f"finding does not cite the 2x2 evidence [{main_id}]")
    if not cited <= set(evidence_ids):
        problems.append(f"finding cites evidence it was not given: {sorted(cited - set(evidence_ids))}")
    if not re.search(rf"\b{a:,}\b|\b{a}\b", finding):
        problems.append(f"finding does not state the correct number of reports ({a})")
    if ror is not None and _fmt(ror) not in finding:
        problems.append(f"finding does not state the correct ROR ({_fmt(ror)})")
    claim = causal_claim(finding)
    if claim:
        problems.append(f"causal wording not allowed: '{claim}'")
    if not isinstance(answer.get("caveats", []), list):
        problems.append("caveats must be a list")
    return problems


def template_finding(a: int, st: dict, trend: str, cite: str) -> str:
    ci = f"ROR {_fmt(st['ror'])} (95% CI {_fmt(st['ror_low'])}-{_fmt(st['ror_high'])})"
    flag = "flagged" if st["combined"] else "not flagged"
    return (f"There were {a} reports with {ci}; the pair is {flag} by the statistical baselines "
            f"(B1 {'yes' if st['b1_evans'] else 'no'}, B2 {'yes' if st['b2_ror_ci'] else 'no'}). "
            f"Reports in recent years were {trend.split(' (')[0]} {cite}.")


def run_data_agent(state: InvestigationState, box: ToolBox, ask_json=llm.ask_json) -> dict:
    """Run the Data agent once. Returns what it found; also writes the finding into `state`."""
    # 1. GET FACTS
    counts = box.call("data", "faers_2x2")
    if counts.get("error"):
        return {"status": "error", "error": counts["error"], "finding": None, "evidence_ids": []}
    trend_out = box.call("data", "faers_by_year")
    top_out = box.call("data", "faers_top")

    main_id = counts["evidence_ids"][0]
    ids = [main_id] + [i for o in (trend_out, top_out) for i in o.get("evidence_ids", [])]
    cite = "".join(f"[{i}]" for i in ids)

    # 2. DECIDE (code)
    st, a = counts["stats"], counts["a"]
    trend = trend_of(trend_out["by_year"]) if not trend_out.get("error") else "unknown (tool error)"
    rank = rank_of(state.event_terms, top_out["top_events"]) if not top_out.get("error") else "unknown"
    state.stats = {**st, "trend": trend, "rank": rank}       # Stage 1 numbers, for the Supervisor

    # 3. WRITE (model)
    prompt = PROMPT.format(
        drug=state.drug, event=state.event, as_of=state.as_of,
        evidence="\n".join(f"[{i}] {state.get_evidence(i).summary}" for i in ids),
        b1=st["b1_evans"], b2=st["b2_ror_ci"], trend=trend, rank=rank, a=a, cite=cite,
        ror_text=f"{_fmt(st['ror'])}, 95% CI {_fmt(st['ror_low'])}-{_fmt(st['ror_high'])}",
        ror_short=f"{_fmt(st['ror'])} (95% CI {_fmt(st['ror_low'])}-{_fmt(st['ror_high'])})",
        main_id=main_id, trend_id=ids[1] if len(ids) > 1 else main_id, trend_word=trend.split(' (')[0])
    try:
        answer = ask_json(prompt, system=SYSTEM, required=["finding"])
        # 4. CHECK (code)
        problems = check_answer(answer, a, st["ror"], ids, main_id)
    except llm.LLMError as exc:
        answer, problems = {}, [f"model gave no usable answer: {exc}"]

    used_model = not problems
    finding = answer["finding"].strip() if used_model else template_finding(a, st, trend, cite)
    caveats = [str(c) for c in answer.get("caveats", [])][:3] if used_model else []

    # 5. SAVE
    state.add_finding("data", finding, ids)
    return {"status": "flagged" if st["combined"] else "not_flagged", "stats": st, "trend": trend,
            "rank": rank, "finding": finding, "caveats": caveats, "evidence_ids": ids,
            "used_model_text": used_model, "model_problems": problems,
            "model_answer": answer}           # kept even when rejected: useful to study model errors


if __name__ == "__main__":
    # Live demo: needs internet + Ollama. Ciprofloxacin + aortic aneurysm as of 2017-12-31.
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    with ToolBox(s) as box:
        r = run_data_agent(s, box)
    print("status          :", r["status"])
    print("trend           :", r.get("trend"))
    print("rank            :", r.get("rank"))
    print("finding         :", r["finding"])
    print("caveats         :", r.get("caveats"))
    print("written by Qwen :", r.get("used_model_text"), r.get("model_problems") or "")
    if not r.get("used_model_text"):
        print("Qwen had written:", r.get("model_answer", {}).get("finding"))
    print("\nEvidence store:\n" + s.evidence_table())
    print("\nTool calls used by 'data':", s.tool_calls_used("data"), "of 8")