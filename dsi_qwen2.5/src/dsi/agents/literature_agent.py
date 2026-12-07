"""Literature agent (DSI-39): "What had researchers published about this drug and side effect by date T?"

Why this matters: a signal that was already being studied in published papers is more credible
(and the paper explains WHY), but a paper published AFTER T must never be used - that is hindsight.

Same 5-step pattern as the Label and Data agents:
    1. GET FACTS  - literature_search through the ToolBox (literature MCP server, time-locked):
                    up to 5 PubMed papers added on or before T, each saved as its own evidence E#.
                    Retry once with everyday words if the official term finds nothing.
    2. DECIDE     - code knows which papers exist and their evidence IDs
    3. WRITE      - Qwen labels EACH paper's role: is the drug studied as a possible CAUSE of the
                    side effect ("side_effect"), used as a TREATMENT ("treatment"), or "other"?
                    Then it writes a short finding about the side_effect papers only.
    4. CHECK      - code checks the LABELS (every paper labelled once, valid role) and the SENTENCE
                    (cites only side_effect papers, at most 60 words, no causal wording) separately.
                    Good labels + bad sentence -> code writes the sentence from Qwen's labels.
                    Bad labels -> safe template sentence with no judgement
    5. SAVE       - the finding goes into the shared state with its evidence

    If no paper about the drug itself is relevant, the agent searches ONCE more by the drug's class,
    found from its standard name ending (ciprofloxacin -> "-floxacin" -> fluoroquinolone), because
    many studies name the class, not the single drug.

Status values (used later by the Supervisor):
    relevant_papers     - at least one paper studies the side effect of this drug (or its class)
    no_relevant_papers  - papers were found, but none studies this pair as a side effect
    no_papers           - PubMed had nothing by date T
    papers_unassessed   - papers were found, but the model's answers failed the checks
    error               - the literature tool failed
"""
from __future__ import annotations

import re

from dsi import llm
from dsi.agents.data_agent import causal_claim
from dsi.agents.tools import ToolBox
from dsi.state import InvestigationState

ABSTRACT_CHARS = 400        # how much of each abstract the model reads (keeps the prompt small)
MAX_FINDING_WORDS = 60
ROLES = ("side_effect", "treatment", "other")

# Standard drug-name endings (USAN stems) -> drug class, for the second search.
CLASS_STEMS = {
    "floxacin": "fluoroquinolone", "statin": "statin", "pril": "ACE inhibitor",
    "sartan": "angiotensin receptor blocker", "olol": "beta blocker", "gliflozin": "SGLT2 inhibitor",
    "gliptin": "DPP-4 inhibitor", "glitazone": "thiazolidinedione", "prazole": "proton pump inhibitor",
    "dipine": "calcium channel blocker", "tinib": "kinase inhibitor", "oxetine": "SSRI",
}

SYSTEM = (
    "You are the Literature agent in a drug safety team. For each research paper you decide whether "
    "it studies a side effect of a drug, or uses the drug as a treatment, or is about something else. "
    "Use ONLY the papers shown, never outside knowledge. Never write 'causes', 'proves' or 'confirms'. "
    "Answer in JSON."
)

PROMPT = """Drug: {drug}
Side effect: {event}
Date (as of): {as_of}

Papers that were in PubMed on that date:
{papers}

Task:
1. "papers": for EACH paper above give its role:
   "side_effect" = the paper reports {event} as a possible adverse effect of {drug}
   "treatment"   = {drug} is given to treat a patient or an infection; the paper is not about its side effects
   "other"       = anything else
2. "finding": at most 2 short sentences (under {max_words} words) about the side_effect papers only,
   citing each one right after the fact, e.g. "One study reported this association [{example}]."
   If no paper is side_effect, write that none studied {event} as a side effect of {drug}, citing the
   papers you checked. Do not copy the abstracts.
Reply with JSON only: {{"papers": [{{"id": "{example}", "role": "..."}}, ...], "finding": "..."}}"""


def _date(as_of: str) -> str:
    return f"{as_of[:4]}-{as_of[4:6]}-{as_of[6:]}"


def drug_class(drug: str) -> str | None:
    """The drug's class from its standard name ending, or None if unknown."""
    name = drug.lower().strip()
    return next((cls for stem, cls in CLASS_STEMS.items() if name.endswith(stem)), None)


def norm_id(value) -> str:
    """Accept 4, "4", "E4" or "[E4]" and return "E4" (small models are not always tidy)."""
    text = str(value).strip().strip("[]").strip()
    return text if text.upper().startswith("E") else f"E{text}"


def paper_lines(state: InvestigationState, ids: list[str]) -> str:
    """Title, journal, year and the start of the abstract for each paper, labelled with its E-number."""
    lines = []
    for i in ids:
        ev = state.get_evidence(i)
        abstract = str(ev.data.get("abstract") or "").strip().replace("\n", " ")
        if len(abstract) > ABSTRACT_CHARS:
            abstract = abstract[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " ..."
        lines.append(f"[{i}] {ev.summary}" + (f"\n     Abstract: {abstract}" if abstract else ""))
    return "\n".join(lines)


def check_labels(answer: dict, paper_ids: list[str]) -> tuple[list[str], list[str]]:
    """Check Qwen's role labels. Returns (problems, relevant_ids)."""
    labels = answer.get("papers")
    if not isinstance(labels, list) or not all(isinstance(p, dict) for p in labels):
        return ['papers must be a list like [{"id": "E1", "role": "treatment"}]'], []
    roles = {}
    for p in labels:
        pid, role = norm_id(p.get("id", "")), str(p.get("role", "")).strip().lower()
        if pid not in paper_ids:
            return [f"labels a paper it was not given: {pid}"], []
        if role not in ROLES:
            return [f"role must be one of {ROLES}, got {role!r} for {pid}"], []
        roles[pid] = role
    missing = [i for i in paper_ids if i not in roles]
    if missing:
        return [f"papers not labelled: {missing}"], []
    return [], [i for i in paper_ids if roles[i] == "side_effect"]


def check_finding(finding, paper_ids: list[str], relevant: list[str]) -> list[str]:
    """Check Qwen's sentence. Returns problems (empty list = fine)."""
    if not isinstance(finding, str) or not finding.strip():
        return ["finding is empty"]
    problems = []
    if len(finding.split()) > MAX_FINDING_WORDS:
        problems.append(f"finding is longer than {MAX_FINDING_WORDS} words")
    cited = set(re.findall(r"\[(E\d+)\]", finding))
    if not cited:
        problems.append("finding does not cite any paper")
    elif not cited <= set(paper_ids):
        problems.append(f"finding cites evidence it was not given: {sorted(cited - set(paper_ids))}")
    elif relevant and not cited <= set(relevant):
        problems.append(f"finding cites papers that are not side_effect papers: {sorted(cited - set(relevant))}")
    claim = causal_claim(finding)
    if claim:
        problems.append(f"causal wording not allowed: '{claim}'")
    return problems


def check_answer(answer: dict, paper_ids: list[str]) -> tuple[list[str], list[str]]:
    """Both checks together: (problems, relevant_ids). Empty problems = the whole answer is fine."""
    problems, relevant = check_labels(answer, paper_ids)
    if problems:
        return problems, []
    return check_finding(answer.get("finding"), paper_ids, relevant), relevant


def judge(state: InvestigationState, ids: list[str], drug_desc: str, ask_json) -> dict:
    """Ask the model to label the papers, then check its labels and its sentence separately."""
    prompt = PROMPT.format(drug=drug_desc, event=state.event, as_of=_date(state.as_of),
                           papers=paper_lines(state, ids), example=ids[0], max_words=MAX_FINDING_WORDS)
    try:
        answer = ask_json(prompt, system=SYSTEM, required=["papers", "finding"])
    except llm.LLMError as exc:
        return {"labels_ok": False, "finding_ok": False, "relevant": [], "ids": ids, "desc": drug_desc,
                "answer": {}, "problems": [f"model gave no usable answer: {exc}"]}
    label_problems, relevant = check_labels(answer, ids)
    finding_problems = [] if label_problems else check_finding(answer.get("finding"), ids, relevant)
    return {"labels_ok": not label_problems, "finding_ok": not label_problems and not finding_problems,
            "relevant": relevant, "ids": ids, "desc": drug_desc, "answer": answer,
            "problems": label_problems + finding_problems}


def search(state: InvestigationState, box: ToolBox, drug: str) -> tuple[dict, list[str]]:
    """One literature search (plus one retry in everyday words if the official term finds nothing)."""
    out = box.call("literature", "literature_search", drug=drug)
    terms = list(state.event_terms)
    if not out.get("error") and not out.get("articles") and state.event.lower() not in \
            [t.lower() for t in state.event_terms]:
        retry = box.call("literature", "literature_search", drug=drug, event_terms=[state.event])
        if not retry.get("error"):
            out, terms = retry, [state.event]
    return out, terms


def template_finding(state: InvestigationState, total: int, ids: list[str]) -> str:
    """Used when Qwen's labels failed: facts only, no judgement."""
    cite = "".join(f"[{i}]" for i in ids)
    return (f"By {_date(state.as_of)}, PubMed listed {total} paper(s) mentioning {state.drug} and "
            f"{state.event}; the {len(ids)} most recent are cited here without assessment {cite}.")


def finding_from_labels(state: InvestigationState, attempt: dict) -> str:
    """Used when Qwen's labels passed but its sentence did not: code writes the sentence."""
    date, rel = _date(state.as_of), attempt["relevant"]
    if rel:
        titles = "; ".join(f'"{state.get_evidence(i).data.get("title", "")}" '
                           f'({state.get_evidence(i).data.get("year", "")}) [{i}]' for i in rel)
        return (f"By {date}, {len(rel)} paper(s) reported {state.event} as a possible side effect of "
                f"{attempt['desc']}: {titles}.")
    cite = "".join(f"[{i}]" for i in attempt["ids"])
    return (f"None of the {len(attempt['ids'])} paper(s) checked by {date} studied {state.event} as a "
            f"side effect of {attempt['desc']}; they concerned treatment or other topics {cite}.")


def run_literature_agent(state: InvestigationState, box: ToolBox, ask_json=llm.ask_json) -> dict:
    """Run the Literature agent once. Returns what it found; also writes the finding into `state`."""
    # 1. GET FACTS: search by the drug itself
    out, terms = search(state, box, state.drug)
    if out.get("error"):
        return {"status": "error", "error": out["error"], "finding": None, "evidence_ids": []}
    searches = [f"{state.drug} + {'/'.join(terms)}"]
    total = int(out.get("total_found", 0))
    all_ids = list(out["evidence_ids"])

    # 2-4. DECIDE + WRITE + CHECK: judge the drug's own papers (no papers -> nothing to judge)
    first = judge(state, out["evidence_ids"], state.drug, ask_json) if out.get("articles") else None
    second = None

    # Second search by drug class, only if no relevant paper was found for the drug itself
    cls = drug_class(state.drug)
    if cls and not (first and first["labels_ok"] and first["relevant"]):
        out2, terms2 = search(state, box, cls)
        if not out2.get("error") and out2.get("articles"):
            searches.append(f"{cls} + {'/'.join(terms2)}")
            total += int(out2.get("total_found", 0))
            new_ids = [i for i in out2["evidence_ids"] if i not in all_ids]
            all_ids += new_ids
            if new_ids:
                second = judge(state, new_ids, f"{state.drug} or its class ({cls})", ask_json)

    # Choose: an attempt whose labels found a side_effect paper wins; then any attempt with good labels
    attempts = [a for a in (first, second) if a]
    labelled = [a for a in attempts if a["labels_ok"]]
    best = next((a for a in labelled if a["relevant"]), labelled[0] if labelled else None)

    if not attempts:                                    # PubMed had nothing at all
        finding = f"No PubMed papers on {state.drug} and {state.event} were found by {_date(state.as_of)} [{all_ids[0]}]."
        status, cited, used_text, used_labels = "no_papers", all_ids[:1], None, None
    elif best:
        status = "relevant_papers" if best["relevant"] else "no_relevant_papers"
        used_labels, used_text = True, best["finding_ok"]
        finding = best["answer"]["finding"].strip() if used_text else finding_from_labels(state, best)
        cited = sorted(set(re.findall(r"\[(E\d+)\]", finding)), key=lambda x: int(x[1:]))
    else:
        paper_ids = [i for a in attempts for i in a["ids"]]
        finding, status, cited = template_finding(state, total, paper_ids), "papers_unassessed", paper_ids
        used_text, used_labels = False, False

    # 5. SAVE
    state.add_finding("literature", finding, cited)
    return {"status": status, "papers_found": total, "relevant": best["relevant"] if best else [],
            "finding": finding, "evidence_ids": all_ids, "searches": searches, "drug_class": cls,
            "used_model_labels": used_labels, "used_model_text": used_text,
            "model_problems": [p for a in attempts for p in a["problems"]],
            "model_answers": [a["answer"] for a in attempts]}


if __name__ == "__main__":
    # Live demo: needs internet + Ollama. Ciprofloxacin + aortic aneurysm as of 2017-12-31.
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    with ToolBox(s) as box:
        r = run_literature_agent(s, box)
    print("status          :", r["status"])
    print("searches        :", r.get("searches"), "| papers found:", r.get("papers_found"))
    print("relevant        :", r.get("relevant"))
    print("finding         :", r["finding"])
    print("labels by Qwen  :", r.get("used_model_labels"))
    print("text by Qwen    :", r.get("used_model_text"), r.get("model_problems") or "")
    for i, a in enumerate(r.get("model_answers", []), 1):
        print(f"Qwen's labels (search {i}):", a.get("papers"))
    print("\nEvidence store:\n" + s.evidence_table())
    print("\nTool calls used by 'literature':", s.tool_calls_used("literature"), "of 8")