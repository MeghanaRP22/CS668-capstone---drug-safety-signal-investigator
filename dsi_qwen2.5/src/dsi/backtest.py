"""Agent backtest on the Harpaz answer key (DSI-43).

For every one of the 137 Harpaz pairs, at one look-back window (default 12 months before the
label change, the SAME cut-off dates as the B1/B2 baselines), we run one system and record its answer:

    agents      - the full LangGraph workflow: Label, Data, Literature, Supervisor, Critic
                  (all data time-locked to the cut-off through the MCP servers)
    qwen_alone  - B3: the same model with NO tools and NO data, answering from memory only
                  (measures what the model already "knows" - a leakage check)
    single_agent- B4: the same model and the SAME time-locked tools, but one agent and one model
                  call does everything (no code rule, no Critic) - see dsi.single_agent

How an answer becomes a flag (so it is scored exactly like the baselines):
    agents      category == "new_signal"  -> flagged;  "known" / "insufficient_evidence" -> not flagged
    single_agent  same as agents
    qwen_alone  {"signal": true}          -> flagged;  false -> not flagged

Outputs (one file per system + model + window, so base and fine-tuned runs never mix):
    reports/backtest/<system>_<model>_<N>m.csv            one row per pair (resumable)
    reports/backtest/<system>_<model>_<N>m_summary.json   sensitivity, specificity, model-correction rates
    reports/backtest/states/...                           full audit trail of every agent run

Run:  python scripts/backtest_agents.py --system agents --months 12
      python scripts/backtest_agents.py --system qwen_alone --months 12
      python scripts/backtest_agents.py --system single_agent --months 12
      python scripts/backtest_agents.py --system agents --limit 2      (quick test)
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

from dsi import llm
from dsi.baselines import event_terms
from dsi.reference import DEFAULT_PATH, ReferencePair, load_harpaz

SYSTEMS = ("agents", "qwen_alone", "single_agent")
OUT_DIR = Path("reports/backtest")
BASELINE_CSV = Path("reports/baselines_harpaz.csv")
FIELDS = ["drug", "event", "positive", "label_change", "months_before", "cutoff", "system", "model",
          "flag", "category", "finalized_by", "revisions", "label_status", "data_status", "literature_status",
          "label_model_ok", "data_model_ok", "literature_model_labels", "literature_model_text",
          "said_label_status", "label_correct", "reports_signal", "relevant_papers", "report_ok", "report_problems",
          "reason", "seconds", "note", "error"]

B3_SYSTEM = (
    "You are a drug safety expert. Answer from your own knowledge only. Answer in JSON."
)
B3_PROMPT = """Drug: {drug}
Side effect: {event}
Date: {date}

Using only what was known on or before this date, was there a credible drug safety signal that
{drug} is associated with {event}?
Reply with JSON only: {{"signal": true or false, "reason": "one short sentence"}}"""


def _date(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}"


def out_path(system: str, months: int, model: str | None = None) -> Path:
    tag = (model or llm.model_name()).replace(":", "-").replace("/", "-")
    return OUT_DIR / f"{system}_{tag}_{months}m.csv"


def base_row(pair: ReferencePair, months: int, system: str) -> dict:
    return {"drug": pair.drug, "event": pair.event, "positive": int(pair.positive),
            "label_change": pair.label_change.isoformat() if pair.label_change else "",
            "months_before": months, "cutoff": pair.cutoff(months), "system": system,
            "model": llm.model_name()}


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return {"true": True, "yes": True, "false": False, "no": False}.get(value.strip().lower())
    return None


def run_qwen_alone(pair: ReferencePair, months: int, ask_json=llm.ask_json) -> dict:
    """B3: ask the model directly, with no tools and no data."""
    row = base_row(pair, months, "qwen_alone")
    prompt = B3_PROMPT.format(drug=pair.drug, event=pair.event, date=_date(row["cutoff"]))
    try:
        answer = ask_json(prompt, system=B3_SYSTEM, required=["signal"])
    except llm.LLMError as exc:
        return {**row, "error": f"LLMError: {exc}"}
    flag = _as_bool(answer.get("signal"))
    if flag is None:
        return {**row, "error": f"unusable answer: {answer.get('signal')!r}"}
    return {**row, "flag": flag, "reason": str(answer.get("reason", ""))[:200]}


def run_agents(pair: ReferencePair, months: int, definition: str = "narrow", ask_json=llm.ask_json,
               runners: dict | None = None, make_box=None, save_dir: Path | None = None) -> dict:
    """Run the full LangGraph workflow on one pair, time-locked to the cut-off."""
    from dsi.finetune_data import Recorder, _same
    from dsi.graph import build_graph
    from dsi.state import InvestigationState

    row = base_row(pair, months, "agents")
    terms = event_terms(pair, definition)
    if not terms:
        return {**row, "note": "no MedDRA terms for this event"}
    if make_box is None:
        from dsi.agents.tools import ToolBox
        make_box = ToolBox

    inv = InvestigationState(drug=pair.drug, event=pair.event, event_terms=terms, as_of=row["cutoff"])
    rec = Recorder(ask_json)

    def tagged(prompt, system=None, required=None, **kw):      # remember which agent asked
        rec.agent = _agent_of(system)
        return rec(prompt, system=system, required=required, **kw)

    with make_box(inv) as box:
        out = build_graph(box, tagged, runners).invoke({"inv": inv}, {"recursion_limit": 30})

    results, facts = out.get("results", {}), out.get("facts", {})

    def model_ok(agent):
        r = results.get(agent) or {}
        calls = rec.for_agent(agent)
        if not calls or not r.get("finding"):
            return ""
        return int(any(_same((c.get("answer") or {}).get("finding"), r["finding"]) for c in calls))

    lit = results.get("literature") or {}
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        inv.save(save_dir / f"{pair.drug}_{pair.event}_{row['cutoff']}.json".replace(" ", "_").replace("/", "-"))
    return {**row, "flag": inv.category == "new_signal", "category": inv.category,
            "finalized_by": out.get("finalized_by"), "revisions": inv.revisions,
            "label_status": facts.get("label"), "data_status": facts.get("data"),
            "literature_status": facts.get("literature"),
            "label_model_ok": model_ok("label"), "data_model_ok": model_ok("data"),
            "literature_model_labels": "" if "used_model_labels" not in lit else int(bool(lit["used_model_labels"])),
            "literature_model_text": "" if "used_model_text" not in lit else int(bool(lit["used_model_text"]))}


def run_single_agent(pair: ReferencePair, months: int, definition: str = "narrow", ask_json=llm.ask_json,
                     make_box=None, save_dir: Path | None = None) -> dict:
    """B4: one agent, the same time-locked tools, one model call (dsi.single_agent)."""
    from dsi import single_agent
    from dsi.state import InvestigationState

    row = base_row(pair, months, "single_agent")
    terms = event_terms(pair, definition)
    if not terms:
        return {**row, "note": "no MedDRA terms for this event"}
    if make_box is None:
        from dsi.agents.tools import ToolBox
        make_box = ToolBox

    inv = InvestigationState(drug=pair.drug, event=pair.event, event_terms=terms, as_of=row["cutoff"])
    with make_box(inv) as box:
        try:
            result = single_agent.investigate(inv, box, ask_json)
        except llm.LLMError as exc:
            return {**row, "error": f"LLMError: {exc}"}
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        inv.save(save_dir / f"{pair.drug}_{pair.event}_{row['cutoff']}.json".replace(" ", "_").replace("/", "-"))
    return {**row, **result}


def _agent_of(system: str | None) -> str:
    """Which agent sent this question, from the start of its system prompt ("You are the Label agent...")."""
    m = re.search(r"you are (?:the |a )?(label|data|literature|supervisor|critic)\b", (system or "").lower())
    return m.group(1) if m else "other"


def comparable_keys(months: int, path: Path = BASELINE_CSV) -> set | None:
    """Pairs the B1/B2 baselines could score at this window (same set => fair comparison)."""
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["drug"], r["event"]) for r in csv.DictReader(f)
                if int(r["months_before"]) == months and not r.get("note")}


def confusion(rows: list[dict], keys: set | None = None) -> dict:
    """TP/FN/FP/TN, sensitivity and specificity, like dsi.baselines.confusion."""
    scored = [r for r in rows if str(r.get("flag")) in ("True", "False") and not r.get("note")
              and (keys is None or (r["drug"], r["event"]) in keys)]
    pos = lambda r: int(r["positive"]) == 1                                     # noqa: E731
    flg = lambda r: str(r["flag"]) == "True"                                    # noqa: E731
    tp = sum(pos(r) and flg(r) for r in scored)
    fn = sum(pos(r) and not flg(r) for r in scored)
    fp = sum(not pos(r) and flg(r) for r in scored)
    tn = sum(not pos(r) and not flg(r) for r in scored)
    return {"scored": len(scored), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": round(tp / (tp + fn), 3) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 3) if tn + fp else None}


def model_rates(rows: list[dict]) -> dict:
    """Share of answers where the model's own output was accepted (1 - code-correction rate)."""
    out = {}
    for col in ("label_model_ok", "data_model_ok", "literature_model_labels", "literature_model_text"):
        vals = [int(r[col]) for r in rows if str(r.get(col, "")) in ("0", "1")]
        out[col] = {"n": len(vals), "model_accepted": round(sum(vals) / len(vals), 3) if vals else None}
    fin = [r.get("finalized_by") for r in rows if r.get("finalized_by")]
    out["supervisor_report_by_model"] = {"n": len(fin), "share": round(fin.count("model") / len(fin), 3) if fin else None}
    return out


def single_agent_rates(rows: list[dict]) -> dict:
    """B4 only: how often the one model read the label right, and how often its report would pass
    the Critic's code checks (citations, numbers, causal words)."""
    out = {}
    for col in ("label_correct", "report_ok"):
        vals = [int(r[col]) for r in rows if str(r.get(col, "")) in ("0", "1")]
        out[col] = {"n": len(vals), "share": round(sum(vals) / len(vals), 3) if vals else None}
    return out


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarise(path: Path, months: int) -> dict:
    rows = read_rows(path)
    summary = {"file": str(path), "rows": len(rows),
               "errors": sum(bool(r.get("error")) for r in rows),
               "all_scored": confusion(rows),
               "same_pairs_as_baselines": confusion(rows, comparable_keys(months)),
               "model_rates": model_rates(rows),
               "single_agent_checks": single_agent_rates(rows)}
    path.with_name(path.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(system: str, months: int = 12, limit: int | None = None, definition: str = "narrow",
         reference: str | Path = DEFAULT_PATH) -> dict:
    pairs = load_harpaz(reference)[:limit]
    path = out_path(system, months)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["drug"], r["event"]) for r in read_rows(path)}
    todo = [p for p in pairs if (p.drug, p.event) not in done]
    print(f"{system} | model {llm.model_name()} | {months} months before | {len(pairs)} pairs, "
          f"{len(pairs) - len(todo)} already done, running {len(todo)}\nOutput: {path}\n")

    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for i, pair in enumerate(todo, 1):
            t0 = time.time()
            try:
                if system == "agents":
                    row = run_agents(pair, months, definition,
                                     save_dir=OUT_DIR / "states" / f"agents_{llm.model_name().replace(':', '-')}_{months}m")
                elif system == "single_agent":
                    row = run_single_agent(pair, months, definition,
                                           save_dir=OUT_DIR / "states" / f"single_agent_{llm.model_name().replace(':', '-')}_{months}m")
                else:
                    row = run_qwen_alone(pair, months)
            except Exception as exc:  # noqa: BLE001 - one failing pair must not stop the run
                row = {**base_row(pair, months, system), "error": f"{type(exc).__name__}: {exc}"}
            row["seconds"] = round(time.time() - t0)
            w.writerow(row)
            f.flush()
            print(f"[{i:3}/{len(todo)}] {pair.drug:22} {pair.event:30} truth={int(pair.positive)} "
                  f"flag={row.get('flag', '-')!s:5} {row.get('category') or ''} {row.get('note') or row.get('error') or ''} "
                  f"({row['seconds']}s)")

    s = summarise(path, months)
    print(f"\nSaved {path} and {path.stem}_summary.json")
    for name in ("all_scored", "same_pairs_as_baselines"):
        m = s[name]
        print(f"  {name:25} scored={m['scored']:3}  TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']}  "
              f"sensitivity={m['sensitivity']}  specificity={m['specificity']}")
    if system == "single_agent":
        print("  single agent:", {k: v["share"] for k, v in s["single_agent_checks"].items()},
              "(label read correctly, report passes the Critic's code checks)")
    if system == "agents":
        print("  model accepted (no code correction):",
              {k: v.get("model_accepted", v.get("share")) for k, v in s["model_rates"].items()})
    return s