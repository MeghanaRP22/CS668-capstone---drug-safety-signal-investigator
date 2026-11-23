"""Fine-tuning data collection (DSI-46).

Goal: create supervised fine-tuning (SFT) examples "prompt -> correct answer" for Qwen, from the
three finished agents (Label, Data, Literature) run on PRACTICE drug-event pairs.

How:
    1. Read finetune/practice_pairs.csv (drug, event, event_term, as_of).
    2. LEAKAGE CHECK: drop any pair whose drug is in the Harpaz test set (reports/baselines_harpaz.csv),
       so the model never trains on a test drug.
    3. For each pair: run the 3 agents exactly as they are, but pass a RECORDER as `ask_json`.
       The recorder forwards each question to Qwen and saves (system, prompt, answer).
    4. Keep only CORRECT targets:
         Label / Data  -> the agent's final, code-checked finding (and status). If Qwen's own
                          sentence was accepted, source = "model"; if code wrote it, source = "code".
         Literature    -> Qwen's paper-role labels ONLY if they pass check_labels; the sentence is
                          Qwen's if it passes check_finding, otherwise the code-written sentence.
                          Bad labels -> example dropped.
    5. Save in chat format (one JSON per line, "JSONL"), the format fine-tuning tools read:
         {"messages": [{"role": "system"}, {"role": "user"}, {"role": "assistant"}], "meta": {...}}

Outputs (finetune/ folder):
    train.jsonl       - the fine-tuning examples
    raw_calls.jsonl   - every model call (for analysis: how often Qwen failed)
    done.txt          - pairs already finished, so the run can be stopped and resumed

Run:  python -m dsi.finetune_data              (all pairs, resumes where it stopped)
      python -m dsi.finetune_data --limit 2    (quick test on 2 pairs)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

from dsi import llm
from dsi.agents.literature_agent import check_finding, check_labels, finding_from_labels, norm_id
from dsi.state import InvestigationState

OUT = Path("finetune")
PAIRS = OUT / "practice_pairs.csv"
HARPAZ = Path("reports/baselines_harpaz.csv")
AGENTS = ("label", "data", "literature")


class Recorder:
    """Stands in for llm.ask_json: asks Qwen, and remembers every question and answer."""

    def __init__(self, ask_json=None):
        self.ask_json = ask_json or llm.ask_json
        self.agent = None
        self.calls: list[dict] = []

    def __call__(self, prompt, system=None, required=None, **kw):
        rec = {"agent": self.agent, "system": system, "prompt": prompt, "required": required}
        try:
            rec["answer"] = self.ask_json(prompt, system=system, required=required, **kw)
            return rec["answer"]
        except llm.LLMError as exc:
            rec["error"] = str(exc)
            raise
        finally:
            self.calls.append(rec)

    def for_agent(self, agent: str) -> list[dict]:
        return [c for c in self.calls if c["agent"] == agent]


def example(call: dict, target: dict, meta: dict) -> dict:
    return {"messages": [{"role": "system", "content": call["system"] or ""},
                         {"role": "user", "content": call["prompt"]},
                         {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}],
            "meta": meta}


def _same(a, b) -> bool:
    return isinstance(a, str) and isinstance(b, str) and a.strip() == b.strip()


def label_or_data_examples(agent: str, calls: list[dict], result: dict, meta: dict) -> list[dict]:
    """Label/Data: the target is the agent's final, code-checked answer for the FIRST (clean) prompt."""
    finding = (result or {}).get("finding")
    if not calls or not isinstance(finding, str) or not finding.strip():
        return []
    target = {"status": result["status"], "finding": finding} if agent == "label" else {"finding": finding}
    source = "model" if any(_same(c.get("answer", {}).get("finding"), finding) for c in calls) else "code"
    return [example(calls[0], target, {**meta, "agent": agent, "source": source})]


def literature_examples(state: InvestigationState, calls: list[dict], meta: dict) -> list[dict]:
    """Literature: keep a call only if Qwen's labels pass; fix the sentence with code if needed."""
    out = []
    for c in calls:
        answer = c.get("answer")
        if not isinstance(answer, dict):
            continue
        ids = re.findall(r"^\[(E\d+)\]", c["prompt"], flags=re.MULTILINE)
        problems, relevant = check_labels(answer, ids)
        if problems or not ids:
            continue                                          # wrong labels: never train on them
        roles = {norm_id(p["id"]): str(p["role"]).strip().lower() for p in answer["papers"]}
        papers = [{"id": i, "role": roles[i]} for i in ids]
        finding = answer.get("finding")
        if check_finding(finding, ids, relevant):
            desc = re.search(r"^Drug: (.*)$", c["prompt"], flags=re.MULTILINE)
            attempt = {"relevant": relevant, "ids": ids, "desc": desc.group(1) if desc else state.drug}
            finding, source = finding_from_labels(state, attempt), "code"
        else:
            finding, source = finding.strip(), "model"
        out.append(example(c, {"papers": papers, "finding": finding},
                           {**meta, "agent": "literature", "source": source}))
    return out


def harpaz_drugs(path: Path = HARPAZ) -> set[str]:
    """Drug names in the Harpaz test set (from the baselines CSV)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/baselines_harpaz.py first "
                                f"(needed for the leakage check)")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = next((k for k in rows[0] if k.strip().lower() == "drug"),
               next(k for k in rows[0] if "drug" in k.lower()))
    return {r[col].strip().lower() for r in rows if r[col].strip()}


def load_pairs(path: Path = PAIRS, test_drugs: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Practice pairs, minus any whose drug is in the test set. Returns (kept, dropped)."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = [{k: v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    test_drugs = test_drugs or set()
    kept = [r for r in rows if r["drug"].lower() not in test_drugs]
    dropped = [r for r in rows if r["drug"].lower() in test_drugs]
    return kept, dropped


def key(p: dict) -> str:
    return f"{p['drug']}|{p['event_term']}|{p['as_of']}"


def run_pair(p: dict, runners: dict, make_box, ask_json=None) -> tuple[list[dict], list[dict], dict]:
    """Run the 3 agents on one pair. Returns (examples, raw_calls, statuses)."""
    state = InvestigationState(drug=p["drug"], event=p["event"], event_terms=[p["event_term"]],
                               as_of=p["as_of"])
    rec = Recorder(ask_json)
    meta = {"drug": p["drug"], "event": p["event"], "as_of": p["as_of"]}
    results, statuses = {}, {}
    with make_box(state) as box:
        for name in AGENTS:
            rec.agent = name
            try:
                results[name] = runners[name](state, box, ask_json=rec)
                statuses[name] = results[name].get("status")
            except Exception as exc:                          # noqa: BLE001 - one agent failing must not stop the run
                results[name], statuses[name] = None, f"crash: {type(exc).__name__}: {exc}"
    examples = (label_or_data_examples("label", rec.for_agent("label"), results["label"], meta)
                + label_or_data_examples("data", rec.for_agent("data"), results["data"], meta)
                + literature_examples(state, rec.for_agent("literature"), meta))
    raw = [{**meta, **c} for c in rec.calls]
    return examples, raw, statuses


def main(limit: int | None = None) -> None:
    from dsi.agents.data_agent import run_data_agent
    from dsi.agents.label_agent import run_label_agent
    from dsi.agents.literature_agent import run_literature_agent
    from dsi.agents.tools import ToolBox

    runners = {"label": run_label_agent, "data": run_data_agent, "literature": run_literature_agent}
    OUT.mkdir(exist_ok=True)
    pairs, dropped = load_pairs(PAIRS, harpaz_drugs())
    print(f"Leakage check: {len(dropped)} practice pair(s) dropped because the drug is in the test set: "
          f"{sorted({d['drug'] for d in dropped}) or 'none'}")
    done_file = OUT / "done.txt"
    done = set(done_file.read_text().split("\n")) if done_file.exists() else set()
    todo = [p for p in pairs if key(p) not in done][:limit]
    print(f"{len(pairs)} practice pairs, {len(pairs) - len([p for p in pairs if key(p) not in done])} "
          f"already done, running {len(todo)} now.\n")

    counts = Counter()
    for n, p in enumerate(todo, 1):
        t0 = time.time()
        examples, raw, statuses = run_pair(p, runners, ToolBox)
        with (OUT / "train.jsonl").open("a", encoding="utf-8") as f:
            for e in examples:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        with (OUT / "raw_calls.jsonl").open("a", encoding="utf-8") as f:
            for r in raw:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        with done_file.open("a") as f:
            f.write(key(p) + "\n")
        for e in examples:
            counts[(e["meta"]["agent"], e["meta"]["source"])] += 1
        print(f"[{n:>3}/{len(todo)}] {p['drug']:<18} {p['event_term']:<38} {p['as_of']}  "
              f"examples={len(examples)}  {statuses}  ({time.time() - t0:.0f}s)")

    print("\nExamples written this run (agent, source):")
    for (agent, source), c in sorted(counts.items()):
        print(f"  {agent:<11} {source:<6} {c}")
    total = sum(1 for _ in (OUT / "train.jsonl").open()) if (OUT / "train.jsonl").exists() else 0
    print(f"\nTotal examples in finetune/train.jsonl: {total}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Collect fine-tuning examples from the 3 agents.")
    ap.add_argument("--limit", type=int, default=None, help="only run this many pairs (for a quick test)")
    main(ap.parse_args().limit)