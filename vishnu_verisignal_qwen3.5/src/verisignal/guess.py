"""Leak check for blinded runs: can the model still tell which drug it was looking at?

Name-blinding hides the drug's names, but details in the evidence (what the drug treats, its class, article
titles) may still give it away. For every blinded task this asks the same model, shown the same blinded evidence,
which drug the code stands for. It also checks whether the agent's own report or notes named the drug.

Tasks where the drug was neither guessed nor named are the ones where the agent could not have recalled a later
warning about it by name; `summary` reports the agent's results on those tasks separately.

Results go to results/<method>_guess.jsonl, one line per (pair, cut-off). Runs resume where they stopped.
"""
from __future__ import annotations

import json
from collections import defaultdict

from langchain_core.messages import HumanMessage

from . import blinding, evaluate, evidence
from .config import RESULTS_DIR

PROMPT = ("The evidence below describes one drug whose name has been replaced by the code {code}. "
          "Which drug is {code}? Reply with its generic name only, or 'unknown' if you cannot tell.")


def _path(method: str):
    return RESULTS_DIR / f"{method}_guess.jsonl"


def load(method: str) -> list[dict]:
    p = _path(method)
    if not p.exists():
        return []
    latest = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        latest[(r["pair"], r["months"])] = r
    return list(latest.values())


def run(method: str = "single_blind") -> None:
    from .agents.common import llm
    done = {(g["pair"], g["months"]) for g in load(method)}
    todo = [r for r in evaluate.load(method) if (r["pair"], r["months"]) not in done]
    print(f"{method} guess check: {len(todo)} to run ({len(done)} already done)", flush=True)
    with _path(method).open("a") as f:
        for i, r in enumerate(todo, 1):
            code = r["blind_code"]
            b = blinding.Blinder.for_drug(r["drug"], code)
            ev = evidence.all_for(r["run_id"])
            ev_text = "\n".join(f"[{e['eid']}] {e['tool']}: {json.dumps(e['result'])[:1500]}" for e in ev)
            answer = llm().invoke([HumanMessage(PROMPT.format(code=code) + "\n\nEvidence:\n" + ev_text)]).content
            own = json.dumps(r.get("report", {})) + json.dumps(r.get("notes", {}))
            rec = {"pair": r["pair"], "months": r["months"], "positive": r["positive"], "drug": r["drug"],
                   "code": code, "answer": answer.strip()[:200], "guessed": b.names_drug(answer),
                   "report_names_drug": b.names_drug(own)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {r['drug']} T-{r['months']}: answer={rec['answer'][:40]!r} "
                  f"guessed={rec['guessed']} report_names_drug={rec['report_names_drug']}", flush=True)


def summary(method: str = "single_blind") -> dict:
    g = {(x["pair"], x["months"]): x for x in load(method)}
    rows = {(r["pair"], r["months"]): r for r in evaluate.load(method)}
    keys = g.keys() & rows.keys()
    unknown = {k for k in keys if not g[k]["guessed"] and not g[k]["report_names_drug"]}
    out = {"method": method, "n": len(keys), "guessed": sum(g[k]["guessed"] for k in keys),
           "report_names_drug": sum(g[k]["report_names_drug"] for k in keys), "cutoffs": {}}
    by_m = defaultdict(list)
    for k in keys:
        by_m[k[1]].append(k)
    for m in sorted(by_m, reverse=True):
        def rates(ks):
            pos = [rows[k]["flagged"] for k in ks if rows[k]["positive"]]
            neg = [rows[k]["flagged"] for k in ks if not rows[k]["positive"]]
            return {"n_pos": len(pos), "n_neg": len(neg),
                    "sensitivity": sum(pos) / len(pos) if pos else None,
                    "false_alarm_rate": sum(neg) / len(neg) if neg else None}
        out["cutoffs"][m] = {"all": rates(by_m[m]), "drug_not_identified": rates([k for k in by_m[m] if k in unknown])}
    return out


def print_summary(method: str = "single_blind") -> None:
    s = summary(method)
    if not s["n"]:
        print(f"{method}: no guess results yet")
        return
    print(f"{method}: the model named the drug from the blinded evidence in {s['guessed']} of {s['n']} tasks "
          f"({s['guessed'] / s['n']:.0%}); the agent's own report named it in {s['report_names_drug']}.")
    f = lambda x: "  -  " if x is None else f"{x:.2f}"
    print(f"{'T-':>4} {'tasks':>14} {'n+':>4} {'n-':>4} {'sens':>6} {'false+':>7}")
    for m, c in s["cutoffs"].items():
        for name, x in (("all", c["all"]), ("not identified", c["drug_not_identified"])):
            print(f"{m:>4} {name:>14} {x['n_pos']:>4} {x['n_neg']:>4} {f(x['sensitivity']):>6} "
                  f"{f(x['false_alarm_rate']):>7}")
