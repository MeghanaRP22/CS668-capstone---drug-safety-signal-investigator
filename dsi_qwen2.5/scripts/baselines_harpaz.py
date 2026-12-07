"""DSI-12b: run Baseline 1 and Baseline 2 on all 137 Harpaz pairs at 6 / 12 / 24 months before.

Run from the repo root:
    python scripts/baselines_harpaz.py                 # full run (about 1,650 openFDA calls, ~10-15 min first time)
    python scripts/baselines_harpaz.py --limit 5       # quick test on the first 5 pairs
    python scripts/baselines_harpaz.py --definition broad

Needs OPENFDA_API_KEY in .env (without a key openFDA allows only 1,000 calls a day).
Answers are cached in cache/openfda, so a second run is fast.

Outputs:
    reports/baselines_harpaz.csv            one row per pair per window (all numbers)
    reports/baselines_harpaz_summary.json   sensitivity, specificity, lead time
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dsi.baselines import RULES, WINDOWS, run_pair, summarise
from dsi.connectors.faers import FaersClient
from dsi.reference import DEFAULT_PATH, load_harpaz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=str(DEFAULT_PATH))
    ap.add_argument("--definition", choices=["narrow", "broad"], default="narrow")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (for a quick test)")
    ap.add_argument("--out", default="reports/baselines_harpaz.csv")
    args = ap.parse_args()

    pairs = load_harpaz(args.reference)[: args.limit]
    client = FaersClient()
    rows = []
    for i, pair in enumerate(pairs, 1):
        for months in WINDOWS:
            rows.append(run_pair(client, pair, months, args.definition))
        last = rows[-1]
        print(f"[{i:3}/{len(pairs)}] {pair.drug:22} {pair.event:30} truth={int(pair.positive)} "
              f"a(24m)={last.get('a', '-')}  flag(24m)={last.get('combined', '-')}  {last.get('note', '')}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    result = summarise(rows)
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(result, indent=2))

    print(f"\nSaved {out} and {out.stem}_summary.json\n")
    print(f"{'window':8}{'rule':12}{'TP':>4}{'FN':>4}{'FP':>4}{'TN':>4}{'sens':>8}{'spec':>8}")
    for window, by_rule in result["by_window"].items():
        for rule in RULES:
            m = by_rule[rule]
            print(f"{window:8}{rule:12}{m['tp']:>4}{m['fn']:>4}{m['fp']:>4}{m['tn']:>4}"
                  f"{str(m['sensitivity']):>8}{str(m['specificity']):>8}")
    print("\nLead time (earliest window a true warning was already flagged):")
    for rule, lt in result["lead_time"].items():
        print(f"  {rule:12} caught {lt['positives_caught_any_window']}/{lt['positives_scored']}"
              f"  median {lt['median_lead_months']} months before")
    skipped = sorted({(r['drug'], r['note']) for r in rows if r.get('note')})
    if skipped:
        print("\nNot scored (check these names):", *[f"{d} - {n}" for d, n in skipped], sep="\n  ")


if __name__ == "__main__":
    main()
