"""Run the two baseline rules on the 5 real FDA warnings from the EDA (DSI-5).

Reads  reports/eda_summary.json      (the a, b, c, d counts saved by the EDA notebook)
Writes reports/baselines_midterm.csv (one row per warning, with both baseline answers)

Run:  python scripts/baselines_midterm.py
"""
import csv
import json
from pathlib import Path

from dsi.stats.disproportionality import evaluate

summary = json.loads(Path("reports/eda_summary.json").read_text())
rows = []

print(f"{'warning':30} {'a':>6} {'PRR':>6} {'chi2':>8} {'ROR (95% CI)':>20}  B1   B2")
for case in summary["signals"]:
    s = evaluate(case["a"], case["b"], case["c"], case["d"])
    name = f"{case['drug']} + {case['short']}"
    ci = "-" if s.ror is None else f"{s.ror:.2f} ({s.ror_low:.2f}-{s.ror_high:.2f})"
    prr = "-" if s.a == 0 or s.prr is None else f"{s.prr:.2f}"
    chi2 = "-" if s.a == 0 or s.chi2 is None else f"{s.chi2:.1f}"
    print(f"{name[:30]:30} {s.a:>6} {prr:>6} {chi2:>8} {ci:>20}  "
          f"{'YES' if s.b1_evans else 'no ':3}  {'YES' if s.b2_ror_ci else 'no '}")
    rows.append({"warning": name, "data_cutoff": case["cutoff"], "fda_warning": case["warned"],
                 **s.to_dict()})

n = len(rows)
b1 = sum(r["b1_evans"] for r in rows)
b2 = sum(r["b2_ror_ci"] for r in rows)
print(f"\nBaseline 1 (Evans rule)  caught {b1} of {n} FDA warnings before they were issued")
print(f"Baseline 2 (ROR CI rule) caught {b2} of {n} FDA warnings before they were issued")

out = Path("reports/baselines_midterm.csv")
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved {out}")