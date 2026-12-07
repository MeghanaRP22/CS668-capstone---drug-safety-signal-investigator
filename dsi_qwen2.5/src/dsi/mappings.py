"""Mapping table, part 4c (DSI-4).

Runs the name normalisation (parts 4a and 4b) on our test cases and saves every
translation in ONE table: reports/mappings/name_mappings.csv

Why a saved table:
  - we can check every translation by eye (is "Keppra" really levetiracetam?)
  - later code (agents, backtest) re-uses the same translations
  - it is evidence for the report: nothing is translated "silently"

Run:  python -m dsi.mappings
"""
from __future__ import annotations

import csv
from pathlib import Path

from dsi.normalize import DrugNormalizer, EventNormalizer

# Our 5 real FDA warnings, written the way a normal user would type them
TEST_CASES = [
    ("Cipro", "aortic aneurysm"),
    ("Singulair", "suicidal thoughts"),
    ("Ozempic", "ileus"),
    ("Keppra", "DRESS"),
    ("Veozah", "liver damage"),
]
OUT = Path("reports/mappings/name_mappings.csv")
COLUMNS = ["type", "typed", "standard_name", "matched_by", "faers_reports", "suggestions"]


def build_rows(cases, drugs: DrugNormalizer, events: EventNormalizer) -> list[dict]:
    """One row per drug name and one row per side-effect term."""
    rows = []
    for drug, event in cases:
        d = drugs.to_generic(drug)
        rows.append({"type": "drug", "typed": d.original, "standard_name": d.generic or "",
                     "matched_by": d.matched_by, "faers_reports": "", "suggestions": ""})
        e = events.to_meddra(event)
        rows.append({"type": "event", "typed": e.original, "standard_name": e.meddra_pt or "",
                     "matched_by": e.matched_by, "faers_reports": e.reports,
                     "suggestions": "; ".join(e.suggestions)})
    return rows


def write_table(rows: list[dict], path: Path = OUT) -> Path:
    """Save the rows as a CSV file (opens in Excel)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    rows = build_rows(TEST_CASES, DrugNormalizer(), EventNormalizer())
    path = write_table(rows)
    print(f"{'type':6} {'typed':18} {'standard name':55} matched by")
    for r in rows:
        print(f"{r['type']:6} {r['typed']:18} {r['standard_name'] or '-':55} {r['matched_by']}")
    print(f"\nSaved {len(rows)} rows to {path}")