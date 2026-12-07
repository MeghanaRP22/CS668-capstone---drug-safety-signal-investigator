"""Run Baseline 1 (Evans) and Baseline 2 (ROR CI) on the Harpaz answer key (DSI-12b).

For every one of the 137 Harpaz pairs and every look-back window (6, 12, 24 months before
the label change), we:
    1. build the 2x2 table from FAERS reports received up to the cut-off date (time machine)
    2. compute PRR, ROR, chi-square and the B1 / B2 / combined flags (same code as the midterm)
    3. compare the flags with the truth to get sensitivity, specificity and lead time

All numbers come from code. No AI is used here: this is the bar our agents must beat.
"""
from __future__ import annotations

from statistics import median

from dsi.reference import ReferencePair
from dsi.stats.disproportionality import evaluate

WINDOWS = (6, 12, 24)                      # months before the label change
RULES = ("b1_evans", "b2_ror_ci", "combined")


def event_terms(pair: ReferencePair, definition: str = "narrow") -> list[str]:
    """MedDRA terms used to count the event. narrow = main definition; broad = narrow + broad terms."""
    if definition == "broad":
        return list(dict.fromkeys(pair.meddra_narrow + pair.meddra_broad))
    return pair.meddra_narrow


def run_pair(client, pair: ReferencePair, months: int, definition: str = "narrow") -> dict:
    """One row of results: one pair at one look-back window."""
    cutoff = pair.cutoff(months)
    row = {"drug": pair.drug, "event": pair.event, "positive": int(pair.positive),
           "label_change": pair.label_change.isoformat() if pair.label_change else "",
           "months_before": months, "cutoff": cutoff, "definition": definition}
    terms = event_terms(pair, definition)
    if not terms:
        return {**row, "note": "no MedDRA terms for this event"}
    table = client.two_by_two(pair.drug, terms, cutoff)
    stats = evaluate(table.a, table.b, table.c, table.d).to_dict()
    note = "drug not found in FAERS" if table.a + table.b == 0 else ""
    return {**row, **stats, "note": note}


def confusion(rows: list[dict], rule: str) -> dict:
    """TP/FN/FP/TN plus sensitivity and specificity for one rule. Rows without counts are skipped."""
    scored = [r for r in rows if rule in r and not r.get("note")]
    tp = sum(r["positive"] == 1 and r[rule] for r in scored)
    fn = sum(r["positive"] == 1 and not r[rule] for r in scored)
    fp = sum(r["positive"] == 0 and r[rule] for r in scored)
    tn = sum(r["positive"] == 0 and not r[rule] for r in scored)
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "skipped": len(rows) - len(scored),
            "sensitivity": round(tp / (tp + fn), 3) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 3) if tn + fp else None}


def lead_times(rows: list[dict], rule: str) -> dict:
    """For each true warning: the EARLIEST window (most months before) at which the rule already flagged it."""
    best: dict[tuple[str, str], int] = {}
    positives = {(r["drug"], r["event"]) for r in rows if r["positive"] == 1 and not r.get("note")}
    for r in rows:
        if r["positive"] == 1 and r.get(rule) and not r.get("note"):
            key = (r["drug"], r["event"])
            best[key] = max(best.get(key, 0), r["months_before"])
    found = list(best.values())
    return {"positives_caught_any_window": len(found), "positives_scored": len(positives),
            "median_lead_months": median(found) if found else None}


def summarise(rows: list[dict]) -> dict:
    """Sensitivity / specificity per window and rule, plus lead time per rule."""
    out = {"by_window": {}, "lead_time": {}}
    for months in sorted({r["months_before"] for r in rows}):
        window_rows = [r for r in rows if r["months_before"] == months]
        out["by_window"][f"{months}m"] = {rule: confusion(window_rows, rule) for rule in RULES}
    out["lead_time"] = {rule: lead_times(rows, rule) for rule in RULES}
    return out
