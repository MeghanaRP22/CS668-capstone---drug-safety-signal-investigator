"""Date-locked access to FAERS through the openFDA API.

Every query built here carries a date clause, so no report received after the cut-off date T can be counted.
"""
from __future__ import annotations

import json
from datetime import date

from . import http_cache
from .config import DATA_START, DATE_MODE, OPENFDA_API_KEY

URL = "https://api.fda.gov/drug/event.json"


def _q(s: str) -> str:
    return '"' + s.replace('"', "") + '"'


def date_clause(cutoff: date, mode: str = DATE_MODE) -> str:
    t = cutoff.strftime("%Y%m%d")
    clause = f"receivedate:[{DATA_START} TO {t}]"
    if mode == "strict":
        clause += f" AND receiptdate:[{DATA_START} TO {t}]"
    elif mode != "lenient":
        raise ValueError(f"unknown date mode {mode!r}")
    return clause


def drug_clause(drug: str) -> str:
    """Match the ingredient in FDA's harmonized names and in the names written on the report itself."""
    fields = ("patient.drug.openfda.generic_name", "patient.drug.openfda.substance_name",
              "patient.drug.activesubstance.activesubstancename", "patient.drug.medicinalproduct")
    return "(" + " OR ".join(f"{f}:{_q(drug)}" for f in fields) + ")"


def event_clause(pts: list[str]) -> str:
    return "(" + " OR ".join(f"patient.reaction.reactionmeddrapt.exact:{_q(p)}" for p in pts) + ")"


def build_search(cutoff: date, drug: str | None = None, pts: list[str] | None = None) -> str:
    parts = [date_clause(cutoff)]
    if drug:
        parts.append(drug_clause(drug))
    if pts:
        parts.append(event_clause(pts))
    return " AND ".join(parts)


def count(cutoff: date, drug: str | None = None, pts: list[str] | None = None) -> int:
    """Number of reports matching the filters, received on or before `cutoff`."""
    search = build_search(cutoff, drug, pts)
    status, body = http_cache.get(URL, {"search": search, "limit": 1}, secret_params={"api_key": OPENFDA_API_KEY})
    if status == 404:
        return 0
    data = json.loads(body)
    if "error" in data:
        raise RuntimeError(data["error"])
    return int(data["meta"]["results"]["total"])


def two_by_two(cutoff: date, drug: str, pts: list[str]) -> dict[str, int]:
    """Report counts for the 2x2 table: a = drug and event, b = drug only, c = event only, d = neither."""
    a = count(cutoff, drug, pts)
    n_drug = count(cutoff, drug=drug)
    n_event = count(cutoff, pts=pts)
    n = count(cutoff)
    return {"a": a, "b": n_drug - a, "c": n_event - a, "d": n - n_drug - n_event + a, "n": n}


def yearly_counts(cutoff: date, drug: str, pts: list[str]) -> dict[int, int]:
    """Reports naming both the drug and the event, by year received, up to the cut-off."""
    out = {}
    for y in range(int(DATA_START[:4]), cutoff.year + 1):
        end = min(cutoff, date(y, 12, 31))
        start = date(y, 1, 1)
        search = build_search(end, drug, pts) + f" AND receivedate:[{start:%Y%m%d} TO {end:%Y%m%d}]"
        status, body = http_cache.get(URL, {"search": search, "limit": 1}, secret_params={"api_key": OPENFDA_API_KEY})
        out[y] = 0 if status == 404 else int(json.loads(body)["meta"]["results"]["total"])
    return out
