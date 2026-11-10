"""
openFDA FAERS connector (DSI-2).

Downloads adverse-event report counts from the FDA Adverse Event Reporting
System (FAERS) through the public openFDA API, and builds the 2x2 table used
to compute PRR and ROR.

Key idea: every count can be limited to reports RECEIVED on or before a
cut-off date, so we can "go back in time" for the backtest.

openFDA documentation: https://open.fda.gov/apis/drug/event/
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_URL = "https://api.fda.gov/drug/event.json"
FAERS_START = "20040101"  # openFDA FAERS data begins in 2004


@dataclass
class TwoByTwo:
    """Counts for one drug-event pair.

                      event E   not event E
        drug D           a          b
        other drugs      c          d
    """
    drug: str
    event: str
    cutoff: str
    a: int
    b: int
    c: int
    d: int

    @property
    def total(self) -> int:
        return self.a + self.b + self.c + self.d


class FaersClient:
    """Small client for counting FAERS reports via openFDA, with a local cache."""

    def __init__(self, api_key: str | None = None, cache_dir: str = "cache/openfda",
                 pause_seconds: float = 0.3, max_retries: int = 5):
        load_dotenv()  # reads OPENFDA_API_KEY from .env if present
        self.api_key = api_key or os.getenv("OPENFDA_API_KEY") or None
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pause_seconds = pause_seconds
        self.max_retries = max_retries

    # ------------------------------------------------------------------ #
    # Low-level request with caching, retries and "no match" handling
    # ------------------------------------------------------------------ #
    def _get(self, params: dict) -> dict:
        """Call openFDA once (or read the cached answer). Returns the JSON body.

        openFDA answers HTTP 404 when a search matches nothing; we turn that
        into an empty result instead of an error.
        """
        key_source = json.dumps(params, sort_keys=True)
        cache_file = self.cache_dir / (hashlib.sha256(key_source.encode()).hexdigest() + ".json")
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        query = dict(params)
        if self.api_key:
            query["api_key"] = self.api_key

        for attempt in range(self.max_retries):
            try:
                response = requests.get(BASE_URL, params=query, timeout=60)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                time.sleep(2 ** attempt * 5)  # slow or dropped connection: wait 5, 10, 20... seconds and retry
                continue
            if response.status_code == 404:
                body = {"meta": {"results": {"total": 0}}, "results": []}
                break
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2 ** attempt)  # rate limited or server busy: wait and retry
                continue
            response.raise_for_status()
            body = response.json()
            break
        else:
            raise RuntimeError(f"openFDA request failed after {self.max_retries} attempts: {params}")

        cache_file.write_text(json.dumps(body), encoding="utf-8")
        time.sleep(self.pause_seconds)  # be polite to the API
        return body

    # ------------------------------------------------------------------ #
    # Query building
    # ------------------------------------------------------------------ #
    @staticmethod
    def _event_clause(event: str | list[str]) -> str:
        """One MedDRA term, or a list of terms joined with OR.

        Harpaz events are defined by several MedDRA terms, e.g. "acute liver injury" =
        "DRUG-INDUCED LIVER INJURY" OR "HEPATITIS" OR ... A report counts once if it has ANY of them.
        """
        field = "patient.reaction.reactionmeddrapt.exact"
        terms = [event] if isinstance(event, str) else event
        terms = list(dict.fromkeys(t.strip().upper() for t in terms if t and t.strip()))  # no duplicates
        clauses = [f'{field}:"{t}"' for t in terms]
        if not clauses:
            raise ValueError("event needs at least one MedDRA term")
        return clauses[0] if len(clauses) == 1 else "(" + " OR ".join(clauses) + ")"

    @staticmethod
    def _search(drug: str | None, event: str | list[str] | None, cutoff: str, start: str = FAERS_START) -> str:
        """Build the openFDA search string.

        - drug: generic (active ingredient) name, e.g. "ciprofloxacin"
        - event: one MedDRA preferred term, e.g. "aortic aneurysm", or a list of terms (any of them)
        - cutoff: only reports received on or before this date (YYYYMMDD)
        """
        parts = [f"receivedate:[{start} TO {cutoff}]"]
        if drug:
            parts.append(f'patient.drug.openfda.generic_name:"{drug.lower()}"')
        if event:
            parts.append(FaersClient._event_clause(event))
        return " AND ".join(parts)

    # ------------------------------------------------------------------ #
    # Public methods
    # ------------------------------------------------------------------ #
    def count_reports(self, drug: str | None = None, event: str | list[str] | None = None,
                      cutoff: str = "20991231") -> int:
        """Number of reports matching the drug and/or event, received by `cutoff`."""
        body = self._get({"search": self._search(drug, event, cutoff), "limit": 1})
        return int(body.get("meta", {}).get("results", {}).get("total", 0))

    def top_events(self, drug: str, cutoff: str = "20991231", limit: int = 100) -> list[tuple[str, int]]:
        """Most frequently reported side effects (MedDRA terms) for a drug, received by `cutoff`.

        Returns a list of (event, number_of_reports), largest first. openFDA allows up to 1000.
        """
        body = self._get({
            "search": self._search(drug, None, cutoff),
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": min(limit, 1000),
        })
        return [(row["term"], int(row["count"])) for row in body.get("results", [])]

    def two_by_two(self, drug: str, event: str | list[str], cutoff: str = "20991231") -> TwoByTwo:
        """Build the 2x2 table for one drug-event pair using four counts.

        `event` can be one MedDRA term or a list of terms (a report counts if it has any of them).

        a        = reports with the drug AND the event
        a + b    = reports with the drug
        a + c    = reports with the event (any drug)
        N        = all reports
        """
        a = self.count_reports(drug=drug, event=event, cutoff=cutoff)
        drug_total = self.count_reports(drug=drug, cutoff=cutoff)
        event_total = self.count_reports(event=event, cutoff=cutoff)
        all_total = self.count_reports(cutoff=cutoff)

        b = drug_total - a
        c = event_total - a
        d = all_total - a - b - c
        if min(a, b, c, d) < 0:
            raise ValueError(f"Inconsistent counts for {drug} / {event}: a={a}, b={b}, c={c}, d={d}")
        label = event if isinstance(event, str) else "; ".join(event)
        return TwoByTwo(drug=drug, event=label, cutoff=cutoff, a=a, b=b, c=c, d=d)


if __name__ == "__main__":
    # Quick manual check, e.g.:
    #   python -m dsi.connectors.faers ciprofloxacin "aortic aneurysm" 20171231
    import sys

    drug_name = sys.argv[1] if len(sys.argv) > 1 else "ciprofloxacin"
    event_name = sys.argv[2] if len(sys.argv) > 2 else "aortic aneurysm"
    cutoff_date = sys.argv[3] if len(sys.argv) > 3 else "20171231"

    client = FaersClient()
    table = client.two_by_two(drug_name, event_name, cutoff_date)
    print(f"Drug: {table.drug} | Event: {table.event} | Reports received by {table.cutoff}")
    print(f"  a (drug + event)        = {table.a:,}")
    print(f"  b (drug, other events)  = {table.b:,}")
    print(f"  c (other drugs + event) = {table.c:,}")
    print(f"  d (other drugs, other)  = {table.d:,}")
    print("\nTop 10 reported events for this drug:")
    for term, n in client.top_events(drug_name, cutoff_date, limit=10):
        print(f"  {term:<40} {n:,}")
