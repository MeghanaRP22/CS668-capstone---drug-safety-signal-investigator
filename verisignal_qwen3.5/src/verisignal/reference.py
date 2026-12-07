"""Load the Harpaz et al. (2014) time-indexed reference standard and assign cut-off dates.

Positive pairs are dated by their 2013 label-change month. Negative controls have no label change, so each
takes the earliest label-change month among the positive pairs for the same drug (every negative-control drug
has at least one positive pair). Both groups are then replayed at the same months before that date.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import pandas as pd

from .config import CUTOFF_MONTHS, EXTRA_EVENT_TERMS, HARPAZ_XLS, PAIRS_FILE

LABEL_YEAR = 2013


@dataclass(frozen=True)
class Pair:
    drug: str
    event: str
    positive: bool
    anchor: date  # first day of the label-change month (positives) or of the matched month (negatives)

    @property
    def key(self) -> str:
        return f"{self.drug}|{self.event}"


def months_before(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + (d.month - 1) - months, 12)
    return date(y, m + 1, 1)


def cutoff_for(pair: Pair, months: int) -> date:
    """Last day that may be seen: the day before the first day `months` months ahead of the anchor."""
    first = months_before(pair.anchor, months)
    return date.fromordinal(first.toordinal() - 1)


@lru_cache(maxsize=1)
def _sheets() -> dict[str, pd.DataFrame]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_excel(HARPAZ_XLS, sheet_name=None)


@lru_cache(maxsize=1)
def event_terms() -> dict[str, list[str]]:
    """Narrow MedDRA preferred terms for each event concept, as published with the standard."""
    ev = _sheets()["Event Definitions"].copy()
    ev["EVENT_CONCEPT_NAME"] = ev["EVENT_CONCEPT_NAME"].ffill()
    ev = ev[ev["DEFINITION_LEVEL"].str.strip().str.lower() == "narrow"]
    # Keyed by lower-case name: the two sheets differ in capitalization and trailing spaces.
    ev["key"] = ev["EVENT_CONCEPT_NAME"].str.strip().str.lower()
    terms = {k: sorted(set(g["MEDDRA_PT"].str.strip())) for k, g in ev.groupby("key")}
    if EXTRA_EVENT_TERMS.exists():  # events of the fine-tuning pairs; a Harpaz definition always wins
        import json
        extra = json.loads(EXTRA_EVENT_TERMS.read_text())
        terms |= {k.strip().lower(): v for k, v in extra.items() if k.strip().lower() not in terms}
    return terms


def terms_for(event: str) -> list[str]:
    """Narrow MedDRA preferred terms for an event concept name (any capitalization)."""
    return event_terms()[event.strip().lower()]


@lru_cache(maxsize=1)
def load_pairs() -> list[Pair]:
    """The Harpaz test pairs, or the pair list named by VERISIGNAL_PAIRS (fine-tuning experiment)."""
    return load_pair_file(PAIRS_FILE) if PAIRS_FILE else harpaz_pairs()


def test_drugs() -> set[str]:
    return {p.drug.lower() for p in harpaz_pairs()}


def shares_test_drug(drug: str) -> str | None:
    """The test drug this name contains or is contained in (salts and combinations included), or None."""
    d = drug.strip().lower()
    return next((t for t in sorted(test_drugs()) if t in d or d in t), None)


def load_pair_file(path: str) -> list[Pair]:
    """Pairs from a CSV with columns drug, event, positive (0/1), anchor (YYYY-MM-01). The cut-off is the day before
    the anchor minus the requested months, as for the Harpaz pairs. Refuses any pair whose drug is a test drug."""
    df = pd.read_csv(path)
    pairs = [Pair(r.drug, r.event, bool(int(r.positive)), date.fromisoformat(r.anchor)) for r in df.itertuples()]
    clash = sorted({f"{p.drug} ({t})" for p in pairs if (t := shares_test_drug(p.drug))})
    if clash:
        raise ValueError(f"{path} shares drugs with the Harpaz test pairs: {', '.join(clash)}")
    return pairs


@lru_cache(maxsize=1)
def harpaz_pairs() -> list[Pair]:
    s = _sheets()
    rs = s["Reference Standard"]
    lab = s["Labeling Information "]
    pos_month = {(r.DRUG_CONCEPT_NAME, r.EVENT_CONCEPT_NAME): int(r.LABEL_CHANGE_MONTH) for r in lab.itertuples()}
    drug_first_month = lab.groupby("DRUG_CONCEPT_NAME")["LABEL_CHANGE_MONTH"].min().astype(int).to_dict()
    pairs = []
    for r in rs.itertuples():
        positive = int(r.GROUND_TRUTH) == 1
        month = pos_month[(r.DRUG_CONCEPT_NAME, r.EVENT_CONCEPT_NAME)] if positive else drug_first_month[r.DRUG_CONCEPT_NAME]
        pairs.append(Pair(r.DRUG_CONCEPT_NAME, r.EVENT_CONCEPT_NAME, positive, date(LABEL_YEAR, month, 1)))
    return pairs


def tasks(months: tuple[int, ...] = CUTOFF_MONTHS) -> list[tuple[Pair, int, date]]:
    """Every (pair, months-before, cut-off date) combination to evaluate."""
    return [(p, m, cutoff_for(p, m)) for p in load_pairs() for m in months]
