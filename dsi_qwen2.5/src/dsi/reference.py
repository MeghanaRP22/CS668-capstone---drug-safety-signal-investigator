"""Harpaz et al. (2014) time-indexed reference standard (DSI-12).

The answer key we test our system against:
    62 positive controls  - side effects the FDA added to drug labels in 2013 (each with a month)
    75 negative controls  - drug + side effect pairs that are NOT linked
    44 drugs, 38 events

Source: Harpaz R, et al. (2014) A time-indexed reference standard of adverse drug reactions.
Scientific Data 1:140043. Data: figshare, doi:10.6084/m9.figshare.1133904 (one Excel file, 4 sheets).

Why we need it: to measure, fairly and with real dates, how many true warnings a method catches
(sensitivity) and how many safe pairs it wrongly flags (specificity), months before each label change.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path("data/reference/harpaz_2014.xls")
REFERENCE_YEAR = 2013                      # every positive label change happened in 2013
NEGATIVE_REFERENCE_DATE = date(2013, 1, 1)  # negatives have no date: test them at the start of 2013
SECTION_FLAGS = {"BW": "boxed warning", "W": "warnings", "AR": "adverse reactions",
                 "AR_POSTMARKETING": "adverse reactions (postmarketing)"}


@dataclass
class ReferencePair:
    """One row of the answer key."""
    drug: str                                   # active ingredient, lower case
    event: str                                  # Harpaz event concept, e.g. "acute liver injury"
    positive: bool                              # True = real warning, False = safe pair
    label_change: date | None = None            # first day of the 2013 month the label changed
    meddra_narrow: list[str] = field(default_factory=list)   # MedDRA PTs that define the event (narrow)
    meddra_broad: list[str] = field(default_factory=list)    # extra PTs in the broad definition
    sections: list[str] = field(default_factory=list)        # label sections that changed

    @property
    def reference_date(self) -> date:
        """The date we count back from: the label change, or 1 Jan 2013 for safe pairs."""
        return self.label_change or NEGATIVE_REFERENCE_DATE

    def cutoff(self, months_before: int) -> str:
        """Last day of data we may use (YYYYMMDD): the day before (reference date - months)."""
        ref = self.reference_date
        month_index = ref.year * 12 + (ref.month - 1) - months_before
        start = date(month_index // 12, month_index % 12 + 1, 1)
        return (start - timedelta(days=1)).strftime("%Y%m%d")


def _clean(text) -> str:
    return " ".join(str(text).strip().lower().split())


def _find_sheet(sheets: dict[str, pd.DataFrame], required: set[str], any_of: set[str] = frozenset()) -> pd.DataFrame:
    """Pick the sheet that has these columns (sheet names can differ slightly between downloads)."""
    for df in sheets.values():
        cols = {str(c).strip().upper() for c in df.columns}
        if required <= cols and (not any_of or cols & any_of):
            df = df.copy()
            df.columns = [str(c).strip().upper() for c in df.columns]
            return df
    raise ValueError(f"No sheet with columns {sorted(required)} - is this the Harpaz Excel file?")


def load_harpaz(path: str | Path = DEFAULT_PATH) -> list[ReferencePair]:
    """Read the Harpaz Excel file and return the 137 pairs with dates and MedDRA terms."""
    sheets = pd.read_excel(path, sheet_name=None)
    ref = _find_sheet(sheets, {"EVENT_CONCEPT_NAME", "DRUG_CONCEPT_NAME"}, any_of={"TEST_CASE_STATUS", "GROUND_TRUTH"})
    status_col = "GROUND_TRUTH" if "GROUND_TRUTH" in ref.columns else "TEST_CASE_STATUS"
    events = _find_sheet(sheets, {"EVENT_CONCEPT_NAME", "MEDDRA_PT", "DEFINITION_LEVEL"})
    labels = _find_sheet(sheets, {"EVENT_CONCEPT_NAME", "DRUG_CONCEPT_NAME", "LABEL_CHANGE_MONTH"})

    # In the real file the event name is written only on the first row of each group: fill it downwards
    events["EVENT_CONCEPT_NAME"] = events["EVENT_CONCEPT_NAME"].ffill()
    events = events.dropna(subset=["MEDDRA_PT"])

    # event concept -> MedDRA preferred terms (upper case, like FAERS stores them)
    narrow, broad = {}, {}
    for _, row in events.iterrows():
        target = narrow if _clean(row["DEFINITION_LEVEL"]) == "narrow" else broad
        target.setdefault(_clean(row["EVENT_CONCEPT_NAME"]), []).append(str(row["MEDDRA_PT"]).strip().upper())

    # (drug, event) -> label change month and sections (positives only)
    label_info = {}
    for _, row in labels.iterrows():
        key = (_clean(row["DRUG_CONCEPT_NAME"]), _clean(row["EVENT_CONCEPT_NAME"]))
        sections = [name for flag, name in SECTION_FLAGS.items() if flag in labels.columns and row.get(flag) == 1]
        label_info[key] = (date(REFERENCE_YEAR, int(row["LABEL_CHANGE_MONTH"]), 1), sections)

    pairs = []
    for _, row in ref.dropna(subset=["DRUG_CONCEPT_NAME"]).iterrows():
        drug, event = _clean(row["DRUG_CONCEPT_NAME"]), _clean(row["EVENT_CONCEPT_NAME"])
        positive = int(row[status_col]) == 1
        changed, sections = label_info.get((drug, event), (None, [])) if positive else (None, [])
        pairs.append(ReferencePair(drug, event, positive, changed,
                                   narrow.get(event, []), broad.get(event, []), sections))
    return pairs


def summary(pairs: list[ReferencePair]) -> dict:
    """Counts used to check the file loaded correctly (paper: 62 / 75 / 44 drugs / 38 events)."""
    return {"pairs": len(pairs),
            "positive": sum(p.positive for p in pairs),
            "negative": sum(not p.positive for p in pairs),
            "drugs": len({p.drug for p in pairs}),
            "events": len({p.event for p in pairs}),
            "positives_missing_date": sum(p.positive and p.label_change is None for p in pairs),
            "events_missing_meddra": len({p.event for p in pairs if not p.meddra_narrow})}


def write_csv(pairs: list[ReferencePair], out: str | Path = "reports/reference/harpaz_pairs.csv") -> Path:
    """Save a flat, readable copy (one row per pair) with the 6/12/24-month cut-offs."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drug", "event", "positive", "label_change", "cutoff_6m", "cutoff_12m", "cutoff_24m",
                    "sections", "meddra_narrow"])
        for p in pairs:
            w.writerow([p.drug, p.event, int(p.positive), p.label_change or "", p.cutoff(6), p.cutoff(12),
                        p.cutoff(24), "; ".join(p.sections), "; ".join(p.meddra_narrow)])
    return out


if __name__ == "__main__":
    import sys

    pairs = load_harpaz(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
    for k, v in summary(pairs).items():
        print(f"{k:24} {v}")
    print("\nFirst 5 positive pairs:")
    for p in [p for p in pairs if p.positive][:5]:
        print(f"  {p.drug:22} {p.event:28} changed {p.label_change}  12-month cut-off {p.cutoff(12)}")
    print("\nSaved", write_csv(pairs))