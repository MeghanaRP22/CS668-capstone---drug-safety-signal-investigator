"""Tests for the Harpaz baseline backtest (DSI-12b). Fake FAERS counts, no internet."""
from datetime import date

from dsi.baselines import confusion, event_terms, lead_times, run_pair, summarise
from dsi.connectors.faers import TwoByTwo
from dsi.reference import ReferencePair


class FakeClient:
    """Returns a strong signal for 'drug a', a weak one for everything else."""
    def __init__(self):
        self.calls = []

    def two_by_two(self, drug, event, cutoff):
        self.calls.append((drug, tuple(event), cutoff))
        if drug == "drug a":
            return TwoByTwo(drug, "; ".join(event), cutoff, 50, 950, 1_000, 98_000)    # ROR ~5 -> flagged
        if drug == "missing":
            return TwoByTwo(drug, "; ".join(event), cutoff, 0, 0, 1_000, 99_000)
        return TwoByTwo(drug, "; ".join(event), cutoff, 10, 990, 1_000, 98_000)        # ROR ~1 -> not flagged


POS = ReferencePair("drug a", "liver injury", True, date(2013, 6, 1), ["HEPATITIS"], ["JAUNDICE"])
MISS = ReferencePair("drug b", "liver injury", True, date(2013, 6, 1), ["HEPATITIS"])
NEG = ReferencePair("drug c", "liver injury", False, None, ["HEPATITIS"])


def test_run_pair_uses_cutoff_and_flags():
    client = FakeClient()
    row = run_pair(client, POS, 12)
    assert client.calls == [("drug a", ("HEPATITIS",), "20120531")]
    assert row["combined"] is True and row["positive"] == 1 and row["note"] == ""


def test_broad_definition_adds_terms():
    assert event_terms(POS, "narrow") == ["HEPATITIS"]
    assert event_terms(POS, "broad") == ["HEPATITIS", "JAUNDICE"]


def test_sensitivity_and_specificity():
    client = FakeClient()
    rows = [run_pair(client, p, 12) for p in (POS, MISS, NEG)]
    m = confusion(rows, "combined")
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 0, 1)
    assert m["sensitivity"] == 0.5 and m["specificity"] == 1.0


def test_unknown_drug_is_skipped_not_counted_as_miss():
    row = run_pair(FakeClient(), ReferencePair("missing", "x", True, date(2013, 6, 1), ["X"]), 6)
    assert row["note"] == "drug not found in FAERS"
    assert confusion([row], "combined")["skipped"] == 1


def test_lead_time_takes_earliest_window():
    client = FakeClient()
    rows = [run_pair(client, p, m) for p in (POS, MISS) for m in (6, 12, 24)]
    lt = lead_times(rows, "combined")
    assert lt["positives_caught_any_window"] == 1 and lt["median_lead_months"] == 24
    assert set(summarise(rows)["by_window"]) == {"6m", "12m", "24m"}
