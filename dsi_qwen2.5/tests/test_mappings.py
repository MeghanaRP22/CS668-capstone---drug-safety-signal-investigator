"""Tests for the mapping table, part 4c (DSI-4). Fake normalisers, no internet needed."""
import csv

from dsi.mappings import COLUMNS, build_rows, write_table
from dsi.normalize import DrugName, EventTerm


class FakeDrugs:
    def to_generic(self, name):
        return DrugName(name, "ciprofloxacin", "brand name")


class FakeEvents:
    def to_meddra(self, term):
        if term == "tummy ache":
            return EventTerm(term, None, "not found", 0, ["ABDOMINAL PAIN", "ABDOMINAL PAIN UPPER"])
        return EventTerm(term, "AORTIC ANEURYSM", "MedDRA term", 4_800)


def test_one_drug_row_and_one_event_row_per_case():
    rows = build_rows([("Cipro", "aortic aneurysm")], FakeDrugs(), FakeEvents())
    assert [r["type"] for r in rows] == ["drug", "event"]
    assert rows[0]["standard_name"] == "ciprofloxacin"
    assert rows[1]["standard_name"] == "AORTIC ANEURYSM" and rows[1]["faers_reports"] == 4_800


def test_not_found_keeps_suggestions():
    rows = build_rows([("Cipro", "tummy ache")], FakeDrugs(), FakeEvents())
    assert rows[1]["standard_name"] == "" and rows[1]["matched_by"] == "not found"
    assert rows[1]["suggestions"] == "ABDOMINAL PAIN; ABDOMINAL PAIN UPPER"


def test_table_is_saved_as_csv(tmp_path):
    rows = build_rows([("Cipro", "aortic aneurysm")], FakeDrugs(), FakeEvents())
    path = write_table(rows, tmp_path / "maps" / "name_mappings.csv")
    with path.open() as f:
        saved = list(csv.DictReader(f))
    assert list(saved[0].keys()) == COLUMNS
    assert len(saved) == 2 and saved[0]["typed"] == "Cipro"