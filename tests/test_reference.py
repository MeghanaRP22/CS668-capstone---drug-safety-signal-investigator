"""Tests for loading the Harpaz answer key (DSI-12). Uses a tiny fake Excel file, no download needed."""
from datetime import date

import pandas as pd
import pytest

from dsi.reference import ReferencePair, load_harpaz, summary


@pytest.fixture
def fake_harpaz(tmp_path):
    """A 3-pair version of the Harpaz Excel file, with the same 4 sheets and column names."""
    path = tmp_path / "harpaz.xlsx"
    with pd.ExcelWriter(path) as xl:
        pd.DataFrame({"EVENT_CONCEPT_NAME": ["Acute liver injury", "Acute kidney injury", "Acute liver injury"],
                      "DRUG_CONCEPT_NAME": ["Drug A", "Drug B", "Drug C"],
                      "GROUND_TRUTH": [1, 1, 0]}).to_excel(xl, sheet_name="Reference Standard", index=False)
        # like the real file: the event name only on the first row of each group
        pd.DataFrame({"EVENT_CONCEPT_NAME": ["Acute liver injury", None, "Acute kidney injury"],
                      "MEDDRA_PT": ["Drug-induced liver injury", "Hepatitis", "Acute kidney injury"],
                      "DEFINITION_LEVEL": ["narrow", "broad", "narrow"],
                      "MDR_CODE": [1, 2, 3], "UMLS_CUI": ["a", "b", "c"]}).to_excel(
            xl, sheet_name="Event Definitions", index=False)
        pd.DataFrame({"DRUG_CONCEPT_NAME": ["Drug A", "Drug B", "Drug C"],
                      "RXNORM_CODE": [1, 2, 3]}).to_excel(xl, sheet_name="Drugs", index=False)
        pd.DataFrame({"EVENT_CONCEPT_NAME": ["Acute liver injury", "Acute kidney injury"],
                      "DRUG_CONCEPT_NAME": ["Drug A", "Drug B"],
                      "LABEL_CHANGE_MONTH": [3, 11], "YEAR_IMPLICATED_BRAND_APPROVED": [2000, 2005],
                      "BW": [1, None], "W": [None, 1], "AR": [None, None], "AR_POSTMARKETING": [None, 1]}).to_excel(
            xl, sheet_name="Labeling Information", index=False)
    return path


def test_counts(fake_harpaz):
    s = summary(load_harpaz(fake_harpaz))
    assert (s["pairs"], s["positive"], s["negative"], s["drugs"], s["events"]) == (3, 2, 1, 3, 2)
    assert s["positives_missing_date"] == 0


def test_positive_gets_date_terms_and_sections(fake_harpaz):
    a = next(p for p in load_harpaz(fake_harpaz) if p.drug == "drug a")
    assert a.positive and a.event == "acute liver injury"
    assert a.label_change == date(2013, 3, 1)
    assert a.meddra_narrow == ["DRUG-INDUCED LIVER INJURY"] and a.meddra_broad == ["HEPATITIS"]
    assert a.sections == ["boxed warning"]


def test_negative_has_no_date_and_uses_start_of_2013(fake_harpaz):
    c = next(p for p in load_harpaz(fake_harpaz) if p.drug == "drug c")
    assert not c.positive and c.label_change is None
    assert c.reference_date == date(2013, 1, 1)


def test_cutoff_counts_back_whole_months():
    p = ReferencePair("x", "y", True, date(2013, 3, 1))
    assert p.cutoff(12) == "20120229"   # data up to the end of Feb 2012 (leap year)
    assert p.cutoff(6) == "20120831"
    assert p.cutoff(24) == "20110228"


def test_wrong_file_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.xlsx"
    pd.DataFrame({"A": [1]}).to_excel(bad, index=False)
    with pytest.raises(ValueError, match="Harpaz"):
        load_harpaz(bad)


def test_old_column_name_still_works(fake_harpaz, tmp_path):
    """The paper calls the status column TEST_CASE_STATUS; the download calls it GROUND_TRUTH."""
    sheets = pd.read_excel(fake_harpaz, sheet_name=None)
    sheets["Reference Standard"] = sheets["Reference Standard"].rename(columns={"GROUND_TRUTH": "TEST_CASE_STATUS"})
    path = tmp_path / "old.xlsx"
    with pd.ExcelWriter(path) as xl:
        for name, df in sheets.items():
            df.to_excel(xl, sheet_name=name, index=False)
    assert summary(load_harpaz(path))["positive"] == 2