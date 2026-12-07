"""Tests for the MCP tool layer (DSI-9): time lock, evidence IDs, errors. No internet."""
import asyncio

import pytest

from dsi.connectors.faers import TwoByTwo
from dsi.connectors.labels import LabelCheck
from dsi import mcp_servers as m


class FakeFaers:
    def __init__(self):
        self.cutoffs = []

    def two_by_two(self, drug, terms, cutoff):
        self.cutoffs.append(cutoff)
        return TwoByTwo(drug, "; ".join(terms), cutoff, 42, 958, 4728, 8_000_000)

    def _search(self, drug, terms, cutoff, start="20040101"):
        return f"{start}-{cutoff}"

    def _get(self, params):
        return {"meta": {"results": {"total": 5}}}

    def top_events(self, drug, cutoff, limit):
        return [("NAUSEA", 100)]


class FakeLabels:
    def was_on_label(self, drug, term, date):
        return LabelCheck(drug, term, date, "set-1", 7, "20150301", term == "tendon rupture")


class FakePubMed:
    def evidence(self, drug, terms, as_of, limit=10):
        return {"drug": drug, "event_terms": terms, "as_of": as_of, "total_found": 1,
                "articles": [{"evidence_id": "PMID:1"}]}


def test_clamp_never_goes_past_ceiling():
    assert m.clamp("20190101", "20171231") == ("20171231", True)
    assert m.clamp("2016-06-30", "20171231") == ("20160630", False)
    assert m.clamp(None, "20171231") == ("20171231", False)
    with pytest.raises(ValueError):
        m.clamp("2017-13-45", "20171231")


def test_faers_counts_uses_clamped_date_and_gives_evidence_id():
    f = FakeFaers()
    out = m.faers_counts(f, "20171231", "Ciprofloxacin", ["aortic aneurysm"], as_of="20200101")
    assert f.cutoffs == ["20171231"] and out["clamped"] is True and out["a"] == 42
    assert out["evidence_id"] == "FAERS:ciprofloxacin|AORTIC ANEURYSM|20171231"


def test_trend_stops_at_as_of_year():
    out = m.faers_trend(FakeFaers(), "20061231", "x", ["y"])
    assert [r["year"] for r in out["by_year"]] == [2004, 2005, 2006]


def test_label_check_reports_each_term_and_version():
    out = m.label_check(FakeLabels(), "20171231", "cipro", ["aortic aneurysm", "tendon rupture"])
    assert out["terms"] == [{"term": "aortic aneurysm", "on_label": False},
                            {"term": "tendon rupture", "on_label": True}]
    assert out["evidence_id"] == "LABEL:set-1:v7"


def test_pubmed_is_clamped():
    out = m.pubmed_search(FakePubMed(), "20171231", "cipro", ["aneurysm"], as_of="20250101")
    assert out["as_of"] == "20171231" and out["clamped"] is True


def test_errors_become_messages_not_crashes():
    def boom():
        raise RuntimeError("openFDA down")
    assert m.safe(boom) == {"error": "RuntimeError: openFDA down"}


def test_servers_expose_the_right_tools():
    names = {}
    for which, kw in [("faers", {"faers": FakeFaers()}), ("labels", {"labels": FakeLabels()}),
                      ("literature", {"pubmed": FakePubMed()})]:
        server = m.build_server(which, "20171231", **kw)
        names[which] = sorted(t.name for t in asyncio.run(server.list_tools()))
    assert names == {"faers": ["faers_2x2", "faers_by_year", "faers_top"],
                     "labels": ["label_on_date"], "literature": ["literature_search"]}


def test_tool_call_through_mcp_respects_time_lock():
    server = m.build_server("faers", "20171231", faers=FakeFaers())
    result = asyncio.run(server.call_tool("faers_2x2", {"drug": "cipro", "event_terms": ["x"], "as_of": "20300101"}))
    assert "20171231" in str(result) and '"clamped": true' in str(result).replace("True", "true")