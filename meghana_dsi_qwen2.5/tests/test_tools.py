"""Tests for the ToolBox (DSI-36).

Part 1 uses mode="direct" with fake data (fast, no internet).
Part 2 starts the REAL MCP servers. To stay offline, we put the FAERS answers in a cache folder
first - the servers read the cache instead of calling openFDA.
"""
import hashlib
import json

import pytest

from dsi.agents.tools import ToolBox
from dsi.connectors.faers import FaersClient, TwoByTwo
from dsi.connectors.labels import LabelCheck
from dsi.state import MAX_TOOL_CALLS_PER_AGENT, InvestigationState


def new_state():
    return InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                              event_terms=["AORTIC ANEURYSM"], as_of="20171231")


# --------------------------------------------------------------------------- #
# Part 1: rules of the ToolBox (direct mode, fake data)
# --------------------------------------------------------------------------- #
class FakeFaers:
    def __init__(self):
        self.cutoffs = []

    def two_by_two(self, drug, terms, cutoff):
        self.cutoffs.append(cutoff)
        return TwoByTwo(drug, "x", cutoff, 42, 9958, 5000, 4_985_000)

    def top_events(self, drug, cutoff, limit):
        return [("NAUSEA", 900), ("TENDON RUPTURE", 400)]


class FakeLabels:
    def was_on_label(self, drug, term, date):
        return LabelCheck(drug, term, date, "set1", 19, "20170501", False)


class FakePubMed:
    def evidence(self, drug, terms, as_of, limit=5):
        return {"drug": drug, "event_terms": terms, "as_of": as_of, "total_found": 2,
                "articles": [{"pmid": "111", "title": "Paper A", "journal": "J1", "year": "2015", "evidence_id": "PMID:111"},
                             {"pmid": "222", "title": "Paper B", "journal": "J2", "year": "2017", "evidence_id": "PMID:222"}]}


@pytest.fixture
def box():
    return ToolBox(new_state(), mode="direct", faers=FakeFaers(), labels=FakeLabels(), pubmed=FakePubMed())


def test_faers_call_adds_stats_evidence_and_log(box):
    out = box.call("data", "faers_2x2")
    assert out["evidence_ids"] == ["E1"]
    assert out["stats"]["b2_ror_ci"] is True
    ev = box.state.get_evidence("E1")
    assert ev.kind == "faers" and "42 FAERS reports" in ev.summary and "ROR" in ev.summary
    assert box.state.tool_log[0].agent == "data" and box.state.tool_log[0].ok


def test_time_lock_cannot_be_broken(box):
    out = box.call("data", "faers_2x2", as_of="20201231")
    assert out["clamped"] is True
    assert box._faers.cutoffs == ["20171231"]          # FAERS was never asked for 2020


def test_label_evidence_says_not_on_label(box):
    out = box.call("label", "label_on_date")
    assert "AORTIC ANEURYSM NOT on the label" in box.state.get_evidence(out["evidence_ids"][0]).summary


def test_literature_gives_one_evidence_per_paper(box):
    out = box.call("literature", "literature_search")
    assert out["evidence_ids"] == ["E1", "E2"]
    assert box.state.get_evidence("E2").source_id == "PMID:222"


def test_same_call_twice_reuses_evidence_id(box):
    first = box.call("data", "faers_2x2")["evidence_ids"]
    second = box.call("data", "faers_2x2")["evidence_ids"]
    assert first == second and len(box.state.evidence) == 1


def test_budget_and_unknown_tool(box):
    assert "unknown tool" in box.call("data", "delete_database")["error"]
    for _ in range(MAX_TOOL_CALLS_PER_AGENT - 1):
        box.call("data", "faers_top")
    out = box.call("data", "faers_top")
    assert "budget used up" in out["error"] and out["evidence_ids"] == []
    assert box.call("label", "label_on_date")["evidence_ids"]   # other agents keep their budget


def test_each_agent_only_uses_its_own_tools(box):
    out = box.call("label", "faers_2x2")                  # Label agent tries the FAERS server
    assert "not allowed" in out["error"] and out["evidence_ids"] == []
    assert "not allowed" in box.call("critic", "literature_search")["error"]   # Critic has no tools
    assert box.state.evidence == []                       # nothing was fetched
    assert box.call("supervisor", "faers_2x2")["evidence_ids"] == ["E1"]       # B4 single agent: all tools


def test_tool_error_is_returned_not_raised(box):
    class Broken:
        def two_by_two(self, *a):
            raise ConnectionError("openFDA down")
    box._faers = Broken()
    out = box.call("data", "faers_2x2")
    assert "openFDA down" in out["error"] and out["evidence_ids"] == []
    assert box.state.tool_log[-1].ok is False


# --------------------------------------------------------------------------- #
# Part 2: the REAL MCP servers (offline, using a prepared cache)
# --------------------------------------------------------------------------- #
@pytest.fixture
def cached_faers(tmp_path):
    """Write the 4 FAERS answers the 2x2 table needs into tmp_path/cache/openfda."""
    cache = tmp_path / "cache" / "openfda"
    cache.mkdir(parents=True)
    terms, cutoff = ["AORTIC ANEURYSM"], "20171231"
    totals = {("ciprofloxacin", tuple(terms)): 42, ("ciprofloxacin", None): 10_000,
              (None, tuple(terms)): 5_042, (None, None): 5_000_000}
    for (drug, event), total in totals.items():
        params = {"search": FaersClient._search(drug, list(event) if event else None, cutoff), "limit": 1}
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        (cache / f"{key}.json").write_text(json.dumps({"meta": {"results": {"total": total}}, "results": []}))
    return tmp_path


def test_real_mcp_servers_give_same_answer_as_direct(cached_faers):
    direct = ToolBox(new_state(), mode="direct", faers=FaersClient(cache_dir=str(cached_faers / "cache/openfda")))
    d = direct.call("data", "faers_2x2")

    s = new_state()
    with ToolBox(s, mode="mcp", cwd=str(cached_faers)) as box:       # starts 3 real MCP servers
        assert box.mcp.tool_names() == ["faers_2x2", "faers_by_year", "faers_top",
                                        "label_on_date", "literature_search"]
        m = box.call("data", "faers_2x2")
        late = box.call("data", "faers_2x2", as_of="20201231")       # asks for the future

    assert (m["a"], m["b"], m["c"], m["d"]) == (d["a"], d["b"], d["c"], d["d"]) == (42, 9958, 5000, 4985000)
    assert m["evidence_ids"] == ["E1"] and m["evidence_id"] == d["evidence_id"]
    assert late["clamped"] is True and late["as_of_used"] == "20171231"   # time lock held by the server
    assert s.tool_calls_used("data") == 2


def test_mcp_error_comes_back_as_message(cached_faers):
    s = new_state()
    with ToolBox(s, mode="mcp", cwd=str(cached_faers)) as box:
        out = box.call("data", "faers_2x2", as_of="not-a-date")
    assert "date must be YYYYMMDD" in out["error"] and out["evidence_ids"] == []
    assert s.tool_log[-1].ok is False