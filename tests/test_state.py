"""Tests for the shared state and evidence store (DSI-6)."""
import pytest

from dsi.state import MAX_REVISIONS, MAX_TOOL_CALLS_PER_AGENT, InvestigationState


@pytest.fixture
def state():
    return InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                              event_terms=["AORTIC ANEURYSM"], as_of="20171231")


def test_evidence_gets_short_ids_and_no_duplicates(state):
    e1 = state.add_evidence("FAERS:ciprofloxacin|AORTIC ANEURYSM|20171231", "faers", "42 reports", "data")
    e2 = state.add_evidence("PMID:28739200", "literature", "2017 meta-analysis", "literature")
    again = state.add_evidence("PMID:28739200", "literature", "same paper again", "literature")
    assert (e1, e2, again) == ("E1", "E2", "E2")
    assert len(state.evidence) == 2


def test_finding_must_cite_real_evidence(state):
    state.add_evidence("PMID:1", "literature", "paper", "literature")
    state.add_finding("literature", "A study links the drug to the event.", ["E1"])
    with pytest.raises(ValueError, match="does not exist"):
        state.add_finding("literature", "Made-up claim.", ["E9"])
    with pytest.raises(ValueError, match="at least one"):
        state.add_finding("data", "No source.", [])


def test_unknown_citations_in_draft(state):
    state.add_evidence("PMID:1", "literature", "paper", "literature")
    state.draft = "Reports rose [E1]; a trial confirmed it [E7]."
    assert state.unknown_citations() == ["E7"]


def test_tool_call_limit(state):
    for _ in range(MAX_TOOL_CALLS_PER_AGENT):
        assert state.can_call_tool("data")
        state.log_tool("data", "faers_2x2", {"drug": "x"})
    assert not state.can_call_tool("data")
    assert state.can_call_tool("label")          # other agents keep their own budget


def test_revision_limit(state):
    for _ in range(MAX_REVISIONS):
        assert state.can_revise()
        state.add_verdict(False, ["claim without evidence"])
    assert not state.can_revise()
    state.add_verdict(True)
    assert state.revisions == MAX_REVISIONS


def test_save_and_load(state, tmp_path):
    state.add_evidence("PMID:1", "literature", "paper", "literature")
    state.category = "new_signal"
    path = state.save(tmp_path / "run.json")
    back = InvestigationState.load(path)
    assert back == state
    assert back.evidence_table() == "[E1] paper (PMID:1)"


def test_category_must_be_one_of_three(state):
    with pytest.raises(ValueError):
        InvestigationState(**{**state.model_dump(), "category": "probably bad"})