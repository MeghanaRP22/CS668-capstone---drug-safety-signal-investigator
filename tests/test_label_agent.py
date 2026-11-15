"""Tests for the Label agent (DSI-37). Fake label tool + fake model: no internet, no Ollama."""
import pytest

from dsi import llm
from dsi.agents.label_agent import check_answer, run_label_agent
from dsi.agents.tools import ToolBox
from dsi.connectors.labels import LabelCheck
from dsi.state import InvestigationState


class FakeLabels:
    def __init__(self, on_label=False, found=True):
        self.on_label, self.found = on_label, found

    def was_on_label(self, drug, term, date):
        if not self.found:
            return LabelCheck(drug, term, date, None, None, None, None)
        return LabelCheck(drug, term, date, "set1", 19, "20170501", self.on_label)


def setup(on_label=False, found=True):
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    return s, ToolBox(s, mode="direct", labels=FakeLabels(on_label, found))


def model(answer):
    """A fake ask_json that always returns `answer` (and remembers the prompt)."""
    def ask_json(prompt, system=None, required=None):
        ask_json.prompt = prompt
        return answer
    return ask_json


def test_good_model_answer_is_used():
    s, box = setup(on_label=False)
    fake = model({"status": "not_on_label", "finding": "Aortic aneurysm was not on the label on 2017-12-31 [E1]."})
    r = run_label_agent(s, box, ask_json=fake)
    assert r["status"] == "not_on_label" and r["used_model_text"] is True
    assert s.findings[0].agent == "label" and s.findings[0].evidence_ids == ["E1"]
    assert "[E1]" in fake.prompt and "NOT on the label" in fake.prompt   # the model saw the evidence


def test_wrong_status_from_model_is_overruled_by_code():
    s, box = setup(on_label=True)                            # tool says: ON the label
    r = run_label_agent(s, box, ask_json=model({"status": "not_on_label", "finding": "Not on label [E1]."}))
    assert r["status"] == "on_label"                         # code decides, not the model
    assert r["used_model_text"] is False and "contradicts" in r["model_problems"][0]
    assert "was already on the ciprofloxacin label" in r["finding"] and "[E1]" in r["finding"]


def test_missing_or_invented_citation_is_rejected():
    assert "does not cite" in check_answer({"status": "on_label", "finding": "It was on the label."},
                                           "on_label", ["E1"])[0]
    assert "not given" in check_answer({"status": "on_label", "finding": "On the label [E7]."},
                                       "on_label", ["E1"])[0]


def test_text_true_is_not_accepted_as_status():
    problems = check_answer({"status": "true", "finding": "x [E1]"}, "on_label", ["E1"])
    assert "must be one of" in problems[0]


def test_no_label_found():
    s, box = setup(found=False)
    r = run_label_agent(s, box, ask_json=model({"status": "no_label", "finding": "No label was in force [E1]."}))
    assert r["status"] == "no_label" and r["used_model_text"] is True


def test_model_failure_uses_safe_template():
    s, box = setup(on_label=False)

    def broken(prompt, system=None, required=None):
        raise llm.LLMError("no usable JSON")
    r = run_label_agent(s, box, ask_json=broken)
    assert r["used_model_text"] is False
    assert r["finding"] == "Aortic aneurysm was not on the ciprofloxacin label in force on 2017-12-31 [E1]."


def test_tool_error_gives_error_and_no_finding():
    s = InvestigationState(drug="x", event="y", event_terms=["Y"], as_of="20171231")

    class Down:
        def was_on_label(self, *a):
            raise ConnectionError("DailyMed down")
    box = ToolBox(s, mode="direct", labels=Down())
    r = run_label_agent(s, box, ask_json=model({}))
    assert r["status"] == "error" and "DailyMed down" in r["error"] and s.findings == []


@pytest.mark.parametrize("agent_answer", [{"status": "on_label"}, {"finding": "x [E1]"}])
def test_incomplete_answer_falls_back(agent_answer):
    s, box = setup(on_label=True)
    r = run_label_agent(s, box, ask_json=model(agent_answer))
    assert r["used_model_text"] is False and r["status"] == "on_label"