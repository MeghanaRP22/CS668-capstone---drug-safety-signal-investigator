"""Tests for the B4 single-agent baseline (DSI-44). Fake data and fake model: no internet, no Ollama."""
import importlib.util
from datetime import date
from pathlib import Path

from dsi import backtest, llm, single_agent
from dsi.agents.tools import ToolBox
from dsi.reference import ReferencePair
from tests.test_tools import FakeFaers, FakeLabels, FakePubMed, new_state

POS = ReferencePair("ciprofloxacin", "aortic aneurysm", True, date(2013, 6, 1), ["AORTIC ANEURYSM"])


def fake_box(state):
    return ToolBox(state, mode="direct", faers=FakeFaers(), labels=FakeLabels(), pubmed=FakePubMed())


def model(answer):
    seen = {}

    def ask(prompt, system=None, required=None):
        seen["prompt"], seen["system"] = prompt, system
        return answer
    ask.seen = seen
    return ask


GOOD = {"label_status": "not_on_label", "reports_signal": True, "relevant_papers": True,
        "category": "new_signal",
        "report": "Aortic aneurysm was not on the label in force on the date [E1]. "
                  "There were 42 reports [E2]. Two papers discussed it [E3][E4]."}


def test_one_call_sees_all_evidence_and_flags():
    s = new_state()
    ask = model(GOOD)
    with fake_box(s) as box:
        out = single_agent.investigate(s, box, ask)
    assert out["flag"] is True and out["category"] == "new_signal"
    assert out["label_status"] == "not_on_label" and out["label_correct"] == 1
    assert out["report_ok"] == 1, out["report_problems"]
    assert "[E1]" in ask.seen["prompt"] and "Paper B" in ask.seen["prompt"]       # every tool answer is shown
    assert {c.agent for c in s.tool_log} == {"supervisor"}                       # one agent did all the calls


def test_bad_report_is_measured_but_not_changed():
    s = new_state()
    bad = {**GOOD, "label_status": "on_label",
           "report": "Ciprofloxacin causes aortic aneurysm. There were 99 reports [E2]."}
    with fake_box(s) as box:
        out = single_agent.investigate(s, box, model(bad))
    assert out["flag"] is True                                  # nothing is overruled
    assert out["label_correct"] == 0 and out["report_ok"] == 0
    for words in ("cites no evidence", "numbers not found", "causal wording"):
        assert words in out["report_problems"]


def test_invalid_category_is_not_a_flag():
    s = new_state()
    with fake_box(s) as box:
        out = single_agent.investigate(s, box, model({**GOOD, "category": "maybe"}))
    assert out["flag"] is False and out["report_ok"] == 0


def test_backtest_row_and_error(tmp_path):
    row = backtest.run_single_agent(POS, 12, ask_json=model(GOOD), make_box=fake_box, save_dir=tmp_path)
    assert row["system"] == "single_agent" and row["flag"] is True and list(tmp_path.iterdir())

    def boom(*a, **k):
        raise llm.LLMError("no JSON")
    assert "LLMError" in backtest.run_single_agent(POS, 12, ask_json=boom, make_box=fake_box)["error"]


def test_compare_helpers():
    spec = importlib.util.spec_from_file_location("cmp", Path(__file__).parents[1] / "scripts" / "compare_systems.py")
    cmp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp)
    assert cmp.mcnemar_exact(11, 11) == 1.0
    assert cmp.mcnemar_exact(10, 0) == 0.002
    assert cmp.wilson(24, 60) == [0.286, 0.526]
