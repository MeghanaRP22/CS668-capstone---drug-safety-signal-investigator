"""Tests for the agent backtest (DSI-43). Fake agents and fake model: no internet, no Ollama."""
import csv
from datetime import date

from dsi import backtest, llm
from dsi.agents import critic_agent
from dsi.reference import ReferencePair

POS = ReferencePair("ciprofloxacin", "aortic aneurysm", True, date(2013, 6, 1), ["AORTIC ANEURYSM"])
NEG = ReferencePair("losartan", "tinnitus", False, None, ["TINNITUS"])
NOTERMS = ReferencePair("x", "odd event", False, None, [])


def fake_agents(label="not_on_label", data="flagged", lit="relevant_papers"):
    def label_agent(s, box, ask_json):
        ask_json("q", system="You are the Label agent in a drug safety team.")
        i = s.add_evidence("LABEL:x", "label", "NOT on the label", "label")
        s.add_finding("label", f"Not on the label [{i}].", [i])
        return {"status": label, "finding": f"Not on the label [{i}]."}

    def data_agent(s, box, ask_json):
        i = s.add_evidence("FAERS:x", "faers", "42 reports; ROR 1.83", "data")
        s.add_finding("data", f"There were 42 reports, ROR 1.83 [{i}].", [i])
        return {"status": data, "finding": f"There were 42 reports, ROR 1.83 [{i}]."}

    def lit_agent(s, box, ask_json):
        i = s.add_evidence("PMID:1", "literature", "meta-analysis (J, 2017)", "literature")
        s.add_finding("literature", f"A meta-analysis reported it [{i}].", [i])
        return {"status": lit, "used_model_labels": True, "used_model_text": False}
    return {"label": label_agent, "data": data_agent, "literature": lit_agent}


class Box:
    def __init__(self, state): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


def model(report="Not on the label [E1]. There were 42 reports, ROR 1.83 [E2].", category="new_signal"):
    def ask(prompt, system=None, required=None):
        if system == critic_agent.SYSTEM:
            return {"supported": True}
        if system and "Label agent" in system:
            return {"status": "not_on_label", "finding": "wrong text"}
        return {"report": report, "category": category}
    return ask


def test_cutoff_matches_baselines():
    row = backtest.base_row(POS, 12, "agents")
    assert row["cutoff"] == POS.cutoff(12) == "20120531"
    assert backtest.base_row(NEG, 12, "agents")["cutoff"] == "20111231"


def test_agents_new_signal_is_flagged_and_rates_recorded(tmp_path):
    row = backtest.run_agents(POS, 12, ask_json=model(), runners=fake_agents(), make_box=Box, save_dir=tmp_path)
    assert row["flag"] is True and row["category"] == "new_signal" and row["finalized_by"] == "model"
    assert row["label_status"] == "not_on_label" and row["label_model_ok"] == 0
    assert row["literature_model_labels"] == 1 and row["literature_model_text"] == 0
    assert len(list(tmp_path.glob("*.json"))) == 1                     # audit trail saved


def test_agents_on_label_is_not_flagged():
    row = backtest.run_agents(NEG, 12, ask_json=model(category="known"), runners=fake_agents(label="on_label"),
                              make_box=Box)
    assert row["flag"] is False and row["category"] == "known"


def test_pair_without_terms_is_skipped():
    assert backtest.run_agents(NOTERMS, 12, runners=fake_agents(), make_box=Box)["note"]


def test_qwen_alone():
    row = backtest.run_qwen_alone(POS, 12, ask_json=lambda p, system=None, required=None:
                                  {"signal": "yes", "reason": "known risk"})
    assert row["flag"] is True and row["system"] == "qwen_alone"
    row = backtest.run_qwen_alone(POS, 12, ask_json=lambda *a, **k: {"signal": "maybe"})
    assert "unusable" in row["error"] and "flag" not in row

    def boom(*a, **k):
        raise llm.LLMError("no JSON")
    assert backtest.run_qwen_alone(POS, 12, ask_json=boom)["error"].startswith("LLMError")


def test_confusion_and_comparable_set(tmp_path):
    rows = [{"drug": "a", "event": "e", "positive": "1", "flag": "True"},
            {"drug": "b", "event": "e", "positive": "1", "flag": "False"},
            {"drug": "c", "event": "e", "positive": "0", "flag": "False"},
            {"drug": "d", "event": "e", "positive": "0", "flag": "True"},
            {"drug": "e", "event": "e", "positive": "0", "error": "boom"}]
    m = backtest.confusion(rows)
    assert (m["scored"], m["tp"], m["fn"], m["fp"], m["tn"]) == (4, 1, 1, 1, 1) and m["sensitivity"] == 0.5
    base = tmp_path / "b.csv"
    with base.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["drug", "event", "months_before", "note"])
        w.writeheader()
        w.writerows([{"drug": "a", "event": "e", "months_before": 12, "note": ""},
                     {"drug": "c", "event": "e", "months_before": 12, "note": ""},
                     {"drug": "d", "event": "e", "months_before": 12, "note": "drug not found in FAERS"}])
    keys = backtest.comparable_keys(12, base)
    assert keys == {("a", "e"), ("c", "e")}
    assert backtest.confusion(rows, keys)["scored"] == 2


def test_model_rates():
    rows = [{"label_model_ok": "1", "finalized_by": "model"}, {"label_model_ok": "0", "finalized_by": "code"},
            {"label_model_ok": ""}]
    r = backtest.model_rates(rows)
    assert r["label_model_ok"] == {"n": 2, "model_accepted": 0.5}
    assert r["supervisor_report_by_model"]["share"] == 0.5


def test_agent_detection():
    assert backtest._agent_of("You are the Label agent in a drug safety team.") == "label"
    assert backtest._agent_of(critic_agent.SYSTEM) == "critic"
    assert backtest._agent_of(None) == "other"


def test_main_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path)
    monkeypatch.setattr(backtest, "load_harpaz", lambda ref: [POS, NEG])
    monkeypatch.setattr(backtest, "run_qwen_alone", lambda p, m: {**backtest.base_row(p, m, "qwen_alone"), "flag": p.positive})
    s = backtest.main("qwen_alone", 12)
    assert s["all_scored"]["sensitivity"] == 1.0 and s["rows"] == 2
    s = backtest.main("qwen_alone", 12)                                 # second run: nothing new
    assert s["rows"] == 2