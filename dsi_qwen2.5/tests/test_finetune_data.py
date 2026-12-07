"""Tests for fine-tuning data collection (DSI-46). Fake agents/model: no internet, no Ollama."""
import json

import pytest

from dsi import llm
from dsi.agents.literature_agent import run_literature_agent
from dsi.agents.tools import ToolBox
from dsi.finetune_data import (Recorder, harpaz_drugs, label_or_data_examples, literature_examples,
                               load_pairs, run_pair)
from dsi.state import InvestigationState

META = {"drug": "ciprofloxacin", "event": "aortic aneurysm", "as_of": "20171231"}


def paper(pmid, title):
    return {"pmid": pmid, "title": title, "journal": "J", "year": "2015", "evidence_id": f"PMID:{pmid}",
            "abstract": "Some abstract."}


class FakePubMed:
    def evidence(self, drug, terms, as_of, limit=5):
        arts = [paper("1", "Ciprofloxacin and aortic aneurysm risk"), paper("2", "Salmonella aneurysm treated")]
        return {"drug": drug, "event_terms": terms, "as_of": as_of, "total_found": 2, "articles": arts}


def fake_model(*answers):
    it = iter(answers)

    def ask(prompt, system=None, required=None):
        a = next(it)
        if isinstance(a, Exception):
            raise a
        return a
    return ask


def call(answer, agent="label", prompt="P1"):
    return {"agent": agent, "system": "S", "prompt": prompt, "required": [], "answer": answer}


def test_recorder_forwards_and_remembers():
    rec = Recorder(fake_model({"x": 1}, llm.LLMError("bad")))
    rec.agent = "data"
    assert rec("q1", system="s") == {"x": 1}
    with pytest.raises(llm.LLMError):
        rec("q2")
    assert [c["prompt"] for c in rec.for_agent("data")] == ["q1", "q2"]
    assert rec.calls[1]["error"] == "bad"


def test_label_example_model_vs_code_source():
    res = {"status": "not_on_label", "finding": "Not on the label [E1]."}
    ex = label_or_data_examples("label", [call({"finding": "Not on the label [E1]."})], res, META)
    assert ex[0]["meta"]["source"] == "model"
    target = json.loads(ex[0]["messages"][2]["content"])
    assert target == {"status": "not_on_label", "finding": "Not on the label [E1]."}
    ex = label_or_data_examples("label", [call({"finding": "wrong"}, prompt="first"),
                                          call({"finding": "still wrong"}, prompt="retry")], res, META)
    assert ex[0]["meta"]["source"] == "code" and ex[0]["messages"][1]["content"] == "first"


def test_no_model_call_or_no_finding_gives_no_example():
    assert label_or_data_examples("data", [], {"finding": "x"}, META) == []
    assert label_or_data_examples("data", [call({})], {"status": "error", "finding": None}, META) == []


def lit_run(answer):
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    rec = Recorder(fake_model(answer, answer))
    rec.agent = "literature"
    run_literature_agent(s, ToolBox(s, mode="direct", pubmed=FakePubMed()), ask_json=rec)
    return literature_examples(s, rec.for_agent("literature"), META)


def test_literature_good_answer_kept_as_model():
    ex = lit_run({"papers": [{"id": "E1", "role": "side_effect"}, {"id": "E2", "role": "treatment"}],
                  "finding": "One paper reported aortic aneurysm with ciprofloxacin [E1]."})
    assert ex and ex[0]["meta"]["source"] == "model"
    assert json.loads(ex[0]["messages"][2]["content"])["papers"][1] == {"id": "E2", "role": "treatment"}


def test_literature_good_labels_bad_sentence_fixed_by_code():
    ex = lit_run({"papers": [{"id": 1, "role": "side_effect"}, {"id": "[E2]", "role": "treatment"}],
                  "finding": "Ciprofloxacin causes aneurysm [E2]."})
    t = json.loads(ex[0]["messages"][2]["content"])
    assert ex[0]["meta"]["source"] == "code" and "[E1]" in t["finding"] and "[E2]" not in t["finding"]
    assert t["papers"][0]["id"] == "E1"                       # untidy IDs cleaned


def test_literature_bad_labels_dropped():
    assert lit_run({"papers": [{"id": "E1", "role": "side_effect"}], "finding": "x [E1]."}) == []


def test_run_pair_with_fake_agents():
    def label(state, box, ask_json):
        ask_json("label prompt", system="S")
        return {"status": "not_on_label", "finding": "Not on the label [E1]."}

    def data(state, box, ask_json):
        raise RuntimeError("openFDA down")

    def lit(state, box, ask_json):
        return {"status": "no_papers", "finding": "No papers [E2]."}

    class Box:
        def __init__(self, state): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    p = {"drug": "x", "event": "y", "event_term": "Y", "as_of": "20150101"}
    ex, raw, st = run_pair(p, {"label": label, "data": data, "literature": lit}, Box,
                           ask_json=fake_model({"status": "not_on_label", "finding": "Not on the label [E1]."}))
    assert len(ex) == 1 and ex[0]["meta"]["agent"] == "label" and len(raw) == 1
    assert st["data"].startswith("crash") and st["literature"] == "no_papers"


def test_leakage_check(tmp_path):
    h = tmp_path / "h.csv"
    h.write_text("drug,event,truth\nRosuvastatin,thrombocytopenia,1\n")
    pairs = tmp_path / "p.csv"
    pairs.write_text("drug,event,event_term,as_of\nrosuvastatin,x,X,20150101\natorvastatin,y,Y,20150101\n")
    kept, dropped = load_pairs(pairs, harpaz_drugs(h))
    assert [k["drug"] for k in kept] == ["atorvastatin"] and dropped[0]["drug"] == "rosuvastatin"
    with pytest.raises(FileNotFoundError):
        harpaz_drugs(tmp_path / "missing.csv")