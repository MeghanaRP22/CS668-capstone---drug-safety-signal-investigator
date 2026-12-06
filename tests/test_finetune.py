"""Fine-tuning data: the training pairs never share a drug with the test pairs, and the run filter works."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from verisignal import config, reference

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data" / "finetune" / "train_pairs.csv"


def _load_script(name: str):
    sys.path.insert(0, str(ROOT / "scripts" / "finetune"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "finetune" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_training_pairs_share_no_test_drug():
    pairs = reference.load_pair_file(str(PAIRS))
    assert len(pairs) > 400
    assert not {p.drug.lower() for p in pairs} & reference.test_drugs()
    assert all(reference.shares_test_drug(p.drug) is None for p in pairs)


def test_pair_file_with_a_test_drug_is_refused(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("drug,event,positive,anchor\nAbacavir,Acute liver injury,1,2010-07-01\n"
                   "Tenofovir,Acute kidney injury,1,2010-07-01\n")
    with pytest.raises(ValueError, match="Tenofovir"):
        reference.load_pair_file(str(bad))


def test_every_training_event_has_terms():
    for p in reference.load_pair_file(str(PAIRS)):
        assert reference.terms_for(p.event), p.event


def test_harpaz_pairs_unchanged_without_pair_file():
    assert not config.PAIRS_FILE
    assert len(reference.load_pairs()) == 137


def _run(positive: bool, verdict: str, score: float, claim: str, ids=("E1",)):
    return {"run_id": "r", "positive": positive, "report": {"verdict": verdict, "score": score,
            "claims": [{"text": claim, "evidence_ids": list(ids)}]}}


EVIDENCE = [
    {"eid": "E1", "tool": "report_counts", "result": {"a": 12, "b": 900, "c": 3000, "d": 4000000, "ror": 2.1,
                                                      "ror_lo": 1.2, "ror_signal": True}},
    {"eid": "E2", "tool": "label_at_cutoff", "result": {"found_label": True, "event_in_label": False}},
    {"eid": "E3", "tool": "search_literature", "result": {"total": 2, "articles": []}},
]


@pytest.mark.parametrize("rec,why", [
    (_run(True, "new signal", 0.7, "12 reports name the drug and event (ROR 2.1) [E1]."), None),
    (_run(False, "new signal", 0.7, "12 reports name the drug and event [E1]."), "called a negative control 'new signal'"),
    (_run(True, "insufficient", 0.2, "12 reports [E1]."), "missed a true association"),
    (_run(True, "known", 0.2, "12 reports [E1]."), "verdict breaks the label rule"),
    (_run(True, "new signal", 0.3, "12 reports [E1]."), "score disagrees with verdict"),
    (_run(True, "new signal", 0.7, "15 reports name the pair [E1]."), "claim states a number not in its evidence"),
    (_run(True, "new signal", 0.7, "12 reports [E9].", ids=("E9",)), "claim cites a missing evidence ID"),
])
def test_reject_reason(monkeypatch, rec, why):
    mod = _load_script("make_sft_data")
    monkeypatch.setattr(mod.evidence, "all_for", lambda run_id: EVIDENCE)
    assert mod.reject_reason(rec) == why


def test_run_missing_a_source_is_rejected(monkeypatch):
    mod = _load_script("make_sft_data")
    monkeypatch.setattr(mod.evidence, "all_for", lambda run_id: EVIDENCE[:2])
    assert mod.reject_reason(_run(True, "new signal", 0.7, "12 reports [E1].")) == "did not consult search_literature"


def test_hf_message_keeps_tool_calls():
    fmt = _load_script("sft_format")
    m = {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "function": {
        "index": 0, "name": "report_counts", "arguments": {"drug": "D", "event": "E"}}}]}
    assert fmt.hf_message(m) == {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "report_counts", "arguments": {"drug": "D", "event": "E"}}}]}
    assert json.dumps(fmt.hf_message({"role": "tool", "content": "{}"})) == '{"role": "tool", "content": "{}"}'
