"""Offline checks for name-blinding and for the zero-report rule."""
import importlib
import sys
from datetime import date

import pytest

from verisignal import blinding, evidence, labels, openfda, pubmed, reference

T = date(2011, 11, 30)


def test_blinder_hides_every_name_but_keeps_the_event():
    b = blinding.Blinder("Pantoprazole", "D417", ("PROTONIX", "Pantoprazole Sodium"))
    s = "PROTONIX (pantoprazole sodium) and Pantoprazole-induced dysgeusia; taste disorders with Protonix IV"
    out = b.text(s)
    assert "pantopra" not in out.lower() and "protonix" not in out.lower()
    assert "dysgeusia" in out and "taste disorders" in out
    assert out.count("D417") == 4


def test_blinder_catches_variants_and_synonyms_only():
    b = blinding.Blinder("Ursodeoxycholate", "D123")
    assert b.text("ursodeoxycholic acid, ursodeoxycholic, ursodiol and UDCA") == "D123, D123, D123 and D123"
    niacin = blinding.Blinder("Niacin", "D555")
    assert niacin.text("nicotinic acid flushing") == "D555 flushing"
    assert niacin.text("nicotine replacement") == "nicotine replacement"  # synonyms are matched whole
    methyl = blinding.Blinder("Methylphenidate", "D200")
    assert methyl.text("dexmethylphenidate") == "D200"


def test_blinder_nested_results_and_code_arguments():
    b = blinding.Blinder("Alfuzosin", "D300")
    r = b.obj({"drug": "Alfuzosin", "hits": [{"snippet": "alfuzosin HCl"}], "a": 29, "ok": True})
    assert r == {"drug": "D300", "hits": [{"snippet": "D300 HCl"}], "a": 29, "ok": True}
    assert b.is_code("D300") and b.is_code("Drug d300") and not b.is_code("D3001") and not b.is_code("Alfuzosin")
    assert b.names_drug("probably alfuzosin") and not b.names_drug("unknown")


def test_code_is_fixed_within_a_run_and_meaningless():
    assert blinding.code_for("run-1") == blinding.code_for("run-1")
    assert blinding.code_for("run-1").startswith("D") and len(blinding.code_for("run-1")) == 4


@pytest.fixture
def server(monkeypatch):
    """The MCP server module started for one run, with sources and the evidence store replaced by fakes."""
    def start(blind: bool):
        monkeypatch.setenv("VERISIGNAL_CUTOFF", T.isoformat())
        monkeypatch.setenv("VERISIGNAL_RUN_ID", "test")
        if blind:
            monkeypatch.setenv("VERISIGNAL_BLIND_DRUG", "Pantoprazole")
            monkeypatch.setenv("VERISIGNAL_BLIND_CODE", "D417")
        else:
            monkeypatch.delenv("VERISIGNAL_BLIND_DRUG", raising=False)
        monkeypatch.setattr(blinding, "brand_names", lambda d: ("PROTONIX",))
        monkeypatch.setattr(evidence, "add", lambda *a: "E1")
        sys.modules.pop("verisignal.mcp_server", None)
        return importlib.import_module("verisignal.mcp_server")
    yield start
    sys.modules.pop("verisignal.mcp_server", None)


def test_zero_reports_return_no_ror(server, monkeypatch):
    s = server(blind=False)
    monkeypatch.setattr(openfda, "two_by_two", lambda *a: {"a": 0, "b": 4576, "c": 3, "d": 2871541, "n": 2876120})
    r = s.report_counts("Ponatinib", "Taste disorders")
    assert r["ror_signal"] is False and "ror" not in r and "ror_lo" not in r and "note" in r
    monkeypatch.setattr(openfda, "two_by_two", lambda *a: {"a": 29, "b": 4576, "c": 300, "d": 2871541, "n": 2876446})
    assert "ror_lo" in s.report_counts("Ponatinib", "Taste disorders")


def test_blinded_server_queries_real_name_and_returns_only_the_code(server, monkeypatch):
    s = server(blind=True)
    seen = []
    monkeypatch.setattr(openfda, "two_by_two", lambda t, d, p: seen.append(d) or {"a": 5, "b": 9, "c": 7, "d": 99, "n": 120})
    monkeypatch.setattr(labels, "label_check", lambda d, t, terms: {
        "found_label": True, "hits": [{"snippet": "PROTONIX (pantoprazole sodium) may cause taste disorders"}]})
    monkeypatch.setattr(pubmed, "search", lambda d, terms, t: {
        "total": 1, "query": f'"{d}"[tiab]', "articles": [{"title": "Pantoprazole-induced dysgeusia"}]})
    out = [s.report_counts("D417", "Taste disorders"), s.label_at_cutoff("Drug D417", "Taste disorders"),
           s.search_literature("d417", "Taste disorders")]
    assert seen == ["Pantoprazole"]
    text = repr(out).lower()
    assert "pantopra" not in text and "protonix" not in text and "taste disorders" in text
    assert "error" in s.report_counts("Pantoprazole", "Taste disorders")  # only the code is accepted


def test_statistics_score_zero_reports_lowest(monkeypatch):
    from verisignal import evaluate
    monkeypatch.setattr(openfda, "two_by_two", lambda *a: {"a": 0, "b": 4576, "c": 3, "d": 2871541, "n": 2876120})
    r = evaluate._stats_one(reference.load_pairs()[0], T)
    assert r["score"] == 0.0 and r["flagged"] is False
