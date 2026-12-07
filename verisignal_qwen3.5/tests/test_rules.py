"""Verdict rule (method multi_rule): which verdicts the evidence allows, and how a rule-breaking verdict is fixed."""
from verisignal.agents.rules import allowed_verdicts, apply_verdict_rule

LABEL_LISTS = {"found_label": True, "event_in_label": True, "hits": ["anaphylaxis"]}
LABEL_SILENT = {"found_label": True, "event_in_label": False, "hits": []}
NO_LABEL = {"found_label": False, "note": "No DailyMed label version on or before the cut-off."}
SIGNAL = {"a": 12, "b": 900, "c": 4000, "d": 2_000_000, "ror_signal": True}
NO_SIGNAL = {"a": 2, "b": 900, "c": 4000, "d": 2_000_000, "ror_signal": False}
PAPERS = {"total": 3, "articles": [{"pmid": "1"}]}
NO_PAPERS = {"total": 0, "articles": []}


def test_event_on_label_forces_known():
    assert allowed_verdicts([LABEL_LISTS, NO_SIGNAL, NO_PAPERS])[0] == {"known"}
    report, fix = apply_verdict_rule({"verdict": "new signal", "score": 0.9}, [LABEL_LISTS, SIGNAL, PAPERS])
    assert report["verdict"] == "known" and fix["from"] == "new signal"


def test_known_without_label_support_is_fixed_by_score():
    # the pilot's ketoconazole / anaphylaxis case: no label found, verdict "known", score 0.95
    report, fix = apply_verdict_rule({"verdict": "known", "score": 0.95}, [NO_LABEL, SIGNAL, PAPERS])
    assert report["verdict"] == "new signal" and report["verdict_before_rule"] == "known"
    report, _ = apply_verdict_rule({"verdict": "known", "score": 0.10}, [LABEL_SILENT, SIGNAL, NO_PAPERS])
    assert report["verdict"] == "insufficient"


def test_new_signal_needs_a_signal_or_an_article():
    assert allowed_verdicts([LABEL_SILENT, NO_SIGNAL, NO_PAPERS])[0] == {"insufficient"}
    assert allowed_verdicts([LABEL_SILENT, SIGNAL, NO_PAPERS])[0] == {"insufficient", "new signal"}
    assert allowed_verdicts([LABEL_SILENT, NO_SIGNAL, PAPERS])[0] == {"insufficient", "new signal"}
    report, fix = apply_verdict_rule({"verdict": "new signal", "score": 0.8}, [LABEL_SILENT, NO_SIGNAL, NO_PAPERS])
    assert report["verdict"] == "insufficient" and fix["allowed"] == ["insufficient"]


def test_consistent_verdicts_and_scores_are_untouched():
    report = {"verdict": "insufficient", "score": 0.3}
    assert apply_verdict_rule(report, [LABEL_SILENT, SIGNAL, PAPERS]) == (report, None)
    fixed, _ = apply_verdict_rule({"verdict": "known", "score": 0.7}, [LABEL_SILENT, SIGNAL, PAPERS])
    assert fixed["score"] == 0.7


def test_no_label_evidence_means_no_rule():
    report = {"verdict": "known", "score": 0.5}
    assert apply_verdict_rule(report, [SIGNAL, PAPERS]) == (report, None)
