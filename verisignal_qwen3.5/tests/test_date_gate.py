"""Checks that the cut-off date is always enforced. Offline tests run by default; live ones need network:
    uv run pytest            # offline only
    uv run pytest -m live    # also query openFDA, DailyMed and PubMed
"""
from datetime import date

import pytest

from verisignal import labels, openfda, reference, stats

T = date(2010, 6, 30)


def test_every_query_has_a_date_clause():
    for q in (openfda.build_search(T), openfda.build_search(T, "pantoprazole"),
              openfda.build_search(T, "pantoprazole", ["Dysgeusia"])):
        assert "receivedate:[20040101 TO 20100630]" in q
        assert "receiptdate:[20040101 TO 20100630]" in q  # strict mode: latest version also before T


def test_unknown_date_mode_is_rejected():
    with pytest.raises(ValueError):
        openfda.date_clause(T, mode="anything")


def test_cutoffs_precede_label_change():
    for p, m, t in reference.tasks():
        assert t < p.anchor
        assert t == date.fromordinal(reference.months_before(p.anchor, m).toordinal() - 1)


def test_negatives_share_a_positive_date_for_their_drug():
    pairs = reference.load_pairs()
    pos_dates = {}
    for p in pairs:
        if p.positive:
            pos_dates.setdefault(p.drug, set()).add(p.anchor)
    for p in pairs:
        if not p.positive:
            assert p.anchor == min(pos_dates[p.drug])
    assert sum(p.positive for p in pairs) == 62 and len(pairs) == 137


def test_ror_matches_hand_calculation():
    s = stats.disproportionality(a=10, b=90, c=100, d=9800)
    assert abs(s["ror"] - (10 * 9800) / (90 * 100)) < 1e-9
    assert stats.ror_flag({"a": 10, "b": 90, "c": 100, "d": 9800})
    assert not stats.ror_flag({"a": 1, "b": 999, "c": 1000, "d": 998000})


@pytest.mark.live
def test_openfda_returns_no_report_after_cutoff():
    import json
    from verisignal import http_cache
    q = openfda.build_search(T, "pantoprazole")
    _, body = http_cache.get(openfda.URL, {"search": q, "limit": 100})
    for r in json.loads(body)["results"]:
        assert r["receivedate"] <= "20100630" and r["receiptdate"] <= "20100630"


@pytest.mark.live
def test_label_version_is_not_newer_than_cutoff():
    v = labels.version_at("pantoprazole", T)
    assert v is None or v[2] <= T


def test_critic_number_check():
    from verisignal.agents.multi import unmatched_numbers
    ev = '{"a": 27517, "ror": 1.012, "ror_lo": 0.8995, "cutoff_date": "2011-11-30"}'
    assert unmatched_numbers("ROR 1.01 (95% CI lower bound 0.90) from 27,517 reports by November 30, 2011", ev) == []
    assert unmatched_numbers("ROR was 2.4", ev) == ["2.4"]
    assert unmatched_numbers("the lower bound is above 1", ev) == []
    assert unmatched_numbers("there were 3 articles", ev) == ["3"]


def test_every_pair_has_event_terms():
    for p in reference.load_pairs():
        assert reference.terms_for(p.event)


def test_compare_counts_added_value(tmp_path, monkeypatch):
    import json
    from verisignal import evaluate
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)

    def write(method, flags):
        rows = [{"pair": p, "months": m, "positive": pos, "flagged": f, "score": float(f)}
                for (p, pos), by_m in flags.items() for m, f in by_m.items()]
        (tmp_path / f"{method}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    write("stats", {("w1", True): {24: False, 6: True}, ("w2", True): {24: True, 6: True},
                    ("n1", False): {24: True, 6: False}})
    write("single", {("w1", True): {24: True, 6: True}, ("w2", True): {24: False, 6: False},
                     ("n1", False): {24: False, 6: True}})
    c = evaluate.compare("single")
    assert c["cutoffs"][24] == {"n_pos": 2, "n_neg": 1, "caught_by_both": 0, "caught_only_by_method": 1,
                                "caught_only_by_baseline": 1, "false_alarms_only_method": 0,
                                "false_alarms_only_baseline": 1}
    assert c["cutoffs"][6]["false_alarms_only_method"] == 1
    # w1: single first flags at 24 vs stats at 6 (earlier); w2: single never vs stats at 24 (later)
    assert c["first_flag"] == {"n_pos": 2, "earlier": 1, "later": 1, "same": 0}
