"""Tests for the Critic agent (DSI-40). Fake model: no internet, no Ollama."""
from dsi import llm
from dsi.agents.critic_agent import allowed_category, numbers_in, read_verdict, run_critic_agent, sentences
from dsi.state import InvestigationState

FACTS = {"label": "not_on_label", "data": "flagged", "literature": "relevant_papers"}


def setup():
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    s.add_evidence("FAERS:x", "faers", "42 FAERS reports of ciprofloxacin + AORTIC ANEURYSM by 20171231; "
                   "PRR 1.82, ROR 1.83 (95% CI 1.35-2.47), chi-square 15.6", "data")
    s.add_evidence("LABEL:x:v31", "label", "Label in force on 20171231: AORTIC ANEURYSM NOT on the label", "label")
    s.add_evidence("PMID:1", "literature", "Fluoroquinolones and aortic aneurysm: a meta-analysis (J, 2017)",
                   "literature")
    s.add_finding("data", "Reports rose from 3 (2014-15) to 21 (2016-17) [E1].", ["E1"])
    return s


GOOD = ("There were 42 reports, ROR 1.83 (95% CI 1.35-2.47) [E1]. "
        "Reports rose from 3 to 21 [E1]. Aortic aneurysm was not on the label [E2]. "
        "A 2017 meta-analysis linked fluoroquinolones to aortic aneurysm [E3].")


OK = {"quote": "matching words", "supported": True, "reason": "ok"}


def model(*answers):
    """A fake ask_json: one answer per sentence, in order; after the list ends it says OK."""
    calls = []

    def ask(prompt, system=None, required=None):
        calls.append(prompt)
        a = answers[len(calls) - 1] if len(calls) <= len(answers) else OK
        if isinstance(a, Exception):
            raise a
        return a
    ask.calls = calls
    return ask


def run(draft, category="new_signal", facts=FACTS, answers=()):
    s = setup()
    s.draft, s.category = draft, category
    ask = model(*answers)
    return s, run_critic_agent(s, facts, ask_json=ask), ask


def test_good_report_passes():
    s, r, ask = run(GOOD)
    assert r["passed"] and r["used_model"] and r["problems"] == []
    assert s.verdicts[-1].passed and s.revisions == 0
    assert len(ask.calls) == 4                               # one question per sentence
    assert "[E3] Fluoroquinolones" in ask.calls[3] and "[E1]" not in ask.calls[3]   # only its own evidence


def test_sentence_without_citation_fails():
    _, r, _ = run(GOOD + " It is clearly dangerous.")
    assert not r["passed"] and any("cites no evidence" in p for p in r["code_problems"])


def test_invented_citation_fails_and_skips_model():
    _, r, ask = run("There were 42 reports [E9].")
    assert any("does not exist" in p for p in r["code_problems"])
    assert ask.calls == []                                   # no point asking the model


def test_wrong_number_fails():
    _, r, _ = run("There were 52 reports, ROR 1.83 [E1].")
    assert any("['52']" in p for p in r["code_problems"])


def test_numbers_from_findings_and_years_are_allowed():
    _, r, _ = run("Reports rose from 3 to 21 between 2014 and 2017 [E1].")
    assert r["code_problems"] == []


def test_causal_claim_fails_but_negation_allowed():
    _, r, _ = run("Ciprofloxacin causes aortic aneurysm [E3].")
    assert any("causal" in p for p in r["code_problems"])
    _, r, _ = run("This does not prove that ciprofloxacin is the reason [E3].")
    assert r["code_problems"] == []


def test_category_rules():
    assert allowed_category({"label": "on_label"}) == {"known"}
    assert allowed_category({"label": "not_on_label", "data": "not_flagged",
                             "literature": "no_relevant_papers"}) == {"insufficient_evidence"}
    assert "new_signal" in allowed_category({"label": "no_label", "data": "not_flagged",
                                             "literature": "relevant_papers"})
    _, r, _ = run(GOOD, category="known")
    assert any("does not fit" in p for p in r["code_problems"])
    _, r, _ = run(GOOD, category="maybe")
    assert any("category must be" in p for p in r["code_problems"])


def test_model_flags_unsupported_sentence():
    bad = {"quote": "", "supported": "false", "reason": "evidence is about the class"}
    s, r, _ = run(GOOD, answers=(OK, OK, OK, bad))
    assert r["passed"] and r["problems"] == []                 # a model opinion alone never blocks
    assert r["warnings"] == ["warning: sentence 4 not supported by its evidence: evidence is about the class"]
    assert s.verdicts[-1].problems == r["warnings"] and s.revisions == 0


def test_code_problem_blocks_even_if_model_agrees():
    _, r, _ = run("There were 52 reports [E1].", answers=(OK,))
    assert not r["passed"] and r["warnings"] == []


def test_bad_model_answer_is_skipped_code_decides():
    _, r, _ = run(GOOD, answers=({"supported": "maybe"},))          # sentence 1 unusable, rest OK
    assert r["passed"] and r["used_model"] and "sentence 1: model check skipped" in r["model_note"]
    _, r, _ = run(GOOD, answers=(llm.LLMError("no JSON"),) * 4)
    assert r["passed"] and not r["used_model"]


def test_revision_counter_stops_at_three():
    s = setup()
    s.draft, s.category = "No citation here.", "new_signal"
    for _ in range(3):
        r = run_critic_agent(s, FACTS, use_model=False)
    assert not r["passed"] and s.revisions == 3 and r["can_revise"] is False


def test_empty_and_long_reports():
    _, r, _ = run("")
    assert r["code_problems"][0] == "the report is empty"
    _, r, _ = run("Word " * 210 + "[E1].")
    assert any("longer than" in p for p in r["code_problems"])


def test_helpers():
    assert sentences("ROR 1.83 [E1]. Next one [E2].") == ["ROR 1.83 [E1].", "Next one [E2]."]
    assert numbers_in("ROR 1.830 in [E12], 042 reports") == {"1.83", "42"}
    assert read_verdict({"supported": "No"}) is False and read_verdict({"supported": 1}) is None