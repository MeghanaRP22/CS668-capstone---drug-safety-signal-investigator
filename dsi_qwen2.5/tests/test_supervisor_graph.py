"""Tests for the Supervisor agent and the LangGraph workflow (DSI-41). Fake agents + fake model."""
from dsi import llm
from dsi.agents import critic_agent
from dsi.agents.supervisor_agent import fallback_category, fallback_report, tidy_citations, write_report
from dsi.graph import investigate, mermaid
from dsi.state import InvestigationState

OK = {"quote": "x", "supported": True, "reason": "ok"}
GOOD = ("The event was not on the label [E1]. There were 42 reports, ROR 1.83 [E2]. "
        "A 2017 meta-analysis reported aortic aneurysm with fluoroquinolones [E3].")


def fake_agents(label="not_on_label", data="flagged", lit="relevant_papers", crash=None):
    def label_agent(s, box, ask_json):
        i = s.add_evidence("LABEL:x", "label", "AORTIC ANEURYSM NOT on the label", "label")
        s.add_finding("label", f"Aortic aneurysm was not on the label [{i}].", [i])
        return {"status": label}

    def data_agent(s, box, ask_json):
        if crash:
            raise RuntimeError(crash)
        i = s.add_evidence("FAERS:x", "faers", "42 FAERS reports; ROR 1.83 (95% CI 1.35-2.47)", "data")
        s.add_finding("data", f"There were 42 reports, ROR 1.83 [{i}].", [i])
        return {"status": data}

    def lit_agent(s, box, ask_json):
        i = s.add_evidence("PMID:1", "literature", "Fluoroquinolones and aortic aneurysm: meta-analysis (J, 2017)",
                           "literature")
        s.add_finding("literature", f"A 2017 meta-analysis reported aortic aneurysm [{i}].", [i])
        return {"status": lit}
    return {"label": label_agent, "data": data_agent, "literature": lit_agent}


def fake_model(*supervisor_answers):
    """Supervisor answers in order; the Critic's per-sentence checks always say 'supported'."""
    sup = list(supervisor_answers)
    prompts = []

    def ask(prompt, system=None, required=None):
        if system == critic_agent.SYSTEM:
            return OK
        prompts.append(prompt)
        a = sup.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    ask.prompts = prompts
    return ask


def run(ask, **agents):
    return investigate("ciprofloxacin", "aortic aneurysm", ["AORTIC ANEURYSM"], "20171231",
                       ask_json=ask, runners=fake_agents(**agents), box=object(), save_dir=None)


def test_good_report_accepted_first_time():
    ask = fake_model({"report": GOOD, "category": "new_signal"})
    r = run(ask)
    assert r["category"] == "new_signal" and r["finalized_by"] == "model" and r["revisions"] == 0
    assert r["log"] == ["plan: label, data, literature", "label: not_on_label", "data: flagged",
                        "literature: relevant_papers", "supervisor draft: new_signal",
                        "critic: passed (0 problem(s), 0 warning(s))", "final: Supervisor report accepted"]
    assert "[E2]" in ask.prompts[0] and "- new_signal:" in ask.prompts[0]   # sees findings + allowed categories


def test_revision_loop_fixes_wrong_number():
    bad = {"report": GOOD.replace("42", "52"), "category": "new_signal"}
    ask = fake_model(bad, {"report": GOOD, "category": "new_signal"})
    r = run(ask)
    assert r["finalized_by"] == "model" and r["revisions"] == 1 and r["report"] == GOOD
    assert "REJECTED" in ask.prompts[1] and "['52']" in ask.prompts[1]   # Critic's problem sent back
    assert "supervisor revision: new_signal" in r["log"]


def test_three_failures_go_to_code_fallback():
    bad = {"report": "It causes aneurysm [E1].", "category": "new_signal"}
    r = run(fake_model(bad, bad, bad))
    assert r["finalized_by"] == "code" and r["revisions"] >= 3
    assert r["report"].startswith("Aortic aneurysm was not on the label [E1].")
    assert r["category"] == "new_signal" and r["final_check_passed"]


def test_model_failure_goes_straight_to_fallback():
    r = run(fake_model(llm.LLMError("no JSON")))
    assert r["finalized_by"] == "code" and r["log"][4].startswith("supervisor draft: failed")


def test_on_label_is_forced_to_known():
    ask = fake_model({"report": GOOD.replace("was not on", "was on").replace("not on the label", "on the label"),
                      "category": "new_signal"})
    r = run(ask, label="on_label")
    assert r["category"] == "known"                     # only one allowed -> code fixes it


def test_crashing_agent_does_not_stop_the_graph():
    ask = fake_model({"report": "The event was not on the label [E1]. A 2017 meta-analysis reported "
                                "aortic aneurysm [E2].", "category": "new_signal"})
    r = run(ask, crash="openFDA down")
    assert r["facts"]["data"] == "error" and r["finalized_by"] == "model"


def test_fallback_category_is_conservative():
    assert fallback_category({"label": "on_label"}) == "known"
    assert fallback_category({"label": "not_on_label", "data": "flagged", "literature": "relevant_papers"}) == "new_signal"
    assert fallback_category({"label": "not_on_label", "data": "flagged",
                              "literature": "no_relevant_papers"}) == "insufficient_evidence"


def test_write_report_and_fallback_directly():
    s = InvestigationState(drug="d", event="e", event_terms=["E"], as_of="20171231")
    out = write_report(s, {"label": "not_on_label"}, ask_json=fake_model({"report": " ", "category": "known"}))
    assert not out["ok"]
    out = fallback_report(s, {"label": "not_on_label"})
    assert out["report"] == "No agent produced a finding." and s.category == "insufficient_evidence"


def test_mermaid_diagram():
    m = mermaid()
    assert "write_report" in m and "critic" in m and "fallback" in m


def test_tidy_citations_changes_format_only():
    assert tidy_citations("42 reports (E2). Not on label E1. Papers [E3, E4]; also (E5; E6).") == \
        "42 reports [E2]. Not on label [E1]. Papers [E3] [E4]; also [E5] [E6]."
    assert tidy_citations("Already fine [E1][E2].") == "Already fine [E1][E2]."


def test_untidy_citations_pass_after_tidying_and_drafts_are_kept():
    ask = fake_model({"report": GOOD.replace("[E2]", "(E2)").replace("[E1]", "E1"), "category": "new_signal"})
    r = run(ask)
    assert r["finalized_by"] == "model" and r["report"] == GOOD
    assert r["drafts"][0]["report"] == GOOD and "(cite: [E2])" in ask.prompts[0]