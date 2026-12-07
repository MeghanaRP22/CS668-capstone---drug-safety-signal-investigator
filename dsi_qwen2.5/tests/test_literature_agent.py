"""Tests for the Literature agent (DSI-39). Fake PubMed + fake model: no internet, no Ollama."""
from dsi import llm
from dsi.agents.literature_agent import check_answer, drug_class, run_literature_agent
from dsi.agents.tools import ToolBox
from dsi.state import InvestigationState


def paper(pmid, title, abstract, year="2015"):
    return {"pmid": pmid, "title": title, "journal": "J", "year": year,
            "evidence_id": f"PMID:{pmid}", "abstract": abstract}


SIDE_EFFECT = paper("111", "Ciprofloxacin and the risk of aortic aneurysm",
                    "In a nationwide cohort, ciprofloxacin use was associated with a higher risk of aortic aneurysm.")
TREATMENT = paper("222", "Ruptured Salmonella aortic aneurysm",
                  "The infected aneurysm was repaired and the patient was given ciprofloxacin.")
CLASS_PAPER = paper("333", "Risk of aortic aneurysm in patients taking oral fluoroquinolone",
                    "Fluoroquinolone use was associated with an increased risk of aortic aneurysm.")


class FakePubMed:
    """Returns papers for (drug, first search term); remembers every search."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def evidence(self, drug, terms, as_of, limit=5):
        self.calls.append((drug, terms[0]))
        arts = self.answers.get((drug, terms[0]), [])
        return {"drug": drug, "event_terms": terms, "as_of": as_of, "total_found": len(arts), "articles": arts}


def setup(answers, drug="ciprofloxacin", event="aortic aneurysm", terms=("AORTIC ANEURYSM",)):
    s = InvestigationState(drug=drug, event=event, event_terms=list(terms), as_of="20171231")
    pubmed = FakePubMed(answers)
    return s, ToolBox(s, mode="direct", pubmed=pubmed), pubmed


def model(*answers):
    """A fake ask_json that gives the answers one by one (and remembers the prompts)."""
    queue = list(answers)

    def ask_json(prompt, system=None, required=None):
        ask_json.prompts.append(prompt)
        return queue.pop(0)
    ask_json.prompts = []
    return ask_json


def test_side_effect_paper_found_for_the_drug_itself():
    s, box, pubmed = setup({("ciprofloxacin", "AORTIC ANEURYSM"): [SIDE_EFFECT, TREATMENT]})
    fake = model({"papers": [{"id": "E1", "role": "side_effect"}, {"id": "E2", "role": "treatment"}],
                  "finding": "A cohort study reported a higher risk of aortic aneurysm [E1]."})
    r = run_literature_agent(s, box, ask_json=fake)
    assert r["status"] == "relevant_papers" and r["relevant"] == ["E1"] and r["used_model_text"] is True
    assert len(pubmed.calls) == 1                       # relevant found: no class search needed
    assert s.findings[0].evidence_ids == ["E1"]
    assert "nationwide cohort" in fake.prompts[0]       # the model read the abstract


def test_treatment_papers_lead_to_a_class_search():
    # The live case: ciprofloxacin papers are Salmonella treatment reports; the real study names the class.
    s, box, pubmed = setup({("ciprofloxacin", "AORTIC ANEURYSM"): [TREATMENT],
                            ("fluoroquinolone", "AORTIC ANEURYSM"): [CLASS_PAPER]})
    fake = model({"papers": [{"id": "E1", "role": "treatment"}],
                  "finding": "No paper studied aortic aneurysm as a side effect of ciprofloxacin [E1]."},
                 {"papers": [{"id": "E2", "role": "side_effect"}],
                  "finding": "One study reported a higher risk with oral fluoroquinolones [E2]."})
    r = run_literature_agent(s, box, ask_json=fake)
    assert pubmed.calls == [("ciprofloxacin", "AORTIC ANEURYSM"), ("fluoroquinolone", "AORTIC ANEURYSM")]
    assert r["status"] == "relevant_papers" and r["relevant"] == ["E2"] and r["drug_class"] == "fluoroquinolone"
    assert "its class (fluoroquinolone)" in fake.prompts[1]
    assert s.findings[0].evidence_ids == ["E2"] and r["evidence_ids"] == ["E1", "E2"]


def test_only_treatment_papers_and_no_class_paper_is_no_relevant():
    s, box, _ = setup({("ciprofloxacin", "AORTIC ANEURYSM"): [TREATMENT]})
    r = run_literature_agent(s, box, ask_json=model(
        {"papers": [{"id": "E1", "role": "treatment"}],
         "finding": "No paper studied aortic aneurysm as a side effect of ciprofloxacin [E1]."}))
    assert r["status"] == "no_relevant_papers" and r["relevant"] == []


def test_untidy_ids_are_accepted():
    problems, relevant = check_answer({"papers": [{"id": 1, "role": "side_effect"}, {"id": "[E2]", "role": "Treatment"}],
                                       "finding": "One study reported it [E1]."}, ["E1", "E2"])
    assert problems == [] and relevant == ["E1"]


def test_invented_or_missing_papers_are_rejected():
    assert "not given" in check_answer({"papers": [{"id": "E7", "role": "other"}], "finding": "x [E7]."}, ["E1"])[0][0]
    assert any("not labelled" in p for p in
               check_answer({"papers": [{"id": "E1", "role": "other"}], "finding": "None did [E1]."}, ["E1", "E2"])[0])
    assert "role must be" in check_answer({"papers": [{"id": "E1", "role": "cause"}], "finding": "x [E1]."}, ["E1"])[0][0]


def test_finding_may_only_cite_side_effect_papers():
    problems, _ = check_answer({"papers": [{"id": "E1", "role": "side_effect"}, {"id": "E2", "role": "treatment"}],
                                "finding": "Two studies agree [E1][E2]."}, ["E1", "E2"])
    assert any("not side_effect papers" in p for p in problems)


def test_copied_abstract_is_too_long():
    long = "A 42-year-old male patient " * 20 + "[E1]."
    problems, _ = check_answer({"papers": [{"id": "E1", "role": "side_effect"}], "finding": long}, ["E1"])
    assert any("longer than" in p for p in problems)


def test_causal_claim_rejected_but_hedge_allowed():
    labels = [{"id": "E1", "role": "side_effect"}]
    assert any("causal" in p for p in check_answer({"papers": labels, "finding": "It proves the drug causes it [E1]."}, ["E1"])[0])
    assert check_answer({"papers": labels, "finding": "An association was reported, which does not prove causation [E1]."},
                        ["E1"])[0] == []


def test_bad_answers_fall_back_to_template():
    s, box, _ = setup({("ciprofloxacin", "AORTIC ANEURYSM"): [SIDE_EFFECT, TREATMENT]})

    def broken(prompt, system=None, required=None):
        raise llm.LLMError("no usable JSON")
    r = run_literature_agent(s, box, ask_json=broken)
    assert r["status"] == "papers_unassessed" and r["used_model_text"] is False
    assert r["finding"].startswith("By 2017-12-31, PubMed listed 2 paper(s)")


def test_no_papers_anywhere_skips_the_model():
    s, box, pubmed = setup({}, drug="examplumab")      # no papers, and no known class ending

    def must_not_be_called(*a, **k):
        raise AssertionError("the model should not be asked when there are no papers")
    r = run_literature_agent(s, box, ask_json=must_not_be_called)
    assert r["status"] == "no_papers" and r["used_model_text"] is None and len(pubmed.calls) == 1


def test_retry_with_everyday_words():
    s, box, pubmed = setup({("examplumab", "liver injury"): [SIDE_EFFECT]},
                           drug="examplumab", event="liver injury", terms=("HEPATOTOXICITY",))
    r = run_literature_agent(s, box, ask_json=model(
        {"papers": [{"id": "E2", "role": "side_effect"}], "finding": "One study reported liver injury [E2]."}))
    assert pubmed.calls == [("examplumab", "HEPATOTOXICITY"), ("examplumab", "liver injury")]
    assert r["status"] == "relevant_papers"


def test_drug_class_from_name_ending():
    assert drug_class("Ciprofloxacin") == "fluoroquinolone"
    assert drug_class("atorvastatin") == "statin"
    assert drug_class("examplumab") is None


def test_pubmed_down_gives_error_and_no_finding():
    s = InvestigationState(drug="x", event="y", event_terms=["Y"], as_of="20171231")

    class Down:
        def evidence(self, *a, **k):
            raise ConnectionError("PubMed down")
    r = run_literature_agent(s, ToolBox(s, mode="direct", pubmed=Down()), ask_json=model())
    assert r["status"] == "error" and "PubMed down" in r["error"] and s.findings == []



def test_good_labels_but_bad_sentence_code_writes_the_sentence():
    # The live case: Qwen labelled correctly, but cited nothing / the wrong paper in its sentences.
    s, box, _ = setup({("ciprofloxacin", "AORTIC ANEURYSM"): [TREATMENT],
                       ("fluoroquinolone", "AORTIC ANEURYSM"): [CLASS_PAPER, TREATMENT | {"pmid": "444", "evidence_id": "PMID:444"}]})
    r = run_literature_agent(s, box, ask_json=model(
        {"papers": [{"id": "E1", "role": "treatment"}], "finding": "No relevant papers."},
        {"papers": [{"id": "E2", "role": "side_effect"}, {"id": "E3", "role": "other"}],
         "finding": "A study reported a higher risk [E3]."}))
    assert r["status"] == "relevant_papers" and r["relevant"] == ["E2"]
    assert r["used_model_labels"] is True and r["used_model_text"] is False
    assert r["finding"].startswith("By 2017-12-31, 1 paper(s) reported aortic aneurysm as a possible side effect")
    assert "oral fluoroquinolone" in r["finding"] and "[E2]" in r["finding"] and "[E3]" not in r["finding"]
    assert s.findings[0].evidence_ids == ["E2"]


def test_good_labels_no_side_effect_code_sentence_cites_checked_papers():
    s, box, _ = setup({("ciprofloxacin", "AORTIC ANEURYSM"): [TREATMENT]})
    r = run_literature_agent(s, box, ask_json=model({"papers": [{"id": "E1", "role": "treatment"}], "finding": ""}))
    assert r["status"] == "no_relevant_papers" and r["used_model_text"] is False
    assert r["finding"].startswith("None of the 1 paper(s) checked") and "[E1]" in r["finding"]