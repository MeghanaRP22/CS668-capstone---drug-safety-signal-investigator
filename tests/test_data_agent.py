"""Tests for the Data agent (DSI-38). Fake FAERS + fake model: no internet, no Ollama."""
from dsi import llm
from dsi.agents.data_agent import causal_claim, check_answer, rank_of, run_data_agent, trend_of
from dsi.agents.tools import ToolBox
from dsi.connectors.faers import TwoByTwo
from dsi.state import InvestigationState

YEARS = {2014: 3, 2015: 4, 2016: 9, 2017: 12}          # reports per year (other years: 0)


class FakeFaers:
    def two_by_two(self, drug, terms, cutoff):
        return TwoByTwo(drug, "x", cutoff, 42, 9958, 5000, 4_985_000)

    def top_events(self, drug, cutoff, limit):
        return [("NAUSEA", 900), ("AORTIC ANEURYSM", 42), ("RASH", 30)]

    @staticmethod
    def _search(drug, terms, end, start="20040101"):
        return start                                    # we only need the year

    def _get(self, params):
        return {"meta": {"results": {"total": YEARS.get(int(params["search"][:4]), 0)}}}


def setup():
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    return s, ToolBox(s, mode="direct", faers=FakeFaers())


def model(answer):
    def ask_json(prompt, system=None, required=None):
        ask_json.prompt = prompt
        return answer
    return ask_json


GOOD = {"finding": "There were 42 reports with ROR 4.21 (95% CI 3.10-5.71) [E1]; "
                   "reports rose in recent years [E2].",
        "caveats": ["confounding by the infection being treated", "other drugs taken"]}


def test_good_answer_is_used_and_three_tools_called():
    s, box = setup()
    fake = model(GOOD)
    r = run_data_agent(s, box, ask_json=fake)
    assert r["used_model_text"] is True and r["status"] == "flagged"
    assert r["evidence_ids"] == ["E1", "E2", "E3"] and s.tool_calls_used("data") == 3
    assert r["caveats"][0].startswith("confounding")
    assert "rising" in r["trend"] and r["rank"] == "#2 of the top 3"
    assert "42" in fake.prompt and "4.21" in fake.prompt          # the model saw the real numbers
    assert s.stats["ror"] > 4 and s.findings[0].agent == "data"


def test_wrong_number_is_rejected():
    s, box = setup()
    bad = {"finding": "There were 420 reports with ROR 4.21 [E1].", "caveats": []}
    r = run_data_agent(s, box, ask_json=model(bad))
    assert r["used_model_text"] is False
    assert any("number of reports" in p for p in r["model_problems"])
    assert r["finding"].startswith("There were 42 reports with ROR 4.21 (95% CI")   # safe template


def test_causal_words_are_rejected():
    problems = check_answer({"finding": "42 reports, ROR 4.21 [E1] - the drug causes it."}, 42, 4.21, ["E1"], "E1")
    assert any("causal" in p for p in problems)


def test_careful_hedges_are_allowed():
    assert causal_claim("Reports alone do not prove causation.") is None
    assert causal_claim("This cannot confirm a causal link.") is None
    assert causal_claim("No causal link is proven.") is None
    assert causal_claim("The drug causes aneurysm, which does not prove much.") == "causes"
    assert causal_claim("These reports confirm the risk.") == "confirm"


def test_citation_rules():
    assert any("does not cite the 2x2" in p for p in
               check_answer({"finding": "42 reports, ROR 4.21 [E2]."}, 42, 4.21, ["E1", "E2"], "E1"))
    assert any("not given" in p for p in
               check_answer({"finding": "42 reports, ROR 4.21 [E1][E9]."}, 42, 4.21, ["E1"], "E1"))


def test_trend_rules():
    def yrs(*n):
        return [{"year": 2010 + i, "reports": v} for i, v in enumerate(n)]
    assert trend_of(yrs(3, 4, 9, 12)).startswith("rising")
    assert trend_of(yrs(10, 10, 9, 11)).startswith("stable")
    assert trend_of(yrs(12, 9, 3, 2)).startswith("falling")
    assert trend_of(yrs(0, 0, 1, 1)).startswith("too few")


def test_rank():
    top = [{"event": "NAUSEA", "reports": 9}, {"event": "RASH", "reports": 5}]
    assert rank_of(["RASH"], top) == "#2 of the top 2"
    assert rank_of(["AORTIC ANEURYSM"], top) == "not in the top 2"


def test_model_failure_uses_template():
    s, box = setup()

    def broken(prompt, system=None, required=None):
        raise llm.LLMError("no usable JSON")
    r = run_data_agent(s, box, ask_json=broken)
    assert r["used_model_text"] is False and "[E1]" in r["finding"] and r["caveats"] == []


def test_faers_down_gives_error():
    s = InvestigationState(drug="x", event="y", event_terms=["Y"], as_of="20171231")

    class Down:
        def two_by_two(self, *a):
            raise ConnectionError("openFDA down")
    r = run_data_agent(s, ToolBox(s, mode="direct", faers=Down()), ask_json=model(GOOD))
    assert r["status"] == "error" and s.findings == []