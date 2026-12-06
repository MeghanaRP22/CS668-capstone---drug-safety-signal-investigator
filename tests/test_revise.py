"""Critique-and-revise (method multi_revise): the Critic's reasons reach the Orchestrator, only repairs the Critic
passes are added, the loop stops once nothing is rejected or after MAX_REVISIONS rounds, a passed claim is never
checked twice, the Assessor (not the Orchestrator) decides the verdict, and stored runs the repair cannot change are
left as they were. A fake model stands in for Ollama."""
from __future__ import annotations

import asyncio
from datetime import date

from langchain_core.tools import StructuredTool

from verisignal.agents import multi
from verisignal.agents.schema import ClaimCheck, ClaimList, Report

T = date(2010, 6, 30)
EV = {"E1": {"eid": "E1", "tool": "report_counts", "result": {"a": 12, "ror": 2.1, "ror_lo": 1.2}},
      "E2": {"eid": "E2", "tool": "label_at_cutoff", "result": {"found_label": True, "event_in_label": False}}}
GOOD = {"text": "12 reports name the drug and the event [E1].", "evidence_ids": ["E1"]}
BAD = {"text": "wrong: the label already lists the event [E2].", "evidence_ids": ["E2"],
       "why": "event_in_label is false"}
FIXED = {"text": "The label in force does not list the event [E2].", "evidence_ids": ["E2"]}
WRONG_AGAIN = {"text": "wrong: the label lists it under warnings [E2].", "evidence_ids": ["E2"]}


class FakeModel:
    """structured(schema) stand-in. Critic: passes any claim without the word "wrong". Orchestrator repair: returns
    the queued claim lists in turn. Assessor: always "insufficient"."""

    def __init__(self, repairs=()):
        self.repairs = list(repairs)
        self.critic_claims: list[str] = []
        self.repair_prompts: list[str] = []
        self.assessor_calls = 0

    def __call__(self, schema):
        fake = self

        class Runnable:
            async def ainvoke(self, msgs):
                if schema is ClaimCheck:
                    claim = msgs[1].content.split("\n")[0]
                    fake.critic_claims.append(claim)
                    return ClaimCheck(supported="wrong" not in claim, reason="the evidence does not say this")
                if schema is ClaimList:
                    fake.repair_prompts.append(msgs[1].content)
                    return ClaimList(claims=fake.repairs.pop(0))
                fake.assessor_calls += 1
                return Report(verdict="insufficient", score=0.1, claims=[], summary="re-decided")
        return Runnable()


def _setup(monkeypatch, repairs=()):
    fake = FakeModel(repairs)
    monkeypatch.setattr(multi, "structured", fake)
    monkeypatch.setattr(multi.evidence, "get", lambda run_id, eid: EV.get(eid))
    monkeypatch.setattr(multi.evidence, "all_for", lambda run_id: list(EV.values()))
    return fake


def _run(coro):
    return asyncio.run(coro)


def test_a_repair_that_passes_is_added_and_the_assessor_decides(monkeypatch):
    fake = _setup(monkeypatch, [[FIXED]])
    kept, removed, log = _run(multi.critique_and_revise("D", "E", T, "r", [GOOD], [BAD]))
    assert kept == [GOOD, FIXED] and removed == [] and len(log) == 1
    assert "event_in_label is false" in fake.repair_prompts[0]    # the Critic's reason reaches the Orchestrator
    assert fake.critic_claims == ["Claim: " + FIXED["text"]]       # GOOD was already passed: not checked again
    draft = {"verdict": "known", "score": 0.2, "claims": kept}
    final = _run(multi.finish("D", "E", T, "r", draft, removed, {"verdict_before_critic": "known"}, log))
    assert fake.assessor_calls == 1 and final["verdict"] == "insufficient"
    assert final["claims"] == [GOOD, FIXED] and final["verdict_before_critic"] == "known"


def test_loop_is_capped_and_rejected_repairs_are_not_added(monkeypatch):
    fake = _setup(monkeypatch, [[WRONG_AGAIN]] * multi.MAX_REVISIONS)
    kept, removed, log = _run(multi.critique_and_revise("D", "E", T, "r", [GOOD], [BAD]))
    assert len(log) == multi.MAX_REVISIONS and kept == [GOOD] and len(removed) == 1
    assert "wrong: the label lists it under warnings" in fake.repair_prompts[1]   # round 2 sees its own failed fix


def test_no_repair_ends_the_loop(monkeypatch):
    _setup(monkeypatch, [[]])
    kept, removed, log = _run(multi.critique_and_revise("D", "E", T, "r", [GOOD], [BAD]))
    assert kept == [GOOD] and removed == [] and len(log) == 1


def test_repeated_claims_are_not_added_twice_and_extra_claims_are_cut(monkeypatch):
    fake = _setup(monkeypatch, [[GOOD, FIXED]])                  # two claims back for one removed claim
    kept, removed, log = _run(multi.critique_and_revise("D", "E", T, "r", [GOOD], [BAD]))
    assert kept == [GOOD] and fake.critic_claims == []              # only the first is kept, and it is a repeat


def test_without_revision_or_removal_the_draft_stands(monkeypatch):
    fake = _setup(monkeypatch)
    draft = {"verdict": "new signal", "score": 0.8, "claims": [GOOD]}
    final = _run(multi.finish("D", "E", T, "r", draft, [], {"verdict_before_critic": "new signal"}, []))
    assert final["verdict"] == "new signal" and fake.assessor_calls == 0


def _stored(removed):
    return {"drug": "D", "event": "E", "cutoff": T.isoformat(), "run_id": "r", "positive": True,
            "report": {"verdict": "insufficient", "score": 0.3, "claims": [GOOD], "summary": "",
                       "verdict_before_critic": "known", "score_before_critic": 0.2},
            "removed_claims": removed}


def test_stored_run_without_removals_is_unchanged(monkeypatch):
    fake = _setup(monkeypatch)
    assert _run(multi.revise_stored(_stored([]))) == {"revisions": []}
    assert not fake.critic_claims and not fake.repair_prompts and not fake.assessor_calls


def test_stored_run_whose_repairs_all_fail_keeps_its_report(monkeypatch):
    fake = _setup(monkeypatch, [[WRONG_AGAIN]] * multi.MAX_REVISIONS)
    out = _run(multi.revise_stored(_stored([BAD])))
    assert set(out) == {"revisions"} and fake.assessor_calls == 0


def test_stored_run_with_a_repair_is_reassessed(monkeypatch):
    fake = _setup(monkeypatch, [[FIXED]])
    out = _run(multi.revise_stored(_stored([BAD])))
    assert fake.assessor_calls == 1 and not out["flagged"] and out["score"] == 0.1
    assert out["report"]["claims"] == [GOOD, FIXED]
    assert out["report"]["verdict_before_critic"] == "known"


def test_graph_has_the_revise_step_only_when_asked():
    async def noop(drug: str = "", event: str = "") -> str:
        return ""
    tools = {n: StructuredTool.from_function(coroutine=noop, name=n, description=n)
             for n in ("report_counts", "report_trend", "label_at_cutoff", "search_literature")}
    assert "revise" in multi.build_graph(tools, revise=True).get_graph().nodes
    assert "revise" not in multi.build_graph(tools).get_graph().nodes


def test_runs_stop_when_ollama_is_down(monkeypatch):
    import httpx
    import pytest
    from verisignal import evaluate

    def down(*a, **k):
        raise httpx.ConnectError("All connection attempts failed")
    monkeypatch.setattr(httpx, "get", down)
    with pytest.raises(SystemExit, match="Ollama is not running"):
        evaluate.check_ollama("qwen3.5:4b-q4_K_M")

    class Tags:
        def json(self):
            return {"models": [{"name": "qwen3.5:9b-q4_K_M"}, {"name": "verisignal-ft:latest"}]}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: Tags())
    evaluate.check_ollama("verisignal-ft")                      # tags without ":latest" match
    with pytest.raises(SystemExit, match="no model 'qwen3.5:4b-q4_K_M'"):
        evaluate.check_ollama("qwen3.5:4b-q4_K_M")
