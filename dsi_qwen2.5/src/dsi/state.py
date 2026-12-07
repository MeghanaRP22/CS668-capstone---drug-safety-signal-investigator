"""Shared state and evidence store (DSI-6).

The "team notebook" that every agent reads and writes during ONE investigation
(one drug + one side effect + one date T).

    Who works on it           What they write
    ---------------------     ------------------------------------------
    Stage 1 (code)            drug, event, date, stats (PRR, ROR, ...)
    Supervisor agent          plan, draft report, final category
    Data / Label / Lit.       evidence [E1, E2, ...] and findings
    Critic agent              verdicts (pass / revise)
    Every tool call           one line in the tool log

Two rules are checked HERE, in code:
    1. A finding may only cite evidence that is really in the store (no made-up sources).
    2. Limits: at most 8 tool calls per agent, at most 3 revisions (no endless loops).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MAX_TOOL_CALLS_PER_AGENT = 8
MAX_REVISIONS = 3
CITATION = re.compile(r"\[(E\d+)\]")

Agent = Literal["supervisor", "data", "label", "literature", "critic"]
Category = Literal["new_signal", "known", "insufficient_evidence"]


class Evidence(BaseModel):
    """One piece of evidence, e.g. a FAERS count, a label check or a PubMed paper."""
    id: str                      # short ID used in the report: E1, E2, ...
    source_id: str               # ID from the MCP tool: FAERS:..., LABEL:..., PMID:...
    kind: Literal["faers", "label", "literature", "stats"]
    summary: str                 # one line a human can read
    added_by: Agent
    data: dict = Field(default_factory=dict)   # the raw tool answer, kept for checking


class Finding(BaseModel):
    """One statement an agent makes, with the evidence that supports it."""
    agent: Agent
    text: str
    evidence_ids: list[str]


class Verdict(BaseModel):
    """The Critic's decision on a draft."""
    passed: bool
    problems: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    """One line of the tool log: who called what, with which inputs."""
    agent: Agent
    tool: str
    inputs: dict
    ok: bool


class InvestigationState(BaseModel):
    """Everything known about one investigation. Passed from agent to agent."""
    # --- the question (set at the start, never changed) ---
    drug: str
    event: str
    event_terms: list[str]
    as_of: str                                   # the time lock, YYYYMMDD

    # --- filled in as the team works ---
    stats: dict = Field(default_factory=dict)            # from Stage 1: a, b, c, d, PRR, ROR, CI, flags
    plan: list[str] = Field(default_factory=list)        # Supervisor's plan
    evidence: list[Evidence] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    draft: str = ""                                      # report text with [E#] citations
    verdicts: list[Verdict] = Field(default_factory=list)
    tool_log: list[ToolCall] = Field(default_factory=list)
    category: Category | None = None
    revisions: int = 0

    # ------------------------------------------------------------------ #
    # Evidence store
    # ------------------------------------------------------------------ #
    def add_evidence(self, source_id: str, kind: str, summary: str, agent: Agent, data: dict | None = None) -> str:
        """Store a piece of evidence and return its short ID (E1, E2, ...).

        If the same source was already stored (same FAERS query, same PMID), we return
        the existing ID instead of making a duplicate.
        """
        for e in self.evidence:
            if e.source_id == source_id:
                return e.id
        new_id = f"E{len(self.evidence) + 1}"
        self.evidence.append(Evidence(id=new_id, source_id=source_id, kind=kind, summary=summary,
                                      added_by=agent, data=data or {}))
        return new_id

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        return next((e for e in self.evidence if e.id == evidence_id), None)

    # ------------------------------------------------------------------ #
    # Findings (rule 1: only cite evidence that exists)
    # ------------------------------------------------------------------ #
    def add_finding(self, agent: Agent, text: str, evidence_ids: list[str]) -> None:
        if not evidence_ids:
            raise ValueError("A finding must cite at least one piece of evidence.")
        unknown = [i for i in evidence_ids if self.get_evidence(i) is None]
        if unknown:
            raise ValueError(f"Finding cites evidence that does not exist: {unknown}")
        self.findings.append(Finding(agent=agent, text=text, evidence_ids=evidence_ids))

    def unknown_citations(self, text: str | None = None) -> list[str]:
        """[E#] citations in the draft (or given text) that are NOT in the evidence store."""
        cited = CITATION.findall(self.draft if text is None else text)
        return sorted({c for c in cited if self.get_evidence(c) is None}, key=lambda x: int(x[1:]))

    # ------------------------------------------------------------------ #
    # Limits (rule 2: no endless loops)
    # ------------------------------------------------------------------ #
    def log_tool(self, agent: Agent, tool: str, inputs: dict, ok: bool = True) -> None:
        self.tool_log.append(ToolCall(agent=agent, tool=tool, inputs=inputs, ok=ok))

    def tool_calls_used(self, agent: Agent) -> int:
        return sum(1 for t in self.tool_log if t.agent == agent)

    def can_call_tool(self, agent: Agent) -> bool:
        return self.tool_calls_used(agent) < MAX_TOOL_CALLS_PER_AGENT

    def add_verdict(self, passed: bool, problems: list[str] | None = None) -> None:
        self.verdicts.append(Verdict(passed=passed, problems=problems or []))
        if not passed:
            self.revisions += 1

    def can_revise(self) -> bool:
        return self.revisions < MAX_REVISIONS

    # ------------------------------------------------------------------ #
    # Save / load (so a crash does not lose the work)
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "InvestigationState":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def evidence_table(self) -> str:
        """The evidence list as readable lines, e.g. for the final report."""
        return "\n".join(f"[{e.id}] {e.summary} ({e.source_id})" for e in self.evidence)


if __name__ == "__main__":
    # Demo: what the notebook looks like after a few agent steps (Cipro example).
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    s.stats = {"a": 42, "PRR": 1.82, "ROR": 1.83, "ROR_low": 1.35, "flag": True}
    s.plan = ["check label at T", "search literature", "check yearly trend"]

    e1 = s.add_evidence("FAERS:ciprofloxacin|AORTIC ANEURYSM|20171231", "faers",
                        "42 FAERS reports by 2017-12-31; ROR 1.83 (1.35-2.47)", "data")
    e2 = s.add_evidence("LABEL:2b3b6a9f:v19", "label", "Aortic aneurysm NOT on the label in force on 2017-12-31", "label")
    e3 = s.add_evidence("PMID:28739200", "literature", "2017 meta-analysis: fluoroquinolones linked to aortic aneurysm", "literature")
    s.add_finding("label", "The risk was not yet on the label.", [e2])
    s.add_finding("literature", "Published evidence supports an association.", [e3])

    s.draft = f"Reports exceed expectation [{e1}], the label is silent [{e2}], and a meta-analysis agrees [{e3}]. A trial confirmed it [E9]."
    print("Evidence store:\n" + s.evidence_table())
    print("\nCitations the Critic must reject:", s.unknown_citations())
    s.add_verdict(False, ["[E9] is not in the evidence store"])
    print("Revisions used:", s.revisions, "| can revise again:", s.can_revise())
    print("\nSaved to", s.save("reports/runs/demo_cipro.json"))