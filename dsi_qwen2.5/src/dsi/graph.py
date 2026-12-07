"""Stage 2 workflow as a LangGraph state graph (DSI-41).

    START -> plan -> label -> data -> literature -> write_report -> critic --passed--> END
                                                         ^              |
                                                         +-- failed, <3 revisions
                                                                        |
                                                   failed 3 times or no usable report -> fallback -> END

LangGraph terms:
    state             - one dict passed from node to node: the InvestigationState (evidence, findings,
                        draft, verdicts, tool log), the agents' results, and the run log
    node              - one step (a Python function that reads and updates the state)
    edge              - which node runs next
    conditional edge  - the next node is CHOSEN from the state (here: after write_report and critic)

Why a graph: the multi-agent workflow is explicit and auditable, the Supervisor <-> Critic revision
cycle is bounded (max 3), and the same graph can be drawn as a diagram (draw_mermaid).

Run the Cipro demo:  python -m dsi.graph
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from dsi import llm
from dsi.agents.critic_agent import run_critic_agent
from dsi.agents.supervisor_agent import fallback_report, write_report
from dsi.state import InvestigationState

EVIDENCE_AGENTS = ("label", "data", "literature")


class GraphState(TypedDict, total=False):
    inv: InvestigationState          # the shared state (Pydantic): evidence, findings, draft, verdicts
    results: dict                    # each agent's full result
    facts: dict                      # each agent's status, e.g. {"label": "not_on_label", ...}
    last_write_ok: bool
    critic: dict                     # the Critic's latest result
    finalized_by: str                # "model" (Supervisor's report passed) or "code" (fallback)
    drafts: list                     # every Supervisor draft, in order (audit trail)
    log: list                        # one line per node, in order (audit trail)


def default_runners() -> dict:
    from dsi.agents.data_agent import run_data_agent
    from dsi.agents.label_agent import run_label_agent
    from dsi.agents.literature_agent import run_literature_agent
    return {"label": run_label_agent, "data": run_data_agent, "literature": run_literature_agent}


def build_graph(box, ask_json=llm.ask_json, runners: dict | None = None):
    """Build and compile the graph. `box` is an open ToolBox; `runners` can be replaced in tests."""
    runners = runners or default_runners()

    def plan(s: GraphState) -> dict:
        s["inv"].plan = list(EVIDENCE_AGENTS)    # fixed plan in code: every case gets all 3 checks
        return {"results": {}, "facts": {}, "drafts": [], "log": [f"plan: {', '.join(EVIDENCE_AGENTS)}"]}

    def evidence_node(name: str):
        def node(s: GraphState) -> dict:
            try:
                r = runners[name](s["inv"], box, ask_json=ask_json)
                status = r.get("status")
            except Exception as exc:  # noqa: BLE001 - one failing agent must not stop the investigation
                r, status = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}, "error"
            return {"results": {**s["results"], name: r}, "facts": {**s["facts"], name: status},
                    "log": s["log"] + [f"{name}: {status}"]}
        return node

    def write(s: GraphState) -> dict:
        problems = s["critic"]["problems"] if s.get("critic") and not s["critic"]["passed"] else None
        r = write_report(s["inv"], s["facts"], ask_json=ask_json, problems=problems)
        tag = "revision" if problems else "draft"
        drafts = s["drafts"] + [{"report": r["report"], "category": r["category"], "error": r["error"]}]
        return {"last_write_ok": r["ok"], "drafts": drafts,
                "log": s["log"] + [f"supervisor {tag}: " + (r["category"] if r["ok"] else f"failed ({r['error']})")]}

    def critic(s: GraphState) -> dict:
        r = run_critic_agent(s["inv"], s["facts"], ask_json=ask_json)
        extra = f" ({len(r['problems'])} problem(s), {len(r['warnings'])} warning(s))"
        return {"critic": r, "log": s["log"] + [f"critic: {'passed' if r['passed'] else 'blocked'}{extra}"]}

    def accept(s: GraphState) -> dict:
        return {"finalized_by": "model", "log": s["log"] + ["final: Supervisor report accepted"]}

    def fallback(s: GraphState) -> dict:
        fallback_report(s["inv"], s["facts"])
        r = run_critic_agent(s["inv"], s["facts"], use_model=False)      # code checks only, for the record
        return {"critic": r, "finalized_by": "code",
                "log": s["log"] + [f"fallback: code report, category {s['inv'].category}"]}

    def after_write(s: GraphState) -> str:
        return "critic" if s["last_write_ok"] else "fallback"

    def after_critic(s: GraphState) -> str:
        if s["critic"]["passed"]:
            return "accept"
        return "write_report" if s["inv"].can_revise() else "fallback"

    g = StateGraph(GraphState)
    g.add_node("plan", plan)
    for name in EVIDENCE_AGENTS:
        g.add_node(name, evidence_node(name))
    g.add_node("write_report", write)
    g.add_node("critic", critic)
    g.add_node("accept", accept)
    g.add_node("fallback", fallback)

    g.add_edge(START, "plan")
    g.add_edge("plan", "label")
    g.add_edge("label", "data")
    g.add_edge("data", "literature")
    g.add_edge("literature", "write_report")
    g.add_conditional_edges("write_report", after_write, {"critic": "critic", "fallback": "fallback"})
    g.add_conditional_edges("critic", after_critic,
                            {"accept": "accept", "write_report": "write_report", "fallback": "fallback"})
    g.add_edge("accept", END)
    g.add_edge("fallback", END)
    return g.compile()


def investigate(drug: str, event: str, event_terms: list[str], as_of: str, ask_json=llm.ask_json,
                runners: dict | None = None, box=None, save_dir: str | Path | None = "reports/runs") -> dict:
    """Run one full Stage 2 investigation. Returns the final report, category and audit trail."""
    inv = InvestigationState(drug=drug, event=event, event_terms=event_terms, as_of=as_of)
    if box is None:
        from dsi.agents.tools import ToolBox
        with ToolBox(inv) as real_box:
            out = build_graph(real_box, ask_json, runners).invoke({"inv": inv}, {"recursion_limit": 30})
    else:
        out = build_graph(box, ask_json, runners).invoke({"inv": inv}, {"recursion_limit": 30})

    result: dict[str, Any] = {
        "drug": drug, "event": event, "as_of": as_of,
        "category": inv.category, "report": inv.draft, "finalized_by": out["finalized_by"],
        "revisions": inv.revisions, "facts": out["facts"], "warnings": out["critic"]["warnings"],
        "final_check_passed": out["critic"]["passed"], "log": out["log"], "drafts": out["drafts"],
        "critic_problems": [v.problems for v in inv.verdicts],
        "evidence": [f"[{e.id}] {e.summary} ({e.source_id})" for e in inv.evidence],
    }
    if save_dir:
        path = Path(save_dir) / f"{drug}_{'-'.join(event_terms)}_{as_of}.json".replace(" ", "_")
        inv.save(path)
        result["saved_to"] = str(path)
    return result


def mermaid() -> str:
    """The workflow as a Mermaid diagram (for the paper and slides)."""
    class _NoBox:
        pass
    return build_graph(_NoBox(), runners={a: (lambda *a, **k: {}) for a in EVIDENCE_AGENTS}).get_graph().draw_mermaid()


if __name__ == "__main__":
    # DSI-42 demo: ciprofloxacin + aortic aneurysm, using only data available on 31 Dec 2017.
    # Needs internet + Ollama.
    r = investigate("ciprofloxacin", "aortic aneurysm", ["AORTIC ANEURYSM"], "20171231")
    print("Workflow:")
    for line in r["log"]:
        print("  ", line)
    print("\nCATEGORY    :", r["category"])
    print("FINALIZED BY:", r["finalized_by"], "| revisions:", r["revisions"],
          "| final check passed:", r["final_check_passed"])
    print("\nREPORT:\n ", r["report"])
    if r["finalized_by"] == "code":
        print("\nQwen's drafts (rejected):")
        for n, (d, p) in enumerate(zip(r["drafts"], r["critic_problems"]), 1):
            print(f"  {n}. {d['report'] or d['error']}\n     Critic: {p}")
    for w in r["warnings"]:
        print("  WARNING:", w)
    print("\nEVIDENCE:")
    for e in r["evidence"]:
        print("  ", e)
    print("\nSaved full state to:", r.get("saved_to"))