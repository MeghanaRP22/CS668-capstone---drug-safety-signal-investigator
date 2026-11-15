"""ToolBox: the only door between the agents and the data (DSI-36).

    Agent  --box.call()-->  ToolBox  --MCP-->  MCP servers  -->  openFDA / DailyMed / PubMed
                            (rules)            (time lock)

The MCP servers deliver the data (with the time lock and evidence IDs).
The ToolBox adds OUR rules for the agents, on every call:
    1. the agent is allowed to use this tool         (least privilege: only its own data source)
    2. the agent still has tool calls left           (max 8 per agent - rule from DSI-6)
    3. the call goes to the MCP server                (time lock = the investigation's as-of date)
    4. the call is written in the tool log            (who, which tool, which inputs, ok?)
    5. the answer is saved in the evidence store      (E1, E2, ... with a one-line summary)
    6. the agent gets the answer + the evidence IDs it must cite

mode="mcp"    (default) through the real MCP servers - what the architecture describes
mode="direct" calls the same tool functions in this program - used by the unit tests
              (fake data, no servers, no internet)

Use it with "with", so the MCP servers are stopped at the end:
    with ToolBox(state) as box:
        out = box.call("label", "label_on_date")
        out["evidence_ids"]   ->  ["E1"]
"""
from __future__ import annotations

from dsi.agents.mcp_client import McpTools
from dsi.mcp_servers import (faers_counts, faers_top_events, faers_trend, label_check,
                             pubmed_search, safe)
from dsi.state import Agent, InvestigationState
from dsi.stats.disproportionality import evaluate

# What each tool does, in words the language model can read when it chooses a tool.
TOOL_SPECS = {
    "faers_2x2": "Counts a, b, c, d of the 2x2 table for this drug and event, plus PRR, ROR and 95% CI.",
    "faers_by_year": "Number of reports of this drug and event in each year up to the as-of date.",
    "faers_top": "The side effects most often reported for this drug (for context).",
    "label_on_date": "Whether the event was on the drug label version in force on the as-of date.",
    "literature_search": "PubMed papers about this drug and event that existed on the as-of date.",
}

# Least privilege: each agent may only use the tools of ITS data source (its own MCP server).
#   label      -> labels server        data -> faers server        literature -> literature server
#   supervisor -> all tools (only used for the B4 "single agent" baseline)
#   critic     -> no tools (it only reads the evidence store)
ALLOWED_TOOLS = {
    "label": {"label_on_date"},
    "data": {"faers_2x2", "faers_by_year", "faers_top"},
    "literature": {"literature_search"},
    "supervisor": set(TOOL_SPECS),
    "critic": set(),
}


def _num(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


class ToolBox:
    def __init__(self, state: InvestigationState, mode: str = "mcp", cwd: str | None = None,
                 faers=None, labels=None, pubmed=None):
        if mode not in ("mcp", "direct"):
            raise ValueError("mode must be 'mcp' or 'direct'")
        self.state = state
        self.ceiling = state.as_of              # time lock: fixed for the whole investigation
        self.mode = mode
        self.mcp = McpTools(state.as_of, cwd=cwd) if mode == "mcp" else None
        self._faers, self._labels, self._pubmed = faers, labels, pubmed   # direct mode only

    # ---- start / stop the MCP servers ---------------------------------- #
    def __enter__(self) -> "ToolBox":
        if self.mcp:
            self.mcp.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.mcp:
            self.mcp.close()

    # ---- the door -------------------------------------------------------- #
    def call(self, agent: Agent, tool: str, **kwargs) -> dict:
        """Run one tool for one agent. Always returns a dict; never crashes the agent.

        kwargs may change drug / event_terms (e.g. search by drug class), set limit, or ask for an
        EARLIER date with as_of=... - never a later one (the MCP server clamps it to the lock).
        """
        s = self.state
        args = {"drug": kwargs.get("drug", s.drug),
                "event_terms": kwargs.get("event_terms", s.event_terms),
                "as_of": kwargs.get("as_of")}
        if "limit" in kwargs:
            args["limit"] = kwargs["limit"]
        elif tool == "literature_search":
            args["limit"] = 5                   # 5 papers are enough for one agent to read
        if tool == "faers_top":
            args.pop("event_terms")             # this tool looks at the drug only

        if tool not in TOOL_SPECS:
            s.log_tool(agent, tool, args, ok=False)
            return {"error": f"unknown tool '{tool}'. Available: {list(TOOL_SPECS)}", "evidence_ids": []}
        if tool not in ALLOWED_TOOLS.get(agent, set()):
            s.log_tool(agent, tool, args, ok=False)
            return {"error": f"agent '{agent}' is not allowed to use '{tool}'. "
                             f"Allowed: {sorted(ALLOWED_TOOLS.get(agent, set()))}", "evidence_ids": []}
        if not s.can_call_tool(agent):
            return {"error": f"tool budget used up for agent '{agent}'", "evidence_ids": []}

        try:
            result = self.mcp.call(tool, args) if self.mcp else self._direct(tool, args)
        except Exception as exc:  # noqa: BLE001 - e.g. a server stopped; the agent must not crash
            result = {"error": f"{type(exc).__name__}: {exc}"}
        if "error" not in result and tool == "faers_2x2":
            # statistics are computed in code, never by the language model
            result["stats"] = evaluate(result["a"], result["b"], result["c"], result["d"]).to_dict()

        ok = "error" not in result
        s.log_tool(agent, tool, args, ok=ok)
        if not ok:
            return {**result, "evidence_ids": []}
        return {**result, "evidence_ids": self._store(agent, tool, result)}

    # ---- direct mode: same functions the MCP servers run ------------------ #
    def _direct(self, tool: str, a: dict) -> dict:
        if tool == "faers_2x2":
            return safe(faers_counts, self._faers, self.ceiling, a["drug"], a["event_terms"], a["as_of"])
        if tool == "faers_by_year":
            return safe(faers_trend, self._faers, self.ceiling, a["drug"], a["event_terms"], a["as_of"])
        if tool == "faers_top":
            return safe(faers_top_events, self._faers, self.ceiling, a["drug"], a["as_of"], a.get("limit", 20))
        if tool == "label_on_date":
            return safe(label_check, self._labels, self.ceiling, a["drug"], a["event_terms"], a["as_of"])
        return safe(pubmed_search, self._pubmed, self.ceiling, a["drug"], a["event_terms"], a["as_of"],
                    a.get("limit", 5))

    # ---- evidence store ----------------------------------------------------- #
    def _store(self, agent: Agent, tool: str, r: dict) -> list[str]:
        """Save the answer as evidence with a one-line summary; return its IDs."""
        add, date = self.state.add_evidence, r.get("as_of_used", self.ceiling)
        if tool == "faers_2x2":
            st = r["stats"]
            text = (f"{r['a']} FAERS reports of {r['drug']} + {'/'.join(r['event_terms'])} by {date}; "
                    f"PRR {_num(st['prr'])}, ROR {_num(st['ror'])} "
                    f"(95% CI {_num(st['ror_low'])}-{_num(st['ror_high'])}), chi-square {_num(st['chi2'], 1)}")
            return [add(r["evidence_id"], "faers", text, agent, r)]
        if tool == "faers_by_year":
            recent = ", ".join(f"{y['year']}: {y['reports']}" for y in r["by_year"][-4:])
            text = f"Yearly FAERS reports of {r['drug']} + event up to {date} (last years: {recent})"
            return [add(r["evidence_id"], "faers", text, agent, r)]
        if tool == "faers_top":
            top = ", ".join(f"{e['event']} ({e['reports']})" for e in r["top_events"][:5])
            return [add(r["evidence_id"], "faers", f"Most reported events for {r['drug']} by {date}: {top}", agent, r)]
        if tool == "label_on_date":
            if not r["label_found"]:
                text = f"No label version for {r['drug']} was found in force on {date}"
            else:
                parts = [f"{t['term']} {'ON' if t['on_label'] else 'NOT on'} the label" for t in r["terms"]]
                text = f"Label in force on {date} (published {r['label_version_published']}): " + "; ".join(parts)
            return [add(r["evidence_id"], "label", text, agent, r)]
        # literature: one evidence item per paper, so each claim can cite the exact paper
        ids = [add(p["evidence_id"], "literature", f"{p['title']} ({p['journal']}, {p['year']})", agent, p)
               for p in r.get("articles", [])]
        if not ids:
            key = f"PUBMED-NONE:{r['drug']}|{'+'.join(r['event_terms'])}|{date}"
            ids.append(add(key, "literature", f"No PubMed papers found for {r['drug']} + event by {date}", agent, r))
        return ids


if __name__ == "__main__":
    # Live demo through the real MCP servers (needs internet): Cipro as of 2017-12-31.
    s = InvestigationState(drug="ciprofloxacin", event="aortic aneurysm",
                           event_terms=["AORTIC ANEURYSM"], as_of="20171231")
    with ToolBox(s) as box:                                   # starts the 3 MCP servers
        print("MCP tools available:", box.mcp.tool_names())
        for agent, tool in [("data", "faers_2x2"), ("label", "label_on_date"), ("literature", "literature_search")]:
            out = box.call(agent, tool)
            print(f"{agent:<10} {tool:<18} -> {out.get('error') or out['evidence_ids']}")

        print("\nTime lock test: the data agent asks for 2020 data...")
        out = box.call("data", "faers_2x2", as_of="20201231")
        print("   date actually used:", out.get("as_of_used"), "| clamped:", out.get("clamped"))

        print("\nLeast privilege test: the label agent tries to use FAERS...")
        print("  ", box.call("label", "faers_2x2")["error"])
    # leaving "with" stops the servers

    print("\nEvidence store:\n" + s.evidence_table())
    print("\nTool calls used by 'data':", s.tool_calls_used("data"), "of 8")