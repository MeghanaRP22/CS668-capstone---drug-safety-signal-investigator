"""MCP servers: the ONLY way our agents can reach data (DSI-9).

Three servers, one per data source:
    faers       -> FDA adverse event report counts      (openFDA FAERS)
    labels      -> was a side effect on the label?      (openFDA labels + DailyMed history)
    literature  -> research papers                      (PubMed)

Two rules are enforced HERE, in code, not left to the AI:
    1. Time lock: every server is started with a date ceiling DSI_AS_OF (YYYYMMDD).
       An agent may ask for an earlier date, never a later one ("clamped": true).
    2. Evidence IDs: every answer carries an ID (FAERS:..., LABEL:..., PMID:...).

Run one server:  DSI_AS_OF=20171231 python -m dsi.mcp_servers faers
"""
from __future__ import annotations

import os
import re
import sys
from datetime import date

from mcp.server.fastmcp import FastMCP

from dsi.connectors.faers import FAERS_START, FaersClient
from dsi.connectors.labels import LabelClient
from dsi.connectors.literature import PubMedClient

DATE_RE = re.compile(r"^\d{8}$")


# ---------------- Part 1: the time lock ----------------
def check_date(value: str) -> str:
    """Accept YYYYMMDD (or YYYY-MM-DD) and return YYYYMMDD; reject anything else."""
    value = str(value).strip().replace("-", "")
    if not DATE_RE.match(value):
        raise ValueError(f"date must be YYYYMMDD, got {value!r}")
    date(int(value[:4]), int(value[4:6]), int(value[6:]))  # raises if not a real date
    return value


def clamp(requested: str | None, ceiling: str) -> tuple[str, bool]:
    """Use the requested date, but never later than the ceiling."""
    if not requested:
        return ceiling, False
    requested = check_date(requested)
    return (ceiling, True) if requested > ceiling else (requested, False)


def ceiling_from_env() -> str:
    value = os.getenv("DSI_AS_OF")
    if not value:
        raise RuntimeError("Set DSI_AS_OF=YYYYMMDD before starting an MCP server (the time lock).")
    return check_date(value)


# ---------------- Part 2: the 5 tool jobs (same pattern each time) ----------------
def faers_counts(client, ceiling, drug, event_terms, as_of=None) -> dict:
    """2x2 table for drug + event, using reports received by the as-of date."""
    used, clamped = clamp(as_of, ceiling)
    t = client.two_by_two(drug, event_terms, used)
    return {"drug": drug, "event_terms": event_terms, "as_of_used": used, "clamped": clamped,
            "a": t.a, "b": t.b, "c": t.c, "d": t.d,
            "evidence_id": f"FAERS:{drug.lower()}|{'+'.join(x.upper() for x in event_terms)}|{used}"}


def faers_trend(client, ceiling, drug, event_terms, as_of=None) -> dict:
    """Reports of drug + event per year, up to the as-of date (is the signal growing?)."""
    used, clamped = clamp(as_of, ceiling)
    years = []
    for year in range(int(FAERS_START[:4]), int(used[:4]) + 1):
        start, end = f"{year}0101", min(f"{year}1231", used)
        body = client._get({"search": client._search(drug, event_terms, end, start=start), "limit": 1})
        years.append({"year": year, "reports": int(body.get("meta", {}).get("results", {}).get("total", 0))})
    return {"drug": drug, "event_terms": event_terms, "as_of_used": used, "clamped": clamped,
            "by_year": years,
            "evidence_id": f"FAERS-TREND:{drug.lower()}|{'+'.join(x.upper() for x in event_terms)}|{used}"}


def faers_top_events(client, ceiling, drug, as_of=None, limit=20) -> dict:
    """Most reported side effects for the drug up to the as-of date."""
    used, clamped = clamp(as_of, ceiling)
    return {"drug": drug, "as_of_used": used, "clamped": clamped,
            "top_events": [{"event": e, "reports": n} for e, n in client.top_events(drug, used, min(limit, 100))],
            "evidence_id": f"FAERS-TOP:{drug.lower()}|{used}"}


def label_check(client, ceiling, drug, event_terms, as_of=None) -> dict:
    """Was each term on the label version in force on the as-of date?"""
    used, clamped = clamp(as_of, ceiling)
    checks = [client.was_on_label(drug, term, used) for term in event_terms]
    first = checks[0] if checks else None
    found = first is not None and first.version is not None
    return {"drug": drug, "as_of_used": used, "clamped": clamped,
            "label_found": found,
            "label_version_published": first.published if found else None,
            "terms": [{"term": c.term, "on_label": c.on_label} for c in checks],
            "evidence_id": f"LABEL:{first.set_id}:v{first.version}" if found else f"LABEL:none:{drug.lower()}|{used}"}


def pubmed_search(client, ceiling, drug, event_terms, as_of=None, limit=10) -> dict:
    """Papers about drug + event that were in PubMed by the as-of date."""
    used, clamped = clamp(as_of, ceiling)
    out = client.evidence(drug, event_terms, used, limit=min(limit, 20))
    return {**out, "as_of_used": used, "clamped": clamped}


# ---------------- Part 3: the safety net ----------------
def safe(fn, *args, **kwargs) -> dict:
    """Never crash the agent: turn any error into a message it can read."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------- Part 4: the three servers and their menus ----------------
def build_server(name: str, ceiling: str, faers=None, labels=None, pubmed=None) -> FastMCP:
    """Create one MCP server ('faers', 'labels' or 'literature') locked to `ceiling`."""
    ceiling = check_date(ceiling)
    server = FastMCP(f"{name}-mcp")

    if name == "faers":
        faers = faers or FaersClient()

        @server.tool()
        def faers_2x2(drug: str, event_terms: list[str], as_of: str | None = None) -> dict:
            """Counts a, b, c, d of the 2x2 table for drug + event (any of the MedDRA terms),
            using only FAERS reports received on or before as_of (YYYYMMDD)."""
            return safe(faers_counts, faers, ceiling, drug, event_terms, as_of)

        @server.tool()
        def faers_by_year(drug: str, event_terms: list[str], as_of: str | None = None) -> dict:
            """Number of FAERS reports of drug + event in each year from 2004 up to as_of."""
            return safe(faers_trend, faers, ceiling, drug, event_terms, as_of)

        @server.tool()
        def faers_top(drug: str, as_of: str | None = None, limit: int = 20) -> dict:
            """Most frequently reported side effects (MedDRA terms) for the drug up to as_of."""
            return safe(faers_top_events, faers, ceiling, drug, as_of, limit)

    elif name == "labels":
        labels = labels or LabelClient()

        @server.tool()
        def label_on_date(drug: str, event_terms: list[str], as_of: str | None = None) -> dict:
            """Checks whether each term appeared on the drug's label version in force on as_of."""
            return safe(label_check, labels, ceiling, drug, event_terms, as_of)

    elif name == "literature":
        pubmed = pubmed or PubMedClient()

        @server.tool()
        def literature_search(drug: str, event_terms: list[str], as_of: str | None = None,
                              limit: int = 10) -> dict:
            """PubMed papers mentioning the drug and any event term, added on or before as_of.
            Tip: if results are off-topic, retry with the drug class (e.g. 'fluoroquinolone')."""
            return safe(pubmed_search, pubmed, ceiling, drug, event_terms, as_of, limit)

    else:
        raise ValueError("server name must be 'faers', 'labels' or 'literature'")
    return server


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "faers"
    build_server(which, ceiling_from_env()).run()