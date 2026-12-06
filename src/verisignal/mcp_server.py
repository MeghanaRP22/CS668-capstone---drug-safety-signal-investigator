"""MCP server exposing the date-locked tools.

The cut-off date T and the run ID come from the environment when the server starts. No tool takes a date
argument, so an agent cannot ask for data after T. Every result is written to the evidence store and returned
with its evidence ID.

Blinded runs also set VERISIGNAL_BLIND_DRUG (the real drug) and VERISIGNAL_BLIND_CODE (for example D417). The
tools then accept only the code, query the sources with the real name, and replace every name of the drug with the
code in everything they return and store (see blinding.py).

Run:  VERISIGNAL_CUTOFF=2011-05-31 VERISIGNAL_RUN_ID=test uv run python -m verisignal.mcp_server
"""
from __future__ import annotations

import logging
import os
from datetime import date

from mcp.server.fastmcp import FastMCP

from . import blinding, evidence, labels, openfda, pubmed, reference, stats

CUTOFF = date.fromisoformat(os.environ["VERISIGNAL_CUTOFF"])
RUN_ID = os.environ["VERISIGNAL_RUN_ID"]
BLINDER = (blinding.Blinder.for_drug(os.environ["VERISIGNAL_BLIND_DRUG"], os.environ["VERISIGNAL_BLIND_CODE"])
           if os.environ.get("VERISIGNAL_BLIND_DRUG") else None)

logging.getLogger("httpx").setLevel(logging.WARNING)
mcp = FastMCP("verisignal-date-locked-tools", log_level="WARNING")


def _pts(event: str) -> list[str]:
    try:
        return reference.terms_for(event)
    except KeyError:
        return [event.strip()]


def _real(drug: str) -> str | None:
    """The name to query with: the argument itself, or in a blinded run the real drug (None if not the code)."""
    if BLINDER is None:
        return drug
    return BLINDER.drug if BLINDER.is_code(drug) else None


def _refuse() -> dict:
    return {"error": f"This review is blinded. The only drug available is {BLINDER.code}; call the tool with it."}


def _store(tool: str, args: dict, result: dict) -> dict:
    result = {"cutoff_date": CUTOFF.isoformat(), **result}
    if BLINDER is not None:  # what is stored is exactly what the agents see
        args, result = BLINDER.obj(args), BLINDER.obj(result)
    eid = evidence.add(RUN_ID, tool, args, result)
    return {"evidence_id": eid, **result}


@mcp.tool()
def report_counts(drug: str, event: str) -> dict:
    """Count FDA adverse event reports (FAERS) received on or before the cut-off date for a drug and event.
    Returns the 2x2 table (a = drug with event, b = drug without event, c = event with other drugs, d = neither),
    the reporting odds ratio (ROR) with its 95% confidence interval, the PRR and chi-squared. When no report names
    both the drug and the event (a = 0), the statistics are not computed."""
    if (real := _real(drug)) is None:
        return _refuse()
    pts = _pts(event)
    counts = openfda.two_by_two(CUTOFF, real, pts)
    result = {"drug": drug, "event": event, "meddra_terms": pts, **counts}
    if counts["a"] == 0:
        # With no reports for the pair, the ROR comes only from the 0.5 added to every cell and can be huge, with a
        # lower bound above 1 (2,157 for ponatinib and DRESS). It is not evidence, so no statistics are returned;
        # an earlier version returned them and the single agent flagged 8 zero-report pairs on that number.
        result |= {"ror_signal": False, "note": "No reports name both the drug and the event, so the ROR, PRR and "
                   "chi-squared are not computed. This is not a statistical signal."}
    else:
        s = stats.disproportionality(**counts)
        result |= {k: round(v, 3) for k, v in s.items()} | {"ror_signal": stats.ror_flag(counts)}
    return _store("report_counts", {"drug": drug, "event": event}, result)


@mcp.tool()
def report_trend(drug: str, event: str) -> dict:
    """Number of FAERS reports naming both the drug and the event, per year received, up to the cut-off date."""
    if (real := _real(drug)) is None:
        return _refuse()
    yearly = openfda.yearly_counts(CUTOFF, real, _pts(event))
    return _store("report_trend", {"drug": drug, "event": event}, {"drug": drug, "event": event, "reports_per_year": yearly})


@mcp.tool()
def label_at_cutoff(drug: str, event: str) -> dict:
    """Find the drug's label (DailyMed) as it stood on the cut-off date and check whether the event is already
    mentioned. Returns the label version, its publication date and text snippets where the event appears."""
    if (real := _real(drug)) is None:
        return _refuse()
    result = {"drug": drug, "event": event, **labels.label_check(real, CUTOFF, _pts(event) + [event])}
    return _store("label_at_cutoff", {"drug": drug, "event": event}, result)


@mcp.tool()
def search_literature(drug: str, event: str) -> dict:
    """Search PubMed for articles published on or before the cut-off date that mention the drug and the event.
    Returns the total number of matching articles and up to 5 titles."""
    if (real := _real(drug)) is None:
        return _refuse()
    result = {"drug": drug, "event": event, **pubmed.search(real, _pts(event) + [event], CUTOFF)}
    return _store("search_literature", {"drug": drug, "event": event}, result)


@mcp.tool()
def read_evidence(evidence_id: str) -> dict:
    """Return a stored piece of evidence by its ID (for example E2), exactly as the tool recorded it."""
    item = evidence.get(RUN_ID, evidence_id)
    return item or {"error": f"No evidence with ID {evidence_id} in this run."}


if __name__ == "__main__":
    mcp.run()
