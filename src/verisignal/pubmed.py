"""Date-locked PubMed search: only articles published on or before the cut-off date."""
from __future__ import annotations

import json
from datetime import date

from . import http_cache
from .config import NCBI_API_KEY

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _term(drug: str, event_terms: list[str]) -> str:
    ev = " OR ".join(f'"{t}"[tiab]' for t in event_terms[:12])
    return f'"{drug}"[tiab] AND ({ev})'


def search(drug: str, event_terms: list[str], cutoff: date, retmax: int = 5) -> dict:
    params = {
        "db": "pubmed",
        "term": _term(drug, event_terms),
        "datetype": "pdat",
        "mindate": "1900/01/01",
        "maxdate": cutoff.strftime("%Y/%m/%d"),
        "retmax": retmax,
        "retmode": "json",
        "sort": "relevance",
    }
    _, body = http_cache.get(f"{EUTILS}/esearch.fcgi", params, secret_params={"api_key": NCBI_API_KEY})
    res = json.loads(body)["esearchresult"]
    ids = res.get("idlist", [])
    articles = []
    if ids:
        _, body = http_cache.get(f"{EUTILS}/esummary.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
                                 secret_params={"api_key": NCBI_API_KEY})
        summ = json.loads(body)["result"]
        for i in ids:
            s = summ.get(i, {})
            articles.append({"pmid": i, "title": s.get("title", ""), "pubdate": s.get("pubdate", ""), "journal": s.get("source", "")})
    return {"total": int(res.get("count", 0)), "query": params["term"], "articles": articles}
