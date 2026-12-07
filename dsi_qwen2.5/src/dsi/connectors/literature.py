"""PubMed literature connector (DSI-8).

Finds research papers about a drug + side effect, but ONLY papers that were already
in PubMed on or before a cut-off date (time machine). This is what the Literature agent
will use, so it can never "read the future".

We use NCBI E-utilities (free):
    esearch -> list of PubMed IDs (PMIDs) matching the search, limited by date
    efetch  -> title, abstract, journal and date for those PMIDs

Date rule: we filter on the date the paper was ADDED to PubMed ("edat"), not the printed
journal date, because that is when anyone could first have read it.

Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
Optional: NCBI_API_KEY in .env (allows 10 requests/second instead of 3).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EARLIEST = "1900/01/01"


@dataclass
class Article:
    """One PubMed paper. `evidence_id` is what agents cite, e.g. "PMID:23456789"."""
    pmid: str
    title: str
    abstract: str
    journal: str
    year: str

    @property
    def evidence_id(self) -> str:
        return f"PMID:{self.pmid}"

    def to_dict(self) -> dict:
        return {**asdict(self), "evidence_id": self.evidence_id}


def _pubmed_date(yyyymmdd: str) -> str:
    """20121130 -> 2012/11/30 (the format E-utilities expects)."""
    return f"{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:8]}"


class PubMedClient:
    """Small client for PubMed with a local cache, like FaersClient."""

    def __init__(self, api_key: str | None = None, cache_dir: str = "cache/pubmed",
                 pause_seconds: float = 0.4, max_retries: int = 5):
        load_dotenv()
        self.api_key = api_key or os.getenv("NCBI_API_KEY") or None
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pause_seconds = pause_seconds
        self.max_retries = max_retries

    # ------------------------------------------------------------------ #
    # Low-level request with caching and retries
    # ------------------------------------------------------------------ #
    def _get(self, url: str, params: dict) -> str:
        """Call E-utilities once (or read the cached answer). Returns the response text."""
        key_source = url + json.dumps(params, sort_keys=True)
        cache_file = self.cache_dir / (hashlib.sha256(key_source.encode()).hexdigest() + ".txt")
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")

        query = dict(params)
        if self.api_key:
            query["api_key"] = self.api_key

        for attempt in range(self.max_retries):
            try:
                response = requests.get(url, params=query, timeout=60)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                time.sleep(2 ** attempt * 5)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            text = response.text
            break
        else:
            raise RuntimeError(f"PubMed request failed after {self.max_retries} attempts: {params}")

        cache_file.write_text(text, encoding="utf-8")
        time.sleep(self.pause_seconds)
        return text

    # ------------------------------------------------------------------ #
    # Query building
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_query(drug: str, event_terms: list[str]) -> str:
        """Drug in title/abstract AND any of the event words in title/abstract.

        e.g. "pantoprazole"[tiab] AND ("taste disorder"[tiab] OR "dysgeusia"[tiab])
        """
        terms = list(dict.fromkeys(t.strip().lower() for t in event_terms if t and t.strip()))
        if not terms:
            raise ValueError("need at least one event term")
        events = " OR ".join(f'"{t}"[tiab]' for t in terms)
        return f'"{drug.strip().lower()}"[tiab] AND ({events})'

    # ------------------------------------------------------------------ #
    # Public methods
    # ------------------------------------------------------------------ #
    def search(self, drug: str, event_terms: list[str], as_of: str, limit: int = 20) -> tuple[int, list[str]]:
        """PMIDs of papers added to PubMed on or before `as_of` (YYYYMMDD).

        Returns (total number found, list of up to `limit` PMIDs, most relevant first).
        """
        body = json.loads(self._get(ESEARCH_URL, {
            "db": "pubmed", "term": self.build_query(drug, event_terms), "retmode": "json",
            "retmax": limit, "sort": "relevance",
            "datetype": "edat", "mindate": EARLIEST, "maxdate": _pubmed_date(as_of),
        }))
        result = body.get("esearchresult", {})
        return int(result.get("count", 0)), list(result.get("idlist", []))

    def fetch(self, pmids: list[str]) -> list[Article]:
        """Title, abstract, journal and year for each PMID."""
        if not pmids:
            return []
        root = ET.fromstring(self._get(EFETCH_URL, {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}))
        articles = []
        for node in root.iter("PubmedArticle"):
            abstract = " ".join("".join(p.itertext()).strip() for p in node.iter("AbstractText"))
            articles.append(Article(
                pmid=node.findtext(".//PMID", default=""),
                title="".join(node.find(".//ArticleTitle").itertext()).strip() if node.find(".//ArticleTitle") is not None else "",
                abstract=abstract,
                journal=node.findtext(".//Journal/Title", default=""),
                year=node.findtext(".//JournalIssue/PubDate/Year", default="")
                     or (node.findtext(".//JournalIssue/PubDate/MedlineDate", default="")[:4]),
            ))
        return articles

    def evidence(self, drug: str, event_terms: list[str], as_of: str, limit: int = 10) -> dict:
        """Everything the Literature agent needs in one call: count + papers with evidence IDs."""
        total, pmids = self.search(drug, event_terms, as_of, limit)
        return {"drug": drug, "event_terms": event_terms, "as_of": as_of, "total_found": total,
                "articles": [a.to_dict() for a in self.fetch(pmids)]}


if __name__ == "__main__":
    # Quick manual check:
    #   python -m dsi.connectors.literature ciprofloxacin "aortic aneurysm" 20171231
    import sys

    drug_name = sys.argv[1] if len(sys.argv) > 1 else "ciprofloxacin"
    event_name = sys.argv[2] if len(sys.argv) > 2 else "aortic aneurysm"
    as_of_date = sys.argv[3] if len(sys.argv) > 3 else "20171231"

    result = PubMedClient().evidence(drug_name, [event_name], as_of_date, limit=5)
    print(f"{drug_name} + {event_name}: {result['total_found']} papers in PubMed by {as_of_date}\n")
    for a in result["articles"]:
        print(f"  [{a['evidence_id']}] ({a['year']}) {a['title']}")
