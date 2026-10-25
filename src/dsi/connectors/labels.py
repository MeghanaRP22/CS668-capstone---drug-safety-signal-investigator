"""Drug-label connector, part 3a (DSI-3).

Gets the CURRENT official FDA label for a drug from the openFDA label API
and lets us ask: "Does this label mention side effect X, and in which section?"

openFDA documentation: https://open.fda.gov/apis/drug/label/
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from dotenv import load_dotenv

LABEL_URL = "https://api.fda.gov/drug/label.json"

# openFDA field name  ->  name of the section on the printed label
SECTIONS = {
    "boxed_warning": "Boxed Warning",
    "warnings_and_cautions": "Warnings and Precautions",
    "warnings": "Warnings",
    "adverse_reactions": "Adverse Reactions",
}


@dataclass
class Label:
    """One version of one drug label."""
    drug: str
    set_id: str            # permanent ID of the label, same across versions
    effective_time: str    # date this version took effect, YYYYMMDD
    version: str           # version number of this label
    sections: dict[str, str] = field(default_factory=dict)  # section name -> text

    def find(self, term: str) -> list[str]:
        """Names of the sections that mention `term` (not case-sensitive)."""
        term = term.lower()
        return [name for name, text in self.sections.items() if term in text.lower()]

    def mentions(self, term: str) -> bool:
        """True if any safety section mentions `term`."""
        return bool(self.find(term))


class LabelClient:
    """Small client for drug labels, with a local cache (same idea as FaersClient)."""

    def __init__(self, api_key: str | None = None, cache_dir: str = "cache/labels",
                 pause_seconds: float = 0.3):
        load_dotenv()
        self.api_key = api_key or os.getenv("OPENFDA_API_KEY") or None
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pause_seconds = pause_seconds

    def _get(self, url: str, params: dict) -> dict | None:
        """Call the API once (or read the cached answer). Returns None if nothing matches."""
        key = json.dumps({"url": url, **params}, sort_keys=True)
        cache_file = self.cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        query = dict(params)
        if self.api_key and "api.fda.gov" in url:
            query["api_key"] = self.api_key
        response = requests.get(url, params=query, timeout=30)
        if response.status_code == 404:      # openFDA: no label matches
            body = None
        else:
            response.raise_for_status()
            body = response.json()

        cache_file.write_text(json.dumps(body), encoding="utf-8")
        time.sleep(self.pause_seconds)
        return body

    def current_label(self, drug: str) -> Label | None:
        """The most recent label for a drug (by generic name), or None if none exists."""
        body = self._get(LABEL_URL, {
            "search": f'openfda.generic_name:"{drug.lower()}"',
            "sort": "effective_time:desc",
            "limit": 1,
        })
        if not body or not body.get("results"):
            return None
        raw = body["results"][0]
        sections = {name: " ".join(raw[key]) for key, name in SECTIONS.items() if key in raw}
        return Label(
            drug=drug.lower(),
            set_id=raw.get("set_id", ""),
            effective_time=raw.get("effective_time", ""),
            version=str(raw.get("version", "")),
            sections=sections,
        )


if __name__ == "__main__":
    import sys

    drug = sys.argv[1] if len(sys.argv) > 1 else "ciprofloxacin"
    term = sys.argv[2] if len(sys.argv) > 2 else "aortic aneurysm"
    label = LabelClient().current_label(drug)
    if label is None:
        print(f"No label found for {drug}")
    else:
        print(f"Drug:            {label.drug}")
        print(f"Set ID:          {label.set_id}")
        print(f"Effective date:  {label.effective_time}")
        print(f"Version:         {label.version}")
        print(f"Sections found:  {', '.join(label.sections)}")
        where = label.find(term)
        print(f"'{term}' is in:  {', '.join(where) if where else 'NOT on the current label'}")