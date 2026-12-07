"""Drug-label connector (DSI-3).

Part 3a: gets the CURRENT official FDA label for a drug from the openFDA label API
and lets us ask: "Does this label mention side effect X, and in which section?"

Part 3b: gets the label HISTORY from DailyMed: every past version of a label
and the date it was published.

Part 3c: answers the time-machine question "Was side effect X on the label
of drug D on date T?" by finding the label version in force on date T,
downloading that old version from DailyMed and searching its text.

openFDA documentation:  https://open.fda.gov/apis/drug/label/
DailyMed documentation: https://dailymed.nlm.nih.gov/dailymed/webservices-help/v2/spls_setid_history_api.cfm
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

LABEL_URL = "https://api.fda.gov/drug/label.json"
HISTORY_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}/history.json"
VERSION_ZIP_URL = "https://dailymed.nlm.nih.gov/dailymed/getFile.cfm"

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


@dataclass
class LabelVersion:
    """One entry in a label's history: version number and the date it was published."""
    version: int
    published: str         # YYYYMMDD


def to_yyyymmdd(text: str) -> str:
    """Turn a DailyMed date like 'Aug 31, 2026' into '20260831'."""
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d", "%m/%d/%Y", "%Y%m%d"):
        try:
            return datetime.strptime(text.strip(), fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    raise ValueError(f"Unknown date format: {text!r}")


def xml_to_text(xml: str) -> str:
    """Remove the XML tags from a label file and keep only the readable text."""
    text = re.sub(r"<[^>]+>", " ", xml)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


@dataclass
class LabelCheck:
    """Answer to: was `term` on the label of `drug` on `date`?"""
    drug: str
    term: str
    date: str                  # the analysis date, YYYYMMDD
    set_id: str | None         # which label we used
    version: int | None        # which version was in force on `date`
    published: str | None      # when that version was published
    on_label: bool | None      # True / False, or None if no label existed yet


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
        if response.status_code == 404:      # no label matches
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

    def history(self, set_id: str) -> list[LabelVersion]:
        """Every published version of a label, oldest first (from DailyMed)."""
        versions, page = [], 1
        while True:
            body = self._get(HISTORY_URL.format(set_id=set_id), {"pagesize": 100, "page": page})
            if not body:
                break
            for row in body.get("data", {}).get("history", []):
                versions.append(LabelVersion(int(row["spl_version"]), to_yyyymmdd(row["published_date"])))
            pages = str(body.get("metadata", {}).get("total_pages", "1"))
            total_pages = int(pages) if pages.isdigit() else 1
            if page >= total_pages:
                break
            page += 1
        return sorted(versions, key=lambda v: v.version)

    # ---------------- Part 3c: label in force on a date ----------------
    def all_set_ids(self, drug: str, limit: int = 50) -> list[str]:
        """Set IDs of all labels for a drug (brand and generic makers)."""
        body = self._get(LABEL_URL, {"search": f'openfda.generic_name:"{drug.lower()}"', "limit": limit})
        if not body:
            return []
        ids = [r.get("set_id") for r in body.get("results", []) if r.get("set_id")]
        return list(dict.fromkeys(ids))       # remove duplicates, keep order

    def oldest_set_id(self, drug: str) -> str | None:
        """The label with the longest history (usually the original brand)."""
        best, best_first = None, None
        for set_id in self.all_set_ids(drug):
            versions = self.history(set_id)
            if not versions:
                continue
            first = min(v.published for v in versions)
            if best_first is None or first < best_first:
                best, best_first = set_id, first
        return best

    @staticmethod
    def version_in_force(versions: list[LabelVersion], date: str) -> LabelVersion | None:
        """The newest version published on or before `date` (None if the label did not exist yet)."""
        earlier = [v for v in versions if v.published <= date]
        return max(earlier, key=lambda v: v.published) if earlier else None

    def version_text(self, set_id: str, version: int) -> str:
        """Download one old version of a label from DailyMed and return its text (cached)."""
        cache_file = self.cache_dir / f"{set_id}_v{version}.txt"
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        response = requests.get(VERSION_ZIP_URL, params={"type": "zip", "setid": set_id, "version": version},
                                timeout=60)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            xml_name = next(n for n in z.namelist() if n.lower().endswith(".xml"))
            text = xml_to_text(z.read(xml_name).decode("utf-8", errors="ignore"))
        cache_file.write_text(text, encoding="utf-8")
        time.sleep(self.pause_seconds)
        return text

    def was_on_label(self, drug: str, term: str, date: str) -> LabelCheck:
        """Time-machine question: was `term` on the label of `drug` on `date` (YYYYMMDD)?"""
        set_id = self.oldest_set_id(drug)
        if set_id is None:
            return LabelCheck(drug, term, date, None, None, None, None)
        v = self.version_in_force(self.history(set_id), date)
        if v is None:
            return LabelCheck(drug, term, date, set_id, None, None, None)
        text = self.version_text(set_id, v.version)
        return LabelCheck(drug, term, date, set_id, v.version, v.published, term.lower() in text.lower())


if __name__ == "__main__":
    import sys

    drug = sys.argv[1] if len(sys.argv) > 1 else "ciprofloxacin"
    term = sys.argv[2] if len(sys.argv) > 2 else "aortic aneurysm"
    date = sys.argv[3] if len(sys.argv) > 3 else None
    client = LabelClient()

    if date is None:                       # parts 3a + 3b: today's label and its history
        label = client.current_label(drug)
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
            versions = client.history(label.set_id)
            print(f"\nLabel history: {len(versions)} versions")
            for v in versions:
                print(f"  version {v.version:>3}   published {v.published}")
    else:                                  # part 3c: the label as it was on `date`
        check = client.was_on_label(drug, term, date)
        print(f"Question:  was '{term}' on the {drug} label on {date}?")
        print(f"Label used (longest history): {check.set_id}")
        if check.version is None:
            print("Answer:    no label version existed yet on that date")
        else:
            print(f"Version in force: {check.version} (published {check.published})")
            print(f"Answer:    {'YES - already on the label (known)' if check.on_label else 'NO - not on the label yet'}")