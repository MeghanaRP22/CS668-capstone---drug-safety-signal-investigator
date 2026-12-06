"""Date-locked drug labels from DailyMed: the label version that was in force on the cut-off date.

DailyMed keeps every published version of a label (SPL). We pick the label set with the longest history for the
drug, then the newest version published on or before T, and search its text for the event's MedDRA terms.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import date, datetime
from xml.etree import ElementTree as ET

from . import http_cache

API = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
FILE = "https://dailymed.nlm.nih.gov/dailymed/getFile.cfm"
NS = {"v3": "urn:hl7-org:v3"}
MAX_SETIDS = 25


def _published(s: str) -> date:
    return datetime.strptime(s.strip(), "%b %d, %Y").date()


def _history(setid: str) -> list[tuple[int, date]]:
    status, body = http_cache.get(f"{API}/spls/{setid}/history.json")
    if status != 200:
        return []
    return [(int(h["spl_version"]), _published(h["published_date"])) for h in json.loads(body)["data"]["history"]]


def _setids(drug: str) -> list[str]:
    status, body = http_cache.get(f"{API}/spls.json", {"drug_name": drug, "pagesize": MAX_SETIDS})
    if status != 200:
        return []
    return [x["setid"] for x in json.loads(body).get("data", [])]


def version_at(drug: str, cutoff: date) -> tuple[str, int, date] | None:
    """(setid, version, published date) of the label in force at `cutoff`, from the longest-running label set."""
    best = None
    for sid in _setids(drug):
        hist = _history(sid)
        if not hist:
            continue
        first = min(d for _, d in hist)
        in_force = [(v, d) for v, d in hist if d <= cutoff]
        if in_force and (best is None or first < best[0]):
            v, d = max(in_force, key=lambda x: x[1])
            best = (first, sid, v, d)
    return None if best is None else best[1:]


def _sections(xml: bytes) -> dict[str, str]:
    root = ET.fromstring(xml)
    out: dict[str, str] = {}
    for sec in root.iter("{urn:hl7-org:v3}section"):
        code = sec.find("v3:code", NS)
        title_el = sec.find("v3:title", NS)
        name = (code.get("displayName") if code is not None else None) or "".join(title_el.itertext() if title_el is not None else [])
        text = " ".join(" ".join(sec.itertext()).split())
        if name and text:
            out[name.strip().upper()] = text
    return out


def label_text(setid: str, version: int) -> dict[str, str]:
    status, body = http_cache.get(FILE, {"setid": setid, "type": "zip", "version": version})
    if status != 200:
        return {}
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        xml_name = next((n for n in z.namelist() if n.lower().endswith(".xml")), None)
        if xml_name is None:
            return {}
        return _sections(z.read(xml_name))


def find_terms(sections: dict[str, str], terms: list[str], width: int = 160) -> list[dict]:
    """Where each term appears in the label, with a short snippet around the first hit per section."""
    hits = []
    for name, text in sections.items():
        for t in terms:
            m = re.search(r"\b" + re.escape(t) + r"\b", text, flags=re.I)
            if m:
                s, e = max(0, m.start() - width), min(len(text), m.end() + width)
                hits.append({"section": name, "term": t, "snippet": "..." + text[s:e] + "..."})
                break
    return hits


def label_check(drug: str, cutoff: date, terms: list[str]) -> dict:
    v = version_at(drug, cutoff)
    if v is None:
        return {"found_label": False, "note": f"No DailyMed label version for {drug} published on or before {cutoff}."}
    setid, version, published = v
    secs = label_text(setid, version)
    hits = find_terms(secs, terms)
    return {
        "found_label": True,
        "setid": setid,
        "version": version,
        "published": published.isoformat(),
        "event_in_label": bool(hits),
        "hits": hits[:6],
    }
