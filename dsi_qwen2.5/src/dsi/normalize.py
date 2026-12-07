"""Name normalisation (DSI-4).

Part 4a - drug names.
People and reports name the same medicine in different ways:
    "Cipro", "CIPRO XR", "Ciprofloxacin Hydrochloride", "ciprofloxacin"
Our FAERS and label searches need ONE standard name: the active ingredient
(generic name), e.g. "ciprofloxacin". We look the name up in the openFDA label
data, which lists both the brand name and the generic name of every product.

Part 4b - side-effect terms.
FAERS stores every side effect as a MedDRA "preferred term" (PT), in capitals
and British spelling, e.g. "DRUG-INDUCED LIVER INJURY", "DIARRHOEA".
We translate everyday words with a small synonym table, then CHECK the term
really exists in FAERS. If it does not, we suggest real terms instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from dsi.connectors.faers import FaersClient
from dsi.connectors.labels import LABEL_URL, LabelClient

# Salt and form words that are not part of the active ingredient's name
SALT_WORDS = {
    "hydrochloride", "hcl", "sodium", "potassium", "calcium", "magnesium",
    "sulfate", "acetate", "maleate", "citrate", "phosphate", "besylate",
    "mesylate", "tartrate", "succinate", "fumarate", "bromide", "chloride",
    "monohydrate", "dihydrate", "anhydrous",
}


@dataclass
class DrugName:
    """Result of normalising one drug name."""
    original: str             # what the user typed
    generic: str | None       # standard active-ingredient name, or None if unknown
    matched_by: str           # "generic name", "brand name" or "not found"


def clean_ingredient(name: str) -> str:
    """'CIPROFLOXACIN HYDROCHLORIDE' -> 'ciprofloxacin' (lower case, salt words removed)."""
    words = re.split(r"\s+", name.lower().strip())
    kept = [w for w in words if w not in SALT_WORDS]
    return " ".join(kept) if kept else name.lower().strip()


class DrugNormalizer:
    """Turns any drug name (brand or generic) into its standard generic name."""

    def __init__(self, client: LabelClient | None = None):
        # Re-use the label client from DSI-3: same website, same cache idea
        self.client = client or LabelClient(cache_dir="cache/normalize")

    def _first_label(self, field: str, name: str) -> dict | None:
        body = self.client._get(LABEL_URL, {"search": f'openfda.{field}:"{name}"', "limit": 1})
        if body and body.get("results"):
            return body["results"][0]
        return None

    def to_generic(self, name: str) -> DrugName:
        """Normalise one drug name."""
        typed = name.strip()
        lookup = typed.lower()

        # 1. Is it already a generic (active ingredient) name?
        if self._first_label("generic_name", lookup):
            return DrugName(typed, clean_ingredient(lookup), "generic name")

        # 2. Is it a brand name? Then read the generic name from that label.
        label = self._first_label("brand_name", lookup)
        if label:
            generic = label.get("openfda", {}).get("generic_name", [None])[0]
            if generic:
                return DrugName(typed, clean_ingredient(generic), "brand name")

        return DrugName(typed, None, "not found")


# ---------------- Part 4b: side-effect terms -> MedDRA preferred terms ----------------

# Everyday words -> official MedDRA preferred term (PT). Small and hand-checked on purpose.
EVENT_SYNONYMS = {
    "liver damage": "DRUG-INDUCED LIVER INJURY",
    "dili": "DRUG-INDUCED LIVER INJURY",
    "dress": "DRUG REACTION WITH EOSINOPHILIA AND SYSTEMIC SYMPTOMS",
    "suicidal thoughts": "SUICIDAL IDEATION",
    "heart attack": "MYOCARDIAL INFARCTION",
    "stroke": "CEREBROVASCULAR ACCIDENT",
    "hair loss": "ALOPECIA",
    "throwing up": "VOMITING",
    "bowel obstruction": "INTESTINAL OBSTRUCTION",
    "low blood sugar": "HYPOGLYCAEMIA",
    # US spelling -> British spelling used by MedDRA
    "diarrhea": "DIARRHOEA",
    "dyspnea": "DYSPNOEA",
    "hypoglycemia": "HYPOGLYCAEMIA",
    "anemia": "ANAEMIA",
    "edema": "OEDEMA",
}


@dataclass
class EventTerm:
    """Result of normalising one side-effect term."""
    original: str               # what the user typed
    meddra_pt: str | None       # official MedDRA preferred term, or None if unknown
    matched_by: str             # "MedDRA term", "synonym table" or "not found"
    reports: int = 0            # how many FAERS reports use this term (proof it is real)
    suggestions: list[str] = field(default_factory=list)   # real terms to choose from


class EventNormalizer:
    """Turns everyday side-effect words into the MedDRA preferred term used in FAERS."""

    def __init__(self, faers: FaersClient | None = None):
        # Re-use the FAERS client from DSI-2: FAERS itself tells us which terms are real
        self.faers = faers or FaersClient()

    def suggest(self, term: str, limit: int = 5) -> list[str]:
        """Real MedDRA terms in FAERS that contain the words of `term`, most reported first."""
        words = [w for w in re.findall(r"[a-z]+", term.lower()) if len(w) >= 4]
        if not words:
            return []
        body = self.faers._get({
            "search": "patient.reaction.reactionmeddrapt:(" + " OR ".join(words) + ")",
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 100,
        })
        terms = [row["term"] for row in body.get("results", [])]
        return [t for t in terms if any(w.upper() in t for w in words)][:limit]

    def to_meddra(self, term: str) -> EventTerm:
        """Normalise one side-effect term."""
        typed = term.strip()
        key = typed.lower()
        if key in EVENT_SYNONYMS:
            pt, how = EVENT_SYNONYMS[key], "synonym table"
        else:
            pt, how = typed.upper(), "MedDRA term"

        reports = self.faers.count_reports(event=pt)
        if reports > 0:
            return EventTerm(typed, pt, how, reports)
        return EventTerm(typed, None, "not found", 0, self.suggest(typed))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "events":       # part 4b
        terms = sys.argv[2:] or ["aortic aneurysm", "suicidal thoughts", "ileus", "DRESS",
                                 "liver damage", "diarrhea", "tummy ache"]
        normalizer = EventNormalizer()
        print(f"{'typed':20} {'MedDRA preferred term':55} {'matched by':14} reports")
        for t in terms:
            r = normalizer.to_meddra(t)
            print(f"{r.original:20} {r.meddra_pt or '-':55} {r.matched_by:14} {r.reports:,}")
            if r.suggestions:
                print(f"{'':20} suggestions: {', '.join(r.suggestions)}")
    else:                                                    # part 4a
        names = sys.argv[1:] or ["Cipro", "Ozempic", "Singulair", "Keppra", "Veozah", "ciprofloxacin"]
        normalizer = DrugNormalizer()
        print(f"{'typed':18} {'standard (generic) name':28} matched by")
        for n in names:
            r = normalizer.to_generic(n)
            print(f"{r.original:18} {r.generic or '-':28} {r.matched_by}")