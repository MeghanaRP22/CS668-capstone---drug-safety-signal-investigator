"""Name-blinding: hide the drug's name from the model so it cannot recall later warnings about the drug by name.

The model was trained long after 2013, so it may remember which warnings were added. Date-locking the data cannot
stop that. In a blinded run the tool server still queries openFDA, DailyMed and PubMed with the real name, but it
replaces every name of the drug (generic name and its variants, salt forms, other spellings, brand names) with a
code such as D417 in everything it returns and stores. The task text gives only the code, so the model never sees
the name. The event name is kept: knowing what an event is (for example, that DRESS is a serious skin reaction) is
general medical knowledge, not memory of a particular warning.

Some identity can still leak through details (what the drug treats, its dose, its class), so `verisignal guess`
measures how often the model can still name the drug from the blinded evidence.
"""
from __future__ import annotations

import json
import random
import re
from functools import lru_cache
from pathlib import Path

from . import http_cache, labels
from .config import OPENFDA_API_KEY

LABEL_URL = "https://api.fda.gov/drug/label.json"
MAX_BRANDS = 40

# Other names the drug goes by in labels and articles, where they do not share the reference set's spelling.
SYNONYMS = {
    "Ursodeoxycholate": ["ursodiol", "ursodeoxycholic acid", "UDCA"],
    "Mesalamine": ["mesalazine", "5-aminosalicylic acid", "5-ASA"],
    "Dalfampridine": ["fampridine", "4-aminopyridine", "4-AP"],
    "Tenofovir Disoproxil": ["TDF"],
    "Sulfamethoxazole": ["SMX", "co-trimoxazole", "cotrimoxazole", "sulfametoxazol"],
    "Trimethoprim": ["TMP", "co-trimoxazole", "cotrimoxazole", "trimetoprim"],
    "Amphetamine": ["amfetamine"],
    "Dextroamphetamine": ["dexamfetamine", "dexamphetamine"],
    "Methamphetamine": ["metamfetamine"],
    "Lisdexamfetamine": ["lisdexamphetamine"],
    "Niacin": ["nicotinic acid"],
    "Levalbuterol": ["levosalbutamol"],
}


# Over-the-counter products list plain descriptions as brand names ("Anti Dandruff", "Allergy Relief",
# "Circulation"). Hiding those would hide ordinary words, so only words that are neither English words (or their
# plurals) nor one of these product words count as brand words.
PRODUCT_WORDS = {"antifungal", "allergy", "relief", "dandruff", "shampoo", "cream", "ointment", "solution", "oral",
                 "tablet", "capsule", "extended", "release", "delayed", "childrens", "children", "adult",
                 "maximum", "strength", "pharmacy", "athlete", "foot", "jock", "itch", "treatment", "treament", "kit",
                 "inhalation", "rectal", "injection", "suspension", "hydrochloride", "sodium", "calcium", "sulfate",
                 "potassium", "magnesium", "succinate", "malate", "tosylate", "bisulfate", "fumarate", "medoxomil",
                 "multivitamin", "prenatal", "supplement", "collagen", "electrolyte", "fluoride", "dihydrochloride",
                 "hydrobromide", "mesylate", "dimesylate", "maleate", "tartrate", "acetate", "citrate", "besylate",
                 "hyclate", "monohydrate", "macrocrystal", "lyophilized", "coated", "chewable", "disintegrating",
                 "powder", "film", "orally", "topical", "transdermal", "medicated", "wipe", "salt", "drop"}
_DICT = Path("/usr/share/dict/words")
ENGLISH = {w.strip().lower() for w in _DICT.read_text().splitlines()} if _DICT.exists() else set()


def _common(word: str) -> bool:
    w = word.lower()
    forms = {w, w[:-1] if w.endswith("s") else w, w[:-2] if w.endswith(("es", "ed")) else w}
    return any(f in ENGLISH or f in PRODUCT_WORDS for f in forms)


def _words(name: str) -> list[str]:
    return re.findall(r"[A-Za-z]{4,}", name)


def code_for(run_id: str) -> str:
    """A code that carries no meaning. Seeded by the run ID, so it is fixed within a run and differs between runs."""
    return f"D{random.Random(run_id).randint(100, 999)}"


def _stem(word: str) -> str:
    """Enough of a generic name to catch its variants (pantoprazole sodium, ursodeoxycholic) but no other drug."""
    return word[:max(6, len(word) - 3)].lower()


@lru_cache(maxsize=None)
def brand_names(drug: str) -> tuple[str, ...]:
    """Brand names of products containing the drug, from FDA labels (openFDA drug label API and DailyMed, cached).
    Used only to hide names, never shown to the model, so labels published after the cut-off are fine here.

    Names that contain the drug's own name are left out (the stem match in Blinder already hides that word, and
    hiding the whole phrase would also hide a partner drug, as in "lisinopril and hydrochlorothiazide"). Words that
    name another ingredient of the same products (efavirenz in emtricitabine combinations) are never hidden.
    """
    stems = [_stem(w) for w in re.findall(r"[A-Za-z]{6,}", drug)]
    has_stem = lambda n: any(s in n.lower() for s in stems)
    names: set[str] = set()
    others: set[str] = set()
    for generic in [drug] + SYNONYMS.get(drug, []):
        for field, out in (("openfda.brand_name.exact", names), ("openfda.substance_name.exact", None)):
            status, body = http_cache.get(LABEL_URL, {"search": f'openfda.generic_name:"{generic}"',
                                                      "count": field, "limit": MAX_BRANDS},
                                          secret_params={"api_key": OPENFDA_API_KEY})
            if status != 200:
                continue
            terms = [r["term"] for r in json.loads(body).get("results", [])]
            if out is not None:
                out.update(terms)
            else:
                others.update(w.lower() for t in terms if not has_stem(t) for w in _words(t))
    # DailyMed label titles ("PROTONIX I.V. (PANTOPRAZOLE SODIUM) INJECTION ... [LABELER]"): the name before the
    # first bracket or comma. These are the labels the label tool can show, including brands no longer sold.
    status, body = http_cache.get(f"{labels.API}/spls.json", {"drug_name": drug, "pagesize": labels.MAX_SETIDS})
    if status == 200:
        names |= {re.split(r"[(\[,]", x.get("title", ""))[0].strip() for x in json.loads(body).get("data", [])}

    def own(n: str) -> list[str]:
        return [w for w in _words(n) if not _common(w) and w.lower() not in others]

    kept = {n for n in names if not has_stem(n) and own(n)}
    # Each brand word on its own too: labels say "PROTONIX" where openFDA lists only "Protonix I.V.".
    return tuple(sorted(kept | {w for n in kept for w in own(n)}))


class Blinder:
    """Replaces every name of one drug with its code, in text or in nested tool results."""

    def __init__(self, drug: str, code: str, brands: tuple[str, ...] = ()):
        self.drug, self.code = drug, code
        # Stems come from the reference name only; synonyms are matched whole ("nicotinic acid" must not hide
        # "nicotine").
        words = re.findall(r"[A-Za-z]{6,}", drug)
        phrases = sorted({drug, *SYNONYMS.get(drug, []), *brands}, key=len, reverse=True)
        # Whole phrases first (longest first), then any word containing a stem of the drug's name, so salt forms,
        # spelling variants and compounds such as "dexmethylphenidate" are hidden too.
        parts = [r"(?<![A-Za-z0-9])" + re.escape(p) + r"(?![A-Za-z0-9])" for p in phrases]
        parts += [r"[A-Za-z]*" + re.escape(_stem(w)) + r"[A-Za-z]*" for w in sorted(set(words))]
        self._rx = re.compile("|".join(parts), re.I)

    @classmethod
    def for_drug(cls, drug: str, code: str) -> "Blinder":
        return cls(drug, code, brand_names(drug))

    def text(self, s: str) -> str:
        return self._rx.sub(self.code, s)

    def obj(self, o):
        if isinstance(o, str):
            return self.text(o)
        if isinstance(o, dict):
            return {k: self.obj(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self.obj(v) for v in o]
        return o

    def names_drug(self, s: str) -> bool:
        """True if the text names the drug (any of its names)."""
        return bool(self._rx.search(s))

    def is_code(self, arg: str) -> bool:
        """True if a tool argument refers to the coded drug (for example "D417" or "Drug D417")."""
        return re.search(r"(?<![A-Za-z0-9])" + re.escape(self.code) + r"(?![A-Za-z0-9])", arg, re.I) is not None
