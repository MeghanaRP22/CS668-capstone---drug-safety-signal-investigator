"""Name normalisation, part 4a (DSI-4): drug names.

People and reports name the same medicine in different ways:
    "Cipro", "CIPRO XR", "Ciprofloxacin Hydrochloride", "ciprofloxacin"
Our FAERS and label searches need ONE standard name: the active ingredient
(generic name), e.g. "ciprofloxacin".

How: we look the name up in the openFDA label data, which lists both the
brand name and the generic name of every labelled product.
Part 4b (side-effect terms -> MedDRA preferred terms) comes next.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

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


if __name__ == "__main__":
    import sys

    names = sys.argv[1:] or ["Cipro", "Ozempic", "Singulair", "Keppra", "Veozah", "ciprofloxacin"]
    normalizer = DrugNormalizer()
    print(f"{'typed':18} {'standard (generic) name':28} matched by")
    for n in names:
        r = normalizer.to_generic(n)
        print(f"{r.original:18} {r.generic or '-':28} {r.matched_by}")