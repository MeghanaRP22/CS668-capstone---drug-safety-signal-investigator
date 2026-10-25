"""Tests for name normalisation, part 4a (DSI-4). Fake label data, no internet needed."""
from dsi.normalize import DrugNormalizer, clean_ingredient

# Fake openFDA label data: which names exist as generic names / brand names
GENERIC_NAMES = {"ciprofloxacin", "semaglutide"}
BRANDS = {"cipro": "CIPROFLOXACIN HYDROCHLORIDE", "ozempic": "SEMAGLUTIDE"}


class FakeClient:
    """Pretends to be LabelClient: answers searches from the two tables above."""

    def __init__(self):
        self.calls = []

    def _get(self, url, params):
        self.calls.append(params["search"])
        field, name = params["search"].split(":", 1)
        name = name.strip('"')
        if field == "openfda.generic_name" and name in GENERIC_NAMES:
            return {"results": [{"openfda": {"generic_name": [name.upper()]}}]}
        if field == "openfda.brand_name" and name in BRANDS:
            return {"results": [{"openfda": {"generic_name": [BRANDS[name]]}}]}
        return None


def test_clean_ingredient_removes_salt_words():
    assert clean_ingredient("CIPROFLOXACIN HYDROCHLORIDE") == "ciprofloxacin"
    assert clean_ingredient("Montelukast Sodium") == "montelukast"
    assert clean_ingredient("semaglutide") == "semaglutide"


def test_brand_name_becomes_generic():
    r = DrugNormalizer(FakeClient()).to_generic("Cipro")
    assert (r.generic, r.matched_by) == ("ciprofloxacin", "brand name")
    assert r.original == "Cipro"


def test_generic_name_stays_the_same():
    r = DrugNormalizer(FakeClient()).to_generic("Semaglutide")
    assert (r.generic, r.matched_by) == ("semaglutide", "generic name")


def test_generic_is_checked_before_brand():
    client = FakeClient()
    DrugNormalizer(client).to_generic("ciprofloxacin")
    assert client.calls == ['openfda.generic_name:"ciprofloxacin"']   # found at step 1, no brand search


def test_unknown_name_is_not_guessed():
    r = DrugNormalizer(FakeClient()).to_generic("madeupdrug")
    assert (r.generic, r.matched_by) == (None, "not found")


    # ---------------- Part 4b: side-effect terms -> MedDRA preferred terms ----------------
from dsi.normalize import EventNormalizer

# Fake FAERS: which MedDRA terms exist, and how many reports each has
REAL_TERMS = {"AORTIC ANEURYSM": 4_800, "SUICIDAL IDEATION": 55_000,
              "DRUG-INDUCED LIVER INJURY": 21_600, "LIVER INJURY": 9_000, "ABDOMINAL PAIN": 300_000}


class FakeFaers:
    """Pretends to be FaersClient for the two calls EventNormalizer makes."""

    def count_reports(self, drug=None, event=None, cutoff="20991231"):
        return REAL_TERMS.get(event, 0)

    def _get(self, params):
        # suggestion search: return all real terms, as FAERS count results
        return {"results": [{"term": t, "count": n} for t, n in REAL_TERMS.items()]}


def test_real_meddra_term_is_kept():
    r = EventNormalizer(FakeFaers()).to_meddra("aortic aneurysm")
    assert (r.meddra_pt, r.matched_by, r.reports) == ("AORTIC ANEURYSM", "MedDRA term", 4_800)


def test_everyday_words_use_synonym_table():
    r = EventNormalizer(FakeFaers()).to_meddra("Suicidal thoughts")
    assert (r.meddra_pt, r.matched_by) == ("SUICIDAL IDEATION", "synonym table")


def test_unknown_term_gets_suggestions_not_a_guess():
    r = EventNormalizer(FakeFaers()).to_meddra("liver problem")
    assert r.meddra_pt is None and r.matched_by == "not found"
    assert r.suggestions == ["DRUG-INDUCED LIVER INJURY", "LIVER INJURY"]


def test_no_useful_words_means_no_suggestions():
    assert EventNormalizer(FakeFaers()).suggest("an ok") == []