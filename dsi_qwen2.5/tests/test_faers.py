"""Tests for the FAERS connector (DSI-2). They use fake API answers, so no internet is needed."""
import requests

from dsi.connectors.faers import FaersClient


class FakeFaersClient(FaersClient):
    """Same client, but answers come from a dictionary instead of the internet."""

    def __init__(self, totals, tmp_path):
        super().__init__(cache_dir=str(tmp_path))
        self.totals = totals
        self.calls = []

    def _get(self, params):
        self.calls.append(params)
        search = params["search"]
        has_drug = "generic_name" in search
        has_event = "reactionmeddrapt" in search
        if "count" in params:
            return {"results": [{"term": "NAUSEA", "count": 50}, {"term": "AORTIC ANEURYSM", "count": 60}]}
        return {"meta": {"results": {"total": self.totals[(has_drug, has_event)]}}}


def test_two_by_two_arithmetic(tmp_path):
    # Same example numbers used in the proposal
    totals = {(True, True): 60, (True, False): 10_000, (False, True): 12_060, (False, False): 12_010_000}
    client = FakeFaersClient(totals, tmp_path)
    t = client.two_by_two("ciprofloxacin", "aortic aneurysm", "20171231")
    assert (t.a, t.b, t.c, t.d) == (60, 9_940, 12_000, 11_988_000)
    assert t.total == 12_010_000


def test_cutoff_date_is_in_every_query(tmp_path):
    totals = {(True, True): 1, (True, False): 2, (False, True): 3, (False, False): 10}
    client = FakeFaersClient(totals, tmp_path)
    client.two_by_two("ciprofloxacin", "aortic aneurysm", "20171231")
    assert len(client.calls) == 4
    assert all("receivedate:[20040101 TO 20171231]" in c["search"] for c in client.calls)


def test_search_string():
    s = FaersClient._search("Ciprofloxacin", "aortic aneurysm", "20171231")
    assert 'patient.drug.openfda.generic_name:"ciprofloxacin"' in s
    assert 'patient.reaction.reactionmeddrapt.exact:"AORTIC ANEURYSM"' in s


def test_top_events(tmp_path):
    client = FakeFaersClient({}, tmp_path)
    events = client.top_events("ciprofloxacin", "20171231", limit=10)
    assert events[1] == ("AORTIC ANEURYSM", 60)


def test_cache_is_used(tmp_path, monkeypatch):
    """Second identical request must come from the cache, not the internet."""
    client = FaersClient(cache_dir=str(tmp_path), pause_seconds=0)
    calls = {"n": 0}

    class FakeResponse:
        status_code = 200
        def json(self):
            return {"meta": {"results": {"total": 42}}}
        def raise_for_status(self):
            pass

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        return FakeResponse()

    monkeypatch.setattr("dsi.connectors.faers.requests.get", fake_get)
    assert client.count_reports("ciprofloxacin", cutoff="20171231") == 42
    assert client.count_reports("ciprofloxacin", cutoff="20171231") == 42
    assert calls["n"] == 1


def test_no_match_returns_zero(tmp_path, monkeypatch):
    """openFDA answers 404 when nothing matches; we should get 0, not an error."""
    client = FaersClient(cache_dir=str(tmp_path), pause_seconds=0)

    class NotFound:
        status_code = 404

    monkeypatch.setattr("dsi.connectors.faers.requests.get", lambda *a, **k: NotFound())
    assert client.count_reports("madeupdrug", "made up event", "20171231") == 0


def test_list_of_terms_becomes_or_query():
    s = FaersClient._search("pantoprazole", ["Taste disorder", "dysgeusia", "DYSGEUSIA"], "20121130")
    assert ('(patient.reaction.reactionmeddrapt.exact:"TASTE DISORDER" OR '
            'patient.reaction.reactionmeddrapt.exact:"DYSGEUSIA")') in s
    assert s.startswith("receivedate:[20040101 TO 20121130] AND ")


def test_single_term_list_same_as_string():
    assert FaersClient._search("x", ["nausea"], "20121231") == FaersClient._search("x", "nausea", "20121231")


def test_two_by_two_with_term_list(tmp_path):
    totals = {(True, True): 60, (True, False): 10_000, (False, True): 12_060, (False, False): 12_010_000}
    client = FakeFaersClient(totals, tmp_path)
    t = client.two_by_two("drug a", ["HEPATITIS", "JAUNDICE"], "20121231")
    assert t.a == 60 and t.event == "HEPATITIS; JAUNDICE"
    assert all(" OR " in c["search"] for c in client.calls if "reactionmeddrapt" in c["search"])


def test_timeout_is_retried(tmp_path, monkeypatch):
    """A slow answer from openFDA should be tried again, not crash the whole run."""
    client = FaersClient(cache_dir=str(tmp_path), pause_seconds=0)
    monkeypatch.setattr("dsi.connectors.faers.time.sleep", lambda s: None)
    attempts = {"n": 0}

    class Ok:
        status_code = 200
        def json(self):
            return {"meta": {"results": {"total": 7}}}
        def raise_for_status(self):
            pass

    def flaky_get(*args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise requests.exceptions.ReadTimeout("slow")
        return Ok()

    monkeypatch.setattr("dsi.connectors.faers.requests.get", flaky_get)
    assert client.count_reports("ciprofloxacin", cutoff="20171231") == 7
    assert attempts["n"] == 3
