"""Tests for the drug-label connector, part 3a (DSI-3). Fake API answers, no internet needed."""
from dsi.connectors.labels import LabelClient

FAKE_LABEL = {
    "results": [{
        "set_id": "abc-123",
        "effective_time": "20240115",
        "version": "52",
        "boxed_warning": ["WARNING: SERIOUS ADVERSE REACTIONS INCLUDING TENDINITIS"],
        "warnings_and_cautions": ["5.9 Risk of Aortic Aneurysm and Dissection ..."],
        "adverse_reactions": ["Nausea, diarrhea, rash ..."],
    }]
}


class FakeLabelClient(LabelClient):
    """Same client, but the answer comes from FAKE_LABEL instead of the internet."""

    def __init__(self, answer, tmp_path):
        super().__init__(cache_dir=str(tmp_path))
        self.answer = answer
        self.calls = []

    def _get(self, url, params):
        self.calls.append(params)
        return self.answer


def test_label_fields_are_read(tmp_path):
    label = FakeLabelClient(FAKE_LABEL, tmp_path).current_label("Ciprofloxacin")
    assert label.drug == "ciprofloxacin"
    assert label.set_id == "abc-123"
    assert label.effective_time == "20240115"
    assert set(label.sections) == {"Boxed Warning", "Warnings and Precautions", "Adverse Reactions"}


def test_find_side_effect_any_case(tmp_path):
    label = FakeLabelClient(FAKE_LABEL, tmp_path).current_label("ciprofloxacin")
    assert label.find("aortic aneurysm") == ["Warnings and Precautions"]
    assert label.mentions("TENDINITIS")
    assert not label.mentions("hair loss")


def test_search_uses_generic_name_and_newest_first(tmp_path):
    client = FakeLabelClient(FAKE_LABEL, tmp_path)
    client.current_label("Ciprofloxacin")
    params = client.calls[0]
    assert params["search"] == 'openfda.generic_name:"ciprofloxacin"'
    assert params["sort"] == "effective_time:desc"


def test_no_label_returns_none(tmp_path):
    assert FakeLabelClient(None, tmp_path).current_label("madeupdrug") is None


def test_cache_is_used(tmp_path, monkeypatch):
    """Second identical request must come from the cache, not the internet."""
    client = LabelClient(cache_dir=str(tmp_path), pause_seconds=0)
    calls = {"n": 0}

    class FakeResponse:
        status_code = 200
        def json(self):
            return FAKE_LABEL
        def raise_for_status(self):
            pass

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        return FakeResponse()

    monkeypatch.setattr("dsi.connectors.labels.requests.get", fake_get)
    client.current_label("ciprofloxacin")
    client.current_label("ciprofloxacin")
    assert calls["n"] == 1


    # ---------------- Part 3b: label history ----------------
from dsi.connectors.labels import to_yyyymmdd

FAKE_HISTORY = {
    "metadata": {"total_pages": "1", "current_page": "1"},
    "data": {"history": [
        {"spl_version": "3", "published_date": "Jan 05, 2019"},
        {"spl_version": "1", "published_date": "Mar 10, 2016"},
        {"spl_version": "2", "published_date": "Jun 22, 2017"},
    ]},
}


def test_dailymed_date_is_converted():
    assert to_yyyymmdd("Aug 31, 2026") == "20260831"
    assert to_yyyymmdd("2017-06-22") == "20170622"


def test_history_is_sorted_oldest_first(tmp_path):
    versions = FakeLabelClient(FAKE_HISTORY, tmp_path).history("abc-123")
    assert [v.version for v in versions] == [1, 2, 3]
    assert [v.published for v in versions] == ["20160310", "20170622", "20190105"]


def test_history_unknown_label_is_empty(tmp_path):
    assert FakeLabelClient(None, tmp_path).history("no-such-id") == []



    # ---------------- Part 3c: label in force on a date ----------------
from dsi.connectors.labels import LabelVersion, xml_to_text

VERSIONS = [LabelVersion(1, "20160310"), LabelVersion(2, "20170622"), LabelVersion(3, "20190105")]


def test_version_in_force_picks_newest_before_date():
    assert LabelClient.version_in_force(VERSIONS, "20171231").version == 2
    assert LabelClient.version_in_force(VERSIONS, "20190105").version == 3


def test_version_in_force_before_first_version_is_none():
    assert LabelClient.version_in_force(VERSIONS, "20150101") is None


def test_xml_to_text_removes_tags():
    xml = "<section><title>WARNINGS</title><p>Risk of aortic&#160;aneurysm</p></section>"
    assert xml_to_text(xml) == "WARNINGS Risk of aortic aneurysm"


class TimeMachineClient(LabelClient):
    """Fake label with 3 versions: aortic aneurysm appears only from version 3 (2019)."""

    def oldest_set_id(self, drug):
        return "abc-123"

    def history(self, set_id):
        return VERSIONS

    def version_text(self, set_id, version):
        return "tendon rupture" if version < 3 else "tendon rupture. aortic aneurysm and dissection"


def test_was_on_label_time_machine(tmp_path):
    client = TimeMachineClient(cache_dir=str(tmp_path))
    before = client.was_on_label("ciprofloxacin", "aortic aneurysm", "20171231")
    after = client.was_on_label("ciprofloxacin", "aortic aneurysm", "20200101")
    assert (before.version, before.on_label) == (2, False)   # Dec 2017: not on the label yet
    assert (after.version, after.on_label) == (3, True)      # 2020: on the label


def test_was_on_label_before_label_existed(tmp_path):
    check = TimeMachineClient(cache_dir=str(tmp_path)).was_on_label("ciprofloxacin", "aortic aneurysm", "20100101")
    assert check.version is None and check.on_label is None