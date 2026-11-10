"""Tests for the PubMed connector (DSI-8). Fake answers, no internet."""
import json

import pytest

from dsi.connectors.literature import ESEARCH_URL, PubMedClient

FAKE_XML = """<PubmedArticleSet>
  <PubmedArticle><MedlineCitation>
    <PMID>111</PMID>
    <Article>
      <Journal><JournalIssue><PubDate><Year>2015</Year></PubDate></JournalIssue><Title>BMJ Open</Title></Journal>
      <ArticleTitle>Fluoroquinolones and <i>aortic</i> aneurysm</ArticleTitle>
      <Abstract><AbstractText Label="BACKGROUND">Background text.</AbstractText>
                <AbstractText Label="RESULTS">Higher risk.</AbstractText></Abstract>
    </Article>
  </MedlineCitation></PubmedArticle>
  <PubmedArticle><MedlineCitation>
    <PMID>222</PMID>
    <Article>
      <Journal><JournalIssue><PubDate><MedlineDate>2016 Jan-Feb</MedlineDate></PubDate></JournalIssue><Title>JAMA</Title></Journal>
      <ArticleTitle>No abstract paper</ArticleTitle>
    </Article>
  </MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


class FakePubMed(PubMedClient):
    def __init__(self, tmp_path):
        super().__init__(cache_dir=str(tmp_path), pause_seconds=0)
        self.calls = []

    def _get(self, url, params):
        self.calls.append((url, params))
        if url == ESEARCH_URL:
            return json.dumps({"esearchresult": {"count": "37", "idlist": ["111", "222"]}})
        return FAKE_XML


def test_query_joins_event_terms_with_or():
    q = PubMedClient.build_query("Pantoprazole", ["Taste disorder", "DYSGEUSIA", "dysgeusia"])
    assert q == '"pantoprazole"[tiab] AND ("taste disorder"[tiab] OR "dysgeusia"[tiab])'


def test_search_never_looks_after_as_of_date(tmp_path):
    client = FakePubMed(tmp_path)
    total, pmids = client.search("ciprofloxacin", ["aortic aneurysm"], "20171231")
    params = client.calls[0][1]
    assert params["maxdate"] == "2017/12/31" and params["datetype"] == "edat"
    assert total == 37 and pmids == ["111", "222"]


def test_fetch_reads_title_abstract_year(tmp_path):
    a, b = FakePubMed(tmp_path).fetch(["111", "222"])
    assert a.pmid == "111" and a.title == "Fluoroquinolones and aortic aneurysm"
    assert a.abstract == "Background text. Higher risk." and a.year == "2015" and a.journal == "BMJ Open"
    assert b.abstract == "" and b.year == "2016"
    assert a.evidence_id == "PMID:111"


def test_evidence_bundle(tmp_path):
    out = FakePubMed(tmp_path).evidence("ciprofloxacin", ["aortic aneurysm"], "20171231")
    assert out["total_found"] == 37 and out["as_of"] == "20171231"
    assert [x["evidence_id"] for x in out["articles"]] == ["PMID:111", "PMID:222"]


def test_empty_terms_rejected():
    with pytest.raises(ValueError):
        PubMedClient.build_query("x", ["", "  "])
