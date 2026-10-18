from __future__ import annotations

from datetime import date
from typing import Any

import pytest
import requests

from dsi.connectors.faers import FaersAPIError, FaersCacheError, FaersClient


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def install_response(
    monkeypatch: pytest.MonkeyPatch,
    client: FaersClient,
    response: FakeResponse,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_get(
        url: str,
        *,
        params: dict[str, Any],
        timeout: float,
    ) -> FakeResponse:
        calls.append({"url": url, "params": params, "timeout": timeout})
        return response

    monkeypatch.setattr(client._session, "get", fake_get)
    return calls


def test_count_reports_builds_drug_event_and_inclusive_cutoff_query(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FaersClient(cache_dir=tmp_path, api_key="test-key")
    calls = install_response(
        monkeypatch,
        client,
        FakeResponse(200, {"meta": {"results": {"total": 42}}}),
    )

    count = client.count_reports(
        "ciprofloxacin",
        "aortic aneurysm",
        received_before=date(2017, 12, 31),
    )

    assert count == 42
    params = calls[0]["params"]
    assert params["limit"] == 1
    assert params["api_key"] == "test-key"
    assert 'patient.drug.openfda.generic_name:"ciprofloxacin"' in params["search"]
    assert 'patient.reaction.reactionmeddrapt:"aortic aneurysm"' in params["search"]
    assert "receivedate:[20040101 TO 20171231]" in params["search"]


def test_cache_reuses_count_for_identical_query(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FaersClient(cache_dir=tmp_path)
    calls = install_response(
        monkeypatch,
        client,
        FakeResponse(200, {"meta": {"results": {"total": 12}}}),
    )

    assert client.count_reports("drug", "event") == 12
    assert client.count_reports("drug", "event") == 12
    assert len(calls) == 1


def test_different_cutoff_uses_a_different_cache_entry(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FaersClient(cache_dir=tmp_path)
    responses = iter(
        [
            FakeResponse(200, {"meta": {"results": {"total": 3}}}),
            FakeResponse(200, {"meta": {"results": {"total": 5}}}),
        ]
    )
    calls: list[dict[str, Any]] = []

    def fake_get(
        url: str,
        *,
        params: dict[str, Any],
        timeout: float,
    ) -> FakeResponse:
        calls.append(params)
        return next(responses)

    monkeypatch.setattr(client._session, "get", fake_get)

    assert client.count_reports("drug", "event", "2017-12-31") == 3
    assert client.count_reports("drug", "event", "2018-12-31") == 5
    assert len(calls) == 2


def test_not_found_response_is_a_cached_zero(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FaersClient(cache_dir=tmp_path)
    calls = install_response(
        monkeypatch,
        client,
        FakeResponse(404, {"error": {"code": "NOT_FOUND"}}),
    )

    assert client.count_reports("drug", "event") == 0
    assert client.count_reports("drug", "event") == 0
    assert len(calls) == 1


def test_other_http_errors_are_not_reported_as_zero(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FaersClient(cache_dir=tmp_path)
    install_response(
        monkeypatch,
        client,
        FakeResponse(429, {"error": {"code": "LIMIT_EXCEEDED"}}),
    )

    with pytest.raises(requests.HTTPError):
        client.count_reports("drug", "event")


def test_invalid_response_is_reported(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FaersClient(cache_dir=tmp_path)
    install_response(monkeypatch, client, FakeResponse(200, {"results": []}))

    with pytest.raises(FaersAPIError, match="meta.results.total"):
        client.count_reports("drug", "event")


def test_invalid_date_and_empty_terms_are_rejected(tmp_path: Any) -> None:
    client = FaersClient(cache_dir=tmp_path)

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        client.count_reports("drug", "event", "12/31/2017")
    with pytest.raises(ValueError, match="must not be empty"):
        client.count_reports(" ", "event")


def test_corrupt_cache_is_reported_instead_of_ignored(tmp_path: Any) -> None:
    client = FaersClient(cache_dir=tmp_path)
    cache_path = client._cache_path(
        '(patient.drug.openfda.generic_name:"drug" OR '
        'patient.drug.openfda.brand_name:"drug") AND '
        'patient.reaction.reactionmeddrapt:"event"'
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(FaersCacheError, match="Could not read"):
        client.count_reports("drug", "event")
