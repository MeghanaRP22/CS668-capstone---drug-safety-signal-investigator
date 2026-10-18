"""Client for querying report counts from the openFDA FAERS API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

API_URL = "https://api.fda.gov/drug/event.json"
_LUCENE_SPECIAL_CHARACTERS = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


class FaersAPIError(RuntimeError):
    """Raised when openFDA returns a response the client cannot use."""


class FaersCacheError(RuntimeError):
    """Raised when a cached response cannot be read or written."""


def _quote_search_term(value: str) -> str:
    term = value.strip()
    if not term:
        raise ValueError("Drug and adverse event must not be empty.")
    escaped = _LUCENE_SPECIAL_CHARACTERS.sub(r"\\\1", term)
    return f'"{escaped}"'


def _format_cutoff(received_before: date | str | None) -> str | None:
    if received_before is None:
        return None
    if isinstance(received_before, datetime):
        received_before = received_before.date()
    if isinstance(received_before, date):
        return received_before.strftime("%Y%m%d")
    try:
        return datetime.strptime(received_before, "%Y-%m-%d").strftime("%Y%m%d")
    except ValueError as exc:
        raise ValueError("received_before must be a date in YYYY-MM-DD format.") from exc


class FaersClient:
    """Query FAERS counts for drug/event pairs, with a local JSON cache."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")
        load_dotenv()
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(__file__).resolve().parents[3] / "cache" / "openfda"
        )
        self.api_key = api_key or os.getenv("OPENFDA_API_KEY")
        self.timeout = timeout
        self._session = session or requests.Session()

    def count_reports(
        self,
        drug: str,
        adverse_event: str,
        received_before: date | str | None = None,
    ) -> int:
        """Return the number of reports matching a drug/event and optional cutoff.

        The cutoff is inclusive: reports received on the given date are included.
        """
        drug_term = _quote_search_term(drug)
        event_term = _quote_search_term(adverse_event)
        cutoff = _format_cutoff(received_before)

        search = (
            "("
            f"patient.drug.openfda.generic_name:{drug_term} OR "
            f"patient.drug.openfda.brand_name:{drug_term}"
            ") AND "
            f"patient.reaction.reactionmeddrapt:{event_term}"
        )
        if cutoff is not None:
            search += f" AND receivedate:[20040101 TO {cutoff}]"

        params: dict[str, str | int] = {"search": search, "limit": 1}
        if self.api_key:
            params["api_key"] = self.api_key

        cache_path = self._cache_path(search)
        cached_count = self._read_cache(cache_path)
        if cached_count is not None:
            return cached_count

        response = self._session.get(API_URL, params=params, timeout=self.timeout)
        if response.status_code == 404:
            payload = self._response_json(response)
            error = payload.get("error")
            if isinstance(error, dict) and error.get("code") == "NOT_FOUND":
                self._write_cache(cache_path, 0)
                return 0
        response.raise_for_status()

        payload = self._response_json(response)
        meta = payload.get("meta")
        results = meta.get("results") if isinstance(meta, dict) else None
        total = results.get("total") if isinstance(results, dict) else None
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise FaersAPIError("openFDA response is missing a valid meta.results.total.")

        self._write_cache(cache_path, total)
        return total

    def _cache_path(self, search: str) -> Path:
        cache_key = hashlib.sha256(f"{API_URL}\n{search}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{cache_key}.json"

    def _read_cache(self, cache_path: Path) -> int | None:
        if not cache_path.exists():
            return None
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FaersCacheError(f"Could not read FAERS cache file: {cache_path}") from exc
        count = cached.get("count") if isinstance(cached, dict) else None
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise FaersCacheError(f"FAERS cache file has an invalid count: {cache_path}")
        return count

    def _write_cache(self, cache_path: Path, count: int) -> None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"count": count}, sort_keys=True),
                encoding="utf-8",
            )
        except OSError as exc:
            raise FaersCacheError(f"Could not write FAERS cache file: {cache_path}") from exc

    @staticmethod
    def _response_json(response: requests.Response) -> dict[str, Any]:
        try:
            payload: Any = response.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise FaersAPIError("openFDA returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise FaersAPIError("openFDA returned an unexpected JSON response.")
        return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Count openFDA FAERS reports for a drug and adverse event."
    )
    parser.add_argument("drug", help="Drug generic or brand name")
    parser.add_argument("adverse_event", help="Adverse event / MedDRA term")
    parser.add_argument(
        "--received-before",
        help="Inclusive FDA received-date cutoff in YYYY-MM-DD format",
    )
    args = parser.parse_args()

    try:
        count = FaersClient().count_reports(
            args.drug,
            args.adverse_event,
            received_before=args.received_before,
        )
    except (
        FaersAPIError,
        FaersCacheError,
        requests.RequestException,
        ValueError,
    ) as exc:
        print(f"FAERS query failed: {exc}", file=sys.stderr)
        return 1

    print(count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
