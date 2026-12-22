"""Normalize Deribit chain snapshots without obscuring quote provenance."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://www.deribit.com/api/v2"
SECONDS_PER_YEAR = 365.0 * 24.0 * 3600.0


@dataclass(frozen=True)
class Quote:
    instrument_name: str
    expiry_ms: int
    expiry_utc: str
    time_to_expiry_yr: float
    strike: float
    option_type: str
    bid: float
    ask: float
    mid: float
    rel_spread: float
    mark: float | None
    mark_iv: float | None
    underlying_index: str | None
    underlying_price: float | None
    interest_rate: float | None
    log_moneyness: float | None
    is_otm: bool | None
    open_interest: float | None
    volume_usd: float | None
    snapshot_utc: str

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


def get_public(method: str, **params: str) -> list[dict[str, Any]]:
    """Fetch one public Deribit JSON-RPC endpoint via HTTP GET."""
    url = f"{BASE_URL}/public/{method}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "VolatilitySurfaceLab/0.2"})
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "error" in payload:
        raise RuntimeError(f"Deribit {method}: {payload['error']}")
    result = payload.get("result")
    if not isinstance(result, list):
        raise ValueError(f"Unexpected Deribit {method} response")
    return result


def collect(currency: str = "BTC") -> dict[str, Any]:
    """Collect instrument definitions and one near-time book-summary sweep."""
    currency = currency.upper()
    if currency not in {"BTC", "ETH"}:
        raise ValueError("Only BTC and ETH are supported in this release")
    started = datetime.now(timezone.utc).isoformat()
    instruments = get_public("get_instruments", currency=currency, kind="option", expired="false")
    summaries = get_public("get_book_summary_by_currency", currency=currency, kind="option")
    finished = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": 2,
        "source": "Deribit public API",
        "currency": currency,
        "capture_started_utc": started,
        "capture_finished_utc": finished,
        "instrument_definitions": instruments,
        "book_summaries": summaries,
    }


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _positive_number(value: Any) -> float | None:
    number = _finite_number(value)
    return number if (number is not None and number > 0) else None


def _nonnegative_number(value: Any) -> float | None:
    number = _finite_number(value)
    return number if (number is not None and number >= 0) else None


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize(snapshot: dict[str, Any]) -> tuple[list[Quote], list[dict[str, str]]]:
    """Retain only valid finite two-sided live quotes; log every rejection."""
    definitions = {
        row["instrument_name"]: row
        for row in snapshot["instrument_definitions"]
        if isinstance(row, dict) and "instrument_name" in row
    }
    snap_utc_str = snapshot["capture_finished_utc"]
    snap_dt = _parse_iso_utc(snap_utc_str)

    quotes: list[Quote] = []
    rejected: list[dict[str, str]] = []
    observed: set[str] = set()

    for row in snapshot["book_summaries"]:
        name = str(row.get("instrument_name", ""))
        reason = None
        metadata = definitions.get(name)
        bid = _positive_number(row.get("bid_price"))
        ask = _positive_number(row.get("ask_price"))
        strike = _positive_number(metadata.get("strike")) if metadata else None
        expiry_ms = metadata.get("expiration_timestamp") if metadata else None

        if name in observed:
            reason = "duplicate instrument summary"
        elif metadata is None:
            reason = "missing instrument definition"
        elif bid is None or ask is None:
            reason = "missing, nonfinite, or nonpositive bid/ask"
        elif bid > ask:
            reason = "crossed bid/ask"
        elif metadata.get("option_type") not in {"call", "put"}:
            reason = "unknown option type"
        elif strike is None:
            reason = "invalid strike"
        elif isinstance(expiry_ms, bool) or not isinstance(expiry_ms, int) or expiry_ms <= 0:
            reason = "invalid expiry"
        else:
            expiry_dt = datetime.fromtimestamp(expiry_ms / 1000.0, tz=timezone.utc)
            tte = (expiry_dt - snap_dt).total_seconds() / SECONDS_PER_YEAR
            if tte <= 0:
                reason = "expired option"

        if reason:
            rejected.append({"instrument_name": name, "reason": reason})
            continue

        observed.add(name)
        assert metadata is not None and bid is not None and ask is not None
        assert strike is not None and isinstance(expiry_ms, int)

        expiry_dt = datetime.fromtimestamp(expiry_ms / 1000.0, tz=timezone.utc)
        tte = (expiry_dt - snap_dt).total_seconds() / SECONDS_PER_YEAR
        mid = 0.5 * (bid + ask)
        rel_spread = (ask - bid) / mid if mid > 0 else float("inf")

        fwd = _positive_number(row.get("underlying_price"))
        log_m = math.log(strike / fwd) if fwd is not None else None
        opt_type = metadata["option_type"]
        is_otm = ((opt_type == "put" and strike < fwd) or (opt_type == "call" and strike >= fwd)) if fwd is not None else None

        # Deribit reports mark_iv in percentage points (e.g., 62.73 = 62.73%)
        raw_mark_iv = _positive_number(row.get("mark_iv"))
        mark_iv = raw_mark_iv / 100.0 if raw_mark_iv is not None else None

        raw_uidx = row.get("underlying_index")
        uidx = str(raw_uidx) if raw_uidx is not None else None

        quotes.append(
            Quote(
                instrument_name=name,
                expiry_ms=expiry_ms,
                expiry_utc=expiry_dt.isoformat().replace("+00:00", "Z"),
                time_to_expiry_yr=tte,
                strike=strike,
                option_type=opt_type,
                bid=bid,
                ask=ask,
                mid=mid,
                rel_spread=rel_spread,
                mark=_positive_number(row.get("mark_price")),
                mark_iv=mark_iv,
                underlying_index=uidx,
                underlying_price=fwd,
                interest_rate=_finite_number(row.get("interest_rate")),
                log_moneyness=log_m,
                is_otm=is_otm,
                open_interest=_nonnegative_number(row.get("open_interest")),
                volume_usd=_nonnegative_number(row.get("volume_usd")),
                snapshot_utc=snap_utc_str,
            )
        )

    quotes.sort(key=lambda q: (q.expiry_ms, q.option_type, q.strike))
    return quotes, rejected


def save_snapshot(snapshot: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = snapshot["capture_finished_utc"].replace(":", "-").replace("+00:00", "Z")
    path = directory / f"deribit_{snapshot['currency'].lower()}_{stamp}.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return path
