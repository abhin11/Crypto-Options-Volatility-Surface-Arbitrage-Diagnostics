"""Gatheral raw SVI implied-variance calibration & static surface diagnostics.

Note: Calibration uses soft penalties for variance-floor and butterfly density
constraints (g(k) >= 0), which reduce but do NOT mathematically guarantee
zero arbitrage violations on every expiry or extrapolated wing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from .black76 import implied_vol_black76
from .chain import Quote


@dataclass(frozen=True)
class SurfaceQuote:
    instrument_name: str
    expiry_ms: int
    expiry_utc: str
    tte: float
    forward: float
    strike: float
    option_type: str
    log_moneyness: float
    bid_btc: float
    ask_btc: float
    mid_btc: float
    rel_spread: float
    bid_iv: float | None
    ask_iv: float | None
    mid_iv: float
    mark_iv: float | None
    total_var: float

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SVISlice:
    expiry_ms: int
    expiry_utc: str
    tte: float
    forward: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    n_quotes: int
    rmse_vol_bps: float
    mae_vol_bps: float
    pct_inside_bid_ask: float
    min_g_butterfly: float
    butterfly_ok: bool

    def total_variance(self, k: np.ndarray | float) -> np.ndarray:
        k_arr = np.asarray(k, dtype=float)
        diff = k_arr - self.m
        return self.a + self.b * (self.rho * diff + np.sqrt(diff * diff + self.sigma * self.sigma))

    def implied_vol(self, k: np.ndarray | float) -> np.ndarray:
        w = np.maximum(self.total_variance(k), 1e-12)
        return np.sqrt(w / self.tte)

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalendarViolation:
    expiry_short: str
    expiry_long: str
    tte_short: float
    tte_long: float
    min_delta_w: float
    worst_k: float
    passed: bool

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def svi_total_variance(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    diff = k - m
    return a + b * (rho * diff + np.sqrt(diff * diff + sigma * sigma))


def svi_butterfly_g(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """Gatheral-Jacquier butterfly no-arbitrage function g(k).

    A slice is free of butterfly arbitrage iff g(k) >= 0 for all k.
    """
    diff = k - m
    rad = np.sqrt(diff * diff + sigma * sigma)
    w = a + b * (rho * diff + rad)
    w_safe = np.maximum(w, 1e-12)
    wp = b * (rho + diff / rad)
    wpp = b * sigma * sigma / (rad ** 3)
    term1 = (1.0 - (k * wp) / (2.0 * w_safe)) ** 2
    term2 = (wp * wp / 4.0) * (1.0 / w_safe + 0.25)
    return term1 - term2 + 0.5 * wpp


def extract_otm_surface_quotes(
    quotes: list[Quote],
    max_rel_spread: float = 0.25,
    max_abs_k: float = 1.25,
    min_tte_days: float = 0.5,
) -> list[SurfaceQuote]:
    """Select liquid OTM quotes and invert them to Black-76 implied volatilities."""
    out: list[SurfaceQuote] = []
    min_tte = min_tte_days / 365.0

    for q in quotes:
        if q.underlying_price is None or q.log_moneyness is None or q.is_otm is None:
            continue
        if not q.is_otm:
            continue
        if q.time_to_expiry_yr < min_tte:
            continue
        if q.rel_spread > max_rel_spread:
            continue
        if abs(q.log_moneyness) > max_abs_k:
            continue

        fwd = q.underlying_price
        mid_iv = implied_vol_black76(q.mid * fwd, fwd, q.strike, q.time_to_expiry_yr, q.option_type)
        if mid_iv is None or not math.isfinite(mid_iv):
            continue
        bid_iv = implied_vol_black76(q.bid * fwd, fwd, q.strike, q.time_to_expiry_yr, q.option_type)
        ask_iv = implied_vol_black76(q.ask * fwd, fwd, q.strike, q.time_to_expiry_yr, q.option_type)

        out.append(
            SurfaceQuote(
                instrument_name=q.instrument_name,
                expiry_ms=q.expiry_ms,
                expiry_utc=q.expiry_utc,
                tte=q.time_to_expiry_yr,
                forward=fwd,
                strike=q.strike,
                option_type=q.option_type,
                log_moneyness=q.log_moneyness,
                bid_btc=q.bid,
                ask_btc=q.ask,
                mid_btc=q.mid,
                rel_spread=q.rel_spread,
                bid_iv=bid_iv,
                ask_iv=ask_iv,
                mid_iv=mid_iv,
                mark_iv=q.mark_iv,
                total_var=mid_iv * mid_iv * q.time_to_expiry_yr,
            )
        )
    out.sort(key=lambda x: (x.expiry_ms, x.log_moneyness))
    return out


def fit_svi_slice(
    slice_quotes: list[SurfaceQuote],
    g_grid: np.ndarray | None = None,
    butterfly_penalty: float = 10.0,
) -> SVISlice:
    """Calibrate raw Gatheral SVI to one expiry's OTM total-variance smile."""
    if len(slice_quotes) < 5:
        raise ValueError(f"Need >= 5 OTM quotes to fit SVI; got {len(slice_quotes)}")

    k = np.array([q.log_moneyness for q in slice_quotes], dtype=float)
    w_obs = np.array([q.total_var for q in slice_quotes], dtype=float)
    iv_obs = np.array([q.mid_iv for q in slice_quotes], dtype=float)
    tte = slice_quotes[0].tte
    fwd = float(np.median([q.forward for q in slice_quotes]))
    expiry_ms = slice_quotes[0].expiry_ms
    expiry_utc = slice_quotes[0].expiry_utc

    # Weight tighter quotes more strongly (inverse variance spread)
    weights = np.array(
        [1.0 / max(q.rel_spread, 0.02) for q in slice_quotes],
        dtype=float,
    )
    weights = weights / np.mean(weights)

    if g_grid is None:
        g_grid = np.linspace(-1.5, 1.5, 201)

    w_min = float(np.min(w_obs))
    w_span = max(float(np.max(w_obs) - w_min), 1e-4)

    lower = np.array([-2.0, 1e-6, -0.995, -2.0, 1e-3])
    upper = np.array([2.0, 5.0, 0.995, 2.0, 3.0])

    starts = [
        [0.5 * w_min, w_span, -0.25, 0.0, 0.15],
        [0.8 * w_min, 0.5 * w_span, 0.0, 0.0, 0.25],
        [0.2 * w_min, 1.5 * w_span, -0.5, 0.05, 0.10],
        [0.5 * w_min, w_span, 0.25, -0.05, 0.20],
    ]

    def residuals(params: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = params
        w_fit = svi_total_variance(k, a, b, rho, m, sigma)
        data_res = weights * (w_fit - w_obs)
        # Soft penalty for negative variance floor and butterfly violations
        floor_viol = max(0.0, -(a + b * sigma * math.sqrt(max(1.0 - rho * rho, 1e-12))))
        g_vals = svi_butterfly_g(g_grid, a, b, rho, m, sigma)
        bfly_viol = np.maximum(0.0, -g_vals)
        return np.concatenate([
            data_res,
            np.array([50.0 * floor_viol]),
            butterfly_penalty * bfly_viol,
        ])

    best_res = None
    for x0 in starts:
        x0_clipped = np.clip(np.array(x0, dtype=float), lower + 1e-6, upper - 1e-6)
        res = least_squares(
            residuals, x0_clipped, bounds=(lower, upper), method="trf", max_nfev=1500
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    a, b, rho, m, sigma = [float(v) for v in best_res.x]

    w_fit = np.maximum(svi_total_variance(k, a, b, rho, m, sigma), 1e-12)
    iv_fit = np.sqrt(w_fit / tte)
    vol_err_bps = (iv_fit - iv_obs) * 10000.0
    rmse_bps = float(np.sqrt(np.mean(vol_err_bps ** 2)))
    mae_bps = float(np.mean(np.abs(vol_err_bps)))

    inside = 0
    comparable = 0
    for q, iv_f in zip(slice_quotes, iv_fit):
        if q.bid_iv is not None and q.ask_iv is not None:
            comparable += 1
            if q.bid_iv - 1e-5 <= iv_f <= q.ask_iv + 1e-5:
                inside += 1
    pct_inside = (100.0 * inside / comparable) if comparable > 0 else float("nan")

    min_g = float(np.min(svi_butterfly_g(g_grid, a, b, rho, m, sigma)))
    return SVISlice(
        expiry_ms=expiry_ms,
        expiry_utc=expiry_utc,
        tte=tte,
        forward=fwd,
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=sigma,
        n_quotes=len(slice_quotes),
        rmse_vol_bps=round(rmse_bps, 2),
        mae_vol_bps=round(mae_bps, 2),
        pct_inside_bid_ask=round(pct_inside, 1),
        min_g_butterfly=round(min_g, 5),
        butterfly_ok=bool(min_g >= -1e-6),
    )


def calibrate_surface(
    quotes: list[Quote],
    min_quotes_per_expiry: int = 6,
    max_rel_spread: float = 0.25,
    max_abs_k: float = 1.25,
) -> tuple[list[SVISlice], list[SurfaceQuote], list[CalendarViolation]]:
    """Extract liquid OTM quotes, fit SVI per expiry, and check calendar arbitrage."""
    otm_quotes = extract_otm_surface_quotes(
        quotes, max_rel_spread=max_rel_spread, max_abs_k=max_abs_k
    )
    by_expiry: dict[int, list[SurfaceQuote]] = defaultdict(list)
    for q in otm_quotes:
        by_expiry[q.expiry_ms].append(q)

    slices: list[SVISlice] = []
    used_quotes: list[SurfaceQuote] = []
    for expiry_ms in sorted(by_expiry):
        grp = by_expiry[expiry_ms]
        if len(grp) < min_quotes_per_expiry:
            continue
        slices.append(fit_svi_slice(grp))
        used_quotes.extend(grp)

    cal_checks = check_calendar_arbitrage(slices)
    return slices, used_quotes, cal_checks


def check_calendar_arbitrage(
    slices: list[SVISlice],
    k_grid: np.ndarray | None = None,
) -> list[CalendarViolation]:
    """Check total implied variance w(k, T) is non-decreasing across expiries."""
    if k_grid is None:
        k_grid = np.linspace(-0.6, 0.6, 121)

    ordered = sorted(slices, key=lambda s: s.tte)
    violations: list[CalendarViolation] = []
    for s1, s2 in zip(ordered, ordered[1:]):
        dw = s2.total_variance(k_grid) - s1.total_variance(k_grid)
        min_idx = int(np.argmin(dw))
        min_dw = float(dw[min_idx])
        violations.append(
            CalendarViolation(
                expiry_short=s1.expiry_utc[:10],
                expiry_long=s2.expiry_utc[:10],
                tte_short=round(s1.tte, 4),
                tte_long=round(s2.tte, 4),
                min_delta_w=round(min_dw, 6),
                worst_k=round(float(k_grid[min_idx]), 3),
                passed=bool(min_dw >= -1e-6),
            )
        )
    return violations
