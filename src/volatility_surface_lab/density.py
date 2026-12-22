"""Breeden-Litzenberger risk-neutral probability density from calibrated SVI."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .black76 import black76_price_usd
from .svi import SVISlice


@dataclass(frozen=True)
class DensitySummary:
    expiry_utc: str
    tte_days: float
    forward: float
    atm_iv: float
    integral: float
    mean_usd: float
    std_usd: float
    skewness_rnd: float
    excess_kurtosis_rnd: float
    prob_down_20pct_rnd: float
    prob_down_20pct_bs: float
    prob_up_20pct_rnd: float
    prob_up_20pct_bs: float

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def compute_rnd(
    svi_slice: SVISlice,
    n_points: int = 601,
    k_min: float = -1.2,
    k_max: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DensitySummary]:
    """Extract truncated USD risk-neutral density f_Q(K) = d^2 C_usd / dK^2 (r = 0).

    Note: Moments and ±20% tail probabilities are diagnostic estimates computed
    after clipping tiny numerical negatives and renormalizing over the finite
    strike grid [F*exp(k_min), F*exp(k_max)]. Verify slice butterfly status,
    raw integral, and mean vs. forward before treating as a validated density.

    Returns
    -------
    strikes     : 1D array of USD strikes (interior points)
    rnd_pdf     : Breeden-Litzenberger density from calibrated SVI
    bs_pdf      : Flat-vol Black-76 lognormal benchmark density (at ATM IV)
    summary     : Integral, mean, skew, kurtosis, and ±20% tail probabilities
    """
    fwd = svi_slice.forward
    tte = svi_slice.tte
    atm_iv = float(svi_slice.implied_vol(0.0))

    # Uniform strike grid for accurate central finite differences
    s_lo = fwd * np.exp(k_min)
    s_hi = fwd * np.exp(k_max)
    grid = np.linspace(s_lo, s_hi, n_points)
    dk = float(grid[1] - grid[0])

    k_log = np.log(grid / fwd)
    ivs = svi_slice.implied_vol(k_log)

    call_svi = np.array(
        [black76_price_usd(fwd, float(K), tte, float(sig), "call") for K, sig in zip(grid, ivs)],
        dtype=float,
    )
    call_bs = np.array(
        [black76_price_usd(fwd, float(K), tte, atm_iv, "call") for K in grid],
        dtype=float,
    )

    rnd_raw = (call_svi[2:] - 2.0 * call_svi[1:-1] + call_svi[:-2]) / (dk * dk)
    bs_pdf = np.maximum((call_bs[2:] - 2.0 * call_bs[1:-1] + call_bs[:-2]) / (dk * dk), 0.0)
    strikes = grid[1:-1]

    # Clip tiny numerical negatives only for moment calculation (report raw integral too)
    rnd_pos = np.maximum(rnd_raw, 0.0)
    integral = float(np.trapezoid(rnd_pos, strikes))
    norm_pdf = rnd_pos / integral if integral > 0 else rnd_pos

    mean = float(np.trapezoid(strikes * norm_pdf, strikes))
    var = float(np.trapezoid(((strikes - mean) ** 2) * norm_pdf, strikes))
    std = float(np.sqrt(max(var, 1e-12)))
    skew = float(np.trapezoid((((strikes - mean) / std) ** 3) * norm_pdf, strikes))
    ex_kurt = float(np.trapezoid((((strikes - mean) / std) ** 4) * norm_pdf, strikes)) - 3.0

    bs_int = float(np.trapezoid(bs_pdf, strikes))
    bs_norm = bs_pdf / bs_int if bs_int > 0 else bs_pdf

    down_mask = strikes <= 0.8 * fwd
    up_mask = strikes >= 1.2 * fwd
    p_dn_rnd = float(np.trapezoid(norm_pdf[down_mask], strikes[down_mask]))
    p_dn_bs = float(np.trapezoid(bs_norm[down_mask], strikes[down_mask]))
    p_up_rnd = float(np.trapezoid(norm_pdf[up_mask], strikes[up_mask]))
    p_up_bs = float(np.trapezoid(bs_norm[up_mask], strikes[up_mask]))

    summary = DensitySummary(
        expiry_utc=svi_slice.expiry_utc[:10],
        tte_days=round(tte * 365.0, 1),
        forward=round(fwd, 2),
        atm_iv=round(atm_iv, 4),
        integral=round(integral, 4),
        mean_usd=round(mean, 2),
        std_usd=round(std, 2),
        skewness_rnd=round(skew, 3),
        excess_kurtosis_rnd=round(ex_kurt, 3),
        prob_down_20pct_rnd=round(p_dn_rnd * 100.0, 2),
        prob_down_20pct_bs=round(p_dn_bs * 100.0, 2),
        prob_up_20pct_rnd=round(p_up_rnd * 100.0, 2),
        prob_up_20pct_bs=round(p_up_bs * 100.0, 2),
    )
    return strikes, rnd_raw, bs_pdf, summary
