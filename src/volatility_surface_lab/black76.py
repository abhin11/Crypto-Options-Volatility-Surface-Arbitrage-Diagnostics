"""Black-76 pricing, analytical Greeks, and implied volatility inversion.

Deribit inverse options settle in the underlying coin (BTC/ETH) with
futures-style margining (r = 0 convention). Under Black-76:
    C_usd = F * N(d1) - K * N(d2)
    P_usd = K * N(-d2) - F * N(-d1)
    C_btc = C_usd / F,   P_btc = P_usd / F
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class Greeks:
    price_usd: float
    delta: float          # dV_usd / dF (forward delta)
    gamma: float          # d^2 V_usd / dF^2
    vega: float           # dV_usd / d(sigma)  (per 1.00 = 100 vol pts)
    theta: float          # dV_usd / dt        (per calendar year; < 0 for long)
    vanna: float          # d^2 V_usd / (dF dsigma)
    volga: float          # d^2 V_usd / dsigma^2


def black76_price_usd(
    forward: float,
    strike: float,
    tte: float,
    sigma: float,
    option_type: str,
    discount: float = 1.0,
) -> float:
    """Black-76 option price in USD (or quote currency)."""
    if forward <= 0 or strike <= 0:
        raise ValueError("forward and strike must be positive")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if tte <= 0 or sigma <= 0:
        intrinsic = max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
        return discount * intrinsic

    sqrt_t = math.sqrt(tte)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * tte) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if option_type == "call":
        return discount * (forward * float(norm.cdf(d1)) - strike * float(norm.cdf(d2)))
    return discount * (strike * float(norm.cdf(-d2)) - forward * float(norm.cdf(-d1)))


def black76_price_coin(
    forward: float,
    strike: float,
    tte: float,
    sigma: float,
    option_type: str,
    discount: float = 1.0,
) -> float:
    """Deribit inverse option price in underlying coin units (C_usd / F)."""
    return black76_price_usd(forward, strike, tte, sigma, option_type, discount=discount) / forward


def black76_greeks_usd(
    forward: float,
    strike: float,
    tte: float,
    sigma: float,
    option_type: str,
    discount: float = 1.0,
) -> Greeks:
    """Exact analytical Black-76 Greeks in USD (with default r=0 -> discount=1)."""
    if forward <= 0 or strike <= 0 or tte <= 0 or sigma <= 0:
        raise ValueError("forward, strike, tte, and sigma must all be positive")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    sqrt_t = math.sqrt(tte)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * tte) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = float(norm.pdf(d1))

    price = black76_price_usd(forward, strike, tte, sigma, option_type, discount=discount)
    delta = discount * (float(norm.cdf(d1)) if option_type == "call" else float(norm.cdf(d1)) - 1.0)
    gamma = discount * pdf_d1 / (forward * vol_sqrt_t)
    vega = discount * forward * pdf_d1 * sqrt_t
    theta = -discount * (forward * pdf_d1 * sigma) / (2.0 * sqrt_t)
    vanna = -discount * pdf_d1 * d2 / sigma
    volga = vega * (d1 * d2) / sigma

    return Greeks(
        price_usd=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        vanna=vanna,
        volga=volga,
    )


def implied_vol_black76(
    price_usd: float,
    forward: float,
    strike: float,
    tte: float,
    option_type: str,
    discount: float = 1.0,
    vol_low: float = 1e-4,
    vol_high: float = 5.0,
) -> float | None:
    """Invert a USD Black-76 option price to implied volatility via Brent's method.

    Returns None if the price lies outside strict no-arbitrage bounds.
    """
    if forward <= 0 or strike <= 0 or tte <= 0 or price_usd <= 0:
        return None
    intrinsic = discount * (
        max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
    )
    upper = discount * (forward if option_type == "call" else strike)
    if price_usd <= intrinsic + 1e-12 or price_usd >= upper - 1e-12:
        return None

    def obj(sigma: float) -> float:
        return black76_price_usd(forward, strike, tte, sigma, option_type, discount=discount) - price_usd

    f_lo = obj(vol_low)
    f_hi = obj(vol_high)
    if f_lo > 0 or f_hi < 0:
        return None
    return float(brentq(obj, vol_low, vol_high, xtol=1e-10, maxiter=200))
