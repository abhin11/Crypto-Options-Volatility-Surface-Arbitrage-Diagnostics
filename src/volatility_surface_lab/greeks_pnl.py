"""Modeled delta-hedged Greek P&L decomposition (2nd-order Taylor expansion).

Note: When applied to a single snapshot (`straddle_scenario_grid`), outputs
are modeled Black-76 repricing scenarios holding IV fixed — NOT observed
daily trading P&L attribution, and excluding financing, spreads, and fees.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .black76 import black76_greeks_usd, black76_price_usd


@dataclass(frozen=True)
class GreekAttribution:
    spot_shock_pct: float
    vol_shock_pts: float
    dt_days: float
    total_pnl: float
    delta_pnl: float
    gamma_pnl: float
    theta_pnl: float
    vega_pnl: float
    residual_pnl: float

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def attribute_hedged_pnl(
    forward_t0: float,
    forward_t1: float,
    strike: float,
    tte_t0: float,
    dt_days: float,
    sigma_t0: float,
    sigma_t1: float,
    option_type: str,
    position: float = 1.0,
) -> GreekAttribution:
    """Decompose delta-hedged Black-76 option P&L over [t0, t0 + dt_days].

    `position = -1.0` represents a short option (e.g., short-vol market maker)
    hedged at t0 with `-position * delta_t0` futures contracts.
    """
    dt_yr = dt_days / 365.0
    tte_t1 = max(tte_t0 - dt_yr, 0.0)

    g = black76_greeks_usd(forward_t0, strike, tte_t0, sigma_t0, option_type)
    v0 = g.price_usd
    v1 = black76_price_usd(forward_t1, strike, tte_t1, sigma_t1, option_type)

    dF = forward_t1 - forward_t0
    dSigma = sigma_t1 - sigma_t0

    # Exact delta-hedged P&L = option P&L + hedge P&L
    option_pnl = position * (v1 - v0)
    hedge_pnl = -position * g.delta * dF
    total_pnl = option_pnl + hedge_pnl

    # Taylor components (delta nets to 0 because hedge offsets it at t0)
    delta_pnl = 0.0
    gamma_pnl = 0.5 * position * g.gamma * (dF ** 2)
    theta_pnl = position * g.theta * dt_yr
    vega_pnl = position * g.vega * dSigma
    residual = total_pnl - (delta_pnl + gamma_pnl + theta_pnl + vega_pnl)

    return GreekAttribution(
        spot_shock_pct=round(100.0 * (dF / forward_t0), 2),
        vol_shock_pts=round(100.0 * dSigma, 2),
        dt_days=round(dt_days, 2),
        total_pnl=round(total_pnl, 2),
        delta_pnl=round(delta_pnl, 2),
        gamma_pnl=round(gamma_pnl, 2),
        theta_pnl=round(theta_pnl, 2),
        vega_pnl=round(vega_pnl, 2),
        residual_pnl=round(residual, 2),
    )


def straddle_scenario_grid(
    forward: float,
    strike: float,
    tte: float,
    sigma: float,
    dt_days: float = 1.0,
    position: float = -1.0,
    spot_shocks_pct: list[float] | None = None,
    vol_shock_pts: float = 0.0,
) -> list[GreekAttribution]:
    """Scenario stress-test for a delta-hedged ATM straddle (short by default)."""
    if spot_shocks_pct is None:
        spot_shocks_pct = [-10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0]

    sigma_t1 = max(sigma + vol_shock_pts / 100.0, 1e-4)
    results: list[GreekAttribution] = []
    for sp in spot_shocks_pct:
        f1 = forward * (1.0 + sp / 100.0)
        c = attribute_hedged_pnl(forward, f1, strike, tte, dt_days, sigma, sigma_t1, "call", position=position)
        p = attribute_hedged_pnl(forward, f1, strike, tte, dt_days, sigma, sigma_t1, "put", position=position)
        results.append(
            GreekAttribution(
                spot_shock_pct=sp,
                vol_shock_pts=vol_shock_pts,
                dt_days=dt_days,
                total_pnl=round(c.total_pnl + p.total_pnl, 2),
                delta_pnl=round(c.delta_pnl + p.delta_pnl, 2),
                gamma_pnl=round(c.gamma_pnl + p.gamma_pnl, 2),
                theta_pnl=round(c.theta_pnl + p.theta_pnl, 2),
                vega_pnl=round(c.vega_pnl + p.vega_pnl, 2),
                residual_pnl=round(c.residual_pnl + p.residual_pnl, 2),
            )
        )
    return results
