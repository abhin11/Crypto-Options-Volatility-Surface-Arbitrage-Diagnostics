"""Quote-aware static no-arbitrage checks for European coin-settled options."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from .chain import Quote

EPS = 1e-10


@dataclass(frozen=True)
class Finding:
    expiry_ms: int
    option_type: str
    check: str
    strikes: str
    midpoint_gap: float
    executable_credit: float
    status: str

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def _finding(
    expiry: int,
    kind: str,
    check: str,
    strikes: str,
    gap: float,
    credit: float,
) -> Finding:
    return Finding(
        expiry_ms=expiry,
        option_type=kind,
        check=check,
        strikes=strikes,
        midpoint_gap=gap,
        executable_credit=credit,
        status="executable" if credit > EPS else "midpoint_only" if gap > EPS else "pass",
    )


def check_chain(quotes: list[Quote]) -> list[Finding]:
    """Check vertical monotonicity, call spread upper bound, and butterfly convexity.

    All premiums remain in underlying coin units (BTC/ETH).
    Note: for inverse coin-settled calls, max_{S_T >= K_R} (K_R - K_L)/S_T
    equals 1 - K_L/K_R, giving a tight upper bound on C(K_L) - C(K_R).
    """
    groups: dict[tuple[int, str], list[Quote]] = defaultdict(list)
    for quote in quotes:
        groups[(quote.expiry_ms, quote.option_type)].append(quote)

    findings: list[Finding] = []
    for (expiry, kind), raw in sorted(groups.items()):
        chain = sorted(raw, key=lambda q: q.strike)

        for left, right in zip(chain, chain[1:]):
            if left.strike == right.strike:
                continue
            label = f"{left.strike:g}|{right.strike:g}"
            if kind == "call":
                # Lower bound: C(K_L) >= C(K_R)
                gap = right.mid - left.mid
                credit = right.bid - left.ask
                findings.append(_finding(expiry, kind, "vertical_monotonicity", label, gap, credit))

                # Upper bound in coin units: C(K_L) - C(K_R) <= 1 - K_L / K_R
                max_spread = 1.0 - (left.strike / right.strike)
                up_gap = (left.mid - right.mid) - max_spread
                up_credit = (left.bid - right.ask) - max_spread
                findings.append(_finding(expiry, kind, "vertical_upper_bound", label, up_gap, up_credit))
            else:
                # Lower bound: P(K_R) >= P(K_L)
                gap = left.mid - right.mid
                credit = left.bid - right.ask
                findings.append(_finding(expiry, kind, "vertical_monotonicity", label, gap, credit))

        for left, middle, right in zip(chain, chain[1:], chain[2:]):
            width = right.strike - left.strike
            if width <= 0:
                continue
            weight_left = (right.strike - middle.strike) / width
            weight_right = (middle.strike - left.strike) / width
            label = f"{left.strike:g}|{middle.strike:g}|{right.strike:g}"
            gap = middle.mid - weight_left * left.mid - weight_right * right.mid
            credit = middle.bid - weight_left * left.ask - weight_right * right.ask
            findings.append(_finding(expiry, kind, "butterfly_convexity", label, gap, credit))

    return findings


def check_put_call_parity(quotes: list[Quote]) -> list[Finding]:
    """Check Deribit inverse Black-76 put-call parity per matched (expiry, strike).

    Under Deribit's futures-style margining (r = 0), coin-denominated parity is:
        C_btc - P_btc = 1 - K / F_T
    where F_T is the matched expiry forward (`underlying_price`).

    Note: `executable_credit` checks option bid/ask spreads against the reported
    forward F_T; it does NOT include a separate futures bid/ask spread or fees.
    """
    calls: dict[tuple[int, float], Quote] = {}
    puts: dict[tuple[int, float], Quote] = {}
    for q in quotes:
        key = (q.expiry_ms, q.strike)
        if q.option_type == "call":
            calls[key] = q
        else:
            puts[key] = q

    findings: list[Finding] = []
    for key in sorted(set(calls) & set(puts)):
        c = calls[key]
        p = puts[key]
        fwd = c.underlying_price if c.underlying_price is not None else p.underlying_price
        if fwd is None or fwd <= 0:
            continue
        parity_rhs = 1.0 - (c.strike / fwd)
        mid_residual = abs((c.mid - p.mid) - parity_rhs)

        # Conversion (short C, long P) vs Reversal (long C, short P)
        credit_short_c = (c.bid - p.ask) - parity_rhs
        credit_long_c = parity_rhs - (c.ask - p.bid)
        best_credit = max(credit_short_c, credit_long_c)

        findings.append(
            _finding(
                expiry=c.expiry_ms,
                kind="pair",
                check="inverse_put_call_parity",
                strikes=f"{c.strike:g}",
                gap=mid_residual,
                credit=best_credit,
            )
        )
    return findings
