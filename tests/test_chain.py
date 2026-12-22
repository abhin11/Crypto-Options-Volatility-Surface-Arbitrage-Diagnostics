import json
import math
import unittest
from dataclasses import replace
from pathlib import Path

from volatility_surface_lab.arbitrage import check_chain, check_put_call_parity
from volatility_surface_lab.chain import Quote, normalize

FIXTURE = Path(__file__).parent.parent / "examples" / "synthetic_snapshot.json"


def _make_quote(
    strike: float,
    option_type: str,
    bid: float,
    ask: float,
    forward: float = 100.0,
    expiry_ms: int = 1800000000000,
) -> Quote:
    mid = 0.5 * (bid + ask)
    return Quote(
        instrument_name=f"BTC-TEST-{strike:g}-{option_type[0].upper()}",
        expiry_ms=expiry_ms,
        expiry_utc="2027-01-15T08:00:00Z",
        time_to_expiry_yr=0.1,
        strike=strike,
        option_type=option_type,
        bid=bid,
        ask=ask,
        mid=mid,
        rel_spread=(ask - bid) / mid if mid > 0 else float("inf"),
        mark=mid,
        mark_iv=0.60,
        underlying_index="BTC-15JAN27",
        underlying_price=forward,
        interest_rate=0.0,
        log_moneyness=math.log(strike / forward),
        is_otm=(option_type == "put" and strike < forward) or (option_type == "call" and strike >= forward),
        open_interest=10.0,
        volume_usd=1000.0,
        snapshot_utc="2026-12-22T00:00:00Z",
    )


class ChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_normalization_retains_provenance_and_rejections(self):
        quotes, rejected = normalize(self.snapshot)
        self.assertEqual(len(quotes), 12)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["reason"], "crossed bid/ask")
        self.assertEqual(quotes[0].snapshot_utc, self.snapshot["capture_finished_utc"])
        self.assertTrue(quotes[0].expiry_utc.endswith("Z"))
        self.assertGreater(quotes[0].time_to_expiry_yr, 0.0)

    def test_zero_oi_and_volume_are_preserved(self):
        snapshot = json.loads(json.dumps(self.snapshot))
        target_name = "BTC-30JAN27-100-C"
        mutated = False
        for row in snapshot["book_summaries"]:
            if row["instrument_name"] == target_name:
                row["open_interest"] = 0
                row["volume_usd"] = 0.0
                mutated = True
        self.assertTrue(mutated, f"{target_name} missing from fixture")
        quotes, _ = normalize(snapshot)
        match = [q for q in quotes if q.instrument_name == target_name]
        self.assertEqual(len(match), 1)
        self.assertEqual(match[0].open_interest, 0.0)
        self.assertEqual(match[0].volume_usd, 0.0)

    def test_nonfinite_bid_rejected(self):
        snapshot = json.loads(json.dumps(self.snapshot))
        snapshot["book_summaries"][0]["bid_price"] = math.nan
        _, rejected = normalize(snapshot)
        self.assertTrue(any("nonfinite" in r["reason"] for r in rejected))

    def test_clean_chain_has_no_violations(self):
        quotes, _ = normalize(self.snapshot)
        findings = check_chain(quotes)
        self.assertTrue(all(f.status == "pass" for f in findings))
        checks = {f.check for f in findings}
        self.assertEqual(checks, {"vertical_monotonicity", "vertical_upper_bound", "butterfly_convexity"})

    def test_midpoint_noise_not_executable(self):
        snapshot = json.loads(json.dumps(self.snapshot))
        for row in snapshot["book_summaries"]:
            if row["instrument_name"] == "BTC-30JAN27-100-C":
                row["bid_price"] = 0.060
                row["ask_price"] = 0.080
        quotes, _ = normalize(snapshot)
        findings = check_chain(quotes)
        target = [
            f for f in findings
            if f.check == "butterfly_convexity" and f.strikes == "90|100|110" and f.option_type == "call"
        ]
        self.assertEqual(target[0].status, "midpoint_only")

    def test_crossed_market_can_be_executable(self):
        snapshot = json.loads(json.dumps(self.snapshot))
        for row in snapshot["book_summaries"]:
            if row["instrument_name"] == "BTC-30JAN27-110-C":
                row["bid_price"] = 0.045
                row["ask_price"] = 0.047
        quotes, _ = normalize(snapshot)
        findings = check_chain(quotes)
        target = [
            f for f in findings
            if f.check == "vertical_monotonicity" and f.strikes == "100|110" and f.option_type == "call"
        ]
        self.assertEqual(target[0].status, "executable")

    def test_uneven_strike_butterfly(self):
        quotes, _ = normalize(self.snapshot)
        q_calls = [q for q in quotes if q.option_type == "call" and q.expiry_ms == quotes[0].expiry_ms]
        uneven = [
            replace(q_calls[0], strike=90.0, bid=0.14, ask=0.14, mid=0.14),
            replace(q_calls[1], strike=100.0, bid=0.12, ask=0.12, mid=0.12),
            replace(q_calls[2], strike=130.0, bid=0.02, ask=0.02, mid=0.02),
        ]
        # weighted avg = 0.75 * 0.14 + 0.25 * 0.02 = 0.11; middle = 0.12 -> +0.01 violation
        findings = [f for f in check_chain(uneven) if f.check == "butterfly_convexity"]
        self.assertEqual(len(findings), 1)
        self.assertAlmostEqual(findings[0].midpoint_gap, 0.01, places=8)
        self.assertEqual(findings[0].status, "executable")

    def test_inverse_call_upper_bound_violation(self):
        # For K_L=80, K_R=100: max coin call spread = 1 - 80/100 = 0.20
        calls = [
            _make_quote(80.0, "call", 0.30, 0.30),
            _make_quote(100.0, "call", 0.05, 0.05),
        ]
        upper = [f for f in check_chain(calls) if f.check == "vertical_upper_bound"]
        self.assertEqual(len(upper), 1)
        self.assertAlmostEqual(upper[0].midpoint_gap, 0.05, places=8)
        self.assertAlmostEqual(upper[0].executable_credit, 0.05, places=8)
        self.assertEqual(upper[0].status, "executable")

    def test_inverse_put_call_parity_exact_and_violations(self):
        # F = 100, K = 80 -> parity RHS = 1 - 80/100 = +0.20
        exact_pair = [
            _make_quote(80.0, "call", 0.25, 0.25, forward=100.0),
            _make_quote(80.0, "put", 0.05, 0.05, forward=100.0),
        ]
        f_exact = check_put_call_parity(exact_pair)[0]
        self.assertAlmostEqual(f_exact.midpoint_gap, 0.0, places=10)
        self.assertAlmostEqual(f_exact.executable_credit, 0.0, places=10)
        self.assertEqual(f_exact.status, "pass")

        # Overpriced call (conversion): sell C @ 0.29, buy P @ 0.05 -> (0.29 - 0.05) - 0.20 = +0.04 credit
        overpriced_c = [
            _make_quote(80.0, "call", 0.29, 0.30, forward=100.0),
            _make_quote(80.0, "put", 0.04, 0.05, forward=100.0),
        ]
        f_conv = check_put_call_parity(overpriced_c)[0]
        self.assertAlmostEqual(f_conv.executable_credit, 0.04, places=10)
        self.assertEqual(f_conv.status, "executable")

        # Underpriced call (reversal): buy C @ 0.21, sell P @ 0.06 -> 0.20 - (0.21 - 0.06) = +0.05 credit
        underpriced_c = [
            _make_quote(80.0, "call", 0.20, 0.21, forward=100.0),
            _make_quote(80.0, "put", 0.06, 0.07, forward=100.0),
        ]
        f_rev = check_put_call_parity(underpriced_c)[0]
        self.assertAlmostEqual(f_rev.executable_credit, 0.05, places=10)
        self.assertEqual(f_rev.status, "executable")

        # Wide spread masks small midpoint error -> midpoint_only
        noisy_pair = [
            _make_quote(80.0, "call", 0.24, 0.28, forward=100.0),  # mid 0.26
            _make_quote(80.0, "put", 0.04, 0.06, forward=100.0),   # mid 0.05 -> C-P=0.21 vs 0.20
        ]
        f_mid = check_put_call_parity(noisy_pair)[0]
        self.assertAlmostEqual(f_mid.midpoint_gap, 0.01, places=10)
        self.assertLess(f_mid.executable_credit, 0.0)
        self.assertEqual(f_mid.status, "midpoint_only")


if __name__ == "__main__":
    unittest.main()
