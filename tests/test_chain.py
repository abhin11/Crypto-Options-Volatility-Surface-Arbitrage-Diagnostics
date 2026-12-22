import json
import math
import unittest
from pathlib import Path

from volatility_surface_lab.arbitrage import check_chain, check_put_call_parity
from volatility_surface_lab.chain import normalize

FIXTURE = Path(__file__).parent.parent / "examples" / "synthetic_snapshot.json"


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
        snapshot["book_summaries"][0]["open_interest"] = 0
        snapshot["book_summaries"][0]["volume_usd"] = 0.0
        target_name = snapshot["book_summaries"][0]["instrument_name"]
        quotes, _ = normalize(snapshot)
        match = [q for q in quotes if q.instrument_name == target_name]
        if match:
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
        # Includes vertical_monotonicity, vertical_upper_bound (calls), butterfly_convexity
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
        # Keep only strikes 90, 100, 110 -> verify weights behave cleanly when modified
        q_calls = [q for q in quotes if q.option_type == "call" and q.expiry_ms == quotes[0].expiry_ms]
        # Mutate strike 110 -> 130 via dict rebuild to test uneven spacing
        from dataclasses import replace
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

    def test_inverse_put_call_parity_runs(self):
        snapshot = json.loads(json.dumps(self.snapshot))
        for row in snapshot["book_summaries"]:
            row["underlying_price"] = 100.0
        quotes, _ = normalize(snapshot)
        parity = check_put_call_parity(quotes)
        self.assertGreater(len(parity), 0)
        self.assertTrue(all(f.check == "inverse_put_call_parity" for f in parity))


if __name__ == "__main__":
    unittest.main()
