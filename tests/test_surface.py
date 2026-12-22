import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from volatility_surface_lab.black76 import (
    black76_greeks_usd,
    black76_price_coin,
    black76_price_usd,
    implied_vol_black76,
)
from volatility_surface_lab.cli import main as cli_main
from volatility_surface_lab.density import compute_rnd
from volatility_surface_lab.greeks_pnl import attribute_hedged_pnl
from volatility_surface_lab.svi import (
    SVISlice,
    SurfaceQuote,
    check_calendar_arbitrage,
    fit_svi_slice,
    svi_butterfly_g,
    svi_total_variance,
)

FROZEN_SNAPSHOT = Path(__file__).parent.parent / "examples" / "deribit_btc_2026-12-22.json"


class SurfaceMathTests(unittest.TestCase):
    def test_black76_parity_and_iv_roundtrip(self):
        F, K, T, sig = 45000.0, 48000.0, 0.25, 0.62
        c = black76_price_usd(F, K, T, sig, "call")
        p = black76_price_usd(F, K, T, sig, "put")
        self.assertAlmostEqual(c - p, F - K, places=8)
        self.assertAlmostEqual(
            black76_price_coin(F, K, T, sig, "call") - black76_price_coin(F, K, T, sig, "put"),
            1.0 - K / F,
            places=10,
        )
        iv_c = implied_vol_black76(c, F, K, T, "call")
        iv_p = implied_vol_black76(p, F, K, T, "put")
        self.assertAlmostEqual(iv_c, sig, places=8)
        self.assertAlmostEqual(iv_p, sig, places=8)

    def test_black76_greeks_match_finite_differences(self):
        F, K, T, sig = 45000.0, 46000.0, 30.0 / 365.0, 0.60
        g = black76_greeks_usd(F, K, T, sig, "call")
        dF, ds, dt = 1.0, 1e-5, 1e-5
        fd_delta = (black76_price_usd(F + dF, K, T, sig, "call") - black76_price_usd(F - dF, K, T, sig, "call")) / (2 * dF)
        fd_gamma = (black76_price_usd(F + dF, K, T, sig, "call") - 2 * g.price_usd + black76_price_usd(F - dF, K, T, sig, "call")) / (dF * dF)
        fd_vega = (black76_price_usd(F, K, T, sig + ds, "call") - black76_price_usd(F, K, T, sig - ds, "call")) / (2 * ds)
        fd_theta = -(black76_price_usd(F, K, T + dt, sig, "call") - black76_price_usd(F, K, T - dt, sig, "call")) / (2 * dt)

        self.assertAlmostEqual(g.delta, fd_delta, places=6)
        self.assertAlmostEqual(g.gamma, fd_gamma, places=6)
        self.assertAlmostEqual(g.vega, fd_vega, places=3)
        self.assertAlmostEqual(g.theta, fd_theta, places=2)

    def test_svi_calibration_recovers_synthetic_smile(self):
        true_params = (0.025, 0.14, -0.25, 0.02, 0.18)
        tte = 45.0 / 365.0
        fwd = 45000.0
        ks = np.linspace(-0.5, 0.5, 17)
        ws = svi_total_variance(ks, *true_params)
        quotes = []
        for k, w in zip(ks, ws):
            iv = float(np.sqrt(w / tte))
            strike = float(fwd * np.exp(k))
            opt = "put" if k < 0 else "call"
            mid_btc = black76_price_coin(fwd, strike, tte, iv, opt)
            quotes.append(
                SurfaceQuote(
                    instrument_name=f"SYN-{strike:.0f}-{opt[0].upper()}",
                    expiry_ms=1800000000000,
                    expiry_utc="2027-02-05T08:00:00Z",
                    tte=tte,
                    forward=fwd,
                    strike=strike,
                    option_type=opt,
                    log_moneyness=float(k),
                    bid_btc=mid_btc * 0.99,
                    ask_btc=mid_btc * 1.01,
                    mid_btc=mid_btc,
                    rel_spread=0.02,
                    bid_iv=iv - 0.002,
                    ask_iv=iv + 0.002,
                    mid_iv=iv,
                    mark_iv=iv,
                    total_var=float(w),
                )
            )
        fitted = fit_svi_slice(quotes)
        self.assertLess(fitted.rmse_vol_bps, 5.0)
        self.assertTrue(fitted.butterfly_ok)
        self.assertEqual(fitted.pct_inside_bid_ask, 100.0)

    def test_calendar_arbitrage_detection(self):
        s_short_high = SVISlice(1, "2027-01-01T08:00:00Z", 0.05, 45000.0, 0.04, 0.10, 0.0, 0.0, 0.20, 10, 0.0, 0.0, 100.0, 0.5, True)
        s_long_low = SVISlice(2, "2027-02-01T08:00:00Z", 0.10, 45000.0, 0.02, 0.10, 0.0, 0.0, 0.20, 10, 0.0, 0.0, 100.0, 0.5, True)
        checks = check_calendar_arbitrage([s_short_high, s_long_low])
        self.assertEqual(len(checks), 1)
        self.assertFalse(checks[0].passed)
        self.assertAlmostEqual(checks[0].min_delta_w, -0.02, places=6)

        # Clean increasing variance passes
        s_long_high = SVISlice(2, "2027-02-01T08:00:00Z", 0.10, 45000.0, 0.06, 0.10, 0.0, 0.0, 0.20, 10, 0.0, 0.0, 100.0, 0.5, True)
        checks_ok = check_calendar_arbitrage([s_short_high, s_long_high])
        self.assertTrue(checks_ok[0].passed)

    def test_svi_butterfly_and_rnd_conservation(self):
        s = SVISlice(
            expiry_ms=0,
            expiry_utc="2027-01-29T08:00:00Z",
            tte=38.0 / 365.0,
            forward=45000.0,
            a=0.025,
            b=0.14,
            rho=-0.25,
            m=0.02,
            sigma=0.18,
            n_quotes=15,
            rmse_vol_bps=0.0,
            mae_vol_bps=0.0,
            pct_inside_bid_ask=100.0,
            min_g_butterfly=0.0,
            butterfly_ok=True,
        )
        k_grid = np.linspace(-1.0, 1.0, 101)
        self.assertTrue(np.all(svi_butterfly_g(k_grid, s.a, s.b, s.rho, s.m, s.sigma) >= 0.0))
        _, rnd_raw, _, summary = compute_rnd(s, n_points=801, k_min=-1.5, k_max=1.5)
        self.assertAlmostEqual(summary.integral, 1.0, delta=0.02)
        self.assertAlmostEqual(summary.mean_usd / s.forward, 1.0, delta=0.02)
        self.assertTrue(np.all(rnd_raw >= -1e-7))

    def test_greek_taylor_residual_small_for_small_move(self):
        r_big = attribute_hedged_pnl(45000.0, 49500.0, 45000.0, 38 / 365, 1.0, 0.60, 0.60, "call", -1.0)
        r_small = attribute_hedged_pnl(45000.0, 45450.0, 45000.0, 38 / 365, 0.1, 0.60, 0.60, "call", -1.0)
        self.assertLess(abs(r_small.residual_pnl), abs(r_big.residual_pnl))
        self.assertLess(abs(r_small.residual_pnl), 1.0)

    def test_cli_surface_end_to_end_on_frozen_snapshot(self):
        self.assertTrue(FROZEN_SNAPSHOT.exists(), "Frozen BTC snapshot missing from examples/")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "processed"
            res_dir = tmp_path / "results"
            code = cli_main([
                "surface", str(FROZEN_SNAPSHOT),
                "--output", str(out_dir),
                "--results", str(res_dir),
            ])
            self.assertEqual(code, 0)
            for fname in [
                "svi_slices.csv",
                "calendar_checks.csv",
                "rnd_summary.csv",
                "greek_straddle_stress.csv",
                "01_iv_smiles_svi.png",
                "02_iv_surface_3d.png",
                "02_iv_surface_3d.html",
                "03_risk_neutral_density.png",
                "04_arbitrage_and_residuals.png",
                "05_greek_pnl_stress.png",
            ]:
                self.assertTrue((res_dir / fname).exists(), f"Missing output: {fname}")


if __name__ == "__main__":
    unittest.main()
