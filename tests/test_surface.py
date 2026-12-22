import unittest

import numpy as np

from volatility_surface_lab.black76 import (
    black76_greeks_usd,
    black76_price_coin,
    black76_price_usd,
    implied_vol_black76,
)
from volatility_surface_lab.density import compute_rnd
from volatility_surface_lab.greeks_pnl import attribute_hedged_pnl
from volatility_surface_lab.svi import SVISlice, svi_butterfly_g, svi_total_variance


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
        dF = 1.0
        ds = 1e-5
        dt = 1e-5
        fd_delta = (black76_price_usd(F + dF, K, T, sig, "call") - black76_price_usd(F - dF, K, T, sig, "call")) / (2 * dF)
        fd_gamma = (black76_price_usd(F + dF, K, T, sig, "call") - 2 * g.price_usd + black76_price_usd(F - dF, K, T, sig, "call")) / (dF * dF)
        fd_vega = (black76_price_usd(F, K, T, sig + ds, "call") - black76_price_usd(F, K, T, sig - ds, "call")) / (2 * ds)
        fd_theta = -(black76_price_usd(F, K, T + dt, sig, "call") - black76_price_usd(F, K, T - dt, sig, "call")) / (2 * dt)

        self.assertAlmostEqual(g.delta, fd_delta, places=6)
        self.assertAlmostEqual(g.gamma, fd_gamma, places=6)
        self.assertAlmostEqual(g.vega, fd_vega, places=3)
        self.assertAlmostEqual(g.theta, fd_theta, places=2)

    def test_svi_butterfly_and_rnd_conservation(self):
        # Clean equity/crypto-like SVI parameters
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
        strikes, rnd_raw, _, summary = compute_rnd(s, n_points=801, k_min=-1.5, k_max=1.5)
        self.assertAlmostEqual(summary.integral, 1.0, delta=0.02)
        self.assertAlmostEqual(summary.mean_usd / s.forward, 1.0, delta=0.02)
        self.assertTrue(np.all(rnd_raw >= -1e-7))

    def test_greek_taylor_residual_small_for_small_move(self):
        r_big = attribute_hedged_pnl(45000.0, 49500.0, 45000.0, 38/365, 1.0, 0.60, 0.60, "call", -1.0)
        r_small = attribute_hedged_pnl(45000.0, 45450.0, 45000.0, 38/365, 0.1, 0.60, 0.60, "call", -1.0)
        self.assertLess(abs(r_small.residual_pnl), abs(r_big.residual_pnl))
        self.assertLess(abs(r_small.residual_pnl), 1.0)


if __name__ == "__main__":
    unittest.main()
