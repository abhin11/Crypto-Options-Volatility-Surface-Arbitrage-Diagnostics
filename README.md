# Volatility Surface Lab

A research-grade **crypto options analytics & volatility-surface engine** built on real **Deribit** option-chain data (`BTC` / `ETH`). Implements the full derivatives pipeline from raw quote normalization through arbitrage-free SVI surface calibration, Breeden-Litzenberger risk-neutral density extraction, and delta-hedged Greek P&L attribution:

> **Quote Audit & Inverse No-Arbitrage Checks → Black-76 IV Inversion → Gatheral SVI Surface Calibration → Breeden-Litzenberger Risk-Neutral Density → Delta-Hedged Greek P&L Attribution**

All coin-settled (inverse) unit conventions are handled explicitly: raw static checks remain in `BTC`/`ETH` coin units; Black-76 pricing converts consistently to forward-USD (`C_usd = C_btc × F_T`, Deribit `r = 0` futures-style margining).

---

## Real Empirical Results (Live Deribit `BTC` Snapshot — `2026-12-22 UTC`)

| Stage | Key Result |
|---|---|
| **Chain Audit & Liquidity** | `901` valid two-sided quotes across `11` expiries (`65` rejected for missing/nonpositive bid/ask) |
| **Static No-Arbitrage (`2,566` checks)** | **`587` `midpoint_only` violations** (`164` butterfly convexity, `418` inverse parity, `5` vertical mono, `0` vertical upper bound) → **`0` `executable` violations** once bid/ask spreads are included |
| **SVI Calibration (`353` liquid OTM quotes)** | `10` expiries calibrated, **avg RMSE = `75.2 bps`** (`24 bps` on 276d expiry), **butterfly-free `8/10`** (2 marginal wing touches at `-1e-6`), **calendar-free `8/9`** (1 extrapolated wing touch at `k = -0.60`) |
| **Breeden-Litzenberger RND (`2027-01-29`, `38d`)** | Integral = **`0.9937`**, Mean = **`$45,176`** vs. Forward **`$44,991`**, Skew = **`+0.166`**, Excess Kurtosis = **`+2.04`**, `P(down ≥20%)` = **`14.07%`** vs. flat-vol BS `15.73%` |
| **Greek Scenario Stress (1 short ATM straddle)** | At `F = $44,991`, `IV = 62.5%`: 1-day flat-move **Theta ≈ `+$94.34`**, ±10% shock net P&L **`-$831` / `-$737`** |

### 1. Calibrated Gatheral SVI Smiles vs. Live Bid/Ask & Deribit Mark IV
![Calibrated SVI Implied Volatility Smiles](results/01_iv_smiles_svi.png)

### 2. Implied Volatility Surface (`≥ 5d` Expiries, Interactive HTML Available)
![Deribit BTC SVI Implied Volatility Surface](results/02_iv_surface_3d.png)

*(Open `results/02_iv_surface_3d.html` in a browser for the interactive Plotly 3D surface.)*

### 3. Breeden-Litzenberger Risk-Neutral Density vs. Flat-Vol Lognormal
![Implied Risk-Neutral Density](results/03_risk_neutral_density.png)

### 4. Static Arbitrage Audit & SVI Residuals
![Static Arbitrage Audit and SVI Fit Residuals](results/04_arbitrage_and_residuals.png)

### 5. Snapshot Scenario: Delta-Hedged Short ATM Straddle Greek P&L
![Delta-Hedged Short ATM Straddle Greek P&L](results/05_greek_pnl_stress.png)

---

## Key Technical Details

- **Exact Inverse Option Math (Deribit)**:
  - Call vertical upper bound in coin units: $C_{\text{btc}}(K_L) - C_{\text{btc}}(K_R) \le 1 - K_L / K_R$.
  - Uneven-strike butterfly convexity: strike-weighted endpoints $\frac{K_R - K_M}{K_R - K_L}$ and $\frac{K_M - K_L}{K_R - K_L}$.
  - Inverse Black-76 put-call parity (`r = 0`): $C_{\text{btc}} - P_{\text{btc}} = 1 - K / F_T$.
- **SVI Calibration (`svi.py`)**: Multi-start `scipy.optimize.least_squares` on weighted total variance $w(k) = a + b(\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2})$ with inverse-spread weights and soft penalties for variance-floor and Gatheral-Jacquier butterfly density $g(k) \ge 0$, plus explicit cross-expiry calendar monotonicity checks.
- **Breeden-Litzenberger RND (`density.py`)**: Central second finite difference $f_Q(K) = \frac{\partial^2 C_{\text{usd}}}{\partial K^2}$ on a uniform strike grid, with integral conservation, mean vs. forward check, higher moments, and tail probabilities vs. ATM flat-vol lognormal.
- **Greek P&L Attribution (`greeks_pnl.py`)**: Reusable 2nd-order Taylor decomposition (`delta`, `gamma`, `theta`, `vega`, exact `residual`) ready for multi-day realized P&L archives.

---

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Synthetic fixture (no internet required)
.\.venv\Scripts\vsl.exe audit examples\synthetic_snapshot.json

# Capture a live Deribit chain and run the full Stage 1–3 pipeline
.\.venv\Scripts\vsl.exe capture --currency BTC
.\.venv\Scripts\vsl.exe surface data\raw\<snapshot-filename>.json
```

All `vsl` commands are strictly read-only against public Deribit JSON-RPC endpoints and never place orders. Raw/processed archives are gitignored; summary CSVs and showcase plots are written to `results/`.

## Project Structure
```text
├── pyproject.toml                       # Packaging & `vsl` CLI entry point
├── src/volatility_surface_lab/
│   ├── chain.py                         # Deribit ingestion, validation, provenance & metadata normalization
│   ├── arbitrage.py                     # Vertical mono/upper bound, uneven butterfly & inverse put-call parity
│   ├── black76.py                       # Black-76 pricing, analytical Greeks & Brent IV inversion
│   ├── svi.py                           # Liquid OTM extraction, Gatheral SVI calibration & calendar/butterfly checks
│   ├── density.py                       # Breeden-Litzenberger RND & risk-neutral moments vs lognormal
│   ├── greeks_pnl.py                    # 2nd-order Taylor delta-hedged Greek P&L attribution & stress grids
│   ├── plots.py                         # Static PNG + interactive Plotly 3D HTML visualizations
│   └── cli.py                           # `vsl capture`, `vsl audit`, `vsl surface`
├── tests/
│   ├── test_chain.py                    # Data hygiene, uneven butterfly, upper bound & parity tests
│   └── test_surface.py                  # Black-76 round-trip, FD Greek checks, RND conservation & Taylor residual
├── examples/synthetic_snapshot.json     # Fabricated fixture for offline tests
└── results/                             # Saved BTC snapshot CSV tables, 5 PNGs & interactive 3D HTML
```

## Limitations & Next Milestone (Stage 4)
- **Near-time REST sweep**: `capture` uses two sequential REST calls (`get_instruments` + `get_book_summary_by_currency`), not an atomic exchange snapshot; future upgrade: synchronized WebSocket L2 order-book feed.
- **Scenario vs. realized multi-day attribution**: `05_greek_pnl_stress.png` is explicitly a **1-day snapshot scenario stress test**; collecting daily snapshots (e.g., via a scheduled cron job) enables exact multi-day realized Greek P&L attribution and a walk-forward **Variance Risk Premium (VRP)** backtest.
- **Raw SVI vs. global SSVI**: Independent per-expiry SVI slices occasionally show tiny marginal boundary touches (`g(k) ≈ -1e-6`, extrapolated `k = -0.60` calendar touch); a joint **SSVI** parameterization guarantees global arbitrage-freeness across all expiries simultaneously.
- **Risk-neutral ≠ physical density**: Breeden-Litzenberger extracts the *pricing* ($Q$-measure) density, not real-world ($P$-measure) crash probabilities.

## References
- [Deribit JSON-RPC API](https://docs.deribit.com/articles/json-rpc-overview)
- Gatheral, J. & Jacquier, A. (2014). *Arbitrage-free SVI volatility surfaces.* Quantitative Finance.
- Breeden, D. T. & Litzenberger, R. H. (1978). *Prices of State-Contingent Claims Implicit in Option Prices.* Journal of Business.
