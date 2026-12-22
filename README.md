# Volatility Surface Lab

A reproducible **crypto options analytics & volatility-surface engine** built on real **Deribit** option-chain data (`BTC` / `ETH`). Runs the full pipeline from raw quote auditing through Black-76 implied volatility inversion, Gatheral SVI calibration with **explicit butterfly & calendar arbitrage diagnostics**, truncated Breeden-Litzenberger density diagnostics, and modeled delta-hedged Greek P&L decomposition:

> **Quote Audit & Inverse No-Arbitrage Checks → Black-76 IV Inversion → SVI Surface Calibration (with Arbitrage Diagnostics) → Breeden-Litzenberger RND Diagnostic → Modeled Greek P&L Scenario**

All coin-settled (inverse) unit conventions are handled explicitly: raw static checks remain in `BTC`/`ETH` coin units; Black-76 pricing converts consistently to forward-USD (`C_usd = C_btc × F_T`, Deribit `r = 0` futures-style margining).

---

## Reproducible Empirical Results (Frozen Deribit `BTC` Snapshot)

A single frozen, dated snapshot is included at **`examples/deribit_btc_2026-12-22.json`** (`1.92 MB`, public read-only Deribit REST API, captured `2026-12-22T00:37:56Z`) so anyone cloning this repository can reproduce every table and chart exactly:

```powershell
.\.venv\Scripts\vsl.exe surface examples\deribit_btc_2026-12-22.json
```

| Stage | Key Result |
|---|---|
| **Chain Audit & Liquidity** | `901` valid two-sided quotes across `11` expiries (`65` rejected for missing/nonpositive bid/ask) |
| **Static No-Arbitrage (`2,566` checks)** | **`587` `midpoint_only` violations** (`164` butterfly convexity, `418` inverse parity, `5` vertical mono, `0` vertical upper bound) → **`0` `executable` violations** at displayed bid/ask quotes *(excluding futures spreads/fees)* |
| **SVI Calibration (`353` liquid OTM quotes)** | `10` expiries calibrated; **pooled quote-level RMSE = `78.1 bps` (`0.78` vol pp)** *(equal-weighted across expiries: `75.2 bps`; `24 bps` on 276d)*; **butterfly pass: `8/10`** (`2027-01-29` `g = -1.009e-6`, `2027-02-26` `g = -1.001e-6`); **calendar pass: `8/9`** (`2027-01-01` vs `2027-01-08` at extrapolated `k = -0.60`) |
| **RND Diagnostic (`2027-01-29`, `38d`, truncated & renormalized)** | Raw integral = **`0.9937`** (nonnegative on grid, `min = +3.17e-10`), mean = **`$45,176`** vs. forward **`$44,991`**, skew = **`+0.166`**, excess kurtosis = **`+2.04`**, normalized tail `P(down ≥20%)` = **`14.07%`** vs. flat-vol BS `15.73%`. *Note: slice narrowly fails `g(k) ≥ -1e-6`, so treat as a diagnostic estimate rather than a fully validated probability density.* |
| **Modeled 1-Day Scenario (1 short ATM straddle)** | Constant-IV Black-76 repricing at `F = $44,991`, `IV = 62.5%`: flat-move **Theta ≈ `+$94.34`**, ±10% spot shock modeled P&L **`-$831` / `-$737`** *(excludes financing, spreads, and fees; not observed multi-day trading P&L)* |

### 1. Calibrated Gatheral SVI Smiles vs. Live Bid/Ask & Deribit Mark IV
![Calibrated SVI Implied Volatility Smiles](results/01_iv_smiles_svi.png)

### 2. Implied Volatility Surface (`≥ 5d` Expiries, Interactive HTML Available)
![Deribit BTC SVI Implied Volatility Surface](results/02_iv_surface_3d.png)

*(Open `results/02_iv_surface_3d.html` in a browser for the interactive Plotly 3D surface.)*

### 3. Breeden-Litzenberger RND Diagnostic (Truncated, Renormalized) vs. Flat-Vol Lognormal
![Implied Risk-Neutral Density](results/03_risk_neutral_density.png)

### 4. Static Arbitrage Audit & SVI Pooled Residuals
![Static Arbitrage Audit and SVI Fit Residuals](results/04_arbitrage_and_residuals.png)

### 5. Modeled 1-Day Scenario: Delta-Hedged Short ATM Straddle Greek P&L
![Delta-Hedged Short ATM Straddle Greek P&L](results/05_greek_pnl_stress.png)

---

## Key Technical Details

- **Exact Inverse Option Math (Deribit)**:
  - Call vertical upper bound in coin units: $C_{\text{btc}}(K_L) - C_{\text{btc}}(K_R) \le 1 - K_L / K_R$.
  - Uneven-strike butterfly convexity: strike-weighted endpoints $\frac{K_R - K_M}{K_R - K_L}$ and $\frac{K_M - K_L}{K_R - K_L}$.
  - Inverse Black-76 put-call parity (`r = 0`): $C_{\text{btc}} - P_{\text{btc}} = 1 - K / F_T$.
- **SVI Calibration (`svi.py`)**: Multi-start `scipy.optimize.least_squares` on weighted total variance $w(k) = a + b(\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2})$ with inverse-spread weights and **soft penalties** for variance-floor and Gatheral-Jacquier butterfly density $g(k) \ge 0$. Soft penalties reduce violations but do **not** guarantee strict arbitrage-freeness; every failure is explicitly logged.
- **Breeden-Litzenberger RND (`density.py`)**: Central second finite difference $f_Q(K) = \frac{\partial^2 C_{\text{usd}}}{\partial K^2}$ on a finite uniform strike grid, reporting raw integral, mean vs. forward, moments, and ±20% tail estimates after renormalization.
- **Greek P&L Decomposition (`greeks_pnl.py`)**: Reusable 2nd-order Taylor decomposition (`delta`, `gamma`, `theta`, `vega`, residual). Used on the single snapshot as a modeled constant-IV repricing scenario (ready for realized multi-day attribution once a daily quote archive exists).

---

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Reproduce the exact README tables & charts offline using the frozen snapshot
.\.venv\Scripts\vsl.exe surface examples\deribit_btc_2026-12-22.json

# Synthetic fixture (offline unit-test snapshot)
.\.venv\Scripts\vsl.exe audit examples\synthetic_snapshot.json

# Capture a fresh live Deribit chain and run the full pipeline
.\.venv\Scripts\vsl.exe capture --currency BTC
.\.venv\Scripts\vsl.exe surface data\raw\<snapshot-filename>.json
```

All `vsl` commands are strictly read-only against public Deribit JSON-RPC endpoints and never place orders. Ad-hoc captures under `data/raw/` and `data/processed/` are gitignored; the single frozen `examples/deribit_btc_2026-12-22.json` snapshot is versioned for full reproducibility.

## Project Structure
```text
├── pyproject.toml                       # Packaging & `vsl` CLI entry point
├── src/volatility_surface_lab/
│   ├── chain.py                         # Deribit ingestion, validation, provenance & metadata normalization
│   ├── arbitrage.py                     # Vertical mono/upper bound, uneven butterfly & inverse put-call parity
│   ├── black76.py                       # Black-76 pricing, analytical Greeks & Brent IV inversion
│   ├── svi.py                           # Liquid OTM extraction, Gatheral SVI calibration & arbitrage diagnostics
│   ├── density.py                       # Truncated Breeden-Litzenberger RND diagnostic & moments vs lognormal
│   ├── greeks_pnl.py                    # 2nd-order Taylor modeled Greek P&L decomposition & stress grids
│   ├── plots.py                         # Static PNG + interactive Plotly 3D HTML visualizations
│   └── cli.py                           # `vsl capture`, `vsl audit`, `vsl surface`
├── tests/
│   ├── test_chain.py                    # Provenance, zero OI/vol, NaN, uneven butterfly, upper bound & exact parity
│   └── test_surface.py                  # Black-76, FD Greeks, SVI recovery, calendar check, RND & CLI end-to-end
├── examples/
│   ├── synthetic_snapshot.json          # Fabricated offline fixture for unit tests
│   └── deribit_btc_2026-12-22.json      # Frozen real Deribit BTC snapshot (1.92 MB) for reproduction
└── results/                             # Saved BTC snapshot CSV tables, 5 PNGs & interactive 3D HTML
```

## Limitations & Next Milestone (Stage 4)
- **Near-time REST sweep**: `capture` uses two sequential REST calls (`get_instruments` + `get_book_summary_by_currency`), not an atomic exchange snapshot; future upgrade: synchronized WebSocket L2 order-book feed.
- **Per-expiry SVI vs. global SSVI**: Independent raw SVI slices with soft penalties allow marginal butterfly boundary touches (`g ≈ -1e-6`) and extrapolated wing calendar crossings (`k = -0.60`); joint **SSVI** enforces global arbitrage-freeness by construction.
- **Inverse parity scope**: Executable parity checks option bid/ask spreads against the reported forward `F_T` without deducting separate futures spreads or exchange fees.
- **Modeled vs. realized Greek attribution**: Current scenario excludes financing, spreads, and fees; building a multi-day daily snapshot archive enables realized Greek attribution and a walk-forward **Variance Risk Premium (VRP)** study.
- **Risk-neutral ≠ physical density**: Breeden-Litzenberger extracts the *pricing* ($Q$-measure) density, not real-world ($P$-measure) crash probabilities.

## References
- [Deribit JSON-RPC API](https://docs.deribit.com/articles/json-rpc-overview)
- Gatheral, J. & Jacquier, A. (2014). *Arbitrage-free SVI volatility surfaces.* Quantitative Finance.
- Breeden, D. T. & Litzenberger, R. H. (1978). *Prices of State-Contingent Claims Implicit in Option Prices.* Journal of Business.
