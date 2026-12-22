"""Publication-ready charts for Volatility Surface Lab."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from .arbitrage import Finding
from .density import DensitySummary
from .greeks_pnl import GreekAttribution
from .svi import CalendarViolation, SVISlice, SurfaceQuote


def plot_svi_smiles(
    slices: list[SVISlice],
    quotes: list[SurfaceQuote],
    out_path: Path,
    max_panels: int = 6,
) -> None:
    """Grid of key expiries showing bid/ask IV bars, mid IV, mark IV, and SVI fit."""
    plt.style.use("seaborn-v0_8-whitegrid")
    by_exp: dict[int, list[SurfaceQuote]] = defaultdict(list)
    for q in quotes:
        by_exp[q.expiry_ms].append(q)

    # Pick evenly spaced expiries across the term structure
    ordered = sorted(slices, key=lambda s: s.tte)
    if len(ordered) > max_panels:
        idxs = np.linspace(0, len(ordered) - 1, max_panels, dtype=int)
        chosen = [ordered[i] for i in idxs]
    else:
        chosen = ordered

    n = len(chosen)
    cols = 3 if n >= 3 else n
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.8 * rows), squeeze=False)
    flat_axes = axes.ravel()

    for ax, s in zip(flat_axes, chosen):
        grp = sorted(by_exp[s.expiry_ms], key=lambda q: q.log_moneyness)
        k = np.array([q.log_moneyness for q in grp])
        mid = np.array([q.mid_iv * 100.0 for q in grp])

        # Bid-ask IV error bars
        lo_err = np.array([
            max(0.0, (q.mid_iv - q.bid_iv) * 100.0) if q.bid_iv is not None else 0.0
            for q in grp
        ])
        hi_err = np.array([
            max(0.0, (q.ask_iv - q.mid_iv) * 100.0) if q.ask_iv is not None else 0.0
            for q in grp
        ])
        ax.errorbar(
            k, mid, yerr=[lo_err, hi_err], fmt="o", markersize=4,
            color="#0f172a", ecolor="#94a3b8", elinewidth=1.3, capsize=2,
            label="OTM Bid/Ask/Mid IV", zorder=3,
        )

        # Deribit mark IV reference
        mark_k = [q.log_moneyness for q in grp if q.mark_iv is not None]
        mark_v = [q.mark_iv * 100.0 for q in grp if q.mark_iv is not None]
        if mark_k:
            ax.scatter(mark_k, mark_v, marker="x", s=24, color="#f59e0b",
                       label="Deribit Mark IV", zorder=4)

        k_line = np.linspace(min(k.min(), -0.5), max(k.max(), 0.5), 160)
        iv_line = s.implied_vol(k_line) * 100.0
        ax.plot(k_line, iv_line, color="#0ea5e9", linewidth=2.0, label="SVI Fit", zorder=2)

        ax.set_title(
            f"{s.expiry_utc[:10]} ({s.tte * 365:.0f}d) | RMSE {s.rmse_vol_bps:.0f} bps",
            fontsize=10, fontweight="bold",
        )
        ax.set_xlabel("Log-Moneyness k = ln(K/F)")
        ax.set_ylabel("Implied Vol (%)")

    for ax in flat_axes[n:]:
        ax.set_visible(False)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Calibrated Gatheral SVI Implied Volatility Smiles (Deribit BTC, OTM Quotes)",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_iv_surface_3d(
    slices: list[SVISlice],
    quotes: list[SurfaceQuote],
    png_path: Path,
    html_path: Path,
) -> None:
    """Save both static matplotlib 3D surface and interactive Plotly HTML.

    Restricts the rendered surface to expiries >= 5 days and log-moneyness
    [-0.55, 0.55] so ultra-short 1–2d extrapolated wings do not distort scale.
    """
    ordered = sorted([s for s in slices if s.tte * 365.0 >= 5.0], key=lambda s: s.tte)
    if len(ordered) < 2:
        ordered = sorted(slices, key=lambda s: s.tte)
    k_grid = np.linspace(-0.55, 0.55, 65)
    t_days = np.array([s.tte * 365.0 for s in ordered])
    K_mesh, T_mesh = np.meshgrid(k_grid, t_days)
    Z_iv = np.array([s.implied_vol(k_grid) * 100.0 for s in ordered])

    # Static matplotlib 3D PNG
    fig = plt.figure(figsize=(11, 6.8))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(K_mesh, T_mesh, Z_iv, cmap="viridis", alpha=0.88, edgecolor="none", antialiased=True)
    min_d = float(t_days.min())
    qk = np.array([q.log_moneyness for q in quotes if abs(q.log_moneyness) <= 0.55 and q.tte * 365.0 >= min_d])
    qt = np.array([q.tte * 365.0 for q in quotes if abs(q.log_moneyness) <= 0.55 and q.tte * 365.0 >= min_d])
    qv = np.array([q.mid_iv * 100.0 for q in quotes if abs(q.log_moneyness) <= 0.55 and q.tte * 365.0 >= min_d])
    ax.scatter(qk, qt, qv, color="#ef4444", s=10, alpha=0.82, label="Market OTM Mid IV")
    ax.set_xlabel("Log-Moneyness ln(K/F)", labelpad=8)
    ax.set_ylabel("Days to Expiry", labelpad=8)
    ax.set_zlabel("Implied Vol (%)", labelpad=8)
    ax.set_title("Deribit BTC SVI Implied Volatility Surface (≥ 5d Expiries)", fontsize=13, fontweight="bold", pad=12)
    ax.view_init(elev=25, azim=-126)
    fig.colorbar(surf, shrink=0.55, aspect=14, pad=0.08, label="IV (%)")
    ax.legend(loc="upper left", fontsize=9)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Interactive Plotly 3D HTML
    pfig = go.Figure(
        data=[
            go.Surface(x=k_grid, y=t_days, z=Z_iv, colorscale="Viridis", opacity=0.88, name="SVI Surface"),
            go.Scatter3d(
                x=qk, y=qt, z=qv, mode="markers",
                marker=dict(size=2.8, color="#ef4444", opacity=0.8),
                name="Market OTM Mid IV",
            ),
        ]
    )
    pfig.update_layout(
        title="Deribit BTC SVI Implied Volatility Surface (Interactive)",
        scene=dict(
            xaxis_title="Log-Moneyness ln(K/F)",
            yaxis_title="Days to Expiry",
            zaxis_title="Implied Vol (%)",
        ),
        margin=dict(l=0, r=0, b=0, t=45),
    )
    pfig.write_html(str(html_path), include_plotlyjs="cdn")


def plot_rnd(
    strikes: np.ndarray,
    rnd_pdf: np.ndarray,
    bs_pdf: np.ndarray,
    summary: DensitySummary,
    out_path: Path,
) -> None:
    """Breeden-Litzenberger risk-neutral density vs flat-vol Black-76 lognormal."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 5.4))

    fwd = summary.forward
    # Display zoomed range containing virtually all probability mass
    mask = (strikes >= 0.45 * fwd) & (strikes <= 1.75 * fwd)
    sx = strikes[mask] / 1000.0  # $k
    ry = rnd_pdf[mask] * 1000.0  # density per $1k
    by = bs_pdf[mask] * 1000.0

    ax.plot(sx, ry, color="#0ea5e9", linewidth=2.4, label="SVI Implied RND (Breeden-Litzenberger)")
    ax.plot(sx, by, color="#64748b", linewidth=1.8, linestyle="--",
            label=f"Flat-Vol Lognormal (ATM IV = {summary.atm_iv * 100:.1f}%)")

    crash_cut = 0.8 * fwd / 1000.0
    crash_mask = sx <= crash_cut
    ax.fill_between(
        sx[crash_mask], 0, ry[crash_mask], color="#ef4444", alpha=0.25,
        label=f"Left Tail ≤ -20% (RND {summary.prob_down_20pct_rnd:.1f}% vs BS {summary.prob_down_20pct_bs:.1f}%)",
    )
    ax.axvline(fwd / 1000.0, color="#0f172a", linewidth=1.1, linestyle=":", label=f"Forward F = ${fwd:,.0f}")

    ax.set_title(
        f"Implied RND Diagnostic (Truncated, Renormalized) — {summary.expiry_utc} ({summary.tte_days:.0f}d)\n"
        f"Integral {summary.integral:.4f} | Mean USD {summary.mean_usd:,.0f} vs F USD {summary.forward:,.0f} | "
        f"Skew {summary.skewness_rnd:+.2f}, Ex. Kurt {summary.excess_kurtosis_rnd:+.2f}",
        fontsize=10.6, fontweight="bold", pad=10,
    )
    ax.set_xlabel("Terminal BTC Price ($k)", fontsize=11)
    ax.set_ylabel("Risk-Neutral Probability Density (per $1k)", fontsize=11)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_arbitrage_and_residuals(
    static_findings: list[Finding],
    parity_findings: list[Finding],
    slices: list[SVISlice],
    quotes: list[SurfaceQuote],
    cal_checks: list[CalendarViolation],
    out_path: Path,
) -> None:
    """Two-panel diagnostic: static arbitrage counts + SVI fit residuals in vol bps."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Left: Static no-arbitrage audit summary (all checks incl. parity)
    all_f = static_findings + parity_findings
    checks = sorted({f.check for f in all_f})
    short_names = {
        "vertical_monotonicity": "Vertical\nMono",
        "vertical_upper_bound": "Vertical\nUpper Bd",
        "butterfly_convexity": "Butterfly\nConvexity",
        "inverse_put_call_parity": "Inverse\nParity",
    }
    mid_only = [sum(1 for f in all_f if f.check == c and f.status == "midpoint_only") for c in checks]
    exec_v = [sum(1 for f in all_f if f.check == c and f.status == "executable") for c in checks]
    x = np.arange(len(checks))
    w = 0.36
    b1 = ax1.bar(x - w / 2, mid_only, w, color="#f59e0b", label="Midpoint-only (not executable)")
    b2 = ax1.bar(x + w / 2, exec_v, w, color="#ef4444", label="Executable (bid/ask)")
    ax1.bar_label(b1, padding=2, fontsize=8.5)
    ax1.bar_label(b2, padding=2, fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_names.get(c, c) for c in checks], fontsize=9.5)
    ax1.set_ylabel("Number of Violations")
    ax1.set_title(
        f"Static Arbitrage Audit ({len(all_f)} checks)\nCalendar violations: "
        f"{sum(1 for c in cal_checks if not c.passed)}/{len(cal_checks)}",
        fontsize=11, fontweight="bold",
    )
    ax1.legend(frameon=True, fontsize=8.5)

    # Right: SVI calibration residuals in vol bps vs log-moneyness
    slice_map = {s.expiry_ms: s for s in slices}
    ks = []
    res_bps = []
    ttes = []
    for q in quotes:
        s = slice_map.get(q.expiry_ms)
        if s is None:
            continue
        iv_fit = float(s.implied_vol(q.log_moneyness))
        ks.append(q.log_moneyness)
        res_bps.append((iv_fit - q.mid_iv) * 10000.0)
        ttes.append(q.tte * 365.0)
    sc = ax2.scatter(ks, res_bps, c=ttes, cmap="viridis", s=16, alpha=0.8)
    ax2.axhline(0, color="#0f172a", linewidth=1.0, linestyle="--")
    fig.colorbar(sc, ax=ax2, label="Days to Expiry")
    overall_rmse = float(np.sqrt(np.mean(np.square(res_bps)))) if res_bps else 0.0
    ax2.set_title(
        f"SVI Fit Residuals Across All Expiries\nPooled RMSE: {overall_rmse:.1f} bps ({overall_rmse / 100.0:.2f} vol pp)",
        fontsize=11, fontweight="bold",
    )
    ax2.set_xlabel("Log-Moneyness ln(K/F)")
    ax2.set_ylabel("SVI IV − Market Mid IV (bps)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_greek_attribution(
    rows: list[GreekAttribution],
    label: str,
    out_path: Path,
) -> None:
    """Stacked bar decomposition of 1-day delta-hedged short ATM straddle P&L."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    x = np.arange(len(rows))
    labels = [f"{r.spot_shock_pct:+.1f}%" for r in rows]
    gamma = np.array([r.gamma_pnl for r in rows])
    theta = np.array([r.theta_pnl for r in rows])
    vega = np.array([r.vega_pnl for r in rows])
    resid = np.array([r.residual_pnl for r in rows])
    total = np.array([r.total_pnl for r in rows])

    # Positive & negative stacking cleanly
    w = 0.56
    ax.bar(x, theta, w, color="#10b981", label="Theta (Time Decay)")
    ax.bar(x, gamma, w, color="#ef4444", label="Gamma (Convexity Loss)")
    if np.any(np.abs(vega) > 1e-6):
        ax.bar(x, vega, w, bottom=np.where(vega >= 0, theta, gamma), color="#f59e0b", label="Vega (IV Move)")
    ax.plot(x, total, color="#0f172a", marker="o", linewidth=2.2, markersize=6,
            label="Modeled Black-76 P&L (excl. financing & fees)")

    for xi, tot in zip(x, total):
        sign = "+" if tot >= 0 else "-"
        txt = f"{sign}${abs(tot):,.0f}"
        y_off = 10 if tot >= 0 else -16
        ax.annotate(txt, (xi, tot), textcoords="offset points", xytext=(0, y_off),
                    ha="center", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75))

    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlabel("1-Day Forward Price Shock (%)", fontsize=11)
    ax.set_ylabel("P&L per 1 Short ATM Straddle (USD)", fontsize=11)
    ax.set_title(
        f"Modeled 1-Day Scenario: Delta-Hedged Short ATM Straddle ({label})\n"
        "Constant IV Black-76 repricing — excludes financing, spreads, and fees",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.legend(loc="lower center", ncol=3, frameon=True, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
