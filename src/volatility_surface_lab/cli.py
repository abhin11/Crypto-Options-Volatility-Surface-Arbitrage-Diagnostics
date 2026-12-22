"""Command line entry points for capture, audit, and full surface pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .arbitrage import check_chain, check_put_call_parity
from .chain import collect, normalize, save_snapshot
from .density import compute_rnd
from .greeks_pnl import straddle_scenario_grid
from .plots import (
    plot_arbitrage_and_residuals,
    plot_greek_attribution,
    plot_iv_surface_3d,
    plot_rnd,
    plot_svi_smiles,
)
from .svi import calibrate_surface


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _run_audit(snapshot_path: Path, out_dir: Path) -> tuple[list, list, list, list]:
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    quotes, rejected = normalize(snapshot)
    findings = check_chain(quotes)
    parity = check_put_call_parity(quotes)
    stem = snapshot_path.stem

    if quotes:
        write_csv(out_dir / f"{stem}_quotes.csv", [q.as_row() for q in quotes], list(quotes[0].as_row()))
    if rejected:
        write_csv(out_dir / f"{stem}_rejected.csv", rejected, ["instrument_name", "reason"])
    all_findings = findings + parity
    if all_findings:
        write_csv(
            out_dir / f"{stem}_findings.csv",
            [f.as_row() for f in all_findings],
            list(all_findings[0].as_row()),
        )
    return quotes, rejected, findings, parity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vsl", description="Deribit option-chain & SVI volatility surface lab")
    commands = parser.add_subparsers(dest="command", required=True)

    capture = commands.add_parser("capture", help="Download and save one live chain sweep")
    capture.add_argument("--currency", choices=["BTC", "ETH"], default="BTC")
    capture.add_argument("--output", type=Path, default=Path("data/raw"))

    audit = commands.add_parser("audit", help="Normalize and run static arbitrage + parity checks")
    audit.add_argument("snapshot", type=Path)
    audit.add_argument("--output", type=Path, default=Path("data/processed"))

    surface = commands.add_parser(
        "surface",
        help="Full pipeline: audit -> Black-76 IV -> SVI calibration -> RND -> Greek stress -> charts",
    )
    surface.add_argument("snapshot", type=Path)
    surface.add_argument("--output", type=Path, default=Path("data/processed"))
    surface.add_argument("--results", type=Path, default=Path("results"))
    surface.add_argument("--max-rel-spread", type=float, default=0.25)
    surface.add_argument("--target-rnd-days", type=float, default=38.0)

    args = parser.parse_args(argv)

    if args.command == "capture":
        path = save_snapshot(collect(args.currency), args.output)
        print(f"Saved {path}")
        return 0

    if args.command == "audit":
        quotes, rejected, findings, parity = _run_audit(args.snapshot, args.output)
        c_static = Counter(f.status for f in findings)
        c_parity = Counter(f.status for f in parity)
        print(f"Valid quotes: {len(quotes)}; rejected: {len(rejected)}")
        print(f"Shape checks ({len(findings)}): executable={c_static['executable']}, midpoint_only={c_static['midpoint_only']}")
        print(f"Inverse parity ({len(parity)}): executable={c_parity['executable']}, midpoint_only={c_parity['midpoint_only']}")
        print(f"Results: {args.output.resolve()}")
        return 0

    # ── Full Stage 2–3 Pipeline (`vsl surface`) ────────────────────────────
    quotes, rejected, findings, parity = _run_audit(args.snapshot, args.output)
    c_all = Counter(f.status for f in findings + parity)
    print(f"1. Audit: {len(quotes)} valid quotes, {len(rejected)} rejected, "
          f"{len(findings) + len(parity)} checks (executable={c_all['executable']}, midpoint_only={c_all['midpoint_only']})")

    slices, used_quotes, cal_checks = calibrate_surface(
        quotes, max_rel_spread=args.max_rel_spread
    )
    if not slices:
        print("No expiries had enough liquid OTM quotes for SVI calibration.")
        return 1

    res_dir: Path = args.results
    res_dir.mkdir(parents=True, exist_ok=True)
    write_csv(res_dir / "svi_slices.csv", [s.as_row() for s in slices], list(slices[0].as_row()))
    if cal_checks:
        write_csv(res_dir / "calendar_checks.csv", [c.as_row() for c in cal_checks], list(cal_checks[0].as_row()))

    slice_map = {s.expiry_ms: s for s in slices}
    pooled_errs = [
        (float(slice_map[q.expiry_ms].implied_vol(q.log_moneyness)) - q.mid_iv) * 10000.0
        for q in used_quotes if q.expiry_ms in slice_map
    ]
    pooled_rmse = float(np.sqrt(np.mean(np.square(pooled_errs)))) if pooled_errs else 0.0
    expiry_rmse = float(np.sqrt(np.mean([s.rmse_vol_bps ** 2 for s in slices])))
    n_bfly_ok = sum(1 for s in slices if s.butterfly_ok)
    n_cal_ok = sum(1 for c in cal_checks if c.passed)
    print(f"2. SVI Surface: {len(slices)} expiries calibrated from {len(used_quotes)} OTM quotes "
          f"| pooled RMSE={pooled_rmse:.1f} bps ({pooled_rmse / 100.0:.2f} vol pp; equal-expiry={expiry_rmse:.1f} bps) "
          f"| butterfly-pass={n_bfly_ok}/{len(slices)} | calendar-pass={n_cal_ok}/{len(cal_checks)}")

    # Select expiry closest to target_rnd_days for RND & Greek stress analysis
    target_slice = min(slices, key=lambda s: abs(s.tte * 365.0 - args.target_rnd_days))
    strikes, rnd_pdf, bs_pdf, rnd_sum = compute_rnd(target_slice)
    write_csv(res_dir / "rnd_summary.csv", [rnd_sum.as_row()], list(rnd_sum.as_row()))
    print(f"3. Breeden-Litzenberger RND ({rnd_sum.expiry_utc}, {rnd_sum.tte_days:.0f}d): "
          f"integral={rnd_sum.integral:.4f}, mean=${rnd_sum.mean_usd:,.0f} vs F=${rnd_sum.forward:,.0f}, "
          f"skew={rnd_sum.skewness_rnd:+.3f}, P(down ≥20%)={rnd_sum.prob_down_20pct_rnd:.2f}% vs BS {rnd_sum.prob_down_20pct_bs:.2f}%")

    # Delta-hedged short ATM straddle 1-day scenario stress grid (snapshot demo)
    atm_iv = float(target_slice.implied_vol(0.0))
    greek_rows = straddle_scenario_grid(
        forward=target_slice.forward,
        strike=target_slice.forward,
        tte=target_slice.tte,
        sigma=atm_iv,
        dt_days=1.0,
        position=-1.0,
        vol_shock_pts=0.0,
    )
    write_csv(res_dir / "greek_straddle_stress.csv", [r.as_row() for r in greek_rows], list(greek_rows[0].as_row()))
    print(f"4. Greek Scenario Stress: Short ATM straddle @ F=${target_slice.forward:,.0f}, "
          f"IV={atm_iv * 100:.1f}%, 1-day flat-move theta≈+${greek_rows[3].theta_pnl:,.2f}")

    # Generate all showcase charts
    plot_svi_smiles(slices, used_quotes, res_dir / "01_iv_smiles_svi.png")
    plot_iv_surface_3d(slices, used_quotes, res_dir / "02_iv_surface_3d.png", res_dir / "02_iv_surface_3d.html")
    plot_rnd(strikes, rnd_pdf, bs_pdf, rnd_sum, res_dir / "03_risk_neutral_density.png")
    plot_arbitrage_and_residuals(findings, parity, slices, used_quotes, cal_checks, res_dir / "04_arbitrage_and_residuals.png")
    plot_greek_attribution(
        greek_rows,
        f"{rnd_sum.expiry_utc}, {rnd_sum.tte_days:.0f}d, IV={atm_iv * 100:.1f}%",
        res_dir / "05_greek_pnl_stress.png",
    )
    print(f"5. Saved 5 PNG charts + interactive 3D HTML + CSV tables to {res_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
