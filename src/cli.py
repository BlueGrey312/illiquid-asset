"""Command-line entry point for training, calibration, evaluation, and benchmarking."""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.invariants import verify_valuation_invariants
from src.market_simulator import (
    MarketDataset,
    generate_market_dataset,
    load_dataset_from_csv,
    save_dataset_to_csv,
)
from src.metrics import EvaluationMetrics, evaluate_predictions
from src.models import LiquidityTier
from src.valuation_engine import IlliquidValuationEngine


console = Console()


def _gaussian_baseline_coverage(
    train_ds: MarketDataset,
    test_ds: MarketDataset,
    engine: IlliquidValuationEngine,
    confidence_level: float = 0.90,
) -> tuple[float, float]:
    """Compare empirical coverage of naive homoscedastic Gaussian intervals vs CQR."""
    from scipy.stats import norm

    train_preds = engine.predict_batch(
        train_ds.bonds, train_ds.curve, train_ds.valuation_date, confidence_level
    )
    train_err = train_ds.true_spreads_bps - np.array([r.predicted_spread_bps for r in train_preds])
    sigma = float(np.std(train_err))
    z = float(norm.ppf(0.5 + 0.5 * confidence_level))

    test_preds = engine.predict_batch(
        test_ds.bonds, test_ds.curve, test_ds.valuation_date, confidence_level
    )
    pt = np.array([r.predicted_spread_bps for r in test_preds])
    covered = (test_ds.true_spreads_bps >= pt - z * sigma) & (
        test_ds.true_spreads_bps <= pt + z * sigma
    )
    return round(float(np.mean(covered)), 4), round(2.0 * z * sigma, 2)


def _export_results_csv(
    results: list,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append(
            {
                "bond_id": r.bond_id,
                "valuation_date": r.valuation_date.isoformat(),
                "liquidity_tier": r.liquidity_tier.value,
                "risk_free_yield": r.risk_free_yield,
                "predicted_spread_bps": r.predicted_spread_bps,
                "spread_low_bps": r.spread_low_bps,
                "spread_high_bps": r.spread_high_bps,
                "predicted_yield": r.predicted_yield,
                "clean_price_low": r.clean_price_low,
                "clean_price_point": r.clean_price_point,
                "clean_price_high": r.clean_price_high,
                "accrued_interest": r.accrued_interest,
                "modified_duration": r.modified_duration,
                "convexity": r.convexity,
                "dv01": r.dv01,
                "confidence_level": r.confidence_level,
                "confidence_score": r.confidence_score,
                "comp_count": r.comp_count,
                **r.attribution,
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def _run_benchmark(
    engine: IlliquidValuationEngine,
    dataset: MarketDataset,
) -> dict[str, float]:
    """Measure single-bond latency percentiles and batch throughput."""
    latencies_ms: list[float] = []
    sample_bonds = dataset.bonds[:200]
    for bond in sample_bonds:
        t0 = time.perf_counter()
        engine.predict_batch([bond], dataset.curve, dataset.valuation_date, 0.90)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_bonds = dataset.bonds[:500]
    t0 = time.perf_counter()
    engine.predict_batch(batch_bonds, dataset.curve, dataset.valuation_date, 0.90)
    batch_elapsed = max(time.perf_counter() - t0, 1e-9)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "single_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "single_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "single_p99_ms": round(float(np.percentile(arr, 99)), 3),
        "batch_500_ms": round(batch_elapsed * 1000.0, 2),
        "batch_throughput_bonds_per_sec": round(len(batch_bonds) / batch_elapsed, 1),
    }


def run_end_to_end(output_dir: Path = Path("outputs")) -> int:
    """Execute end-to-end training, conformal calibration, stress testing, and benchmarking."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        Panel.fit(
            "[bold cyan]Yubi Problem 2: Illiquid Asset Valuation & Uncertainty Calibration[/bold cyan]\n"
            "NSS Sovereign Curve + Comparable-Bond Matrix + Monotonic Asymmetric Mondrian CQR",
            border_style="cyan",
        )
    )

    # 1. Fit & calibrate
    t_fit0 = time.perf_counter()
    train_ds = generate_market_dataset(n_bonds=1400, seed=42, regime="normal")
    engine = IlliquidValuationEngine(random_state=42).fit(train_ds, cal_fraction=0.30)
    fit_ms = round((time.perf_counter() - t_fit0) * 1000.0, 1)

    # Save sample external CSV inputs for reproducibility
    save_dataset_to_csv(
        generate_market_dataset(n_bonds=250, seed=777, regime="normal"),
        output_dir / "sample_market",
    )

    # 2. Out-of-sample & stress evaluations
    shock_ds = generate_market_dataset(n_bonds=350, seed=9003, regime="credit_shock")
    scenarios = {
        "out_of_sample_normal": generate_market_dataset(n_bonds=600, seed=9001, regime="normal"),
        "stress_liquidity_freeze": generate_market_dataset(n_bonds=350, seed=9002, regime="liquidity_freeze"),
        "stress_credit_shock_cold": shock_ds,
        "stress_sparse_comps": generate_market_dataset(n_bonds=350, seed=9004, regime="sparse_comps"),
    }

    all_metrics: dict[str, dict] = {}
    invariant_failures = 0

    scenario_table = Table(title="Out-of-Sample & Adversarial Stress Evaluation (90% Nominal Coverage)")
    scenario_table.add_column("Scenario", style="bold", no_wrap=True)
    scenario_table.add_column("N", justify="right")
    scenario_table.add_column("Spread MAE (bps)", justify="right")
    scenario_table.add_column("Price MAE (% Par)", justify="right")
    scenario_table.add_column("Coverage", justify="right")
    scenario_table.add_column("Mean Width (bps)", justify="right")
    scenario_table.add_column("Winkler (bps)", justify="right")
    scenario_table.add_column("Invariants", justify="center")

    oos_results = []
    for name, ds in scenarios.items():
        results = engine.predict_batch(ds.bonds, ds.curve, ds.valuation_date, confidence_level=0.90)
        if name == "out_of_sample_normal":
            oos_results = results
        inv = verify_valuation_invariants(ds.bonds, results, ds.valuation_date)
        if not inv.passed:
            invariant_failures += len(inv.violations)
        metrics: EvaluationMetrics = evaluate_predictions(
            ds.bonds, results, ds.true_spreads_bps, ds.true_yields, ds.valuation_date
        )
        all_metrics[name] = {**asdict(metrics), "invariants_passed": inv.passed}

        inv_badge = "[green]PASS[/green]" if inv.passed else f"[red]FAIL ({len(inv.violations)})[/red]"
        scenario_table.add_row(
            name,
            str(metrics.n_samples),
            f"{metrics.spread_mae_bps:.2f}",
            f"{metrics.price_mae_pct_par:.4f}",
            f"{metrics.empirical_coverage * 100:.2f}%",
            f"{metrics.mean_width_bps:.1f}",
            f"{metrics.winkler_score_bps:.1f}",
            inv_badge,
        )

    # Evaluate live-adapted credit shock: observe ONLY liquid bonds, value illiquid/semi-liquid bonds
    live_liquid = [b for b in shock_ds.bonds if b.classify_liquidity() == LiquidityTier.LIQUID]
    illiquid_idx = [i for i, b in enumerate(shock_ds.bonds) if b.classify_liquidity() != LiquidityTier.LIQUID]
    illiquid_bonds = [shock_ds.bonds[i] for i in illiquid_idx]
    engine.adapt_to_live_market(live_liquid, shock_ds.curve, shock_ds.valuation_date)
    adapted_results = engine.predict_batch(illiquid_bonds, shock_ds.curve, shock_ds.valuation_date, 0.90)
    engine.reset_market_adaptation()

    inv_ad = verify_valuation_invariants(illiquid_bonds, adapted_results, shock_ds.valuation_date)
    if not inv_ad.passed:
        invariant_failures += len(inv_ad.violations)
    m_ad = evaluate_predictions(
        illiquid_bonds,
        adapted_results,
        shock_ds.true_spreads_bps[illiquid_idx],
        shock_ds.true_yields[illiquid_idx],
        shock_ds.valuation_date,
    )
    all_metrics["stress_credit_shock_adapted"] = {**asdict(m_ad), "invariants_passed": inv_ad.passed}
    scenario_table.add_row(
        "stress_credit_shock_adapted",
        str(m_ad.n_samples),
        f"{m_ad.spread_mae_bps:.2f}",
        f"{m_ad.price_mae_pct_par:.4f}",
        f"{m_ad.empirical_coverage * 100:.2f}%",
        f"{m_ad.mean_width_bps:.1f}",
        f"{m_ad.winkler_score_bps:.1f}",
        "[green]PASS[/green]" if inv_ad.passed else f"[red]FAIL ({len(inv_ad.violations)})[/red]",
    )

    console.print(scenario_table)

    # 3. Calibration curve across confidence levels
    oos_ds = scenarios["out_of_sample_normal"]
    cal_table = Table(title="Multi-Level Calibration Curve (Out-of-Sample Normal)")
    cal_table.add_column("Nominal Level", justify="right")
    cal_table.add_column("Empirical Coverage", justify="right")
    cal_table.add_column("Gap", justify="right")
    cal_table.add_column("Liquid Cov / Width", justify="right")
    cal_table.add_column("Illiquid Cov / Width", justify="right")

    cal_curve_summary: list[dict] = []
    for level in (0.50, 0.80, 0.90, 0.95):
        res_lvl = engine.predict_batch(oos_ds.bonds, oos_ds.curve, oos_ds.valuation_date, confidence_level=level)
        m_lvl = evaluate_predictions(
            oos_ds.bonds, res_lvl, oos_ds.true_spreads_bps, oos_ds.true_yields, oos_ds.valuation_date
        )
        cal_curve_summary.append(
            {
                "nominal": level,
                "empirical": m_lvl.empirical_coverage,
                "gap": m_lvl.coverage_gap,
                "mean_width_bps": m_lvl.mean_width_bps,
                "tier_coverage": m_lvl.tier_coverage,
                "tier_width_bps": m_lvl.tier_width_bps,
            }
        )
        liq_str = (
            f"{m_lvl.tier_coverage.get('liquid', 0.0)*100:.1f}% / "
            f"{m_lvl.tier_width_bps.get('liquid', 0.0):.0f}bps"
        )
        ill_str = (
            f"{m_lvl.tier_coverage.get('illiquid', 0.0)*100:.1f}% / "
            f"{m_lvl.tier_width_bps.get('illiquid', 0.0):.0f}bps"
        )
        cal_table.add_row(
            f"{level * 100:.0f}%",
            f"{m_lvl.empirical_coverage * 100:.2f}%",
            f"{m_lvl.coverage_gap * 100:+.2f}%",
            liq_str,
            ill_str,
        )

    console.print(cal_table)

    # 4. Gaussian baseline comparison + latency benchmark
    gauss_cov, gauss_width = _gaussian_baseline_coverage(train_ds, oos_ds, engine, 0.90)
    bench = _run_benchmark(engine, oos_ds)
    total_sec = round(time.perf_counter() - t_start, 2)

    _export_results_csv(oos_results, output_dir / "valuations_sample.csv")
    summary = {
        "fit_and_calibrate_ms": fit_ms,
        "total_runtime_sec": total_sec,
        "gaussian_baseline_90_coverage": gauss_cov,
        "gaussian_baseline_90_width_bps": gauss_width,
        "benchmarks": bench,
        "scenarios": all_metrics,
        "calibration_curve": cal_curve_summary,
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    console.print(
        Panel(
            f"[bold]Fit & Calibration:[/bold] {fit_ms:.1f} ms | "
            f"[bold]Single-Bond Latency (P50 / P95 / P99):[/bold] "
            f"{bench['single_p50_ms']} / {bench['single_p95_ms']} / {bench['single_p99_ms']} ms | "
            f"[bold]Batch Throughput:[/bold] {bench['batch_throughput_bonds_per_sec']} bonds/s\n"
            f"[bold]90% Naive Gaussian Coverage:[/bold] {gauss_cov * 100:.2f}% (width {gauss_width} bps) vs "
            f"[bold green]Mondrian CQR:[/bold green] {all_metrics['out_of_sample_normal']['empirical_coverage'] * 100:.2f}%\n"
            f"[bold]Artifacts written to:[/bold] {output_dir.resolve()} (Total time: {total_sec}s)",
            title="Runtime & Calibration Summary",
            border_style="green" if invariant_failures == 0 else "red",
        )
    )
    return 0 if invariant_failures == 0 else 1


def run_evaluate_csv(
    bonds_csv: Path,
    curve_csv: Path | None,
    confidence: float,
    output_csv: Path,
) -> int:
    """Fit on reference universe and value an external CSV bond portfolio."""
    train_ds = generate_market_dataset(n_bonds=1200, seed=42, regime="normal")
    engine = IlliquidValuationEngine(random_state=42).fit(train_ds, cal_fraction=0.30)

    eval_ds = load_dataset_from_csv(bonds_csv, curve_csv, valuation_date=date(2026, 12, 4))
    results = engine.predict_batch(
        eval_ds.bonds, eval_ds.curve, eval_ds.valuation_date, confidence_level=confidence
    )
    inv = verify_valuation_invariants(eval_ds.bonds, results, eval_ds.valuation_date)
    _export_results_csv(results, output_csv)
    console.print(
        f"Valued {len(results)} bonds -> {output_csv} | Invariants passed: {inv.passed}"
    )
    if not np.all(np.isnan(eval_ds.true_spreads_bps)):
        m = evaluate_predictions(
            eval_ds.bonds, results, eval_ds.true_spreads_bps, eval_ds.true_yields, eval_ds.valuation_date
        )
        console.print(
            f"Spread MAE: {m.spread_mae_bps:.2f} bps | "
            f"Price MAE: {m.price_mae_pct_par:.4f}% | "
            f"Empirical Coverage: {m.empirical_coverage * 100:.2f}%"
        )
    return 0 if inv.passed else 1


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch execution."""
    parser = argparse.ArgumentParser(
        prog="yubi-illiquid-valuation",
        description="Illiquid Fixed-Income Valuation & Uncertainty Calibration Engine",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    run_p = sub.add_parser("run", help="Run full end-to-end calibration, stress tests, and benchmarks.")
    run_p.add_argument("--output-dir", type=Path, default=Path("outputs"))

    eval_p = sub.add_parser("evaluate", help="Value an external CSV portfolio.")
    eval_p.add_argument("--bonds", type=Path, required=True)
    eval_p.add_argument("--curve", type=Path, default=None)
    eval_p.add_argument("--confidence", type=float, default=0.90)
    eval_p.add_argument("--output", type=Path, default=Path("outputs/evaluated_bonds.csv"))

    sub.add_parser("benchmark", help="Run latency and throughput benchmark.")

    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "run":
        return run_end_to_end(output_dir=getattr(args, "output_dir", Path("outputs")))
    if cmd == "evaluate":
        return run_evaluate_csv(args.bonds, args.curve, args.confidence, args.output)
    if cmd == "benchmark":
        train_ds = generate_market_dataset(n_bonds=1000, seed=42, regime="normal")
        engine = IlliquidValuationEngine(random_state=42).fit(train_ds)
        test_ds = generate_market_dataset(n_bonds=500, seed=101, regime="normal")
        console.print_json(json.dumps(_run_benchmark(engine, test_ds)))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
