"""Empirical invariant verification tests: monotonicity, coverage, nesting, concurrency."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from src.invariants import verify_valuation_invariants
from src.market_simulator import generate_market_dataset
from src.metrics import evaluate_predictions
from src.models import CreditRating, LiquidityTier
from src.valuation_engine import IlliquidValuationEngine
from src.yield_curve import price_bond


@pytest.fixture(scope="module")
def fitted_engine_and_data():
    train_ds = generate_market_dataset(n_bonds=1000, seed=42, regime="normal")
    engine = IlliquidValuationEngine(random_state=42).fit(train_ds, cal_fraction=0.30)
    test_ds = generate_market_dataset(n_bonds=500, seed=2026, regime="normal")
    return engine, test_ds


def test_price_yield_strict_inverse_monotonicity(fitted_engine_and_data) -> None:
    _, test_ds = fitted_engine_and_data
    yields = np.linspace(0.03, 0.25, 12)
    for bond in test_ds.bonds[:30]:
        prices = [price_bond(bond, test_ds.valuation_date, float(y)).dirty_price for y in yields]
        assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))


def test_runtime_invariants_and_confidence_nesting(fitted_engine_and_data) -> None:
    engine, test_ds = fitted_engine_and_data
    results_by_level = {}
    for lvl in (0.50, 0.80, 0.90, 0.95):
        res = engine.predict_batch(test_ds.bonds, test_ds.curve, test_ds.valuation_date, lvl)
        inv = verify_valuation_invariants(test_ds.bonds, res, test_ds.valuation_date)
        assert inv.passed, f"Violations at {lvl}: {inv.violations[:5]}"
        results_by_level[lvl] = res

    # Strict nesting: 95% >= 90% >= 80% >= 50% interval on every single bond
    for i in range(len(test_ds.bonds)):
        r50 = results_by_level[0.50][i]
        r80 = results_by_level[0.80][i]
        r90 = results_by_level[0.90][i]
        r95 = results_by_level[0.95][i]
        assert r95.spread_low_bps <= r90.spread_low_bps <= r80.spread_low_bps <= r50.spread_low_bps + 1e-6
        assert r95.spread_high_bps >= r90.spread_high_bps >= r80.spread_high_bps >= r50.spread_high_bps - 1e-6


def test_liquidity_degradation_monotonicity(fitted_engine_and_data) -> None:
    engine, test_ds = fitted_engine_and_data
    base_illiquid = next(b for b in test_ds.bonds if b.classify_liquidity() == LiquidityTier.ILLIQUID)

    # Worsen staleness within ILLIQUID tier -> spread and interval width must not decrease
    stale_variants = [
        replace(base_illiquid, bond_id=f"STALE_{d}", days_since_last_trade=float(d))
        for d in (25.0, 45.0, 75.0, 110.0)
    ]
    stale_res = engine.predict_batch(stale_variants, test_ds.curve, test_ds.valuation_date, 0.90)
    spreads = [r.predicted_spread_bps for r in stale_res]
    widths = [r.spread_high_bps - r.spread_low_bps for r in stale_res]
    assert all(spreads[i] <= spreads[i + 1] + 1e-6 for i in range(len(spreads) - 1))
    assert all(widths[i] <= widths[i + 1] + 1e-6 for i in range(len(widths) - 1))

    # Worsen bid-ask spread within ILLIQUID tier
    ba_variants = [
        replace(base_illiquid, bond_id=f"BA_{ba}", bid_ask_bps=float(ba))
        for ba in (80.0, 120.0, 180.0, 250.0)
    ]
    ba_res = engine.predict_batch(ba_variants, test_ds.curve, test_ds.valuation_date, 0.90)
    ba_spreads = [r.predicted_spread_bps for r in ba_res]
    ba_widths = [r.spread_high_bps - r.spread_low_bps for r in ba_res]
    assert all(ba_spreads[i] <= ba_spreads[i + 1] + 1e-6 for i in range(len(ba_spreads) - 1))
    assert all(ba_widths[i] <= ba_widths[i + 1] + 1e-6 for i in range(len(ba_widths) - 1))


def test_out_of_sample_conformal_coverage_guarantee(fitted_engine_and_data) -> None:
    engine, test_ds = fitted_engine_and_data
    for nominal in (0.80, 0.90, 0.95):
        res = engine.predict_batch(test_ds.bonds, test_ds.curve, test_ds.valuation_date, nominal)
        metrics = evaluate_predictions(
            test_ds.bonds, res, test_ds.true_spreads_bps, test_ds.true_yields, test_ds.valuation_date
        )
        # Finite-sample tolerance (~3.5% on n=500)
        assert metrics.empirical_coverage >= nominal - 0.035
        # Illiquid intervals should be wider than liquid intervals on average
        assert metrics.tier_width_bps["illiquid"] > metrics.tier_width_bps["liquid"]


def test_thread_safe_deterministic_inference(fitted_engine_and_data) -> None:
    engine, test_ds = fitted_engine_and_data
    subset = test_ds.bonds[:60]
    ref = engine.predict_batch(subset, test_ds.curve, test_ds.valuation_date, 0.90)

    def _worker(_: int):
        return engine.predict_batch(subset, test_ds.curve, test_ds.valuation_date, 0.90)

    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(_worker, range(16)))

    for out in outputs:
        assert out == ref
