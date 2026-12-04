"""Quantitative evaluation metrics for point accuracy and uncertainty calibration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from src.models import BondSpec, LiquidityTier, ValuationResult
from src.yield_curve import price_bond


@dataclass(frozen=True)
class EvaluationMetrics:
    """Comprehensive point valuation and uncertainty calibration metrics."""

    n_samples: int
    confidence_level: float
    spread_mae_bps: float
    spread_rmse_bps: float
    price_mae_pct_par: float
    price_rmse_pct_par: float
    spread_r2: float
    empirical_coverage: float
    coverage_gap: float
    mean_width_bps: float
    mean_width_pct_par: float
    winkler_score_bps: float
    pinball_loss_bps: float
    tier_coverage: dict[str, float]
    tier_width_bps: dict[str, float]


def evaluate_predictions(
    bonds: list[BondSpec],
    results: list[ValuationResult],
    true_spreads_bps: np.ndarray,
    true_yields: np.ndarray,
    valuation_date: date,
) -> EvaluationMetrics:
    """Compute point error, coverage, sharpness, Winkler score, and pinball loss."""
    if len(bonds) != len(results) or len(bonds) != len(true_spreads_bps):
        raise ValueError("Input arrays must have identical length.")

    n = len(bonds)
    conf_level = results[0].confidence_level if n > 0 else 0.90
    alpha = 1.0 - conf_level

    pred_s = np.array([r.predicted_spread_bps for r in results], dtype=np.float64)
    low_s = np.array([r.spread_low_bps for r in results], dtype=np.float64)
    high_s = np.array([r.spread_high_bps for r in results], dtype=np.float64)

    pred_p = np.array([r.clean_price_point for r in results], dtype=np.float64)
    low_p = np.array([r.clean_price_low for r in results], dtype=np.float64)
    high_p = np.array([r.clean_price_high for r in results], dtype=np.float64)

    true_p = np.array(
        [
            price_bond(b, valuation_date, float(y)).clean_price
            for b, y in zip(bonds, true_yields)
        ],
        dtype=np.float64,
    )

    err_s = true_spreads_bps - pred_s
    err_p = true_p - pred_p

    ss_res = float(np.sum(err_s**2))
    ss_tot = float(np.sum((true_spreads_bps - np.mean(true_spreads_bps)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    covered = (true_spreads_bps >= low_s) & (true_spreads_bps <= high_s)
    emp_cov = float(np.mean(covered))

    widths_bps = np.maximum(high_s - low_s, 0.0)
    widths_par = np.maximum(high_p - low_p, 0.0)

    # Winkler interval score: width + (2/alpha) * distance outside interval
    under = np.maximum(low_s - true_spreads_bps, 0.0)
    over = np.maximum(true_spreads_bps - high_s, 0.0)
    winkler = widths_bps + (2.0 / max(alpha, 1e-6)) * (under + over)

    # Average pinball loss across lower (alpha/2) and upper (1 - alpha/2) quantiles
    q_lo = alpha / 2.0
    q_hi = 1.0 - alpha / 2.0
    loss_lo = np.maximum(q_lo * (true_spreads_bps - low_s), (q_lo - 1.0) * (true_spreads_bps - low_s))
    loss_hi = np.maximum(q_hi * (true_spreads_bps - high_s), (q_hi - 1.0) * (true_spreads_bps - high_s))
    pinball = 0.5 * (loss_lo + loss_hi)

    tier_cov: dict[str, float] = {}
    tier_width: dict[str, float] = {}
    tiers = [r.liquidity_tier for r in results]
    for tier in LiquidityTier:
        mask = np.array([t == tier for t in tiers], dtype=bool)
        if np.any(mask):
            tier_cov[tier.value] = round(float(np.mean(covered[mask])), 4)
            tier_width[tier.value] = round(float(np.mean(widths_bps[mask])), 2)

    return EvaluationMetrics(
        n_samples=n,
        confidence_level=conf_level,
        spread_mae_bps=round(float(np.mean(np.abs(err_s))), 2),
        spread_rmse_bps=round(float(np.sqrt(np.mean(err_s**2))), 2),
        price_mae_pct_par=round(float(np.mean(np.abs(err_p))), 4),
        price_rmse_pct_par=round(float(np.sqrt(np.mean(err_p**2))), 4),
        spread_r2=round(r2, 4),
        empirical_coverage=round(emp_cov, 4),
        coverage_gap=round(emp_cov - conf_level, 4),
        mean_width_bps=round(float(np.mean(widths_bps)), 2),
        mean_width_pct_par=round(float(np.mean(widths_par)), 4),
        winkler_score_bps=round(float(np.mean(winkler)), 2),
        pinball_loss_bps=round(float(np.mean(pinball)), 2),
        tier_coverage=tier_cov,
        tier_width_bps=tier_width,
    )
