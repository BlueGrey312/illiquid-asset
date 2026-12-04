"""Runtime and audit invariant verification for illiquid bond valuations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math

from src.daycount import build_cash_flow_schedule
from src.models import BondSpec, ValuationResult


@dataclass(frozen=True)
class InvariantReport:
    """Summary of invariant checks across a batch of ValuationResult objects."""

    total_checked: int
    violations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Return True iff zero invariant violations occurred."""
        return len(self.violations) == 0


def verify_valuation_invariants(
    bonds: list[BondSpec],
    results: list[ValuationResult],
    valuation_date: date,
) -> InvariantReport:
    """Verify mathematical, financial, and interval-ordering invariants on every prediction."""
    if len(bonds) != len(results):
        return InvariantReport(
            total_checked=len(results),
            violations=(f"Length mismatch: {len(bonds)} bonds vs {len(results)} results.",),
        )

    violations: list[str] = []
    for bond, res in zip(bonds, results):
        bid = bond.bond_id
        numeric_fields = (
            res.risk_free_yield,
            res.predicted_spread_bps,
            res.spread_low_bps,
            res.spread_high_bps,
            res.predicted_yield,
            res.yield_low,
            res.yield_high,
            res.clean_price_point,
            res.dirty_price_point,
            res.accrued_interest,
            res.clean_price_low,
            res.clean_price_high,
            res.modified_duration,
            res.convexity,
            res.dv01,
            res.confidence_score,
        )
        if any(not math.isfinite(val) for val in numeric_fields):
            violations.append(f"{bid}: Non-finite numeric value detected.")
            continue

        # 1. Ordering in spread, yield, and price space
        if not (res.spread_low_bps <= res.predicted_spread_bps <= res.spread_high_bps + 1e-6):
            violations.append(
                f"{bid}: Spread ordering violated "
                f"({res.spread_low_bps} <= {res.predicted_spread_bps} <= {res.spread_high_bps})."
            )

        if not (res.yield_low <= res.predicted_yield <= res.yield_high + 1e-6):
            violations.append(
                f"{bid}: Yield ordering violated "
                f"({res.yield_low} <= {res.predicted_yield} <= {res.yield_high})."
            )

        if not (res.clean_price_low <= res.clean_price_point <= res.clean_price_high + 1e-4):
            violations.append(
                f"{bid}: Price ordering violated "
                f"({res.clean_price_low} <= {res.clean_price_point} <= {res.clean_price_high})."
            )

        # 2. Physical positivity and undiscounted cash-flow upper bound
        events, _ = build_cash_flow_schedule(bond, valuation_date)
        undiscounted_sum = sum(ev.total_amount for ev in events)
        if res.dirty_price_point <= 0.0:
            violations.append(f"{bid}: Non-positive dirty price {res.dirty_price_point}.")
        if res.predicted_yield > 0.0 and res.dirty_price_point > undiscounted_sum + 1e-3:
            violations.append(
                f"{bid}: Dirty price {res.dirty_price_point} exceeds undiscounted CFs {undiscounted_sum:.4f}."
            )
        if res.clean_price_point > res.dirty_price_point + 1e-4:
            violations.append(f"{bid}: Clean price exceeds dirty price.")

        # 3. Risk sensitivities & confidence bounds
        if res.modified_duration < 0.0 or res.convexity < 0.0 or res.dv01 < 0.0:
            violations.append(f"{bid}: Negative risk sensitivity detected.")
        if not (0.0 <= res.confidence_score <= 100.0):
            violations.append(f"{bid}: Confidence score {res.confidence_score} out of [0, 100].")

    return InvariantReport(total_checked=len(results), violations=tuple(violations))
