"""Nelson-Siegel-Svensson yield curve fitter and deterministic DCF bond pricer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq, least_squares

from src.daycount import build_cash_flow_schedule
from src.models import BondSpec, CashFlowEvent


@dataclass(frozen=True)
class NSSYieldCurve:
    """Nelson-Siegel-Svensson parametric sovereign zero/par yield curve."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def rate(self, maturities: float | np.ndarray) -> float | np.ndarray:
        """Evaluate annualized sovereign yield (decimal) for tenor(s) in years."""
        t = np.asarray(maturities, dtype=np.float64)
        scalar = t.ndim == 0
        t_safe = np.maximum(t, 1e-6)

        x1 = t_safe / max(self.tau1, 1e-4)
        x2 = t_safe / max(self.tau2, 1e-4)

        # Numerically stable (1 - exp(-x)) / x using expm1
        f1 = np.where(x1 < 1e-5, 1.0 - 0.5 * x1, -np.expm1(-x1) / x1)
        f2 = f1 - np.exp(-x1)

        g1 = np.where(x2 < 1e-5, 1.0 - 0.5 * x2, -np.expm1(-x2) / x2)
        g2 = g1 - np.exp(-x2)

        y = self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * g2
        y = np.clip(y, 1e-4, 0.50)
        return float(y) if scalar else y

    @classmethod
    def fit(
        cls,
        tenors: np.ndarray,
        yields: np.ndarray,
    ) -> NSSYieldCurve:
        """Fit NSS parameters to observed sovereign benchmark tenors and yields."""
        tenors_arr = np.asarray(tenors, dtype=np.float64)
        yields_arr = np.asarray(yields, dtype=np.float64)
        if len(tenors_arr) < 4:
            raise ValueError("At least 4 benchmark tenors are required to fit NSS curve.")

        long_end = float(yields_arr[np.argmax(tenors_arr)])
        short_end = float(yields_arr[np.argmin(tenors_arr)])
        x0 = np.array([long_end, short_end - long_end, 0.0, 0.0, 1.5, 5.0])
        lower = np.array([0.001, -0.15, -0.20, -0.20, 0.15, 0.5])
        upper = np.array([0.25, 0.15, 0.20, 0.20, 15.0, 30.0])

        def residuals(params: np.ndarray) -> np.ndarray:
            curve = cls(*params.tolist())
            return np.asarray(curve.rate(tenors_arr)) - yields_arr

        res = least_squares(residuals, x0=x0, bounds=(lower, upper), max_nfev=300)
        return cls(*res.x.tolist())


@dataclass(frozen=True)
class PricedCashFlows:
    """Analytical valuation and risk sensitivities at a given yield."""

    dirty_price: float
    clean_price: float
    accrued_interest: float
    modified_duration: float
    convexity: float
    dv01: float


def price_from_schedule(
    events: list[CashFlowEvent],
    accrued_interest: float,
    annual_yield: float,
    compounding_freq: int,
) -> PricedCashFlows:
    """Compute dirty/clean price, modified duration, convexity, and DV01 deterministically."""
    if not events:
        raise ValueError("Cash flow schedule cannot be empty.")

    freq = compounding_freq if compounding_freq > 0 else 2
    # Guard against unphysical negative yields below -freq * 0.99
    y_safe = max(float(annual_yield), -freq * 0.95)
    base = 1.0 + y_safe / freq

    times = np.array([ev.time_years for ev in events], dtype=np.float64)
    cfs = np.array([ev.total_amount for ev in events], dtype=np.float64)

    exponents = freq * times
    discounts = np.power(base, -exponents)
    pvs = cfs * discounts

    dirty = float(np.sum(pvs))
    clean = max(dirty - accrued_interest, 0.0)

    if dirty <= 1e-12:
        return PricedCashFlows(
            dirty_price=0.0,
            clean_price=0.0,
            accrued_interest=accrued_interest,
            modified_duration=0.0,
            convexity=0.0,
            dv01=0.0,
        )

    # Exact analytical first and second derivatives w.r.t. periodic yield y
    # d/dy (1 + y/f)^(-f*t) = -(t / (1 + y/f)) * (1 + y/f)^(-f*t)
    # d^2/dy^2 (1 + y/f)^(-f*t) = t*(t + 1/f)/(1 + y/f)^2 * (1 + y/f)^(-f*t)
    mod_dur = float(np.sum(pvs * times) / (dirty * base))
    convexity = float(
        np.sum(pvs * times * (times + 1.0 / freq)) / (dirty * base * base)
    )
    dv01 = dirty * mod_dur * 1e-4

    return PricedCashFlows(
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued_interest,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def price_bond(
    bond: BondSpec,
    valuation_date: date,
    annual_yield: float,
) -> PricedCashFlows:
    """Build schedule and price a BondSpec at the specified annual yield."""
    events, accrued = build_cash_flow_schedule(bond, valuation_date)
    freq = bond.coupon_freq if bond.coupon_freq > 0 else 2
    return price_from_schedule(events, accrued, annual_yield, freq)


def yield_from_clean_price(
    bond: BondSpec,
    valuation_date: date,
    target_clean_price: float,
) -> float:
    """Invert clean price to yield-to-maturity using bracketed Brent root-finding."""
    events, accrued = build_cash_flow_schedule(bond, valuation_date)
    freq = bond.coupon_freq if bond.coupon_freq > 0 else 2
    target_dirty = target_clean_price + accrued

    def obj(y: float) -> float:
        return price_from_schedule(events, accrued, y, freq).dirty_price - target_dirty

    return float(brentq(obj, -0.10, 1.50, xtol=1e-9, maxiter=100))
