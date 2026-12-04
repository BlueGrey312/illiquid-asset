"""Unit tests for day-count conventions, cash-flow schedules, NSS curve, and DCF pricer."""

from datetime import date

import numpy as np
import pytest

from src.daycount import build_cash_flow_schedule, year_fraction
from src.models import BondSpec, CreditRating, DayCountConvention, Sector
from src.yield_curve import NSSYieldCurve, price_bond, yield_from_clean_price


def _sample_bond(**overrides) -> BondSpec:
    defaults = dict(
        bond_id="TEST001",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.085,
        coupon_freq=2,
        face_value=100.0,
        rating=CreditRating.AA,
        sector=Sector.BANKING,
        day_count=DayCountConvention.ACT_365F,
    )
    defaults.update(overrides)
    return BondSpec(**defaults)


def test_day_count_conventions() -> None:
    d1 = date(2024, 1, 1)  # 2024 is a leap year
    d2 = date(2025, 1, 1)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(366.0 / 365.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(366.0 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(1.0)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == pytest.approx(1.0)
    assert year_fraction(d2, d1, DayCountConvention.ACT_365F) == 0.0


def test_thirty_360_end_of_month_rule() -> None:
    d1 = date(2025, 1, 31)
    d2 = date(2025, 3, 31)
    # d1=30, d2=30 -> (60 + 0) / 360 = 1/6
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == pytest.approx(60.0 / 360.0)


def test_amortizing_and_zero_coupon_schedules() -> None:
    val_dt = date(2026, 4, 15)
    bullet = _sample_bond(amortizing=False)
    ev_b, acc_b = build_cash_flow_schedule(bullet, val_dt)
    assert sum(e.principal_amount for e in ev_b) == pytest.approx(100.0)
    assert 0.0 < acc_b < ev_b[0].coupon_amount

    amort = _sample_bond(amortizing=True)
    ev_a, _ = build_cash_flow_schedule(amort, val_dt)
    # Remaining principal over remaining periods equals initial outstanding at accrual start
    assert sum(e.principal_amount for e in ev_a) == pytest.approx(60.0, abs=1e-6)
    assert ev_a[0].principal_amount > 0.0

    zcb = _sample_bond(coupon_rate=0.0, coupon_freq=0)
    ev_z, acc_z = build_cash_flow_schedule(zcb, val_dt)
    assert len(ev_z) == 1
    assert acc_z == 0.0
    assert ev_z[0].total_amount == pytest.approx(100.0)


def test_matured_bond_raises() -> None:
    bond = _sample_bond(maturity_date=date(2026, 1, 1))
    with pytest.raises(ValueError, match="matured"):
        build_cash_flow_schedule(bond, date(2026, 1, 1))


def test_price_yield_roundtrip_and_analytical_sensitivities() -> None:
    val_dt = date(2026, 4, 15)
    bond = _sample_bond()
    target_y = 0.09125
    priced = price_bond(bond, val_dt, target_y)
    recovered_y = yield_from_clean_price(bond, val_dt, priced.clean_price)
    assert recovered_y == pytest.approx(target_y, abs=1e-7)

    # Check analytical modified duration & convexity vs central finite difference
    eps = 1e-5
    p_up = price_bond(bond, val_dt, target_y + eps).dirty_price
    p_dn = price_bond(bond, val_dt, target_y - eps).dirty_price
    fd_mod_dur = -(p_up - p_dn) / (2.0 * eps * priced.dirty_price)
    fd_conv = (p_up - 2.0 * priced.dirty_price + p_dn) / (eps * eps * priced.dirty_price)

    assert priced.modified_duration == pytest.approx(fd_mod_dur, rel=1e-4)
    assert priced.convexity == pytest.approx(fd_conv, rel=1e-3)
    assert priced.dv01 == pytest.approx(priced.dirty_price * priced.modified_duration * 1e-4, rel=1e-6)


def test_nss_curve_fitting_and_short_end_limit() -> None:
    true_curve = NSSYieldCurve(0.072, -0.012, 0.008, 0.002, 1.6, 5.0)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0])
    yields = np.asarray(true_curve.rate(tenors))
    fitted = NSSYieldCurve.fit(tenors, yields)
    assert np.max(np.abs(np.asarray(fitted.rate(tenors)) - yields)) < 1e-4
    # Near-zero limit should remain finite and close to beta0 + beta1
    assert np.isfinite(fitted.rate(1e-7))
