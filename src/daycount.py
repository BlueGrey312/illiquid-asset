"""Deterministic day-count fractions, accrued interest, and cash-flow schedule builder."""

from __future__ import annotations

import calendar
from datetime import date

from src.models import BondSpec, CashFlowEvent, DayCountConvention


def _is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def _add_months(dt: date, months: int) -> date:
    """Shift a date by an exact number of calendar months, clamping to month-end."""
    total_months = dt.year * 12 + (dt.month - 1) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(dt.day, max_day))


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention = DayCountConvention.ACT_365F,
) -> float:
    """Compute exact year fraction between two dates under the chosen convention."""
    if end <= start:
        return 0.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.THIRTY_360_US:
        d1 = min(start.day, 30)
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        days = (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        )
        return max(days, 0) / 360.0

    if convention == DayCountConvention.ACT_ACT_ISDA:
        if start.year == end.year:
            denom = 366.0 if _is_leap_year(start.year) else 365.0
            return (end - start).days / denom

        total = 0.0
        first_year_end = date(start.year + 1, 1, 1)
        denom_start = 366.0 if _is_leap_year(start.year) else 365.0
        total += (first_year_end - start).days / denom_start

        for yr in range(start.year + 1, end.year):
            total += 1.0

        last_year_start = date(end.year, 1, 1)
        denom_end = 366.0 if _is_leap_year(end.year) else 365.0
        total += (end - last_year_start).days / denom_end
        return total

    raise ValueError(f"Unsupported day-count convention: {convention}")


def _generate_coupon_dates(bond: BondSpec) -> list[date]:
    """Build backward-aligned coupon dates from maturity back to issue_date."""
    if bond.coupon_freq <= 0:
        return [bond.maturity_date]

    step_months = 12 // bond.coupon_freq
    dates_rev: list[date] = [bond.maturity_date]
    idx = 1
    while True:
        prev_dt = _add_months(bond.maturity_date, -idx * step_months)
        if prev_dt <= bond.issue_date:
            break
        dates_rev.append(prev_dt)
        idx += 1
    return list(reversed(dates_rev))


def build_cash_flow_schedule(
    bond: BondSpec,
    valuation_date: date,
) -> tuple[list[CashFlowEvent], float]:
    """Generate remaining cash flows after valuation_date and compute accrued interest.

    Returns:
        Tuple of (remaining CashFlowEvents, accrued_interest_amount).
    """
    if valuation_date >= bond.maturity_date:
        raise ValueError(
            f"Bond {bond.bond_id} matured on {bond.maturity_date} "
            f"<= valuation_date {valuation_date}."
        )

    coupon_dates = _generate_coupon_dates(bond)
    future_dates = [dt for dt in coupon_dates if dt > valuation_date]
    if not future_dates:
        future_dates = [bond.maturity_date]

    prev_dates = [dt for dt in coupon_dates if dt <= valuation_date]
    accrual_start = prev_dates[-1] if prev_dates else bond.issue_date

    # Zero-coupon bond
    if bond.coupon_freq <= 0 or bond.coupon_rate == 0.0:
        t = max(year_fraction(valuation_date, bond.maturity_date, bond.day_count), 1e-6)
        events = [
            CashFlowEvent(
                payment_date=bond.maturity_date,
                time_years=t,
                coupon_amount=0.0,
                principal_amount=bond.face_value,
            )
        ]
        return events, 0.0

    n_future = len(future_dates)
    total_periods = len(coupon_dates)

    # Determine remaining notional at accrual_start for amortizing vs bullet bonds
    if bond.amortizing and total_periods > 0:
        paid_periods = total_periods - n_future
        principal_per_period = bond.face_value / total_periods
        outstanding = max(bond.face_value - paid_periods * principal_per_period, 0.0)
    else:
        principal_per_period = 0.0
        outstanding = bond.face_value

    next_coupon_date = future_dates[0]
    accrual_frac = (
        year_fraction(accrual_start, valuation_date, bond.day_count)
        if valuation_date > accrual_start
        else 0.0
    )
    accrued_interest = outstanding * bond.coupon_rate * accrual_frac

    events: list[CashFlowEvent] = []
    prev_dt = accrual_start
    for i, pay_dt in enumerate(future_dates):
        period_frac = year_fraction(prev_dt, pay_dt, bond.day_count)
        if period_frac <= 0.0:
            period_frac = 1.0 / max(bond.coupon_freq, 1)
        coupon_amt = outstanding * bond.coupon_rate * period_frac

        if bond.amortizing:
            prin_amt = (
                outstanding
                if i == n_future - 1
                else min(principal_per_period, outstanding)
            )
            outstanding = max(outstanding - prin_amt, 0.0)
        else:
            prin_amt = bond.face_value if i == n_future - 1 else 0.0

        t_years = max(year_fraction(valuation_date, pay_dt, bond.day_count), 1e-6)
        events.append(
            CashFlowEvent(
                payment_date=pay_dt,
                time_years=t_years,
                coupon_amount=coupon_amt,
                principal_amount=prin_amt,
            )
        )
        prev_dt = pay_dt

    # Ensure accrued interest never exceeds first coupon
    first_coupon = events[0].coupon_amount if next_coupon_date == future_dates[0] else 0.0
    accrued_interest = min(max(accrued_interest, 0.0), first_coupon)
    return events, accrued_interest
