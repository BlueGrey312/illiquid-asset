"""Domain data models and enumerations for illiquid fixed-income valuation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class CreditRating(Enum):
    """Ordinal credit rating scale from AAA (1) to C (21)."""

    AAA = 1
    AA_PLUS = 2
    AA = 3
    AA_MINUS = 4
    A_PLUS = 5
    A = 6
    A_MINUS = 7
    BBB_PLUS = 8
    BBB = 9
    BBB_MINUS = 10
    BB_PLUS = 11
    BB = 12
    BB_MINUS = 13
    B_PLUS = 14
    B = 15
    B_MINUS = 16
    CCC_PLUS = 17
    CCC = 18
    CCC_MINUS = 19
    CC = 20
    C = 21

    @property
    def notch(self) -> int:
        """Return 1-indexed numeric notch (1=AAA, 21=C)."""
        return int(self.value)

    @classmethod
    def from_str(cls, label: str) -> CreditRating:
        """Parse standard rating string such as 'AA+' or 'BBB-'."""
        normalized = (
            label.strip()
            .upper()
            .replace("+", "_PLUS")
            .replace("-", "_MINUS")
        )
        return cls[normalized]


class Sector(Enum):
    """Fixed-income issuer sectors."""

    PSU = "PSU"
    BANKING = "BANKING"
    HOUSING_FINANCE = "HOUSING_FINANCE"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    POWER = "POWER"
    MANUFACTURING = "MANUFACTURING"
    TELECOM = "TELECOM"
    NBFC = "NBFC"


class DayCountConvention(Enum):
    """Supported market day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    THIRTY_360_US = "30/360_US"


class LiquidityTier(Enum):
    """Stratification buckets for Mondrian conformal calibration."""

    LIQUID = "liquid"
    SEMI_LIQUID = "semi_liquid"
    ILLIQUID = "illiquid"


@dataclass(frozen=True)
class BondSpec:
    """Immutable specification of a fixed-income instrument and its liquidity state."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    coupon_freq: int
    face_value: float
    rating: CreditRating
    sector: Sector
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    issue_size_cr: float = 500.0
    amortizing: bool = False
    seniority_rank: int = 1
    days_since_last_trade: float = 0.0
    bid_ask_bps: float = 15.0
    monthly_turnover_ratio: float = 0.05
    observed_yield: float | None = None

    def classify_liquidity(self) -> LiquidityTier:
        """Assign deterministic liquidity tier from staleness, turnover, and bid-ask."""
        if (
            self.days_since_last_trade <= 3.0
            and self.bid_ask_bps <= 20.0
            and self.monthly_turnover_ratio >= 0.08
        ):
            return LiquidityTier.LIQUID
        if (
            self.days_since_last_trade <= 20.0
            and self.bid_ask_bps <= 75.0
            and self.monthly_turnover_ratio >= 0.015
        ):
            return LiquidityTier.SEMI_LIQUID
        return LiquidityTier.ILLIQUID


@dataclass(frozen=True)
class CashFlowEvent:
    """Single scheduled coupon and/or principal cash flow."""

    payment_date: date
    time_years: float
    coupon_amount: float
    principal_amount: float

    @property
    def total_amount(self) -> float:
        """Total cash flow paid on payment_date."""
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True)
class ValuationResult:
    """Calibrated point valuation, uncertainty bounds, risk metrics, and attribution."""

    bond_id: str
    valuation_date: date
    liquidity_tier: LiquidityTier
    risk_free_yield: float
    predicted_spread_bps: float
    spread_low_bps: float
    spread_high_bps: float
    predicted_yield: float
    yield_low: float
    yield_high: float
    clean_price_point: float
    dirty_price_point: float
    accrued_interest: float
    clean_price_low: float
    clean_price_high: float
    modified_duration: float
    convexity: float
    dv01: float
    confidence_level: float
    confidence_score: float
    comp_count: int
    attribution: dict[str, float] = field(default_factory=dict)
