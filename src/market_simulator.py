"""Realistic fixed-income market generator, stress scenarios, and CSV data loaders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import (
    BondSpec,
    CreditRating,
    DayCountConvention,
    Sector,
)
from src.yield_curve import NSSYieldCurve


SECTOR_BASE_SPREAD_BPS: dict[Sector, float] = {
    Sector.PSU: 18.0,
    Sector.BANKING: 28.0,
    Sector.HOUSING_FINANCE: 42.0,
    Sector.POWER: 55.0,
    Sector.INFRASTRUCTURE: 65.0,
    Sector.MANUFACTURING: 58.0,
    Sector.TELECOM: 62.0,
    Sector.NBFC: 75.0,
}


@dataclass(frozen=True)
class MarketDataset:
    """Market snapshot containing valuation date, benchmark curve, and bonds."""

    valuation_date: date
    sovereign_tenors: np.ndarray
    sovereign_yields: np.ndarray
    curve: NSSYieldCurve
    bonds: list[BondSpec]
    true_spreads_bps: np.ndarray
    true_yields: np.ndarray


def generate_sovereign_curve(
    rng: np.random.Generator,
    regime: str = "normal",
) -> tuple[np.ndarray, np.ndarray, NSSYieldCurve]:
    """Generate realistic sovereign benchmark yields and fit an NSS curve."""
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])

    if regime == "credit_shock":
        true_nss = NSSYieldCurve(0.072, -0.012, 0.008, 0.003, 1.8, 6.0)
    elif regime == "liquidity_freeze":
        true_nss = NSSYieldCurve(0.076, -0.004, 0.012, -0.004, 1.4, 5.5)
    else:
        b0 = float(rng.uniform(0.066, 0.075))
        b1 = float(rng.uniform(-0.018, -0.004))
        b2 = float(rng.uniform(-0.006, 0.012))
        true_nss = NSSYieldCurve(b0, b1, b2, 0.002, 1.6, 5.5)

    noise = rng.normal(0.0, 0.00025, size=len(tenors))
    yields = np.clip(np.asarray(true_nss.rate(tenors)) + noise, 0.01, 0.25)
    fitted = NSSYieldCurve.fit(tenors, yields)
    return tenors, yields, fitted


def generate_market_dataset(
    n_bonds: int = 800,
    seed: int = 42,
    regime: str = "normal",
    valuation_date: date = date(2026, 12, 4),
    include_observed_yields: bool = True,
) -> MarketDataset:
    """Generate a synthetic corporate fixed-income universe with heavy-tailed illiquidity.

    Regimes:
        - 'normal': Balanced liquid, semi-liquid, and illiquid instruments.
        - 'credit_shock': Wider credit spreads and elevated dispersion.
        - 'liquidity_freeze': High staleness, wide bid-ask spreads, low turnover.
        - 'sparse_comps': Dominated by non-standard tenors and niche lower ratings.
    """
    rng = np.random.default_rng(seed)
    tenors, sov_yields, curve = generate_sovereign_curve(rng, regime=regime)

    sectors = list(Sector)
    ratings = list(CreditRating)[:17]  # AAA through CCC+
    day_counts = list(DayCountConvention)

    # Rating sampling weights skewed realistically toward AA/A/BBB
    raw_weights = np.array(
        [10, 9, 11, 9, 8, 8, 7, 6, 5, 4, 3, 2.5, 2.0, 1.5, 1.0, 0.7, 0.5],
        dtype=np.float64,
    )
    if regime == "sparse_comps":
        raw_weights = raw_weights[::-1] * 0.5 + 1.0
    rating_probs = raw_weights / raw_weights.sum()

    bonds: list[BondSpec] = []
    true_spreads = np.zeros(n_bonds, dtype=np.float64)
    true_yields = np.zeros(n_bonds, dtype=np.float64)

    for i in range(n_bonds):
        rating = ratings[int(rng.choice(len(ratings), p=rating_probs))]
        sector = sectors[int(rng.integers(0, len(sectors)))]
        dc = day_counts[int(rng.integers(0, len(day_counts)))]

        tenor_years = (
            float(rng.uniform(0.25, 22.0))
            if regime != "sparse_comps"
            else float(rng.choice([0.08, 0.35, 6.7, 11.4, 18.5, 24.0]) + rng.uniform(0.0, 0.4))
        )
        age_years = float(rng.uniform(0.1, 4.0))
        issue_dt = valuation_date - timedelta(days=int(round(age_years * 365)))
        maturity_dt = valuation_date + timedelta(days=max(int(round(tenor_years * 365)), 7))

        freq = int(rng.choice([0, 1, 2, 4], p=[0.10, 0.35, 0.45, 0.10]))
        amortizing = bool(rng.random() < 0.15) if freq > 0 else False
        seniority = int(rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
        issue_size = float(np.exp(rng.uniform(np.log(50.0), np.log(5000.0))))

        # Microstructure / liquidity characteristics
        tier_draw = rng.random()
        if regime == "liquidity_freeze":
            staleness = float(rng.uniform(12.0, 95.0))
            bid_ask = float(rng.uniform(45.0, 240.0))
            turnover = float(rng.uniform(0.001, 0.02))
        elif tier_draw < 0.30:
            # Liquid
            staleness = float(rng.uniform(0.0, 2.5))
            bid_ask = float(rng.uniform(3.0, 18.0))
            turnover = float(rng.uniform(0.09, 0.40))
        elif tier_draw < 0.65:
            # Semi-liquid
            staleness = float(rng.uniform(3.0, 18.0))
            bid_ask = float(rng.uniform(18.0, 70.0))
            turnover = float(rng.uniform(0.016, 0.08))
        else:
            # Illiquid
            staleness = float(rng.uniform(18.0, 120.0))
            bid_ask = float(rng.uniform(65.0, 260.0))
            turnover = float(rng.uniform(0.0005, 0.014))

        notch = rating.notch
        rf = float(curve.rate(tenor_years))

        # Non-linear structural credit + liquidity spread (bps)
        credit_bps = (
            12.0
            + 9.5 * (notch - 1)
            + 2.4 * ((notch - 1) ** 1.55)
            + SECTOR_BASE_SPREAD_BPS[sector] * (0.75 + 0.06 * notch)
            + (seniority - 1) * (18.0 + 4.5 * notch)
            + 6.5 * np.log1p(tenor_years)
        )
        liquidity_bps = (
            0.65 * staleness
            + 0.42 * bid_ask
            + 18.0 * max(0.0, np.log(500.0 / max(issue_size, 25.0)))
            + 12.0 / np.sqrt(max(turnover * 100.0, 0.08))
        )

        # Heteroscedastic heavy-tailed (Student-t df=4) + right-skewed shock
        sigma_bps = (
            6.0
            + 1.8 * notch
            + 0.35 * staleness
            + 0.25 * bid_ask
            + 2.0 * np.log1p(tenor_years)
        )
        if regime == "credit_shock":
            credit_bps = credit_bps * 1.18 + 35.0
            sigma_bps *= 1.30

        t_noise = float(rng.standard_t(df=4)) * 0.7071  # unit-variance scaled
        skew_shock = float(rng.exponential(scale=1.0) - 1.0) * 0.30 * sigma_bps
        noise_bps = sigma_bps * t_noise + skew_shock

        spread_bps = max(credit_bps + liquidity_bps + noise_bps, 5.0)
        ytm = rf + spread_bps / 10000.0

        # Coupon set near issue par yield
        coupon_rate = (
            0.0
            if freq == 0
            else round(float(np.clip(ytm + rng.normal(0.0, 0.004), 0.03, 0.18)), 4)
        )

        bond = BondSpec(
            bond_id=f"IN{regime[:3].upper()}{seed:03d}{i:05d}",
            issue_date=issue_dt,
            maturity_date=maturity_dt,
            coupon_rate=coupon_rate,
            coupon_freq=freq,
            face_value=100.0,
            rating=rating,
            sector=sector,
            day_count=dc,
            issue_size_cr=round(issue_size, 2),
            amortizing=amortizing,
            seniority_rank=seniority,
            days_since_last_trade=round(staleness, 2),
            bid_ask_bps=round(bid_ask, 2),
            monthly_turnover_ratio=round(turnover, 5),
            observed_yield=round(ytm, 6) if include_observed_yields else None,
        )
        bonds.append(bond)
        true_spreads[i] = spread_bps
        true_yields[i] = ytm

    return MarketDataset(
        valuation_date=valuation_date,
        sovereign_tenors=tenors,
        sovereign_yields=sov_yields,
        curve=curve,
        bonds=bonds,
        true_spreads_bps=true_spreads,
        true_yields=true_yields,
    )


def save_dataset_to_csv(dataset: MarketDataset, directory: Path) -> tuple[Path, Path]:
    """Persist a MarketDataset to bonds.csv and sovereign_curve.csv."""
    directory.mkdir(parents=True, exist_ok=True)
    curve_path = directory / "sovereign_curve.csv"
    bonds_path = directory / "bonds.csv"

    pd.DataFrame(
        {
            "tenor_years": dataset.sovereign_tenors,
            "yield_decimal": dataset.sovereign_yields,
        }
    ).to_csv(curve_path, index=False)

    rows = []
    for idx, b in enumerate(dataset.bonds):
        rows.append(
            {
                "bond_id": b.bond_id,
                "issue_date": b.issue_date.isoformat(),
                "maturity_date": b.maturity_date.isoformat(),
                "coupon_rate": b.coupon_rate,
                "coupon_freq": b.coupon_freq,
                "face_value": b.face_value,
                "rating": b.rating.name.replace("_PLUS", "+").replace("_MINUS", "-"),
                "sector": b.sector.value,
                "day_count": b.day_count.value,
                "issue_size_cr": b.issue_size_cr,
                "amortizing": b.amortizing,
                "seniority_rank": b.seniority_rank,
                "days_since_last_trade": b.days_since_last_trade,
                "bid_ask_bps": b.bid_ask_bps,
                "monthly_turnover_ratio": b.monthly_turnover_ratio,
                "observed_yield": (
                    b.observed_yield
                    if b.observed_yield is not None
                    else float(dataset.true_yields[idx])
                ),
            }
        )
    pd.DataFrame(rows).to_csv(bonds_path, index=False)
    return bonds_path, curve_path


def load_dataset_from_csv(
    bonds_csv: Path,
    curve_csv: Path | None = None,
    valuation_date: date = date(2026, 12, 4),
) -> MarketDataset:
    """Load an external evaluation dataset from CSV files."""
    df = pd.read_csv(bonds_csv)
    if curve_csv is not None and curve_csv.exists():
        cdf = pd.read_csv(curve_csv)
        tenors = cdf["tenor_years"].to_numpy(dtype=np.float64)
        sov_yields = cdf["yield_decimal"].to_numpy(dtype=np.float64)
    else:
        tenors = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0])
        sov_yields = np.array([0.064, 0.066, 0.068, 0.070, 0.072, 0.073, 0.074])

    curve = NSSYieldCurve.fit(tenors, sov_yields)
    dc_map = {dc.value: dc for dc in DayCountConvention}

    bonds: list[BondSpec] = []
    yields_list: list[float] = []
    spreads_list: list[float] = []

    for row in df.to_dict(orient="records"):
        obs_raw = row.get("observed_yield")
        obs_y = None if pd.isna(obs_raw) else float(obs_raw)
        mat_dt = date.fromisoformat(str(row["maturity_date"]))
        tenor = max((mat_dt - valuation_date).days / 365.0, 1e-4)
        rf = float(curve.rate(tenor))

        bond = BondSpec(
            bond_id=str(row["bond_id"]),
            issue_date=date.fromisoformat(str(row["issue_date"])),
            maturity_date=mat_dt,
            coupon_rate=float(row["coupon_rate"]),
            coupon_freq=int(row["coupon_freq"]),
            face_value=float(row["face_value"]),
            rating=CreditRating.from_str(str(row["rating"])),
            sector=Sector[str(row["sector"]).strip().upper()],
            day_count=dc_map[str(row["day_count"]).strip()],
            issue_size_cr=float(row["issue_size_cr"]),
            amortizing=bool(row["amortizing"]),
            seniority_rank=int(row["seniority_rank"]),
            days_since_last_trade=float(row["days_since_last_trade"]),
            bid_ask_bps=float(row["bid_ask_bps"]),
            monthly_turnover_ratio=float(row["monthly_turnover_ratio"]),
            observed_yield=obs_y,
        )
        bonds.append(bond)
        y_val = obs_y if obs_y is not None else np.nan
        yields_list.append(y_val)
        spreads_list.append((y_val - rf) * 10000.0 if obs_y is not None else np.nan)

    return MarketDataset(
        valuation_date=valuation_date,
        sovereign_tenors=tenors,
        sovereign_yields=sov_yields,
        curve=curve,
        bonds=bonds,
        true_spreads_bps=np.asarray(spreads_list, dtype=np.float64),
        true_yields=np.asarray(yields_list, dtype=np.float64),
    )
