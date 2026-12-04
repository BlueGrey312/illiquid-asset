"""Edge-case, empty comp-bank fallback, CSV roundtrip, and CLI tests."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from src.cli import main as cli_main
from src.invariants import verify_valuation_invariants
from src.market_simulator import (
    generate_market_dataset,
    load_dataset_from_csv,
    save_dataset_to_csv,
)
from src.models import BondSpec, CreditRating, DayCountConvention, Sector
from src.valuation_engine import CompBank, IlliquidValuationEngine


def test_extreme_bond_edge_cases() -> None:
    train_ds = generate_market_dataset(n_bonds=300, seed=11, regime="normal")
    engine = IlliquidValuationEngine(random_state=11).fit(train_ds, cal_fraction=0.30)
    val_dt = train_ds.valuation_date

    edge_bonds = [
        # 1-day-to-maturity bond
        BondSpec(
            bond_id="EDGE_1DAY",
            issue_date=val_dt - timedelta(days=364),
            maturity_date=val_dt + timedelta(days=1),
            coupon_rate=0.08,
            coupon_freq=2,
            face_value=100.0,
            rating=CreditRating.AA,
            sector=Sector.PSU,
            days_since_last_trade=1.0,
            bid_ask_bps=10.0,
            monthly_turnover_ratio=0.10,
        ),
        # 30-year zero-coupon distressed CCC- bond
        BondSpec(
            bond_id="EDGE_30Y_ZCB_CCC",
            issue_date=val_dt - timedelta(days=100),
            maturity_date=val_dt + timedelta(days=30 * 365),
            coupon_rate=0.0,
            coupon_freq=0,
            face_value=100.0,
            rating=CreditRating.CCC_MINUS,
            sector=Sector.INFRASTRUCTURE,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            issue_size_cr=35.0,
            seniority_rank=3,
            days_since_last_trade=180.0,
            bid_ask_bps=350.0,
            monthly_turnover_ratio=0.0001,
        ),
    ]

    results = engine.predict_batch(edge_bonds, train_ds.curve, val_dt, 0.90)
    inv = verify_valuation_invariants(edge_bonds, results, val_dt)
    assert inv.passed, inv.violations
    assert engine.predict_batch([], train_ds.curve, val_dt, 0.90) == []


def test_empty_comp_bank_fallback_and_validation() -> None:
    train_ds = generate_market_dataset(n_bonds=200, seed=21, regime="normal")
    engine = IlliquidValuationEngine(random_state=21).fit(train_ds)

    empty_bank = CompBank.from_bonds([], train_ds.curve, train_ds.valuation_date)
    assert len(empty_bank.spreads_bps) == 0

    with pytest.raises(ValueError, match="confidence_level"):
        engine.predict_batch(train_ds.bonds[:5], train_ds.curve, train_ds.valuation_date, 1.5)


def test_csv_roundtrip_and_cli_evaluate(tmp_path: Path) -> None:
    ds = generate_market_dataset(n_bonds=60, seed=55, regime="normal")
    bonds_csv, curve_csv = save_dataset_to_csv(ds, tmp_path / "market")
    reloaded = load_dataset_from_csv(bonds_csv, curve_csv, ds.valuation_date)
    assert len(reloaded.bonds) == 60
    assert reloaded.bonds[0].bond_id == ds.bonds[0].bond_id

    out_csv = tmp_path / "out.csv"
    rc = cli_main(
        [
            "evaluate",
            "--bonds",
            str(bonds_csv),
            "--curve",
            str(curve_csv),
            "--confidence",
            "0.90",
            "--output",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert out_csv.exists()
