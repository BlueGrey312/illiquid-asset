"""Comparable-bond matrix + Monotonic Asymmetric Mondrian Conformal Valuation Engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import threading

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from src.daycount import build_cash_flow_schedule
from src.market_simulator import MarketDataset
from src.models import BondSpec, LiquidityTier, Sector, ValuationResult
from src.yield_curve import NSSYieldCurve, price_from_schedule


SECTOR_TO_IDX: dict[Sector, int] = {sec: idx for idx, sec in enumerate(Sector)}

# Feature indices with monotonic_cst=+1:
# 0: rating_notch, 2: seniority_rank, 3: staleness_days,
# 4: bid_ask_bps, 5: inv_sqrt_turnover, 6: neg_log_issue_size
MONOTONIC_CONSTRAINTS: list[int] = [
    1,   # 0: rating_notch
    0,   # 1: tenor_years
    1,   # 2: seniority_rank
    1,   # 3: staleness_days
    1,   # 4: bid_ask_bps
    1,   # 5: inv_sqrt_turnover
    1,   # 6: neg_log_issue_size
    0,   # 7: sector_code (categorical)
    0,   # 8: amortizing
    0,   # 9: comp_weighted_spread_bps
    0,   # 10: comp_weighted_std_bps
    0,   # 11: comp_effective_n
]


@dataclass(frozen=True)
class CompBank:
    """Immutable comparable-bond matrix index for kernel similarity lookup."""

    bond_ids: tuple[str, ...]
    notches: np.ndarray
    tenors: np.ndarray
    sector_codes: np.ndarray
    seniorities: np.ndarray
    staleness: np.ndarray
    spreads_bps: np.ndarray
    global_median_spread: float
    global_std_spread: float

    @classmethod
    def from_bonds(
        cls,
        bonds: list[BondSpec],
        curve: NSSYieldCurve,
        valuation_date: date,
    ) -> CompBank:
        """Build comparable-bond reference bank from observed market bonds."""
        ids: list[str] = []
        notches: list[float] = []
        tenors: list[float] = []
        sectors: list[int] = []
        seniorities: list[float] = []
        staleness: list[float] = []
        spreads: list[float] = []

        for b in bonds:
            if b.observed_yield is None:
                continue
            tenor = max((b.maturity_date - valuation_date).days / 365.0, 1e-3)
            rf = float(curve.rate(tenor))
            spread_bps = (b.observed_yield - rf) * 10000.0
            ids.append(b.bond_id)
            notches.append(float(b.rating.notch))
            tenors.append(tenor)
            sectors.append(SECTOR_TO_IDX[b.sector])
            seniorities.append(float(b.seniority_rank))
            staleness.append(float(b.days_since_last_trade))
            spreads.append(spread_bps)

        spreads_arr = np.asarray(spreads, dtype=np.float64)
        return cls(
            bond_ids=tuple(ids),
            notches=np.asarray(notches, dtype=np.float64),
            tenors=np.asarray(tenors, dtype=np.float64),
            sector_codes=np.asarray(sectors, dtype=np.int32),
            seniorities=np.asarray(seniorities, dtype=np.float64),
            staleness=np.asarray(staleness, dtype=np.float64),
            spreads_bps=spreads_arr,
            global_median_spread=float(np.median(spreads_arr)) if len(spreads_arr) else 100.0,
            global_std_spread=float(np.std(spreads_arr)) if len(spreads_arr) > 1 else 35.0,
        )

    def query_batch(
        self,
        bond_ids: list[str],
        notches: np.ndarray,
        tenors: np.ndarray,
        sector_codes: np.ndarray,
        seniorities: np.ndarray,
        exclude_self: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute kernel-weighted comp spread, dispersion, and effective sample size."""
        m = len(bond_ids)
        if len(self.spreads_bps) == 0:
            return (
                np.full(m, self.global_median_spread, dtype=np.float64),
                np.full(m, self.global_std_spread, dtype=np.float64),
                np.zeros(m, dtype=np.float64),
            )

        # Broadcast pairwise distances: shape (m, n_comps)
        d_notch = (notches[:, None] - self.notches[None, :]) / 1.5
        d_tenor = (np.log1p(tenors[:, None]) - np.log1p(self.tenors[None, :])) / 0.65
        d_sector = (sector_codes[:, None] != self.sector_codes[None, :]).astype(np.float64) * 1.1
        d_sen = (seniorities[:, None] - self.seniorities[None, :]) * 0.9

        dist_sq = d_notch**2 + d_tenor**2 + d_sector**2 + d_sen**2
        freshness = np.exp(-self.staleness[None, :] / 45.0)
        weights = np.exp(-0.5 * dist_sq) * freshness

        if exclude_self:
            comp_id_to_idx = {bid: j for j, bid in enumerate(self.bond_ids)}
            for i, bid in enumerate(bond_ids):
                j = comp_id_to_idx.get(bid)
                if j is not None:
                    weights[i, j] = 0.0

        w_sum = np.sum(weights, axis=1)
        w_sq_sum = np.sum(weights**2, axis=1)

        comp_spread = np.empty(m, dtype=np.float64)
        comp_std = np.empty(m, dtype=np.float64)
        eff_n = np.zeros(m, dtype=np.float64)

        valid = w_sum > 1e-9
        if np.any(valid):
            w_norm = weights[valid] / w_sum[valid, None]
            mean_s = w_norm @ self.spreads_bps
            var_s = np.sum(w_norm * (self.spreads_bps[None, :] - mean_s[:, None]) ** 2, axis=1)
            comp_spread[valid] = mean_s
            comp_std[valid] = np.sqrt(np.maximum(var_s, 1.0))
            eff_n[valid] = (w_sum[valid] ** 2) / np.maximum(w_sq_sum[valid], 1e-12)

        if np.any(~valid):
            comp_spread[~valid] = self.global_median_spread
            comp_std[~valid] = self.global_std_spread

        return comp_spread, comp_std, eff_n


def _build_feature_matrix(
    bonds: list[BondSpec],
    curve: NSSYieldCurve,
    valuation_date: date,
    comp_bank: CompBank,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract deterministic feature matrix X and risk-free yields rf_arr."""
    n = len(bonds)
    bond_ids = [b.bond_id for b in bonds]
    notches = np.array([float(b.rating.notch) for b in bonds], dtype=np.float64)
    tenors = np.array(
        [max((b.maturity_date - valuation_date).days / 365.0, 1e-3) for b in bonds],
        dtype=np.float64,
    )
    seniorities = np.array([float(b.seniority_rank) for b in bonds], dtype=np.float64)
    staleness = np.array([max(float(b.days_since_last_trade), 0.0) for b in bonds], dtype=np.float64)
    bid_ask = np.array([max(float(b.bid_ask_bps), 0.0) for b in bonds], dtype=np.float64)
    inv_sqrt_turn = np.array(
        [1.0 / np.sqrt(max(float(b.monthly_turnover_ratio) * 100.0, 0.05)) for b in bonds],
        dtype=np.float64,
    )
    neg_log_size = np.array(
        [-np.log(max(float(b.issue_size_cr), 10.0)) for b in bonds],
        dtype=np.float64,
    )
    sector_codes = np.array([SECTOR_TO_IDX[b.sector] for b in bonds], dtype=np.float64)
    amort = np.array([1.0 if b.amortizing else 0.0 for b in bonds], dtype=np.float64)

    comp_spread, comp_std, comp_eff_n = comp_bank.query_batch(
        bond_ids=bond_ids,
        notches=notches,
        tenors=tenors,
        sector_codes=sector_codes.astype(np.int32),
        seniorities=seniorities,
        exclude_self=exclude_self,
    )

    x = np.column_stack(
        [
            notches,
            tenors,
            seniorities,
            staleness,
            bid_ask,
            inv_sqrt_turn,
            neg_log_size,
            sector_codes,
            amort,
            comp_spread,
            comp_std,
            comp_eff_n,
        ]
    )
    rf_arr = np.asarray(curve.rate(tenors), dtype=np.float64)
    if x.shape != (n, 12):
        raise RuntimeError(f"Unexpected feature matrix shape: {x.shape}")
    return x, rf_arr


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1 - alpha) conformal quantile."""
    n = len(scores)
    if n == 0:
        return 1.5
    q_level = min(max(np.ceil((1.0 - alpha) * (n + 1)) / n, 0.0), 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


class IlliquidValuationEngine:
    """Monotonic asymmetric Mondrian conformal valuation engine for illiquid bonds."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._lock = threading.RLock()
        self._is_fitted = False

        self._point_model: HistGradientBoostingRegressor | None = None
        self._down_scale_model: HistGradientBoostingRegressor | None = None
        self._up_scale_model: HistGradientBoostingRegressor | None = None

        self._comp_bank: CompBank | None = None
        self._cal_scores_by_tier: dict[LiquidityTier, np.ndarray] = {}
        self._cal_scores_global: np.ndarray = np.array([1.5], dtype=np.float64)
        self._cal_mad_norm: float = 1.0
        self._regime_shift_bps: float = 0.0
        self._dispersion_multiplier: float = 1.0
        self._min_scale_bps: float = 4.0

    def _make_regressor(
        self,
        max_iter: int = 180,
        max_depth: int = 5,
    ) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=0.06,
            min_samples_leaf=15,
            l2_regularization=1.0,
            categorical_features=[7],
            monotonic_cst=MONOTONIC_CONSTRAINTS,
            random_state=self.random_state,
        )

    def fit(
        self,
        train_dataset: MarketDataset,
        cal_fraction: float = 0.30,
    ) -> IlliquidValuationEngine:
        """Fit point and asymmetric uncertainty models, then calibrate Mondrian CQR scores."""
        observed_bonds = [b for b in train_dataset.bonds if b.observed_yield is not None]
        if len(observed_bonds) < 40:
            raise ValueError("At least 40 observed bonds are required to fit and calibrate.")

        rng = np.random.default_rng(self.random_state)
        indices = rng.permutation(len(observed_bonds))
        n_cal = max(int(round(len(observed_bonds) * cal_fraction)), 20)
        n_train = len(observed_bonds) - n_cal

        train_bonds = [observed_bonds[i] for i in indices[:n_train]]
        cal_bonds = [observed_bonds[i] for i in indices[n_train:]]

        comp_bank = CompBank.from_bonds(
            train_bonds,
            train_dataset.curve,
            train_dataset.valuation_date,
        )
        x_train, rf_train = _build_feature_matrix(
            train_bonds,
            train_dataset.curve,
            train_dataset.valuation_date,
            comp_bank,
            exclude_self=True,
        )
        y_train = np.array(
            [
                (b.observed_yield - rf) * 10000.0
                for b, rf in zip(train_bonds, rf_train)
            ],
            dtype=np.float64,
        )

        # Out-of-fold point predictions on train split to prevent scale underestimation
        kf = KFold(n_splits=3, shuffle=True, random_state=self.random_state)
        oof_point = np.zeros(n_train, dtype=np.float64)
        for tr_idx, val_idx in kf.split(x_train):
            fold_model = self._make_regressor(max_iter=180, max_depth=5)
            fold_model.fit(x_train[tr_idx], y_train[tr_idx])
            oof_point[val_idx] = fold_model.predict(x_train[val_idx])

        residuals = y_train - oof_point
        down_targets = np.maximum(-residuals, 0.0)
        up_targets = np.maximum(residuals, 0.0)

        point_model = self._make_regressor(max_iter=200, max_depth=5)
        point_model.fit(x_train, y_train)

        down_model = self._make_regressor(max_iter=150, max_depth=4)
        down_model.fit(x_train, down_targets)

        up_model = self._make_regressor(max_iter=150, max_depth=4)
        up_model.fit(x_train, up_targets)

        # Calibrate on untouched calibration split
        x_cal, rf_cal = _build_feature_matrix(
            cal_bonds,
            train_dataset.curve,
            train_dataset.valuation_date,
            comp_bank,
            exclude_self=False,
        )
        y_cal = np.array(
            [
                (b.observed_yield - rf) * 10000.0
                for b, rf in zip(cal_bonds, rf_cal)
            ],
            dtype=np.float64,
        )

        pred_cal = point_model.predict(x_cal)
        u_down = np.maximum(down_model.predict(x_cal), self._min_scale_bps)
        u_up = np.maximum(up_model.predict(x_cal), self._min_scale_bps)

        raw_err = y_cal - pred_cal
        scores = np.where(
            raw_err < 0.0,
            (-raw_err) / u_down,
            raw_err / u_up,
        )
        scores = np.maximum(scores, 0.0)

        tiers_cal = [b.classify_liquidity() for b in cal_bonds]
        scores_by_tier: dict[LiquidityTier, np.ndarray] = {}
        for tier in LiquidityTier:
            tier_mask = np.array([t == tier for t in tiers_cal], dtype=bool)
            scores_by_tier[tier] = scores[tier_mask]

        with self._lock:
            self._base_comp_bank = comp_bank
            self._comp_bank = comp_bank
            self._point_model = point_model
            self._down_scale_model = down_model
            self._up_scale_model = up_model
            self._cal_scores_by_tier = scores_by_tier
            self._cal_scores_global = scores
            self._cal_mad_norm = float(np.median(scores)) if len(scores) else 1.0
            self._regime_shift_bps = 0.0
            self._dispersion_multiplier = 1.0
            self._is_fitted = True

        return self

    def reset_market_adaptation(self) -> None:
        """Restore the baseline training comparable bank and zero regime offsets."""
        with self._lock:
            if not self._is_fitted:
                return
            self._comp_bank = self._base_comp_bank
            self._regime_shift_bps = 0.0
            self._dispersion_multiplier = 1.0

    def adapt_to_live_market(
        self,
        live_observed_bonds: list[BondSpec],
        curve: NSSYieldCurve,
        valuation_date: date,
    ) -> tuple[float, float]:
        """Update comparable matrix and macro shift/dispersion from live traded quotes."""
        with self._lock:
            if not self._is_fitted or self._point_model is None:
                raise RuntimeError("Engine must be fitted before adapt_to_live_market().")
            point_model = self._point_model
            down_model = self._down_scale_model
            up_model = self._up_scale_model
            cal_mad = self._cal_mad_norm

        valid_live = [b for b in live_observed_bonds if b.observed_yield is not None]
        if len(valid_live) < 10:
            return 0.0, 1.0

        live_bank = CompBank.from_bonds(valid_live, curve, valuation_date)
        x_live, rf_live = _build_feature_matrix(
            valid_live, curve, valuation_date, live_bank, exclude_self=True
        )
        y_live = np.array(
            [(b.observed_yield - rf) * 10000.0 for b, rf in zip(valid_live, rf_live)],
            dtype=np.float64,
        )
        pred_live = np.asarray(point_model.predict(x_live), dtype=np.float64)
        u_down = np.maximum(np.asarray(down_model.predict(x_live), dtype=np.float64), self._min_scale_bps)
        u_up = np.maximum(np.asarray(up_model.predict(x_live), dtype=np.float64), self._min_scale_bps)

        residuals = y_live - pred_live
        n_live = len(valid_live)
        shrink = n_live / (n_live + 15.0)
        shift_bps = float(np.median(residuals)) * shrink

        adj_res = residuals - shift_bps
        norm_live = np.where(adj_res < 0.0, (-adj_res) / u_down, adj_res / u_up)
        mad_live = float(np.median(np.abs(norm_live)))
        disp_mult = float(np.clip(mad_live / max(cal_mad, 1e-4), 1.0, 2.2))

        with self._lock:
            self._comp_bank = live_bank
            self._regime_shift_bps = shift_bps
            self._dispersion_multiplier = disp_mult

        return round(shift_bps, 2), round(disp_mult, 3)

    def _tier_multiplier(self, tier: LiquidityTier, confidence_level: float) -> float:
        """Compute Mondrian conformal multiplier for a given tier and confidence level."""
        if not 0.01 <= confidence_level <= 0.995:
            raise ValueError("confidence_level must lie in [0.01, 0.995].")
        alpha = 1.0 - confidence_level
        tier_scores = self._cal_scores_by_tier.get(tier, np.empty(0, dtype=np.float64))
        # Fall back to global calibration scores if tier has fewer than 15 samples
        pool = tier_scores if len(tier_scores) >= 15 else self._cal_scores_global
        return max(_conformal_quantile(pool, alpha), 0.0)

    def predict_batch(
        self,
        bonds: list[BondSpec],
        curve: NSSYieldCurve,
        valuation_date: date,
        confidence_level: float = 0.90,
    ) -> list[ValuationResult]:
        """Value a batch of bonds and emit calibrated price/spread intervals."""
        with self._lock:
            if not self._is_fitted or self._comp_bank is None:
                raise RuntimeError("IlliquidValuationEngine must be fitted before predict_batch().")
            point_model = self._point_model
            down_model = self._down_scale_model
            up_model = self._up_scale_model
            comp_bank = self._comp_bank
            shift_bps = self._regime_shift_bps
            disp_mult = self._dispersion_multiplier

        if not bonds:
            return []

        x_eval, rf_arr = _build_feature_matrix(
            bonds,
            curve,
            valuation_date,
            comp_bank,
            exclude_self=False,
        )

        # Evaluate spread predictions and asymmetric dispersion scales
        pred_spreads = np.asarray(point_model.predict(x_eval), dtype=np.float64) + shift_bps
        u_down = np.maximum(np.asarray(down_model.predict(x_eval), dtype=np.float64), self._min_scale_bps) * disp_mult
        u_up = np.maximum(np.asarray(up_model.predict(x_eval), dtype=np.float64), self._min_scale_bps) * disp_mult

        # Compute base AAA liquid benchmark spread per bond to attribute liquidity premium
        x_liquid_ref = x_eval.copy()
        x_liquid_ref[:, 3] = 0.0     # 0 days staleness
        x_liquid_ref[:, 4] = 5.0     # tight 5 bps bid-ask
        x_liquid_ref[:, 5] = 0.25    # high turnover proxy
        x_liquid_ref[:, 6] = -np.log(2000.0)
        liquid_spread_ref = np.asarray(point_model.predict(x_liquid_ref), dtype=np.float64) + shift_bps

        results: list[ValuationResult] = []
        for idx, bond in enumerate(bonds):
            tier = bond.classify_liquidity()
            mult = self._tier_multiplier(tier, confidence_level)

            rf = float(rf_arr[idx])
            rf_bps = rf * 10000.0
            s_pt = max(float(pred_spreads[idx]), 1.0)
            s_low = max(s_pt - mult * float(u_down[idx]), -rf_bps + 1.0)
            s_high = max(s_pt + mult * float(u_up[idx]), s_pt)

            # Ensure ordering invariant in spread space
            s_low = min(s_low, s_pt)
            s_high = max(s_high, s_pt)

            y_pt = max(rf + s_pt / 10000.0, 0.0001)
            y_low = max(rf + s_low / 10000.0, 0.0001)
            y_high = max(rf + s_high / 10000.0, y_pt)

            events, accrued = build_cash_flow_schedule(bond, valuation_date)
            freq = bond.coupon_freq if bond.coupon_freq > 0 else 2

            priced_pt = price_from_schedule(events, accrued, y_pt, freq)
            # Higher yield -> lower price (exact inverse monotonicity)
            priced_low = price_from_schedule(events, accrued, y_high, freq)
            priced_high = price_from_schedule(events, accrued, y_low, freq)

            # Interpretable confidence score (0-100): penalize wide spread interval & low comp count
            interval_width_bps = max(s_high - s_low, 0.0)
            eff_comps = float(x_eval[idx, 11])
            comp_bonus = min(eff_comps / 12.0, 1.0) * 20.0
            precision_score = 80.0 * np.exp(-interval_width_bps / 260.0)
            confidence_score = float(np.clip(comp_bonus + precision_score, 5.0, 99.5))

            liq_prem = max(s_pt - float(liquid_spread_ref[idx]), 0.0)
            credit_base = max(s_pt - liq_prem, 0.0)

            results.append(
                ValuationResult(
                    bond_id=bond.bond_id,
                    valuation_date=valuation_date,
                    liquidity_tier=tier,
                    risk_free_yield=rf,
                    predicted_spread_bps=round(s_pt, 3),
                    spread_low_bps=round(s_low, 3),
                    spread_high_bps=round(s_high, 3),
                    predicted_yield=round(y_pt, 6),
                    yield_low=round(y_low, 6),
                    yield_high=round(y_high, 6),
                    clean_price_point=round(priced_pt.clean_price, 4),
                    dirty_price_point=round(priced_pt.dirty_price, 4),
                    accrued_interest=round(accrued, 4),
                    clean_price_low=round(priced_low.clean_price, 4),
                    clean_price_high=round(priced_high.clean_price, 4),
                    modified_duration=round(priced_pt.modified_duration, 4),
                    convexity=round(priced_pt.convexity, 4),
                    dv01=round(priced_pt.dv01, 5),
                    confidence_level=confidence_level,
                    confidence_score=round(confidence_score, 2),
                    comp_count=int(round(eff_comps)),
                    attribution={
                        "risk_free_bps": round(rf_bps, 2),
                        "credit_spread_bps": round(credit_base, 2),
                        "liquidity_premium_bps": round(liq_prem, 2),
                        "comp_matrix_bps": round(float(x_eval[idx, 9]), 2),
                    },
                )
            )

        return results
