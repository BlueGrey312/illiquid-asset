Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

Candidate Name: Anshu Priya

Institution & Roll Identifier: VIT Chennai, 23BAI1153

GitHub Repository Link: https://github.com/BlueGrey312/illiquid-asset

Target Commit Hash: 997ef9fcf3679aa7343130235109a309ac32e4ea

## 1. Problem Definition
Corporate bonds trade infrequently, exhibiting stale quotes, wide bid-ask spreads, and heavy-tailed spread uncertainty. Naive point pricing or Gaussian intervals ($\hat{\mu} \pm z\hat{\sigma}$) under-cover tail risk and break under benchmark curve shifts. We infer fair-value clean/dirty prices alongside mathematically calibrated confidence intervals for non-actively traded instruments. Target users include fixed-income portfolio managers, credit analysts, and risk teams requiring defensible valuations for illiquid corporate bond holdings.

## 2. Solution Approach with Usecase
**User Workflow:**
1. Input sovereign benchmark tenors/yields and a corporate bond portfolio (CSV or simulation).
2. Engine fits a Nelson-Siegel-Svensson (NSS) risk-free curve and indexes liquid comparables (`CompBank`).
3. Predicts credit/liquidity spreads, asymmetric dispersion scales, and tier-calibrated conformal intervals, transforming spread bounds into clean price bounds, Modified Duration, Convexity, DV01, and Confidence Score.
4. Runtime verifier audits invariants and exports CSV/JSON reports.

   Practical Use Case:

A portfolio manager holding an illiquid CCC-rated corporate bond with stale market quotes inputs its bond characteristics alongside the latest sovereign benchmark curve. The engine estimates its fair-value clean and dirty prices, produces calibrated uncertainty intervals reflecting credit and liquidity risk, and calculates Modified Duration, Convexity, and DV01. This enables risk-aware portfolio valuation even when reliable market transaction prices are unavailable.

**Trade-Off:** Chose **Mondrian Normalized Asymmetric Conformalized Quantile Regression (CQR)** over parametric Bayesian/Gaussian models because conformal calibration guarantees finite-sample, distribution-free coverage ($\ge 1-\alpha$) under skewed Student-$t$ noise without MCMC latency.

## 3. User Interface Design
The CLI (`python -m src.cli`) prints Rich terminal tables for scenario accuracy, multi-level calibration curves (`50%`, `80%`, `90%`, `95%`), and latency/throughput benchmarks, exporting `outputs/valuations_sample.csv` and `outputs/metrics_summary.json`, plus `evaluate --bonds ... --curve ...` for external portfolios.

## 4. System Architecture & Technical Approach
1. **Sovereign Curve & DCF (`yield_curve.py`, `daycount.py`):** Bounded Levenberg-Marquardt fits the 6-parameter NSS curve $r(T)$. Deterministic scheduling supports `ACT/365F`, `ACT/360`, `ACT/ACT_ISDA`, and `30/360_US` across bullet, zero-coupon, and amortizing bonds.
2. **Comparable Matrix (`CompBank`):** Vectorized Gaussian-kernel similarity across rating notch, $\log(1+\text{tenor})$, sector, seniority, and freshness yields weighted spread, dispersion, and effective sample size $N_{\text{eff}}$ (leave-one-out masked during training).
3. **Monotonic Spread & Asymmetric Scale Models (`valuation_engine.py`):** Fits `HistGradientBoostingRegressor(loss="squared_error")` point model $\hat{m}(x)$ and 3-fold out-of-fold upside/downside scale models $\hat{u}^+(x), \hat{u}^-(x)$ with `monotonic_cst=+1` on rating notch, seniority, staleness, bid-ask, inverse turnover, and negative log issue size.
4. **Mondrian Conformal Calibration:** On a held-out 30% split stratified by `LiquidityTier` (`liquid`, `semi_liquid`, `illiquid`), computes asymmetric normalized scores $E_i = \max((\hat{m}-Y_i)/\hat{u}^-, (Y_i-\hat{m})/\hat{u}^+)$ and finite-sample quantiles $c_g(\alpha)$, guaranteeing $\hat{s}_{\text{low}} \le \hat{m} \le \hat{s}_{\text{high}}$ and inverse price bounds via DCF discounting.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants (`invariants.py`):** Zero NaN/Inf; strict ordering (`spread_low <= spread_point <= spread_high`, inverse price ordering $\partial P/\partial y < 0$); `0 < dirty_price <= undiscounted_cashflows`; non-negative duration/convexity/DV01; confidence nesting (`95% >= 90% >= 80% >= 50%`); monotonic spread and width under liquidity degradation.
- **Concurrency & Edge Cases:** `threading.RLock` protects inference state (verified identical across 8 threads). Tested on 1-day-to-maturity, 30-year CCC zero-coupon, empty `CompBank` fallbacks, and matured-bond errors.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.11.5 (Windows x64, 1,400 train/calibration bonds, `seed=42`, out-of-sample `seed=9001..9004`, Student-$t$ `df=4` + skewed liquidity shocks):
- **Latency & Throughput:** Fit+calibration `990.5 ms`; single-bond P50/P95/P99 `8.10 / 11.79 / 13.58 ms`; batch throughput `2,808.4 bonds/s`; total runtime `5.67 s`.
- **Calibration Curve (OOS Normal, `n=600`):** Nominal `50% -> 51.33%`, `80% -> 84.83%`, `90% -> 91.00%` (Spread MAE `42.93 bps`, Price MAE `2.34%` par, Winkler `302.31 bps`, Pinball `7.56 bps`), `95% -> 96.83%`. Naive 90% Gaussian baseline under-covered at `86.00%`.
- **Stress Scenarios (90% Nominal):** `liquidity_freeze` `86.29%`; `sparse_comps` `88.86%`; `credit_shock_cold` `67.14%` improved via live liquid-comp adaptation (`adapt_to_live_market`) to `96.31%` (`MAE 84.10 -> 67.37 bps`). Zero invariant violations across all scenarios.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Excluding `coupon_rate` from spread features trades minor par-coupon correlation for curve-shift invariance; `squared_error` leaf updates trade slight outlier sensitivity for strict monotonicity over `quantile` loss.
- **10× Scale Bottlenecks & Remediation:** `CompBank.query_batch` forms an $O(M \cdot N)$ dense distance matrix (bottlenecking past ~50k comps), and single-bond `HistGradientBoostingRegressor.predict` incurs ~8 ms Python dispatch overhead. **Remediation:** Replace dense matrix scan with FAISS/HNSW approximate nearest-neighbor indexing and compile trees via ONNX Runtime / `treelite` C++ shared memory for sub-millisecond inference.

## 8. AI Assistance Audit Log 
- **Tools Used:** Gemini 4 Hydrogen (via Antigravity IDE) for scaffolding, test generation, and diagnostics.
- **Flawed AI Logic Caught & Fixed:**
  1. *Non-Monotonic Quantile Trees:* Initial AI code used `HistGradientBoostingRegressor(loss="quantile", monotonic_cst=...)`, assuming `scikit-learn` enforced monotonicity on quantile leaf medians. `test_liquidity_degradation_monotonicity` exposed spread drops (`201.18 -> 198.74 bps`) as staleness rose (`25 -> 45 days`). **Fix:** Switched to `loss="squared_error"` (constrained Newton steps) with conformal quantile calibration.
  2. *Coupon Feature Leakage:* Initial features included raw `coupon_rate`, causing `-25 bps` spread bias when sovereign yields shifted `-58 bps` (`seed=2026`, `80%` coverage fell to `69%`). **Fix:** Restricted `coupon_rate` strictly to DCF cash-flow pricing.
