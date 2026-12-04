# Yubi Engineering Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Deterministic, uncertainty-calibrated valuation engine for non-actively traded corporate fixed-income instruments. Combines a **Nelson-Siegel-Svensson (NSS)** sovereign benchmark curve, a **kernel-weighted comparable-bond matrix**, **monotonically constrained asymmetric quantile models**, and **Mondrian Conformalized Quantile Regression (CQR)** to guarantee finite-sample coverage across liquidity tiers.

## Repository Structure

```text
.
├── README.md            # Architectural execution flow & run commands
├── SUBMISSION.md        # Technical engineering write-up (<= 800 words)
├── Dockerfile           # Reproducible Python 3.11.5 container definition
├── pyproject.toml       # Strictly pinned build & package metadata
├── requirements.txt     # Exact pinned dependency lockfile
├── Makefile             # Convenience targets (`make run`, `make test`)
├── src/
│   ├── models.py            # BondSpec, CreditRating, DayCountConvention, ValuationResult
│   ├── daycount.py          # ACT/365F, ACT/360, ACT/ACT ISDA, 30/360 US & schedules
│   ├── yield_curve.py       # NSS sovereign curve fitter & analytical DCF/duration/DV01 pricer
│   ├── market_simulator.py  # Dynamic DGP, stress regimes, and CSV/JSON dataset loaders
│   ├── valuation_engine.py  # CompBank matrix, monotonic GBDT scales, Mondrian CQR & live adapter
│   ├── invariants.py        # Runtime & audit mathematical invariant verifier
│   ├── metrics.py           # Point error, coverage, Winkler score, pinball loss, calibration curve
│   └── cli.py               # One-command CLI (`run`, `evaluate`, `benchmark`)
└── tests/
    ├── test_daycount_and_pricer.py
    ├── test_invariants.py
    └── test_edge_cases_and_cli.py
```

## One-Command Execution Routine

Run end-to-end training, conformal calibration, out-of-sample & adversarial stress evaluation, invariant verification, and latency benchmarking in ~6 seconds:

```bash
python -m src.cli run
```

Or via `make` / Docker:

```bash
make run
# or containerized:
docker build -t yubi-illiquid-valuation . && docker run --rm yubi-illiquid-valuation
```

### Additional Commands

```bash
# Run full unit, edge-case, and invariant test suite
python -m pytest -v

# Value an external CSV bond portfolio + sovereign curve
python -m src.cli evaluate --bonds outputs/sample_market/bonds.csv --curve outputs/sample_market/sovereign_curve.csv --confidence 0.90

# Run latency percentile & batch throughput micro-benchmark
python -m src.cli benchmark
```

## Architectural Execution Flow

1. **Sovereign Curve Calibration (`yield_curve.py`)**: Fits a 6-parameter Nelson-Siegel-Svensson curve $r(T)$ to sovereign benchmarks via bounded Levenberg-Marquardt (`scipy.optimize.least_squares`).
2. **Comparable-Bond Matrix (`valuation_engine.py`)**: Indexes liquid/observed bonds by rating notch, $\log(1+\text{tenor})$, sector, seniority, and quote freshness to compute kernel-weighted comparable spread, dispersion, and effective sample count $N_{\text{eff}}$ (with leave-one-out masking during training).
3. **Monotonic Spread & Asymmetric Scale Estimation**: Fits a median spread model $\hat{m}(x)$ (`HistGradientBoostingRegressor(loss="quantile", quantile=0.50)`) plus 3-fold out-of-fold upside/downside dispersion scale models $\hat{u}^+(x), \hat{u}^-(x)$ (`quantile=0.80`), enforcing `monotonic_cst=+1` on credit notch, seniority, quote staleness, bid-ask width, inverse turnover, and negative log issue size.
4. **Mondrian Conformal Calibration**: Computes normalized asymmetric nonconformity scores $E_i$ on an untouched calibration split stratified by `LiquidityTier` (`liquid`, `semi_liquid`, `illiquid`), guaranteeing finite-sample distribution-free coverage $\mathbb{P}(Y \in \hat{C}(X)) \ge 1 - \alpha$.
5. **Deterministic DCF Mapping & Invariant Audit (`daycount.py`, `invariants.py`)**: Maps calibrated spread bounds $[s_{\text{low}}, s_{\text{med}}, s_{\text{high}}]$ through exact cash-flow discounting (preserving $\partial P / \partial y < 0$ and convexity asymmetry), outputs Modified Duration, Convexity, DV01, Confidence Score, and spread attribution, and audits every output against zero-violation system invariants.
