# logistics-predictive-optimization

# 🚚 Predicting Delivery Time & Late-Delivery Risk in Logistics

**🔗 Live demo:** (https://logistics-predictive-optimization-9bew3dlekt2phjdmumrfg6.streamlit.app/)

An end-to-end machine-learning project that predicts **how long a shipment will take** and
**how likely it is to arrive late**, using only information a dispatcher has *before the truck
leaves*, then turns those predictions into **cause-aware operational actions**.

> ⚠️ **Data is synthetic** (generated with known rules, see [Datasets](#datasets)). Scores show the
> pipeline works as designed, **not** real-world accuracy. The project is built to show sound ML
> practice: leakage control, fair model comparison, honest evaluation and decision-focused output.

**Try it:** `streamlit run app.py` → enter a shipment → get predicted time, a range, late-risk and a recommended action.

---

## Results at a glance

Headline run: **10,000 shipments, non-linear scenario, dispatch-time features only**
(80/20 split; models chosen by 5-fold cross-validation on the training set; test set used once).

| | Result |
|---|---|
| Best regression model (chosen by CV) | **Gradient Boosting** |
| Test MAE / RMSE / R² | **14.3 min** / 18.4 min / 0.961 |
| 90% prediction range | prediction **± 28.9 min** (covers 89.4% of test shipments) |
| Late-risk classifier (test) | ROC-AUC 0.958, PR-AUC 0.841 (17.3% of shipments are late) |
| **High-Risk tier is actually late** | **72.7%** of the time vs 17.3% overall |
| Low-Risk tier is actually late | 2.1% of the time |

### 1. Who wins depends on the data (5 seeds × 3 datasets, mean test MAE ± std)

| Dataset | Linear Reg. | Ridge | Random Forest | Gradient Boosting | Decision Tree | Winner |
|---|---|---|---|---|---|---|
| Linear, 1,200 rows | **12.02** ± 0.38 | 12.04 | 13.66 | 13.70 | 15.51 | Linear (5/5 seeds) |
| Linear, 10,000 rows | **12.47** ± 0.12 | 12.47 | 13.42 | 12.90 | 14.62 | Linear/Ridge (5/5) |
| Non-linear, 10,000 rows | 17.51 ± 0.35 | 17.51 | 15.58 | **14.18** ± 0.11 | 19.65 | Gradient Boosting (5/5) |

When the signal is a straight line, simple models win. When it has curves and interactions
(rush hour × city, rain × city, storms × distance, congestion thresholds), boosted trees win by ~3 minutes.
The point is *matching the model to the data*, not assuming a favourite.

![benchmark](visualizations/benchmark_by_dataset.png)

### 2. Target leakage: how much a "too good" model flatters itself

`delay_minutes` and `fuel_cost` are only known **during or after** the trip. Including them makes models look better but makes
them useless for dispatch decisions. Both versions were trained and compared:

| Test MAE (min) | Dispatch-time features (honest) | + delay & fuel (leaky) |
|---|---|---|
| Gradient Boosting, non-linear 10k | **14.3** | 10.5 (looks 27% better, but unusable) |
| Linear Regression, linear 10k (5-seed mean) | **12.5** | 8.2 |

The honest model is the one deployed.

![leakage](visualizations/nonlinear_10000/leakage_comparison.png)

### 3. Does the risk flag actually work? (held-out test set)

Risk = probability a shipment exceeds its **promised delivery time**. The threshold is chosen by **cost**
(false alarm vs missed late delivery), not an arbitrary percentile.

| Risk tier | Shipments | Actually late |
|---|---|---|
| High | 406 | **72.7%** |
| Medium | 113 | 18.6% |
| Low | 1,481 | 2.1% |
| All | 2,000 | 17.3% |

Simulated impact on the test set (assumed costs: late = 100, intervention = 15, 50% success):

| Strategy | Shipments flagged | Late caught | Net benefit |
|---|---|---|---|
| Do nothing | 0 | 0 | 0 |
| Act on everything | 2,000 | 347 | −12,650 |
| Act on a random sample (same size) | 406 | 84 | −1,890 |
| **Act on the model's High-Risk shipments** | **406** | **295 of 347** | **+8,660** |

> These costs are **assumptions**, not measurements. `outputs/*/impact_sensitivity.csv` shows how the best
> threshold shifts with different assumptions (e.g. if interventions rarely work and cost a lot, acting is never worth it).

![risk](visualizations/nonlinear_10000/risk_routes.png)

---

## What makes this project different

| Practice | How it is done here |
|---|---|
| **No target leakage** | Separate dispatch-time feature set; leaky version kept only as a measured comparison |
| **No preprocessing leakage** | Imputation, scaling and one-hot encoding live inside a scikit-learn `Pipeline` fitted on training rows only |
| **No train/serve skew** | The saved Pipeline is used at prediction time; no hand-written encoding in `predict.py` |
| **Fair model selection** | Every model scored with the same 5-fold CV; winner picked by CV, test set touched once |
| **Not one lucky seed** | Benchmark over 3 datasets × 5 seeds with spread reported |
| **Decision-focused** | Late-risk probabilities, cost-based threshold, validated tiers, cause-aware recommendations |
| **Honest uncertainty** | Prediction ranges from out-of-fold residuals; out-of-range inputs trigger warnings |
| **Engineering hygiene** | Config file, input validation, 16 unit tests, GitHub Actions CI, Streamlit demo |

## How it works

```mermaid
flowchart LR
    A[Synthetic data<br/>linear / non-linear] --> B[Validate + split 80/20]
    B --> C[Pipeline: impute, scale, one-hot]
    C --> D[5-fold CV on 5 models<br/>+ tuned ensembles]
    D --> E[Pick best by CV]
    E --> F[Test set, once]
    C --> G[Late-risk classifier]
    G --> H[Cost-based threshold]
    H --> I[Risk tiers + validation + impact simulation]
    F --> J[Prediction range]
    I --> K[Cause-aware recommended actions]
    J --> L[Streamlit app / CLI]
    K --> L
```

### Features (known at dispatch time)
`distance_km`, `shipment_volume`, `number_of_stops`, `route_type`, `dispatch_hour`, day of week
(→ `is_weekend`), `is_peak_hour`, `weather` (forecast), `traffic_index` (expected level).

### Models compared
Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting (+ randomized-search-tuned
Random Forest and Gradient Boosting). Late-risk: Logistic Regression vs Gradient Boosting classifier (CV ROC-AUC).

### Datasets
Rows are **shipments**. Generated by `src/generate_data.py` with known rules:
- **Linear**: delivery time is an additive formula of distance, stops, volume, route, peak hour, weekend, weather and traffic, plus noise.
- **Non-linear**: adds interactions and thresholds (urban stops, rush hour in cities, rain in cities, storms × distance, fog on rural roads, congestion threshold, bulky-load penalty, stops² curve) and noise that grows with distance.
- Weather and traffic are **forecasts**; the truck experiences slightly different actual values (forecast error is built in).
- "Late" means delivery time exceeded a **promised time** set by a simple planner estimate + buffer. ~1% of `shipment_volume` is blanked to exercise imputation.

## Run it

```bash
pip install -r requirements.txt

python main.py                                   # headline run: non-linear, 10,000 shipments (~75 s)
python main.py --scenario linear --n 1200        # original-style small dataset
python main.py --quick                           # skip hyper-parameter tuning
python experiments.py                            # multi-seed benchmark (~1 min)

streamlit run app.py                             # interactive demo
python src/predict.py                            # command-line predictor (interactive)
pip install -r requirements-dev.txt && pytest -q  # 16 tests
```

## Project structure

```
├── main.py                 # runs the whole pipeline
├── experiments.py          # multi-seed, multi-dataset benchmark
├── app.py                  # Streamlit demo
├── config.py               # paths, seeds, feature lists, risk settings
├── src/
│   ├── generate_data.py    # synthetic data (linear / non-linear)
│   ├── features.py         # shared feature engineering
│   ├── preprocess.py       # validation, split, sklearn preprocessing
│   ├── train_model.py      # models, CV, tuning, intervals
│   ├── evaluate_model.py   # charts, permutation importance
│   ├── optimization.py     # late-risk, cost threshold, simulation, recommendations
│   └── predict.py          # reusable prediction API + CLI
├── tests/                  # 16 unit tests
├── outputs/<run>/          # tables (comparison, predictions, risk scores, ...)
├── visualizations/<run>/   # charts
└── CHANGELOG.md            # every bug found, and how it was fixed
```

## Honest limitations

- **Synthetic data.** Results demonstrate the method; they do not predict real-world performance. High scores partly reflect that the data was generated from formulas.
- The late-risk ROC-AUC (0.958) is high because lateness in the synthetic world is largely determined by forecastable conditions. Real operations have more unpredictable causes.
- Business costs in the impact simulation are **assumptions**.
- Hyper-parameter tuning barely helped (default Gradient Boosting was already near-optimal), and tuned CV scores are slightly optimistic because tuning is not nested.
- Prediction ranges use a single width for all shipments, although real error grows with distance.
- Not validated on real operational data, and no time-ordered (forward-in-time) validation.

## Future work
Validate on a real trip-duration dataset · time-based validation · distance-dependent (quantile) prediction intervals · route-level optimization (stop sequencing) · FastAPI service for live scoring.

## Version history
- **v1.0-original** (git tag): 1,200 synthetic shipments, 3 models, best model picked on the test set,
  features included post-trip delay and fuel cost.
- **v2 (this version)**: leakage-aware features, 10,000 shipments with linear and non-linear scenarios,
  cross-validated model selection, cost-based late-risk model, Streamlit demo, tests and CI.
  See CHANGELOG.md for all 26 fixes
