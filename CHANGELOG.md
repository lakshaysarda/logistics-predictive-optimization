# What was fixed, and why

Each row is a weakness found in the original project, why it mattered, and where it was fixed.
Use this as your answer to *"what did you improve?"* in interviews.

## Correctness and honesty

| # | Original problem | Why it mattered | Fix |
|---|---|---|---|
| 1 | `delay_minutes` and `fuel_cost` used as features | Only known **after** the trip → target leakage; scores looked great but unusable at dispatch | Honest **dispatch-time** feature set; leaky set kept only for a measured comparison (`config.py`, `main.py`) |
| 2 | Best model chosen using **test-set** MAE | Test set stopped being unseen → optimistic score | Winner chosen by **cross-validation on training data**; test used once (`train_model.select_best_model`) |
| 3 | Cross-validation run on Random Forest only | Unfair comparison between models | **All** models scored with the same 5 folds (`cross_validate_models`) |
| 4 | Imputation computed on the full data before the split | Small test-set leakage | Imputer, scaler and encoder are inside a **sklearn Pipeline** fitted on training rows only (`preprocess.build_preprocessor`) |
| 5 | Encoding re-implemented by hand in `predict.py` | Train/serve skew: one edit and predictions silently go wrong | Saved Pipeline used at prediction; shared `features.py` |
| 6 | One-hot with all 3 dummies + intercept | Dummy-variable trap → unstable, uninterpretable coefficients | `drop='first'`, `handle_unknown='ignore'` |
| 7 | Importance = \|coefficient\| on unscaled features | Compared minutes-per-km with minutes-per-stop (unfair); route dummies looked "important" for the wrong reason | **Permutation importance** on original features |
| 8 | Results from a single seed / single dataset | "Linear wins" might be luck | Benchmark: 3 datasets × 5 seeds, mean ± std (`experiments.py`) |
| 9 | Only linear synthetic data | Linear model always wins; trees never get a fair chance | Added a **non-linear** scenario (interactions, thresholds, heteroscedastic noise) |

## Risk logic

| # | Original problem | Fix |
|---|---|---|
| 10 | "High Risk" = top 10% of predicted times: not about lateness, always flags 10% | Risk = **probability of being late** vs a promised time (classifier) |
| 11 | `on_time_delivery` unrelated to delivery time | Derived from actual vs promised time, so it is coherent with the target |
| 12 | Risk scored on the 240 test rows while README said "all shipments" | Out-of-fold scoring of **all** shipments + validation on the held-out test set |
| 13 | Arbitrary 90th-percentile threshold | **Cost-based threshold** + sensitivity table |
| 14 | Nobody checked if the flag works | Tier validation: High 72.7% late vs Low 2.1% |
| 15 | Same action list for every risky shipment | **Cause-aware** recommendations (stops, distance, load, peak/traffic, weather) |
| 16 | No business-impact estimate | Simulation vs do-nothing / act-on-all / random, with assumptions stated |

## Engineering and presentation

| # | Original problem | Fix |
|---|---|---|
| 17 | Duplicate check included unique `shipment_id` (could never fire) | Duplicates checked ignoring the ID |
| 18 | `predict.py` rebuilt the risk threshold from a CSV, fallback 120 min | Threshold saved inside the model bundle |
| 19 | "High" vs "High Risk" labels; wrong return type hint; unused `FEATURE_COLUMNS` | Single `assign_risk_tier`, cleaned code |
| 20 | Single-number predictions | Prediction **ranges** (empirical coverage 89.4% for a 90% target) |
| 21 | No input validation | Range/category checks and out-of-distribution warnings |
| 22 | README claims not matching code ("$", "all shipments", "last year") | README rewritten from measured results |
| 23 | Flat R² chart; correlations of 0.99 presented as findings | Zoomed axis; labelled "by construction" |
| 24 | Date column unused; no weather/traffic | Added dispatch hour, weekday, weather forecast, traffic level |
| 25 | Magic numbers and paths scattered across files | `config.py` |
| 26 | No tests, no demo | 16 unit tests, GitHub Actions CI, Streamlit app |
