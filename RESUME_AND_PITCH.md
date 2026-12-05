# Resume bullets and interview pitch

Every number below is measured in this project. Keep the word **synthetic** in at least one bullet:
an interviewer who discovers it later will trust you less than one who hears it from you first.

## Resume bullets (pick 3-4)

- Built an end-to-end ML pipeline (Python, scikit-learn) predicting shipment delivery time and late-delivery risk on **10,000 synthetic shipments**; compared 5 regressors with a shared 5-fold CV inside a leakage-safe `Pipeline`, reaching **14.3 min test MAE (R² 0.96)** with Gradient Boosting.
- Identified and **quantified target leakage**: post-trip features made models look ~27% better (MAE 10.5 vs 14.3 min) but are unavailable at dispatch, so the deployed model uses dispatch-time features only.
- Designed a **late-risk classifier with a cost-based threshold**; on held-out data the High-Risk tier was late **73% of the time vs 17% overall**, and a simulation (assumed costs) showed positive net benefit vs negative for acting on everything or random targeting.
- Benchmarked **3 datasets × 5 seeds**: linear models won on linear data (5/5 seeds), gradient boosting on non-linear data (5/5), showing model choice should follow data structure.
- Shipped a **Streamlit demo**, 16 unit tests and a GitHub Actions CI pipeline; replaced coefficient-based importance with permutation importance.

**One-line version:** *Leakage-aware ML pipeline predicting delivery time and late risk (10k synthetic shipments); 14.3 min MAE, risk tier 73% vs 17% late rate, Streamlit app + CI.*

## 30-second pitch

> "I built a delivery-time and late-risk predictor for logistics. The interesting part wasn't the model, it was the
> discipline around it. My first version used delay and fuel cost as features, which are only known after the trip,
> so I rebuilt it to use dispatch-time information only and measured how much leakage had flattered the score, about 27%.
> I compare models with cross-validation, test once, and benchmark across datasets and seeds, which showed linear models win on
> linear data and gradient boosting wins on non-linear data. Then I turned predictions into a late-risk flag with a cost-based
> threshold, and checked it works: the high-risk group is late 73% of the time versus 17% overall. The data is synthetic, so I
> treat the scores as proof the method works, not real-world accuracy."

## Own the weaknesses before they are found

- **"It's synthetic."** Yes. It lets me control the true relationships, so I can prove leakage and model-choice effects. The next step is validating on a real trip-duration dataset.
- **"AUC 0.96 is suspiciously high."** In synthetic data, lateness is largely determined by forecastable conditions. Real operations have unpredictable causes, so I'd expect much lower.
- **"Your costs are made up."** They are assumptions, which is why I include a sensitivity table showing where acting stops being worth it.
- **"Did tuning help?"** Barely (14.08 → 14.10 CV MAE). The default was already near-optimal, and tuned CV is slightly optimistic because it isn't nested.

## Numbers to memorize

| Fact | Value |
|---|---|
| Dataset | 10,000 shipments, 80/20 split (8,000 / 2,000) |
| Best model (non-linear data) | Gradient Boosting, CV MAE 14.08, test MAE 14.34, R² 0.961 |
| Linear Regression on same data | CV MAE 17.06 |
| Leakage gap | 14.3 → 10.5 min MAE with delay + fuel |
| Prediction range | ± 28.9 min, 89.4% empirical coverage |
| Risk tiers (test) | High 72.7% late, Medium 18.6%, Low 2.1%; overall 17.3% |
| Cost threshold | 0.34 (theory: 15 / (0.5 × 100) = 0.30) |
| Benchmark | Linear wins linear data 5/5; GB wins non-linear 5/5 |
