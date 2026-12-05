"""
main.py
-------
Runs the whole project end-to-end.

    python main.py                                  # non-linear, 10,000 shipments (default)
    python main.py --scenario linear --n 1200       # the original-style dataset
    python main.py --quick                          # skip hyper-parameter tuning (faster)

Pipeline
  1. generate / load data          6. honest test-set evaluation (once)
  2. validate + split 80/20        7. prediction interval
  3. cross-validate ALL models     8. late-risk classifier + cost-based threshold
  4. tune the ensemble models      9. validate risk tiers, simulate impact
  5. choose best by CV (not test)  10. save outputs, charts and a deployable bundle
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import (CV_FOLDS, DATA_DIR, FEATURE_SETS, LATE_TARGET, MODELS_DIR,  # noqa: E402
                    NUMERIC_DISPATCH, OUTPUTS_DIR, RANDOM_STATE, TARGET, VIZ_DIR)
from evaluate_model import (permutation_importance_table, plot_actual_vs_predicted,  # noqa: E402
                            plot_leakage_comparison, plot_model_comparison,
                            plot_net_benefit_curve, plot_residuals, plot_risk_validation)
from generate_data import dataset_path, generate_logistics_data  # noqa: E402
from optimization import (DEFAULT_COSTS, analyze_transportation_cost, assign_risk_tier,  # noqa: E402
                          choose_classifier, classifier_test_metrics, compute_action_thresholds,
                          find_cost_optimal_threshold, out_of_fold_probability,
                          recommend_actions, sensitivity_table, simulate_impact,
                          validate_risk_tiers)
from preprocess import get_xy, prepare_data  # noqa: E402
from train_model import (cross_validate_models, fit_and_test, get_models,  # noqa: E402
                         prediction_interval_width, select_best_model, tune_model)


def banner(text: str):
    print("\n" + "=" * 60 + f"\n{text}\n" + "=" * 60)


def compute_kpis(df: pd.DataFrame, high_risk_count: int) -> dict:
    return {"total_shipments": int(len(df)),
            "avg_delivery_time_min": float(df[TARGET].mean()),
            "median_delivery_time_min": float(df[TARGET].median()),
            "avg_distance_km": float(df["distance_km"].mean()),
            "avg_transportation_cost": float(df["transportation_cost"].mean()),
            "avg_delay_min": float(df["delay_minutes"].mean()),
            "on_time_rate_pct": float(df["on_time_delivery"].mean() * 100),
            "high_risk_shipments": int(high_risk_count)}


def run(scenario: str = "nonlinear", n_records: int = 10000, seed: int = RANDOM_STATE,
        quick: bool = False) -> dict:
    t0 = time.time()
    run_name = f"{scenario}_{n_records}"
    out_dir, viz_dir = OUTPUTS_DIR / run_name, VIZ_DIR / run_name
    for d in (DATA_DIR, MODELS_DIR, out_dir, viz_dir):
        d.mkdir(parents=True, exist_ok=True)

    banner(f"LOGISTICS PREDICTIVE ANALYTICS  |  {scenario} data, {n_records:,} shipments")

    # 1. data ---------------------------------------------------------------
    csv_path = dataset_path(scenario, n_records)
    if not csv_path.exists():
        generate_logistics_data(n_records, seed, scenario).to_csv(csv_path, index=False)
        print(f"[main] Generated {csv_path.name}")
    prep = prepare_data(csv_path, random_state=seed)
    df, train_df, test_df = prep["df"], prep["train_df"], prep["test_df"]
    X_train, y_train = get_xy(train_df, "dispatch")
    X_test, y_test = get_xy(test_df, "dispatch")

    # 2. cross-validate every model (dispatch-time features only) -----------
    banner("Cross-validation: every model, same folds, training data only")
    models = get_models("dispatch", seed)
    if not quick:
        for name in ("Random Forest", "Gradient Boosting"):
            tuned, _ = tune_model(models[name], name, X_train, y_train)
            models[f"{name} (Tuned)"] = tuned
    cv_table = cross_validate_models(models, X_train, y_train, CV_FOLDS, seed)
    best_name = select_best_model(cv_table)

    # 3. test set, used ONCE, for reporting ---------------------------------
    banner("Test-set evaluation (selection was already made by CV)")
    fitted, test_table, preds = fit_and_test(models, X_train, y_train, X_test, y_test)
    comparison = cv_table.merge(test_table, on="Model")
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    print(comparison[["Model", "CV_MAE", "Test_MAE", "Test_RMSE", "Test_R2"]].round(3).to_string(index=False))
    best_model, best_pred = fitted[best_name], preds[best_name]
    best_test = test_table.set_index("Model").loc[best_name].to_dict()

    # 4. leakage comparison (Option B) --------------------------------------
    banner("Leakage check: dispatch-time features vs full (leaky) features")
    base_disp = get_models("dispatch", seed)
    _, leak_disp, _ = fit_and_test(base_disp, X_train, y_train, X_test, y_test)
    Xf_train, _ = get_xy(train_df, "full_leaky")
    Xf_test, _ = get_xy(test_df, "full_leaky")
    _, leak_full, _ = fit_and_test(get_models("full_leaky", seed), Xf_train, y_train, Xf_test, y_test)
    leak_df = pd.concat([leak_disp.assign(feature_set="dispatch"),
                         leak_full.assign(feature_set="full_leaky")], ignore_index=True)
    leak_df.to_csv(out_dir / "leakage_comparison.csv", index=False)
    print(leak_df.pivot(index="Model", columns="feature_set", values="Test_MAE").round(2))

    # 5. prediction interval ------------------------------------------------
    q = prediction_interval_width(best_model, X_train, y_train, coverage=0.90, cv=CV_FOLDS,
                                  random_state=seed)
    inside = float(np.mean(np.abs(y_test.to_numpy() - best_pred) <= q))
    print(f"[main] 90% interval half-width = +/-{q:.1f} min; real coverage on test = {inside:.1%}")

    # 6. charts + importance -------------------------------------------------
    plot_model_comparison(cv_table, viz_dir)
    plot_actual_vs_predicted(y_test, best_pred, viz_dir, f" ({best_name})")
    plot_residuals(y_test, best_pred, viz_dir)
    importance = permutation_importance_table(best_model, X_test, y_test, out_dir, viz_dir, seed)
    plot_leakage_comparison(leak_df, viz_dir)
    print("[main] Top drivers:", importance["feature"].head(4).tolist())

    # 7. late-risk classifier -------------------------------------------------
    banner("Late-delivery risk")
    Xc_train, yc_train = get_xy(train_df, "dispatch", LATE_TARGET)
    Xc_test, yc_test = get_xy(test_df, "dispatch", LATE_TARGET)
    clf_name, clf, clf_cv_auc = choose_classifier(Xc_train, yc_train, "dispatch", seed)
    clf_fitted = clone(clf).fit(Xc_train, yc_train)
    clf_metrics = classifier_test_metrics(clf_fitted, Xc_test, yc_test)
    print(f"[main] Test ROC-AUC={clf_metrics['ROC_AUC']:.3f}, PR-AUC={clf_metrics['PR_AUC']:.3f} "
          f"(base late rate {clf_metrics['late_rate']:.1%})")

    # Threshold is chosen on TRAINING data only (out-of-fold probabilities) ...
    p_train_oof = out_of_fold_probability(clf, Xc_train, yc_train, seed)
    threshold, sweep = find_cost_optimal_threshold(p_train_oof, yc_train.to_numpy(), DEFAULT_COSTS)
    # ... and its benefit is measured on the untouched TEST set.
    p_test = clf_fitted.predict_proba(Xc_test)[:, 1]
    tier_validation = validate_risk_tiers(assign_risk_tier(p_test, threshold), yc_test.to_numpy())
    impact = simulate_impact(p_test, yc_test.to_numpy(), threshold)
    sensitivity = sensitivity_table(p_test, yc_test.to_numpy())
    print("Risk tiers on the held-out test set:")
    print(tier_validation.round(3).to_string(index=False))
    print(impact.round(0).to_string(index=False))
    plot_risk_validation(tier_validation, viz_dir)
    plot_net_benefit_curve(sweep, threshold, viz_dir)

    # Score ALL shipments with out-of-fold probabilities (for the shipment-level CSV)
    X_all, y_late_all = get_xy(df, "dispatch", LATE_TARGET)
    p_late = out_of_fold_probability(clf, X_all, y_late_all, seed)
    tiers = assign_risk_tier(p_late, threshold)

    # 8. per-shipment outputs ---------------------------------------------------
    action_th = compute_action_thresholds(train_df)
    oof_minutes = cross_val_predict(clone(best_model), X_all, df[TARGET],
                                    cv=KFold(CV_FOLDS, shuffle=True, random_state=seed))
    scores = df[["shipment_id", "route_type", "weather", "distance_km", "shipment_volume",
                 "number_of_stops", "traffic_index", "is_peak_hour"]].copy()
    scores["predicted_delivery_time"] = oof_minutes.round(1)
    scores["p_late"] = p_late.round(4)
    scores["risk_level"] = tiers
    scores["actually_late"] = y_late_all.to_numpy()
    scores["recommended_action"] = [recommend_actions(r, t, action_th)
                                    for (_, r), t in zip(scores.iterrows(), tiers)]
    scores.to_csv(out_dir / "shipment_risk_scores.csv", index=False)
    scores[scores["risk_level"] == "High Risk"].to_csv(out_dir / "high_risk_routes.csv", index=False)
    tier_validation.to_csv(out_dir / "risk_tier_validation.csv", index=False)
    impact.to_csv(out_dir / "impact_simulation.csv", index=False)
    sensitivity.to_csv(out_dir / "impact_sensitivity.csv", index=False)

    test_out = test_df[["shipment_id", "route_type", "weather", "distance_km", "number_of_stops"]].copy()
    test_out["actual_delivery_time"] = y_test.to_numpy()
    test_out["predicted_delivery_time"] = best_pred.round(1)
    test_out["prediction_error"] = (y_test.to_numpy() - best_pred).round(1)
    test_out["range_low"] = (best_pred - q).clip(min=0).round(1)
    test_out["range_high"] = (best_pred + q).round(1)
    test_out.to_csv(out_dir / "predictions.csv", index=False)

    cost_summary = analyze_transportation_cost(df)
    cost_summary.to_csv(out_dir / "cost_summary_by_route.csv")
    high_risk_count = int((tiers == "High Risk").sum())
    kpis = compute_kpis(df, high_risk_count)

    # 9. deployable bundle ---------------------------------------------------------
    bundle = {"regressor": best_model, "classifier": clf_fitted, "interval_q": q,
              "interval_coverage": 0.90, "risk_threshold": threshold,
              "action_thresholds": action_th,
              "training_ranges": {c: (float(train_df[c].min()), float(train_df[c].max()))
                                  for c in NUMERIC_DISPATCH},
              "route_distance_ranges": {r: (float(g.min()), float(g.max())) for r, g in
                                        train_df.groupby("route_type")["distance_km"]},
              "metadata": {"scenario": scenario, "n_records": n_records, "best_model": best_name,
                           "classifier": clf_name, "seed": seed}}
    joblib.dump(bundle, MODELS_DIR / f"{run_name}_bundle.pkl")
    joblib.dump(bundle, MODELS_DIR / "latest_bundle.pkl")

    summary = {"scenario": scenario, "n_records": n_records, "seed": seed, "quick": quick,
               "best_model": best_name, "best_test_metrics": best_test,
               "cv_table": cv_table.round(4).to_dict("records"),
               "leakage": leak_df.round(4).to_dict("records"),
               "interval": {"half_width_min": q, "test_coverage": inside},
               "top_features": importance.head(6).round(3).to_dict("records"),
               "classifier": {"name": clf_name, "cv_auc": clf_cv_auc, **clf_metrics},
               "risk_threshold": threshold, "costs_assumed": DEFAULT_COSTS,
               "tier_validation": tier_validation.round(4).to_dict("records"),
               "impact": impact.round(1).to_dict("records"),
               "kpis": kpis, "runtime_seconds": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (OUTPUTS_DIR / "latest_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    banner("KPI SUMMARY")
    for k, v in kpis.items():
        print(f"{k:<28} {v:,.2f}")
    print(f"\nBest regression model (by CV): {best_name}  |  Test MAE={best_test['Test_MAE']:.2f} min, "
          f"R2={best_test['Test_R2']:.4f}")
    print(f"Done in {time.time() - t0:.0f}s. Outputs -> {out_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Logistics delivery-time prediction pipeline")
    parser.add_argument("--scenario", choices=["linear", "nonlinear"], default="nonlinear")
    parser.add_argument("--n", type=int, default=10000, help="number of shipments")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--quick", action="store_true", help="skip hyper-parameter tuning")
    args = parser.parse_args()
    run(args.scenario, args.n, args.seed, args.quick)
