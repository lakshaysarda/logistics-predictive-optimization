"""
evaluate_model.py
------------------
Tables and charts that explain how good the models are and why.

Changes vs the old version
  * importance is PERMUTATION importance (works for every model, fair across features)
  * comparison charts show cross-validation error bars
  * new charts: leakage comparison, risk validation, cost-vs-threshold curve
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

sns.set_style("whitegrid")


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[evaluate_model] Saved chart -> {path}")


def plot_model_comparison(cv_df: pd.DataFrame, viz_dir: Path):
    """CV MAE (lower is better) and CV R2 (higher is better), with +/- 1 std error bars."""
    df = cv_df.sort_values("CV_MAE")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = sns.color_palette("viridis", len(df))
    axes[0].bar(df["Model"], df["CV_MAE"], yerr=df["CV_MAE_std"], color=colors, capsize=4)
    axes[0].set_title("Cross-validated MAE (lower is better)")
    axes[0].set_ylabel("Minutes")
    axes[1].bar(df["Model"], df["CV_R2"], yerr=df["CV_R2_std"], color=colors, capsize=4)
    lo = max(0, df["CV_R2"].min() - 0.02)
    axes[1].set_ylim(lo, min(1.0, df["CV_R2"].max() + 0.01))   # zoom so differences are visible
    axes[1].set_title("Cross-validated R² (higher is better, axis zoomed)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
    _save(fig, viz_dir / "model_comparison.png")


def plot_actual_vs_predicted(y_test, y_pred, viz_dir: Path, title_suffix: str = ""):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.3, s=12, color="#2563eb")
    lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lim, lim, color="red", linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual delivery time (min)")
    ax.set_ylabel("Predicted delivery time (min)")
    ax.set_title(f"Actual vs Predicted{title_suffix}")
    ax.legend()
    _save(fig, viz_dir / "actual_vs_predicted.png")


def plot_residuals(y_test, y_pred, viz_dir: Path) -> np.ndarray:
    """Residual = actual - predicted. A healthy plot is an even band around zero."""
    residuals = np.asarray(y_test) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.3, s=12, color="#059669")
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted delivery time (min)")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("Residual plot")
    _save(fig, viz_dir / "residual_plot.png")
    return residuals


def permutation_importance_table(pipeline, X_test, y_test, outputs_dir: Path, viz_dir: Path,
                                 random_state: int = 42) -> pd.DataFrame:
    """Shuffle ONE original feature at a time and measure how much the error rises.

    Big rise in MAE = the model relied on that feature. Works for any model and is
    measured on the ORIGINAL columns (route_type is one feature, not two dummies).
    """
    res = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=random_state,
                                 scoring="neg_mean_absolute_error", n_jobs=1)
    imp = (pd.DataFrame({"feature": X_test.columns,
                         "mae_increase_minutes": res.importances_mean,
                         "std": res.importances_std})
           .sort_values("mae_increase_minutes", ascending=False).reset_index(drop=True))
    imp.to_csv(outputs_dir / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp["feature"], imp["mae_increase_minutes"], xerr=imp["std"], color="#7c3aed")
    ax.invert_yaxis()
    ax.set_xlabel("Increase in MAE when the feature is shuffled (minutes)")
    ax.set_title("Permutation feature importance")
    _save(fig, viz_dir / "feature_importance.png")
    return imp


def plot_leakage_comparison(leak_df: pd.DataFrame, viz_dir: Path):
    """Same model families, with vs without the post-trip (leaky) features."""
    pivot = leak_df.pivot(index="Model", columns="feature_set", values="Test_MAE")
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot[["dispatch", "full_leaky"]].plot(kind="bar", ax=ax, color=["#2563eb", "#dc2626"])
    ax.set_ylabel("Test MAE (minutes, lower is better)")
    ax.set_title("Leakage check: honest dispatch model vs full model using delay & fuel")
    ax.legend(["Dispatch-time features (honest)", "+ delay_minutes & fuel_cost (leaky)"])
    ax.set_ylim(0, pivot.max().max() * 1.3)                    # headroom for the legend
    ax.tick_params(axis="x", rotation=25)
    _save(fig, viz_dir / "leakage_comparison.png")


def plot_risk_validation(val_df: pd.DataFrame, viz_dir: Path):
    """Actual late rate per risk tier. A useful flag shows High >> Medium >> Low."""
    df = val_df[val_df["tier"] != "All shipments"]
    overall = val_df.loc[val_df["tier"] == "All shipments", "late_rate"].iloc[0]
    colors = {"High Risk": "#dc2626", "Medium Risk": "#f59e0b", "Low Risk": "#16a34a"}
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(df["tier"], df["late_rate"] * 100, color=[colors[t] for t in df["tier"]])
    ax.axhline(overall * 100, color="black", linestyle="--", label=f"Overall: {overall:.1%}")
    for i, (r, n) in enumerate(zip(df["late_rate"], df["shipments"])):
        ax.text(i, r * 100 + 1, f"{r:.0%}\n(n={n})", ha="center")
    ax.set_ylabel("Actual late rate (%)")
    ax.set_title("Risk tiers vs what really happened")
    ax.legend()
    _save(fig, viz_dir / "risk_routes.png")


def plot_net_benefit_curve(sweep: pd.DataFrame, best_t: float, viz_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep["threshold"], sweep["net_benefit"], color="#2563eb")
    ax.axvline(best_t, color="red", linestyle="--", label=f"Best threshold = {best_t:.2f}")
    ax.set_xlabel("Flag a shipment if P(late) is at least...")
    ax.set_ylabel("Simulated net benefit (assumed currency units)")
    ax.set_title("Choosing the risk threshold by cost")
    ax.legend()
    _save(fig, viz_dir / "threshold_cost_curve.png")


def plot_benchmark(summary: pd.DataFrame, viz_dir: Path):
    """Mean test MAE per model for each dataset (dispatch features), with std error bars."""
    sub = summary[summary["feature_set"] == "dispatch"]
    datasets = list(sub["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 5), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, datasets):
        d = sub[sub["dataset"] == ds].sort_values("MAE_mean")
        ax.bar(d["Model"], d["MAE_mean"], yerr=d["MAE_std"], capsize=4,
               color=sns.color_palette("viridis", len(d)))
        ax.set_title(ds)
        ax.set_ylabel("Test MAE (min)")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Who wins where? Mean test MAE over several random seeds", fontweight="bold")
    _save(fig, viz_dir / "benchmark_by_dataset.png")
