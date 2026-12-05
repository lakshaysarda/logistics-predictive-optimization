"""
experiments.py
--------------
Multi-seed benchmark: does the winner depend on the dataset (and on luck)?

For every dataset x feature set x seed we
  1. generate a fresh dataset with that seed,
  2. split 80/20 with that seed,
  3. fit every base model and score it on the test set.
Then we report the MEAN and the SPREAD (std) over seeds.

    python experiments.py                  # 5 seeds
    python experiments.py --seeds 3        # faster
"""

import argparse
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from config import OUTPUTS_DIR, VIZ_DIR  # noqa: E402
from evaluate_model import plot_benchmark  # noqa: E402
from features import engineer_features  # noqa: E402
from generate_data import generate_logistics_data  # noqa: E402
from preprocess import get_xy  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from train_model import fit_and_test, get_models  # noqa: E402

DATASETS = [("linear", 1200), ("linear", 10000), ("nonlinear", 10000)]


def run_benchmark(n_seeds: int = 5) -> pd.DataFrame:
    rows, t0 = [], time.time()
    for scenario, n in DATASETS:
        for seed in range(1, n_seeds + 1):
            df = engineer_features(generate_logistics_data(n, seed, scenario))
            train, test = train_test_split(df, test_size=0.2, random_state=seed)
            for feature_set in ("dispatch", "full_leaky"):
                Xtr, ytr = get_xy(train, feature_set)
                Xte, yte = get_xy(test, feature_set)
                _, table, _ = fit_and_test(get_models(feature_set, seed, fast=True), Xtr, ytr, Xte, yte)
                for r in table.to_dict("records"):
                    rows.append({"dataset": f"{scenario} ({n:,})", "feature_set": feature_set,
                                 "seed": seed, "Model": r["Model"], "MAE": r["Test_MAE"],
                                 "RMSE": r["Test_RMSE"], "R2": r["Test_R2"]})
            print(f"[experiments] {scenario} n={n} seed={seed} done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame):
    summary = (results.groupby(["dataset", "feature_set", "Model"])
               .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                    R2_mean=("R2", "mean"), R2_std=("R2", "std")).reset_index())
    # how often does each model have the lowest MAE in a given seed?
    best = (results[results["feature_set"] == "dispatch"]
            .loc[lambda d: d.groupby(["dataset", "seed"])["MAE"].idxmin()])
    wins = best.groupby(["dataset", "Model"]).size().rename("seeds_won").reset_index()
    return summary, wins


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(exist_ok=True)
    VIZ_DIR.mkdir(exist_ok=True)
    res = run_benchmark(args.seeds)
    summary, wins = summarise(res)
    res.to_csv(OUTPUTS_DIR / "benchmark_results.csv", index=False)
    summary.to_csv(OUTPUTS_DIR / "benchmark_summary.csv", index=False)
    wins.to_csv(OUTPUTS_DIR / "benchmark_wins.csv", index=False)
    plot_benchmark(summary, VIZ_DIR)
    pd.set_option("display.width", 160)
    print("\nDispatch-time features, mean test MAE (+/- std over seeds):")
    print(summary[summary["feature_set"] == "dispatch"].round(2).to_string(index=False))
    print("\nSeeds each model won (dispatch features):")
    print(wins.to_string(index=False))
    print("\nLeakage effect: mean MAE with vs without delay & fuel (best model per dataset)")
    piv = summary.pivot_table(index=["dataset", "Model"], columns="feature_set", values="MAE_mean")
    print(piv.round(2).to_string())
