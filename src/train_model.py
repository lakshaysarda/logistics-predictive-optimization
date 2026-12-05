"""
train_model.py
---------------
Builds, compares, tunes and evaluates regression models.

Fixes vs the old version:
  * every model is a Pipeline (preprocessing + estimator in one object)
  * ALL models are compared with the SAME 5-fold cross-validation
  * the best model is chosen from cross-validation on the TRAINING data;
    the test set is used only once, at the end
  * two more models: Ridge and Gradient Boosting
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (KFold, RandomizedSearchCV, cross_val_predict,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CV_FOLDS, RANDOM_STATE  # noqa: E402
from preprocess import build_preprocessor  # noqa: E402


# ----------------------------------------------------------------------
# models
# ----------------------------------------------------------------------
def get_models(feature_set: str = "dispatch", random_state: int = RANDOM_STATE,
               fast: bool = False) -> dict:
    """Return {name: untrained Pipeline}. fast=True uses smaller forests (benchmarks)."""
    n_trees = 100 if fast else 200
    estimators = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=10,
                                               random_state=random_state),
        "Random Forest": RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=3,
                                               random_state=random_state, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=random_state),
    }
    return {name: Pipeline([("prep", build_preprocessor(feature_set)), ("model", est)])
            for name, est in estimators.items()}


TUNING_SPACES = {
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [8, 12, 16, None],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": [0.6, 1.0],
    },
    "Gradient Boosting": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_iter": [150, 300, 500],
        "model__max_depth": [3, 5, 8, None],
        "model__min_samples_leaf": [10, 20, 40],
    },
}


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred) -> dict:
    """MAE (avg miss in minutes), RMSE (punishes big misses), R2 (share explained)."""
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


def cross_validate_models(models: dict, X_train, y_train, cv: int = CV_FOLDS,
                          random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Score EVERY model with the same 5 folds. Returns mean and std per metric."""
    folds = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring = {"MAE": "neg_mean_absolute_error",
               "RMSE": "neg_root_mean_squared_error",
               "R2": "r2"}
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X_train, y_train, cv=folds, scoring=scoring, n_jobs=1)
        rows.append({"Model": name,
                     "CV_MAE": -res["test_MAE"].mean(), "CV_MAE_std": res["test_MAE"].std(),
                     "CV_RMSE": -res["test_RMSE"].mean(), "CV_RMSE_std": res["test_RMSE"].std(),
                     "CV_R2": res["test_R2"].mean(), "CV_R2_std": res["test_R2"].std()})
        print(f"[train_model] CV {name:<22} MAE={rows[-1]['CV_MAE']:.2f} "
              f"(+/-{rows[-1]['CV_MAE_std']:.2f})  R2={rows[-1]['CV_R2']:.4f}")
    return pd.DataFrame(rows).sort_values("CV_MAE").reset_index(drop=True)


def tune_model(pipeline: Pipeline, name: str, X_train, y_train, n_iter: int = 6,
               cv: int = 3, random_state: int = RANDOM_STATE):
    """RandomizedSearchCV: try n_iter random combinations from the grid (faster than all)."""
    search = RandomizedSearchCV(clone(pipeline), TUNING_SPACES[name], n_iter=n_iter, cv=cv,
                                scoring="neg_mean_absolute_error", random_state=random_state,
                                n_jobs=1, refit=True)
    search.fit(X_train, y_train)
    print(f"[train_model] Tuned {name}: best CV MAE={-search.best_score_:.2f}, "
          f"params={ {k.replace('model__', ''): v for k, v in search.best_params_.items()} }")
    return search.best_estimator_, search.best_params_


def select_best_model(cv_table: pd.DataFrame) -> str:
    """Pick the model with the lowest CROSS-VALIDATED MAE (never the test set)."""
    best = cv_table.sort_values(["CV_MAE", "CV_RMSE"]).iloc[0]["Model"]
    print(f"[train_model] Best model by cross-validation: {best}")
    return best


def fit_and_test(models: dict, X_train, y_train, X_test, y_test):
    """Fit every model on the training set, score once on the test set."""
    fitted, rows, preds = {}, [], {}
    for name, model in models.items():
        model = clone(model).fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name], preds[name] = model, pred
        rows.append({"Model": name, **{f"Test_{k}": v for k, v in
                                       evaluate_predictions(y_test, pred).items()}})
    return fitted, pd.DataFrame(rows), preds


def prediction_interval_width(pipeline: Pipeline, X_train, y_train, coverage: float = 0.90,
                              cv: int = CV_FOLDS, random_state: int = RANDOM_STATE) -> float:
    """Half-width q so that about `coverage` of shipments land inside pred +/- q.

    Uses out-of-fold residuals (errors on rows the model did not train on), so the
    interval is honest about real-world error instead of training error.
    """
    folds = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=folds)
    return float(np.quantile(np.abs(y_train.to_numpy() - oof), coverage))
