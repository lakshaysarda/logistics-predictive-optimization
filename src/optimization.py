"""
optimization.py
----------------
Turns model output into operational decisions.

What changed vs the old version
  * "High Risk" is now the PROBABILITY a shipment is LATE (took longer than its
    promised time) - not "the slowest 10% of predictions".
  * The threshold is chosen by COST (false alarm vs missed late delivery),
    not an arbitrary percentile.
  * Every shipment is scored with OUT-OF-FOLD probabilities (the model never saw
    that shipment while training), so we can score all 10,000 honestly.
  * The risk flag is VALIDATED: do High-risk shipments really get late more often?
  * Recommendations depend on WHY a shipment is risky.
  * An impact SIMULATION estimates net benefit under stated assumptions.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CV_FOLDS, RANDOM_STATE  # noqa: E402
from preprocess import build_preprocessor  # noqa: E402

# Illustrative business assumptions for the simulation (NOT real figures).
DEFAULT_COSTS = {
    "cost_late": 100.0,         # cost of one late delivery (penalty + customer impact)
    "cost_intervention": 15.0,  # cost of acting on one flagged shipment
    "success_rate": 0.50,       # chance an intervention actually prevents the delay
}


# ----------------------------------------------------------------------
# late-delivery classifier
# ----------------------------------------------------------------------
def get_classifiers(feature_set: str = "dispatch", random_state: int = RANDOM_STATE) -> dict:
    return {
        "Logistic Regression": Pipeline([("prep", build_preprocessor(feature_set)),
                                         ("model", LogisticRegression(max_iter=1000))]),
        "Gradient Boosting": Pipeline([("prep", build_preprocessor(feature_set)),
                                       ("model", HistGradientBoostingClassifier(
                                           random_state=random_state))]),
    }


def choose_classifier(X_train, y_train, feature_set: str = "dispatch",
                      random_state: int = RANDOM_STATE):
    """Compare classifiers by cross-validated ROC-AUC on the training set; return the best."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    scores = {}
    for name, clf in get_classifiers(feature_set, random_state).items():
        scores[name] = cross_val_score(clf, X_train, y_train, cv=folds, scoring="roc_auc").mean()
        print(f"[optimization] CV ROC-AUC {name:<20} {scores[name]:.4f}")
    best = max(scores, key=scores.get)
    print(f"[optimization] Late-delivery classifier: {best}")
    return best, get_classifiers(feature_set, random_state)[best], scores


def out_of_fold_probability(clf, X, y, random_state: int = RANDOM_STATE) -> np.ndarray:
    """P(late) for every row, each predicted by a model that did not train on that row."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    return cross_val_predict(clone(clf), X, y, cv=folds, method="predict_proba")[:, 1]


def classifier_test_metrics(clf, X_test, y_test) -> dict:
    proba = clf.predict_proba(X_test)[:, 1]
    return {"ROC_AUC": roc_auc_score(y_test, proba),
            "PR_AUC": average_precision_score(y_test, proba),
            "late_rate": float(y_test.mean())}


# ----------------------------------------------------------------------
# cost-based threshold
# ----------------------------------------------------------------------
def net_benefit(proba: np.ndarray, is_late: np.ndarray, threshold: float, costs: dict) -> float:
    """Total simulated benefit if we act on every shipment with P(late) >= threshold."""
    flagged = proba >= threshold
    caught_late = (flagged & (is_late == 1)).sum()
    saved = caught_late * costs["success_rate"] * costs["cost_late"]
    spent = flagged.sum() * costs["cost_intervention"]
    return float(saved - spent)


def find_cost_optimal_threshold(proba, is_late, costs: dict = None):
    """Sweep thresholds and keep the one with the highest net benefit.

    Theory check: acting is worth it when p * success * cost_late > cost_intervention,
    i.e. p > cost_intervention / (success * cost_late). The sweep should land near that.
    """
    costs = costs or DEFAULT_COSTS
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    benefits = np.array([net_benefit(proba, is_late, t, costs) for t in grid])
    best_t = float(grid[benefits.argmax()])
    theory_t = costs["cost_intervention"] / (costs["success_rate"] * costs["cost_late"])
    print(f"[optimization] Cost-optimal threshold: {best_t:.2f} "
          f"(theory says ~{theory_t:.2f}); net benefit={benefits.max():,.0f}")
    return best_t, pd.DataFrame({"threshold": grid, "net_benefit": benefits})


def assign_risk_tier(proba, high_threshold: float) -> np.ndarray:
    """High: at/above the cost-optimal threshold. Medium: above half of it. Else Low."""
    proba = np.asarray(proba)
    return np.where(proba >= high_threshold, "High Risk",
                    np.where(proba >= high_threshold / 2, "Medium Risk", "Low Risk"))


def validate_risk_tiers(tiers, is_late) -> pd.DataFrame:
    """Do higher tiers REALLY have a higher late rate? This is the proof the flag works."""
    df = pd.DataFrame({"tier": tiers, "late": np.asarray(is_late)})
    out = df.groupby("tier")["late"].agg(shipments="size", late_rate="mean").reset_index()
    order = {"High Risk": 0, "Medium Risk": 1, "Low Risk": 2}
    out = out.sort_values("tier", key=lambda s: s.map(order)).reset_index(drop=True)
    out.loc[len(out)] = ["All shipments", len(df), df["late"].mean()]
    return out


def simulate_impact(proba, is_late, threshold: float, costs: dict = None, seed: int = 0) -> pd.DataFrame:
    """Compare 'use the model' with simple alternatives (simulation, assumed costs)."""
    costs = costs or DEFAULT_COSTS
    proba, is_late = np.asarray(proba), np.asarray(is_late)
    n = len(proba)
    rng = np.random.default_rng(seed)

    def row(label, flagged_mask):
        caught = int((flagged_mask & (is_late == 1)).sum())
        saved = caught * costs["success_rate"] * costs["cost_late"]
        spent = int(flagged_mask.sum()) * costs["cost_intervention"]
        return {"strategy": label, "shipments_flagged": int(flagged_mask.sum()),
                "late_caught": caught, "late_total": int(is_late.sum()),
                "net_benefit": saved - spent}

    model_flag = proba >= threshold
    random_flag = np.zeros(n, dtype=bool)
    random_flag[rng.choice(n, size=model_flag.sum(), replace=False)] = True
    return pd.DataFrame([
        row("Do nothing", np.zeros(n, dtype=bool)),
        row("Act on every shipment", np.ones(n, dtype=bool)),
        row("Act on a random sample (same size as model)", random_flag),
        row("Act on model's High Risk shipments", model_flag),
    ])


def sensitivity_table(proba, is_late) -> pd.DataFrame:
    """How does the model's benefit change if our cost assumptions are off?"""
    rows = []
    for success in [0.3, 0.5, 0.7]:
        for cost_int in [10, 15, 30]:
            costs = {**DEFAULT_COSTS, "success_rate": success, "cost_intervention": cost_int}
            t, _ = _quiet_threshold(proba, is_late, costs)
            rows.append({"success_rate": success, "cost_intervention": cost_int,
                         "best_threshold": t, "net_benefit": net_benefit(proba, is_late, t, costs)})
    return pd.DataFrame(rows)


def _quiet_threshold(proba, is_late, costs):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    b = np.array([net_benefit(proba, is_late, t, costs) for t in grid])
    return float(grid[b.argmax()]), b


# ----------------------------------------------------------------------
# cause-aware recommendations
# ----------------------------------------------------------------------
def compute_action_thresholds(df: pd.DataFrame) -> dict:
    """What counts as 'a lot' is taken from the data (75th percentile), not hard-coded."""
    return {"distance_km": float(df["distance_km"].quantile(0.75)),
            "number_of_stops": float(df["number_of_stops"].quantile(0.75)),
            "shipment_volume": float(df["shipment_volume"].quantile(0.75)),
            "traffic_index": 6.0}


def recommend_actions(row, risk_level: str, th: dict) -> str:
    """Suggest actions that match the REASONS the shipment looks risky."""
    if risk_level == "Low Risk":
        return "Standard scheduling"
    actions = []
    if row["number_of_stops"] >= th["number_of_stops"]:
        actions.append("consolidate or re-sequence stops")
    if row["distance_km"] >= th["distance_km"]:
        actions.append("start earlier or use a relay/hub for the long leg")
    if row["shipment_volume"] >= th["shipment_volume"]:
        actions.append("split the load or add vehicle capacity")
    if row["is_peak_hour"] == 1 or row["traffic_index"] >= th["traffic_index"]:
        actions.append("shift departure away from peak traffic")
    if row["weather"] in ("Rain", "Fog", "Storm"):
        actions.append(f"plan for {row['weather'].lower()} (buffer time or alternate route)")
    if not actions:
        actions.append("assign an experienced driver and monitor progress")
    prefix = "Monitor; " if risk_level == "Medium Risk" else ""
    return prefix + "; ".join(actions)


# ----------------------------------------------------------------------
# descriptive cost analysis
# ----------------------------------------------------------------------
def analyze_transportation_cost(df: pd.DataFrame) -> pd.DataFrame:
    """Average cost metrics per route type (descriptive only).

    NOTE: in this synthetic data, cost is computed from distance, fuel and stops,
    so the very high correlations are by construction, not a discovery.
    """
    cols = ["transportation_cost", "distance_km", "fuel_cost", "number_of_stops"]
    summary = df.groupby("route_type")[cols].mean().round(2)
    corr = df[cols].corr()["transportation_cost"].drop("transportation_cost").round(3)
    print("[optimization] Correlation with transportation_cost (by construction):",
          corr.to_dict())
    return summary
