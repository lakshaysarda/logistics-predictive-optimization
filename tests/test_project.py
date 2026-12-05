"""Fast unit tests (about 20 seconds). Run with:  pytest -q"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from config import DISPATCH_FEATURES, FULL_FEATURES, LEAKY_FEATURES, LATE_TARGET
from features import engineer_features
from generate_data import generate_logistics_data
from optimization import (assign_risk_tier, compute_action_thresholds, find_cost_optimal_threshold,
                          net_benefit, recommend_actions, simulate_impact, validate_risk_tiers,
                          DEFAULT_COSTS)
from predict import predict_shipment, validate_inputs
from preprocess import build_preprocessor, get_xy, prepare_data
from train_model import evaluate_predictions


# ---------------------------------------------------------------- data
def test_generator_is_reproducible():
    a = generate_logistics_data(300, 7, "linear")
    b = generate_logistics_data(300, 7, "linear")
    pd.testing.assert_frame_equal(a, b)


def test_generator_shape_and_scenarios_differ():
    lin = generate_logistics_data(500, 1, "linear")
    non = generate_logistics_data(500, 1, "nonlinear")
    assert len(lin) == 500 and lin["shipment_id"].is_unique
    assert not np.allclose(lin["delivery_time_min"], non["delivery_time_min"])
    assert lin["shipment_volume"].isna().sum() == 5            # 1% blanked on purpose
    assert set(lin["weather"]) <= {"Clear", "Rain", "Fog", "Storm"}


def test_generator_rejects_unknown_scenario():
    with pytest.raises(ValueError):
        generate_logistics_data(10, 1, "banana")


# ---------------------------------------------------------------- leakage guard
def test_dispatch_features_exclude_leaky_columns():
    assert not set(LEAKY_FEATURES) & set(DISPATCH_FEATURES)
    assert set(LEAKY_FEATURES) <= set(FULL_FEATURES)
    assert "delivery_time_min" not in FULL_FEATURES


def test_engineered_features():
    df = pd.DataFrame({"day_of_week": [0, 5, 6], "dispatch_hour": [8, 12, 17]})
    out = engineer_features(df)
    assert out["is_weekend"].tolist() == [0, 1, 1]
    assert out["is_peak_hour"].tolist() == [1, 0, 1]


# ---------------------------------------------------------------- preprocessing
def test_split_has_no_overlap(tmp_path):
    path = tmp_path / "d.csv"
    generate_logistics_data(400, 3, "linear").to_csv(path, index=False)
    prep = prepare_data(path, verbose=False)
    assert not set(prep["train_df"].index) & set(prep["test_df"].index)
    assert len(prep["train_df"]) == 320 and len(prep["test_df"]) == 80


def test_preprocessor_handles_missing_and_unknown_categories():
    df = engineer_features(generate_logistics_data(300, 2, "linear"))
    X, _ = get_xy(df, "dispatch")
    pre = build_preprocessor("dispatch").fit(X)
    odd = X.head(3).copy()
    odd.loc[odd.index[0], "shipment_volume"] = np.nan          # missing value
    odd.loc[odd.index[1], "route_type"] = "Hovercraft"          # never seen in training
    out = pre.transform(odd)
    assert not np.isnan(out).any()


# ---------------------------------------------------------------- metrics + risk
def test_metrics_perfect_prediction():
    m = evaluate_predictions(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1


def test_risk_tiers_and_threshold():
    tiers = assign_risk_tier([0.9, 0.2, 0.05], high_threshold=0.3)
    assert list(tiers) == ["High Risk", "Medium Risk", "Low Risk"]


def test_cost_threshold_matches_theory():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    late = (rng.random(20000) < p).astype(int)                 # perfectly calibrated
    t, _ = find_cost_optimal_threshold(p, late, DEFAULT_COSTS)
    theory = DEFAULT_COSTS["cost_intervention"] / (DEFAULT_COSTS["success_rate"] * DEFAULT_COSTS["cost_late"])
    assert abs(t - theory) < 0.05


def test_model_beats_doing_nothing_and_random():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    late = (rng.random(5000) < p).astype(int)
    t = 0.3
    table = simulate_impact(p, late, t).set_index("strategy")["net_benefit"]
    assert table["Act on model's High Risk shipments"] > table["Do nothing"]
    assert table["Act on model's High Risk shipments"] > table["Act on every shipment"]
    assert net_benefit(p, late, 1.01, DEFAULT_COSTS) == 0     # flag nobody -> zero


def test_higher_tiers_are_later():
    rng = np.random.default_rng(2)
    p = rng.random(10000)
    late = (rng.random(10000) < p).astype(int)
    v = validate_risk_tiers(assign_risk_tier(p, 0.4), late).set_index("tier")["late_rate"]
    assert v["High Risk"] > v["Medium Risk"] > v["Low Risk"]


def test_recommendations_depend_on_cause():
    th = {"distance_km": 60, "number_of_stops": 6, "shipment_volume": 14, "traffic_index": 6}
    many_stops = pd.Series({"number_of_stops": 9, "distance_km": 10, "shipment_volume": 5,
                            "is_peak_hour": 0, "traffic_index": 2, "weather": "Clear"})
    stormy = many_stops.copy()
    stormy["number_of_stops"], stormy["weather"] = 2, "Storm"
    assert "stops" in recommend_actions(many_stops, "High Risk", th)
    assert "storm" in recommend_actions(stormy, "High Risk", th)
    assert recommend_actions(many_stops, "Low Risk", th) == "Standard scheduling"


# ---------------------------------------------------------------- prediction API
@pytest.fixture(scope="module")
def tiny_bundle():
    df = engineer_features(generate_logistics_data(800, 5, "linear"))
    df[LATE_TARGET] = 1 - df["on_time_delivery"]
    X, y = get_xy(df, "dispatch")
    reg = Pipeline([("prep", build_preprocessor("dispatch")), ("model", LinearRegression())]).fit(X, y)
    clf = Pipeline([("prep", build_preprocessor("dispatch")),
                    ("model", LogisticRegression(max_iter=500))]).fit(X, df[LATE_TARGET])
    return {"regressor": reg, "classifier": clf, "interval_q": 25.0, "interval_coverage": 0.9,
            "risk_threshold": 0.35, "action_thresholds": compute_action_thresholds(df),
            "training_ranges": {"distance_km": (2.0, 150.0)},
            "route_distance_ranges": {"Urban": (2.0, 25.0)}}


GOOD = {"route_type": "Urban", "distance_km": 15, "number_of_stops": 3, "shipment_volume": 8,
        "dispatch_hour": 8, "day_of_week": 1, "weather": "Rain", "traffic_index": 6}


def test_predict_returns_sensible_output(tiny_bundle):
    out = predict_shipment(tiny_bundle, GOOD)
    assert out["predicted_minutes"] > 0
    assert out["range_low"] <= out["predicted_minutes"] <= out["range_high"]
    assert 0 <= out["p_late"] <= 1
    assert out["risk_tier"] in {"High Risk", "Medium Risk", "Low Risk"}


def test_predict_rejects_bad_input():
    with pytest.raises(ValueError):
        validate_inputs({**GOOD, "distance_km": -5})
    with pytest.raises(ValueError):
        validate_inputs({**GOOD, "route_type": "Spaceport"})
    with pytest.raises(ValueError):
        validate_inputs({**GOOD, "weather": "Hail"})


def test_predict_warns_about_unusual_route_distance(tiny_bundle):
    out = predict_shipment(tiny_bundle, {**GOOD, "distance_km": 90})
    assert any("unusual" in w for w in out["warnings"])
