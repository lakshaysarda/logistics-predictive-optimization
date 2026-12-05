"""
predict.py
----------
Predict delivery time + late-risk for ONE new shipment.

Because the saved model is a sklearn Pipeline, ALL preprocessing (filling gaps,
scaling, one-hot encoding) travels inside it. This file no longer rebuilds the
encoding by hand (that was the old train/serve-skew risk).

Use it two ways:
    python src/predict.py                       # asks questions interactively
    python src/predict.py --distance_km 40 --shipment_volume 12 --number_of_stops 4 \
        --route_type Urban --weather Rain --traffic_index 6.5 --dispatch_hour 8 --day_of_week 1
"""

import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DISPATCH_FEATURES, MODELS_DIR, ROUTE_TYPES  # noqa: E402
from features import engineer_features  # noqa: E402
from optimization import assign_risk_tier, recommend_actions  # noqa: E402

WEATHER_TYPES = ["Clear", "Rain", "Fog", "Storm"]
DEFAULT_BUNDLE = MODELS_DIR / "latest_bundle.pkl"

# (label, min, max) allowed values; hard limits guard against typos
LIMITS = {
    "distance_km": ("Distance (km)", 0.5, 400),
    "shipment_volume": ("Shipment volume (load units)", 0.5, 80),
    "number_of_stops": ("Number of stops", 1, 30),
    "traffic_index": ("Expected traffic level (0 = free, 10 = gridlock)", 0, 10),
    "dispatch_hour": ("Dispatch hour (0-23)", 0, 23),
    "day_of_week": ("Day of week (0=Mon ... 6=Sun)", 0, 6),
}


def load_bundle(path: Path = DEFAULT_BUNDLE) -> dict:
    """Load the saved models + settings, with a friendly error if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}. Run 'python main.py' first.")
    return joblib.load(path)


def validate_inputs(inputs: dict) -> dict:
    """Check types and ranges; raise ValueError with a clear message otherwise."""
    clean = {}
    for key, (label, lo, hi) in LIMITS.items():
        try:
            value = float(inputs[key])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{label}: please provide a number")
        if not lo <= value <= hi:
            raise ValueError(f"{label}: must be between {lo} and {hi}")
        clean[key] = value
    for key in ("number_of_stops", "dispatch_hour", "day_of_week"):
        clean[key] = int(round(clean[key]))
    if inputs.get("route_type") not in ROUTE_TYPES:
        raise ValueError(f"Route type must be one of {ROUTE_TYPES}")
    if inputs.get("weather") not in WEATHER_TYPES:
        raise ValueError(f"Weather must be one of {WEATHER_TYPES}")
    clean["route_type"], clean["weather"] = inputs["route_type"], inputs["weather"]
    return clean


def out_of_range_warnings(bundle: dict, clean: dict) -> list:
    """Warn if an input is far outside what the model saw in training (extrapolation)."""
    warnings = []
    for col, (lo, hi) in bundle.get("training_ranges", {}).items():
        if col in clean and not lo <= clean[col] <= hi:
            warnings.append(f"{col}={clean[col]} is outside the training range "
                            f"({lo:.1f}-{hi:.1f}); the prediction is less reliable.")
    lo_hi = bundle.get("route_distance_ranges", {}).get(clean.get("route_type"))
    if lo_hi and not lo_hi[0] <= clean["distance_km"] <= lo_hi[1]:
        warnings.append(f"{clean['route_type']} routes in the training data were "
                        f"{lo_hi[0]:.0f}-{lo_hi[1]:.0f} km; {clean['distance_km']:.0f} km is an "
                        f"unusual combination, so treat this prediction with caution.")
    return warnings


def predict_shipment(bundle: dict, inputs: dict) -> dict:
    """Return predicted time, range, late probability, risk tier and recommended actions."""
    clean = validate_inputs(inputs)
    row = engineer_features(pd.DataFrame([clean]))
    X = row[DISPATCH_FEATURES]

    minutes = float(bundle["regressor"].predict(X)[0])
    q = bundle["interval_q"]
    p_late = float(bundle["classifier"].predict_proba(X)[0, 1])
    tier = str(assign_risk_tier([p_late], bundle["risk_threshold"])[0])
    actions = recommend_actions(row.iloc[0], tier, bundle["action_thresholds"])
    return {"predicted_minutes": minutes,
            "range_low": max(0.0, minutes - q), "range_high": minutes + q,
            "interval_coverage": bundle.get("interval_coverage", 0.90),
            "p_late": p_late, "risk_tier": tier, "actions": actions,
            "warnings": out_of_range_warnings(bundle, clean)}


# ----------------------------------------------------------------------
# command-line interface
# ----------------------------------------------------------------------
def _ask_number(key: str) -> float:
    label, lo, hi = LIMITS[key]
    while True:
        try:
            value = float(input(f"{label} [{lo}-{hi}]: ").strip())
            if lo <= value <= hi:
                return value
        except ValueError:
            pass
        print(f"  Please enter a number between {lo} and {hi}.")


def _ask_choice(label: str, options: list) -> str:
    while True:
        raw = input(f"{label} ({'/'.join(options)}): ").strip().title()
        if raw in options:
            return raw
        print(f"  Please choose one of: {', '.join(options)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict delivery time and late-risk.")
    for key in LIMITS:
        parser.add_argument(f"--{key}", type=float)
    parser.add_argument("--route_type", choices=ROUTE_TYPES)
    parser.add_argument("--weather", choices=WEATHER_TYPES)
    parser.add_argument("--model", default=str(DEFAULT_BUNDLE))
    args = parser.parse_args(argv)

    try:
        bundle = load_bundle(args.model)
    except FileNotFoundError as err:
        print(err)
        sys.exit(1)

    print("=" * 52, "\nLOGISTICS DELIVERY TIME PREDICTOR\n", "=" * 52, sep="")
    inputs = {key: getattr(args, key) if getattr(args, key) is not None else _ask_number(key)
              for key in LIMITS}
    inputs["route_type"] = args.route_type or _ask_choice("Route type", ROUTE_TYPES)
    inputs["weather"] = args.weather or _ask_choice("Weather forecast", WEATHER_TYPES)

    try:
        out = predict_shipment(bundle, inputs)
    except ValueError as err:
        print(f"Invalid input: {err}")
        sys.exit(1)

    print("\n" + "-" * 52)
    print(f"Predicted delivery time : {out['predicted_minutes']:.0f} min "
          f"(about {out['interval_coverage']:.0%} likely between "
          f"{out['range_low']:.0f} and {out['range_high']:.0f})")
    print(f"Chance of being late    : {out['p_late']:.0%}")
    print(f"Risk level              : {out['risk_tier']}")
    print(f"Recommended action      : {out['actions']}")
    for w in out["warnings"]:
        print(f"Warning: {w}")
    print("-" * 52)


if __name__ == "__main__":
    main()
