"""
config.py
---------
Single place for paths, seeds and feature lists, so every other file
agrees on them (no "magic" copies scattered across the project).
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIZ_DIR = PROJECT_ROOT / "visualizations"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---- targets -----------------------------------------------------------
TARGET = "delivery_time_min"          # regression target (minutes)
ON_TIME_COL = "on_time_delivery"      # 1 = on time, 0 = late (raw column)
LATE_TARGET = "is_late"               # classification target we build (1 = late)

# ---- features ----------------------------------------------------------
# DISPATCH features = information a dispatcher really has BEFORE the truck leaves.
NUMERIC_DISPATCH = [
    "distance_km",
    "shipment_volume",
    "number_of_stops",
    "dispatch_hour",
    "is_weekend",      # engineered from day_of_week
    "is_peak_hour",    # engineered from dispatch_hour
    "traffic_index",   # expected traffic level at dispatch (0-10)
]
CATEGORICAL = ["route_type", "weather"]   # weather = FORECAST at dispatch
DISPATCH_FEATURES = NUMERIC_DISPATCH + CATEGORICAL

# LEAKY features = only known DURING / AFTER the trip. Kept ONLY for a
# comparison model that shows how much leakage inflates the score.
LEAKY_FEATURES = ["fuel_cost", "delay_minutes"]
FULL_FEATURES = NUMERIC_DISPATCH + LEAKY_FEATURES + CATEGORICAL

FEATURE_SETS = {
    "dispatch": DISPATCH_FEATURES,   # honest, usable at dispatch time
    "full_leaky": FULL_FEATURES,     # reference only
}

ROUTE_TYPES = ["Urban", "Suburban", "Rural"]
PEAK_HOURS = [7, 8, 9, 16, 17, 18, 19]

# ---- risk tiers (probability of being late) ---------------------------
RISK_HIGH = 0.50
RISK_MEDIUM = 0.30
