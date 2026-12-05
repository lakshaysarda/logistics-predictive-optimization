"""
generate_data.py
-----------------
Generates a SYNTHETIC logistics dataset with built-in relationships.

Two scenarios (this is the key upgrade):
  * "linear"    - delivery time is an additive straight-line formula + noise.
                  A linear model SHOULD win here (it matches the formula).
  * "nonlinear" - adds interactions, curves, thresholds and noise that grows
                  with distance. Tree-based models SHOULD win here.

Having both lets us show *when* each model family wins instead of just
saying "Linear Regression won".

Rows are SHIPMENTS (not people/users).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR  # noqa: E402
from features import engineer_features  # noqa: E402

ROUTES = ["Urban", "Suburban", "Rural"]


def generate_logistics_data(
    n_records: int = 10000,
    random_state: int = 42,
    scenario: str = "linear",
    missing_rate: float = 0.01,
) -> pd.DataFrame:
    """Generate a synthetic shipment dataset.

    Parameters
    ----------
    n_records    : number of shipments.
    random_state : seed for reproducibility.
    scenario     : "linear" or "nonlinear" (see module docstring).
    missing_rate : fraction of shipment_volume values blanked out, so the
                   preprocessing pipeline's imputer is actually exercised.
    """
    if scenario not in {"linear", "nonlinear"}:
        raise ValueError("scenario must be 'linear' or 'nonlinear'")

    rng = np.random.default_rng(random_state)

    # 1. identifiers, route type, dates, dispatch hour -------------------
    shipment_id = [f"SHP{str(i).zfill(6)}" for i in range(1, n_records + 1)]
    route_types = rng.choice(ROUTES, size=n_records, p=[0.45, 0.35, 0.20])

    date_offsets = rng.integers(0, 365, size=n_records)
    delivery_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(date_offsets, unit="D")
    day_of_week = delivery_date.dayofweek.to_numpy()          # 0=Mon ... 6=Sun
    dispatch_hour = rng.integers(5, 21, size=n_records)       # 05:00 - 20:00

    is_urban = (route_types == "Urban").astype(int)
    is_rural = (route_types == "Rural").astype(int)

    # helper columns (is_weekend / is_peak_hour) from the SAME shared function
    tmp = engineer_features(pd.DataFrame({"day_of_week": day_of_week,
                                          "dispatch_hour": dispatch_hour}))
    is_weekend = tmp["is_weekend"].to_numpy()
    is_peak = tmp["is_peak_hour"].to_numpy()

    # 2. distance depends on route type ----------------------------------
    distance_km = np.zeros(n_records)
    for route, (low, high) in {"Urban": (2, 25), "Suburban": (10, 60), "Rural": (30, 150)}.items():
        mask = route_types == route
        distance_km[mask] = rng.uniform(low, high, size=mask.sum())
    distance_km = np.round(distance_km, 2)

    # 3. shipment volume --------------------------------------------------
    shipment_volume = np.round(rng.gamma(shape=3.0, scale=3.0, size=n_records) + 1, 2)
    shipment_volume = np.clip(shipment_volume, 1, 40)

    # 4. stops (more distance -> more stops) ------------------------------
    base_stops = 1 + (distance_km / 20)
    number_of_stops = np.clip(rng.poisson(lam=base_stops), 1, 15)

    # 4b. weather and traffic ----------------------------------------------
    # 'weather' and 'traffic_index' are FORECAST values known at dispatch time.
    # The truck experiences the ACTUAL values, which differ a bit from the
    # forecast (real forecasts are sometimes wrong) -> irreducible error.
    month = delivery_date.month.to_numpy()
    weather_levels = np.array(["Clear", "Rain", "Fog", "Storm"])
    rainy = np.isin(month, [6, 7, 8, 9])
    winter = np.isin(month, [12, 1, 2])
    weather = np.empty(n_records, dtype=object)
    for mask, probs in [(rainy, [0.50, 0.38, 0.04, 0.08]),
                        (winter, [0.60, 0.10, 0.26, 0.04]),
                        (~rainy & ~winter, [0.72, 0.18, 0.07, 0.03])]:
        weather[mask] = rng.choice(weather_levels, size=mask.sum(), p=probs)
    wrong = rng.random(n_records) < 0.15                       # 15% of forecasts miss
    weather_actual = np.where(wrong, rng.choice(weather_levels, size=n_records), weather)
    is_rain = (weather_actual == "Rain").astype(int)
    is_fog = (weather_actual == "Fog").astype(int)
    is_storm = (weather_actual == "Storm").astype(int)

    traffic_index = np.clip(3.0 + 2.5 * is_peak + 1.5 * is_urban - 1.2 * is_weekend
                            + rng.normal(0, 1.0, n_records), 0, 10)
    traffic_actual = np.clip(traffic_index + rng.normal(0, 0.8, n_records), 0, 10)
    traffic_index = np.round(traffic_index, 1)

    # 5. fuel cost (post-trip actual; strongly tied to distance) ----------
    fuel_rate = np.select([is_urban == 1, route_types == "Suburban", is_rural == 1],
                          [9.5, 7.5, 6.0])
    fuel_cost = np.round(np.clip(distance_km * fuel_rate + rng.normal(0, 15, n_records), 20, None), 2)

    # 6. delay minutes (operational delay; worse at peak hours) -----------
    delay_shape = np.select([is_urban == 1, route_types == "Suburban", is_rural == 1],
                            [2.2, 1.6, 1.0])
    delay_scale = 8.0 * np.where(is_peak == 1, 1.3, 1.0)
    delay_minutes = np.round(rng.gamma(shape=delay_shape, scale=delay_scale), 1)

    # 7. delivery time (TARGET) ------------------------------------------
    route_overhead = np.select([is_urban == 1, route_types == "Suburban", is_rural == 1],
                               [15, 8, 5])

    # the part a planner could know at dispatch time (no delay, no fuel)
    planner_estimate = (30 + distance_km * 1.8 + number_of_stops * 6.0
                        + shipment_volume * 0.8 + route_overhead)

    # additive effects of time of day, weekday, weather and traffic
    dispatch_core = (planner_estimate + 8 * is_peak - 5 * is_weekend
                     + 4.0 * is_rain + 3.0 * is_fog + 10.0 * is_storm
                     + 2.0 * traffic_actual)

    if scenario == "linear":
        noise_sd = 10.0
        core = dispatch_core
    else:
        noise_sd = 6.0 + 0.06 * distance_km                    # noise grows with distance
        core = (dispatch_core
                + 5.0 * number_of_stops * is_urban              # urban stops are slower (interaction)
                + 0.9 * number_of_stops ** 2                    # curve: many stops cost extra
                + 1.2 * np.maximum(distance_km - 100, 0) * is_rural   # long rural hinge
                + 20.0 * (shipment_volume > 15)                 # bulky-load threshold
                + 25.0 * is_peak * is_urban                     # rush hour hits cities hardest
                + 18.0 * is_rain * is_urban                     # rain: big city slowdown
                + 0.30 * distance_km * is_storm                 # storms hurt long trips more
                + 15.0 * is_fog * is_rural                      # fog on rural highways
                + 10.0 * np.maximum(traffic_actual - 6, 0)       # congestion threshold
                + 1.0 * traffic_actual * number_of_stops)       # stops cost more in traffic

    delivery_time_min = core + delay_minutes + rng.normal(0, 1, n_records) * noise_sd
    delivery_time_min = np.round(np.clip(delivery_time_min, 15, None), 1)

    # 8. transportation cost ---------------------------------------------
    transportation_cost = (distance_km * 2.2 + fuel_cost * 0.9 + number_of_stops * 12.0
                           + rng.normal(0, 20, n_records))
    transportation_cost = np.round(np.clip(transportation_cost, 50, None), 2)

    # 9. on-time flag: did the actual time beat the PROMISED time? --------
    # The promise is a simple planner estimate (it knows expected traffic but not
    # weather or the non-linear effects) + 15% buffer + 20 minutes.
    # Peak hours, delays, extra stops, etc. push shipments past the promise,
    # so lateness is genuinely connected to delivery time (unlike before).
    # (the non-linear world is harsher, so its SLA buffer is looser - otherwise
    # most shipments would be late and a 'risk' flag would be meaningless)
    buffer_mult, buffer_add = (1.15, 20) if scenario == "linear" else (1.55, 30)
    promised_time_min = np.round((planner_estimate + 2.0 * traffic_index) * buffer_mult + buffer_add, 1)
    on_time_delivery = (delivery_time_min <= promised_time_min).astype(int)

    df = pd.DataFrame({
        "shipment_id": shipment_id,
        "delivery_date": delivery_date,
        "day_of_week": day_of_week,
        "dispatch_hour": dispatch_hour,
        "route_type": route_types,
        "weather": weather,
        "traffic_index": traffic_index,
        "distance_km": distance_km,
        "shipment_volume": shipment_volume,
        "number_of_stops": number_of_stops,
        "fuel_cost": fuel_cost,
        "delay_minutes": delay_minutes,
        "transportation_cost": transportation_cost,
        "promised_time_min": promised_time_min,
        "delivery_time_min": delivery_time_min,
        "on_time_delivery": on_time_delivery,
    })

    # realistic gaps (so the imputer in the pipeline has something to do)
    if missing_rate > 0:
        miss_idx = rng.choice(n_records, size=int(n_records * missing_rate), replace=False)
        df.loc[miss_idx, "shipment_volume"] = np.nan

    return df


def dataset_path(scenario: str, n_records: int) -> Path:
    return DATA_DIR / f"logistics_{scenario}_{n_records}.csv"


def main(scenario: str = "nonlinear", n_records: int = 10000, random_state: int = 42):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_logistics_data(n_records, random_state, scenario)
    path = dataset_path(scenario, n_records)
    df.to_csv(path, index=False)
    print(f"[generate_data] {scenario}: {len(df)} shipments -> {path}")
    return df


if __name__ == "__main__":
    for sc, n in [("linear", 1200), ("linear", 10000), ("nonlinear", 10000)]:
        main(sc, n)
