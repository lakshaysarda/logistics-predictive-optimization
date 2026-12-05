"""
features.py
-----------
Feature engineering that is shared by training AND prediction.

Why a shared file? Earlier, the one-hot encoding was written twice
(preprocess.py and predict.py). If one copy changed, the model silently
received wrong inputs ("train/serve skew"). Now there is ONE function.
"""

import pandas as pd

from config import PEAK_HOURS


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_weekend and is_peak_hour (pure row-wise rules, nothing is 'learned',
    so it is safe to apply before the train/test split)."""
    out = df.copy()
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_peak_hour"] = out["dispatch_hour"].isin(PEAK_HOURS).astype(int)
    return out
