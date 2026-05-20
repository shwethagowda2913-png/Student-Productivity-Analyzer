"""
Student Productivity Analyzer
preprocessing.py – Data loading, cleaning, feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
FEATURES = [
    "work_study_hours",
    "sleep_hours",
    "daily_screen_time_hours",
    "social_media_hours",
    "gaming_hours",
    "stress_num",
    "impact_num",
    "notifications_per_day",
    "app_opens_per_day",
    "age",
]

STRESS_MAP  = {"Low": 0, "Medium": 1, "High": 2}
IMPACT_MAP  = {"No": 0, "Yes": 1}
LABEL_ORDER = ["Low", "Medium", "High"]

# ─────────────────────────────────────────────
#  Load & clean
# ─────────────────────────────────────────────

def load_raw(csv_path: str) -> pd.DataFrame:
    """Read the raw CSV and return a cleaned DataFrame."""
    df = pd.read_csv(csv_path)
    return df


def engineer_features(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Add derived columns:
      - stress_num   (Low/Medium/High → 0/1/2)
      - impact_num   (No/Yes → 0/1)
      - productivity_score  (0–100 continuous)
      - productivity_level  (Low / Medium / High)
    """
    df = df.copy()
    np.random.seed(seed)

    df["stress_num"] = df["stress_level"].map(STRESS_MAP)
    df["impact_num"] = df["academic_work_impact"].map(IMPACT_MAP)

    # Productivity score formula
    df["productivity_score"] = (
        df["work_study_hours"]                         * 7.5
        + df["sleep_hours"]                            * 5.0
        + (10 - df["daily_screen_time_hours"].clip(0, 10)) * 2.5
        + (5  - df["social_media_hours"].clip(0, 5))   * 2.5
        + (2  - df["stress_num"])                      * 5.0
        + df["impact_num"]                             * -10
        + np.random.normal(0, 3, len(df))
    ).clip(0, 100)

    df["productivity_level"] = pd.cut(
        df["productivity_score"],
        bins=[0, 40, 70, 100],
        labels=LABEL_ORDER,
    )

    return df


def prepare_datasets(df: pd.DataFrame):
    """
    Return (X, y_cls, y_reg, le, scaler) after encoding & scaling.
    """
    df_clean = df.dropna(subset=FEATURES + ["productivity_level"])

    X_raw = df_clean[FEATURES].copy()
    y_cls_raw = df_clean["productivity_level"].astype(str)
    y_reg     = df_clean["productivity_score"].values

    le = LabelEncoder()
    le.fit(LABEL_ORDER)                       # ensures consistent order
    y_cls = le.transform(y_cls_raw)

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    return X, y_cls, y_reg, le, scaler, df_clean


def split_data(X, y_cls, y_reg, test_size=0.2, seed=42):
    """Train-test split (same indices for both targets)."""
    indices = np.arange(len(X))
    tr_idx, te_idx = train_test_split(indices, test_size=test_size,
                                      random_state=seed, stratify=y_cls)
    return (
        X[tr_idx], X[te_idx],
        y_cls[tr_idx], y_cls[te_idx],
        y_reg[tr_idx], y_reg[te_idx],
    )


# ─────────────────────────────────────────────
#  Predict on a single user input dict
# ─────────────────────────────────────────────

def build_user_row(
    work_study_hours: float,
    sleep_hours: float,
    daily_screen_time_hours: float,
    social_media_hours: float,
    gaming_hours: float,
    stress_level: str,
    academic_work_impact: str,
    notifications_per_day: int,
    app_opens_per_day: int,
    age: int,
) -> dict:
    """Convert raw user inputs into the feature dict expected by the model."""
    return {
        "work_study_hours":         work_study_hours,
        "sleep_hours":               sleep_hours,
        "daily_screen_time_hours":   daily_screen_time_hours,
        "social_media_hours":        social_media_hours,
        "gaming_hours":              gaming_hours,
        "stress_num":                STRESS_MAP.get(stress_level, 1),
        "impact_num":                IMPACT_MAP.get(academic_work_impact, 0),
        "notifications_per_day":     notifications_per_day,
        "app_opens_per_day":         app_opens_per_day,
        "age":                       age,
    }
