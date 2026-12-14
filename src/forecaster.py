from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models import DAYS, HOUR_LABELS, HOURS


@dataclass
class ForecastModelResult:
    pipeline: Pipeline
    mae_pct: float
    r2: float
    feature_df: pd.DataFrame


def build_historical_panel(
    schedule_df: pd.DataFrame, n_weeks: int = 12, seed: int = 42
) -> pd.DataFrame:
    """
    Build a multi-week building-level occupancy panel (weeks x days x hours x buildings)
    with realistic mid-semester / exam-week attendance dynamics for ML forecasting.
    """
    rng = np.random.default_rng(seed)
    base = (
        schedule_df.groupby(["building", "day_idx", "slot_idx", "hour"], as_index=False)[
            "is_occupied"
        ]
        .mean()
        .rename(columns={"is_occupied": "base_occupancy"})
    )

    records: List[pd.DataFrame] = []
    for week in range(1, n_weeks + 1):
        w_df = base.copy()
        w_df["week"] = week
        is_exam_week = 1 if week in (6, 12) else 0
        w_df["is_exam_week"] = is_exam_week

        # Cyclical time encodings for smooth hourly/daily modeling
        w_df["hour_sin"] = np.sin(2 * np.pi * w_df["hour"] / 24.0)
        w_df["hour_cos"] = np.cos(2 * np.pi * w_df["hour"] / 24.0)
        w_df["day_sin"] = np.sin(2 * np.pi * w_df["day_idx"] / 5.0)
        w_df["day_cos"] = np.cos(2 * np.pi * w_df["day_idx"] / 5.0)

        # Exam weeks compress normal lectures but spike study-room demand
        exam_shift = 0.11 if is_exam_week else 0.0
        noise = rng.normal(0.0, 0.045, size=len(w_df))
        w_df["observed_occupancy_pct"] = np.clip(
            (w_df["base_occupancy"] + exam_shift + noise) * 100.0, 0.0, 100.0
        )
        records.append(w_df)

    return pd.concat(records, ignore_index=True)


def train_occupancy_forecaster(schedule_df: pd.DataFrame) -> ForecastModelResult:
    """Train a Ridge Regression pipeline with cyclical time + building features."""
    panel = build_historical_panel(schedule_df)

    feature_cols = [
        "building",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "base_occupancy",
        "is_exam_week",
    ]
    X = panel[feature_cols]
    y = panel["observed_occupancy_pct"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["building"]),
            (
                "num",
                StandardScaler(),
                [
                    "hour_sin",
                    "hour_cos",
                    "day_sin",
                    "day_cos",
                    "base_occupancy",
                    "is_exam_week",
                ],
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    pipeline.fit(X_train, y_train)
    preds = np.clip(pipeline.predict(X_test), 0.0, 100.0)

    return ForecastModelResult(
        pipeline=pipeline,
        mae_pct=round(float(mean_absolute_error(y_test, preds)), 2),
        r2=round(float(r2_score(y_test, preds)), 3),
        feature_df=panel,
    )


def forecast_day_congestion(
    model_result: ForecastModelResult,
    schedule_df: pd.DataFrame,
    day_idx: int,
    is_exam_week: bool = False,
) -> pd.DataFrame:
    """Predict hourly congestion (%) for every building on a chosen day."""
    base = (
        schedule_df[schedule_df["day_idx"] == day_idx]
        .groupby(["building", "slot_idx", "hour"], as_index=False)["is_occupied"]
        .mean()
        .rename(columns={"is_occupied": "base_occupancy"})
    )
    base["day_idx"] = day_idx
    base["is_exam_week"] = 1 if is_exam_week else 0
    base["hour_sin"] = np.sin(2 * np.pi * base["hour"] / 24.0)
    base["hour_cos"] = np.cos(2 * np.pi * base["hour"] / 24.0)
    base["day_sin"] = np.sin(2 * np.pi * base["day_idx"] / 5.0)
    base["day_cos"] = np.cos(2 * np.pi * base["day_idx"] / 5.0)

    feature_cols = [
        "building",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "base_occupancy",
        "is_exam_week",
    ]
    base["predicted_occupancy_pct"] = np.round(
        np.clip(model_result.pipeline.predict(base[feature_cols]), 0.0, 100.0), 1
    )
    base["slot_label"] = base["slot_idx"].map(lambda i: HOUR_LABELS[int(i)])
    base["day"] = DAYS[day_idx]
    return base.sort_values(["building", "slot_idx"])
