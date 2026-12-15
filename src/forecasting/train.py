"""Train and serialize the selected global LightGBM demand model.

Run explicitly from the repository root with::

    python -m src.forecasting.train

Prediction code loads this artifact; it does not retrain the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

SERIES_KEYS = ["store_id", "cat_id"]
CATEGORICAL_FEATURES = ["store_id", "cat_id"]
LAG_PERIODS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]
CALENDAR_FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "year",
    "is_weekend",
    "is_event_1",
    "is_event_2",
    "is_event",
    "snap_for_state",
]
LAG_FEATURES = [f"sales_lag_{lag}" for lag in LAG_PERIODS]
ROLLING_FEATURES = [
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
]
FEATURE_NAMES = CATEGORICAL_FEATURES + LAG_FEATURES + ROLLING_FEATURES + CALENDAR_FEATURES
FORECAST_HORIZON = 28

# These are the parameters used by Notebook 8 for its selected LightGBM model.
LIGHTGBM_PARAMETERS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 350,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}


def ordered_day_columns(sales_source: pd.DataFrame) -> list[str]:
    """Return d_N sales columns in numeric day order."""
    day_columns = [column for column in sales_source.columns if column.startswith("d_")]
    try:
        day_columns.sort(key=lambda column: int(column[2:]))
    except ValueError as exc:
        raise ValueError("Sales columns must use the M5 d_<integer> naming convention.") from exc
    if not day_columns:
        raise ValueError("No daily d_<integer> columns were found in the sales data.")
    return day_columns


def add_calendar_features(daily_frame: pd.DataFrame) -> pd.DataFrame:
    """Add Notebook 8's date, event, weekend, and state-matched SNAP features."""
    frame = daily_frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    calendar_features = pd.DataFrame(index=frame.index)
    calendar_features["day_of_week"] = frame.date.dt.dayofweek.astype("int8")
    calendar_features["day_of_month"] = frame.date.dt.day.astype("int8")
    calendar_features["is_weekend"] = calendar_features.day_of_week.ge(5).astype("int8")
    calendar_features["is_event_1"] = frame.event_name_1.notna().astype("int8")
    calendar_features["is_event_2"] = frame.event_name_2.notna().astype("int8")
    calendar_features["is_event"] = calendar_features[["is_event_1", "is_event_2"]].max(axis=1).astype("int8")

    snap = pd.Series(0, index=frame.index, dtype="int8")
    for state in ["CA", "TX", "WI"]:
        state_rows = frame.state_id.eq(state)
        snap.loc[state_rows] = frame.loc[state_rows, f"snap_{state}"].astype("int8")
    calendar_features["snap_for_state"] = snap

    frame = pd.concat([frame, calendar_features], axis=1)
    return frame


def build_store_category_daily(
    sales_source: pd.DataFrame, calendar_source: pd.DataFrame
) -> pd.DataFrame:
    """Recreate Notebook 8's product-to-store-category daily aggregation."""
    required_sales = {"store_id", "cat_id", "state_id"}
    missing_sales = required_sales.difference(sales_source.columns)
    if missing_sales:
        raise ValueError(f"Sales data is missing required columns: {sorted(missing_sales)}")

    required_calendar = {
        "d", "date", "month", "year", "event_name_1", "event_name_2",
        "snap_CA", "snap_TX", "snap_WI",
    }
    missing_calendar = required_calendar.difference(calendar_source.columns)
    if missing_calendar:
        raise ValueError(f"Calendar data is missing required columns: {sorted(missing_calendar)}")

    day_columns = ordered_day_columns(sales_source)
    store_state_map = sales_source[["store_id", "state_id"]].drop_duplicates()
    if store_state_map.store_id.duplicated().any():
        raise ValueError("Each store must map to exactly one state.")

    grouped_sales = sales_source.groupby(SERIES_KEYS, sort=True)[day_columns].sum()
    wide_daily = pd.concat(
        [grouped_sales.index.to_frame(index=False), grouped_sales.reset_index(drop=True)], axis=1
    )
    daily = wide_daily.melt(
        id_vars=SERIES_KEYS, value_vars=day_columns, var_name="d", value_name="sales"
    )

    calendar_columns = [
        "d", "date", "month", "year", "event_name_1", "event_name_2",
        "snap_CA", "snap_TX", "snap_WI",
    ]
    calendar_for_sales = calendar_source.loc[
        calendar_source.d.isin(day_columns), calendar_columns
    ].copy()
    if calendar_for_sales.d.duplicated().any():
        raise ValueError("Calendar day identifiers must be unique.")
    if calendar_for_sales.d.nunique() != len(day_columns):
        missing_days = sorted(set(day_columns).difference(calendar_for_sales.d))
        raise ValueError(f"Calendar is missing sales days: {missing_days[:5]}")

    daily = (
        daily.merge(calendar_for_sales, on="d", how="left", validate="many_to_one")
        .merge(store_state_map, on="store_id", how="left", validate="many_to_one")
    )
    daily["date"] = pd.to_datetime(daily.date)
    daily["day_num"] = daily.d.str.removeprefix("d_").astype("int16")
    daily = add_calendar_features(daily)
    daily = daily.sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)

    series_count = daily[SERIES_KEYS].drop_duplicates().shape[0]
    if series_count != 30:
        raise ValueError(f"Expected 30 store-category series, found {series_count}.")
    if daily.duplicated(SERIES_KEYS + ["day_num"]).any():
        raise ValueError("Duplicate store-category-day records were produced.")
    if daily[["date", *CALENDAR_FEATURES]].isna().any().any():
        raise ValueError("Date or calendar predictors contain missing values.")
    return daily


def build_training_features(daily_data: pd.DataFrame) -> pd.DataFrame:
    """Build the unchanged 20 Notebook 8 predictors using past-only sales."""
    frame = daily_data.sort_values(SERIES_KEYS + ["date"]).copy()
    for lag in LAG_PERIODS:
        frame[f"sales_lag_{lag}"] = frame.groupby(SERIES_KEYS, sort=False).sales.shift(lag)
    for window in ROLLING_WINDOWS:
        frame[f"rolling_mean_{window}"] = frame.groupby(SERIES_KEYS, sort=False).sales.transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean()
        )
        if window in [7, 28]:
            frame[f"rolling_std_{window}"] = frame.groupby(SERIES_KEYS, sort=False).sales.transform(
                lambda values: values.shift(1).rolling(window, min_periods=window).std(ddof=1)
            )

    # Explicitly verify selected rows against independently constructed past values.
    for lag in LAG_PERIODS:
        expected = frame.groupby(SERIES_KEYS, sort=False).sales.shift(lag)
        if not frame[f"sales_lag_{lag}"].equals(expected):
            raise AssertionError(f"sales_lag_{lag} does not match the past-only series shift.")
    return frame


def train_and_save_model(
    sales_path: str | Path | None = None,
    calendar_path: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train on all labeled observations and save the model plus metadata."""
    sales_path = Path(sales_path) if sales_path else DATA_DIR / "sales_train_evaluation.csv"
    calendar_path = Path(calendar_path) if calendar_path else DATA_DIR / "calendar.csv"
    model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    sales_source = pd.read_csv(sales_path)
    calendar_source = pd.read_csv(calendar_path, parse_dates=["date"])

    daily = build_store_category_daily(sales_source, calendar_source)
    training_data = build_training_features(daily)
    X_train = training_data.loc[:, FEATURE_NAMES].copy()
    y_train = training_data.sales.astype("float32")
    for column in CATEGORICAL_FEATURES:
        X_train[column] = X_train[column].astype("category")

    if X_train.columns.tolist() != FEATURE_NAMES:
        raise AssertionError("Training predictor order does not match the model feature contract.")
    if len(X_train) != len(y_train) or len(X_train) != len(daily):
        raise AssertionError("Training rows were dropped or target rows do not align.")
    if not X_train[CATEGORICAL_FEATURES].notna().all().all():
        raise ValueError("Categorical identifiers contain missing values.")
    # Lags and rolling values are intentionally left missing at the beginning of each series.

    model = lgb.LGBMRegressor(**LIGHTGBM_PARAMETERS)
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)
    if list(model.booster_.feature_name()) != FEATURE_NAMES:
        raise AssertionError("Fitted model feature order differs from the training matrix.")

    categorical_categories = {
        column: [str(value) for value in X_train[column].cat.categories]
        for column in CATEGORICAL_FEATURES
    }
    date_start = daily.date.min().date().isoformat()
    date_end = daily.date.max().date().isoformat()
    day_columns = ordered_day_columns(sales_source)
    cutoff_day = max(int(column[2:]) for column in day_columns)

    metadata: dict[str, Any] = {
        "model_name": "m5_store_category_global_lightgbm",
        "algorithm": "LightGBM LGBMRegressor",
        "training_data_cutoff": {"day_id": f"d_{cutoff_day}", "date": date_end},
        "training_row_count": int(len(training_data)),
        "store_category_series_count": int(daily[SERIES_KEYS].drop_duplicates().shape[0]),
        "feature_names": FEATURE_NAMES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_categories": categorical_categories,
        "model_parameters": LIGHTGBM_PARAMETERS,
        "forecast_horizon_days": FORECAST_HORIZON,
        "forecasting_method": "recursive fixed-origin forecasting",
        "training_date_range": {"start": date_start, "end": date_end},
        "training_day_id_range": {"start": day_columns[0], "end": day_columns[-1]},
        "preprocessing": {
            "aggregation": "Sum product sales by store_id, cat_id, and day before reshaping.",
            "calendar_features": CALENDAR_FEATURES,
            "sales_lags": LAG_PERIODS,
            "rolling_means": [7, 14, 28],
            "rolling_standard_deviations": [7, 28],
            "rolling_calculation": "Shift sales by one day; use min_periods equal to window; sample std ddof=1.",
            "missing_values": "Keep initial lag and rolling values missing; LightGBM handles them natively.",
            "categorical_handling": "Cast store_id and cat_id to pandas category; preserve category levels in the artifact.",
            "excluded_experimental_features": ["category price features", "sales_lag_364"],
        },
        "library_versions": {
            "lightgbm": lgb.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "lightgbm_model.pkl"
    metadata_path = model_dir / "model_metadata.json"
    bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_categories": categorical_categories,
    }

    # Write to sibling temporary files, then atomically replace the final artifacts.
    temporary_model_path = model_dir / ".lightgbm_model.tmp.pkl"
    temporary_metadata_path = model_dir / ".model_metadata.tmp.json"
    joblib.dump(bundle, temporary_model_path, compress=3)
    temporary_metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_model_path.replace(model_path)
    temporary_metadata_path.replace(metadata_path)

    # Verify the serialized model reloads and preserves predictions and feature order.
    reloaded = joblib.load(model_path)
    if reloaded["feature_names"] != FEATURE_NAMES:
        raise AssertionError("Reloaded artifact has an unexpected feature order.")
    probe = X_train.head(64).copy()
    before = model.predict(probe)
    after = reloaded["model"].predict(probe)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)

    print(f"Training rows: {len(training_data):,}")
    print(f"Series: {metadata['store_category_series_count']}")
    print(f"Training dates: {date_start} through {date_end}")
    print(f"Training cutoff: d_{cutoff_day}")
    print(f"Features: {len(FEATURE_NAMES)}")
    print(f"Model parameters: {LIGHTGBM_PARAMETERS}")
    print(f"Saved model and metadata under: {model_dir}")
    print("Model save/reload prediction check: PASS")
    return metadata


if __name__ == "__main__":
    train_and_save_model()
