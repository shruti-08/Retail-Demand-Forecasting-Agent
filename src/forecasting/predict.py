"""Load a trained LightGBM artifact and recursively forecast the next 28 days."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .train import (
    CALENDAR_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_DIR,
    DEFAULT_MODEL_DIR,
    FEATURE_NAMES,
    FORECAST_HORIZON,
    LAG_PERIODS,
    ROLLING_WINDOWS,
    SERIES_KEYS,
    add_calendar_features,
    build_store_category_daily,
    ordered_day_columns,
)


def _read_frame(data: pd.DataFrame | str | Path | None, default_path: Path,
                *, parse_date: bool = False) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        path = Path(data) if data is not None else default_path
        if not path.exists():
            raise FileNotFoundError(f"Required input file was not found: {path}")
        frame = pd.read_csv(path, parse_dates=["date"] if parse_date else None)
    if parse_date and "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame.date)
    return frame


def load_model_artifact(
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the trusted joblib bundle and its JSON metadata."""
    model_dir = DEFAULT_MODEL_DIR
    model_path = Path(model_path) if model_path else model_dir / "lightgbm_model.pkl"
    metadata_path = Path(metadata_path) if metadata_path else model_dir / "model_metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Trained model artifacts are missing. Run `python -m src.forecasting.train` once first."
        )
    bundle = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if bundle.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Saved model feature order does not match prediction preprocessing.")
    if metadata.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Model metadata feature order does not match prediction preprocessing.")
    if list(bundle["model"].booster_.feature_name()) != FEATURE_NAMES:
        raise ValueError("Loaded LightGBM feature order is inconsistent with metadata.")
    return bundle, metadata


def _make_future_calendar(
    calendar_source: pd.DataFrame,
    daily_history: pd.DataFrame,
    origin_day: int,
    horizon: int,
) -> pd.DataFrame:
    """Cross the next 28 known calendar dates with the 30 known series."""
    calendar = calendar_source.copy()
    calendar["date"] = pd.to_datetime(calendar.date)
    calendar["day_num"] = calendar.d.str.removeprefix("d_").astype("int16")
    future_day_numbers = list(range(origin_day + 1, origin_day + horizon + 1))
    future = calendar.loc[
        calendar.day_num.isin(future_day_numbers),
        ["d", "day_num", "date", "month", "year", "event_name_1", "event_name_2",
         "snap_CA", "snap_TX", "snap_WI"],
    ].copy()
    if future.day_num.duplicated().any() or future.day_num.nunique() != horizon:
        raise ValueError("Calendar does not contain exactly one row for each forecast day.")

    series = daily_history[SERIES_KEYS + ["state_id"]].drop_duplicates()
    if len(series) != 30 or series.duplicated(SERIES_KEYS).any():
        raise ValueError("Historical input must contain exactly 30 unique store-category series.")
    series["_cross_key"] = 1
    future["_cross_key"] = 1
    future_calendar = series.merge(future, on="_cross_key", how="inner").drop(columns="_cross_key")
    future_calendar = add_calendar_features(future_calendar)
    future_calendar = future_calendar.sort_values(SERIES_KEYS + ["day_num"]).reset_index(drop=True)

    if len(future_calendar) != 30 * horizon:
        raise AssertionError("Future calendar expansion did not produce 30 series per day.")
    if future_calendar.duplicated(SERIES_KEYS + ["day_num"]).any():
        raise AssertionError("Future calendar contains duplicate series-day keys.")
    if "sales" in future_calendar.columns or "actual_sales" in future_calendar.columns:
        raise AssertionError("Future calendar must not contain sales targets.")
    if future_calendar[CALENDAR_FEATURES].isna().any().any():
        raise ValueError("Future calendar predictors contain missing values.")
    return future_calendar


def predict_next_28_days(
    sales_data: pd.DataFrame | str | Path | None = None,
    calendar_data: pd.DataFrame | str | Path | None = None,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> pd.DataFrame:
    """Forecast all store-category series using only available history and calendar.

    ``sales_data`` and ``calendar_data`` may be DataFrames or paths. If omitted,
    the M5 files under the repository's ``data/`` directory are used. Validation
    or future actual sales must not be added to ``sales_data``.
    """
    sales_source = _read_frame(
        sales_data, DATA_DIR / "sales_train_evaluation.csv", parse_date=False
    )
    calendar_source = _read_frame(
        calendar_data, DATA_DIR / "calendar.csv", parse_date=True
    )
    bundle, metadata = load_model_artifact(model_path, metadata_path)
    model = bundle["model"]
    feature_order = metadata["feature_names"]
    categorical_categories = bundle["categorical_categories"]
    if feature_order != FEATURE_NAMES:
        raise ValueError("Prediction feature order differs from the trained model contract.")

    daily_history = build_store_category_daily(sales_source, calendar_source)
    day_columns = ordered_day_columns(sales_source)
    origin_day = max(int(column[2:]) for column in day_columns)
    expected_cutoff = metadata["training_data_cutoff"]["day_id"]
    if expected_cutoff != f"d_{origin_day}":
        raise ValueError(
            f"Loaded history ends at d_{origin_day}, but model was trained through {expected_cutoff}. "
            "Retrain the model when the historical cutoff changes."
        )
    if daily_history.groupby(SERIES_KEYS).day_num.agg(["min", "max", "size"]).apply(
        lambda row: row["min"] == 1 and row["max"] == origin_day and row["size"] == origin_day,
        axis=1,
    ).eq(False).any():
        raise ValueError("Each historical series must contain every day from d_1 through the cutoff.")

    future_calendar = _make_future_calendar(
        calendar_source, daily_history, origin_day, FORECAST_HORIZON
    )
    calendar_index = future_calendar.set_index(SERIES_KEYS + ["day_num"])
    history = {
        key: group.sort_values("day_num").sales.astype(float).tolist()
        for key, group in daily_history.groupby(SERIES_KEYS, sort=True)
    }
    series_keys = sorted(history)
    if len(series_keys) != 30 or any(len(values) != origin_day for values in history.values()):
        raise AssertionError("Historical sales state is incomplete for recursive forecasting.")

    rows: list[dict[str, Any]] = []
    raw_negative_count = 0
    for day_num in range(origin_day + 1, origin_day + FORECAST_HORIZON + 1):
        feature_rows = []
        for store_id, cat_id in series_keys:
            values = history[(store_id, cat_id)]
            known_calendar = calendar_index.loc[(store_id, cat_id, day_num)]
            feature_row: dict[str, Any] = {"store_id": store_id, "cat_id": cat_id}
            for lag in LAG_PERIODS:
                feature_row[f"sales_lag_{lag}"] = values[-lag]
            for window in ROLLING_WINDOWS:
                recent = pd.Series(values[-window:])
                feature_row[f"rolling_mean_{window}"] = recent.mean()
                if window in [7, 28]:
                    feature_row[f"rolling_std_{window}"] = recent.std(ddof=1)
            for column in CALENDAR_FEATURES:
                feature_row[column] = known_calendar[column]
            feature_rows.append(feature_row)

        X_step = pd.DataFrame(feature_rows, columns=feature_order)
        if X_step.columns.tolist() != feature_order:
            raise AssertionError("Recursive prediction matrix has the wrong feature order.")
        for column in CATEGORICAL_FEATURES:
            X_step[column] = pd.Categorical(
                X_step[column], categories=categorical_categories[column]
            )
        raw_predictions = np.asarray(model.predict(X_step), dtype=float)
        raw_negative_count += int((raw_predictions < 0).sum())
        # Same nonnegative-demand constraint used in Notebook 8; append the clipped
        # prediction so subsequent recursive features use the value actually returned.
        predictions = np.maximum(raw_predictions, 0.0)

        for (store_id, cat_id), prediction in zip(series_keys, predictions):
            forecast_date = calendar_index.loc[(store_id, cat_id, day_num), "date"]
            rows.append({
                "date": pd.Timestamp(forecast_date),
                "store_id": store_id,
                "cat_id": cat_id,
                "predicted_sales": float(prediction),
            })
            history[(store_id, cat_id)].append(float(prediction))

    forecasts = pd.DataFrame(rows, columns=["date", "store_id", "cat_id", "predicted_sales"])
    forecasts = forecasts.sort_values(["date", "store_id", "cat_id"]).reset_index(drop=True)
    series_count = forecasts[SERIES_KEYS].drop_duplicates().shape[0]
    counts_per_series = forecasts.groupby(SERIES_KEYS).size()
    checks = {
        "series_count": series_count == 30,
        "records": len(forecasts) == 840,
        "horizon_per_series": counts_per_series.eq(28).all(),
        "no_duplicate_records": not forecasts.duplicated(["date"] + SERIES_KEYS).any(),
        "no_missing_predictions": forecasts.predicted_sales.notna().all(),
        "no_negative_predictions": forecasts.predicted_sales.ge(0).all(),
        "feature_order": feature_order == FEATURE_NAMES,
        "future_calendar_has_no_sales": not any(
            column in future_calendar.columns for column in ["sales", "actual_sales"]
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Forecast validation failed: {failed}")
    forecasts.attrs["validation_checks"] = checks
    forecasts.attrs["raw_negative_predictions_clipped"] = raw_negative_count
    forecasts.attrs["training_cutoff_day"] = origin_day
    forecasts.attrs["forecast_horizon_days"] = FORECAST_HORIZON
    return forecasts


if __name__ == "__main__":
    forecast = predict_next_28_days()
    print(f"Forecast date range: {forecast.date.min().date()} through {forecast.date.max().date()}")
    print(f"Generated predictions: {len(forecast)}")
    print("Validation checks:", forecast.attrs["validation_checks"])
    print("Raw negative predictions clipped:", forecast.attrs["raw_negative_predictions_clipped"])
