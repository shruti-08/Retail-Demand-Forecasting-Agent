"""Evaluate saved forecasts against labeled historical store-category sales."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.tools.sales_history import get_sales_history


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORECASTS_PATH = PROJECT_ROOT / "outputs" / "forecasts.csv"
PREDICTION_COLUMNS = {"date", "store_id", "cat_id", "predicted_sales"}
MATCH_KEYS = ["date", "store_id", "cat_id"]


def _parse_optional_date(value: str | date | None, field_name: str) -> pd.Timestamp | None:
    """Parse optional ISO date bounds using the history tool's conventions."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid date in YYYY-MM-DD format.") from exc
        if parsed.isoformat() != value:
            raise ValueError(f"{field_name} must use YYYY-MM-DD format.")
        return pd.Timestamp(parsed)
    if isinstance(value, (date, datetime, pd.Timestamp)):
        timestamp = pd.Timestamp(value)
        if timestamp.tz is not None:
            raise ValueError(f"{field_name} must not include a timezone.")
        return timestamp.normalize()
    raise ValueError(f"{field_name} must be a YYYY-MM-DD string or a date object.")


def _load_saved_predictions() -> pd.DataFrame:
    """Load and validate the existing forecast CSV without generating a forecast."""
    if not FORECASTS_PATH.exists():
        raise FileNotFoundError(
            "Saved predictions were not found at outputs/forecasts.csv. "
            "Forecast evaluation does not generate predictions automatically."
        )
    predictions = pd.read_csv(FORECASTS_PATH)
    missing_columns = PREDICTION_COLUMNS.difference(predictions.columns)
    if missing_columns:
        raise ValueError(
            "Saved predictions are missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    predictions = predictions.loc[:, ["date", "store_id", "cat_id", "predicted_sales"]].copy()
    predictions["date"] = pd.to_datetime(predictions["date"], errors="coerce")
    predictions["predicted_sales"] = pd.to_numeric(
        predictions["predicted_sales"], errors="coerce"
    )
    if predictions[["date", "store_id", "cat_id", "predicted_sales"]].isna().any().any():
        raise ValueError("Saved predictions contain missing or invalid dates, IDs, or values.")
    if not np.isfinite(predictions["predicted_sales"].to_numpy(dtype=float)).all():
        raise ValueError("Saved predictions contain non-finite values.")
    return predictions


def _format_dates(dates: list[pd.Timestamp]) -> str:
    return ", ".join(day.date().isoformat() for day in dates[:5])


def evaluate_forecast(
    store_id: str,
    category: str,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> dict[str, Any]:
    """Evaluate saved store-category predictions against M5 actual sales.

    Both date bounds are inclusive. Predictions are read from the saved output
    CSV; this function never trains a model or generates a forecast. Actuals are
    fetched through ``get_sales_history`` and are used only for retrospective
    scoring. Every selected prediction and actual must have a matching
    date/store/category key, with no unmatched records silently removed.

    Returns metrics and daily errors, or ``{"error": message}`` on invalid or
    unavailable requests. WAPE and bias percentage are ``None`` when total
    actual sales are zero because those percentage metrics are undefined.
    """
    try:
        parsed_start = _parse_optional_date(start_date, "start_date")
        parsed_end = _parse_optional_date(end_date, "end_date")
        if parsed_start is not None and parsed_end is not None and parsed_start > parsed_end:
            return {"error": "start_date must be on or before end_date."}

        predictions = _load_saved_predictions()
        if predictions.duplicated(MATCH_KEYS).any():
            duplicates = predictions.loc[
                predictions.duplicated(MATCH_KEYS, keep=False), MATCH_KEYS
            ].sort_values(MATCH_KEYS)
            sample = duplicates.iloc[0]
            return {
                "error": "Saved predictions contain duplicate date/store/category records, "
                f"including {sample.date.date().isoformat()} / {sample.store_id} / {sample.cat_id}."
            }

        # Load actual history without bounds so valid series can still be
        # recognized when predictions lie beyond the labeled data cutoff.
        history = get_sales_history(store_id, category)
        if "error" in history:
            return history
        actuals = pd.DataFrame(history["daily_records"])
        actuals["date"] = pd.to_datetime(actuals["date"], errors="coerce")
        actuals["sales"] = pd.to_numeric(actuals["sales"], errors="coerce")
        if actuals[["date", "sales"]].isna().any().any():
            return {"error": "Historical actuals contain missing or invalid dates or sales values."}
        if not np.isfinite(actuals["sales"].to_numpy(dtype=float)).all():
            return {"error": "Historical actuals contain non-finite sales values."}
        actuals = actuals.rename(columns={"sales": "actual_sales"})
        actuals["store_id"] = store_id
        actuals["cat_id"] = category

        series_predictions = predictions.loc[
            predictions["store_id"].astype(str).eq(store_id)
            & predictions["cat_id"].astype(str).eq(category)
        ].copy()
        if series_predictions.empty:
            return {"error": f"No saved forecasts are available for {store_id}/{category}."}

        # With no explicit bounds, evaluate the saved prediction window rather
        # than comparing it against every day in the much longer sales history.
        evaluation_start = parsed_start or series_predictions["date"].min()
        evaluation_end = parsed_end or series_predictions["date"].max()
        predictions = series_predictions.loc[
            series_predictions["date"].between(evaluation_start, evaluation_end)
        ].sort_values("date").reset_index(drop=True)
        if predictions.empty:
            return {
                "error": f"No saved forecasts are available for {store_id}/{category} "
                f"from {evaluation_start.date().isoformat()} through {evaluation_end.date().isoformat()}."
            }

        actuals = actuals.loc[
            actuals["date"].between(evaluation_start, evaluation_end)
        ].copy()

        if actuals["date"].duplicated().any():
            return {"error": f"Historical actuals contain duplicate dates for {store_id}/{category}."}

        comparison = predictions.merge(
            actuals[MATCH_KEYS + ["actual_sales"]],
            on=MATCH_KEYS,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        missing_actual = comparison.loc[comparison["_merge"].eq("left_only"), "date"]
        missing_prediction = comparison.loc[comparison["_merge"].eq("right_only"), "date"]
        if not missing_actual.empty or not missing_prediction.empty:
            details = []
            if not missing_actual.empty:
                missing_dates = sorted(pd.Timestamp(value) for value in missing_actual.tolist())
                details.append(
                    f"{len(missing_dates)} prediction(s) lack actual sales, including "
                    f"{_format_dates(missing_dates)}"
                )
            if not missing_prediction.empty:
                missing_dates = sorted(pd.Timestamp(value) for value in missing_prediction.tolist())
                details.append(
                    f"{len(missing_dates)} actual observation(s) lack predictions, including "
                    f"{_format_dates(missing_dates)}"
                )
            return {
                "error": "Requested evaluation period is not fully available in both datasets: "
                + "; ".join(details)
                + "."
            }

        comparison = comparison.drop(columns="_merge").sort_values("date").reset_index(drop=True)
        comparison["error"] = comparison["predicted_sales"] - comparison["actual_sales"]
        comparison["absolute_error"] = comparison["error"].abs()
        total_actual = float(comparison["actual_sales"].sum())
        total_predicted = float(comparison["predicted_sales"].sum())
        bias_units = float(comparison["error"].sum())
        wape = (
            float(comparison["absolute_error"].sum() / total_actual * 100.0)
            if total_actual != 0
            else None
        )
        bias_pct = float(bias_units / total_actual * 100.0) if total_actual != 0 else None
        over_count = int(comparison["error"].gt(0).sum())
        under_count = int(comparison["error"].lt(0).sum())
        exact_count = int(comparison["error"].eq(0).sum())

        daily_comparison = [
            {
                "date": row.date.date().isoformat(),
                "actual_sales": float(row.actual_sales),
                "predicted_sales": float(row.predicted_sales),
                "error": float(row.error),
                "absolute_error": float(row.absolute_error),
            }
            for row in comparison.itertuples(index=False)
        ]
        return {
            "store_id": store_id,
            "category": category,
            "start_date": comparison["date"].iloc[0].date().isoformat(),
            "end_date": comparison["date"].iloc[-1].date().isoformat(),
            "evaluation_days": int(len(comparison)),
            "mae": float(comparison["absolute_error"].mean()),
            "rmse": float(np.sqrt(np.square(comparison["error"]).mean())),
            "wape_pct": wape,
            "forecast_bias_units": bias_units,
            "forecast_bias_pct": bias_pct,
            "total_actual_sales": total_actual,
            "total_predicted_sales": total_predicted,
            "average_actual_daily_sales": float(comparison["actual_sales"].mean()),
            "average_predicted_daily_sales": float(comparison["predicted_sales"].mean()),
            "over_forecasting_days": over_count,
            "under_forecasting_days": under_count,
            "exact_match_days": exact_count,
            "daily_comparison": daily_comparison,
        }
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # Keep the tool boundary consistent with sibling tools.
        return {"error": f"Unexpected error while evaluating forecasts: {exc}"}
