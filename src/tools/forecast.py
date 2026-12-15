"""Query saved or newly generated store-category demand forecasts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.forecasting.predict import predict_next_28_days


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORECASTS_PATH = PROJECT_ROOT / "outputs" / "forecasts.csv"
REQUIRED_COLUMNS = {"date", "store_id", "cat_id", "predicted_sales"}


def _load_forecasts() -> pd.DataFrame:
    """Read the cached forecasts or generate and cache them once if absent."""
    if FORECASTS_PATH.exists():
        forecasts = pd.read_csv(FORECASTS_PATH)
    else:
        try:
            forecasts = predict_next_28_days()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "outputs/forecasts.csv is missing, and forecasts could not be generated "
                f"because a required model or input file is missing: {exc}"
            ) from exc
        if not isinstance(forecasts, pd.DataFrame):
            raise TypeError("The forecasting pipeline did not return a pandas DataFrame.")

        FORECASTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = FORECASTS_PATH.with_name(".forecasts.tmp.csv")
        forecasts.to_csv(temporary_path, index=False)
        temporary_path.replace(FORECASTS_PATH)

    missing_columns = REQUIRED_COLUMNS.difference(forecasts.columns)
    if missing_columns:
        raise ValueError(
            "Forecast data is missing required columns: " + ", ".join(sorted(missing_columns))
        )

    forecasts = forecasts.loc[:, ["date", "store_id", "cat_id", "predicted_sales"]].copy()
    forecasts["date"] = pd.to_datetime(forecasts["date"], errors="coerce")
    forecasts["predicted_sales"] = pd.to_numeric(
        forecasts["predicted_sales"], errors="coerce"
    )
    if forecasts[["date", "store_id", "cat_id", "predicted_sales"]].isna().any().any():
        raise ValueError("Forecast data contains missing or invalid dates, IDs, or predictions.")
    return forecasts


def get_forecast(store_id: str, category: str) -> dict[str, Any]:
    """Return a 28-day forecast summary for one store and product category.

    The function reads ``outputs/forecasts.csv`` when available. If that cache
    does not exist, it calls the existing recursive forecasting pipeline and
    saves its result for later requests. It never trains or reloads a model
    directly.

    Args:
        store_id: M5 store identifier, such as ``"CA_1"``.
        category: M5 category identifier, such as ``"FOODS"``.

    Returns:
        A dictionary with identifiers, forecast date range, summary statistics,
        and 28 daily records. Errors are returned as ``{"error": message}``.
    """
    try:
        forecasts = _load_forecasts()
        valid_stores = sorted(forecasts["store_id"].astype(str).unique().tolist())
        valid_categories = sorted(forecasts["cat_id"].astype(str).unique().tolist())

        if store_id not in valid_stores:
            return {
                "error": f"Invalid store_id {store_id!r}. Available stores: {', '.join(valid_stores)}."
            }
        if category not in valid_categories:
            return {
                "error": f"Invalid category {category!r}. Available categories: "
                f"{', '.join(valid_categories)}."
            }

        selected = forecasts.loc[
            forecasts.store_id.astype(str).eq(store_id)
            & forecasts.cat_id.astype(str).eq(category)
        ].sort_values("date").reset_index(drop=True)
        if selected.empty:
            return {"error": f"No forecasts found for store {store_id!r} and category {category!r}."}
        if len(selected) != 28:
            return {
                "error": f"Expected 28 daily forecasts for {store_id}/{category}, "
                f"but found {len(selected)}."
            }
        if selected.date.duplicated().any():
            return {"error": f"Forecast data contains duplicate dates for {store_id}/{category}."}
        daily_steps = selected.date.diff().iloc[1:]
        if not daily_steps.eq(pd.Timedelta(days=1)).all():
            return {
                "error": f"Forecast dates for {store_id}/{category} are incomplete or not "
                "consecutive daily dates."
            }
        if selected.predicted_sales.lt(0).any():
            return {"error": f"Forecast data contains negative predictions for {store_id}/{category}."}

        highest_index = selected.predicted_sales.idxmax()
        lowest_index = selected.predicted_sales.idxmin()
        total_sales = float(selected.predicted_sales.sum())
        daily_records = [
            {
                "date": row.date.date().isoformat(),
                "predicted_sales": float(row.predicted_sales),
            }
            for row in selected.itertuples(index=False)
        ]

        return {
            "store_id": store_id,
            "category": category,
            "forecast_start_date": selected.date.iloc[0].date().isoformat(),
            "forecast_end_date": selected.date.iloc[-1].date().isoformat(),
            "total_predicted_sales": total_sales,
            "average_daily_predicted_sales": float(selected.predicted_sales.mean()),
            "highest_predicted_sales_day": selected.loc[highest_index, "date"].date().isoformat(),
            "highest_predicted_sales": float(selected.loc[highest_index, "predicted_sales"]),
            "lowest_predicted_sales_day": selected.loc[lowest_index, "date"].date().isoformat(),
            "lowest_predicted_sales": float(selected.loc[lowest_index, "predicted_sales"]),
            "daily_forecasts": daily_records,
        }
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # Keep the tool boundary clear for direct Python callers.
        return {"error": f"Unexpected error while retrieving forecast: {exc}"}
