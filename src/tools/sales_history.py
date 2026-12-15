"""Query historical store-category daily sales from the M5 dataset."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.forecasting.train import build_store_category_daily, ordered_day_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SALES_PATH = PROJECT_ROOT / "data" / "sales_train_evaluation.csv"
CALENDAR_PATH = PROJECT_ROOT / "data" / "calendar.csv"
SERIES_KEYS = ["store_id", "cat_id"]


def _parse_optional_date(value: str | date | None, field_name: str) -> pd.Timestamp | None:
    """Parse an optional ISO date or date object without coercing invalid values."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            parsed_date = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid date in YYYY-MM-DD format.") from exc
        if parsed_date.isoformat() != value:
            raise ValueError(f"{field_name} must use YYYY-MM-DD format.")
        return pd.Timestamp(parsed_date)
    if isinstance(value, (date, datetime, pd.Timestamp)):
        timestamp = pd.Timestamp(value)
        if timestamp.tz is not None:
            raise ValueError(f"{field_name} must not include a timezone.")
        return timestamp.normalize()
    raise ValueError(f"{field_name} must be a YYYY-MM-DD string or a date object.")


def _load_daily_sales() -> pd.DataFrame:
    """Load M5 data and apply the project's validated store-category aggregation."""
    if not SALES_PATH.exists():
        raise FileNotFoundError(f"Historical sales dataset was not found: {SALES_PATH}")
    if not CALENDAR_PATH.exists():
        raise FileNotFoundError(f"M5 calendar dataset was not found: {CALENDAR_PATH}")

    sales_source = pd.read_csv(SALES_PATH)
    calendar_source = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
    day_columns = ordered_day_columns(sales_source)
    required_sales_columns = SERIES_KEYS + ["state_id"] + day_columns
    missing_columns = set(required_sales_columns).difference(sales_source.columns)
    if missing_columns:
        raise ValueError(f"Sales data is missing required columns: {sorted(missing_columns)}")
    if sales_source[SERIES_KEYS + ["state_id"]].isna().any().any():
        raise ValueError("Sales data contains missing store, category, or state identifiers.")

    numeric_sales = sales_source[day_columns].apply(pd.to_numeric, errors="coerce")
    if numeric_sales.isna().any().any():
        raise ValueError("Sales data contains missing or invalid daily sales values; no values were filled.")

    daily = build_store_category_daily(sales_source, calendar_source)
    if daily["sales"].isna().any():
        raise ValueError("Aggregated history contains missing sales values; no values were filled.")
    return daily[["date", "store_id", "cat_id", "sales"]].copy()


def get_sales_history(
    store_id: str,
    category: str,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> dict[str, Any]:
    """Return daily historical sales and summary statistics for one series.

    Optional dates are inclusive. If omitted, the complete available history is
    returned. Errors are returned as ``{"error": message}``, consistent with
    the forecast analytics tool.
    """
    try:
        parsed_start = _parse_optional_date(start_date, "start_date")
        parsed_end = _parse_optional_date(end_date, "end_date")
        if parsed_start is not None and parsed_end is not None and parsed_start > parsed_end:
            return {"error": "start_date must be on or before end_date."}

        daily = _load_daily_sales()
        valid_stores = sorted(daily["store_id"].astype(str).unique().tolist())
        valid_categories = sorted(daily["cat_id"].astype(str).unique().tolist())
        if store_id not in valid_stores:
            return {
                "error": f"Invalid store_id {store_id!r}. Available stores: {', '.join(valid_stores)}."
            }
        if category not in valid_categories:
            return {
                "error": f"Invalid category {category!r}. Available categories: "
                f"{', '.join(valid_categories)}."
            }

        selected = daily.loc[
            daily["store_id"].astype(str).eq(store_id)
            & daily["cat_id"].astype(str).eq(category)
        ]
        if parsed_start is not None:
            selected = selected.loc[selected["date"] >= parsed_start]
        if parsed_end is not None:
            selected = selected.loc[selected["date"] <= parsed_end]
        selected = selected.sort_values("date").reset_index(drop=True)

        if selected.empty:
            available_start = daily["date"].min().date().isoformat()
            available_end = daily["date"].max().date().isoformat()
            return {
                "error": "No historical sales observations were found for the requested "
                f"date range. Available history is {available_start} through {available_end}."
            }
        if selected["date"].duplicated().any():
            return {"error": f"Historical sales contains duplicate dates for {store_id}/{category}."}

        highest_index = selected["sales"].idxmax()
        lowest_index = selected["sales"].idxmin()
        daily_records = [
            {"date": row.date.date().isoformat(), "sales": float(row.sales)}
            for row in selected.itertuples(index=False)
        ]

        return {
            "store_id": store_id,
            "category": category,
            "start_date": selected["date"].iloc[0].date().isoformat(),
            "end_date": selected["date"].iloc[-1].date().isoformat(),
            "total_sales": float(selected["sales"].sum()),
            "average_daily_sales": float(selected["sales"].mean()),
            "highest_sales_date": selected.loc[highest_index, "date"].date().isoformat(),
            "highest_daily_sales": float(selected.loc[highest_index, "sales"]),
            "lowest_sales_date": selected.loc[lowest_index, "date"].date().isoformat(),
            "lowest_daily_sales": float(selected.loc[lowest_index, "sales"]),
            "daily_records": daily_records,
        }
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # Keep the tool boundary clear for direct Python callers.
        return {"error": f"Unexpected error while retrieving sales history: {exc}"}
