"""Analyze weekday, monthly, and trend patterns in historical sales."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.tools.sales_history import get_sales_history


STABLE_TREND_THRESHOLD_PCT = 5.0
WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _calculate_trend(sales: pd.Series) -> dict[str, Any]:
    """Compare mean daily sales in the first and second halves of a period."""
    if len(sales) < 2:
        raise ValueError("At least 2 daily observations are required to assess a trend.")

    midpoint = len(sales) // 2
    first_half_average = float(sales.iloc[:midpoint].mean())
    second_half_average = float(sales.iloc[midpoint:].mean())

    if first_half_average == 0:
        percentage_change = None
        if second_half_average > 0:
            classification = "increasing"
        elif second_half_average < 0:
            classification = "decreasing"
        else:
            classification = "stable"
        explanation = (
            "Percentage change is undefined because the first-half average is zero. "
            "Direction is based on whether the second-half average is higher, lower, or equal."
        )
    else:
        percentage_change = (
            (second_half_average - first_half_average) / first_half_average * 100.0
        )
        if percentage_change > STABLE_TREND_THRESHOLD_PCT:
            classification = "increasing"
        elif percentage_change < -STABLE_TREND_THRESHOLD_PCT:
            classification = "decreasing"
        else:
            classification = "stable"
        explanation = (
            f"Compare the first-half and second-half mean daily sales. Changes greater than "
            f"+{STABLE_TREND_THRESHOLD_PCT:.1f}% are increasing; changes below "
            f"-{STABLE_TREND_THRESHOLD_PCT:.1f}% are decreasing; changes within that band are stable."
        )

    return {
        "classification": classification,
        "percentage_change": percentage_change,
        "first_half_average_daily_sales": first_half_average,
        "second_half_average_daily_sales": second_half_average,
        "stable_threshold_pct": STABLE_TREND_THRESHOLD_PCT,
        "method": "Compare mean daily sales in the first and second halves of the selected dates.",
        "explanation": explanation,
    }


def analyze_sales(
    store_id: str,
    category: str,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> dict[str, Any]:
    """Summarize historical sales and seasonal patterns for one series.

    Date bounds are inclusive and use the same validation and M5 aggregation as
    :func:`get_sales_history`. A trend requires at least two daily observations.
    Sales are classified as stable when the second-half mean is within 5% of the
    first-half mean; if the first-half mean is zero, percentage change is
    reported as ``None`` and direction is determined by comparing the means.

    Errors follow the other analytics tools and are returned as
    ``{"error": message}``.
    """
    try:
        history = get_sales_history(
            store_id=store_id,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        if "error" in history:
            return history

        daily = pd.DataFrame(history["daily_records"])
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
        daily["sales"] = pd.to_numeric(daily["sales"], errors="coerce")
        if daily[["date", "sales"]].isna().any().any():
            return {"error": "Historical daily records contain missing or invalid dates or sales."}
        if not np.isfinite(daily["sales"].to_numpy(dtype=float)).all():
            return {"error": "Historical daily records contain non-finite sales values."}
        if daily["date"].duplicated().any():
            return {"error": f"Historical sales contains duplicate dates for {store_id}/{category}."}
        daily = daily.sort_values("date").reset_index(drop=True)
        if len(daily) < 2:
            return {"error": "At least 2 daily observations are required to analyze sales trends."}

        daily["weekday_number"] = daily["date"].dt.dayofweek
        daily["weekday"] = daily["weekday_number"].map(dict(enumerate(WEEKDAY_NAMES)))
        weekday_summary = (
            daily.groupby(["weekday_number", "weekday"], sort=True)
            .agg(
                total_sales=("sales", "sum"),
                average_daily_sales=("sales", "mean"),
                observation_days=("sales", "size"),
            )
            .reset_index()
        )
        highest_weekday = weekday_summary.loc[
            weekday_summary["average_daily_sales"].idxmax()
        ]
        lowest_weekday = weekday_summary.loc[
            weekday_summary["average_daily_sales"].idxmin()
        ]

        daily["month"] = daily["date"].dt.strftime("%Y-%m")
        monthly_summary = (
            daily.groupby("month", sort=True)
            .agg(
                total_sales=("sales", "sum"),
                average_daily_sales=("sales", "mean"),
                observation_days=("sales", "size"),
            )
            .reset_index()
        )
        trend = _calculate_trend(daily["sales"])
        highest_index = daily["sales"].idxmax()
        lowest_index = daily["sales"].idxmin()

        return {
            "store_id": store_id,
            "category": category,
            "start_date": daily["date"].iloc[0].date().isoformat(),
            "end_date": daily["date"].iloc[-1].date().isoformat(),
            "total_sales": float(daily["sales"].sum()),
            "average_daily_sales": float(daily["sales"].mean()),
            "median_daily_sales": float(daily["sales"].median()),
            "highest_sales_date": daily.loc[highest_index, "date"].date().isoformat(),
            "highest_daily_sales": float(daily.loc[highest_index, "sales"]),
            "lowest_sales_date": daily.loc[lowest_index, "date"].date().isoformat(),
            "lowest_daily_sales": float(daily.loc[lowest_index, "sales"]),
            "weekday_sales": [
                {
                    "weekday": row.weekday,
                    "weekday_number": int(row.weekday_number),
                    "total_sales": float(row.total_sales),
                    "average_daily_sales": float(row.average_daily_sales),
                    "observation_days": int(row.observation_days),
                }
                for row in weekday_summary.itertuples(index=False)
            ],
            "weekday_with_highest_average_sales": str(highest_weekday["weekday"]),
            "weekday_with_lowest_average_sales": str(lowest_weekday["weekday"]),
            "monthly_sales": [
                {
                    "month": row.month,
                    "total_sales": float(row.total_sales),
                    "average_daily_sales": float(row.average_daily_sales),
                    "observation_days": int(row.observation_days),
                }
                for row in monthly_summary.itertuples(index=False)
            ],
            "sales_trend": trend,
        }
    except Exception as exc:  # Keep the tool boundary consistent with sibling tools.
        return {"error": f"Unexpected error while analyzing sales: {exc}"}
