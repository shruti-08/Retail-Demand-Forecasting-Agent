"""Detect unusually high or low historical sales using the IQR rule."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.tools.sales_history import get_sales_history


MINIMUM_OBSERVATIONS = 4
IQR_MULTIPLIER = 1.5


def detect_anomalies(
    store_id: str,
    category: str,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> dict[str, Any]:
    """Flag historical daily sales outside Tukey's 1.5-IQR bounds.

    Anomalies are reported without changing or removing their source sales.
    At least four observations are required for a minimally useful quartile
    assessment. A zero IQR is handled directly: observations equal to the
    common quartile value remain within the bounds, while values outside the
    bounds are still reported.

    Date bounds are inclusive and are validated by the shared history tool.
    Errors follow the project convention and are returned as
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
        if not {"date", "sales"}.issubset(daily.columns):
            return {"error": "Historical records must contain date and sales values."}
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
        daily["sales"] = pd.to_numeric(daily["sales"], errors="coerce")
        if daily[["date", "sales"]].isna().any().any():
            return {"error": "Historical records contain missing or invalid dates or sales values."}
        if not np.isfinite(daily["sales"].to_numpy(dtype=float)).all():
            return {"error": "Historical records contain non-finite sales values."}
        if daily["date"].duplicated().any():
            return {"error": f"Historical sales contains duplicate dates for {store_id}/{category}."}
        daily = daily.sort_values("date").reset_index(drop=True)
        if len(daily) < MINIMUM_OBSERVATIONS:
            return {
                "error": "At least 4 daily observations are required for IQR anomaly detection; "
                f"received {len(daily)}."
            }

        q1 = float(daily["sales"].quantile(0.25))
        q3 = float(daily["sales"].quantile(0.75))
        interquartile_range = q3 - q1
        lower_bound = q1 - IQR_MULTIPLIER * interquartile_range
        upper_bound = q3 + IQR_MULTIPLIER * interquartile_range

        high_mask = daily["sales"] > upper_bound
        low_mask = daily["sales"] < lower_bound
        anomalies: list[dict[str, Any]] = []
        for row in daily.loc[high_mask | low_mask].itertuples(index=False):
            anomaly_type = "high" if row.sales > upper_bound else "low"
            relevant_bound = upper_bound if anomaly_type == "high" else lower_bound
            anomalies.append(
                {
                    "date": row.date.date().isoformat(),
                    "actual_sales": float(row.sales),
                    "anomaly_type": anomaly_type,
                    "relevant_bound": float(relevant_bound),
                    "deviation_from_bound": float(abs(row.sales - relevant_bound)),
                }
            )

        anomaly_count = len(anomalies)
        if anomaly_count == 0:
            message = "No anomalies detected: all observations are within the IQR bounds."
        else:
            message = f"Detected {anomaly_count} anomalous observation(s) using the IQR rule."

        return {
            "store_id": store_id,
            "category": category,
            "start_date": daily["date"].iloc[0].date().isoformat(),
            "end_date": daily["date"].iloc[-1].date().isoformat(),
            "method": "Interquartile Range (IQR): flag values outside Q1 - 1.5×IQR and Q3 + 1.5×IQR.",
            "q1": q1,
            "q3": q3,
            "iqr": float(interquartile_range),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "total_observations": int(len(daily)),
            "anomaly_count": anomaly_count,
            "anomaly_percentage": float(anomaly_count / len(daily) * 100.0),
            "anomalies": anomalies,
            "message": message,
        }
    except Exception as exc:  # Keep the tool boundary consistent with sibling tools.
        return {"error": f"Unexpected error while detecting sales anomalies: {exc}"}
