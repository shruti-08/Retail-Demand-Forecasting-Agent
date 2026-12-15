"""Checks for IQR anomaly detection using the M5 dataset and edge cases."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.tools.anomaly_detection as anomaly_tool
from src.tools.anomaly_detection import detect_anomalies


SALES_PATH = PROJECT_ROOT / "data" / "sales_train_evaluation.csv"
CALENDAR_PATH = PROJECT_ROOT / "data" / "calendar.csv"


def independently_calculate(store_id: str, category: str) -> pd.DataFrame:
    """Aggregate M5 item rows directly and map day IDs through the calendar."""
    sales = pd.read_csv(SALES_PATH)
    day_columns = sorted(
        [column for column in sales.columns if column.startswith("d_")],
        key=lambda column: int(column[2:]),
    )
    matching = sales.loc[
        sales["store_id"].eq(store_id) & sales["cat_id"].eq(category), day_columns
    ]
    totals = matching.sum(axis=0)
    calendar = pd.read_csv(CALENDAR_PATH, parse_dates=["date"]).set_index("d")
    return pd.DataFrame(
        {
            "date": [calendar.loc[day_id, "date"] for day_id in day_columns],
            "sales": [float(totals[day_id]) for day_id in day_columns],
        }
    ).sort_values("date").reset_index(drop=True)


def independently_calculate_iqr(values: pd.Series) -> dict[str, float]:
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": q1 - 1.5 * iqr,
        "upper_bound": q3 + 1.5 * iqr,
    }


def verify_against_expected(result: dict, expected: pd.DataFrame) -> None:
    assert "error" not in result, result.get("error")
    values = expected["sales"]
    bounds = independently_calculate_iqr(values)
    for key, value in bounds.items():
        assert np.isclose(result[key], value, rtol=1e-12, atol=1e-9), (key, result[key], value)

    expected_anomalies = []
    for row in expected.itertuples(index=False):
        if row.sales > bounds["upper_bound"]:
            kind, relevant_bound = "high", bounds["upper_bound"]
        elif row.sales < bounds["lower_bound"]:
            kind, relevant_bound = "low", bounds["lower_bound"]
        else:
            continue
        expected_anomalies.append(
            {
                "date": row.date.date().isoformat(),
                "actual_sales": float(row.sales),
                "anomaly_type": kind,
                "relevant_bound": relevant_bound,
                "deviation_from_bound": abs(float(row.sales) - relevant_bound),
            }
        )

    assert result["total_observations"] == len(expected)
    assert result["anomaly_count"] == len(expected_anomalies)
    assert np.isclose(
        result["anomaly_percentage"], len(expected_anomalies) / len(expected) * 100
    )
    assert len(result["anomalies"]) == len(expected_anomalies)
    for actual, expected_anomaly in zip(result["anomalies"], expected_anomalies):
        assert actual["date"] == expected_anomaly["date"]
        assert actual["actual_sales"] == expected_anomaly["actual_sales"]
        assert actual["anomaly_type"] == expected_anomaly["anomaly_type"]
        assert actual["relevant_bound"] == expected_anomaly["relevant_bound"]
        assert np.isclose(
            actual["deviation_from_bound"], expected_anomaly["deviation_from_bound"]
        )


def mocked_history(values: list[float]) -> dict:
    dates = pd.date_range("2020-01-01", periods=len(values), freq="D")
    return {
        "store_id": "CA_1",
        "category": "FOODS",
        "start_date": dates[0].date().isoformat(),
        "end_date": dates[-1].date().isoformat(),
        "daily_records": [
            {"date": day.date().isoformat(), "sales": value}
            for day, value in zip(dates, values)
        ],
    }


def main() -> None:
    independent_history = independently_calculate("CA_1", "FOODS")
    start_date, end_date = "2011-01-29", "2011-03-15"
    expected_range = independent_history.loc[
        independent_history.date.between(pd.Timestamp(start_date), pd.Timestamp(end_date))
    ].reset_index(drop=True)
    ranged = detect_anomalies("CA_1", "FOODS", start_date, end_date)
    verify_against_expected(ranged, expected_range)
    print("PASS specified date range and independently calculated IQR results")

    full = detect_anomalies("CA_1", "FOODS")
    verify_against_expected(full, independent_history)
    print("PASS full historical range and independently calculated IQR results")

    invalid_store = detect_anomalies("NOT_A_STORE", "FOODS")
    assert "error" in invalid_store and "Invalid store_id" in invalid_store["error"]
    print("PASS invalid store ID")

    invalid_category = detect_anomalies("CA_1", "NOT_A_CATEGORY")
    assert "error" in invalid_category and "Invalid category" in invalid_category["error"]
    print("PASS invalid category")

    invalid_date = detect_anomalies("CA_1", "FOODS", "bad-date", None)
    assert "error" in invalid_date and "YYYY-MM-DD" in invalid_date["error"]
    print("PASS invalid date format")

    reversed_range = detect_anomalies("CA_1", "FOODS", "2011-03-15", "2011-01-29")
    assert "error" in reversed_range and "on or before" in reversed_range["error"]
    print("PASS reversed date range")

    no_observations = detect_anomalies("CA_1", "FOODS", "2099-01-01", "2099-01-31")
    assert "error" in no_observations and "No historical sales observations" in no_observations["error"]
    print("PASS date range with no observations")

    with patch.object(anomaly_tool, "get_sales_history", return_value=mocked_history([5, 5, 5, 5, 5])):
        none_detected = detect_anomalies("CA_1", "FOODS")
    assert "error" not in none_detected
    assert none_detected["iqr"] == 0.0
    assert none_detected["anomaly_count"] == 0
    assert "No anomalies detected" in none_detected["message"]
    print("PASS no-anomaly case with zero IQR")

    with patch.object(anomaly_tool, "get_sales_history", return_value=mocked_history([2, 2, 2, 2, 100])):
        zero_iqr_outlier = detect_anomalies("CA_1", "FOODS")
    assert zero_iqr_outlier["iqr"] == 0.0
    assert zero_iqr_outlier["anomaly_count"] == 1
    assert zero_iqr_outlier["anomalies"][0]["anomaly_type"] == "high"
    assert zero_iqr_outlier["anomalies"][0]["deviation_from_bound"] == 98.0
    print("PASS zero-IQR bounds still flag values outside the bounds")

    with patch.object(anomaly_tool, "get_sales_history", return_value=mocked_history([1, 2, 3])):
        insufficient = detect_anomalies("CA_1", "FOODS")
    assert "error" in insufficient and "At least 4" in insufficient["error"]
    print("PASS insufficient observations")

    with patch.object(anomaly_tool, "get_sales_history", return_value=mocked_history([0, 0, 0, 0, 0])):
        zero_sales = detect_anomalies("CA_1", "FOODS")
    assert zero_sales["anomaly_count"] == 0
    assert "No anomalies detected" in zero_sales["message"]
    print("PASS ordinary zero-sales days remain non-anomalous when within bounds")

    print("All anomaly detection checks passed.")


if __name__ == "__main__":
    main()
