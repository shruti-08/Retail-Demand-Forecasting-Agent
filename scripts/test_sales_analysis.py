"""Tests for historical weekday, monthly, and trend sales analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.sales_analysis import _calculate_trend, analyze_sales


SALES_PATH = PROJECT_ROOT / "data" / "sales_train_evaluation.csv"
CALENDAR_PATH = PROJECT_ROOT / "data" / "calendar.csv"


def independently_calculate(store_id: str, category: str) -> pd.DataFrame:
    """Sum source product rows and map their d_N identifiers through calendar.csv."""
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
    expected = pd.DataFrame(
        {
            "date": [calendar.loc[day_id, "date"] for day_id in day_columns],
            "sales": [float(totals[day_id]) for day_id in day_columns],
        }
    )
    return expected.sort_values("date").reset_index(drop=True)


def expected_trend(sales: pd.Series) -> dict[str, float | str]:
    """Independent test calculation of the first-half/second-half trend."""
    midpoint = len(sales) // 2
    first_average = float(sales.iloc[:midpoint].mean())
    second_average = float(sales.iloc[midpoint:].mean())
    if first_average == 0:
        change = None
        classification = "increasing" if second_average > 0 else (
            "decreasing" if second_average < 0 else "stable"
        )
    else:
        change = (second_average - first_average) / first_average * 100
        classification = (
            "increasing" if change > 5 else "decreasing" if change < -5 else "stable"
        )
    return {
        "first_average": first_average,
        "second_average": second_average,
        "percentage_change": change,
        "classification": classification,
    }


def verify_against_expected(result: dict, expected: pd.DataFrame) -> None:
    assert "error" not in result, result.get("error")
    expected = expected.copy().reset_index(drop=True)
    expected["weekday_number"] = expected["date"].dt.dayofweek
    expected["weekday"] = expected["date"].dt.day_name()
    expected["month"] = expected["date"].dt.strftime("%Y-%m")

    assert result["total_sales"] == float(expected["sales"].sum())
    assert result["average_daily_sales"] == float(expected["sales"].mean())
    assert result["median_daily_sales"] == float(expected["sales"].median())
    assert result["highest_daily_sales"] == float(expected["sales"].max())
    assert result["lowest_daily_sales"] == float(expected["sales"].min())
    assert result["highest_sales_date"] == expected.loc[
        expected.sales.idxmax(), "date"
    ].date().isoformat()
    assert result["lowest_sales_date"] == expected.loc[
        expected.sales.idxmin(), "date"
    ].date().isoformat()

    expected_weekdays = (
        expected.groupby(["weekday_number", "weekday"], sort=True)
        .agg(total_sales=("sales", "sum"), average_daily_sales=("sales", "mean"),
             observation_days=("sales", "size"))
        .reset_index()
    )
    actual_weekdays = pd.DataFrame(result["weekday_sales"])
    pd.testing.assert_frame_equal(
        actual_weekdays[
            ["weekday_number", "weekday", "total_sales", "average_daily_sales", "observation_days"]
        ],
        expected_weekdays[
            ["weekday_number", "weekday", "total_sales", "average_daily_sales", "observation_days"]
        ].astype({"total_sales": float, "average_daily_sales": float, "observation_days": int}),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-9,
    )
    assert result["weekday_with_highest_average_sales"] == expected_weekdays.loc[
        expected_weekdays.average_daily_sales.idxmax(), "weekday"
    ]
    assert result["weekday_with_lowest_average_sales"] == expected_weekdays.loc[
        expected_weekdays.average_daily_sales.idxmin(), "weekday"
    ]

    expected_monthly = (
        expected.groupby("month", sort=True)
        .agg(total_sales=("sales", "sum"), average_daily_sales=("sales", "mean"),
             observation_days=("sales", "size"))
        .reset_index()
    )
    actual_monthly = pd.DataFrame(result["monthly_sales"])
    pd.testing.assert_frame_equal(
        actual_monthly,
        expected_monthly,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-9,
    )

    trend = expected_trend(expected["sales"])
    assert result["sales_trend"]["classification"] == trend["classification"]
    assert result["sales_trend"]["first_half_average_daily_sales"] == trend["first_average"]
    assert result["sales_trend"]["second_half_average_daily_sales"] == trend["second_average"]
    if trend["percentage_change"] is None:
        assert result["sales_trend"]["percentage_change"] is None
    else:
        assert np.isclose(
            result["sales_trend"]["percentage_change"], trend["percentage_change"], rtol=1e-12
        )


def main() -> None:
    independent_history = independently_calculate("CA_1", "FOODS")

    start_date, end_date = "2011-01-29", "2011-03-15"
    expected_range = independent_history.loc[
        independent_history.date.between(pd.Timestamp(start_date), pd.Timestamp(end_date))
    ].reset_index(drop=True)
    ranged = analyze_sales("CA_1", "FOODS", start_date, end_date)
    verify_against_expected(ranged, expected_range)
    print("PASS specified range: summary, weekday/monthly results, and trend verified")

    full = analyze_sales("CA_1", "FOODS")
    verify_against_expected(full, independent_history)
    print("PASS full historical period: summary, weekday/monthly results, and trend verified")

    invalid_store = analyze_sales("NOT_A_STORE", "FOODS")
    assert "error" in invalid_store and "Invalid store_id" in invalid_store["error"]
    print("PASS invalid store ID")

    invalid_category = analyze_sales("CA_1", "NOT_A_CATEGORY")
    assert "error" in invalid_category and "Invalid category" in invalid_category["error"]
    print("PASS invalid category")

    invalid_date = analyze_sales("CA_1", "FOODS", "bad-date", None)
    assert "error" in invalid_date and "YYYY-MM-DD" in invalid_date["error"]
    print("PASS invalid date format")

    reversed_range = analyze_sales("CA_1", "FOODS", "2011-03-15", "2011-01-29")
    assert "error" in reversed_range and "on or before" in reversed_range["error"]
    print("PASS reversed date range")

    no_history = analyze_sales("CA_1", "FOODS", "2099-01-01", "2099-01-31")
    assert "error" in no_history and "No historical sales observations" in no_history["error"]
    print("PASS date range with no historical observations")

    insufficient = analyze_sales("CA_1", "FOODS", "2011-01-29", "2011-01-29")
    assert "error" in insufficient and "At least 2 daily observations" in insufficient["error"]
    print("PASS insufficient one-day period")

    zero_baseline_increasing = _calculate_trend(pd.Series([0.0, 0.0, 3.0, 5.0]))
    assert zero_baseline_increasing["classification"] == "increasing"
    assert zero_baseline_increasing["percentage_change"] is None
    zero_baseline_stable = _calculate_trend(pd.Series([0.0, 0.0, 0.0, 0.0]))
    assert zero_baseline_stable["classification"] == "stable"
    assert zero_baseline_stable["percentage_change"] is None
    print("PASS zero baseline trend handling")

    print("All sales analysis checks passed.")


if __name__ == "__main__":
    main()
