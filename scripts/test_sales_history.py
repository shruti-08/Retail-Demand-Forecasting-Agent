"""Checks for historical sales summaries using the actual M5 files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.sales_history import get_sales_history


SALES_PATH = PROJECT_ROOT / "data" / "sales_train_evaluation.csv"
CALENDAR_PATH = PROJECT_ROOT / "data" / "calendar.csv"


def independently_calculate(store_id: str, category: str) -> pd.DataFrame:
    """Aggregate product rows directly, independently of the tool's helper."""
    sales = pd.read_csv(SALES_PATH)
    day_columns = sorted(
        [column for column in sales.columns if column.startswith("d_")],
        key=lambda column: int(column[2:]),
    )
    matching = sales.loc[
        sales["store_id"].eq(store_id) & sales["cat_id"].eq(category), day_columns
    ]
    totals_by_day = matching.sum(axis=0)
    calendar = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
    calendar = calendar.set_index("d")
    return pd.DataFrame(
        {
            "date": [calendar.loc[day_id, "date"] for day_id in day_columns],
            "sales": [float(totals_by_day[day_id]) for day_id in day_columns],
        }
    )


def verify_summary(result: dict, expected: pd.DataFrame) -> None:
    assert "error" not in result, result.get("error")
    expected = expected.sort_values("date").reset_index(drop=True)
    assert len(result["daily_records"]) == len(expected)
    actual = pd.DataFrame(result["daily_records"])
    actual["date"] = pd.to_datetime(actual["date"])

    assert abs(result["total_sales"] - float(expected.sales.sum())) < 1e-9
    assert abs(result["average_daily_sales"] - float(expected.sales.mean())) < 1e-9
    high_row = expected.loc[expected.sales.idxmax()]
    low_row = expected.loc[expected.sales.idxmin()]
    assert result["highest_sales_date"] == high_row.date.date().isoformat()
    assert result["highest_daily_sales"] == float(high_row.sales)
    assert result["lowest_sales_date"] == low_row.date.date().isoformat()
    assert result["lowest_daily_sales"] == float(low_row.sales)

    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )


def main() -> None:
    expected_full = independently_calculate("CA_1", "FOODS")
    start, end = "2011-01-29", "2011-02-05"
    expected_range = expected_full.loc[
        expected_full.date.between(pd.Timestamp(start), pd.Timestamp(end))
    ].reset_index(drop=True)

    ranged = get_sales_history("CA_1", "FOODS", start, end)
    verify_summary(ranged, expected_range)
    assert ranged["start_date"] == start and ranged["end_date"] == end
    print("PASS specified date range; records and summary match direct M5 aggregation")

    full = get_sales_history("CA_1", "FOODS")
    verify_summary(full, expected_full)
    assert full["start_date"] == expected_full.date.min().date().isoformat()
    assert full["end_date"] == expected_full.date.max().date().isoformat()
    print("PASS full historical range; records and summary match direct M5 aggregation")

    invalid_store = get_sales_history("NOT_A_STORE", "FOODS")
    assert "error" in invalid_store and "Invalid store_id" in invalid_store["error"]
    print("PASS invalid store ID returns a clear error")

    invalid_category = get_sales_history("CA_1", "NOT_A_CATEGORY")
    assert "error" in invalid_category and "Invalid category" in invalid_category["error"]
    print("PASS invalid category returns a clear error")

    invalid_date = get_sales_history("CA_1", "FOODS", "not-a-date", None)
    assert "error" in invalid_date and "YYYY-MM-DD" in invalid_date["error"]
    print("PASS invalid date format returns a clear error")

    reversed_range = get_sales_history("CA_1", "FOODS", "2011-02-05", "2011-01-29")
    assert "error" in reversed_range and "on or before" in reversed_range["error"]
    print("PASS start date later than end date returns a clear error")

    outside_range = get_sales_history("CA_1", "FOODS", "2099-01-01", "2099-01-28")
    assert "error" in outside_range and "No historical sales observations" in outside_range["error"]
    print("PASS date range outside available history returns a clear error")

    print("All sales history checks passed.")


if __name__ == "__main__":
    main()
