"""Small executable checks for the standalone forecast analytics tool."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.forecast import get_forecast
import src.tools.forecast as forecast_tool


def verify_valid_request(store_id: str, category: str) -> None:
    result = get_forecast(store_id, category)
    assert "error" not in result, result.get("error")
    records = result["daily_forecasts"]
    assert len(records) == 28

    daily = pd.DataFrame(records)
    daily["date"] = pd.to_datetime(daily["date"])
    expected_total = float(daily["predicted_sales"].sum())
    expected_average = float(daily["predicted_sales"].mean())
    high_row = daily.loc[daily["predicted_sales"].idxmax()]
    low_row = daily.loc[daily["predicted_sales"].idxmin()]

    assert result["store_id"] == store_id
    assert result["category"] == category
    assert result["forecast_start_date"] == daily.date.min().date().isoformat()
    assert result["forecast_end_date"] == daily.date.max().date().isoformat()
    assert abs(result["total_predicted_sales"] - expected_total) < 1e-9
    assert abs(result["average_daily_predicted_sales"] - expected_average) < 1e-9
    assert result["highest_predicted_sales_day"] == high_row.date.date().isoformat()
    assert result["highest_predicted_sales"] == float(high_row.predicted_sales)
    assert result["lowest_predicted_sales_day"] == low_row.date.date().isoformat()
    assert result["lowest_predicted_sales"] == float(low_row.predicted_sales)
    print(f"PASS valid request: {store_id} / {category} ({len(records)} days)")


def main() -> None:
    verify_valid_request("CA_1", "FOODS")
    verify_valid_request("TX_2", "HOUSEHOLD")

    invalid_store = get_forecast("NOT_A_STORE", "FOODS")
    assert "error" in invalid_store and "Invalid store_id" in invalid_store["error"]
    print("PASS invalid store ID returns a clear error")

    invalid_category = get_forecast("CA_1", "NOT_A_CATEGORY")
    assert "error" in invalid_category and "Invalid category" in invalid_category["error"]
    print("PASS invalid category returns a clear error")

    # Exercise gap detection without changing the saved project forecast cache.
    original_path = forecast_tool.FORECASTS_PATH
    try:
        forecast_tool.FORECASTS_PATH = PROJECT_ROOT / "outputs" / "_test_nonconsecutive_forecasts.csv"
        cached = pd.read_csv(original_path)
        selection = cached.store_id.eq("CA_1") & cached.cat_id.eq("FOODS")
        chosen_indices = cached.loc[selection].sort_values("date").index
        assert len(chosen_indices) == 28
        cached.loc[chosen_indices[10], "date"] = (
            pd.to_datetime(cached.loc[chosen_indices[10], "date"]) + pd.Timedelta(days=2)
        ).date().isoformat()
        for index in chosen_indices[11:]:
            cached.loc[index, "date"] = (
                pd.to_datetime(cached.loc[index, "date"]) + pd.Timedelta(days=2)
            ).date().isoformat()
        cached.to_csv(forecast_tool.FORECASTS_PATH, index=False)
        nonconsecutive = get_forecast("CA_1", "FOODS")
        assert "error" in nonconsecutive and "consecutive" in nonconsecutive["error"], nonconsecutive
        print("PASS non-consecutive forecast dates return a clear error")
    finally:
        if forecast_tool.FORECASTS_PATH.exists():
            forecast_tool.FORECASTS_PATH.unlink()
        forecast_tool.FORECASTS_PATH = original_path

    print("All forecast tool checks passed.")


if __name__ == "__main__":
    main()
