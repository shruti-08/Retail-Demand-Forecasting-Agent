"""Validate forecast scoring against independent M5 actuals and edge cases."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.tools.forecast_evaluation as evaluation_tool
from src.tools.forecast_evaluation import evaluate_forecast


SALES_PATH = PROJECT_ROOT / "data" / "sales_train_evaluation.csv"
CALENDAR_PATH = PROJECT_ROOT / "data" / "calendar.csv"


def independent_actuals(store_id: str, category: str) -> pd.DataFrame:
    """Aggregate source item rows directly, independently of sales_history."""
    sales = pd.read_csv(
        SALES_PATH,
        usecols=lambda column: column in {"store_id", "cat_id"} or column.startswith("d_"),
    )
    day_columns = sorted(
        [column for column in sales.columns if column.startswith("d_")],
        key=lambda column: int(column[2:]),
    )
    matching = sales.loc[
        sales.store_id.eq(store_id) & sales.cat_id.eq(category), day_columns
    ]
    totals = matching.sum(axis=0)
    calendar = pd.read_csv(CALENDAR_PATH, parse_dates=["date"]).set_index("d")
    return pd.DataFrame(
        {
            "date": [calendar.loc[day_id, "date"] for day_id in day_columns],
            "actual_sales": [float(totals[day_id]) for day_id in day_columns],
        }
    )


def prediction_fixture(actuals: pd.DataFrame, store_id: str, category: str) -> pd.DataFrame:
    """Add deterministic over, under, and exact predictions to actual rows."""
    offsets = np.resize(np.array([3.0, -2.0, 0.0, 1.0, -1.0, 4.0, -3.0]), len(actuals))
    return pd.DataFrame(
        {
            "date": actuals.date.dt.strftime("%Y-%m-%d"),
            "store_id": store_id,
            "cat_id": category,
            "predicted_sales": actuals.actual_sales.to_numpy() + offsets,
        }
    )


def verify_metrics(result: dict, expected_actuals: pd.DataFrame, predictions: pd.DataFrame) -> None:
    assert "error" not in result, result.get("error")
    expected_actuals = expected_actuals.copy()
    predictions = predictions.copy()
    expected_actuals["date"] = pd.to_datetime(expected_actuals["date"])
    predictions["date"] = pd.to_datetime(predictions["date"])
    joined = expected_actuals.merge(predictions, on="date", validate="one_to_one")
    errors = joined.predicted_sales - joined.actual_sales
    absolute_errors = errors.abs()
    total_actual = float(joined.actual_sales.sum())

    assert result["evaluation_days"] == len(joined)
    assert np.isclose(result["mae"], absolute_errors.mean())
    assert np.isclose(result["rmse"], np.sqrt(np.square(errors).mean()))
    assert np.isclose(result["wape_pct"], absolute_errors.sum() / total_actual * 100)
    assert np.isclose(result["forecast_bias_units"], errors.sum())
    assert np.isclose(result["forecast_bias_pct"], errors.sum() / total_actual * 100)
    assert result["total_actual_sales"] == total_actual
    assert result["total_predicted_sales"] == float(joined.predicted_sales.sum())
    assert result["average_actual_daily_sales"] == float(joined.actual_sales.mean())
    assert result["average_predicted_daily_sales"] == float(joined.predicted_sales.mean())
    assert result["over_forecasting_days"] == int(errors.gt(0).sum())
    assert result["under_forecasting_days"] == int(errors.lt(0).sum())
    assert result["exact_match_days"] == int(errors.eq(0).sum())
    assert sum(
        [result["over_forecasting_days"], result["under_forecasting_days"], result["exact_match_days"]]
    ) == len(joined)

    daily = pd.DataFrame(result["daily_comparison"])
    assert len(daily) == len(joined)
    assert np.allclose(daily.error, errors)
    assert np.allclose(daily.absolute_error, absolute_errors)


def fake_history(actual_rows: list[dict]) -> dict:
    dates = [row["date"] for row in actual_rows]
    return {
        "store_id": "CA_1",
        "category": "FOODS",
        "start_date": min(dates),
        "end_date": max(dates),
        "daily_records": actual_rows,
    }


def main() -> None:
    ca_actuals = independent_actuals("CA_1", "FOODS").iloc[40:68].reset_index(drop=True)
    tx_actuals = independent_actuals("TX_2", "HOUSEHOLD").iloc[40:68].reset_index(drop=True)
    ca_predictions = prediction_fixture(ca_actuals, "CA_1", "FOODS")
    tx_predictions = prediction_fixture(tx_actuals, "TX_2", "HOUSEHOLD")
    prediction_rows = pd.concat([ca_predictions, tx_predictions], ignore_index=True)

    original_path = evaluation_tool.FORECASTS_PATH
    with tempfile.TemporaryDirectory() as temporary_directory:
        evaluation_tool.FORECASTS_PATH = Path(temporary_directory) / "forecasts.csv"
        try:
            prediction_rows.to_csv(evaluation_tool.FORECASTS_PATH, index=False)

            ca_result = evaluate_forecast("CA_1", "FOODS")
            verify_metrics(ca_result, ca_actuals, ca_predictions)
            print("PASS CA_1 / FOODS over a complete 28-day labeled evaluation window")

            tx_result = evaluate_forecast("TX_2", "HOUSEHOLD")
            verify_metrics(tx_result, tx_actuals, tx_predictions)
            print("PASS second store/category over a complete 28-day labeled window")

            start_date = ca_actuals.date.iloc[5].date().isoformat()
            end_date = ca_actuals.date.iloc[12].date().isoformat()
            ranged_actuals = ca_actuals.iloc[5:13].reset_index(drop=True)
            ranged_predictions = ca_predictions.iloc[5:13].reset_index(drop=True)
            ranged = evaluate_forecast("CA_1", "FOODS", start_date, end_date)
            verify_metrics(ranged, ranged_actuals, ranged_predictions)
            assert ranged["start_date"] == start_date and ranged["end_date"] == end_date
            print("PASS inclusive requested date range")

            invalid_store = evaluate_forecast("NOT_A_STORE", "FOODS")
            assert "error" in invalid_store and "Invalid store_id" in invalid_store["error"]
            print("PASS invalid store ID")

            invalid_category = evaluate_forecast("CA_1", "NOT_A_CATEGORY")
            assert "error" in invalid_category and "Invalid category" in invalid_category["error"]
            print("PASS invalid category")

            invalid_date = evaluate_forecast("CA_1", "FOODS", "not-a-date")
            assert "error" in invalid_date and "YYYY-MM-DD" in invalid_date["error"]
            print("PASS invalid date format")

            reversed_range = evaluate_forecast("CA_1", "FOODS", end_date, start_date)
            assert "error" in reversed_range and "on or before" in reversed_range["error"]
            print("PASS reversed date range")

            outside_range = evaluate_forecast("CA_1", "FOODS", "2099-01-01", "2099-01-28")
            assert "error" in outside_range and "No saved forecasts" in outside_range["error"]
            print("PASS date range outside prediction period")

            # Include a calendar-valid forecast date beyond M5 labeled sales.
            future_row = pd.DataFrame(
                [{"date": "2016-05-23", "store_id": "CA_1", "cat_id": "FOODS", "predicted_sales": 100.0}]
            )
            future_row.to_csv(evaluation_tool.FORECASTS_PATH, index=False)
            missing_actual = evaluate_forecast("CA_1", "FOODS")
            assert "error" in missing_actual and "lack actual sales" in missing_actual["error"]
            print("PASS prediction without a matching actual is reported")

            # Duplicates must be reported before joining or scoring.
            duplicate_rows = pd.concat([ca_predictions.iloc[[0]], ca_predictions.iloc[[0]]])
            duplicate_rows.to_csv(evaluation_tool.FORECASTS_PATH, index=False)
            duplicate = evaluate_forecast("CA_1", "FOODS")
            assert "error" in duplicate and "duplicate" in duplicate["error"]
            print("PASS duplicate prediction records are reported")

            # Actuals with no predictions inside a requested window are not discarded.
            ca_predictions.to_csv(evaluation_tool.FORECASTS_PATH, index=False)
            wider_start = (ca_actuals.date.iloc[0] - pd.Timedelta(days=1)).date().isoformat()
            unmatched_actual = evaluate_forecast(
                "CA_1", "FOODS", wider_start, ca_actuals.date.iloc[-1].date().isoformat()
            )
            assert "error" in unmatched_actual and "lack predictions" in unmatched_actual["error"]
            print("PASS actual observation without a matching prediction is reported")

            zero_dates = pd.date_range("2020-02-01", periods=4, freq="D")
            zero_predictions = pd.DataFrame(
                {
                    "date": zero_dates.strftime("%Y-%m-%d"),
                    "store_id": "CA_1",
                    "cat_id": "FOODS",
                    "predicted_sales": [0.0, 1.0, 0.0, 2.0],
                }
            )
            zero_predictions.to_csv(evaluation_tool.FORECASTS_PATH, index=False)
            zero_history = fake_history(
                [{"date": day.date().isoformat(), "sales": 0.0} for day in zero_dates]
            )
            with patch.object(evaluation_tool, "get_sales_history", return_value=zero_history):
                zero_result = evaluate_forecast("CA_1", "FOODS")
            assert "error" not in zero_result
            assert zero_result["total_actual_sales"] == 0.0
            assert zero_result["wape_pct"] is None
            assert zero_result["forecast_bias_pct"] is None
            assert zero_result["forecast_bias_units"] == 3.0
            print("PASS zero actual total returns undefined percentage metrics safely")
        finally:
            evaluation_tool.FORECASTS_PATH = original_path

    # The real saved forecasts are later than the last labeled M5 sales day.
    real_forecast = evaluate_forecast("CA_1", "FOODS")
    assert "error" in real_forecast and "lack actual sales" in real_forecast["error"]
    print("PASS current saved forecast reports unavailable future actuals instead of a false score")
    print("All forecast evaluation checks passed.")


if __name__ == "__main__":
    main()
