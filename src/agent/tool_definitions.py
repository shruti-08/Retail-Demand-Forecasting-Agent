"""Ollama-native JSON schemas for the project's analytics functions."""

from __future__ import annotations

from typing import Any


def _string_parameter(description: str) -> dict[str, str]:
    """Build a JSON Schema string parameter."""
    return {"type": "string", "description": description}


def _function_tool(
    name: str,
    description: str,
    properties: dict[str, dict[str, str]],
    required: list[str],
) -> dict[str, Any]:
    """Wrap a function schema in Ollama's ``/api/chat`` tool format."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_SERIES_PROPERTIES = {
    "store_id": _string_parameter("M5 store identifier, for example CA_1."),
    "category": _string_parameter("M5 product category, such as FOODS, HOBBIES, or HOUSEHOLD."),
}
_DATE_PROPERTIES = {
    "start_date": _string_parameter("Optional inclusive start date in YYYY-MM-DD format."),
    "end_date": _string_parameter("Optional inclusive end date in YYYY-MM-DD format."),
}


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    _function_tool(
        "get_forecast",
        "Retrieve future predicted sales and forecast dates for one M5 store and category. "
        "Use this when the user asks what demand is forecast or requests predicted values. "
        "Do not use this tool to compare predictions with actual sales or report accuracy; "
        "use evaluate_forecast for MAE, RMSE, WAPE, bias, or forecast-versus-actual questions. "
        "The forecast tool may generate and cache predictions if its saved CSV is absent.",
        _SERIES_PROPERTIES,
        ["store_id", "category"],
    ),
    _function_tool(
        "get_sales_history",
        "Retrieve daily historical unit sales and summary statistics for one M5 store and category. "
        "Use this for past sales over the full available history or an inclusive date range.",
        {**_SERIES_PROPERTIES, **_DATE_PROPERTIES},
        ["store_id", "category"],
    ),
    _function_tool(
        "analyze_sales",
        "Analyze historical sales for one M5 store and category, including weekday and monthly "
        "patterns and a first-half versus second-half trend. Use this when the user asks how "
        "sales behave or change over time.",
        {**_SERIES_PROPERTIES, **_DATE_PROPERTIES},
        ["store_id", "category"],
    ),
    _function_tool(
        "detect_anomalies",
        "Find unusually high or low daily historical sales for one M5 store and category using "
        "the 1.5×IQR rule. Use this when the user asks about unusual sales days or outliers. "
        "Anomalous observations are reported without being changed or removed.",
        {**_SERIES_PROPERTIES, **_DATE_PROPERTIES},
        ["store_id", "category"],
    ),
    _function_tool(
        "evaluate_forecast",
        "Evaluate an existing saved forecast by comparing predicted sales with actual M5 sales "
        "for one store and category. Use this whenever the user asks to compare forecast "
        "predictions with actuals, evaluate forecast accuracy, or report MAE, RMSE, WAPE, or "
        "forecast bias. This is retrospective scoring, not a request for future predicted values; "
        "use get_forecast for those. It does not generate or retrain predictions. When forecast "
        "dates have no labeled actual sales, the result explains that actuals are unavailable "
        "instead of returning accuracy metrics.",
        {**_SERIES_PROPERTIES, **_DATE_PROPERTIES},
        ["store_id", "category"],
    ),
]


__all__ = ["TOOL_DEFINITIONS"]
