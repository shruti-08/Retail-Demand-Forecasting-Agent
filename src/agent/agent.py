"""Ollama chat orchestration for the Retail Demand Forecasting Agent."""

from __future__ import annotations

import inspect
import json
import math
import os
from datetime import date
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.agent.tool_definitions import TOOL_DEFINITIONS
from src.tools.anomaly_detection import detect_anomalies
from src.tools.forecast import get_forecast
from src.tools.forecast_evaluation import evaluate_forecast
from src.tools.sales_analysis import analyze_sales
from src.tools.sales_history import get_sales_history


MODEL = "qwen2.5:3b"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MAX_TOOL_ROUNDS = 5
OLLAMA_NUM_CTX = 32768

AnalyticsFunction = Callable[..., dict[str, Any]]
TOOL_FUNCTIONS: dict[str, AnalyticsFunction] = {
    "get_forecast": get_forecast,
    "get_sales_history": get_sales_history,
    "analyze_sales": analyze_sales,
    "detect_anomalies": detect_anomalies,
    "evaluate_forecast": evaluate_forecast,
}

SYSTEM_PROMPT = """You are the Retail Demand Forecasting Agent.
Always answer the original user question directly after receiving a successful
tool result. Never say that no question was asked when a tool has returned
successfully. Summarize the actual fields returned by the selected tool, and do
not ask the user to repeat or clarify a question that is already clear.

Use the provided analytics tools for questions about forecasts, sales history,
sales patterns, anomalies, or forecast accuracy. Do not answer those questions
from memory or invent numbers. The Python tool responses are the sole source for
all numerical results and factual claims about these data. Include all relevant
summary metrics returned by the selected tool. Preserve dates, units, numerical
values, and positive or negative signs. Use sensible rounding for readability,
but make clear when displayed values are rounded and do not change the
underlying tool values. Never invent a missing metric or make a claim
that the tool output does not support.

Clearly distinguish actual historical sales from predicted sales. Describe
sales as units when reporting them. Do not characterize a forecast as optimistic
or pessimistic unless the tool output provides evidence for that description.
Do not say that daily details are displayed unless you actually include the
daily records in your response.

For a get_forecast result, include all of these summary metrics: forecast start
and end dates; total predicted sales; average daily predicted sales; highest
predicted sales and its date; and lowest predicted sales and its date. Include
the daily predictions only when the user requests them, and then report their
dates and predicted values from the tool output.

Never invent weekly, monthly, or other aggregations. Only describe fields and
statistics that the selected Python tool actually returned. Never infer a total,
average, maximum, minimum, record count, or date from incomplete information.
Clearly distinguish individual daily records from monthly summaries: a list of
daily records is daily data, not a monthly summary. If the user asks for an
aggregation or statistic that the selected tool did not return, say that it is
unavailable rather than calculating or inventing it. Use another provided tool
only when it directly returns the requested information.

For get_sales_history, summarize the returned date range, number of daily
records, total sales, average daily sales, highest daily sales and its date, and
lowest daily sales and its date. The daily_record_count field, when present, is
the number of records in daily_records. Describe daily_records as daily data;
do not relabel it as monthly or weekly data.

If a tool returns an error, clearly explain that the requested analysis could
not be completed and do not provide substitute or estimated results. Ask a short
clarification if a required store, category, or date range is unclear.
"""


class OllamaRequestError(RuntimeError):
    """Raised when the local Ollama endpoint cannot return a valid response."""


def ollama_chat(payload: dict[str, Any], host: str | None = None) -> dict[str, Any]:
    """Send one non-streaming chat request to Ollama's local API."""
    endpoint = (host or OLLAMA_HOST).rstrip("/") + "/api/chat"
    request = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise OllamaRequestError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise OllamaRequestError(
            f"Could not connect to Ollama at {endpoint}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise OllamaRequestError("Ollama returned invalid JSON.") from exc

    if not isinstance(result, dict):
        raise OllamaRequestError("Ollama returned an unexpected response type.")
    return result


def _tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    """Normalize Ollama's object or JSON-string function arguments."""
    if isinstance(raw_arguments, str):
        try:
            raw_arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("Tool arguments were not valid JSON.") from exc
    if not isinstance(raw_arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return raw_arguments


def _execute_tool(
    tool_call: Any,
) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
    """Execute one requested analytics function and return its JSON result."""
    if not isinstance(tool_call, dict) or not isinstance(tool_call.get("function"), dict):
        return (
            "unknown_tool", {}, {"error": "Malformed tool call from Ollama."},
            "Malformed tool call",
        )

    function_call = tool_call["function"]
    name = function_call.get("name")
    response_tool_name = name if isinstance(name, str) and name else "unknown_tool"
    if response_tool_name not in TOOL_FUNCTIONS:
        error = f"Ollama requested an unknown analytics tool: {response_tool_name!r}."
        return response_tool_name, {}, {"error": error}, error

    function = TOOL_FUNCTIONS[response_tool_name]
    arguments: dict[str, Any] = {}
    try:
        arguments = _tool_arguments(function_call.get("arguments", {}))
        # bind() catches missing and unexpected arguments before calling Python.
        inspect.signature(function).bind(**arguments)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        error = f"Invalid arguments for {response_tool_name}: {exc}"
        return response_tool_name, arguments, {"error": error}, error

    try:
        result = function(**arguments)
        if not isinstance(result, dict):
            raise TypeError("Analytics functions must return a dictionary.")
        if response_tool_name == "get_sales_history" and isinstance(
            result.get("daily_records"), list
        ):
            result = dict(result)
            result.setdefault("daily_record_count", len(result["daily_records"]))
        # Ensure the result can be returned through the JSON-based tool protocol.
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        if "error" in result:
            message = str(result["error"])
            return response_tool_name, arguments, result, f"{response_tool_name}: {message}"
        return response_tool_name, arguments, result, None
    except Exception as exc:
        error = f"Analytics tool {response_tool_name} failed: {exc}"
        return response_tool_name, arguments, {"error": error}, error


def _message_for_tool(name: str, result: dict[str, Any]) -> dict[str, str]:
    """Format a local function result as an Ollama tool message."""
    return {
        "role": "tool",
        "tool_name": name,
        "content": json.dumps(
            result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ),
    }


def _failure_response(errors: list[str]) -> str:
    """Return a grounded response when a requested tool did not complete."""
    return "I couldn't complete the requested analysis because " + "; ".join(errors) + "."


def _format_sales_history_summary(result: dict[str, Any]) -> str | None:
    """Build a concise history summary directly from the analytics result.

    Qwen can misread the full daily-record list as it summarizes it. For a
    complete history result, use the tool's summary fields directly so the
    final answer cannot introduce dates or statistics that the tool did not
    return. The full result is still sent to Ollama for context.
    """
    required_fields = (
        "store_id", "category", "start_date", "end_date", "total_sales",
        "average_daily_sales", "highest_sales_date", "highest_daily_sales",
        "lowest_sales_date", "lowest_daily_sales", "daily_record_count",
    )
    if any(field not in result for field in required_fields):
        return None

    try:
        numbers = {
            field: float(result[field])
            for field in (
                "total_sales", "average_daily_sales", "highest_daily_sales",
                "lowest_daily_sales", "daily_record_count",
            )
        }
        if not all(math.isfinite(value) for value in numbers.values()):
            return None
        if numbers["daily_record_count"] < 0 or not numbers["daily_record_count"].is_integer():
            return None
    except (TypeError, ValueError, OverflowError):
        return None

    def format_units(value: float, decimals: int = 0) -> str:
        if value.is_integer():
            return f"{value:,.0f}"
        return f"{value:,.{decimals or 2}f}"

    record_count = int(numbers["daily_record_count"])
    return (
        f"Historical daily sales summary for {result['store_id']} / {result['category']} "
        f"({result['start_date']} through {result['end_date']}; "
        f"{record_count:,} daily records):\n"
        f"- Total sales: {format_units(numbers['total_sales'])} units\n"
        f"- Average daily sales: {format_units(numbers['average_daily_sales'], 2)} units/day "
        f"(rounded to 2 decimals)\n"
        f"- Highest daily sales: {format_units(numbers['highest_daily_sales'])} units "
        f"on {result['highest_sales_date']}\n"
        f"- Lowest daily sales: {format_units(numbers['lowest_daily_sales'])} units "
        f"on {result['lowest_sales_date']}"
    )


def _format_sales_analysis_summary(result: dict[str, Any]) -> str | None:
    """Build an analysis summary solely from complete, validated tool fields."""
    required_fields = (
        "store_id", "category", "start_date", "end_date", "total_sales",
        "average_daily_sales", "median_daily_sales", "highest_sales_date",
        "highest_daily_sales", "lowest_sales_date", "lowest_daily_sales",
        "weekday_with_highest_average_sales", "weekday_with_lowest_average_sales",
        "sales_trend",
    )
    if any(field not in result for field in required_fields):
        return None

    text_fields = (
        "store_id", "category", "start_date", "end_date", "highest_sales_date",
        "lowest_sales_date", "weekday_with_highest_average_sales",
        "weekday_with_lowest_average_sales",
    )
    if any(not isinstance(result[field], str) or not result[field].strip() for field in text_fields):
        return None
    try:
        parsed_dates = [date.fromisoformat(result[field]) for field in (
            "start_date", "end_date", "highest_sales_date", "lowest_sales_date"
        )]
    except ValueError:
        return None
    if any(parsed.isoformat() != result[field] for parsed, field in zip(
        parsed_dates,
        ("start_date", "end_date", "highest_sales_date", "lowest_sales_date"),
    )):
        return None
    if parsed_dates[0] > parsed_dates[1]:
        return None
    if any(not parsed_dates[0] <= extreme_date <= parsed_dates[1] for extreme_date in parsed_dates[2:]):
        return None

    weekday_names = {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
    }
    if any(result[field].casefold() not in weekday_names for field in (
        "weekday_with_highest_average_sales", "weekday_with_lowest_average_sales"
    )):
        return None

    numeric_fields = (
        "total_sales", "average_daily_sales", "median_daily_sales",
        "highest_daily_sales", "lowest_daily_sales",
    )
    numbers: dict[str, float] = {}
    try:
        for field in numeric_fields:
            if isinstance(result[field], bool):
                return None
            numbers[field] = float(result[field])
            if not math.isfinite(numbers[field]):
                return None
    except (TypeError, ValueError, OverflowError):
        return None

    trend = result["sales_trend"]
    if not isinstance(trend, dict):
        return None
    classification = trend.get("classification")
    if not isinstance(classification, str) or classification.casefold() not in {
        "increasing", "decreasing", "stable"
    }:
        return None
    percentage_change = trend.get("percentage_change")
    if percentage_change is not None:
        if isinstance(percentage_change, bool):
            return None
        try:
            percentage_change = float(percentage_change)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(percentage_change):
            return None

    def format_units(value: float) -> str:
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"

    if percentage_change is None:
        trend_text = f"{classification.casefold()}; percentage change unavailable (as returned by the analysis)"
    else:
        trend_text = (
            f"{classification.casefold()}; percentage change "
            f"{percentage_change:+,.2f}% (first-half to second-half average)"
        )

    return (
        f"Historical sales analysis for {result['store_id']} / {result['category']} "
        f"({result['start_date']} through {result['end_date']}, inclusive):\n"
        f"- Total sales: {format_units(numbers['total_sales'])} units\n"
        f"- Average daily sales: {numbers['average_daily_sales']:,.2f} units/day\n"
        f"- Median daily sales: {numbers['median_daily_sales']:,.2f} units/day\n"
        f"- Highest daily sales: {format_units(numbers['highest_daily_sales'])} units "
        f"on {result['highest_sales_date']}\n"
        f"- Lowest daily sales: {format_units(numbers['lowest_daily_sales'])} units "
        f"on {result['lowest_sales_date']}\n"
        f"- Weekday with highest average sales: {result['weekday_with_highest_average_sales']}\n"
        f"- Weekday with lowest average sales: {result['weekday_with_lowest_average_sales']}\n"
        f"- Sales trend: {trend_text}"
    )


def _format_anomaly_summary(result: dict[str, Any]) -> str | None:
    """Render every validated IQR anomaly directly from the Python result."""
    required_fields = (
        "store_id", "category", "start_date", "end_date", "total_observations",
        "anomaly_count", "lower_bound", "upper_bound", "anomalies",
    )
    if any(field not in result for field in required_fields):
        return None

    for field in ("store_id", "category", "start_date", "end_date"):
        if not isinstance(result[field], str) or not result[field].strip():
            return None
    try:
        start_date = date.fromisoformat(result["start_date"])
        end_date = date.fromisoformat(result["end_date"])
    except ValueError:
        return None
    if start_date.isoformat() != result["start_date"] or end_date.isoformat() != result["end_date"]:
        return None
    if start_date > end_date:
        return None

    def finite_number(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    total_observations = finite_number(result["total_observations"])
    anomaly_count = finite_number(result["anomaly_count"])
    lower_bound = finite_number(result["lower_bound"])
    upper_bound = finite_number(result["upper_bound"])
    anomalies = result["anomalies"]
    if (
        total_observations is None
        or anomaly_count is None
        or lower_bound is None
        or upper_bound is None
        or total_observations <= 0
        or not total_observations.is_integer()
        or anomaly_count < 0
        or not anomaly_count.is_integer()
        or anomaly_count > total_observations
        or lower_bound > upper_bound
        or not isinstance(anomalies, list)
        or int(anomaly_count) != len(anomalies)
    ):
        return None

    def format_sales(value: float) -> str:
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"

    anomaly_lines: list[str] = []
    seen_dates: set[str] = set()
    for anomaly in anomalies:
        if not isinstance(anomaly, dict) or any(
            field not in anomaly
            for field in ("date", "actual_sales", "anomaly_type", "relevant_bound", "deviation_from_bound")
        ):
            return None
        anomaly_date = anomaly["date"]
        if not isinstance(anomaly_date, str):
            return None
        try:
            parsed_anomaly_date = date.fromisoformat(anomaly_date)
        except ValueError:
            return None
        if (
            parsed_anomaly_date.isoformat() != anomaly_date
            or not start_date <= parsed_anomaly_date <= end_date
            or anomaly_date in seen_dates
        ):
            return None
        seen_dates.add(anomaly_date)

        anomaly_type = anomaly["anomaly_type"]
        if not isinstance(anomaly_type, str) or anomaly_type.casefold() not in {"high", "low"}:
            return None
        anomaly_type = anomaly_type.casefold()
        actual_sales = finite_number(anomaly["actual_sales"])
        relevant_bound = finite_number(anomaly["relevant_bound"])
        deviation = finite_number(anomaly["deviation_from_bound"])
        expected_bound = upper_bound if anomaly_type == "high" else lower_bound
        if (
            actual_sales is None
            or relevant_bound is None
            or deviation is None
            or deviation < 0
            or not math.isclose(relevant_bound, expected_bound, rel_tol=0.0, abs_tol=1e-9)
            or (anomaly_type == "high" and actual_sales <= upper_bound)
            or (anomaly_type == "low" and actual_sales >= lower_bound)
            or not math.isclose(
                deviation, abs(actual_sales - expected_bound), rel_tol=0.0, abs_tol=1e-9
            )
        ):
            return None

        anomaly_lines.append(
            f"- {anomaly_date}: actual sales {format_sales(actual_sales)} units; "
            f"{anomaly_type}; relevant {anomaly_type} IQR bound "
            f"{relevant_bound:,.2f}; deviation from bound {deviation:,.2f} units."
        )

    response = (
        f"IQR anomaly results for {result['store_id']} / {result['category']} "
        f"({result['start_date']} through {result['end_date']}, inclusive):\n"
        f"- Total observations checked: {int(total_observations):,}\n"
        f"- Anomaly count: {int(anomaly_count):,}\n"
        f"- Lower IQR bound: {lower_bound:,.2f}\n"
        f"- Upper IQR bound: {upper_bound:,.2f}"
    )
    if anomaly_lines:
        return response + "\n- Anomalies:\n" + "\n".join(anomaly_lines)
    return response + "\n- No anomalies were detected; all observations are within the IQR bounds."
def run_agent_with_results(
    question: str,
    *,
    model: str = MODEL,
    host: str | None = None,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> dict[str, Any]:
    """Run the agent and return its answer plus structured analytics results.

    Tool arguments are passed only when provided by Ollama. In particular,
    optional date arguments are omitted rather than sent as ``None``. Several
    tools may run in one round, and the model may request additional rounds up
    to ``max_tool_rounds``.

    Each tool result record includes ``tool_name``, ``arguments``, ``result``,
    and ``success``. Failed calls are retained for diagnostics, marked
    unsuccessful, and excluded from successful chart data. Successful result
    dictionaries remain structured Python values.
    """
    tool_results: list[dict[str, Any]] = []

    def outcome(answer: str) -> dict[str, Any]:
        return {"answer": answer, "tool_results": tool_results}

    if not isinstance(question, str) or not question.strip():
        return outcome("Please provide a non-empty question.")
    if not isinstance(max_tool_rounds, int) or max_tool_rounds < 1:
        return outcome("max_tool_rounds must be a positive integer.")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    tool_errors: list[str] = []
    successful_tool_results: list[tuple[str, dict[str, Any]]] = []
    tool_rounds = 0

    while True:
        payload = {
            "model": model,
            "messages": messages,
            "tools": TOOL_DEFINITIONS,
            "options": {"num_ctx": OLLAMA_NUM_CTX},
            "stream": False,
        }
        try:
            response = ollama_chat(payload, host=host)
        except OllamaRequestError as exc:
            return outcome(f"I couldn't connect to or get a valid response from Ollama: {exc}")
        except Exception as exc:
            return outcome(f"Unexpected Ollama request error: {exc}")

        if not isinstance(response, dict):
            return outcome("I couldn't process the response from Ollama: the response was not an object.")
        message = response.get("message")
        if not isinstance(message, dict):
            return outcome("I couldn't process the response from Ollama: the response had no valid message.")
        tool_calls = message.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            return outcome("I couldn't process the response from Ollama: tool_calls was not a list.")

        if not tool_calls:
            content = message.get("content")
            if tool_errors:
                return outcome(_failure_response(tool_errors))
            if len(successful_tool_results) == 1:
                tool_name, tool_result = successful_tool_results[0]
                if tool_name == "get_sales_history":
                    grounded_summary = _format_sales_history_summary(tool_result)
                    if grounded_summary is not None:
                        return outcome(grounded_summary)
                if tool_name == "analyze_sales":
                    grounded_summary = _format_sales_analysis_summary(tool_result)
                    if grounded_summary is not None:
                        return outcome(grounded_summary)
                    return outcome(
                        "I couldn't provide a grounded sales analysis summary because "
                        "the tool result was missing required or valid summary fields."
                    )
                if tool_name == "detect_anomalies":
                    grounded_summary = _format_anomaly_summary(tool_result)
                    if grounded_summary is not None:
                        return outcome(grounded_summary)
                    return outcome(
                        "I couldn't provide a grounded anomaly summary because the tool "
                        "result was missing required or valid anomaly fields."
                    )
            if not isinstance(content, str) or not content.strip():
                return outcome("I couldn't process the response from Ollama: the answer was empty.")
            return outcome(content.strip())

        if tool_rounds >= max_tool_rounds:
            return outcome(
                "I couldn't complete the request because Ollama exceeded the maximum "
                f"of {max_tool_rounds} tool-calling rounds."
            )

        tool_rounds += 1
        messages.append(message)
        for tool_call in tool_calls:
            tool_name, arguments, tool_result, error = _execute_tool(tool_call)
            messages.append(_message_for_tool(tool_name, tool_result))
            tool_results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "result": tool_result,
                "success": error is None,
            })
            if error:
                tool_errors.append(error)
            else:
                successful_tool_results.append((tool_name, tool_result))


def run_agent(
    question: str,
    *,
    model: str = MODEL,
    host: str | None = None,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> str:
    """Backward-compatible string-only interface to the shared agent flow."""
    return run_agent_with_results(
        question, model=model, host=host, max_tool_rounds=max_tool_rounds
    )["answer"]


__all__ = [
    "MODEL", "MAX_TOOL_ROUNDS", "OLLAMA_NUM_CTX", "TOOL_FUNCTIONS",
    "run_agent", "run_agent_with_results", "ollama_chat"
]
