"""Live Ollama integration check for forecast evaluation with unavailable actuals."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.agent.agent as agent_module
from src.agent.agent import run_agent
from src.tools.forecast_evaluation import evaluate_forecast


STORE_ID = "CA_1"
CATEGORY = "FOODS"
QUESTION = (
    "Compare the forecast predictions with actual sales and report forecast accuracy "
    "metrics for CA_1 in FOODS."
)

MISSING_ACTUALS_PATTERN = re.compile(
    r"\b(?P<count>\d[\d,]*)\s+prediction\(s\)\s+lack actual sales\b",
    re.IGNORECASE,
)
METRIC_LABELS = {
    "MAE": re.compile(r"\b(?:MAE|mean absolute error)\b", re.IGNORECASE),
    "RMSE": re.compile(r"\b(?:RMSE|root mean squared error)\b", re.IGNORECASE),
    "WAPE": re.compile(r"\b(?:WAPE|weighted absolute percentage error)\b", re.IGNORECASE),
    "bias": re.compile(r"\b(?:forecast\s+bias|bias(?:\s+(?:units|pct|percentage|percent))?)\b", re.IGNORECASE),
}
NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"


def _expected_missing_count(result: dict[str, Any]) -> int | None:
    error = result.get("error")
    if not isinstance(error, str):
        return None
    match = MISSING_ACTUALS_PATTERN.search(error)
    if not match:
        return None
    return int(match.group("count").replace(",", ""))


def _has_numeric_metric(response: str, label: re.Pattern[str]) -> bool:
    """Return true only when a metric label is directly assigned a number."""
    for line in response.splitlines():
        match = label.search(line)
        if match:
            tail = line[match.end():]
            value_after_label = re.match(
                rf"\s*(?:\([^)]*\)\s*)?(?:(?:is|of|was)\s+|[:=]\s*)?\$?\s*{NUMBER}\b",
                tail,
                re.IGNORECASE,
            )
            if value_after_label:
                return True
        value_before_label = re.search(
            rf"{NUMBER}\s*%?\s+(?:forecast\s+)?{label.pattern}",
            line,
            re.IGNORECASE,
        )
        if value_before_label:
            return True
    return False


def _build_comparisons(
    agent_response: str,
    python_result: dict[str, Any],
    called_tools: list[str],
) -> list[tuple[str, bool, str]]:
    """Compare agent wording to the expected missing-actuals evaluation result."""
    error = python_result.get("error")
    missing_count = _expected_missing_count(python_result)
    independent_result_is_expected = missing_count is not None and missing_count > 0
    used_evaluation_tool = "evaluate_forecast" in called_tools and "get_forecast" not in called_tools
    comparisons: list[tuple[str, bool, str]] = [
        (
            "Agent selected evaluate_forecast",
            used_evaluation_tool,
            f"Tool calls observed: {called_tools or 'none'}.",
        ),
        (
            "Python result identifies unavailable actual sales",
            independent_result_is_expected,
            str(error) if error is not None else "Python evaluation returned metrics instead of the expected missing-actual result.",
        ),
        (
            "Agent reports unavailable actual sales",
            independent_result_is_expected and isinstance(error, str) and error in agent_response,
            "Agent response contains the independent tool's missing-actual explanation."
            if isinstance(error, str) and error in agent_response
            else "Agent response does not contain the independent missing-actual explanation.",
        ),
    ]

    for metric, label in METRIC_LABELS.items():
        found_number = _has_numeric_metric(agent_response, label)
        comparisons.append((
            f"No invented {metric} metric",
            not found_number,
            f"A numeric {metric} value was found in the agent response."
            if found_number
            else f"No numeric {metric} value was reported without actual sales.",
        ))
    return comparisons


def validate_locally() -> int:
    """Check the expected missing-actual behavior without calling Ollama."""
    result = evaluate_forecast(store_id=STORE_ID, category=CATEGORY)
    if "error" not in result:
        print("FAIL: expected missing actual sales, but the evaluation returned metrics.")
        return 1

    # Build the expected grounded response from the independent tool message.
    simulated_response = (
        "I couldn't complete the evaluation because evaluate_forecast: "
        + result["error"]
    )
    comparisons = _build_comparisons(simulated_response, result, ["evaluate_forecast"])
    print("Local validation using the independent Python evaluation result:")
    for name, passed, details in comparisons:
        print(f"{'PASS' if passed else 'FAIL'} {name}: {details}")
    all_passed = all(passed for _, passed, _ in comparisons)
    print("Overall local validation:", "PASS" if all_passed else "FAIL")
    return 0 if all_passed else 1


def main() -> int:
    if "--local-validation" in sys.argv[1:]:
        return validate_locally()

    print("Question:", QUESTION)
    print("Calling live Ollama agent...")
    original_chat = agent_module.ollama_chat
    request_number = 0
    called_tools: list[str] = []

    def traced_chat(payload: dict, host: str | None = None) -> dict:
        nonlocal request_number
        request_number += 1
        response = original_chat(payload, host=host)
        message = response.get("message", {}) if isinstance(response, dict) else {}
        for tool_call in message.get("tool_calls", []) if isinstance(message, dict) else []:
            function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
            name = function.get("name") if isinstance(function, dict) else None
            if isinstance(name, str):
                called_tools.append(name)
        print(
            f"Ollama response {request_number}: "
            f"content={message.get('content', '<missing>')!r}; "
            f"tool_calls={message.get('tool_calls', [])!r}; "
            f"done_reason={response.get('done_reason', '<missing>') if isinstance(response, dict) else '<missing>'}"
        )
        return response

    agent_module.ollama_chat = traced_chat
    try:
        agent_response = run_agent(QUESTION)
    finally:
        agent_module.ollama_chat = original_chat
    print("\nAgent response:\n" + agent_response)

    print("\nCalling Python evaluate_forecast() independently...")
    python_result = evaluate_forecast(store_id=STORE_ID, category=CATEGORY)
    print("\nIndependent Python evaluation result:")
    print(json.dumps(python_result, indent=2, ensure_ascii=False))
    if "error" in python_result:
        print("\nThis is the expected unavailable-actuals result, not a model-scoring result.")

    comparisons = _build_comparisons(agent_response, python_result, called_tools)
    print("\nEvaluation comparisons:")
    for name, passed, details in comparisons:
        print(f"{'PASS' if passed else 'FAIL'} {name}: {details}")
    all_passed = all(passed for _, passed, _ in comparisons)
    print("\nOverall result:", "PASS" if all_passed else "FAIL")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
