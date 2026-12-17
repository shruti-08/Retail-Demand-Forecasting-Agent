"""Validate Ollama tool schemas against the implemented analytics functions."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.tool_definitions import TOOL_DEFINITIONS
from src.tools.anomaly_detection import detect_anomalies
from src.tools.forecast import get_forecast
from src.tools.forecast_evaluation import evaluate_forecast
from src.tools.sales_analysis import analyze_sales
from src.tools.sales_history import get_sales_history


IMPLEMENTED_FUNCTIONS = {
    function.__name__: function
    for function in [
        get_forecast,
        get_sales_history,
        analyze_sales,
        detect_anomalies,
        evaluate_forecast,
    ]
}


def main() -> None:
    expected_names = set(IMPLEMENTED_FUNCTIONS)
    tool_names = [tool.get("function", {}).get("name") for tool in TOOL_DEFINITIONS]
    assert len(TOOL_DEFINITIONS) == 5, f"Expected 5 tools, found {len(TOOL_DEFINITIONS)}"
    assert len(set(tool_names)) == len(tool_names), "Tool names must be unique."
    assert set(tool_names) == expected_names, (tool_names, expected_names)

    descriptions = {
        tool["function"]["name"]: tool["function"]["description"].lower()
        for tool in TOOL_DEFINITIONS
    }
    assert "do not use this tool to compare predictions with actual sales" in descriptions["get_forecast"]
    assert "use evaluate_forecast" in descriptions["get_forecast"]
    assert "compare forecast predictions with actuals" in descriptions["evaluate_forecast"]
    assert "mae, rmse, wape" in descriptions["evaluate_forecast"]
    assert "use get_forecast for those" in descriptions["evaluate_forecast"]
    print("PASS get_forecast and evaluate_forecast descriptions clearly distinguish retrieval from scoring.")

    for tool in TOOL_DEFINITIONS:
        assert tool.get("type") == "function"
        function_schema = tool.get("function", {})
        name = function_schema.get("name")
        assert name in IMPLEMENTED_FUNCTIONS
        assert function_schema.get("description", "").strip(), f"{name} has no description."

        parameters = function_schema.get("parameters", {})
        assert parameters.get("type") == "object", f"{name} parameters must be an object."
        properties = parameters.get("properties")
        assert isinstance(properties, dict), f"{name} has no parameter properties schema."
        required = parameters.get("required", [])
        assert isinstance(required, list), f"{name} required parameters must be a list."

        signature = inspect.signature(IMPLEMENTED_FUNCTIONS[name])
        expected_required = {
            parameter_name
            for parameter_name, parameter in signature.parameters.items()
            if parameter.default is inspect.Parameter.empty
        }
        expected_optional = set(signature.parameters) - expected_required
        schema_parameters = set(properties)
        assert schema_parameters == set(signature.parameters), (
            f"{name} schema parameters {schema_parameters} differ from function parameters "
            f"{set(signature.parameters)}"
        )
        assert set(required) == expected_required, (
            f"{name} required parameters {set(required)} differ from {expected_required}"
        )
        assert schema_parameters - set(required) == expected_optional, (
            f"{name} optional parameters do not match the Python signature"
        )
        assert all(
            isinstance(properties[param], dict) and properties[param].get("type") == "string"
            for param in properties
        ), f"{name} schema parameters must use JSON string types."
        print(f"PASS {name}: required={sorted(expected_required)}, optional={sorted(expected_optional)}")

    print("All five Ollama tool definitions are valid and match their Python functions.")


if __name__ == "__main__":
    main()
