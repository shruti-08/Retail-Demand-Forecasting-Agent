"""Mocked orchestration tests for the Ollama retail analytics agent."""

from __future__ import annotations

import sys
import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.agent.agent as agent
from src.agent.tool_definitions import TOOL_DEFINITIONS
from src.tools.anomaly_detection import detect_anomalies
from src.tools.forecast import get_forecast
from src.tools.forecast_evaluation import evaluate_forecast
from src.tools.sales_analysis import analyze_sales
from src.tools.sales_history import get_sales_history


def tool_response(*calls: tuple[str, dict]) -> dict:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"call_{index}", "function": {"name": name, "arguments": arguments}}
                for index, (name, arguments) in enumerate(calls)
            ],
        }
    }


def final_response(content: str) -> dict:
    return {"message": {"role": "assistant", "content": content}}


def sample_sales_analysis_result() -> dict:
    """Return a complete synthetic sales-analysis result for orchestration tests."""
    return {
        "store_id": "NV_2",
        "category": "HOBBIES",
        "start_date": "2015-01-01",
        "end_date": "2015-01-14",
        "total_sales": 1200.0,
        "average_daily_sales": 85.71428571428571,
        "median_daily_sales": 82.5,
        "highest_sales_date": "2015-01-10",
        "highest_daily_sales": 150.0,
        "lowest_sales_date": "2015-01-04",
        "lowest_daily_sales": 20.0,
        "weekday_with_highest_average_sales": "Saturday",
        "weekday_with_lowest_average_sales": "Sunday",
        "sales_trend": {
            "classification": "increasing",
            "percentage_change": 12.3456,
            "first_half_average_daily_sales": 80.0,
            "second_half_average_daily_sales": 89.87648,
            "method": "Compare mean daily sales in the first and second halves of the selected dates.",
        },
        "monthly_sales": [{"month": "2015-01", "total_sales": 1200.0}],
    }


def sample_anomaly_result(anomaly_count: int = 15) -> dict:
    """Return complete synthetic IQR output with a generated anomaly list."""
    anomalies = []
    for index in range(anomaly_count):
        anomaly_type = "high" if index % 2 == 0 else "low"
        bound = 100.0 if anomaly_type == "high" else 10.0
        actual_sales = 110.0 + index if anomaly_type == "high" else 0.0
        anomalies.append({
            "date": (date(2020, 1, 1) + timedelta(days=index)).isoformat(),
            "actual_sales": actual_sales,
            "anomaly_type": anomaly_type,
            "relevant_bound": bound,
            "deviation_from_bound": abs(actual_sales - bound),
        })
    return {
        "store_id": "NV_2",
        "category": "HOBBIES",
        "start_date": "2020-01-01",
        "end_date": "2020-01-31",
        "method": "IQR",
        "q1": 30.0,
        "q3": 70.0,
        "iqr": 40.0,
        "lower_bound": 10.0,
        "upper_bound": 100.0,
        "total_observations": 31,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": anomaly_count / 31 * 100,
        "anomalies": anomalies,
        "message": "Synthetic test result.",
    }


class AgentOrchestrationTests(unittest.TestCase):
    def assert_tool_round(
        self, tool_name: str, arguments: dict, question: str, result: dict
    ) -> None:
        function = Mock(return_value=result)
        function.__name__ = tool_name
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {tool_name: function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[tool_response((tool_name, arguments)), final_response("Tool result: 42.")],
            ) as ollama,
        ):
            answer = agent.run_agent(question)

        self.assertEqual(answer, "Tool result: 42.")
        function.assert_called_once_with(**arguments)
        self.assertEqual(ollama.call_count, 2)
        self.assertEqual(ollama.call_args_list[0].args[0]["model"], "qwen2.5:3b")
        self.assertEqual(ollama.call_args_list[0].args[0]["tools"], TOOL_DEFINITIONS)
        self.assertEqual(
            ollama.call_args_list[0].args[0]["options"],
            {"num_ctx": agent.OLLAMA_NUM_CTX},
        )
        self.assertEqual(
            ollama.call_args_list[0].args[0]["messages"][0],
            {"role": "system", "content": agent.SYSTEM_PROMPT},
        )
        tool_messages = [
            message
            for message in ollama.call_args_list[1].args[0]["messages"]
            if message.get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["tool_name"], tool_name)
        self.assertEqual(json.loads(tool_messages[0]["content"]), result)

    def test_analytics_tool_mapping_matches_implementations(self) -> None:
        self.assertIs(agent.TOOL_FUNCTIONS["get_forecast"], get_forecast)
        self.assertIs(agent.TOOL_FUNCTIONS["get_sales_history"], get_sales_history)
        self.assertIs(agent.TOOL_FUNCTIONS["analyze_sales"], analyze_sales)
        self.assertIs(agent.TOOL_FUNCTIONS["detect_anomalies"], detect_anomalies)
        self.assertIs(agent.TOOL_FUNCTIONS["evaluate_forecast"], evaluate_forecast)

    def test_system_prompt_requires_complete_grounded_forecast_summaries(self) -> None:
        prompt = " ".join(agent.SYSTEM_PROMPT.lower().split())
        required_instructions = [
            "include all relevant summary metrics",
            "preserve dates, units, numerical values, and positive or negative signs",
            "never invent a missing metric",
            "clearly distinguish actual historical sales from predicted sales",
            "optimistic",
            "sensible",
            "do not say that daily details are displayed unless",
            "forecast start and end dates",
            "total predicted sales",
            "average daily predicted sales",
            "highest predicted sales and its date",
            "lowest predicted sales and its date",
            "include the daily predictions only when the user requests them",
            "never invent weekly, monthly, or other aggregations",
            "only describe fields and statistics that the selected python tool actually returned",
            "never infer a total, average, maximum, minimum, record count, or date from incomplete information",
            "a list of daily records is daily data, not a monthly summary",
            "say that it is unavailable rather than calculating or inventing it",
            "always answer the original user question directly after receiving a successful tool result",
            "never say that no question was asked when a tool has returned successfully",
            "do not ask the user to repeat or clarify a question that is already clear",
            "for get_sales_history, summarize the returned date range, number of daily records",
            "total sales, average daily sales, highest daily sales and its date",
            "lowest daily sales and its date",
        ]
        for instruction in required_instructions:
            with self.subTest(instruction=instruction):
                self.assertIn(instruction, prompt)

    def test_history_question_call_and_complete_result_are_preserved_in_second_request(self) -> None:
        history_result = {
            "store_id": "CA_2",
            "category": "HOUSEHOLD",
            "start_date": "2012-01-01",
            "end_date": "2012-01-02",
            "total_sales": 1234.0,
            "average_daily_sales": 617.0,
            "highest_sales_date": "2012-01-02",
            "highest_daily_sales": 700.0,
            "lowest_sales_date": "2012-01-01",
            "lowest_daily_sales": 534.0,
            "daily_records": [
                {"date": "2012-01-01", "sales": 534.0},
                {"date": "2012-01-02", "sales": 700.0},
            ],
        }
        function = Mock(return_value=history_result)
        function.__name__ = "get_sales_history"
        original_question = "Show me the historical daily sales summary for CA_1 in FOODS."
        assistant_tool_call = tool_response((
            "get_sales_history",
            {"store_id": "CA_1", "category": "FOODS"},
        ))["message"]
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_sales_history": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    {"message": assistant_tool_call},
                    final_response("The daily history is available from the tool result."),
                ],
            ) as ollama,
        ):
            agent.run_agent(original_question)

        sent_messages = ollama.call_args_list[1].args[0]["messages"]
        self.assertEqual(
            ollama.call_args_list[1].args[0]["options"],
            {"num_ctx": agent.OLLAMA_NUM_CTX},
        )
        self.assertEqual(sent_messages[1], {"role": "user", "content": original_question})
        self.assertEqual(sent_messages[2], assistant_tool_call)
        history_tool_messages = [
            message for message in sent_messages
            if message.get("role") == "tool" and message.get("tool_name") == "get_sales_history"
        ]
        self.assertEqual(len(history_tool_messages), 1)
        returned_result = json.loads(history_tool_messages[0]["content"])
        for field, value in history_result.items():
            self.assertEqual(returned_result[field], value)
        self.assertEqual(returned_result["daily_record_count"], len(history_result["daily_records"]))

    def test_history_answer_uses_tool_summary_instead_of_model_inventions(self) -> None:
        history_result = {
            "store_id": "CA_1",
            "category": "FOODS",
            "start_date": "2011-01-29",
            "end_date": "2016-05-22",
            "total_sales": 5471661.0,
            "average_daily_sales": 2818.9907264296753,
            "highest_sales_date": "2013-08-25",
            "highest_daily_sales": 5016.0,
            "lowest_sales_date": "2011-12-25",
            "lowest_daily_sales": 0.0,
            "daily_record_count": 1941,
            "daily_records": [{"date": "2011-01-29", "sales": 3000.0}],
        }
        function = Mock(return_value=history_result)
        function.__name__ = "get_sales_history"
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_sales_history": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("get_sales_history", {"store_id": "CA_1", "category": "FOODS"})),
                    final_response(
                        "No question was asked. The data starts in 2014 and peaks at 5717."
                    ),
                ],
            ) as ollama,
        ):
            answer = agent.run_agent(
                "Show me the historical daily sales summary for CA_1 in FOODS."
            )

        self.assertEqual(ollama.call_count, 2)
        self.assertIn("2011-01-29 through 2016-05-22", answer)
        self.assertIn("1,941 daily records", answer)
        self.assertIn("5,471,661 units", answer)
        self.assertIn("2,818.99 units/day", answer)
        self.assertIn("5,016 units on 2013-08-25", answer)
        self.assertIn("0 units on 2011-12-25", answer)
        self.assertNotIn("2014", answer)
        self.assertNotIn("5717", answer)
        self.assertNotIn("No question was asked", answer)

    def test_forecast_question(self) -> None:
        self.assert_tool_round(
            "get_forecast", {"store_id": "CA_1", "category": "FOODS"},
            "Forecast CA_1 FOODS.", {"total_predicted_sales": 1000.0},
        )

    def test_historical_sales_question_omits_absent_optional_dates(self) -> None:
        self.assert_tool_round(
            "get_sales_history", {"store_id": "CA_1", "category": "FOODS"},
            "Show CA_1 FOODS history.", {"total_sales": 900.0},
        )

    def test_sales_analysis_question_with_dates(self) -> None:
        result = sample_sales_analysis_result()
        result.update({"store_id": "TX_1", "category": "HOUSEHOLD"})
        function = Mock(return_value=result)
        function.__name__ = "analyze_sales"
        arguments = {
            "store_id": "TX_1", "category": "HOUSEHOLD",
            "start_date": "2016-01-01", "end_date": "2016-01-31",
        }
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"analyze_sales": function}),
            patch.object(
                agent, "ollama_chat",
                side_effect=[
                    tool_response(("analyze_sales", arguments)),
                    final_response("A fabricated monthly summary."),
                ],
            ),
        ):
            answer = agent.run_agent("Analyze January sales for TX_1 household.")

        function.assert_called_once_with(**arguments)
        self.assertIn("TX_1 / HOUSEHOLD", answer)
        self.assertIn("2015-01-01 through 2015-01-14", answer)

    def test_complete_sales_analysis_response_is_deterministic_and_grounded(self) -> None:
        result = sample_sales_analysis_result()
        function = Mock(return_value=result)
        function.__name__ = "analyze_sales"
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"analyze_sales": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("analyze_sales", {"store_id": "NV_2", "category": "HOBBIES"})),
                    final_response(
                        "Monthly sales were 99,999, with 4 anomalies and a decreasing trend."
                    ),
                ],
            ) as ollama,
        ):
            answer = agent.run_agent("Analyze historical sales performance.")

        self.assertEqual(ollama.call_count, 2)
        expected_fragments = (
            "2015-01-01 through 2015-01-14, inclusive",
            "Total sales: 1,200 units",
            "Average daily sales: 85.71 units/day",
            "Median daily sales: 82.50 units/day",
            "Highest daily sales: 150 units on 2015-01-10",
            "Lowest daily sales: 20 units on 2015-01-04",
            "Weekday with highest average sales: Saturday",
            "Weekday with lowest average sales: Sunday",
            "Sales trend: increasing; percentage change +12.35%",
        )
        for fragment in expected_fragments:
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, answer)
        self.assertNotIn("Monthly sales", answer)
        self.assertNotIn("anomal", answer.lower())
        self.assertNotIn("99,999", answer)

    def test_incomplete_or_invalid_sales_analysis_result_is_not_summarized_by_model(self) -> None:
        cases = {
            "missing median": lambda result: result.pop("median_daily_sales"),
            "invalid average": lambda result: result.__setitem__("average_daily_sales", "unknown"),
            "invalid date": lambda result: result.__setitem__("start_date", "not-a-date"),
            "extreme date outside range": lambda result: result.__setitem__("highest_sales_date", "2016-01-01"),
            "invalid trend": lambda result: result["sales_trend"].__setitem__("classification", "volatile"),
            "invalid percentage": lambda result: result["sales_trend"].__setitem__("percentage_change", "unknown"),
        }
        for case_name, mutate in cases.items():
            with self.subTest(case=case_name):
                result = sample_sales_analysis_result()
                mutate(result)
                function = Mock(return_value=result)
                function.__name__ = "analyze_sales"
                with (
                    patch.dict(agent.TOOL_FUNCTIONS, {"analyze_sales": function}),
                    patch.object(
                        agent,
                        "ollama_chat",
                        side_effect=[
                            tool_response(("analyze_sales", {"store_id": "NV_2", "category": "HOBBIES"})),
                            final_response("The result has 8 anomalies and 24,000 monthly sales."),
                        ],
                    ),
                ):
                    answer = agent.run_agent("Analyze sales performance.")

                self.assertIn("missing required or valid summary fields", answer)
                self.assertNotIn("8 anomalies", answer)
                self.assertNotIn("24,000", answer)

    def test_anomaly_detection_question(self) -> None:
        result = sample_anomaly_result()
        function = Mock(return_value=result)
        function.__name__ = "detect_anomalies"
        arguments = {"store_id": "NV_2", "category": "HOBBIES"}
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"detect_anomalies": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("detect_anomalies", arguments)),
                    final_response("Detected 12 anomalies; three entries are omitted."),
                ],
            ) as ollama,
        ):
            answer = agent.run_agent("Detect unusual sales patterns for NV_2 in HOBBIES.")

        function.assert_called_once_with(**arguments)
        self.assertEqual(ollama.call_count, 2)
        self.assertIn("NV_2 / HOBBIES", answer)
        self.assertIn("Anomaly count: 15", answer)
        self.assertIn("2020-01-15", answer)
        self.assertNotIn("omitted", answer)

    def test_deterministic_anomaly_response_includes_every_returned_record(self) -> None:
        result = sample_anomaly_result()
        function = Mock(return_value=result)
        function.__name__ = "detect_anomalies"
        arguments = {"store_id": "NV_2", "category": "HOBBIES"}
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"detect_anomalies": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("detect_anomalies", arguments)),
                    final_response("No anomalies were detected."),
                ],
            ) as ollama,
        ):
            answer = agent.run_agent("Detect unusual sales patterns.")

        self.assertEqual(ollama.call_count, 2)
        self.assertIn("2020-01-01 through 2020-01-31, inclusive", answer)
        self.assertIn("Total observations checked: 31", answer)
        self.assertIn("Anomaly count: 15", answer)
        self.assertIn("Lower IQR bound: 10.00", answer)
        self.assertIn("Upper IQR bound: 100.00", answer)
        for anomaly in result["anomalies"]:
            expected_line = (
                f"{anomaly['date']}: actual sales {anomaly['actual_sales']:.0f} units; "
                f"{anomaly['anomaly_type']}; relevant {anomaly['anomaly_type']} IQR bound "
                f"{anomaly['relevant_bound']:.2f}; deviation from bound "
                f"{anomaly['deviation_from_bound']:.2f} units."
            )
            with self.subTest(date=anomaly["date"]):
                self.assertIn(expected_line, answer)
        self.assertEqual(answer.count("\n- 2020-"), 15)
        self.assertNotIn("...", answer)
        self.assertNotIn("No anomalies were detected", answer)

    def test_deterministic_anomaly_response_handles_no_anomalies(self) -> None:
        result = sample_anomaly_result(anomaly_count=0)
        function = Mock(return_value=result)
        function.__name__ = "detect_anomalies"
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"detect_anomalies": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("detect_anomalies", {"store_id": "NV_2", "category": "HOBBIES"})),
                    final_response("I found two unusual days."),
                ],
            ),
        ):
            answer = agent.run_agent("Detect unusual sales patterns.")

        self.assertIn("Anomaly count: 0", answer)
        self.assertIn("No anomalies were detected", answer)
        self.assertNotIn("two unusual", answer)
        self.assertNotIn("\n- 2020-", answer)

    def test_missing_or_invalid_anomaly_fields_do_not_use_model_summary(self) -> None:
        cases = {
            "missing upper bound": lambda result: result.pop("upper_bound"),
            "missing anomaly list": lambda result: result.pop("anomalies"),
            "count does not match list": lambda result: result.__setitem__("anomaly_count", 14),
            "invalid date": lambda result: result["anomalies"][0].__setitem__("date", "bad-date"),
            "invalid classification": lambda result: result["anomalies"][0].__setitem__("anomaly_type", "medium"),
            "wrong relevant bound": lambda result: result["anomalies"][0].__setitem__("relevant_bound", -1),
            "invalid deviation": lambda result: result["anomalies"][0].__setitem__("deviation_from_bound", "unknown"),
        }
        for case_name, mutate in cases.items():
            with self.subTest(case=case_name):
                result = sample_anomaly_result()
                mutate(result)
                function = Mock(return_value=result)
                function.__name__ = "detect_anomalies"
                with (
                    patch.dict(agent.TOOL_FUNCTIONS, {"detect_anomalies": function}),
                    patch.object(
                        agent,
                        "ollama_chat",
                        side_effect=[
                            tool_response(("detect_anomalies", {"store_id": "NV_2", "category": "HOBBIES"})),
                            final_response("There are 99 anomalies that end with omitted entries."),
                        ],
                    ),
                ):
                    answer = agent.run_agent("Detect unusual sales patterns.")

                self.assertIn("missing required or valid anomaly fields", answer)
                self.assertNotIn("99 anomalies", answer)
                self.assertNotIn("omitted entries", answer)

    def test_forecast_evaluation_question(self) -> None:
        self.assert_tool_round(
            "evaluate_forecast", {"store_id": "CA_1", "category": "FOODS"},
            "Evaluate the CA_1 foods forecast.", {"wape_pct": 8.2},
        )

    def test_multiple_tool_calls_in_one_round(self) -> None:
        history = Mock(return_value={"total_sales": 20})
        analysis = Mock(return_value={"sales_trend": {"classification": "stable"}})
        calls = tool_response(
            ("get_sales_history", {"store_id": "CA_1", "category": "FOODS"}),
            ("analyze_sales", {"store_id": "CA_1", "category": "FOODS"}),
        )
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_sales_history": history, "analyze_sales": analysis}),
            patch.object(agent, "ollama_chat", side_effect=[calls, final_response("Sales are stable.")]),
        ):
            answer = agent.run_agent("Compare history and trend for CA_1 foods.")
        self.assertEqual(answer, "Sales are stable.")
        history.assert_called_once_with(store_id="CA_1", category="FOODS")
        analysis.assert_called_once_with(store_id="CA_1", category="FOODS")

    def test_structured_result_preserves_tool_name_arguments_and_result(self) -> None:
        arguments = {"store_id": "CA_1", "category": "FOODS"}
        result = {"total_sales": 123.5, "daily_records": [{"date": "2020-01-01", "sales": 123.5}]}
        function = Mock(return_value=result)
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_forecast": function}),
            patch.object(
                agent, "ollama_chat",
                side_effect=[
                    tool_response(("get_forecast", arguments)),
                    final_response("Forecast summary."),
                ],
            ),
        ):
            outcome = agent.run_agent_with_results("Forecast sales.")

        self.assertEqual(outcome["answer"], "Forecast summary.")
        self.assertEqual(
            outcome["tool_results"],
            [{
                "tool_name": "get_forecast",
                "arguments": arguments,
                "result": result,
                "success": True,
            }],
        )
        self.assertIsInstance(outcome["tool_results"][0]["result"], dict)

    def test_structured_results_preserve_multiple_tool_call_associations(self) -> None:
        history_args = {"store_id": "CA_1", "category": "FOODS"}
        analysis_args = {"store_id": "TX_2", "category": "HOUSEHOLD"}
        history_result = {"total_sales": 21.0}
        analysis_result = {"sales_trend": {"classification": "stable"}}
        history = Mock(return_value=history_result)
        analysis = Mock(return_value=analysis_result)
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {
                "get_sales_history": history,
                "analyze_sales": analysis,
            }),
            patch.object(
                agent, "ollama_chat",
                side_effect=[
                    tool_response(
                        ("get_sales_history", history_args),
                        ("analyze_sales", analysis_args),
                    ),
                    final_response("Combined summary."),
                ],
            ),
        ):
            outcome = agent.run_agent_with_results("Compare sales and trend.")

        self.assertEqual(outcome["answer"], "Combined summary.")
        self.assertEqual(
            outcome["tool_results"],
            [
                {"tool_name": "get_sales_history", "arguments": history_args,
                 "result": history_result, "success": True},
                {"tool_name": "analyze_sales", "arguments": analysis_args,
                 "result": analysis_result, "success": True},
            ],
        )

    def test_failed_tool_is_explicitly_marked_and_not_successful_data(self) -> None:
        arguments = {"store_id": "CA_1", "category": "FOODS"}
        function = Mock(side_effect=ValueError("source unavailable"))
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_forecast": function}),
            patch.object(
                agent, "ollama_chat",
                side_effect=[
                    tool_response(("get_forecast", arguments)),
                    final_response("Unsupported forecast values."),
                ],
            ),
        ):
            outcome = agent.run_agent_with_results("Forecast sales.")

        self.assertIn("source unavailable", outcome["answer"])
        self.assertEqual(len(outcome["tool_results"]), 1)
        record = outcome["tool_results"][0]
        self.assertEqual(record["tool_name"], "get_forecast")
        self.assertEqual(record["arguments"], arguments)
        self.assertFalse(record["success"])
        self.assertIn("error", record["result"])
        self.assertNotIn("predicted_sales", record["result"])

    def test_run_agent_remains_string_returning_wrapper(self) -> None:
        with patch.object(agent, "run_agent_with_results", return_value={
            "answer": "Plain text answer.", "tool_results": []
        }) as structured:
            answer = agent.run_agent("Any question")
        self.assertEqual(answer, "Plain text answer.")
        self.assertIsInstance(answer, str)
        structured.assert_called_once_with(
            "Any question", model=agent.MODEL, host=None,
            max_tool_rounds=agent.MAX_TOOL_ROUNDS,
        )

    def test_empty_content_tool_call_still_executes_and_requests_final_answer(self) -> None:
        arguments = {"store_id": "CA_1", "category": "FOODS"}
        result = {"total_predicted_sales": 25.0}
        function = Mock(return_value=result)
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_forecast": function}),
            patch.object(
                agent, "ollama_chat",
                side_effect=[
                    tool_response(("get_forecast", arguments)),
                    final_response("Forecast total is 25 units."),
                ],
            ) as ollama,
        ):
            outcome = agent.run_agent_with_results("Forecast sales.")

        self.assertEqual(outcome["answer"], "Forecast total is 25 units.")
        self.assertEqual(ollama.call_count, 2)
        function.assert_called_once_with(**arguments)
        follow_up_messages = ollama.call_args_list[1].args[0]["messages"]
        self.assertTrue(any(message.get("role") == "tool" for message in follow_up_messages))
        self.assertEqual(outcome["tool_results"][0]["result"], result)
        self.assertTrue(outcome["tool_results"][0]["success"])

    def test_empty_ollama_response_without_tool_calls_is_reported_as_error(self) -> None:
        with patch.object(
            agent, "ollama_chat", return_value=final_response("")
        ) as ollama:
            outcome = agent.run_agent_with_results("Show sales history.")

        self.assertIn("the answer was empty", outcome["answer"])
        self.assertEqual(outcome["tool_results"], [])
        ollama.assert_called_once()

    def test_empty_final_content_uses_successful_history_result(self) -> None:
        arguments = {"store_id": "NV_2", "category": "HOBBIES"}
        history_result = {
            "store_id": "NV_2",
            "category": "HOBBIES",
            "start_date": "2020-01-01",
            "end_date": "2020-01-02",
            "total_sales": 30.0,
            "average_daily_sales": 15.0,
            "highest_sales_date": "2020-01-02",
            "highest_daily_sales": 20.0,
            "lowest_sales_date": "2020-01-01",
            "lowest_daily_sales": 10.0,
            "daily_records": [
                {"date": "2020-01-01", "sales": 10.0},
                {"date": "2020-01-02", "sales": 20.0},
            ],
        }
        function = Mock(return_value=history_result)
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_sales_history": function}),
            patch.object(
                agent, "ollama_chat",
                side_effect=[
                    tool_response(("get_sales_history", arguments)),
                    final_response(""),
                ],
            ),
        ):
            outcome = agent.run_agent_with_results("Show historical sales.")

        self.assertIn("Historical daily sales summary", outcome["answer"])
        self.assertIn("2020-01-01 through 2020-01-02", outcome["answer"])
        self.assertIn("Total sales: 30", outcome["answer"])
        self.assertNotIn("answer was empty", outcome["answer"])
        self.assertTrue(outcome["tool_results"][0]["success"])
        self.assertEqual(outcome["tool_results"][0]["result"]["total_sales"], 30.0)

    def test_invalid_tool_arguments_are_returned_to_model_and_not_invented(self) -> None:
        with (
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("get_sales_history", {"store_id": "CA_1", "unexpected": 9})),
                    final_response("The total is 999."),
                ],
            ) as ollama,
        ):
            answer = agent.run_agent("Show history.")
        self.assertIn("Invalid arguments", answer)
        self.assertNotIn("999", answer)
        sent_tool = [
            item for item in ollama.call_args_list[1].args[0]["messages"] if item.get("role") == "tool"
        ][0]
        self.assertIn("error", sent_tool["content"])

    def test_tool_execution_errors_return_grounded_failure(self) -> None:
        function = Mock(side_effect=ValueError("source unavailable"))
        function.__name__ = "get_forecast"
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"get_forecast": function}),
            patch.object(
                agent,
                "ollama_chat",
                side_effect=[
                    tool_response(("get_forecast", {"store_id": "CA_1", "category": "FOODS"})),
                    final_response("Predicted sales are 1000."),
                ],
            ),
        ):
            answer = agent.run_agent("Forecast sales.")
        self.assertIn("source unavailable", answer)
        self.assertIn("Analytics tool get_forecast failed", answer)
        self.assertNotIn("Invalid arguments", answer)
        self.assertNotIn("1000", answer)

    def test_unknown_tool_is_reported_without_using_model_numbers(self) -> None:
        with patch.object(
            agent,
            "ollama_chat",
            side_effect=[tool_response(("made_up_tool", {})), final_response("The answer is 123.")],
        ):
            answer = agent.run_agent("Do the analysis.")
        self.assertIn("unknown analytics tool", answer)
        self.assertNotIn("123", answer)

    def test_ollama_connection_and_unexpected_response_errors(self) -> None:
        with patch.object(agent, "ollama_chat", side_effect=agent.OllamaRequestError("offline")):
            answer = agent.run_agent("Forecast sales.")
        self.assertIn("Ollama", answer)
        self.assertIn("offline", answer)

        with patch.object(agent, "ollama_chat", return_value={"unexpected": "shape"}):
            answer = agent.run_agent("Forecast sales.")
        self.assertIn("no valid message", answer)

    def test_tool_round_limit(self) -> None:
        def fake_forecast(store_id: str, category: str) -> dict:
            return {"store_id": store_id, "category": category}

        with patch.object(
            agent,
            "ollama_chat",
            side_effect=[tool_response(("get_forecast", {"store_id": "CA_1", "category": "FOODS"}))] * 2,
        ), patch.dict(agent.TOOL_FUNCTIONS, {"get_forecast": fake_forecast}):
            answer = agent.run_agent("Forecast sales.", max_tool_rounds=1)
        self.assertIn("maximum of 1 tool-calling rounds", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
