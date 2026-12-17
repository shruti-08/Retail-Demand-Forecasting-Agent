"""Streamlit chat interface for the Retail Demand Forecasting Agent."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from src.agent.agent import run_agent_with_results


PAGE_TITLE = "Retail Demand Intelligence"
EXAMPLE_QUESTIONS = (
    "What is the 28-day forecast for CA_1 in FOODS?",
    "Analyze sales performance for TX_2 in HOUSEHOLD.",
    "Detect unusual sales patterns for CA_1 in FOODS.",
    "Show historical sales for WI_3 in HOBBIES.",
)
EXAMPLE_ICONS = ("📈", "⌕", "⚠", "▤")


def _inject_styles() -> None:
    """Apply restrained, app-scoped styling to Streamlit components."""
    st.markdown(
        """
        <style>
        :root {
            --rd-navy: #172B4D;
            --rd-teal: #168C83;
            --rd-coral: #F08A72;
            --rd-pale: #EAF2F5;
            --rd-border: #DCE5E9;
            --rd-ink: #263746;
            --rd-muted: #607181;
        }

        .stApp {
            background: #F7FAFB;
            color: var(--rd-ink);
        }
        .stApp header[data-testid="stHeader"] {
            background: transparent;
        }
        .stApp .block-container {
            max-width: 1240px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }

        section[data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid var(--rd-border);
        }
        section[data-testid="stSidebar"] > div {
            padding: 1.4rem 1rem 1.2rem;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.35rem 0 0.9rem;
        }
        .sidebar-brand-mark {
            display: grid;
            width: 2.65rem;
            height: 2.65rem;
            place-items: center;
            flex: 0 0 auto;
            border-radius: 0.8rem;
            background: #E8F5F3;
            color: var(--rd-teal);
            font-size: 1.35rem;
        }
        .sidebar-brand-name {
            color: var(--rd-navy);
            font-size: 1rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .sidebar-brand-subtitle {
            margin-top: 0.16rem;
            color: var(--rd-muted);
            font-size: 0.78rem;
        }
        .sidebar-description {
            margin: 0.1rem 0 1rem;
            color: var(--rd-muted);
            font-size: 0.88rem;
            line-height: 1.58;
        }
        .sidebar-section-label {
            margin: 0.25rem 0 0.7rem;
            color: var(--rd-muted);
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }
        .sidebar-config {
            display: grid;
            gap: 0.5rem;
        }
        .sidebar-config-row {
            padding: 0.7rem 0.8rem;
            border: 1px solid var(--rd-border);
            border-radius: 0.7rem;
            background: #FFFFFF;
        }
        .sidebar-config-label {
            margin-bottom: 0.16rem;
            color: var(--rd-muted);
            font-size: 0.72rem;
        }
        .sidebar-config-value {
            color: var(--rd-navy);
            font-size: 0.9rem;
            font-weight: 650;
        }

        .dashboard-header {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin: 0.15rem 0 1.35rem;
            padding: 1.2rem 1.4rem;
            border: 1px solid var(--rd-border);
            border-left: 4px solid var(--rd-teal);
            border-radius: 1rem;
            background: #FFFFFF;
        }
        .dashboard-header-icon {
            display: grid;
            width: 3rem;
            height: 3rem;
            place-items: center;
            flex: 0 0 auto;
            border-radius: 0.9rem;
            background: var(--rd-pale);
            color: var(--rd-teal);
            font-size: 1.45rem;
        }
        .dashboard-kicker {
            margin-bottom: 0.18rem;
            color: var(--rd-teal);
            font-size: 0.7rem;
            font-weight: 750;
            letter-spacing: 0.11em;
            text-transform: uppercase;
        }
        .dashboard-title {
            margin: 0;
            color: var(--rd-navy);
            font-size: clamp(1.5rem, 2.2vw, 2rem);
            font-weight: 750;
            line-height: 1.2;
        }
        .dashboard-subtitle {
            margin: 0.38rem 0 0;
            color: var(--rd-muted);
            font-size: 0.94rem;
            line-height: 1.55;
        }
        .welcome-section-title {
            margin: 1.35rem 0 0.8rem;
            color: var(--rd-navy);
            font-size: 1rem;
            font-weight: 700;
        }

        div[data-testid="stChatMessage"] {
            margin: 0.7rem 0;
            padding: 1.05rem 1.2rem;
            border: 1px solid var(--rd-border);
            border-radius: 1rem;
            background: #FFFFFF;
        }
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]),
        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
            border-left: 3px solid var(--rd-teal);
            background: #F5FAF9;
        }
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]),
        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            border-left: 3px solid var(--rd-coral);
            background: #F0F5F7;
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
            color: var(--rd-ink);
            font-size: 0.97rem;
            line-height: 1.62;
            overflow-wrap: anywhere;
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            margin: 0.15rem 0 0.8rem;
            color: var(--rd-ink);
            line-height: 1.62;
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
            margin: 0.45rem 0 0.9rem;
            padding-left: 1.45rem;
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
            margin: 0.32rem 0;
            padding-left: 0.12rem;
            color: var(--rd-ink);
            line-height: 1.58;
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li::marker {
            color: var(--rd-teal);
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child,
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul:last-child,
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol:last-child {
            margin-bottom: 0;
        }

        div[class*="st-key-example_"] button {
            min-height: 5.1rem;
            height: auto;
            justify-content: flex-start;
            padding: 0.85rem 0.95rem;
            border: 1px solid var(--rd-border);
            border-radius: 0.85rem;
            background: #FFFFFF;
            color: var(--rd-navy);
            text-align: left;
            white-space: normal;
            line-height: 1.4;
            transition: border-color 120ms ease, background-color 120ms ease;
        }
        div[class*="st-key-example_"] button:hover {
            border-color: #8AC6C0;
            background: #F3FAF9;
            color: var(--rd-navy);
        }
        div[data-testid="stChatInput"] {
            padding-top: 0.45rem;
        }
        div[data-testid="stChatInput"] [data-baseweb="textarea"] {
            border: 1px solid var(--rd-border);
            border-radius: 0.9rem;
            background: #FFFFFF;
            outline: none;
            box-shadow: none;
        }
        div[data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within {
            border-color: var(--rd-teal) !important;
            outline: none !important;
            box-shadow: 0 0 0 1px var(--rd-teal) !important;
        }
        div[data-testid="stChatInput"] textarea:focus {
            border-color: transparent;
            outline: none;
            box-shadow: none;
        }
        section[data-testid="stSidebar"] button {
            border-radius: 0.75rem;
            border-color: var(--rd-border);
            color: var(--rd-navy);
        }
        section[data-testid="stSidebar"] button:hover {
            border-color: var(--rd-teal);
            color: var(--rd-teal);
        }

        @media (max-width: 700px) {
            .stApp .block-container {
                padding: 1rem 0.8rem 2rem;
            }
            .dashboard-header {
                gap: 0.75rem;
                margin-bottom: 1.1rem;
                padding: 1rem;
            }
            .dashboard-header-icon {
                width: 2.55rem;
                height: 2.55rem;
            }
            div[class*="st-key-example_"] button {
                min-height: 4.4rem;
                padding: 0.7rem;
                font-size: 0.86rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _initialize_session() -> None:
    """Create the session values used by the chat interface."""
    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _queue_example(question: str) -> None:
    """Pass a selected example into the normal question submission flow."""
    st.session_state.pending_question = question


def _render_sidebar() -> None:
    """Show project information and the conversation reset control."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-mark">▥</div>
                <div>
                    <div class="sidebar-brand-name">Retail Demand</div>
                    <div class="sidebar-brand-subtitle">Forecasting Agent</div>
                </div>
            </div>
            <div class="sidebar-description">
                Explore store-category demand with forecasts and grounded sales analytics.
            </div>
            <div class="sidebar-section-label">Model configuration</div>
            <div class="sidebar-config">
                <div class="sidebar-config-row">
                    <div class="sidebar-config-label">Assistant</div>
                    <div class="sidebar-config-value">Qwen 2.5 3B</div>
                </div>
                <div class="sidebar-config-row">
                    <div class="sidebar-config-label">Forecasting model</div>
                    <div class="sidebar-config-value">LightGBM</div>
                </div>
                <div class="sidebar-config-row">
                    <div class="sidebar-config-label">Analytics tools</div>
                    <div class="sidebar-config-value">Forecast · History · Analysis · Anomalies · Evaluation</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)
        if st.button("Clear conversation", use_container_width=True, type="secondary"):
            st.session_state.conversation = []
            st.session_state.pending_question = None
            st.rerun()


def _render_welcome() -> None:
    """Show an introductory message and clickable prompts for a new chat."""
    st.chat_message("assistant").markdown(
        "Welcome. I can help you explore **store-level demand**, review historical "
        "sales, identify unusual days, and check forecast accuracy. Ask a question "
        "about a store and category, or choose a prompt below."
    )

    st.markdown('<div class="welcome-section-title">Quick questions</div>', unsafe_allow_html=True)
    first_row = st.columns(2)
    second_row = st.columns(2)
    for index, (column, question, icon) in enumerate(
        zip(first_row + second_row, EXAMPLE_QUESTIONS, EXAMPLE_ICONS)
    ):
        with column:
            st.button(
                f"{icon}  {question}",
                key=f"example_{index}",
                use_container_width=True,
                on_click=_queue_example,
                args=(question,),
            )


def _render_conversation() -> None:
    """Render the stored conversation in Streamlit chat bubbles."""
    for message in st.session_state.conversation:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                tool_results = message.get("tool_results", [])
                if isinstance(tool_results, list):
                    for tool_result in tool_results:
                        _render_forecast_result(tool_result)
                        _render_sales_history_result(tool_result)
                        _render_sales_analysis_result(tool_result)
                        _render_anomaly_result(
                            tool_result, st.session_state.conversation, tool_results
                        )
                        _render_evaluation_result(tool_result)


def _render_forecast_result(tool_record: object) -> None:
    """Render metrics and a chart from a valid structured forecast result."""
    if not isinstance(tool_record, dict):
        return
    if tool_record.get("tool_name") != "get_forecast" or tool_record.get("success") is not True:
        return

    arguments = tool_record.get("arguments")
    result = tool_record.get("result")
    if not isinstance(arguments, dict) or not isinstance(result, dict) or "error" in result:
        return

    store_id = arguments.get("store_id")
    category = arguments.get("category")
    records = result.get("daily_forecasts")
    if not isinstance(store_id, str) or not store_id.strip():
        return
    if not isinstance(category, str) or not category.strip():
        return
    if not isinstance(records, list) or len(records) != 28:
        return

    dates: list[date] = []
    sales: list[float] = []
    for record in records:
        if not isinstance(record, dict):
            return
        raw_date = record.get("date")
        raw_sales = record.get("predicted_sales")
        if not isinstance(raw_date, str) or isinstance(raw_sales, bool):
            return
        try:
            parsed_date = date.fromisoformat(raw_date)
            predicted_sales = float(raw_sales)
        except (TypeError, ValueError, OverflowError):
            return
        if parsed_date.isoformat() != raw_date or not math.isfinite(predicted_sales):
            return
        dates.append(parsed_date)
        sales.append(predicted_sales)

    if any(next_date - current_date != timedelta(days=1)
           for current_date, next_date in zip(dates, dates[1:])):
        return

    summary_fields = (
        "total_predicted_sales", "average_daily_predicted_sales",
        "highest_predicted_sales", "lowest_predicted_sales",
    )
    summary_values: dict[str, float] = {}
    for field in summary_fields:
        raw_value = result.get(field)
        if isinstance(raw_value, bool):
            return
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(value):
            return
        summary_values[field] = value

    start_date = result.get("forecast_start_date")
    end_date = result.get("forecast_end_date")
    highest_date = result.get("highest_predicted_sales_day")
    lowest_date = result.get("lowest_predicted_sales_day")
    if (start_date != dates[0].isoformat() or end_date != dates[-1].isoformat()
            or highest_date not in {item.isoformat() for item in dates}
            or lowest_date not in {item.isoformat() for item in dates}):
        return
    if not math.isclose(summary_values["total_predicted_sales"], sum(sales), rel_tol=1e-9, abs_tol=1e-8):
        return
    if not math.isclose(
        summary_values["average_daily_predicted_sales"],
        sum(sales) / len(sales), rel_tol=1e-9, abs_tol=1e-8,
    ):
        return
    if (not math.isclose(summary_values["highest_predicted_sales"], max(sales), rel_tol=1e-9, abs_tol=1e-8)
            or not math.isclose(summary_values["lowest_predicted_sales"], min(sales), rel_tol=1e-9, abs_tol=1e-8)):
        return

    highest_index = sales.index(max(sales))
    lowest_index = sales.index(min(sales))
    if highest_date != dates[highest_index].isoformat() or lowest_date != dates[lowest_index].isoformat():
        return

    st.markdown(f"#### Forecast — {store_id} / {category}")
    total_col, average_col, highest_col, lowest_col = st.columns(4)
    total_col.metric("Total predicted sales", f"{summary_values['total_predicted_sales']:,.2f} units")
    average_col.metric("Average daily sales", f"{summary_values['average_daily_predicted_sales']:,.2f} units/day")
    highest_col.metric(
        "Highest predicted sales",
        f"{summary_values['highest_predicted_sales']:,.2f} units",
        f"on {highest_date}",
        delta_color="off",
    )
    lowest_col.metric(
        "Lowest predicted sales",
        f"{summary_values['lowest_predicted_sales']:,.2f} units",
        f"on {lowest_date}",
        delta_color="off",
    )

    chart_data = pd.DataFrame({"date": dates, "predicted_sales": sales})
    base = alt.Chart(chart_data).encode(
        x=alt.X("date:T", title="Forecast date", axis=alt.Axis(format="%b %d", labelAngle=-35)),
        y=alt.Y("predicted_sales:Q", title="Predicted sales (units)"),
        tooltip=[
            alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
            alt.Tooltip("predicted_sales:Q", title="Predicted sales", format=".15g"),
        ],
    )
    chart = (
        base.mark_line(color="#168C83", strokeWidth=2.5)
        + base.mark_point(color="#F08A72", stroke="#172B4D", filled=True, size=60)
    ).properties(height=320)
    chart = chart.configure_view(stroke="#DCE5E9").configure_axis(
        gridColor="#EAF2F5", labelColor="#172B4D", titleColor="#172B4D"
    )
    st.altair_chart(chart, use_container_width=True)


def _render_sales_history_result(tool_record: object) -> None:
    """Render metrics and daily history from a validated Python tool result."""
    if not isinstance(tool_record, dict):
        return
    if (tool_record.get("tool_name") != "get_sales_history"
            or tool_record.get("success") is not True):
        return

    arguments = tool_record.get("arguments")
    result = tool_record.get("result")
    if not isinstance(arguments, dict) or not isinstance(result, dict) or "error" in result:
        return

    store_id = arguments.get("store_id")
    category = arguments.get("category")
    records = result.get("daily_records")
    if not isinstance(store_id, str) or not store_id.strip():
        return
    if not isinstance(category, str) or not category.strip():
        return
    if not isinstance(records, list) or not records:
        return

    dates: list[date] = []
    sales: list[float] = []
    for record in records:
        if not isinstance(record, dict):
            return
        raw_date = record.get("date")
        raw_sales = record.get("sales")
        if not isinstance(raw_date, str) or isinstance(raw_sales, bool):
            return
        try:
            parsed_date = date.fromisoformat(raw_date)
            daily_sales = float(raw_sales)
        except (TypeError, ValueError, OverflowError):
            return
        if (parsed_date.isoformat() != raw_date or not math.isfinite(daily_sales)
                or daily_sales < 0):
            return
        dates.append(parsed_date)
        sales.append(daily_sales)

    if any(next_date - current_date != timedelta(days=1)
           for current_date, next_date in zip(dates, dates[1:])):
        return

    required_fields = (
        "start_date", "end_date", "total_sales", "average_daily_sales",
        "highest_sales_date", "highest_daily_sales", "lowest_sales_date",
        "lowest_daily_sales", "daily_record_count",
    )
    if any(field not in result for field in required_fields):
        return

    numeric_fields = (
        "total_sales", "average_daily_sales", "highest_daily_sales",
        "lowest_daily_sales", "daily_record_count",
    )
    summary: dict[str, float] = {}
    for field in numeric_fields:
        raw_value = result.get(field)
        if isinstance(raw_value, bool):
            return
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(value):
            return
        summary[field] = value

    highest_index = sales.index(max(sales))
    lowest_index = sales.index(min(sales))
    if (result["start_date"] != dates[0].isoformat()
            or result["end_date"] != dates[-1].isoformat()
            or result["highest_sales_date"] != dates[highest_index].isoformat()
            or result["lowest_sales_date"] != dates[lowest_index].isoformat()
            or not summary["daily_record_count"].is_integer()
            or int(summary["daily_record_count"]) != len(records)):
        return
    if not math.isclose(summary["total_sales"], sum(sales), rel_tol=1e-9, abs_tol=1e-8):
        return
    if not math.isclose(
        summary["average_daily_sales"], sum(sales) / len(sales),
        rel_tol=1e-9, abs_tol=1e-8,
    ):
        return
    if (not math.isclose(summary["highest_daily_sales"], max(sales), rel_tol=1e-9, abs_tol=1e-8)
            or not math.isclose(summary["lowest_daily_sales"], min(sales), rel_tol=1e-9, abs_tol=1e-8)):
        return

    st.markdown(f"#### Historical daily sales — {store_id} / {category}")
    total_col, average_col, highest_col, lowest_col = st.columns(4)
    total_col.metric("Total sales", f"{summary['total_sales']:,.2f} units")
    average_col.metric("Average daily sales", f"{summary['average_daily_sales']:,.2f} units/day")
    highest_col.metric(
        "Highest daily sales",
        f"{summary['highest_daily_sales']:,.2f} units",
        f"on {result['highest_sales_date']}",
        delta_color="off",
    )
    lowest_col.metric(
        "Lowest daily sales",
        f"{summary['lowest_daily_sales']:,.2f} units",
        f"on {result['lowest_sales_date']}",
        delta_color="off",
    )

    chart_data = pd.DataFrame({"date": dates, "actual_sales": sales})
    base = alt.Chart(chart_data).encode(
        x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %Y", labelAngle=-35)),
        y=alt.Y("actual_sales:Q", title="Actual daily sales (units)"),
        tooltip=[
            alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
            alt.Tooltip("actual_sales:Q", title="Actual sales", format=".15g"),
        ],
    )
    chart = base.mark_line(color="#168C83", strokeWidth=1.5).properties(height=340)
    chart = chart.configure_view(stroke="#DCE5E9").configure_axis(
        gridColor="#EAF2F5", labelColor="#172B4D", titleColor="#172B4D"
    )
    st.altair_chart(chart, use_container_width=True)


def _render_sales_analysis_result(tool_record: object) -> None:
    """Render weekday/monthly charts from a validated analysis tool result."""
    if not isinstance(tool_record, dict):
        return
    if (tool_record.get("tool_name") != "analyze_sales"
            or tool_record.get("success") is not True):
        return

    arguments = tool_record.get("arguments")
    result = tool_record.get("result")
    if not isinstance(arguments, dict) or not isinstance(result, dict) or "error" in result:
        return
    store_id = arguments.get("store_id")
    category = arguments.get("category")
    if not isinstance(store_id, str) or not store_id.strip():
        return
    if not isinstance(category, str) or not category.strip():
        return

    start_date = result.get("start_date")
    end_date = result.get("end_date")
    try:
        parsed_start = date.fromisoformat(start_date)
        parsed_end = date.fromisoformat(end_date)
    except (TypeError, ValueError):
        return
    if (parsed_start.isoformat() != start_date or parsed_end.isoformat() != end_date
            or parsed_start > parsed_end):
        return

    summary_values: dict[str, float] = {}
    for field in ("total_sales", "average_daily_sales", "median_daily_sales"):
        raw_value = result.get(field)
        if isinstance(raw_value, bool):
            return
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(value) or value < 0:
            return
        summary_values[field] = value

    weekday_records = result.get("weekday_sales")
    monthly_records = result.get("monthly_sales")
    if not isinstance(weekday_records, list) or not weekday_records:
        return
    if not isinstance(monthly_records, list) or not monthly_records:
        return

    weekday_names = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    weekdays: list[dict[str, object]] = []
    seen_weekdays: set[int] = set()
    for record in weekday_records:
        if not isinstance(record, dict):
            return
        weekday = record.get("weekday")
        weekday_number = record.get("weekday_number")
        if (not isinstance(weekday, str) or isinstance(weekday_number, bool)
                or not isinstance(weekday_number, int) or not 0 <= weekday_number <= 6
                or weekday != weekday_names[weekday_number]
                or weekday_number in seen_weekdays):
            return
        numeric: dict[str, float] = {}
        for field in ("total_sales", "average_daily_sales"):
            raw_value = record.get(field)
            if isinstance(raw_value, bool):
                return
            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                return
            if not math.isfinite(value) or value < 0:
                return
            numeric[field] = value
        seen_weekdays.add(weekday_number)
        weekdays.append({
            "weekday": weekday,
            "weekday_number": weekday_number,
            **numeric,
        })
    weekdays.sort(key=lambda row: int(row["weekday_number"]))

    months: list[dict[str, object]] = []
    seen_months: set[str] = set()
    for record in monthly_records:
        if not isinstance(record, dict):
            return
        month = record.get("month")
        if not isinstance(month, str) or len(month) != 7 or month in seen_months:
            return
        try:
            parsed_month = date.fromisoformat(f"{month}-01")
        except ValueError:
            return
        if parsed_month.strftime("%Y-%m") != month:
            return
        numeric = {}
        for field in ("total_sales", "average_daily_sales"):
            raw_value = record.get(field)
            if isinstance(raw_value, bool):
                return
            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                return
            if not math.isfinite(value) or value < 0:
                return
            numeric[field] = value
        seen_months.add(month)
        months.append({"month": month, **numeric})
    months.sort(key=lambda row: str(row["month"]))

    if not math.isclose(
        sum(float(row["total_sales"]) for row in weekdays),
        summary_values["total_sales"], rel_tol=1e-9, abs_tol=1e-8,
    ) or not math.isclose(
        sum(float(row["total_sales"]) for row in months),
        summary_values["total_sales"], rel_tol=1e-9, abs_tol=1e-8,
    ):
        return

    trend = result.get("sales_trend")
    if not isinstance(trend, dict):
        return
    classification = trend.get("classification")
    if not isinstance(classification, str) or not classification.strip():
        return
    raw_change = trend.get("percentage_change")
    percentage_change: float | None
    if raw_change is None:
        percentage_change = None
    elif isinstance(raw_change, bool):
        return
    else:
        try:
            percentage_change = float(raw_change)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(percentage_change):
            return

    st.markdown(f"#### Sales analysis — {store_id} / {category}")
    st.caption(f"Analysis period: {start_date} through {end_date}")
    total_col, average_col, median_col, trend_col = st.columns(4)
    total_col.metric("Total sales", f"{summary_values['total_sales']:,.2f} units")
    average_col.metric("Average daily sales", f"{summary_values['average_daily_sales']:,.2f} units/day")
    median_col.metric("Median daily sales", f"{summary_values['median_daily_sales']:,.2f} units/day")
    trend_delta = (
        f"{percentage_change:+.2f}% change"
        if percentage_change is not None
        else "Percentage change unavailable"
    )
    trend_col.metric("Sales trend", classification.capitalize(), trend_delta, delta_color="off")

    st.markdown("**Average daily sales by weekday**")
    weekday_data = pd.DataFrame(weekdays)
    weekday_chart = alt.Chart(weekday_data).mark_bar(color="#168C83", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X(
            "weekday:N", title="Weekday",
            sort=list(weekday_names),
            axis=alt.Axis(labelAngle=-25),
        ),
        y=alt.Y("average_daily_sales:Q", title="Average daily sales (units)"),
        tooltip=[
            alt.Tooltip("weekday:N", title="Weekday"),
            alt.Tooltip("average_daily_sales:Q", title="Average daily sales", format=".15g"),
            alt.Tooltip("total_sales:Q", title="Total sales", format=".15g"),
        ],
    ).properties(height=280)
    weekday_chart = weekday_chart.configure_view(stroke="#DCE5E9").configure_axis(
        gridColor="#EAF2F5", labelColor="#172B4D", titleColor="#172B4D"
    )
    st.altair_chart(weekday_chart, use_container_width=True)

    st.markdown("**Monthly sales trend**")
    monthly_data = pd.DataFrame(months)
    monthly_data["month_date"] = pd.to_datetime(monthly_data["month"] + "-01", format="%Y-%m-%d")
    monthly_chart = alt.Chart(monthly_data).mark_line(color="#168C83", strokeWidth=1.8).encode(
        x=alt.X("month_date:T", title="Month", axis=alt.Axis(format="%b %Y", labelAngle=-35)),
        y=alt.Y("total_sales:Q", title="Monthly total sales (units)"),
        tooltip=[
            alt.Tooltip("month:N", title="Month"),
            alt.Tooltip("total_sales:Q", title="Total sales", format=".15g"),
            alt.Tooltip("average_daily_sales:Q", title="Average daily sales", format=".15g"),
        ],
    ).properties(height=300)
    monthly_chart = monthly_chart.configure_view(stroke="#DCE5E9").configure_axis(
        gridColor="#EAF2F5", labelColor="#172B4D", titleColor="#172B4D"
    )
    st.altair_chart(monthly_chart, use_container_width=True)


def _matching_history_records(
    store_id: str,
    category: str,
    conversation: list[dict],
    current_tool_results: list[dict] | None,
) -> list[dict]:
    """Find successful history results for exactly the requested series."""
    records: list[dict] = []
    sources = list(current_tool_results or [])
    for message in conversation:
        if isinstance(message, dict) and isinstance(message.get("tool_results"), list):
            sources.extend(message["tool_results"])

    for record in sources:
        if not isinstance(record, dict):
            continue
        if record.get("tool_name") != "get_sales_history" or record.get("success") is not True:
            continue
        arguments = record.get("arguments")
        result = record.get("result")
        if not isinstance(arguments, dict) or not isinstance(result, dict) or "error" in result:
            continue
        if arguments.get("store_id") != store_id or arguments.get("category") != category:
            continue
        if result.get("store_id") != store_id or result.get("category") != category:
            continue
        records.append(record)
    return records


def _validated_history_background(
    result: dict,
    requested_start: date,
    requested_end: date,
) -> tuple[list[date], list[float]] | None:
    """Validate and crop a matching history result to an anomaly date window."""
    daily_records = result.get("daily_records")
    if not isinstance(daily_records, list) or not daily_records:
        return None

    dates: list[date] = []
    values: list[float] = []
    for row in daily_records:
        if not isinstance(row, dict):
            return None
        raw_date = row.get("date")
        raw_sales = row.get("sales")
        if not isinstance(raw_date, str) or isinstance(raw_sales, bool):
            return None
        try:
            parsed_date = date.fromisoformat(raw_date)
            sales = float(raw_sales)
        except (TypeError, ValueError, OverflowError):
            return None
        if parsed_date.isoformat() != raw_date or not math.isfinite(sales) or sales < 0:
            return None
        dates.append(parsed_date)
        values.append(sales)

    if any(next_date - current_date != timedelta(days=1)
           for current_date, next_date in zip(dates, dates[1:])):
        return None
    if dates[0] > requested_start or dates[-1] < requested_end:
        return None

    if "daily_record_count" in result:
        count = result["daily_record_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count != len(dates):
            return None
    if result.get("start_date") != dates[0].isoformat() or result.get("end_date") != dates[-1].isoformat():
        return None

    selected = [
        (day, sales) for day, sales in zip(dates, values)
        if requested_start <= day <= requested_end
    ]
    if (not selected or selected[0][0] != requested_start
            or selected[-1][0] != requested_end):
        return None
    return [row[0] for row in selected], [row[1] for row in selected]


def _render_anomaly_result(
    tool_record: object,
    conversation: list[dict],
    current_tool_results: list[dict] | None = None,
) -> None:
    """Render IQR anomaly points and, when available, matched sales history."""
    if not isinstance(tool_record, dict):
        return
    if tool_record.get("tool_name") != "detect_anomalies":
        return
    if tool_record.get("success") is not True:
        return

    arguments = tool_record.get("arguments")
    result = tool_record.get("result")
    if not isinstance(arguments, dict) or not isinstance(result, dict) or "error" in result:
        st.info("Anomaly visualization unavailable: the tool result is incomplete.")
        return
    store_id = arguments.get("store_id")
    category = arguments.get("category")
    if not isinstance(store_id, str) or not store_id.strip() or not isinstance(category, str) or not category.strip():
        st.info("Anomaly visualization unavailable: store or category is missing.")
        return
    if result.get("store_id") != store_id or result.get("category") != category:
        st.info("Anomaly visualization unavailable: tool result does not match its store/category arguments.")
        return

    total_observations = result.get("total_observations")
    anomaly_count = result.get("anomaly_count")
    lower_raw = result.get("lower_bound")
    upper_raw = result.get("upper_bound")
    anomaly_records = result.get("anomalies")
    if (isinstance(total_observations, bool) or not isinstance(total_observations, int)
            or total_observations < 1 or isinstance(anomaly_count, bool)
            or not isinstance(anomaly_count, int) or anomaly_count < 0
            or anomaly_count > total_observations or not isinstance(anomaly_records, list)
            or anomaly_count != len(anomaly_records)):
        st.info("Anomaly visualization unavailable: observation or anomaly counts are malformed.")
        return
    if isinstance(lower_raw, bool) or isinstance(upper_raw, bool):
        st.info("Anomaly visualization unavailable: IQR thresholds are malformed.")
        return
    try:
        lower_bound = float(lower_raw)
        upper_bound = float(upper_raw)
    except (TypeError, ValueError, OverflowError):
        st.info("Anomaly visualization unavailable: IQR thresholds are malformed.")
        return
    if not math.isfinite(lower_bound) or not math.isfinite(upper_bound) or lower_bound > upper_bound:
        st.info("Anomaly visualization unavailable: IQR thresholds are invalid.")
        return

    raw_start = result.get("start_date")
    raw_end = result.get("end_date")
    try:
        start_date = date.fromisoformat(raw_start)
        end_date = date.fromisoformat(raw_end)
    except (TypeError, ValueError):
        st.info("Anomaly visualization unavailable: the analysis date range is invalid.")
        return
    if start_date.isoformat() != raw_start or end_date.isoformat() != raw_end or start_date > end_date:
        st.info("Anomaly visualization unavailable: the analysis date range is invalid.")
        return

    anomalies: list[dict[str, object]] = []
    seen_dates: set[date] = set()
    for row in anomaly_records:
        if not isinstance(row, dict):
            st.info("Anomaly visualization unavailable: an anomaly record is malformed.")
            return
        raw_date = row.get("date")
        raw_sales = row.get("actual_sales")
        anomaly_type = row.get("anomaly_type", row.get("classification"))
        if ("anomaly_type" in row and "classification" in row
                and row["anomaly_type"] != row["classification"]):
            st.info("Anomaly visualization unavailable: anomaly classifications conflict.")
            return
        if not isinstance(raw_date, str) or isinstance(raw_sales, bool):
            st.info("Anomaly visualization unavailable: an anomaly date or sales value is invalid.")
            return
        try:
            anomaly_date = date.fromisoformat(raw_date)
            actual_sales = float(raw_sales)
            relevant_bound = float(row.get("relevant_bound"))
            deviation = float(row.get("deviation_from_bound"))
        except (TypeError, ValueError, OverflowError):
            st.info("Anomaly visualization unavailable: an anomaly contains invalid numeric data.")
            return
        if (anomaly_date.isoformat() != raw_date or not start_date <= anomaly_date <= end_date
                or anomaly_date in seen_dates or anomaly_type not in ("high", "low")
                or not math.isfinite(actual_sales) or actual_sales < 0
                or not math.isfinite(relevant_bound) or not math.isfinite(deviation)
                or deviation < 0):
            st.info("Anomaly visualization unavailable: an anomaly record failed validation.")
            return
        expected_bound = upper_bound if anomaly_type == "high" else lower_bound
        outside_bound = actual_sales > upper_bound if anomaly_type == "high" else actual_sales < lower_bound
        if (not outside_bound
                or not math.isclose(relevant_bound, expected_bound, rel_tol=1e-9, abs_tol=1e-8)
                or not math.isclose(deviation, abs(actual_sales - expected_bound), rel_tol=1e-9, abs_tol=1e-8)):
            st.info("Anomaly visualization unavailable: anomaly values do not match the IQR thresholds.")
            return
        seen_dates.add(anomaly_date)
        anomalies.append({
            "date": anomaly_date,
            "actual_sales": actual_sales,
            "classification": anomaly_type,
            "relevant_bound": relevant_bound,
            "deviation": deviation,
        })

    history_records = _matching_history_records(
        store_id, category, conversation, current_tool_results
    )
    background: tuple[list[date], list[float]] | None = None
    if history_records:
        for history_record in history_records:
            candidate = _validated_history_background(
                history_record["result"], start_date, end_date
            )
            if candidate is not None and len(candidate[0]) == total_observations:
                background = candidate
                break
        if background is None:
            st.info(
                "Anomaly visualization unavailable: matching historical sales are malformed "
                "or do not cover the full analysis period."
            )
            return

    st.markdown(f"#### Sales anomalies — {store_id} / {category}")
    total_col, count_col, lower_col, upper_col = st.columns(4)
    total_col.metric("Observations checked", f"{total_observations:,}")
    count_col.metric("Anomalies detected", f"{anomaly_count:,}")
    lower_col.metric("Lower IQR bound", f"{lower_bound:,.2f} units")
    upper_col.metric("Upper IQR bound", f"{upper_bound:,.2f} units")

    if not anomalies and background is None:
        st.caption("No anomalies were detected; with no matching history available, there are no anomaly points to chart.")
        return

    if background is None:
        st.caption("Anomaly-only view: no matching successful historical sales result is available.")
        chart_rows = anomalies
    else:
        background_dates, background_sales = background
        st.caption(f"Historical context: {start_date.isoformat()} through {end_date.isoformat()}.")
        chart_rows = anomalies

    chart_layers = []
    if background is not None:
        history_data = pd.DataFrame({"date": background_dates, "actual_sales": background_sales})
        chart_layers.append(
            alt.Chart(history_data).mark_line(color="#168C83", strokeWidth=1.4, opacity=0.75).encode(
                x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %Y", labelAngle=-35)),
                y=alt.Y("actual_sales:Q", title="Actual sales (units)"),
                tooltip=[
                    alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                    alt.Tooltip("actual_sales:Q", title="Actual sales", format=".15g"),
                ],
            )
        )

    if chart_rows:
        anomaly_data = pd.DataFrame(chart_rows)
        point_base = alt.Chart(anomaly_data).encode(
            x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %Y", labelAngle=-35)),
            y=alt.Y("actual_sales:Q", title="Actual sales (units)"),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("actual_sales:Q", title="Actual sales", format=".15g"),
                alt.Tooltip("classification:N", title="Classification"),
                alt.Tooltip("relevant_bound:Q", title="Relevant IQR bound", format=".15g"),
                alt.Tooltip("deviation:Q", title="Deviation from bound", format=".15g"),
            ],
        )
        chart_layers.append(
            point_base.transform_filter(alt.datum.classification == "high").mark_point(
                filled=True, color="#F08A72", stroke="#172B4D", size=78,
            )
        )
        chart_layers.append(
            point_base.transform_filter(alt.datum.classification == "low").mark_point(
                filled=True, color="#172B4D", stroke="#FFFFFF", size=78,
            )
        )

    upper_rule = alt.Chart(pd.DataFrame({"threshold": [upper_bound]})).mark_rule(
        color="#F08A72", strokeDash=[6, 4], strokeWidth=1.7,
    ).encode(
        y=alt.Y("threshold:Q"),
        tooltip=[alt.Tooltip("threshold:Q", title="Upper IQR bound", format=".15g")],
    )
    lower_rule = alt.Chart(pd.DataFrame({"threshold": [lower_bound]})).mark_rule(
        color="#172B4D", strokeDash=[3, 4], strokeWidth=1.5,
    ).encode(
        y=alt.Y("threshold:Q"),
        tooltip=[alt.Tooltip("threshold:Q", title="Lower IQR bound", format=".15g")],
    )
    chart_layers.extend([upper_rule, lower_rule])
    chart = alt.layer(*chart_layers).resolve_scale(y="shared").properties(height=340)
    chart = chart.configure_view(stroke="#DCE5E9").configure_axis(
        gridColor="#EAF2F5", labelColor="#172B4D", titleColor="#172B4D"
    )
    st.caption(
        f"Dashed coral line: upper IQR bound ({upper_bound:,.2f}). "
        f"Dashed navy line: lower IQR bound ({lower_bound:,.2f})."
    )
    st.altair_chart(chart, use_container_width=True)


def _render_evaluation_result(tool_record: object) -> None:
    """Render missing-actual status or validated forecast evaluation results."""
    if not isinstance(tool_record, dict) or tool_record.get("tool_name") != "evaluate_forecast":
        return

    arguments = tool_record.get("arguments")
    result = tool_record.get("result")
    success = tool_record.get("success") is True
    if not isinstance(arguments, dict):
        arguments = {}
    if not isinstance(result, dict):
        result = {}
    error_message = result.get("error")
    if isinstance(error_message, str):
        lower_error = error_message.lower()
        if "lack actual sales" in lower_error or "not fully available in both datasets" in lower_error:
            store_id = arguments.get("store_id", result.get("store_id", "Requested series"))
            category = arguments.get("category", result.get("category", ""))
            st.markdown(f"#### Forecast evaluation status — {store_id} / {category}".rstrip(" /"))
            with st.container(border=True):
                st.info(
                    "Actual sales are unavailable for the forecast period. Forecast accuracy "
                    "cannot be calculated without matching actual sales."
                )

                missing_count = result.get("missing_actual_count")
                if isinstance(missing_count, bool) or not isinstance(missing_count, int):
                    missing_records = result.get("missing_actuals")
                    if isinstance(missing_records, list):
                        missing_count = len(missing_records)
                    else:
                        match = re.search(
                            r"(\d+)\s+prediction\(s\)\s+lack actual sales",
                            error_message,
                            flags=re.IGNORECASE,
                        )
                        missing_count = int(match.group(1)) if match else None
                if isinstance(missing_count, int) and not isinstance(missing_count, bool) and missing_count >= 0:
                    st.markdown(f"**Predictions without actuals:** {missing_count:,}")

                period_start = result.get("start_date") or arguments.get("start_date")
                period_end = result.get("end_date") or arguments.get("end_date")
                valid_period = False
                try:
                    parsed_start = date.fromisoformat(period_start)
                    parsed_end = date.fromisoformat(period_end)
                    valid_period = (
                        parsed_start.isoformat() == period_start
                        and parsed_end.isoformat() == period_end
                        and parsed_start <= parsed_end
                    )
                except (TypeError, ValueError):
                    pass
                if valid_period:
                    st.markdown(
                        f"**Affected period:** {parsed_start.isoformat()} through {parsed_end.isoformat()}"
                    )
                else:
                    reported_dates = []
                    for date_text in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", error_message):
                        try:
                            parsed_date = date.fromisoformat(date_text)
                        except ValueError:
                            continue
                        if parsed_date.isoformat() == date_text and date_text not in reported_dates:
                            reported_dates.append(date_text)
                    if reported_dates:
                        st.markdown(
                            "**Dates reported by the evaluation tool:** "
                            + ", ".join(reported_dates)
                            + " (the tool lists example unmatched dates)."
                        )

                st.caption("MAE, RMSE, WAPE, and forecast bias are not available for this period.")
            return

    if not success:
        message = error_message if isinstance(error_message, str) and error_message.strip() else "The evaluation tool did not return a successful result."
        st.markdown("#### Forecast evaluation status")
        with st.container(border=True):
            st.warning(f"Forecast evaluation could not be completed: {message}")
        return
    if error_message is not None:
        st.markdown("#### Forecast evaluation status")
        with st.container(border=True):
            st.warning("Forecast evaluation result is malformed; no metrics or chart are displayed.")
        return

    store_id = arguments.get("store_id")
    category = arguments.get("category")
    if (not isinstance(store_id, str) or not store_id.strip()
            or not isinstance(category, str) or not category.strip()
            or result.get("store_id") != store_id or result.get("category") != category):
        st.info("Forecast evaluation visualization unavailable: store/category fields are invalid.")
        return

    daily_comparison = result.get("daily_comparison")
    if not isinstance(daily_comparison, list) or not daily_comparison:
        st.info("Forecast evaluation visualization unavailable: daily comparison data is missing.")
        return
    dates: list[date] = []
    actual_values: list[float] = []
    predicted_values: list[float] = []
    errors: list[float] = []
    absolute_errors: list[float] = []
    for row in daily_comparison:
        if not isinstance(row, dict):
            st.info("Forecast evaluation visualization unavailable: a daily record is malformed.")
            return
        raw_date = row.get("date")
        if not isinstance(raw_date, str):
            st.info("Forecast evaluation visualization unavailable: a daily date is invalid.")
            return
        try:
            parsed_date = date.fromisoformat(raw_date)
            actual = float(row.get("actual_sales"))
            predicted = float(row.get("predicted_sales"))
            error = float(row.get("error"))
            absolute_error = float(row.get("absolute_error"))
        except (TypeError, ValueError, OverflowError):
            st.info("Forecast evaluation visualization unavailable: daily values are invalid.")
            return
        if (parsed_date.isoformat() != raw_date or isinstance(row.get("actual_sales"), bool)
                or isinstance(row.get("predicted_sales"), bool)
                or isinstance(row.get("error"), bool)
                or isinstance(row.get("absolute_error"), bool)
                or not all(math.isfinite(value) for value in (actual, predicted, error, absolute_error))
                or actual < 0 or predicted < 0 or absolute_error < 0
                or not math.isclose(error, predicted - actual, rel_tol=1e-9, abs_tol=1e-8)
                or not math.isclose(absolute_error, abs(error), rel_tol=1e-9, abs_tol=1e-8)):
            st.info("Forecast evaluation visualization unavailable: a daily record failed validation.")
            return
        dates.append(parsed_date)
        actual_values.append(actual)
        predicted_values.append(predicted)
        errors.append(error)
        absolute_errors.append(absolute_error)

    if (len(set(dates)) != len(dates)
            or any(next_day - current_day != timedelta(days=1)
                   for current_day, next_day in zip(dates, dates[1:]))):
        st.info("Forecast evaluation visualization unavailable: dates are duplicated or non-consecutive.")
        return

    evaluation_days = result.get("evaluation_days")
    if (isinstance(evaluation_days, bool) or not isinstance(evaluation_days, int)
            or evaluation_days != len(daily_comparison)
            or result.get("start_date") != dates[0].isoformat()
            or result.get("end_date") != dates[-1].isoformat()):
        st.info("Forecast evaluation visualization unavailable: date range or record count is inconsistent.")
        return

    metric_fields = ("mae", "rmse", "wape_pct", "forecast_bias_units", "forecast_bias_pct")
    metrics: dict[str, float | None] = {}
    for field in metric_fields:
        if field not in result:
            st.info("Forecast evaluation visualization unavailable: an evaluation metric is missing.")
            return
        raw_value = result.get(field)
        if raw_value is None and field in ("wape_pct", "forecast_bias_pct"):
            metrics[field] = None
            continue
        if isinstance(raw_value, bool):
            st.info("Forecast evaluation visualization unavailable: an evaluation metric is invalid.")
            return
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            st.info("Forecast evaluation visualization unavailable: an evaluation metric is missing or invalid.")
            return
        if not math.isfinite(value):
            st.info("Forecast evaluation visualization unavailable: an evaluation metric is non-finite.")
            return
        metrics[field] = value

    actual_total = sum(actual_values)
    bias_units = sum(errors)
    expected_metrics = {
        "mae": sum(absolute_errors) / len(absolute_errors),
        "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)),
        "forecast_bias_units": bias_units,
    }
    for field, expected in expected_metrics.items():
        if not math.isclose(float(metrics[field]), expected, rel_tol=1e-8, abs_tol=1e-6):
            st.info("Forecast evaluation visualization unavailable: reported metrics do not match daily results.")
            return
    if actual_total == 0:
        if metrics["wape_pct"] is not None or metrics["forecast_bias_pct"] is not None:
            st.info("Forecast evaluation visualization unavailable: percentage metrics conflict with zero actual sales.")
            return
    else:
        expected_wape = sum(absolute_errors) / actual_total * 100.0
        expected_bias_pct = bias_units / actual_total * 100.0
        if (metrics["wape_pct"] is None or metrics["forecast_bias_pct"] is None
                or not math.isclose(metrics["wape_pct"], expected_wape, rel_tol=1e-8, abs_tol=1e-6)
                or not math.isclose(metrics["forecast_bias_pct"], expected_bias_pct, rel_tol=1e-8, abs_tol=1e-6)):
            st.info("Forecast evaluation visualization unavailable: percentage metrics do not match daily results.")
            return

    period_start = result.get("start_date")
    period_end = result.get("end_date")
    st.markdown(f"#### Forecast evaluation — {store_id} / {category}")
    st.caption(f"Evaluation period: {period_start} through {period_end}")
    mae_col, rmse_col, wape_col, bias_col = st.columns(4)
    mae_col.metric("MAE", f"{metrics['mae']:,.2f} units")
    rmse_col.metric("RMSE", f"{metrics['rmse']:,.2f} units")
    wape_col.metric(
        "WAPE",
        f"{metrics['wape_pct']:,.2f}%" if metrics["wape_pct"] is not None else "Not defined",
    )
    bias_delta = (
        f"{metrics['forecast_bias_pct']:+,.2f}%"
        if metrics["forecast_bias_pct"] is not None
        else "Percentage not defined"
    )
    bias_col.metric(
        "Forecast bias",
        f"{metrics['forecast_bias_units']:+,.2f} units",
        bias_delta,
        delta_color="off",
    )

    chart_rows = [
        {"date": day, "series": "Actual sales", "sales": actual}
        for day, actual in zip(dates, actual_values)
    ] + [
        {"date": day, "series": "Predicted sales", "sales": predicted}
        for day, predicted in zip(dates, predicted_values)
    ]
    chart_data = pd.DataFrame(chart_rows)
    chart = alt.Chart(chart_data).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %d", labelAngle=-35)),
        y=alt.Y("sales:Q", title="Sales (units)"),
        color=alt.Color(
            "series:N", title="Series",
            scale=alt.Scale(domain=["Actual sales", "Predicted sales"], range=["#168C83", "#F08A72"]),
        ),
        tooltip=[
            alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("sales:Q", title="Sales", format=".15g"),
        ],
    ).properties(height=320)
    chart = chart.configure_view(stroke="#DCE5E9").configure_axis(
        gridColor="#EAF2F5", labelColor="#172B4D", titleColor="#172B4D"
    )
    st.altair_chart(chart, use_container_width=True)


def _submit_question(question: str) -> None:
    """Call the structured agent and store the complete exchange."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return

    st.session_state.conversation.append(
        {"role": "user", "content": cleaned_question}
    )
    with st.chat_message("user"):
        st.markdown(cleaned_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                agent_response = run_agent_with_results(cleaned_question)
                answer = agent_response.get("answer")
                if not isinstance(answer, str):
                    answer = "The assistant returned an unexpected response. Please try again."
                    tool_results = []
                else:
                    tool_results = agent_response.get("tool_results", [])
                    if not isinstance(tool_results, list):
                        tool_results = []
            except Exception:
                answer = (
                    "Sorry, something unexpected happened while processing your question. "
                    "Please try again."
                )
                tool_results = []
        st.markdown(answer)
        for tool_result in tool_results:
            _render_forecast_result(tool_result)
            _render_sales_history_result(tool_result)
            _render_sales_analysis_result(tool_result)
            _render_anomaly_result(
                tool_result, st.session_state.conversation, tool_results
            )
            _render_evaluation_result(tool_result)

    st.session_state.conversation.append(
        {
            "role": "assistant",
            "content": answer,
            "tool_results": tool_results,
        }
    )


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="📊",
        layout="wide",
    )
    _inject_styles()
    _initialize_session()
    _render_sidebar()

    st.markdown(
        """
        <header class="dashboard-header">
            <div class="dashboard-header-icon">📊</div>
            <div>
                <div class="dashboard-kicker">Retail analytics workspace</div>
                <h1 class="dashboard-title">Retail Demand Intelligence</h1>
                <p class="dashboard-subtitle">
                    Clear, practical answers about demand, sales history, and forecasts.
                </p>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.conversation:
        _render_welcome()

    _render_conversation()

    typed_question = st.chat_input(" Ask about a forecast, sales history, or demand pattern…")
    example_question = st.session_state.pending_question
    st.session_state.pending_question = None
    question = example_question or typed_question

    if question:
        _submit_question(question)
        st.rerun()


if __name__ == "__main__":
    main()
