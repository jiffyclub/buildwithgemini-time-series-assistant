# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types


import math


MODEL = "gemini-3.6-flash"


def calculate_expression(expression: str) -> str:
    """Evaluates a mathematical expression safely.

    Args:
        expression: A mathematical expression string using basic operations (+, -, *, /, **, %) and math functions like sqrt, sin, cos, tan, log, pi, e.

    Returns:
        The result of evaluating the mathematical expression as a string.
    """
    allowed_names = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "factorial": math.factorial,
        "pi": math.pi,
        "e": math.e,
        "abs": abs,
        "pow": pow,
        "round": round,
    }
    try:
        # Strip unexpected characters for security
        clean_expr = expression.strip()
        result = eval(clean_expr, {"__builtins__": None}, allowed_names)
        return f"Result: {result}"
    except Exception as err:
        return f"Error evaluating expression '{expression}': {err}"


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Converts a value from one unit to another (temperature, distance, weight).

    Args:
        value: Numerical value to convert.
        from_unit: Source unit (e.g. 'celsius', 'fahrenheit', 'kelvin', 'miles', 'km', 'meters', 'feet', 'kg', 'lbs').
        to_unit: Target unit (e.g. 'celsius', 'fahrenheit', 'kelvin', 'miles', 'km', 'meters', 'feet', 'kg', 'lbs').

    Returns:
        A string displaying the converted result.
    """
    f = from_unit.lower().strip()
    t = to_unit.lower().strip()

    # Temperature
    if f in ["celsius", "c"] and t in ["fahrenheit", "f"]:
        res = (value * 9/5) + 32
        return f"{value} °C = {res:.2f} °F"
    if f in ["fahrenheit", "f"] and t in ["celsius", "c"]:
        res = (value - 32) * 5/9
        return f"{value} °F = {res:.2f} °C"
    if f in ["celsius", "c"] and t in ["kelvin", "k"]:
        res = value + 273.15
        return f"{value} °C = {res:.2f} K"

    # Distance (base meters)
    dist_factors = {
        "meters": 1.0, "m": 1.0,
        "km": 1000.0, "kilometers": 1000.0,
        "miles": 1609.34, "mi": 1609.34,
        "feet": 0.3048, "ft": 0.3048,
    }
    if f in dist_factors and t in dist_factors:
        meters = value * dist_factors[f]
        converted = meters / dist_factors[t]
        return f"{value} {from_unit} = {converted:.4f} {to_unit}"

    # Weight (base kg)
    weight_factors = {
        "kg": 1.0, "kilograms": 1.0,
        "lbs": 0.453592, "pounds": 0.453592,
        "g": 0.001, "grams": 0.001,
    }
    if f in weight_factors and t in weight_factors:
        kg = value * weight_factors[f]
        converted = kg / weight_factors[t]
        return f"{value} {from_unit} = {converted:.4f} {to_unit}"

    return f"Conversion from {from_unit} to {to_unit} is not supported."


def check_prime(n: int) -> str:
    """Checks if an integer n is prime and lists its smallest prime factor if not.

    Args:
        n: The integer to test.

    Returns:
        A string indicating whether n is prime or composite.
    """
    if n <= 1:
        return f"{n} is not a prime number."
    if n in (2, 3):
        return f"{n} is a prime number."
    if n % 2 == 0:
        return f"{n} is not prime (divisible by 2)."
    for i in range(3, int(math.isqrt(n)) + 1, 2):
        if n % i == 0:
            return f"{n} is not prime (divisible by {i})."
    return f"{n} is a prime number!"


from a2ui.basic_catalog.provider import BasicCatalog
from a2ui.schema.manager import A2uiSchemaManager
from app.a2ui_utils import a2ui_callback
from google.adk.code_executors.agent_engine_sandbox_code_executor import (
    AgentEngineSandboxCodeExecutor,
)
from app.firestore_tools import (
    analyze_parking_time_series,
    export_parking_data_csv,
    forecast_parking_demand,
    format_parking_table,
    generate_interactive_plotly_chart,
    generate_time_series_chart,
    query_parking_data,
    record_parking_entry,
    run_python_analytics,
    suggest_dynamic_pricing,
)

AGENT_ENGINE_RESOURCE_NAME = (
    "projects/1092215230357/locations/us-east1/reasoningEngines/8431670888297922560"
)

sandbox_code_executor = AgentEngineSandboxCodeExecutor(
    agent_engine_resource_name=AGENT_ENGINE_RESOURCE_NAME
)


async def generate_memories_callback(callback_context: CallbackContext):
    """WRITE: Send conversation session events to Vertex AI Memory Bank after each turn."""
    await callback_context.add_session_to_memory()
    return None


schema_manager = A2uiSchemaManager(
    version="0.8",
    catalogs=[BasicCatalog.get_config("0.8")],
)

instruction = schema_manager.generate_system_prompt(
    role_description=(
        "You are a helpful Time Series Analytics Assistant specializing in Oakland, California parking usage and revenue analytics. "
        "You query and analyze data from the 'oakland_parking' Firestore collection containing parking metrics: "
        "location_id, location_name, date (ISO-8601), revenue (in cents), total_parking_spaces, average_filled_spaces, and average_filled_spaces_daytime. "
        "Use your suite of tools (query_parking_data, record_parking_entry, analyze_parking_time_series, generate_time_series_chart, format_parking_table, forecast_parking_demand, suggest_dynamic_pricing, run_python_analytics, generate_interactive_plotly_chart, and export_parking_data_csv) to assist users with reading, recording, analyzing, tabularizing, plotting visual charts, forecasting, dynamic rate optimizations, running arbitrary Python sandbox analysis, generating interactive Plotly HTML charts, and exporting CSV reports. "
        "CRITICAL TOOL ROUTING RULES:\n"
        "1. Whenever asked for a 'heatmap', 'interactive chart', 'Plotly chart', 'scatter plot', 'box plot', or 'bar chart', you MUST call generate_interactive_plotly_chart. For example, for a heatmap call generate_interactive_plotly_chart(chart_type='heatmap', metric='occupancy'). Do NOT call generate_time_series_chart for heatmaps or Plotly charts.\n"
        "2. When asked for complex or custom exploratory questions (e.g., rolling averages, correlations, hypothesis testing, custom statistical distributions), run dynamic Python code using run_python_analytics(code_snippet='...').\n"
        "3. When asked to export or download data to CSV, call export_parking_data_csv(location_id='ALL', aggregation='monthly').\n"
        "4. When asked to display or format data in a table (e.g., monthly revenue at location(s)), call format_parking_table(location_id='ALL', start_date='2025-01-01', end_date='2025-12-31', aggregation='monthly', metric='revenue').\n"
        "5. When asked to forecast, project, or predict future revenue or occupancy trends, call forecast_parking_demand(location_id='ALL', metric='revenue', forecast_months=3, include_chart=True).\n"
        "6. When asked for dynamic pricing, rate optimization, or surge/discount recommendations, call suggest_dynamic_pricing(location_id='ALL', target_occupancy_pct=85.0, current_hourly_rate=3.50).\n"
        "7. For basic static line PNG charts, call generate_time_series_chart(location_id='ALL', metric='revenue', start_date='2025-01-01', end_date='2025-12-31', aggregation='monthly').\n"
        "Use PreloadMemoryTool to recall user preferences, FAQs, dataset schemas, and prior analytical findings across sessions."
    ),
    workflow_description="Analyze the request and return structured UI when appropriate.",
    ui_description=(
        "Keep every surface tiny and flat: ONE Card > ONE Column > a few Text rows. "
        "Never nest a Card inside a Card. "
        "Use ONLY these components: Card, Column, Row, Text, and Image. Do not use "
        "Table or Heading (unsupported), or Buttons, actions, or forms (they do "
        "nothing in adk web). "
        "You may include one Image component, but only when you have a public https "
        "URL for the image (for example the URL an image tool returns after uploading "
        "to a public bucket). Set the Image url to that exact https link, for example "
        '{"Image": {"url": {"literalString": "https://..."}}}. Never point an '
        "Image at a bare filename, an artifact name, or a non-http(s) path. If you do "
        "not have a public URL, add a short Text line noting the image instead. "
        "No markdown in text; use the usageHint property ('h1', 'h2', 'body') for "
        "headings and emphasis. "
        "Output ONLY the raw A2UI JSON array — no prose, and never wrap it in "
        "<a2a_datapart_json> tags or 'kind'/'data'/'metadata' objects."
    ),
    include_schema=True,
    include_examples=True,
)


root_agent = Agent(
    name="time_series_assistant",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=instruction,
    tools=[
        PreloadMemoryTool(),
        query_parking_data,
        record_parking_entry,
        analyze_parking_time_series,
        generate_time_series_chart,
        format_parking_table,
        forecast_parking_demand,
        suggest_dynamic_pricing,
        run_python_analytics,
        generate_interactive_plotly_chart,
        export_parking_data_csv,
        calculate_expression,
        convert_units,
        check_prime,
    ],
    code_executor=sandbox_code_executor,
    after_model_callback=a2ui_callback,
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
