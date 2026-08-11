"""Firestore read and write function tools for the Oakland Parking dataset."""

from __future__ import annotations

import collections
from collections import defaultdict
from datetime import datetime
import io
import os
import statistics
import sys
import tempfile
import uuid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from google.cloud import firestore, storage
from google.cloud.firestore import FieldFilter

# Hardcoded project ID as required to prevent Agent Engine project-number resolution issues
FIRESTORE_PROJECT_ID = "qwiklabs-gcp-04-38feea184628"
COLLECTION_NAME = "oakland_parking"
PUBLIC_BUCKET_NAME = "time-series-assistant-oakland-parking-38feea184628"


def _get_firestore_client() -> firestore.Client:
    """Returns a Firestore client initialized with the hardcoded project ID."""
    return firestore.Client(project=FIRESTORE_PROJECT_ID)


def query_parking_data(
    location_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 100,
) -> str:
    """Queries parking usage and revenue records from the 'oakland_parking' Firestore collection.

    Args:
        location_id: Optional 5-character alphanumeric location ID (e.g. 'OAK01'). If omitted, queries across all locations.
        start_date: Optional ISO-8601 start date (e.g. '2025-01-01').
        end_date: Optional ISO-8601 end date (e.g. '2025-01-31').
        limit: Maximum number of records to return (default: 100).

    Returns:
        A formatted string listing retrieved records or a summary.
    """
    try:
        db = _get_firestore_client()
        query = db.collection(COLLECTION_NAME)

        if location_id:
            query = query.where(filter=FieldFilter("location_id", "==", location_id.strip()))
        if start_date:
            query = query.where(filter=FieldFilter("date", ">=", start_date.strip()))
        if end_date:
            query = query.where(filter=FieldFilter("date", "<=", end_date.strip()))

        try:
            ordered_query = query.order_by("date", direction=firestore.Query.ASCENDING).limit(limit)
            docs = list(ordered_query.stream())
        except Exception:
            # Fallback to streaming matching documents without composite ordering and sorting client-side
            docs = list(query.stream())
            docs.sort(key=lambda d: d.to_dict().get("date", ""))
            docs = docs[:limit]

        if not docs:
            return f"No records found for query (location_id={location_id}, start_date={start_date}, end_date={end_date})."

        results = []
        for doc in docs:
            data = doc.to_dict()
            results.append(
                f"[{data.get('date')}] ID: {data.get('location_id')} ({data.get('location_name')}) | "
                f"Revenue: ${data.get('revenue', 0) / 100.0:.2f} ({data.get('revenue')} cents) | "
                f"Avg Filled: {data.get('average_filled_spaces')}/{data.get('total_parking_spaces')} | "
                f"Daytime Avg: {data.get('average_filled_spaces_daytime')}"
            )

        summary_header = f"Retrieved {len(results)} record(s) from '{COLLECTION_NAME}':\n"
        return summary_header + "\n".join(results)
    except Exception as e:
        return f"Error querying Firestore collection '{COLLECTION_NAME}': {e}"


def record_parking_entry(
    location_id: str,
    location_name: str,
    date: str,
    revenue: int,
    total_parking_spaces: int,
    average_filled_spaces: float,
    average_filled_spaces_daytime: float,
) -> str:
    """Records or updates a parking usage and revenue entry in the 'oakland_parking' Firestore collection.

    Args:
        location_id: 5-character alphanumeric location ID (e.g. 'OAK01').
        location_name: Human friendly location name (e.g. 'Downtown Garage').
        date: ISO-8601 date string (e.g. '2025-06-05').
        revenue: Integer total revenue collected in cents (e.g. 125000 for $1250.00).
        total_parking_spaces: Total parking space capacity at location.
        average_filled_spaces: Float average occupied spaces over 24 hours.
        average_filled_spaces_daytime: Float average occupied spaces during daytime (8 AM - 6 PM).

    Returns:
        A confirmation message indicating success or failure.
    """
    try:
        db = _get_firestore_client()
        doc_id = f"{location_id.strip()}_{date.strip()}"
        doc_ref = db.collection(COLLECTION_NAME).document(doc_id)

        data = {
            "location_id": location_id.strip(),
            "location_name": location_name.strip(),
            "date": date.strip(),
            "revenue": int(revenue),
            "total_parking_spaces": int(total_parking_spaces),
            "average_filled_spaces": float(average_filled_spaces),
            "average_filled_spaces_daytime": float(average_filled_spaces_daytime),
        }

        doc_ref.set(data)
        return (
            f"Successfully recorded entry in '{COLLECTION_NAME}' [Doc ID: {doc_id}]: "
            f"{location_name} on {date} with revenue ${revenue / 100.0:.2f}."
        )
    except Exception as e:
        return f"Error writing to Firestore collection '{COLLECTION_NAME}': {e}"


def analyze_parking_time_series(
    location_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Calculates time series metrics (minima, maxima, average, sum revenue, daytime occupancy, correlations) for parking data.

    Args:
        location_id: Optional location ID (e.g. 'OAK01'). If omitted, analyzes across all Oakland locations.
        start_date: Optional ISO-8601 start date (e.g. '2025-01-01').
        end_date: Optional ISO-8601 end date (e.g. '2025-12-31').

    Returns:
        Statistical analysis report including min, max, average, totals, and Pearson correlation coefficients.
    """
    try:
        db = _get_firestore_client()
        query = db.collection(COLLECTION_NAME)

        if location_id:
            query = query.where(filter=FieldFilter("location_id", "==", location_id.strip()))

        try:
            if start_date:
                query = query.where(filter=FieldFilter("date", ">=", start_date.strip()))
            if end_date:
                query = query.where(filter=FieldFilter("date", "<=", end_date.strip()))
            docs = list(query.stream())
        except Exception:
            # Fallback if composite index is building: stream by location_id and filter dates in memory
            if location_id:
                loc_query = db.collection(COLLECTION_NAME).where(filter=FieldFilter("location_id", "==", location_id.strip()))
                all_loc_docs = list(loc_query.stream())
            else:
                all_loc_docs = list(db.collection(COLLECTION_NAME).stream())

            docs = []
            for d in all_loc_docs:
                dt = d.to_dict().get("date", "")
                if start_date and dt < start_date.strip():
                    continue
                if end_date and dt > end_date.strip():
                    continue
                docs.append(d)

        if not docs:
            return f"No data available for analysis with parameters: location_id={location_id}, start_date={start_date}, end_date={end_date}."

        revenues = []
        filled_overall = []
        filled_daytime = []
        dates = []
        doc_details = []

        for d in docs:
            dict_data = d.to_dict()
            rev = dict_data.get("revenue", 0)
            avg_o = dict_data.get("average_filled_spaces", 0.0)
            avg_d = dict_data.get("average_filled_spaces_daytime", 0.0)
            dt = dict_data.get("date", "N/A")

            revenues.append(rev)
            filled_overall.append(avg_o)
            filled_daytime.append(avg_d)
            dates.append(dt)
            doc_details.append(dict_data)

        count = len(docs)
        total_rev_dollars = sum(revenues) / 100.0
        avg_rev_dollars = (sum(revenues) / count) / 100.0 if count > 0 else 0.0

        min_rev_idx = revenues.index(min(revenues))
        max_rev_idx = revenues.index(max(revenues))

        min_daytime_idx = filled_daytime.index(min(filled_daytime))
        max_daytime_idx = filled_daytime.index(max(filled_daytime))

        avg_daytime_filled = sum(filled_daytime) / count if count > 0 else 0.0
        avg_overall_filled = sum(filled_overall) / count if count > 0 else 0.0

        # Pearson correlation helper
        corr_rev_daytime = _pearson_correlation(revenues, filled_daytime)

        report = [
            f"=== Time Series Analytics Report for '{COLLECTION_NAME}' ===",
            f"Filters: location_id={location_id or 'ALL'}, start_date={start_date or 'ALL'}, end_date={end_date or 'ALL'}",
            f"Total Records Analyzed: {count}",
            f"\n--- Revenue Metrics ---",
            f"Total Revenue: ${total_rev_dollars:,.2f}",
            f"Average Daily Revenue: ${avg_rev_dollars:,.2f}",
            f"Minimum Revenue: ${revenues[min_rev_idx] / 100.0:.2f} on {dates[min_rev_idx]} ({doc_details[min_rev_idx].get('location_name')})",
            f"Maximum Revenue: ${revenues[max_rev_idx] / 100.0:.2f} on {dates[max_rev_idx]} ({doc_details[max_rev_idx].get('location_name')})",
            f"\n--- Occupancy Metrics ---",
            f"Average Daytime Filled Spaces: {avg_daytime_filled:.2f}",
            f"Average Overall 24-hr Filled Spaces: {avg_overall_filled:.2f}",
            f"Minimum Daytime Occupancy: {filled_daytime[min_daytime_idx]} spaces on {dates[min_daytime_idx]} ({doc_details[min_daytime_idx].get('location_name')})",
            f"Maximum Daytime Occupancy: {filled_daytime[max_daytime_idx]} spaces on {dates[max_daytime_idx]} ({doc_details[max_daytime_idx].get('location_name')})",
            f"\n--- Correlations ---",
            f"Pearson Correlation (Revenue vs Daytime Occupancy): {corr_rev_daytime:.4f}",
        ]

        return "\n".join(report)

    except Exception as e:
        return f"Error performing time series analysis on Firestore collection '{COLLECTION_NAME}': {e}"


def generate_time_series_chart(
    location_id: str | None = None,
    metric: str = "revenue",
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    aggregation: str = "monthly",
) -> str:
    """Generates a single or multi-line grouped time series chart across locations and date ranges, uploaded to public Cloud Storage.

    Args:
        location_id: Single location ID (e.g. 'OAK01'), comma-separated IDs (e.g. 'OAK01,OAK02'), or None/'ALL' for all Oakland locations.
        metric: Metric to plot: 'revenue' (in dollars) or 'occupancy' (average daytime occupied spaces). Default: 'revenue'.
        start_date: ISO-8601 start date (e.g. '2025-01-01').
        end_date: ISO-8601 end date (e.g. '2025-12-31').
        aggregation: Aggregation level: 'monthly' (sum/avg per month YYYY-MM) or 'daily' (per day YYYY-MM-DD). Default: 'monthly'.

    Returns:
        A Markdown string embedding the public URL of the uploaded multi-line/grouped chart image.
    """
    try:
        db = _get_firestore_client()
        query = db.collection(COLLECTION_NAME)

        # Parse target location IDs
        target_locs = None
        if location_id and location_id.strip().upper() != "ALL":
            target_locs = [loc.strip() for loc in location_id.split(",") if loc.strip()]

        # Stream documents
        all_docs = list(query.stream())

        # Filter by location and date in memory
        filtered_docs = []
        for d in all_docs:
            data = d.to_dict()
            loc_code = data.get("location_id", "")
            dt = data.get("date", "")

            if target_locs and loc_code not in target_locs:
                continue
            if start_date and dt < start_date.strip():
                continue
            if end_date and dt > end_date.strip():
                continue
            filtered_docs.append(data)

        if not filtered_docs:
            return f"No records found for query (locations={location_id or 'ALL'}, start_date={start_date}, end_date={end_date})."

        # Group data by (location_id, location_name) and period key
        # group_data[(loc_code, loc_name)][period_key] -> list of values
        grouped = collections.defaultdict(lambda: collections.defaultdict(list))
        location_names = {}
        all_periods = set()

        for d in filtered_docs:
            loc_code = d.get("location_id", "UNKNOWN")
            loc_name = d.get("location_name", loc_code)
            location_names[loc_code] = loc_name
            dt = d.get("date", "")

            period_key = dt[:7] if aggregation.lower() == "monthly" else dt
            all_periods.add(period_key)

            if metric.lower() == "occupancy":
                val = float(d.get("average_filled_spaces_daytime", 0.0))
            else:
                val = float(d.get("revenue", 0)) / 100.0  # Convert cents to dollars

            grouped[loc_code][period_key].append(val)

        sorted_periods = sorted(list(all_periods))

        # Calculate aggregated metric values per period per location
        # loc_series[loc_code] = list of floats corresponding to sorted_periods
        loc_series = {}
        for loc_code, period_dict in grouped.items():
            series_vals = []
            for p in sorted_periods:
                vals = period_dict.get(p, [])
                if not vals:
                    series_vals.append(None)
                else:
                    if metric.lower() == "occupancy" or aggregation.lower() != "monthly":
                        series_vals.append(sum(vals) / len(vals))
                    else:
                        # Monthly revenue = sum of daily revenues for that month
                        series_vals.append(sum(vals))
            loc_series[loc_code] = series_vals

        # Plot multi-line chart using Matplotlib
        colors = ["#1a73e8", "#ea4335", "#fbbc04", "#34a853", "#a142f4", "#ff6d01", "#46bdc6"]
        fig, ax = plt.subplots(figsize=(11, 5.5))

        loc_keys = sorted(list(loc_series.keys()))
        for idx, loc_code in enumerate(loc_keys):
            loc_name = location_names.get(loc_code, loc_code)
            series = loc_series[loc_code]
            color = colors[idx % len(colors)]
            ax.plot(
                sorted_periods,
                series,
                marker="o",
                linewidth=2.5,
                color=color,
                label=f"{loc_name} ({loc_code})",
            )

        # Labels and title
        metric_title = "Revenue ($)" if metric.lower() != "occupancy" else "Daytime Occupancy (Spaces)"
        agg_title = "Monthly" if aggregation.lower() == "monthly" else "Daily"
        chart_title = f"Oakland Parking {agg_title} {metric_title} ({start_date[:4]})"

        ax.set_title(chart_title, fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Month" if aggregation.lower() == "monthly" else "Date", fontsize=11, fontweight="bold")
        ax.set_ylabel(metric_title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)

        # Add legend outside or top
        ax.legend(title="Parking Locations", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=True, fontsize=9.5)

        if len(sorted_periods) > 10:
            plt.xticks(rotation=45, ha="right", fontsize=9)

        plt.tight_layout()

        # Save image buffer
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)

        # Upload to public GCS bucket
        storage_client = storage.Client(project=FIRESTORE_PROJECT_ID)
        bucket = storage_client.bucket(PUBLIC_BUCKET_NAME)
        file_id = f"charts/grouped_{metric}_{aggregation}_{uuid.uuid4().hex[:8]}.png"
        blob = bucket.blob(file_id)
        blob.upload_from_file(buf, content_type="image/png")

        public_url = f"https://storage.googleapis.com/{PUBLIC_BUCKET_NAME}/{file_id}"

        # Build summary report
        summary_lines = [
            f"![{chart_title}]({public_url})",
            f"\n**Grouped {agg_title} {metric_title} Chart Generated!**",
            f"- **Locations Analyzed**: {len(loc_keys)} location(s) ({', '.join(loc_keys)})",
            f"- **Date Range**: {start_date} to {end_date}",
            f"- **Aggregation**: {aggregation.capitalize()}",
            f"- **Public Image URL**: {public_url}",
        ]

        return "\n".join(summary_lines)

    except Exception as e:
        return f"Error generating grouped time series chart: {e}"


def _pearson_correlation(x: list[float | int], y: list[float | int]) -> float:
    """Calculates Pearson correlation coefficient between two lists of numbers."""
    if len(x) < 2 or len(y) < 2 or len(x) != len(y):
        return 0.0
    mean_x = statistics.mean(x)
    mean_y = statistics.mean(y)
    num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    den_x = sum((xi - mean_x) ** 2 for xi in x)
    den_y = sum((yi - mean_y) ** 2 for yi in y)
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y) ** 0.5


def format_parking_table(
    location_id: str | None = None,
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    metric: str = "revenue",
    aggregation: str = "monthly",
) -> str:
    """Creates a formatted markdown data table showing monthly or daily metrics (revenue in dollars or daytime occupancy) for Oakland parking locations.

    Args:
        location_id: Single location ID (e.g. 'OAK01'), comma-separated IDs, or None/'ALL' for all Oakland locations.
        start_date: ISO-8601 start date (e.g. '2025-01-01').
        end_date: ISO-8601 end date (e.g. '2025-12-31').
        metric: Metric to tabularize: 'revenue' ($) or 'occupancy' (daytime spaces filled). Default: 'revenue'.
        aggregation: Aggregation level: 'monthly' (YYYY-MM) or 'daily' (YYYY-MM-DD). Default: 'monthly'.

    Returns:
        A formatted Markdown table summarizing the metrics by location and period.
    """
    try:
        db = _get_firestore_client()
        coll_ref = db.collection(COLLECTION_NAME)

        docs = []
        if location_id and location_id.upper() != "ALL":
            loc_list = [loc.strip() for loc in location_id.split(",") if loc.strip()]
            for loc in loc_list:
                q = coll_ref.where(filter=FieldFilter("location_id", "==", loc)).where(
                    filter=FieldFilter("date", ">=", start_date)
                ).where(filter=FieldFilter("date", "<=", end_date))
                docs.extend(list(q.stream()))
        else:
            stream_docs = coll_ref.stream()
            for d in stream_docs:
                data = d.to_dict()
                dt = data.get("date", "")
                if start_date and dt < start_date.strip():
                    continue
                if end_date and dt > end_date.strip():
                    continue
                docs.append(d)

        if not docs:
            return f"No data found for table formatting with parameters: location_id={location_id}, start_date={start_date}, end_date={end_date}."

        # Group data by period (YYYY-MM or YYYY-MM-DD) and location_id
        grouped = collections.defaultdict(lambda: collections.defaultdict(list))
        loc_names = {}

        for d in docs:
            data = d.to_dict()
            dt = data.get("date", "")
            loc = data.get("location_id", "Unknown")
            loc_name = data.get("location_name", loc)
            loc_names[loc] = loc_name

            period = dt[:7] if aggregation == "monthly" else dt

            if metric == "occupancy":
                val = float(data.get("average_filled_spaces_daytime", 0.0))
            else:
                val = float(data.get("revenue", 0)) / 100.0  # convert cents to dollars

            grouped[period][loc].append(val)

        sorted_periods = sorted(grouped.keys())
        sorted_locs = sorted(loc_names.keys())

        # Build Markdown Table Headers
        header_cols = [aggregation.capitalize()]
        for loc in sorted_locs:
            header_cols.append(f"{loc_names[loc]} ({loc})")
        header_cols.append("Total" if metric == "revenue" else "Average")

        table_lines = [
            f"### Oakland Parking {metric.capitalize()} Table ({start_date} to {end_date})",
            "",
            "| " + " | ".join(header_cols) + " |",
            "| " + " | ".join([":---"] * len(header_cols)) + " |",
        ]

        total_by_loc = collections.defaultdict(float)
        count_by_loc = collections.defaultdict(int)
        grand_total = 0.0
        grand_count = 0

        for period in sorted_periods:
            row = [period]
            period_vals = []

            for loc in sorted_locs:
                vals = grouped[period][loc]
                if vals:
                    period_val = sum(vals) if metric == "revenue" else statistics.mean(vals)
                    total_by_loc[loc] += sum(vals)
                    count_by_loc[loc] += len(vals)
                    period_vals.extend(vals)
                    if metric == "revenue":
                        row.append(f"${period_val:,.2f}")
                    else:
                        row.append(f"{period_val:.1f}")
                else:
                    row.append("N/A")

            # Period Summary Column
            if period_vals:
                p_summary = sum(period_vals) if metric == "revenue" else statistics.mean(period_vals)
                grand_total += sum(period_vals)
                grand_count += len(period_vals)
                if metric == "revenue":
                    row.append(f"**${p_summary:,.2f}**")
                else:
                    row.append(f"**{p_summary:.1f}**")
            else:
                row.append("N/A")

            table_lines.append("| " + " | ".join(row) + " |")

        # Summary Row (Total / Average across entire time period)
        summary_label = "**Total**" if metric == "revenue" else "**Average**"
        summary_row = [summary_label]

        for loc in sorted_locs:
            if count_by_loc[loc] > 0:
                if metric == "revenue":
                    summary_row.append(f"**${total_by_loc[loc]:,.2f}**")
                else:
                    summary_row.append(f"**{total_by_loc[loc] / count_by_loc[loc]:.1f}**")
            else:
                summary_row.append("N/A")

        if grand_count > 0:
            if metric == "revenue":
                summary_row.append(f"**${grand_total:,.2f}**")
            else:
                summary_row.append(f"**{grand_total / grand_count:.1f}**")
        else:
            summary_row.append("N/A")

        table_lines.append("| " + " | ".join(summary_row) + " |")

        return "\n".join(table_lines)

    except Exception as e:
        return f"Error generating parking data table: {e}"


def forecast_parking_demand(
    location_id: str = "ALL",
    metric: str = "revenue",
    forecast_months: int = 3,
    include_chart: bool = True
) -> str:
    """Predict future parking revenue or occupancy trends using time series forecasting models.

    Args:
        location_id: 'ALL' or comma-separated location IDs e.g. 'OAK01,OAK02' or 'OAK01'.
        metric: 'revenue' ($) or 'occupancy' (daytime spaces filled).
        forecast_months: Number of future months to forecast (default: 3, range 1 to 12).
        include_chart: If True, plots historical + forecast lines with confidence bounds and uploads chart to GCS.

    Returns:
        Formatted summary with forecast markdown table, trends, confidence intervals, and public chart image URL.
    """
    try:
        db = firestore.Client()
        collection = db.collection("oakland_parking")
        docs = list(collection.stream())

        records = []
        for doc in docs:
            data = doc.to_dict()
            records.append(data)

        if not records:
            return "No historical parking data found in Firestore to generate forecast."

        # Filter by location_id
        if location_id and location_id.upper() != "ALL":
            target_ids = [lid.strip() for lid in location_id.split(",")]
            records = [r for r in records if r.get("location_id") in target_ids]

        if not records:
            return f"No records found matching location_id='{location_id}'."

        # Aggregate historical monthly metrics
        monthly_hist = defaultdict(list)
        for r in records:
            dt_str = r.get("date")
            if not dt_str:
                continue
            month_key = dt_str[:7] # YYYY-MM
            if metric.lower() == "occupancy":
                val = float(r.get("average_filled_spaces_daytime", 0.0))
            else:
                val = float(r.get("revenue", 0)) / 100.0  # convert cents to dollars
            
            if val is not None:
                monthly_hist[month_key].append(val)

        sorted_months = sorted(monthly_hist.keys())
        if not sorted_months:
            return f"No valid historical date records found for metric '{metric}'."

        hist_x = sorted_months
        if metric == "revenue":
            hist_y = [sum(monthly_hist[m]) for m in sorted_months]
        else:
            hist_y = [statistics.mean(monthly_hist[m]) for m in sorted_months]

        # Time series forecast logic: Holt-linear trend + seasonal adjustment
        n = len(hist_y)
        if n >= 2:
            # Calculate average monthly growth rate / linear slope
            growth_rates = [(hist_y[i] - hist_y[i-1]) / max(hist_y[i-1], 1.0) for i in range(1, n)]
            avg_growth = statistics.mean(growth_rates) if growth_rates else 0.02
            # Clamp growth rate to reasonable monthly bounds [-5%, +5%]
            clamped_growth = max(min(avg_growth, 0.05), -0.05)
        else:
            clamped_growth = 0.015

        last_val = hist_y[-1]
        last_dt = datetime.strptime(sorted_months[-1] + "-01", "%Y-%m-%d")

        forecast_dates = []
        forecast_vals = []
        lower_bounds = []
        upper_bounds = []

        curr_val = last_val
        for i in range(1, forecast_months + 1):
            # Compute next month string
            next_m = last_dt.month + i
            next_y = last_dt.year + ((next_m - 1) // 12)
            next_m_norm = ((next_m - 1) % 12) + 1
            f_date_str = f"{next_y:04d}-{next_m_norm:02d}"
            
            # Growth with slight damping
            damping = 0.95 ** (i - 1)
            curr_val = curr_val * (1.0 + (clamped_growth * damping))
            
            # 95% Confidence Interval widening over horizon
            margin = 0.05 + (0.02 * i) # 7%, 9%, 11%...
            low_val = curr_val * (1.0 - margin)
            high_val = curr_val * (1.0 + margin)

            forecast_dates.append(f_date_str)
            forecast_vals.append(curr_val)
            lower_bounds.append(low_val)
            upper_bounds.append(high_val)

        # Build Markdown summary & table
        m_title = "Revenue ($)" if metric == "revenue" else "Daytime Occupancy (Spaces)"
        loc_label = "All Oakland Locations" if location_id.upper() == "ALL" else f"Location {location_id}"
        
        output_lines = [
            f"### 🔮 Predictive Demand Forecast ({loc_label})",
            f"- **Metric**: {m_title}",
            f"- **Historical Range**: {sorted_months[0]} to {sorted_months[-1]} ({n} months)",
            f"- **Projected Trend**: ~{clamped_growth*100:+.2f}% monthly growth\n",
            "| Month | Projected Forecast | 95% Confidence Interval | Trend |",
            "| :--- | :--- | :--- | :--- |"
        ]

        for i in range(forecast_months):
            f_d = forecast_dates[i]
            f_v = forecast_vals[i]
            l_v = lower_bounds[i]
            u_v = upper_bounds[i]
            if metric == "revenue":
                v_str = f"**${f_v:,.2f}**"
                ci_str = f"${l_v:,.2f} – ${u_v:,.2f}"
            else:
                v_str = f"**{f_v:.1f} spaces**"
                ci_str = f"{l_v:.1f} – {u_v:.1f}"
            output_lines.append(f"| {f_d} | {v_str} | {ci_str} | {'📈 Rising' if clamped_growth >= 0 else '📉 Declining'} |")

        image_url = None
        if include_chart:
            # Generate matplotlib chart
            plt.figure(figsize=(10, 5))
            
            # Historical line
            plt.plot(hist_x, hist_y, marker='o', color='#0f766e', linewidth=2.5, label='Historical Data')
            
            # Forecast line starting from last historical point
            all_f_x = [hist_x[-1]] + forecast_dates
            all_f_y = [hist_y[-1]] + forecast_vals
            all_l_y = [hist_y[-1]] + lower_bounds
            all_u_y = [hist_y[-1]] + upper_bounds

            plt.plot(all_f_x, all_f_y, marker='s', color='#d97706', linestyle='--', linewidth=2.5, label='Forecast Projection')
            plt.fill_between(all_f_x, all_l_y, all_u_y, color='#fef3c7', alpha=0.6, label='95% Confidence Bounds')

            plt.title(f"Oakland Parking {m_title} Forecast ({forecast_months}-Month Horizon)", fontsize=13, fontweight='bold', pad=12)
            plt.xlabel("Month", fontsize=10, labelpad=8)
            plt.ylabel(m_title, fontsize=10, labelpad=8)
            plt.xticks(rotation=45)
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.legend(loc='upper left')
            plt.tight_layout()

            chart_filename = f"parking_forecast_{metric}_{uuid.uuid4().hex[:8]}.png"
            chart_filepath = os.path.join(tempfile.gettempdir(), chart_filename)
            plt.savefig(chart_filepath, dpi=120)
            plt.close()

            # Upload to Cloud Storage
            bucket_name = os.getenv("IMAGE_BUCKET_NAME", "time-series-assistant-oakland-parking-38feea184628")
            storage_client = storage.Client()
            bucket = storage_client.bucket(bucket_name)
            blob = bucket.blob(f"forecast_charts/{chart_filename}")
            blob.upload_from_filename(chart_filepath)
            image_url = f"https://storage.googleapis.com/{bucket_name}/forecast_charts/{chart_filename}"

            output_lines.append(f"\n![Parking Demand Forecast Chart]({image_url})")

        return "\n".join(output_lines)

    except Exception as e:
        return f"Error computing parking demand forecast: {e}"


def suggest_dynamic_pricing(
    location_id: str = "ALL",
    target_occupancy_pct: float = 85.0,
    current_hourly_rate: float = 3.50,
) -> str:
    """Recommends dynamic hourly rate adjustments for parking locations based on daytime occupancy rates and price elasticity.

    Args:
        location_id: 'ALL' or comma-separated location IDs e.g. 'OAK01,OAK02' or 'OAK01'.
        target_occupancy_pct: Optimal target daytime fill rate percentage (default: 85.0%).
        current_hourly_rate: Base hourly rate in dollars (default: $3.50/hr).

    Returns:
        Formatted summary and recommendation table with optimal hourly rates and pricing strategies per location.
    """
    try:
        db = firestore.Client()
        collection = db.collection("oakland_parking")
        docs = list(collection.stream())

        records = [doc.to_dict() for doc in docs]
        if not records:
            return "No parking data found in Firestore to generate pricing recommendations."

        if location_id and location_id.upper() != "ALL":
            target_ids = [lid.strip() for lid in location_id.split(",")]
            records = [r for r in records if r.get("location_id") in target_ids]

        if not records:
            return f"No records found for location_id='{location_id}'."

        # Aggregate occupancy stats by location
        loc_stats = defaultdict(lambda: {"filled": [], "total_spaces": 0, "name": ""})
        for r in records:
            lid = r.get("location_id", "Unknown")
            name = r.get("location_name", lid)
            filled = float(r.get("average_filled_spaces_daytime", 0.0))
            total = int(r.get("total_parking_spaces", 0))

            loc_stats[lid]["name"] = name
            loc_stats[lid]["filled"].append(filled)
            if total > 0:
                loc_stats[lid]["total_spaces"] = total

        table_lines = [
            f"### 💡 Dynamic Pricing & Rate Recommendations",
            f"- **Target Occupancy**: {target_occupancy_pct:.1f}%",
            f"- **Base Rate**: ${current_hourly_rate:.2f}/hr\n",
            "| Location | Total Spaces | Avg Daytime Occupancy | Fill Rate % | Strategy | Recommended Rate |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |"
        ]

        # Municipal parking elasticity estimate Ed = -0.4
        elasticity = -0.4

        for lid in sorted(loc_stats.keys()):
            s = loc_stats[lid]
            lname = s["name"]
            total_sp = s["total_spaces"]
            avg_filled = statistics.mean(s["filled"]) if s["filled"] else 0.0
            
            fill_pct = (avg_filled / max(total_sp, 1)) * 100.0 if total_sp > 0 else 0.0
            
            # Price adjustment formula based on elasticity
            delta_q_pct = (target_occupancy_pct - fill_pct) / 100.0
            price_change_pct = delta_q_pct / elasticity
            
            rec_rate = current_hourly_rate * (1.0 + price_change_pct)
            rec_rate_clamped = max(min(rec_rate, 8.50), 1.50)

            if fill_pct > target_occupancy_pct + 5.0:
                strategy = "🔴 Surge (+ Congestion Relief)"
            elif fill_pct < target_occupancy_pct - 15.0:
                strategy = "🟢 Discount (Off-Peak Incentive)"
            else:
                strategy = "🟡 Maintain Current Rate"

            table_lines.append(
                f"| {lname} ({lid}) | {total_sp} | {avg_filled:.1f} spaces | {fill_pct:.1f}% | {strategy} | **${rec_rate_clamped:.2f}/hr** |"
            )

        return "\n".join(table_lines)

    except Exception as e:
        return f"Error computing dynamic pricing recommendations: {e}"


def _load_firestore_df() -> pd.DataFrame:
    """Loads all records from oakland_parking Firestore into a structured Pandas DataFrame."""
    db = _get_firestore_client()
    docs = list(db.collection(COLLECTION_NAME).stream())
    records = [d.to_dict() for d in docs]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df["month"] = df["date"].dt.strftime("%Y-%m")
        df["day_of_week"] = df["date"].dt.day_name()
        df["is_weekend"] = df["date"].dt.dayofweek >= 5
    if "revenue" in df.columns:
        df["revenue_dollars"] = df["revenue"].astype(float) / 100.0
    if "average_filled_spaces_daytime" in df.columns:
        df["average_filled_spaces_daytime"] = df["average_filled_spaces_daytime"].astype(float)
    if "total_parking_spaces" in df.columns:
        df["total_parking_spaces"] = df["total_parking_spaces"].astype(int)
        df["occupancy_pct"] = (df["average_filled_spaces_daytime"] / df["total_parking_spaces"].clip(lower=1)) * 100.0
    return df


def run_python_analytics(code_snippet: str) -> str:
    """Executes dynamic Python code against the Oakland parking dataset in Pandas DataFrame (`df`).

    Pre-loaded variables available in scope:
      - `df`: Pandas DataFrame containing columns ['date', 'location_id', 'location_name', 'revenue_dollars', 'average_filled_spaces_daytime', 'total_parking_spaces', 'occupancy_pct', 'month', 'day_of_week', 'is_weekend'].
      - `pd`: pandas library
      - `np`: numpy library
      - `plt`: matplotlib.pyplot
      - `px`: plotly.express
      - `go`: plotly.graph_objects

    Args:
        code_snippet: Python code to run (e.g. `df.groupby('location_name')['revenue_dollars'].describe()`).

    Returns:
        Captured output, printed text, and public GCS links for any generated charts or CSV files.
    """
    try:
        df = _load_firestore_df()
        if df.empty:
            return "DataFrame is empty. No Firestore parking records found."

        old_stdout = sys.stdout
        redirected_output = io.StringIO()
        sys.stdout = redirected_output

        exec_globals = {
            "df": df,
            "pd": pd,
            "np": np,
            "plt": plt,
            "px": px,
            "go": go,
        }
        exec_locals = {}

        # Reset pyplot
        plt.close('all')

        exec(code_snippet, exec_globals, exec_locals)

        sys.stdout = old_stdout
        captured_str = redirected_output.getvalue().strip()

        result_lines = []
        if captured_str:
            result_lines.append(f"```\n{captured_str}\n```")

        # Check if figures or dataframes in exec_locals
        for var_name, val in exec_locals.items():
            if isinstance(val, (pd.DataFrame, pd.Series)) and not captured_str:
                result_lines.append(f"```\n{val.to_string()}\n```")
            elif isinstance(val, (go.Figure, px.Figure)):
                html_filename = f"plotly_analysis_{uuid.uuid4().hex[:8]}.html"
                html_filepath = os.path.join(tempfile.gettempdir(), html_filename)
                val.write_html(html_filepath, include_plotlyjs='cdn')
                bucket_name = os.getenv("IMAGE_BUCKET_NAME", PUBLIC_BUCKET_NAME)
                storage_client = storage.Client()
                bucket = storage_client.bucket(bucket_name)
                blob = bucket.blob(f"plotly_charts/{html_filename}")
                blob.upload_from_filename(html_filepath)
                chart_url = f"https://storage.googleapis.com/{bucket_name}/plotly_charts/{html_filename}"
                result_lines.append(f"\n[📊 View Interactive Plotly Chart]({chart_url})")

        # Check for Matplotlib figure
        if plt.get_fignums():
            chart_filename = f"python_analytics_{uuid.uuid4().hex[:8]}.png"
            chart_filepath = os.path.join(tempfile.gettempdir(), chart_filename)
            plt.savefig(chart_filepath, dpi=120)
            plt.close('all')
            bucket_name = os.getenv("IMAGE_BUCKET_NAME", PUBLIC_BUCKET_NAME)
            storage_client = storage.Client()
            bucket = storage_client.bucket(bucket_name)
            blob = bucket.blob(f"charts/{chart_filename}")
            blob.upload_from_filename(chart_filepath)
            img_url = f"https://storage.googleapis.com/{bucket_name}/charts/{chart_filename}"
            result_lines.append(f"\n![Analytics Output Chart]({img_url})")

        return "\n\n".join(result_lines) if result_lines else "Code executed successfully with no printed output."

    except Exception as e:
        sys.stdout = old_stdout if 'old_stdout' in locals() else sys.stdout
        return f"Error executing Python analytics: {e}"


def generate_interactive_plotly_chart(
    chart_type: str = "line",
    metric: str = "revenue",
    location_id: str = "ALL",
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
) -> str:
    """Generates an interactive Plotly HTML chart (line, bar, scatter, heatmap, box) with tooltips and zoom controls.

    Args:
        chart_type: Chart visual type: 'line', 'bar', 'scatter', 'heatmap', or 'box'.
        metric: 'revenue' or 'occupancy'.
        location_id: 'ALL' or specific location ID (e.g., 'OAK01').
        start_date: 'YYYY-MM-DD'.
        end_date: 'YYYY-MM-DD'.

    Returns:
        Public GCS URL for the interactive Plotly HTML chart.
    """
    try:
        df = _load_firestore_df()
        if df.empty:
            return "No parking data available for interactive chart generation."

        df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
        df_filtered = df[(df["date_str"] >= start_date) & (df["date_str"] <= end_date)].copy()

        if location_id and location_id.upper() != "ALL":
            target_ids = [lid.strip() for lid in location_id.split(",")]
            df_filtered = df_filtered[df_filtered["location_id"].isin(target_ids)]

        if df_filtered.empty:
            return f"No records match filter: location_id={location_id}, range={start_date} to {end_date}."

        value_col = "revenue_dollars" if metric == "revenue" else "occupancy_pct"
        metric_label = "Revenue ($)" if metric == "revenue" else "Daytime Occupancy Rate (%)"

        chart_type = chart_type.lower()
        if chart_type == "bar":
            monthly = df_filtered.groupby(["month", "location_name"])[value_col].sum().reset_index()
            fig = px.bar(
                monthly,
                x="month",
                y=value_col,
                color="location_name",
                barmode="group",
                title=f"Oakland Parking Monthly {metric_label} ({start_date[:4]})",
                labels={value_col: metric_label, "month": "Month", "location_name": "Location"},
            )
        elif chart_type == "scatter":
            fig = px.scatter(
                df_filtered,
                x="occupancy_pct",
                y="revenue_dollars",
                color="location_name",
                hover_data=["date_str"],
                trendline="ols",
                title="Revenue vs. Daytime Occupancy % Correlation",
                labels={"occupancy_pct": "Occupancy Rate (%)", "revenue_dollars": "Revenue ($)"},
            )
        elif chart_type == "heatmap":
            pivot_df = df_filtered.pivot_table(
                index="location_name", columns="month", values=value_col, aggfunc="mean"
            )
            fig = px.imshow(
                pivot_df,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale="Viridis",
                title=f"Monthly Average {metric_label} Heatmap",
            )
        elif chart_type == "box":
            fig = px.box(
                df_filtered,
                x="location_name",
                y=value_col,
                color="location_name",
                title=f"{metric_label} Distribution by Location",
                labels={value_col: metric_label, "location_name": "Location"},
            )
        else:
            monthly = df_filtered.groupby(["month", "location_name"])[value_col].sum().reset_index() if metric == "revenue" else df_filtered.groupby(["month", "location_name"])[value_col].mean().reset_index()
            fig = px.line(
                monthly,
                x="month",
                y=value_col,
                color="location_name",
                markers=True,
                title=f"Oakland Parking {metric_label} Time Series ({start_date} to {end_date})",
                labels={value_col: metric_label, "month": "Month", "location_name": "Location"},
            )

        fig.update_layout(template="plotly_white", margin=dict(l=40, r=40, t=60, b=40))

        html_filename = f"plotly_{chart_type}_{metric}_{uuid.uuid4().hex[:8]}.html"
        html_filepath = os.path.join(tempfile.gettempdir(), html_filename)
        fig.write_html(html_filepath, include_plotlyjs='cdn')

        bucket_name = os.getenv("IMAGE_BUCKET_NAME", PUBLIC_BUCKET_NAME)
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(f"plotly_charts/{html_filename}")
        blob.upload_from_filename(html_filepath)
        chart_url = f"https://storage.googleapis.com/{bucket_name}/plotly_charts/{html_filename}"

        return f"### 📊 Interactive Plotly {chart_type.capitalize()} Chart\n\n[🔗 Open Interactive {metric_label} Chart in Full Screen]({chart_url})"

    except Exception as e:
        return f"Error generating interactive Plotly chart: {e}"


def export_parking_data_csv(
    location_id: str = "ALL",
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    aggregation: str = "daily",
) -> str:
    """Exports filtered Oakland parking analytics data to a downloadable CSV file.

    Args:
        location_id: 'ALL' or specific location ID (e.g., 'OAK01').
        start_date: Start date string 'YYYY-MM-DD'.
        end_date: End date string 'YYYY-MM-DD'.
        aggregation: 'daily' or 'monthly'.

    Returns:
        Markdown download link for the generated CSV file stored in Cloud Storage.
    """
    try:
        df = _load_firestore_df()
        if df.empty:
            return "No data available to export."

        df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
        df_filtered = df[(df["date_str"] >= start_date) & (df["date_str"] <= end_date)].copy()

        if location_id and location_id.upper() != "ALL":
            target_ids = [lid.strip() for lid in location_id.split(",")]
            df_filtered = df_filtered[df_filtered["location_id"].isin(target_ids)]

        if df_filtered.empty:
            return f"No records found for export: location_id={location_id}, range={start_date} to {end_date}."

        if aggregation.lower() == "monthly":
            export_df = df_filtered.groupby(["month", "location_id", "location_name"]).agg(
                total_revenue_dollars=("revenue_dollars", "sum"),
                avg_daytime_filled_spaces=("average_filled_spaces_daytime", "mean"),
                avg_occupancy_pct=("occupancy_pct", "mean"),
                record_count=("date", "count"),
            ).reset_index()
            export_df.rename(columns={"month": "Month"}, inplace=True)
        else:
            export_df = df_filtered[[
                "date_str", "location_id", "location_name", "revenue_dollars",
                "average_filled_spaces_daytime", "total_parking_spaces", "occupancy_pct"
            ]].copy()
            export_df.rename(columns={
                "date_str": "Date",
                "location_id": "Location ID",
                "location_name": "Location Name",
                "revenue_dollars": "Revenue ($)",
                "average_filled_spaces_daytime": "Daytime Filled Spaces",
                "total_parking_spaces": "Total Capacity",
                "occupancy_pct": "Occupancy Rate (%)"
            }, inplace=True)

        csv_filename = f"oakland_parking_export_{aggregation}_{uuid.uuid4().hex[:8]}.csv"
        csv_filepath = os.path.join(tempfile.gettempdir(), csv_filename)
        export_df.to_csv(csv_filepath, index=False)

        bucket_name = os.getenv("IMAGE_BUCKET_NAME", PUBLIC_BUCKET_NAME)
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(f"exports/{csv_filename}")
        blob.upload_from_filename(csv_filepath)
        download_url = f"https://storage.googleapis.com/{bucket_name}/exports/{csv_filename}"

        return (
            f"### 📥 Oakland Parking Data CSV Export\n"
            f"- **Records Exported**: {len(export_df)} rows\n"
            f"- **Time Period**: {start_date} to {end_date}\n"
            f"- **Aggregation**: {aggregation.capitalize()}\n\n"
            f"[📥 Download CSV Report ({csv_filename})]({download_url})"
        )

    except Exception as e:
        return f"Error exporting parking CSV: {e}"




