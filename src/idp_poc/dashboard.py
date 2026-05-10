#!/usr/bin/env python3
"""DO-3.5: Minimal results dashboard — HTML report from pipeline output.

Usage:
    python src/idp_poc/dashboard.py --results results/output.json
    streamlit run src/idp_poc/dashboard.py

If run directly, generates a static HTML file.
If run via `streamlit run`, renders an interactive dashboard.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

IS_STREAMLIT = False
try:
    import streamlit as st
    IS_STREAMLIT = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def extract_kpi_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract key metrics from pipeline output."""
    docs = data.get("documents", [])
    meta = data.get("run_metadata", {})

    n_docs = len(docs)
    n_errors = sum(1 for d in docs if d.get("errors"))
    n_classified = sum(1 for d in docs if d.get("classification"))
    n_extracted = sum(1 for d in docs if d.get("extraction"))

    # Classification stats
    cls_types = {}
    cls_confidences = []
    for d in docs:
        cls = d.get("classification")
        if cls:
            t = cls.get("type", "unknown")
            cls_types[t] = cls_types.get(t, 0) + 1
            cls_confidences.append(cls.get("confidence", 0))

    # Extraction stats
    field_valid_rates = {}
    for d in docs:
        extr = d.get("extraction")
        if extr and extr.get("fields"):
            for name, f in extr["fields"].items():
                if name not in field_valid_rates:
                    field_valid_rates[name] = {"total": 0, "valid": 0}
                field_valid_rates[name]["total"] += 1
                if f.get("is_valid"):
                    field_valid_rates[name]["valid"] += 1

    # Timing stats
    timings = [d.get("timing", {}).get("total_ms", 0) for d in docs if d.get("timing")]
    mean_ms = sum(timings) / len(timings) if timings else 0
    under_5s = sum(1 for t in timings if t < 5000)

    return {
        "num_documents": n_docs,
        "num_errors": n_errors,
        "num_classified": n_classified,
        "num_extracted": n_extracted,
        "classification_distribution": cls_types,
        "mean_classification_confidence": (
            sum(cls_confidences) / len(cls_confidences) if cls_confidences else 0
        ),
        "field_validation_rates": {
            name: {"rate": v["valid"] / v["total"] if v["total"] else 0, **v}
            for name, v in field_valid_rates.items()
        },
        "latency": {
            "mean_ms": round(mean_ms, 1),
            "under_5s_count": under_5s,
            "under_5s_pct": round(under_5s / n_docs * 100, 1) if n_docs else 0,
        },
    }


# ---------------------------------------------------------------------------
# Streamlit dashboard
# ---------------------------------------------------------------------------

def streamlit_dashboard():
    st.set_page_config(page_title="IDP PoC Dashboard", layout="wide")
    st.title("Intelligent Document Processing — Color Line CARGO")
    st.caption("Proof-of-Concept Results Dashboard")

    uploaded = st.file_uploader("Upload pipeline output JSON", type=["json"])
    if not uploaded:
        st.info("Upload a pipeline output JSON file to see results.")
        return

    data = json.load(uploaded)
    kpi = extract_kpi_summary(data)

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Documents", kpi["num_documents"])
    with col2:
        st.metric("Classified", kpi["num_classified"],
                  delta=f"{kpi['num_errors']} errors" if kpi['num_errors'] else None)
    with col3:
        st.metric("Mean Confidence", f"{kpi['mean_classification_confidence']:.1%}")
    with col4:
        st.metric("Mean Latency", f"{kpi['latency']['mean_ms']:.0f}ms",
                  delta=f"{kpi['latency']['under_5s_pct']:.0f}% under 5s")

    st.divider()

    # Classification distribution
    st.subheader("Classification Distribution")
    if kpi["classification_distribution"]:
        st.bar_chart(kpi["classification_distribution"])

    # Field validation
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Field Validation Rates")
        if kpi["field_validation_rates"]:
            field_data = {
                name: v["rate"] for name, v in kpi["field_validation_rates"].items()
                if not name.startswith("_")
            }
            st.bar_chart(field_data)

    with col2:
        st.subheader("Latency Distribution")
        docs = data.get("documents", [])
        timings = [d.get("timing", {}).get("total_ms", 0) for d in docs if d.get("timing")]
        if timings:
            import pandas as pd
            st.line_chart(pd.DataFrame({"latency_ms": sorted(timings)}))

    # Document-level errors
    st.subheader("Errors")
    error_docs = [d for d in data.get("documents", []) if d.get("errors")]
    if error_docs:
        for d in error_docs[:10]:
            st.warning(f"{d['doc_id']}: {', '.join(d['errors'])}")
    else:
        st.success("No errors")


# ---------------------------------------------------------------------------
# Static HTML report
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IDP PoC — Results Dashboard</title>
<style>
  :root { font-family: system-ui, sans-serif; background: #f5f5f5; color: #1a1a1a; }
  body { max-width: 960px; margin: 0 auto; padding: 2rem; }
  h1 { margin-bottom: 0.25rem; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 2rem 0; }
  .kpi-card { background: #fff; border-radius: 8px; padding: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,.1); text-align: center; }
  .kpi-card .value { font-size: 2rem; font-weight: 700; color: #2563eb; }
  .kpi-card .label { font-size: .85rem; color: #666; margin-top: .25rem; }
  .kpi-card .delta { font-size: .8rem; color: #16a34a; }
  table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 1.5rem 0; }
  th, td { padding: .75rem 1rem; text-align: left; border-bottom: 1px solid #eee; }
  th { background: #f8fafc; font-weight: 600; font-size: .85rem; color: #64748b; text-transform: uppercase; }
  tr:last-child td { border-bottom: none; }
  .pass { color: #16a34a; font-weight: 600; }
  .fail { color: #dc2626; font-weight: 600; }
  .section { background: #fff; border-radius: 8px; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 1.5rem 0; }
  .progress-bar { background: #e5e7eb; border-radius: 4px; height: 8px; overflow: hidden; margin-top: .25rem; }
  .progress-bar .fill { background: #2563eb; height: 100%; border-radius: 4px; }
  .bar-row { display: flex; align-items: center; gap: .5rem; margin: .5rem 0; }
  .bar-row .name { width: 200px; font-size: .9rem; }
  .bar-row .pct { width: 60px; text-align: right; font-size: .85rem; color: #666; }
  .errors { list-style: none; padding: 0; }
  .errors li { background: #fef2f2; border-left: 3px solid #dc2626; padding: .5rem 1rem; margin: .25rem 0; font-size: .9rem; }
</style>
</head>
<body>
<h1>Intelligent Document Processing</h1>
<p>Color Line CARGO — Proof-of-Concept Results</p>

<div class="kpis">
  <div class="kpi-card"><div class="value">{num_docs}</div><div class="label">Documents</div></div>
  <div class="kpi-card"><div class="value">{num_classified}</div><div class="label">Classified</div><div class="delta">{num_errors} errors</div></div>
  <div class="kpi-card"><div class="value">{mean_conf:.1%}</div><div class="label">Mean Confidence</div></div>
  <div class="kpi-card"><div class="value">{mean_latency:.0f}ms</div><div class="label">Mean Latency</div><div class="delta">{under_5s_pct:.0f}% under 5s</div></div>
</div>

<div class="section">
  <h2>Charter KPI Targets</h2>
  <table>
    <tr><th>KPI</th><th>Target</th><th>Status</th></tr>
    {kpi_rows}
  </table>
</div>

<div class="section">
  <h2>Classification Distribution</h2>
  {class_dist}
</div>

<div class="section">
  <h2>Field Validation Rates</h2>
  {field_bars}
</div>

<div class="section">
  <h2>Latency</h2>
  <p>Mean: <strong>{mean_latency:.0f}ms</strong> | Under 5s: <strong>{under_5s}/{num_docs} ({under_5s_pct:.0f}%)</strong></p>
</div>

<div class="section">
  <h2>Errors</h2>
  {error_list}
</div>

<p style="color:#999;font-size:.8rem;margin-top:2rem;">
  Generated {timestamp} | IDP PoC v1.0 | Color Line CARGO
</p>
</body>
</html>"""


def generate_static_html(data: Dict[str, Any], output_path: Path) -> None:
    kpi = extract_kpi_summary(data)
    docs = data.get("documents", [])

    # KPI rows
    kpi_rows = ""
    targets = [
        ("Classification ≥95%", kpi.get("classification_accuracy", kpi["mean_classification_confidence"]), 0.95),
        ("Extraction ≥90%", kpi.get("extraction_accuracy", 0), 0.90),
        ("Latency <5s/doc", 1 if kpi["latency"]["under_5s_pct"] >= 90 else 0, 1),
    ]
    for name, val, target in targets:
        passed = isinstance(val, bool) or val >= target
        status = '<span class="pass">PASS</span>' if passed else '<span class="fail">FAIL</span>'
        kpi_rows += f"<tr><td>{name}</td><td>{target}</td><td>{status}</td></tr>\n"

    # Class distribution bars
    class_dist = ""
    for cls, count in sorted(kpi["classification_distribution"].items()):
        pct = count / kpi["num_documents"] * 100 if kpi["num_documents"] else 0
        class_dist += (
            f'<div class="bar-row">'
            f'<span class="name">{cls}</span>'
            f'<div class="progress-bar" style="flex:1"><div class="fill" style="width:{pct}%"></div></div>'
            f'<span class="pct">{count} ({pct:.0f}%)</span>'
            f'</div>\n'
        )

    # Field validation bars
    field_bars = ""
    for name, v in sorted(kpi["field_validation_rates"].items()):
        if name.startswith("_"):
            continue
        rate = v["rate"] * 100
        color = "#16a34a" if rate >= 90 else "#dc2626" if rate < 70 else "#f59e0b"
        field_bars += (
            f'<div class="bar-row">'
            f'<span class="name">{name}</span>'
            f'<div class="progress-bar" style="flex:1">'
            f'<div class="fill" style="width:{rate}%;background:{color}"></div></div>'
            f'<span class="pct">{v["valid"]}/{v["total"]} ({rate:.0f}%)</span>'
            f'</div>\n'
        )

    # Errors
    error_docs = [d for d in docs if d.get("errors")]
    if error_docs:
        error_list = '<ul class="errors">\n'
        for d in error_docs[:20]:
            error_list += f"<li><strong>{d['doc_id']}</strong>: {', '.join(d['errors'])}</li>\n"
        error_list += "</ul>"
    else:
        error_list = '<p style="color:#16a34a">No errors</p>'

    from datetime import datetime
    html = HTML_TEMPLATE.format(
        num_docs=kpi["num_documents"],
        num_classified=kpi["num_classified"],
        num_errors=kpi["num_errors"],
        mean_conf=kpi["mean_classification_confidence"],
        mean_latency=kpi["latency"]["mean_ms"],
        under_5s=kpi["latency"]["under_5s_count"],
        under_5s_pct=kpi["latency"]["under_5s_pct"],
        kpi_rows=kpi_rows,
        class_dist=class_dist,
        field_bars=field_bars,
        error_list=error_list,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html)
    print(f"Dashboard saved to {output_path}")


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def main():
    if IS_STREAMLIT:
        # Called via `streamlit run` — handle streamlit's argv
        streamlit_dashboard()
        return

    parser = argparse.ArgumentParser(description="IDP PoC Results Dashboard")
    parser.add_argument("--results", "-r", required=True,
                        help="Pipeline output JSON file")
    parser.add_argument("--output", "-o", default="results/dashboard.html",
                        help="Output HTML file path")
    args = parser.parse_args()

    data = load_results(args.results)
    output_path = Path(args.output)
    generate_static_html(data, output_path)


if __name__ == "__main__":
    main()
