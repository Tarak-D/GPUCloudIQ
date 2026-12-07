import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from gpucloudiq.dataset import RESOURCE_FEATURES
from gpucloudiq.models import load_model
from gpucloudiq.service import (
    DEFAULT_DATASET,
    DEFAULT_MODELS,
    CapacityScenarioRequest,
    calculate_capacity_scenario,
    dataset_summary,
    load_prepared_dataset,
)


PAGE_NAMES = [
    "Fleet Overview",
    "Resource Analytics",
    "Workload Intelligence",
    "Predictive Analysis",
    "Capacity Planning",
]
ROLE_COLORS = {"CN": "#4f9cf9", "HN": "#39c6a5"}
RESOURCE_LABELS = {
    "cpu_request": "CPU request (trace units)",
    "memory_request": "Memory request (trace units)",
    "rdma_request": "RDMA request (trace units)",
    "disk_request": "Disk request (trace units)",
}
CHART_CONFIG = {"displayModeBar": False, "responsive": True}


st.set_page_config(
    page_title="GPUCloudIQ | GPU Infrastructure Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --canvas: #07111f;
        --panel: #0c1929;
        --panel-raised: #102137;
        --border: #1b2d42;
        --text: #e6edf7;
        --muted: #9aabc0;
        --accent: #55a5ff;
        --teal: #39c6a5;
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                     BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--canvas);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, .88);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        background: #091523;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label {
        color: var(--muted);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .45rem .55rem;
        border-radius: 9px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #102137;
        color: var(--text);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: .7rem;
        margin: .15rem 0 1.5rem;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 2.45rem;
        height: 2.45rem;
        border: 1px solid #27517d;
        border-radius: 11px;
        background: linear-gradient(145deg, #17375a, #10243b);
        color: #83c2ff;
        font-size: 1.15rem;
    }
    .brand-name {
        color: var(--text);
        font-size: 1.03rem;
        font-weight: 720;
        letter-spacing: -.025em;
    }
    .brand-subtitle {
        color: var(--muted);
        font-size: .72rem;
        margin-top: .12rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.8rem 2rem;
        border: 1px solid #1b3857;
        border-radius: 18px;
        background:
            radial-gradient(ellipse at 86% 0%, rgba(52, 124, 191, .22), transparent 38%),
            linear-gradient(115deg, #0d1d30 0%, #102844 55%, #102238 100%);
        margin-bottom: 1.2rem;
    }
    .hero-eyebrow, .section-eyebrow {
        color: #75b9ff;
        font-size: .7rem;
        font-weight: 750;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .hero h1 {
        color: #f2f7ff;
        font-size: clamp(2rem, 3.4vw, 2.8rem);
        font-weight: 740;
        letter-spacing: -.055em;
        line-height: 1.1;
        margin: .55rem 0 .45rem;
    }
    .hero p {
        color: #b6c8dc;
        font-size: .98rem;
        margin: 0;
        max-width: 760px;
    }
    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: .5rem;
        margin-top: 1.25rem;
    }
    .hero-tag {
        border: 1px solid #294965;
        border-radius: 999px;
        background: rgba(6, 18, 31, .38);
        color: #c5d9ec;
        font-size: .72rem;
        padding: .35rem .7rem;
    }
    .scope-note {
        border: 1px solid #4d4226;
        border-left: 3px solid #e6b450;
        border-radius: 10px;
        background: #171a1d;
        color: #d7d1c3;
        font-size: .84rem;
        line-height: 1.55;
        margin: .9rem 0 1.45rem;
        padding: .85rem 1rem;
    }
    .scope-note strong { color: #f0c76e; }
    .section-heading {
        margin: .15rem 0 1.1rem;
    }
    .section-heading h2 {
        color: var(--text);
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -.035em;
        margin: .25rem 0 .3rem;
    }
    .section-heading p {
        color: var(--muted);
        font-size: .9rem;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        min-height: 112px;
        border: 1px solid var(--border);
        border-radius: 13px;
        background: linear-gradient(145deg, #0e1c2d, #0b1726);
        padding: 1rem 1.05rem;
        box-shadow: 0 8px 25px rgba(0, 0, 0, .12);
    }
    [data-testid="stMetricLabel"] p {
        color: #a9bad0;
        font-size: .78rem;
        font-weight: 550;
    }
    [data-testid="stMetricValue"] {
        color: #f0f6ff;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -.035em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: var(--muted);
        font-size: .72rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--border);
        border-radius: 13px;
        background: rgba(12, 25, 41, .52);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }
    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }
    .footer {
        border-top: 1px solid var(--border);
        color: var(--muted);
        font-size: .76rem;
        line-height: 1.6;
        margin-top: 2.5rem;
        padding: 1.1rem .15rem .4rem;
    }
    .footer strong { color: #d7e5f5; }
    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"] {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1.2rem;
        }
        .hero { padding: 1.4rem; }
    }
    @media (max-width: 600px) {
        .hero h1 { font-size: 1.9rem; }
        .section-heading h2 { font-size: 1.3rem; }
        div[data-testid="stMetric"] { min-height: 96px; padding: .8rem; }
        [data-testid="stMetricValue"] { font-size: 1.25rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading and validating the prepared GPU trace...")
def load_data(path: str) -> pd.DataFrame:
    return load_prepared_dataset(Path(path))


def load_metrics(path: str) -> dict:
    metrics_path = Path(path)
    if not metrics_path.is_file():
        return {}
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("The model evaluation report is unreadable.") from error
    if not isinstance(metrics, dict):
        raise ValueError("The model evaluation report must contain an object.")
    return metrics


def render_section_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
          <div class="section-eyebrow">{eyebrow}</div>
          <h2>{title}</h2>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(figure, height: int = 360):
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#c7d4e4", "size": 12},
        margin={"l": 18, "r": 18, "t": 54, "b": 22},
        height=height,
        legend={"bgcolor": "rgba(0,0,0,0)", "title": None},
        hoverlabel={
            "bgcolor": "#102137",
            "bordercolor": "#34516e",
            "font": {"color": "#f0f6ff", "family": "Inter, sans-serif"},
        },
    )
    figure.update_xaxes(showgrid=False, linecolor="#263b52", zerolinecolor="#263b52")
    figure.update_yaxes(
        gridcolor="#1c2d40",
        linecolor="#263b52",
        zerolinecolor="#263b52",
    )
    return figure


def show_kpi(column, label: str, value: str, help_text: str) -> None:
    column.metric(label=label, value=value, help=help_text)


def render_footer() -> None:
    st.markdown(
        """
        <div class="footer">
          <strong>GPUCloudIQ</strong> · GPU infrastructure analytics portfolio
          <br>
          Dataset-backed resource-request and lifecycle analysis. Predictions are
          decision-support estimates; scenario costs depend on user-supplied inputs.
          <br>
          Source: <a href="https://www.kaggle.com/datasets/mdsultanulislamovi/alibaba-gpu-cluster-dataset-2025"
          target="_blank" rel="noopener noreferrer">Alibaba GPU Cluster Dataset 2025</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="hero">
      <div class="hero-eyebrow">GPU infrastructure analytics</div>
      <h1>GPUCloudIQ</h1>
      <p>Understand workload shape, resource requests, model evaluation and
      capacity scenarios from a published GPU-disaggregated instance trace.</p>
      <div class="hero-tags">
        <span class="hero-tag">Trace-backed analytics</span>
        <span class="hero-tag">ML evaluation</span>
        <span class="hero-tag">Capacity scenarios</span>
        <span class="hero-tag">No inferred utilization or billing data</span>
      </div>
    </div>
    <div class="scope-note">
      <strong>Data scope:</strong> this dashboard uses a compact Alibaba
      GPU-disaggregated DLRM instance trace. It contains requested resources and
      relative lifecycle timestamps—not measured GPU utilization, hourly server
      telemetry, or actual cloud prices. Scenario costs are based on your inputs.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">⚡</div>
          <div>
            <div class="brand-name">GPUCloudIQ</div>
            <div class="brand-subtitle">Infrastructure intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("WORKSPACE")
    selected_page = st.radio(
        "Dashboard section",
        PAGE_NAMES,
        label_visibility="collapsed",
    )
    st.divider()
    with st.expander("Project & data notes", expanded=False):
        st.markdown(
            """
            This portfolio dashboard reports values supported by the selected
            trace. Resource fields are requests, and timestamps retain the
            source's relative units.
            """
        )
        st.markdown(
            "[Dataset source](https://www.kaggle.com/datasets/"
            "mdsultanulislamovi/alibaba-gpu-cluster-dataset-2025)"
        )
        st.caption("All charts and predictions are scoped to the prepared dataset.")

try:
    data = load_data(str(DEFAULT_DATASET))
    summary = dataset_summary(data)
except FileNotFoundError:
    st.error("Prepared data is unavailable or invalid.")
    st.info("Generate the dataset and model artifacts before opening the dashboard.")
    st.code("gpucloudiq demo", language="powershell")
    st.stop()
except ValueError as error:
    if "contains no instances" in str(error):
        st.info("The prepared trace contains no instances to display.")
    else:
        st.error("Prepared data is unavailable or invalid.")
        st.code("gpucloudiq demo", language="powershell")
    st.stop()
except OSError:
    st.error("Prepared data is unavailable or invalid.")
    st.code("gpucloudiq demo", language="powershell")
    st.stop()

if data.empty:
    st.info("The prepared trace contains no instances to display.")
    st.stop()

with st.sidebar:
    st.divider()
    st.caption("ACTIVE TRACE")
    st.metric("Trace instances", f"{summary['instances']:,}")
    st.metric("Applications", f"{summary['applications']:,}")
    st.caption("Timestamps are relative values supplied by the trace.")


if selected_page == "Fleet Overview":
    render_section_header(
        "Fleet overview",
        "A clear view of the trace",
        "Explore instance mix, requested GPU equivalents and lifecycle coverage.",
    )
    lifecycle_coverage = summary["lifecycle_rows"] / summary["instances"]
    kpis = st.columns(6)
    show_kpi(
        kpis[0],
        "Trace instances",
        f"{summary['instances']:,}",
        "Instance records in the prepared trace.",
    )
    show_kpi(
        kpis[1],
        "GPU-enabled",
        f"{summary['gpu_instances']:,}",
        "Instances with a positive GPU request; not active utilization.",
    )
    show_kpi(
        kpis[2],
        "CPU-only",
        f"{summary['cpu_only_instances']:,}",
        "Instances with no GPU request.",
    )
    show_kpi(
        kpis[3],
        "Applications",
        f"{summary['applications']:,}",
        "Distinct applications represented in the trace.",
    )
    median_delay = summary["median_scheduling_delay"]
    show_kpi(
        kpis[4],
        "Median schedule delay",
        f"{median_delay:,.1f}" if median_delay is not None else "N/A",
        "Median scheduled_time minus creation_time, in source timestamp units.",
    )
    show_kpi(
        kpis[5],
        "Lifecycle coverage",
        f"{lifecycle_coverage:.1%}",
        "Share of instances with a valid positive runtime interval.",
    )

    role_counts = (
        data.groupby("role", as_index=False)
        .agg(instances=("instance_sn", "count"), gpu_requests=("gpu_request", "sum"))
        .sort_values("role")
    )
    left, right = st.columns(2)
    with left, st.container(border=True):
        role_split = px.pie(
            role_counts,
            names="role",
            values="instances",
            hole=0.66,
            title="Instance mix by node role",
            color="role",
            color_discrete_map=ROLE_COLORS,
        )
        role_split.update_traces(
            textinfo="percent+label",
            hovertemplate=(
                "<b>%{label}</b><br>Instances: %{value:,}"
                "<br>Share: %{percent}<extra></extra>"
            ),
        )
        st.plotly_chart(
            style_chart(role_split),
            width="stretch",
            config=CHART_CONFIG,
        )
    with right, st.container(border=True):
        gpu_requests = px.bar(
            role_counts,
            x="role",
            y="gpu_requests",
            color="role",
            title="Requested GPU equivalents by role",
            labels={"role": "Node role", "gpu_requests": "GPU requests"},
            color_discrete_map=ROLE_COLORS,
        )
        gpu_requests.update_traces(
            hovertemplate=(
                "<b>Role %{x}</b><br>Requested GPU equivalents: %{y:,.2f}"
                "<extra></extra>"
            )
        )
        st.plotly_chart(
            style_chart(gpu_requests),
            width="stretch",
            config=CHART_CONFIG,
        )
    st.caption(
        "CN/HN roles and GPU request totals are reported by the source trace. "
        "They are not utilization measurements."
    )


elif selected_page == "Resource Analytics":
    render_section_header(
        "Resource analytics",
        "Resource request profiles",
        "Compare trace-reported resource requests across node roles.",
    )
    controls = st.columns([1, 2])
    resource_choice = controls[0].selectbox(
        "Resource dimension",
        ["cpu_request", "memory_request", "rdma_request", "disk_request"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    available_roles = sorted(data["role"].dropna().unique())
    selected_roles = controls[1].multiselect(
        "Node roles",
        available_roles,
        default=available_roles,
    )
    resource_data = data[data["role"].isin(selected_roles)]
    if resource_data.empty:
        st.info("Select at least one node role to view resource profiles.")
    else:
        left, right = st.columns(2)
        resource_label = RESOURCE_LABELS[resource_choice]
        with left, st.container(border=True):
            distribution = px.box(
                resource_data,
                x="role",
                y=resource_choice,
                color="role",
                points=False,
                title=f"{resource_choice.replace('_', ' ').title()} by role",
                labels={"role": "Node role", resource_choice: resource_label},
                color_discrete_map=ROLE_COLORS,
                hover_data=["app_name"],
            )
            st.plotly_chart(
                style_chart(distribution),
                width="stretch",
                config=CHART_CONFIG,
            )
        with right, st.container(border=True):
            resource_means = (
                resource_data.groupby("role", as_index=False)[resource_choice]
                .mean()
                .sort_values(resource_choice, ascending=False)
            )
            mean_chart = px.bar(
                resource_means,
                x="role",
                y=resource_choice,
                color="role",
                title=f"Mean {resource_choice.replace('_', ' ')}",
                labels={"role": "Node role", resource_choice: resource_label},
                color_discrete_map=ROLE_COLORS,
            )
            mean_chart.update_traces(
                hovertemplate=(
                    "<b>Role %{x}</b><br>Mean request: %{y:,.2f}"
                    "<extra></extra>"
                )
            )
            st.plotly_chart(
                style_chart(mean_chart),
                width="stretch",
                config=CHART_CONFIG,
            )
        st.markdown("#### Request summary by role")
        resource_summary = resource_data.groupby("role")[
            RESOURCE_FEATURES + ["gpu_request"]
        ].agg(["mean", "median"]).round(2)
        st.dataframe(
            resource_summary,
            width="stretch",
            height=min(300, 90 + len(resource_summary) * 55),
        )
        st.caption(
            "Values are source-reported resource requests. Source units are preserved "
            "and are not interpreted as measured consumption."
        )


elif selected_page == "Workload Intelligence":
    render_section_header(
        "Workload intelligence",
        "Application and workload profiles",
        "Find the largest applications and compare their role mix.",
    )
    top_n = st.slider(
        "Applications to show",
        min_value=5,
        max_value=30,
        value=15,
        help="Ranks applications by trace instance count.",
    )
    application_counts = (
        data.groupby(["app_name", "role"], as_index=False)
        .agg(instances=("instance_sn", "count"), gpu_requests=("gpu_request", "sum"))
    )
    top_apps = (
        application_counts.groupby("app_name")["instances"]
        .sum()
        .nlargest(top_n)
        .index
    )
    chart_data = application_counts[application_counts["app_name"].isin(top_apps)]
    if chart_data.empty:
        st.info("No application records are available for this trace.")
    else:
        with st.container(border=True):
            workload_chart = px.bar(
                chart_data,
                x="app_name",
                y="instances",
                color="role",
                barmode="stack",
                title="Largest applications by instance count",
                labels={
                    "app_name": "Application",
                    "instances": "Instances",
                    "role": "Node role",
                },
                color_discrete_map=ROLE_COLORS,
                custom_data=["gpu_requests"],
            )
            workload_chart.update_traces(
                hovertemplate=(
                    "<b>%{x}</b><br>Instances: %{y:,}"
                    "<br>Requested GPU equivalents: %{customdata[0]:,.2f}"
                    "<br>Role: %{fullData.name}<extra></extra>"
                )
            )
            workload_chart.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(
                style_chart(workload_chart, height=430),
                width="stretch",
                config=CHART_CONFIG,
            )
        st.markdown("#### Application detail")
        st.dataframe(
            application_counts.sort_values("instances", ascending=False).head(50),
            width="stretch",
            hide_index=True,
            height=440,
        )
        st.caption(
            "The table reports per-application, per-role counts and requested GPU "
            "equivalents from the prepared trace."
        )


elif selected_page == "Predictive Analysis":
    render_section_header(
        "Predictive analysis",
        "Model evaluation and inference",
        "Review held-out model results, then submit resource-request examples.",
    )
    try:
        metrics = load_metrics(str(DEFAULT_MODELS / "metrics.json"))
    except ValueError:
        st.error("The model evaluation report is unreadable.")
        st.code("gpucloudiq train", language="powershell")
        metrics = {}

    if not metrics:
        st.info("No model evaluation report is available yet.")
        st.code("gpucloudiq demo", language="powershell")
    else:
        classifier = metrics.get("role_classifier") or {}
        regressor = metrics.get("runtime_regressor") or {}
        anomaly = metrics.get("anomaly_detector") or {}
        metric_columns = st.columns(5)
        show_kpi(
            metric_columns[0],
            "Role model macro F1",
            f"{classifier['macro_f1']:.3f}"
            if classifier.get("macro_f1") is not None
            else "N/A",
            "Macro F1 on held-out application groups.",
        )
        show_kpi(
            metric_columns[1],
            "Classifier test rows",
            f"{classifier['test_rows']:,}"
            if classifier.get("test_rows") is not None
            else "N/A",
            "Rows in the classifier's held-out application groups.",
        )
        runtime_mae = regressor.get("mae_trace_units")
        baseline_mae = regressor.get("median_baseline_mae_trace_units")
        show_kpi(
            metric_columns[2],
            "Runtime MAE / median baseline",
            f"{runtime_mae:,.1f} / {baseline_mae:,.1f}"
            if runtime_mae is not None and baseline_mae is not None
            else "N/A",
            "Held-out absolute error in trace time units; lower is better.",
        )
        show_kpi(
            metric_columns[3],
            "Runtime R²",
            f"{regressor['r2']:.3f}" if regressor.get("r2") is not None else "N/A",
            "Held-out coefficient of determination; negative values are possible.",
        )
        show_kpi(
            metric_columns[4],
            "Anomaly review candidates",
            f"{anomaly['flagged_training_rows']:,}"
            if anomaly.get("flagged_training_rows") is not None
            else "N/A",
            "Rows flagged in the detector's training set; flags are not confirmed faults.",
        )
        st.caption(
            "Role evaluation holds out application groups and excludes GPU request "
            "from classifier features. Runtime uses a chronological split. Anomaly "
            "flags identify unusual request patterns, not verified failures."
        )
        if regressor and not regressor.get("operationally_validated", False):
            st.warning(
                "The runtime model did not beat the median baseline on every "
                "reported test criterion. Treat estimates as experimental."
            )

        st.markdown("#### Classify a resource request")
        with st.container(border=True):
            st.caption(
                "Predicts the source node role from resource requests only. "
                "This estimate is not a scheduling decision."
            )
            with st.form("role_prediction"):
                form_columns = st.columns(5)
                input_values = {
                    "cpu_request": form_columns[0].number_input(
                        "CPU request",
                        min_value=0.0,
                        value=12.0,
                        help="Value in the source trace's units.",
                    ),
                    "rdma_request": form_columns[1].number_input(
                        "RDMA request",
                        min_value=0.0,
                        value=25.0,
                    ),
                    "memory_request": form_columns[2].number_input(
                        "Memory request",
                        min_value=0.0,
                        value=120.0,
                    ),
                    "disk_request": form_columns[3].number_input(
                        "Disk request",
                        min_value=0.0,
                        value=640.0,
                    ),
                    "max_instance_per_node": form_columns[4].number_input(
                        "Density cap",
                        min_value=0.0,
                        value=8.0,
                        help="A missing source density cap is treated as unknown.",
                    ),
                }
                submitted = st.form_submit_button("Predict node role", type="primary")
            if submitted:
                try:
                    classifier_model = load_model(
                        DEFAULT_MODELS / "role_classifier.joblib"
                    )
                    prediction = classifier_model.predict(
                        pd.DataFrame([input_values], columns=RESOURCE_FEATURES)
                    )[0]
                    st.success(
                        f"Estimated role: {prediction}. Review against your "
                        "scheduling requirements."
                    )
                except (FileNotFoundError, ValueError):
                    st.error("Role model is unavailable or does not match its report.")

        if regressor:
            st.markdown("#### Estimate instance runtime")
            with st.container(border=True):
                st.caption(
                    "Runtime is reported in the trace's relative timestamp units. "
                    "The estimate is historical and not a guarantee."
                )
                runtime_features = RESOURCE_FEATURES + ["role", "app_name"]
                app_names = sorted(data["app_name"].dropna().unique())
                with st.form("runtime_prediction"):
                    runtime_columns = st.columns(4)
                    runtime_values = {
                        "cpu_request": runtime_columns[0].number_input(
                            "Runtime CPU request",
                            min_value=0.0,
                            value=12.0,
                        ),
                        "rdma_request": runtime_columns[1].number_input(
                            "Runtime RDMA request",
                            min_value=0.0,
                            value=25.0,
                        ),
                        "memory_request": runtime_columns[2].number_input(
                            "Runtime memory request",
                            min_value=0.0,
                            value=120.0,
                        ),
                        "disk_request": runtime_columns[3].number_input(
                            "Runtime disk request",
                            min_value=0.0,
                            value=640.0,
                        ),
                        "max_instance_per_node": runtime_columns[0].number_input(
                            "Runtime density cap",
                            min_value=0.0,
                            value=8.0,
                        ),
                        "role": runtime_columns[1].selectbox(
                            "Runtime role",
                            sorted(data["role"].dropna().unique()),
                        ),
                        "app_name": runtime_columns[2].selectbox(
                            "Application",
                            app_names,
                        ),
                    }
                    runtime_submitted = st.form_submit_button(
                        "Estimate runtime",
                        type="primary",
                    )
                if runtime_submitted:
                    try:
                        runtime_model = load_model(
                            DEFAULT_MODELS / "runtime_regressor.joblib"
                        )
                        estimate = float(
                            np.expm1(
                                runtime_model.predict(
                                    pd.DataFrame(
                                        [
                                            {
                                                name: runtime_values[name]
                                                for name in runtime_features
                                            }
                                        ]
                                    )
                                )[0]
                            )
                        )
                        st.success(
                            f"Estimated runtime: {estimate:,.1f} trace timestamp "
                            "units. This is a historical model estimate."
                        )
                    except (FileNotFoundError, ValueError):
                        st.error(
                            "Runtime model is unavailable or does not match its report."
                        )
        else:
            st.info(
                "Runtime estimation is unavailable for this training run because "
                "there were not enough valid lifecycle records."
            )

        st.markdown("#### Anomaly review")
        if anomaly:
            try:
                anomaly_model = load_model(
                    DEFAULT_MODELS / "anomaly_detector.joblib"
                )
                candidates = data.copy()
                candidates["anomaly_score"] = anomaly_model.decision_function(
                    candidates[RESOURCE_FEATURES]
                )
                review_rows = candidates.nsmallest(20, "anomaly_score")[
                    [
                        "instance_sn",
                        "role",
                        "app_name",
                        *RESOURCE_FEATURES,
                        "anomaly_score",
                    ]
                ]
                if review_rows.empty:
                    st.info("There are no anomaly review candidates in this trace.")
                else:
                    st.dataframe(
                        review_rows,
                        width="stretch",
                        hide_index=True,
                    )
                st.caption(
                    "Lowest decision scores are shown first. These are review "
                    "candidates, not confirmed failures."
                )
            except (FileNotFoundError, ValueError):
                st.error(
                    "Anomaly model is unavailable or does not match its report."
                )
        else:
            st.info("Anomaly review is unavailable for this training run.")

        with st.expander("Evaluation details"):
            st.json(metrics)
        st.download_button(
            "Download model evaluation report",
            data=json.dumps(metrics, indent=2),
            file_name="gpucloudiq_model_metrics.json",
            mime="application/json",
        )


elif selected_page == "Capacity Planning":
    render_section_header(
        "Capacity planning",
        "Compare supply, demand and assumed cost",
        "Explore a transparent scenario using your capacity, demand and price inputs.",
    )
    st.caption(
        "Scenario demand is user-supplied—not an ML forecast. Costs use the "
        "assumed hourly price and are not actual cloud billing."
    )
    scenario_columns = st.columns(4)
    available_gpus = scenario_columns[0].number_input(
        "Available GPUs",
        min_value=1,
        value=64,
        step=1,
        help="Total GPU capacity assumed for this scenario.",
    )
    horizon_hours = scenario_columns[1].number_input(
        "Planning horizon (hours)",
        min_value=1.0,
        value=24.0,
        step=1.0,
    )
    forecast_demand = scenario_columns[2].number_input(
        "Scenario demand (GPUs)",
        min_value=0.0,
        value=48.0,
        step=1.0,
        help="An input for this scenario, not a model forecast.",
    )
    hourly_price = scenario_columns[3].number_input(
        "Assumed price per GPU-hour",
        min_value=0.0,
        value=2.5,
        step=0.25,
    )
    result = calculate_capacity_scenario(
        CapacityScenarioRequest(
            available_gpu_count=int(available_gpus),
            horizon_hours=horizon_hours,
            forecast_demand_gpus=forecast_demand,
            hourly_price_per_gpu=hourly_price,
        )
    )

    scenario_metrics = st.columns(4)
    show_kpi(
        scenario_metrics[0],
        "Available capacity",
        f"{result.estimated_capacity_gpu_hours:,.0f} GPU-hours",
        "Available GPU count multiplied by the selected planning horizon.",
    )
    show_kpi(
        scenario_metrics[1],
        "Demand within capacity",
        f"{result.estimated_forecast_gpu_hours:,.0f} GPU-hours",
        "Scenario demand capped at available capacity, multiplied by the horizon.",
    )
    show_kpi(
        scenario_metrics[2],
        "Idle scenario capacity",
        f"{result.estimated_idle_gpu_hours:,.0f} GPU-hours",
        "Assumed capacity remaining after scenario demand.",
    )
    show_kpi(
        scenario_metrics[3],
        "Capacity gap",
        f"{result.capacity_gap_gpus:,.0f} GPUs",
        "Scenario demand above the selected available GPU count.",
    )

    capacity_costs = st.columns(2)
    show_kpi(
        capacity_costs[0],
        "Estimated reserved capacity cost",
        f"{result.estimated_capacity_cost:,.2f}",
        "Scenario capacity GPU-hours multiplied by your assumed price.",
    )
    show_kpi(
        capacity_costs[1],
        "Estimated demand cost",
        f"{result.estimated_forecast_cost:,.2f}",
        "Demand within capacity multiplied by your assumed price.",
    )

    comparison = pd.DataFrame(
        {
            "Scenario input": ["Available capacity", "Requested demand"],
            "GPUs": [available_gpus, forecast_demand],
        }
    )
    with st.container(border=True):
        comparison_chart = px.bar(
            comparison,
            x="Scenario input",
            y="GPUs",
            color="Scenario input",
            title="Capacity and demand assumptions",
            labels={"Scenario input": "Scenario input", "GPUs": "GPU count"},
            color_discrete_sequence=["#4f9cf9", "#39c6a5"],
            text_auto=".1f",
        )
        comparison_chart.update_traces(
            hovertemplate="<b>%{x}</b><br>GPU count: %{y:,.1f}<extra></extra>"
        )
        comparison_chart.update_layout(showlegend=False)
        st.plotly_chart(
            style_chart(comparison_chart, height=330),
            width="stretch",
            config=CHART_CONFIG,
        )

    with st.expander("Scenario assumptions"):
        for assumption in result.assumptions:
            st.write(f"- {assumption}")


render_footer()
