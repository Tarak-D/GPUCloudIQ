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


st.set_page_config(
    page_title="GPUCloudIQ | Infrastructure Intelligence",
    page_icon="GPU",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101b2d; }
    [data-testid="stSidebar"] * { color: #e8eef8; }
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #10243d, #174d73);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 { margin: 0; color: white; }
    .hero p { color: #d3e6f4; margin: .4rem 0 0 0; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e6ebf2;
        padding: .8rem 1rem; border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading prepared trace...")
def load_data(path: str) -> pd.DataFrame:
    return load_prepared_dataset(Path(path))


@st.cache_data(show_spinner="Loading model evaluation...")
def load_metrics(path: str) -> dict:
    import json

    metrics_path = Path(path)
    if not metrics_path.is_file():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


st.markdown(
    """
    <div class="hero">
      <h1>GPUCloudIQ</h1>
      <p>GPU workload, resource-request, scheduling and capacity intelligence</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Dataset scope: this demo uses a compact Kaggle-hosted Alibaba GPU-disaggregated "
    "DLRM instance trace. It contains resource requests and lifecycle timestamps, "
    "not measured GPU utilization or hourly server telemetry. Cost figures are "
    "assumption-based estimates."
)

try:
    data = load_data(str(DEFAULT_DATASET))
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(str(error))
    st.code("gpucloudiq demo", language="powershell")
    st.stop()

summary = dataset_summary(data)
with st.sidebar:
    st.title("GPUCloudIQ")
    st.caption("Infrastructure intelligence")
    st.divider()
    st.metric("Trace instances", f"{summary['instances']:,}")
    st.metric("Applications", f"{summary['applications']:,}")
    st.markdown(
        "[Dataset & source notes](https://www.kaggle.com/datasets/"
        "mdsultanulislamovi/alibaba-gpu-cluster-dataset-2025)"
    )
    st.caption("All timestamps are relative values supplied by the trace.")

overview_tab, resource_tab, workload_tab, model_tab, capacity_tab = st.tabs(
    [
        "Fleet overview",
        "Resource profiles",
        "Workload intelligence",
        "Predictive analysis",
        "Capacity & cost",
    ]
)

with overview_tab:
    st.subheader("Executive infrastructure overview")
    columns = st.columns(5)
    columns[0].metric("Instances", f"{summary['instances']:,}")
    columns[1].metric("GPU-enabled", f"{summary['gpu_instances']:,}")
    columns[2].metric("CPU-only", f"{summary['cpu_only_instances']:,}")
    columns[3].metric("Apps", f"{summary['applications']:,}")
    median_delay = summary["median_scheduling_delay"]
    columns[4].metric(
        "Median schedule delay",
        f"{median_delay:,.0f} trace units" if median_delay is not None else "N/A",
    )
    left, right = st.columns(2)
    role_counts = (
        data.groupby("role", as_index=False)
        .agg(instances=("instance_sn", "count"), gpu_requests=("gpu_request", "sum"))
        .sort_values("role")
    )
    with left:
        st.plotly_chart(
            px.pie(
                role_counts,
                names="role",
                values="instances",
                hole=0.56,
                title="Instance split by node role",
                color_discrete_sequence=["#2676a8", "#53b5a5"],
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            px.bar(
                role_counts,
                x="role",
                y="gpu_requests",
                color="role",
                title="Requested GPU equivalents by role",
                labels={"role": "Node role", "gpu_requests": "GPU requests"},
                color_discrete_sequence=["#2676a8", "#53b5a5"],
            ),
            width="stretch",
        )
    st.caption(
        "CN/HN roles and GPU request counts are reported from the published trace; "
        "they are not utilization measurements."
    )

with resource_tab:
    st.subheader("Resource request profiles")
    resource_choice = st.selectbox(
        "Resource dimension",
        ["cpu_request", "memory_request", "rdma_request", "disk_request"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.box(
                data,
                x="role",
                y=resource_choice,
                color="role",
                points=False,
                title=f"{resource_choice.replace('_', ' ').title()} by role",
                color_discrete_sequence=["#2676a8", "#53b5a5"],
            ),
            width="stretch",
        )
    with right:
        resource_means = (
            data.groupby("role", as_index=False)[resource_choice]
            .mean()
            .sort_values(resource_choice, ascending=False)
        )
        st.plotly_chart(
            px.bar(
                resource_means,
                x="role",
                y=resource_choice,
                color="role",
                title=f"Average requested {resource_choice.replace('_', ' ')}",
                color_discrete_sequence=["#2676a8", "#53b5a5"],
            ),
            width="stretch",
        )
    st.dataframe(
        data.groupby("role")[RESOURCE_FEATURES + ["gpu_request"]]
        .agg(["mean", "median"])
        .round(2),
        width="stretch",
    )
    st.caption("Values are requested resources, not observed resource consumption.")

with workload_tab:
    st.subheader("Application and workload profiles")
    top_n = st.slider("Applications to show", min_value=5, max_value=30, value=15)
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
    st.plotly_chart(
        px.bar(
            chart_data,
            x="app_name",
            y="instances",
            color="role",
            barmode="stack",
            title="Largest applications by instance count",
            color_discrete_sequence=["#2676a8", "#53b5a5"],
        ),
        width="stretch",
    )
    st.dataframe(
        application_counts.sort_values("instances", ascending=False).head(50),
        width="stretch",
        hide_index=True,
    )

with model_tab:
    st.subheader("Predictive analysis")
    metrics = load_metrics(str(DEFAULT_MODELS / "metrics.json"))
    if not metrics:
        st.info("Train the models first by running `gpucloudiq demo`.")
    else:
        classifier = metrics.get("role_classifier", {})
        regressor = metrics.get("runtime_regressor") or {}
        anomaly = metrics.get("anomaly_detector", {})
        metric_columns = st.columns(5)
        metric_columns[0].metric(
            "Role model macro F1",
            f"{classifier.get('macro_f1', 0):.3f}" if classifier else "N/A",
        )
        metric_columns[1].metric(
            "Held-out app groups",
            f"{classifier.get('test_rows', 0):,}" if classifier else "N/A",
        )
        metric_columns[2].metric(
            "Runtime MAE / median baseline",
            (
                (
                    f"{regressor.get('mae_trace_units', 0):,.0f} / "
                    f"{regressor.get('median_baseline_mae_trace_units', 0):,.0f}"
                )
                if regressor
                else "N/A"
            ),
        )
        metric_columns[3].metric(
            "Runtime R²",
            f"{regressor.get('r2', 0):.3f}" if regressor else "N/A",
        )
        metric_columns[4].metric(
            "Anomaly review candidates",
            f"{anomaly.get('flagged_training_rows', 0):,}" if anomaly else "N/A",
        )
        st.caption(
            "Role evaluation holds out entire application groups and excludes GPU "
            "request from classifier features. Runtime uses a chronological split. "
            "Anomaly flags are not confirmed failures."
        )
        if regressor and not regressor.get("operationally_validated", False):
            st.warning(
                "The runtime model did not beat the median baseline on every "
                "reported test criterion. Treat its estimates as experimental."
            )
        st.markdown("#### Classify a resource request")
        with st.form("role_prediction"):
            form_columns = st.columns(5)
            input_values = {
                "cpu_request": form_columns[0].number_input(
                    "CPU request", min_value=0.0, value=12.0
                ),
                "rdma_request": form_columns[1].number_input(
                    "RDMA request", min_value=0.0, value=25.0
                ),
                "memory_request": form_columns[2].number_input(
                    "Memory request", min_value=0.0, value=120.0
                ),
                "disk_request": form_columns[3].number_input(
                    "Disk request", min_value=0.0, value=640.0
                ),
                "max_instance_per_node": form_columns[4].number_input(
                    "Density cap", min_value=0.0, value=8.0
                ),
            }
            submitted = st.form_submit_button("Predict node role")
        if submitted:
            try:
                classifier_model = load_model(
                    DEFAULT_MODELS / "role_classifier.joblib"
                )
                prediction = classifier_model.predict(
                    pd.DataFrame([input_values], columns=RESOURCE_FEATURES)
                )[0]
                st.success(
                    f"Predicted role: {prediction}. This is a model estimate, "
                    "not a scheduling decision."
                )
            except (FileNotFoundError, ValueError) as error:
                st.error(str(error))

        st.markdown("#### Estimate instance runtime")
        runtime_features = RESOURCE_FEATURES + ["role", "app_name"]
        app_names = sorted(data["app_name"].dropna().unique())
        with st.form("runtime_prediction"):
            runtime_columns = st.columns(4)
            runtime_values = {
                "cpu_request": runtime_columns[0].number_input(
                    "Runtime CPU request", min_value=0.0, value=12.0
                ),
                "rdma_request": runtime_columns[1].number_input(
                    "Runtime RDMA request", min_value=0.0, value=25.0
                ),
                "memory_request": runtime_columns[2].number_input(
                    "Runtime memory request", min_value=0.0, value=120.0
                ),
                "disk_request": runtime_columns[3].number_input(
                    "Runtime disk request", min_value=0.0, value=640.0
                ),
                "max_instance_per_node": runtime_columns[0].number_input(
                    "Runtime density cap", min_value=0.0, value=8.0
                ),
                "role": runtime_columns[1].selectbox(
                    "Runtime role", sorted(data["role"].dropna().unique())
                ),
                "app_name": runtime_columns[2].selectbox(
                    "Application", app_names
                ),
            }
            runtime_submitted = st.form_submit_button("Estimate runtime")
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
                    f"Estimated runtime: {estimate:,.1f} trace timestamp units. "
                    "This is a historical model estimate, not a guarantee."
                )
            except (FileNotFoundError, ValueError) as error:
                st.error(str(error))

        st.markdown("#### Highest-priority anomaly review candidates")
        try:
            anomaly_model = load_model(
                DEFAULT_MODELS / "anomaly_detector.joblib"
            )
            candidates = data.copy()
            candidates["anomaly_score"] = anomaly_model.decision_function(
                candidates[RESOURCE_FEATURES]
            )
            st.dataframe(
                candidates.nsmallest(20, "anomaly_score")[
                    [
                        "instance_sn",
                        "role",
                        "app_name",
                        *RESOURCE_FEATURES,
                        "anomaly_score",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
        st.download_button(
            "Download model evaluation report",
            data=json.dumps(metrics, indent=2),
            file_name="gpucloudiq_model_metrics.json",
            mime="application/json",
        )

with capacity_tab:
    st.subheader("Capacity and cost scenarios")
    st.caption(
        "Change scenario assumptions to compare reserved GPU capacity with "
        "requested demand. Price is not taken from Alibaba billing data."
    )
    scenario_columns = st.columns(4)
    available_gpus = scenario_columns[0].number_input(
        "Available GPUs", min_value=1, value=64, step=1
    )
    horizon_hours = scenario_columns[1].number_input(
        "Planning horizon (hours)", min_value=1.0, value=24.0, step=1.0
    )
    forecast_demand = scenario_columns[2].number_input(
        "Scenario demand (GPUs)", min_value=0.0, value=48.0, step=1.0
    )
    hourly_price = scenario_columns[3].number_input(
        "Assumed price per GPU-hour", min_value=0.0, value=2.5, step=0.25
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
    scenario_metrics[0].metric(
        "Capacity", f"{result.estimated_capacity_gpu_hours:,.0f} GPU-hours"
    )
    scenario_metrics[1].metric(
        "Demand scenario",
        f"{result.estimated_forecast_gpu_hours:,.0f} GPU-hours",
    )
    scenario_metrics[2].metric(
        "Idle scenario capacity",
        f"{result.estimated_idle_gpu_hours:,.0f} GPU-hours",
    )
    scenario_metrics[3].metric(
        "Capacity gap", f"{result.capacity_gap_gpus:,.0f} GPUs"
    )
    st.metric("Estimated reserved capacity cost", f"{result.estimated_capacity_cost:,.2f}")
    st.metric("Estimated demand cost", f"{result.estimated_forecast_cost:,.2f}")
    with st.expander("Scenario assumptions"):
        for assumption in result.assumptions:
            st.write(f"- {assumption}")
