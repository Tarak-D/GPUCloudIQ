# GPUCloudIQ

GPUCloudIQ is an end-to-end business-intelligence and machine-learning demo for
GPU-disaggregated AI inference workloads. It includes a real trace download,
schema validation, analysis-ready data, three evaluated models, an interactive
dashboard, a scenario calculator, and a REST API.

## Dataset selected

The original proposal names Alibaba's 2026 GPU trace. Its pod-hour archive alone
is approximately 352 GB, so it is not a practical first dataset for a laptop.
For a complete, locally runnable project, this repository uses the compact
[Alibaba GPU Cluster Dataset 2025 on Kaggle](https://www.kaggle.com/datasets/mdsultanulislamovi/alibaba-gpu-cluster-dataset-2025).
The Kaggle listing reports an MIT license and a 2.1 MB CSV (about 242 KB as a
downloaded ZIP). It describes
23,871 GPU-disaggregated DLRM serving instances across 156 applications.

**Important scope distinction:** this is a Kaggle-hosted compact DLRM instance
trace, not the proposal's 2026 pod-hour/server-hour trace. It contains CPU/GPU,
RDMA, memory, and disk *requests*, node roles, and relative lifecycle timestamps.
It does not provide measured GPU utilization, hourly server telemetry, network
hourly metrics, or actual cloud prices. The dashboard and model labels reflect
what this file supports; no utilization or billing values are invented.

The original Alibaba 2026 schema and the bounded Parquet preparation command
remain available for teams that obtain that much larger dataset independently.

## One-command setup

Requires Python 3.10 or later and internet access for the initial dataset
download.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
gpucloudiq demo
```

`gpucloudiq demo` downloads and validates the compact trace, prepares
`data\processed\gpu_instances.csv`, trains the supported models, and writes
evaluation metrics and model artifacts to `models\`. Raw data and model outputs
are kept out of version control. To repeat setup or download manually:

```powershell
gpucloudiq download-dataset
gpucloudiq prepare-dlrm
gpucloudiq train
```

If you already downloaded the CSV, put it at
`data\raw\disaggregated_DLRM_trace.csv`; `gpucloudiq demo` will use it without
downloading again.

## Run the application

Start the interactive dashboard in one terminal:

```powershell
streamlit run app.py
```

Start the REST API in another:

```powershell
uvicorn gpucloudiq.api:app --reload
```

The dark-first dashboard uses sidebar navigation across five sections: Fleet
Overview, Resource Analytics, Workload Intelligence, Predictive Analysis, and
Capacity Planning. Values remain trace-backed or explicitly labeled as scenario
assumptions; the interface does not infer utilization or billing data.

### API endpoints

- `GET /health`
- `GET /api/v1/summary`
- `GET /api/v1/workloads?limit=20`
- `POST /api/v1/capacity-scenarios`
- `POST /api/v1/predict/role`
- `POST /api/v1/predict/runtime`
- `GET /api/v1/anomalies?limit=20`
- `GET /api/v1/model-metrics`
- `GET /docs` for interactive Swagger documentation

Example capacity request:

```json
{
  "available_gpu_count": 64,
  "horizon_hours": 24,
  "forecast_demand_gpus": 52,
  "hourly_price_per_gpu": 2.5
}
```

The cost is an estimate based on your stated price and demand scenario—not
actual Alibaba billing data or an ML-generated demand forecast.

## Models and evaluation safeguards

`gpucloudiq train` trains and saves:

1. A Random Forest classifier for the trace's `CN`/`HN` role. It excludes GPU
   request/limit fields and holds out entire application groups during testing
   to reduce target leakage.
2. An experimental Random Forest regression model for
   `deletion_time - scheduled_time`, using positive, complete lifecycle records
   and a chronological 80/20 split. Scores are in the trace timestamp's units
   and include a comparison with a median baseline; do not use it operationally
   unless the reported test metrics justify that use.
3. An Isolation Forest for unusual resource-request patterns. Its 5% setting
   only selects observations for review; a flag is not proof of failure.

The source's `max_instance_per_node = -1` means no stated density cap and is
treated as missing for numeric model features, not as a negative capacity.

Metrics and split descriptions are saved to `models\metrics.json`. No model
scores are claimed until training has run. The trace's relative timestamp unit
is not assumed to be seconds.

## Direct commands

```powershell
gpucloudiq download-dataset
gpucloudiq prepare-dlrm --input data\raw\disaggregated_DLRM_trace.csv --output data\processed\gpu_instances.csv
gpucloudiq train --input data\processed\gpu_instances.csv --output models
python -m unittest discover -s tests -v
```

For the original Alibaba 2026 Parquet schema, the separate bounded prep command
is available:

```powershell
gpucloudiq prepare --input data\raw\asi_opensource_pod_hourly --output data\processed --day-start 0 --day-end 0
```

Do not download the full 2026 archive unless you have checked its size,
available storage, and the dataset terms. See the [official schema](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2026/docs/schema.md)
and [official download instructions](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2026/docs/data_download.md).

## Project layout

```text
app.py                    Streamlit dashboard
src/gpucloudiq/api.py     FastAPI routes
src/gpucloudiq/cli.py     Download, prep, train, and legacy prep commands
src/gpucloudiq/dataset.py Dataset download, validation, and feature creation
src/gpucloudiq/models.py  Model training and evaluation
src/gpucloudiq/service.py Shared API/dashboard calculations
src/gpucloudiq/pipeline.py Bounded Alibaba 2026 Parquet aggregation
tests/                    Focused unit tests
```
