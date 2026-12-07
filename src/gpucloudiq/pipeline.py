"""Bounded preparation of the Alibaba GPU pod-hourly trace."""

from pathlib import Path

import duckdb

REQUIRED_COLUMNS = {
    "day",
    "hour",
    "gpu_spec_public",
    "job_type_public",
    "model_type_public",
    "priority_class",
    "gpu_request",
    "used_gpu_hours",
}

OPTIONAL_METRICS = (
    "avg_gpu_sm_util",
    "avg_gpu_mem_gib",
    "avg_cpu_request_util",
    "avg_memory_util",
)


class TraceSchemaError(ValueError):
    """Raised when an input trace is missing fields needed for preparation."""


def build_pod_hourly_aggregates(
    source_dir: Path,
    output_dir: Path,
    day_start: int,
    day_end: int,
) -> tuple[Path, Path]:
    """Aggregate GPU-requesting pod-hour rows for an inclusive day range."""
    if not isinstance(day_start, int) or not isinstance(day_end, int):
        raise TypeError("day bounds must be integers")
    if day_start < 0 or day_end < day_start:
        raise ValueError("day range must satisfy 0 <= day_start <= day_end")

    source_dir = source_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Trace directory does not exist: {source_dir}")

    parquet_glob = (source_dir / "**" / "*.parquet").as_posix()
    hourly_path = output_dir / "hourly_utilization.parquet"
    workload_path = output_dir / "workload_profile.parquet"

    with duckdb.connect() as connection:
        relation = connection.read_parquet(
            parquet_glob,
            hive_partitioning=True,
            union_by_name=True,
        )
        columns = set(relation.columns)
        missing = sorted(REQUIRED_COLUMNS - columns)
        if missing:
            raise TraceSchemaError(
                "Pod-hourly trace is missing required columns: "
                + ", ".join(missing)
            )
        relation.create_view("pod_source")

        metric_selects = [
            f"try_cast({column} AS DOUBLE) AS {column}"
            for column in OPTIONAL_METRICS
            if column in columns
        ]
        metric_sql = (
            ",\n                " + ",\n                ".join(metric_selects)
            if metric_selects
            else ""
        )
        base = f"""
            SELECT
                CAST(day AS VARCHAR) AS day,
                lpad(CAST(hour AS VARCHAR), 2, '0') AS hour,
                COALESCE(gpu_spec_public, 'unknown') AS gpu_spec_public,
                COALESCE(job_type_public, 'unknown') AS job_type_public,
                COALESCE(model_type_public, 'unknown') AS model_type_public,
                COALESCE(priority_class, 'Other') AS priority_class,
                try_cast(gpu_request AS DOUBLE) AS gpu_request,
                try_cast(used_gpu_hours AS DOUBLE) AS used_gpu_hours
                {metric_sql}
            FROM pod_source
            WHERE try_cast(day AS INTEGER) BETWEEN {day_start} AND {day_end}
              AND try_cast(gpu_request AS DOUBLE) > 0
        """
        connection.execute(f"CREATE TEMP VIEW filtered_pods AS {base}")
        output_dir.mkdir(parents=True, exist_ok=True)

        metric_aggregates = [
            f"avg({column}) AS {column}"
            for column in OPTIONAL_METRICS
            if column in columns
        ]
        metrics_sql = (
            ",\n                " + ",\n                ".join(metric_aggregates)
            if metric_aggregates
            else ""
        )
        hourly = connection.sql(
            f"""
            SELECT
                day,
                hour,
                gpu_spec_public,
                job_type_public,
                count(*) AS pod_hour_observations,
                sum(gpu_request) AS requested_gpu_hours,
                sum(used_gpu_hours) AS used_gpu_hours
                {metrics_sql}
            FROM filtered_pods
            GROUP BY day, hour, gpu_spec_public, job_type_public
            ORDER BY try_cast(day AS INTEGER), hour, gpu_spec_public, job_type_public
            """
        )
        hourly.write_parquet(str(hourly_path), compression="zstd")

        workload = connection.sql(
            f"""
            SELECT
                job_type_public,
                model_type_public,
                priority_class,
                gpu_spec_public,
                count(*) AS pod_hour_observations,
                sum(gpu_request) AS requested_gpu_hours,
                sum(used_gpu_hours) AS used_gpu_hours
                {metrics_sql}
            FROM filtered_pods
            GROUP BY job_type_public, model_type_public, priority_class, gpu_spec_public
            ORDER BY job_type_public, model_type_public, priority_class, gpu_spec_public
            """
        )
        workload.write_parquet(str(workload_path), compression="zstd")

    return hourly_path, workload_path
