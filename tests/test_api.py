import unittest
from unittest.mock import patch

import httpx

from gpucloudiq.api import app


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    async def test_health_endpoint(self)  -> None:
        response = await self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    async def test_capacity_scenario_endpoint(self) -> None:
        response = await self.client.post(
            "/api/v1/capacity-scenarios",
            json={
                "available_gpu_count": 10,
                "horizon_hours": 5,
                "forecast_demand_gpus": 6,
                "hourly_price_per_gpu": 2,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["estimated_idle_gpu_hours"], 20)
        self.assertEqual(response.json()["estimated_capacity_cost"], 100)

    async def test_capacity_scenario_rejects_invalid_input(self) -> None:
        response = await self.client.post(
            "/api/v1/capacity-scenarios",
            json={
                "available_gpu_count": 0,
                "horizon_hours": 5,
                "forecast_demand_gpus": 6,
                "hourly_price_per_gpu": 2,
            },
        )
        self.assertEqual(response.status_code, 422)

    async def test_capacity_scenario_rejects_non_finite_input(self) -> None:
        response = await self.client.post(
            "/api/v1/capacity-scenarios",
            content=(
                b'{"available_gpu_count":10,"horizon_hours":5,'
                b'"forecast_demand_gpus":6,"hourly_price_per_gpu":Infinity}'
            ),
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)

    async def test_dataset_errors_are_sanitized(self) -> None:
        with patch(
            "gpucloudiq.api.load_prepared_dataset",
            side_effect=FileNotFoundError("D:\\private\\data\\prepared.csv"),
        ):
            response = await self.client.get("/api/v1/summary")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"detail": "Prepared dataset is unavailable or invalid."},
        )
        self.assertNotIn("D:\\private", response.text)

    async def test_runtime_prediction_reports_missing_model_without_stale_load(self) -> None:
        with patch(
            "gpucloudiq.api.load_model_metrics",
            return_value={"runtime_regressor": None},
        ), patch("gpucloudiq.api.load_model") as load_model:
            response = await self.client.post(
                "/api/v1/predict/runtime",
                json={
                    "cpu_request": 12,
                    "rdma_request": 25,
                    "memory_request": 120,
                    "disk_request": 640,
                    "max_instance_per_node": 8,
                    "role": "HN",
                    "app_name": "app_0",
                },
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"detail": "Runtime prediction is unavailable for this training run."},
        )
        load_model.assert_not_called()

    async def test_unexpected_api_errors_do_not_expose_exception_details(self) -> None:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            with patch(
                "gpucloudiq.api.load_prepared_dataset",
                side_effect=RuntimeError("failed at D:\\private\\internal.csv"),
            ), self.assertLogs("gpucloudiq.api", level="ERROR"):
                response = await client.get("/api/v1/summary")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Internal server error"})
        self.assertNotIn("D:\\private", response.text)

    async def test_model_report_errors_are_sanitized(self) -> None:
        with patch(
            "gpucloudiq.api.load_model_metrics",
            side_effect=OSError("cannot read D:\\private\\models\\metrics.json"),
        ):
            response = await self.client.get("/api/v1/model-metrics")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {"detail": "Model evaluation report is unreadable."},
        )
        self.assertNotIn("D:\\private", response.text)


if __name__ == "__main__":
    unittest.main()
