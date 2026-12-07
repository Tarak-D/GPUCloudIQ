import unittest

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


if __name__ == "__main__":
    unittest.main()
