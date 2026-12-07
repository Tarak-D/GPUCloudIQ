import unittest

from gpucloudiq.scenario import (
    CapacityScenarioRequest,
    calculate_capacity_scenario,
)


class CapacityScenarioTests(unittest.TestCase):
    def test_calculates_gpu_hour_cost_and_capacity_gap(self) -> None:
        result = calculate_capacity_scenario(
            CapacityScenarioRequest(
                available_gpu_count=10,
                horizon_hours=5,
                forecast_demand_gpus=12,
                hourly_price_per_gpu=2,
            )
        )

        self.assertEqual(result.estimated_capacity_gpu_hours, 50)
        self.assertEqual(result.estimated_forecast_gpu_hours, 50)
        self.assertEqual(result.estimated_idle_gpu_hours, 0)
        self.assertEqual(result.estimated_capacity_cost, 100)
        self.assertEqual(result.estimated_forecast_cost, 100)
        self.assertEqual(result.capacity_gap_gpus, 2)

    def test_calculates_idle_capacity_when_demand_is_below_supply(self) -> None:
        result = calculate_capacity_scenario(
            CapacityScenarioRequest(
                available_gpu_count=10,
                horizon_hours=5,
                forecast_demand_gpus=6,
                hourly_price_per_gpu=2,
            )
        )

        self.assertEqual(result.estimated_idle_gpu_hours, 20)
        self.assertEqual(result.capacity_gap_gpus, 0)
        self.assertEqual(result.estimated_forecast_cost, 60)

    def test_rejects_invalid_capacity(self) -> None:
        with self.assertRaises(ValueError):
            CapacityScenarioRequest(
                available_gpu_count=0,
                horizon_hours=1,
                forecast_demand_gpus=4,
                hourly_price_per_gpu=1,
            )


if __name__ == "__main__":
    unittest.main()
