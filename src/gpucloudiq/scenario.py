"""Compatibility exports for the capacity scenario API."""

from gpucloudiq.service import (
    CapacityScenarioRequest,
    CapacityScenarioResult,
    calculate_capacity_scenario,
)

__all__ = [
    "CapacityScenarioRequest",
    "CapacityScenarioResult",
    "calculate_capacity_scenario",
]
