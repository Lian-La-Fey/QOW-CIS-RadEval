from src.rref.config import AppConfig
from src.rref.scenarios.base import BaseScenario
from src.rref.scenarios.crimson import CrimsonScenario
from src.rref.scenarios.custom_single_prompt import CustomSinglePromptScenario


SCENARIO_REGISTRY: dict[str, type[BaseScenario]] = {
    "custom_single_prompt": CustomSinglePromptScenario,
    "crimson": CrimsonScenario,
}

def get_scenario(app_config: AppConfig) -> BaseScenario:
    if app_config.scenario not in SCENARIO_REGISTRY:
        available = ", ".join(sorted(SCENARIO_REGISTRY.keys()))
        raise ValueError(
            f"Unknown scenario: '{app_config.scenario}'. "
            f"Current scenarios: {available}"
        )
    return SCENARIO_REGISTRY[app_config.scenario](app_config)