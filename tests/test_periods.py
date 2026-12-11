import tomllib
from pathlib import Path

from canoe.initializer import CANOEBaseConfig

PIPELINE_CONFIG = Path(__file__).parents[1] / "configuration" / "full-pipeline.toml"


def test_end_of_horizon_follows_last_model_period():
    with PIPELINE_CONFIG.open("rb") as f:
        base_raw = tomllib.load(f)["compiler"]["base"]
    base = CANOEBaseConfig.model_validate(
        {**base_raw, "future_periods": [2025, 2030, 2045]}
    )
    assert base.period_step == 5
    assert base.end_of_horizon == 2050
