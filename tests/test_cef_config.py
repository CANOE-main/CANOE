import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from canoe.cef.config import CANOECEFConfig
from canoe.common.projections import DemandProjectionPoint
from canoe.initializer import CANOEBaseConfig
from canoe.pipeline import CANOECompilerConfig
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"
DEFAULT_CONFIG = CONFIGURATION / "cef-sectors" / "cef-default.toml"


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


def test_resolves_to_cef_with_inherited_fields(base: CANOEBaseConfig):
    config = resolve_sector_config(DEFAULT_CONFIG, base)
    assert isinstance(config, CANOECEFConfig)
    assert config.data_version == base.data_version
    assert config.provinces == base.provinces
    assert config.future_periods == base.future_periods
    assert config.demand_projection_point == DemandProjectionPoint.PeriodEnd


def test_one_module_per_sector(base: CANOEBaseConfig):
    with pytest.raises(ValidationError, match="more than one module per sector"):
        CANOECompilerConfig.model_validate(
            {
                "base": base,
                "sectors": {
                    "transportation": {
                        "module_name": "cef",
                        "sector": "TRP",
                        "scenario": "Global Net-zero",
                    },
                    "transportation_ghost": {
                        "module_name": "ghost",
                        "sector": "TRP",
                        "fuels": ["ELC"],
                    },
                },
            }
        )
