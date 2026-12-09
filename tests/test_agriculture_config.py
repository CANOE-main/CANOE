import tomllib
from pathlib import Path

import pytest

from canoe.agriculture.config import CANOEAgricultureConfig
from canoe.common.projections import CERGDPSource, CERScenario, DemandProjectionPoint
from canoe.initializer import CANOEBaseConfig
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"
DEFAULT_CONFIG = CONFIGURATION / "agriculture-default.toml"


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


class TestDefaultConfig:
    def test_resolves_to_agriculture_with_inherited_fields(self, base: CANOEBaseConfig):
        config = resolve_sector_config(DEFAULT_CONFIG, base)
        assert isinstance(config, CANOEAgricultureConfig)
        assert config.data_version == base.data_version
        assert config.provinces == base.provinces
        assert config.gdp == CERGDPSource(scenario=CERScenario.CanadaNetZero)
        assert config.demand_projection_point == DemandProjectionPoint.PeriodEnd
