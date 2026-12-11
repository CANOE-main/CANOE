import tomllib
from pathlib import Path
from typing import Any

import pytest

from canoe.common import CANOEFuel
from canoe.common.projections import CERGDPSource, CERScenario, DemandProjectionPoint
from canoe.industry.config import CANOEIndustryConfig
from canoe.industry.subsectors import IndustrySubsector
from canoe.initializer import CANOEBaseConfig
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"
DEFAULT_CONFIG = CONFIGURATION / "industry-default.toml"


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


def _config(base: CANOEBaseConfig, **overrides: Any) -> CANOEIndustryConfig:
    with DEFAULT_CONFIG.open("rb") as f:
        raw = tomllib.load(f)
    return resolve_sector_config({**raw, **overrides}, base)


class TestDefaultConfig:
    def test_resolves_to_industry_with_inherited_fields(self, base: CANOEBaseConfig):
        config = resolve_sector_config(DEFAULT_CONFIG, base)
        assert isinstance(config, CANOEIndustryConfig)
        assert config.data_version == base.data_version
        assert config.provinces == base.provinces
        assert config.gdp == CERGDPSource(scenario=CERScenario.CanadaNetZero)
        assert config.demand_projection_point == DemandProjectionPoint.PeriodEnd
        assert config.get_dataset_code() == f"INDHR{base.data_version}"


class TestSubsectors:
    def test_fuels_override_only_that_subsector(self, base: CANOEBaseConfig):
        config = _config(
            base, subsectors={"pulp and paper": {"fuels": ["WOOD", "ELC"]}}
        )
        assert config.fuels_of(IndustrySubsector.PulpAndPaper) == [
            CANOEFuel.Wood,
            CANOEFuel.Electricity,
        ]
        assert config.fuels_of(IndustrySubsector.Cement) == config.fuels
