import tomllib
from pathlib import Path
from typing import Any

import pytest

from canoe.common.projections import DemandProjectionPoint, StatCanPopulationSource
from canoe.initializer import CANOEBaseConfig
from canoe.residential.config import CANOEResidentialConfig
from canoe.residential.end_uses import ResidentialEndUse
from canoe.residential.technology_catalog import NewTechnology
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"
DEFAULT_CONFIG = CONFIGURATION / "residential-default.toml"


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


def _with_end_uses(base: CANOEBaseConfig, end_uses: dict[str, Any]):
    with DEFAULT_CONFIG.open("rb") as f:
        raw = tomllib.load(f)
    return resolve_sector_config({**raw, "end_uses": end_uses}, base)


class TestDefaultConfig:
    def test_resolves_to_residential_with_inherited_fields(self, base: CANOEBaseConfig):
        config = resolve_sector_config(DEFAULT_CONFIG, base)
        assert isinstance(config, CANOEResidentialConfig)
        assert config.data_version == base.data_version
        assert config.provinces == base.provinces
        assert config.period_step == base.period_step
        assert config.demand_projection_point == DemandProjectionPoint.PeriodEnd
        assert config.population == StatCanPopulationSource()
        assert config.get_dataset_code() == f"RESHR{base.data_version}"


class TestEndUses:
    def test_heat_pump_under_one_table_serves_only_it(self, base: CANOEBaseConfig):
        config = _with_end_uses(
            base,
            {
                "space heating": {
                    "new_technologies": ["air-source heat pump high efficiency"]
                }
            },
        )
        assert config.end_uses.new_technologies() == {
            NewTechnology.AirSourceHeatPumpHighEfficiency: [
                ResidentialEndUse.SpaceHeating
            ]
        }
