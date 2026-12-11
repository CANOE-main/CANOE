import tomllib
from pathlib import Path

import pytest

from canoe.common import CANOEFuel
from canoe.common.projections import DemandProjectionPoint
from canoe.initializer import CANOEBaseConfig
from canoe.sector_config import resolve_sector_config
from canoe.transportation.config import CANOETransportationConfig
from canoe.transportation.technology_catalog import (
    Infrastructure,
    RangeRepresentation,
    TransportClass,
    TransportDemand,
    vehicle_technologies,
)

CONFIGURATION = Path(__file__).parents[1] / "configuration"
DEFAULT_CONFIG = CONFIGURATION / "transportation-default.toml"


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


class TestDefaultConfig:
    def test_resolves_with_inherited_fields(self, base: CANOEBaseConfig):
        config = resolve_sector_config(DEFAULT_CONFIG, base)
        assert isinstance(config, CANOETransportationConfig)
        assert config.data_version == base.data_version
        assert config.provinces == base.provinces
        assert config.existing_periods == base.existing_periods
        assert config.demand_projection_point == DemandProjectionPoint.PeriodEnd
        assert config.get_dataset_code() == f"TRPHR{base.data_version}"


class TestCatalog:
    def test_names_unique(self):
        for ranges in RangeRepresentation:
            names = [t.name() for t in vehicle_technologies(ranges)]
            assert len(names) == len(set(names))

    def test_every_class_serves_its_own_demand(self):
        demands = [c.demand() for c in TransportClass]
        assert len(set(demands)) == len(demands)
        assert set(demands) == set(TransportDemand) - {TransportDemand.OffRoad}

    def test_electric_inputs_come_from_chargers(self):
        for technology in vehicle_technologies(RangeRepresentation.NewCapacityShares):
            inputs = technology.input_commodities()
            assert "T_elc" not in inputs
            assert "T_h2" not in inputs
            light = technology.transport_class.is_light_duty()
            if technology.powertrain.fuels() == [CANOEFuel.Electricity]:
                expected = (
                    Infrastructure.LightDutyChargers
                    if light
                    else (Infrastructure.MediumHeavyDutyChargers)
                )
                assert inputs == [expected.output_commodity()]
