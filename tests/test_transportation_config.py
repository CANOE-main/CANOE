import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from canoe.common import CANOEFuel, CANOEProvince
from canoe.common.projections import DemandProjectionPoint
from canoe.initializer import CANOEBaseConfig
from canoe.sector_config import resolve_sector_config
from canoe.transportation.config import CANOETransportationConfig
from canoe.transportation.technology_catalog import (
    Infrastructure,
    Powertrain,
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


def _raw() -> dict[str, Any]:
    with DEFAULT_CONFIG.open("rb") as f:
        return tomllib.load(f)


def _config(base: CANOEBaseConfig, **overrides: Any) -> CANOETransportationConfig:
    return resolve_sector_config({**_raw(), **overrides}, base)


class TestDefaultConfig:
    def test_resolves_with_inherited_fields(self, base: CANOEBaseConfig):
        config = resolve_sector_config(DEFAULT_CONFIG, base)
        assert isinstance(config, CANOETransportationConfig)
        assert config.data_version == base.data_version
        assert config.provinces == base.provinces
        assert config.existing_periods == base.existing_periods
        assert config.demand_projection_point == DemandProjectionPoint.PeriodEnd
        assert config.get_dataset_code() == f"TRPHR{base.data_version}"

    def test_options_of_the_previous_default_scenario(self, base: CANOEBaseConfig):
        config = _config(base)
        assert config.source_years.ceud == 2023
        assert config.range_representation == RangeRepresentation.NewCapacityShares
        assert not config.lifetimes.survival_curves
        assert config.chargers.charging_profile == "nhts"
        assert config.chargers.light_duty_utilisation == 0.2
        assert config.chargers.light_duty_charging_flexibility == 0.02
        assert config.embodied_emissions is not None
        assert config.retail_price_equivalent is not None
        assert config.retail_price_equivalent.light_duty == 1.5
        assert config.proxies.fuel_shares == {
            CANOEProvince.ALBERTA: "CA",
            CANOEProvince.NEWFOUNDLAND_AND_LABRADOR: "CA",
        }
        assert config.proxies.medium_truck_classes == CANOEProvince.ONTARIO

    def test_optional_tables(self, base: CANOEBaseConfig):
        raw = _raw()
        # TOML has no null: leaving a table or key out turns it off
        del raw["embodied_emissions"]
        del raw["retail_price_equivalent"]
        del raw["chargers"]["charging_profile"]
        config = resolve_sector_config(raw, base)
        assert config.embodied_emissions is None
        assert config.retail_price_equivalent is None
        assert config.chargers.charging_profile is None


class TestValidation:
    def test_rejects_unknown_option(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="range_representation"):
            _config(base, range_representation="none")

    def test_rejects_unknown_field(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="vkt_schedules"):
            _config(base, vkt_schedules=True)

    def test_rejects_proxy_without_data(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="only Ontario has data"):
            _config(base, proxies={"vehicle_ages": "QC"})

    def test_rejects_wards(self, base: CANOEBaseConfig):
        # Wards shares are proprietary: MTO (Ontario) is the only source
        with pytest.raises(ValidationError, match="medium_truck_classes"):
            _config(base, proxies={"medium_truck_classes": "wards"})

    def test_rejects_non_positive_evs_per_port(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="light_duty_evs_per_port"):
            _config(base, chargers={"light_duty_evs_per_port": 0})


class TestCatalog:
    def test_names_unique(self):
        for ranges in RangeRepresentation:
            names = [t.name() for t in vehicle_technologies(ranges)]
            assert len(names) == len(set(names))

    def test_every_class_serves_its_own_demand(self):
        demands = [c.demand() for c in TransportClass]
        assert len(set(demands)) == len(demands)
        assert set(demands) == set(TransportDemand) - {TransportDemand.OffRoad}

    def test_archetypes_replace_the_ranges(self):
        archetypes = vehicle_technologies(RangeRepresentation.RepresentativeArchetype)
        powertrains = {t.powertrain for t in archetypes}
        assert Powertrain.BatteryElectricArchetype in powertrains
        assert Powertrain.BatteryElectric300 not in powertrains
        # Ranges only exist for new light-duty vehicles
        ranges = vehicle_technologies(RangeRepresentation.NewCapacityShares)
        assert {t.powertrain for t in ranges if t.existing} >= {
            Powertrain.BatteryElectric,
            Powertrain.GasolinePlugInHybrid,
        }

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

    def test_plug_in_hybrids_take_fuel_and_electricity(self):
        phevs = [
            t
            for t in vehicle_technologies(RangeRepresentation.NewCapacityShares)
            if t.powertrain.is_plug_in_hybrid()
        ]
        assert phevs
        for technology in phevs:
            fuel, electricity = technology.input_commodities()
            assert fuel in ("T_gsl", "T_dsl")
            assert electricity.startswith("T_elc_") and electricity.endswith("_chrg")
