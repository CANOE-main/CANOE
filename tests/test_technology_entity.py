import pytest
from canoe_schema.v4_0 import CommodityTypeCode, OperatorCode

from canoe.canoe_objects.array_types import (
    RegionalValuesArray,
    RegionPeriodArray,
    RegionVintageArray,
    RegionVintagePeriodArray,
)
from canoe.canoe_objects.fuel_serving_tech import (
    FuelGrouping,
    FuelServingTechnologyEntity,
)
from canoe.canoe_objects.technology import TechnologyEntity
from canoe.common import CANOEFuel, CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier

REGIONS = [CANOEProvince.ONTARIO, CANOEProvince.QUEBEC]
DATA_ID = DatasetIdentifier(CANOESector.Commercial, "TEST", "000")


def _technology() -> TechnologyEntity:
    return TechnologyEntity("TECH", "OUT", DATA_ID)


def _efficiency(vintages: list[int], value: float = 1.0) -> RegionVintageArray:
    return RegionVintageArray(REGIONS, vintages, fill=value)


class TestTechnologyEntityValidation:
    def test_splits_add_up_to_more_than_one(self):
        technology = (
            _technology()
            .with_efficiency("A", _efficiency([2020]))
            .with_efficiency("B", _efficiency([2020]))
            .with_input_split("A", RegionPeriodArray(REGIONS, [2025], fill=0.6))
            .with_input_split("B", RegionPeriodArray(REGIONS, [2025], fill=0.6))
        )
        with pytest.raises(ValueError, match="add up to"):
            technology.validate()

    def test_capacity_factor_limit_per_operator(self):
        technology = (
            _technology()
            .with_efficiency("IN", _efficiency([2025]))
            .with_limit_annual_capacity_factor(
                RegionVintageArray(REGIONS, [2025], fill=0.4), OperatorCode.GE
            )
            .with_limit_annual_capacity_factor(
                RegionVintageArray(REGIONS, [2025], fill=0.5), OperatorCode.LE
            )
            # Same output and operator: replaces the upper bound
            .with_limit_annual_capacity_factor(
                RegionVintageArray(REGIONS, [2025], fill=0.6), OperatorCode.LE
            )
        )
        technology.validate()
        limits = technology.capacity_factor_limits
        assert list(limits) == [("OUT", OperatorCode.GE), ("OUT", OperatorCode.LE)]
        assert (
            limits[("OUT", OperatorCode.LE)].parameter.values.to_records()[0]["value"]
            == 0.6
        )

    def test_process_lifetime_overrides_lifetime_for_costs(self):
        lifetimes = RegionVintageArray(REGIONS, [2025], fill=5)
        technology = (
            _technology()
            .with_efficiency("IN", _efficiency([2025]))
            .with_lifetime(RegionalValuesArray(REGIONS, fill=20))
            .with_lifetime_process(lifetimes)
            .with_fixed_cost(RegionVintagePeriodArray(REGIONS, [2025], [2030], fill=1))
        )
        with pytest.raises(ValueError, match="after the end of life"):
            technology.validate()


FUELS = [CANOEFuel.Electricity, CANOEFuel.NaturalGas]


def _fuel_serving(grouping: FuelGrouping) -> FuelServingTechnologyEntity:
    return FuelServingTechnologyEntity(
        sector=CANOESector.Commercial,
        short_desc="OTH",
        fuels=FUELS,
        fuel_import_flag={f: CommodityTypeCode.A for f in FUELS},
        output_commodity_name="OUT",
        data_id=DATA_ID,
        grouping=grouping,
    )


class TestFuelGrouping:
    def test_per_fuel_builds_one_technology_per_fuel(self):
        entity = _fuel_serving(FuelGrouping.PerFuel).with_efficiencies(
            {f: _efficiency([2025]) for f in FUELS}
        )
        technologies = entity.to_technology_entities()
        assert [t.name for t in technologies] == ["C_OTH_ELC", "C_OTH_NG"]
        assert all(len(t.inputs) == 1 for t in technologies)

    def test_shared_builds_one_technology_with_all_inputs(self):
        entity = (
            _fuel_serving(FuelGrouping.Shared)
            .with_efficiencies({f: _efficiency([2025]) for f in FUELS})
            .with_input_splits(
                {f: RegionPeriodArray(REGIONS, [2025], fill=0.5) for f in FUELS}
            )
            .with_lifetimes(RegionalValuesArray(REGIONS, fill=10))
        )
        (technology,) = entity.to_technology_entities()
        assert technology.name == "C_OTH"
        assert len(technology.inputs) == 2
        assert len(technology.input_splits) == 2
        technology.validate()
