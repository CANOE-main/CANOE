import sqlite3
from dataclasses import replace

import pandas as pd
import pytest
from canoe_schema.sql import get_sql_schema
from canoe_schema.v4_0 import OperatorCode

from canoe.canoe_objects.technology import TechnologyEntity
from canoe.common import CANOEEmission, CANOEFuel, CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier
from canoe.transportation.entities import (
    InfrastructureParameters,
    TransportationEntities,
    VehicleParameters,
    build_demand,
    build_infrastructure_technologies,
    build_offroad_energy,
    build_range_group,
    build_vehicle_technologies,
    build_vehicle_technology,
)
from canoe.transportation.technology_catalog import (
    Infrastructure,
    Powertrain,
    RangeRepresentation,
    TransportClass,
    TransportDemand,
    VehicleTechnology,
    infrastructure_technologies,
    range_groups,
    vehicle_technologies,
)

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
REGIONS = [ON, QC]
EXISTING_PERIODS = [2015, 2020]
MODEL_PERIODS = [2025, 2030]
LIFETIME = 30.0
DATA_ID = DatasetIdentifier(CANOESector.Transportation, "HR", "001")
MARINE_HFO_EXISTING = VehicleTechnology(
    TransportClass.FreightMarine, Powertrain.HeavyFuelOil, True
)


@pytest.fixture
def db() -> sqlite3.Connection:
    """Base database with the rows canoe-base would have seeded"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.executemany(
        "INSERT INTO data_set (data_id) VALUES (?)",
        [("TRPHR001",), ("TRPHRON001",), ("TRPHRQC001",)],
    )
    db.executemany("INSERT INTO region (region) VALUES (?)", [("ON",), ("QC",)])
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, ?)",
        [
            (0, 2015, "e"),
            (1, 2020, "e"),
            (2, 2025, "f"),
            (3, 2030, "f"),
            (4, 2035, "f"),
        ],
    )
    db.execute(
        "INSERT INTO time_season (sequence, season, segment_fraction) "
        + "VALUES (0, 'D001', 1.0)"
    )
    db.executemany(
        "INSERT INTO time_of_day (sequence, tod, hours) VALUES (?, ?, 12)",
        [(0, "H01"), (1, "H02")],
    )
    # Registered by the central emissions step in the pipeline
    db.executemany(
        "INSERT INTO commodity_label (commodity) VALUES (?)",
        [("co2",), ("ch4",), ("n2o",)],
    )
    return db


def _demands() -> pd.DataFrame:
    """Dummy demands: 10 in every region and period, none for QC's marine freight"""
    rows = [
        (region, period, demand, 0.0 if (region, demand) == (QC, marine) else 10.0)
        for marine in [TransportDemand.FreightMarine]
        for region in REGIONS
        for period in MODEL_PERIODS
        for demand in TransportDemand
    ]
    return pd.DataFrame(rows, columns=["region", "period", "demand", "value"])


def _dummy_parameters(technologies: list[VehicleTechnology]) -> VehicleParameters:
    """
    Simple dummy parameters (D7): an efficiency of 2 for every technology, region and
    vintage; 5 units of existing capacity per existing vintage, but none of HFO ships
    in Quebec; a lifetime of 30 years; for road vehicles, a capacity to activity of
    1.3 and a capacity factor of 0.5; plug-in hybrids taking 60% of their fuel and
    40% of electricity; an investment cost of 100 and a variable cost of 1 in every
    period while alive.
    """
    road_classes = [c for c in TransportClass if c.is_road()]
    plug_in_hybrids = [t for t in technologies if t.powertrain.is_plug_in_hybrid()]

    def keys(technology: VehicleTechnology) -> list[tuple]:
        vintages = EXISTING_PERIODS if technology.existing else MODEL_PERIODS
        return [
            (region, technology.transport_class, technology.powertrain, vintage)
            for region in REGIONS
            for vintage in vintages
        ]

    columns = ["region", "transport_class", "powertrain", "vintage"]
    all_keys = [k for t in technologies for k in keys(t)]
    existing_keys = [k for t in technologies if t.existing for k in keys(t)]
    new_keys = [k for t in technologies if not t.existing for k in keys(t)]
    no_marine_hfo_in_qc = (
        QC,
        MARINE_HFO_EXISTING.transport_class,
        MARINE_HFO_EXISTING.powertrain,
    )
    return VehicleParameters(
        efficiency=pd.DataFrame(
            [(*k, 2.0) for k in all_keys], columns=[*columns, "efficiency"]
        ),
        existing_capacity=pd.DataFrame(
            [(*k, 0.0 if k[:3] == no_marine_hfo_in_qc else 5.0) for k in existing_keys],
            columns=[*columns, "capacity"],
        ),
        lifetime=pd.DataFrame(
            [
                (region, t.transport_class, t.powertrain, LIFETIME)
                for region in REGIONS
                for t in technologies
            ],
            columns=["region", "transport_class", "powertrain", "lifetime"],
        ).drop_duplicates(),
        capacity_to_activity=pd.DataFrame(
            [(region, c, 1.3) for region in REGIONS for c in road_classes],
            columns=["region", "transport_class", "capacity_to_activity"],
        ),
        capacity_factor=pd.DataFrame(
            [(region, c, 0.5) for region in REGIONS for c in road_classes],
            columns=["region", "transport_class", "factor"],
        ),
        input_split=pd.DataFrame(
            [
                (region, t.transport_class, t.powertrain, period, fuel, share)
                for t in plug_in_hybrids
                for region in REGIONS
                for period in MODEL_PERIODS
                for fuel, share in zip(t.powertrain.fuels(), [0.6, 0.4], strict=True)
            ],
            columns=[
                "region",
                "transport_class",
                "powertrain",
                "period",
                "fuel",
                "share",
            ],
        ),
        investment_cost=pd.DataFrame(
            [(*k, 100.0) for k in new_keys], columns=[*columns, "cost"]
        ),
        variable_cost=pd.DataFrame(
            [
                (*k, period, 1.0)
                for k in all_keys
                for period in MODEL_PERIODS
                if k[3] <= period < k[3] + LIFETIME
            ],
            columns=[*columns, "period", "cost"],
        ),
        embodied_emission=pd.DataFrame(
            [
                (*k, emission, value)
                for k in new_keys
                if k[1] in (TransportClass.Cars, TransportClass.HeavyTrucks)
                for emission, value in [
                    (CANOEEmission.CO2, 10.0),
                    (CANOEEmission.CH4, 0.02),
                ]
            ],
            columns=[*columns, "emission", "value"],
        ),
        survival_curve=pd.DataFrame(columns=[*columns, "age", "fraction"]),
        efficiency_notes="dummy efficiency",
        existing_capacity_notes="dummy stock",
        lifetime_notes="dummy lifetime",
        capacity_to_activity_notes="dummy capacity to activity",
        capacity_factor_notes="dummy capacity factor",
        input_split_notes="dummy input split",
        investment_cost_notes="dummy investment cost",
        variable_cost_notes="dummy variable cost",
        embodied_emission_notes="dummy embodied emissions",
        survival_curve_notes="dummy survival curve",
    )


def _all_entities(ranges: RangeRepresentation) -> TransportationEntities:
    """Every demand and technology of the catalog, with dummy parameters"""
    demands = [
        build_demand(d, _demands(), REGIONS, MODEL_PERIODS, "dummy demand", DATA_ID)
        for d in TransportDemand
    ]
    technologies = vehicle_technologies(ranges)
    vehicles = build_vehicle_technologies(
        technologies,
        _dummy_parameters(technologies),
        REGIONS,
        EXISTING_PERIODS,
        MODEL_PERIODS,
        DATA_ID,
    )
    groups = [
        build_range_group(
            group,
            _range_shares(technologies),
            vehicles,
            MODEL_PERIODS,
            "dummy shares",
            DATA_ID,
        )
        for group in range_groups(ranges)
    ]
    return TransportationEntities(
        demands=[d for d in demands if d is not None],
        vehicles=vehicles,
        infrastructure=_infrastructure(_dummy_infrastructure_parameters()),
        offroad_energy=build_offroad_energy(REGIONS, MODEL_PERIODS, DATA_ID),
        range_groups=[g for g in groups if g is not None],
        data_id=DATA_ID,
    )


def _range_shares(technologies: list[VehicleTechnology]) -> pd.DataFrame:
    """Dummy shares: BEV150 to BEV400 0.1, 0.2, 0.3, 0.4; PHEV35 and 50 0.5 each"""
    shares = {
        Powertrain.BatteryElectric150: 0.1,
        Powertrain.BatteryElectric200: 0.2,
        Powertrain.BatteryElectric300: 0.3,
        Powertrain.BatteryElectric400: 0.4,
        Powertrain.GasolinePlugInHybrid35: 0.5,
        Powertrain.GasolinePlugInHybrid50: 0.5,
    }
    return pd.DataFrame(
        [
            (region, t.transport_class, t.powertrain, period, shares[t.powertrain])
            for t in technologies
            if t.powertrain in shares
            for region in REGIONS
            for period in MODEL_PERIODS
        ],
        columns=["region", "transport_class", "powertrain", "vintage", "share"],
    )


def _dummy_infrastructure_parameters() -> InfrastructureParameters:
    """
    Simple dummy parameters (D7): chargers with an efficiency of 1, 2 GW of existing
    capacity in the last existing vintage, a capacity to activity of 31.536 PJ/GW
    and an annual capacity factor of 0.2 (light-duty: a seasonal floor of 0.196, with an
    hourly profile of 0.1 and 0.3); H2 stations with an efficiency of 0.995; a
    lifetime of 15 years; an investment cost of 50 and a fixed cost of 2 in every
    period while alive.
    """
    last_existing = EXISTING_PERIODS[-1]
    chargers = [
        Infrastructure.LightDutyChargers,
        Infrastructure.MediumHeavyDutyChargers,
    ]
    keys = [
        (region, t.infrastructure, vintage)
        for t in infrastructure_technologies()
        for region in REGIONS
        for vintage in ([last_existing] if t.existing else MODEL_PERIODS)
    ]
    columns = ["region", "infrastructure", "vintage"]
    return InfrastructureParameters(
        efficiency=pd.DataFrame(
            [(*k, 1.0 if k[1] in chargers else 0.995) for k in keys],
            columns=[*columns, "efficiency"],
        ),
        existing_capacity=pd.DataFrame(
            [(*k, 2.0) for k in keys if k[2] == last_existing],
            columns=[*columns, "capacity"],
        ),
        lifetime=pd.DataFrame(
            [(region, i, 15.0) for region in REGIONS for i in Infrastructure],
            columns=["region", "infrastructure", "lifetime"],
        ),
        capacity_to_activity=pd.DataFrame(
            [(region, i, 31.536) for region in REGIONS for i in chargers],
            columns=["region", "infrastructure", "capacity_to_activity"],
        ),
        capacity_factor=pd.DataFrame(
            [
                (region, Infrastructure.MediumHeavyDutyChargers, OperatorCode.E, 0.2)
                for region in REGIONS
            ],
            columns=["region", "infrastructure", "operator", "factor"],
        ),
        seasonal_capacity_factor=pd.DataFrame(
            [
                (region, Infrastructure.LightDutyChargers, "D001", OperatorCode.GE, 0.196)
                for region in REGIONS
            ],
            columns=["region", "infrastructure", "season", "operator", "factor"],
        ),
        charging_profile=pd.DataFrame(
            [
                (region, "D001", tod, factor)
                for region in REGIONS
                for tod, factor in [("H01", 0.1), ("H02", 0.3)]
            ],
            columns=["region", "season", "tod", "factor"],
        ),
        investment_cost=pd.DataFrame(
            [(*k, 50.0) for k in keys if k[2] in MODEL_PERIODS],
            columns=[*columns, "cost"],
        ),
        fixed_cost=pd.DataFrame(
            [
                (*k, period, 2.0)
                for k in keys
                for period in MODEL_PERIODS
                if k[2] <= period
            ],
            columns=[*columns, "period", "cost"],
        ),
        efficiency_notes="dummy efficiency",
        existing_capacity_notes="dummy stock",
        lifetime_notes="dummy lifetime",
        capacity_to_activity_notes="dummy capacity to activity",
        capacity_factor_notes="dummy capacity factor",
        charging_profile_notes="dummy charging profile",
        investment_cost_notes="dummy investment cost",
        fixed_cost_notes="dummy fixed cost",
    )


def _infrastructure(
    parameters: InfrastructureParameters,
) -> list[TechnologyEntity]:
    return build_infrastructure_technologies(
        infrastructure_technologies(),
        parameters,
        REGIONS,
        EXISTING_PERIODS,
        MODEL_PERIODS,
        DATA_ID,
    )


class TestExistingRoad:
    def test_capacity_factor_only_in_the_vintages_built(self):
        technology = VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, True)
        parameters = _dummy_parameters([technology])
        only_2020 = parameters.efficiency["vintage"] == 2020
        parameters = replace(parameters, efficiency=parameters.efficiency[only_2020])
        entity = build_vehicle_technology(
            technology,
            parameters,
            REGIONS,
            EXISTING_PERIODS,
            MODEL_PERIODS,
            DATA_ID,
        )
        assert entity is not None
        limit = entity.capacity_factor_limits[("T_D_PKM_LDV_C", OperatorCode.E)]
        assert {r["vintage"] for r in limit.parameter.values.to_records()} == {2020}


class TestWholeCatalog:
    @pytest.mark.parametrize("ranges", list(RangeRepresentation))
    def test_builds_together(self, db: sqlite3.Connection, ranges: RangeRepresentation):
        _all_entities(ranges).build(db)

        names = {row[0] for row in db.execute("SELECT tech FROM technology")}
        assert names == {
            *(t.name() for t in vehicle_technologies(ranges)),
            *(t.name() for t in infrastructure_technologies()),
            "T_OFF",
        }
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []

    def test_fuel_imports(self, db: sqlite3.Connection):
        entities = _all_entities(RangeRepresentation.NewCapacityShares)
        # Electricity and hydrogen through the chargers and H2 stations
        assert {f.fuel for f in entities.fuel_imports()} == {
            CANOEFuel.Gasoline,
            CANOEFuel.Diesel,
            CANOEFuel.CompressedNaturalGas,
            CANOEFuel.LiquifiedNaturalGas,
            CANOEFuel.JetFuel,
            CANOEFuel.SyntheticJetFuel,
            CANOEFuel.MarineDieselOil,
            CANOEFuel.HeavyFuelOil,
            CANOEFuel.Electricity,
            CANOEFuel.Hydrogen,
        }
        entities.build(db)
        assert db.execute(
            "SELECT name, flag FROM commodity WHERE name IN ('T_elc', 'T_h2') "
            + "ORDER BY name"
        ).fetchall() == [("T_elc", "p"), ("T_h2", "a")]


class TestInfrastructure:
    def test_chargers_in_gigawatts(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        assert db.execute(
            "SELECT region, vintage, capacity, units FROM existing_capacity "
            + "WHERE tech = 'T_MHDV_CHRG-EXS' ORDER BY region"
        ).fetchall() == [("ON", 2020, 2.0, "GW"), ("QC", 2020, 2.0, "GW")]
        assert db.execute(
            "SELECT DISTINCT c2a, units FROM capacity_to_activity "
            + "WHERE tech = 'T_LDV_CHRG-NEW'"
        ).fetchall() == [(31.536, "PJ/GW.y")]
        assert db.execute(
            "SELECT DISTINCT tech_or_group, operator, factor "
            + "FROM limit_annual_capacity_factor "
            + "WHERE tech_or_group LIKE '%CHRG%' ORDER BY tech_or_group"
        ).fetchall() == [
            ("T_MHDV_CHRG-EXS", "e", 0.2),
            ("T_MHDV_CHRG-NEW", "e", 0.2),
        ]
        assert db.execute(
            "SELECT tech_or_group, region, season, operator, factor "
            + "FROM limit_seasonal_capacity_factor WHERE region = 'ON' "
            + "ORDER BY tech_or_group"
        ).fetchall() == [
            ("T_LDV_CHRG-EXS", "ON", "D001", "ge", 0.196),
            ("T_LDV_CHRG-NEW", "ON", "D001", "ge", 0.196),
        ]


def _survival_curve(technologies: list[VehicleTechnology]) -> pd.DataFrame:
    """Every vintage of `technologies`: 100% at 0 years, 50% at 10, none at 20"""
    return pd.DataFrame(
        [
            (region, t.transport_class, t.powertrain, vintage, age, fraction)
            for t in technologies
            for region in REGIONS
            for vintage in (EXISTING_PERIODS if t.existing else MODEL_PERIODS)
            for age, fraction in [(0, 1.0), (10, 0.5), (20, 0.0)]
        ],
        columns=[
            "region",
            "transport_class",
            "powertrain",
            "vintage",
            "age",
            "fraction",
        ],
    )


class TestSurvivalCurves:
    def test_only_in_the_vintages_built(self):
        technology = VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, True)
        parameters = _dummy_parameters([technology])
        only_2020 = parameters.efficiency["vintage"] == 2020
        parameters = replace(
            parameters,
            efficiency=parameters.efficiency[only_2020],
            survival_curve=_survival_curve([technology]),
        )
        entity = build_vehicle_technology(
            technology, parameters, REGIONS, EXISTING_PERIODS, MODEL_PERIODS, DATA_ID
        )
        assert entity is not None and entity.survival_curve is not None
        records = entity.survival_curve.values.to_records()
        assert {r["vintage"] for r in records} == {2020}
