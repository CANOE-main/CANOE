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


def _offroad_technologies() -> list[VehicleTechnology]:
    return [
        t
        for t in vehicle_technologies(RangeRepresentation.NewCapacityShares)
        if not t.transport_class.is_road()
    ]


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


def _offroad_entities() -> TransportationEntities:
    demands = [
        build_demand(
            demand, _demands(), REGIONS, MODEL_PERIODS, "dummy demand", DATA_ID
        )
        for demand in [
            *(c.demand() for c in TransportClass.offroad_modes()),
            TransportDemand.OffRoad,
        ]
    ]
    technologies = _offroad_technologies()
    return TransportationEntities(
        demands=[d for d in demands if d is not None],
        vehicles=build_vehicle_technologies(
            technologies,
            _dummy_parameters(technologies),
            REGIONS,
            EXISTING_PERIODS,
            MODEL_PERIODS,
            DATA_ID,
        ),
        infrastructure=[],
        offroad_energy=build_offroad_energy(REGIONS, MODEL_PERIODS, DATA_ID),
        range_groups=[],
        data_id=DATA_ID,
    )


def _existing_road_technologies() -> list[VehicleTechnology]:
    return [
        t
        for t in vehicle_technologies(RangeRepresentation.NewCapacityShares)
        if t.transport_class.is_road() and t.existing
    ]


def _road_entities(technologies: list[VehicleTechnology]) -> TransportationEntities:
    """The road demands and `technologies`, with dummy parameters"""
    demands = [
        build_demand(
            c.demand(), _demands(), REGIONS, MODEL_PERIODS, "dummy demand", DATA_ID
        )
        for c in TransportClass
        if c.is_road()
    ]
    return TransportationEntities(
        demands=[d for d in demands if d is not None],
        vehicles=build_vehicle_technologies(
            technologies,
            _dummy_parameters(technologies),
            REGIONS,
            EXISTING_PERIODS,
            MODEL_PERIODS,
            DATA_ID,
        ),
        infrastructure=[],
        offroad_energy=None,
        range_groups=[],
        data_id=DATA_ID,
    )


def _existing_road_entities() -> TransportationEntities:
    return _road_entities(_existing_road_technologies())


def _new_road_technologies(ranges: RangeRepresentation) -> list[VehicleTechnology]:
    return [
        t
        for t in vehicle_technologies(ranges)
        if t.transport_class.is_road() and not t.existing
    ]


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


class TestDemand:
    def test_positive_demand_in_its_units(self, db: sqlite3.Connection):
        entity = build_demand(
            TransportDemand.FreightMarine,
            _demands(),
            REGIONS,
            MODEL_PERIODS,
            "dummy demand",
            DATA_ID,
        )
        assert entity is not None
        entity.build(db)

        assert db.execute("SELECT name, flag, units FROM commodity").fetchall() == [
            ("T_D_TKM_HDV_WT", "d", "billion tonne-km")
        ]
        assert db.execute(
            "SELECT region, period, demand, units, data_id FROM demand"
        ).fetchall() == [
            ("ON", 2025, 10.0, "billion tonne-km", "TRPHRON001"),
            ("ON", 2030, 10.0, "billion tonne-km", "TRPHRON001"),
        ]

    def test_none_without_demand(self):
        demands = _demands().assign(value=0.0)
        assert (
            build_demand(
                TransportDemand.Cars, demands, REGIONS, MODEL_PERIODS, "", DATA_ID
            )
            is None
        )


class TestOffroad:
    def test_every_technology_of_the_catalog(self, db: sqlite3.Connection):
        _offroad_entities().build(db)

        technologies = {
            row[0] for row in db.execute("SELECT tech FROM technology").fetchall()
        }
        assert technologies == {t.name() for t in _offroad_technologies()} | {"T_OFF"}
        assert db.execute(
            "SELECT DISTINCT annual, unlim_cap FROM technology WHERE tech != 'T_OFF'"
        ).fetchall() == [(1, 0)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []

    def test_existing_capacity_and_investment_costs(self, db: sqlite3.Connection):
        _offroad_entities().build(db)

        existing = db.execute(
            "SELECT DISTINCT tech, vintage, units FROM existing_capacity "
            + "WHERE tech LIKE '%HDV_RF%' ORDER BY tech, vintage"
        ).fetchall()
        assert existing == [
            ("T_HDV_RF_DSL-EXS", 2015, "billion tonne-km/y"),
            ("T_HDV_RF_DSL-EXS", 2020, "billion tonne-km/y"),
        ]
        invested = db.execute(
            "SELECT DISTINCT tech, units FROM cost_invest "
            + "WHERE tech LIKE '%HDV_RF%' ORDER BY tech"
        ).fetchall()
        assert invested == [
            ("T_HDV_RF_DSL-NEW", "M$/billion tonne-km/y"),
            ("T_HDV_RF_H2-NEW", "M$/billion tonne-km/y"),
            ("T_HDV_RF_LNG-NEW", "M$/billion tonne-km/y"),
        ]

    def test_hydrogen_trains_take_station_hydrogen(self, db: sqlite3.Connection):
        _offroad_entities().build(db)

        assert db.execute(
            "SELECT DISTINCT input_comm, output_comm FROM efficiency "
            + "WHERE tech = 'T_HDV_RICP_H2-NEW'"
        ).fetchall() == [("T_h2_mhdv", "T_D_PKM_HDV_R")]
        assert db.execute(
            "SELECT flag FROM commodity WHERE name = 'T_h2_mhdv'"
        ).fetchall() == [("a",)]

    def test_offroad_energy_is_a_diesel_pass_through(self, db: sqlite3.Connection):
        _offroad_entities().build(db)

        assert db.execute(
            "SELECT annual, unlim_cap FROM technology WHERE tech = 'T_OFF'"
        ).fetchall() == [(1, 1)]
        assert db.execute(
            "SELECT DISTINCT input_comm, output_comm, efficiency, units "
            + "FROM efficiency WHERE tech = 'T_OFF'"
        ).fetchall() == [("T_dsl", "T_D_PJ_OFF", 1.0, "PJ/PJ")]

    def test_fuel_imports(self):
        imports = {f.fuel: f.provinces for f in _offroad_entities().fuel_imports()}
        assert set(imports) == {
            CANOEFuel.JetFuel,
            CANOEFuel.SyntheticJetFuel,
            CANOEFuel.Diesel,
            CANOEFuel.LiquifiedNaturalGas,
            CANOEFuel.MarineDieselOil,
            CANOEFuel.HeavyFuelOil,
        }
        assert imports[CANOEFuel.HeavyFuelOil] == (ON, QC)  # new HFO ships in QC

    def test_existing_left_out_of_regions_without_stock(self):
        technologies = _offroad_technologies()
        entity = build_vehicle_technology(
            MARINE_HFO_EXISTING,
            _dummy_parameters(technologies),
            REGIONS,
            EXISTING_PERIODS,
            MODEL_PERIODS,
            DATA_ID,
        )
        assert entity is not None
        assert entity.input_regions("T_hfo") == [ON]

    def test_a_lifetime_is_required(self):
        technologies = _offroad_technologies()
        parameters = _dummy_parameters(technologies)
        parameters = replace(parameters, lifetime=parameters.lifetime.iloc[:0])
        with pytest.raises(ValueError, match="T_HDV_AJP_JTF-EXS: no lifetime"):
            build_vehicle_technologies(
                technologies,
                parameters,
                REGIONS,
                EXISTING_PERIODS,
                MODEL_PERIODS,
                DATA_ID,
            )


class TestExistingRoad:
    def test_every_technology_of_the_catalog(self, db: sqlite3.Connection):
        _existing_road_entities().build(db)

        technologies = {
            row[0] for row in db.execute("SELECT tech FROM technology").fetchall()
        }
        assert technologies == {t.name() for t in _existing_road_technologies()}
        assert db.execute("SELECT COUNT(*) FROM cost_invest").fetchone() == (0,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []

    def test_capacity_in_vehicles(self, db: sqlite3.Connection):
        _existing_road_entities().build(db)

        assert db.execute(
            "SELECT DISTINCT region, c2a, units "
            + "FROM capacity_to_activity WHERE tech = 'T_LDV_C_GSL-EXS'"
        ).fetchall() == [
            ("ON", 1.3, "billion passenger-km/thousand vehicles.y"),
            ("QC", 1.3, "billion passenger-km/thousand vehicles.y"),
        ]
        assert db.execute(
            "SELECT DISTINCT units FROM existing_capacity"
        ).fetchall() == [("thousand vehicles",)]

    def test_exact_capacity_factor_in_every_vintage(self, db: sqlite3.Connection):
        _existing_road_entities().build(db)

        assert db.execute(
            "SELECT region, vintage, output_comm, operator, factor "
            + "FROM limit_annual_capacity_factor WHERE tech_or_group = 'T_HDV_T_DSL-EXS' "
            + "ORDER BY region, vintage"
        ).fetchall() == [
            ("ON", 2015, "T_D_TKM_HDV_T", "e", 0.5),
            ("ON", 2020, "T_D_TKM_HDV_T", "e", 0.5),
            ("QC", 2015, "T_D_TKM_HDV_T", "e", 0.5),
            ("QC", 2020, "T_D_TKM_HDV_T", "e", 0.5),
        ]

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

    def test_plug_in_hybrids_take_fuel_and_charger_electricity(
        self, db: sqlite3.Connection
    ):
        _existing_road_entities().build(db)

        assert db.execute(
            "SELECT DISTINCT input_comm, efficiency FROM efficiency "
            + "WHERE tech = 'T_LDV_C_GSL_PHEV-EXS' ORDER BY input_comm"
        ).fetchall() == [("T_elc_ldv_chrg", 2.0), ("T_gsl", 2.0)]
        assert db.execute(
            "SELECT DISTINCT input_comm, operator, proportion "
            + "FROM limit_tech_input_split_annual "
            + "WHERE tech = 'T_LDV_C_GSL_PHEV-EXS' ORDER BY input_comm"
        ).fetchall() == [("T_elc_ldv_chrg", "e", 0.4), ("T_gsl", "e", 0.6)]

    def test_battery_electric_trucks_take_charger_electricity(
        self, db: sqlite3.Connection
    ):
        _existing_road_entities().build(db)

        assert db.execute(
            "SELECT DISTINCT input_comm FROM efficiency WHERE tech = 'T_MDV_T_BEV-EXS'"
        ).fetchall() == [("T_elc_mhdv_chrg",)]
        assert db.execute(
            "SELECT name, flag FROM commodity WHERE name LIKE 'T_elc%' ORDER BY name"
        ).fetchall() == [("T_elc_ldv_chrg", "a"), ("T_elc_mhdv_chrg", "a")]

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("capacity_to_activity", "T_LDV_C_GSL-EXS: no capacity to activity"),
            ("capacity_factor", "T_LDV_C_GSL-EXS: no capacity factor"),
            ("input_split", "T_LDV_C_GSL_PHEV-EXS: no input split"),
        ],
    )
    def test_required_road_parameters(self, field: str, message: str):
        technologies = _existing_road_technologies()
        parameters = _dummy_parameters(technologies)
        parameters = replace(parameters, **{field: getattr(parameters, field).iloc[:0]})
        with pytest.raises(ValueError, match=message):
            build_vehicle_technologies(
                technologies,
                parameters,
                REGIONS,
                EXISTING_PERIODS,
                MODEL_PERIODS,
                DATA_ID,
            )


class TestNewRoad:
    @pytest.mark.parametrize("ranges", list(RangeRepresentation))
    def test_every_technology_of_the_catalog(
        self, db: sqlite3.Connection, ranges: RangeRepresentation
    ):
        technologies = _new_road_technologies(ranges)
        _road_entities(technologies).build(db)

        names = {row[0] for row in db.execute("SELECT tech FROM technology")}
        assert names == {t.name() for t in technologies}
        assert db.execute("SELECT COUNT(*) FROM existing_capacity").fetchone() == (0,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []

    def test_buildable_in_the_model_periods(self, db: sqlite3.Connection):
        _road_entities(
            _new_road_technologies(RangeRepresentation.NewCapacityShares)
        ).build(db)

        assert db.execute(
            "SELECT region, vintage, cost, units FROM cost_invest "
            + "WHERE tech = 'T_LDV_C_BEV300-NEW' ORDER BY region, vintage"
        ).fetchall() == [
            ("ON", 2025, 100.0, "M$/thousand vehicles"),
            ("ON", 2030, 100.0, "M$/thousand vehicles"),
            ("QC", 2025, 100.0, "M$/thousand vehicles"),
            ("QC", 2030, 100.0, "M$/thousand vehicles"),
        ]
        assert db.execute(
            "SELECT DISTINCT vintage, operator, factor "
            + "FROM limit_annual_capacity_factor "
            + "WHERE tech_or_group = 'T_LDV_C_BEV300-NEW' ORDER BY vintage"
        ).fetchall() == [(2025, "e", 0.5), (2030, "e", 0.5)]

    def test_diesel_plug_in_hybrid_buses(self, db: sqlite3.Connection):
        _road_entities(
            _new_road_technologies(RangeRepresentation.NewCapacityShares)
        ).build(db)

        assert db.execute(
            "SELECT DISTINCT input_comm, operator, proportion "
            + "FROM limit_tech_input_split_annual "
            + "WHERE tech = 'T_HDV_BT_DSL_PHEV-NEW' ORDER BY input_comm"
        ).fetchall() == [("T_dsl", "e", 0.6), ("T_elc_mhdv_chrg", "e", 0.4)]

    def test_fuel_cells_take_station_hydrogen(self, db: sqlite3.Connection):
        _road_entities(
            _new_road_technologies(RangeRepresentation.NewCapacityShares)
        ).build(db)

        assert db.execute(
            "SELECT DISTINCT tech, input_comm FROM efficiency "
            + "WHERE tech IN ('T_LDV_C_FCEV400-NEW', 'T_HDV_T_FCHEV-NEW') "
            + "ORDER BY tech"
        ).fetchall() == [
            ("T_HDV_T_FCHEV-NEW", "T_h2_mhdv"),
            ("T_LDV_C_FCEV400-NEW", "T_h2_ldv"),
        ]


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
    def test_every_technology_of_the_catalog(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        # Only the existing chargers (no investment) can retire early
        assert db.execute(
            "SELECT tech, annual, retire FROM technology "
            + "WHERE tech LIKE '%CHRG%' OR tech LIKE '%REFUEL%' ORDER BY tech"
        ).fetchall() == [
            ("T_H2_LDV_REFUEL-NEW", 1, 0),
            ("T_H2_MHDV_REFUEL-NEW", 1, 0),
            ("T_LDV_CHRG-EXS", 0, 1),
            ("T_LDV_CHRG-NEW", 0, 0),
            ("T_MHDV_CHRG-EXS", 1, 1),
            ("T_MHDV_CHRG-NEW", 1, 0),
        ]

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

    def test_light_duty_chargers_follow_the_profile(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        assert db.execute(
            "SELECT tech, region, season, tod, factor FROM capacity_factor_tech "
            + "WHERE region = 'ON' ORDER BY tech, tod"
        ).fetchall() == [
            ("T_LDV_CHRG-EXS", "ON", "D001", "H01", 0.1),
            ("T_LDV_CHRG-EXS", "ON", "D001", "H02", 0.3),
            ("T_LDV_CHRG-NEW", "ON", "D001", "H01", 0.1),
            ("T_LDV_CHRG-NEW", "ON", "D001", "H02", 0.3),
        ]

    def test_no_profile(self):
        parameters = replace(_dummy_infrastructure_parameters(), charging_profile=None)
        chargers = _infrastructure(parameters)
        assert all(c.capacity_factors is None for c in chargers)
        assert not any(c.annual for c in chargers if "LDV_CHRG" in c.name)

    def test_h2_stations_take_the_hydrogen_import(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        assert db.execute(
            "SELECT DISTINCT tech, input_comm, output_comm, efficiency FROM efficiency "
            + "WHERE tech LIKE '%REFUEL%' ORDER BY tech"
        ).fetchall() == [
            ("T_H2_LDV_REFUEL-NEW", "T_h2", "T_h2_ldv", 0.995),
            ("T_H2_MHDV_REFUEL-NEW", "T_h2", "T_h2_mhdv", 0.995),
        ]
        assert db.execute(
            "SELECT COUNT(*) FROM capacity_to_activity WHERE tech LIKE '%REFUEL%'"
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT DISTINCT tech, units FROM cost_fixed "
            + "WHERE tech LIKE '%REFUEL%' ORDER BY tech"
        ).fetchall() == [
            ("T_H2_LDV_REFUEL-NEW", "M$/PJ/y.y"),
            ("T_H2_MHDV_REFUEL-NEW", "M$/PJ/y.y"),
        ]

    def test_chargers_need_capacity_to_activity(self):
        parameters = _dummy_infrastructure_parameters()
        parameters = replace(
            parameters, capacity_to_activity=parameters.capacity_to_activity.iloc[:0]
        )
        with pytest.raises(ValueError, match="T_LDV_CHRG-EXS: no capacity to act"):
            _infrastructure(parameters)


class TestRangeGroups:
    def test_a_bev_and_a_phev_group_per_light_duty_class(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        assert db.execute(
            "SELECT group_name, COUNT(*) FROM tech_group_member "
            + "GROUP BY group_name ORDER BY group_name"
        ).fetchall() == [
            ("T_LDV_C_BEV_RANGES", 4),
            ("T_LDV_C_GSL_PHEV_RANGES", 2),
            ("T_LDV_LTF_BEV_RANGES", 4),
            ("T_LDV_LTF_GSL_PHEV_RANGES", 2),
            ("T_LDV_LTP_BEV_RANGES", 4),
            ("T_LDV_LTP_GSL_PHEV_RANGES", 2),
        ]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []

    def test_lower_bounds_on_each_range(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        assert db.execute(
            "SELECT sub_group, operator, share FROM limit_new_capacity_share "
            + "WHERE super_group = 'T_LDV_C_BEV_RANGES' AND region = 'ON' "
            + "AND vintage = 2025 ORDER BY sub_group"
        ).fetchall() == [
            ("T_LDV_C_BEV150-NEW", "ge", 0.1),
            ("T_LDV_C_BEV200-NEW", "ge", 0.2),
            ("T_LDV_C_BEV300-NEW", "ge", 0.3),
            ("T_LDV_C_BEV400-NEW", "ge", 0.4),
        ]

    @pytest.mark.parametrize(
        "ranges",
        [
            RangeRepresentation.Unconstrained,
            RangeRepresentation.RepresentativeArchetype,
        ],
    )
    def test_no_groups_in_the_other_modes(
        self, db: sqlite3.Connection, ranges: RangeRepresentation
    ):
        _all_entities(ranges).build(db)

        assert db.execute("SELECT COUNT(*) FROM tech_group").fetchone() == (0,)
        assert db.execute(
            "SELECT COUNT(*) FROM limit_new_capacity_share"
        ).fetchone() == (0,)

    def test_only_built_members(self):
        technologies = vehicle_technologies(RangeRepresentation.NewCapacityShares)
        without_bev400 = [
            t for t in technologies if t.powertrain is not Powertrain.BatteryElectric400
        ]
        vehicles = build_vehicle_technologies(
            without_bev400,
            _dummy_parameters(without_bev400),
            REGIONS,
            EXISTING_PERIODS,
            MODEL_PERIODS,
            DATA_ID,
        )
        group = build_range_group(
            range_groups(RangeRepresentation.NewCapacityShares)[0],
            _range_shares(technologies),
            vehicles,
            MODEL_PERIODS,
            "dummy shares",
            DATA_ID,
        )
        assert group is not None
        assert "T_LDV_C_BEV400-NEW" not in group.members


class TestEmbodiedEmissions:
    def test_gases_per_thousand_new_vehicles(self, db: sqlite3.Connection):
        _all_entities(RangeRepresentation.NewCapacityShares).build(db)

        assert db.execute(
            "SELECT emis_comm, value, units FROM emission_embodied "
            + "WHERE tech = 'T_HDV_T_DSL-NEW' AND region = 'ON' AND vintage = 2025 "
            + "ORDER BY emis_comm"
        ).fetchall() == [
            ("ch4", 0.02, "kt/thousand vehicles"),
            ("co2", 10.0, "kt/thousand vehicles"),
        ]
        assert db.execute(
            "SELECT COUNT(*) FROM emission_embodied WHERE tech LIKE '%-EXS'"
        ).fetchone() == (0,)

    def test_declared_for_the_emissions_step(self):
        entities = _all_entities(RangeRepresentation.NewCapacityShares)
        assert {d.emission for d in entities.emissions()} == {
            CANOEEmission.CO2,
            CANOEEmission.CH4,
        }
        assert {d.sector for d in entities.emissions()} == {CANOESector.Transportation}

    def test_nothing_declared_without_embodied_emissions(self):
        assert _offroad_entities().emissions() == []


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
    CARS = (
        VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, True),
        VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, False),
    )
    MOTORCYCLES = (
        VehicleTechnology(TransportClass.Motorcycles, Powertrain.Gasoline, False),
    )

    def _build(self, db: sqlite3.Connection):
        technologies = [*self.CARS, *self.MOTORCYCLES]
        parameters = replace(
            _dummy_parameters(technologies),
            survival_curve=_survival_curve(list(self.CARS)),
        )
        demands = [
            build_demand(
                t.transport_class.demand(),
                _demands(),
                REGIONS,
                MODEL_PERIODS,
                "dummy demand",
                DATA_ID,
            )
            for t in [self.CARS[0], *self.MOTORCYCLES]
        ]
        TransportationEntities(
            demands=[d for d in demands if d is not None],
            vehicles=build_vehicle_technologies(
                technologies,
                parameters,
                REGIONS,
                EXISTING_PERIODS,
                MODEL_PERIODS,
                DATA_ID,
            ),
            infrastructure=[],
            offroad_energy=None,
            range_groups=[],
            data_id=DATA_ID,
        ).build(db)

    def test_existing_and_new_vintages_retire_along_the_curve(
        self, db: sqlite3.Connection
    ):
        self._build(db)

        assert db.execute(
            "SELECT tech, period, fraction FROM lifetime_survival_curve "
            + "WHERE region = 'ON' AND vintage IN (2015, 2025) ORDER BY tech, period"
        ).fetchall() == [
            ("T_LDV_C_GSL-EXS", 2015, 1.0),
            ("T_LDV_C_GSL-EXS", 2025, 0.5),
            ("T_LDV_C_GSL-EXS", 2035, 0.0),
            ("T_LDV_C_GSL-NEW", 2025, 1.0),
            ("T_LDV_C_GSL-NEW", 2035, 0.5),
            ("T_LDV_C_GSL-NEW", 2045, 0.0),
        ]
        assert db.execute(
            "SELECT DISTINCT tech, lifetime FROM lifetime_process ORDER BY tech"
        ).fetchall() == [("T_LDV_C_GSL-EXS", 20.0), ("T_LDV_C_GSL-NEW", 20.0)]

    def test_only_in_the_vintages_built(self):
        technology = self.CARS[0]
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

    def test_technologies_without_a_curve_keep_their_lifetime(
        self, db: sqlite3.Connection
    ):
        self._build(db)

        assert db.execute(
            "SELECT COUNT(*) FROM lifetime_survival_curve "
            + "WHERE tech = 'T_LDV_M_GSL-NEW'"
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT DISTINCT lifetime FROM lifetime_tech WHERE tech = 'T_LDV_M_GSL-NEW'"
        ).fetchall() == [(LIFETIME,)]


class TestRepresentativeArchetypes:
    def test_one_archetype_per_family_instead_of_the_ranges(
        self, db: sqlite3.Connection
    ):
        _all_entities(RangeRepresentation.RepresentativeArchetype).build(db)

        assert db.execute(
            "SELECT tech FROM technology WHERE tech LIKE 'T_LDV_C_%-NEW' "
            + "AND (tech LIKE '%BEV%' OR tech LIKE '%PHEV%') ORDER BY tech"
        ).fetchall() == [("T_LDV_C_BEV_REP-NEW",), ("T_LDV_C_GSL_PHEV_REP-NEW",)]
        assert db.execute(
            "SELECT DISTINCT input_comm, proportion FROM limit_tech_input_split_annual "
            + "WHERE tech = 'T_LDV_C_GSL_PHEV_REP-NEW' ORDER BY input_comm"
        ).fetchall() == [("T_elc_ldv_chrg", 0.4), ("T_gsl", 0.6)]
