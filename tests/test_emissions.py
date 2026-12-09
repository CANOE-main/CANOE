import sqlite3

import pytest
from canoe_schema.sql import get_sql_schema

from canoe.common import (
    CANOEEmission,
    CANOEEmissionDeclaration,
    CANOEProvince,
    CANOESector,
    GlobalWarmingPotential,
)
from canoe.common.naming import DatasetIdentifier
from canoe.emissions import EmissionsConfig
from canoe.emissions import processing as emissions_processing

REGIONS = [CANOEProvince.ONTARIO, CANOEProvince.QUEBEC]
PERIODS = [2025, 2030]
DATA_ID = DatasetIdentifier(CANOESector.Electricity, "HR", "003")
COMMERCIAL_GASES = [
    CANOEEmissionDeclaration(CANOESector.Commercial, emission)
    for emission in CANOEEmission
]


@pytest.fixture
def db() -> sqlite3.Connection:
    """Schema, regions, periods and one commercial gas furnace, before `init`"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.execute("INSERT INTO data_set (data_id) VALUES ('COMTEST')")
    db.executemany("INSERT INTO region (region) VALUES (?)", [("ON",), ("QC",)])
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, 'f')",
        [(0, 2025), (1, 2030)],
    )
    db.executemany(
        "INSERT INTO commodity_label (commodity) VALUES (?)", [("C_ng",), ("C_D",)]
    )
    db.execute("INSERT INTO technology_label (tech) VALUES ('C_FRN')")
    db.execute(
        "INSERT INTO technology (tech, flag, sector, data_id) "  # pyright: ignore[reportImplicitStringConcatenation]
        "VALUES ('C_FRN', 'p', 'commercial', 'COMTEST')"
    )
    return db


def _write_activity(
    db: sqlite3.Connection, emission: str, activity: float, units: str = "kt/PJ"
) -> None:
    db.execute(
        "INSERT INTO emission_activity "  # pyright: ignore[reportImplicitStringConcatenation]
        "(region, emis_comm, input_comm, tech, vintage, output_comm, activity, units, data_id) "
        "VALUES ('ON', ?, 'C_ng', 'C_FRN', 2025, 'C_D', ?, ?, 'COMTEST')",
        (emission, activity, units),
    )


def _write_embodied(
    db: sqlite3.Connection, emission: str, value: float, units: str = "kt/(PJ/y)"
) -> None:
    db.execute(
        "INSERT INTO emission_embodied "  # pyright: ignore[reportImplicitStringConcatenation]
        "(region, emis_comm, tech, vintage, value, units, data_id) "
        "VALUES ('ON', ?, 'C_FRN', 2025, ?, ?, 'COMTEST')",
        (emission, value, units),
    )


def test_co2_equivalent_is_the_gwp_weighted_sum(db: sqlite3.Connection):
    emissions_processing.init(db, EmissionsConfig(), REGIONS, PERIODS, DATA_ID)
    _write_activity(db, "co2", 50.0)
    _write_activity(db, "ch4", 0.001)
    _write_activity(db, "n2o", 0.0001)
    emissions_processing.finalize(db, EmissionsConfig(), COMMERCIAL_GASES)

    ((activity, units, data_id),) = db.execute(
        "SELECT activity, units, data_id FROM emission_activity WHERE emis_comm = 'co2e'"
    ).fetchall()
    gwp = GlobalWarmingPotential.AR5_100.factors()
    expected = (
        50.0 * gwp[CANOEEmission.CO2]
        + 0.001 * gwp[CANOEEmission.CH4]
        + 0.0001 * gwp[CANOEEmission.N2O]
    )
    assert activity == pytest.approx(expected)
    assert (units, data_id) == ("kt/PJ", "COMTEST")


def test_activities_and_embodied_get_their_own_co2_equivalents(
    db: sqlite3.Connection,
):
    emissions_processing.init(db, EmissionsConfig(), REGIONS, PERIODS, DATA_ID)
    _write_activity(db, "co2", 50.0)
    _write_embodied(db, "co2", 2.0)
    emissions_processing.finalize(db, EmissionsConfig(), COMMERCIAL_GASES)

    activity = db.execute(
        "SELECT activity FROM emission_activity WHERE emis_comm = 'co2e'"
    ).fetchall()
    embodied = db.execute(
        "SELECT value FROM emission_embodied WHERE emis_comm = 'co2e'"
    ).fetchall()
    assert activity == [(50.0,)]
    assert embodied == [(2.0,)]
