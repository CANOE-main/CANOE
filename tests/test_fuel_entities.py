import sqlite3

import pandas as pd
import pytest
from canoe_schema.sql import get_sql_schema

from canoe.common import (
    CANOEEmission,
    CANOEFuel,
    CANOEProvince,
    CANOESector,
)
from canoe.common.naming import DatasetIdentifier
from canoe.fuel.entities import build_fuel_supply

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
NG = CANOEFuel.NaturalGas
DATA_ID = DatasetIdentifier(CANOESector.Fuel, "HR", "000")


@pytest.fixture
def db() -> sqlite3.Connection:
    """Base database with the rows the sectors and the emissions step would write"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.executemany(
        "INSERT INTO data_set (data_id) VALUES (?)",
        [("FUELHR000",), ("FUELHRON000",), ("FUELHRQC000",)],
    )
    db.executemany("INSERT INTO region (region) VALUES (?)", [("ON",), ("QC",)])
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, 'f')",
        [(0, 2025), (1, 2030), (2, 2035)],
    )
    db.executemany(
        "INSERT INTO commodity_label (commodity) VALUES (?)",
        [("C_ng",), ("A_ng",), ("co2",), ("ch4",), ("n2o",)],
    )
    return db


def _costs(rows: list[tuple[object, ...]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[*columns, "cost", "notes"])


def _import_costs() -> pd.DataFrame:
    return _costs(
        [
            (ON, 2025, NG, 3.9, "Lowest delivered price: electric power"),
            (ON, 2030, NG, 4.2, "Lowest delivered price: electric power"),
            (QC, 2025, NG, 3.9, "Lowest delivered price: electric power"),
        ],
        ["region", "period", "fuel"],
    )


def _distribution_costs() -> pd.DataFrame:
    return _costs(
        [
            (
                ON,
                2025,
                CANOESector.Commercial,
                NG,
                6.2,
                "Commercial price minus import",
            ),
            (
                ON,
                2030,
                CANOESector.Commercial,
                NG,
                6.5,
                "Commercial price minus import",
            ),
            (
                ON,
                2025,
                CANOESector.Agriculture,
                NG,
                0.4,
                "Industrial price minus import",
            ),
        ],
        ["region", "period", "sector", "fuel"],
    )


def _upstream_factors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fuel": [NG],
            "emission": [CANOEEmission.CO2],
            "factor": [10.26],
            "notes": ["Upstream emissions"],
            "reference": ["ECCC Fuel LCA"],
        }
    )


def _combustion_factors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sector": [CANOESector.Commercial, CANOESector.Commercial],
            "fuel": [NG, NG],
            "emission": [CANOEEmission.CO2, CANOEEmission.CH4],
            "factor": [51.88, 0.00099],
            "notes": ["", ""],
            "reference": ["ECCC", "ECCC"],
        }
    )


def _build(db: sqlite3.Connection):
    supply = build_fuel_supply(
        import_costs=_import_costs(),
        distribution_costs=_distribution_costs(),
        upstream_factors=_upstream_factors(),
        combustion_factors=_combustion_factors(),
        lifetime=5,
        data_id=DATA_ID,
    )
    supply.build(db)
    return supply


def test_upstream_emissions_on_imports_combustion_on_distribution(
    db: sqlite3.Connection,
):
    _ = _build(db)
    assert db.execute(
        "SELECT region, emis_comm, input_comm, tech, vintage, activity, units, notes"
        + " FROM emission_activity ORDER BY tech, emis_comm, region, vintage"
    ).fetchall() == [
        ("ON", "ch4", "F_ng", "F_C_NG", 2025, 0.00099, "kt/PJ", "ECCC"),
        ("ON", "ch4", "F_ng", "F_C_NG", 2030, 0.00099, "kt/PJ", None),
        ("ON", "co2", "F_ng", "F_C_NG", 2025, 51.88, "kt/PJ", "ECCC"),
        ("ON", "co2", "F_ng", "F_C_NG", 2030, 51.88, "kt/PJ", None),
        (
            "ON",
            "co2",
            "F_ethos",
            "F_IMP_NG",
            2025,
            10.26,
            "kt/PJ",
            "Upstream emissions; ECCC Fuel LCA",
        ),
        ("ON", "co2", "F_ethos", "F_IMP_NG", 2030, 10.26, "kt/PJ", None),
        ("QC", "co2", "F_ethos", "F_IMP_NG", 2025, 10.26, "kt/PJ", None),
    ]
