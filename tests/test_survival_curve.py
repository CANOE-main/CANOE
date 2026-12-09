import sqlite3

import pytest
from canoe_schema.sql import get_sql_schema

from canoe.canoe_objects.array_types import (
    RegionVintageAgeArray,
    RegionVintageArray,
)
from canoe.canoe_objects.technology import TechnologyEntity
from canoe.common import CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier

ON = CANOEProvince.ONTARIO
REGIONS = [ON]
DATA_ID = DatasetIdentifier(CANOESector.Transportation, "HR", "001")


@pytest.fixture
def db() -> sqlite3.Connection:
    """Schema, one region, an existing (2020) and two future periods"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.executemany(
        "INSERT INTO data_set (data_id) VALUES (?)", [("TRPHR001",), ("TRPHRON001",)]
    )
    db.execute("INSERT INTO region (region) VALUES ('ON')")
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, ?)",
        [(0, 2020, "e"), (1, 2025, "f"), (2, 2030, "f")],
    )
    db.executemany(
        "INSERT INTO commodity_label (commodity) VALUES (?)",
        [("T_gsl",), ("T_D_PKM",)],
    )
    return db


def _car(vintages: list[int]) -> TechnologyEntity:
    return TechnologyEntity("T_CAR", "T_D_PKM", DATA_ID).with_efficiency(
        "T_gsl", RegionVintageArray(REGIONS, vintages, fill=1.0)
    )


def _curve(vintages: list[int], fractions: list[float]) -> RegionVintageAgeArray:
    """The same curve, one value per year of age, for every vintage"""
    curve = RegionVintageAgeArray(REGIONS, vintages, list(range(len(fractions))))
    for vintage in vintages:
        curve.set_block(fractions, ["age"], region=ON, vintage=vintage)
    return curve


def test_yearly_curve_of_an_existing_vintage(db: sqlite3.Connection):
    fractions = [1.0, 0.9, 0.7, 0.4, 0.1, 0.0]
    car = (
        _car([2020])
        .with_existing_capacity(RegionVintageArray(REGIONS, [2020], fill=5.0))
        .with_survival_curve(_curve([2020], fractions))
    )
    car.build(db)

    rows = db.execute(
        "SELECT period, fraction FROM lifetime_survival_curve ORDER BY period"
    ).fetchall()
    assert rows == list(zip(range(2020, 2026), fractions))
    assert db.execute(
        "SELECT vintage, lifetime, units FROM lifetime_process"
    ).fetchall() == [(2020, 5.0, "year")]
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_gaps_in_the_ages_are_left_to_temoa(db: sqlite3.Connection):
    curve = RegionVintageAgeArray(REGIONS, [2025], list(range(21)))
    curve.set(1.0, region=ON, vintage=2025, age=0)
    curve.set(0.5, region=ON, vintage=2025, age=12)
    curve.set(0.0, region=ON, vintage=2025, age=20)
    _car([2025]).with_survival_curve(curve).build(db)

    assert db.execute(
        "SELECT period, fraction FROM lifetime_survival_curve ORDER BY period"
    ).fetchall() == [(2025, 1.0), (2037, 0.5), (2045, 0.0)]
