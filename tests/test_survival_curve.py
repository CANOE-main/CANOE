import sqlite3

import numpy as np
import pytest
from canoe_schema.sql import get_sql_schema

from canoe.canoe_objects.array_types import (
    RegionVintageAgeArray,
    RegionVintageArray,
    RegionVintagePeriodArray,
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


def test_curve_sets_the_lifetime_so_no_process_lifetime():
    car = (
        _car([2025])
        .with_survival_curve(_curve([2025], [1.0, 0.5, 0.0]))
        .with_lifetime_process(RegionVintageArray(REGIONS, [2025], fill=10.0))
    )
    with pytest.raises(ValueError, match="the curve sets the lifetime"):
        car.validate()


def test_other_vintages_keep_the_process_lifetime():
    car = (
        _car([2025, 2030])
        .with_survival_curve(_curve([2025], [1.0, 0.5, 0.0]))
        .with_lifetime_process(RegionVintageArray(REGIONS, [2030], fill=10.0))
    )
    car.validate()


@pytest.mark.parametrize(
    ("fractions", "message"),
    [
        ([0.9, 0.5, 0.0], "starts at 0.9 at age 0 instead of 1"),
        ([1.0, 0.5, 0.6, 0.0], r"increases at age 2 \(0.5 to 0.6\)"),
        ([1.0, 0.0, 0.5, 0.0], "reaches 0 at age 1, before its last age 3"),
        ([1.0, 0.5, 0.2], "ends at 0.2 instead of 0"),
    ],
)
def test_temoa_rules(fractions: list[float], message: str):
    car = _car([2025]).with_survival_curve(_curve([2025], fractions))
    with pytest.raises(ValueError, match=message):
        car.validate()


def test_curve_needs_an_efficiency():
    car = _car([2025]).with_survival_curve(_curve([2030], [1.0, 0.0]))
    with pytest.raises(ValueError, match="without efficiency at Ontario, 2030"):
        car.validate()


def test_costs_end_with_the_curve():
    costs = RegionVintagePeriodArray(REGIONS, [2025], [2025, 2030, 2035], fill=1.0)
    car = (
        _car([2025])
        .with_survival_curve(_curve([2025], list(np.linspace(1, 0, 11))))
        .with_variable_cost(costs)
    )
    with pytest.raises(ValueError, match="after the end of life of vintage 2025"):
        car.validate()
