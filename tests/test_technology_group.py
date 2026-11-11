import sqlite3

import pytest
from canoe_schema.sql import get_sql_schema
from canoe_schema.v4_0 import OperatorCode

from canoe.canoe_objects.array_types import RegionVintageArray
from canoe.canoe_objects.technology import TechnologyEntity
from canoe.canoe_objects.technology_group import TechnologyGroupEntity
from canoe.common import CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier

REGIONS = [CANOEProvince.ONTARIO, CANOEProvince.QUEBEC]
VINTAGES = [2025, 2030]
DATA_ID = DatasetIdentifier(CANOESector.Transportation, "HR", "001")
TECHNOLOGIES = ["T_BEV150", "T_BEV300", "T_PHEV35"]


@pytest.fixture
def db() -> sqlite3.Connection:
    """Schema, regions, periods and three vehicle technologies"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.executemany(
        "INSERT INTO data_set (data_id) VALUES (?)",
        [("TRPHR001",), ("TRPHRON001",), ("TRPHRQC001",)],
    )
    db.executemany("INSERT INTO region (region) VALUES (?)", [("ON",), ("QC",)])
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, 'f')",
        [(0, 2025), (1, 2030)],
    )
    db.executemany(
        "INSERT INTO commodity_label (commodity) VALUES (?)",
        [("T_elc",), ("T_D_PKM",)],
    )
    for name in TECHNOLOGIES:
        TechnologyEntity(name, "T_D_PKM", DATA_ID).with_efficiency(
            "T_elc", RegionVintageArray(REGIONS, VINTAGES, fill=1.0)
        ).build(db)
    return db


def _shares(value: float) -> RegionVintageArray:
    return RegionVintageArray(REGIONS, VINTAGES, fill=value)


def test_share_of_a_sub_group(db: sqlite3.Connection):
    bevs = TechnologyGroupEntity("T_BEV", ["T_BEV150", "T_BEV300"], DATA_ID)
    plug_ins = TechnologyGroupEntity(
        "T_PEV", TECHNOLOGIES, DATA_ID
    ).with_limit_new_capacity_share(bevs, _shares(0.6), OperatorCode.E)
    bevs.build(db)
    plug_ins.build(db)

    rows = db.execute(
        "SELECT region, sub_group, super_group, vintage, operator, share, data_id "  # pyright: ignore[reportImplicitStringConcatenation]
        "FROM limit_new_capacity_share ORDER BY region, vintage"
    ).fetchall()
    assert rows == [
        ("ON", "T_BEV", "T_PEV", 2025, "e", 0.6, "TRPHRON001"),
        ("ON", "T_BEV", "T_PEV", 2030, "e", 0.6, "TRPHRON001"),
        ("QC", "T_BEV", "T_PEV", 2025, "e", 0.6, "TRPHRQC001"),
        ("QC", "T_BEV", "T_PEV", 2030, "e", 0.6, "TRPHRQC001"),
    ]
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_sub_group_must_be_made_of_members():
    others = TechnologyGroupEntity("T_OTHER", ["T_BEV150", "T_FCEV"], DATA_ID)
    group = TechnologyGroupEntity(
        "T_BEV", ["T_BEV150", "T_BEV300"], DATA_ID
    ).with_limit_new_capacity_share(others, _shares(0.5))
    with pytest.raises(ValueError, match=r"technologies \['T_FCEV'\] are not members"):
        group.validate()


def test_upper_bounds_may_add_up_to_more_than_one():
    TechnologyGroupEntity(
        "T_BEV", ["T_BEV150", "T_BEV300"], DATA_ID
    ).with_limit_new_capacity_share(
        "T_BEV150", _shares(0.8)
    ).with_limit_new_capacity_share("T_BEV300", _shares(0.8)).validate()


def test_share_outside_zero_one():
    group = TechnologyGroupEntity(
        "T_BEV", ["T_BEV150", "T_BEV300"], DATA_ID
    ).with_limit_new_capacity_share("T_BEV150", _shares(1.5))
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        group.validate()


def test_duplicate_members():
    with pytest.raises(ValueError, match="more than once"):
        TechnologyGroupEntity("T_BEV", ["T_BEV150", "T_BEV150"], DATA_ID).validate()
