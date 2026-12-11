import sqlite3

import pandas as pd
import pytest
from canoe_schema.sql import get_sql_schema

from canoe.common import CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier
from canoe.electricity.catalogue import GridLevel
from canoe.electricity.supply.entities import build_exogenous_demand, build_grid
from canoe.electricity.supply.parameters import (
    exogenous_demand_profiles,
    exogenous_demands,
)
from canoe.electricity.trade.parameters import boundary_flows

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
DATA_ID = DatasetIdentifier(CANOESector.Electricity, "HR", "000")
PERIODS = [2025, 2030, 2035]
HOURS = 8760
COSTS = pd.DataFrame(
    [(level, p, 2.0) for level in GridLevel for p in PERIODS],
    columns=["level", "period", "cost"],
)


@pytest.fixture
def db() -> sqlite3.Connection:
    """Base database with the grid"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.executemany(
        "INSERT INTO data_set (data_id) VALUES (?)",
        [("ELCHR000",), ("ELCHRON000",), ("ELCHRQC000",)],
    )
    db.executemany("INSERT INTO region (region) VALUES (?)", [("ON",), ("QC",)])
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, ?)",
        [
            (i, p, "e" if p < PERIODS[0] else "f")
            for i, p in enumerate([2024, *PERIODS])
        ],
    )
    db.executemany(
        "INSERT INTO time_season (sequence, season, segment_fraction) VALUES (?, ?, ?)",
        [(d, f"D{d + 1:03d}", 1 / 365) for d in range(365)],
    )
    db.executemany(
        "INSERT INTO time_of_day (sequence, tod, hours) VALUES (?, ?, 1)",
        [(h, f"H{h + 1:02d}") for h in range(24)],
    )
    build_grid(
        pd.DataFrame({"region": [ON, QC], "efficiency": [0.92, 0.92]}),
        COSTS,
        [],
        first_period=2025,
        lifetime=15,
        cost_notes="test",
        data_id=DATA_ID,
    ).build(db)
    return db


def _transfers() -> pd.DataFrame:
    """Two hours of transfers on four interties, region_1 first: Quebec with the US,
    Ontario with the US, Ontario with Quebec, and Manitoba with Ontario. Negative
    transfers go from region_1 to region_2."""
    rows = [
        ("QC", "USA", [-100.0, -50.0]),
        ("ON", "USA", [30.0, -20.0]),
        ("ON", "QC", [-5.0, 7.0]),
        ("MB", "ON", [-8.0, 0.0]),
    ]
    return pd.DataFrame(
        [
            (region_1, region_2, f"{region_1}|{region_2}", hour, transfer)
            for region_1, region_2, values in rows
            for hour, transfer in enumerate(values)
        ],
        columns=["region_1", "region_2", "intertie", "hour", "transfer"],
    )


def test_negative_transfers_leave_the_province():
    flows = boundary_flows(_transfers(), [ON, QC])

    def total(region: CANOEProvince, outside: str, column: str) -> float:
        rows = flows.loc[(flows["region"] == region) & (flows["outside"] == outside)]
        return float(rows[column].sum())

    assert total(QC, "USA", "outflow") == 150.0
    assert total(QC, "USA", "inflow") == 0.0
    assert total(ON, "USA", "outflow") == 20.0
    assert total(ON, "USA", "inflow") == 30.0
    # Manitoba's side is region_1: its negative transfer enters Ontario
    assert total(ON, "MB", "inflow") == 8.0
    assert total(ON, "MB", "outflow") == 0.0


def test_boundary_of_left_out_province():
    # Quebec left out: Ontario's transfers with it are boundary flows too, and
    # Quebec's with the US are not
    flows = boundary_flows(_transfers(), [ON])
    assert sorted(set(flows["outside"])) == ["MB", "QC", "USA"]
    assert (flows["region"] == ON).all()


def test_exogenous_demand(db: sqlite3.Connection):
    annual = pd.DataFrame(
        {"region": ON, "year": [2030, 2035, 2040], "demand": [1e5, 1.1e5, 1.2e5]}
    )
    hourly = pd.DataFrame({"region": ON, "hour": range(HOURS), "demand": 1.0})
    demand, technology = build_exogenous_demand(
        exogenous_demands(annual, [ON], {2025: 2030, 2030: 2035, 2035: 2040}),
        exogenous_demand_profiles(hourly, [ON], 0.02),
        2025,
        25,
        "CODERS",
        DATA_ID,
    )
    demand.build(db)
    technology.build(db)
    assert db.execute(
        "SELECT period, round(demand, 6) FROM demand WHERE commodity = 'E_D_elc'"
    ).fetchall() == [(2025, 360.0), (2030, 396.0), (2035, 432.0)]
    assert db.execute(
        "SELECT round(sum(dsd), 9) FROM demand_specific_distribution WHERE period = 2025"
    ).fetchone() == (1.0,)
    assert db.execute(
        "SELECT input_comm, output_comm FROM efficiency WHERE tech = 'E_ELC_DEM'"
    ).fetchall() == [("E_elc_dem", "E_D_elc")]
