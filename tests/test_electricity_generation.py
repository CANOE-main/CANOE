import sqlite3

import pandas as pd
import pytest
from canoe_schema.sql import get_sql_schema

from canoe.canoe_objects.fuel_imports import declare_fuel_imports
from canoe.common import CANOEFuel, CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier
from canoe.electricity.catalogue import GenerationTechnology, GridLevel
from canoe.electricity.generation.entities import (
    CarbonCapture,
    GenerationEntities,
    GenerationNotes,
    build_existing_generation,
    build_new_generation,
)
from canoe.electricity.generation.parameters import (
    cogeneration_activity,
    existing_processes,
    new_processes,
    process_efficiencies,
    process_investment_costs,
    process_om_costs,
)
from canoe.electricity.supply.entities import build_grid

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
DATA_ID = DatasetIdentifier(CANOESector.Electricity, "HR", "000")
PERIODS = [2025, 2030, 2035]
NOTES = GenerationNotes(
    capacity="capacity", atb_costs="atb", coders_costs="coders",
    atb_efficiency="atb", cogeneration="cogeneration", vre_bin_costs="bins",
    vre_bin_limits="limits", vre_bin_capacity_factors="bin profiles",
    vre_capacity_factors="vre", hydro_capacity_factors="hydro", capture="capture",
    reserve_derates="derates", ramp_rates="ramps",
)  # fmt: skip
HOURS = 8760
CG = GenerationTechnology.NaturalGasCogeneration
MLY = GenerationTechnology.HydroMonthly
WIND = GenerationTechnology.WindOnshore
LIFETIMES = {CG: 30, MLY: 100, WIND: 30}


@pytest.fixture
def db() -> sqlite3.Connection:
    """Base database with the grid the generators inject into"""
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
            for i, p in enumerate([2000, 2020, 2024, *PERIODS])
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
        pd.DataFrame(
            [(level, p, 1.0) for level in GridLevel for p in PERIODS],
            columns=["level", "period", "cost"],
        ),
        [],
        first_period=2025,
        lifetime=15,
        cost_notes="test",
        data_id=DATA_ID,
    ).build(db)
    return db


def _build(db: sqlite3.Connection) -> GenerationEntities:
    # Ontario gas cogeneration (2000 retires in 2030) and wind; Quebec monthly hydro
    fleet = pd.DataFrame(
        {
            "region": [ON, ON, ON, QC],
            "technology": [CG, CG, WIND, MLY],
            "vintage": [2000, 2020, 2020, 2024],
            "capacity": [1.0, 0.5, 2.0, 24.0],
            "annual_energy": [20.0, 10.0, 18.0, 600.0],
            "facilities": ["A", "B", "C", "D"],
        }
    )
    generic = pd.DataFrame(
        {
            "efficiency": [0.47, None, None],
            "fixed_om": [17849.0, 19926.0, 38532.0],
            "variable_om": [2.73, 1.97, 0.0],
        },
        index=pd.Index(["ng_cg", "hydro_monthly", "wind_onshore"], name="coders_type"),
    )
    atb = pd.DataFrame(
        {
            "display_name": ["Land-Based Wind - Class 7 - Technology 1"],
            "parameter": ["Fixed O&M"],
            "year": [2022],
            "value": [30.0],
        }
    )
    processes = existing_processes(fleet)
    generation = build_existing_generation(
        fleet,
        LIFETIMES,
        process_efficiencies(processes, generic, atb),
        process_om_costs(processes, generic, atb, LIFETIMES, PERIODS, 1.0, 1.0),
        cogeneration_activity(fleet, LIFETIMES, PERIODS, 0.95),
        # Ontario wind: 0.3 by day (hours 8-19), 0 at night
        pd.DataFrame(
            {
                "region": ON,
                "technology": WIND,
                "hour": range(HOURS),
                "factor": [0.3 if 8 <= h % 24 < 20 else 0.0 for h in range(HOURS)],
            }
        ),
        # Quebec monthly hydro: 0.5 every day
        pd.DataFrame(
            {"region": QC, "technology": MLY, "day": range(365), "factor": 0.5}
        ),
        CarbonCapture(),
        NOTES,
        DATA_ID,
    )
    generation.build(db)
    return generation


def test_cogeneration_held_at_historical_output(db: sqlite3.Connection):
    _ = _build(db)
    rows = db.execute(
        "SELECT period, operator, activity, units FROM limit_activity "
        + "WHERE tech_or_group = 'E_NG_CG-EXS' ORDER BY period, operator"
    ).fetchall()
    # Both vintages in 2025, only the 2020 one once the 2000 one retires (2030)
    assert [(p, o, round(a, 6), u) for p, o, a, u in rows] == [
        (2025, "ge", 28.5, "PJ"),
        (2025, "le", 30.0, "PJ"),
        (2030, "ge", 9.5, "PJ"),
        (2030, "le", 10.0, "PJ"),
        (2035, "ge", 9.5, "PJ"),
        (2035, "le", 10.0, "PJ"),
    ]


def test_new_generation_reads_atb_at_projection_year(db: sqlite3.Connection):
    SMR = GenerationTechnology.NuclearSMR
    # Period end: 2025 -> 2030, 2030 -> 2035, 2035 -> 2040
    processes = new_processes([SMR], [ON], {2025: 2030, 2030: 2035, 2035: 2040})
    atb = pd.DataFrame(
        [
            ("Nuclear - Small", parameter, year, value + year - 2030)
            for parameter, value in (
                ("Heat Rate", 10.0),
                ("OCC", 9000.0),
                ("Fixed O&M", 150.0),
                ("Variable O&M", 3.6),
            )
            for year in (2030, 2035, 2040)
        ],
        columns=["display_name", "parameter", "year", "value"],
    )
    generation = build_new_generation(
        process_efficiencies(processes, pd.DataFrame(), atb),
        process_investment_costs(processes, atb, 2.0),
        process_om_costs(processes, pd.DataFrame(), atb, {SMR: 60}, PERIODS, 2.0, 1.0),
        {SMR: 60},
        CarbonCapture(),
        NOTES,
        DATA_ID,
    )
    generation.build(db)
    assert db.execute(
        "SELECT tech, flag, reserve FROM technology WHERE tech = 'E_NUC_SMR-NEW'"
    ).fetchall() == [("E_NUC_SMR-NEW", "pb", 1)]
    assert db.execute(
        "SELECT vintage, cost, units FROM cost_invest ORDER BY vintage"
    ).fetchall() == [
        (2025, 18000.0, "M$/GW"),
        (2030, 18010.0, "M$/GW"),
        (2035, 18020.0, "M$/GW"),
    ]
    # Fixed cost of a vintage is constant over the periods it lives
    assert db.execute(
        "SELECT vintage, period, cost FROM cost_fixed ORDER BY vintage, period"
    ).fetchall() == [
        (2025, 2025, 300.0),
        (2025, 2030, 300.0),
        (2025, 2035, 300.0),
        (2030, 2030, 310.0),
        (2030, 2035, 310.0),
        (2035, 2035, 320.0),
    ]
    assert db.execute(
        "SELECT DISTINCT input_comm, output_comm FROM efficiency"
        + " WHERE tech = 'E_NUC_SMR-NEW'"
    ).fetchall() == [("E_eur", "E_elc_tx")]
    imports = declare_fuel_imports(CANOESector.Electricity, generation.technologies)
    assert [(i.fuel, i.provinces) for i in imports] == [
        (CANOEFuel.EnrichedUranium, (ON,))
    ]
