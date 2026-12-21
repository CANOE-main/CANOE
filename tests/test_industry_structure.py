"""
Structure of the industry sector under different configurations: which demands,
technologies, inputs, input splits and fuel imports it writes.

Each test runs the parameters and Temoa objects stages of `build_industry` (same
functions, same order) on small synthetic CEUD tables and writes them to an
in-memory database. The data:

- ON cement, 10 PJ: ELC 20%, NG 50%, COAL 20%, OTH 10%
- ON mining, 20 PJ: NG 100%
- QC cement, 5 PJ: ELC not published, NG 60%, PCK 30% (ELC gets the 10% left)
- QC mining: no energy use
- Atlantic cement, 8 PJ, all in NS: ELC 50%, COAL 50%
- Atlantic mining, 4 PJ, no StatCan share in NS
"""

import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from canoe_schema.sql import get_sql_schema
from canoe_schema.v4_0 import DataSet

from canoe.common import CANOEFuel, CANOEFuelImport, CANOEProvince, CANOESector
from canoe.common.ceud import CEUDEnergyUse
from canoe.common.loaders import get_exchange_and_inflation_tables
from canoe.common.naming import DatasetIdentifier
from canoe.industry.config import CANOEIndustryConfig
from canoe.industry.demand import align_demand_and_splits, compute_demand
from canoe.industry.energy_use import (
    compute_energy_use,
    compute_energy_use_by_source,
)
from canoe.industry.entities import (
    IndustryEntities,
    build_fuel_mix_entities,
    build_industry_entities,
)
from canoe.industry.input_splits import compute_ceud_shares, compute_input_splits
from canoe.industry.loaders import CEUD_INDUSTRY_SOURCES
from canoe.industry.process_heat.entities import (
    ProcessHeatEntities,
    ProcessHeatNotes,
    ProcessHeatParameters,
    build_process_heat_entities,
)
from canoe.industry.process_heat.heat import HeatDelivery, HeatGrade
from canoe.industry.process_heat.parameters import compute_process_heat_parameters
from canoe.industry.representation import IndustryRoutes, split_routes
from canoe.industry.subsectors import IndustrySubsector
from canoe.initializer import CANOEBaseConfig
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"
ON, QC, NS = (
    CANOEProvince.ONTARIO,
    CANOEProvince.QUEBEC,
    CANOEProvince.NOVA_SCOTIA,
)
CEMENT, MINING = IndustrySubsector.Cement, IndustrySubsector.Mining
PERIODS = [2025, 2030]
GROWTH = {2025: 1.0, 2030: 1.5}


def _table(total: float, shares: dict[CANOEFuel, float | None]) -> CEUDEnergyUse:
    """A CEUD table with `shares` (percent; None if not published) of `total`"""
    fuel_shares = [shares.get(fuel, 0.0) for fuel in CEUD_INDUSTRY_SOURCES.values()]
    return CEUDEnergyUse(
        total=total,
        by_source=pd.DataFrame(
            {
                "fuel": list(CEUD_INDUSTRY_SOURCES.values()),
                "energy_use": [
                    np.nan if s is None else total * s / 100 for s in fuel_shares
                ],
                "share": [np.nan if s is None else s for s in fuel_shares],
            },
            index=pd.Index(list(CEUD_INDUSTRY_SOURCES), name="source"),
        ),
    )


_F = CANOEFuel
CEUD = {
    ON: {
        CEMENT: _table(
            10, {_F.Electricity: 20, _F.NaturalGas: 50, _F.Coal: 20, _F.Other: 10}
        ),
        MINING: _table(20, {_F.NaturalGas: 100}),
    },
    QC: {
        CEMENT: _table(
            5, {_F.Electricity: None, _F.NaturalGas: 60, _F.PetroleumCoke: 30}
        ),
        MINING: _table(0, {}),
    },
    NS: {
        CEMENT: _table(8, {_F.Electricity: 50, _F.Coal: 50}),
        MINING: _table(4, {_F.NaturalGas: 100}),
    },
}
ATLANTIC_SHARES = {CEMENT: {NS: 1.0}, MINING: {NS: 0.0}}


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


def _config(base: CANOEBaseConfig, **overrides: Any) -> CANOEIndustryConfig:
    """The default industry config for ON, QC and NS over `PERIODS`, cement and
    mining only, with `overrides`"""
    with (CONFIGURATION / "industry-default.toml").open("rb") as f:
        raw = tomllib.load(f)
    others = {
        s.value: {"skip": True} for s in IndustrySubsector if s not in (CEMENT, MINING)
    }
    raw |= {
        "provinces": ["ON", "QC", "NS"],
        "future_periods": PERIODS,
        "subsectors": others,
    }
    subsectors = overrides.pop("subsectors", {})
    raw["subsectors"] = {**others, **subsectors}
    config = resolve_sector_config({**raw, **overrides}, base)
    assert isinstance(config, CANOEIndustryConfig)
    return config


def _routes(
    cfg: CANOEIndustryConfig,
    heat_baseline: pd.DataFrame,
    electrification: pd.DataFrame | None = None,
    fossil_heat_costs: pd.DataFrame | None = None,
) -> IndustryRoutes:
    """The data of `build_industry` on `CEUD`, split by representation (no electric
    heat options or fossil heat costs unless given)"""
    subsectors = cfg.modelled_subsectors()
    ceud = {p: {s: CEUD[p][s] for s in subsectors} for p in cfg.provinces}
    no_options = pd.DataFrame(
        columns=["province", "subsector", "grade", "delivery", "year", "potential"]
    )
    no_costs = pd.DataFrame(columns=["province", "subsector", "fuel"])
    return split_routes(
        {s: cfg.requested_representation(s) for s in subsectors},
        {s: cfg.input_fuels_of(s) for s in subsectors},
        compute_energy_use(ceud, ATLANTIC_SHARES),
        compute_energy_use_by_source(ceud, ATLANTIC_SHARES),
        heat_baseline,
        no_options if electrification is None else electrification,
        no_costs if fossil_heat_costs is None else fossil_heat_costs,
        cfg.missing_data_behavior,
    )


def _build(cfg: CANOEIndustryConfig) -> tuple[sqlite3.Connection, IndustryEntities]:
    """The parameters and Temoa objects stages of `build_industry`, on `CEUD`, with
    no process heat data"""
    no_heat = pd.DataFrame(
        columns=["province", "subsector", "fuel", "grade", "heat", "efficiency"]
    )
    routes = _routes(cfg, no_heat)
    assert routes.process_heat.is_empty()
    energy_use = routes.fuel_mix.energy_use
    energy_use_by_source = routes.fuel_mix.energy_use_by_source

    shares = compute_ceud_shares(energy_use_by_source)
    growth = _growth(cfg)
    demand_df = compute_demand(
        energy_use, energy_use_by_source, shares, growth, cfg.other_fuels
    )
    input_fuels_of = {s: cfg.input_fuels_of(s) for s in routes.fuel_mix.subsectors()}
    input_split_df = compute_input_splits(shares, input_fuels_of, cfg.future_periods)
    demand_df, input_split_df = align_demand_and_splits(
        demand_df, input_split_df, cfg.missing_data_behavior
    )

    data_id = DatasetIdentifier(CANOESector.Industry, "HR", cfg.data_version)
    db = _database(cfg, data_id)
    fuel_mix = build_fuel_mix_entities(
        demand_df,
        input_split_df,
        input_fuels_of,
        cfg.provinces,
        cfg.future_periods,
        cfg.input_split_operator,
        demand_notes="demand",
        split_notes="splits",
        data_id=data_id,
    )
    entities = build_industry_entities(
        fuel_mix,
        ProcessHeatEntities.empty(),
        cfg.future_periods,
        lifetime=cfg.period_step,
        data_id=data_id,
    )
    entities.build(db)
    return db, entities


def _growth(cfg: CANOEIndustryConfig) -> pd.DataFrame:
    """`GROWTH` in every province of `cfg`"""
    return pd.DataFrame(
        [
            {"region": p, "period": period, "growth": factor}
            for p in cfg.provinces
            for period, factor in GROWTH.items()
        ]
    )


def _database(
    cfg: CANOEIndustryConfig, data_id: DatasetIdentifier
) -> sqlite3.Connection:
    """Base database with the regions, periods and data sets of `cfg`"""
    db = sqlite3.connect(":memory:")
    db.executescript(get_sql_schema("4.0"))
    db.executemany(
        "INSERT INTO region (region) VALUES (?)", [(p.short(),) for p in cfg.provinces]
    )
    db.executemany(
        "INSERT INTO time_period (sequence, period, flag) VALUES (?, ?, 'f')",
        list(
            enumerate([*cfg.future_periods, cfg.future_periods[-1] + cfg.period_step])
        ),
    )
    sql, params = DataSet.bulk_insert_or_ignore_sql(
        [
            DataSet(data_id=data_id.get_dataset_code(province=p))
            for p in [*cfg.provinces, None]
        ],
        include_nulls=True,
        include_defaults=True,
    )
    db.executemany(sql, params)
    return db


def _technologies(db: sqlite3.Connection) -> list[str]:
    return [t for (t,) in db.execute("SELECT tech FROM technology ORDER BY tech")]


def _inputs(db: sqlite3.Connection, tech: str) -> dict[str, list[str]]:
    """Region -> inputs of `tech` there"""
    inputs: dict[str, list[str]] = {}
    for region, commodity in db.execute(
        "SELECT DISTINCT region, input_comm FROM efficiency WHERE tech = ? "
        + "ORDER BY region, input_comm",
        (tech,),
    ):
        inputs.setdefault(region, []).append(commodity)
    return inputs


def _splits(db: sqlite3.Connection, tech: str, region: str) -> dict[str, float]:
    """Input -> split of `tech` in `region`, 2025"""
    return {
        commodity: round(proportion, 6)
        for commodity, proportion in db.execute(
            "SELECT input_comm, proportion FROM limit_tech_input_split_annual "
            + "WHERE tech = ? AND region = ? AND period = 2025",
            (tech, region),
        )
    }


def _demand(db: sqlite3.Connection, commodity: str) -> dict[tuple[str, int], float]:
    return {
        (region, period): round(demand, 6)
        for region, period, demand in db.execute(
            "SELECT region, period, demand FROM demand WHERE commodity = ?",
            (commodity,),
        )
    }


def _imports(imports: list[CANOEFuelImport]) -> dict[CANOEFuel, list[str]]:
    return {i.fuel: [p.short() for p in i.provinces] for i in imports}


class TestDeductOtherFuels:
    """Default configuration: every fuel, "Other" deducted from the demand"""

    def test_demands_and_technologies(self, base: CANOEBaseConfig):
        db, _ = _build(_config(base, other_fuels="deduct"))
        assert _technologies(db) == ["I_CEMENT", "I_MINING"]
        # ON cement less its 1 PJ of "Other"; NS cement all the Atlantic table
        assert _demand(db, "I_D_CEMENT") == {
            ("ON", 2025): 9.0,
            ("ON", 2030): 13.5,
            ("QC", 2025): 5.0,
            ("QC", 2030): 7.5,
            ("NS", 2025): 8.0,
            ("NS", 2030): 12.0,
        }
        # Mining: no energy use in QC, no StatCan share in NS
        assert _demand(db, "I_D_MINING") == {("ON", 2025): 20.0, ("ON", 2030): 30.0}

    def test_other_fuels_are_left_out(self, base: CANOEBaseConfig):
        db, entities = _build(_config(base, other_fuels="deduct"))
        assert entities.free_other_supply is None
        assert db.execute(
            "SELECT count(*) FROM commodity WHERE name IN ('I_oth', 'I_ethos')"
        ).fetchone() == (0,)
        # The 10% of "Other" is spread over the other fuels of ON cement
        assert _splits(db, "I_CEMENT", "ON") == {
            "I_elc": round(0.2 / 0.9, 6),
            "I_ng": round(0.5 / 0.9, 6),
            "I_coal": round(0.2 / 0.9, 6),
        }

    def test_inputs_follow_the_fuel_mix_of_each_province(self, base: CANOEBaseConfig):
        db, _ = _build(_config(base, other_fuels="deduct"))
        assert _inputs(db, "I_CEMENT") == {
            "NS": ["I_coal", "I_elc"],
            "ON": ["I_coal", "I_elc", "I_ng"],
            "QC": ["I_elc", "I_ng", "I_pck"],
        }
        # Electricity not published in QC: it gets the share left
        assert _splits(db, "I_CEMENT", "QC") == {
            "I_elc": 0.1,
            "I_ng": 0.6,
            "I_pck": 0.3,
        }


class TestFreeOtherFuels:
    def test_other_fuels_are_not_a_fuel_import(self, base: CANOEBaseConfig):
        _, entities = _build(_config(base, other_fuels="free"))
        assert CANOEFuel.Other not in _imports(entities.fuel_imports())


class TestValidity:
    @pytest.mark.parametrize("other_fuels", ["deduct", "free"])
    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {"fuels": ["ELC", "NG"]},
            {"subsectors": {"cement": {"fuels": ["COAL", "PCK"]}}},
        ],
    )
    def test_every_demand_can_be_met(
        self, base: CANOEBaseConfig, other_fuels: str, overrides: dict[str, Any]
    ):
        db, _ = _build(_config(base, other_fuels=other_fuels, **overrides))
        # Every demand has a technology with inputs there, whose splits add up to 1
        for region, period, commodity in db.execute(
            "SELECT region, period, commodity FROM demand"
        ).fetchall():
            (total,) = db.execute(
                "SELECT sum(s.proportion) FROM limit_tech_input_split_annual s "
                + "JOIN efficiency e ON e.region = s.region AND e.tech = s.tech "
                + "AND e.input_comm = s.input_comm AND e.vintage = s.period "
                + "WHERE s.region = ? AND s.period = ? AND e.output_comm = ?",
                (region, period, commodity),
            ).fetchone()
            assert total == pytest.approx(1.0), (region, period, commodity)


class TestRepresentationRoutes:
    """The split between the fuel mix and process heat routes (`split_routes`)"""

    def test_every_pair_is_in_exactly_one_route(self, base: CANOEBaseConfig):
        # Cement asked to be process heat, with process heat data in ON only
        cfg = _config(base, subsectors={"cement": {"representation": "process_heat"}})
        heat = pd.DataFrame(
            {
                "province": ON,
                "subsector": CEMENT,
                "fuel": [CANOEFuel.NaturalGas, CANOEFuel.Coal],
                "grade": [HeatGrade.High, HeatGrade.Low],
                "heat": [3.0, 1.0],
                "efficiency": 0.8,
            }
        )
        routes = _routes(cfg, heat)

        def pairs(df: pd.DataFrame) -> set[tuple[str, str]]:
            return {
                (p.short(), s.short_desc())
                for p, s in zip(df["province"], df["subsector"])
            }

        process_heat = {("ON", "CEMENT")}
        assert pairs(routes.process_heat.heat_baseline) == process_heat
        assert pairs(routes.process_heat.energy_use_by_source) == process_heat
        assert pairs(routes.fuel_mix.energy_use) == {
            ("ON", "MINING"),
            ("QC", "CEMENT"),
            ("QC", "MINING"),
            ("NS", "CEMENT"),
            ("NS", "MINING"),
        }
        assert pairs(routes.fuel_mix.energy_use_by_source) == pairs(
            routes.fuel_mix.energy_use
        )

    def test_process_heat_without_data_is_built_as_fuel_mix(
        self, base: CANOEBaseConfig
    ):
        asked = _config(
            base,
            subsectors={"cement": {"representation": "process_heat"}},
            missing_data_behavior="warning",
        )
        db_asked, _ = _build(asked)
        db_default, _ = _build(_config(base))
        for table in [
            "technology",
            "demand",
            "efficiency",
            "limit_tech_input_split_annual",
        ]:
            query = f"SELECT * FROM {table} ORDER BY 1, 2, 3"
            assert (
                db_asked.execute(query).fetchall()
                == db_default.execute(query).fetchall()
            ), table


class TestProcessHeatObjects:
    """The objects of the process heat route, on synthetic parameters"""

    def test_process_heat_block_of_a_subsector(self, base: CANOEBaseConfig):
        # ON cement: fossil heat from NG (existing 2024 and new) and "Other", electric
        # low-temperature boiler heat from 2030, and NPH from ELC and NG
        cfg = _config(base, other_fuels="free")
        NG, OTH, ELC = CANOEFuel.NaturalGas, CANOEFuel.Other, CANOEFuel.Electricity
        cement = {"region": ON, "subsector": CEMENT}
        low_boiler = {**cement, "grade": HeatGrade.Low, "delivery": HeatDelivery.Boiler}

        def frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
            return pd.DataFrame(rows)

        params = ProcessHeatParameters(
            heat_demand=frame(
                [{**cement, "period": p, "demand": 8.0} for p in PERIODS]
            ),
            nph_demand=frame([{**cement, "period": p, "demand": 2.0} for p in PERIODS]),
            nph_splits=frame(
                [
                    {**cement, "period": p, "fuel": f, "split": s}
                    for p in PERIODS
                    for f, s in ((ELC, 0.7), (NG, 0.3))
                ]
            ),
            fossil_heat=frame(
                [
                    {
                        **cement,
                        "fuel": f,
                        "vintage": v,
                        "efficiency": 0.75,
                        "existing_capacity": c if v == 2024 else np.nan,
                        "investment_cost": np.nan if v == 2024 else 400.0,
                    }
                    for f, c in ((NG, 0.2), (OTH, 0.05))
                    for v in [2024, *PERIODS]
                ]
            ),
            fossil_fixed_cost=frame(
                [
                    {
                        **cement,
                        "fuel": NG,
                        "vintage": v,
                        "period": p,
                        "fixed_cost": 10.0,
                    }
                    for v in [2024, *PERIODS]
                    for p in PERIODS
                    if p >= v
                ]
            ),
            fossil_share=frame(
                [
                    {**cement, "period": p, "fuel": f, "share": s}
                    for p in PERIODS
                    for f, s in ((NG, 0.8), (OTH, 0.2))
                ]
            ),
            electric_heat=frame(
                [
                    {
                        **low_boiler,
                        "vintage": 2030,
                        "efficiency": 0.9,
                        "investment_cost": 200.0,
                    }
                ]
            ),
            electric_fixed_cost=frame(
                [{**low_boiler, "vintage": 2030, "period": 2030, "fixed_cost": 5.0}]
            ),
            electric_potential=frame(
                [{**low_boiler, "period": 2030, "potential": 3.0}]
            ),
            lifetime=30,
            capacity_to_activity=28.8,
        )
        notes = ProcessHeatNotes(
            *(["notes"] * len(ProcessHeatNotes.__dataclass_fields__))
        )
        data_id = DatasetIdentifier(CANOESector.Industry, "HR", cfg.data_version)
        process_heat = build_process_heat_entities(
            params,
            notes,
            {CEMENT: [ELC, NG]},
            cfg.provinces,
            cfg.future_periods,
            cfg.input_split_operator,
            cfg.process_heat.fossil_share_operator,
            data_id,
        )
        empty_fuel_mix = build_fuel_mix_entities(
            pd.DataFrame(columns=["region", "period", "subsector", "demand"]),
            pd.DataFrame(columns=["region", "period", "subsector", "fuel", "split"]),
            {},
            cfg.provinces,
            cfg.future_periods,
            cfg.input_split_operator,
            "demand",
            "splits",
            data_id,
        )
        entities = build_industry_entities(
            empty_fuel_mix, process_heat, cfg.future_periods, cfg.period_step, data_id
        )
        db = _database(cfg, data_id)
        db.execute(
            "INSERT INTO time_period (sequence, period, flag) VALUES (-1, 2024, 'e')"
        )
        entities.build(db)

        assert _technologies(db) == [
            "I_CEMENT_NPH",
            "I_CEMENT_PH_ELC_LOW_BOILER",
            "I_CEMENT_PH_NG",
            "I_CEMENT_PH_OTH",
            "I_FREE_OTH",
        ]
        # Every heat technology is in the group; the fossil shares limit its activity
        assert sorted(
            t
            for (t,) in db.execute(
                "SELECT tech FROM tech_group_member WHERE group_name = 'I_CEMENT_PH'"
            )
        ) == ["I_CEMENT_PH_ELC_LOW_BOILER", "I_CEMENT_PH_NG", "I_CEMENT_PH_OTH"]
        assert db.execute(
            "SELECT DISTINCT sub_group, operator, share FROM limit_activity_share "
            + "ORDER BY sub_group"
        ).fetchall() == [("I_CEMENT_PH_NG", "le", 0.8), ("I_CEMENT_PH_OTH", "le", 0.2)]
        # "Other" heat is supplied for free in every period, not imported
        assert db.execute(
            "SELECT vintage FROM efficiency WHERE tech = 'I_FREE_OTH' ORDER BY vintage"
        ).fetchall() == [(p,) for p in PERIODS]
        assert _imports(entities.fuel_imports()) == {ELC: ["ON"], NG: ["ON"]}


class TestProcessHeatParameters:
    """
    The parameters of the process heat route, for ON cement (CEUD: 10 PJ, ELC 2, NG
    5, COAL 2, OTH 1) with base-year heat from NG (3 PJ at 0.75: 4 PJ burned), COAL
    (1.2 PJ at 0.6: 2 PJ) and OTH (0.4 PJ low-temperature at 0.8: 0.5 PJ), and a
    low-temperature electric boiler with a potential of 10 PJ.
    """

    @staticmethod
    def _params(cfg: CANOEIndustryConfig) -> ProcessHeatParameters:
        NG, COAL, OTH = CANOEFuel.NaturalGas, CANOEFuel.Coal, CANOEFuel.Other
        cement = {"province": ON, "subsector": CEMENT}
        heat = pd.DataFrame(
            [
                {**cement, "fuel": f, "grade": g, "heat": h, "efficiency": e}
                for f, g, h, e in (
                    (NG, HeatGrade.High, 3.0, 0.75),
                    (COAL, HeatGrade.High, 1.2, 0.6),
                    (OTH, HeatGrade.Low, 0.4, 0.8),
                )
            ]
        )
        currency = {"currency": "CAD", "currency_year": cfg.model_currency_year}
        electrification = pd.DataFrame(
            [
                {
                    **cement,
                    "grade": HeatGrade.Low,
                    "delivery": HeatDelivery.Boiler,
                    "potential": 10.0,
                    "efficiency": 0.95,
                    "investment_cost": 200.0,
                    "fixed_cost": 5.0,
                    **currency,
                }
            ]
        )
        costs = pd.DataFrame(
            [
                {**cement, "fuel": f, "investment_cost": 400.0, "fixed_cost": 10.0}
                | currency
                for f in (NG, COAL, OTH)
            ]
        )
        routes = _routes(cfg, heat, electrification, costs)
        exchange, inflation = get_exchange_and_inflation_tables()
        return compute_process_heat_parameters(
            routes.process_heat,
            {s: cfg.input_fuels_of(s) for s in cfg.modelled_subsectors()},
            _growth(cfg),
            cfg.other_fuels,
            cfg.future_periods,
            cfg.process_heat.existing_capacity_vintage,
            {g: cfg.process_heat.electrification_first_period.of(g) for g in HeatGrade},
            cfg.model_currency_year,
            exchange,
            inflation,
            cfg.missing_data_behavior,
        )

    @staticmethod
    def _base_year(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[df["period"] == PERIODS[0]]

    def test_heat_and_the_rest_add_up_to_the_energy_use(self, base: CANOEBaseConfig):
        cfg = _config(
            base,
            other_fuels="free",
            subsectors={"cement": {"representation": "process_heat"}},
        )
        params = self._params(cfg)
        # In the base year (growth 1), the fuel the heat burns at the fossil shares
        # plus the non-process demand is the CEUD energy use
        (heat,) = self._base_year(params.heat_demand)["demand"]
        assert heat == pytest.approx(4.6)
        efficiency = params.fossil_heat.groupby("fuel")["efficiency"].first()
        shares = self._base_year(params.fossil_share).set_index("fuel")["share"]
        assert shares.sum() == pytest.approx(1.0)
        burned = sum(heat * shares[f] / efficiency[f] for f in shares.index)
        (nph,) = self._base_year(params.nph_demand)["demand"]
        assert burned + nph == pytest.approx(10.0)
        # Low-temperature electric heat from 2030, capped at the low-temperature heat
        assert params.electric_heat["vintage"].to_list() == [2030]
        assert params.electric_potential["potential"].to_list() == [
            pytest.approx(0.4 * GROWTH[2030])
        ]

    def test_unlisted_fuels_heat_moves_to_the_listed_ones(self, base: CANOEBaseConfig):
        # Cement without coal or electricity, "Other" deducted: coal heat moves to
        # natural gas, "Other" heat leaves, and there is no electric heat
        cfg = _config(
            base,
            other_fuels="deduct",
            subsectors={"cement": {"representation": "process_heat", "fuels": ["NG"]}},
        )
        params = self._params(cfg)
        (heat,) = self._base_year(params.heat_demand)["demand"]
        assert heat == pytest.approx(4.2)
        existing = params.fossil_heat.dropna(subset=["existing_capacity"])
        assert existing["fuel"].to_list() == [CANOEFuel.NaturalGas]
        assert existing["existing_capacity"].sum() * params.capacity_to_activity == (
            pytest.approx(4.2)
        )
        assert existing["efficiency"].to_list() == [pytest.approx(0.75)]
        assert params.electric_heat.empty
