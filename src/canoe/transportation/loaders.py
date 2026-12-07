"""
Loaders for the cached datasets used by the transportation sector.

Each `read_*` function reads one dataset and is the only place that knows its path;
the functions after it are the only ones that know its layout (table numbers, row
labels, units), so when the cache changes shape the error points to the function to
fix. They return tidy frames; everything downstream is independent of the source
layout.
"""

from pathlib import Path

import pandas as pd
from loguru import logger

from canoe.common import CANOEProvince, GoldConnectorConfig

from .technology_catalog import TransportDemand


def read_ceud_transportation(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    The NRCan Comprehensive Energy Use Database (CEUD) transportation tables, as
    cached (`nrcan_ceud`): every province (the Atlantic ones separately, BC with the
    territories), the Atlantic and Canada aggregates, one row per table, series and
    year, full precision. Read by `ceud_road_activity`, `ceud_offroad_energy` and
    `ceud_offroad_intensity`.
    """
    dataset = "nrcan_ceud"
    cache_path = cache_config.cache_dir / Path("silver") / cache_config.cache_date
    file_path = cache_path / dataset / f"{dataset}_{cache_config.cache_date}.parquet"
    logger.debug("Loading cached CEUD transportation tables")
    return pd.read_parquet(file_path)


def ceud_road_activity(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Activity of each road class by province and year, from the CEUD transportation
    tables (`read_ceud_transportation`): passenger-km or tonne-km of tables 20
    (cars), 28 to 30 (school buses, urban transit, intercity buses), 32
    (motorcycles), 34 and 35 (passenger and freight light trucks) and 36 (medium and
    heavy trucks, one table).

    Returns columns `region` (`CANOEProvince`), `demand` (`TransportDemand`),
    `year` and `value` (billion passenger-km or tonne-km).

    Raises
    ------
    ValueError
        If a table has no activity row.
    """
    # (table, series group) -> demand; the activity row is the series group's
    # passenger-km or tonne-km, in millions
    TABLES = {
        (20, "Cars"): TransportDemand.Cars,
        (28, "School Buses"): TransportDemand.SchoolBuses,
        (29, "Urban Transit"): TransportDemand.TransitBuses,
        (30, "Inter-City Buses"): TransportDemand.IntercityBuses,
        (32, "Motorcycle"): TransportDemand.Motorcycles,
        (34, "Passenger Light Trucks"): TransportDemand.PassengerLightTrucks,
        (35, "Freight Light Trucks"): TransportDemand.FreightLightTrucks,
        (36, "Medium Trucks"): TransportDemand.MediumTrucks,
        (36, "Heavy Trucks"): TransportDemand.HeavyTrucks,
    }
    provincial = ceud.loc[
        ~ceud["is_aggregate"]
        & ceud["series_name"].isin(
            [
                "Activity|Passenger-kilometres (millions)",
                "Activity|Tonne-kilometres (millions)",
            ]
        )
    ]
    keys = list(zip(provincial["table_id"], provincial["series_group"]))
    rows = provincial.loc[[k in TABLES for k in keys]]
    missing = sorted(set(TABLES) - set(zip(rows["table_id"], rows["series_group"])))
    if missing:
        raise ValueError(f"CEUD transportation: no activity row in {missing}")
    if set(rows["unit"]) != {"millions"}:
        raise ValueError(f"CEUD transportation activity in {set(rows['unit'])}")
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "demand": [TABLES[k] for k in zip(rows["table_id"], rows["series_group"])],
            "year": rows["year"].astype(int).to_numpy(),
            "value": (rows["value"] / 1000).to_numpy(),
        }
    )


def ceud_offroad_energy(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Energy use of the off-road modes by province and year, from the CEUD
    transportation tables (`read_ceud_transportation`): the totals of tables 14 and
    15 (passenger and freight air), 17 and 18 (passenger and freight rail) and 19
    (marine), and the off-road row of table 7 (energy use by mode: ATVs,
    snowmobiles, golf carts and the like).

    Returns columns `region` (`CANOEProvince`), `demand` (`TransportDemand`),
    `year` and `value` (PJ).

    Raises
    ------
    ValueError
        If a table has no total row.
    """
    # (table, full row label) -> demand; the digits are NRCan's footnote marks.
    # Table 7 has its off-road row twice (in the total and by mode): the mode's
    SERIES = {
        (
            7,
            "Energy Use by Transportation Mode (PJ)|Off-Road1",
        ): TransportDemand.OffRoad,
        (
            14,
            "Passenger Air Transportation Energy Use (PJ)",
        ): TransportDemand.PassengerAir,
        (15, "Freight Air Transportation Energy Use (PJ)"): TransportDemand.FreightAir,
        (
            17,
            "Passenger Rail Transportation Energy Use1 (PJ)",
        ): TransportDemand.PassengerRail,
        (
            18,
            "Freight Rail Transportation Energy Use1 (PJ)",
        ): TransportDemand.FreightRail,
        (19, "Marine1 Transportation Energy Use (PJ)"): TransportDemand.FreightMarine,
    }
    provincial = ceud.loc[~ceud["is_aggregate"]]
    keys = list(zip(provincial["table_id"], provincial["raw_series"]))
    rows = provincial.loc[[k in SERIES for k in keys]]
    missing = sorted(set(SERIES) - set(zip(rows["table_id"], rows["raw_series"])))
    if missing:
        raise ValueError(f"CEUD transportation: no energy row {missing}")
    if set(rows["unit"]) != {"PJ"}:
        raise ValueError(f"CEUD transportation off-road energy in {set(rows['unit'])}")
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "demand": [SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])],
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def ceud_offroad_intensity(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    National energy intensity of the off-road modes by year, from the CEUD national
    transportation tables (`read_ceud_transportation`): 20 and 21 (passenger and
    freight air), 26 and 27 (passenger and freight rail) and 28 (marine). The
    provincial tables have energy but no activity for these modes.

    Returns columns `demand` (`TransportDemand`), `year` and `value` (MJ per
    passenger-km or tonne-km).

    Raises
    ------
    ValueError
        If a table has no intensity row.
    """
    # National table -> demand (the provincial tables with these numbers are others)
    TABLES = {
        20: TransportDemand.PassengerAir,
        21: TransportDemand.FreightAir,
        26: TransportDemand.PassengerRail,
        27: TransportDemand.FreightRail,
        28: TransportDemand.FreightMarine,
    }
    national = ceud.loc[ceud["region_code"] == "CAN"]
    rows = national.loc[
        national["table_id"].isin(list(TABLES))
        & national["series_name"].str.startswith("Energy Intensity")
    ]
    missing = sorted(set(TABLES) - set(rows["table_id"]))
    if missing:
        raise ValueError(f"CEUD transportation: no national intensity in {missing}")
    if not set(rows["unit"]) <= {"MJ/Pkm", "MJ/Tkm"}:
        raise ValueError(f"CEUD transportation intensity in {set(rows['unit'])}")
    return pd.DataFrame(
        {
            "demand": [TABLES[t] for t in rows["table_id"]],
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )
