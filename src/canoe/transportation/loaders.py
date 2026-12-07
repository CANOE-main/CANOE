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

from .technology_catalog import Infrastructure, TransportClass, TransportDemand


def cached_dataset_path(cache_config: GoldConnectorConfig, dataset: str) -> Path:
    """Path of the silver parquet of `dataset` in the cache."""
    cache_path = cache_config.cache_dir / Path("silver") / cache_config.cache_date
    return cache_path / dataset / f"{dataset}_{cache_config.cache_date}.parquet"


def read_ceud_transportation(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    The NRCan Comprehensive Energy Use Database (CEUD) transportation tables, as
    cached (`nrcan_ceud`): every province (the Atlantic ones separately, BC with the
    territories), the Atlantic and Canada aggregates, one row per table, series and
    year, full precision. Read by `ceud_road_activity`, `ceud_offroad_energy` and
    `ceud_offroad_intensity`.
    """
    logger.debug("Loading cached CEUD transportation tables")
    return pd.read_parquet(cached_dataset_path(cache_config, "nrcan_ceud"))


def get_moves_survival_rates(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    EPA MOVES6 annual survival rates (technical report EPA-420-R-26-010, Table C-1,
    cached as `epa_moves_survival`): for each source class and age 0 to 40, the
    share of the vehicles of that age that survive to the next year (a conditional
    rate, not the share of a cohort still alive).

    Returns columns `source_class` ("Passenger Cars", "Light-duty Trucks (Passenger
    and Light Commercial)", "Heavy-duty Vehicles (Buses, Single Unit Trucks and
    Combination Trucks)", "Motorcycles"), `age` and `rate`.
    """
    logger.debug("Loading cached EPA MOVES survival rates")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "epa_moves_survival"))
    if set(raw["unit"]) != {"annual survival-rate fraction"}:
        raise ValueError(f"EPA MOVES survival in {set(raw['unit'])}")
    return pd.DataFrame(
        {
            "source_class": raw["source_vehicle_class_label"].to_numpy(),
            "age": raw["vehicle_age"].astype(int).to_numpy(),
            "rate": raw["annual_survival_rate"].astype(float).to_numpy(),
        }
    )


def get_nhtsa_survival(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    NHTSA CAFE model survival (`parameters_ref.xlsx`, sheet "Vehicle Age Data",
    cached as `nhtsa_cafe_survival`): for each source class and age 0 to 39, the
    share of a cohort still on the road (cumulative).

    Returns columns `source_class` ("Cars", "Vans/SUVs", "Pickups", "2b/3 Trucks"),
    `age` and `survival`.
    """
    logger.debug("Loading cached NHTSA CAFE survival")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "nhtsa_cafe_survival"))
    return pd.DataFrame(
        {
            "source_class": raw["source_vehicle_class_label"].to_numpy(),
            "age": raw["vehicle_age"].astype(int).to_numpy(),
            "survival": raw["survival_rate"].astype(float).to_numpy(),
        }
    )


def get_nems_scrappage_rates(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    EIA NEMS heavy-truck scrappage (`trnhdvx.xlsx`, sheet "trnhdv", cached as
    `eia_nems_scrappage`): for each truck class and age 1 to 34, the share of the
    trucks of that age scrapped during the year (a conditional rate).

    Returns columns `source_class` ("Cls 3", "Cls 4-6", "Cls 7-8"), `age` and
    `rate`.
    """
    logger.debug("Loading cached EIA NEMS scrappage rates")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "eia_nems_scrappage"))
    if set(raw["unit"]) != {"annual scrappage-rate fraction"}:
        raise ValueError(f"EIA NEMS scrappage in {set(raw['unit'])}")
    return pd.DataFrame(
        {
            "source_class": raw["source_vehicle_class_label"].to_numpy(),
            "age": raw["vehicle_age"].astype(int).to_numpy(),
            "rate": raw["annual_scrappage_rate"].astype(float).to_numpy(),
        }
    )


def get_bus_useful_life(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Average expected useful life of public transit buses by type (StatCan Table
    34-10-0254-01, cached as `statcan_34100254`), by province and Canada, survey
    years 2016, 2018 and 2020. Suppressed and missing cells are left out.

    Returns columns `region` (`CANOEProvince`, None for Canada; the territories are
    left out), `year`, `bus_type` (the table's row without its suffix: "Diesel
    buses", "Electric buses", "Natural gas buses", "Hybrid buses (includes diesel,
    biodiesel and natural gas)", ...) and `lifetime` (years).
    """
    logger.debug("Loading cached StatCan public transit bus useful life")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "statcan_34100254"))
    suffix = ", average expected useful life"
    asset = raw["public_transit_assets_average_expected_useful_life"]
    rows = raw.loc[
        asset.str.contains("buses", case=False)
        & raw["scaled_value"].notna()
        & raw["region_code"].isin([*(p.short() for p in CANOEProvince), "CAN"])
    ]
    if set(rows["units"]) != {"Average years"}:
        raise ValueError(f"StatCan bus useful life in {set(rows['units'])}")
    return pd.DataFrame(
        {
            "region": [
                None if code == "CAN" else CANOEProvince(code)
                for code in rows["region_code"]
            ],
            "year": rows["reference_period"].astype(int).to_numpy(),
            "bus_type": rows["public_transit_assets_average_expected_useful_life"]
            .str.removesuffix(suffix)
            .to_numpy(),
            "lifetime": rows["scaled_value"].astype(float).to_numpy(),
        }
    )


def get_manual_lifetimes(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lifetimes of the previous module's reviewed manual table (`lifetime_process.csv`,
    cached as `transport_manual_lifetimes`): motorcycles (Canada Energy Policy
    Simulator), air, rail and marine (CIMS), chargers (Open Energy Outlook) and H2
    stations (HDSAM). One value for every province and powertrain.

    Returns two frames: by `transport_class` and by `infrastructure` (both
    chargers, both H2 stations), each with column `lifetime` (years).

    Raises
    ------
    ValueError
        If a category of the table is unknown, or one of these lifetimes is missing.
    """
    CLASSES = {
        "motorcycles": [TransportClass.Motorcycles],
        "passenger_air": [TransportClass.PassengerAir],
        "freight_air": [TransportClass.FreightAir],
        "passenger_rail": [TransportClass.PassengerRail],
        "freight_rail": [TransportClass.FreightRail],
        "freight_marine": [TransportClass.FreightMarine],
    }
    INFRASTRUCTURE = {
        "charger": [
            Infrastructure.LightDutyChargers,
            Infrastructure.MediumHeavyDutyChargers,
        ],
        "h2_refuel": [
            Infrastructure.LightDutyH2Stations,
            Infrastructure.MediumHeavyDutyH2Stations,
        ],
    }
    logger.debug("Loading cached manual transportation lifetimes")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "transport_manual_lifetimes")
    )
    unknown = set(raw["category"]) - set(CLASSES) - set(INFRASTRUCTURE)
    missing = (set(CLASSES) | set(INFRASTRUCTURE)) - set(raw["category"])
    if unknown or missing or set(raw["sub_category"]) != {"all"}:
        raise ValueError(
            f"Manual lifetimes: unknown categories {sorted(unknown)}, missing "
            + f"{sorted(missing)}, sub-categories {sorted(set(raw['sub_category']))}"
        )
    lifetime = dict(zip(raw["category"], raw["lifetime"].astype(float)))
    return (
        pd.DataFrame(
            [(c, lifetime[k]) for k, classes in CLASSES.items() for c in classes],
            columns=["transport_class", "lifetime"],
        ),
        pd.DataFrame(
            [(i, lifetime[k]) for k, items in INFRASTRUCTURE.items() for i in items],
            columns=["infrastructure", "lifetime"],
        ),
    )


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
