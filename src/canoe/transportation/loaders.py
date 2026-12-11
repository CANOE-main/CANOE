"""
Loaders for the cached datasets used by the transportation sector.

Each `read_*` function reads one dataset and is the only place that knows its path;
the functions after it are the only ones that know its layout (table numbers, row
labels, units), so when the cache changes shape the error points to the function to
fix. They return tidy frames; everything downstream is independent of the source
layout.
"""

import re
from datetime import timedelta, timezone
from importlib.resources import files
from pathlib import Path

import pandas as pd
from loguru import logger

from canoe.common import CANOEEmission, CANOEProvince, GoldConnectorConfig

from .technology_catalog import (
    Infrastructure,
    Powertrain,
    TransportClass,
    TransportDemand,
)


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


def ceud_road_fleet(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Stock and sales of the road classes by province and year, from the CEUD
    "explanatory" tables (`read_ceud_transportation`): 21 (cars: stock, sales), 37
    (passenger and freight light trucks, medium and heavy trucks: stock, sales), 31
    (school buses, urban transit, intercity buses: stock) and 32 (motorcycles:
    stock).

    Returns columns `region` (`CANOEProvince`), `transport_class`
    (`TransportClass`), `series` ("stock" or "sales"), `year` and `value` (thousand
    vehicles).

    Raises
    ------
    ValueError
        If a series is missing.
    """
    C = TransportClass
    # (table, full row label) -> (class, series)
    SERIES = {
        (21, "Stock (thousands)|Cars"): (C.Cars, "stock"),
        (21, "Sales (thousands)|Cars"): (C.Cars, "sales"),
        **{
            (37, f"{kind} (thousands)|{name}"): (transport_class, kind.lower())
            for transport_class, name in [
                (C.PassengerLightTrucks, "Passenger Light Trucks"),
                (C.FreightLightTrucks, "Freight Light Trucks"),
                (C.MediumTrucks, "Medium Trucks"),
                (C.HeavyTrucks, "Heavy Trucks"),
            ]
            for kind in ("Stock", "Sales")
        },
        (31, "Stock (thousands)|School Buses"): (C.SchoolBuses, "stock"),
        (31, "Stock (thousands)|Urban Transit"): (C.TransitBuses, "stock"),
        (31, "Stock (thousands)|Inter-City Buses"): (C.IntercityBuses, "stock"),
        (32, "Motorcycle Explanatory Variables|Stock (thousands)"): (
            C.Motorcycles,
            "stock",
        ),
    }
    provincial = ceud.loc[~ceud["is_aggregate"]]
    keys = list(zip(provincial["table_id"], provincial["raw_series"]))
    rows = provincial.loc[[k in SERIES for k in keys]]
    missing = sorted(set(SERIES) - set(zip(rows["table_id"], rows["raw_series"])))
    if missing:
        raise ValueError(f"CEUD transportation: no fleet row {missing}")
    if set(rows["unit"]) != {"thousands"}:
        raise ValueError(f"CEUD transportation fleet in {set(rows['unit'])}")
    labels = [SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])]
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [c for c, _ in labels],
            "series": [s for _, s in labels],
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def statcan_region(code: str) -> CANOEProvince | None:
    """Province of a StatCan region code; None for Canada ("CAN")."""
    return None if code == "CAN" else CANOEProvince(code)


def get_new_registrations(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    New light-duty vehicle registrations by fuel, StatCan Tables 20-10-0021-01
    (annual, 2011-2021, archived) and 20-10-0025-01 (quarterly, from 2017; cached as
    `statcan_20100021` and `statcan_20100025`): the current table's years with all
    four quarters (summed), and the archived table's years before the current table
    starts. Provinces and Canada; the territories are left out. Suppressed cells are
    NaN.

    Returns columns `region` (`CANOEProvince`, None for Canada), `year`,
    `vehicle_type` ("Passenger cars", "Pickup trucks", "Multi-purpose vehicles",
    "Vans", ...), `fuel_type` ("Gasoline", "Diesel", "Battery electric", "Hybrid
    electric", "Plug-in hybrid electric", "Other fuel types", ...) and `count`.
    """
    logger.debug("Loading cached StatCan new vehicle registrations")
    regions = [*(p.short() for p in CANOEProvince), "CAN"]
    keys = ["region_code", "year", "vehicle_type", "fuel_type"]
    current = pd.read_parquet(cached_dataset_path(cache_config, "statcan_20100025"))
    current = current.loc[current["region_code"].isin(regions)].assign(
        year=lambda f: f["reference_period"].str[:4].astype(int)
    )
    quarters = current.groupby("year")["reference_period"].nunique()
    current = current.loc[current["year"].isin(quarters.index[quarters == 4])]
    current = current.groupby(keys, as_index=False)["scaled_value"].agg(
        lambda values: values.sum(min_count=len(values))
    )
    archived = pd.read_parquet(cached_dataset_path(cache_config, "statcan_20100021"))
    archived = archived.loc[archived["region_code"].isin(regions)].assign(
        year=lambda f: f["reference_period"].astype(int)
    )
    archived = archived.loc[
        archived["year"] < current["year"].min(), [*keys, "scaled_value"]
    ]
    rows = pd.concat([archived, current])
    return pd.DataFrame(
        {
            "region": [statcan_region(code) for code in rows["region_code"]],
            "year": rows["year"].to_numpy(),
            "vehicle_type": rows["vehicle_type"].to_numpy(),
            "fuel_type": rows["fuel_type"].to_numpy(),
            "count": rows["scaled_value"].astype(float).to_numpy(),
        }
    )


def get_vehicle_registrations(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Registered road vehicles (the stock) by weight class and fuel, StatCan Table
    23-10-0308-01 (cached as `statcan_23100308`), 2017 on. Provinces and Canada;
    the territories are left out. Suppressed cells are NaN.

    Returns columns `region` (`CANOEProvince`, None for Canada), `year`,
    `vehicle_type` (e.g. "Total, vehicles weighing 4,536 to 11,793 kilograms"),
    `fuel_type` and `count`.
    """
    logger.debug("Loading cached StatCan vehicle registrations")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "statcan_23100308"))
    rows = raw.loc[
        raw["region_code"].isin([*(p.short() for p in CANOEProvince), "CAN"])
    ]
    return pd.DataFrame(
        {
            "region": [statcan_region(code) for code in rows["region_code"]],
            "year": rows["reference_period"].astype(int).to_numpy(),
            "vehicle_type": rows["vehicle_type"].to_numpy(),
            "fuel_type": rows["fuel_type"].to_numpy(),
            "count": rows["scaled_value"].astype(float).to_numpy(),
        }
    )


def get_mto_model_years(
    cache_config: GoldConnectorConfig, report_year: int
) -> pd.DataFrame:
    """
    Ontario registered vehicles by class and model year, MTO vehicle population
    Report 5 of `report_year` (cached as `ontario_mto_report_5`, descriptor "YEAR"):
    the fit and active registrations (vehicles in use).

    Returns columns `vehicle_class` (MTO's: "PASSENGER", "COMMERCIAL", "BUS",
    "MOTORCYCLE", ...), `model_year` and `count`.

    Raises
    ------
    ValueError
        If the cache has no report of `report_year`.
    """
    logger.debug(f"Loading cached MTO Report 5 ({report_year})")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "ontario_mto_report_5"))
    rows = raw.loc[
        raw["source_member"].str.startswith(str(report_year))
        & (raw["DESCRIPTOR"] == "YEAR")
    ]
    if rows.empty:
        raise ValueError(f"No MTO Report 5 of {report_year} in the cache")
    rows = rows.loc[rows["VALUE"].str.fullmatch(r"\d{4}")]
    return pd.DataFrame(
        {
            "vehicle_class": rows["VEHICLE_CLASS"].to_numpy(),
            "model_year": rows["VALUE"].astype(int).to_numpy(),
            "count": rows["FIT_ACTIVE"].astype(float).to_numpy(),
        }
    )


def ceud_bus_energy(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Energy use of the bus classes by fuel, province and year, from the CEUD tables
    28 (school buses), 29 (urban transit) and 30 (intercity buses)
    (`read_ceud_transportation`).

    Returns columns `region` (`CANOEProvince`), `transport_class`, `year`, `fuel`
    ("gasoline", "ethanol", "diesel", "biodiesel", "natural_gas", "electricity" or
    "propane") and `value` (PJ).

    Raises
    ------
    ValueError
        If a table has no energy by source, or a source is unknown.
    """
    fuels = {
        "Motor Gasoline": "gasoline",
        "Ethanol": "ethanol",
        "Diesel Fuel Oil": "diesel",
        "Biodiesel Fuel": "biodiesel",
        "Natural Gas": "natural_gas",
        "Electricity": "electricity",
        "Propane": "propane",
    }
    TABLES = {
        (28, "School Buses"): TransportClass.SchoolBuses,
        (29, "Urban Transit"): TransportClass.TransitBuses,
        (30, "Inter-City Buses"): TransportClass.IntercityBuses,
    }
    prefix = "Energy Use by Energy Source (PJ)|"
    provincial = ceud.loc[
        ~ceud["is_aggregate"] & ceud["series_name"].str.startswith(prefix)
    ]
    keys = list(zip(provincial["table_id"], provincial["series_group"]))
    rows = provincial.loc[[k in TABLES for k in keys]]
    missing = sorted(set(TABLES) - set(zip(rows["table_id"], rows["series_group"])))
    if missing:
        raise ValueError(f"CEUD transportation: no bus energy by source in {missing}")
    sources = rows["series_name"].str.removeprefix(prefix)
    unknown = sorted(set(sources) - set(fuels))
    if unknown:
        raise ValueError(f"CEUD transportation: unknown bus energy sources {unknown}")
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [
                TABLES[k] for k in zip(rows["table_id"], rows["series_group"])
            ],
            "year": rows["year"].astype(int).to_numpy(),
            "fuel": [fuels[s] for s in sources],
            "value": rows["value"].to_numpy(),
        }
    )


def ceud_offroad_fuel_energy(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Energy use of the existing off-road technologies by province and year, from
    the CEUD tables (`read_ceud_transportation`): aviation turbo fuel of tables 14
    and 15 (passenger and freight air; aviation gasoline, small piston aircraft, has
    no technology), the totals of tables 17 and 18 (passenger and freight rail, all
    diesel locomotives), and diesel fuel oil and heavy fuel oil of table 19 (marine).

    Returns columns `region` (`CANOEProvince`), `transport_class`, `powertrain`,
    `year` and `value` (PJ).

    Raises
    ------
    ValueError
        If a row is missing.
    """
    C, P = TransportClass, Powertrain
    by_source = "Energy Use by Energy Source (PJ)"
    SERIES = {
        (14, f"Passenger Air|{by_source}|Aviation Turbo Fuel"): (
            C.PassengerAir,
            P.JetFuel,
        ),
        (15, f"Freight Air|{by_source}|Aviation Turbo Fuel"): (C.FreightAir, P.JetFuel),
        (17, "Passenger Rail Transportation Energy Use1 (PJ)"): (
            C.PassengerRail,
            P.Diesel,
        ),
        (18, "Freight Rail Transportation Energy Use1 (PJ)"): (C.FreightRail, P.Diesel),
        (19, f"Marine Freight|{by_source}|Diesel Fuel Oil"): (
            C.FreightMarine,
            P.MarineDieselOil,
        ),
        (19, f"Marine Freight|{by_source}|Heavy Fuel Oil"): (
            C.FreightMarine,
            P.HeavyFuelOil,
        ),
    }
    provincial = ceud.loc[~ceud["is_aggregate"]]
    keys = list(zip(provincial["table_id"], provincial["raw_series"]))
    rows = provincial.loc[[k in SERIES for k in keys]]
    missing = sorted(set(SERIES) - set(zip(rows["table_id"], rows["raw_series"])))
    if missing:
        raise ValueError(f"CEUD transportation: no off-road energy row {missing}")
    labels = [SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])]
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [c for c, _ in labels],
            "powertrain": [p for _, p in labels],
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def atb_powertrain(segment: str, detail: str) -> Powertrain | None:
    """
    The powertrain of the model that an NREL ATB 2024 vehicle (`vehicle_detail`)
    stands for, or None for the ATB vehicles the model has no technology for (micro
    and mild hybrids, turbo engines, the 30-mile plug-in hybrid, diesel with
    integrated starter generator). The ignored vehicles are listed so that a label
    the ATB renames or adds is an error, not a vehicle silently left out.

    >>> atb_powertrain("medium_heavy", "Diesel ICE Vehicle").value
    'DSL'
    >>> atb_powertrain("light", "Battery Electric Vehicle (300-mile range)").value
    'BEV300'
    >>> atb_powertrain("light", "Gasoline Micro Hybrid Electric Vehicle (spark ignition)") is None
    True

    Raises
    ------
    ValueError
        If the vehicle is neither a powertrain of the model nor an ignored one.
    """
    P = Powertrain
    light = {
        "Gasoline ICE Vehicle (spark ignition)": P.Gasoline,
        "Diesel Conventional Compression Ignition Vehicle": P.Diesel,
        "Compressed Natural Gas Conventional Vehicle": P.CompressedNaturalGas,
        "Gasoline Power Split Hybrid Electric Vehicle": P.GasolineHybrid,
        "Hydrogen Fuel Cell Electric Vehicle": P.FuelCell400,
        "Battery Electric Vehicle (150-mile range)": P.BatteryElectric150,
        "Battery Electric Vehicle (200-mile range)": P.BatteryElectric200,
        "Battery Electric Vehicle (300-mile range)": P.BatteryElectric300,
        "Battery Electric Vehicle (400-mile range)": P.BatteryElectric400,
        "Gasoline Extended Range Plug-in Hybrid Electric Vehicle (35-mile electric range)": P.GasolinePlugInHybrid35,
        "Gasoline Extended Range Plug-in Hybrid Electric Vehicle (50-mile electric range)": P.GasolinePlugInHybrid50,
    }
    medium_heavy = {
        "Diesel ICE Vehicle": P.Diesel,
        "Diesel Parallel Hybrid Electric Vehicle": P.DieselHybrid,
        "Diesel Series Plug-in Hybrid Electric Vehicle": P.DieselPlugInHybrid,
        "Battery Electric Vehicle": P.BatteryElectric,
        "Hydrogen Fuel Cell Electric Vehicle": P.FuelCell,
        "Hydrogen Fuel Cell Hybrid Electric Vehicle": P.FuelCellHybrid,
    }
    ignored = {
        "light": {
            "Gasoline ICE Vehicle (spark ignition with turbo)",
            "Gasoline Micro Hybrid Electric Vehicle (spark ignition)",
            "Gasoline Micro Hybrid Electric Vehicle (spark ignition with turbo)",
            "Gasoline Mild Hybrid Electric Vehicle (belt-driven integrated starter generator with spark ignition)",
            "Gasoline Mild Hybrid Electric Vehicle (belt-driven integrated starter generator with spark ignition and turbo)",
            "Gasoline Power Split Plug-in Hybrid Electric Vehicle (30-mile electric range)",
        },
        "medium_heavy": {"Diesel ICE Vehicle with Integrated Starter Generator"},
    }
    known = {"light": light, "medium_heavy": medium_heavy}[segment]
    if detail in known:
        return known[detail]
    if detail in ignored[segment]:
        return None
    raise ValueError(f"Unknown NREL ATB {segment} vehicle {detail!r}")


def atb_segment(weight_category: str) -> str:
    """
    "light" or "medium_heavy" for an NREL ATB `vehicle_weight_category` ("Light Duty"
    or "Medium/Heavy Duty").

    Raises
    ------
    ValueError
        If the category is not one of them.
    """
    segments = {"Light Duty": "light", "Medium/Heavy Duty": "medium_heavy"}
    if weight_category not in segments:
        raise ValueError(f"Unknown NREL ATB weight category {weight_category!r}")
    return segments[weight_category]


def atb_truck_class(vehicle_class: str) -> tuple[int | None, str | None]:
    """
    GVWR class number and vocation of an NREL ATB medium or heavy-duty vehicle class
    ("Class 8 Longhaul Sleeper" is class 8, "long_haul"). Vocations: "school",
    "transit", "refuse", "regional_haul" (the regional, beverage and drayage day cabs),
    "long_haul" (the sleeper cab) and "other" (vans, boxes, service, construction,
    vocational...). Light-duty classes ("Compact") have neither.

    >>> atb_truck_class("Class 7 Medium School")
    (7, 'school')
    >>> atb_truck_class("Compact")
    (None, None)

    Raises
    ------
    ValueError
        If a "Class N" label is not one of the ATB 2024's.
    """
    vocations = {
        "Medium Van": "other",
        "Medium Pickup": "other",
        "Medium School": "school",
        "Medium Box": "other",
        "Medium Service": "other",
        "Medium StepVan": "other",
        "Medium Utility": "other",
        "Medium Construction": "other",
        "Medium Vocational": "other",
        "Tractor DayCab": "other",
        "Beverage DayCab": "regional_haul",
        "Drayage DayCab": "regional_haul",
        "Regional DayCab": "regional_haul",
        "Longhaul Sleeper": "long_haul",
        "Refuse Heavy": "refuse",
        "Transit Heavy": "transit",
        "Vocational Heavy": "other",
    }
    if not vehicle_class.startswith("Class "):
        return None, None
    number, _, label = vehicle_class[len("Class ") :].partition(" ")
    if not number.isdigit() or label not in vocations:
        raise ValueError(f"Unknown NREL ATB vehicle class {vehicle_class!r}")
    return int(number), vocations[label]


def get_atb_vehicles(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    NREL Transportation Annual Technology Baseline 2024, vehicle outputs
    (`vehicles.csv`, cached as `atb_transport_output_vehicles`): the fuel economy and
    the modelled price of each class and powertrain, by technology trajectory and year
    (2023, 2025, 2030, ... 2050). The ATB's other metrics (battery and fuel cell costs,
    range, pack energy) and the vehicles the model has no powertrain for (see
    `atb_powertrain`) are not returned.

    Returns columns `trajectory` ("Mid", "Advanced", "Conservative", "Constant"),
    `year`, `segment` ("light" or "medium_heavy"), `vehicle_class` (the ATB's own name,
    e.g. "Class 8 Transit Heavy"), `gvwr_class` and `vocation` (see `atb_truck_class`;
    none for light duty), `powertrain` (a `Powertrain`), `metric` ("fuel_economy" or
    "price"), `value`, and the basis of the value: `gallon_equivalent` ("gasoline" or
    "diesel", the fuel of the gallon that a fuel economy in miles per gallon
    equivalent refers to) for the fuel economy, `currency` and `currency_year` for the
    price.

    Raises
    ------
    ValueError
        If the fuel economies in miles per gasoline and diesel gallon equivalent or
        the prices in USD of 2022 are missing (a renamed metric or unit), or a label
        is unknown.
    """
    logger.debug("Loading cached NREL Transportation ATB vehicles")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "atb_transport_output_vehicles")
    )
    metrics = {
        "Fuel Economy (mi/gge)": ("fuel_economy", "gasoline", None, None),
        "Fuel Economy (mi/dge)": ("fuel_economy", "diesel", None, None),
        "Modeled Vehicle Price (2022$)": ("price", None, "USD", 2022),
    }
    missing = sorted(set(metrics) - set(raw["metric"]))
    if missing:
        raise ValueError(f"NREL ATB vehicles: no metric {missing}")
    rows = raw.loc[raw["metric"].isin(list(metrics))]
    segments = [atb_segment(c) for c in rows["vehicle_weight_category"]]
    powertrains = [
        atb_powertrain(s, d) for s, d in zip(segments, rows["vehicle_detail"])
    ]
    known = [p is not None for p in powertrains]
    rows = rows.loc[known]
    classes = [atb_truck_class(c) for c in rows["vehicle_class"]]
    labels = [metrics[m] for m in rows["metric"]]
    return pd.DataFrame(
        {
            "trajectory": rows["scenario"].to_numpy(),
            "year": rows["year"].astype(int).to_numpy(),
            "segment": [s for s, k in zip(segments, known) if k],
            "vehicle_class": rows["vehicle_class"].to_numpy(),
            "gvwr_class": pd.array([c[0] for c in classes], dtype="Int64"),
            "vocation": [c[1] for c in classes],
            "powertrain": pd.Series(
                [p for p in powertrains if p is not None], dtype=object
            ),
            "metric": [m[0] for m in labels],
            "value": rows["value"].astype(float).to_numpy(),
            "gallon_equivalent": [m[1] for m in labels],
            "currency": [m[2] for m in labels],
            "currency_year": [m[3] for m in labels],
        }
    )


def atb_price_basis(atb: pd.DataFrame) -> tuple[str, int]:
    """
    Currency and year of the prices of `atb` (see `get_atb_vehicles`).

    Raises
    ------
    ValueError
        If `atb` has no prices, or prices in more than one currency or year.
    """
    basis = {
        (c, int(y))
        for c, y in zip(atb["currency"], atb["currency_year"])
        if isinstance(c, str)
    }
    if len(basis) != 1:
        raise ValueError(f"NREL ATB prices have {len(basis)} currency bases: {basis}")
    return next(iter(basis))


def ceud_road_use(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Average distance travelled per vehicle and energy intensity of the bus classes
    and motorcycles by province and year, from the CEUD tables 31 (bus distance), 32
    (motorcycle distance and intensity) and 28 to 30 (bus intensity)
    (`read_ceud_transportation`).

    Returns columns `region` (`CANOEProvince`), `transport_class`, `series`
    ("distance", km per vehicle and year, or "intensity", MJ per passenger-km), `year`
    and `value`.

    Raises
    ------
    ValueError
        If a series is missing.
    """
    C = TransportClass
    SERIES = {
        (31, "Average Distance Travelled per Year (km)|School Buses"): (
            C.SchoolBuses,
            "distance",
        ),
        (31, "Average Distance Travelled per Year (km)|Urban Transit"): (
            C.TransitBuses,
            "distance",
        ),
        (31, "Average Distance Travelled per Year (km)|Inter-City Buses"): (
            C.IntercityBuses,
            "distance",
        ),
        (
            32,
            "Motorcycle Explanatory Variables|Average Distance Travelled per Year (km)",
        ): (C.Motorcycles, "distance"),
        (28, "School Buses|Energy Intensity (MJ/Pkm)"): (C.SchoolBuses, "intensity"),
        (29, "Urban Transit|Energy Intensity (MJ/Pkm)"): (C.TransitBuses, "intensity"),
        (30, "Inter-City Buses|Energy Intensity (MJ/Pkm)"): (
            C.IntercityBuses,
            "intensity",
        ),
        (32, "Motorcycle|Energy Intensity (MJ/Pkm)"): (C.Motorcycles, "intensity"),
    }
    provincial = ceud.loc[~ceud["is_aggregate"]]
    keys = list(zip(provincial["table_id"], provincial["raw_series"]))
    rows = provincial.loc[[k in SERIES for k in keys]]
    missing = sorted(set(SERIES) - set(zip(rows["table_id"], rows["raw_series"])))
    if missing:
        raise ValueError(f"CEUD transportation: no distance or intensity in {missing}")
    labels = [SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])]
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [c for c, _ in labels],
            "series": [s for _, s in labels],
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def get_gcam_motorcycle_intensity(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Energy intensity of motorcycles over 250 cc in Canada, from the JGCRI GCAM
    transportation data (UCD, cached as `gcam_ucd_transport`), by technology and
    year (2005 to 2100, every five years).

    Returns columns `powertrain` (gasoline for GCAM's "Liquids", battery-electric for
    "BEV"), `year` and `value` (MJ per vehicle-km).

    Raises
    ------
    ValueError
        If a technology has no intensity or the unit is not MJ/vkm.
    """
    logger.debug("Loading cached GCAM UCD transportation data")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "gcam_ucd_transport"))
    rows = raw.loc[
        (raw["UCD_region"] == "Canada")
        & (raw["mode"] == "LDV_2W")
        & (raw["size.class"] == "Motorcycle (>250cc)")
        & (raw["variable"] == "intensity")
        & raw["value"].notna()
    ]
    if set(rows["UCD_technology"]) != {"Liquids", "BEV"} or set(rows["unit"]) != {
        "MJ/vkm"
    }:
        raise ValueError(
            f"GCAM motorcycle intensity: technologies {set(rows['UCD_technology'])}, "
            + f"units {set(rows['unit'])}"
        )
    powertrains = {"Liquids": Powertrain.Gasoline, "BEV": Powertrain.BatteryElectric}
    return pd.DataFrame(
        {
            "powertrain": pd.Series(
                [powertrains[t] for t in rows["UCD_technology"]], dtype=object
            ),
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].astype(float).to_numpy(),
        }
    )


def get_gcam_motorcycle_price(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Purchase price of a motorcycle over 250 cc in Canada, from the JGCRI GCAM
    transportation data (UCD "Capital costs (purchase)", cached as
    `gcam_ucd_transport`), by technology and year (2005 to 2100, every five years).
    GCAM's other capital costs (infrastructure, other) are not part of the price.

    Returns columns `powertrain` (gasoline for GCAM's "Liquids", battery-electric for
    "BEV"), `year`, `value` (per vehicle), `currency` and `currency_year` (USD of
    2005: GCAM labels the costs "2005$", its US dollars of 2005).

    Raises
    ------
    ValueError
        If the technologies are not "Liquids" and "BEV", or the unit is not 2005$/veh.
    """
    logger.debug("Loading cached GCAM UCD transportation data")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "gcam_ucd_transport"))
    rows = raw.loc[
        (raw["UCD_region"] == "Canada")
        & (raw["mode"] == "LDV_2W")
        & (raw["size.class"] == "Motorcycle (>250cc)")
        & (raw["variable"] == "Capital costs (purchase)")
        & raw["value"].notna()
    ]
    if set(rows["UCD_technology"]) != {"Liquids", "BEV"} or set(rows["unit"]) != {
        "2005$/veh"
    }:
        raise ValueError(
            f"GCAM motorcycle purchase price: technologies {set(rows['UCD_technology'])}, "
            + f"units {set(rows['unit'])}"
        )
    powertrains = {"Liquids": Powertrain.Gasoline, "BEV": Powertrain.BatteryElectric}
    return pd.DataFrame(
        {
            "powertrain": pd.Series(
                [powertrains[t] for t in rows["UCD_technology"]], dtype=object
            ),
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].astype(float).to_numpy(),
            "currency": "USD",
            "currency_year": 2005,
        }
    )


def get_gcam_motorcycle_maintenance(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Yearly maintenance cost of a motorcycle over 250 cc in Canada, from the JGCRI
    GCAM transportation data (UCD "Operating costs (maintenance)", cached as
    `gcam_ucd_transport`), by technology and year.

    Returns columns `powertrain` (gasoline for "Liquids", battery-electric for
    "BEV"), `year`, `value` (per vehicle and year), `currency` and `currency_year`
    (USD of 2005, see `get_gcam_motorcycle_price`).

    Raises
    ------
    ValueError
        If the technologies are not "Liquids" and "BEV", or the unit is not
        2005$/veh/yr.
    """
    logger.debug("Loading cached GCAM UCD transportation data")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "gcam_ucd_transport"))
    rows = raw.loc[
        (raw["UCD_region"] == "Canada")
        & (raw["mode"] == "LDV_2W")
        & (raw["size.class"] == "Motorcycle (>250cc)")
        & (raw["variable"] == "Operating costs (maintenance)")
        & raw["value"].notna()
    ]
    if set(rows["UCD_technology"]) != {"Liquids", "BEV"} or set(rows["unit"]) != {
        "2005$/veh/yr"
    }:
        raise ValueError(
            f"GCAM motorcycle maintenance: technologies {set(rows['UCD_technology'])}, "
            + f"units {set(rows['unit'])}"
        )
    powertrains = {"Liquids": Powertrain.Gasoline, "BEV": Powertrain.BatteryElectric}
    return pd.DataFrame(
        {
            "powertrain": pd.Series(
                [powertrains[t] for t in rows["UCD_technology"]], dtype=object
            ),
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].astype(float).to_numpy(),
            "currency": "USD",
            "currency_year": 2005,
        }
    )


def get_burnham_ldv_maintenance(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Light-duty repair and maintenance cost model of Burnham et al. (2021), as the
    NREL Transportation ATB 2024 inputs carry it (cached as
    `atb_transport_input_maintenance_ldv_*`): repair per mile = class multiplier ×
    powertrain multiplier × baseline repair cost of the vehicle's age × exp(price
    coefficient × retail price), plus a maintenance cost per mile of the powertrain.

    Returns (baseline repair by age, class multipliers, powertrain multipliers and
    maintenance):
    - columns `age`, `value` (USD per mile), `currency` and `currency_year`
    - columns `vehicle_class` (the ATB's light-duty size classes) and `multiplier`
    - columns `powertrain` (one row per powertrain of the model that Burnham's stands
      for: "Plug-in Hybrid" is the 35 and 50-mile ones, "Battery Electric" every
      range, "Hydrogen Fuel Cell" the 400-mile fuel cell), `multiplier`,
      `maintenance` (USD per mile), `currency` and `currency_year`

    Raises
    ------
    ValueError
        If a powertrain label is unknown, or the tables have different or several
        dollar years.
    """
    logger.debug("Loading cached ATB light-duty maintenance (Burnham)")
    prefix = "atb_transport_input_maintenance_ldv"
    baseline = pd.read_parquet(
        cached_dataset_path(cache_config, f"{prefix}_baseline_repair_cost")
    )
    classes = pd.read_parquet(
        cached_dataset_path(cache_config, f"{prefix}_class_multipliers")
    )
    multipliers = pd.read_parquet(
        cached_dataset_path(cache_config, f"{prefix}_powertrain_multipliers")
    )
    maintenance = pd.read_parquet(
        cached_dataset_path(cache_config, f"{prefix}_maintenance_cost")
    )
    years = set(baseline["dollar_year"]) | set(maintenance["dollar_year"])
    if len(years) != 1:
        raise ValueError(f"Burnham maintenance tables in dollar years {years}")
    year = int(next(iter(years)))
    P = Powertrain
    labels = {
        "Gasoline": [P.Gasoline],
        "Diesel": [P.Diesel],
        "Natural Gas": [P.CompressedNaturalGas],
        "Gasoline Hybrid": [P.GasolineHybrid],
        "Plug-in Hybrid": [P.GasolinePlugInHybrid35, P.GasolinePlugInHybrid50],
        "Battery Electric": [
            P.BatteryElectric150,
            P.BatteryElectric200,
            P.BatteryElectric300,
            P.BatteryElectric400,
        ],
        "Hydrogen Fuel Cell": [P.FuelCell400],
    }
    joined = multipliers.merge(maintenance, on="vehicle_powertrain")
    unknown = sorted(set(joined["vehicle_powertrain"]) - set(labels))
    if unknown or len(joined) != len(multipliers):
        raise ValueError(
            f"Burnham maintenance: unknown or unmatched powertrains {unknown}"
        )
    powertrains = pd.DataFrame(
        [
            (p, float(multiplier), float(cost))
            for label, multiplier, cost in zip(
                joined["vehicle_powertrain"],
                joined["powertrain_multiplier"],
                joined["maintenance_cost($/mi)"],
            )
            for p in labels[label]
        ],
        columns=["powertrain", "multiplier", "maintenance"],
    )
    return (
        pd.DataFrame(
            {
                "age": baseline["year_index"].astype(int).to_numpy(),
                "value": baseline["baseline_repair_cost($/mi)"]
                .astype(float)
                .to_numpy(),
                "currency": "USD",
                "currency_year": year,
            }
        ),
        pd.DataFrame(
            {
                "vehicle_class": classes["vehicle_class"].to_numpy(),
                "multiplier": classes["class_multiplier"].astype(float).to_numpy(),
            }
        ),
        powertrains.assign(currency="USD", currency_year=year),
    )


def get_bean_maintenance(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Medium and heavy-duty maintenance and repair cost model of the ANL BEAN tool
    (ESD-22/6, cached as `anl_bean_coefficients`): cost per mile = powertrain
    multiplier × (a × age + b), by vehicle class and powertrain.

    Returns columns `gvwr_class` and `vocation` (BEAN's classes in the terms of
    `atb_truck_class`: "BoxMedium 4" is class 4 "other", "BoxMedium 6" class 6
    "other", the drayage and regional day cabs class 8 "regional_haul", the long-haul
    sleeper class 8 "long_haul", "TransitHeavy 8" class 8 "transit"), `powertrain`
    (conventional as diesel, "ParHEV" the diesel hybrid, "SeriesPHEV" the diesel
    plug-in hybrid, "BEV", "FCEV", "FCHEV"; the integrated starter generator is not
    a powertrain of the model), `a`, `b`, `multiplier`, `currency` and
    `currency_year` (USD of 2020, as the previous module reviewed it from Islam et
    al. 2022; the workbook does not say).

    Raises
    ------
    ValueError
        If a class, powertrain or coefficient is unknown, or two BEAN classes that
        are one class here have different coefficients.
    """
    logger.debug("Loading cached ANL BEAN coefficients")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "anl_bean_coefficients"))
    classes = {
        "BoxMedium 4": (4, "other"),
        "BoxMedium 6": (6, "other"),
        "DrayageDayCab 8": (8, "regional_haul"),
        "RegionalDayCab 8": (8, "regional_haul"),
        "LonghaulSleeper 8": (8, "long_haul"),
        "TransitHeavy 8": (8, "transit"),
    }
    P = Powertrain
    powertrains = {
        "Conv": P.Diesel,
        "ParHEV": P.DieselHybrid,
        "SeriesPHEV": P.DieselPlugInHybrid,
        "BEV": P.BatteryElectric,
        "FCEV": P.FuelCell,
        "FCHEV": P.FuelCellHybrid,
    }
    coefficients = {
        "coefficient_a": "a",
        "coefficient_b": "b",
        "maintenance_powertrain_multiplier": "multiplier",
    }
    unknown = (
        set(raw["vehicle_class"]) - set(classes),
        set(raw["vehicle_powertrain"]) - set(powertrains) - {"ISG"},
        set(raw["coefficient_key"]) - set(coefficients),
    )
    if any(unknown):
        raise ValueError(
            f"ANL BEAN: unknown classes, powertrains, coefficients {unknown}"
        )
    rows = raw.loc[raw["vehicle_powertrain"] != "ISG"]
    rows = pd.DataFrame(
        {
            "gvwr_class": [classes[c][0] for c in rows["vehicle_class"]],
            "vocation": [classes[c][1] for c in rows["vehicle_class"]],
            "powertrain": [powertrains[p] for p in rows["vehicle_powertrain"]],
            "coefficient": [coefficients[k] for k in rows["coefficient_key"]],
            "value": rows["value"].astype(float).to_numpy(),
        }
    )
    keys = ["gvwr_class", "vocation", "powertrain", "coefficient"]
    if (rows.groupby(keys)["value"].nunique() > 1).any():
        raise ValueError("ANL BEAN: day cabs with different coefficients")
    table = rows.drop_duplicates(keys).pivot(
        index=["gvwr_class", "vocation", "powertrain"],
        columns="coefficient",
        values="value",
    )
    return table.reset_index().assign(currency="USD", currency_year=2020)


def get_regen_intercity_price(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Intercity bus purchase cost assumptions of EPRI US-REGEN v2025 (chart 3, cached
    as `epri_regen`) by REGEN technology and year (2020 to 2050). REGEN has one
    internal combustion price ("icev"), returned as diesel's.

    Returns columns `powertrain` (diesel for REGEN's "icev", natural gas "cngv",
    battery-electric "bev", fuel cell "hfcv"), `year`, `value` (per vehicle),
    `currency` and `currency_year` (USD of 2023: the chart says only "$"; 2023 is the
    dollar year REGEN v2025 states for its generation costs, as the previous module
    reviewed it).

    Raises
    ------
    ValueError
        If the chart has no intercity bus rows, the unit is not "$" or a technology
        key is unknown.
    """
    logger.debug("Loading cached EPRI US-REGEN charts")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "epri_regen"))
    rows = raw.loc[
        (raw["chart_id"] == "chart3")
        & (raw["measure_key"] == "bus_int")
        & raw["value"].notna()
    ]
    if rows.empty or set(rows["unit"]) != {"$"}:
        raise ValueError(
            f"REGEN chart 3 intercity bus: {len(rows)} rows, units {set(rows['unit'])}"
        )
    powertrains = {
        "icev": Powertrain.Diesel,
        "cngv": Powertrain.CompressedNaturalGas,
        "bev": Powertrain.BatteryElectric,
        "hfcv": Powertrain.FuelCell,
    }
    unknown = sorted(set(rows["technology_key"]) - set(powertrains))
    if unknown:
        raise ValueError(f"REGEN chart 3 intercity bus: unknown technologies {unknown}")
    return pd.DataFrame(
        {
            "powertrain": pd.Series(
                [powertrains[t] for t in rows["technology_key"]], dtype=object
            ),
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].astype(float).to_numpy(),
            "currency": "USD",
            "currency_year": 2023,
        }
    )


def get_regen_intercity_efficiency(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Intercity bus efficiency assumptions of EPRI US-REGEN v2025 (chart 4, cached as
    `epri_regen`) by REGEN technology and year.

    Returns columns `powertrain` (diesel for REGEN's "icev-dsl", gasoline "icev-mgs",
    natural gas "cngv", battery-electric "bev", fuel cell "hfcv"), `year` and `value`
    (miles per gallon of diesel equivalent).

    Raises
    ------
    ValueError
        If the chart has no intercity bus rows, the unit is not mpg-e or a technology
        key is unknown.
    """
    logger.debug("Loading cached EPRI US-REGEN charts")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "epri_regen"))
    rows = raw.loc[(raw["chart_id"] == "chart4") & (raw["measure_key"] == "bus_int")]
    if rows.empty or set(rows["unit"]) != {"mpg-e"}:
        raise ValueError(
            f"REGEN chart 4 intercity bus: {len(rows)} rows, units {set(rows['unit'])}"
        )
    powertrains = {
        "icev-dsl": Powertrain.Diesel,
        "icev-mgs": Powertrain.Gasoline,
        "cngv": Powertrain.CompressedNaturalGas,
        "bev": Powertrain.BatteryElectric,
        "hfcv": Powertrain.FuelCell,
    }
    unknown = sorted(set(rows["technology_key"]) - set(powertrains))
    if unknown:
        raise ValueError(f"REGEN chart 4 intercity bus: unknown technologies {unknown}")
    return pd.DataFrame(
        {
            "powertrain": pd.Series(
                [powertrains[t] for t in rows["technology_key"]], dtype=object
            ),
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].astype(float).to_numpy(),
        }
    )


def get_manual_offroad_efficiencies(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The previous module's reviewed table of off-road efficiency multipliers
    (`efficiency_multipliers.csv`, cached as `transport_manual_efficiency`; EPRI
    US-REGEN and GREET): the consumption of each fuel relative to the mode's
    incumbent (jet fuel, diesel, marine diesel oil) and the yearly efficiency
    improvement. Rows for technologies that don't exist (electric rail) are left out.

    The rail rows are labelled "relative energy intensity" but hold efficiency
    ratios (electric 4.17 is REGEN's consumption ratio 0.24, hydrogen 1.54 and 1.67
    are 0.65 and 0.6), while the marine rows are consumption ratios (liquefied gas
    1.36 uses more energy than marine diesel). The rail ones are inverted here so
    both are consumption ratios, as the previous module did.

    Returns two frames. The consumption ratios have columns `transport_class`,
    `powertrain`, `until_year` (the end year of the period the ratio is for, 2035 or
    2050; NaN for every year) and `consumption_ratio`. The improvement rates have
    `transport_class`, `powertrain` (None for the modes' other powertrains) and
    `rate` (annual).

    Raises
    ------
    ValueError
        If the table has a category, sub-category, parameter or period unknown here.
    """
    CLASSES = {
        "passenger_air": TransportClass.PassengerAir,
        "freight_air": TransportClass.FreightAir,
        "passenger_rail": TransportClass.PassengerRail,
        "freight_rail": TransportClass.FreightRail,
        "freight_marine": TransportClass.FreightMarine,
    }
    # None: no such technology (electric rail) / every other powertrain
    POWERTRAINS = {
        "lng": Powertrain.LiquefiedNaturalGas,
        "h2": Powertrain.Hydrogen,
        "hfo": Powertrain.HeavyFuelOil,
        "electric": None,
    }
    RATES = {"all": None, "remainder": None, **POWERTRAINS}
    END_YEARS = {"all": float("nan"), "through_2035": 2035.0, "through_2050": 2050.0}
    RATIOS = {
        "diesel_relative_energy_intensity": True,  # efficiency ratio: invert
        "mdo_relative_energy_intensity": False,
    }
    logger.debug("Loading cached manual off-road efficiency multipliers")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "transport_manual_efficiency")
    )
    ratios: list[tuple[TransportClass, Powertrain, float, float]] = []
    rates: list[tuple[TransportClass, Powertrain | None, float]] = []
    for row in raw.itertuples():
        if row.category not in CLASSES or row.period not in END_YEARS:
            raise ValueError(
                f"Manual efficiencies: unknown row {row.category} {row.period}"
            )
        transport_class = CLASSES[row.category]
        if row.parameter == "annual_improvement_rate":
            if row.sub_category not in RATES:
                raise ValueError(f"Manual efficiencies: unknown {row.sub_category}")
            rates.append((transport_class, RATES[row.sub_category], float(row.value)))
        elif row.parameter in RATIOS:
            if row.sub_category not in POWERTRAINS:
                raise ValueError(f"Manual efficiencies: unknown {row.sub_category}")
            powertrain = POWERTRAINS[row.sub_category]
            if powertrain is not None:
                value = float(row.value)
                ratios.append(
                    (
                        transport_class,
                        powertrain,
                        END_YEARS[row.period],
                        1 / value if RATIOS[row.parameter] else value,
                    )
                )
        else:
            raise ValueError(f"Manual efficiencies: unknown {row.parameter}")
    return (
        pd.DataFrame(
            ratios,
            columns=[
                "transport_class",
                "powertrain",
                "until_year",
                "consumption_ratio",
            ],
        ),
        pd.DataFrame(rates, columns=["transport_class", "powertrain", "rate"]),
    )


def get_manual_offroad_capital_costs(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The previous module's reviewed table of off-road capital costs
    (`cost_invest_multipliers.csv`, cached as `transport_manual_cost_invest`): the
    CIMS (Jaccard et al., 2025) cost of one aircraft, train or ship of the mode's
    incumbent fuel, the yearly service of one train or ship (CIMS; the aircraft's comes
    from the FAA, see `get_faa_aircraft_service`), and the cost of the other
    powertrains relative to the incumbent (EPRI US-REGEN; heavy fuel oil ships at
    parity with marine diesel ones, a reviewed manual choice).

    Returns two frames. The incumbents have columns `transport_class`, `powertrain`,
    `unit_cost`, `currency`, `currency_year` and `yearly_service` (thousand
    passenger-km or tonne-km a vehicle gives in a year; NaN for aircraft). The
    multipliers have `transport_class`, `powertrain`, `until_year` (the end year of the
    period the multiplier is for, 2035 or 2050; NaN for every year) and `multiplier`.

    Raises
    ------
    ValueError
        If the table has a category, sub-category, parameter, unit or period unknown
        here.
    """
    CLASSES = {
        "passenger_air": TransportClass.PassengerAir,
        "freight_air": TransportClass.FreightAir,
        "passenger_rail": TransportClass.PassengerRail,
        "freight_rail": TransportClass.FreightRail,
        "freight_marine": TransportClass.FreightMarine,
    }
    POWERTRAINS = {
        "jet_fuel": Powertrain.JetFuel,
        "diesel": Powertrain.Diesel,
        "mdo": Powertrain.MarineDieselOil,
        "hfo": Powertrain.HeavyFuelOil,
        "lng": Powertrain.LiquefiedNaturalGas,
        "h2": Powertrain.Hydrogen,
    }
    SERVICE_UNITS = {"k_pkm", "k_tkm"}
    MULTIPLIERS = {"diesel_relative_cost_invest", "mdo_relative_cost_invest"}
    END_YEARS = {"all": float("nan"), "through_2035": 2035.0, "through_2050": 2050.0}
    logger.debug("Loading cached manual off-road capital costs")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "transport_manual_cost_invest")
    )
    costs: dict[tuple[TransportClass, Powertrain], dict[str, object]] = {}
    multipliers: list[tuple[TransportClass, Powertrain, float, float]] = []
    for row in raw.itertuples():
        if (
            row.category not in CLASSES
            or row.sub_category not in POWERTRAINS
            or row.period not in END_YEARS
        ):
            raise ValueError(
                "Manual capital costs: unknown row "
                + f"{row.category} {row.sub_category} {row.period}"
            )
        key = (CLASSES[row.category], POWERTRAINS[row.sub_category])
        if row.parameter == "service_unit_capex":
            if row.unit not in ("CAD", "USD"):
                raise ValueError(f"Manual capital costs: unknown currency {row.unit}")
            costs.setdefault(key, {}).update(
                unit_cost=float(row.value),
                currency=str(row.unit),
                currency_year=int(row.currency_year),
            )
        elif row.parameter == "service_output":
            if row.unit not in SERVICE_UNITS:
                raise ValueError(
                    f"Manual capital costs: unknown service unit {row.unit}"
                )
            costs.setdefault(key, {})["yearly_service"] = float(row.value)
        elif row.parameter in MULTIPLIERS:
            multipliers.append((*key, END_YEARS[row.period], float(row.value)))
        else:
            raise ValueError(f"Manual capital costs: unknown {row.parameter}")
    incumbents = pd.DataFrame(
        [
            (
                c,
                p,
                v["unit_cost"],
                v["currency"],
                v["currency_year"],
                v.get("yearly_service", float("nan")),
            )
            for (c, p), v in costs.items()
        ],
        columns=[
            "transport_class",
            "powertrain",
            "unit_cost",
            "currency",
            "currency_year",
            "yearly_service",
        ],
    )
    return incumbents, pd.DataFrame(
        multipliers,
        columns=["transport_class", "powertrain", "until_year", "multiplier"],
    )


def get_manual_offroad_variable_ratios(
    cache_config: GoldConnectorConfig,
) -> pd.DataFrame:
    """
    The previous module's reviewed table of off-road operating to capital cost ratios
    (`cost_variable_multipliers.csv`, cached as `transport_manual_cost_variable`; Open
    Energy Outlook, DeCarolis et al.) of rail and marine, one per mode for every
    powertrain.

    Returns columns `transport_class` and `ratio` (yearly variable cost over
    investment cost).

    Raises
    ------
    ValueError
        If the table has a category, sub-category or parameter unknown here.
    """
    CLASSES = {
        "passenger_rail": TransportClass.PassengerRail,
        "freight_rail": TransportClass.FreightRail,
        "freight_marine": TransportClass.FreightMarine,
    }
    logger.debug("Loading cached manual off-road variable cost ratios")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "transport_manual_cost_variable")
    )
    unknown = raw.loc[
        ~raw["category"].isin(list(CLASSES))
        | (raw["sub_category"] != "all")
        | (raw["parameter"] != "variable_to_capex_ratio")
    ]
    if not unknown.empty:
        raise ValueError(f"Manual variable cost ratios: unknown rows\n{unknown}")
    return pd.DataFrame(
        {
            "transport_class": pd.Series(
                [CLASSES[c] for c in raw["category"]], dtype=object
            ),
            "ratio": raw["value"].astype(float).to_numpy(),
        }
    )


def get_faa_aircraft_service(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    FAA Economic Values for Investment and Regulatory Decisions (2024 report, US
    Part 121 carriers, year ending June 2023), "All Aircraft" averages of the
    passenger carriers (Tables 3-6, 3-7 and 4-7) and the all-cargo carriers (Tables
    3-9, 3-10 and 4-8).

    The cargo capacity is in US short tons, converted here to tonnes; the speed in
    miles per hour, converted to km/h. The FAA costs are in 2023 US dollars (Section 2
    of the report; the tables themselves don't say).

    Returns one row per class (passenger and freight aircraft) with columns
    `transport_class`, `speed` (km per block hour), `daily_hours` (block hours per
    aircraft-day), `capacity` (seats or tonnes), `load_factor` (fraction),
    `maintenance` (dollars per block hour), `currency` and `currency_year`.

    Raises
    ------
    ValueError
        If a metric is missing or repeated.
    """
    MILE = 1.609344  # km
    SHORT_TON = 0.90718474  # tonnes
    # operating group -> class, capacity unit in seats or tonnes
    GROUPS = {
        "passenger": (TransportClass.PassengerAir, 1.0),
        "cargo": (TransportClass.FreightAir, SHORT_TON),
    }
    logger.debug("Loading cached FAA aircraft economic values")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "faa_economic_values"))
    rows = []
    for group, (transport_class, tonnes) in GROUPS.items():
        mine = raw.loc[
            (raw["operating_group"] == group)
            & (raw["aircraft_category"] == "All Aircraft")
        ]
        values = {}
        for column in (
            "average_block_speed",
            "average_daily_utilization",
            f"{group}_capacity",
            f"{group}_load_factor",
            "maintenance",
        ):
            found = mine.loc[mine["column"] == column, "value"]
            if len(found) != 1:
                raise ValueError(f"FAA {group}: {len(found)} values of {column}")
            values[column] = float(found.iloc[0])
        rows.append(
            (
                transport_class,
                values["average_block_speed"] * MILE,
                values["average_daily_utilization"],
                values[f"{group}_capacity"] * tonnes,
                values[f"{group}_load_factor"] / 100,
                values["maintenance"],
                "USD",
                2023,
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "transport_class",
            "speed",
            "daily_hours",
            "capacity",
            "load_factor",
            "maintenance",
            "currency",
            "currency_year",
        ],
    )


def read_dunsky_report_cells(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Cells of the tables of Dunsky Energy & Climate (2024), Electric Vehicle Charging
    Infrastructure Needs in Canada (cached as `dunsky_report_cells`): columns
    `table_id`, `row`, `column`, `is_header`, `text` and `value` (the number in the
    text, NaN if none).
    """
    logger.debug("Loading cached Dunsky charging infrastructure report")
    return pd.read_parquet(cached_dataset_path(cache_config, "dunsky_report_cells"))


def dunsky_table(
    cells: pd.DataFrame, table_id: str
) -> tuple[pd.DataFrame, dict[int, int]]:
    """
    The body of a Dunsky table, one row per table row and one column per table column
    with the cells' `text`, and the year of each column whose header is a year.

    Raises
    ------
    ValueError
        If the table is not in the cells.
    """
    table = cells.loc[cells["table_id"] == table_id]
    if table.empty:
        raise ValueError(f"Dunsky table {table_id} not found")
    header = table.loc[table["is_header"]]
    years = {
        int(r.column): int(r.value)
        for r in header.itertuples()
        if pd.notna(r.value) and 2000 <= r.value <= 2100
    }
    body = table.loc[~table["is_header"]].pivot(
        index="row", columns="column", values="text"
    )
    return body, years


def dunsky_count(text: str) -> float:
    """A Dunsky port count; "-" is none.

    >>> dunsky_count("3,175"), dunsky_count("-")
    (3175.0, 0.0)
    """
    return 0.0 if text.strip() == "-" else float(text.replace(",", ""))


def dunsky_charger_ports(cells: pd.DataFrame) -> pd.DataFrame:
    """
    Ports of each charger type that Dunsky projects in Canada by year (2025 to
    2040):

    - light-duty (Table 6, base case with high access to home charging): L1 at home;
      L2 at home, community and workplace; DCFC community, corridor and rural, and
      taxis and ride-hailing. The private "L2 - work" row is left out: it repeats the
      public workplace ports, which the report counts in both totals.
    - medium and heavy-duty (Table 38, Policy Reference scenario): public and private
      overnight (50 kW), fast (350 kW) and ultra-fast (2 MW) ports.

    Returns columns `infrastructure`, `port`, `year` and `ports`, the ports of a type
    summed over its rows.

    Raises
    ------
    ValueError
        If a table has a port label unknown here, or the scenario is missing.
    """
    LDV = Infrastructure.LightDutyChargers
    MHDV = Infrastructure.MediumHeavyDutyChargers
    LDV_PORTS = {
        "L1 - home": "L1",
        "L2 - home": "L2",
        "L2 - community": "L2",
        "L2 - workplace": "L2",
        "DCFC - community": "DCFC",
        "DCFC - corridor + rural": "DCFC",
        "DCFC - taxis + rideshare": "DCFC",
    }
    LDV_IGNORED = {
        "L2 - work",
        "Total - DCFC",
        "Total - L2",
        "Total – Public ports",
        "Total Private",
    }
    MHDV_PORTS = {"Overnight": "overnight", "FC": "fast", "UFC": "ultrafast"}
    MHDV_IGNORED = {"Total", "Total Ports"}
    # table id, infrastructure, scenario, column of the port label, ports, ignored
    TABLES = [
        (
            "t6",
            LDV,
            "High access to home charging (base case)",
            1,
            LDV_PORTS,
            LDV_IGNORED,
        ),
        (
            "t38",
            MHDV,
            "Policy Reference (primary scenario)",
            2,
            MHDV_PORTS,
            MHDV_IGNORED,
        ),
    ]
    counts: dict[tuple[Infrastructure, str, int], float] = {}
    for table_id, infrastructure, scenario, label, ports, ignored in TABLES:
        body, years = dunsky_table(cells, table_id)
        rows = body.loc[body[0] == scenario]
        if rows.empty:
            raise ValueError(f"Dunsky {table_id}: no {scenario} rows")
        for _, row in rows.iterrows():
            if row[label] in ignored:
                continue
            if row[label] not in ports:
                raise ValueError(f"Dunsky {table_id}: unknown port {row[label]}")
            for column, year in years.items():
                key = (infrastructure, ports[row[label]], year)
                counts[key] = counts.get(key, 0.0) + dunsky_count(row[column])
    return pd.DataFrame(
        [(i, p, y, n) for (i, p, y), n in counts.items()],
        columns=["infrastructure", "port", "year", "ports"],
    )


def dunsky_port_powers(cells: pd.DataFrame) -> pd.DataFrame:
    """
    Power of a port of each charger type (kW), as the previous module took it:
    light-duty L1 at home and public L2 from Table 30 (average nameplate power by
    year, 2025 to 2050), DCFC from Table 12 (the average power its cost is for, 2025
    to 2040); medium and heavy-duty from Table 21 (one power for every year).

    Returns columns `infrastructure`, `port`, `year` (NaN for every year) and `power`.

    Raises
    ------
    ValueError
        If a table has a port label or a DCFC cell unknown here.
    """
    LDV = Infrastructure.LightDutyChargers
    MHDV = Infrastructure.MediumHeavyDutyChargers
    INSTALLED = {"Home - L1": "L1", "Public - L2": "L2"}
    INSTALLED_IGNORED = {
        "Public - DCFC",
        "Public - DCFC - commercial",
        "Workplace",
        "Home - L2",
    }
    MHDV_PORTS = {
        "Overnight": "overnight",
        "Fast Charge": "fast",
        "Ultra-Fast Charge": "ultrafast",
    }
    rows: list[tuple[Infrastructure, str, float, float]] = []
    body, years = dunsky_table(cells, "t430")  # Table 30
    for _, row in body.iterrows():
        if row[0] in INSTALLED_IGNORED:
            continue
        if row[0] not in INSTALLED:
            raise ValueError(f"Dunsky Table 30: unknown charging type {row[0]}")
        rows.extend(
            (LDV, INSTALLED[row[0]], year, float(row[c])) for c, year in years.items()
        )
    body, years = dunsky_table(cells, "t12")
    for column, year in years.items():
        rows.append(
            (
                LDV,
                "DCFC",
                year,
                dunsky_dcfc_cost(body.loc[body[0] == "DCFC", column].iloc[0])[1],
            )
        )
    body, _ = dunsky_table(cells, "t21")
    for _, row in body.iterrows():
        if row[0] not in MHDV_PORTS:
            raise ValueError(f"Dunsky Table 21: unknown port {row[0]}")
        rows.append((MHDV, MHDV_PORTS[row[0]], float("nan"), dunsky_count(row[1])))
    return pd.DataFrame(rows, columns=["infrastructure", "port", "year", "power"])


def dunsky_dcfc_cost(text: str) -> tuple[float, float]:
    """
    Cost (dollars) and power (kW) of a DCFC cell of Dunsky Table 12.

    >>> dunsky_dcfc_cost("$160,000 (125 kW average)")
    (160000.0, 125.0)

    Raises
    ------
    ValueError
        If the cell is not "$cost (power kW average)".
    """
    found = re.fullmatch(r"\$([\d,]+) \((\d+) kW average\)", text.strip())
    if found is None:
        raise ValueError(f"Dunsky Table 12: unknown DCFC cell {text}")
    return float(found[1].replace(",", "")), float(found[2])


def dunsky_port_costs(cells: pd.DataFrame) -> pd.DataFrame:
    """
    Installation and equipment cost of a port of each charger type by year (2025 to
    2040, CAD 2022): light-duty L2 and DCFC (Table 12; the L1 is not in the report,
    see `get_manual_infrastructure_costs`), medium and heavy-duty (Table 21).

    Returns columns `infrastructure`, `port`, `year`, `cost`, `currency` and
    `currency_year`.

    Raises
    ------
    ValueError
        If a table has a port label unknown here.
    """
    LDV = Infrastructure.LightDutyChargers
    MHDV = Infrastructure.MediumHeavyDutyChargers
    MHDV_PORTS = {
        "Overnight": "overnight",
        "Fast Charge": "fast",
        "Ultra-Fast Charge": "ultrafast",
    }
    rows: list[tuple[Infrastructure, str, int, float]] = []
    body, years = dunsky_table(cells, "t12")
    for _, row in body.iterrows():
        if row[0] not in ("L2", "DCFC"):
            raise ValueError(f"Dunsky Table 12: unknown port {row[0]}")
        for column, year in years.items():
            cost = (
                dunsky_dcfc_cost(row[column])[0]
                if row[0] == "DCFC"
                else float(row[column].replace("$", "").replace(",", ""))
            )
            rows.append((LDV, row[0], year, cost))
    body, years = dunsky_table(cells, "t21")
    for _, row in body.iterrows():
        if row[0] not in MHDV_PORTS:
            raise ValueError(f"Dunsky Table 21: unknown port {row[0]}")
        for column, year in years.items():
            rows.append(
                (
                    MHDV,
                    MHDV_PORTS[row[0]],
                    year,
                    float(row[column].replace("$", "").replace(",", "")),
                )
            )
    return pd.DataFrame(
        rows, columns=["infrastructure", "port", "year", "cost"]
    ).assign(currency="CAD", currency_year=2022)


def get_manual_infrastructure_costs(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """
    Costs of the previous module's reviewed table of charger and H2 station parameters
    (`charger_parameters.csv`, cached as `transport_manual_chargers`): the cost of a
    home L1 charger port (NREL, Lommele et al.; USD 2021), the fixed cost of the
    chargers as a share of their capital cost (Open Energy Outlook, after Borlaug et
    al. 2021), and the capital and fixed cost of the H2 stations per PJ a year (Open
    Energy Outlook 2022 from IEA The Future of Hydrogen 2019; USD 2018). Its
    utilisations, efficiencies and existing port shares are not costs and are left out.

    Returns the port costs (columns as `dunsky_port_costs`, year NaN for every year),
    the station costs (columns `infrastructure`, `investment` and `fixed`, M$ per PJ a
    year, `currency`, `currency_year`) and the fixed to capital cost ratio.

    Raises
    ------
    ValueError
        If the table has a row unknown here, or misses a cost.
    """
    STATIONS = {
        "ldv": Infrastructure.LightDutyH2Stations,
        "mhdv": Infrastructure.MediumHeavyDutyH2Stations,
    }
    # not costs: utilisations are options (`[chargers]`), the others are read by
    # `get_manual_charger_parameters`
    IGNORED = {
        "max_annual_utilization",
        "existing_private_L1_share",
        "existing_private_L2_share",
        "efficiency",
    }
    logger.debug("Loading cached manual charger and H2 station costs")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "transport_manual_chargers")
    )
    ports = []
    stations: dict[Infrastructure, dict[str, object]] = {}
    ratios = []
    for row in raw.itertuples():
        if row.parameter in IGNORED:
            continue
        if (row.category, row.sub_category, row.parameter) == (
            "charger",
            "ldv",
            "L1_capex",
        ):
            ports.append(
                (
                    Infrastructure.LightDutyChargers,
                    "L1",
                    float("nan"),
                    float(row.value),
                    str(row.unit),
                    int(row.currency_year),
                )
            )
        elif (row.category, row.sub_category, row.parameter) == (
            "charger",
            "all",
            "fixed_to_capex_ratio",
        ):
            ratios.append(float(row.value))
        elif (
            row.category == "h2_refuel"
            and row.sub_category in STATIONS
            and row.parameter
            in (
                "capex_per_PJ_year",
                "fixed_cost_per_PJ_year",
            )
        ):
            if row.unit not in ("M CAD", "M USD"):
                raise ValueError(f"Manual H2 station costs: unknown unit {row.unit}")
            station = stations.setdefault(STATIONS[row.sub_category], {})
            station[
                "investment" if row.parameter == "capex_per_PJ_year" else "fixed"
            ] = float(row.value)
            station["currency"] = row.unit.split()[1]
            station["currency_year"] = int(row.currency_year)
        else:
            raise ValueError(
                f"Manual chargers: unknown row {row.category} {row.sub_category} {row.parameter}"
            )
    if len(ports) != 1 or len(ratios) != 1 or set(stations) != set(STATIONS.values()):
        raise ValueError(
            "Manual chargers: missing L1 cost, fixed cost ratio or station costs"
        )
    return (
        pd.DataFrame(
            ports,
            columns=[
                "infrastructure",
                "port",
                "year",
                "cost",
                "currency",
                "currency_year",
            ],
        ),
        pd.DataFrame(
            [
                (i, s["investment"], s["fixed"], s["currency"], s["currency_year"])
                for i, s in stations.items()
            ],
            columns=[
                "infrastructure",
                "investment",
                "fixed",
                "currency",
                "currency_year",
            ],
        ),
        ratios[0],
    )


def get_manual_charger_parameters(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Efficiencies and existing home port shares of the previous module's reviewed
    table of charger and H2 station parameters (`transport_manual_chargers`, see
    `get_manual_infrastructure_costs`): light-duty chargers 0.95 and medium/heavy-duty
    0.8 (ICCT EV and HDV CHARGE v1.2), H2 stations 0.995 (IEA The Future of Hydrogen
    2019, distribution), and the shares of L1 and L2 among existing home chargers
    (Pollution Probe & Mobility Futures Lab survey of EV owners).

    Returns the efficiencies (columns `infrastructure`, `efficiency`, all four) and
    the home port shares by port type ("L1", "L2").

    Raises
    ------
    ValueError
        If the table has a row unknown here, or misses one of these.
    """
    EFFICIENCIES = {
        ("charger", "ldv"): [Infrastructure.LightDutyChargers],
        ("charger", "mhdv"): [Infrastructure.MediumHeavyDutyChargers],
        ("h2_refuel", "all"): [
            Infrastructure.LightDutyH2Stations,
            Infrastructure.MediumHeavyDutyH2Stations,
        ],
    }
    SHARES = {"existing_private_L1_share": "L1", "existing_private_L2_share": "L2"}
    # utilisations are options (`[chargers]`); costs are read by
    # `get_manual_infrastructure_costs`
    IGNORED = {
        "max_annual_utilization",
        "L1_capex",
        "fixed_to_capex_ratio",
        "capex_per_PJ_year",
        "fixed_cost_per_PJ_year",
    }
    logger.debug("Loading cached manual charger parameters")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "transport_manual_chargers")
    )
    efficiencies = []
    shares = {}
    for row in raw.itertuples():
        if row.parameter in IGNORED:
            continue
        if (
            row.parameter == "efficiency"
            and (row.category, row.sub_category) in EFFICIENCIES
        ):
            efficiencies.extend(
                (i, float(row.value))
                for i in EFFICIENCIES[(row.category, row.sub_category)]
            )
        elif row.parameter in SHARES and (row.category, row.sub_category) == (
            "charger",
            "ldv",
        ):
            shares[SHARES[row.parameter]] = float(row.value)
        else:
            raise ValueError(
                f"Manual chargers: unknown row {row.category} {row.sub_category} {row.parameter}"
            )
    if len(efficiencies) != len(Infrastructure) or set(shares) != set(SHARES.values()):
        raise ValueError("Manual chargers: missing efficiencies or home port shares")
    return pd.DataFrame(efficiencies, columns=["infrastructure", "efficiency"]), shares


def get_afdc_public_ports(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Public charging ports open on 2025-12-31 by province, from the NREL Alternative
    Fuels Data Center station locator (cached as `afdc_stations_public_2025_12_31`;
    the light-duty public chargers, as the newer previous-module revision took them
    instead of the Transport Canada dashboard). The territories are not modelled
    and are left out.

    Returns columns `region`, `port` ("L1", "L2", "DCFC") and `ports`.

    Raises
    ------
    ValueError
        If a station is not public, open and electric, or a region is unknown.
    """
    TERRITORIES = {"YT", "NT", "NU"}
    PORTS = {"level_1_ports": "L1", "level_2_ports": "L2", "dc_fast_ports": "DCFC"}
    logger.debug("Loading cached NREL AFDC public charging stations")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "afdc_stations_public_2025_12_31")
    )
    if (
        set(raw["access_code"]) != {"public"}
        or set(raw["status_code"]) != {"E"}
        or set(raw["fuel_type_code"]) != {"ELEC"}
    ):
        raise ValueError("AFDC public stations: not all public, open and electric")
    stations = raw.loc[~raw["region_code"].isin(list(TERRITORIES))]
    regions = [
        CANOEProvince(code) for code in stations["region_code"]
    ]  # raises if unknown
    counts = stations[list(PORTS)].fillna(0).astype(float).groupby(regions).sum()
    return (
        counts.rename(columns=PORTS)
        .rename_axis("region")
        .reset_index()
        .melt(id_vars="region", var_name="port", value_name="ports")
    )


def get_ramp_charging_load(
    cache_config: GoldConnectorConfig, survey: str
) -> pd.DataFrame:
    """
    Charging load of a fleet of light-duty BEVs simulated with RAMP-mobility for
    Ontario with 2018 weather (revision ontario-2018-corrected-soc-weather-v1),
    whose trips come from a travel survey: "nhts" (US NHTS 2022, cached as
    `ramp_profiles_nhts2022`) or "tts" (Ontario GGH Transportation Tomorrow Survey
    2016, `ramp_profiles_tts2016`). Uncontrolled charging: vehicles charge when they
    park (the day and night strategies, smart charging, are not used).

    The minutes (kW, UTC) are averaged by hour in Eastern Standard Time (UTC-5, no
    daylight saving, as the other sectors' hourly data), over the 8760 hours of 2018.

    Returns columns `hour` (0 to 8759) and `load` (kW).

    Raises
    ------
    ValueError
        If the survey is unknown, or the load misses an hour of 2018.
    """
    DATASETS = {"nhts": "ramp_profiles_nhts2022", "tts": "ramp_profiles_tts2016"}
    if survey not in DATASETS:
        raise ValueError(f"RAMP: unknown survey {survey}")
    logger.debug(f"Loading cached RAMP charging profile ({survey})")
    raw = pd.read_parquet(cached_dataset_path(cache_config, DATASETS[survey]))
    est = timezone(timedelta(hours=-5), "EST")
    local = raw["timestamp_utc"].dt.tz_convert(est)
    in_year = raw.assign(hour=local.dt.floor("h")).loc[
        (local.dt.year == 2018).to_numpy()
    ]
    hourly = in_year.groupby("hour")["charging_kw_uncontrolled"].mean()
    if len(hourly) != 8760 or hourly.isna().any():
        raise ValueError(f"RAMP {survey}: not every hour of 2018 has a load")
    return pd.DataFrame({"hour": range(8760), "load": hourly.to_numpy()})


def get_greet_vehicle_cycle(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Vehicle-cycle emissions of building a vehicle (materials, assembly, batteries; no
    end-of-life credits), ANL R&D GREET 2025 Rev.1 solved for 2025 (cached as
    `greet_vehicle_cycle_gases`): light-duty cars, SUVs and pickups by material
    (conventional, lightweight) and medium/heavy trucks (Class 6 pick-up and delivery,
    Class 8 day-cab and sleeper-cab), for each GREET powertrain (icev, hev, phev, bev,
    fcev) and electric range (miles; 0 for those without one).

    The cache solved GREET once per range combination, so a case repeats in several
    runs; the repeats are kept once (and must agree).

    Returns columns `family` ("ldv", "mhdv"), `vehicle_class`, `powertrain`,
    `materials` ("conventional", "lightweight"; "none" for trucks), `range_miles`,
    `emission` (`CANOEEmission`) and `value` (grams per vehicle).

    Raises
    ------
    ValueError
        If a gas or unit is unknown here, or repeats of a case differ.
    """
    GASES = {
        "CO2": CANOEEmission.CO2,
        "CH4": CANOEEmission.CH4,
        "N2O": CANOEEmission.N2O,
    }
    logger.debug("Loading cached GREET vehicle-cycle emissions")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "greet_vehicle_cycle_gases")
    )
    if set(raw["source_units"]) != {"g/vehicle-lifetime"} or not set(
        raw["gas_label"]
    ) <= set(GASES):
        raise ValueError(
            f"GREET: unknown units {set(raw['source_units'])} or gases {set(raw['gas_label'])}"
        )
    key = [
        "family",
        "vehicle_class",
        "powertrain",
        "materials",
        "range_miles",
        "gas_label",
    ]
    spread = raw.groupby(key)["source_value"].agg(["min", "max"])
    if not (spread["max"] - spread["min"] <= 1e-9 * spread["max"].abs()).all():
        raise ValueError("GREET: repeats of a case differ")
    cases = raw.drop_duplicates(key)
    return pd.DataFrame(
        {
            "family": cases["family"].to_numpy(),
            "vehicle_class": cases["vehicle_class"].to_numpy(),
            "powertrain": cases["powertrain"].to_numpy(),
            "materials": cases["materials"].to_numpy(),
            "range_miles": cases["range_miles"].astype(int).to_numpy(),
            "emission": pd.Series([GASES[g] for g in cases["gas_label"]], dtype=object),
            "value": cases["source_value"].astype(float).to_numpy(),
        }
    )


def ceud_truck_use(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Average distance travelled per vehicle and on-road fuel consumption of medium and
    heavy trucks by province and year, from CEUD table 37 (`read_ceud_transportation`).

    Returns columns `region` (`CANOEProvince`), `transport_class`, `series`
    ("distance", km per vehicle and year; "diesel" or "gasoline", litres of that fuel
    per 100 km, average of the fleet), `year` and `value`. Heavy trucks have no
    gasoline series.

    Raises
    ------
    ValueError
        If a series is missing.
    """
    C = TransportClass
    CONSUMPTION = "On-Road Average Fuel Consumption (L/100 km)"
    DISTANCE = "Average Distance Travelled per Year (km)"
    SERIES = {
        (37, f"{DISTANCE}|Medium Trucks"): (C.MediumTrucks, "distance"),
        (37, f"{DISTANCE}|Heavy Trucks"): (C.HeavyTrucks, "distance"),
        (37, f"Medium Truck {CONSUMPTION}|Diesel Fuel Oil"): (C.MediumTrucks, "diesel"),
        (37, f"Medium Truck {CONSUMPTION}|Motor Gasoline"): (
            C.MediumTrucks,
            "gasoline",
        ),
        (37, f"Heavy Truck {CONSUMPTION}|Diesel Fuel Oil"): (C.HeavyTrucks, "diesel"),
    }
    provincial = ceud.loc[~ceud["is_aggregate"]]
    keys = list(zip(provincial["table_id"], provincial["raw_series"]))
    rows = provincial.loc[[k in SERIES for k in keys]]
    missing = sorted(set(SERIES) - set(zip(rows["table_id"], rows["raw_series"])))
    if missing:
        raise ValueError(f"CEUD transportation: no truck series in {missing}")
    labels = [SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])]
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [c for c, _ in labels],
            "series": [s for _, s in labels],
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def get_mto_gvwr_counts(
    cache_config: GoldConnectorConfig, report_year: int
) -> pd.Series:
    """
    Ontario commercial vehicles by gross vehicle weight rating, MTO vehicle
    population Report 4 of `report_year` (cached as `ontario_mto_report_4`): the fit
    and active registrations of each weight band, grouped into the EPA GVWR classes by
    the band's upper weight in lb (8,500 to 10,000 class 2b, to 14,000 class 3, to
    16,000 class 4, to 19,500 class 5, to 26,000 class 6, to 33,000 class 7; lighter
    and heavier vehicles are left out). Class 2b is returned as 2, the NREL ATB's
    class for it.

    Returns the counts of classes 2 to 7 (medium duty) indexed by class number.

    Raises
    ------
    ValueError
        If the cache has no report of `report_year`, or a class has no vehicles.
    """
    logger.debug(f"Loading cached MTO Report 4 ({report_year})")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "ontario_mto_report_4"))
    rows = raw.loc[
        (raw["report_year"] == report_year) & (raw["WEIGHT_CLASS"] == "COMMERCIAL")
    ].dropna(subset=["KG_TO", "FIT_ACTIVE"])
    if rows.empty:
        raise ValueError(f"No MTO Report 4 of {report_year} in the cache")
    pound = 2.20462262
    upper_lb = rows["KG_TO"].astype(float) * pound
    classes = pd.cut(
        upper_lb,
        [8500, 10000, 14000, 16000, 19500, 26000, 33000],
        labels=[2, 3, 4, 5, 6, 7],
    )
    medium = rows["FIT_ACTIVE"].astype(float).groupby(classes, observed=False).sum()
    medium.index = medium.index.astype(int)
    if (medium <= 0).any():
        raise ValueError(f"MTO Report 4 of {report_year}: no vehicles in a GVWR class")
    return medium


def get_freight_trucking(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    For-hire truck shipments, StatCan Table 23-10-0142-01 (cached as
    `statcan_23100142`, 2011-2017): one row per year, origin, destination and
    commodity group with the shipments, weight (kg), distance (km, summed over the
    shipments) and tonne-km. Rows with a missing or suppressed measure are left
    out.

    Returns columns `origin` and `destination` (`CANOEProvince`; None for the
    territories), `year`, `commodity`, `shipments`, `weight`, `distance` and
    `tonne_km`.
    """
    logger.debug("Loading cached StatCan for-hire truck shipments")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "statcan_23100142"))
    trucks = raw.loc[raw["mode_of_transportation"] == "Truck (for-hire)"]
    names = {
        "Shipments": "shipments",
        "Weight": "weight",
        "Distance": "distance",
        "Tonne-kilometres": "tonne_km",
    }
    trucks = trucks.loc[trucks["characteristics"].isin(names)]
    wide = (
        trucks.pivot(
            index=[
                "reference_period",
                "geography_origin_of_shipments",
                "geography_destination_of_shipments",
                "origin_region_code",
                "destination_region_code",
                "commodity_group",
            ],
            columns="characteristics",
            values="scaled_value",
        )
        .rename(columns=names)
        .dropna()
        .reset_index()
    )
    provinces = {p.short() for p in CANOEProvince}

    def province(code: str) -> CANOEProvince | None:
        return CANOEProvince(code) if code in provinces else None

    return pd.DataFrame(
        {
            "origin": [province(c) for c in wide["origin_region_code"]],
            "destination": [province(c) for c in wide["destination_region_code"]],
            "year": wide["reference_period"].astype(int).to_numpy(),
            "commodity": wide["commodity_group"].to_numpy(),
            **{name: wide[name].to_numpy() for name in names.values()},
        }
    )


def ceud_ldv_distance(ceud: pd.DataFrame) -> pd.DataFrame:
    """
    Average distance travelled per vehicle and year (km) of cars and passenger and
    freight light trucks by province, from CEUD tables 21 and 37
    (`read_ceud_transportation`).

    Returns columns `region` (`CANOEProvince`), `transport_class`, `series`
    ("distance"), `year` and `value`.

    Raises
    ------
    ValueError
        If a series is missing.
    """
    C = TransportClass
    LABEL = "Average Distance Travelled per Year (km)"
    SERIES = {
        (21, f"{LABEL}|Cars"): C.Cars,
        (37, f"{LABEL}|Passenger Light Trucks"): C.PassengerLightTrucks,
        (37, f"{LABEL}|Freight Light Trucks"): C.FreightLightTrucks,
    }
    provincial = ceud.loc[~ceud["is_aggregate"]]
    keys = list(zip(provincial["table_id"], provincial["raw_series"]))
    rows = provincial.loc[[k in SERIES for k in keys]]
    missing = sorted(set(SERIES) - set(zip(rows["table_id"], rows["raw_series"])))
    if missing:
        raise ValueError(f"CEUD transportation: no light-duty distance in {missing}")
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [
                SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])
            ],
            "series": "distance",
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def nrcan_fuel(code: str) -> str:
    """
    The fuel of an NRCan fuel consumption rating's "Fuel type" code: "gasoline" for
    "X" (regular) and "Z" (premium), "diesel" for "D", "ethanol" for "E" (E85) and
    "natural_gas" for "N".

    >>> nrcan_fuel("Z")
    'gasoline'

    Raises
    ------
    ValueError
        If the code is not one of them.
    """
    fuels = {
        "X": "gasoline",
        "Z": "gasoline",
        "D": "diesel",
        "E": "ethanol",
        "N": "natural_gas",
    }
    if code not in fuels:
        raise ValueError(f"Unknown NRCan fuel type {code!r}")
    return fuels[code]


def nrcan_vehicle_classes(classes: pd.Series) -> pd.Series:
    """
    `classes` (NRCan "Vehicle class" labels), checked against the classes of the NRCan
    ratings, so that a renamed or new class is an error rather than a class without a
    fleet weight (see `get_ldv_class_weights`) that silently counts for nothing.
    "Special purpose vehicle" has no weight on purpose; "Sport utility vehicle" is the
    unsplit class of the model years before 2013 (see `get_ldv_class_weights`).

    Raises
    ------
    ValueError
        If a class is not one of them.
    """
    known = {
        "Compact",
        "Full-size",
        "Mid-size",
        "Minicompact",
        "Minivan",
        "Pickup truck: Small",
        "Pickup truck: Standard",
        "Special purpose vehicle",
        "Sport utility vehicle",
        "Sport utility vehicle: Small",
        "Sport utility vehicle: Standard",
        "Station wagon: Mid-size",
        "Station wagon: Small",
        "Subcompact",
        "Two-seater",
        "Van: Cargo",
        "Van: Passenger",
    }
    unknown = sorted(set(classes) - known)
    if unknown:
        raise ValueError(f"Unknown NRCan vehicle classes {unknown}")
    return classes


def nrcan_unsplit_suv_check(ratings: pd.DataFrame) -> None:
    """
    Raise if a model year of `ratings` (columns `year` and `vehicle_class`) has both
    the unsplit "Sport utility vehicle" class and the split small one: the unsplit
    class takes the weight of both split ones, so it would count twice.
    """
    years = ratings.groupby("year")["vehicle_class"].agg(set)
    both = [
        int(year)
        for year, names in years.items()
        if {"Sport utility vehicle", "Sport utility vehicle: Small"} <= names
    ]
    if both:
        raise ValueError(f"NRCan ratings with unsplit and split SUV classes in {both}")


def get_nrcan_conventional_ratings(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Natural Resources Canada fuel consumption ratings of conventional light-duty
    vehicles, model years 1995 to 2026 (cached as `nrcan_fcr_fuel_consumption_*`; the
    electric and plug-in ones are separate datasets).

    Returns columns `year`, `make`, `model`, `vehicle_class` (NRCan's, e.g. "Mid-size",
    "Sport utility vehicle: Small"; see `nrcan_vehicle_classes`), `fuel` (see
    `nrcan_fuel`), `hybrid_in_name` (the model name says it is a hybrid: "Hybrid",
    "MHEV" or "eTorque") and `consumption` (combined, L per 100 km).

    Raises
    ------
    ValueError
        If a fuel type or vehicle class is unknown, or a year has the unsplit and the
        split SUV classes.
    """
    logger.debug("Loading cached NRCan fuel consumption ratings")
    names = [
        "nrcan_fcr_fuel_consumption_1995_2014",
        "nrcan_fcr_fuel_consumption_2015_2024",
        "nrcan_fcr_fuel_consumption_2025",
        "nrcan_fcr_fuel_consumption_2026",
    ]
    raw = pd.concat(
        [pd.read_parquet(cached_dataset_path(cache_config, name)) for name in names]
    )
    ratings = pd.DataFrame(
        {
            "year": raw["Model year"].astype(int).to_numpy(),
            "make": raw["Make"].to_numpy(),
            "model": raw["Model"].to_numpy(),
            "vehicle_class": nrcan_vehicle_classes(raw["Vehicle class"]).to_numpy(),
            "fuel": [nrcan_fuel(c) for c in raw["Fuel type"]],
            "hybrid_in_name": raw["Model"]
            .str.contains(r"(?i)\b(?:hybrid|MHEV|eTorque)\b", na=False)
            .to_numpy(dtype=bool),
            "consumption": raw["Combined (L/100 km)"].astype(float).to_numpy(),
        }
    )
    nrcan_unsplit_suv_check(ratings)
    return ratings


def epa_propulsion(atv_type: str | None) -> str:
    """
    The propulsion of an EPA fueleconomy.gov vehicle's `atvType`: "conventional" for
    none, "hybrid", "plug_in_hybrid", "battery_electric" ("EV"), "flex_fuel" ("FFV"),
    "bifuel" (CNG or LPG), "diesel", "natural_gas" ("CNG") or "fuel_cell" ("FCV",
    "eFCV").

    >>> epa_propulsion(None), epa_propulsion("Plug-in Hybrid")
    ('conventional', 'plug_in_hybrid')

    Raises
    ------
    ValueError
        If the type is not one of them.
    """
    if atv_type is None or pd.isna(atv_type):
        return "conventional"
    types = {
        "Hybrid": "hybrid",
        "Plug-in Hybrid": "plug_in_hybrid",
        "EV": "battery_electric",
        "FFV": "flex_fuel",
        "Bifuel (CNG)": "bifuel",
        "Bifuel (LPG)": "bifuel",
        "Diesel": "diesel",
        "CNG": "natural_gas",
        "FCV": "fuel_cell",
        "eFCV": "fuel_cell",
    }
    if atv_type not in types:
        raise ValueError(f"Unknown EPA vehicle type {atv_type!r}")
    return types[atv_type]


def get_epa_propulsion(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    US EPA fueleconomy.gov vehicle list (cached as `fueleconomy_vehicles`): the
    propulsion of each model year, make and model on the US market, gasoline vehicles
    only (regular, midgrade or premium as the primary fuel).

    Returns columns `year`, `make`, `model` and `propulsion` (see `epa_propulsion`).

    Raises
    ------
    ValueError
        If a vehicle type is unknown, or the list has no gasoline vehicle (a renamed
        fuel).
    """
    logger.debug("Loading cached EPA fueleconomy.gov vehicles")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "fueleconomy_vehicles"))
    raw = raw.loc[
        raw["fuelType1"].isin(
            ["Regular Gasoline", "Premium Gasoline", "Midgrade Gasoline"]
        )
    ]
    if raw.empty:
        raise ValueError("EPA fueleconomy.gov vehicles: no gasoline vehicle")
    return pd.DataFrame(
        {
            "year": raw["year"].astype(int).to_numpy(),
            "make": raw["make"].to_numpy(),
            "model": raw["model"].to_numpy(),
            "propulsion": [epa_propulsion(t) for t in raw["atvType"]],
        }
    )


def get_ldv_class_weights() -> pd.DataFrame:
    """
    Registered light-duty vehicles in Ontario by size class (MTO vehicle population
    2025, Report A grouped by make and model into the classes of the NRCan ratings and
    of the NREL ATB; baked in `data/ldv_class_weights.csv`, since the grouping needs a
    reviewed make and model crosswalk that stays outside the module).

    Returns columns `basis` ("nrcan" or "atb": the class naming), `ceud_class` ("Car"
    or "Light Truck"), `vehicle_class` and `fit_active_stock`. The NRCan ratings
    before model year 2013 have a single "Sport utility vehicle" class: it is added
    with the stock of the small and standard ones together (the split and unsplit
    classes are never rated in the same year, see `nrcan_unsplit_suv_check`).
    """
    resource = files("canoe.transportation").joinpath("data/ldv_class_weights.csv")
    with resource.open("r", encoding="utf-8") as handle:
        weights = pd.read_csv(handle)
    suvs = weights.loc[
        (weights["basis"] == "nrcan")
        & weights["vehicle_class"].isin(
            ["Sport utility vehicle: Small", "Sport utility vehicle: Standard"]
        )
    ]
    unsplit = (
        suvs.groupby(["basis", "ceud_class"], as_index=False)["fit_active_stock"]
        .sum()
        .assign(vehicle_class="Sport utility vehicle")
    )
    return pd.concat([weights, unsplit[weights.columns]], ignore_index=True)


def get_nrcan_bev_ratings(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Natural Resources Canada fuel consumption ratings of battery-electric
    light-duty vehicles, model years 2012 to 2026 (cached as
    `nrcan_fcr_battery_electric_2012_2026`).

    Returns columns `year`, `make`, `model`, `vehicle_class` (see
    `nrcan_vehicle_classes`), `consumption` (combined, kWh per 100 km) and `range` (km).

    Raises
    ------
    ValueError
        If a vehicle class is unknown.
    """
    logger.debug("Loading cached NRCan battery-electric ratings")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "nrcan_fcr_battery_electric_2012_2026")
    )
    return pd.DataFrame(
        {
            "year": raw["Model year"].astype(int).to_numpy(),
            "make": raw["Make"].to_numpy(),
            "model": raw["Model"].to_numpy(),
            "vehicle_class": nrcan_vehicle_classes(raw["Vehicle class"]).to_numpy(),
            "consumption": raw["Combined (kWh/100 km)"].astype(float).to_numpy(),
            "range": raw["Range (km)"].astype(float).to_numpy(),
        }
    )


def get_omega_sales(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    US EPA OMEGA baseline fleet of model year 2022 (cached as `epa_omega_baseline`):
    the battery-electric and plug-in hybrid light-duty vehicles sold, by electric
    range.

    Returns columns `market` ("Car" or "Light Truck"), `family` ("BEV" or "PHEV"),
    `range_mi` (on-road charge-depleting range, miles) and `sales`.

    Raises
    ------
    ValueError
        If a regulatory class is not "car" or "truck", or the fleet has no
        battery-electric or no plug-in hybrid vehicle (a renamed powertrain type).
    """
    logger.debug("Loading cached EPA OMEGA baseline fleet")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "epa_omega_baseline"))
    families = {"BEV": "BEV", "PHEV": "PHEV"}
    markets = {"car": "Car", "truck": "Light Truck"}
    raw = raw.loc[raw["powertrain_type"].isin(list(families))]
    missing = sorted(set(families) - set(raw["powertrain_type"]))
    unknown = sorted(set(raw["reg_class_id"]) - set(markets))
    if missing or unknown:
        raise ValueError(
            f"EPA OMEGA baseline: no {missing} vehicles, unknown classes {unknown}"
        )
    return pd.DataFrame(
        {
            "market": [markets[c] for c in raw["reg_class_id"]],
            "family": [families[t] for t in raw["powertrain_type"]],
            "range_mi": raw["onroad_charge_depleting_range_mi"]
            .astype(float)
            .to_numpy(),
            "sales": raw["sales"].astype(float).to_numpy(),
        }
    )


def get_nrcan_phev_ratings(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Natural Resources Canada fuel consumption ratings of plug-in hybrid light-duty
    vehicles, model years 2012 to 2026 (cached as `nrcan_fcr_plug_in_hybrid_2012_2026`).

    Returns columns `year`, `make`, `model`, `vehicle_class` (see
    `nrcan_vehicle_classes`), `range` (electric range, km), `fuel` (of the
    charge-sustaining mode, see `nrcan_fuel`), `cs` (charge-sustaining consumption, L
    per 100 km), and `cd_kwh` and `cd_litres` (electricity, kWh per 100 km, and fuel,
    L per 100 km, of the charge-depleting mode; see `parse_charge_depleting`).

    Raises
    ------
    ValueError
        If a fuel type, vehicle class or charge-depleting text is unknown.
    """
    logger.debug("Loading cached NRCan plug-in hybrid ratings")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "nrcan_fcr_plug_in_hybrid_2012_2026")
    )
    cd = parse_charge_depleting(raw["Combined Le/100 km"].reset_index(drop=True))
    return pd.DataFrame(
        {
            "year": raw["Model year"].astype(int).to_numpy(),
            "make": raw["Make"].to_numpy(),
            "model": raw["Model"].to_numpy(),
            "vehicle_class": nrcan_vehicle_classes(raw["Vehicle class"]).to_numpy(),
            "range": raw["Range 1 (km)"].astype(float).to_numpy(),
            "fuel": [nrcan_fuel(c) for c in raw["Fuel type 2"]],
            "cs": raw["Combined (L/100 km)"].astype(float).to_numpy(),
            "cd_kwh": cd["kwh"].to_numpy(),
            "cd_litres": cd["litres"].to_numpy(),
        }
    )


def parse_charge_depleting(text: pd.Series) -> pd.DataFrame:
    """
    The electricity (kWh per 100 km) and any fuel (L per 100 km) of the charge-
    depleting mode in NRCan's "Combined Le/100 km" text: "2.5 (22.3 kWh/100 km)" is
    electricity only, "4.3 ([22.3 kWh + 1.2 L]/100 km)" electricity and fuel.

    >>> parse_charge_depleting(pd.Series(["2.5 (22.3 kWh/100 km)", "4.3 ([22.3 kWh + 1.2 L]/100 km)"])).values.tolist()
    [[22.3, 0.0], [22.3, 1.2]]

    Raises
    ------
    ValueError
        If a text has neither form.
    """
    pattern = (
        r"\s*[0-9.]+\s*\((?P<bracket>\[)?(?P<kwh>[0-9.]+)\s+kWh"
        + r"(?(bracket)\s*\+\s*(?P<litres>[0-9.]+)\s+L\])\s*/\s*100\s*km\)\s*"
    )
    parsed = text.astype(str).str.extract(pattern)
    bad = parsed["kwh"].isna()
    if bad.any():
        raise ValueError(
            f"Unsupported NRCan charge-depleting text: {text[bad].iloc[0]!r}"
        )
    return pd.DataFrame(
        {
            "kwh": parsed["kwh"].astype(float),
            "litres": parsed["litres"].fillna("0").astype(float),
        }
    )


def get_atb_phev(
    cache_config: GoldConnectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    NREL Transportation ATB 2024 plug-in hybrid inputs: charge-sustaining fuel
    economy and charge-depleting electricity of each class (cached as
    `atb_transport_input_inputs_vehicles`), and the utility factors by electric range
    (light duty) and by class (medium and heavy duty; cached as
    `atb_transport_input_phev_uf_ldv` and `atb_transport_input_phev_uf_mdhd`).

    Returns (inputs, light-duty utility factors, medium and heavy-duty ones). Only the
    plug-in hybrids the model has a powertrain for are returned (see `atb_powertrain`:
    the 35 and 50-mile light-duty ones and the diesel series medium and heavy-duty
    one). The inputs have columns `trajectory`, `year`, `segment` ("light" or
    "medium_heavy"), `vehicle_class` (the ATB's own name), `powertrain`,
    `gallon_equivalent` ("gasoline" or "diesel": the fuel of the gallon of the fuel
    economies), `range_mi`, `cs` (mi per gallon equivalent) and `cd` (Wh/mi) for light
    duty, and for medium and heavy duty the contribution (`arb_share`, `epa55_share`,
    `epa65_share`), CS (`*_cs`, mi per gallon equivalent) and CD (`*_cd`, Wh/mi) of
    each driving cycle. The utility factors have columns `range_mi` and `uf`, and
    `vehicle_class` and `uf`.
    """
    logger.debug("Loading cached NREL Transportation ATB plug-in hybrid inputs")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "atb_transport_input_inputs_vehicles")
    )
    raw = raw.loc[raw["vehicle_powertrain"] == "Plug-in Hybrid"]
    segments = [atb_segment(c) for c in raw["vehicle_weight_category"]]
    powertrains = [
        atb_powertrain(s, d) for s, d in zip(segments, raw["vehicle_detail"])
    ]
    known = [p is not None for p in powertrains]
    raw = raw.loc[known]
    segments = [s for s, k in zip(segments, known) if k]
    inputs = pd.DataFrame(
        {
            "trajectory": raw["scenario"].to_numpy(),
            "year": raw["year"].astype(int).to_numpy(),
            "segment": segments,
            "vehicle_class": raw["vehicle_class"].to_numpy(),
            "powertrain": pd.Series(
                [p for p in powertrains if p is not None], dtype=object
            ),
            "gallon_equivalent": [
                "gasoline" if s == "light" else "diesel" for s in segments
            ],
            "range_mi": raw["range(mi)"].astype(float).to_numpy(),
            "cs": raw["CS(mi/gge)"].astype(float).to_numpy(),
            "cd": raw["CD(Wh/mi)"].astype(float).to_numpy(),
            **{
                f"{name.lower()}_share": raw[f"{name}_contribution"]
                .astype(float)
                .to_numpy()
                for name in ("ARB", "EPA55", "EPA65")
            },
            **{
                f"{name.lower()}_cs": raw[f"{name}_CS(mpgde)"].astype(float).to_numpy()
                for name in ("ARB", "EPA55", "EPA65")
            },
            **{
                f"{name.lower()}_cd": raw[f"{name}_CD(Wh/mi)"].astype(float).to_numpy()
                for name in ("ARB", "EPA55", "EPA65")
            },
        }
    )
    ldv = pd.read_parquet(
        cached_dataset_path(cache_config, "atb_transport_input_phev_uf_ldv")
    )
    mdhd = pd.read_parquet(
        cached_dataset_path(cache_config, "atb_transport_input_phev_uf_mdhd")
    )
    return (
        inputs,
        ldv.rename(columns={"range(mi)": "range_mi", "phev_uf": "uf"})[
            ["range_mi", "uf"]
        ],
        mdhd.rename(columns={"phev_uf": "uf"})[["vehicle_class", "uf"]],
    )
