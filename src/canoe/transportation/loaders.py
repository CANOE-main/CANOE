"""
Loaders for the cached datasets used by the transportation sector.

Each `read_*` function reads one dataset and is the only place that knows its path;
the functions after it are the only ones that know its layout (table numbers, row
labels, units), so when the cache changes shape the error points to the function to
fix. They return tidy frames; everything downstream is independent of the source
layout.
"""

from importlib.resources import files
from pathlib import Path

import pandas as pd
from loguru import logger

from canoe.common import CANOEProvince, GoldConnectorConfig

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
    (CEUD's: "Motor Gasoline", "Ethanol", "Diesel Fuel Oil", "Biodiesel Fuel",
    "Natural Gas", "Electricity", "Propane") and `value` (PJ).

    Raises
    ------
    ValueError
        If a table has no energy by source.
    """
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
    return pd.DataFrame(
        {
            "region": [CANOEProvince(code) for code in rows["region_code"]],
            "transport_class": [
                TABLES[k] for k in zip(rows["table_id"], rows["series_group"])
            ],
            "year": rows["year"].astype(int).to_numpy(),
            "fuel": rows["series_name"].str.removeprefix(prefix).to_numpy(),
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


def get_atb_vehicles(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    NREL Transportation Annual Technology Baseline 2024, vehicle outputs
    (`vehicles.csv`, cached as `atb_transport_output_vehicles`): fuel economy,
    prices and battery costs by class, powertrain, technology trajectory and year
    (2023, 2025, 2030, ... 2050).

    Returns columns `trajectory` ("Mid", "Advanced", "Conservative", "Constant"),
    `year`, `weight_category`, `vehicle_class` (e.g. "Class 8 Transit Heavy"),
    `powertrain`, `detail` (e.g. "Diesel ICE Vehicle"), `metric` (with units, e.g.
    "Fuel Economy (mi/dge)") and `value`.
    """
    logger.debug("Loading cached NREL Transportation ATB vehicles")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "atb_transport_output_vehicles")
    )
    return pd.DataFrame(
        {
            "trajectory": raw["scenario"].to_numpy(),
            "year": raw["year"].astype(int).to_numpy(),
            "weight_category": raw["vehicle_weight_category"].to_numpy(),
            "vehicle_class": raw["vehicle_class"].to_numpy(),
            "powertrain": raw["vehicle_powertrain"].to_numpy(),
            "detail": raw["vehicle_detail"].to_numpy(),
            "metric": raw["metric"].to_numpy(),
            "value": raw["value"].astype(float).to_numpy(),
        }
    )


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

    Returns columns `technology` ("Liquids" or "BEV"), `year` and `value` (MJ per
    vehicle-km).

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
    return pd.DataFrame(
        {
            "technology": rows["UCD_technology"].to_numpy(),
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].astype(float).to_numpy(),
        }
    )


def get_regen_intercity_efficiency(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Intercity bus efficiency assumptions of EPRI US-REGEN v2025 (chart 4, cached as
    `epri_regen`) by REGEN technology and year.

    Returns columns `technology` (REGEN's key: "icev-dsl", "icev-mgs", "cngv", "bev",
    "hfcv"), `year` and `value` (miles per gallon of diesel equivalent).

    Raises
    ------
    ValueError
        If the chart has no intercity bus rows or the unit is not mpg-e.
    """
    logger.debug("Loading cached EPRI US-REGEN charts")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "epri_regen"))
    rows = raw.loc[(raw["chart_id"] == "chart4") & (raw["measure_key"] == "bus_int")]
    if rows.empty or set(rows["unit"]) != {"mpg-e"}:
        raise ValueError(
            f"REGEN chart 4 intercity bus: {len(rows)} rows, units {set(rows['unit'])}"
        )
    return pd.DataFrame(
        {
            "technology": rows["technology_key"].to_numpy(),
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
    classes = pd.cut(upper_lb, [8500, 10000, 14000, 16000, 19500, 26000, 33000], labels=[2, 3, 4, 5, 6, 7])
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
            "transport_class": [SERIES[k] for k in zip(rows["table_id"], rows["raw_series"])],
            "series": "distance",
            "year": rows["year"].astype(int).to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def get_nrcan_conventional_ratings(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Natural Resources Canada fuel consumption ratings of conventional light-duty
    vehicles, model years 1995 to 2026 (cached as `nrcan_fcr_fuel_consumption_*`; the
    electric and plug-in ones are separate datasets).

    Returns columns `year`, `make`, `model`, `vehicle_class` (NRCan's, e.g. "Mid-size",
    "Sport utility vehicle: Small"), `fuel` ("X"/"Z" gasoline, "D" diesel, "E"
    ethanol, "N" natural gas) and `consumption` (combined, L per 100 km).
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
    return pd.DataFrame(
        {
            "year": raw["Model year"].astype(int).to_numpy(),
            "make": raw["Make"].to_numpy(),
            "model": raw["Model"].to_numpy(),
            "vehicle_class": raw["Vehicle class"].to_numpy(),
            "fuel": raw["Fuel type"].to_numpy(),
            "consumption": raw["Combined (L/100 km)"].astype(float).to_numpy(),
        }
    )


def get_epa_propulsion(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    US EPA fueleconomy.gov vehicle list (cached as `fueleconomy_vehicles`): the
    propulsion of each model year, make and model on the US market, gasoline vehicles
    only.

    Returns columns `year`, `make`, `model` and `propulsion` ("Hybrid",
    "Plug-in Hybrid", "EV", ... or "" for a conventional vehicle).
    """
    logger.debug("Loading cached EPA fueleconomy.gov vehicles")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "fueleconomy_vehicles"))
    raw = raw.loc[
        raw["fuelType1"].isin(["Regular Gasoline", "Premium Gasoline", "Midgrade Gasoline"])
    ]
    return pd.DataFrame(
        {
            "year": raw["year"].astype(int).to_numpy(),
            "make": raw["make"].to_numpy(),
            "model": raw["model"].to_numpy(),
            "propulsion": raw["atvType"].fillna("").to_numpy(),
        }
    )


def get_ldv_class_weights() -> pd.DataFrame:
    """
    Registered light-duty vehicles in Ontario by size class (MTO vehicle population
    2025, Report A grouped by make and model into the classes of the NRCan ratings and
    of the NREL ATB; baked in `data/ldv_class_weights.csv`, since the grouping needs a
    reviewed make and model crosswalk that stays outside the module).

    Returns columns `basis` ("nrcan" or "atb": the class naming), `ceud_class` ("Car"
    or "Light Truck"), `vehicle_class` and `fit_active_stock`.
    """
    resource = files("canoe.transportation").joinpath("data/ldv_class_weights.csv")
    with resource.open("r", encoding="utf-8") as handle:
        return pd.read_csv(handle)


def get_nrcan_bev_ratings(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Natural Resources Canada fuel consumption ratings of battery-electric
    light-duty vehicles, model years 2012 to 2026 (cached as
    `nrcan_fcr_battery_electric_2012_2026`).

    Returns columns `year`, `make`, `model`, `vehicle_class`, `consumption` (combined,
    kWh per 100 km) and `range` (km).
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
            "vehicle_class": raw["Vehicle class"].to_numpy(),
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
    """
    logger.debug("Loading cached EPA OMEGA baseline fleet")
    raw = pd.read_parquet(cached_dataset_path(cache_config, "epa_omega_baseline"))
    raw = raw.loc[raw["powertrain_type"].isin(["BEV", "PHEV"])]
    return pd.DataFrame(
        {
            "market": raw["reg_class_id"].map({"car": "Car", "truck": "Light Truck"}).to_numpy(),
            "family": raw["powertrain_type"].to_numpy(),
            "range_mi": raw["onroad_charge_depleting_range_mi"].astype(float).to_numpy(),
            "sales": raw["sales"].astype(float).to_numpy(),
        }
    )


def get_nrcan_phev_ratings(cache_config: GoldConnectorConfig) -> pd.DataFrame:
    """
    Natural Resources Canada fuel consumption ratings of plug-in hybrid light-duty
    vehicles, model years 2012 to 2026 (cached as `nrcan_fcr_plug_in_hybrid_2012_2026`).

    Returns columns `year`, `make`, `model`, `vehicle_class`, `range` (electric range,
    km), `fuel` (of the charge-sustaining mode: "X" regular, "Z" premium gasoline),
    `cs` (charge-sustaining consumption, L per 100 km) and `cd` (the charge-depleting
    text, e.g. "2.5 (22.3 kWh/100 km)").
    """
    logger.debug("Loading cached NRCan plug-in hybrid ratings")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "nrcan_fcr_plug_in_hybrid_2012_2026")
    )
    return pd.DataFrame(
        {
            "year": raw["Model year"].astype(int).to_numpy(),
            "make": raw["Make"].to_numpy(),
            "model": raw["Model"].to_numpy(),
            "vehicle_class": raw["Vehicle class"].to_numpy(),
            "range": raw["Range 1 (km)"].astype(float).to_numpy(),
            "fuel": raw["Fuel type 2"].to_numpy(),
            "cs": raw["Combined (L/100 km)"].astype(float).to_numpy(),
            "cd": raw["Combined Le/100 km"].to_numpy(),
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

    Returns (inputs, light-duty utility factors, medium and heavy-duty ones). The
    inputs have columns `trajectory`, `year`, `weight_category`, `vehicle_class`,
    `detail`, `range_mi`, `cs` (mi/gge) and `cd` (Wh/mi) for light duty, and for medium
    and heavy duty the contribution (`arb_share`, `epa55_share`, `epa65_share`), CS
    (`*_cs`, mi/dge) and CD (`*_cd`, Wh/mi) of each driving cycle. The utility factors
    have columns `range(mi)` and `phev_uf`, and `vehicle_class` and `phev_uf`.
    """
    logger.debug("Loading cached NREL Transportation ATB plug-in hybrid inputs")
    raw = pd.read_parquet(
        cached_dataset_path(cache_config, "atb_transport_input_inputs_vehicles")
    )
    raw = raw.loc[raw["vehicle_powertrain"] == "Plug-in Hybrid"]
    inputs = pd.DataFrame(
        {
            "trajectory": raw["scenario"].to_numpy(),
            "year": raw["year"].astype(int).to_numpy(),
            "weight_category": raw["vehicle_weight_category"].to_numpy(),
            "vehicle_class": raw["vehicle_class"].to_numpy(),
            "detail": raw["vehicle_detail"].to_numpy(),
            "range_mi": raw["range(mi)"].astype(float).to_numpy(),
            "cs": raw["CS(mi/gge)"].astype(float).to_numpy(),
            "cd": raw["CD(Wh/mi)"].astype(float).to_numpy(),
            **{
                f"{name.lower()}_share": raw[f"{name}_contribution"].astype(float).to_numpy()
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
    ldv = pd.read_parquet(cached_dataset_path(cache_config, "atb_transport_input_phev_uf_ldv"))
    mdhd = pd.read_parquet(cached_dataset_path(cache_config, "atb_transport_input_phev_uf_mdhd"))
    return inputs, ldv[["range(mi)", "phev_uf"]], mdhd[["vehicle_class", "phev_uf"]]
