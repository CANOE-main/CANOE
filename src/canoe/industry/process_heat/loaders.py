"""
Loaders for the process heat data of the industry sector, from the facility-level
industrial electrification pipeline.

Each function reads a single dataset and is the only place that knows its layout.
It returns tidy frames, so everything downstream is independent of the source.

The files in `industry/data/process_heat/` are extracted from the pipeline's Temoa
database (2026-12-08) with `scripts/extract_process_heat_reference.py`. They cover
six subsectors (pulp and paper, smelting and refining, cement, chemicals, iron and
steel, other manufacturing) in AB, BC, MB, ON, QC and SK, base year 2023.

TODO: replace them with the pipeline's tidy output (`pipeline_agg_tidy.csv`), and
move them to the data lake (see `DATA_LAKE_REQUESTS.md`). Open questions for the
pipeline authors: what the base-year heat is calibrated to, the energy-use source
behind it, the costs in their source currency (2025 CAD), the temperature range of
each grade and the meaning of boiler and process delivery.
"""

from importlib.resources import files

import pandas as pd

from canoe.common import CANOEFuel, CANOEProvince

from ..subsectors import IndustrySubsector
from .heat import HeatDelivery, HeatGrade


def get_process_heat_baseline() -> pd.DataFrame:
    """
    Useful process heat of each province, subsector, fossil fuel and temperature
    grade in the pipeline's base year, and the efficiency of the fuel to that heat.

    From the pipeline's Temoa database: the heat of each fuel is its existing
    capacity times 28.8 PJ/GW-y (the "calibrated baseline useful heat"), split by
    grade with the grade shares of its fuel input and the grade efficiencies.
    Fossil efficiencies blend boiler and process heat: process heat at 0.75, boiler
    heat with a 0.80 steam-distribution efficiency.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), fuel
    (`CANOEFuel`; fossil fuels and "Other", never electricity), grade (`HeatGrade`),
    year (base year), heat (PJ of useful heat), efficiency (PJ of heat per PJ of
    fuel).

    Raises
    ------
    ValueError
        If a label is not a code of its enum.
    """
    df = _read("heat_baseline.csv")
    return df.assign(
        province=df["province"].map(CANOEProvince),
        subsector=df["subsector"].map(IndustrySubsector),
        fuel=df["fuel"].map(CANOEFuel),
        grade=df["grade"].map(HeatGrade),
    )


def get_electrification_options() -> pd.DataFrame:
    """
    Electric heat options of each province, subsector, temperature grade and heat
    delivery: the technical potential in the pipeline's base year, the efficiency
    and the costs.

    From the pipeline's Temoa database: the "2023 pipeline potential" of its
    activity limits (6 decimals) and its costs, in 2020 CAD (it converted them from
    2025 CAD). Costs are per GW of capacity delivering 28.8 PJ a year. Options the
    pipeline gives no potential are absent.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), grade
    (`HeatGrade`), delivery (`HeatDelivery`), year (base year of the potential),
    potential (PJ of useful heat a year), efficiency (PJ of heat per PJ of
    electricity), investment_cost (millions of `currency` per GW of heat),
    fixed_cost (millions per GW of heat a year), currency (column of the exchange
    table, e.g. `CAD`) and currency_year (year of the costs' dollars).

    Raises
    ------
    ValueError
        If a label is not a code of its enum.
    """
    df = _read("electrification.csv")
    return df.assign(
        province=df["province"].map(CANOEProvince),
        subsector=df["subsector"].map(IndustrySubsector),
        grade=df["grade"].map(HeatGrade),
        delivery=df["delivery"].map(HeatDelivery),
    )


def get_fossil_heat_costs() -> pd.DataFrame:
    """
    Costs of the fossil heat (boiler) of each province, subsector and fuel: the
    pipeline's natural gas boiler cost curve evaluated at the subsector's base-year
    heat, with investment premiums for medium (1.5×) and high (2×) temperature heat
    weighted by the fuel's grades.

    From the pipeline's Temoa database, in 2020 CAD (it converted them from 2025
    CAD); the same in every vintage.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), fuel
    (`CANOEFuel`), investment_cost (millions of `currency` per GW of heat),
    fixed_cost (millions per GW of heat a year), currency (column of the exchange
    table, e.g. `CAD`) and currency_year (year of the costs' dollars).

    Raises
    ------
    ValueError
        If a label is not a code of its enum.
    """
    df = _read("fossil_heat_costs.csv")
    return df.assign(
        province=df["province"].map(CANOEProvince),
        subsector=df["subsector"].map(IndustrySubsector),
        fuel=df["fuel"].map(CANOEFuel),
    )


def _read(name: str) -> pd.DataFrame:
    """A file of `industry/data/process_heat/`"""
    resource = files("canoe.industry").joinpath(f"data/process_heat/{name}")
    with resource.open("rb") as f:
        return pd.read_csv(f)
