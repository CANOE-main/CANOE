"""
Loaders for the process heat data of the industry sector, from the facility-level
industrial electrification pipeline.

Each function reads a single dataset and is the only place that knows its layout.
It returns tidy frames, so everything downstream is independent of the source.

TODO: the pipeline data is not available yet (see `DATA_LAKE_REQUESTS.md`). Until
it is, every loader returns its columns with no rows: no province has process heat
data, and every subsector is modelled as fuel mix (see
`representation.split_routes`).
"""

import pandas as pd


def get_process_heat_baseline() -> pd.DataFrame:
    """
    Useful process heat of each province, subsector, fossil fuel and temperature
    grade in the pipeline's base year (the CEUD year it was built from), and the
    efficiency of the fuel to that heat.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), fuel
    (`CANOEFuel`; fossil fuels and "Other", never electricity), grade (`HeatGrade`),
    heat (PJ of useful heat), efficiency (PJ of heat per PJ of fuel).
    """
    return pd.DataFrame(
        columns=["province", "subsector", "fuel", "grade", "heat", "efficiency"]
    )


def get_electrification_options() -> pd.DataFrame:
    """
    Electric heat options of each province, subsector, temperature grade and heat
    delivery: the technical potential in the pipeline's base year, the efficiency
    and the costs.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), grade
    (`HeatGrade`), delivery (`HeatDelivery`), potential (PJ of useful heat a year),
    efficiency (PJ of heat per PJ of electricity), investment_cost (millions of
    `currency` per GW of heat), fixed_cost (millions per GW of heat a year), currency (column of the exchange table, e.g.
    `CAD`) and currency_year (year of the costs' dollars).
    """
    return pd.DataFrame(
        columns=[
            "province",
            "subsector",
            "grade",
            "delivery",
            "potential",
            "efficiency",
            "investment_cost",
            "fixed_cost",
            "currency",
            "currency_year",
        ]
    )


def get_fossil_heat_costs() -> pd.DataFrame:
    """
    Costs of the fossil heat (boiler) of each province, subsector and fuel: the
    pipeline's natural gas boiler cost curve evaluated at the subsector's base-year
    heat.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), fuel
    (`CANOEFuel`), investment_cost (millions of `currency` per GW of heat),
    fixed_cost (millions per GW of heat a year), currency (column of the exchange table, e.g. `CAD`) and currency_year
    (year of the costs' dollars).
    """
    return pd.DataFrame(
        columns=[
            "province",
            "subsector",
            "fuel",
            "investment_cost",
            "fixed_cost",
            "currency",
            "currency_year",
        ]
    )
