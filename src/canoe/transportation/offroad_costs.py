"""
Investment and variable cost of the air, rail and marine technologies, whose capacity
is a yearly service (billion passenger-km or tonne-km per year), so both costs are in
M$ per billion passenger-km or tonne-km (of capacity or of activity).

- Investment: the CIMS cost of one aircraft, train or ship of the mode's incumbent
  fuel over the service it gives in a year, times the EPRI US-REGEN cost of the
  powertrain relative to the incumbent. A train's or ship's yearly service is CIMS's;
  an aircraft's is the FAA's average day (block hours × block speed × capacity × load
  factor) over 365 days. Synthetic jet fuel aircraft are jet fuel ones.
- Variable: aircraft take the FAA maintenance cost per block hour over the service of
  a block hour; trains and ships the Open Energy Outlook ratio of yearly operating
  cost to capital cost times their investment cost.

One CAD per thousand passenger-km a year is one M$ per billion passenger-km a year,
so the CIMS cost over its yearly service (thousand passenger-km) is already in the
model's unit.
"""

import numpy as np
import pandas as pd

from .technology_catalog import Powertrain, TransportClass
from .variable_costs import vintage_last_year


def offroad_cost_multiplier(
    multipliers: pd.DataFrame,
    transport_class: TransportClass,
    powertrain: Powertrain,
    year: int,
) -> float:
    """
    Capital cost of an off-road powertrain relative to its mode's incumbent in
    `year`. The incumbent is 1, and so is synthetic jet fuel (as jet fuel); any other
    powertrain needs rows in `multipliers` (see
    `loaders.get_manual_offroad_capital_costs`): one for every year, or one per period
    end year, linear between them and held before the first and after the last (the
    previous module's interpolation, unlike the step of
    `efficiencies.offroad_consumption_ratio`).

    Raises
    ------
    ValueError
        If the powertrain is not an incumbent and has no multiplier.

    >>> m = pd.DataFrame(
    ...     {"transport_class": TransportClass.FreightRail, "powertrain": Powertrain.Hydrogen,
    ...      "until_year": [2035.0, 2050.0], "multiplier": [2.0, 1.4]}
    ... )
    >>> [round(offroad_cost_multiplier(m, TransportClass.FreightRail, Powertrain.Hydrogen, y), 2)
    ...  for y in (2030, 2045, 2060)]
    [2.0, 1.6, 1.4]
    """
    incumbents = {
        TransportClass.PassengerAir: Powertrain.JetFuel,
        TransportClass.FreightAir: Powertrain.JetFuel,
        TransportClass.PassengerRail: Powertrain.Diesel,
        TransportClass.FreightRail: Powertrain.Diesel,
        TransportClass.FreightMarine: Powertrain.MarineDieselOil,
    }
    if powertrain in (incumbents[transport_class], Powertrain.SyntheticJetFuel):
        return 1.0
    rows = multipliers.loc[
        (multipliers["transport_class"] == transport_class)
        & (multipliers["powertrain"] == powertrain)
    ].sort_values("until_year")
    if rows.empty:
        raise ValueError(
            f"No cost multiplier for {transport_class.value} {powertrain.value}"
        )
    if rows["until_year"].isna().all():
        return float(rows["multiplier"].iloc[0])
    return float(np.interp(year, rows["until_year"], rows["multiplier"]))


def aircraft_hourly_service(
    faa: pd.DataFrame, transport_class: TransportClass
) -> float:
    """Passenger-km or tonne-km an average aircraft gives in a block hour: block speed
    × capacity × load factor (see `loaders.get_faa_aircraft_service`)."""
    row = faa.loc[faa["transport_class"] == transport_class].iloc[0]
    return float(row["speed"] * row["capacity"] * row["load_factor"])


def offroad_unit_cost(
    incumbents: pd.DataFrame,
    faa: pd.DataFrame,
    multipliers: pd.DataFrame,
    transport_class: TransportClass,
    powertrain: Powertrain,
    year: int,
) -> float:
    """
    Capital cost of an off-road powertrain in `year`, in the CIMS currency per
    thousand passenger-km (or tonne-km) a year: the CIMS cost of the incumbent vehicle
    over its yearly service (CIMS's; an aircraft's is the FAA's hourly service ×
    daily block hours × 365), times `offroad_cost_multiplier`.

    params:
    - incumbents, multipliers: see `loaders.get_manual_offroad_capital_costs`
    - faa: see `loaders.get_faa_aircraft_service`

    Raises
    ------
    ValueError
        If the mode has no single CIMS cost, or the powertrain no multiplier.
    """
    rows = incumbents.loc[incumbents["transport_class"] == transport_class]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} CIMS costs for {transport_class.value}")
    incumbent = rows.iloc[0]
    if transport_class in (TransportClass.PassengerAir, TransportClass.FreightAir):
        hours = float(
            faa.loc[faa["transport_class"] == transport_class, "daily_hours"].iloc[0]
        )
        yearly_service = (
            aircraft_hourly_service(faa, transport_class) * hours * 365 / 1000
        )
    else:
        yearly_service = float(incumbent["yearly_service"])
    return (
        float(incumbent["unit_cost"])
        / yearly_service
        * offroad_cost_multiplier(multipliers, transport_class, powertrain, year)
    )


def offroad_investment_costs(
    keys: pd.DataFrame,
    incumbents: pd.DataFrame,
    faa: pd.DataFrame,
    multipliers: pd.DataFrame,
    projection_years: dict[int, int],
    conversion: float,
) -> pd.DataFrame:
    """
    Investment cost (M$ per billion passenger-km or tonne-km a year) of the new air,
    rail and marine technologies: `offroad_unit_cost` of the vintage's projection year
    times `conversion`.

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`; the rows
      of other classes and the existing stock are left out
    - projection_years: calendar year of each model period
    - conversion: from the CIMS dollars to CAD of the model currency year

    Returns `keys`' kept rows with a `cost` column.
    """
    rows = []
    for r in keys.itertuples():
        if r.transport_class not in TransportClass.offroad_modes():
            continue
        if r.vintage not in projection_years:
            continue
        cost = offroad_unit_cost(
            incumbents,
            faa,
            multipliers,
            r.transport_class,
            r.powertrain,
            projection_years[r.vintage],
        )
        rows.append(
            (r.region, r.transport_class, r.powertrain, r.vintage, cost * conversion)
        )
    return pd.DataFrame(
        rows, columns=["region", "transport_class", "powertrain", "vintage", "cost"]
    )


def offroad_variable_costs(
    keys: pd.DataFrame,
    incumbents: pd.DataFrame,
    faa: pd.DataFrame,
    multipliers: pd.DataFrame,
    ratios: pd.DataFrame,
    existing_periods: list[int],
    reference_year: int,
    projection_years: dict[int, int],
    cims_conversion: float,
    faa_conversion: float,
) -> pd.DataFrame:
    """
    Variable cost (M$ per billion passenger-km or tonne-km) of the air, rail and
    marine rows of `keys`, the same in every period:

    - aircraft: FAA maintenance per block hour over `aircraft_hourly_service`;
    - trains and ships: the mode's OEO operating to capital cost ratio times
      `offroad_unit_cost` of the vintage's last year (`vintage_last_year`).

    params:
    - keys: columns `region`, `transport_class`, `powertrain`, `vintage` and `period`
    - incumbents, multipliers: see `loaders.get_manual_offroad_capital_costs`
    - faa: see `loaders.get_faa_aircraft_service`
    - ratios: see `loaders.get_manual_offroad_variable_ratios`
    - cims_conversion, faa_conversion: from each source's dollars to CAD of the
      model currency year

    Raises
    ------
    ValueError
        If a train or ship mode has no single ratio.
    """
    rows = []
    for r in keys.itertuples():
        c = r.transport_class
        if c not in TransportClass.offroad_modes():
            continue
        if c in (TransportClass.PassengerAir, TransportClass.FreightAir):
            maintenance = float(
                faa.loc[faa["transport_class"] == c, "maintenance"].iloc[0]
            )
            cost = maintenance / aircraft_hourly_service(faa, c) * 1000 * faa_conversion
        else:
            ratio = ratios.loc[ratios["transport_class"] == c, "ratio"]
            if len(ratio) != 1:
                raise ValueError(f"{len(ratio)} operating cost ratios for {c.value}")
            last = vintage_last_year(
                r.vintage, existing_periods, reference_year, projection_years
            )
            capital = offroad_unit_cost(
                incumbents, faa, multipliers, c, r.powertrain, last
            )
            cost = float(ratio.iloc[0]) * capital * cims_conversion
        rows.append((r.region, c, r.powertrain, r.vintage, r.period, cost))
    return pd.DataFrame(
        rows,
        columns=[
            "region",
            "transport_class",
            "powertrain",
            "vintage",
            "period",
            "cost",
        ],
    )


def offroad_investment_cost_notes() -> str:
    """Note of the off-road investment cost rows."""
    return (
        "Air, rail and marine: CIMS (Jaccard et al., 2025) cost of an incumbent "
        + "aircraft, train or ship (CAD 2015) over its yearly service (aircraft: FAA "
        + "2024 All Aircraft block hours × speed × capacity × load factor, 365 days), "
        + "times the EPRI US-REGEN cost relative to the incumbent (linear between 2035 "
        + "and 2050); synthetic jet fuel as jet fuel, heavy fuel oil as marine diesel; "
        + "in CAD of the model currency year"
    )


def offroad_variable_cost_notes() -> str:
    """Note of the off-road variable cost rows."""
    return (
        "Aircraft: FAA 2024 All Aircraft maintenance per block hour (USD 2023) over "
        + "the block hour's service; rail and marine: Open Energy Outlook operating to "
        + "capital cost ratio × the investment cost; in CAD of the model currency year"
    )
