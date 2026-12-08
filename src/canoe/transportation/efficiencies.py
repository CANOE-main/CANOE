"""
Efficiencies of the vehicle technologies: activity delivered per PJ of fuel (billion
passenger-km or tonne-km per PJ; the off-road modes' only).
"""

import numpy as np
import pandas as pd

from .stocks import existing_vintage
from .technology_catalog import Powertrain, TransportClass


def offroad_efficiency_notes(ceud_year: int) -> str:
    """Note of the off-road efficiency rows."""
    return (
        "Air, rail and marine: inverse of the NRCan CEUD national energy intensity "
        + f"of the mode ({ceud_year} held after it) × EPRI US-REGEN / GREET consumption "
        + "relative to the incumbent fuel × US-REGEN yearly improvement; existing "
        + "vintages average the years they hold"
    )


def offroad_efficiencies(
    keys: pd.DataFrame,
    intensity: pd.DataFrame,
    ratios: pd.DataFrame,
    rates: pd.DataFrame,
    existing_periods: list[int],
    reference_year: int,
    base_year: int,
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Efficiency of the air, rail and marine technologies: the inverse of their energy
    consumption per passenger-km or tonne-km, which is

        national intensity of the mode (CEUD, held at `base_year` after it)
        × consumption relative to the mode's incumbent fuel
        × (1 + improvement rate)^-(year - base_year), after `base_year`.

    The incumbent (jet fuel; diesel for rail; marine diesel oil) has ratio 1 and
    synthetic jet fuel is taken as jet fuel; any other fuel needs a ratio in `ratios`.
    A ratio can be given by period, and a year takes the last one that ends at or before
    it (the first one before them all), so hydrogen rail uses the "through 2035" ratio
    until 2045 and the "through 2050" one from 2050. The improvement rate is the
    powertrain's own, else the mode's other powertrains'.

    An existing vintage averages the consumption of the years it holds (the years of
    `stocks.existing_vintage`, from the first CEUD year to `reference_year`); a new
    one takes its period's projection year (`demand.projection_years`).

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`, the
      technologies and vintages to give an efficiency; other classes are ignored
    - intensity: see `loaders.ceud_offroad_intensity`
    - ratios, rates: see `loaders.get_manual_offroad_efficiencies`
    - existing_periods: the existing vintages; any other vintage of `keys` is new
    - projection_years: model period -> year read

    Returns `keys` of the off-road classes with an `efficiency` column.

    Raises
    ------
    ValueError
        If a non-incumbent powertrain has no ratio, a rate is missing for a year
        after `base_year`, or an existing vintage holds no year with an intensity.

    >>> from canoe.common import CANOEProvince
    >>> from canoe.transportation.technology_catalog import TransportDemand
    >>> ON, C, P = CANOEProvince.ONTARIO, TransportClass.PassengerAir, Powertrain
    >>> keys = pd.DataFrame(
    ...     [(ON, C, P.JetFuel, 2020), (ON, C, P.JetFuel, 2030)],
    ...     columns=["region", "transport_class", "powertrain", "vintage"],
    ... )
    >>> intensity = pd.DataFrame(
    ...     {"demand": TransportDemand.PassengerAir, "year": [2018, 2019, 2020, 2021, 2022, 2023],
    ...      "value": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]}
    ... )
    >>> rates = pd.DataFrame({"transport_class": [C], "powertrain": [None], "rate": [0.0]})
    >>> ratios = pd.DataFrame(columns=["transport_class", "powertrain", "until_year", "consumption_ratio"])
    >>> offroad_efficiencies(keys, intensity, ratios, rates, [2015, 2020], 2023, 2023, {2030: 2035})["efficiency"].tolist()
    [0.5, 0.5]
    """
    incumbents = {
        TransportClass.PassengerAir: Powertrain.JetFuel,
        TransportClass.FreightAir: Powertrain.JetFuel,
        TransportClass.PassengerRail: Powertrain.Diesel,
        TransportClass.FreightRail: Powertrain.Diesel,
        TransportClass.FreightMarine: Powertrain.MarineDieselOil,
    }
    like_incumbent = [Powertrain.SyntheticJetFuel]
    by_class = {c.demand(): c for c in TransportClass.offroad_modes()}
    history = {
        (by_class[row.demand], int(row.year)): float(row.value)
        for row in intensity.itertuples()
        if row.demand in by_class
    }
    offroad = keys.loc[[c in incumbents for c in keys["transport_class"]]]

    def consumption_ratio(
        transport_class: TransportClass, powertrain: Powertrain, year: int
    ) -> float:
        if powertrain == incumbents[transport_class] or powertrain in like_incumbent:
            return 1.0
        rows = ratios.loc[
            (ratios["transport_class"] == transport_class)
            & (ratios["powertrain"] == powertrain)
        ].sort_values("until_year", na_position="first")
        if rows.empty:
            raise ValueError(
                f"No consumption ratio for {transport_class.value} {powertrain.value}"
            )
        # The last period that ends at or before the year, else the first
        ended = rows.loc[rows["until_year"].isna() | (rows["until_year"] <= year)]
        chosen = ended.iloc[-1] if not ended.empty else rows.iloc[0]
        return float(chosen["consumption_ratio"])

    def improvement(transport_class: TransportClass, powertrain: Powertrain) -> float:
        own = rates.loc[rates["transport_class"] == transport_class]
        specific = own.loc[own["powertrain"] == powertrain]
        rows = specific if not specific.empty else own.loc[own["powertrain"].isna()]
        if len(rows) != 1:
            raise ValueError(
                f"No single improvement rate for {transport_class.value} "
                + f"{powertrain.value}"
            )
        return float(rows["rate"].iloc[0])

    def consumption(
        transport_class: TransportClass, powertrain: Powertrain, year: int
    ) -> float:
        value = history[(transport_class, min(year, base_year))]
        value *= consumption_ratio(transport_class, powertrain, year)
        if year > base_year:
            value *= (1 + improvement(transport_class, powertrain)) ** -(
                year - base_year
            )
        return value

    rows: list[float] = []
    for row in offroad.itertuples():
        if row.vintage in existing_periods:
            first_year = min(
                (y for c, y in history if c == row.transport_class), default=None
            )
            if first_year is None:
                raise ValueError(f"No CEUD intensity of {row.transport_class.value}")
            years = [
                y
                for y in range(first_year, reference_year + 1)
                if existing_vintage(y, existing_periods) == row.vintage
            ]
        else:
            years = [projection_years[row.vintage]]
        if not years:
            raise ValueError(
                f"{row.transport_class.value} vintage {row.vintage} holds no year "
                + "with an intensity"
            )
        mean = float(
            np.mean(
                [consumption(row.transport_class, row.powertrain, y) for y in years]
            )
        )
        rows.append(1 / mean)
    return offroad.assign(efficiency=rows).reset_index(drop=True)
