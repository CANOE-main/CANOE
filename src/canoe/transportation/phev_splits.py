"""
Input split of the plug-in hybrids: the share of their energy that is electricity and
the share that is liquid fuel.

The ATB's utility factors do not change over time, so neither does the split: it is the
mean, over the first and last year of the projection, of the electricity over the total
energy per vehicle-km (`phev.electricity_share`). Light-duty plug-in hybrids take the
ATB values of their CEUD class and range technology; the existing stock (`GSL_PHEV`) and
the archetype (`GSL_PHEV_REP`) the OMEGA sales-weighted mean of the two ranges; the
buses and trucks (`DSL_PHEV`) the mean of the ATB classes that stand for their class.
"""

import pandas as pd

from canoe.common import CANOEFuel, CANOEProvince

from .ldv_efficiencies import ceud_class
from .phev import electricity_share, heavy_phev_atb, ldv_phev_atb
from .technology_catalog import Powertrain, TransportClass


def phev_electricity_share(
    region: CANOEProvince,
    transport_class: TransportClass,
    powertrain: Powertrain,
    energy: pd.DataFrame,
    ldv_weights: pd.DataFrame,
    heavy_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
    years: list[int],
) -> float:
    """
    Share of the energy of a plug-in hybrid technology that is electricity: see the
    module docstring.

    params:
    - energy, ldv_weights, range_shares, years: see `phev_input_splits`
    - heavy_weights: the ATB classes of each medium and heavy-duty class (trucks, by
      province, and buses; see `efficiencies.truck_class_weights`) and their weights

    Raises
    ------
    ValueError
        If the technology is not a light-duty, bus or truck plug-in hybrid, or the ATB
        lacks a year.
    """
    if powertrain == Powertrain.DieselPlugInHybrid:
        if (region, transport_class) not in heavy_weights:
            raise ValueError(
                f"No plug-in hybrid weights for {transport_class.value} {powertrain.value}"
            )
        weights = heavy_weights[(region, transport_class)]
        return electricity_share(heavy_phev_atb(energy, weights), years)
    market = ceud_class(transport_class)
    if powertrain in (
        Powertrain.GasolinePlugInHybrid35,
        Powertrain.GasolinePlugInHybrid50,
    ):
        parts = {powertrain: 1.0}
    elif powertrain in (
        Powertrain.GasolinePlugInHybrid,
        Powertrain.GasolinePlugInHybridArchetype,
    ):
        parts = {q: s for q, s in range_shares[(market, "PHEV")].items() if s > 0}
    else:
        raise ValueError(f"{powertrain.value} is not a plug-in hybrid")
    light = ldv_phev_atb(energy, ldv_weights)
    by_year = {
        y: (
            sum(s * light[(market, q, y)][0] for q, s in parts.items()),
            sum(s * light[(market, q, y)][1] for q, s in parts.items()),
        )
        for y in years
        if all((market, q, y) in light for q in parts)
    }
    return electricity_share(by_year, years)


def phev_input_splits(
    splits: pd.DataFrame,
    energy: pd.DataFrame,
    ldv_weights: pd.DataFrame,
    heavy_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
    years: list[int],
) -> pd.DataFrame:
    """
    `splits` with the share of each fuel of the plug-in hybrids replaced by the ATB's
    (electricity share as above, the combustion fuel the rest).

    params:
    - splits: columns `region`, `transport_class`, `powertrain`, `period`, `fuel` (a
      `CANOEFuel`) and `share`
    - energy: see `phev.atb_phev_energy`
    - ldv_weights: see `loaders.get_ldv_class_weights`
    - heavy_weights: see `phev_electricity_share`
    - range_shares: see `ev_ranges.omega_range_shares`
    - years: the years the mean is taken over (first and last projection year)

    Raises
    ------
    ValueError
        If a plug-in hybrid of `splits` is not a light-duty, bus or truck one, or the ATB
        lacks a year.
    """
    shares = {
        key: phev_electricity_share(
            *key, energy, ldv_weights, heavy_weights, range_shares, years
        )
        for key in set(
            zip(splits["region"], splits["transport_class"], splits["powertrain"])
        )
    }
    return splits.assign(
        share=[
            shares[(r.region, r.transport_class, r.powertrain)]
            if r.fuel == CANOEFuel.Electricity
            else 1 - shares[(r.region, r.transport_class, r.powertrain)]
            for r in splits.itertuples()
        ]
    )


def phev_input_split_notes(years: list[int]) -> str:
    """Note of the plug-in hybrids' input split."""
    return (
        f"Electricity share of the energy per vehicle-km of the NREL ATB 2024 plug-in "
        + f"hybrids (utility factor times charge-depleting electricity over the "
        + f"total), the mean of {years[0]} and {years[-1]}, constant over the horizon; "
        + "existing and archetype light-duty ones weighted by the OMEGA sales of each "
        + "electric range"
    )
