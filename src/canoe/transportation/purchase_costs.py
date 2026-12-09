"""
Investment cost of the new road vehicles with an NREL ATB price: cars, light trucks,
medium and heavy trucks, and school and transit buses (intercity buses and
motorcycles have other sources).

The ATB gives a modelled retail price of each class and powertrain in some years. A
class of the model takes the mean of the ATB classes that stand for it (the weights
of its efficiency), a vintage the price of its projection year (linear between ATB
years), converted to CAD of the model currency year and, if the options give a retail
price equivalent, divided by it to get the manufacturing cost (see
`costs.manufacturing_costs`). The model's unit is M$ per thousand vehicles, so
dollars per vehicle over 1000.
"""

import numpy as np
import pandas as pd

from canoe.common import CANOEProvince

from .costs import manufacturing_costs
from .ldv_efficiencies import LDV_CLASSES, ceud_class
from .phev import bus_phev_weights
from .technology_catalog import Powertrain, TransportClass


def ldv_atb_prices(
    atb: pd.DataFrame, trajectory: str, weights: pd.DataFrame
) -> dict[tuple[str, Powertrain, int], float]:
    """
    Modelled vehicle price (USD 2022) of the light-duty ATB powertrains by CEUD class
    and ATB year, the mean of the ATB size classes weighted by the Ontario registered
    fleet (the `basis == "atb"` rows of `loaders.get_ldv_class_weights`), as
    `ldv_efficiencies.ldv_atb_consumption`. The plug-in hybrids are the 35 and
    50-mile extended-range ones.

    Raises
    ------
    ValueError
        If a size class lacks a powertrain in a year the others have.
    """
    P = Powertrain
    details = {
        "Gasoline ICE Vehicle (spark ignition)": P.Gasoline,
        "Diesel Conventional Compression Ignition Vehicle": P.Diesel,
        "Compressed Natural Gas Conventional Vehicle": P.CompressedNaturalGas,
        "Gasoline Power Split Hybrid Electric Vehicle": P.GasolineHybrid,
        "Gasoline Extended Range Plug-in Hybrid Electric Vehicle (35-mile electric range)": P.GasolinePlugInHybrid35,
        "Gasoline Extended Range Plug-in Hybrid Electric Vehicle (50-mile electric range)": P.GasolinePlugInHybrid50,
        "Hydrogen Fuel Cell Electric Vehicle": P.FuelCell400,
        "Battery Electric Vehicle (150-mile range)": P.BatteryElectric150,
        "Battery Electric Vehicle (200-mile range)": P.BatteryElectric200,
        "Battery Electric Vehicle (300-mile range)": P.BatteryElectric300,
        "Battery Electric Vehicle (400-mile range)": P.BatteryElectric400,
    }
    prices = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["weight_category"] == "Light Duty")
        & (atb["metric"] == "Modeled Vehicle Price (2022$)")
        & atb["detail"].isin(list(details))
    ]
    result: dict[tuple[str, Powertrain, int], float] = {}
    for ceud, group in weights.loc[weights["basis"] == "atb"].groupby("ceud_class"):
        stock = group.set_index("vehicle_class")["fit_active_stock"].astype(float)
        share = stock / stock.sum()
        mine = prices.loc[prices["vehicle_class"].isin(list(share.index))]
        for (detail, year), cell in mine.groupby(["detail", "year"]):
            if sorted(cell["vehicle_class"]) != sorted(share.index):
                raise ValueError(f"ATB price {year}: {detail} lacks some {ceud} classes")
            result[(str(ceud), details[str(detail)], int(year))] = float(
                sum(share[r.vehicle_class] * r.value for r in cell.itertuples())
            )
    return result


def investment_cost_notes(manufacturing: bool) -> str:
    """Note of the road investment cost rows with an ATB price."""
    return (
        "Cars, light trucks, medium and heavy trucks, school and transit buses: NREL "
        + "ATB 2024 modelled vehicle price (USD 2022) of the vintage's projection "
        + "year, classes weighted as in the efficiencies, in CAD of the model currency "
        + "year"
        + (
            ", divided by the retail price equivalent (manufacturing cost)"
            if manufacturing
            else " (retail price)"
        )
        + "; gasoline and natural gas medium/heavy-duty vehicles take diesel's price"
    )


def mhdv_atb_prices(
    atb: pd.DataFrame, trajectory: str, weights: dict[str, float]
) -> dict[tuple[Powertrain, int], float]:
    """
    Modelled vehicle price (USD 2022) of each medium and heavy-duty powertrain in
    each ATB year: the mean over the ATB classes of `weights` (summing to 1). The ATB
    has no gasoline or natural gas truck or bus, which take the diesel one's price
    (as the previous module).

    Raises
    ------
    ValueError
        If a class lacks a powertrain in a year the others have.
    """
    P = Powertrain
    details = {
        "Diesel ICE Vehicle": [P.Diesel, P.Gasoline, P.CompressedNaturalGas],
        "Diesel Parallel Hybrid Electric Vehicle": [P.DieselHybrid],
        "Diesel Series Plug-in Hybrid Electric Vehicle": [P.DieselPlugInHybrid],
        "Battery Electric Vehicle": [P.BatteryElectric],
        "Hydrogen Fuel Cell Electric Vehicle": [P.FuelCell],
        "Hydrogen Fuel Cell Hybrid Electric Vehicle": [P.FuelCellHybrid],
    }
    prices = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["weight_category"] == "Medium/Heavy Duty")
        & (atb["metric"] == "Modeled Vehicle Price (2022$)")
        & atb["detail"].isin(list(details))
        & atb["vehicle_class"].isin(list(weights))
    ]
    result: dict[tuple[Powertrain, int], float] = {}
    for (detail, year), cell in prices.groupby(["detail", "year"]):
        if sorted(cell["vehicle_class"]) != sorted(weights):
            raise ValueError(f"ATB price {year}: {detail} lacks some of {sorted(weights)}")
        price = sum(weights[r.vehicle_class] * r.value for r in cell.itertuples())
        for powertrain in details[str(detail)]:
            result[(powertrain, int(year))] = float(price)
    return result


def mhdv_prices_by_class(
    atb: pd.DataFrame,
    trajectory: str,
    truck_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    provinces: list[CANOEProvince],
) -> dict[tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]]:
    """
    `mhdv_atb_prices` of every truck class and province (weights of
    `efficiencies.truck_class_weights`) and of the school and transit buses, the same
    in every province (`phev.bus_phev_weights`).
    """
    result = {
        key: mhdv_atb_prices(atb, trajectory, weights)
        for key, weights in truck_weights.items()
    }
    for transport_class, weights in bus_phev_weights().items():
        prices = mhdv_atb_prices(atb, trajectory, weights)
        for province in provinces:
            result[(province, transport_class)] = prices
    return result


def price_at(points: dict[int, float], year: int) -> float:
    """The price in `year`, linearly interpolated between the ATB years `points`.

    >>> price_at({2025: 10.0, 2030: 20.0}, 2026)
    12.0

    Raises
    ------
    ValueError
        If `year` is outside the ATB years.
    """
    years = sorted(points)
    if not years or not years[0] <= year <= years[-1]:
        raise ValueError(f"No ATB price in {year} (ATB years {years})")
    return float(np.interp(year, years, [points[y] for y in years]))


def ldv_price(
    prices: dict[tuple[str, Powertrain, int], float],
    market: str,
    powertrain: Powertrain,
    year: int,
) -> float | None:
    """The price of a light-duty powertrain of a CEUD class in `year` (`price_at`),
    or None if the ATB has none."""
    points = {y: v for (m, t, y), v in prices.items() if m == market and t == powertrain}
    return price_at(points, year) if points else None


def road_investment_costs(
    keys: pd.DataFrame,
    ldv_prices: dict[tuple[str, Powertrain, int], float],
    mhdv_prices: dict[tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]],
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
    projection_years: dict[int, int],
    conversion: float,
    retail_price_equivalent: tuple[float, float] | None,
) -> pd.DataFrame:
    """
    Investment cost (M$ per thousand vehicles) of the new vintages of `keys` of the
    classes with an ATB price: the price of the vintage's projection year (`price_at`)
    times `conversion` over 1000, divided by the retail price equivalent if given. The
    plug-in archetypes (`GSL_PHEV_REP`, `BEV_REP`) cost the mean of their ranges
    weighted by `range_shares`.

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`; the rows
      of other classes, powertrains without a price (intercity buses, motorcycles, the
      existing stock) are left out
    - ldv_prices, mhdv_prices: see `ldv_atb_prices`, `mhdv_prices_by_class`
    - range_shares: see `ev_ranges.omega_range_shares`
    - projection_years: calendar year of each model period
    - conversion: from USD 2022 to CAD of the model currency year
    - retail_price_equivalent: (light duty, medium and heavy duty), or None for
      retail prices

    Returns `keys`' kept rows with a `cost` column.

    Raises
    ------
    ValueError
        If a technology has no price in its year.
    """
    P = Powertrain
    archetypes = {
        P.GasolinePlugInHybridArchetype: "PHEV",
        P.BatteryElectricArchetype: "BEV",
    }
    rows = []
    for r in keys.itertuples():
        if r.vintage not in projection_years:
            continue
        year = projection_years[r.vintage]
        c, p = r.transport_class, r.powertrain
        if c in LDV_CLASSES:
            market = ceud_class(c)
            if p in archetypes:
                price = 0.0
                for q, share in range_shares[(market, archetypes[p])].items():
                    if share == 0:
                        continue
                    own = ldv_price(ldv_prices, market, q, year)
                    if own is None:
                        raise ValueError(f"No ATB price for {c.value} {q.value}")
                    price += share * own
            else:
                price = ldv_price(ldv_prices, market, p, year)
                if price is None:
                    continue
        elif (r.region, c) in mhdv_prices:
            points = {y: v for (t, y), v in mhdv_prices[(r.region, c)].items() if t == p}
            if not points:
                continue
            price = price_at(points, year)
        else:
            continue
        rows.append((r.region, c, p, r.vintage, price * conversion / 1000))
    retail = pd.DataFrame(
        rows, columns=["region", "transport_class", "powertrain", "vintage", "cost"]
    )
    if retail_price_equivalent is None:
        return retail
    return manufacturing_costs(retail, *retail_price_equivalent)
