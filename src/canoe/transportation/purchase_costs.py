"""
Investment cost of the new road vehicles.

Cars, light trucks, medium and heavy trucks, and school and transit buses take the
NREL ATB: a modelled retail price of each class and powertrain in some years. A class
of the model takes the mean of the ATB classes that stand for it (the weights of its
efficiency), a vintage the price of its projection year (linear between ATB years),
converted to CAD of the model currency year and, if the options give a retail price
equivalent, divided by it to get the manufacturing cost (see
`costs.manufacturing_costs`).

Motorcycles take the GCAM purchase price and intercity buses the EPRI US-REGEN one,
the same way but always as they are (the retail price equivalent is the ATB's, as the
previous module).

The model's unit is M$ per thousand vehicles, so dollars per vehicle over 1000.
"""

import numpy as np
import pandas as pd

from canoe.common import CANOEProvince

from .costs import manufacturing_costs
from .ldv_efficiencies import LDV_CLASSES, ceud_class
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
    prices = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["segment"] == "light")
        & (atb["metric"] == "price")
    ]
    result: dict[tuple[str, Powertrain, int], float] = {}
    for ceud, group in weights.loc[weights["basis"] == "atb"].groupby("ceud_class"):
        stock = group.set_index("vehicle_class")["fit_active_stock"].astype(float)
        share = stock / stock.sum()
        mine = prices.loc[prices["vehicle_class"].isin(list(share.index))]
        for (powertrain, year), cell in mine.groupby(["powertrain", "year"]):
            if sorted(cell["vehicle_class"]) != sorted(share.index):
                raise ValueError(
                    f"ATB price {year}: {powertrain.value} lacks some {ceud} classes"
                )
            result[(str(ceud), powertrain, int(year))] = float(
                sum(share[r.vehicle_class] * r.value for r in cell.itertuples())
            )
    return result


def investment_cost_notes(manufacturing: bool) -> str:
    """Note of the road investment cost rows."""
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
        + "; gasoline and natural gas medium/heavy-duty vehicles take diesel's price. "
        + "Motorcycles: GCAM purchase price (USD 2005); intercity buses: EPRI US-REGEN "
        + "v2025 purchase cost (USD 2023), gasoline at the combustion (diesel) price, "
        + "diesel hybrid at diesel times the ATB transit bus hybrid/diesel ratio; both "
        + "retail, in CAD of the model currency year"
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
    proxies = {
        Powertrain.Diesel: [
            Powertrain.Diesel,
            Powertrain.Gasoline,
            Powertrain.CompressedNaturalGas,
        ]
    }
    prices = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["segment"] == "medium_heavy")
        & (atb["metric"] == "price")
        & atb["vehicle_class"].isin(list(weights))
    ]
    result: dict[tuple[Powertrain, int], float] = {}
    for (powertrain, year), cell in prices.groupby(["powertrain", "year"]):
        if sorted(cell["vehicle_class"]) != sorted(weights):
            raise ValueError(
                f"ATB price {year}: {powertrain.value} lacks some of {sorted(weights)}"
            )
        price = sum(weights[r.vehicle_class] * r.value for r in cell.itertuples())
        for p in proxies.get(powertrain, [powertrain]):
            result[(p, int(year))] = float(price)
    return result


def mhdv_prices_by_class(
    atb: pd.DataFrame,
    trajectory: str,
    heavy_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
) -> dict[tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]]:
    """
    `mhdv_atb_prices` of every truck and bus class and province, with their ATB class
    weights (`atb_classes.with_bus_weights`).
    """
    return {
        key: mhdv_atb_prices(atb, trajectory, weights)
        for key, weights in heavy_weights.items()
    }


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
    points = {
        y: v for (m, t, y), v in prices.items() if m == market and t == powertrain
    }
    return price_at(points, year) if points else None


def road_investment_costs(
    keys: pd.DataFrame,
    ldv_prices: dict[tuple[str, Powertrain, int], float],
    mhdv_prices: dict[
        tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]
    ],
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
            points = {
                y: v for (t, y), v in mhdv_prices[(r.region, c)].items() if t == p
            }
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


def price_points(prices: pd.DataFrame) -> dict[Powertrain, dict[int, float]]:
    """The price of each powertrain by year of a GCAM or REGEN price frame (see
    `loaders.get_gcam_motorcycle_price`, `loaders.get_regen_intercity_price`)."""
    points: dict[Powertrain, dict[int, float]] = {}
    for r in prices.itertuples():
        points.setdefault(r.powertrain, {})[int(r.year)] = float(r.value)
    return points


def price_basis(prices: pd.DataFrame) -> tuple[str, int]:
    """
    Currency and year of a GCAM or REGEN price frame.

    Raises
    ------
    ValueError
        If the prices have more than one basis.
    """
    basis = set(zip(prices["currency"], prices["currency_year"].astype(int)))
    if len(basis) != 1:
        raise ValueError(f"Prices with {len(basis)} currency bases: {basis}")
    return next(iter(basis))


def intercity_price(
    intercity: dict[Powertrain, dict[int, float]],
    transit: dict[tuple[Powertrain, int], float],
    powertrain: Powertrain,
    year: int,
) -> float | None:
    """
    REGEN price of an intercity bus powertrain in `year` (`price_at`), or None if
    REGEN has none. REGEN has one combustion price (diesel's), which the gasoline bus
    takes too; the diesel hybrid is the diesel one times the ATB transit bus hybrid
    over diesel price (as the previous module).

    params:
    - intercity: see `price_points`
    - transit: the ATB transit bus prices of the province (see `mhdv_prices_by_class`)

    Raises
    ------
    ValueError
        If `year` is outside the REGEN or ATB years.
    """
    P = Powertrain
    if powertrain == P.DieselHybrid:
        diesel = intercity_price(intercity, transit, P.Diesel, year)
        atb = {
            q: {y: v for (t, y), v in transit.items() if t == q}
            for q in (P.Diesel, P.DieselHybrid)
        }
        if diesel is None or not all(atb.values()):
            return None
        return (
            diesel * price_at(atb[P.DieselHybrid], year) / price_at(atb[P.Diesel], year)
        )
    source = P.Diesel if powertrain == P.Gasoline else powertrain
    if source not in intercity:
        return None
    return price_at(intercity[source], year)


def gcam_regen_investment_costs(
    keys: pd.DataFrame,
    motorcycle: dict[Powertrain, dict[int, float]],
    intercity: dict[Powertrain, dict[int, float]],
    mhdv_prices: dict[
        tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]
    ],
    projection_years: dict[int, int],
    motorcycle_conversion: float,
    intercity_conversion: float,
) -> pd.DataFrame:
    """
    Investment cost (M$ per thousand vehicles) of the new motorcycles (GCAM) and
    intercity buses (REGEN, see `intercity_price`): the price of the vintage's
    projection year (`price_at`) times the source's conversion to CAD of the model
    currency year, over 1000. No retail price equivalent: the prices stay retail.

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`; the rows
      of other classes and the existing stock are left out
    - motorcycle, intercity: see `price_points`
    - mhdv_prices: see `mhdv_prices_by_class` (the transit buses' ATB prices)
    - projection_years: calendar year of each model period

    Returns `keys`' kept rows with a `cost` column.

    Raises
    ------
    ValueError
        If a technology has no price, or none in its year.
    """
    rows = []
    for r in keys.itertuples():
        if r.vintage not in projection_years:
            continue
        year = projection_years[r.vintage]
        c, p = r.transport_class, r.powertrain
        if c == TransportClass.Motorcycles:
            price = price_at(motorcycle[p], year) if p in motorcycle else None
            conversion = motorcycle_conversion
        elif c == TransportClass.IntercityBuses:
            transit = mhdv_prices[(r.region, TransportClass.TransitBuses)]
            price = intercity_price(intercity, transit, p, year)
            conversion = intercity_conversion
        else:
            continue
        if price is None:
            raise ValueError(f"No purchase price for {c.value} {p.value}")
        rows.append((r.region, c, p, r.vintage, price * conversion / 1000))
    return pd.DataFrame(
        rows, columns=["region", "transport_class", "powertrain", "vintage", "cost"]
    )
