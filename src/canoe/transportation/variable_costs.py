"""
Variable cost of the road vehicles: maintenance and repair per vehicle-km, in M$ per
billion passenger-km (or tonne-km), by period and vintage.

- Cars and light trucks: Burnham et al. (2021) repair and maintenance per mile, as the
  NREL ATB carries it. Repair grows with the vehicle's age (held after the last age
  of the table) and with its retail price; each ATB size class takes its own price,
  then the classes are weighted as in the efficiencies.
- Medium and heavy trucks, transit buses: ANL BEAN maintenance per mile, powertrain
  multiplier × (a × age + b), over the ATB classes of the efficiency, each class
  taking the BEAN class that stands for it.
- School and intercity buses: BEAN has none; they take the transit bus's cost times
  their purchase price over the transit bus's (the previous module's maintenance to
  capital cost ratio).
- Motorcycles: GCAM yearly maintenance of the vintage's year over the distance a
  motorcycle drives in a year.

A cost per mile becomes a cost per passenger-km over the base year's load (passengers
or tonnes per vehicle, `per_passenger_km`). The age of a vintage in a period is the period's projection year minus
the vintage's last year (`vintage_last_year`). Existing vintages older than the
sources take the first year's prices.
"""

import math

import numpy as np
import pandas as pd

from canoe.common import CANOEProvince

from .ldv_efficiencies import LDV_CLASSES, ceud_class
from .purchase_costs import intercity_price
from .technology_catalog import Powertrain, TransportClass


def vintage_last_year(
    vintage: int,
    existing_periods: list[int],
    reference_year: int,
    projection_years: dict[int, int],
) -> int:
    """
    The last year of a vintage: an existing one holds the years after it up to the
    next existing period, the last up to `reference_year` (`stocks.existing_vintage`);
    a new one is its projection year.

    >>> [vintage_last_year(v, [2015, 2020], 2025, {2025: 2030}) for v in (2015, 2020, 2025)]
    [2020, 2025, 2030]
    """
    if vintage in projection_years:
        return projection_years[vintage]
    later = [p for p in existing_periods if p > vintage]
    return later[0] if later else reference_year


def price_from(points: dict[int, float], year: int) -> float:
    """The value in `year`, linear between the source years; years before the first
    take the first value (existing vehicles older than the source).

    >>> price_from({2023: 10.0, 2025: 20.0}, 2010), price_from({2023: 10.0, 2025: 20.0}, 2024)
    (10.0, 15.0)

    Raises
    ------
    ValueError
        If the source has no value or `year` is after its last year.
    """
    years = sorted(points)
    if not years or year > years[-1]:
        raise ValueError(f"No value in {year} (source years {years})")
    return float(np.interp(max(year, years[0]), years, [points[y] for y in years]))


def per_passenger_km(per_mile: float, load: float) -> float:
    """M$ per billion passenger-km (or tonne-km) of a cost per vehicle-mile with
    `load` passengers (or tonnes) per vehicle.

    >>> round(per_passenger_km(1.609344, 2.0), 6)
    500.0
    """
    mile = 1.609344  # km
    return per_mile / (mile * load) * 1000


def loads_at(
    load: pd.DataFrame, year: int
) -> dict[tuple[CANOEProvince, TransportClass], float]:
    """The load (passengers or tonnes per vehicle) of each province and class in
    `year`, from `efficiencies.road_load_factors`."""
    rows = load.loc[load["year"] == year]
    return {(r.region, r.transport_class): float(r.load) for r in rows.itertuples()}


def atb_class_prices(
    atb: pd.DataFrame, trajectory: str
) -> dict[tuple[str, Powertrain], dict[int, float]]:
    """The light-duty ATB retail price (USD) of each size class and powertrain by
    year, from `loaders.get_atb_vehicles`."""
    rows = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["segment"] == "light")
        & (atb["metric"] == "price")
    ]
    prices: dict[tuple[str, Powertrain], dict[int, float]] = {}
    for r in rows.itertuples():
        prices.setdefault((r.vehicle_class, r.powertrain), {})[int(r.year)] = float(
            r.value
        )
    return prices


def burnham_cost_per_mile(
    age: int,
    powertrain: Powertrain,
    class_prices: dict[str, float],
    class_weights: dict[str, float],
    burnham: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> float:
    """
    Burnham repair and maintenance (USD per mile) of a light-duty powertrain at
    `age`: the mean over the size classes of `class_weights` (summing to 1) of
    class multiplier × powertrain multiplier × baseline repair of the age × exp(2e-5
    × the class's retail price), plus the powertrain's maintenance. The price
    coefficient (per USD) is Burnham's; ages past the table take its last age.

    params:
    - class_prices: the retail price (USD) of each class
    - burnham: see `loaders.get_burnham_ldv_maintenance`

    Raises
    ------
    ValueError
        If the powertrain or a class has no Burnham coefficient.
    """
    baseline, classes, powertrains = burnham
    by_age = baseline.set_index("age")["value"]
    repair_age = by_age[min(age, int(by_age.index.max()))]
    class_multiplier = classes.set_index("vehicle_class")["multiplier"]
    own = powertrains.loc[powertrains["powertrain"] == powertrain]
    if len(own) != 1 or not set(class_weights) <= set(class_multiplier.index):
        raise ValueError(
            f"No Burnham coefficients for {powertrain.value} {sorted(class_weights)}"
        )
    multiplier, maintenance = (
        float(own["multiplier"].iloc[0]),
        float(own["maintenance"].iloc[0]),
    )
    repair = sum(
        weight
        * class_multiplier[name]
        * multiplier
        * repair_age
        * math.exp(2e-5 * class_prices[name])
        for name, weight in class_weights.items()
    )
    return float(repair + maintenance)


def ldv_variable_costs(
    keys: pd.DataFrame,
    class_prices: dict[tuple[str, Powertrain], dict[int, float]],
    weights: pd.DataFrame,
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
    burnham: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    loads: dict[tuple[CANOEProvince, TransportClass], float],
    existing_periods: list[int],
    reference_year: int,
    projection_years: dict[int, int],
    conversion: float,
) -> pd.DataFrame:
    """
    Variable cost (M$ per billion passenger-km or tonne-km) of the light-duty rows of
    `keys` (see the module docstring). Each class's retail price is the ATB's of the
    vintage's last year. The existing plug-in hybrids and battery-electric vehicles
    and the archetypes cost the mean of their ranges weighted by `range_shares`.

    params:
    - keys: columns `region`, `transport_class`, `powertrain`, `vintage` and `period`
    - class_prices: see `atb_class_prices`
    - weights: see `loaders.get_ldv_class_weights` (the `basis == "atb"` rows)
    - range_shares: see `ev_ranges.omega_range_shares`
    - burnham: see `loaders.get_burnham_ldv_maintenance`
    - loads: see `loads_at` (the base year)
    - conversion: from Burnham's dollars to CAD of the model currency year

    Raises
    ------
    ValueError
        If a powertrain has no Burnham coefficient or price, or a class no load.
    """
    P = Powertrain
    families = {
        P.GasolinePlugInHybrid: "PHEV",
        P.GasolinePlugInHybridArchetype: "PHEV",
        P.BatteryElectric: "BEV",
        P.BatteryElectricArchetype: "BEV",
    }
    atb = weights.loc[weights["basis"] == "atb"]
    shares = {
        market: dict(
            zip(
                group["vehicle_class"],
                group["fit_active_stock"] / group["fit_active_stock"].sum(),
            )
        )
        for market, group in atb.groupby("ceud_class")
    }
    rows = []
    for r in keys.itertuples():
        c, p = r.transport_class, r.powertrain
        if c not in LDV_CLASSES:
            continue
        market = ceud_class(c)
        last = vintage_last_year(
            r.vintage, existing_periods, reference_year, projection_years
        )
        age = projection_years[r.period] - last
        parts = (
            {q: s for q, s in range_shares[(market, families[p])].items() if s > 0}
            if p in families
            else {p: 1.0}
        )
        per_mile = 0.0
        for q, share in parts.items():
            prices = {}
            for name in shares[market]:
                if (name, q) not in class_prices:
                    raise ValueError(f"No ATB price for {name} {q.value}")
                prices[name] = price_from(class_prices[(name, q)], last)
            per_mile += share * burnham_cost_per_mile(
                age, q, prices, shares[market], burnham
            )
        cost = per_passenger_km(per_mile * conversion, loads[(r.region, c)])
        rows.append((r.region, c, p, r.vintage, r.period, cost))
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


def bean_class(gvwr_class: int, vocation: str) -> tuple[int, str]:
    """
    The BEAN class (see `loaders.get_bean_maintenance`) an ATB medium or heavy-duty
    class takes (the previous module's choice): the class 8 haul and transit classes
    their own, school buses the transit bus, other classes 2 to 5 the class 4 box
    truck and 6 to 7 the class 6 one.

    >>> bean_class(3, "school"), bean_class(7, "other")
    ((8, 'transit'), (6, 'other'))

    Raises
    ------
    ValueError
        If no BEAN class stands for it (class 8 refuse or vocational trucks).
    """
    if vocation == "school":
        return 8, "transit"
    if gvwr_class == 8 and vocation in ("regional_haul", "long_haul", "transit"):
        return 8, vocation
    if gvwr_class <= 5:
        return 4, "other"
    if gvwr_class <= 7:
        return 6, "other"
    raise ValueError(f"No BEAN class for class {gvwr_class} {vocation}")


def bean_cost_per_mile(
    age: int,
    powertrain: Powertrain,
    weights: dict[str, float],
    classes: pd.DataFrame,
    bean: pd.DataFrame,
) -> float:
    """
    BEAN maintenance (USD per mile) of a medium or heavy-duty powertrain at `age`:
    the mean over the ATB classes of `weights` (summing to 1) of multiplier × (a ×
    age + b) of their BEAN class (`bean_class`). Gasoline and natural gas vehicles
    take the conventional (diesel) one.

    params:
    - classes: see `atb_classes.medium_heavy_classes`
    - bean: see `loaders.get_bean_maintenance`

    Raises
    ------
    ValueError
        If a BEAN class lacks the powertrain.
    """
    P = Powertrain
    source = (
        P.Diesel if powertrain in (P.Gasoline, P.CompressedNaturalGas) else powertrain
    )
    gvwr = classes.set_index("vehicle_class")[["gvwr_class", "vocation"]]
    table = bean.set_index(["gvwr_class", "vocation", "powertrain"])
    total = 0.0
    for name, weight in weights.items():
        key = (
            *bean_class(int(gvwr.loc[name, "gvwr_class"]), gvwr.loc[name, "vocation"]),
            source,
        )
        if key not in table.index:
            raise ValueError(f"No BEAN maintenance for {key}")
        row = table.loc[key]
        total += weight * row["multiplier"] * (row["a"] * age + row["b"])
    return float(total)


def mhdv_variable_costs(
    keys: pd.DataFrame,
    classes: pd.DataFrame,
    bean: pd.DataFrame,
    heavy_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    mhdv_prices: dict[
        tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]
    ],
    intercity: dict[Powertrain, dict[int, float]],
    loads: dict[tuple[CANOEProvince, TransportClass], float],
    existing_periods: list[int],
    reference_year: int,
    projection_years: dict[int, int],
    conversions: tuple[float, float, float],
) -> pd.DataFrame:
    """
    Variable cost (M$ per billion passenger-km or tonne-km) of the truck and bus rows
    of `keys` (see the module docstring). Trucks and transit buses take
    `bean_cost_per_mile` over their ATB classes; school and intercity buses the
    transit bus's times their retail price over the transit bus's, both of the
    vintage's last year and in CAD.

    params:
    - keys: columns `region`, `transport_class`, `powertrain`, `vintage` and `period`
    - classes: see `atb_classes.medium_heavy_classes`
    - bean: see `loaders.get_bean_maintenance`
    - heavy_weights: see `atb_classes.with_bus_weights`
    - mhdv_prices: see `purchase_costs.mhdv_prices_by_class`
    - intercity: see `purchase_costs.price_points` (REGEN)
    - loads: see `loads_at` (the base year)
    - conversions: to CAD of the model currency year from BEAN's, the ATB's and
      REGEN's dollars

    Raises
    ------
    ValueError
        If a technology has no BEAN coefficient or price, or a class no load.
    """
    C = TransportClass
    bean_conversion, atb_conversion, regen_conversion = conversions
    rows = []
    for r in keys.itertuples():
        c, p = r.transport_class, r.powertrain
        if c not in (
            C.MediumTrucks,
            C.HeavyTrucks,
            C.TransitBuses,
            C.SchoolBuses,
            C.IntercityBuses,
        ):
            continue
        last = vintage_last_year(
            r.vintage, existing_periods, reference_year, projection_years
        )
        age = projection_years[r.period] - last
        own = C.TransitBuses if c in (C.SchoolBuses, C.IntercityBuses) else c
        per_mile = bean_cost_per_mile(
            age, p, heavy_weights[(r.region, own)], classes, bean
        )
        ratio = 1.0
        if c != own:
            transit = mhdv_prices[(r.region, C.TransitBuses)]
            transit_price = (
                price_from({y: v for (t, y), v in transit.items() if t == p}, last)
                * atb_conversion
            )
            if c == C.SchoolBuses:
                school = mhdv_prices[(r.region, C.SchoolBuses)]
                price = price_from(
                    {y: v for (t, y), v in school.items() if t == p}, last
                )
                ratio = price * atb_conversion / transit_price
            else:
                year = max(last, min(min(v) for v in intercity.values()))
                price = intercity_price(intercity, transit, p, year)
                if price is None:
                    raise ValueError(f"No REGEN price for intercity buses {p.value}")
                ratio = price * regen_conversion / transit_price
        cost = per_passenger_km(
            per_mile * bean_conversion * ratio, loads[(r.region, c)]
        )
        rows.append((r.region, c, p, r.vintage, r.period, cost))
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


def motorcycle_variable_costs(
    keys: pd.DataFrame,
    maintenance: dict[Powertrain, dict[int, float]],
    distance: dict[CANOEProvince, float],
    loads: dict[tuple[CANOEProvince, TransportClass], float],
    existing_periods: list[int],
    reference_year: int,
    projection_years: dict[int, int],
    conversion: float,
) -> pd.DataFrame:
    """
    Variable cost (M$ per billion passenger-km) of the motorcycle rows of `keys`: the
    GCAM yearly maintenance of the vintage's last year over the passenger-km a
    motorcycle gives in a year (base year distance × load), the same in every period.

    params:
    - maintenance: see `purchase_costs.price_points` (GCAM maintenance)
    - distance: km a motorcycle drives in the base year, by province (CEUD)
    - loads: see `loads_at` (the base year)
    - conversion: from GCAM's dollars to CAD of the model currency year

    Raises
    ------
    ValueError
        If a powertrain has no GCAM maintenance.
    """
    rows = []
    for r in keys.itertuples():
        if r.transport_class != TransportClass.Motorcycles:
            continue
        if r.powertrain not in maintenance:
            raise ValueError(
                f"No GCAM maintenance for motorcycles {r.powertrain.value}"
            )
        last = vintage_last_year(
            r.vintage, existing_periods, reference_year, projection_years
        )
        yearly = price_from(maintenance[r.powertrain], last) * conversion
        passenger_km = distance[r.region] * loads[(r.region, r.transport_class)]
        rows.append(
            (
                r.region,
                r.transport_class,
                r.powertrain,
                r.vintage,
                r.period,
                yearly / passenger_km * 1000,
            )
        )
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


def variable_cost_notes() -> str:
    """Note of the road variable cost rows."""
    return (
        "Maintenance and repair per vehicle-km over the base year's load. Cars and "
        + "light trucks: Burnham et al. (2021) via NREL ATB 2024 (USD 2020), repair "
        + "by age and ATB retail price of each size class, classes weighted as in the "
        + "efficiencies; trucks and transit buses: ANL BEAN (USD 2020), multiplier × "
        + "(a × age + b) over the ATB classes; school and intercity buses: transit "
        + "bus × purchase price over the transit bus's; motorcycles: GCAM yearly "
        + "maintenance (USD 2005) over the CEUD distance. In CAD of the model "
        + "currency year"
    )
