"""
Survival of the road vehicles: the share of a vintage still on the road at each age,
from a source curve (EPA MOVES, NHTSA/NEMS), and the lifetimes taken from it.
"""

from math import ceil, log

import pandas as pd

from canoe.common import CANOEProvince

from .technology_catalog import TransportClass, VehicleTechnology


def survival_with_tail(
    curve: pd.Series, threshold: float, max_age: int | None
) -> pd.Series:
    """
    `curve` extended until no vehicle survives. Source curves stop at an age where
    some vehicles still survive (e.g. 2% of cars at 30 years), but Temoa needs the
    curve to end at 0 (the vintage's lifetime). Past the source, vehicles keep
    retiring at its last annual rate (survival × last retention each year) until the
    share is at most `threshold`, and none survive the next year. `max_age`, if
    given, ends the curve earlier (0 at that age); without it a curve that stops
    retiring can't end.

    Shares below 1e-4 end the curve where they appear (Temoa treats them as 0).

    params:
    - curve: share (0-1) surviving at each age (index), every year from 0, starting
      at 1 and never increasing
    - threshold: `[lifetimes] tail_survival_threshold`
    - max_age: `[lifetimes] survival_curve_max_age`

    Returns the curve by age, every year from 0 to its last age (0).

    Raises
    ------
    ValueError
        If `curve` doesn't start at 1 at age 0, has gaps or increases, or can't end
        (it stops retiring and there is no `max_age`).

    >>> curve = pd.Series([1.0, 0.5, 0.25], index=[0, 1, 2])
    >>> survival_with_tail(curve, 0.1, None).to_dict()
    {0: 1.0, 1: 0.5, 2: 0.25, 3: 0.125, 4: 0.0625, 5: 0.0}
    >>> survival_with_tail(curve, 0.1, 4).to_dict()
    {0: 1.0, 1: 0.5, 2: 0.25, 3: 0.125, 4: 0.0}
    """
    temoa_zero = 1e-4
    curve = curve.sort_index()
    ages = [int(age) for age in curve.index]
    if ages != list(range(len(ages))) or curve.iloc[0] != 1:
        raise ValueError(
            f"Survival curve must start at 1 at age 0 and give every year: {curve.to_dict()}"
        )
    if (curve.diff().dropna() > 0).any():
        raise ValueError(f"Survival curve increases: {curve.to_dict()}")

    last_age, last = ages[-1], float(curve.iloc[-1])
    retention = (
        last / float(curve.iloc[-2]) if len(curve) > 1 and curve.iloc[-2] else None
    )
    if last == 0:
        end = last_age
    elif last <= threshold:
        end = last_age + 1
    elif retention is not None and 0 < retention < 1:
        # years of retiring at the last rate until at most `threshold` survive
        years = max(1, ceil(log(threshold / last) / log(retention)))
        if last * retention**years > threshold:
            years += 1
        end = last_age + years + 1
    elif max_age is not None:
        end = max_age
    else:
        raise ValueError(
            f"Survival curve stops retiring at {last} at age {last_age}: set "
            + "survival_curve_max_age to end it"
        )
    if max_age is not None:
        end = min(end, max_age)

    survival = {age: float(curve[age]) for age in ages if age < end}
    for age in range(last_age + 1, end):
        share = last * (retention or 1.0) ** (age - last_age)
        if share < temoa_zero:
            end = age
            break
        survival[age] = share
    if any(share < temoa_zero for share in survival.values()):
        raise ValueError(
            f"Survival curve below {temoa_zero} before its end (Temoa reads it as 0): "
            + "set an earlier survival_curve_max_age"
        )
    survival[end] = 0.0
    return pd.Series(survival)


def median_lifetime(curve: pd.Series) -> int:
    """
    The fixed lifetime of a class when survival curves are off: the first age at
    which at most half of a vintage survives.

    >>> median_lifetime(pd.Series([1.0, 0.8, 0.5, 0.2, 0.0]))
    2
    """
    return int(curve.loc[curve <= 0.5].index[0])


def survival_curves(
    curves: dict[TransportClass, pd.Series],
    technologies: list[VehicleTechnology],
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
) -> pd.DataFrame:
    """
    The `survival_curve` frame of `VehicleParameters`: the curve of its class (see
    `survival_with_tail`) for every vintage of the technologies of the classes in
    `curves`, in every province. Each existing vintage retires as one cohort built
    in its year.

    Returns columns `region`, `transport_class`, `powertrain`, `vintage`, `age` and
    `fraction`.
    """
    rows = [
        (region, t.transport_class, t.powertrain, vintage, int(age), float(fraction))
        for t in technologies
        if t.transport_class in curves
        for region in provinces
        for vintage in (existing_periods if t.existing else model_periods)
        for age, fraction in curves[t.transport_class].items()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "region",
            "transport_class",
            "powertrain",
            "vintage",
            "age",
            "fraction",
        ],
    )


def survival_from_annual_rates(rates: pd.Series) -> pd.Series:
    """
    Survival curve (share of a cohort alive by age) from annual survival rates, the
    form of EPA MOVES: the rate at age a is the share of the vehicles of age a that
    reach a + 1, so a cohort starts whole at age 0 and survives to each age by the
    product of the rates of the ages before it. The curve ends one year after the
    last rate.

    params:
    - rates: annual survival rate (0-1) by age (index), every year from 0

    >>> survival_from_annual_rates(pd.Series([1.0, 0.9, 0.5])).round(3).to_dict()
    {0: 1.0, 1: 1.0, 2: 0.9, 3: 0.45}
    """
    rates = rates.sort_index()
    if [int(a) for a in rates.index] != list(range(len(rates))):
        raise ValueError(
            f"Annual survival rates must give every age from 0: {rates.to_dict()}"
        )
    survival = rates.cumprod()
    return pd.concat(
        [pd.Series([1.0], index=[0]), survival.set_axis(survival.index + 1)]
    )


def survival_from_scrappage_rates(rates: pd.Series) -> pd.Series:
    """
    Survival curve from annual scrappage rates, the form of EIA NEMS: the rate at
    age a is the share of the vehicles of age a scrapped during that year, from age
    1. A cohort starts whole at age 0 and survives to each age by the product of one
    minus the rates up to it.

    params:
    - rates: annual scrappage rate (0-1) by age (index), every year from 1

    >>> survival_from_scrappage_rates(pd.Series([0.1, 0.5], index=[1, 2])).round(3).to_dict()
    {0: 1.0, 1: 0.9, 2: 0.45}
    """
    rates = rates.sort_index()
    if [int(a) for a in rates.index] != list(range(1, len(rates) + 1)):
        raise ValueError(
            f"Scrappage rates must give every age from 1: {rates.to_dict()}"
        )
    return pd.concat([pd.Series([1.0], index=[0]), (1 - rates).cumprod()])


def source_class_series(
    frame: pd.DataFrame, source_class: str, column: str
) -> pd.Series:
    """`column` of the rows of `source_class` in a survival source, by age."""
    rows = frame.loc[frame["source_class"] == source_class]
    if rows.empty:
        raise ValueError(f"No survival data for source class {source_class!r}")
    return rows.set_index("age")[column]


def class_survival_curves(
    source: str,
    moves_rates: pd.DataFrame,
    nhtsa_survival: pd.DataFrame,
    nems_scrappage: pd.DataFrame,
) -> dict[TransportClass, pd.Series]:
    """
    The source survival curve of each class with one (`has_survival_curve`), before
    its tail (see `survival_with_tail`), option `[lifetimes] survival_source`:

    - `moves`: EPA MOVES6 passenger cars (cars), light-duty trucks (passenger and
      freight light trucks), heavy-duty vehicles (medium and heavy trucks: MOVES has
      one curve for buses, single-unit and combination trucks, so medium trucks
      retire as heavy ones).
    - `nhtsa_nems`: NHTSA CAFE cars (cars) and class 2b/3 trucks (medium trucks),
      EIA NEMS class 7-8 scrappage (heavy trucks). Light trucks would weight the NHTSA
      vans/SUVs and pickups by the light-duty class mix (MTO registrations), which
      comes with the efficiency card.

    params:
    - moves_rates: columns `source_class`, `age`, `rate`, see
      `loaders.get_moves_survival_rates`
    - nhtsa_survival: columns `source_class`, `age`, `survival`, see
      `loaders.get_nhtsa_survival`
    - nems_scrappage: columns `source_class`, `age`, `rate`, see
      `loaders.get_nems_scrappage_rates`

    Raises
    ------
    ValueError
        If a source class is missing, or for `nhtsa_nems` (light trucks not yet
        available).
    """
    C = TransportClass
    if source == "moves":
        cars = "Passenger Cars"
        light_trucks = "Light-duty Trucks (Passenger and Light Commercial)"
        heavy_duty = (
            "Heavy-duty Vehicles (Buses, Single Unit Trucks and Combination Trucks)"
        )
        return {
            transport_class: survival_from_annual_rates(
                source_class_series(moves_rates, source_class, "rate")
            )
            for transport_class, source_class in [
                (C.Cars, cars),
                (C.PassengerLightTrucks, light_trucks),
                (C.FreightLightTrucks, light_trucks),
                (C.MediumTrucks, heavy_duty),
                (C.HeavyTrucks, heavy_duty),
            ]
        }
    if source == "nhtsa_nems":
        raise ValueError(
            "survival_source = 'nhtsa_nems' needs the light-duty class mix (MTO) to "
            + "weight the NHTSA light-truck curves; not available yet, use 'moves'"
        )
    raise ValueError(f"Unknown survival source {source!r}")
