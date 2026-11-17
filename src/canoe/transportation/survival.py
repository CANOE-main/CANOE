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


def median_lifetimes(
    curves: dict[TransportClass, pd.Series], provinces: list[CANOEProvince]
) -> pd.DataFrame:
    """
    The lifetime rows (see `VehicleParameters.lifetime`) of the classes in `curves`:
    their `median_lifetime`, in every province.

    Returns columns `region`, `transport_class` and `lifetime`.
    """
    return pd.DataFrame(
        [
            (region, transport_class, float(median_lifetime(curve)))
            for region in provinces
            for transport_class, curve in curves.items()
        ],
        columns=["region", "transport_class", "lifetime"],
    )
