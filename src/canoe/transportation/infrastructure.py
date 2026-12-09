"""
EV chargers: how much they are used over the year and hour by hour.
"""

import pandas as pd
from canoe_schema.v4_0 import OperatorCode

from canoe.common import CANOEProvince

from .technology_catalog import Infrastructure


def charger_capacity_factors(
    provinces: list[CANOEProvince],
    light_duty_utilisation: float,
    medium_heavy_duty_utilisation: float,
    with_profile: bool,
) -> pd.DataFrame:
    """
    Annual capacity factor limits of the chargers (options `[chargers]`): exactly
    the medium/heavy-duty utilisation; for the light-duty chargers, exactly their
    utilisation without a charging profile. With one they have no annual limit: the
    profile pins their charging day by day through seasonal limits instead (see
    `charging_seasonal_floors`).

    Returns columns `region`, `infrastructure`, `operator` and `factor`, the
    `capacity_factor` frame of `InfrastructureParameters`.

    >>> factors = charger_capacity_factors([CANOEProvince.ONTARIO], 0.2, 0.3, False)
    >>> [(row.infrastructure.value, row.operator.value, row.factor) for row in factors.itertuples()]
    [('LDV_CHRG', 'e', 0.2), ('MHDV_CHRG', 'e', 0.3)]
    >>> len(charger_capacity_factors([CANOEProvince.ONTARIO], 0.2, 0.3, True))
    1
    """
    light_duty = [] if with_profile else [(OperatorCode.E, light_duty_utilisation)]
    return pd.DataFrame(
        [
            *(
                (region, Infrastructure.LightDutyChargers, *limit)
                for region in provinces
                for limit in light_duty
            ),
            *(
                (
                    region,
                    Infrastructure.MediumHeavyDutyChargers,
                    OperatorCode.E,
                    medium_heavy_duty_utilisation,
                )
                for region in provinces
            ),
        ],
        columns=["region", "infrastructure", "operator", "factor"],
    )


def charging_seasonal_floors(
    profile: pd.DataFrame, light_duty_charging_flexibility: float
) -> pd.DataFrame:
    """
    Seasonal capacity factor floors of the light-duty chargers: `1 - flexibility`
    times the mean of the charging profile over each season (day), a floor of the
    `ge` operator of `limit_seasonal_capacity_factor`.

    How the profile pins charging: the profile caps every time slice (`profile` is
    their capacity factor) and a day's caps add up to its mean, so a floor equal to
    that mean leaves no slice below its cap and charging follows the profile exactly.
    A floor `flexibility` below it lets the model leave that share of the day's
    profile energy unused, in the slices it chooses; it can't charge more than the
    profile anywhere.

    Why seasonal and not annual: a day's own mean doesn't depend on which days the
    representative periods keep or how they are weighted, as the annual mean does,
    and each day, not just the year, has to deliver its share. Seasons are single
    days, and the time of day slices have the same duration (hourly), so the mean
    is the plain mean of the slices.

    params:
    - profile: see `charging_capacity_factors`

    Returns columns `region`, `season` and `factor`.

    >>> profile = pd.DataFrame({
    ...     "region": [CANOEProvince.ONTARIO] * 4, "season": ["D001"] * 2 + ["D002"] * 2,
    ...     "tod": ["H01", "H02"] * 2, "factor": [0.1, 0.3, 0.2, 0.2],
    ... })
    >>> charging_seasonal_floors(profile, 0.1)["factor"].round(6).tolist()
    [0.18, 0.18]
    """
    floors = profile.groupby(["region", "season"], sort=False)["factor"].mean()
    return (
        ((1 - light_duty_charging_flexibility) * floors)
        .reset_index()
        .reset_index(drop=True)
    )


def charging_capacity_factors(
    load: pd.DataFrame, light_duty_utilisation: float
) -> pd.DataFrame:
    """
    Hourly capacity factors of the light-duty chargers: the charging load of each
    region scaled so its mean over the time slices is `light_duty_utilisation`. The
    profile gives when vehicles charge, the utilisation how much of the year the
    chargers deliver.

    params:
    - load: columns `region`, `season`, `tod` and `load` (any units, e.g. kW of a
      simulated fleet), every time slice of the year

    Returns columns `region`, `season`, `tod` and `factor`, the `charging_profile`
    frame of `InfrastructureParameters`.

    Raises
    ------
    ValueError
        If a factor exceeds 1: the chargers can't deliver more than their capacity in
        an hour, so the peak is too high for the utilisation.

    >>> load = pd.DataFrame({
    ...     "region": [CANOEProvince.ONTARIO] * 2, "season": ["D001"] * 2,
    ...     "tod": ["H01", "H02"], "load": [3.0, 1.0],
    ... })
    >>> charging_capacity_factors(load, 0.2)["factor"].round(6).tolist()
    [0.3, 0.1]
    """
    mean = load.groupby("region")["load"].transform("mean")
    factors = load.assign(factor=load["load"] / mean * light_duty_utilisation)
    above = factors.loc[factors["factor"] > 1]
    if not above.empty:
        raise ValueError(
            "Charging profile above 1 (the peak hour exceeds the chargers' capacity) "
            + f"with a utilisation of {light_duty_utilisation} in "
            + ", ".join(sorted({r.short() for r in above["region"]}))
        )
    return factors[["region", "season", "tod", "factor"]].reset_index(drop=True)
