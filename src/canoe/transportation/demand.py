"""
Transportation demands: base-year activity projected to the model periods, and the
historical growth that extends observed series.
"""

import numpy as np
import pandas as pd

from canoe.common import CANOEProvince
from canoe.common.periods import period_end_years
from canoe.common.projections import DemandProjectionPoint, projected_growth_by_period

from .technology_catalog import TransportDemand


def pandemic_years() -> list[int]:
    """
    Years left out of every historical average and trend: the data of 2020 and 2021
    is right, but the pandemic made them abnormal (travel and ridership collapsed,
    fleets stayed), so they would distort what a normal year looks like.
    """
    return [2020, 2021]


def historical_growth_rate(series: pd.Series) -> float:
    """
    Average annual growth of `series` over its last 10 observed years (e.g.
    2013-2023): the geometric mean of the changes between consecutive years, leaving
    out every change from or to a pandemic year (see `pandemic_years`) rather than
    bridging them. Changes from or to 0 are left out too; a series ending at 0 has no
    growth.

    params:
    - series: values (positive or 0) by year (index), observed years only

    Raises
    ------
    ValueError
        If no change between consecutive years is left.

    >>> years = range(2013, 2024)
    >>> series = pd.Series([100 * 1.02 ** (y - 2013) for y in years], index=years)
    >>> series[2020] = 50.0  # the pandemic dip doesn't count
    >>> round(historical_growth_rate(series), 6)
    0.02
    """
    series = series.sort_index()
    last_year = int(series.index[-1])
    if series.iloc[-1] == 0:
        return 0.0
    history = series.loc[series.index >= last_year - 10]
    excluded = pandemic_years()
    changes = [
        np.log(history[year] / history[year - 1])
        for year in history.index
        if year - 1 in history.index
        and year not in excluded
        and year - 1 not in excluded
        and history[year] > 0
        and history[year - 1] > 0
    ]
    if not changes:
        raise ValueError(
            f"No change between consecutive years from {last_year - 10} to {last_year} "
            + "outside the pandemic to take a growth rate from"
        )
    return float(np.expm1(np.mean(changes)))


def extend_beyond_observed(
    series: pd.Series, last_year: int, extrapolate: bool
) -> pd.Series:
    """
    `series` extended from its last observed year to `last_year`: holding its last
    value, or, if `extrapolate`, growing it at its `historical_growth_rate`. Observed
    years are kept as they are; a series observed up to `last_year` is unchanged.

    params:
    - series: values by year (index), observed years only

    >>> series = pd.Series([100.0, 110.0], index=[2022, 2023])
    >>> extend_beyond_observed(series, 2025, extrapolate=False).to_dict()
    {2022: 100.0, 2023: 110.0, 2024: 110.0, 2025: 110.0}
    >>> extend_beyond_observed(series, 2025, extrapolate=True).round(1).to_dict()
    {2022: 100.0, 2023: 110.0, 2024: 121.0, 2025: 133.1}
    """
    series = series.sort_index()
    last_observed = int(series.index[-1])
    if last_observed >= last_year:
        return series
    rate = historical_growth_rate(series) if extrapolate else 0.0
    years = list(range(last_observed + 1, last_year + 1))
    extension = pd.Series(
        [series.iloc[-1] * (1 + rate) ** (year - last_observed) for year in years],
        index=years,
    )
    return pd.concat([series, extension])


def offroad_activity(energy: pd.DataFrame, intensity: pd.DataFrame) -> pd.DataFrame:
    """
    Activity of the off-road modes (air, rail, marine) by province and year: the
    province's energy use over the national energy intensity of the mode in the same
    year (PJ over MJ per passenger-km or tonne-km is billion passenger-km or
    tonne-km). CEUD publishes these modes' activity only nationally, so every
    province is assumed as efficient as the country. The off-road energy demand
    (`TransportDemand.OffRoad`, PJ) has no intensity and is passed on as it is.

    params:
    - energy: columns `region`, `demand`, `year` and `value` (PJ), see
      `loaders.ceud_offroad_energy`
    - intensity: columns `demand`, `year` and `value` (MJ per passenger-km or
      tonne-km), see `loaders.ceud_offroad_intensity`

    Returns columns `region`, `demand`, `year` and `value` (billion passenger-km or
    tonne-km; PJ for the off-road energy demand).

    Raises
    ------
    ValueError
        If a mode has energy use in a year without a national intensity.

    >>> from canoe.common import CANOEProvince
    >>> ON = CANOEProvince.ONTARIO
    >>> energy = pd.DataFrame({
    ...     "region": [ON, ON], "demand": [TransportDemand.PassengerAir, TransportDemand.OffRoad],
    ...     "year": 2023, "value": [94.29, 49.69],
    ... })
    >>> intensity = pd.DataFrame(
    ...     {"demand": [TransportDemand.PassengerAir], "year": [2023], "value": [1.26787]}
    ... )
    >>> offroad_activity(energy, intensity)["value"].round(3).tolist()
    [74.369, 49.69]
    """
    is_energy = energy["demand"].isin([TransportDemand.OffRoad])
    modes = energy.loc[~is_energy].merge(
        intensity, on=["demand", "year"], how="left", suffixes=("", "_intensity")
    )
    missing = modes.loc[modes["value_intensity"].isna()]
    if not missing.empty:
        raise ValueError(
            "No national energy intensity for "
            + ", ".join(
                sorted({f"{r.demand.name} {r.year}" for r in missing.itertuples()})
            )
        )
    modes = modes.assign(value=modes["value"] / modes["value_intensity"])
    return pd.concat(
        [modes[["region", "demand", "year", "value"]], energy.loc[is_energy]]
    ).reset_index(drop=True)


def base_year_demands(
    activity: pd.DataFrame,
    base_year: int,
    provinces: list[CANOEProvince],
    extrapolate: bool,
) -> pd.DataFrame:
    """
    The activity of every demand of `provinces` in `base_year`, the year the demands
    are projected from. A series observed only up to an earlier year is extended to
    it (`extend_beyond_observed`, option `beyond_observed_years`).

    params:
    - activity: columns `region`, `demand`, `year` and `value`, observed years, e.g.
      `loaders.ceud_road_activity` and `offroad_activity` together

    Returns columns `region`, `demand` and `value`, the `base` of `project_demands`.

    Raises
    ------
    ValueError
        If a province has no activity for a demand, or two values for a year.

    >>> ON = CANOEProvince.ONTARIO
    >>> activity = pd.DataFrame(
    ...     [(ON, d, y, 80.0 if y == 2022 else 84.2) for d in TransportDemand for y in (2022, 2023)],
    ...     columns=["region", "demand", "year", "value"],
    ... )
    >>> base_year_demands(activity, 2023, [ON], False)["value"].unique().tolist()
    [84.2]
    >>> base = base_year_demands(activity, 2024, [ON], False)
    >>> base["value"].unique().tolist()  # held at the last observed year
    [84.2]
    """
    activity = activity.loc[activity["region"].isin(provinces)]
    duplicated = activity.loc[activity.duplicated(["region", "demand", "year"])]
    if not duplicated.empty:
        raise ValueError(
            "Activity given twice for "
            + ", ".join(
                sorted(
                    {
                        f"{r.region.short()} {r.demand.name} {r.year}"
                        for r in duplicated.itertuples()
                    }
                )
            )
        )
    missing = [
        f"{region.short()} {demand.name}"
        for region in provinces
        for demand in TransportDemand
        if activity.loc[
            (activity["region"] == region) & (activity["demand"] == demand)
        ].empty
    ]
    if missing:
        raise ValueError(f"No activity for {', '.join(missing)}")
    rows = [
        (
            region,
            demand,
            float(
                extend_beyond_observed(
                    series.set_index("year")["value"], base_year, extrapolate
                )[base_year]
            ),
        )
        for (region, demand), series in activity.groupby(
            ["region", "demand"], sort=False
        )
    ]
    return pd.DataFrame(rows, columns=["region", "demand", "value"])


def car_growth_rates(
    activity: pd.DataFrame, provinces: list[CANOEProvince]
) -> pd.DataFrame:
    """
    Historical growth rate of the car passenger-km of each province
    (`historical_growth_rate`), for the option `car_demand = "extrapolated"`.

    params:
    - activity: columns `region`, `demand`, `year` and `value`, e.g.
      `loaders.ceud_road_activity`; only the cars are read

    Returns columns `region` and `rate`, the `growth_rates` of `car_growth_by_period`.
    """
    cars = activity.loc[activity["demand"].isin([TransportDemand.Cars])]
    return pd.DataFrame(
        [
            (
                region,
                historical_growth_rate(
                    cars.loc[cars["region"] == region].set_index("year")["value"]
                ),
            )
            for region in provinces
        ],
        columns=["region", "rate"],
    )


def car_growth_by_period(
    growth_rates: pd.DataFrame,
    base_year: int,
    future_periods: list[int],
    period_step: int,
    projection_point: DemandProjectionPoint,
) -> pd.DataFrame:
    """
    Growth of the car passenger-km of each region from `base_year` to each model
    period, at its own historical growth rate, read at `projection_point` as the GDP
    growth is (see `canoe.common.projections.growth_by_period`).

    params:
    - growth_rates: columns `region` and `rate` (annual, e.g. from
      `historical_growth_rate`)

    Returns columns `region`, `period` and `growth`.

    >>> from canoe.common import CANOEProvince
    >>> rates = pd.DataFrame({"region": [CANOEProvince.ONTARIO], "rate": [0.1]})
    >>> growth = car_growth_by_period(
    ...     rates, 2023, [2025, 2030], 5, DemandProjectionPoint.PeriodEnd
    ... )
    >>> growth["growth"].round(4).tolist()  # 2030 and 2035
    [1.9487, 3.1384]
    """
    years = range(base_year, future_periods[-1] + period_step + 1)
    rows = [
        (row.region, period, growth)
        for row in growth_rates.itertuples()
        for period, growth in projected_growth_by_period(
            pd.Series([(1 + row.rate) ** (y - base_year) for y in years], index=years),
            future_periods,
            period_step,
            projection_point,
        ).items()
    ]
    return pd.DataFrame(rows, columns=["region", "period", "growth"])


def project_demands(
    base: pd.DataFrame,
    gdp_growth: pd.DataFrame,
    car_growth: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Demands of the model periods: each base-year demand times the GDP growth of its
    region. With `car_growth` (option `car_demand = "extrapolated"`), cars grow at
    their own rate instead, and passenger light trucks take the rest of the
    GDP-indexed total of both: cars and passenger light trucks are substitutes, so
    their sum still follows the economy.

    params:
    - base: columns `region`, `demand` (`TransportDemand`) and `value`, the activity
      of the base year
    - gdp_growth: columns `region`, `period` and `growth`, see
      `canoe.common.projections.growth_by_period`
    - car_growth: same columns, see `car_growth_by_period`; None for GDP-indexed
      cars

    Returns columns `region`, `period`, `demand` and `value`.

    Raises
    ------
    ValueError
        If extrapolated cars exceed the GDP-indexed total of cars and passenger light
        trucks.

    >>> from canoe.common import CANOEProvince
    >>> ON = CANOEProvince.ONTARIO
    >>> base = pd.DataFrame({
    ...     "region": [ON, ON],
    ...     "demand": [TransportDemand.Cars, TransportDemand.PassengerLightTrucks],
    ...     "value": [100.0, 100.0],
    ... })
    >>> gdp = pd.DataFrame({"region": [ON], "period": [2025], "growth": [1.1]})
    >>> project_demands(base, gdp, None)["value"].round(6).tolist()
    [110.0, 110.0]
    >>> cars = pd.DataFrame({"region": [ON], "period": [2025], "growth": [1.3]})
    >>> project_demands(base, gdp, cars)["value"].round(6).tolist()
    [130.0, 90.0]
    """
    projected = base.merge(gdp_growth, on="region")
    projected["value"] = projected["value"] * projected["growth"]
    projected = projected[["region", "period", "demand", "value"]]
    if car_growth is None:
        return projected.reset_index(drop=True)

    cars, trucks = TransportDemand.Cars, TransportDemand.PassengerLightTrucks
    passenger_ldv = projected.loc[projected["demand"].isin([cars, trucks])]
    total = passenger_ldv.groupby(["region", "period"], as_index=False)["value"].sum()
    car = (
        base.loc[base["demand"].isin([cars])]
        .merge(car_growth, on="region")
        .assign(value=lambda f: f["value"] * f["growth"])
    )
    split = total.merge(
        car[["region", "period", "value"]],
        on=["region", "period"],
        suffixes=("", "_car"),
    )
    too_many = split.loc[split["value_car"] > split["value"]]
    if not too_many.empty:
        raise ValueError(
            "Extrapolated cars exceed the GDP-indexed total of cars and passenger "
            + "light trucks in "
            + ", ".join(f"{r.region.short()} {r.period}" for r in too_many.itertuples())
        )
    replaced = pd.concat(
        [
            split.assign(demand=cars, value=split["value_car"]),
            split.assign(demand=trucks, value=split["value"] - split["value_car"]),
        ]
    )[["region", "period", "demand", "value"]]
    others = projected.loc[~projected["demand"].isin([cars, trucks])]
    return (
        pd.concat([others, replaced])
        .sort_values(["region", "period"], kind="stable")
        .reset_index(drop=True)
    )


def projection_years(
    future_periods: list[int], period_step: int, projection_point: DemandProjectionPoint
) -> dict[int, int]:
    """
    Year each model period reads its projected data at: the end of the period (the
    previous module's convention, data of period p at p + 5) or its label year. The
    `legacy` point reads label years too. Used for the efficiencies and costs of
    new vehicles, which follow the same point as the demands.

    >>> projection_years([2025, 2030], 5, DemandProjectionPoint.PeriodEnd)
    {2025: 2030, 2030: 2035}
    >>> projection_years([2025, 2030], 5, DemandProjectionPoint.PeriodStart)
    {2025: 2025, 2030: 2030}
    """
    if projection_point == DemandProjectionPoint.PeriodEnd:
        return period_end_years(future_periods, period_step)
    return {period: period for period in future_periods}
