"""
EV chargers and H2 stations: their technologies' keys, existing chargers, and how
much the chargers are used over the year and hour by hour.
"""

import pandas as pd
from canoe_schema.v4_0 import OperatorCode

from canoe.common import CANOEProvince
from canoe.common.time_slices import hour_to_day, hour_to_tod

from .infrastructure_costs import step_value
from .technology_catalog import (
    Infrastructure,
    InfrastructureTechnology,
    TransportClass,
)


def infrastructure_keys(
    technologies: list[InfrastructureTechnology],
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
) -> pd.DataFrame:
    """
    Every technology's vintages in every province: the existing technologies the
    last existing period (their stock is that of the base year), the new ones the
    model periods.

    Returns columns `region`, `infrastructure` and `vintage`.
    """
    return pd.DataFrame(
        [
            (region, t.infrastructure, vintage)
            for t in technologies
            for region in provinces
            for vintage in ([existing_periods[-1]] if t.existing else model_periods)
        ],
        columns=["region", "infrastructure", "vintage"],
    )


def alive_periods(
    keys: pd.DataFrame, lifetimes: pd.DataFrame, model_periods: list[int]
) -> pd.DataFrame:
    """
    `keys` (see `infrastructure_keys`) with a `period` column: each model period
    from the vintage while it is alive (vintage ≤ period < vintage + lifetime).

    params:
    - lifetimes: columns `infrastructure` and `lifetime` (years)
    """
    lifetime = dict(zip(lifetimes["infrastructure"], lifetimes["lifetime"]))
    return pd.DataFrame(
        [
            (r.region, r.infrastructure, r.vintage, period)
            for r in keys.itertuples()
            for period in model_periods
            if r.vintage <= period < r.vintage + lifetime[r.infrastructure]
        ],
        columns=["region", "infrastructure", "vintage", "period"],
    )


def charger_capacity_to_activity(provinces: list[CANOEProvince]) -> pd.DataFrame:
    """
    Capacity to activity of the chargers: a GW delivers 8760 GWh, 31.536 PJ, in a
    year. H2 stations have none (capacity in PJ a year, Temoa's default of 1).

    Returns columns `region`, `infrastructure` and `capacity_to_activity`.
    """
    PJ_PER_GW_YEAR = 8760 * 3.6e-3
    return pd.DataFrame(
        [
            (region, i, PJ_PER_GW_YEAR)
            for region in provinces
            for i in (
                Infrastructure.LightDutyChargers,
                Infrastructure.MediumHeavyDutyChargers,
            )
        ],
        columns=["region", "infrastructure", "capacity_to_activity"],
    )


def existing_charger_capacity(
    stock: pd.DataFrame,
    public_ports: pd.DataFrame,
    home_shares: dict[str, float],
    mhdv_mix: dict[str, float],
    powers: pd.DataFrame,
    evs_per_port: dict[Infrastructure, float],
    year: int,
    vintage: int,
) -> pd.DataFrame:
    """
    Existing charger capacity (GW) of each province, as the previous module: the
    ports its battery-electric vehicles need (vehicles / EVs per port) times the
    power of each port type in `year`.

    - Light-duty (cars, light trucks, motorcycles): the province's public L1, L2 and
      DCFC ports, and the rest of the needed ports at home, L1 or L2 in
      `home_shares`.
    - Medium and heavy-duty (medium and heavy trucks; the previous module left the
      buses out): the needed ports in the `mhdv_mix` of port types.

    params:
    - stock: existing vehicles, columns `region`, `transport_class`, `powertrain` and
      `capacity` (thousand vehicles), summed over the vintages
    - public_ports: see `loaders.get_afdc_public_ports`
    - home_shares: see `loaders.get_manual_charger_parameters`
    - mhdv_mix: share of each medium/heavy-duty port type
    - powers: see `loaders.dunsky_port_powers`
    - evs_per_port: options `[chargers]`
    - vintage: the existing chargers' vintage

    Returns columns `region`, `infrastructure`, `vintage` and `capacity`, one row per
    province with stock and charger type.

    Raises
    ------
    ValueError
        If a province's public ports exceed the ports its light-duty BEVs need.

    >>> from canoe.transportation.technology_catalog import Powertrain
    >>> ON, LDV = CANOEProvince.ONTARIO, Infrastructure.LightDutyChargers
    >>> stock = pd.DataFrame({"region": [ON], "transport_class": [TransportClass.Cars],
    ...                       "powertrain": [Powertrain.BatteryElectric], "capacity": [1.0]})
    >>> public = pd.DataFrame({"region": ON, "port": ["L1", "L2", "DCFC"], "ports": [0.0, 100.0, 100.0]})
    >>> powers = pd.DataFrame({"infrastructure": LDV, "port": ["L1", "L2", "DCFC"],
    ...                        "year": float("nan"), "power": [1.0, 10.0, 100.0]})
    >>> existing_charger_capacity(stock, public, {"L1": 0.5, "L2": 0.5}, {}, powers,
    ...                           {LDV: 1.0}, 2025, 2020)["capacity"].round(6).tolist()
    [0.0154]
    """
    LIGHT = (
        TransportClass.Cars,
        TransportClass.PassengerLightTrucks,
        TransportClass.FreightLightTrucks,
        TransportClass.Motorcycles,
    )
    MEDIUM_HEAVY = (TransportClass.MediumTrucks, TransportClass.HeavyTrucks)
    bevs = stock.loc[[p.is_battery_electric() for p in stock["powertrain"]]]
    rows = []
    for infrastructure, classes in (
        (Infrastructure.LightDutyChargers, LIGHT),
        (Infrastructure.MediumHeavyDutyChargers, MEDIUM_HEAVY),
    ):
        mine = bevs.loc[bevs["transport_class"].isin(list(classes))]
        for region, vehicles in mine.groupby("region")["capacity"].sum().items():
            needed = vehicles * 1000 / evs_per_port[infrastructure]
            if infrastructure == Infrastructure.LightDutyChargers:
                public = public_ports.loc[public_ports["region"] == region]
                public = dict(zip(public["port"], public["ports"]))
                home = needed - sum(public.values())
                if home < 0:
                    raise ValueError(
                        f"{region.short()}: {sum(public.values()):.0f} public ports exceed "
                        + f"the {needed:.0f} its light-duty BEVs need"
                    )
                ports = {
                    port: public.get(port, 0.0) + home * home_shares.get(port, 0.0)
                    for port in ("L1", "L2", "DCFC")
                }
            else:
                ports = {port: needed * share for port, share in mhdv_mix.items()}
            kw = sum(
                n
                * step_value(
                    powers.loc[
                        (powers["infrastructure"] == infrastructure)
                        & (powers["port"] == port)
                    ],
                    "power",
                    year,
                )
                for port, n in ports.items()
            )
            rows.append((region, infrastructure, vintage, kw / 1e6))
    return pd.DataFrame(
        rows, columns=["region", "infrastructure", "vintage", "capacity"]
    )


def charging_load_by_time_slice(
    load: pd.DataFrame, provinces: list[CANOEProvince]
) -> pd.DataFrame:
    """
    The hourly charging load (see `loaders.get_ramp_charging_load`, an Ontario
    simulation) in every province's time slices: hour h of the year is day
    `hour_to_day(h)` and hour of the day `hour_to_tod(h)`.

    Returns columns `region`, `season`, `tod` and `load`, the input of
    `charging_capacity_factors`.
    """
    return pd.DataFrame(
        [
            (region, hour_to_day(h), hour_to_tod(h), value)
            for region in provinces
            for h, value in zip(load["hour"], load["load"])
        ],
        columns=["region", "season", "tod", "load"],
    )


def infrastructure_notes() -> dict[str, str]:
    """Notes of the charger and H2 station parameters other than costs, by
    parameter."""
    return {
        "efficiency": "Chargers: light-duty 0.95, medium/heavy-duty 0.8 (ICCT EV and "
        + "HDV CHARGE v1.2); H2 stations 0.995 (IEA The Future of Hydrogen 2019)",
        "existing_capacity": "Battery-electric stock of the base year / EVs per port "
        + "(options); light-duty: NREL AFDC public L1/L2/DCFC ports of the province "
        + "(2025-12-31), the rest at home in the Pollution Probe L1/L2 shares; "
        + "medium/heavy trucks: Dunsky (2024) 2025 port mix; Dunsky port powers",
        "lifetime": "Chargers: Open Energy Outlook 2022; H2 stations: ANL HDSAM v4.5 "
        + "dispenser lifetime",
        "capacity_to_activity": "Chargers: a GW delivers 31.536 PJ in a year",
        "capacity_factor": "Annual utilisation of the chargers (options; medium/heavy "
        + "duty default from Dunsky 2024 Table 19); light-duty with a profile: daily "
        + "floors of the profile less the charging flexibility",
        "charging_profile": "RAMP-mobility simulation of Ontario light-duty BEVs "
        + "(2018 weather, uncontrolled charging), hourly in EST, scaled to the "
        + "light-duty utilisation; every province takes Ontario's",
    }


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
