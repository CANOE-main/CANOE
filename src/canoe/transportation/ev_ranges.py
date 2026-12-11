"""
Electric ranges of the light-duty battery-electric and plug-in hybrid vehicles: the
range buckets of the technologies, the buckets of the NRCan ratings and the share of
each in the US sales (EPA OMEGA).
"""

import numpy as np
import pandas as pd

from canoe.common import CANOEProvince

from .ldv_efficiencies import ceud_class
from .technology_catalog import Powertrain, VehicleTechnology


def range_bucket(family: str, miles: float) -> Powertrain:
    """
    The range technology of a vehicle with `miles` of electric range: BEVs up to 150
    miles are BEV150, up to 250 BEV200, up to 350 BEV300 and above BEV400 (the
    boundaries belong to the lower range); PHEVs under 35 miles are PHEV35, the others
    PHEV50.

    >>> range_bucket("BEV", 250.0).value
    'BEV200'
    >>> range_bucket("PHEV", 35.0).value
    'GSL_PHEV50'

    Raises
    ------
    ValueError
        If `miles` is not positive and finite, or `family` is unknown.
    """
    if not np.isfinite(miles) or miles <= 0:
        raise ValueError(f"Electric range must be positive and finite, not {miles}")
    if family == "BEV":
        for upper, powertrain in [
            (150, Powertrain.BatteryElectric150),
            (250, Powertrain.BatteryElectric200),
            (350, Powertrain.BatteryElectric300),
        ]:
            if miles <= upper:
                return powertrain
        return Powertrain.BatteryElectric400
    if family == "PHEV":
        if miles < 35:
            return Powertrain.GasolinePlugInHybrid35
        return Powertrain.GasolinePlugInHybrid50
    raise ValueError(f"Unknown range family {family}")


def classify_bev_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Range technology and energy per vehicle-km (MJ: 3.6 MJ per kWh) of the NRCan
    battery-electric ratings.

    params:
    - ratings: see `loaders.get_nrcan_bev_ratings`

    Returns the rows with columns `year`, `make`, `model`, `vehicle_class`,
    `powertrain` and `mj`.

    >>> bev = pd.DataFrame({
    ...     "year": [2022], "make": ["A"], "model": ["B"], "vehicle_class": ["Compact"],
    ...     "consumption": [20.0], "range": [402.336],
    ... })
    >>> classify_bev_ratings(bev)[["powertrain", "mj"]].values.tolist()
    [[<Powertrain.BatteryElectric200: 'BEV200'>, 0.72]]
    """
    mile = 1.609344
    rows = ratings.copy()
    rows["powertrain"] = [range_bucket("BEV", km / mile) for km in rows["range"]]
    rows["mj"] = rows["consumption"] * 3.6 / 100
    return rows[["year", "make", "model", "vehicle_class", "powertrain", "mj"]]


def omega_range_shares(
    sales: pd.DataFrame,
) -> dict[tuple[str, str], dict[Powertrain, float]]:
    """
    Share of each electric range in the sales of the battery-electric and plug-in
    hybrid vehicles of each market ("Car" or "Light Truck"), from the OMEGA baseline
    fleet of 2022: sales by range technology over the market's sales of the family.

    params:
    - sales: see `loaders.get_omega_sales`

    Returns {(market, family): {range technology: share}}; the shares of a family sum
    to 1, and a range nobody sells has 0.

    Raises
    ------
    ValueError
        If a market has no sales of a family.

    >>> sales = pd.DataFrame({
    ...     "market": ["Car"] * 3 + ["Car"], "family": ["PHEV"] * 3 + ["BEV"],
    ...     "range_mi": [20.0, 40.0, 60.0, 200.0], "sales": [1, 1, 2, 5],
    ... })
    >>> shares = omega_range_shares(sales)
    >>> {p.value: s for p, s in shares[("Car", "PHEV")].items()}
    {'GSL_PHEV35': 0.25, 'GSL_PHEV50': 0.75}
    >>> shares[("Car", "BEV")][Powertrain.BatteryElectric200]
    1.0
    """
    expected = {
        "BEV": [
            Powertrain.BatteryElectric150,
            Powertrain.BatteryElectric200,
            Powertrain.BatteryElectric300,
            Powertrain.BatteryElectric400,
        ],
        "PHEV": [Powertrain.GasolinePlugInHybrid35, Powertrain.GasolinePlugInHybrid50],
    }
    buckets = [
        range_bucket(family, miles)
        for family, miles in zip(sales["family"], sales["range_mi"])
    ]
    totals = (
        sales.assign(bucket=buckets)
        .groupby(["market", "family", "bucket"])["sales"]
        .sum()
    )
    result: dict[tuple[str, str], dict[Powertrain, float]] = {}
    for market in sorted(set(sales["market"])):
        for family, ranges in expected.items():
            mine = {b: float(totals.get((market, family, b), 0.0)) for b in ranges}
            total = sum(mine.values())
            if total <= 0:
                raise ValueError(f"No OMEGA {market} {family} sales")
            result[(market, family)] = {b: v / total for b, v in mine.items()}
    return result


def new_capacity_range_shares(
    technologies: list[VehicleTechnology],
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
    provinces: list[CANOEProvince],
    model_periods: list[int],
) -> pd.DataFrame:
    """
    Share of each range variant of `technologies` in the new BEVs (or PHEVs) of its
    class, as the previous module: the OMEGA sales share of its market (cars take the
    "Car" shares, light trucks the "Light Truck" ones, see
    `ldv_efficiencies.ceud_class`), the same in every province and model period.

    params:
    - range_shares: see `omega_range_shares`

    Returns columns `region`, `transport_class`, `powertrain`, `vintage` and `share`.
    """
    FAMILIES = {
        Powertrain.BatteryElectric: "BEV",
        Powertrain.GasolinePlugInHybrid: "PHEV",
    }
    rows = []
    for t in technologies:
        family = t.powertrain.range_family()
        if family is None:
            continue
        share = range_shares[(ceud_class(t.transport_class), FAMILIES[family])][
            t.powertrain
        ]
        rows.extend(
            (region, t.transport_class, t.powertrain, period, share)
            for region in provinces
            for period in model_periods
        )
    return pd.DataFrame(
        rows, columns=["region", "transport_class", "powertrain", "vintage", "share"]
    )


def range_share_notes() -> str:
    """Note of the range share rows."""
    return (
        "Share of each electric range in the 2022 US sales of battery-electric and "
        + "plug-in hybrid cars or light trucks (EPA OMEGA baseline fleet), as a lower "
        + "bound on its share of the new capacity of its class and family"
    )
