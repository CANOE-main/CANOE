"""
Fixed lifetimes of the vehicle technologies: the median of the survival curve for
the classes with one, the useful life StatCan reports for buses, and the reviewed
manual values for the rest.
"""

import pandas as pd

from canoe.common import CANOEProvince

from .survival import median_lifetime
from .technology_catalog import Powertrain, TransportClass, VehicleTechnology


def bus_type(powertrain: Powertrain) -> str:
    """
    The StatCan Table 34-10-0254-01 bus type whose useful life a bus powertrain
    takes (see `loaders.get_bus_useful_life`). StatCan reports diesel, natural gas,
    hybrid and electric buses; gasoline buses take the diesel life, and plug-in
    hybrid and fuel cell buses the electric life (electric drivetrains), as the
    previous module.
    """
    P = Powertrain
    types = {
        P.Diesel: "Diesel buses",
        P.Gasoline: "Diesel buses",
        P.CompressedNaturalGas: "Natural gas buses",
        P.DieselHybrid: "Hybrid buses (includes diesel, biodiesel and natural gas)",
        P.DieselPlugInHybrid: "Electric buses",
        P.BatteryElectric: "Electric buses",
        P.FuelCell: "Electric buses",
        P.FuelCellHybrid: "Electric buses",
    }
    if powertrain not in types:
        raise ValueError(f"No StatCan bus type for powertrain {powertrain.name}")
    return types[powertrain]


def bus_lifetimes(
    useful_life: pd.DataFrame,
    technologies: list[VehicleTechnology],
    provinces: list[CANOEProvince],
) -> pd.DataFrame:
    """
    Lifetime of each bus technology (school, transit and intercity) in each
    province: the useful life StatCan reports for its bus type (`bus_type`) in the
    province's latest survey year, or Canada's latest where the province reports
    none (suppressed or no such buses). StatCan surveys public transit only, so
    school and intercity buses take the transit values.

    The provincial values come from few buses and jump between surveys (e.g. Quebec
    diesel buses 10, 23 and 16 years in 2016, 2018 and 2020); the latest survey is
    used as is.

    params:
    - useful_life: columns `region` (None for Canada), `year`, `bus_type`,
      `lifetime`, see `loaders.get_bus_useful_life`

    Returns columns `region`, `transport_class`, `powertrain` and `lifetime`.

    Raises
    ------
    ValueError
        If neither a province nor Canada reports the useful life of a bus type
        needed.

    >>> ON = CANOEProvince.ONTARIO
    >>> life = pd.DataFrame({
    ...     "region": [None, ON, ON], "year": [2020, 2016, 2018],
    ...     "bus_type": ["Electric buses", "Diesel buses", "Diesel buses"],
    ...     "lifetime": [15.0, 13.0, 12.0],
    ... })
    >>> buses = [
    ...     VehicleTechnology(TransportClass.TransitBuses, p, existing=False)
    ...     for p in (Powertrain.Diesel, Powertrain.BatteryElectric)
    ... ]
    >>> bus_lifetimes(life, buses, [ON])["lifetime"].tolist()
    [12.0, 15.0]
    """
    buses = (
        TransportClass.SchoolBuses,
        TransportClass.TransitBuses,
        TransportClass.IntercityBuses,
    )
    canada = useful_life.loc[useful_life["region"].isna()]
    rows: list[tuple[CANOEProvince, TransportClass, Powertrain, float]] = []
    for technology in technologies:
        if technology.transport_class not in buses:
            continue
        kind = bus_type(technology.powertrain)
        national = canada.loc[canada["bus_type"] == kind].sort_values("year")
        for region in provinces:
            own = useful_life.loc[
                (useful_life["region"] == region) & (useful_life["bus_type"] == kind)
            ].sort_values("year")
            chosen = own if not own.empty else national
            if chosen.empty:
                raise ValueError(
                    f"StatCan reports no useful life of {kind} for "
                    + f"{region.short()} nor Canada"
                )
            rows.append(
                (
                    region,
                    technology.transport_class,
                    technology.powertrain,
                    float(chosen["lifetime"].iloc[-1]),
                )
            )
    return pd.DataFrame(
        rows, columns=["region", "transport_class", "powertrain", "lifetime"]
    ).drop_duplicates(["region", "transport_class", "powertrain"])


def lifetime_notes(survival_source: str) -> str:
    """Notes of the `lifetime_tech` rows of the vehicles (see `vehicle_lifetimes`)."""
    source = {
        "moves": "EPA MOVES6 survival (EPA-420-R-26-010, Table C-1)",
        "nhtsa_nems": "NHTSA CAFE survival and EIA NEMS scrappage",
    }[survival_source]
    return (
        f"Cars, light trucks and trucks: median of the {source} curve; buses: StatCan "
        + "34-10-0254-01 average expected useful life of public transit buses (latest "
        + "provincial survey, else Canada); motorcycles, air, rail, marine: reviewed "
        + "manual lifetimes (CEPS, CIMS)"
    )


def survival_curve_notes(survival_source: str) -> str:
    """Notes of the `lifetime_survival_curve` rows (option `survival_curves`)."""
    source = {
        "moves": "EPA MOVES6 annual survival rates (EPA-420-R-26-010, Table C-1)",
        "nhtsa_nems": "NHTSA CAFE survival and EIA NEMS scrappage",
    }[survival_source]
    return (
        f"{source}, extended past the source at its last retirement rate until the "
        + "tail threshold; existing vintages retire as one cohort built in their year"
    )


def vehicle_lifetimes(
    technologies: list[VehicleTechnology],
    provinces: list[CANOEProvince],
    curves: dict[TransportClass, pd.Series],
    buses: pd.DataFrame,
    manual: pd.DataFrame,
) -> pd.DataFrame:
    """
    The `lifetime` frame of `VehicleParameters`: the fixed lifetime of every
    technology in every province. Classes with a survival curve take its median
    (`median_lifetime`): with survival curves on, it holds only for the vintages
    without a curve. Buses take `bus_lifetimes`; the other classes (motorcycles,
    air, rail, marine) the manual table, the same for every powertrain.

    params:
    - curves: the source curve of each class with one, with its tail (see
      `survival.survival_with_tail`)
    - buses: see `bus_lifetimes`
    - manual: columns `transport_class` and `lifetime`, see
      `loaders.get_manual_lifetimes`

    Returns columns `region`, `transport_class`, `powertrain` and `lifetime`.

    Raises
    ------
    ValueError
        If a technology has no lifetime in a province.
    """
    by_class = {
        transport_class: float(median_lifetime(curve))
        for transport_class, curve in curves.items()
    } | dict(zip(manual["transport_class"], manual["lifetime"].astype(float)))
    bus_life = {
        (row.region, row.transport_class, row.powertrain): float(row.lifetime)
        for row in buses.itertuples()
    }
    rows: list[tuple[CANOEProvince, TransportClass, Powertrain, float]] = []
    missing: list[str] = []
    for technology in technologies:
        for region in provinces:
            key = (region, technology.transport_class, technology.powertrain)
            lifetime = bus_life.get(key, by_class.get(technology.transport_class))
            if lifetime is None:
                missing.append(f"{technology.name()} {region.short()}")
                continue
            rows.append((*key, lifetime))
    if missing:
        raise ValueError(f"No lifetime for {', '.join(missing[:10])}")
    return pd.DataFrame(
        rows, columns=["region", "transport_class", "powertrain", "lifetime"]
    ).drop_duplicates(["region", "transport_class", "powertrain"])
