"""
How much the road vehicles are used: the capacity to activity of a unit of capacity
(thousand vehicles) and the years their observed utilisation is averaged over.
"""

import pandas as pd

from canoe.common import CANOEProvince

from .demand import pandemic_years
from .stocks import fleet_series
from .technology_catalog import TransportClass


def road_capacity_to_activity(provinces: list[CANOEProvince]) -> pd.DataFrame:
    """
    Capacity to activity of the road vehicles: the activity a thousand vehicles would
    deliver in a year at "full use", driven at 50 km/h for 6,500 hours a year at full
    load (4 passengers per car, 5 per light passenger truck, 2 per motorcycle, 50 per
    bus; 1 tonne per light freight truck, 5 per medium truck, 30 per heavy truck).
    Cars: 1,000 × 50 km/h × 6,500 h × 4 = 1.3 billion passenger-km.

    Unlike a power plant's 8,760 hours at rated power, a vehicle has no natural full
    use, so these figures are a convention, not data. They don't change the model:
    the annual capacity factor is derived from data as activity / (stock × capacity
    to activity), so Temoa's capacity to activity × capacity factor is the observed
    activity per vehicle whatever the convention. It only keeps the capacity factor a
    share between 0 and 1. The same values must be used to derive the capacity
    factor.

    Returns columns `region`, `transport_class` and `capacity_to_activity` (billion
    passenger-km or tonne-km per thousand vehicles and year), every road class in
    every province.

    >>> c2a = road_capacity_to_activity([CANOEProvince.ONTARIO])
    >>> c2a.set_index("transport_class")["capacity_to_activity"][TransportClass.Cars]
    np.float64(1.3)
    """
    C = TransportClass
    km_per_year = 50 * 6500
    full_load = {
        C.Cars: 4,
        C.PassengerLightTrucks: 5,
        C.FreightLightTrucks: 1,
        C.Motorcycles: 2,
        C.MediumTrucks: 5,
        C.HeavyTrucks: 30,
        C.SchoolBuses: 50,
        C.TransitBuses: 50,
        C.IntercityBuses: 50,
    }
    road_classes = [c for c in TransportClass if c.is_road()]
    # thousand vehicles × km × passengers (tonnes) → billion passenger-km (tonne-km)
    return pd.DataFrame(
        [
            (region, c, round(1000 * km_per_year * full_load[c] / 1e9, 3))
            for region in provinces
            for c in road_classes
        ],
        columns=["region", "transport_class", "capacity_to_activity"],
    )


def road_capacity_factors(
    activity: pd.DataFrame,
    fleet: pd.DataFrame,
    capacity_to_activity: pd.DataFrame,
    provinces: list[CANOEProvince],
    reference_year: int,
    extrapolate: bool,
) -> pd.DataFrame:
    """
    Annual capacity factor of every road class in every province: the activity the
    class's vehicles deliver in `reference_year` over what its stock would deliver at
    "full use" (stock × capacity to activity). It is one value for the class, for
    existing and new vintages, powertrains and periods: the vehicles are assumed to be
    driven as much as today's fleet whatever their age or powertrain.

    The stock is the CEUD stock of `reference_year` (`stocks.fleet_series`), which is
    what the existing capacity adds up to: the sales classes are scaled to it
    (`stocks.sales_cohorts`) and the cohorts of motorcycles and buses spread it, with
    or without survival curves. The activity is the class's demand projected to
    `reference_year` with the configured demand method (GDP or extrapolated cars), so
    the existing fleet delivers the activity of the year it is still there for.

    A single year's activity per vehicle replaces averaging the last 5 non-pandemic
    years (`utilisation_years`, kept as audit evidence in the data notebook) because a
    mean over past years overstates what the retained fleet delivers when activity
    per vehicle has been falling.

    params:
    - activity: columns `region`, `demand` and `value`, the activity of
      `reference_year` (billion passenger-km or tonne-km), e.g. the output of
      `demand.project_demands` for that period
    - fleet: see `loaders.ceud_road_fleet`
    - capacity_to_activity: see `road_capacity_to_activity`

    Returns columns `region`, `transport_class` and `factor`.

    Raises
    ------
    ValueError
        If a class has no activity, or no stock, or its factor is not in (0, 1].

    >>> ON, C = CANOEProvince.ONTARIO, TransportClass.Cars
    >>> classes = [c for c in TransportClass if c.is_road()]
    >>> fleet = pd.DataFrame(
    ...     [(ON, c, "stock", 2023, 6000.0) for c in classes],
    ...     columns=["region", "transport_class", "series", "year", "value"],
    ... )
    >>> demand = pd.DataFrame(
    ...     [(ON, c.demand(), 78.0) for c in classes], columns=["region", "demand", "value"]
    ... )
    >>> c2a = road_capacity_to_activity([ON])
    >>> factors = road_capacity_factors(demand, fleet, c2a, [ON], 2023, False)
    >>> factors.set_index("transport_class")["factor"][C].round(4)
    np.float64(0.01)
    """
    c2a = {
        (row.region, row.transport_class): row.capacity_to_activity
        for row in capacity_to_activity.itertuples()
    }
    rows: list[tuple[CANOEProvince, TransportClass, float]] = []
    for region in provinces:
        for transport_class in (c for c in TransportClass if c.is_road()):
            served = activity.loc[
                (activity["region"] == region)
                & (activity["demand"] == transport_class.demand())
            ]
            if len(served) != 1:
                raise ValueError(
                    f"Expected one activity of {transport_class.value} in "
                    + f"{region.short()}, got {len(served)}"
                )
            stock = float(
                fleet_series(
                    fleet, region, transport_class, "stock", reference_year, extrapolate
                )[reference_year]
            )
            if stock <= 0:
                raise ValueError(
                    f"No {transport_class.value} stock in {region.short()} "
                    + f"in {reference_year}"
                )
            factor = (
                float(served["value"].iloc[0]) / stock / c2a[(region, transport_class)]
            )
            if not 0 < factor <= 1:
                raise ValueError(
                    f"Capacity factor of {transport_class.value} in {region.short()} "
                    + f"is {factor:.4g}, outside (0, 1]"
                )
            rows.append((region, transport_class, factor))
    return pd.DataFrame(rows, columns=["region", "transport_class", "factor"])


def capacity_to_activity_notes() -> str:
    """Note of the road capacity to activity rows."""
    return (
        "Convention, not data: a thousand vehicles driven 50 km/h for 6,500 h a year "
        + "at full load (4 passengers per car, 5 per light passenger truck, 2 per "
        + "motorcycle, 50 per bus; 1 tonne per light freight truck, 5 per medium "
        + "truck, 30 per heavy truck); cancels with the capacity factor"
    )


def capacity_factor_notes(reference_year: int, beyond_observed_years: str) -> str:
    """Note of the road capacity factor rows."""
    return (
        f"Activity of {reference_year} (NRCan CEUD, held or extrapolated to it as "
        + f"'{beyond_observed_years}', projected with the demand method) over the "
        + f"{reference_year} stock (NRCan CEUD) × capacity to activity; the same for "
        + "every vintage and powertrain of the class"
    )


def utilisation_years(observed_years: list[int], last_year: int) -> list[int]:
    """
    The years the observed utilisation (activity per vehicle) of the road classes is
    shown over in the data notebook: the last 5 observed years up to `last_year`,
    skipping the pandemic years (see `demand.pandemic_years`), when activity (ridership
    of buses, motorcycles) collapsed while the fleets (stock) stayed. Audit evidence
    for `road_capacity_factors`, which does not average.

    params:
    - observed_years: years with data (e.g. of the NRCan CEUD tables)
    - last_year: last year to use, which must be observed

    Raises
    ------
    ValueError
        If `last_year` or fewer than 5 years up to it are observed.

    >>> utilisation_years(list(range(2000, 2024)), 2023)
    [2017, 2018, 2019, 2022, 2023]
    >>> utilisation_years(list(range(2018, 2024)), 2023)
    Traceback (most recent call last):
    ...
    ValueError: Utilisation needs 5 observed years up to 2023 besides 2020-2021, got [2018, 2019, 2022, 2023]
    """
    count = 5
    pandemic = pandemic_years()
    eligible = sorted(
        year
        for year in set(observed_years)
        if year <= last_year and year not in pandemic
    )[-count:]
    if len(eligible) < count or eligible[-1] != last_year:
        raise ValueError(
            f"Utilisation needs {count} observed years up to {last_year} besides "
            + f"{pandemic[0]}-{pandemic[-1]}, got {eligible}"
        )
    return eligible
