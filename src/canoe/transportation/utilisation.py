"""
How much the road vehicles are used: the capacity to activity of a unit of capacity
(thousand vehicles) and the years their observed utilisation is averaged over.
"""

import pandas as pd

from canoe.common import CANOEProvince

from .demand import pandemic_years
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


def utilisation_years(observed_years: list[int], last_year: int) -> list[int]:
    """
    The years the observed utilisation (activity per vehicle) of buses and
    motorcycles is averaged over: the last 5 observed years up to `last_year`,
    skipping the pandemic years (see `demand.pandemic_years`). Their ridership
    (activity) collapsed while the fleets (stock) stayed, so they would understate
    how much the vehicles are used in normal years.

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
