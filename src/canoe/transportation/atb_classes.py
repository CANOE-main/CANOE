"""
The NREL ATB vehicle classes that stand for each medium and heavy-duty class of the
model. The classes come from `loaders.get_atb_vehicles` (`vehicle_class`, `gvwr_class`
and `vocation`): the weights here are modelling choices in those terms, never the
ATB's labels.
"""

import pandas as pd

from canoe.common import CANOEProvince

from .technology_catalog import TransportClass


def medium_heavy_classes(atb: pd.DataFrame) -> pd.DataFrame:
    """The medium and heavy-duty classes of `atb` (see `loaders.get_atb_vehicles`):
    columns `vehicle_class`, `gvwr_class` and `vocation`, one row per class."""
    rows = atb.loc[atb["segment"] == "medium_heavy"]
    return (
        rows[["vehicle_class", "gvwr_class", "vocation"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )


def with_bus_weights(
    truck_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    bus_weights: dict[TransportClass, dict[str, float]],
    provinces: list[CANOEProvince],
) -> dict[tuple[CANOEProvince, TransportClass], dict[str, float]]:
    """`truck_weights` (by province and class) with the bus classes, the same in every
    province."""
    return {
        **truck_weights,
        **{
            (province, transport_class): weights
            for province in provinces
            for transport_class, weights in bus_weights.items()
        },
    }


def bus_class_weights(
    classes: pd.DataFrame,
) -> dict[TransportClass, dict[str, float]]:
    """
    The ATB classes of each bus class and their weights (equal): the school bus is
    the mean of the school buses of the ATB, the transit bus the transit bus (there is
    no ATB intercity bus).

    params:
    - classes: see `medium_heavy_classes`

    Raises
    ------
    ValueError
        If the ATB has no school or transit bus.

    >>> classes = pd.DataFrame({
    ...     "vehicle_class": ["S3", "S7", "T8", "V3"], "gvwr_class": [3, 7, 8, 3],
    ...     "vocation": ["school", "school", "transit", "other"],
    ... })
    >>> bus_class_weights(classes)
    {<TransportClass.SchoolBuses: 'school buses'>: {'S3': 0.5, 'S7': 0.5}, <TransportClass.TransitBuses: 'transit buses'>: {'T8': 1.0}}
    """
    vocations = {
        TransportClass.SchoolBuses: "school",
        TransportClass.TransitBuses: "transit",
    }
    weights: dict[TransportClass, dict[str, float]] = {}
    for transport_class, vocation in vocations.items():
        names = sorted(classes.loc[classes["vocation"] == vocation, "vehicle_class"])
        if not names:
            raise ValueError(f"The ATB has no {vocation} bus")
        weights[transport_class] = {name: 1 / len(names) for name in names}
    return weights
