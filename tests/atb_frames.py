"""Synthetic NREL ATB frames in the shape `loaders.get_atb_vehicles` returns."""

import pandas as pd

from canoe.transportation.technology_catalog import Powertrain


def atb_frame(
    entries,
    metric="fuel_economy",
    segment="medium_heavy",
    trajectory="Mid",
    classes=None,
):
    """
    ATB frame from `entries`, tuples (vehicle class, powertrain, year, value).

    params:
    - classes: {vehicle class: (GVWR class, vocation)} of the medium and heavy-duty
      classes that have them (others have none)
    - metric: "fuel_economy" (miles per gallon equivalent of diesel for medium and
      heavy duty, of gasoline for light duty) or "price" (USD of 2022)
    """
    classes = classes or {}
    gallon = "diesel" if segment == "medium_heavy" else "gasoline"
    return pd.DataFrame(
        {
            "trajectory": trajectory,
            "year": [e[2] for e in entries],
            "segment": segment,
            "vehicle_class": [e[0] for e in entries],
            "gvwr_class": pd.array(
                [classes.get(e[0], (None, None))[0] for e in entries], dtype="Int64"
            ),
            "vocation": [classes.get(e[0], (None, None))[1] for e in entries],
            "powertrain": pd.Series([e[1] for e in entries], dtype=object),
            "metric": metric,
            "value": [float(e[3]) for e in entries],
            "gallon_equivalent": gallon if metric == "fuel_economy" else None,
            "currency": "USD" if metric == "price" else None,
            "currency_year": 2022 if metric == "price" else None,
        }
    )


def class_frame(classes):
    """The classes frame of `atb_classes.medium_heavy_classes` from {vehicle class:
    (GVWR class, vocation)}."""
    return pd.DataFrame(
        [(name, gvwr, vocation) for name, (gvwr, vocation) in classes.items()],
        columns=["vehicle_class", "gvwr_class", "vocation"],
    )


P = Powertrain
