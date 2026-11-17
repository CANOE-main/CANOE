"""
Existing stocks of vehicles and chargers.
"""

import pandas as pd


def without_negligible_capacity(
    capacity: pd.DataFrame, tolerance: float
) -> pd.DataFrame:
    """
    `capacity` without the rows below `tolerance` (option
    `existing_capacity_tolerance`): a few vehicles of a vintage (e.g. a handful of
    20-year-old hydrogen cars) add technologies and rows to the model without
    changing it.

    params:
    - capacity: column `capacity` (thousand vehicles, billion passenger-km or
      tonne-km per year, GW), any others kept

    >>> capacity = pd.DataFrame({"vintage": [2015, 2020], "capacity": [0.0004, 2.0]})
    >>> without_negligible_capacity(capacity, 0.001)["vintage"].tolist()
    [2020]
    """
    return capacity.loc[capacity["capacity"] >= tolerance].reset_index(drop=True)
