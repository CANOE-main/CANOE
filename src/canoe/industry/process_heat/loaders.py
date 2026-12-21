"""
Loaders for the process heat data of the industry sector, from the facility-level
industrial electrification pipeline.

Each function reads a single dataset and is the only place that knows its layout.
It returns tidy frames, so everything downstream is independent of the source.
"""

import pandas as pd


def get_process_heat_baseline() -> pd.DataFrame:
    """
    Useful process heat of each province, subsector, fuel and temperature grade in
    the pipeline's base year.

    Returns province (`CANOEProvince`), subsector (`IndustrySubsector`), fuel
    (`CANOEFuel`), grade (`HeatGrade`), heat (PJ of useful heat).

    TODO: the pipeline data is not available yet. Until it is, no province has
    process heat data, and every subsector is modelled as fuel mix (see
    `representation.split_routes`).
    """
    return pd.DataFrame(columns=["province", "subsector", "fuel", "grade", "heat"])
