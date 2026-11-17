"""
Costs of the vehicles.
"""

import pandas as pd

from .technology_catalog import TransportClass


def manufacturing_costs(
    retail: pd.DataFrame, light_duty_rpe: float, medium_heavy_duty_rpe: float
) -> pd.DataFrame:
    """
    `retail` prices as manufacturing costs: divided by the retail price equivalent
    (RPE) of their class (option `[retail_price_equivalent]`). The RPE is the retail
    price over the direct manufacturing cost; the difference pays the manufacturer's
    overhead, R&D and warranty, transport, the dealer's margin and profit.

    params:
    - retail: columns `transport_class` (`TransportClass`) and `cost`, any others
      kept; light-duty (cars, light trucks) and medium/heavy-duty (trucks, buses)
      classes only
    - light_duty_rpe, medium_heavy_duty_rpe: RPE of each family

    Raises
    ------
    ValueError
        If `retail` has other classes (motorcycles, air, rail, marine), which have no
        RPE.

    >>> retail = pd.DataFrame({
    ...     "transport_class": [TransportClass.Cars, TransportClass.HeavyTrucks],
    ...     "cost": [45.0, 240.0],
    ... })
    >>> manufacturing_costs(retail, 1.5, 1.2)["cost"].tolist()
    [30.0, 200.0]
    """
    C = TransportClass
    rpe = {
        C.Cars: light_duty_rpe,
        C.PassengerLightTrucks: light_duty_rpe,
        C.FreightLightTrucks: light_duty_rpe,
        C.MediumTrucks: medium_heavy_duty_rpe,
        C.HeavyTrucks: medium_heavy_duty_rpe,
        C.SchoolBuses: medium_heavy_duty_rpe,
        C.TransitBuses: medium_heavy_duty_rpe,
        C.IntercityBuses: medium_heavy_duty_rpe,
    }
    without = sorted({c.value for c in retail["transport_class"] if c not in rpe})
    if without:
        raise ValueError(f"No retail price equivalent for {', '.join(without)}")
    return retail.assign(
        cost=retail["cost"] / retail["transport_class"].map(rpe).astype(float)
    )
