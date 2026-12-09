import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.common.projections import DemandProjectionPoint
from canoe.transportation.demand import projection_years
from canoe.transportation.efficiencies import offroad_efficiencies
from canoe.transportation.technology_catalog import (
    Powertrain,
    TransportClass,
    TransportDemand,
)

ON = CANOEProvince.ONTARIO
RAIL = TransportClass.FreightRail
P = Powertrain


def keys(*rows):
    return pd.DataFrame(
        [(ON, c, p, v) for c, p, v in rows],
        columns=["region", "transport_class", "powertrain", "vintage"],
    )


def intensity(values: dict[int, float]):
    return pd.DataFrame(
        {
            "demand": TransportDemand.FreightRail,
            "year": list(values),
            "value": list(values.values()),
        }
    )


def ratios():
    return pd.DataFrame(
        [
            (RAIL, P.Hydrogen, 2035.0, 0.65),
            (RAIL, P.Hydrogen, 2050.0, 0.6),
            (RAIL, P.LiquefiedNaturalGas, float("nan"), 1.0),
        ],
        columns=["transport_class", "powertrain", "until_year", "consumption_ratio"],
    )


def rates():
    return pd.DataFrame(
        [(RAIL, None, 0.005), (RAIL, P.Hydrogen, 0.01)],
        columns=["transport_class", "powertrain", "rate"],
    )


def efficiency(rows, existing=(2020,), base_year=2023, **values):
    return offroad_efficiencies(
        keys(*rows),
        intensity(values.get("intensity", {2021: 2.0, 2022: 2.0, 2023: 2.0})),
        ratios(),
        rates(),
        list(existing),
        2025,
        base_year,
        projection_years(
            [2025, 2030, 2035, 2040, 2045, 2050], 5, DemandProjectionPoint.PeriodEnd
        ),
    )["efficiency"].tolist()


class TestOffroadEfficiencies:
    def test_existing_vintage_averages_consumption_of_its_years(self):
        # 2020 holds 2021-2025: 2.0, 2.0, 2.0 observed, then 2023's held at 2024-2025
        # with 0.5% improvement; mean consumption, inverted
        consumption = [2.0, 2.0, 2.0, 2.0 / 1.005, 2.0 / 1.005**2]
        assert efficiency([(RAIL, P.Diesel, 2020)]) == [
            pytest.approx(1 / (sum(consumption) / 5))
        ]
