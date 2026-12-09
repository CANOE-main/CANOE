import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation.purchase_costs import (
    gcam_regen_investment_costs,
    road_investment_costs,
)
from canoe.transportation.technology_catalog import Powertrain as P
from canoe.transportation.technology_catalog import TransportClass

ON = CANOEProvince.ONTARIO


def keys(rows):
    """Investment cost keys in Ontario from (class, powertrain, vintage)."""
    return pd.DataFrame(
        [(ON, c, p, v) for c, p, v in rows],
        columns=["region", "transport_class", "powertrain", "vintage"],
    )


class TestRoadInvestmentCosts:
    CARS = TransportClass.Cars
    HEAVY = TransportClass.HeavyTrucks
    LDV = {
        **{("Car", P.Gasoline, y): v for y, v in {2025: 20_000.0, 2030: 30_000.0}.items()},
        **{("Car", P.BatteryElectric150, y): 40_000.0 for y in (2025, 2030)},
        **{("Car", P.BatteryElectric300, y): 60_000.0 for y in (2025, 2030)},
    }
    MHDV = {(ON, HEAVY): {(P.Diesel, 2025): 120_000.0, (P.Diesel, 2030): 120_000.0}}
    YEARS = {2025: 2026, 2030: 2030}

    def run(self, rows, rpe=None, shares=None):
        return road_investment_costs(
            keys(rows), self.LDV, self.MHDV, shares or {}, self.YEARS, 1.25, rpe
        )

    def test_retail_price_equivalent_gives_the_manufacturing_cost(self):
        out = self.run(
            [(self.CARS, P.Gasoline, 2030), (self.HEAVY, P.Diesel, 2030)], rpe=(1.5, 1.2)
        )
        assert out["cost"].tolist() == pytest.approx(
            [30_000 * 1.25 / 1000 / 1.5, 120_000 * 1.25 / 1000 / 1.2]
        )

    def test_archetype_is_the_share_weighted_mean_of_the_ranges(self):
        shares = {
            ("Car", "BEV"): {
                P.BatteryElectric150: 0.25,
                P.BatteryElectric300: 0.75,
                P.BatteryElectric400: 0.0,
            }
        }
        out = self.run([(self.CARS, P.BatteryElectricArchetype, 2030)], shares=shares)
        assert out["cost"].iloc[0] == pytest.approx((0.25 * 40_000 + 0.75 * 60_000) * 1.25 / 1000)


class TestGcamRegenInvestmentCosts:
    def test_each_source_takes_its_own_conversion(self):
        out = gcam_regen_investment_costs(
            keys(
                [
                    (TransportClass.Motorcycles, P.Gasoline, 2025),
                    (TransportClass.IntercityBuses, P.Diesel, 2025),
                ]
            ),
            {P.Gasoline: {2020: 9_000.0, 2030: 9_000.0}},
            {P.Diesel: {2020: 500_000.0, 2030: 600_000.0}},
            {(ON, TransportClass.TransitBuses): {}},
            {2025: 2025},
            2.0,
            1.25,
        )
        assert out["cost"].tolist() == pytest.approx(
            [9_000 * 2.0 / 1000, 550_000 * 1.25 / 1000]
        )
