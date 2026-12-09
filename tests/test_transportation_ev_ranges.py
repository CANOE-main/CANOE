import pandas as pd

from canoe.transportation.ev_ranges import omega_range_shares
from canoe.transportation.technology_catalog import Powertrain

P = Powertrain


def sales(*rows):
    return pd.DataFrame(rows, columns=["market", "family", "range_mi", "sales"])


class TestOmegaRangeShares:
    def test_shares_are_sales_by_range_over_the_markets_sales_of_the_family(self):
        shares = omega_range_shares(
            sales(
                ("Car", "BEV", 100.0, 1),
                ("Car", "BEV", 120.0, 1),
                ("Car", "BEV", 300.0, 2),
                ("Car", "PHEV", 20.0, 3),
                ("Car", "PHEV", 40.0, 1),
                ("Light Truck", "BEV", 400.0, 5),
                ("Light Truck", "PHEV", 40.0, 2),
            )
        )
        assert shares[("Car", "BEV")] == {
            P.BatteryElectric150: 0.5,
            P.BatteryElectric200: 0.0,
            P.BatteryElectric300: 0.5,
            P.BatteryElectric400: 0.0,
        }
        assert shares[("Car", "PHEV")][P.GasolinePlugInHybrid35] == 0.75
        assert shares[("Light Truck", "BEV")][P.BatteryElectric400] == 1.0
