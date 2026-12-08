import pandas as pd
import pytest

from canoe.transportation import loaders
from canoe.transportation.ev_ranges import (
    classify_bev_ratings,
    omega_range_shares,
    range_bucket,
)
from canoe.transportation.technology_catalog import Powertrain

P = Powertrain


class TestRangeBucket:
    @pytest.mark.parametrize(
        "miles, expected",
        [
            (100, P.BatteryElectric150),
            (150, P.BatteryElectric150),
            (150.1, P.BatteryElectric200),
            (350, P.BatteryElectric300),
            (351, P.BatteryElectric400),
        ],
    )
    def test_bev_boundaries_belong_to_the_lower_range(self, miles, expected):
        assert range_bucket("BEV", miles) is expected

    def test_phev_boundary_belongs_to_the_longer_range(self):
        assert range_bucket("PHEV", 34.9) is P.GasolinePlugInHybrid35
        assert range_bucket("PHEV", 35) is P.GasolinePlugInHybrid50

    @pytest.mark.parametrize("miles", [0, -1, float("nan"), float("inf")])
    def test_invalid_range_is_an_error(self, miles):
        with pytest.raises(ValueError):
            range_bucket("BEV", miles)

    def test_unknown_family_is_an_error(self):
        with pytest.raises(ValueError, match="family"):
            range_bucket("FCEV", 100)


class TestClassifyBevRatings:
    def test_range_in_km_sets_the_technology_and_kwh_become_mj(self):
        bev = pd.DataFrame(
            {
                "year": [2022, 2022],
                "make": ["A", "B"],
                "model": ["x", "y"],
                "vehicle_class": ["Compact"] * 2,
                "consumption": [20.0, 25.0],
                "range": [200.0, 600.0],
            }
        )
        out = classify_bev_ratings(bev)
        assert out["powertrain"].tolist() == [P.BatteryElectric150, P.BatteryElectric400]
        assert out["mj"].tolist() == pytest.approx([0.72, 0.9])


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

    def test_market_without_sales_of_a_family_is_an_error(self):
        with pytest.raises(ValueError, match="No OMEGA Car PHEV"):
            omega_range_shares(sales(("Car", "BEV", 100.0, 1)))


class TestEvLoaders:
    def patch(self, monkeypatch, raw):
        monkeypatch.setattr(loaders.pd, "read_parquet", lambda path: raw)
        monkeypatch.setattr(loaders, "cached_dataset_path", lambda cache, name: name)

    def test_omega_markets_are_named_and_ice_rows_left_out(self, monkeypatch):
        raw = pd.DataFrame(
            {
                "reg_class_id": ["car", "truck", "car"],
                "powertrain_type": ["BEV", "PHEV", "ICE"],
                "onroad_charge_depleting_range_mi": [200.0, 30.0, None],
                "sales": [10, 5, 99],
            }
        )
        self.patch(monkeypatch, raw)
        out = loaders.get_omega_sales(None)  # type: ignore[arg-type]
        assert out["market"].tolist() == ["Car", "Light Truck"]
        assert out["family"].tolist() == ["BEV", "PHEV"]

    def test_nrcan_bev_columns_are_renamed(self, monkeypatch):
        raw = pd.DataFrame(
            {
                "Model year": [2022],
                "Make": ["A"],
                "Model": ["B"],
                "Vehicle class": ["Compact"],
                "Combined (kWh/100 km)": [18.0],
                "Range (km)": [300.0],
            }
        )
        self.patch(monkeypatch, raw)
        out = loaders.get_nrcan_bev_ratings(None)  # type: ignore[arg-type]
        assert out.iloc[0]["consumption"] == 18.0
        assert out.iloc[0]["range"] == 300.0
