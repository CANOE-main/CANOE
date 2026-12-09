import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation.loaders import atb_price_basis
from canoe.transportation.purchase_costs import (
    investment_cost_notes,
    ldv_atb_prices,
    mhdv_atb_prices,
    mhdv_prices_by_class,
    price_at,
    road_investment_costs,
)
from canoe.transportation.technology_catalog import Powertrain as P
from canoe.transportation.technology_catalog import TransportClass
from tests.atb_frames import atb_frame

ON = CANOEProvince.ONTARIO
PRICE = "Modeled Vehicle Price (2022$)"
CLASSES = {
    "Heavy A": (8, "regional_haul"),
    "Heavy B": (8, "regional_haul"),
    "Medium 3": (3, "other"),
    "Medium 4": (4, "other"),
}


def atb(rows, segment="medium_heavy", trajectory="Mid"):
    """ATB price frame from {(class, powertrain, year): price}."""
    return atb_frame(
        [(c, p, year, value) for (c, p, year), value in rows.items()],
        metric="price",
        segment=segment,
        trajectory=trajectory,
        classes=CLASSES,
    )


def ldv_weights(**stocks):
    return pd.DataFrame(
        {
            "basis": "atb",
            "ceud_class": "Car",
            "vehicle_class": list(stocks),
            "fit_active_stock": list(stocks.values()),
        }
    )


class TestAtbPrices:
    def test_light_duty_is_the_stock_weighted_mean_of_the_size_classes(self):
        table = atb(
            {("Compact", P.Gasoline, 2025): 10.0, ("Pickup", P.Gasoline, 2025): 30.0},
            segment="light",
        )
        prices = ldv_atb_prices(table, "Mid", ldv_weights(Compact=3.0, Pickup=1.0))
        assert prices[("Car", P.Gasoline, 2025)] == pytest.approx(15.0)

    def test_plug_in_hybrid_ranges_have_their_own_prices(self):
        table = atb(
            {
                ("Compact", P.GasolinePlugInHybrid35, 2025): 12.0,
                ("Compact", P.GasolinePlugInHybrid50, 2025): 14.0,
            },
            segment="light",
        )
        prices = ldv_atb_prices(table, "Mid", ldv_weights(Compact=1.0))
        assert prices[("Car", P.GasolinePlugInHybrid35, 2025)] == 12.0
        assert prices[("Car", P.GasolinePlugInHybrid50, 2025)] == 14.0

    def test_light_duty_class_missing_a_powertrain_is_an_error(self):
        table = atb({("Compact", P.Gasoline, 2025): 10.0}, segment="light")
        with pytest.raises(ValueError, match="lacks"):
            ldv_atb_prices(table, "Mid", ldv_weights(Compact=1.0, Pickup=1.0))

    def test_other_trajectories_are_ignored(self):
        table = atb({("Compact", P.Gasoline, 2025): 10.0}, "light", "Advanced")
        assert ldv_atb_prices(table, "Mid", ldv_weights(Compact=1.0)) == {}

    def test_fuel_economy_rows_are_not_prices(self):
        economy = atb_frame([("Compact", P.Gasoline, 2025, 30.0)], segment="light")
        assert ldv_atb_prices(economy, "Mid", ldv_weights(Compact=1.0)) == {}

    def test_heavy_duty_gasoline_and_gas_take_the_diesel_price(self):
        table = atb({("Heavy A", P.Diesel, 2025): 100.0})
        prices = mhdv_atb_prices(table, "Mid", {"Heavy A": 1.0})
        for powertrain in (P.Diesel, P.Gasoline, P.CompressedNaturalGas):
            assert prices[(powertrain, 2025)] == 100.0

    def test_heavy_duty_plug_in_hybrid_has_its_own_price(self):
        table = atb({("Heavy A", P.DieselPlugInHybrid, 2025): 150.0})
        assert mhdv_atb_prices(table, "Mid", {"Heavy A": 1.0})[(P.DieselPlugInHybrid, 2025)] == 150.0

    def test_heavy_duty_is_the_weighted_mean_and_missing_classes_are_an_error(self):
        table = atb({("Medium 3", P.Diesel, 2025): 40.0, ("Medium 4", P.Diesel, 2025): 80.0})
        weights = {"Medium 3": 0.25, "Medium 4": 0.75}
        assert mhdv_atb_prices(table, "Mid", weights)[(P.Diesel, 2025)] == pytest.approx(70.0)
        with pytest.raises(ValueError, match="lacks"):
            mhdv_atb_prices(table.iloc[:1], "Mid", weights)

    def test_every_truck_and_bus_class_has_its_own_prices(self):
        table = atb({("Heavy A", P.Diesel, 2025): 100.0, ("Heavy B", P.Diesel, 2025): 200.0})
        weights = {
            (ON, TransportClass.HeavyTrucks): {"Heavy A": 0.5, "Heavy B": 0.5},
            (ON, TransportClass.TransitBuses): {"Heavy B": 1.0},
        }
        by_class = mhdv_prices_by_class(table, "Mid", weights)
        assert by_class[(ON, TransportClass.HeavyTrucks)][(P.Diesel, 2025)] == 150.0
        assert by_class[(ON, TransportClass.TransitBuses)][(P.Diesel, 2025)] == 200.0


class TestPriceBasis:
    def test_currency_and_year_of_the_prices(self):
        table = atb({("Heavy A", P.Diesel, 2025): 100.0})
        assert atb_price_basis(table) == ("USD", 2022)

    def test_atb_without_prices_is_an_error(self):
        economy = atb_frame([("Heavy A", P.Diesel, 2025, 8.0)])
        with pytest.raises(ValueError, match="0 currency bases"):
            atb_price_basis(economy)


class TestPriceAt:
    def test_linear_between_atb_years(self):
        assert price_at({2025: 10.0, 2030: 20.0}, 2027) == pytest.approx(14.0)

    def test_outside_the_atb_years_is_an_error(self):
        with pytest.raises(ValueError, match="2051"):
            price_at({2025: 10.0, 2050: 20.0}, 2051)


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

    def run(self, keys, rpe=None, shares=None):
        frame = pd.DataFrame(
            [(ON, c, p, v) for c, p, v in keys],
            columns=["region", "transport_class", "powertrain", "vintage"],
        )
        return road_investment_costs(
            frame, self.LDV, self.MHDV, shares or {}, self.YEARS, 1.25, rpe
        )

    def test_cost_is_the_interpolated_price_in_cad_over_a_thousand(self):
        out = self.run([(self.CARS, P.Gasoline, 2025)])
        # 2026: 22,000 USD, x 1.25, per thousand vehicles
        assert out["cost"].tolist() == [pytest.approx(22_000 * 1.25 / 1000)]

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

    def test_archetype_range_without_a_price_is_an_error(self):
        shares = {("Car", "BEV"): {P.BatteryElectric200: 1.0}}
        with pytest.raises(ValueError, match="BEV200"):
            self.run([(self.CARS, P.BatteryElectricArchetype, 2030)], shares=shares)

    def test_rows_without_a_price_are_left_out(self):
        out = self.run(
            [
                (self.CARS, P.Gasoline, 2020),  # existing vintage
                (self.CARS, P.CompressedNaturalGas, 2030),  # no ATB price
                (TransportClass.Motorcycles, P.Gasoline, 2030),  # other source
                (self.HEAVY, P.BatteryElectric, 2030),  # no price
                (self.CARS, P.Gasoline, 2030),
            ]
        )
        assert out["powertrain"].tolist() == [P.Gasoline]

    def test_vintage_outside_the_atb_years_is_an_error(self):
        frame = pd.DataFrame(
            [(ON, self.CARS, P.Gasoline, 2060)],
            columns=["region", "transport_class", "powertrain", "vintage"],
        )
        with pytest.raises(ValueError, match="2061"):
            road_investment_costs(frame, self.LDV, self.MHDV, {}, {2060: 2061}, 1.0, None)

    def test_notes_say_whether_prices_are_manufacturing_costs(self):
        assert "retail price equivalent" in investment_cost_notes(True)
        assert "(retail price)" in investment_cost_notes(False)
