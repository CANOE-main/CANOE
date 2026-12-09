import pandas as pd
import pytest

from canoe.common import CANOEProvince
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

ON = CANOEProvince.ONTARIO
PRICE = "Modeled Vehicle Price (2022$)"
GASOLINE = "Gasoline ICE Vehicle (spark ignition)"
DIESEL = "Diesel ICE Vehicle"


def atb(rows, category="Medium/Heavy Duty", trajectory="Mid"):
    """ATB frame from {(class, detail, year): price}."""
    return pd.DataFrame(
        [
            (trajectory, year, category, vehicle_class, "", detail, PRICE, value)
            for (vehicle_class, detail, year), value in rows.items()
        ],
        columns=[
            "trajectory", "year", "weight_category", "vehicle_class", "powertrain",
            "detail", "metric", "value",
        ],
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
            {("Compact", GASOLINE, 2025): 10.0, ("Pickup", GASOLINE, 2025): 30.0},
            category="Light Duty",
        )
        prices = ldv_atb_prices(table, "Mid", ldv_weights(Compact=3.0, Pickup=1.0))
        assert prices[("Car", P.Gasoline, 2025)] == pytest.approx(15.0)

    def test_plug_in_hybrid_ranges_have_their_own_prices(self):
        detail = "Gasoline Extended Range Plug-in Hybrid Electric Vehicle ({}-mile electric range)"
        table = atb(
            {("Compact", detail.format(35), 2025): 12.0, ("Compact", detail.format(50), 2025): 14.0},
            category="Light Duty",
        )
        prices = ldv_atb_prices(table, "Mid", ldv_weights(Compact=1.0))
        assert prices[("Car", P.GasolinePlugInHybrid35, 2025)] == 12.0
        assert prices[("Car", P.GasolinePlugInHybrid50, 2025)] == 14.0

    def test_light_duty_class_missing_a_powertrain_is_an_error(self):
        table = atb({("Compact", GASOLINE, 2025): 10.0}, category="Light Duty")
        with pytest.raises(ValueError, match="lacks"):
            ldv_atb_prices(table, "Mid", ldv_weights(Compact=1.0, Pickup=1.0))

    def test_other_trajectories_are_ignored(self):
        table = atb({("Compact", GASOLINE, 2025): 10.0}, "Light Duty", "Advanced")
        assert ldv_atb_prices(table, "Mid", ldv_weights(Compact=1.0)) == {}

    def test_heavy_duty_gasoline_and_gas_take_the_diesel_price(self):
        table = atb({("Class 8 A", DIESEL, 2025): 100.0})
        prices = mhdv_atb_prices(table, "Mid", {"Class 8 A": 1.0})
        for powertrain in (P.Diesel, P.Gasoline, P.CompressedNaturalGas):
            assert prices[(powertrain, 2025)] == 100.0

    def test_heavy_duty_plug_in_hybrid_has_its_own_price(self):
        table = atb({("Class 8 A", "Diesel Series Plug-in Hybrid Electric Vehicle", 2025): 150.0})
        assert mhdv_atb_prices(table, "Mid", {"Class 8 A": 1.0})[(P.DieselPlugInHybrid, 2025)] == 150.0

    def test_heavy_duty_is_the_weighted_mean_and_missing_classes_are_an_error(self):
        table = atb({("Class 3 A", DIESEL, 2025): 40.0, ("Class 4 A", DIESEL, 2025): 80.0})
        weights = {"Class 3 A": 0.25, "Class 4 A": 0.75}
        assert mhdv_atb_prices(table, "Mid", weights)[(P.Diesel, 2025)] == pytest.approx(70.0)
        with pytest.raises(ValueError, match="lacks"):
            mhdv_atb_prices(table.iloc[:1], "Mid", weights)

    def test_buses_are_the_same_in_every_province(self):
        table = atb(
            {
                ("Class 3 Medium School", DIESEL, 2025): 40.0,
                ("Class 7 Medium School", DIESEL, 2025): 60.0,
                ("Class 8 Transit Heavy", DIESEL, 2025): 200.0,
            }
        )
        by_class = mhdv_prices_by_class(table, "Mid", {}, [ON, CANOEProvince.QUEBEC])
        assert by_class[(ON, TransportClass.SchoolBuses)][(P.Diesel, 2025)] == 50.0
        assert by_class[(CANOEProvince.QUEBEC, TransportClass.TransitBuses)][(P.Diesel, 2025)] == 200.0

    def test_trucks_follow_their_weights(self):
        table = atb({("Class 8 A", DIESEL, 2025): 100.0, ("Class 8 B", DIESEL, 2025): 200.0})
        weights = {(ON, TransportClass.HeavyTrucks): {"Class 8 A": 0.5, "Class 8 B": 0.5}}
        by_class = mhdv_prices_by_class(table, "Mid", weights, [ON])
        assert by_class[(ON, TransportClass.HeavyTrucks)][(P.Diesel, 2025)] == 150.0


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
