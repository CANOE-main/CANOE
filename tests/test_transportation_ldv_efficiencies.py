import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation.efficiencies import atb_energy_per_km
from canoe.transportation.ldv_efficiencies import (
    class_ratings,
    ldv_atb_consumption,
    ldv_efficiencies,
)
from canoe.transportation.technology_catalog import Powertrain, TransportClass
from tests.atb_frames import atb_frame

ON = CANOEProvince.ONTARIO
P = Powertrain
CARS, LTP = TransportClass.Cars, TransportClass.PassengerLightTrucks


def classified(*rows):
    """Classified rows from (year, make, model, class, powertrain, mj)."""
    return pd.DataFrame(
        rows, columns=["year", "make", "model", "vehicle_class", "powertrain", "mj"]
    )


def weights(**stock):
    """NRCan weights of cars from {class: stock}."""
    return pd.DataFrame(
        [("nrcan", "Car", cls, n) for cls, n in stock.items()],
        columns=["basis", "ceud_class", "vehicle_class", "fit_active_stock"],
    )


class TestClassRatings:
    def test_median_of_trims_then_of_models_then_weighted_over_classes(self):
        out = class_ratings(
            classified(
                # Model A has three trims (median 2), model B one (4): class median 3
                (2020, "m", "A", "Compact", P.Gasoline, 1.0),
                (2020, "m", "A", "Compact", P.Gasoline, 2.0),
                (2020, "m", "A", "Compact", P.Gasoline, 9.0),
                (2020, "m", "B", "Compact", P.Gasoline, 4.0),
                (2020, "m", "C", "Mid-size", P.Gasoline, 7.0),
            ),
            weights(**{"Compact": 3.0, "Mid-size": 1.0}),
        )
        assert out[("Car", P.Gasoline, 2020)] == pytest.approx((3 * 3.0 + 1 * 7.0) / 4)


def atb_rows(economies):
    """ATB light-duty rows from {(class, powertrain, year): mi/gge}."""
    return atb_frame(
        [(cls, p, year, mpg) for (cls, p, year), mpg in economies.items()],
        segment="light",
    )


class TestAtb:
    def test_battery_electric_vehicles_use_the_electricity_per_gallon_equivalent(self):
        table = atb_rows({("A", P.BatteryElectric300, 2025): 100.0})
        w = pd.DataFrame(
            [("atb", "Car", "A", 1.0)],
            columns=["basis", "ceud_class", "vehicle_class", "fit_active_stock"],
        )
        out = ldv_atb_consumption(table, "Mid", w)
        assert out[("Car", P.BatteryElectric300, 2025)] == pytest.approx(
            atb_energy_per_km(100.0, True, "gasoline")
        )


def run(keys, rated, atb, existing=(2020,), weights_=None, load=2.0, **kwargs):
    frame = pd.DataFrame(
        [(ON, c, p, v) for c, p, v in keys],
        columns=["region", "transport_class", "powertrain", "vintage"],
    )
    loads = pd.DataFrame(
        [(ON, c, y, load) for c in (CARS, LTP) for y in range(2018, 2024)],
        columns=["region", "transport_class", "year", "load"],
    )
    return ldv_efficiencies(
        frame,
        loads,
        rated,
        atb,
        weights_ or {},
        kwargs.get("range_shares", {}),
        list(existing),
        kwargs.get("reference_year", 2025),
        2023,
        {2025: 2030},
    )


class TestLdvEfficiencies:
    RATED = {("Car", P.Gasoline, y): v for y, v in {2021: 3.0, 2022: 2.0, 2023: 1.0}.items()}
    ATB = {("Car", P.Gasoline, 2023): 2.0, ("Car", P.Gasoline, 2030): 1.0, ("Car", P.Gasoline, 2035): 0.5}

    def test_new_vintage_is_the_anchor_indexed_by_the_atb_year(self):
        # Anchor: the years of the latest existing vintage (2021 to 2025) up to 2023
        out = run([(CARS, P.Gasoline, 2025)], self.RATED, self.ATB)
        anchor = (3.0 + 2.0 + 1.0) / 3
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / (anchor * 1.0 / 2.0))


class TestElectricEfficiencies:
    GASOLINE = {("Car", P.Gasoline, y): 3.0 for y in (2021, 2022, 2023)}
    RATED = {
        **GASOLINE,
        **{("Car", P.BatteryElectric150, y): 1.0 for y in (2021, 2022, 2023)},
        **{("Car", P.BatteryElectric300, y): 0.8 for y in (2021, 2022, 2023)},
    }
    ATB = {
        ("Car", p, y): v
        for p, values in {
            P.Gasoline: {2023: 3.0, 2030: 3.0},
            P.BatteryElectric150: {2023: 1.0, 2030: 0.9},
            P.BatteryElectric200: {2023: 0.9, 2030: 0.8},
            P.BatteryElectric300: {2023: 0.8, 2030: 0.6},
            P.BatteryElectric400: {2023: 0.7, 2030: 0.5},
        }.items()
        for y, v in values.items()
    }
    SHARES = {
        ("Car", "BEV"): {
            P.BatteryElectric150: 0.5,
            P.BatteryElectric200: 0.0,
            P.BatteryElectric300: 0.5,
            P.BatteryElectric400: 0.0,
        }
    }

    def test_archetype_is_the_harmonic_mean_weighted_by_sales(self):
        out = run(
            [
                (CARS, P.BatteryElectric150, 2025),
                (CARS, P.BatteryElectric300, 2025),
                (CARS, P.BatteryElectricArchetype, 2025),
            ],
            self.RATED,
            self.ATB,
            range_shares=self.SHARES,
        )
        e150, e300, representative = out["efficiency"].tolist()
        assert representative == pytest.approx(1 / (0.5 / e150 + 0.5 / e300))
