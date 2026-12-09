"""Transportation parameter functions driven by the configuration options."""

import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation.demand import project_demands
from canoe.transportation.infrastructure import charging_seasonal_floors
from canoe.transportation.stocks import (
    bus_powertrain_shares,
    existing_road_stock,
    existing_vintage,
    sales_cohorts,
)
from canoe.transportation.survival import (
    survival_from_annual_rates,
    survival_from_scrappage_rates,
    survival_with_tail,
)
from canoe.transportation.technology_catalog import (
    Powertrain,
    TransportClass,
    TransportDemand,
)

ON = CANOEProvince.ONTARIO


class TestProjectedDemands:
    BASE = pd.DataFrame(
        {
            "region": [ON, ON, ON],
            "demand": [
                TransportDemand.Cars,
                TransportDemand.PassengerLightTrucks,
                TransportDemand.FreightRail,
            ],
            "value": [100.0, 50.0, 10.0],
        }
    )
    GDP = pd.DataFrame(
        {"region": [ON, ON], "period": [2025, 2030], "growth": [1.2, 1.4]}
    )

    def _values(self, demands: pd.DataFrame) -> dict:
        return {
            (row.demand, row.period): round(row.value, 6)
            for row in demands.itertuples()
        }

    def test_extrapolated_cars_leave_the_rest_to_light_trucks(self):
        cars = self.GDP.assign(growth=[1.3, 1.5])
        values = self._values(project_demands(self.BASE, self.GDP, cars))
        assert values[(TransportDemand.Cars, 2030)] == 150.0
        # (100 + 50) × 1.4 − 150
        assert values[(TransportDemand.PassengerLightTrucks, 2030)] == 60.0
        assert values[(TransportDemand.FreightRail, 2030)] == 14.0


class TestSurvival:
    def test_ends_where_temoa_reads_zero(self):
        steep = pd.Series([1.0, 0.01, 0.001])
        tailed = survival_with_tail(steep, 1e-5, None)
        assert tailed.to_dict() == {0: 1.0, 1: 0.01, 2: 0.001, 3: 0.0001, 4: 0.0}

    def test_moves_rates_compound_from_age_zero(self):
        # The rate at age a takes a vehicle of age a to a + 1
        survival = survival_from_annual_rates(pd.Series([0.9, 0.5, 0.5]))
        assert survival.round(4).tolist() == [1.0, 0.9, 0.45, 0.225]

    def test_nems_scrappage_from_age_one(self):
        survival = survival_from_scrappage_rates(pd.Series([0.5, 0.5], index=[1, 2]))
        assert survival.tolist() == [1.0, 0.5, 0.25]


def _fleet(region: CANOEProvince, sales: float, stock: float) -> pd.DataFrame:
    """Constant sales 2020-2023 and stock in 2023 of every sales class."""
    classes = [
        TransportClass.Cars,
        TransportClass.PassengerLightTrucks,
        TransportClass.FreightLightTrucks,
        TransportClass.MediumTrucks,
        TransportClass.HeavyTrucks,
    ]
    return pd.DataFrame(
        [
            (region, c, series, year, value)
            for c in classes
            for year in range(2020, 2024)
            for series, value in (("sales", sales), ("stock", stock))
        ],
        columns=["region", "transport_class", "series", "year", "value"],
    )


def _halving_curves() -> dict[TransportClass, pd.Series]:
    """Every class: half the vehicles left each year, none after 4 years."""
    curve = pd.Series([1.0, 0.5, 0.25, 0.125, 0.0])
    return {c: curve for c in TransportClass if c.has_survival_curve()}


class TestExistingStock:
    def test_vintage_holds_the_years_after_it(self):
        periods = [2015, 2020, 2022, 2024]
        assert [
            existing_vintage(y, periods) for y in (2010, 2016, 2020, 2021, 2025)
        ] == [
            2015,
            2015,
            2015,
            2020,
            2024,
        ]

    def test_cohorts_scaled_to_the_stock(self):
        # Sales 10/y 2020-2025 (2024-25 held), ages 5 to 0 in 2025: survivors are
        # 10 × (0 + 0 + 0.125 + 0.25 + 0.5 + 1) = 18.75, scaled to the stock of 23
        cohorts = sales_cohorts(
            _fleet(ON, 10.0, 23.0), _halving_curves(), [ON], 2020, 2025, False
        )
        cars = cohorts.loc[cohorts["transport_class"] == TransportClass.Cars]
        assert cars["survivors"].sum() == pytest.approx(23.0)
        assert cars["acquisitions"].tolist() == pytest.approx([10 * 23 / 18.75] * 6)

    def _stock(self, with_curves: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        cohorts = sales_cohorts(
            _fleet(ON, 10.0, 23.0), _halving_curves(), [ON], 2020, 2025, False
        )
        cohorts = cohorts.loc[cohorts["transport_class"] == TransportClass.Cars]
        shares = pd.DataFrame(
            {
                "region": ON,
                "transport_class": TransportClass.Cars,
                "year": range(2020, 2026),
                "powertrain": Powertrain.Gasoline,
                "share": 1.0,
            }
        )
        lifetime = pd.DataFrame(
            {
                "region": [ON],
                "transport_class": [TransportClass.Cars],
                "powertrain": [Powertrain.Gasoline],
                "lifetime": [3.0],
            }
        )
        return existing_road_stock(
            cohorts,
            shares,
            _halving_curves(),
            lifetime,
            [2015, 2020, 2022, 2024],
            2025,
            with_curves,
        )

    def test_installed_capacity_with_curves(self):
        stock, curves = self._stock(with_curves=True)
        # 2020 → vintage 2015 (retired by 2025: left out); 2021-22 → 2020;
        # 2023-24 → 2022; 2025 → 2024
        assert stock["vintage"].tolist() == [2020, 2022, 2024]
        factor = 23 / 18.75
        assert stock["capacity"].tolist() == pytest.approx(
            [20 * factor, 20 * factor, 10 * factor]
        )
        # The curve of vintage 2022 (2023 and 2024 sales): 1 at age 0, ends at 0;
        # in 2025 (age 3) the 2023 cars are 2 years old, the 2024 ones 1
        curve = curves.loc[curves["vintage"] == 2022, "fraction"].tolist()
        assert curve[0] == 1.0 and curve[-1] == 0.0
        assert curve[3] == pytest.approx((0.25 + 0.5) / 2)


class TestBusShares:
    def test_bus_shares_by_vehicle_km(self):
        energy = pd.DataFrame(
            {
                "region": ON,
                "transport_class": TransportClass.TransitBuses,
                "year": 2023,
                "fuel": ["diesel", "biodiesel", "electricity", "propane"],
                "value": [8.0, 1.0, 1.0, 5.0],
            }
        )
        # Electric buses use a third of the energy per km: 1 PJ is 3 diesel-PJ of
        # km; propane has no technology and is left out
        relative = {(TransportClass.TransitBuses, Powertrain.BatteryElectric): 1 / 3}
        shares = bus_powertrain_shares(energy, relative)
        assert dict(zip(shares["powertrain"], shares["share"].round(6))) == {
            Powertrain.Diesel: 0.75,
            Powertrain.BatteryElectric: 0.25,
        }


class TestChargers:
    def profile(self):
        return pd.DataFrame(
            {
                "region": [ON] * 4,
                "season": ["D001", "D001", "D002", "D002"],
                "tod": ["H01", "H02"] * 2,
                "factor": [0.1, 0.3, 0.4, 0.4],
            }
        )

    def test_no_flexibility_floors_each_day_at_its_profile_mean(self):
        floors = charging_seasonal_floors(self.profile(), 0.0)
        assert floors["season"].tolist() == ["D001", "D002"]
        assert floors["factor"].tolist() == pytest.approx([0.2, 0.4])

    def test_a_days_floor_does_not_depend_on_the_other_days(self):
        # Keeping only the second day leaves its floor as it was
        kept = self.profile().loc[lambda p: p["season"] == "D002"]
        assert charging_seasonal_floors(kept, 0.1)["factor"].tolist() == pytest.approx(
            [0.36]
        )
