"""Transportation parameter functions driven by the configuration options."""

import pandas as pd
import pytest
from canoe_schema.v4_0 import OperatorCode

from canoe.common import CANOEProvince
from canoe.common.projections import DemandProjectionPoint
from canoe.transportation.costs import manufacturing_costs
from canoe.transportation.demand import (
    base_year_demands,
    car_growth_by_period,
    car_growth_rates,
    extend_beyond_observed,
    historical_growth_rate,
    offroad_activity,
    project_demands,
)
from canoe.transportation.infrastructure import (
    charger_capacity_factors,
    charging_seasonal_floors,
    charging_capacity_factors,
)
from canoe.transportation.lifetimes import bus_lifetimes, vehicle_lifetimes
from canoe.transportation.loaders import (
    ceud_offroad_energy,
    ceud_offroad_intensity,
    ceud_road_activity,
)
from canoe.transportation.stocks import (
    bus_powertrain_shares,
    existing_road_stock,
    existing_vintage,
    keep_alive,
    linear_cohorts,
    road_fuel_shares,
    sales_cohorts,
    shares_of_year,
    without_negligible_capacity,
)
from canoe.transportation.survival import (
    class_survival_curves,
    median_lifetime,
    survival_curves,
    survival_from_annual_rates,
    survival_from_scrappage_rates,
    survival_with_tail,
)
from canoe.transportation.technology_catalog import (
    Infrastructure,
    Powertrain,
    TransportClass,
    TransportDemand,
    VehicleTechnology,
)
from canoe.transportation.utilisation import (
    road_capacity_factors,
    road_capacity_to_activity,
)

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC


class TestHistoricalGrowth:
    def test_only_the_last_10_years(self):
        years = range(2000, 2024)
        series = pd.Series(
            [1.0 if y < 2013 else 1.05 ** (y - 2013) for y in years], index=years
        )
        series[2005] = 1000.0  # out of the history
        assert historical_growth_rate(series) == pytest.approx(0.05)

    def test_skips_changes_from_and_to_pandemic_years(self):
        series = pd.Series(
            {2018: 100.0, 2019: 110.0, 2020: 10.0, 2021: 500.0, 2022: 550.0}
        )
        assert historical_growth_rate(series) == pytest.approx(0.1)

    def test_a_series_ending_at_zero_doesnt_grow(self):
        assert historical_growth_rate(pd.Series({2022: 5.0, 2023: 0.0})) == 0.0

    def test_no_change_outside_the_pandemic(self):
        with pytest.raises(ValueError, match="No change between consecutive years"):
            historical_growth_rate(pd.Series({2019: 5.0, 2020: 4.0, 2021: 6.0}))

    def test_observed_up_to_the_last_year_is_unchanged(self):
        series = pd.Series({2022: 1.0, 2023: 2.0})
        assert extend_beyond_observed(series, 2023, extrapolate=True).equals(series)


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

    def test_cars_above_the_total(self):
        cars = self.GDP.assign(growth=[1.3, 2.5])
        with pytest.raises(ValueError, match="ON 2030"):
            project_demands(self.BASE, self.GDP, cars)

    def test_car_growth_read_at_the_period_start(self):
        rates = pd.DataFrame({"region": [ON], "rate": [0.1]})
        growth = car_growth_by_period(
            rates, 2023, [2025, 2030], 5, DemandProjectionPoint.PeriodStart
        )
        assert growth["growth"].round(4).tolist() == [1.21, 1.9487]


def _ceud(rows: list[tuple[str, int, str, str, str, float, str]]) -> pd.DataFrame:
    """CEUD rows as cached: region code, table, series group, raw series, series
    name, value (2023) and unit."""
    return pd.DataFrame(
        [
            {
                "region_code": region,
                "is_aggregate": region in ("ATL", "CAN"),
                "table_id": table,
                "series_group": group,
                "raw_series": raw,
                "series_name": name,
                "year": 2023,
                "value": value,
                "unit": unit,
            }
            for region, table, group, raw, name, value, unit in rows
        ]
    )


def _road_rows(region: str) -> list[tuple[str, int, str, str, str, float, str]]:
    groups = [
        (20, "Cars", "Passenger"),
        (28, "School Buses", "Passenger"),
        (29, "Urban Transit", "Passenger"),
        (30, "Inter-City Buses", "Passenger"),
        (32, "Motorcycle", "Passenger"),
        (34, "Passenger Light Trucks", "Passenger"),
        (35, "Freight Light Trucks", "Tonne"),
        (36, "Medium Trucks", "Tonne"),
        (36, "Heavy Trucks", "Tonne"),
    ]
    return [
        (
            region,
            table,
            group,
            f"{group}|Activity|{unit}-kilometres (millions)",
            f"Activity|{unit}-kilometres (millions)",
            1000.0 * (i + 1),
            "millions",
        )
        for i, (table, group, unit) in enumerate(groups)
    ]


def _energy_rows(region: str) -> list[tuple[str, int, str, str, str, float, str]]:
    totals = [
        (14, "Passenger Air Transportation Energy Use (PJ)"),
        (15, "Freight Air Transportation Energy Use (PJ)"),
        (17, "Passenger Rail Transportation Energy Use1 (PJ)"),
        (18, "Freight Rail Transportation Energy Use1 (PJ)"),
        (19, "Marine1 Transportation Energy Use (PJ)"),
    ]
    by_mode = "Energy Use by Transportation Mode (PJ)"
    return [
        *((region, t, name, name, name, 10.0, "PJ") for t, name in totals),
        # Off-road twice in table 7: in the total block and by mode
        (
            region,
            7,
            "Total Energy Use (PJ)",
            "Total Energy Use (PJ)|Off-Road1",
            "Off-Road1",
            5.0,
            "PJ",
        ),
        (region, 7, by_mode, f"{by_mode}|Off-Road1", "Off-Road1", 5.0, "PJ"),
    ]


def _intensity_rows() -> list[tuple[str, int, str, str, str, float, str]]:
    return [
        ("CAN", t, "x", "x", "Energy Intensity (MJ/Pkm)", 2.0, "MJ/Pkm")
        for t in (20, 21, 26, 27, 28)
    ]


class TestCEUDLoaders:
    def test_road_activity_in_billions_per_province(self):
        activity = ceud_road_activity(_ceud(_road_rows("ON") + _road_rows("ATL")))
        assert set(activity["region"]) == {ON}
        trucks = activity.loc[activity["demand"] == TransportDemand.HeavyTrucks]
        assert trucks["value"].tolist() == [9.0]

    def test_road_activity_missing_table(self):
        with pytest.raises(ValueError, match="no activity row"):
            ceud_road_activity(_ceud(_road_rows("ON")[1:]))

    def test_offroad_energy_reads_the_mode_row_of_table_7(self):
        energy = ceud_offroad_energy(_ceud(_energy_rows("ON")))
        assert len(energy) == 6
        assert energy.loc[
            energy["demand"] == TransportDemand.OffRoad, "value"
        ].tolist() == [5.0]

    def test_national_intensity_only(self):
        rows = _intensity_rows() + [
            ("ON", 20, "Cars", "x", "Energy Intensity (MJ/Pkm)", 9.0, "MJ/Pkm")
        ]
        intensity = ceud_offroad_intensity(_ceud(rows))
        assert set(intensity["value"]) == {2.0}
        assert set(intensity["demand"]) == {
            TransportDemand.PassengerAir,
            TransportDemand.FreightAir,
            TransportDemand.PassengerRail,
            TransportDemand.FreightRail,
            TransportDemand.FreightMarine,
        }


class TestBaseYearDemands:
    def _activity(self) -> pd.DataFrame:
        ceud = _ceud(_road_rows("ON") + _energy_rows("ON") + _intensity_rows())
        return pd.concat(
            [
                ceud_road_activity(ceud),
                offroad_activity(
                    ceud_offroad_energy(ceud), ceud_offroad_intensity(ceud)
                ),
            ]
        )

    def test_every_demand_of_the_base_year(self):
        base = base_year_demands(self._activity(), 2023, [ON], extrapolate=False)
        assert set(base["demand"]) == set(TransportDemand)
        # 10 PJ over 2 MJ/pkm: 5 billion pkm; off-road energy stays in PJ
        values = dict(zip(base["demand"], base["value"]))
        assert values[TransportDemand.PassengerAir] == 5.0
        assert values[TransportDemand.OffRoad] == 5.0

    def test_province_without_data(self):
        with pytest.raises(ValueError, match="No activity for QC Cars"):
            base_year_demands(self._activity(), 2023, [ON, QC], extrapolate=False)

    def test_twice_the_same_year(self):
        activity = self._activity()
        with pytest.raises(ValueError, match="given twice"):
            base_year_demands(
                pd.concat([activity, activity.iloc[:1]]), 2023, [ON], extrapolate=False
            )

    def test_mode_without_national_intensity(self):
        ceud = _ceud(_energy_rows("ON") + _intensity_rows())
        intensity = ceud_offroad_intensity(ceud)
        intensity = intensity.loc[intensity["demand"] != TransportDemand.FreightRail]
        with pytest.raises(ValueError, match="FreightRail 2023"):
            offroad_activity(ceud_offroad_energy(ceud), intensity)

    def test_car_growth_rates_per_province(self):
        years = range(2013, 2024)
        activity = pd.DataFrame(
            [(ON, TransportDemand.Cars, y, 100 * 1.02 ** (y - 2013)) for y in years],
            columns=["region", "demand", "year", "value"],
        )
        rates = car_growth_rates(activity, [ON])
        assert rates["rate"].round(6).tolist() == [0.02]


class TestSurvival:
    CURVE = pd.Series([1.0, 0.5, 0.25])

    def test_ends_the_year_after_reaching_the_threshold(self):
        assert list(survival_with_tail(self.CURVE, 0.25, None).items()) == [
            (0, 1.0),
            (1, 0.5),
            (2, 0.25),
            (3, 0.0),
        ]

    def test_a_curve_ending_at_zero_is_kept(self):
        curve = pd.Series([1.0, 0.5, 0.0])
        assert survival_with_tail(curve, 0.005, None).equals(curve)

    def test_max_age_cuts_the_source_curve(self):
        assert survival_with_tail(self.CURVE, 0.1, 2).to_dict() == {
            0: 1.0,
            1: 0.5,
            2: 0.0,
        }

    def test_a_flat_tail_needs_a_max_age(self):
        flat = pd.Series([1.0, 0.6, 0.6])
        with pytest.raises(ValueError, match="survival_curve_max_age"):
            survival_with_tail(flat, 0.005, None)
        assert survival_with_tail(flat, 0.005, 5).to_dict() == {
            0: 1.0,
            1: 0.6,
            2: 0.6,
            3: 0.6,
            4: 0.6,
            5: 0.0,
        }

    def test_ends_where_temoa_reads_zero(self):
        steep = pd.Series([1.0, 0.01, 0.001])
        tailed = survival_with_tail(steep, 1e-5, None)
        assert tailed.to_dict() == {0: 1.0, 1: 0.01, 2: 0.001, 3: 0.0001, 4: 0.0}

    @pytest.mark.parametrize(
        ("curve", "message"),
        [
            (pd.Series([0.9, 0.5]), "start at 1"),
            (pd.Series([1.0, 0.5], index=[0, 2]), "every year"),
            (pd.Series([1.0, 0.4, 0.5]), "increases"),
        ],
    )
    def test_invalid_source_curves(self, curve: pd.Series, message: str):
        with pytest.raises(ValueError, match=message):
            survival_with_tail(curve, 0.005, None)

    def test_median_is_the_first_age_at_most_half(self):
        assert median_lifetime(survival_with_tail(self.CURVE, 0.1, None)) == 1

    def test_frames_only_for_the_classes_with_a_curve(self):
        curves = {TransportClass.Cars: survival_with_tail(self.CURVE, 0.25, None)}
        technologies = [
            VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, True),
            VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, False),
            VehicleTechnology(TransportClass.Motorcycles, Powertrain.Gasoline, False),
        ]
        frame = survival_curves(curves, technologies, [ON], [2020], [2025, 2030])
        assert set(frame["vintage"]) == {2020, 2025, 2030}
        assert set(frame["transport_class"]) == {TransportClass.Cars}
        assert len(frame) == 3 * 4

    def test_moves_rates_compound_from_age_zero(self):
        # The rate at age a takes a vehicle of age a to a + 1
        survival = survival_from_annual_rates(pd.Series([0.9, 0.5, 0.5]))
        assert survival.round(4).tolist() == [1.0, 0.9, 0.45, 0.225]

    def test_nems_scrappage_from_age_one(self):
        survival = survival_from_scrappage_rates(pd.Series([0.5, 0.5], index=[1, 2]))
        assert survival.tolist() == [1.0, 0.5, 0.25]

    def test_moves_classes(self):
        rates = pd.DataFrame(
            [
                (source, age, 0.9)
                for source in (
                    "Passenger Cars",
                    "Light-duty Trucks (Passenger and Light Commercial)",
                    "Heavy-duty Vehicles (Buses, Single Unit Trucks and Combination Trucks)",
                )
                for age in range(3)
            ],
            columns=["source_class", "age", "rate"],
        )
        curves = class_survival_curves("moves", rates, pd.DataFrame(), pd.DataFrame())
        assert set(curves) == {c for c in TransportClass if c.has_survival_curve()}
        # Medium trucks retire as heavy ones: MOVES has one heavy-duty curve
        assert curves[TransportClass.MediumTrucks].equals(
            curves[TransportClass.HeavyTrucks]
        )

    def test_nhtsa_nems_needs_the_class_mix(self):
        with pytest.raises(ValueError, match="light-duty class mix"):
            class_survival_curves(
                "nhtsa_nems", pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            )


class TestLifetimes:
    BUSES = (
        VehicleTechnology(TransportClass.TransitBuses, Powertrain.Diesel, True),
        VehicleTechnology(TransportClass.SchoolBuses, Powertrain.FuelCell, False),
    )
    USEFUL_LIFE = pd.DataFrame(
        {
            "region": [None, None, ON, ON],
            "year": [2020, 2020, 2016, 2020],
            "bus_type": ["Diesel buses", "Electric buses"] + ["Diesel buses"] * 2,
            "lifetime": [13.0, 15.0, 16.0, 12.0],
        }
    )

    def test_buses_latest_provincial_survey_else_canada(self):
        lifetimes = bus_lifetimes(self.USEFUL_LIFE, list(self.BUSES), [ON, QC])
        values = {(r.region, r.powertrain): r.lifetime for r in lifetimes.itertuples()}
        assert values == {
            (ON, Powertrain.Diesel): 12.0,
            (QC, Powertrain.Diesel): 13.0,
            # Fuel cell buses take the electric buses' life
            (ON, Powertrain.FuelCell): 15.0,
            (QC, Powertrain.FuelCell): 15.0,
        }

    def test_every_technology_gets_one(self):
        cars = VehicleTechnology(TransportClass.Cars, Powertrain.Gasoline, False)
        rail = VehicleTechnology(TransportClass.FreightRail, Powertrain.Diesel, False)
        curve = pd.Series([1.0, 0.8, 0.4, 0.0])
        lifetimes = vehicle_lifetimes(
            [cars, rail, *self.BUSES],
            [ON],
            {TransportClass.Cars: curve},
            bus_lifetimes(self.USEFUL_LIFE, list(self.BUSES), [ON]),
            pd.DataFrame(
                {"transport_class": [TransportClass.FreightRail], "lifetime": [25.0]}
            ),
        )
        assert dict(zip(lifetimes["transport_class"], lifetimes["lifetime"])) == {
            TransportClass.Cars: 2.0,
            TransportClass.FreightRail: 25.0,
            TransportClass.TransitBuses: 12.0,
            TransportClass.SchoolBuses: 15.0,
        }

    def test_missing_lifetime(self):
        rail = VehicleTechnology(TransportClass.FreightRail, Powertrain.Diesel, False)
        empty = pd.DataFrame(columns=["transport_class", "lifetime"])
        with pytest.raises(ValueError, match="No lifetime for T_HDV_RF_DSL-NEW ON"):
            vehicle_lifetimes([rail], [ON], {}, pd.DataFrame(columns=["region"]), empty)


class TestCosts:
    def test_no_rpe_for_motorcycles(self):
        retail = pd.DataFrame(
            {"transport_class": [TransportClass.Motorcycles], "cost": [10.0]}
        )
        with pytest.raises(ValueError, match="for motorcycles"):
            manufacturing_costs(retail, 1.5, 1.2)

    def test_other_columns_kept(self):
        retail = pd.DataFrame(
            {
                "region": [ON],
                "transport_class": [TransportClass.SchoolBuses],
                "cost": [120.0],
            }
        )
        costs = manufacturing_costs(retail, 1.5, 1.2)
        assert costs.to_dict("records") == [
            {
                "region": ON,
                "transport_class": TransportClass.SchoolBuses,
                "cost": 100.0,
            }
        ]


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

    def test_suppressed_years_take_the_nearest_data(self):
        counts = pd.DataFrame(
            {
                "year": [2011, 2011, 2017, 2017, 2017],
                "fuel_type": [
                    "Gasoline",
                    "Diesel",
                    "Gasoline",
                    "Diesel",
                    "Battery electric",
                ],
                "count": [float("nan"), float("nan"), 80.0, 10.0, 10.0],
            }
        )
        # 2014: inside the table (from 2011) but suppressed: the first data year
        assert shares_of_year(
            counts, 2014, ["Gasoline", "Diesel", "Battery electric"]
        ) == {
            "Battery electric": 0.1,
            "Diesel": 0.1,
            "Gasoline": 0.8,
        }
        # 2005: before the table: gasoline and diesel only
        assert shares_of_year(
            counts, 2005, ["Gasoline", "Diesel", "Battery electric"]
        ) == {
            "Diesel": pytest.approx(1 / 9),
            "Gasoline": pytest.approx(8 / 9),
        }

    def _shares(self, medium_bev: float) -> pd.DataFrame:
        new = pd.DataFrame(
            [
                (None, 2020, kind, fuel, count)
                for kind in ("Passenger cars", "Pickup trucks")
                for fuel, count in (
                    ("Gasoline", 90.0),
                    ("Battery electric", 10.0),
                    ("Other fuel types", 5.0),
                )
            ],
            columns=["region", "year", "vehicle_type", "fuel_type", "count"],
        )
        medium = "Total, vehicles weighing 4,536 to 11,793 kilograms"
        stock = pd.DataFrame(
            [
                (ON, 2020, medium, "Gasoline", 40.0),
                (ON, 2020, medium, "Diesel", 50.0),
                (ON, 2020, medium, "Battery electric", medium_bev),
            ],
            columns=["region", "year", "vehicle_type", "fuel_type", "count"],
        )
        # Ontario takes Canada's (None) light-duty shares
        return road_fuel_shares(new, stock, [2020], [ON], {ON: None})

    def test_fuel_shares_by_class(self):
        shares = self._shares(10.0)
        by_class = shares.groupby("transport_class")["share"].sum()
        assert by_class.round(9).to_dict() == {c: 1.0 for c in by_class.index}
        # "Other fuel types" left out, the rest renormalised
        cars = shares.loc[shares["transport_class"] == TransportClass.Cars]
        assert dict(zip(cars["powertrain"], cars["share"])) == {
            Powertrain.Gasoline: 0.9,
            Powertrain.BatteryElectric: 0.1,
        }
        heavy = shares.loc[shares["transport_class"] == TransportClass.HeavyTrucks]
        assert heavy["powertrain"].tolist() == [Powertrain.Diesel]

    def test_suppressed_medium_trucks(self):
        with pytest.raises(ValueError, match="suppressed"):
            self._shares(float("nan"))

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

    def test_surviving_stock_without_curves(self):
        stock, curves = self._stock(with_curves=False)
        assert curves.empty
        # Survivors add up to the stock. With a 3-year lifetime, cohorts built before
        # 2023 or in a vintage before 2023 retire before 2025: only vintage 2024
        # (the 2025 cohort) is left, holding the whole stock
        assert stock["capacity"].sum() == pytest.approx(23.0)
        assert set(stock["vintage"]) == {2024}


class TestFixedLifetimeStock:
    def test_linear_cohorts_retire_early_when_service_falls(self):
        # 100, then 40: the first cohort (90 left at a 10-year lifetime) is scaled
        # down to 40 and nothing is added
        additions = linear_cohorts(pd.Series([100.0, 40.0], index=[2000, 2001]), 10)
        assert additions.round(6).tolist() == [round(40 / 0.9, 6), 0.0]

    def test_keep_alive_spreads_retired_cohorts(self):
        cohorts = pd.DataFrame(
            {
                "tech": ["A", "A", "B"],
                "year": [2000, 2020, 2000],
                "vintage": [2000, 2020, 2000],
                "lifetime": [10.0, 10.0, 10.0],
                "capacity": [1.0, 3.0, 5.0],
            }
        )
        kept, orphans = keep_alive(cohorts, ["tech"], 2025)
        # A keeps its total (4) in its 2020 cohort; B has nothing alive
        assert kept[["tech", "capacity"]].values.tolist() == [["A", 4.0]]
        assert orphans.values.tolist() == [["B", 5.0]]

    def test_bus_shares_by_vehicle_km(self):
        energy = pd.DataFrame(
            {
                "region": ON,
                "transport_class": TransportClass.TransitBuses,
                "year": 2023,
                "fuel": ["Diesel Fuel Oil", "Biodiesel Fuel", "Electricity", "Propane"],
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
    def test_exact_utilisation_without_a_profile(self):
        factors = charger_capacity_factors([ON], 0.25, 0.3, with_profile=False)
        assert [
            (row.infrastructure, row.operator, row.factor)
            for row in factors.itertuples()
        ] == [
            (Infrastructure.LightDutyChargers, OperatorCode.E, 0.25),
            (Infrastructure.MediumHeavyDutyChargers, OperatorCode.E, 0.3),
        ]

    def test_light_duty_chargers_have_no_annual_limit_with_a_profile(self):
        factors = charger_capacity_factors([ON], 0.25, 0.3, with_profile=True)
        assert factors["infrastructure"].tolist() == [
            Infrastructure.MediumHeavyDutyChargers
        ]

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

    def test_flexibility_lowers_every_floor(self):
        floors = charging_seasonal_floors(self.profile(), 0.1)
        assert floors["factor"].tolist() == pytest.approx([0.18, 0.36])

    def test_a_days_floor_does_not_depend_on_the_other_days(self):
        # Keeping only the second day leaves its floor as it was
        kept = self.profile().loc[lambda p: p["season"] == "D002"]
        assert charging_seasonal_floors(kept, 0.1)["factor"].tolist() == pytest.approx(
            [0.36]
        )

    def test_profile_peak_above_capacity(self):
        load = pd.DataFrame(
            {
                "region": [ON, ON],
                "season": ["D001", "D001"],
                "tod": ["H01", "H02"],
                "load": [9.0, 1.0],
            }
        )
        # mean 5: the peak is 9 / 5 × 0.6 = 1.08
        with pytest.raises(ValueError, match="above 1"):
            charging_capacity_factors(load, 0.6)

    def test_negligible_stock_left_out(self):
        capacity = pd.DataFrame({"capacity": [0.001, 0.0009]})
        assert without_negligible_capacity(capacity, 0.001)["capacity"].tolist() == [
            0.001
        ]


class TestRoadCapacityFactors:
    @staticmethod
    def frames(stock: float, activity: float):
        classes = [c for c in TransportClass if c.is_road()]
        fleet = pd.DataFrame(
            [(ON, c, "stock", 2023, stock) for c in classes],
            columns=["region", "transport_class", "series", "year", "value"],
        )
        demand = pd.DataFrame(
            [(ON, c.demand(), activity) for c in classes],
            columns=["region", "demand", "value"],
        )
        return demand, fleet

    def test_activity_over_stock_at_full_use(self):
        demand, fleet = self.frames(stock=1000.0, activity=13.0)
        c2a = road_capacity_to_activity([ON])
        factors = road_capacity_factors(demand, fleet, c2a, [ON], 2023, False)
        cars = factors.set_index("transport_class")["factor"][TransportClass.Cars]
        assert cars == pytest.approx(13.0 / 1000.0 / 1.3)
        assert len(factors) == 9

    def test_stock_held_to_the_reference_year(self):
        demand, fleet = self.frames(stock=1000.0, activity=13.0)
        c2a = road_capacity_to_activity([ON])
        held = road_capacity_factors(demand, fleet, c2a, [ON], 2025, False)
        assert held["factor"].iloc[0] == pytest.approx(13.0 / 1000.0 / 1.3)

    def test_factor_above_one_is_an_error(self):
        demand, fleet = self.frames(stock=1.0, activity=13.0)
        with pytest.raises(ValueError, match="outside"):
            road_capacity_factors(
                demand, fleet, road_capacity_to_activity([ON]), [ON], 2023, False
            )

    def test_no_activity_is_an_error(self):
        demand, fleet = self.frames(stock=1000.0, activity=13.0)
        demand = demand.iloc[1:]
        with pytest.raises(ValueError, match="Expected one activity"):
            road_capacity_factors(
                demand, fleet, road_capacity_to_activity([ON]), [ON], 2023, False
            )

    def test_zero_stock_is_an_error(self):
        demand, fleet = self.frames(stock=0.0, activity=13.0)
        with pytest.raises(ValueError, match="stock"):
            road_capacity_factors(
                demand, fleet, road_capacity_to_activity([ON]), [ON], 2023, False
            )
