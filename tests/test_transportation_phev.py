import pandas as pd
import pytest

from canoe.common import CANOEFuel, CANOEProvince
from canoe.transportation.phev import (
    GALLON,
    HHV,
    MILE,
    atb_phev_energy,
    bus_phev_consumption,
    classify_phev_ratings,
    electricity_share,
    heavy_phev_atb,
    ldv_phev_atb,
    ldv_utility_factors,
    parse_charge_depleting,
)
from canoe.transportation.phev_splits import phev_input_splits
from canoe.transportation.technology_catalog import Powertrain as P
from canoe.transportation.technology_catalog import TransportClass

ON = CANOEProvince.ONTARIO


def energy(rows):
    """Plug-in hybrid energy frame from (category, class, range, year, fuel, electricity)."""
    return pd.DataFrame(
        rows,
        columns=["weight_category", "vehicle_class", "range_mi", "year", "fuel_mj", "electricity_mj"],
    ).assign(uf=0.5)


class TestAtbEnergy:
    def inputs(self):
        columns = [
            "trajectory", "year", "weight_category", "vehicle_class", "detail", "range_mi",
            "cs", "cd", "arb_share", "epa55_share", "epa65_share", "arb_cs", "epa55_cs",
            "epa65_cs", "arb_cd", "epa55_cd", "epa65_cd",
        ]
        nan = float("nan")
        return pd.DataFrame(
            [
                ("Mid", 2025, "Light Duty", "Compact", "Extended Range", 35.0, 30.0, 300.0,
                 nan, nan, nan, nan, nan, nan, nan, nan, nan),
                ("Mid", 2025, "Heavy Duty", "Class 8", "Diesel Series Plug-in Hybrid Electric Vehicle",
                 0.0, nan, nan, 0.5, 0.5, 0.0, 4.0, 8.0, 8.0, 1000.0, 2000.0, 0.0),
                ("Low", 2025, "Light Duty", "Compact", "Extended Range", 35.0, 1.0, 1.0,
                 nan, nan, nan, nan, nan, nan, nan, nan, nan),
            ],
            columns=columns,
        )

    UF_LDV = pd.DataFrame({"range(mi)": [20.0, 50.0], "phev_uf": [0.4, 0.7]})
    UF_MDHD = pd.DataFrame({"vehicle_class": ["Class 8"], "phev_uf": [0.8]})

    def test_light_duty_is_the_utility_weighted_fuel_and_electricity(self):
        out = atb_phev_energy(self.inputs(), self.UF_LDV, self.UF_MDHD, "Mid")
        light = out.loc[out["weight_category"] == "Light Duty"].iloc[0]
        uf = 0.4 + 0.3 * 15 / 30  # interpolated at 35 miles
        assert light["uf"] == pytest.approx(uf)
        assert light["fuel_mj"] == pytest.approx(
            (1 - uf) / 30 * HHV["gasoline"] * GALLON / MILE
        )
        assert light["electricity_mj"] == pytest.approx(uf * 300 * 0.0036 / MILE)

    def test_heavy_duty_combines_the_driving_cycles(self):
        out = atb_phev_energy(self.inputs(), self.UF_LDV, self.UF_MDHD, "Mid")
        heavy = out.loc[out["weight_category"] == "Heavy Duty"].iloc[0]
        economy = 1 / (0.5 / 4.0 + 0.5 / 8.0)
        assert heavy["fuel_mj"] == pytest.approx(0.2 / economy * HHV["diesel"] * GALLON / MILE)
        assert heavy["electricity_mj"] == pytest.approx(0.8 * 1500 * 0.0036 / MILE)

    def test_other_trajectories_are_ignored(self):
        out = atb_phev_energy(self.inputs(), self.UF_LDV, self.UF_MDHD, "Mid")
        assert len(out) == 2

    def test_class_without_a_utility_factor_is_an_error(self):
        with pytest.raises(ValueError, match="utility factor"):
            atb_phev_energy(
                self.inputs(), self.UF_LDV, self.UF_MDHD.assign(vehicle_class="X"), "Mid"
            )

    def test_utility_factor_of_each_range(self):
        rows = energy([("Light Duty", "A", 35.0, 2025, 1.0, 1.0), ("Light Duty", "A", 50.0, 2025, 1.0, 1.0)])
        rows.loc[rows["range_mi"] == 50.0, "uf"] = 0.7
        assert ldv_utility_factors(rows) == {
            P.GasolinePlugInHybrid35: 0.5,
            P.GasolinePlugInHybrid50: 0.7,
        }


class TestAggregation:
    def test_light_duty_is_weighted_by_the_class_stock(self):
        rows = energy(
            [
                ("Light Duty", "A", 35.0, 2025, 1.0, 1.0),
                ("Light Duty", "B", 35.0, 2025, 3.0, 1.0),
            ]
        )
        weights = pd.DataFrame(
            {
                "basis": ["atb", "atb"],
                "ceud_class": ["Car", "Car"],
                "vehicle_class": ["A", "B"],
                "fit_active_stock": [3.0, 1.0],
            }
        )
        total, electric = ldv_phev_atb(rows, weights)[("Car", P.GasolinePlugInHybrid35, 2025)]
        assert total == pytest.approx(0.75 * 2.0 + 0.25 * 4.0)
        assert electric == pytest.approx(1.0)

    def test_light_duty_class_missing_a_range_is_an_error(self):
        rows = energy([("Light Duty", "A", 35.0, 2025, 1.0, 1.0)])
        weights = pd.DataFrame(
            {
                "basis": ["atb"] * 2,
                "ceud_class": ["Car"] * 2,
                "vehicle_class": ["A", "B"],
                "fit_active_stock": [1.0, 1.0],
            }
        )
        with pytest.raises(ValueError, match="lacks"):
            ldv_phev_atb(rows, weights)

    def test_heavy_duty_is_the_weighted_mean_by_year(self):
        rows = energy(
            [
                ("Heavy Duty", "A", 0.0, 2025, 1.0, 1.0),
                ("Heavy Duty", "B", 0.0, 2025, 5.0, 1.0),
            ]
        )
        total, electric = heavy_phev_atb(rows, {"A": 0.5, "B": 0.5})[2025]
        assert (total, electric) == (pytest.approx(4.0), pytest.approx(1.0))

    def test_heavy_duty_year_missing_a_class_is_an_error(self):
        rows = energy([("Heavy Duty", "A", 0.0, 2025, 1.0, 1.0)])
        with pytest.raises(ValueError, match="lacks"):
            heavy_phev_atb(rows, {"A": 0.5, "B": 0.5})

    def test_bus_consumption_has_the_school_and_transit_classes(self):
        rows = energy(
            [
                ("Medium Duty", "Class 3 Medium School", 0.0, 2025, 1.0, 1.0),
                ("Medium Duty", "Class 7 Medium School", 0.0, 2025, 3.0, 1.0),
                ("Heavy Duty", "Class 8 Transit Heavy", 0.0, 2025, 5.0, 1.0),
            ]
        )
        out = bus_phev_consumption(rows).set_index("transport_class")["consumption"]
        assert out[TransportClass.SchoolBuses] == pytest.approx(3.0)
        assert out[TransportClass.TransitBuses] == pytest.approx(6.0)

    def test_electricity_share_is_the_mean_over_the_years(self):
        assert electricity_share({2030: (4.0, 1.0), 2050: (2.0, 1.0)}, [2030, 2050]) == 0.375

    def test_electricity_share_missing_a_year_is_an_error(self):
        with pytest.raises(ValueError, match="2050"):
            electricity_share({2030: (4.0, 1.0)}, [2030, 2050])


class TestNrcanRatings:
    def test_charge_depleting_text_with_and_without_fuel(self):
        out = parse_charge_depleting(
            pd.Series(["2.5 (22.3 kWh/100 km)", "4.3 ([22.3 kWh + 1.2 L]/100 km)"])
        )
        assert out["kwh"].tolist() == [22.3, 22.3]
        assert out["litres"].tolist() == [0.0, 1.2]

    def test_unknown_text_is_an_error(self):
        with pytest.raises(ValueError, match="Unsupported"):
            parse_charge_depleting(pd.Series(["n/a"]))

    def ratings(self, **overrides):
        row = {
            "year": 2022, "make": "A", "model": "B", "vehicle_class": "Compact",
            "range": 40.0, "fuel": "X", "cs": 5.0, "cd": "2.5 (20.0 kWh/100 km)",
        }
        return pd.DataFrame([{**row, **overrides}])

    UF = {P.GasolinePlugInHybrid35: 0.5, P.GasolinePlugInHybrid50: 0.8}

    def test_energy_is_the_utility_weighted_modes(self):
        out = classify_phev_ratings(self.ratings(), self.UF)
        # 40 km is under 35 miles: the 35-mile technology
        assert out["powertrain"].tolist() == [P.GasolinePlugInHybrid35]
        assert out["mj"].iloc[0] == pytest.approx(
            (0.5 * 20.0 * 3.6 + 0.5 * 5.0 * HHV["gasoline"]) / 100
        )

    def test_long_range_takes_the_50_mile_utility_factor(self):
        out = classify_phev_ratings(self.ratings(range=80.0), self.UF)
        assert out["powertrain"].tolist() == [P.GasolinePlugInHybrid50]

    def test_fuel_in_the_charge_depleting_mode_is_counted(self):
        out = classify_phev_ratings(
            self.ratings(cd="4.3 ([20.0 kWh + 2.0 L]/100 km)"), self.UF
        )
        assert out["mj"].iloc[0] == pytest.approx(
            (0.5 * 20.0 * 3.6 + (0.5 * 2.0 + 0.5 * 5.0) * HHV["gasoline"]) / 100
        )

    def test_range_without_a_utility_factor_is_an_error(self):
        with pytest.raises(ValueError, match="utility factor"):
            classify_phev_ratings(self.ratings(range=80.0), {P.GasolinePlugInHybrid35: 0.5})


class TestInputSplits:
    ENERGY = energy(
        [
            ("Light Duty", "A", 35.0, 2030, 3.0, 1.0),
            ("Light Duty", "A", 35.0, 2050, 1.0, 1.0),
            ("Light Duty", "A", 50.0, 2030, 1.0, 3.0),
            ("Light Duty", "A", 50.0, 2050, 1.0, 3.0),
            ("Heavy Duty", "H", 0.0, 2030, 1.0, 1.0),
            ("Heavy Duty", "H", 0.0, 2050, 1.0, 1.0),
            ("Medium Duty", "Class 8 Transit Heavy", 0.0, 2030, 3.0, 1.0),
            ("Medium Duty", "Class 8 Transit Heavy", 0.0, 2050, 3.0, 1.0),
        ]
    )
    WEIGHTS = pd.DataFrame(
        {"basis": ["atb"], "ceud_class": ["Car"], "vehicle_class": ["A"], "fit_active_stock": [1.0]}
    )
    SHARES = {("Car", "PHEV"): {P.GasolinePlugInHybrid35: 0.5, P.GasolinePlugInHybrid50: 0.5}}

    def splits(self, *keys):
        return pd.DataFrame(
            [
                (ON, c, p, 2030, fuel, 0.6)
                for c, p in keys
                for fuel in (p.fuels()[0], CANOEFuel.Electricity)
            ],
            columns=["region", "transport_class", "powertrain", "period", "fuel", "share"],
        )

    def run(self, splits):
        return phev_input_splits(
            splits, self.ENERGY, self.WEIGHTS,
            {(ON, TransportClass.HeavyTrucks): {"H": 1.0}}, self.SHARES, [2030, 2050],
        )

    def share(self, out, powertrain, fuel):
        # The fuel column holds plain strings
        return out.loc[
            (out["powertrain"] == powertrain) & (out["fuel"] == fuel.value), "share"
        ].iloc[0]

    def test_range_technology_takes_its_own_mean_electricity_share(self):
        out = self.run(self.splits((TransportClass.Cars, P.GasolinePlugInHybrid35)))
        # 2030: 1/4, 2050: 1/2
        assert self.share(out, P.GasolinePlugInHybrid35, CANOEFuel.Electricity) == pytest.approx(0.375)
        assert self.share(out, P.GasolinePlugInHybrid35, CANOEFuel.Gasoline) == pytest.approx(0.625)

    def test_existing_stock_and_archetype_average_the_ranges_by_sales(self):
        out = self.run(
            self.splits(
                (TransportClass.Cars, P.GasolinePlugInHybrid),
                (TransportClass.Cars, P.GasolinePlugInHybridArchetype),
            )
        )
        # 2030: (1 + 3) / (4 + 4); 2050: (1 + 3) / (2 + 4)
        expected = (0.5 + 4 / 6) / 2
        for p in (P.GasolinePlugInHybrid, P.GasolinePlugInHybridArchetype):
            assert self.share(out, p, CANOEFuel.Electricity) == pytest.approx(expected)

    def test_trucks_and_buses_use_their_atb_classes(self):
        out = self.run(
            self.splits(
                (TransportClass.HeavyTrucks, P.DieselPlugInHybrid),
                (TransportClass.TransitBuses, P.DieselPlugInHybrid),
            )
        )
        shares = out.loc[out["fuel"] == CANOEFuel.Electricity.value].set_index("transport_class")["share"]
        assert shares[TransportClass.HeavyTrucks] == pytest.approx(0.5)
        assert shares[TransportClass.TransitBuses] == pytest.approx(0.25)

    def test_truck_class_without_weights_is_an_error(self):
        with pytest.raises(ValueError, match="No plug-in hybrid weights"):
            self.run(self.splits((TransportClass.MediumTrucks, P.DieselPlugInHybrid)))
