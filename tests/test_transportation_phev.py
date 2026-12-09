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
)
from canoe.transportation.phev_splits import phev_input_splits
from canoe.transportation.technology_catalog import Powertrain as P
from canoe.transportation.technology_catalog import TransportClass

ON = CANOEProvince.ONTARIO


LIGHT, HEAVY = "light", "medium_heavy"
PHEV35, PHEV50, DSL_PHEV = (
    P.GasolinePlugInHybrid35,
    P.GasolinePlugInHybrid50,
    P.DieselPlugInHybrid,
)


def energy(rows):
    """Plug-in hybrid energy frame from (segment, class, powertrain, year, fuel,
    electricity)."""
    return pd.DataFrame(
        rows,
        columns=["segment", "vehicle_class", "powertrain", "year", "fuel_mj", "electricity_mj"],
    ).assign(uf=0.5)


class TestAtbEnergy:
    def inputs(self):
        columns = [
            "trajectory", "year", "segment", "vehicle_class", "powertrain",
            "gallon_equivalent", "range_mi", "cs", "cd", "arb_share", "epa55_share",
            "epa65_share", "arb_cs", "epa55_cs", "epa65_cs", "arb_cd", "epa55_cd",
            "epa65_cd",
        ]
        nan = float("nan")
        return pd.DataFrame(
            [
                ("Mid", 2025, LIGHT, "Compact", PHEV35, "gasoline", 35.0, 30.0, 300.0,
                 nan, nan, nan, nan, nan, nan, nan, nan, nan),
                ("Mid", 2025, HEAVY, "Class 8", DSL_PHEV, "diesel", 0.0, nan, nan,
                 0.5, 0.5, 0.0, 4.0, 8.0, 8.0, 1000.0, 2000.0, 0.0),
                ("Low", 2025, LIGHT, "Compact", PHEV35, "gasoline", 35.0, 1.0, 1.0,
                 nan, nan, nan, nan, nan, nan, nan, nan, nan),
            ],
            columns=columns,
        )

    UF_LDV = pd.DataFrame({"range_mi": [20.0, 50.0], "uf": [0.4, 0.7]})
    UF_MDHD = pd.DataFrame({"vehicle_class": ["Class 8"], "uf": [0.8]})

    def test_light_duty_is_the_utility_weighted_fuel_and_electricity(self):
        out = atb_phev_energy(self.inputs(), self.UF_LDV, self.UF_MDHD, "Mid")
        light = out.loc[out["segment"] == LIGHT].iloc[0]
        assert light["powertrain"] == PHEV35
        uf = 0.4 + 0.3 * 15 / 30  # interpolated at 35 miles
        assert light["uf"] == pytest.approx(uf)
        assert light["fuel_mj"] == pytest.approx(
            (1 - uf) / 30 * HHV["gasoline"] * GALLON / MILE
        )
        assert light["electricity_mj"] == pytest.approx(uf * 300 * 0.0036 / MILE)

    def test_heavy_duty_combines_the_driving_cycles(self):
        out = atb_phev_energy(self.inputs(), self.UF_LDV, self.UF_MDHD, "Mid")
        heavy = out.loc[out["segment"] == HEAVY].iloc[0]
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
        rows = energy([(LIGHT, "A", PHEV35, 2025, 1.0, 1.0), (LIGHT, "A", PHEV50, 2025, 1.0, 1.0)])
        rows.loc[rows["powertrain"] == PHEV50, "uf"] = 0.7
        assert ldv_utility_factors(rows) == {
            P.GasolinePlugInHybrid35: 0.5,
            P.GasolinePlugInHybrid50: 0.7,
        }


class TestAggregation:
    def test_light_duty_is_weighted_by_the_class_stock(self):
        rows = energy(
            [
                (LIGHT, "A", PHEV35, 2025, 1.0, 1.0),
                (LIGHT, "B", PHEV35, 2025, 3.0, 1.0),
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
        rows = energy([(LIGHT, "A", PHEV35, 2025, 1.0, 1.0)])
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
                (HEAVY, "A", DSL_PHEV, 2025, 1.0, 1.0),
                (HEAVY, "B", DSL_PHEV, 2025, 5.0, 1.0),
            ]
        )
        total, electric = heavy_phev_atb(rows, {"A": 0.5, "B": 0.5})[2025]
        assert (total, electric) == (pytest.approx(4.0), pytest.approx(1.0))

    def test_heavy_duty_year_missing_a_class_is_an_error(self):
        rows = energy([(HEAVY, "A", DSL_PHEV, 2025, 1.0, 1.0)])
        with pytest.raises(ValueError, match="lacks"):
            heavy_phev_atb(rows, {"A": 0.5, "B": 0.5})

    def test_bus_consumption_is_the_weighted_mean_of_each_bus_class(self):
        rows = energy(
            [
                (HEAVY, "S1", DSL_PHEV, 2025, 1.0, 1.0),
                (HEAVY, "S2", DSL_PHEV, 2025, 3.0, 1.0),
                (HEAVY, "T", DSL_PHEV, 2025, 5.0, 1.0),
            ]
        )
        weights = {
            TransportClass.SchoolBuses: {"S1": 0.5, "S2": 0.5},
            TransportClass.TransitBuses: {"T": 1.0},
        }
        out = bus_phev_consumption(rows, weights).set_index("transport_class")["consumption"]
        assert out[TransportClass.SchoolBuses] == pytest.approx(3.0)
        assert out[TransportClass.TransitBuses] == pytest.approx(6.0)

    def test_electricity_share_is_the_mean_over_the_years(self):
        assert electricity_share({2030: (4.0, 1.0), 2050: (2.0, 1.0)}, [2030, 2050]) == 0.375

    def test_electricity_share_missing_a_year_is_an_error(self):
        with pytest.raises(ValueError, match="2050"):
            electricity_share({2030: (4.0, 1.0)}, [2030, 2050])


class TestNrcanRatings:
    def ratings(self, **overrides):
        row = {
            "year": 2022, "make": "A", "model": "B", "vehicle_class": "Compact",
            "range": 40.0, "fuel": "gasoline", "cs": 5.0, "cd_kwh": 20.0,
            "cd_litres": 0.0,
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
        out = classify_phev_ratings(self.ratings(cd_litres=2.0), self.UF)
        assert out["mj"].iloc[0] == pytest.approx(
            (0.5 * 20.0 * 3.6 + (0.5 * 2.0 + 0.5 * 5.0) * HHV["gasoline"]) / 100
        )

    def test_fuel_other_than_gasoline_is_an_error(self):
        with pytest.raises(ValueError, match="other than gasoline"):
            classify_phev_ratings(self.ratings(fuel="diesel"), self.UF)

    def test_range_without_a_utility_factor_is_an_error(self):
        with pytest.raises(ValueError, match="utility factor"):
            classify_phev_ratings(self.ratings(range=80.0), {P.GasolinePlugInHybrid35: 0.5})


class TestInputSplits:
    ENERGY = energy(
        [
            (LIGHT, "A", PHEV35, 2030, 3.0, 1.0),
            (LIGHT, "A", PHEV35, 2050, 1.0, 1.0),
            (LIGHT, "A", PHEV50, 2030, 1.0, 3.0),
            (LIGHT, "A", PHEV50, 2050, 1.0, 3.0),
            (HEAVY, "H", DSL_PHEV, 2030, 1.0, 1.0),
            (HEAVY, "H", DSL_PHEV, 2050, 1.0, 1.0),
            (HEAVY, "T", DSL_PHEV, 2030, 3.0, 1.0),
            (HEAVY, "T", DSL_PHEV, 2050, 3.0, 1.0),
        ]
    )
    HEAVY_WEIGHTS = {
        (ON, TransportClass.HeavyTrucks): {"H": 1.0},
        (ON, TransportClass.TransitBuses): {"T": 1.0},
    }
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
            splits, self.ENERGY, self.WEIGHTS, self.HEAVY_WEIGHTS, self.SHARES, [2030, 2050]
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
