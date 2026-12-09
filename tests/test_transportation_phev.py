import pandas as pd
import pytest

from canoe.common import CANOEFuel, CANOEProvince
from canoe.transportation.phev import (
    GALLON,
    HHV,
    MILE,
    atb_phev_energy,
    classify_phev_ratings,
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


class TestNrcanRatings:
    def test_fuel_in_the_charge_depleting_mode_is_counted(self):
        ratings = pd.DataFrame(
            [
                {
                    "year": 2022, "make": "A", "model": "B", "vehicle_class": "Compact",
                    "range": 40.0, "fuel": "gasoline", "cs": 5.0, "cd_kwh": 20.0,
                    "cd_litres": 2.0,
                }
            ]
        )
        uf = {P.GasolinePlugInHybrid35: 0.5, P.GasolinePlugInHybrid50: 0.8}
        out = classify_phev_ratings(ratings, uf)
        assert out["mj"].iloc[0] == pytest.approx(
            (0.5 * 20.0 * 3.6 + (0.5 * 2.0 + 0.5 * 5.0) * HHV["gasoline"]) / 100
        )


class TestInputSplits:
    def test_existing_stock_and_archetype_average_the_ranges_by_sales(self):
        energy = pd.DataFrame(
            [
                (LIGHT, "A", PHEV35, 2030, 3.0, 1.0),
                (LIGHT, "A", PHEV35, 2050, 1.0, 1.0),
                (LIGHT, "A", PHEV50, 2030, 1.0, 3.0),
                (LIGHT, "A", PHEV50, 2050, 1.0, 3.0),
            ],
            columns=["segment", "vehicle_class", "powertrain", "year", "fuel_mj", "electricity_mj"],
        ).assign(uf=0.5)
        weights = pd.DataFrame(
            {"basis": ["atb"], "ceud_class": ["Car"], "vehicle_class": ["A"], "fit_active_stock": [1.0]}
        )
        shares = {("Car", "PHEV"): {P.GasolinePlugInHybrid35: 0.5, P.GasolinePlugInHybrid50: 0.5}}
        powertrains = (P.GasolinePlugInHybrid, P.GasolinePlugInHybridArchetype)
        splits = pd.DataFrame(
            [
                (ON, TransportClass.Cars, p, 2030, fuel, 0.6)
                for p in powertrains
                for fuel in (p.fuels()[0], CANOEFuel.Electricity)
            ],
            columns=["region", "transport_class", "powertrain", "period", "fuel", "share"],
        )
        out = phev_input_splits(splits, energy, weights, {}, shares, [2030, 2050])
        # 2030: (1 + 3) / (4 + 4); 2050: (1 + 3) / (2 + 4)
        expected = (0.5 + 4 / 6) / 2
        for p in powertrains:
            # The fuel column holds plain strings
            share = out.loc[
                (out["powertrain"] == p) & (out["fuel"] == CANOEFuel.Electricity.value),
                "share",
            ].iloc[0]
            assert share == pytest.approx(expected)
