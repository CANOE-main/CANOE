import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation import loaders
from canoe.transportation.efficiencies import atb_energy_per_km
from canoe.transportation.ldv_efficiencies import (
    atb_at,
    baseline,
    class_ratings,
    classify_ratings,
    cohort_weights,
    ldv_atb_consumption,
    ldv_efficiencies,
    rating_ratio,
)
from canoe.transportation.technology_catalog import Powertrain, TransportClass
from tests.atb_frames import atb_frame

ON = CANOEProvince.ONTARIO
P = Powertrain
CARS, LTP = TransportClass.Cars, TransportClass.PassengerLightTrucks
GASOLINE_HHV, DIESEL_HHV = 33.568202923012876, 38.59941622386618


def ratings(*rows):
    """NRCan rows from (year, make, model, class, fuel, L/100 km, hybrid in name)."""
    return pd.DataFrame(
        rows,
        columns=[
            "year", "make", "model", "vehicle_class", "fuel", "consumption",
            "hybrid_in_name",
        ],
    )


def epa(*rows):
    """EPA rows from (year, make, model, propulsion)."""
    return pd.DataFrame(rows, columns=["year", "make", "model", "propulsion"])


class TestClassifyRatings:
    def test_fuel_sets_the_powertrain_and_heating_value(self):
        out = classify_ratings(
            ratings(
                (2020, "A", "Gas", "Compact", "gasoline", 10.0, False),
                (2020, "A", "Diesel", "Compact", "diesel", 10.0, False),
            ),
            epa((2020, "A", "Gas", "conventional")),
        )
        assert out["powertrain"].tolist() == [P.Gasoline, P.Diesel]
        assert out["mj"].tolist() == pytest.approx(
            [GASOLINE_HHV / 10, DIESEL_HHV / 10]
        )

    def test_hybrid_by_name_or_by_the_epa_listing(self):
        out = classify_ratings(
            ratings(
                (2020, "A", "Camry", "Compact", "gasoline", 5.0, True),
                (2020, "B", "Pri-us", "Compact", "gasoline", 4.0, False),
            ),
            epa((2020, "b", "PRIUS", "hybrid")),
        )
        assert set(out["powertrain"]) == {P.GasolineHybrid}

    def test_model_listed_as_both_conventional_and_hybrid_is_not_a_hybrid(self):
        out = classify_ratings(
            ratings((2020, "A", "Mix", "Compact", "gasoline", 8.0, False)),
            epa((2020, "A", "Mix", "hybrid"), (2020, "A", "Mix", "conventional")),
        )
        assert out["powertrain"].tolist() == [P.Gasoline]

    def test_gasoline_with_unknown_propulsion_is_left_out(self):
        out = classify_ratings(
            ratings(
                (2020, "A", "Unknown", "Compact", "gasoline", 8.0, False),
                (2021, "A", "Gas", "Compact", "gasoline", 8.0, False),
            ),
            epa((2020, "A", "Gas", "conventional")),
        )
        assert out.empty

    def test_plug_in_and_electric_listings_do_not_make_a_model_conventional(self):
        out = classify_ratings(
            ratings((2020, "A", "Plug", "Compact", "gasoline", 8.0, False)),
            epa((2020, "A", "Plug", "plug_in_hybrid")),
        )
        assert out.empty

    def test_ethanol_and_natural_gas_are_left_out(self):
        out = classify_ratings(
            ratings(
                (2020, "A", "Flex", "Compact", "ethanol", 15.0, False),
                (2020, "A", "Gnv", "Compact", "natural_gas", 15.0, False),
            ),
            epa(),
        )
        assert out.empty


def classified(*rows):
    """Classified rows from (year, make, model, class, powertrain, mj)."""
    return pd.DataFrame(
        rows, columns=["year", "make", "model", "vehicle_class", "powertrain", "mj"]
    )


def weights(**stock):
    """NRCan weights of cars from {class: stock}, with a second ATB-less ceud class."""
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

    def test_classes_without_a_rating_are_renormalised_away(self):
        out = class_ratings(
            classified((2020, "m", "A", "Compact", P.Gasoline, 5.0)),
            weights(**{"Compact": 1.0, "Mid-size": 9.0}),
        )
        assert out[("Car", P.Gasoline, 2020)] == 5.0

    def test_class_without_a_weight_counts_for_nothing(self):
        out = class_ratings(
            classified(
                (2020, "m", "A", "Compact", P.Gasoline, 5.0),
                (2020, "m", "B", "Unweighted", P.Gasoline, 50.0),
            ),
            weights(Compact=1.0),
        )
        assert out[("Car", P.Gasoline, 2020)] == 5.0


def atb_rows(economies):
    """ATB light-duty rows from {(class, powertrain, year): mi/gge}."""
    return atb_frame(
        [(cls, p, year, mpg) for (cls, p, year), mpg in economies.items()],
        segment="light",
    )


class TestAtb:
    def test_consumption_is_the_stock_weighted_mean_of_the_size_classes(self):
        table = atb_rows({("A", P.Gasoline, 2025): 10.0, ("B", P.Gasoline, 2025): 20.0})
        w = pd.DataFrame(
            [("atb", "Car", "A", 3.0), ("atb", "Car", "B", 1.0)],
            columns=["basis", "ceud_class", "vehicle_class", "fit_active_stock"],
        )
        out = ldv_atb_consumption(table, "Mid", w)
        assert out[("Car", P.Gasoline, 2025)] == pytest.approx(
            0.75 * atb_energy_per_km(10.0, False, "gasoline")
            + 0.25 * atb_energy_per_km(20.0, False, "gasoline")
        )

    def test_plug_in_hybrids_are_left_to_the_plug_in_hybrid_module(self):
        table = atb_rows(
            {("A", P.Gasoline, 2025): 10.0, ("A", P.GasolinePlugInHybrid35, 2025): 30.0}
        )
        w = pd.DataFrame(
            [("atb", "Car", "A", 1.0)],
            columns=["basis", "ceud_class", "vehicle_class", "fit_active_stock"],
        )
        assert list(ldv_atb_consumption(table, "Mid", w)) == [("Car", P.Gasoline, 2025)]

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

    def test_size_class_missing_a_powertrain_is_an_error(self):
        table = atb_rows({("A", P.Gasoline, 2025): 10.0})
        w = pd.DataFrame(
            [("atb", "Car", "A", 1.0), ("atb", "Car", "B", 1.0)],
            columns=["basis", "ceud_class", "vehicle_class", "fit_active_stock"],
        )
        with pytest.raises(ValueError, match="lacks"):
            ldv_atb_consumption(table, "Mid", w)

    def test_interpolation_is_linear_and_stops_at_the_atb_years(self):
        atb = {("Car", P.Gasoline, 2025): 2.0, ("Car", P.Gasoline, 2035): 1.0}
        assert atb_at(atb, "Car", P.Gasoline, 2030) == pytest.approx(1.5)
        with pytest.raises(ValueError, match="2040"):
            atb_at(atb, "Car", P.Gasoline, 2040)


class TestBaseline:
    GASOLINE = {("Car", P.Gasoline, 2020): 3.0, ("Car", P.Gasoline, 2023): 2.4}

    def test_own_rating_of_the_base_year(self):
        assert baseline(self.GASOLINE, {}, "Car", P.Gasoline, 2023) == 2.4

    def test_latest_own_rating_times_the_analogue_ratio(self):
        ratings_ = {**self.GASOLINE, ("Car", P.Diesel, 2020): 4.0}
        # Diesel has no 2023 rating or ratio of its own, so gasoline's 2.4 / 3.0 applies
        assert baseline(ratings_, {}, "Car", P.Diesel, 2023) == pytest.approx(4.0 * 0.8)

    def test_no_rating_is_the_analogue_times_the_atb_ratio(self):
        atb = {("Car", P.FuelCell, 2023): 1.2, ("Car", P.Gasoline, 2023): 3.0}
        assert baseline(self.GASOLINE, atb, "Car", P.FuelCell, 2023) == pytest.approx(
            2.4 * 1.2 / 3.0
        )

    def test_nothing_to_go_on_is_an_error(self):
        with pytest.raises(ValueError):
            baseline({}, {}, "Car", P.Gasoline, 2023)

    def test_rating_ratio_without_data_is_none(self):
        assert rating_ratio({}, "Car", P.Diesel, 2020, 2023) is None


class TestCohortWeights:
    def test_survivors_times_share_and_survivors_alone_for_powertrains_without_share(self):
        cohorts = pd.DataFrame(
            {"region": [ON] * 2, "transport_class": [CARS] * 2, "year": [2020, 2021], "survivors": [10.0, 20.0]}
        )
        shares = pd.DataFrame(
            {
                "region": [ON] * 2,
                "transport_class": [CARS] * 2,
                "year": [2020, 2021],
                "powertrain": [P.Gasoline, P.Gasoline],
                "share": [0.5, 1.0],
            }
        )
        out = cohort_weights(cohorts, shares)
        assert out[(ON, CARS, 2020, P.Gasoline)] == 5.0
        assert out[(ON, CARS, 2021, P.Gasoline)] == 20.0
        assert out[(ON, CARS, 2021, P.Diesel)] == 20.0
        # Present in other years only: a cohort without share has no vehicles
        shares_hev = shares.assign(powertrain=P.GasolineHybrid, share=[0.0, 0.1])
        assert cohort_weights(cohorts, shares_hev)[(ON, CARS, 2020, P.GasolineHybrid)] == 0.0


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

    def test_existing_vintage_averages_its_rated_years_equally_without_weights(self):
        # Vintage 2020 holds 2021 to 2025; 2024 and 2025 take 2023's rating
        out = run([(CARS, P.Gasoline, 2020)], self.RATED, self.ATB)
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / ((3 + 2 + 1 + 1 + 1) / 5))

    def test_cohort_weights_shift_the_mean(self):
        weights_ = {(ON, CARS, 2021, P.Gasoline): 3.0, (ON, CARS, 2022, P.Gasoline): 1.0}
        out = run([(CARS, P.Gasoline, 2020)], self.RATED, self.ATB, weights_=weights_)
        # Years 2023 to 2025 have no weight: the 2021 and 2022 ones decide the mean
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / ((3 * 3 + 1 * 2) / 4))

    def test_year_without_rating_is_left_out_of_a_rated_vintage(self):
        rated = {("Car", P.Gasoline, 2022): 2.0, ("Car", P.Gasoline, 2023): 1.0}
        out = run([(CARS, P.Gasoline, 2020)], rated, self.ATB)
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / ((2 + 1 + 1 + 1) / 4))

    def test_vintage_without_a_rated_year_takes_the_baseline_times_the_analogue_ratio(self):
        rated = {**self.RATED, ("Car", P.Diesel, 2023): 4.0}
        out = run([(CARS, P.Diesel, 2020)], rated, self.ATB)
        # Diesel has only 2023: the years it holds are all 2023's or later, so its own
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / 4.0)

    def test_new_vintage_is_the_anchor_indexed_by_the_atb_year(self):
        # Anchor: the years of the latest existing vintage (2021 to 2025) up to 2023
        out = run([(CARS, P.Gasoline, 2025)], self.RATED, self.ATB)
        anchor = (3.0 + 2.0 + 1.0) / 3
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / (anchor * 1.0 / 2.0))

    def test_new_vintage_year_between_atb_years_is_interpolated(self):
        atb = {("Car", P.Gasoline, 2023): 2.0, ("Car", P.Gasoline, 2035): 1.0}
        out = run([(CARS, P.Gasoline, 2025)], self.RATED, atb)
        # 2030 is 7/12 of the way from 2023 to 2035
        index = (2.0 - 7 / 12) / 2.0
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / (2.0 * index))

    def test_powertrain_without_ratings_uses_the_gasoline_baseline_times_the_atb_ratio(self):
        atb = {**self.ATB, ("Car", P.FuelCell400, 2023): 1.0, ("Car", P.FuelCell400, 2030): 0.5}
        out = run([(CARS, P.FuelCell400, 2025)], self.RATED, atb)
        baseline_ = 1.0 * 1.0 / 2.0
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / (baseline_ * 0.5 / 1.0))

    def test_other_classes_are_left_out(self):
        out = run(
            [
                (TransportClass.MediumTrucks, P.Diesel, 2025),
                (CARS, P.Gasoline, 2025),
            ],
            self.RATED,
            self.ATB,
        )
        assert out["powertrain"].tolist() == [P.Gasoline]

    def test_missing_atb_year_is_an_error(self):
        atb = {("Car", P.Gasoline, 2023): 2.0}
        with pytest.raises(ValueError, match="2030"):
            run([(CARS, P.Gasoline, 2025)], self.RATED, atb)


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

    def test_existing_stock_of_all_ranges_is_the_share_weighted_mean_of_the_ranges(self):
        out = run(
            [(CARS, P.BatteryElectric, 2020)],
            self.RATED,
            self.ATB,
            range_shares=self.SHARES,
        )
        # Mean energy 0.5 * 1.0 + 0.5 * 0.8, mean load 2
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / 0.9)

    def test_every_new_range_is_anchored_on_the_300_mile_ratings(self):
        out = run(
            [(CARS, P.BatteryElectric150, 2025), (CARS, P.BatteryElectric300, 2025)],
            self.RATED,
            self.ATB,
        )
        # Anchor 0.8; 2030 over the 300-mile base year: 150-mile 0.9 / 0.8, 300-mile 0.6 / 0.8
        assert out["efficiency"].tolist() == pytest.approx(
            [2.0 / (0.8 * 0.9 / 0.8), 2.0 / (0.8 * 0.6 / 0.8)]
        )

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

    def test_range_without_ratings_in_an_old_vintage_follows_gasoline_history(self):
        rated = {
            **self.GASOLINE,
            ("Car", P.Gasoline, 2020): 6.0,
            ("Car", P.Gasoline, 2019): 6.0,
        }
        out = run(
            [(CARS, P.BatteryElectric, 2015)],
            rated,
            self.ATB,
            existing=(2015, 2020),
            range_shares={("Car", "BEV"): {P.BatteryElectric150: 1.0}},
        )
        assert out["efficiency"].iloc[0] > 0


class TestPlugInHybridEfficiencies:
    YEARS = (2021, 2022, 2023)
    RATED = {
        **{("Car", P.Gasoline, y): 3.0 for y in YEARS},
        **{("Car", P.GasolinePlugInHybrid35, y): 2.0 for y in YEARS},
        **{("Car", P.GasolinePlugInHybrid50, y): 1.0 for y in YEARS},
    }
    ATB = {
        ("Car", p, y): v
        for p, values in {
            P.Gasoline: {2023: 3.0, 2030: 3.0},
            P.GasolinePlugInHybrid35: {2023: 2.0, 2030: 1.0},
            P.GasolinePlugInHybrid50: {2023: 1.0, 2030: 0.8},
        }.items()
        for y, v in values.items()
    }
    SHARES = {("Car", "PHEV"): {P.GasolinePlugInHybrid35: 0.25, P.GasolinePlugInHybrid50: 0.75}}

    def test_existing_stock_is_the_share_weighted_mean_of_the_ranges(self):
        out = run(
            [(CARS, P.GasolinePlugInHybrid, 2020)], self.RATED, self.ATB,
            range_shares=self.SHARES,
        )
        # Mean energy 0.25 * 2 + 0.75 * 1, mean load 2
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / 1.25)

    def test_new_range_follows_its_own_atb_trajectory(self):
        out = run([(CARS, P.GasolinePlugInHybrid35, 2025)], self.RATED, self.ATB)
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / (2.0 * 1.0 / 2.0))

    def test_archetype_is_the_harmonic_mean_weighted_by_sales(self):
        out = run(
            [
                (CARS, P.GasolinePlugInHybrid35, 2025),
                (CARS, P.GasolinePlugInHybrid50, 2025),
                (CARS, P.GasolinePlugInHybridArchetype, 2025),
            ],
            self.RATED, self.ATB, range_shares=self.SHARES,
        )
        e35, e50, representative = out["efficiency"].tolist()
        assert representative == pytest.approx(1 / (0.25 / e35 + 0.75 / e50))


class TestLdvLoaders:
    def patch(self, monkeypatch, raw):
        monkeypatch.setattr(loaders.pd, "read_parquet", lambda path: raw)
        monkeypatch.setattr(loaders, "cached_dataset_path", lambda cache, name: name)

    def test_nrcan_files_are_stacked_in_model_terms(self, monkeypatch):
        raw = pd.DataFrame(
            {
                "Model year": [2020],
                "Make": ["A"],
                "Model": ["B eTorque"],
                "Vehicle class": ["Compact"],
                "Fuel type": ["X"],
                "Combined (L/100 km)": [8.0],
            }
        )
        self.patch(monkeypatch, raw)
        out = loaders.get_nrcan_conventional_ratings(None)  # type: ignore[arg-type]
        assert len(out) == 4
        assert out.iloc[0].to_dict() == {
            "year": 2020,
            "make": "A",
            "model": "B eTorque",
            "vehicle_class": "Compact",
            "fuel": "gasoline",
            "hybrid_in_name": True,
            "consumption": 8.0,
        }

    def test_epa_keeps_gasoline_vehicles_in_model_terms(self, monkeypatch):
        raw = pd.DataFrame(
            {
                "year": [2020, 2020, 2020],
                "make": ["A", "B", "C"],
                "model": ["x", "y", "z"],
                "fuelType1": ["Regular Gasoline", "Diesel", "Premium Gasoline"],
                "atvType": [None, None, "Hybrid"],
            }
        )
        self.patch(monkeypatch, raw)
        out = loaders.get_epa_propulsion(None)  # type: ignore[arg-type]
        assert out["make"].tolist() == ["A", "C"]
        assert out["propulsion"].tolist() == ["conventional", "hybrid"]

    def test_missing_ldv_distance_series_is_an_error(self):
        ceud = pd.DataFrame(
            {
                "is_aggregate": [False],
                "table_id": [21],
                "raw_series": ["Stock (thousands)|Cars"],
                "region_code": ["ON"],
                "year": [2023],
                "value": [1.0],
            }
        )
        with pytest.raises(ValueError, match="distance"):
            loaders.ceud_ldv_distance(ceud)
