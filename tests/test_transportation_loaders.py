"""The source labels of the transportation loaders (NREL ATB, GCAM, REGEN, NRCan,
EPA), on synthetic frames."""

import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation import loaders
from canoe.transportation.atb_classes import (
    bus_class_weights,
    medium_heavy_classes,
    with_bus_weights,
)
from canoe.transportation.loaders import (
    atb_powertrain,
    atb_price_basis,
    atb_segment,
    atb_truck_class,
    epa_propulsion,
    get_atb_phev,
    get_atb_vehicles,
    get_epa_propulsion,
    get_gcam_motorcycle_intensity,
    get_ldv_class_weights,
    get_nrcan_bev_ratings,
    get_nrcan_conventional_ratings,
    get_nrcan_phev_ratings,
    get_omega_sales,
    get_regen_intercity_efficiency,
    nrcan_fuel,
    nrcan_unsplit_suv_check,
    nrcan_vehicle_classes,
    parse_charge_depleting,
)
from canoe.transportation.technology_catalog import Powertrain as P
from canoe.transportation.technology_catalog import TransportClass

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
LIGHT_ICE = "Gasoline ICE Vehicle (spark ignition)"
LIGHT_TURBO = "Gasoline ICE Vehicle (spark ignition with turbo)"
PHEV35 = "Gasoline Extended Range Plug-in Hybrid Electric Vehicle (35-mile electric range)"
PHEV30 = "Gasoline Power Split Plug-in Hybrid Electric Vehicle (30-mile electric range)"
DSL_PHEV = "Diesel Series Plug-in Hybrid Electric Vehicle"


def cached(monkeypatch, frames):
    """Make the loaders read `frames` (dataset name to frame) instead of the cache."""
    monkeypatch.setattr(loaders, "cached_dataset_path", lambda _, dataset: dataset)
    monkeypatch.setattr(loaders.pd, "read_parquet", lambda dataset: frames[dataset])


class TestAtbLabels:
    def test_powertrain_of_each_segment(self):
        assert atb_powertrain("light", LIGHT_ICE) == P.Gasoline
        assert atb_powertrain("medium_heavy", "Battery Electric Vehicle") == P.BatteryElectric

    def test_ignored_vehicle_has_no_powertrain(self):
        assert atb_powertrain("light", LIGHT_TURBO) is None
        assert atb_powertrain("light", PHEV30) is None

    def test_unknown_vehicle_is_an_error(self):
        with pytest.raises(ValueError, match="Unknown NREL ATB light vehicle"):
            atb_powertrain("light", "Gasoline ICE Vehicle (renamed)")

    def test_vehicle_of_the_other_segment_is_an_error(self):
        with pytest.raises(ValueError, match="medium_heavy"):
            atb_powertrain("medium_heavy", LIGHT_ICE)

    def test_segment_of_each_weight_category(self):
        assert atb_segment("Light Duty") == "light"
        assert atb_segment("Medium/Heavy Duty") == "medium_heavy"

    def test_unknown_weight_category_is_an_error(self):
        with pytest.raises(ValueError, match="weight category"):
            atb_segment("Heavy Duty")

    def test_truck_class_number_and_vocation(self):
        assert atb_truck_class("Class 8 Longhaul Sleeper") == (8, "long_haul")
        assert atb_truck_class("Class 8 Drayage DayCab") == (8, "regional_haul")
        assert atb_truck_class("Midsize SUV") == (None, None)

    def test_unknown_truck_class_is_an_error(self):
        with pytest.raises(ValueError, match="vehicle class"):
            atb_truck_class("Class 8 Hovercraft")


def vehicles(rows):
    """Raw ATB vehicles from (category, class, detail, metric, value)."""
    frame = pd.DataFrame(
        rows,
        columns=["vehicle_weight_category", "vehicle_class", "vehicle_detail", "metric", "value"],
    )
    return frame.assign(scenario="Mid", year=2030)


class TestAtbVehicles:
    RAW = vehicles(
        [
            ("Light Duty", "Compact", LIGHT_ICE, "Fuel Economy (mi/gge)", 40.0),
            ("Light Duty", "Compact", LIGHT_ICE, "Modeled Vehicle Price (2022$)", 3e4),
            ("Light Duty", "Compact", LIGHT_TURBO, "Fuel Economy (mi/gge)", 42.0),
            ("Light Duty", "Compact", LIGHT_ICE, "Range (mi)", 400.0),
            ("Medium/Heavy Duty", "Class 8 Transit Heavy", "Diesel ICE Vehicle",
             "Fuel Economy (mi/dge)", 4.0),
        ]
    )

    def test_model_terms_of_the_kept_rows(self, monkeypatch):
        cached(monkeypatch, {"atb_transport_output_vehicles": self.RAW})
        out = get_atb_vehicles(None)
        # The turbo engine and the range metric are left out
        assert len(out) == 3
        bus = out.loc[out["segment"] == "medium_heavy"].iloc[0]
        assert (bus["powertrain"], bus["metric"], bus["gallon_equivalent"]) == (
            P.Diesel, "fuel_economy", "diesel",
        )
        assert (bus["gvwr_class"], bus["vocation"]) == (8, "transit")
        price = out.loc[out["metric"] == "price"].iloc[0]
        assert (price["currency"], price["currency_year"]) == ("USD", 2022)
        assert pd.isna(price["gallon_equivalent"])

    def test_renamed_metric_is_an_error(self, monkeypatch):
        raw = self.RAW.replace({"Modeled Vehicle Price (2022$)": "Modeled Vehicle Price (2023$)"})
        cached(monkeypatch, {"atb_transport_output_vehicles": raw})
        with pytest.raises(ValueError, match="no metric"):
            get_atb_vehicles(None)

    def test_price_basis_is_the_single_currency_and_year(self, monkeypatch):
        cached(monkeypatch, {"atb_transport_output_vehicles": self.RAW})
        assert atb_price_basis(get_atb_vehicles(None)) == ("USD", 2022)

    def test_more_than_one_price_basis_is_an_error(self):
        atb = pd.DataFrame({"currency": ["USD", "USD", None], "currency_year": [2022, 2023, None]})
        with pytest.raises(ValueError, match="2 currency bases"):
            atb_price_basis(atb)


class TestAtbPhev:
    def raw(self):
        rows = [
            ("Light Duty", "Compact", PHEV35, "Plug-in Hybrid", 35.0),
            ("Light Duty", "Compact", PHEV30, "Plug-in Hybrid", 30.0),
            ("Light Duty", "Compact", LIGHT_ICE, "ICE", 0.0),
            ("Medium/Heavy Duty", "Class 8 Transit Heavy", DSL_PHEV, "Plug-in Hybrid", 64.0),
        ]
        frame = pd.DataFrame(
            rows,
            columns=["vehicle_weight_category", "vehicle_class", "vehicle_detail",
                     "vehicle_powertrain", "range(mi)"],
        ).assign(scenario="Mid", year=2030, **{"CS(mi/gge)": 40.0, "CD(Wh/mi)": 300.0})
        for cycle in ("ARB", "EPA55", "EPA65"):
            frame = frame.assign(
                **{f"{cycle}_contribution": 1 / 3, f"{cycle}_CS(mpgde)": 5.0,
                   f"{cycle}_CD(Wh/mi)": 2000.0}
            )
        return frame

    def test_inputs_and_utility_factors_in_model_terms(self, monkeypatch):
        cached(
            monkeypatch,
            {
                "atb_transport_input_inputs_vehicles": self.raw(),
                "atb_transport_input_phev_uf_ldv": pd.DataFrame(
                    {"range(mi)": [35.0], "phev_uf": [0.6], "other": [1]}
                ),
                "atb_transport_input_phev_uf_mdhd": pd.DataFrame(
                    {"vehicle_class": ["Class 8 Transit Heavy"], "phev_uf": [0.8]}
                ),
            },
        )
        inputs, ldv, mdhd = get_atb_phev(None)
        # Only the plug-in hybrids the model has: not the 30-mile one, nor the ICE
        assert inputs["powertrain"].tolist() == [P.GasolinePlugInHybrid35, P.DieselPlugInHybrid]
        assert inputs["gallon_equivalent"].tolist() == ["gasoline", "diesel"]
        assert inputs["epa55_share"].tolist() == pytest.approx([1 / 3, 1 / 3])
        assert list(ldv.columns) == ["range_mi", "uf"]
        assert list(mdhd.columns) == ["vehicle_class", "uf"]


class TestGcamRegen:
    def gcam(self, technologies):
        return pd.DataFrame(
            {
                "UCD_region": "Canada", "mode": "LDV_2W", "size.class": "Motorcycle (>250cc)",
                "variable": "intensity", "UCD_technology": technologies, "unit": "MJ/vkm",
                "year": 2020, "value": 1.0,
            }
        )

    def test_gcam_technologies_are_powertrains(self, monkeypatch):
        cached(monkeypatch, {"gcam_ucd_transport": self.gcam(["Liquids", "BEV"])})
        out = get_gcam_motorcycle_intensity(None)
        assert out["powertrain"].tolist() == [P.Gasoline, P.BatteryElectric]

    def test_other_gcam_technologies_are_an_error(self, monkeypatch):
        cached(monkeypatch, {"gcam_ucd_transport": self.gcam(["Liquids", "Electric"])})
        with pytest.raises(ValueError, match="technologies"):
            get_gcam_motorcycle_intensity(None)

    def regen(self, keys):
        return pd.DataFrame(
            {"chart_id": "chart4", "measure_key": "bus_int", "unit": "mpg-e",
             "technology_key": keys, "year": 2030, "value": 7.0}
        )

    def test_regen_technologies_are_powertrains(self, monkeypatch):
        cached(monkeypatch, {"epri_regen": self.regen(["icev-dsl", "cngv"])})
        out = get_regen_intercity_efficiency(None)
        assert out["powertrain"].tolist() == [P.Diesel, P.CompressedNaturalGas]

    def test_unknown_regen_technology_is_an_error(self, monkeypatch):
        cached(monkeypatch, {"epri_regen": self.regen(["icev-dsl", "phev"])})
        with pytest.raises(ValueError, match="unknown technologies"):
            get_regen_intercity_efficiency(None)


class TestAtbClasses:
    def classes(self):
        return pd.DataFrame(
            {
                "vehicle_class": ["S3", "S7", "T8", "V3"],
                "gvwr_class": [3, 7, 8, 3],
                "vocation": ["school", "school", "transit", "other"],
            }
        )

    def test_medium_heavy_classes_once_each(self):
        atb = pd.concat([self.classes().assign(segment="medium_heavy")] * 2).assign(year=2030)
        light = pd.DataFrame(
            {"vehicle_class": ["Compact"], "gvwr_class": [None], "vocation": [None],
             "segment": ["light"]}
        )
        out = medium_heavy_classes(pd.concat([atb, light]))
        assert out["vehicle_class"].tolist() == ["S3", "S7", "T8", "V3"]

    def test_bus_weights_are_equal_over_the_vocation(self):
        weights = bus_class_weights(self.classes())
        assert weights[TransportClass.SchoolBuses] == {"S3": 0.5, "S7": 0.5}
        assert weights[TransportClass.TransitBuses] == {"T8": 1.0}

    def test_missing_bus_vocation_is_an_error(self):
        classes = self.classes().loc[lambda f: f["vocation"] != "transit"]
        with pytest.raises(ValueError, match="no transit bus"):
            bus_class_weights(classes)

    def test_bus_weights_are_the_same_in_every_province(self):
        trucks = {(ON, TransportClass.HeavyTrucks): {"T8": 1.0}}
        buses = {TransportClass.TransitBuses: {"T8": 1.0}}
        out = with_bus_weights(trucks, buses, [ON, QC])
        assert out[(QC, TransportClass.TransitBuses)] == {"T8": 1.0}
        assert out[(ON, TransportClass.HeavyTrucks)] == {"T8": 1.0}


class TestNrcanLabels:
    def test_fuel_codes(self):
        assert [nrcan_fuel(c) for c in "XZDEN"] == [
            "gasoline", "gasoline", "diesel", "ethanol", "natural_gas",
        ]

    def test_unknown_fuel_code_is_an_error(self):
        with pytest.raises(ValueError, match="fuel type"):
            nrcan_fuel("B")

    def test_unknown_vehicle_class_is_an_error(self):
        with pytest.raises(ValueError, match="Mid size"):
            nrcan_vehicle_classes(pd.Series(["Compact", "Mid size"]))

    def test_unsplit_and_split_suv_in_one_year_is_an_error(self):
        ratings = pd.DataFrame(
            {
                "year": [2012, 2013, 2013],
                "vehicle_class": [
                    "Sport utility vehicle",
                    "Sport utility vehicle",
                    "Sport utility vehicle: Small",
                ],
            }
        )
        with pytest.raises(ValueError, match=r"\[2013\]"):
            nrcan_unsplit_suv_check(ratings)
        nrcan_unsplit_suv_check(ratings.iloc[:2])

    def test_unsplit_suv_weight_is_the_split_ones_together(self):
        weights = get_ldv_class_weights()
        nrcan = weights.loc[weights["basis"] == "nrcan"].set_index("vehicle_class")
        split = nrcan.loc[
            ["Sport utility vehicle: Small", "Sport utility vehicle: Standard"],
            "fit_active_stock",
        ].sum()
        assert nrcan.loc["Sport utility vehicle", "fit_active_stock"] == split

    def test_charge_depleting_text_with_and_without_fuel(self):
        out = parse_charge_depleting(
            pd.Series(["2.5 (22.3 kWh/100 km)", "4.3 ([22.3 kWh + 1.2 L]/100 km)"])
        )
        assert out["kwh"].tolist() == [22.3, 22.3]
        assert out["litres"].tolist() == [0.0, 1.2]

    def test_unknown_charge_depleting_text_is_an_error(self):
        with pytest.raises(ValueError, match="Unsupported"):
            parse_charge_depleting(pd.Series(["n/a"]))

    def nrcan(self, **columns):
        return pd.DataFrame(
            {"Model year": [2022], "Make": ["A"], "Model": ["B"],
             "Vehicle class": ["Compact"], **columns}
        )

    def test_conventional_ratings_with_an_unknown_class_are_an_error(self, monkeypatch):
        raw = self.nrcan(**{"Fuel type": ["X"], "Combined (L/100 km)": [8.0]})
        raw["Vehicle class"] = "Crossover"
        cached(monkeypatch, {n: raw for n in (
            "nrcan_fcr_fuel_consumption_1995_2014", "nrcan_fcr_fuel_consumption_2015_2024",
            "nrcan_fcr_fuel_consumption_2025", "nrcan_fcr_fuel_consumption_2026",
        )})
        with pytest.raises(ValueError, match="Crossover"):
            get_nrcan_conventional_ratings(None)

    def test_battery_electric_ratings_check_the_class(self, monkeypatch):
        raw = self.nrcan(**{"Combined (kWh/100 km)": [18.0], "Range (km)": [400.0]})
        cached(monkeypatch, {"nrcan_fcr_battery_electric_2012_2026": raw})
        assert get_nrcan_bev_ratings(None)["vehicle_class"].tolist() == ["Compact"]
        cached(
            monkeypatch,
            {"nrcan_fcr_battery_electric_2012_2026": raw.assign(**{"Vehicle class": "X"})},
        )
        with pytest.raises(ValueError, match="vehicle classes"):
            get_nrcan_bev_ratings(None)

    def test_plug_in_hybrid_ratings_in_model_terms(self, monkeypatch):
        raw = self.nrcan(
            **{
                "Range 1 (km)": [60.0], "Fuel type 2": ["Z"], "Combined (L/100 km)": [5.0],
                "Combined Le/100 km": ["4.3 ([22.3 kWh + 1.2 L]/100 km)"],
            }
        )
        cached(monkeypatch, {"nrcan_fcr_plug_in_hybrid_2012_2026": raw})
        row = get_nrcan_phev_ratings(None).iloc[0]
        assert (row["fuel"], row["cd_kwh"], row["cd_litres"]) == ("gasoline", 22.3, 1.2)


class TestCeudBusEnergy:
    def ceud(self, source):
        prefix = "Energy Use by Energy Source (PJ)|"
        return pd.DataFrame(
            {
                "is_aggregate": False,
                "table_id": [28, 29, 30],
                "series_group": ["School Buses", "Urban Transit", "Inter-City Buses"],
                "series_name": [prefix + "Diesel Fuel Oil", prefix + "Electricity",
                                prefix + source],
                "region_code": "ON",
                "year": 2022,
                "value": 1.0,
            }
        )

    def test_sources_are_model_fuels(self):
        out = loaders.ceud_bus_energy(self.ceud("Biodiesel Fuel"))
        assert out["fuel"].tolist() == ["diesel", "electricity", "biodiesel"]

    def test_unknown_source_is_an_error(self):
        with pytest.raises(ValueError, match="Hydrogen"):
            loaders.ceud_bus_energy(self.ceud("Hydrogen"))


class TestEpaLabels:
    def test_vehicle_types(self):
        assert epa_propulsion(None) == "conventional"
        assert epa_propulsion(float("nan")) == "conventional"
        assert epa_propulsion("EV") == "battery_electric"
        assert epa_propulsion("Bifuel (LPG)") == "bifuel"

    def test_unknown_vehicle_type_is_an_error(self):
        with pytest.raises(ValueError, match="vehicle type"):
            epa_propulsion("Hybrid (renamed)")

    def test_list_without_gasoline_vehicles_is_an_error(self, monkeypatch):
        raw = pd.DataFrame(
            {"year": [2020], "make": ["A"], "model": ["x"], "fuelType1": ["Gasoline"],
             "atvType": [None]}
        )
        cached(monkeypatch, {"fueleconomy_vehicles": raw})
        with pytest.raises(ValueError, match="no gasoline"):
            get_epa_propulsion(None)

    def omega(self, classes, types):
        return pd.DataFrame(
            {"reg_class_id": classes, "powertrain_type": types,
             "onroad_charge_depleting_range_mi": 200.0, "sales": 1.0}
        )

    def test_omega_markets_and_families(self, monkeypatch):
        raw = self.omega(["car", "truck", "car"], ["BEV", "PHEV", "ICE"])
        cached(monkeypatch, {"epa_omega_baseline": raw})
        out = get_omega_sales(None)
        assert out["market"].tolist() == ["Car", "Light Truck"]
        assert out["family"].tolist() == ["BEV", "PHEV"]

    def test_omega_unknown_class_or_missing_family_is_an_error(self, monkeypatch):
        cached(monkeypatch, {"epa_omega_baseline": self.omega(["car", "suv"], ["BEV", "PHEV"])})
        with pytest.raises(ValueError, match="suv"):
            get_omega_sales(None)
        cached(monkeypatch, {"epa_omega_baseline": self.omega(["car"], ["BEV"])})
        with pytest.raises(ValueError, match="PHEV"):
            get_omega_sales(None)
