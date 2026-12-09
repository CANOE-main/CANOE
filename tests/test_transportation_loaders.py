"""The source label maps and checks of the transportation loaders (NREL ATB, NRCan,
EPA, CEUD). The loaders' cache reads themselves are not tested: the cache will
change shape."""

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
    get_ldv_class_weights,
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
PHEV30 = "Gasoline Power Split Plug-in Hybrid Electric Vehicle (30-mile electric range)"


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

    def test_price_basis_is_the_single_currency_and_year(self):
        atb = pd.DataFrame({"currency": ["USD", None], "currency_year": [2022, None]})
        assert atb_price_basis(atb) == ("USD", 2022)

    def test_more_than_one_price_basis_is_an_error(self):
        atb = pd.DataFrame({"currency": ["USD", "USD", None], "currency_year": [2022, 2023, None]})
        with pytest.raises(ValueError, match="2 currency bases"):
            atb_price_basis(atb)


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


class TestEpaLabels:
    def test_vehicle_types(self):
        assert epa_propulsion(None) == "conventional"
        assert epa_propulsion(float("nan")) == "conventional"
        assert epa_propulsion("EV") == "battery_electric"
        assert epa_propulsion("Bifuel (LPG)") == "bifuel"

    def test_unknown_vehicle_type_is_an_error(self):
        with pytest.raises(ValueError, match="vehicle type"):
            epa_propulsion("Hybrid (renamed)")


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
