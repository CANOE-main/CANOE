import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation.efficiencies import (
    atb_energy_per_km,
    haul_shares,
    medium_truck_weights,
    truck_atb_consumption,
    truck_efficiencies,
)
from canoe.transportation.technology_catalog import Powertrain, TransportClass
from tests.atb_frames import atb_frame, class_frame

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
P = Powertrain
HEAVY = TransportClass.HeavyTrucks
DIESEL_HHV = 38.59941622386618


CLASSES = {
    "Van 2": (2, "other"),
    "Van 3": (3, "other"),
    "Pickup 3": (3, "other"),
    "School 3": (3, "school"),
    "Refuse 3": (3, "refuse"),
}


class TestTruckWeights:
    def test_gvwr_share_is_split_between_the_freight_vocations_of_the_class(self):
        weights = medium_truck_weights(pd.Series({2: 2.0, 3: 2.0}), class_frame(CLASSES))
        assert weights == {"Van 2": 0.5, "Pickup 3": 0.25, "Van 3": 0.25}


class TestHaulShares:
    def test_a_group_that_ends_in_the_province_counts_once(self):
        freight = pd.DataFrame(
            [
                (QC, ON, 10, 100_000, 1_000, 1.0),
                (ON, ON, 10, 100_000, 10_000, 1.0),
            ],
            columns=["origin", "destination", "shipments", "weight", "distance", "tonne_km"],
        )
        assert haul_shares(freight, [ON])[ON] == {"regional": 0.5, "long_haul": 0.5}


class TestTruckAtbConsumption:
    def test_classes_are_weighted_by_energy_not_by_fuel_economy(self):
        table = atb_frame(
            [("Van 2", P.Diesel, 2025, 10.0), ("Van 3", P.Diesel, 2025, 20.0)],
            classes=CLASSES,
        )
        consumption = truck_atb_consumption(table, "Mid", {"Van 2": 0.25, "Van 3": 0.75})
        expected = 0.25 * atb_energy_per_km(10.0, False) + 0.75 * atb_energy_per_km(20.0, False)
        assert consumption[(P.Diesel, 2025)] == pytest.approx(expected)


class TestTruckEfficiencies:
    def test_existing_vintage_averages_the_load_and_energy_of_its_years(self):
        # CEUD load 2.0 and 30 L/100 km of diesel in 2022, 10% less in 2023
        load = pd.DataFrame(
            [(ON, HEAVY, y, 2.0) for y in (2022, 2023)],
            columns=["region", "transport_class", "year", "load"],
        )
        fuel = pd.DataFrame(
            [(ON, HEAVY, "diesel", 2022, 30.0), (ON, HEAVY, "diesel", 2023, 27.0)],
            columns=["region", "transport_class", "series", "year", "value"],
        )
        atb = {(ON, HEAVY): {(P.Diesel, 2023): 10.0, (P.Diesel, 2030): 8.0}}
        out = truck_efficiencies(
            pd.DataFrame(
                [(ON, HEAVY, P.Diesel, 2022)],
                columns=["region", "transport_class", "powertrain", "vintage"],
            ),
            load,
            fuel,
            atb,
            [2022],
            2025,
            2023,
            {2025: 2030},
        )
        # The only vintage holds 2022 (the first year with data) to 2025 (the first
        # period); 2023's consumption stands for 2024 and 2025
        energy = (30.0 + 27.0 * 3) / 4 * DIESEL_HHV / 100
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / energy)
