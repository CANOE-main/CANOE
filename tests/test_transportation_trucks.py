import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.transportation import loaders
from canoe.transportation.efficiencies import (
    atb_energy_per_km,
    haul_shares,
    heavy_truck_weights,
    medium_truck_weights,
    truck_atb_consumption,
    truck_class_weights,
    truck_consumption_by_province,
    truck_efficiencies,
    truck_year,
)
from canoe.transportation.technology_catalog import Powertrain, TransportClass
from tests.atb_frames import atb_frame, class_frame

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
P = Powertrain
MEDIUM, HEAVY = TransportClass.MediumTrucks, TransportClass.HeavyTrucks
DIESEL_HHV, GASOLINE_HHV = 38.59941622386618, 33.568202923012876


CLASSES = {
    "Van 2": (2, "other"),
    "Van 3": (3, "other"),
    "Pickup 3": (3, "other"),
    "School 3": (3, "school"),
    "Refuse 3": (3, "refuse"),
    "School 4": (4, "school"),
    "Medium 3": (3, "other"),
    "Heavy A": (8, "regional_haul"),
    "Heavy B": (8, "regional_haul"),
    "Heavy C": (8, "regional_haul"),
    "Sleeper": (8, "long_haul"),
    "Vocational": (8, "other"),
}


def atb(economies: dict[tuple[str, Powertrain, int], float], trajectory="Mid"):
    """ATB rows from {(class, powertrain, year): mi/dge}."""
    return atb_frame(
        [(cls, p, year, mpg) for (cls, p, year), mpg in economies.items()],
        trajectory=trajectory,
        classes=CLASSES,
    )


class TestTruckWeights:
    def test_gvwr_share_is_split_between_the_freight_vocations_of_the_class(self):
        weights = medium_truck_weights(
            pd.Series({2: 2.0, 3: 2.0}),
            class_frame({k: CLASSES[k] for k in ("Van 2", "Van 3", "Pickup 3", "School 3", "Refuse 3")}),
        )
        assert weights == {"Van 2": 0.5, "Pickup 3": 0.25, "Van 3": 0.25}

    def test_gvwr_class_without_a_freight_vocation_is_an_error(self):
        with pytest.raises(ValueError, match="class 4"):
            medium_truck_weights(pd.Series({4: 1.0}), class_frame({"School 4": (4, "school")}))

    def test_heavy_weights_split_the_regional_share_between_the_day_cabs(self):
        weights = heavy_truck_weights({"regional": 0.3, "long_haul": 0.7}, class_frame(CLASSES))
        assert sum(weights.values()) == pytest.approx(1.0)
        assert weights == {
            "Heavy A": pytest.approx(0.1),
            "Heavy B": pytest.approx(0.1),
            "Heavy C": pytest.approx(0.1),
            "Sleeper": 0.7,
        }

    def test_heavy_weights_need_both_hauls(self):
        with pytest.raises(ValueError, match="long_haul"):
            heavy_truck_weights(
                {"regional": 1.0, "long_haul": 0.0},
                class_frame({"Heavy A": (8, "regional_haul")}),
            )


def shipments(*rows):
    """Shipment groups from (origin, destination, shipments, weight, distance, tkm)."""
    return pd.DataFrame(
        rows,
        columns=[
            "origin",
            "destination",
            "shipments",
            "weight",
            "distance",
            "tonne_km",
        ],
    )


class TestHaulShares:
    def test_tonne_km_of_heavy_groups_by_distance_of_the_shipment(self):
        freight = shipments(
            # mean 10 t, 100 km: regional
            (ON, ON, 10, 100_000, 1_000, 1.0),
            # mean 10 t, 1,000 km: long haul
            (ON, QC, 10, 100_000, 10_000, 3.0),
            # a group that starts elsewhere does not count
            (QC, QC, 10, 100_000, 10_000, 50.0),
        )
        assert haul_shares(freight, [ON]) == {ON: {"regional": 0.25, "long_haul": 0.75}}

    def test_a_group_that_ends_in_the_province_counts_once(self):
        freight = shipments(
            (QC, ON, 10, 100_000, 1_000, 1.0),
            (ON, ON, 10, 100_000, 10_000, 1.0),
        )
        assert haul_shares(freight, [ON])[ON] == {"regional": 0.5, "long_haul": 0.5}

    def test_light_shipments_are_left_out(self):
        # mean 1 t + 13 t truck is under 14,970 kg
        freight = shipments(
            (ON, ON, 10, 10_000, 1_000, 100.0),
            (ON, ON, 10, 100_000, 1_000, 1.0),
            (ON, ON, 10, 100_000, 10_000, 1.0),
        )
        assert haul_shares(freight, [ON])[ON]["regional"] == 0.5

    def test_distance_exactly_at_the_threshold_is_regional(self):
        threshold_km = 350 * 1.609344
        freight = shipments(
            (ON, ON, 1, 10_000, threshold_km, 1.0),
            (ON, ON, 1, 10_000, threshold_km + 1, 1.0),
        )
        assert haul_shares(freight, [ON])[ON]["regional"] == 0.5

    def test_province_without_one_of_the_hauls_is_an_error(self):
        freight = shipments((ON, ON, 10, 100_000, 1_000, 1.0))
        with pytest.raises(ValueError, match="ON"):
            haul_shares(freight, [ON])


class TestTruckAtbConsumption:
    def test_classes_are_weighted_by_energy_not_by_fuel_economy(self):
        table = atb({("Van 2", P.Diesel, 2025): 10.0, ("Van 3", P.Diesel, 2025): 20.0})
        consumption = truck_atb_consumption(table, "Mid", {"Van 2": 0.25, "Van 3": 0.75})
        expected = 0.25 * atb_energy_per_km(10.0, False) + 0.75 * atb_energy_per_km(20.0, False)
        assert consumption[(P.Diesel, 2025)] == pytest.approx(expected)

    def test_gasoline_takes_diesels_consumption_and_battery_electric_its_own_energy(self):
        table = atb(
            {("Van 2", P.Diesel, 2025): 10.0, ("Van 2", P.BatteryElectric, 2025): 40.0}
        )
        consumption = truck_atb_consumption(table, "Mid", {"Van 2": 1.0})
        assert consumption[(P.Gasoline, 2025)] == consumption[(P.Diesel, 2025)]
        assert consumption[(P.BatteryElectric, 2025)] == pytest.approx(
            atb_energy_per_km(40.0, True)
        )

    def test_plug_in_hybrids_are_left_to_the_plug_in_hybrid_module(self):
        table = atb({("Van 2", P.Diesel, 2025): 10.0, ("Van 2", P.DieselPlugInHybrid, 2025): 30.0})
        assert (P.DieselPlugInHybrid, 2025) not in truck_atb_consumption(
            table, "Mid", {"Van 2": 1.0}
        )

    def test_class_missing_a_powertrain_is_an_error(self):
        table = atb({("Van 2", P.Diesel, 2025): 10.0})
        with pytest.raises(ValueError, match="lacks"):
            truck_atb_consumption(table, "Mid", {"Van 2": 0.5, "Van 3": 0.5})

    def test_other_trajectories_are_ignored(self):
        table = atb({("Van 2", P.Diesel, 2025): 10.0}, trajectory="Advanced")
        assert truck_atb_consumption(table, "Mid", {"Van 2": 1.0}) == {}

    def test_by_province_weights_heavy_trucks_by_haul_and_medium_ones_by_gvwr(self):
        table = atb(
            {
                ("Medium 3", P.Diesel, 2025): 10.0,
                ("Heavy A", P.Diesel, 2025): 10.0,
                ("Heavy B", P.Diesel, 2025): 10.0,
                ("Heavy C", P.Diesel, 2025): 10.0,
                ("Sleeper", P.Diesel, 2025): 5.0,
            }
        )
        freight = shipments(
            (ON, ON, 10, 100_000, 1_000, 1.0),
            (ON, ON, 10, 100_000, 10_000, 1.0),
        )
        weights = truck_class_weights(
            class_frame({k: CLASSES[k] for k in ("Medium 3", "Heavy A", "Heavy B", "Heavy C", "Sleeper")}),
            pd.Series({3: 1.0}),
            freight,
            [ON],
        )
        empty = pd.DataFrame(
            columns=["year", "segment", "vehicle_class", "powertrain", "uf",
                     "fuel_mj", "electricity_mj"]
        )
        result = truck_consumption_by_province(table, "Mid", weights, empty)
        assert result[(ON, MEDIUM)][(P.Diesel, 2025)] == pytest.approx(
            atb_energy_per_km(10.0, False)
        )
        assert result[(ON, HEAVY)][(P.Diesel, 2025)] == pytest.approx(
            0.5 * atb_energy_per_km(10.0, False) + 0.5 * atb_energy_per_km(5.0, False)
        )

    def test_plug_in_hybrid_takes_the_weighted_total_energy_of_its_classes(self):
        table = atb({("Medium 3", P.Diesel, 2025): 10.0})
        energy = pd.DataFrame(
            {
                "year": [2025],
                "segment": ["medium_heavy"],
                "vehicle_class": ["Medium 3"],
                "powertrain": [P.DieselPlugInHybrid],
                "uf": [0.5],
                "fuel_mj": [3.0],
                "electricity_mj": [1.0],
            }
        )
        weights = {(ON, MEDIUM): {"Medium 3": 1.0}}
        result = truck_consumption_by_province(table, "Mid", weights, energy)
        assert result[(ON, MEDIUM)][(P.DieselPlugInHybrid, 2025)] == pytest.approx(4.0)


def fleet(load=2.0, litres=30.0, years=(2022, 2023)):
    """CEUD load and consumption of medium trucks (diesel and gasoline) and heavy
    ones (diesel); 2023 consumption 10% under 2022's."""
    loads = {(c, y): load for c in (MEDIUM, HEAVY) for y in years}
    use = {}
    for c in (MEDIUM, HEAVY):
        for y in years:
            scale = 0.9 if y == 2023 else 1.0
            use[(c, "diesel", y)] = litres * scale
            if c == MEDIUM:
                use[(c, "gasoline", y)] = litres * 1.5 * scale
    return loads, use


def consumption(c, **by_year):
    """ATB consumption {(class, powertrain, year)} from {powertrain: {year: MJ}}."""
    return {
        (c, powertrain, y): value
        for powertrain, values in by_year.items()
        for y, value in values.items()
    }


class TestTruckYear:
    def test_existing_diesel_is_the_ceud_consumption_at_its_heating_value(self):
        loads, use = fleet()
        load, energy = truck_year(loads, use, {}, HEAVY, P.Diesel, 2022, 2023, new=False)
        assert load == 2.0
        assert energy == pytest.approx(30.0 * DIESEL_HHV / 100)

    def test_medium_gasoline_uses_the_gasoline_series(self):
        loads, use = fleet()
        _, energy = truck_year(loads, use, {}, MEDIUM, P.Gasoline, 2022, 2023, new=False)
        assert energy == pytest.approx(45.0 * GASOLINE_HHV / 100)

    def test_other_powertrains_are_diesel_times_their_atb_ratio_in_the_base_year(self):
        loads, use = fleet()
        atb_ = consumption(
            HEAVY,
            **{
                P.Diesel: {2023: 10.0},
                P.BatteryElectric: {2023: 4.0, 2030: 1.0},
            },
        )
        _, energy = truck_year(loads, use, atb_, HEAVY, P.BatteryElectric, 2022, 2023, new=False)
        assert energy == pytest.approx(30.0 * DIESEL_HHV / 100 * 0.4)

    def test_years_after_the_base_year_hold_the_base_year_for_existing_vehicles(self):
        loads, use = fleet()
        load, energy = truck_year(loads, use, {}, HEAVY, P.Diesel, 2030, 2023, new=False)
        assert load == 2.0
        assert energy == pytest.approx(27.0 * DIESEL_HHV / 100)

    def test_new_vehicle_is_indexed_by_its_atb_consumption_since_the_base_year(self):
        loads, use = fleet()
        atb_ = consumption(HEAVY, **{P.Diesel: {2023: 10.0, 2030: 8.0}})
        _, energy = truck_year(loads, use, atb_, HEAVY, P.Diesel, 2030, 2023, new=True)
        assert energy == pytest.approx(27.0 * DIESEL_HHV / 100 * 0.8)

    def test_new_battery_electric_is_diesel_in_the_base_year_times_its_atb_year_ratio(self):
        loads, use = fleet()
        atb_ = consumption(
            HEAVY,
            **{P.Diesel: {2023: 10.0}, P.BatteryElectric: {2023: 4.0, 2030: 3.0}},
        )
        _, energy = truck_year(loads, use, atb_, HEAVY, P.BatteryElectric, 2030, 2023, new=True)
        assert energy == pytest.approx(27.0 * DIESEL_HHV / 100 * 0.3)

    def test_missing_atb_year_is_an_error(self):
        loads, use = fleet()
        atb_ = consumption(HEAVY, **{P.Diesel: {2023: 10.0}})
        with pytest.raises(ValueError, match="2030"):
            truck_year(loads, use, atb_, HEAVY, P.Diesel, 2030, 2023, new=True)


class TestTruckEfficiencies:
    def frames(self):
        loads, use = fleet()
        load = pd.DataFrame(
            [(ON, c, y, v) for (c, y), v in loads.items()],
            columns=["region", "transport_class", "year", "load"],
        )
        fuel = pd.DataFrame(
            [(ON, c, s, y, v) for (c, s, y), v in use.items()],
            columns=["region", "transport_class", "series", "year", "value"],
        )
        atb_ = {
            (ON, c): {(P.Diesel, 2023): 10.0, (P.Diesel, 2030): 8.0}
            for c in (MEDIUM, HEAVY)
        }
        return load, fuel, atb_

    def run(self, keys, **kwargs):
        load, fuel, atb_ = self.frames()
        return truck_efficiencies(
            pd.DataFrame(
                [(ON, c, p, v) for c, p, v in keys],
                columns=["region", "transport_class", "powertrain", "vintage"],
            ),
            load,
            fuel,
            atb_,
            kwargs.get("existing", [2022]),
            2025,
            2023,
            {2025: 2030},
        )

    def test_existing_vintage_averages_the_load_and_energy_of_its_years(self):
        # The only vintage holds 2022 (the first year with data) to 2025 (the first
        # period); 2023's consumption stands for 2024 and 2025
        out = self.run([(HEAVY, P.Diesel, 2022)])
        energy = (30.0 + 27.0 * 3) / 4 * DIESEL_HHV / 100
        assert out["efficiency"].iloc[0] == pytest.approx(2.0 / energy)

    def test_new_vintage_is_the_load_over_the_indexed_energy(self):
        out = self.run([(HEAVY, P.Diesel, 2025)])
        assert out["efficiency"].iloc[0] == pytest.approx(
            2.0 / (27.0 * DIESEL_HHV / 100 * 0.8)
        )

    def test_other_classes_are_left_out(self):
        out = self.run(
            [
                (TransportClass.Cars, P.Gasoline, 2025),
                (HEAVY, P.Diesel, 2025),
            ]
        )
        assert out["powertrain"].tolist() == [P.Diesel]


class TestTruckLoaders:
    def patch(self, monkeypatch, raw):
        monkeypatch.setattr(loaders.pd, "read_parquet", lambda path: raw)
        monkeypatch.setattr(loaders, "cached_dataset_path", lambda cache, name: name)

    def test_mto_counts_are_grouped_by_the_gvwr_class_of_the_upper_weight(self, monkeypatch):
        # Upper weights in kg and the EPA class their lb weight falls in
        bands = [
            (3_900, 1.0),  # 8,598 lb: 2b
            (4_500, 2.0),  # 9,921 lb: 2b
            (4_600, 4.0),  # 10,141 lb: 3
            (6_000, 8.0),  # 13,228 lb: 3
            (7_000, 16.0),  # 15,432 lb: 4
            (8_000, 32.0),  # 17,637 lb: 5
            (11_000, 64.0),  # 24,251 lb: 6
            (14_000, 128.0),  # 30,865 lb: 7
            (20_000, 1_000.0),  # 44,092 lb: 8, left out
            (3_000, 1_000.0),  # 6,614 lb: light, left out
        ]
        raw = pd.DataFrame(
            {
                "report_year": 2025,
                "WEIGHT_CLASS": "COMMERCIAL",
                "KG_TO": [kg for kg, _ in bands],
                "FIT_ACTIVE": [n for _, n in bands],
            }
        )
        self.patch(monkeypatch, raw)
        counts = loaders.get_mto_gvwr_counts(None, 2025)  # type: ignore[arg-type]
        assert counts.to_dict() == {2: 3.0, 3: 12.0, 4: 16.0, 5: 32.0, 6: 64.0, 7: 128.0}

    def test_mto_report_of_another_year_is_an_error(self, monkeypatch):
        raw = pd.DataFrame(
            {"report_year": [2024], "WEIGHT_CLASS": ["COMMERCIAL"], "KG_TO": [4_000], "FIT_ACTIVE": [1]}
        )
        self.patch(monkeypatch, raw)
        with pytest.raises(ValueError, match="2025"):
            loaders.get_mto_gvwr_counts(None, 2025)  # type: ignore[arg-type]

    def test_mto_class_without_vehicles_is_an_error(self, monkeypatch):
        raw = pd.DataFrame(
            {"report_year": [2025], "WEIGHT_CLASS": ["COMMERCIAL"], "KG_TO": [4_500], "FIT_ACTIVE": [1]}
        )
        self.patch(monkeypatch, raw)
        with pytest.raises(ValueError, match="no vehicles"):
            loaders.get_mto_gvwr_counts(None, 2025)  # type: ignore[arg-type]

    def test_freight_measures_are_one_row_per_shipment_group(self, monkeypatch):
        def group(mode, origin, destination, **measures):
            return [
                {
                    "mode_of_transportation": mode,
                    "reference_period": "2015",
                    "geography_origin_of_shipments": f"{origin} city, origin",
                    "geography_destination_of_shipments": f"{destination}, destination",
                    "origin_region_code": origin,
                    "destination_region_code": destination,
                    "commodity_group": "Food",
                    "characteristics": name,
                    "scaled_value": value,
                }
                for name, value in measures.items()
            ]

        measures = {"Shipments": 4.0, "Weight": 8.0, "Distance": 12.0, "Tonne-kilometres": 16.0, "Revenue": 1.0}
        raw = pd.DataFrame(
            group("Truck (for-hire)", "ON", "YT", **measures)
            + group("Truck (for-hire)", "QC", "QC", **{**measures, "Weight": float("nan")})
            + group("Rail", "ON", "ON", **measures)
        )
        self.patch(monkeypatch, raw)
        out = loaders.get_freight_trucking(None)  # type: ignore[arg-type]
        assert len(out) == 1
        row = out.iloc[0]
        assert (row["origin"], row["destination"]) == (ON, None)
        assert (row["shipments"], row["weight"], row["distance"], row["tonne_km"]) == (4.0, 8.0, 12.0, 16.0)
        assert row["year"] == 2015

    def test_missing_truck_series_is_an_error(self):
        ceud = pd.DataFrame(
            {
                "is_aggregate": [False],
                "table_id": [37],
                "raw_series": ["Stock (thousands)|Heavy Trucks"],
                "region_code": ["ON"],
                "year": [2023],
                "value": [1.0],
            }
        )
        with pytest.raises(ValueError, match="no truck series"):
            loaders.ceud_truck_use(ceud)
