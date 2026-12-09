import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.common.projections import DemandProjectionPoint
from canoe.transportation import loaders
from canoe.transportation.atb_classes import bus_class_weights
from canoe.transportation.demand import projection_years
from canoe.transportation.efficiencies import (
    bus_atb_consumption,
    offroad_efficiencies,
    road_efficiencies,
)
from canoe.transportation.technology_catalog import (
    Powertrain,
    TransportClass,
    TransportDemand,
)
from tests.atb_frames import atb_frame, class_frame

ON = CANOEProvince.ONTARIO
RAIL = TransportClass.FreightRail
P = Powertrain


def keys(*rows):
    return pd.DataFrame(
        [(ON, c, p, v) for c, p, v in rows],
        columns=["region", "transport_class", "powertrain", "vintage"],
    )


def intensity(values: dict[int, float]):
    return pd.DataFrame(
        {
            "demand": TransportDemand.FreightRail,
            "year": list(values),
            "value": list(values.values()),
        }
    )


def ratios():
    return pd.DataFrame(
        [
            (RAIL, P.Hydrogen, 2035.0, 0.65),
            (RAIL, P.Hydrogen, 2050.0, 0.6),
            (RAIL, P.LiquefiedNaturalGas, float("nan"), 1.0),
        ],
        columns=["transport_class", "powertrain", "until_year", "consumption_ratio"],
    )


def rates():
    return pd.DataFrame(
        [(RAIL, None, 0.005), (RAIL, P.Hydrogen, 0.01)],
        columns=["transport_class", "powertrain", "rate"],
    )


def efficiency(rows, existing=(2020,), base_year=2023, **values):
    return offroad_efficiencies(
        keys(*rows),
        intensity(values.get("intensity", {2021: 2.0, 2022: 2.0, 2023: 2.0})),
        ratios(),
        rates(),
        list(existing),
        2025,
        base_year,
        projection_years(
            [2025, 2030, 2035, 2040, 2045, 2050], 5, DemandProjectionPoint.PeriodEnd
        ),
    )["efficiency"].tolist()


class TestOffroadEfficiencies:
    def test_incumbent_is_the_inverse_of_the_intensity(self):
        observed = {year: 2.0 for year in range(2021, 2026)}
        assert efficiency(
            [(RAIL, P.Diesel, 2020)], base_year=2025, intensity=observed
        ) == [0.5]

    def test_new_vintage_improves_from_the_base_year_at_its_projection_year(self):
        # 2025 reads 2030: 7 years of 0.5% improvement after 2023
        assert efficiency([(RAIL, P.Diesel, 2025)]) == [pytest.approx(0.5 * 1.005**7)]

    def test_specific_rate_over_the_mode_rate(self):
        [diesel, lng] = efficiency(
            [(RAIL, P.Diesel, 2030), (RAIL, P.LiquefiedNaturalGas, 2030)]
        )
        [hydrogen] = efficiency([(RAIL, P.Hydrogen, 2030)])
        assert diesel == lng
        assert hydrogen == pytest.approx(0.5 / 0.65 * 1.01**12)

    def test_ratio_period_is_the_last_one_that_ended(self):
        # 2025 reads 2030 (before every endpoint: the first, 2035); 2040 reads 2045
        # (after 2035, before 2050: 2035's); 2045 reads 2050 (2050's endpoint)
        early, middle, late = (
            efficiency([(RAIL, P.Hydrogen, v)])[0] / 1.01 ** (year - 2023)
            for v, year in [(2025, 2030), (2040, 2045), (2045, 2050)]
        )
        assert early == pytest.approx(0.5 / 0.65)
        assert middle == pytest.approx(0.5 / 0.65)
        assert late == pytest.approx(0.5 / 0.6)

    def test_synthetic_jet_fuel_is_jet_fuel(self):
        air = TransportClass.PassengerAir
        frame = offroad_efficiencies(
            pd.DataFrame(
                [(ON, air, p, 2030) for p in (P.JetFuel, P.SyntheticJetFuel)],
                columns=["region", "transport_class", "powertrain", "vintage"],
            ),
            pd.DataFrame(
                {"demand": TransportDemand.PassengerAir, "year": [2023], "value": [2.0]}
            ),
            ratios(),
            pd.DataFrame(
                [(air, None, 0.01)], columns=["transport_class", "powertrain", "rate"]
            ),
            [2020],
            2023,
            2023,
            {2030: 2035},
        )
        assert frame["efficiency"].nunique() == 1

    def test_existing_vintage_averages_consumption_of_its_years(self):
        # 2020 holds 2021-2025: 2.0, 2.0, 2.0 observed, then 2023's held at 2024-2025
        # with 0.5% improvement; mean consumption, inverted
        consumption = [2.0, 2.0, 2.0, 2.0 / 1.005, 2.0 / 1.005**2]
        assert efficiency([(RAIL, P.Diesel, 2020)]) == [
            pytest.approx(1 / (sum(consumption) / 5))
        ]

    def test_non_incumbent_without_a_ratio_is_an_error(self):
        with pytest.raises(ValueError, match="No consumption ratio"):
            efficiency([(RAIL, P.MarineDieselOil, 2030)])

    def test_other_classes_are_ignored(self):
        assert efficiency([(TransportClass.Cars, P.Gasoline, 2030)]) == []


class TestManualOffroadEfficiencies:
    def test_rail_ratios_are_inverted_and_marine_ones_are_not(self, monkeypatch):
        raw = pd.DataFrame(
            [
                (
                    "passenger_rail",
                    "electric",
                    "diesel_relative_energy_intensity",
                    "all",
                    4.0,
                ),
                (
                    "passenger_rail",
                    "h2",
                    "diesel_relative_energy_intensity",
                    "through_2035",
                    2.0,
                ),
                ("freight_marine", "lng", "mdo_relative_energy_intensity", "all", 1.36),
                (
                    "passenger_rail",
                    "remainder",
                    "annual_improvement_rate",
                    "all",
                    0.005,
                ),
                ("passenger_air", "all", "annual_improvement_rate", "all", 0.01),
            ],
            columns=["category", "sub_category", "parameter", "period", "value"],
        )
        monkeypatch.setattr(loaders.pd, "read_parquet", lambda path: raw)
        monkeypatch.setattr(loaders, "cached_dataset_path", lambda cache, name: name)
        ratios_, rates_ = loaders.get_manual_offroad_efficiencies(None)  # type: ignore[arg-type]
        assert ratios_[
            ["powertrain", "until_year", "consumption_ratio"]
        ].values.tolist() == [
            [P.Hydrogen, 2035.0, 0.5],
            [P.LiquefiedNaturalGas, pytest.approx(float("nan"), nan_ok=True), 1.36],
        ]
        assert rates_["rate"].tolist() == [0.005, 0.01]

    def test_unknown_parameter_is_an_error(self, monkeypatch):
        raw = pd.DataFrame(
            [("freight_air", "all", "mystery", "all", 1.0)],
            columns=["category", "sub_category", "parameter", "period", "value"],
        )
        monkeypatch.setattr(loaders.pd, "read_parquet", lambda path: raw)
        monkeypatch.setattr(loaders, "cached_dataset_path", lambda cache, name: name)
        with pytest.raises(ValueError, match="unknown mystery"):
            loaders.get_manual_offroad_efficiencies(None)  # type: ignore[arg-type]


TRANSIT = TransportClass.TransitBuses
MOTO = TransportClass.Motorcycles


BUS_CLASSES = {
    "School 3": (3, "school"),
    "School 7": (7, "school"),
    "Transit 8": (8, "transit"),
}


def bus_weights():
    return bus_class_weights(class_frame(BUS_CLASSES))


def atb_rows(trajectory="Mid"):
    """Class 3, 7 school and class 8 transit economies (mi/dge) in 2023 and 2030."""
    economies = {
        "School 3": {P.Diesel: 20.0, P.BatteryElectric: 60.0},
        "School 7": {P.Diesel: 10.0, P.BatteryElectric: 30.0},
        "Transit 8": {P.Diesel: 8.0, P.BatteryElectric: 24.0, P.FuelCell: 12.0},
    }
    return atb_frame(
        [
            (vehicle_class, powertrain, year, value * scale)
            for vehicle_class, powertrains in economies.items()
            for powertrain, value in powertrains.items()
            for year, scale in ((2023, 1.0), (2030, 2.0))
        ],
        trajectory=trajectory,
        classes=BUS_CLASSES,
    )


def regen_rows():
    return pd.DataFrame(
        [
            (powertrain, year, mpge)
            for powertrain, values in {
                P.Diesel: (8.0, 10.0),
                P.BatteryElectric: (16.0, 40.0),
                P.FuelCell: (10.0, 10.0),
            }.items()
            for year, mpge in zip((2020, 2030), values)
        ],
        columns=["powertrain", "year", "value"],
    )


class TestBusConsumption:
    def test_school_buses_average_both_atb_classes(self):

        frame = bus_atb_consumption(atb_rows(), regen_rows(), "Mid", bus_weights())
        school = frame.loc[
            (frame["transport_class"] == TransportClass.SchoolBuses)
            & (frame["year"] == 2023)
        ].set_index("powertrain")["consumption"]
        diesel_gallon = 38.59941622386618 * 3.785411784 / 1.609344
        assert school[Powertrain.Diesel] == pytest.approx(
            (diesel_gallon / 20 + diesel_gallon / 10) / 2
        )
        # Gasoline and natural gas buses take diesel's; the electric ones the
        # electricity per gallon equivalent
        assert school[Powertrain.Gasoline] == school[Powertrain.Diesel]
        assert school[Powertrain.CompressedNaturalGas] == school[Powertrain.Diesel]
        electric = 37945.66929133858 * 0.0036 / 1.609344
        assert school[Powertrain.BatteryElectric] == pytest.approx(
            (electric / 60 + electric / 30) / 2
        )

    def test_intercity_buses_take_the_transit_diesel_times_regen_ratio(self):

        frame = bus_atb_consumption(atb_rows(), regen_rows(), "Mid", bus_weights())
        intercity = frame.loc[
            (frame["transport_class"] == TransportClass.IntercityBuses)
        ]
        transit = frame.loc[frame["transport_class"] == TRANSIT]

        def value(rows, powertrain, year):
            return rows.loc[
                (rows["powertrain"] == powertrain) & (rows["year"] == year),
                "consumption",
            ].iloc[0]

        # 2023 reads REGEN's 2020 (the last year at or before): BEV 16 mpg-e over diesel 8
        assert value(intercity, Powertrain.BatteryElectric, 2023) == pytest.approx(
            value(transit, Powertrain.Diesel, 2023) * 8.0 / 16.0
        )
        # 2030: 40 over 10
        assert value(intercity, Powertrain.BatteryElectric, 2030) == pytest.approx(
            value(transit, Powertrain.Diesel, 2030) * 10.0 / 40.0
        )
        assert value(intercity, Powertrain.Diesel, 2023) == value(
            transit, Powertrain.Diesel, 2023
        )

    def test_missing_trajectory_gives_nothing(self):

        frame = bus_atb_consumption(atb_rows(), regen_rows(), "Advanced", bus_weights())
        assert frame.loc[frame["transport_class"] == TransportClass.SchoolBuses].empty


def road_frames(intensity_2023=2.0, intensity_2022=4.0):
    load = pd.DataFrame(
        [
            (ON, TRANSIT, 2022, 10.0),
            (ON, TRANSIT, 2023, 12.0),
            (ON, MOTO, 2022, 1.0),
            (ON, MOTO, 2023, 1.0),
        ],
        columns=["region", "transport_class", "year", "load"],
    )
    intensity = pd.DataFrame(
        [
            (ON, TRANSIT, 2022, intensity_2022),
            (ON, TRANSIT, 2023, intensity_2023),
            (ON, MOTO, 2022, 1.5),
            (ON, MOTO, 2023, 1.0),
        ],
        columns=["region", "transport_class", "year", "value"],
    )
    consumption = pd.DataFrame(
        [
            (TRANSIT, Powertrain.Diesel, 2023, 12.0),
            (TRANSIT, Powertrain.Diesel, 2030, 10.0),
        ],
        columns=["transport_class", "powertrain", "year", "consumption"],
    )
    gcam = pd.DataFrame(
        {
            "powertrain": [
                Powertrain.Gasoline,
                Powertrain.Gasoline,
                Powertrain.BatteryElectric,
                Powertrain.BatteryElectric,
            ],
            "year": [2020, 2030, 2020, 2030],
            "value": [2.0, 1.5, 1.0, 0.5],
        }
    )
    return load, intensity, consumption, gcam


def road_keys(*rows):
    return pd.DataFrame(
        [(ON, c, p, v) for c, p, v in rows],
        columns=["region", "transport_class", "powertrain", "vintage"],
    )


def road(keys, existing=(2022,), reference_year=2023, base_year=2023, **kwargs):
    load, intensity, consumption, gcam = road_frames(**kwargs)
    return road_efficiencies(
        keys,
        load,
        intensity,
        consumption,
        gcam,
        list(existing),
        reference_year,
        base_year,
        {2025: 2030},
    )


class TestRoadEfficiencies:
    def test_new_bus_is_the_load_over_the_exact_atb_year(self):
        # 2025 reads 2030: base-year load 12 over ATB 10 MJ/vkm
        result = road(road_keys((TRANSIT, Powertrain.Diesel, 2025)))
        assert result["efficiency"].tolist() == [pytest.approx(1.2)]

    def test_existing_bus_is_indexed_to_the_ceud_history(self):
        # Vintage 2022 holds 2023 only (reference year 2023): the base year, so the
        # ATB value as it is: 12 / 12
        result = road(
            road_keys((TRANSIT, Powertrain.Diesel, 2022)), existing=(2021, 2022)
        )
        assert result["efficiency"].tolist() == [pytest.approx(1.0)]
        # 2022 first: intensity twice as high, load 10/12: consumption 12 × 2 × 10/12
        # = 20 for load 10 → 0.5
        earlier = road(
            road_keys((TRANSIT, Powertrain.Diesel, 2021)), existing=(2021, 2022)
        )
        assert earlier["efficiency"].tolist() == [pytest.approx(0.5)]

    def test_motorcycle_is_the_inverse_of_the_ceud_intensity_indexed_by_gcam(self):
        existing = road(
            road_keys((MOTO, Powertrain.Gasoline, 2022)), existing=(2021, 2022)
        )
        assert existing["efficiency"].tolist() == [pytest.approx(1.0)]
        # 2030: BEV at 2030 (0.5) over gasoline at the base year's 2020 (2.0)
        new = road(road_keys((MOTO, Powertrain.BatteryElectric, 2025)))
        assert new["efficiency"].tolist() == [pytest.approx(1 / (1.0 * 0.5 / 2.0))]

    def test_other_classes_are_left_out(self):
        keys = road_keys(
            (TransportClass.Cars, Powertrain.Gasoline, 2025),
            (TRANSIT, Powertrain.Diesel, 2025),
        )
        assert road(keys)["powertrain"].tolist() == [Powertrain.Diesel]

    def test_missing_atb_year_is_an_error(self):
        keys = road_keys((TRANSIT, Powertrain.Diesel, 2030))  # reads 2035
        load, intensity, consumption, gcam = road_frames()
        with pytest.raises(ValueError, match="ATB year 2035"):
            road_efficiencies(
                keys,
                load,
                intensity,
                consumption,
                gcam,
                [2022],
                2023,
                2023,
                {2030: 2035},
            )
