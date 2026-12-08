import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.common.projections import DemandProjectionPoint
from canoe.transportation import loaders
from canoe.transportation.demand import projection_years
from canoe.transportation.efficiencies import offroad_efficiencies
from canoe.transportation.technology_catalog import (
    Powertrain,
    TransportClass,
    TransportDemand,
)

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
