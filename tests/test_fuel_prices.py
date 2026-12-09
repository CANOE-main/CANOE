from pathlib import Path

import pandas as pd
import pytest

from canoe.common import CANOEFuel, CANOEFuelImport, CANOEProvince, CANOESector
from canoe.fuel.price_sources import (
    PriceFallback,
    combine_price_sources,
    convert_to_model_units,
    price_conversion_factor,
    read_price_table,
)
from canoe.fuel.prices import (
    delivered_prices_by_period,
    split_import_and_distribution,
)

ON, NS = CANOEProvince.ONTARIO, CANOEProvince.NOVA_SCOTIA
NG = CANOEFuel.NaturalGas


EXCHANGE = pd.DataFrame({"CAD": [1.0, 1.0], "USD": [1.25, 1.2]}, index=[2020, 2024])
INFLATION = pd.DataFrame({"gdp_deflator": [1.0, 0.9]}, index=[2020, 2024])


class TestPriceConversion:
    def test_converts_mmbtu_to_gj_and_usd_to_model_cad(self):
        factor = price_conversion_factor(
            "USD", 2024, "$/MMBtu", 2020, EXCHANGE, INFLATION, False
        )
        assert factor == pytest.approx(1.2 * 0.9 / 1.055056)

    def test_converts_each_row_from_its_own_currency(self, tmp_path: Path):
        path = tmp_path / "prices.csv"
        path.write_text(
            "region,sector,fuel,year,price,currency,currency_year,units\n"
            + "ON,COM,NG,2030,1.0,USD,2024,$/MMBtu\nON,IND,NG,2030,1.0,CAD,2020,$/GJ\n"
        )
        converted = convert_to_model_units(
            read_price_table(path), 2020, EXCHANGE, INFLATION, False
        )
        assert list(converted["price"]) == [
            pytest.approx(1.2 * 0.9 / 1.055056),
            pytest.approx(1.0),
        ]
        assert set(converted["units"]) == {"$/GJ"}


def _priced(
    rows: list[tuple[CANOEProvince, CANOESector, int, float]], source: str
) -> pd.DataFrame:
    """Prices in the model units, as given to `canoe.fuel.prices`."""
    return pd.DataFrame(
        [
            {
                "region": r,
                "sector": s,
                "fuel": NG,
                "year": y,
                "price": p,
                "currency": "CAD",
                "currency_year": 2020,
                "units": "$/GJ",
                "source": source,
            }
            for r, s, y, p in rows
        ]
    )


def test_per_series_fallback_fills_the_gaps():
    regional = _priced([(ON, CANOESector.Commercial, 2030, 9.0)], "regional")
    national = _priced(
        [
            (ON, CANOESector.Commercial, 2030, 8.0),
            (ON, CANOESector.Electricity, 2030, 3.0),
            (NS, CANOESector.Commercial, 2030, 8.0),
        ],
        "national",
    )
    combined = combine_price_sources([regional, national], PriceFallback.PerSeries)
    assert list(zip(combined["region"], combined["sector"], combined["price"])) == [
        (ON, CANOESector.Commercial, 9.0),
        (ON, CANOESector.Electricity, 3.0),
        (NS, CANOESector.Commercial, 8.0),
    ]


def test_import_is_the_cheapest_entry_of_the_region_even_if_it_does_not_run():
    prices = _priced(
        [
            (ON, CANOESector.Electricity, 2030, 3.0),
            (ON, CANOESector.Commercial, 2030, 9.0),
            (ON, CANOESector.Agriculture, 2030, 2.0),
            (NS, CANOESector.Electricity, 2030, 5.0),
            (NS, CANOESector.Commercial, 2030, 9.0),
        ],
        "src",
    )
    imports, distribution = split_import_and_distribution(
        delivered_prices_by_period(prices, [NG], {2025: 2030}),
        [
            CANOEFuelImport(CANOESector.Commercial, NG, (ON, NS)),
            CANOEFuelImport(CANOESector.Agriculture, NG, (ON,)),
        ],
        "",
    )
    # Ontario: agriculture (2.0); Nova Scotia: electric power (5.0)
    assert list(zip(imports["region"], imports["cost"])) == [(NS, 5.0), (ON, 2.0)]
    assert "agriculture" in imports["notes"].iloc[1]
    assert list(
        zip(distribution["sector"], distribution["region"], distribution["cost"])
    ) == [
        (CANOESector.Commercial, ON, 7.0),
        (CANOESector.Commercial, NS, 4.0),
        (CANOESector.Agriculture, ON, 0.0),
    ]
