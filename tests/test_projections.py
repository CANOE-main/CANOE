import pandas as pd
import pytest

from canoe.common import CANOEProvince
from canoe.common.projections import DemandProjectionPoint, growth_by_period

ON, QC = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC
END = DemandProjectionPoint.PeriodEnd


def _table(rows: list[tuple[CANOEProvince | None, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "region": r,
                "year": y,
                "value": v,
                "source": "national" if r is None else r.short(),
            }
            for r, y, v in rows
        ],
        columns=["region", "year", "value", "source"],
    )


class TestGrowth:
    def test_national_series_for_every_province(self):
        # Period end: period 2025 reads 2030, 2030 reads 2035
        table = _table([(None, 2022, 10.0), (None, 2030, 12.0), (None, 2035, 15.0)])
        growth = growth_by_period(table, [ON, QC], 2022, [2025, 2030], 5, END)
        assert list(growth["growth"]) == [1.2, 1.5, 1.2, 1.5]
        assert set(growth["source"]) == {"national"}

    def test_province_rows_override_national_ones(self):
        table = _table(
            [(None, 2022, 10.0), (None, 2030, 12.0), (QC, 2022, 4.0), (QC, 2030, 5.0)]
        )
        growth = growth_by_period(table, [ON, QC], 2022, [2025], 5, END)
        assert list(zip(growth["region"], growth["growth"], growth["source"])) == [
            (ON, 1.2, "national"),
            (QC, 1.25, "QC"),
        ]

    def test_never_mixes_a_province_with_national_years(self):
        # Quebec lacks 2030: it is an error, not a fallback to the national 2030
        table = _table([(None, 2022, 10.0), (None, 2030, 12.0), (QC, 2022, 4.0)])
        with pytest.raises(ValueError, match="QC \\(own series\\): no value in 2030"):
            growth_by_period(table, [QC], 2022, [2025], 5, END)
