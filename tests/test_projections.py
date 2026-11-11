import tomllib
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from canoe.common import CANOEProvince
from canoe.common.projections import (
    CSVSeriesSource,
    DemandProjectionPoint,
    check_series_table,
    growth_by_period,
    read_series_table,
)
from canoe.initializer import CANOEBaseConfig

ON, QC, NS = CANOEProvince.ONTARIO, CANOEProvince.QUEBEC, CANOEProvince.NOVA_SCOTIA
END = DemandProjectionPoint.PeriodEnd


def _csv(tmp_path: Path, rows: str, header: str = "region,year,value") -> Path:
    path = tmp_path / "series.csv"
    path.write_text(f"{header}\n{rows}\n")
    return path


class TestSeriesFile:
    @pytest.mark.parametrize("national", ["", "Canada", "CA", "canada"])
    def test_national_rows(self, tmp_path: Path, national: str):
        table = read_series_table(_csv(tmp_path, f"{national},2022,100"))
        assert list(table["region"]) == [None]

    def test_provinces_in_any_format(self, tmp_path: Path):
        table = read_series_table(
            _csv(tmp_path, "ON,2022,10\nQuebec,2022,8\nnova scotia,2022,1")
        )
        assert list(table["region"]) == [ON, QC, NS]
        assert list(table["source"]) == ["series.csv"] * 3

    def test_lists_every_row_that_cannot_be_read(self, tmp_path: Path):
        path = _csv(tmp_path, "Atlantis,2022,1\nON,2022.5,1\nON,2023,0\nON,2024,")
        with pytest.raises(ValueError) as error:
            read_series_table(path)
        message = str(error.value)
        assert "line 2: Unknown province 'Atlantis'" in message
        assert "line 3: year '2022.5'" in message
        assert "line 4: value '0' is not positive" in message
        assert "line 5: empty value" in message

    def test_rejects_missing_and_unknown_columns(self, tmp_path: Path):
        path = _csv(tmp_path, "ON,2022,1", header="province,year,gdp")
        with pytest.raises(ValueError, match="missing columns .*'region'.*unknown"):
            read_series_table(path)

    def test_rejects_years_given_twice(self, tmp_path: Path):
        table = read_series_table(_csv(tmp_path, "ON,2022,1\nOntario,2022,2"))
        with pytest.raises(ValueError, match="years given twice"):
            check_series_table(table, "file")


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

    def test_province_without_series(self):
        table = _table([(QC, 2022, 4.0), (QC, 2030, 5.0)])
        with pytest.raises(ValueError, match="No series for ON nor national rows"):
            growth_by_period(table, [ON], 2022, [2025], 5, END)

    def test_index_year_must_be_in_the_series(self):
        table = _table([(None, 2023, 10.0), (None, 2030, 12.0)])
        with pytest.raises(ValueError, match="no value in 2022, the year of the base"):
            growth_by_period(table, [ON], 2022, [2025], 5, END)


@pytest.fixture
def base_raw() -> dict[str, Any]:
    path = Path(__file__).parents[1] / "configuration" / "full-pipeline.toml"
    with path.open("rb") as f:
        return tomllib.load(f)["compiler"]["base"]


class TestBaseConfig:
    def test_csv_sources(self, base_raw: dict[str, Any]):
        config = CANOEBaseConfig.model_validate(
            {
                **base_raw,
                "gdp": {"source": "csv", "path": "gdp.csv"},
                "population": {"source": "csv", "path": "population.csv"},
            }
        )
        assert config.gdp == CSVSeriesSource(path=Path("gdp.csv"))
        assert config.population == CSVSeriesSource(path=Path("population.csv"))

    def test_population_has_no_cer_source(self, base_raw: dict[str, Any]):
        with pytest.raises(ValidationError, match="population"):
            CANOEBaseConfig.model_validate(
                {**base_raw, "population": {"source": "cer"}}
            )

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("gdp_scenario", 'gdp = { source = "cer", scenario = "Global Net-zero" }'),
            ("gdp_projection_point", "renamed demand_projection_point"),
        ],
    )
    def test_rejects_removed_fields(
        self, base_raw: dict[str, Any], field: str, message: str
    ):
        value = "Global Net-zero" if field == "gdp_scenario" else "period_end"
        with pytest.raises(ValidationError, match=message):
            CANOEBaseConfig.model_validate({**base_raw, field: value})
