import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from canoe.common import CANOEFuel, CANOEFuelImport, CANOEProvince, CANOESector
from canoe.ghost.config import CANOEGhostConfig
from canoe.initializer import CANOEBaseConfig
from canoe.initializer import run as run_initializer
from canoe.pipeline import CANOECompilerConfig
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"


def _raw_base() -> dict[str, Any]:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return tomllib.load(f)["compiler"]["base"]


@pytest.fixture
def base() -> CANOEBaseConfig:
    return CANOEBaseConfig.model_validate(_raw_base())


def _ghost(**overrides: Any) -> dict[str, Any]:
    return {
        "module_name": "ghost",
        "sector": "TRP",
        "fuels": ["ELC", "GSL"],
    } | overrides


def _config(base: CANOEBaseConfig, **overrides: Any) -> CANOEGhostConfig:
    return resolve_sector_config(_ghost(**overrides), base)


class TestConfig:
    def test_resolves_inline_table_with_inherited_fields(self, base: CANOEBaseConfig):
        config = _config(base)
        assert isinstance(config, CANOEGhostConfig)
        assert config.get_sector() == CANOESector.Transportation
        assert config.fuels == [CANOEFuel.Electricity, CANOEFuel.Gasoline]
        assert config.provinces == base.provinces
        assert config.get_dataset_code() == f"TRPHR{base.data_version}"

    def test_provinces_can_be_restricted(self, base: CANOEBaseConfig):
        config = _config(base, provinces=["ON", "QC"])
        assert config.provinces == [CANOEProvince.ONTARIO, CANOEProvince.QUEBEC]

    def test_dataset_code_description_is_configurable(self, base: CANOEBaseConfig):
        config = _config(base, dataset_code_description="GH")
        assert config.get_dataset_code() == f"TRPGH{base.data_version}"

    def test_rejects_malformed_dataset_code_description(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="uppercase letters"):
            _config(base, dataset_code_description="gh1")

    @pytest.mark.parametrize("sector", ["ELC", "FUEL"])
    def test_rejects_supply_modules(self, base: CANOEBaseConfig, sector: str):
        with pytest.raises(ValidationError, match="not an end-use sector"):
            _config(base, sector=sector)

    def test_rejects_duplicate_fuels(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="more than once"):
            _config(base, fuels=["ELC", "ELC"])

    def test_rejects_empty_fuels(self, base: CANOEBaseConfig):
        with pytest.raises(ValidationError, match="at least one fuel"):
            _config(base, fuels=[])


class TestOneModulePerSector:
    def test_rejects_two_modules_of_the_same_sector(self):
        with pytest.raises(ValidationError, match="more than one module per sector"):
            CANOECompilerConfig.model_validate(
                {
                    "base": _raw_base(),
                    "sectors": {
                        "agriculture": str(CONFIGURATION / "agriculture-default.toml"),
                        "agriculture_ghost": _ghost(sector="AGR"),
                    },
                }
            )

    def test_accepts_ghosts_of_different_sectors(self):
        config = CANOECompilerConfig.model_validate(
            {
                "base": _raw_base(),
                "sectors": {
                    "agriculture": str(CONFIGURATION / "agriculture-default.toml"),
                    "transportation": _ghost(),
                },
            }
        )
        assert [s.get_sector() for s in config.sectors.values()] == [
            CANOESector.Agriculture,
            CANOESector.Transportation,
        ]


class TestBuild:
    def test_registers_commodities_and_declares_imports(
        self, base: CANOEBaseConfig, tmp_path: Path
    ):
        db_path = tmp_path / "canoe.sqlite"
        run_initializer(base.model_copy(update={"db_output_dir": db_path}))
        config = _config(base, database_file=db_path, provinces=["QC", "ON"])

        output = config.run()

        provinces = (CANOEProvince.ONTARIO, CANOEProvince.QUEBEC)
        assert output.fuel_imports == [
            CANOEFuelImport(
                CANOESector.Transportation, CANOEFuel.Electricity, provinces
            ),
            CANOEFuelImport(CANOESector.Transportation, CANOEFuel.Gasoline, provinces),
        ]
        with sqlite3.connect(db_path) as db_conn:
            rows = db_conn.execute(
                "SELECT name, flag, units, data_id FROM commodity ORDER BY name"
            ).fetchall()
        code = config.get_dataset_code()
        assert rows == [("T_elc", "p", "PJ", code), ("T_gsl", "a", "PJ", code)]
