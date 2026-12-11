import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import pytest

from canoe.common import CANOEFuel, CANOEFuelImport, CANOEProvince, CANOESector
from canoe.ghost.config import CANOEGhostConfig
from canoe.initializer import CANOEBaseConfig
from canoe.initializer import run as run_initializer
from canoe.sector_config import resolve_sector_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"


@pytest.fixture
def base() -> CANOEBaseConfig:
    with (CONFIGURATION / "full-pipeline.toml").open("rb") as f:
        return CANOEBaseConfig.model_validate(tomllib.load(f)["compiler"]["base"])


def _config(base: CANOEBaseConfig, **overrides: Any) -> CANOEGhostConfig:
    raw = {"module_name": "ghost", "sector": "TRP", "fuels": ["ELC", "GSL"]}
    return resolve_sector_config(raw | overrides, base)


def test_resolves_inline_table_with_inherited_fields(base: CANOEBaseConfig):
    config = _config(base)
    assert isinstance(config, CANOEGhostConfig)
    assert config.get_sector() == CANOESector.Transportation
    assert config.fuels == [CANOEFuel.Electricity, CANOEFuel.Gasoline]
    assert config.provinces == base.provinces
    assert config.get_dataset_code() == f"TRPHR{base.data_version}"


def test_registers_commodities_and_declares_imports(
    base: CANOEBaseConfig, tmp_path: Path
):
    db_path = tmp_path / "canoe.sqlite"
    run_initializer(base.model_copy(update={"db_output_dir": db_path}))
    config = _config(base, database_file=db_path, provinces=["QC", "ON"])

    output = config.run()

    provinces = (CANOEProvince.ONTARIO, CANOEProvince.QUEBEC)
    assert output.fuel_imports == [
        CANOEFuelImport(CANOESector.Transportation, CANOEFuel.Electricity, provinces),
        CANOEFuelImport(CANOESector.Transportation, CANOEFuel.Gasoline, provinces),
    ]
    with sqlite3.connect(db_path) as db_conn:
        rows = db_conn.execute(
            "SELECT name, flag, units, data_id FROM commodity ORDER BY name"
        ).fetchall()
    code = config.get_dataset_code()
    assert rows == [("T_elc", "p", "PJ", code), ("T_gsl", "a", "PJ", code)]
