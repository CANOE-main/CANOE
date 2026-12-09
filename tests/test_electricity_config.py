import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from canoe.electricity.catalogue import (
    CCSRetrofit,
    GenerationTechnology,
    StorageTechnology,
)
from canoe.electricity.config import CANOEElectricityConfig
from canoe.initializer import CANOEBaseConfig
from canoe.pipeline import CANOECompilerConfig

CONFIGURATION = Path(__file__).parents[1] / "configuration"
PIPELINE_CONFIG = CONFIGURATION / "full-pipeline.toml"
ELECTRICITY_CONFIG = CONFIGURATION / "electricity-default.toml"


@pytest.fixture
def compiler_raw() -> dict[str, Any]:
    with PIPELINE_CONFIG.open("rb") as f:
        return tomllib.load(f)["compiler"]


@pytest.fixture
def base(compiler_raw: dict[str, Any]) -> CANOEBaseConfig:
    return CANOEBaseConfig.model_validate(
        compiler_raw["base"], context={"config_dir": CONFIGURATION}
    )


@pytest.fixture
def electricity_raw() -> dict[str, Any]:
    with ELECTRICITY_CONFIG.open("rb") as f:
        return tomllib.load(f)


def _config(
    electricity_raw: dict[str, Any], base: CANOEBaseConfig, **overrides: Any
) -> CANOEElectricityConfig:
    return CANOEElectricityConfig.model_validate(
        {**electricity_raw, **overrides}, context={"base": base}
    )


def test_resolves_toml_path_with_inherited_fields(
    compiler_raw: dict[str, Any], base: CANOEBaseConfig
):
    # The pipeline TOML gives the path relative to its own folder
    compiler = CANOECompilerConfig.model_validate(
        {**compiler_raw, "sectors": {}}, context={"config_dir": CONFIGURATION}
    )
    assert compiler.electricity is not None
    assert compiler.electricity.data_version == base.data_version
    assert compiler.electricity.provinces == base.provinces
    assert compiler.electricity.future_periods == base.future_periods
    assert compiler.electricity.database_file == base.db_output_dir
    assert compiler.electricity.model_currency_year == base.model_currency_year


def test_retrofit_needs_its_generator(
    electricity_raw: dict[str, Any], base: CANOEBaseConfig
):
    # Without existing generators, a natural gas retrofit needs new ng_cc
    generation: dict[str, Any] = {
        "skip_existing": True,
        "new_technologies": ["ng_ct"],
        "ccs_retrofits": ["ng_ccs_retrofit_90"],
    }
    with pytest.raises(ValidationError, match="ng_ccs_retrofit_90"):
        _config(electricity_raw, base, generation=generation)

    generation["new_technologies"] = ["ng_cc"]
    config = _config(electricity_raw, base, generation=generation)
    assert config.generation.ccs_retrofits == [CCSRetrofit.NaturalGasCC90]


@pytest.mark.parametrize("enum", [GenerationTechnology, StorageTechnology, CCSRetrofit])
def test_technology_codes_are_unique(
    enum: type[GenerationTechnology] | type[StorageTechnology] | type[CCSRetrofit],
):
    codes = [member.get_tech_code() for member in enum]
    assert len(set(codes)) == len(codes)


def test_every_member_has_its_attributes():
    # The lookup tables of the methods cover every member
    for technology in GenerationTechnology:
        technology.get_input_fuel()
        technology.get_grid_level()
    for storage in StorageTechnology:
        assert storage.get_duration_hours() > 0
    for retrofit in CCSRetrofit:
        assert retrofit.get_generator().get_input_fuel() is not None
