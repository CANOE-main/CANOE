import tomllib
from pathlib import Path

from canoe.common.periods import ProjectionPoint
from canoe.initializer import CANOEBaseConfig
from canoe.pipeline import CANOECompilerConfig

CONFIGURATION = Path(__file__).parents[1] / "configuration"
PIPELINE_CONFIG = CONFIGURATION / "full-pipeline.toml"
# Validation context of a TOML read from `configuration/`: its relative paths are
# relative to that folder
FROM_CONFIGURATION = {"config_dir": CONFIGURATION}


def test_resolves_inline_table_with_inherited_fields():
    with PIPELINE_CONFIG.open("rb") as f:
        compiler_raw = tomllib.load(f)["compiler"]
    base = CANOEBaseConfig.model_validate(
        compiler_raw["base"], context=FROM_CONFIGURATION
    )
    compiler = CANOECompilerConfig.model_validate(
        {**compiler_raw, "sectors": {}}, context=FROM_CONFIGURATION
    )
    assert compiler.fuel is not None
    assert compiler.fuel.data_version == base.data_version
    assert compiler.fuel.provinces == base.provinces
    assert compiler.fuel.future_periods == base.future_periods
    assert compiler.fuel.database_file == base.db_output_dir
    assert compiler.fuel.price_projection_point == ProjectionPoint.PeriodEnd
    assert compiler.fuel.model_currency_year == base.model_currency_year
