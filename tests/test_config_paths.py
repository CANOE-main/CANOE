"""
Relative paths in configuration TOMLs resolve from the folder of the TOML they are
written in (`canoe.common.config_paths`).
"""

import shutil
from pathlib import Path

import pytest

from canoe.common.projections import CSVSeriesSource
from canoe.pipeline import load_pipeline_config

CONFIGURATION = Path(__file__).parents[1] / "configuration"


def _write_scenario(
    root: Path,
    base_gdp: str = '{ source = "cer", scenario = "Canada Net-zero" }',
) -> Path:
    """
    A scenario folder like the ones of `canoe init`: `<root>/config/scenario/` with
    the pipeline TOML and the module TOMLs in `sectors/`. Returns the pipeline TOML.
    """
    scenario = root / "config" / "scenario"
    sectors = scenario / "sectors"
    sectors.mkdir(parents=True)
    shutil.copy(CONFIGURATION / "commercial-default.toml", sectors / "commercial.toml")
    shutil.copy(
        CONFIGURATION / "electricity-default.toml", sectors / "electricity.toml"
    )
    pipeline = scenario / "full-pipeline.toml"
    pipeline.write_text(
        f"""
[compiler.base]
db_output_dir = "../../canoe-pwd/canoe.sqlite"
data_version = "003"
existing_periods = [2020, 2022, 2024]
future_periods = [2025, 2030]
period_step = 5
provinces = ["ON"]
global_discount_rate = 0.03
gdp = {base_gdp}
population = {{ source = "statcan" }}

[compiler.base.data_cache_config]
cache_dir = "../../.cache"
cache_date = "2026-08-10"

[compiler.sectors]
commercial = "sectors/commercial.toml"

[compiler.electricity]
config_file = "sectors/electricity.toml"

[representative_periods_config]
[representative_periods_config.clustering]
kind = "tsam"
data_dir = "timeseries"
weather_year = 2018
n_periods = 4

[temoa_config]
solver = "appsi_highs"
scenario_mode = "build_only"
output_path = "../../temoa-outputs"
"""
    )
    return pipeline


class TestLoadPipelineConfig:
    def test_inherited_csv_path_is_not_joined_again(self, tmp_path: Path):
        # The sector TOML sits in sectors/, but the path came from the pipeline TOML
        pipeline = _write_scenario(
            tmp_path, base_gdp='{ source = "csv", path = "gdp.csv" }'
        )
        config = load_pipeline_config(pipeline)
        assert config.compiler is not None
        expected = CSVSeriesSource(path=pipeline.parent / "gdp.csv")
        assert config.compiler.base.gdp == expected
        assert config.compiler.sectors["commercial"].gdp == expected  # pyright: ignore[reportAttributeAccessIssue]

    def test_the_folder_it_runs_from_does_not_matter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        pipeline = _write_scenario(tmp_path)
        databases: list[Path] = []
        for cwd, relative in [
            (pipeline.parent, "full-pipeline.toml"),
            (tmp_path, "config/scenario/full-pipeline.toml"),
        ]:
            monkeypatch.chdir(cwd)
            config = load_pipeline_config(Path(relative))
            assert config.compiler is not None
            # Resolved while in `cwd`: relative paths are relative to it
            databases.append(config.compiler.base.db_output_dir.resolve())
        assert databases == [(tmp_path / "canoe-pwd/canoe.sqlite").resolve()] * 2
