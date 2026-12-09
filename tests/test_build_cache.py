import sqlite3
from pathlib import Path

from canoe import pipeline
from canoe.build_cache import BuildCacheConfig, restore, stage_keys, store
from canoe.common import (
    CANOEFuel,
    CANOEFuelImport,
    CANOEModuleOutput,
    CANOEProvince,
    CANOESector,
)
from canoe.pipeline import compiler_stages, load_pipeline_config


def _pipeline(folder: Path, gdp: str = "") -> Path:
    """A pipeline TOML in `folder` with no modules, writing `folder/canoe.sqlite`."""
    path = folder / "pipeline.toml"
    path.write_text(
        f"""
[compiler.base]
db_output_dir = "canoe.sqlite"
data_version = "003"
existing_periods = [2020]
future_periods = [2025, 2030]
period_step = 5
provinces = ["ON"]
{gdp}

[compiler.base.data_cache_config]
cache_dir = "lake"
cache_date = "2026-08-10"
"""
    )
    return path


def _compiler(path: Path) -> pipeline.CANOECompilerConfig:
    compiler = load_pipeline_config(path).compiler
    assert compiler is not None
    return compiler


def _keys(path: Path) -> list[str]:
    return stage_keys(compiler_stages(_compiler(path)), "4.0.0")


def test_keys_change_with_the_base_config_and_the_version(tmp_path: Path):
    path = _pipeline(tmp_path)
    before = _keys(path)
    path.write_text(path.read_text().replace("2030", "2035"))
    assert _keys(path) != before
    stages = compiler_stages(_compiler(path))
    assert stage_keys(stages, "4.0.1") != stage_keys(stages, "4.0.0")


def test_keys_follow_the_content_of_the_files_a_config_names(tmp_path: Path):
    series = tmp_path / "gdp.csv"
    series.write_text("region,year,value\nCA,2025,1\n")
    path = _pipeline(tmp_path, gdp='gdp = { source = "csv", path = "gdp.csv" }')
    before = _keys(path)
    assert _keys(path) == before
    series.write_text("region,year,value\nCA,2025,2\n")
    assert _keys(path) != before


def test_store_then_restore_gives_back_the_database_and_the_outputs(tmp_path: Path):
    outputs = [
        CANOEModuleOutput(
            fuel_imports=[
                CANOEFuelImport(
                    sector=CANOESector.Commercial,
                    fuel=CANOEFuel.Electricity,
                    provinces=(CANOEProvince.ONTARIO,),
                )
            ]
        )
    ]
    source = tmp_path / "source.sqlite"
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
    conn.close()
    cache = BuildCacheConfig(dir=tmp_path / "cache", snapshot_after=["base"])
    store(cache, "k1", "base", "4.0.0", source, outputs)
    target = tmp_path / "out" / "canoe.sqlite"
    restored = restore(cache, "k1", target)
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT x FROM t").fetchall() == [(1,)]
    conn.close()
    assert restored[0].fuel_imports == outputs[0].fuel_imports
    assert not list((tmp_path / "cache").glob("*.building"))
