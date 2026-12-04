import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from canoe import pipeline
from canoe.build_cache import (
    BuildCacheConfig,
    find_deepest_hit,
    restore,
    stage_keys,
    store,
)
from canoe.common import (
    CANOEEmission,
    CANOEEmissionDeclaration,
    CANOEFuel,
    CANOEFuelImport,
    CANOEModuleOutput,
    CANOEProvince,
    CANOESector,
)
from canoe.pipeline import compiler_stages, load_pipeline_config, run_compiler


def _pipeline(folder: Path, build_cache: str = "", gdp: str = "") -> Path:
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
{build_cache}
"""
    )
    return path


def _compiler(path: Path) -> pipeline.CANOECompilerConfig:
    compiler = load_pipeline_config(path).compiler
    assert compiler is not None
    return compiler


def _keys(path: Path) -> list[str]:
    return stage_keys(compiler_stages(_compiler(path)), "4.0.0")


def test_module_output_round_trips_through_json():
    output = CANOEModuleOutput(
        fuel_imports=[
            CANOEFuelImport(
                sector=CANOESector.Industry,
                fuel=CANOEFuel.NaturalGas,
                provinces=(CANOEProvince.ONTARIO, CANOEProvince.QUEBEC),
            )
        ],
        emissions=[
            CANOEEmissionDeclaration(
                sector=CANOESector.Industry, emission=CANOEEmission.CH4
            )
        ],
    )
    again = CANOEModuleOutput.from_json_dict(output.to_json_dict())
    assert again.fuel_imports == output.fuel_imports
    assert again.emissions == output.emissions


def test_keys_ignore_where_things_are_written(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _pipeline(tmp_path / "a")
    second = _pipeline(tmp_path / "b")
    second.write_text(
        second.read_text()
        .replace("canoe.sqlite", "elsewhere/other.sqlite")
        .replace("lake", "another-lake")
    )
    assert _keys(first) == _keys(second)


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


def test_unknown_stage_names_are_rejected(tmp_path: Path):
    path = _pipeline(
        tmp_path,
        '[compiler.base.build_cache]\nsnapshot_after = ["residential"]\n',
    )
    with pytest.raises(ValidationError, match="stages that do not run"):
        load_pipeline_config(path)


def _outputs() -> list[CANOEModuleOutput]:
    return [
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


def _database(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
    conn.close()
    return path


def test_store_then_restore_gives_back_the_database_and_the_outputs(tmp_path: Path):
    cache = BuildCacheConfig(dir=tmp_path / "cache", snapshot_after=["base"])
    source = _database(tmp_path / "source.sqlite")
    store(cache, "k1", "base", "4.0.0", source, _outputs())
    target = tmp_path / "out" / "canoe.sqlite"
    outputs = restore(cache, "k1", target)
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT x FROM t").fetchall() == [(1,)]
    conn.close()
    assert outputs[0].fuel_imports == _outputs()[0].fuel_imports
    assert not list((tmp_path / "cache").glob("*.building"))


def test_only_listed_stages_before_rebuild_from_are_hits(tmp_path: Path):
    names = ["base", "commercial", "fuel"]
    keys = ["k0", "k1", "k2"]
    source = _database(tmp_path / "source.sqlite")
    cache = BuildCacheConfig(
        dir=tmp_path / "cache", snapshot_after=["base", "commercial"]
    )
    assert find_deepest_hit(cache, names, keys) is None
    for key, name in zip(keys, names, strict=True):
        store(cache, key, name, "4.0.0", source, [])
    assert find_deepest_hit(cache, names, keys) == 1
    only_base = cache.model_copy(update={"snapshot_after": ["base"]})
    assert find_deepest_hit(only_base, names, keys) == 0
    rebuilding = cache.model_copy(update={"rebuild_from": "commercial"})
    assert find_deepest_hit(rebuilding, names, keys) == 0


def test_compiler_restores_the_snapshot_instead_of_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(pipeline, "missing_from_cache", lambda _: None)
    path = _pipeline(
        tmp_path,
        '[compiler.base.build_cache]\ndir = "snapshots"\nsnapshot_after = ["base"]\n',
    )
    run_compiler(_compiler(path))
    database = tmp_path / "canoe.sqlite"
    assert database.is_file()
    assert any((tmp_path / "snapshots").iterdir())
    with sqlite3.connect(database) as conn:
        built = conn.execute("SELECT count(*) FROM time_period").fetchone()
    conn.close()

    # The second run must not build the base again
    database.unlink()
    monkeypatch.setattr(
        pipeline, "run_initializer", lambda _: pytest.fail("built the base again")
    )
    run_compiler(_compiler(path))
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT count(*) FROM time_period").fetchone() == built
    conn.close()
