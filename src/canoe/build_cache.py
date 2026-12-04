"""
Build cache: snapshots of the database partway through the compiler, so a run whose
configuration has not changed does not compute again the stages it already did.

The compiler is a chain of stages (see `canoe.pipeline.compiler_stages`): each one
adds to the database and may declare things (`CANOEModuleOutput`) for the stages
after it. The key of a stage hashes the key of the stage before it, its own name and
its configuration, so it names everything the database depends on at that point. A
run restores the deepest stage that has a snapshot and computes the stages after it.

What a key stands for:

- the version of `canoe`, which identifies the code and the data shipped with it;
- the data lake snapshot (`cache_date` in the base config);
- the configuration of every stage up to this one, in order (the order the sectors
  write in is part of the database), and the content of the files it names;
- not where things are written (the database and data lake folders).

A snapshot is a folder `<dir>/<key>/` with `db.sqlite` (the database after the
stage), `outputs.json` (the declarations of the stages so far) and `meta.json`.
"""

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from canoe.common import CANOEModuleOutput

from .common.config_paths import ConfigPath


class BuildCacheConfig(BaseModel):
    """
    Where and when the compiler keeps snapshots of the database,
    `[compiler.base.build_cache]` in the pipeline TOML. Without the section the
    compiler builds everything on every run.
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    dir: ConfigPath = Path(".build-cache")
    """Folder of the snapshots, `<dir>/<key>/`."""

    snapshot_after: list[str] = []
    """Stages after which to store a snapshot: `base`, the keys of `[compiler.sectors]`,
    `electricity` and `fuel`. Snapshots are only taken, and only restored, for the
    stages listed here."""

    rebuild_from: str | None = None
    """Stage to build again together with all the ones after it: the snapshots of
    these stages are ignored (and replaced by new ones if listed in `snapshot_after`)."""


def _content(value: Any) -> Any:
    """
    `value` (a config, or something in one) as JSON values that say what it means for
    the database: the file a `Path` names by its content, and not the places the
    run writes to or reads the data lake from.
    """
    if isinstance(value, BaseModel):
        # Locations: where the database goes (`db_output_dir`, and `database_file`
        # in the modules) and the data lake folder; the lake snapshot is `cache_date`
        skipped = ("db_output_dir", "database_file", "cache_dir", "force_sync")
        return {
            name: _content(getattr(value, name))
            for name in type(value).model_fields
            if name not in skipped and name != "build_cache"
        }
    if isinstance(value, Path):
        if value.is_file():
            return {"sha256": hashlib.sha256(value.read_bytes()).hexdigest()}
        return str(value)
    if isinstance(value, Enum):
        return _content(value.value)
    if isinstance(value, dict):
        return {str(k): _content(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_content(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _digest(content: dict[str, Any]) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def stage_keys(stages: list[tuple[str, BaseModel]], canoe_version: str) -> list[str]:
    """
    The key of each stage, in order: a hash of the version of canoe, the stage name
    and config, and the key of the stage before. `stages` are `(name, config)` pairs
    in run order, the first one with the base config (which holds the data lake
    snapshot).
    """
    keys: list[str] = []
    previous = _digest({"canoe_version": canoe_version})
    for name, config in stages:
        previous = _digest(
            {"previous": previous, "stage": name, "config": _content(config)}
        )
        keys.append(previous)
    return keys


def find_deepest_hit(
    cache: BuildCacheConfig, stage_names: list[str], keys: list[str]
) -> int | None:
    """
    Index of the last stage that has a snapshot to restore, or None. Only stages in
    `snapshot_after` and before `rebuild_from` count.
    """
    stop = len(stage_names)
    if cache.rebuild_from is not None:
        stop = stage_names.index(cache.rebuild_from)
    hits = [
        i
        for i in range(stop)
        if stage_names[i] in cache.snapshot_after
        and (cache.dir / keys[i] / "db.sqlite").is_file()
        and (cache.dir / keys[i] / "outputs.json").is_file()
    ]
    return hits[-1] if hits else None


def restore(
    cache: BuildCacheConfig, key: str, db_path: Path
) -> list[CANOEModuleOutput]:
    """
    Put the snapshot `key` at `db_path` in place of whatever database is there, and
    return the declarations of the stages it covers.
    """
    entry = cache.dir / key
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    shutil.copyfile(entry / "db.sqlite", db_path)
    outputs = json.loads((entry / "outputs.json").read_text())
    return [CANOEModuleOutput.from_json_dict(item) for item in outputs]


def store(
    cache: BuildCacheConfig,
    key: str,
    stage_name: str,
    canoe_version: str,
    db_path: Path,
    module_outputs: list[CANOEModuleOutput],
) -> None:
    """
    Snapshot the database at `db_path` and the declarations so far under `key`,
    replacing a snapshot already there. The snapshot is built beside its place and
    renamed into it, so an interrupted run does not leave half a snapshot.
    """
    entry = cache.dir / key
    building = cache.dir / f"{key}.building"
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)

    # The backup API copies a consistent database whatever the journal holds
    with (
        closing(sqlite3.connect(db_path)) as source,
        closing(sqlite3.connect(building / "db.sqlite")) as target,
    ):
        source.backup(target)
    (building / "outputs.json").write_text(
        json.dumps([output.to_json_dict() for output in module_outputs])
    )
    (building / "meta.json").write_text(
        json.dumps(
            {
                "stage": stage_name,
                "canoe_version": canoe_version,
                "created": datetime.now(UTC).isoformat(),
            }
        )
    )

    shutil.rmtree(entry, ignore_errors=True)
    building.rename(entry)
