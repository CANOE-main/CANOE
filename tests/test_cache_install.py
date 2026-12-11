import zipfile
from pathlib import Path

from canoe.common.cache_connector.install import extract_new_files


def test_never_overwrites_a_file(tmp_path: Path):
    cache = tmp_path / "cache"
    existing = cache / "silver/2026-08-10/a.parquet"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"old")
    archive = tmp_path / "silver.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("silver/2026-08-10/a.parquet", b"new")
        zip_file.writestr("silver/2026-09-01/a.parquet", b"newer snapshot")
    extracted = extract_new_files(archive, cache)
    assert (extracted.added, extracted.kept) == (1, 1)
    assert existing.read_bytes() == b"old"
    assert (cache / "silver/2026-09-01/a.parquet").read_bytes() == b"newer snapshot"
