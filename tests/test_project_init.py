"""
`canoe init`: the template renders into a project whose configuration validates.
"""

from pathlib import Path

import pytest

from canoe.pipeline import load_pipeline_config
from canoe.project_init import create_project, template_dir

CONFIGURATION = Path(__file__).parents[1] / "configuration"


def test_default_project_validates(tmp_path: Path):
    project = tmp_path / "my-study"
    pipeline = create_project(project, cache_dir=None, defaults=True)
    assert pipeline == project / "config" / "all-high" / "full-pipeline.toml"

    config = load_pipeline_config(pipeline)
    assert config.compiler is not None
    assert set(config.compiler.sectors) == {
        "agriculture",
        "commercial",
        "industry",
        "residential",
    }
    assert config.compiler.electricity is not None
    assert config.compiler.fuel is not None
    assert len(config.compiler.base.provinces) == 10
    # Everything the pipeline writes or reads stays in the project
    assert config.compiler.base.data_cache_config.cache_dir == project / ".cache"
    assert config.working_directory == project / "canoe-pwd" / "all-high"
    assert config.db_path == project / "canoe-pwd" / "all-high" / "canoe.sqlite"
    assert config.temoa_config is not None
    assert config.temoa_config.output_path == project / "temoa-outputs" / "all-high"


@pytest.mark.parametrize(
    "sector", ["agriculture", "commercial", "industry", "residential", "electricity"]
)
def test_sector_tomls_are_the_repository_defaults(sector: str):
    # The template's copies must follow configuration/*-default.toml
    scenario = next((template_dir() / "template" / "config").iterdir())
    template = scenario / "sectors" / f"{sector}.toml"
    default = CONFIGURATION / f"{sector}-default.toml"
    assert template.read_text() == default.read_text()
