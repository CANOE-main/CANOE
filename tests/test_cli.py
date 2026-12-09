from pathlib import Path

from typer.testing import CliRunner

from canoe.cli import app

CONFIGURATION = Path(__file__).parents[1] / "configuration"


def test_check_accepts_the_repository_configuration():
    result = CliRunner().invoke(app, ["check", str(CONFIGURATION / "full-pipeline.toml")])
    assert result.exit_code == 0, result.output
    assert "valid" in result.output
