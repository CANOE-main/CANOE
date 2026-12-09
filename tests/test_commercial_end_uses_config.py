import tomllib
from pathlib import Path

from canoe.commercial.config import EndUsesConfig
from canoe.commercial.end_uses import CommercialEndUse
from canoe.commercial.technology_catalog import (
    NEW_TECHNOLOGIES,
    NewTechnology,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "configuration" / "commercial-default.toml"


def _parse(toml: str) -> EndUsesConfig:
    return EndUsesConfig.model_validate(tomllib.loads(toml)["end_uses"])


class TestNewTechnologiesConfig:
    def test_technology_listed_under_both_end_uses_serves_both(self):
        config = _parse(
            """
            [end_uses."space cooling"]
            existing_fuels = ["ELC"]
            new_technologies = ["air-source heat pump", "rooftop air conditioner"]
            [end_uses."space heating"]
            existing_fuels = ["ELC"]
            new_technologies = ["gas furnace", "air-source heat pump"]
            """
        )
        assert config.new_technologies() == {
            NewTechnology.GasFurnace: [CommercialEndUse.SpaceHeating],
            NewTechnology.AirSourceHeatPump: [
                CommercialEndUse.SpaceHeating,
                CommercialEndUse.SpaceCooling,
            ],
            NewTechnology.RooftopAirConditioner: [CommercialEndUse.SpaceCooling],
        }


class TestTechnologyCatalog:
    def test_every_technology_has_a_spec(self):
        assert set(NEW_TECHNOLOGIES) == set(NewTechnology)

    def test_default_toml_is_valid(self):
        end_uses = EndUsesConfig.model_validate(
            tomllib.loads(DEFAULT_CONFIG.read_text())["end_uses"]
        )
        assert NewTechnology.AirSourceHeatPump in end_uses.new_technologies()
