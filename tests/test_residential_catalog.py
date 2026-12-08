"""
Consistency of the residential technology catalog with itself.
"""

import pytest

from canoe.residential.end_uses import ResidentialEndUse
from canoe.residential.technology_catalog import ExistingTechnology, NewTechnology


class TestNewTechnologies:
    def test_unique_names(self):
        names = [t.spec().name for t in NewTechnology]
        assert len(names) == len(set(names))

    @pytest.mark.parametrize("technology", list(NewTechnology))
    def test_equivalents_serve_its_end_uses(self, technology: NewTechnology):
        spec = technology.spec()
        if spec.lamp is not None:
            assert spec.equivalents == {}
            assert spec.end_uses == (ResidentialEndUse.Lighting,)
            return
        assert tuple(spec.equivalents) == spec.end_uses
        for end_use, existing in spec.equivalents.items():
            assert existing.spec().end_use == end_use


class TestExistingTechnologies:
    def test_unique_names(self):
        assert len(set(ExistingTechnology)) == len(list(ExistingTechnology))

    def test_new_equivalent_shares_the_end_use(self):
        for technology in ExistingTechnology:
            equivalent = technology.spec().new_equivalent
            if equivalent is None:
                assert technology == ExistingTechnology.OtherAppliances
                continue
            # The wood water heater takes the wood stove's class (no AEO wood heater)
            if technology == ExistingTechnology.WoodWaterHeater:
                assert equivalent == NewTechnology.WoodStove
                continue
            assert technology.spec().end_use in equivalent.end_uses()

    def test_every_end_use_has_existing_technologies(self):
        served = {t.spec().end_use for t in ExistingTechnology}
        assert served == set(ResidentialEndUse)
