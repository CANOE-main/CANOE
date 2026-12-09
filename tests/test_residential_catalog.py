"""
Consistency of the residential technology catalog with itself.
"""

from canoe.residential.technology_catalog import ExistingTechnology, NewTechnology


class TestNewTechnologies:
    def test_unique_names(self):
        names = [t.spec().name for t in NewTechnology]
        assert len(names) == len(set(names))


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
