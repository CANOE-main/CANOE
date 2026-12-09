import pytest

from canoe.common.fuels import CANOEFuel


def test_partial_match_raises():
    # "gas" alone should not match NaturalGas or any other member
    with pytest.raises(ValueError):
        CANOEFuel.from_str("gas")
