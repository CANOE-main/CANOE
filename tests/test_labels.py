from enum import Enum

import pytest

from canoe.common import CANOEFuel, CANOEProvince, CANOESector

ENUMS: list[type[CANOEFuel] | type[CANOEProvince] | type[CANOESector]] = [
    CANOEFuel,
    CANOEProvince,
    CANOESector,
]


@pytest.mark.parametrize("enum", ENUMS)
def test_every_member_from_its_value_and_name_in_any_format(enum: type[Enum]):
    for member in enum:
        for text in (
            str(member.value),
            member.name,
            member.name.upper(),
            member.name.lower().replace("_", " "),
        ):
            assert enum.from_str(text) is member  # pyright: ignore[reportAttributeAccessIssue]
