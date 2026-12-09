import numpy as np
import pytest

from canoe.canoe_objects.array_types import (
    RegionalValuesArray,
    RegionVintagePeriodArray,
)
from canoe.common import CANOEProvince

REGIONS = [CANOEProvince.ONTARIO, CANOEProvince.QUEBEC]
VINTAGES = [2020, 2021, 2022]
PERIODS = [2020, 2021, 2022, 2023]


@pytest.fixture
def arr():
    a = RegionVintagePeriodArray(REGIONS, VINTAGES, PERIODS)
    a.data[:] = 1.0  # fill everything with a known value
    return a


def test_both_masks_leave_valid_window(arr):
    """After both masks, only vintage <= period < vintage + life should survive."""
    life = 2
    arr.mask_out_period_before_vintage()
    arr.mask_out_after_life(life)
    for v_idx, vintage in enumerate(VINTAGES):
        for p_idx, period in enumerate(PERIODS):
            if vintage <= period < vintage + life:
                assert np.all(arr.data[:, v_idx, p_idx] == 1.0)
            else:
                assert np.all(np.isnan(arr.data[:, v_idx, p_idx]))


def test_each_region_is_masked_with_its_own_life(arr):
    life = RegionalValuesArray(REGIONS)
    life.set(1, region=CANOEProvince.ONTARIO)
    life.set(3, region=CANOEProvince.QUEBEC)
    arr.mask_out_after_life(life)
    for r_idx, region_life in enumerate([1, 3]):
        for v_idx, vintage in enumerate(VINTAGES):
            for p_idx, period in enumerate(PERIODS):
                masked = np.isnan(arr.data[r_idx, v_idx, p_idx])
                assert masked == (vintage + region_life <= period)
