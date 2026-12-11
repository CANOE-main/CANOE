import numpy as np
import pandas as pd
import pytest

from canoe.canoe_objects.labeled_array import LabeledArray


def test_set_block_broadcasts_over_omitted_dim():
    la = LabeledArray(
        coords={"period": ["2023", "2024"], "region": ["ON", "AB"], "time": [1, 2, 3]}
    )
    la.set_block([[1, 2, 3], [4, 5, 6]], dims=("region", "time"))
    assert la.get(period="2023", region="ON", time=1) == 1
    assert la.get(period="2024", region="ON", time=1) == 1
    assert la.get(period="2024", region="AB", time=3) == 6


@pytest.fixture
def coords():
    return {"region": ["A", "B"], "year": [2020, 2021]}


@pytest.fixture
def df_complete():
    return pd.DataFrame(
        {
            "region": ["A", "A", "B", "B"],
            "year": [2020, 2021, 2020, 2021],
            "value": [10, 20, 30, 40],
        }
    )


class TestFromDf:
    def test_dim_order_controls_axes(self, df_complete):
        arr = LabeledArray.from_df(df_complete, dims=["year", "region"])
        assert arr.dims == ["year", "region"]
        assert arr.get(region="A", year=2021) == 20
        assert arr.get(region="B", year=2020) == 30

    def test_duplicate_rows_are_summed_by_default(self):
        df = pd.DataFrame(
            {"region": ["A", "A", "B"], "year": [2020, 2020, 2020], "value": [10, 5, 30]}
        )
        arr = LabeledArray.from_df(df, dims=["region", "year"])
        assert arr.get(region="A", year=2020) == 15


class TestFillFromDf:
    def test_second_call_overwrites_first_call_entirely(self, coords):
        arr = LabeledArray(coords, fill=np.nan)
        arr.fill_from_df(pd.DataFrame({"region": ["A"], "year": [2020], "value": [10]}))
        arr.fill_from_df(pd.DataFrame({"region": ["B"], "year": [2021], "value": [40]}))
        # The second frame did not mention (A, 2020): it is gone, not kept
        assert np.isnan(arr.get(region="A", year=2020))
        assert arr.get(region="B", year=2021) == 40

    def test_dims_order_does_not_affect_placement(self, coords, df_complete):
        arr = LabeledArray(coords, fill=0)
        arr.fill_from_df(df_complete, dims=["year", "region"])
        assert arr.get(region="A", year=2021) == 20
        assert arr.get(region="B", year=2020) == 30

    def test_subset_dims_broadcast_and_missing_combos_are_nan(self, coords):
        arr = LabeledArray(coords, fill=-1)
        arr.fill_from_df(pd.DataFrame({"region": ["A"], "value": [7]}), dims=["region"])
        assert arr.get(region="A", year=2020) == 7
        assert arr.get(region="A", year=2021) == 7
        assert np.isnan(arr.get(region="B", year=2020))
        assert np.isnan(arr.get(region="B", year=2021))
