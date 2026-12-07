import pandas as pd
import pytest

from canoe.representative_periods.reduction import preserve_capacity_factor_means

SEASONS = pd.DataFrame(
    {"season": ["S1", "S2", "S3"], "segment_fraction": [0.25, 0.25, 0.5]}
)
# S1 stands for S1 and S2, S3 for itself
KEPT = pd.DataFrame({"season": ["S1", "S3"], "segment_fraction": [0.5, 0.5]})
HOURS = pd.DataFrame({"tod": ["H01", "H02"], "hours": [8.0, 16.0]})


def _share(season: str, tod: str, fractions: pd.DataFrame) -> float:
    fraction = dict(zip(fractions["season"], fractions["segment_fraction"]))[season]
    return fraction * dict(zip(HOURS["tod"], HOURS["hours"]))[tod] / 24


def _mean(factors: pd.DataFrame, fractions: pd.DataFrame) -> float:
    return sum(
        _share(row.season, row.tod, fractions) * row.factor
        for row in factors.itertuples()
    )


def _profile(values: list[float], **keys: object) -> pd.DataFrame:
    slices = [(s, t) for s in SEASONS["season"] for t in HOURS["tod"]]
    return pd.DataFrame(
        [(*keys.values(), s, t, v) for (s, t), v in zip(slices, values)],
        columns=[*keys, "season", "tod", "factor"],
    )


class TestPreserveCapacityFactorMeans:
    def test_annual_mean_and_shape_kept(self):
        factors = _profile([0.1, 0.3, 0.2, 0.4, 0.05, 0.15], region="ON", tech="T")
        result = preserve_capacity_factor_means(
            factors, ["region", "tech"], SEASONS, KEPT, HOURS
        )
        assert sorted(set(result["season"])) == ["S1", "S3"]
        assert _mean(result, KEPT) == pytest.approx(_mean(factors, SEASONS))
        # One factor for the whole profile: ratios between hours unchanged
        kept_input = factors.loc[factors["season"].isin(["S1", "S3"])]
        ratios = result["factor"].to_numpy() / kept_input["factor"].to_numpy()
        assert ratios == pytest.approx([ratios[0]] * len(ratios))

    def test_each_profile_separately(self):
        factors = pd.concat(
            [
                _profile([0.2] * 6, region="ON", tech="T", vintage=2025),
                _profile(
                    [0.1, 0.1, 0.5, 0.5, 0.1, 0.1], region="ON", tech="T", vintage=2030
                ),
            ]
        )
        result = preserve_capacity_factor_means(
            factors, ["region", "tech", "vintage"], SEASONS, KEPT, HOURS
        )
        # A flat profile is the same on any representative
        flat = result.loc[result["vintage"] == 2025, "factor"]
        assert flat.tolist() == pytest.approx([0.2] * 4)
        peaked = result.loc[result["vintage"] == 2030]
        assert _mean(peaked, KEPT) == pytest.approx(
            _mean(factors.loc[factors["vintage"] == 2030], SEASONS)
        )

    def test_missing_rows_count_as_one(self):
        # Only S2 written (0.2), the rest at Temoa's default 1: annual mean 0.8, but
        # the representatives are all at 1 and have no row to rescale
        factors = pd.DataFrame(
            {"tech": "T", "season": "S2", "tod": ["H01", "H02"], "factor": 0.2}
        )
        with pytest.raises(ValueError, match="no row on the representative seasons"):
            preserve_capacity_factor_means(factors, ["tech"], SEASONS, KEPT, HOURS)
        # S1 written low: on the representatives the mean must still be 0.8
        factors = pd.DataFrame(
            {"tech": "T", "season": "S1", "tod": ["H01", "H02"], "factor": 0.2}
        )
        result = preserve_capacity_factor_means(factors, ["tech"], SEASONS, KEPT, HOURS)
        kept_mean = _mean(result, KEPT) + 0.5  # S3 (half the year) at 1
        assert kept_mean == pytest.approx(0.25 * 0.2 + 0.75)

    def test_peak_above_one(self):
        factors = _profile([0.1, 0.9, 0.9, 0.9, 0.9, 0.9], tech="T")
        kept = pd.DataFrame({"season": ["S1"], "segment_fraction": [1.0]})
        with pytest.raises(ValueError, match="above 1"):
            preserve_capacity_factor_means(factors, ["tech"], SEASONS, kept, HOURS)
