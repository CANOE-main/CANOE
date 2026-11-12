import numpy as np

from canoe.canoe_objects.labeled_array import LabeledArray
from canoe.common import CANOEProvince


class RegionalValuesArray(LabeledArray):
    def __init__(
        self,
        region: list[CANOEProvince],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
        }
        super().__init__(coords, fill)


class RegionPeriodArray(LabeledArray):
    def __init__(
        self,
        region: list[CANOEProvince],
        period: list[int],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "period": period,
        }
        super().__init__(coords, fill)


class RegionVintageArray(LabeledArray):
    def __init__(
        self,
        region: list[CANOEProvince],
        vintage: list[int],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "vintage": vintage,
        }
        super().__init__(coords, fill)


class RegionVintagePeriodArray(LabeledArray):
    def __init__(
        self,
        region: list[CANOEProvince],
        vintage: list[int],
        period: list[int],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "vintage": vintage,
            "period": period,
        }
        super().__init__(coords, fill)

    def mask_out_period_before_vintage(self, fill: float = np.nan):
        periods = np.array(self.coords["period"])
        vintages = np.array(self.coords["vintage"])

        period_axis = self.dims.index("period")
        vintage_axis = self.dims.index("vintage")

        # Compare period vs vintage along their respective axes in the full N-D array
        p_shape = [1] * len(self.dims)
        p_shape[period_axis] = len(periods)
        v_shape = [1] * len(self.dims)
        v_shape[vintage_axis] = len(vintages)

        p = periods.reshape(p_shape)
        v = vintages.reshape(v_shape)

        mask = np.broadcast_to(p < v, self.shape)
        self.data[mask] = fill
        return self

    def mask_out_after_life(
        self, life: float | RegionalValuesArray, fill: float = np.nan
    ):
        """
        Set to `fill` the cells whose vintage has retired by the period
        (`vintage + life <= period`). `life` is a single lifetime or one per region.
        """
        periods = np.array(self.coords["period"])
        vintages = np.array(self.coords["vintage"])

        period_axis = self.dims.index("period")
        vintage_axis = self.dims.index("vintage")

        p_shape = [1] * len(self.dims)
        p_shape[period_axis] = len(periods)
        v_shape = [1] * len(self.dims)
        v_shape[vintage_axis] = len(vintages)

        p = periods.reshape(p_shape)
        v = vintages.reshape(v_shape)

        if isinstance(life, RegionalValuesArray):
            l_shape = [1] * len(self.dims)
            l_shape[self.dims.index("region")] = len(self.coords["region"])
            life = np.array(  # pyright: ignore[reportAssignmentType]
                [life.get(region=region) for region in self.coords["region"]]
            ).reshape(l_shape)

        mask = np.broadcast_to(v + life <= p, self.shape)
        self.data[mask] = fill
        return self


class RegionVintageAgeArray(LabeledArray):
    """Values by region, vintage and age (years since the vintage), e.g. the share
    of a vintage's capacity that survives at each age."""

    def __init__(
        self,
        region: list[CANOEProvince],
        vintage: list[int],
        age: list[int],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "vintage": vintage,
            "age": age,
        }
        super().__init__(coords, fill)


class RegionSeasonArray(LabeledArray):
    """Values by region and season (time slice season, e.g. a day `D001`)."""

    def __init__(
        self,
        region: list[CANOEProvince],
        season: list[str],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "season": season,
        }
        super().__init__(coords, fill)


class RegionVintageSeasonArray(LabeledArray):
    """Values by region, vintage and season (time slice season, e.g. a day `D001`)."""

    def __init__(
        self,
        region: list[CANOEProvince],
        vintage: list[int],
        season: list[str],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "vintage": vintage,
            "season": season,
        }
        super().__init__(coords, fill)


class RegionSeasonTodArray(LabeledArray):
    """Values by region and time slice (season and time of day, e.g. `D001`, `H01`)."""

    def __init__(
        self,
        region: list[CANOEProvince],
        season: list[str],
        tod: list[str],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "season": season,
            "tod": tod,
        }
        super().__init__(coords, fill)


type RegionPair = tuple[CANOEProvince, CANOEProvince]
"""A direction between two regions (from, to), e.g. an intertie's flow."""


class PairValuesArray(LabeledArray):
    """Values by directed region pair."""

    def __init__(self, pair: list[RegionPair], fill: float = np.nan):
        coords = {"pair": pair}
        super().__init__(coords, fill)


class PairPeriodArray(LabeledArray):
    """Values by directed region pair and period."""

    def __init__(self, pair: list[RegionPair], period: list[int], fill: float = np.nan):
        coords = {"pair": pair, "period": period}
        super().__init__(coords, fill)


class PairSeasonTodArray(LabeledArray):
    """Values by directed region pair and time slice (season and time of day)."""

    def __init__(
        self,
        pair: list[RegionPair],
        season: list[str],
        tod: list[str],
        fill: float = np.nan,
    ):
        coords = {"pair": pair, "season": season, "tod": tod}
        super().__init__(coords, fill)


class RegionVintageSeasonTodArray(LabeledArray):
    """Values by region, vintage and time slice (season and time of day)."""

    def __init__(
        self,
        region: list[CANOEProvince],
        vintage: list[int],
        season: list[str],
        tod: list[str],
        fill: float = np.nan,
    ):
        coords = {
            "region": region,
            "vintage": vintage,
            "season": season,
            "tod": tod,
        }
        super().__init__(coords, fill)
