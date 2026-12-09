import pandas as pd
import pytest

from canoe.cef.energy_mix import SmallShareStrategy, compute_demand_and_splits
from canoe.common import CANOEFuel, CANOEProvince

ON = CANOEProvince.ONTARIO
QC = CANOEProvince.QUEBEC


def _energy(rows: list[tuple[CANOEProvince, int, CANOEFuel, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["region", "period", "fuel", "value"])


@pytest.fixture
def energy() -> pd.DataFrame:
    # ON: NG small in every period, ELC small only in 2025; QC: no hydrogen use
    return _energy(
        [
            (ON, 2025, CANOEFuel.Gasoline, 97.0),
            (ON, 2025, CANOEFuel.Electricity, 2.0),
            (ON, 2025, CANOEFuel.NaturalGas, 1.0),
            (ON, 2030, CANOEFuel.Gasoline, 90.0),
            (ON, 2030, CANOEFuel.Electricity, 9.0),
            (ON, 2030, CANOEFuel.NaturalGas, 1.0),
            (QC, 2025, CANOEFuel.Electricity, 60.0),
            (QC, 2025, CANOEFuel.Hydrogen, 0.0),
            (QC, 2025, CANOEFuel.Gasoline, 40.0),
            (QC, 2030, CANOEFuel.Electricity, 70.0),
            (QC, 2030, CANOEFuel.Hydrogen, 0.0),
            (QC, 2030, CANOEFuel.Gasoline, 30.0),
        ]
    )


def _splits_of(splits: pd.DataFrame, region: CANOEProvince, period: int):
    rows = splits.loc[splits["region"].isin([region]) & (splits["period"] == period)]
    return dict(zip(rows["fuel"], rows["split"].round(6)))


@pytest.mark.parametrize("strategy", list(SmallShareStrategy))
def test_splits_add_up_to_one(energy: pd.DataFrame, strategy: SmallShareStrategy):
    _, splits = compute_demand_and_splits(energy, 0.05, strategy)
    totals = splits.groupby(["region", "period"])["split"].sum()
    assert totals.round(12).eq(1).all()


def test_zero_small_shares_keeps_the_total(energy: pd.DataFrame):
    demand, splits = compute_demand_and_splits(
        energy, 0.05, SmallShareStrategy.ZeroSmallShares
    )
    assert demand.loc[demand["region"].isin([ON]), "demand"].tolist() == [100.0, 100.0]
    # Shares of the full total, scaled up over the fuels kept
    assert _splits_of(splits, ON, 2030) == {
        CANOEFuel.Gasoline: round(0.90 / 0.99, 6),
        CANOEFuel.Electricity: round(0.09 / 0.99, 6),
    }


def test_drop_small_fuels_removes_their_energy(energy: pd.DataFrame):
    demand, splits = compute_demand_and_splits(
        energy, 0.05, SmallShareStrategy.DropSmallFuels
    )
    assert demand.loc[demand["region"].isin([ON]), "demand"].tolist() == [99.0, 99.0]
    assert _splits_of(splits, ON, 2030) == {
        CANOEFuel.Gasoline: round(90 / 99, 6),
        CANOEFuel.Electricity: round(9 / 99, 6),
    }
