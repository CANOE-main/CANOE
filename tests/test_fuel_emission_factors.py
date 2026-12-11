import pandas as pd

from canoe.common import CANOEFuel, CANOESector
from canoe.fuel.emission_factors import add_combustion_factor_proxies


def _factors() -> pd.DataFrame:
    """Transportation gasoline factors, one row per emission."""
    return pd.DataFrame(
        {
            "sector": [CANOESector.Transportation] * 3,
            "fuel": [CANOEFuel.Gasoline] * 3,
            "emission": ["CO2", "CH4", "N2O"],
            "factor": [65.4, 0.2, 0.01],
            "notes": [""] * 3,
            "reference": ["source"] * 3,
        }
    )


def _rows(factors: pd.DataFrame, sector: CANOESector, fuel: CANOEFuel) -> pd.DataFrame:
    return factors.loc[factors["sector"].isin([sector]) & factors["fuel"].isin([fuel])]


def test_agriculture_gasoline_takes_transportation_factors():
    factors = add_combustion_factor_proxies(_factors(), False)
    agriculture = _rows(factors, CANOESector.Agriculture, CANOEFuel.Gasoline)
    transportation = _rows(factors, CANOESector.Transportation, CANOEFuel.Gasoline)
    assert len(agriculture) == 3
    assert (
        agriculture.set_index("emission")["factor"].to_dict()
        == transportation.set_index("emission")["factor"].to_dict()
    )
