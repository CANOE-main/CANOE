"""The NRCan plug-in hybrid charge-depleting text parser of the loaders: the fuel
burnt in the charge-depleting mode must not be lost."""

import pandas as pd

from canoe.transportation.loaders import parse_charge_depleting


class TestNrcanLabels:
    def test_charge_depleting_text_with_and_without_fuel(self):
        out = parse_charge_depleting(
            pd.Series(["2.5 (22.3 kWh/100 km)", "4.3 ([22.3 kWh + 1.2 L]/100 km)"])
        )
        assert out["kwh"].tolist() == [22.3, 22.3]
        assert out["litres"].tolist() == [0.0, 1.2]
