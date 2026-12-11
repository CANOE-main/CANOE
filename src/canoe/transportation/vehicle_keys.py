"""
The rows each vehicle parameter needs: which vintages a technology has in a province,
the periods each vintage is alive, and the fuels of the plug-in hybrids' input split.
The parameter functions fill these keys; `with_every_key` checks that together they
fill each key exactly once.
"""

import pandas as pd

from canoe.common import CANOEProvince

from .technology_catalog import VehicleTechnology


def vehicle_keys(
    technologies: list[VehicleTechnology],
    provinces: list[CANOEProvince],
    existing_stock: pd.DataFrame,
    model_periods: list[int],
) -> pd.DataFrame:
    """
    The vintages of every technology in every province: a new technology has the
    model periods, an existing one the vintages it has stock in (`existing_stock`,
    columns `region`, `transport_class`, `powertrain` and `vintage`).

    Returns columns `region`, `transport_class`, `powertrain` and `vintage`.
    """
    stocked: dict[tuple, list[int]] = {}
    for r in existing_stock.itertuples():
        stocked.setdefault((r.region, r.transport_class, r.powertrain), []).append(
            int(r.vintage)
        )
    return pd.DataFrame(
        [
            (region, t.transport_class, t.powertrain, vintage)
            for t in technologies
            for region in provinces
            for vintage in (
                sorted(stocked.get((region, t.transport_class, t.powertrain), []))
                if t.existing
                else model_periods
            )
        ],
        columns=["region", "transport_class", "powertrain", "vintage"],
    )


def alive_vehicle_periods(
    keys: pd.DataFrame,
    lifetime: pd.DataFrame,
    survival_curve: pd.DataFrame,
    model_periods: list[int],
) -> pd.DataFrame:
    """
    `keys` (see `vehicle_keys`) with a `period` column: each model period from the
    vintage until no vehicle of it is left, the end of its survival curve if it has
    one, else its lifetime (vintage ≤ period < vintage + years).

    params:
    - lifetime, survival_curve: the frames of `entities.VehicleParameters`
    """
    lifetimes = {
        (r.region, r.transport_class, r.powertrain): float(r.lifetime)
        for r in lifetime.itertuples()
    }
    curve_end = {
        key: float(rows["age"].max())
        for key, rows in survival_curve.groupby(
            ["region", "transport_class", "powertrain", "vintage"]
        )
    }
    return pd.DataFrame(
        [
            (r.region, r.transport_class, r.powertrain, r.vintage, period)
            for r in keys.itertuples()
            for period in model_periods
            if r.vintage
            <= period
            < r.vintage
            + curve_end.get(
                (r.region, r.transport_class, r.powertrain, r.vintage),
                lifetimes[(r.region, r.transport_class, r.powertrain)],
            )
        ],
        columns=["region", "transport_class", "powertrain", "vintage", "period"],
    )


def input_split_keys(
    technologies: list[VehicleTechnology],
    provinces: list[CANOEProvince],
    model_periods: list[int],
) -> pd.DataFrame:
    """
    The fuels of every technology with several (the plug-in hybrids) in every
    province and model period, whose shares the input split sets.

    Returns columns `region`, `transport_class`, `powertrain`, `period` and `fuel`.
    """
    return pd.DataFrame(
        [
            (region, t.transport_class, t.powertrain, period, fuel)
            for t in technologies
            if len(t.powertrain.fuels()) > 1
            for region in provinces
            for period in model_periods
            for fuel in t.powertrain.fuels()
        ],
        columns=["region", "transport_class", "powertrain", "period", "fuel"],
    )


def with_every_key(
    keys: pd.DataFrame, parts: list[pd.DataFrame], on: list[str], parameter: str
) -> pd.DataFrame:
    """
    The rows of `parts` (each from the parameter function of some classes), checked
    to give every key of `keys` exactly one row and no other.

    >>> keys = pd.DataFrame({"tech": ["a", "b"]})
    >>> with_every_key(keys, [pd.DataFrame({"tech": ["a"], "v": [1]}),
    ...                       pd.DataFrame({"tech": ["b"], "v": [2]})], ["tech"], "x")["v"].tolist()
    [1, 2]
    >>> with_every_key(keys, [pd.DataFrame({"tech": ["a"], "v": [1]})], ["tech"], "x")
    Traceback (most recent call last):
    ...
    ValueError: x: 1 keys without a row, 0 rows without a key, 0 repeated, e.g. [('b',)]

    Raises
    ------
    ValueError
        If a key has no row, a row no key, or a key several rows.
    """
    rows = pd.concat(parts, ignore_index=True)
    wanted = set(keys[on].itertuples(index=False, name=None))
    given = list(rows[on].itertuples(index=False, name=None))
    missing = wanted - set(given)
    extra = set(given) - wanted
    repeated = len(given) - len(set(given))
    if missing or extra or repeated:
        example = sorted(missing or extra, key=str)[:3]
        raise ValueError(
            f"{parameter}: {len(missing)} keys without a row, {len(extra)} rows without "
            + f"a key, {repeated} repeated, e.g. {example}"
        )
    return rows
