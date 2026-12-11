"""
Investment and fixed cost of the EV chargers (M$ per GW) and H2 stations (M$ per PJ
a year).

A charger technology stands for a mix of port types (light-duty: home L1, L2, DCFC;
medium and heavy-duty: 50 kW overnight, 350 kW fast and 2 MW ultra-fast ports). Its
cost per GW is the cost of the average port over its power,

    Σ share × cost of a port / Σ share × power of a port,

with each type's share of the ports Dunsky (2024) projects in Canada, averaged over
2025 to 2040 (the previous module's mix, unrounded), and its cost and power of the
year (`step_value`). One CAD per kW is one M$ per GW. A year's fixed cost is a share of
the capital cost (Open Energy Outlook).

H2 stations take the Open Energy Outlook capital and fixed cost per PJ a year, the
same for every vintage.
"""

import pandas as pd

from canoe.common import CANOEFuel

from .technology_catalog import Infrastructure
from .variable_costs import vintage_last_year


def step_value(rows: pd.DataFrame, column: str, year: int) -> float:
    """
    The value in `year` of `rows` (columns `year` and `column`): that of the latest
    year at or before it, or the first year's before them all; a single row with
    year NaN holds for every year. This is the previous module's lookup of the source
    years.

    >>> rows = pd.DataFrame({"year": [2025, 2030], "cost": [15.0, 10.0]})
    >>> [step_value(rows, "cost", y) for y in (2020, 2029, 2045)]
    [15.0, 15.0, 10.0]

    Raises
    ------
    ValueError
        If there are no rows.
    """
    if rows.empty:
        raise ValueError(f"No {column} to read in {year}")
    if rows["year"].isna().all():
        return float(rows[column].iloc[0])
    ordered = rows.sort_values("year")
    before = ordered.loc[ordered["year"] <= year]
    if before.empty:
        return float(ordered[column].iloc[0])
    return float(before[column].iloc[-1])


def port_shares(ports: pd.DataFrame) -> dict[tuple[Infrastructure, str], float]:
    """Share of each port type in the ports of its chargers, all the years of `ports`
    together (the mean count over them, see `loaders.dunsky_charger_ports`)."""
    totals = ports.groupby(["infrastructure", "port"])["ports"].sum()
    return {
        (infrastructure, port): float(n / totals.loc[infrastructure].sum())
        for (infrastructure, port), n in totals.items()
    }


def charger_cost(
    infrastructure: Infrastructure,
    year: int,
    shares: dict[tuple[Infrastructure, str], float],
    powers: pd.DataFrame,
    costs: pd.DataFrame,
    conversions: dict[tuple[str, int], float],
) -> float:
    """
    Capital cost (M$ per GW, model currency) of the chargers in `year`: the cost of
    their average port (each type's share × its cost converted to the model currency)
    over its power (share × kW).

    params:
    - shares: see `port_shares`
    - powers: see `loaders.dunsky_port_powers`
    - costs: see `loaders.dunsky_port_costs` with the L1 port's
      (`loaders.get_manual_infrastructure_costs`)
    - conversions: (currency, currency year) -> factor to the model currency

    Raises
    ------
    ValueError
        If a port type has no power or cost.

    >>> I = Infrastructure.LightDutyChargers
    >>> powers = pd.DataFrame({"infrastructure": I, "port": ["a", "b"], "year": 2025, "power": [1.0, 3.0]})
    >>> costs = pd.DataFrame({"infrastructure": I, "port": ["a", "b"], "year": 2025, "cost": [10.0, 50.0],
    ...                       "currency": "CAD", "currency_year": 2022})
    >>> charger_cost(I, 2030, {(I, "a"): 0.5, (I, "b"): 0.5}, powers, costs, {("CAD", 2022): 1.0})
    15.0
    """
    expense = 0.0
    power = 0.0
    for (i, port), share in shares.items():
        if i != infrastructure:
            continue
        mine = costs.loc[(costs["infrastructure"] == i) & (costs["port"] == port)]
        if mine.empty:
            raise ValueError(f"No cost of {i.value} {port} ports")
        basis = (str(mine["currency"].iloc[0]), int(mine["currency_year"].iloc[0]))
        expense += share * step_value(mine, "cost", year) * conversions[basis]
        power += share * step_value(
            powers.loc[(powers["infrastructure"] == i) & (powers["port"] == port)],
            "power",
            year,
        )
    return expense / power


def infrastructure_investment_costs(
    keys: pd.DataFrame,
    shares: dict[tuple[Infrastructure, str], float],
    powers: pd.DataFrame,
    port_costs: pd.DataFrame,
    stations: pd.DataFrame,
    conversions: dict[tuple[str, int], float],
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Investment cost of the new chargers (`charger_cost` of the vintage's projection
    year, M$ per GW) and H2 stations (M$ per PJ a year).

    params:
    - keys: columns `region`, `infrastructure` and `vintage`; existing vintages are
      left out
    - shares, powers, port_costs, conversions: see `charger_cost`
    - stations: see `loaders.get_manual_infrastructure_costs`

    Returns `keys`' kept rows with a `cost` column.
    """
    rows = []
    for r in keys.itertuples():
        if r.vintage not in projection_years:
            continue
        if r.infrastructure.input_fuel() == CANOEFuel.Hydrogen:
            cost = station_cost(stations, r.infrastructure, "investment", conversions)
        else:
            cost = charger_cost(
                r.infrastructure,
                projection_years[r.vintage],
                shares,
                powers,
                port_costs,
                conversions,
            )
        rows.append((r.region, r.infrastructure, r.vintage, cost))
    return pd.DataFrame(rows, columns=["region", "infrastructure", "vintage", "cost"])


def station_cost(
    stations: pd.DataFrame,
    infrastructure: Infrastructure,
    column: str,
    conversions: dict[tuple[str, int], float],
) -> float:
    """The `investment` or `fixed` cost of an H2 station in the model currency (see
    `loaders.get_manual_infrastructure_costs`)."""
    row = stations.loc[stations["infrastructure"] == infrastructure].iloc[0]
    return (
        float(row[column])
        * conversions[(str(row["currency"]), int(row["currency_year"]))]
    )


def infrastructure_fixed_costs(
    keys: pd.DataFrame,
    shares: dict[tuple[Infrastructure, str], float],
    powers: pd.DataFrame,
    port_costs: pd.DataFrame,
    stations: pd.DataFrame,
    fixed_ratio: float,
    conversions: dict[tuple[str, int], float],
    existing_periods: list[int],
    reference_year: int,
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Fixed cost of the chargers and H2 stations, the same in every period: chargers
    `fixed_ratio` × `charger_cost` of the vintage's last year (`vintage_last_year`; for
    existing chargers `reference_year`, as the previous module's first period), H2
    stations their own.

    params:
    - keys: columns `region`, `infrastructure`, `vintage` and `period`
    - fixed_ratio: yearly fixed cost over capital cost of the chargers
    - other: see `infrastructure_investment_costs`

    Returns `keys` with a `cost` column.
    """
    rows = []
    for r in keys.itertuples():
        if r.infrastructure.input_fuel() == CANOEFuel.Hydrogen:
            cost = station_cost(stations, r.infrastructure, "fixed", conversions)
        else:
            last = vintage_last_year(
                r.vintage, existing_periods, reference_year, projection_years
            )
            cost = fixed_ratio * charger_cost(
                r.infrastructure, last, shares, powers, port_costs, conversions
            )
        rows.append((r.region, r.infrastructure, r.vintage, r.period, cost))
    return pd.DataFrame(
        rows, columns=["region", "infrastructure", "vintage", "period", "cost"]
    )


def infrastructure_investment_cost_notes() -> str:
    """Note of the charger and H2 station investment cost rows."""
    return (
        "Chargers: cost of the average port over its power, port types weighted by "
        + "the ports Dunsky (2024) projects in Canada 2025-2040 (light-duty: home L1 "
        + "at the NREL cost, L2 and DCFC; medium/heavy-duty: 50 kW, 350 kW, 2 MW), "
        + "Dunsky costs (CAD 2022) and powers of the vintage's projection year; H2 "
        + "stations: Open Energy Outlook 2022 (USD 2018); in CAD of the model "
        + "currency year"
    )


def infrastructure_fixed_cost_notes(fixed_ratio: float) -> str:
    """Note of the charger and H2 station fixed cost rows."""
    return (
        f"Chargers: {fixed_ratio:.0%} of the capital cost a year (Open Energy Outlook, "
        + "after Borlaug et al. 2021); H2 stations: Open Energy Outlook 2022 (USD "
        + "2018); in CAD of the model currency year"
    )
