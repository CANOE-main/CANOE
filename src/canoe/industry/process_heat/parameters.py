"""
Parameters of the process heat route of the industry sector: tidy frames computed
from the route's data (`representation.ProcessHeatRoute`), see
`entities.ProcessHeatParameters` for what each one holds.

Steps, each a pure function:

1. `select_heat_fuels`: the base-year useful heat of each subsector, by the fuels it
   models (the subsector's `fuels`, and "Other" with `other_fuels = "free"`).
2. `compute_fossil_efficiency`: one fossil heat technology per fuel, with the
   effective efficiency of the fuel's temperature grades.
3. Process heat demand, fossil heat technologies and their shares of the process
   heat, electric heat options (`compute_heat_demand`, `compute_fossil_heat`,
   `compute_fossil_shares`, `compute_electric_heat`).
4. `compute_nph_energy_use`: what the base-year heat leaves of the CEUD energy use,
   met by a fixed fuel mix with the fuel mix route's functions.

`compute_process_heat_parameters` runs them all. Nothing in here touches the
database.
"""

import numpy as np
import pandas as pd
from loguru import logger

from canoe.common import CANOEFuel
from canoe.common.currency import currency_conversion_factor
from canoe.common.validation import ValidationBehavior, handle_validation_issue

from ..demand import OtherFuelsTreatment, align_demand_and_splits, compute_demand
from ..input_splits import compute_ceud_shares, compute_input_splits
from ..representation import ProcessHeatRoute
from ..subsectors import IndustrySubsector
from .entities import ProcessHeatParameters
from .heat import HeatGrade


def compute_process_heat_parameters(
    route: ProcessHeatRoute,
    input_fuels_of: dict[IndustrySubsector, list[CANOEFuel]],
    gdp_growth: pd.DataFrame,
    other_fuels: OtherFuelsTreatment,
    model_periods: list[int],
    existing_capacity_vintage: int,
    first_period_of: dict[HeatGrade, int],
    model_currency_year: int,
    exchange: pd.DataFrame,
    inflation: pd.DataFrame,
    missing_data_behavior: ValidationBehavior,
) -> ProcessHeatParameters:
    """
    All the parameters of the process heat route.

    The heat technologies (fossil and electric) share two fixed values, the
    pipeline's:
    - lifetime: 30 years, a property of the equipment, not of the model periods.
      The existing capacity, a single vintage, retires all at once 30 years after
      it; new vintages replace it (fuels without a cost can't be replaced, see
      `compute_fossil_heat`).
    - capacity to activity: 28.8 PJ/GW-y, a GW of heat running 8,000 of the 8,760
      hours of a year (31.536 PJ/GW-y × 0.913242).

    params:
    - route: data of the process heat (province, subsector) pairs, see
      `representation.split_routes`
    - input_fuels_of: inputs of each subsector's technologies (its fuels, and "Other"
      with `other_fuels = "free"`), see `CANOEIndustryConfig.input_fuels_of`. They
      decide which fuels make heat, whether electric heat exists (with ELC) and the
      non-process fuel mix.
    - gdp_growth: columns `region`, `period`, `growth` from the base year, see
      `canoe.common.projections.growth_by_period`
    - existing_capacity_vintage: vintage of the existing fossil heat capacity
    - first_period_of: first period electric heat of each grade can be built
    - model_currency_year, exchange, inflation: currency the costs are converted to,
      see `canoe.common.currency.currency_conversion_factor`

    Returns the parameters, see `ProcessHeatParameters`
    """
    lifetime = 30.0
    capacity_to_activity = 31.536 * 0.913242

    heat = select_heat_fuels(route.heat_baseline, input_fuels_of, other_fuels)
    fossil = compute_fossil_efficiency(heat)
    fossil_costs = convert_costs(
        route.fossil_heat_costs, model_currency_year, exchange, inflation
    )
    fossil_heat = compute_fossil_heat(
        fossil,
        fossil_costs,
        existing_capacity_vintage,
        model_periods,
        capacity_to_activity,
        missing_data_behavior,
    )
    electric_options = convert_costs(
        route.electrification, model_currency_year, exchange, inflation
    )
    electric_heat, electric_potential = compute_electric_heat(
        electric_options,
        heat,
        input_fuels_of,
        gdp_growth,
        first_period_of,
        model_periods,
    )

    # Non-process energy use: the fuel mix route's functions, on what the heat leaves
    nph_energy_use, nph_by_source = compute_nph_energy_use(
        route.energy_use,
        route.energy_use_by_source,
        route.heat_baseline,
        missing_data_behavior,
    )
    nph_shares = compute_ceud_shares(nph_by_source)
    nph_demand, nph_splits = align_demand_and_splits(
        compute_demand(
            nph_energy_use, nph_by_source, nph_shares, gdp_growth, other_fuels
        ),
        compute_input_splits(nph_shares, input_fuels_of, model_periods),
        missing_data_behavior,
    )

    return ProcessHeatParameters(
        heat_demand=compute_heat_demand(heat, gdp_growth),
        nph_demand=nph_demand,
        nph_splits=nph_splits,
        fossil_heat=fossil_heat,
        fossil_fixed_cost=_fixed_costs(
            fossil_heat,
            fossil_costs,
            ["subsector", "fuel"],
            model_periods,
            lifetime,
        ),
        fossil_share=compute_fossil_shares(fossil, model_periods),
        electric_heat=electric_heat,
        electric_fixed_cost=_fixed_costs(
            electric_heat,
            electric_options,
            ["subsector", "grade", "delivery"],
            model_periods,
            lifetime,
        ),
        electric_potential=electric_potential,
        lifetime=lifetime,
        capacity_to_activity=capacity_to_activity,
    )


def check_base_year(
    route: ProcessHeatRoute, ceud_data_year: int, behavior: ValidationBehavior
):
    """
    Report with `behavior` if the base year of the process heat data is not the
    CEUD year. The non-process energy use is the CEUD energy use less the base-year
    heat's fuel, and the GDP growth of every demand is indexed to the CEUD year, so
    both must be the same year.
    """
    years = set(route.heat_baseline["year"]) | set(route.electrification["year"])
    if years != {ceud_data_year}:
        handle_validation_issue(
            f"The process heat data is for {sorted(years)}, but ceud_data_year is "
            + f"{ceud_data_year}; set ceud_data_year to the process heat base year",
            behavior,
        )


def select_heat_fuels(
    heat_baseline: pd.DataFrame,
    input_fuels_of: dict[IndustrySubsector, list[CANOEFuel]],
    other_fuels: OtherFuelsTreatment,
) -> pd.DataFrame:
    """
    The base-year useful heat of each subsector, made by the fuels it models.

    Mirrors what the fuel mix route does with the CEUD shares:
    - "Other" with `other_fuels = "deduct"`: its heat leaves the process heat.
    - A fuel the subsector doesn't list (its `fuels`): its heat moves to the listed
      fuels in proportion to their heat, every grade alike, so each listed fuel
      keeps its efficiency and its share of the existing capacity grows.

    params:
    - heat_baseline: see `loaders.get_process_heat_baseline`. Not modified.
    - input_fuels_of: inputs of each subsector, see
      `compute_process_heat_parameters`; every (province, subsector) must have heat
      from one of them (see `representation.split_routes`)

    Returns province, subsector, fuel, grade, heat (PJ), efficiency; the rows with
    heat of the listed fuels

    Examples
    --------
    >>> from canoe.common import CANOEProvince
    >>> from canoe.industry.process_heat.heat import HeatGrade
    >>> NG, COAL, OTH = CANOEFuel.NaturalGas, CANOEFuel.Coal, CANOEFuel.Other
    >>> cement = IndustrySubsector.Cement
    >>> baseline = pd.DataFrame(
    ...     {
    ...         "province": CANOEProvince.ONTARIO,
    ...         "subsector": cement,
    ...         "fuel": [NG, NG, COAL, OTH],
    ...         "grade": [HeatGrade.Low, HeatGrade.High, HeatGrade.High, HeatGrade.High],
    ...         "heat": [2.0, 4.0, 3.0, 1.0],
    ...         "efficiency": 0.8,
    ...     }
    ... )

    Coal is not listed: its 3 PJ move to natural gas, and "Other" leaves.

    >>> select_heat_fuels(baseline, {cement: [NG]}, OtherFuelsTreatment.Deduct)[
    ...     ["fuel", "grade", "heat"]
    ... ]
             fuel grade  heat
    0  NaturalGas   Low   3.0
    1  NaturalGas  High   6.0
    """
    keys = ["province", "subsector"]
    columns = [*keys, "fuel", "grade", "heat", "efficiency"]
    with_heat = heat_baseline.loc[heat_baseline["heat"] > 0]
    dropped = (
        with_heat["fuel"].isin([CANOEFuel.Other])
        if other_fuels == OtherFuelsTreatment.Deduct
        else pd.Series(False, index=with_heat.index)
    )
    listed = pd.Series(False, index=with_heat.index)
    for subsector, fuels in input_fuels_of.items():
        listed |= with_heat["subsector"].isin([subsector]) & with_heat["fuel"].isin(
            fuels
        )

    modelled = with_heat.loc[~dropped].groupby(keys, as_index=False)["heat"].sum()
    kept = with_heat.loc[listed]
    listed_total = kept.groupby(keys, as_index=False)["heat"].sum()
    scaled = kept.merge(
        modelled.rename(columns={"heat": "modelled"}), on=keys, how="left"
    ).merge(listed_total.rename(columns={"heat": "listed"}), on=keys)
    scaled["heat"] = scaled["heat"] * scaled["modelled"] / scaled["listed"]
    return scaled[columns]


def compute_heat_demand(heat: pd.DataFrame, gdp_growth: pd.DataFrame) -> pd.DataFrame:
    """
    Process heat demand: the base-year useful heat of each province and subsector
    times the GDP growth of each period.

    params:
    - heat: see `select_heat_fuels`
    - gdp_growth: see `compute_process_heat_parameters`

    Returns region, period, subsector, demand (PJ of useful heat)
    """
    keys = ["province", "subsector"]
    base = pd.DataFrame(heat.groupby(keys, as_index=False)["heat"].sum())
    growth = gdp_growth.rename(columns={"region": "province"})
    demand = base.merge(growth[["province", "period", "growth"]], on="province")
    demand["demand"] = demand["heat"] * demand["growth"]
    return demand.rename(columns={"province": "region"})[
        ["region", "period", "subsector", "demand"]
    ]  # pyright: ignore[reportReturnType]


def compute_fossil_efficiency(heat: pd.DataFrame) -> pd.DataFrame:
    """
    One fossil heat technology per province, subsector and fuel: its heat over all
    grades, the fuel that heat burns, and their ratio, the effective efficiency.

    The pipeline burns each fuel in one technology per grade, with fixed shares of
    the fuel. With fixed shares, that is the same as one technology with the
    effective efficiency Σ heat_g / Σ (heat_g / η_g): the grades constrain nothing.

    params:
    - heat: see `select_heat_fuels`

    Returns province, subsector, fuel, heat (PJ), fuel_input (PJ), efficiency (PJ/PJ)

    Examples
    --------
    >>> from canoe.common import CANOEProvince
    >>> heat = pd.DataFrame(
    ...     {
    ...         "province": CANOEProvince.ONTARIO,
    ...         "subsector": IndustrySubsector.Cement,
    ...         "fuel": CANOEFuel.NaturalGas,
    ...         "heat": [3.0, 1.0],
    ...         "efficiency": [0.75, 0.5],
    ...     }
    ... )
    >>> compute_fossil_efficiency(heat)[["heat", "fuel_input", "efficiency"]].round(4)
       heat  fuel_input  efficiency
    0   4.0         6.0      0.6667
    """
    keys = ["province", "subsector", "fuel"]
    with_input = heat.assign(fuel_input=heat["heat"] / heat["efficiency"])
    fossil = pd.DataFrame(
        with_input.groupby(keys, as_index=False)[["heat", "fuel_input"]].sum()
    )
    fossil["efficiency"] = fossil["heat"] / fossil["fuel_input"]
    return fossil


def compute_fossil_shares(
    fossil: pd.DataFrame, model_periods: list[int]
) -> pd.DataFrame:
    """
    Share of each fossil fuel in the process heat of its province and subsector,
    the base-year share in every period (they add up to 1).

    params:
    - fossil: see `compute_fossil_efficiency`

    Returns region, period, subsector, fuel, share (0-1)
    """
    keys = ["province", "subsector"]
    total = pd.DataFrame(fossil.groupby(keys, as_index=False)["heat"].sum())
    shares = fossil.merge(total.rename(columns={"heat": "total"}), on=keys)
    shares["share"] = shares["heat"] / shares["total"]
    periods = pd.DataFrame({"period": model_periods})
    return shares.merge(periods, how="cross").rename(columns={"province": "region"})[
        ["region", "period", "subsector", "fuel", "share"]
    ]  # pyright: ignore[reportReturnType]


def compute_fossil_heat(
    fossil: pd.DataFrame,
    costs: pd.DataFrame,
    existing_capacity_vintage: int,
    model_periods: list[int],
    capacity_to_activity: float,
    missing_data_behavior: ValidationBehavior,
) -> pd.DataFrame:
    """
    Vintages of the fossil heat technologies:
    - the existing vintage, with the capacity that delivered the base-year heat;
    - a new vintage in each model period, with its investment cost.

    A technology with no cost in the data gets no new vintage, reported with
    `missing_data_behavior`.

    params:
    - fossil: see `compute_fossil_efficiency`
    - costs: see `loaders.get_fossil_heat_costs`, converted (`convert_costs`)
    - capacity_to_activity: useful heat a GW delivers in a year (PJ/GW-y)

    Returns region, subsector, fuel, vintage, efficiency (PJ/PJ), existing_capacity
    (GW; NaN for new vintages) and investment_cost (M$/GW; NaN for the existing
    vintage)
    """
    keys = ["province", "subsector", "fuel"]
    existing = fossil.assign(
        vintage=existing_capacity_vintage,
        existing_capacity=fossil["heat"] / capacity_to_activity,
        investment_cost=np.nan,
    )
    priced = fossil.merge(costs[[*keys, "investment_cost"]], on=keys, how="left")
    unpriced = priced.loc[priced["investment_cost"].isna()]
    for province, subsector, fuel in zip(*(unpriced[k] for k in keys)):
        handle_validation_issue(
            f"No fossil heat cost for {fuel.get_desc_name()} in "
            + f"{subsector.get_desc_name()} in {province}; existing capacity only",
            missing_data_behavior,
        )
    periods = pd.DataFrame({"vintage": model_periods})
    new = (
        priced.dropna(subset=["investment_cost"])
        .merge(periods, how="cross")
        .assign(existing_capacity=np.nan)
    )
    columns = [
        "region",
        "subsector",
        "fuel",
        "vintage",
        "efficiency",
        "existing_capacity",
        "investment_cost",
    ]
    return pd.concat([existing, new], ignore_index=True).rename(
        columns={"province": "region"}
    )[columns]  # pyright: ignore[reportReturnType]


def compute_electric_heat(
    options: pd.DataFrame,
    heat: pd.DataFrame,
    input_fuels_of: dict[IndustrySubsector, list[CANOEFuel]],
    gdp_growth: pd.DataFrame,
    first_period_of: dict[HeatGrade, int],
    model_periods: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Electric heat technologies, in the subsectors that list electricity (ELC) in
    their fuels, and their technical potential.

    Each grade's options get a new vintage in each model period from the grade's
    first period. The potential is the base-year potential, capped at the base-year
    heat of the grade (it can't replace more heat than there is), times the GDP
    growth of each period, as the process heat demand.

    params:
    - options: see `loaders.get_electrification_options`, converted
      (`convert_costs`)
    - heat: see `select_heat_fuels`
    - input_fuels_of, gdp_growth, first_period_of: see
      `compute_process_heat_parameters`

    Returns
    - region, subsector, grade, delivery, vintage, efficiency (PJ/PJ),
      investment_cost (M$/GW)
    - region, period, subsector, grade, delivery, potential (PJ of useful heat a
      year), in the periods with a vintage
    """
    keys = ["province", "subsector"]
    electric = [
        s for s, fuels in input_fuels_of.items() if CANOEFuel.Electricity in fuels
    ]
    offered = options.loc[options["subsector"].isin(electric)]
    periods = pd.DataFrame({"period": model_periods})
    by_period = offered.merge(periods, how="cross")
    first_period = by_period["grade"].map(first_period_of)
    by_period = by_period.loc[by_period["period"] >= first_period]

    technologies = by_period.rename(
        columns={"province": "region", "period": "vintage"}
    )[
        [
            "region",
            "subsector",
            "grade",
            "delivery",
            "vintage",
            "efficiency",
            "investment_cost",
        ]
    ]

    grade_heat = pd.DataFrame(
        heat.groupby([*keys, "grade"], as_index=False)["heat"].sum()
    )
    growth = gdp_growth.rename(columns={"region": "province"})
    potential = by_period.merge(
        grade_heat.rename(columns={"heat": "grade_heat"}),
        on=[*keys, "grade"],
        how="left",
    ).merge(growth[["province", "period", "growth"]], on=["province", "period"])
    potential["potential"] = (
        np.minimum(potential["potential"], potential["grade_heat"].fillna(0.0))
        * potential["growth"]
    )
    return (
        technologies.reset_index(drop=True),
        potential.rename(columns={"province": "region"})[
            ["region", "period", "subsector", "grade", "delivery", "potential"]
        ],
    )


def compute_nph_energy_use(
    energy_use: pd.DataFrame,
    energy_use_by_source: pd.DataFrame,
    heat_baseline: pd.DataFrame,
    missing_data_behavior: ValidationBehavior,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Non-process energy use: the CEUD energy use of each province and subsector less
    the fuel its base-year process heat burns, total and by fuel.

    Every fuel the heat burns counts, listed or not: it is what the subsector burned
    for heat in the base year, whatever the model burns instead. Where the heat burns
    more of a fuel than the CEUD publishes (different sources), the fuel's
    non-process use is 0 and only the published use leaves the total. That is
    reported with `missing_data_behavior` if it is more than the CEUD rounding: NRCan
    publishes PJ to one decimal, so up to 0.05 PJ over is rounding. A fuel NRCan
    doesn't publish stays unpublished (NaN): its share of the non-process use is what
    the published fuels leave (see `input_splits.compute_ceud_shares`).

    The shares are of the non-process total, or of the sum of the published
    non-process uses where that is larger: the published fuels add up to up to a few
    0.1 PJ more than the published total (rounding), and the shares must add up to
    at most 1.

    params:
    - energy_use, energy_use_by_source: see `energy_use.compute_energy_use` and
      `energy_use.compute_energy_use_by_source`, rows of the process heat pairs
    - heat_baseline: see `loaders.get_process_heat_baseline`, all its fuels

    Returns
    - province, subsector, energy_use (PJ)
    - province, subsector, fuel, energy_use (PJ), share (0-1 of the non-process
      use; NaN where NRCan doesn't publish the fuel's use)
    """
    keys = ["province", "subsector"]
    fuel_input = pd.DataFrame(
        heat_baseline.assign(
            fuel_input=heat_baseline["heat"] / heat_baseline["efficiency"]
        )
        .groupby([*keys, "fuel"], as_index=False)["fuel_input"]
        .sum()
    )
    by_source = energy_use_by_source.merge(fuel_input, on=[*keys, "fuel"], how="left")
    by_source["fuel_input"] = by_source["fuel_input"].fillna(0.0)

    rounding = 0.05
    over = by_source.loc[by_source["fuel_input"] > by_source["energy_use"] + rounding]
    for province, subsector, fuel, burned, published in zip(
        *(over[k] for k in [*keys, "fuel", "fuel_input", "energy_use"])
    ):
        handle_validation_issue(
            f"Process heat of {subsector.get_desc_name()} in {province} burns "
            + f"{burned:.2f} PJ of {fuel.get_desc_name()}, more than the "
            + f"{published:.2f} PJ NRCan publishes; no non-process "
            + f"{fuel.get_desc_name()} there",
            missing_data_behavior,
        )
    # The fuel use the heat takes out of the CEUD: all of it if unpublished
    by_source["taken"] = np.where(
        by_source["energy_use"].isna(),
        by_source["fuel_input"],
        np.minimum(by_source["fuel_input"], by_source["energy_use"]),
    )
    by_source["energy_use"] = by_source["energy_use"] - by_source["taken"]

    taken = pd.DataFrame(by_source.groupby(keys, as_index=False)["taken"].sum())
    nph = energy_use.merge(taken, on=keys, how="left")
    nph["energy_use"] = nph["energy_use"] - nph["taken"].fillna(0.0)
    for province, subsector in zip(*(nph.loc[nph["energy_use"] <= 0, k] for k in keys)):
        logger.info(
            f"{subsector.get_desc_name()} in {province}: no energy use other than "
            + "process heat"
        )
    nph["energy_use"] = nph["energy_use"].clip(lower=0.0)

    nph = pd.DataFrame(nph[[*keys, "energy_use"]])
    published = pd.DataFrame(
        by_source.groupby(keys, as_index=False)["energy_use"].sum()
    ).rename(columns={"energy_use": "published"})
    by_source = by_source.merge(
        nph.rename(columns={"energy_use": "total"}), on=keys
    ).merge(published, on=keys)
    denominator = np.maximum(by_source["total"], by_source["published"])
    by_source["share"] = np.where(
        denominator > 0, by_source["energy_use"] / denominator, 0.0
    )
    return nph, pd.DataFrame(by_source[[*keys, "fuel", "energy_use", "share"]])


def convert_costs(
    costs: pd.DataFrame,
    model_currency_year: int,
    exchange: pd.DataFrame,
    inflation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Costs in millions of CAD of `model_currency_year`.

    params:
    - costs: rows with investment_cost and fixed_cost in millions of `currency` of
      `currency_year`. Not modified.
    - model_currency_year, exchange, inflation: see
      `canoe.common.currency.currency_conversion_factor`

    Returns the rows of `costs`, converted, without currency and currency_year
    """
    factor = [
        currency_conversion_factor(
            currency, int(year), model_currency_year, exchange, inflation
        )
        for currency, year in zip(costs["currency"], costs["currency_year"])
    ]
    converted = costs.drop(columns=["currency", "currency_year"])
    converted["investment_cost"] = converted["investment_cost"] * factor
    converted["fixed_cost"] = converted["fixed_cost"] * factor
    return converted


def _fixed_costs(
    technologies: pd.DataFrame,
    costs: pd.DataFrame,
    technology_keys: list[str],
    model_periods: list[int],
    lifetime: float,
) -> pd.DataFrame:
    """
    Fixed cost of each vintage of `technologies` in each model period it is alive
    (vintage ≤ period < vintage + lifetime), existing vintages included.

    params:
    - technologies: region, `technology_keys` and vintage of each vintage
    - costs: province, `technology_keys` and fixed_cost (converted)
    - technology_keys: columns that tell the technologies apart, besides the region

    Returns region, `technology_keys`, vintage, period, fixed_cost (M$/GW-y)
    """
    priced = technologies[["region", *technology_keys, "vintage"]].merge(
        costs.rename(columns={"province": "region"})[
            ["region", *technology_keys, "fixed_cost"]
        ],
        on=["region", *technology_keys],
    )
    periods = pd.DataFrame({"period": model_periods})
    alive = priced.merge(periods, how="cross")
    alive = alive.loc[
        (alive["period"] >= alive["vintage"])
        & (alive["period"] < alive["vintage"] + lifetime)
    ].dropna(subset=["fixed_cost"])
    return alive[
        ["region", *technology_keys, "vintage", "period", "fixed_cost"]
    ].reset_index(drop=True)
