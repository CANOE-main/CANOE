"""
Which representation each industry subsector gets in each province: the one place
that compares what the config asks for with what the data can support.

The config asks for a representation per subsector (`SubsectorRepresentation`).
`ProcessHeat` needs the process heat data of the industrial electrification pipeline,
which covers only some provinces and subsectors. A (province, subsector) asked to be
`ProcessHeat` with no process heat there is built as `FuelMix` instead, so its energy
use stays in the model.

`split_routes` makes that decision once, right after the data is loaded, and splits
the data into two routes, each holding only the data of its (province, subsector)
pairs. The parameters and Temoa objects of each route only see their route: nothing
downstream reads the config's representation or decides again. Nothing in here
touches the database.
"""

from dataclasses import dataclass

import pandas as pd
from loguru import logger

from canoe.common.validation import ValidationBehavior, handle_validation_issue

from .subsectors import IndustrySubsector, SubsectorRepresentation


@dataclass(frozen=True)
class FuelMixRoute:
    """
    The data of the (province, subsector) pairs modelled as fuel mix: those asked to
    be, and those asked to be process heat with no process heat data.

    Attributes
    ----------
    energy_use : pd.DataFrame
        See `energy_use.compute_energy_use`, rows of the route's pairs.
    energy_use_by_source : pd.DataFrame
        See `energy_use.compute_energy_use_by_source`, rows of the route's pairs.
    """

    energy_use: pd.DataFrame
    energy_use_by_source: pd.DataFrame

    def subsectors(self) -> list[IndustrySubsector]:
        """Subsectors with a pair in the route, in the order of `IndustrySubsector`"""
        present = set(self.energy_use["subsector"])
        return [s for s in IndustrySubsector if s in present]


@dataclass(frozen=True)
class ProcessHeatRoute:
    """
    The data of the (province, subsector) pairs modelled as process heat: asked to
    be, and with process heat in the data.

    Attributes
    ----------
    heat_baseline : pd.DataFrame
        See `process_heat.loaders.get_process_heat_baseline`, rows of the route's
        pairs.
    energy_use_by_source : pd.DataFrame
        See `energy_use.compute_energy_use_by_source`, rows of the route's pairs:
        the non-process energy use is what the modelled heat leaves of it.
    """

    heat_baseline: pd.DataFrame
    energy_use_by_source: pd.DataFrame

    def is_empty(self) -> bool:
        """Whether no (province, subsector) is modelled as process heat"""
        return self.heat_baseline.empty


@dataclass(frozen=True)
class IndustryRoutes:
    """The data of the industry sector, split by representation, see `split_routes`"""

    fuel_mix: FuelMixRoute
    process_heat: ProcessHeatRoute


def split_routes(
    requested: dict[IndustrySubsector, SubsectorRepresentation],
    energy_use: pd.DataFrame,
    energy_use_by_source: pd.DataFrame,
    heat_baseline: pd.DataFrame,
    missing_data_behavior: ValidationBehavior,
) -> IndustryRoutes:
    """
    Split the data of the industry sector between the fuel mix and the process heat
    routes, by (province, subsector).

    A pair goes to process heat if its subsector asks for `ProcessHeat` and the
    pipeline has positive useful heat for it; every other pair goes to fuel mix.
    Each pair of `energy_use` ends up in exactly one route.

    Every pair asked to be process heat and built as fuel mix is logged, by
    subsector. A subsector asked to be process heat with no pair built as process
    heat (no process heat data in any province of the run) is reported with
    `missing_data_behavior`.

    params:
    - requested: representation asked for each modelled subsector (see
      `CANOEIndustryConfig.requested_representation`)
    - energy_use: see `energy_use.compute_energy_use`, one row per (province,
      subsector) modelled. Not modified.
    - energy_use_by_source: see `energy_use.compute_energy_use_by_source`. Not
      modified.
    - heat_baseline: see `process_heat.loaders.get_process_heat_baseline`. Not
      modified.

    Returns the data of each route, see `IndustryRoutes`
    """
    keys = ["province", "subsector"]
    pairs = pd.DataFrame(energy_use[keys]).drop_duplicates()

    # NOTE: enum columns are filtered with `isin`, see `entities.build_subsector_demand`
    asked = [
        s for s, r in requested.items() if r == SubsectorRepresentation.ProcessHeat
    ]
    with_heat = heat_baseline.loc[heat_baseline["heat"] > 0, keys].drop_duplicates()
    process_heat_pairs = pairs.loc[pairs["subsector"].isin(asked)].merge(
        with_heat, on=keys
    )

    for subsector in asked:
        _report_fallback(subsector, pairs, process_heat_pairs, missing_data_behavior)

    return IndustryRoutes(
        fuel_mix=FuelMixRoute(
            energy_use=_rows_of_pairs(energy_use, process_heat_pairs, keep=False),
            energy_use_by_source=_rows_of_pairs(
                energy_use_by_source, process_heat_pairs, keep=False
            ),
        ),
        process_heat=ProcessHeatRoute(
            heat_baseline=_rows_of_pairs(heat_baseline, process_heat_pairs, keep=True),
            energy_use_by_source=_rows_of_pairs(
                energy_use_by_source, process_heat_pairs, keep=True
            ),
        ),
    )


def _rows_of_pairs(df: pd.DataFrame, pairs: pd.DataFrame, keep: bool) -> pd.DataFrame:
    """
    The rows of `df` whose (province, subsector) is in `pairs` (`keep`), or not in
    them (not `keep`), with the columns and order of `df`.
    """
    keys = ["province", "subsector"]
    marked = df.merge(pairs[keys], on=keys, how="left", indicator=True)
    in_pairs = (marked["_merge"] == "both").to_numpy()
    return df.loc[in_pairs if keep else ~in_pairs]


def _report_fallback(
    subsector: IndustrySubsector,
    pairs: pd.DataFrame,
    process_heat_pairs: pd.DataFrame,
    missing_data_behavior: ValidationBehavior,
):
    """
    Log the provinces where `subsector`, asked to be process heat, is built as fuel
    mix; report it with `missing_data_behavior` if that is every province.
    """
    provinces = pairs.loc[pairs["subsector"].isin([subsector]), "province"].to_list()
    built = set(
        process_heat_pairs.loc[
            process_heat_pairs["subsector"].isin([subsector]), "province"
        ]
    )
    fallback = [p for p in provinces if p not in built]
    if not built:
        handle_validation_issue(
            f"{subsector.get_desc_name()} is asked to be modelled as process heat, but "
            + "no province of the run has process heat data for it; modelled as fuel "
            + "mix",
            missing_data_behavior,
        )
    elif fallback:
        logger.info(
            f"{subsector.get_desc_name()}: fuel mix in "
            + ", ".join(p.short() for p in fallback)
            + " (no process heat data)"
        )
