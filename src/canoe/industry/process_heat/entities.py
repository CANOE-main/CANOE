"""
Temoa objects of the process heat route of the industry sector.

For each subsector `<SUB>` of the route (e.g. `STEEL`), in the provinces of the
route:

```
industry fuels ──I_<SUB>_NPH (fixed mix, eff. 1)───────────────▶ I_D_<SUB>_NPH
fossil fuel F  ──I_<SUB>_PH_<F> (existing capacity, ≤ share)──┐
I_elc          ──I_<SUB>_PH_ELC_<GRADE>_<DELIVERY> (≤ potential)┴──▶ I_D_<SUB>_PH
```

- `I_D_<SUB>_PH`: demand for useful process heat (PJ of heat delivered).
- `I_D_<SUB>_NPH`: the rest of the subsector's energy use, met by a fixed fuel mix
  technology like the one of the fuel mix route (see
  `entities.build_subsector_technology`).
- Fossil heat, one technology per fuel: the fuel's efficiency is the mix of its
  temperature grades, its existing capacity the heat it delivered in the base year.
- Electric heat, one technology per temperature grade and heat delivery, new
  capacity only, capped by the technical potential (`limit_activity`).
- The group `I_<SUB>_PH` holds the fossil and electric heat technologies; each
  fossil fuel's share of the group's activity (all the process heat) is limited by
  its base-year share, so electric heat can only replace fossil heat (with `le`).

Capacity is in GW of useful heat. Takes the parameters of the route (tidy frames,
see `ProcessHeatParameters`) and turns them into `canoe_objects` entities; nothing
in here decides which (province, subsector) is in the route (see
`representation.split_routes`) and nothing touches the database.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from sqlite3 import Connection

import pandas as pd
from canoe_schema.v4_0 import OperatorCode

from canoe.canoe_objects.array_types import (
    RegionalValuesArray,
    RegionPeriodArray,
    RegionVintageArray,
    RegionVintagePeriodArray,
)
from canoe.canoe_objects.commodity import FuelCommodityEntity
from canoe.canoe_objects.demand import DemandEntity
from canoe.canoe_objects.fuel_serving_tech import FuelServingTechnologyEntity
from canoe.canoe_objects.technology import TechnologyEntity
from canoe.canoe_objects.technology_group import TechnologyGroupEntity
from canoe.common import CANOEFuel, CANOEProvince, CANOESector
from canoe.common.naming import (
    DatasetIdentifier,
    get_commodity_name,
    get_fuel_commodity_in_sector,
)

from ..entities import (
    build_subsector_demand,
    build_subsector_technology,
    fuel_commodity_flag,
)
from ..subsectors import IndustrySubsector
from .heat import HeatDelivery, HeatGrade


@dataclass(frozen=True)
class ProcessHeatParameters:
    """
    Parameters of the process heat route, rows of its (region, subsector) pairs
    only. Columns `region` (`CANOEProvince`), `subsector` (`IndustrySubsector`),
    `fuel` (`CANOEFuel`), `grade` (`HeatGrade`) and `delivery` (`HeatDelivery`). A
    technology exists in a region where it has an efficiency.

    Attributes
    ----------
    heat_demand : pd.DataFrame
        region, period, subsector, demand (PJ of useful heat).
    nph_demand : pd.DataFrame
        region, period, subsector, demand (PJ of energy use).
    nph_splits : pd.DataFrame
        region, period, subsector, fuel, split (0-1): fuel mix of the non-process
        energy use.
    fossil_heat : pd.DataFrame
        region, subsector, fuel, vintage, efficiency (PJ/PJ), existing_capacity (GW;
        NaN for new vintages) and investment_cost (M$/GW; NaN for existing
        vintages).
    fossil_fixed_cost : pd.DataFrame
        region, subsector, fuel, vintage, period, fixed_cost (M$/GW-y); only the
        periods the vintage is alive.
    fossil_share : pd.DataFrame
        region, period, subsector, fuel, share (0-1) of the subsector's process heat.
    electric_heat : pd.DataFrame
        region, subsector, grade, delivery, vintage, efficiency (PJ/PJ) and
        investment_cost (M$/GW); vintages from the grade's first period.
    electric_fixed_cost : pd.DataFrame
        region, subsector, grade, delivery, vintage, period, fixed_cost (M$/GW-y);
        only the periods the vintage is alive.
    electric_potential : pd.DataFrame
        region, period, subsector, grade, delivery, potential (PJ of useful heat a
        year).
    lifetime : float
        Lifetime of the fossil and electric heat technologies (years).
    capacity_to_activity : float
        Useful heat a GW of capacity delivers in a year (PJ/GW-y).
    """

    heat_demand: pd.DataFrame
    nph_demand: pd.DataFrame
    nph_splits: pd.DataFrame
    fossil_heat: pd.DataFrame
    fossil_fixed_cost: pd.DataFrame
    fossil_share: pd.DataFrame
    electric_heat: pd.DataFrame
    electric_fixed_cost: pd.DataFrame
    electric_potential: pd.DataFrame
    lifetime: float
    capacity_to_activity: float


@dataclass(frozen=True)
class ProcessHeatNotes:
    """
    Notes of the rows of the process heat route.

    Attributes
    ----------
    heat_demand, nph_demand : str
        Source and projection of the process heat and non-process demands.
    nph_splits : str
        How the fuel mix of the non-process energy use is computed.
    fossil_efficiency, fossil_capacity, fossil_costs, fossil_shares : str
        Source of the fossil heat efficiencies, existing capacities, costs (and
        currency) and shares.
    electric_efficiency, electric_costs, electric_potential : str
        Source of the electric heat efficiencies, costs (and currency) and
        technical potentials.
    lifetime, capacity_to_activity : str
        Meaning of the lifetime and of the capacity-to-activity ratio.
    """

    heat_demand: str
    nph_demand: str
    nph_splits: str
    fossil_efficiency: str
    fossil_capacity: str
    fossil_costs: str
    fossil_shares: str
    electric_efficiency: str
    electric_costs: str
    electric_potential: str
    lifetime: str
    capacity_to_activity: str


def heat_demand_name(subsector: IndustrySubsector) -> str:
    """
    Process heat demand of a subsector.

    Examples
    --------
    >>> heat_demand_name(IndustrySubsector.IronAndSteel)
    'I_D_STEEL_PH'
    """
    return get_commodity_name(
        CANOESector.Industry, f"{subsector.short_desc()}_PH", is_demand=True
    )


def nph_demand_name(subsector: IndustrySubsector) -> str:
    """
    Non-process energy demand of a subsector.

    Examples
    --------
    >>> nph_demand_name(IndustrySubsector.IronAndSteel)
    'I_D_STEEL_NPH'
    """
    return get_commodity_name(
        CANOESector.Industry, f"{subsector.short_desc()}_NPH", is_demand=True
    )


def heat_group_name(subsector: IndustrySubsector) -> str:
    """
    Group of the process heat technologies of a subsector.

    Examples
    --------
    >>> heat_group_name(IndustrySubsector.IronAndSteel)
    'I_STEEL_PH'
    """
    return f"{CANOESector.Industry.get_tag()}_{subsector.short_desc()}_PH"


def fossil_heat_name(subsector: IndustrySubsector, fuel: CANOEFuel) -> str:
    """
    Fossil heat technology of a subsector and fuel.

    Examples
    --------
    >>> fossil_heat_name(IndustrySubsector.IronAndSteel, CANOEFuel.NaturalGas)
    'I_STEEL_PH_NG'
    """
    return f"{heat_group_name(subsector)}_{fuel.value}"


def electric_heat_name(
    subsector: IndustrySubsector, grade: HeatGrade, delivery: HeatDelivery
) -> str:
    """
    Electric heat technology of a subsector, temperature grade and heat delivery.

    Examples
    --------
    >>> electric_heat_name(
    ...     IndustrySubsector.IronAndSteel, HeatGrade.Medium, HeatDelivery.Boiler
    ... )
    'I_STEEL_PH_ELC_MED_BOILER'
    """
    return (
        f"{heat_group_name(subsector)}_{CANOEFuel.Electricity.value}_"
        + f"{grade.short_desc()}_{delivery.short_desc()}"
    )


def build_fossil_heat_technology(
    subsector: IndustrySubsector,
    fuel: CANOEFuel,
    params: ProcessHeatParameters,
    notes: ProcessHeatNotes,
    provinces: list[CANOEProvince],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> TechnologyEntity:
    """
    The fossil heat technology of `subsector` burning `fuel` (`I_<SUB>_PH_<FUEL>`),
    in the regions where it has an efficiency: existing capacity (existing
    vintages), investment costs (new vintages), fixed costs, lifetime and
    capacity-to-activity ratio.
    """
    keys = {"subsector": [subsector], "fuel": [fuel]}
    rows = _rows_of(params.fossil_heat, keys).dropna(subset=["efficiency"])
    fixed_costs = _rows_of(params.fossil_fixed_cost, keys)
    regions = [p for p in provinces if p in set(rows["region"])]
    vintages = sorted(set(rows["vintage"]))

    technology = (
        TechnologyEntity(
            name=fossil_heat_name(subsector, fuel),
            output_commodity=heat_demand_name(subsector),
            data_id=data_id,
            description=f"process heat of the {subsector.get_desc_name()} industry "
            + f"from {fuel.get_desc_name()}",
            sector=CANOESector.Industry,
        )
        .set_annual()
        .with_efficiency(
            get_fuel_commodity_in_sector(CANOESector.Industry, fuel),
            RegionVintageArray(regions, vintages).fill_from_df(
                rows, value_col="efficiency"
            ),
            notes=notes.fossil_efficiency,
            units="PJ/PJ",
        )
        .with_lifetime(
            RegionalValuesArray(regions, fill=params.lifetime), notes=notes.lifetime
        )
        .with_capacity_to_activity(
            RegionalValuesArray(regions, fill=params.capacity_to_activity),
            notes=notes.capacity_to_activity,
            units="PJ/GWy",
        )
    )
    existing = rows.dropna(subset=["existing_capacity"])
    if not existing.empty:
        technology = technology.with_existing_capacity(
            RegionVintageArray(regions, sorted(set(existing["vintage"]))).fill_from_df(
                existing, value_col="existing_capacity"
            ),
            notes=notes.fossil_capacity,
            units="GW",
        )
    new = rows.dropna(subset=["investment_cost"])
    if not new.empty:
        technology = technology.with_investment_cost(
            RegionVintageArray(regions, sorted(set(new["vintage"]))).fill_from_df(
                new, value_col="investment_cost"
            ),
            notes=notes.fossil_costs,
            units="M$/GW",
        )
    if not fixed_costs.empty:
        technology = technology.with_fixed_cost(
            RegionVintagePeriodArray(regions, vintages, model_periods).fill_from_df(
                fixed_costs, value_col="fixed_cost"
            ),
            notes=notes.fossil_costs,
            units="M$/GWy",
        )
    return technology


def build_electric_heat_technology(
    subsector: IndustrySubsector,
    grade: HeatGrade,
    delivery: HeatDelivery,
    params: ProcessHeatParameters,
    notes: ProcessHeatNotes,
    provinces: list[CANOEProvince],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> TechnologyEntity:
    """
    The electric heat technology of `subsector` for `grade` heat delivered by
    `delivery` (`I_<SUB>_PH_ELC_<GRADE>_<DELIVERY>`), in the regions where it has an
    efficiency: new capacity only, with investment and fixed costs, lifetime,
    capacity-to-activity ratio and its activity capped by the technical potential.
    """
    keys = {"subsector": [subsector], "grade": [grade], "delivery": [delivery]}
    rows = _rows_of(params.electric_heat, keys).dropna(subset=["efficiency"])
    fixed_costs = _rows_of(params.electric_fixed_cost, keys)
    potential = _rows_of(params.electric_potential, keys)
    regions = [p for p in provinces if p in set(rows["region"])]
    vintages = sorted(set(rows["vintage"]))

    technology = (
        TechnologyEntity(
            name=electric_heat_name(subsector, grade, delivery),
            output_commodity=heat_demand_name(subsector),
            data_id=data_id,
            description=f"{grade.value}-temperature process heat of the "
            + f"{subsector.get_desc_name()} industry from electricity "
            + f"({delivery.value})",
            sector=CANOESector.Industry,
        )
        .set_annual()
        .with_efficiency(
            get_fuel_commodity_in_sector(CANOESector.Industry, CANOEFuel.Electricity),
            RegionVintageArray(regions, vintages).fill_from_df(
                rows, value_col="efficiency"
            ),
            notes=notes.electric_efficiency,
            units="PJ/PJ",
        )
        .with_lifetime(
            RegionalValuesArray(regions, fill=params.lifetime), notes=notes.lifetime
        )
        .with_capacity_to_activity(
            RegionalValuesArray(regions, fill=params.capacity_to_activity),
            notes=notes.capacity_to_activity,
            units="PJ/GWy",
        )
        .with_investment_cost(
            RegionVintageArray(regions, vintages).fill_from_df(
                rows.dropna(subset=["investment_cost"]), value_col="investment_cost"
            ),
            notes=notes.electric_costs,
            units="M$/GW",
        )
    )
    if not fixed_costs.empty:
        technology = technology.with_fixed_cost(
            RegionVintagePeriodArray(regions, vintages, model_periods).fill_from_df(
                fixed_costs, value_col="fixed_cost"
            ),
            notes=notes.electric_costs,
            units="M$/GWy",
        )
    if not potential.empty:
        technology = technology.with_limit_activity(
            RegionPeriodArray(regions, model_periods).fill_from_df(
                potential, value_col="potential"
            ),
            OperatorCode.LE,
            notes=notes.electric_potential,
            units="PJ",
        )
    return technology


def build_heat_group(
    subsector: IndustrySubsector,
    fossil: list[TechnologyEntity],
    electric: list[TechnologyEntity],
    fossil_share: pd.DataFrame,
    fossil_share_operator: OperatorCode,
    provinces: list[CANOEProvince],
    model_periods: list[int],
    notes: str,
    data_id: DatasetIdentifier,
) -> TechnologyGroupEntity:
    """
    The group of the process heat technologies of `subsector` (`I_<SUB>_PH`), with
    the share of each fossil fuel in the group's activity limited with
    `fossil_share_operator`. Every technology of the group outputs the process heat
    demand, so the group's activity is all the process heat of the subsector.

    params:
    - fossil, electric: the fossil and electric heat technologies of `subsector`,
      see `build_fossil_heat_technology` and `build_electric_heat_technology`
    - fossil_share: see `ProcessHeatParameters.fossil_share`; only the rows of
      `subsector` are read. Not modified.
    """
    group = TechnologyGroupEntity(
        heat_group_name(subsector),
        [t.name for t in fossil + electric],
        data_id,
        notes=f"process heat technologies of the {subsector.get_desc_name()} industry",
    )
    for fuel in dict.fromkeys(fossil_share["fuel"]):
        rows = _rows_of(fossil_share, {"subsector": [subsector], "fuel": [fuel]})
        if rows.empty:
            continue
        group = group.with_limit_activity_share(
            fossil_heat_name(subsector, fuel),
            RegionPeriodArray(provinces, model_periods).fill_from_df(
                rows, value_col="share"
            ),
            fossil_share_operator,
            notes=notes,
        )
    return group


@dataclass
class ProcessHeatEntities:
    """
    The Temoa objects of the process heat route, in build order: the demands, the
    non-process technologies, the fuel commodities of the heat technologies, the
    heat technologies and their groups.
    """

    demands: list[DemandEntity]
    nph_technologies: list[FuelServingTechnologyEntity]
    fuel_commodities: list[FuelCommodityEntity]
    heat_technologies: list[TechnologyEntity]
    groups: list[TechnologyGroupEntity]

    @staticmethod
    def empty() -> "ProcessHeatEntities":
        """No object: no (province, subsector) is modelled as process heat"""
        return ProcessHeatEntities([], [], [], [], [])

    def build(self, db_conn: Connection):
        """
        Parameters
        ----------
        db_conn : Connection
            Open connection; the caller manages the transaction.
        """
        for demand in self.demands:
            demand.build(db_conn)
        for technology in self.nph_technologies:
            technology.build(db_conn)
        for commodity in self.fuel_commodities:
            commodity.build(db_conn)
        for technology in self.heat_technologies:
            technology.build(db_conn)
        for group in self.groups:
            group.build(db_conn)

    def technology_entities(self) -> list[TechnologyEntity]:
        """The technologies written, one `TechnologyEntity` each"""
        return [
            e for t in self.nph_technologies for e in t.to_technology_entities()
        ] + self.heat_technologies


def build_process_heat_entities(
    params: ProcessHeatParameters,
    notes: ProcessHeatNotes,
    nph_fuels_of: dict[IndustrySubsector, list[CANOEFuel]],
    provinces: list[CANOEProvince],
    model_periods: list[int],
    input_split_operator: OperatorCode,
    fossil_share_operator: OperatorCode,
    data_id: DatasetIdentifier,
) -> ProcessHeatEntities:
    """
    The objects of the process heat route, for each subsector with a positive process
    heat demand somewhere (see the module docstring).

    params:
    - params: parameters of the route
    - nph_fuels_of: inputs of each subsector's non-process technology, in order
    - input_split_operator: operator of the non-process input splits (the sector's)
    - fossil_share_operator: operator of the fossil shares of the process heat
    """
    demand = params.heat_demand
    subsectors = [
        s
        for s in IndustrySubsector
        if (demand["subsector"].isin([s]) & (demand["demand"] > 0)).any()
    ]

    demands: list[DemandEntity] = []
    nph_technologies: list[FuelServingTechnologyEntity] = []
    heat_technologies: list[TechnologyEntity] = []
    groups: list[TechnologyGroupEntity] = []
    # Fuels of the heat technologies, whose commodities are registered here (the
    # non-process technologies register their own)
    used_fuels: dict[CANOEFuel, None] = {}
    for subsector in subsectors:
        desc = subsector.get_desc_name()
        demands.append(
            build_subsector_demand(
                subsector,
                heat_demand_name(subsector),
                f"demand for {desc} process heat (useful heat)",
                params.heat_demand,
                provinces,
                model_periods,
                notes.heat_demand,
                data_id,
            )
        )

        # Non-process energy use: a fixed fuel mix, as in the fuel mix route
        has_nph = (
            params.nph_demand["subsector"].isin([subsector])
            & (params.nph_demand["demand"] > 0)
        ).any()
        if has_nph:
            demands.append(
                build_subsector_demand(
                    subsector,
                    nph_demand_name(subsector),
                    f"demand for {desc} energy other than process heat",
                    params.nph_demand,
                    provinces,
                    model_periods,
                    notes.nph_demand,
                    data_id,
                )
            )
            nph_technologies.append(
                build_subsector_technology(
                    subsector,
                    f"{subsector.short_desc()}_NPH",
                    nph_demand_name(subsector),
                    f"energy use of the {desc} industry other than process heat",
                    params.nph_splits,
                    nph_fuels_of[subsector],
                    provinces,
                    model_periods,
                    input_split_operator,
                    f"Dummy tech. Demand equal to {desc} energy use other than "
                    + "process heat",
                    notes.nph_splits,
                    data_id,
                )
            )

        # Process heat: fossil heat by fuel, electric heat by grade and delivery
        fuels = dict.fromkeys(
            _rows_of(params.fossil_heat, {"subsector": [subsector]})["fuel"]
        )
        fossil = [
            build_fossil_heat_technology(
                subsector, fuel, params, notes, provinces, model_periods, data_id
            )
            for fuel in fuels
        ]
        options = _rows_of(params.electric_heat, {"subsector": [subsector]})
        electric = [
            build_electric_heat_technology(
                subsector,
                grade,
                delivery,
                params,
                notes,
                provinces,
                model_periods,
                data_id,
            )
            for grade, delivery in dict.fromkeys(
                zip(options["grade"], options["delivery"])
            )
        ]
        heat_technologies += fossil + electric
        used_fuels |= dict.fromkeys(fuels)
        if electric:
            used_fuels[CANOEFuel.Electricity] = None
        groups.append(
            build_heat_group(
                subsector,
                fossil,
                electric,
                params.fossil_share,
                fossil_share_operator,
                provinces,
                model_periods,
                notes.fossil_shares,
                data_id,
            )
        )

    fuel_commodities = [
        FuelCommodityEntity(
            sector=CANOESector.Industry,
            fuel=fuel,
            flag=fuel_commodity_flag(fuel),
            data_id=data_id,
        )
        for fuel in used_fuels
    ]
    return ProcessHeatEntities(
        demands, nph_technologies, fuel_commodities, heat_technologies, groups
    )


def _rows_of(df: pd.DataFrame, values: Mapping[str, Sequence[object]]) -> pd.DataFrame:
    """
    The rows of `df` whose columns take the values given (e.g. `{"subsector":
    [IndustrySubsector.Cement]}`). Enum columns are filtered with `isin`: with pandas
    3 `str` columns, `==` compares against the member's name and never matches.
    """
    mask = pd.Series(True, index=df.index)
    for column, allowed in values.items():
        mask &= df[column].isin(allowed)
    return df.loc[mask]
