"""
Temoa objects of the transportation sector.

Takes the parameters computed in `build.py` (tidy frames, see each function) and
turns them into `canoe_objects` entities. Nothing in here touches the database; the
caller decides when to `.build()` the returned entities, or builds them all, in
order, with `TransportationEntities.build`.

The demands, the vehicle technologies of the catalog (`VehicleTechnology`), the
chargers and H2 stations that supply them (`InfrastructureTechnology`) and the
off-road energy pass-through (`T_OFF`), gathered in `TransportationEntities` with
the commodities they take and the fuel imports they need.
"""

from dataclasses import dataclass
from sqlite3 import Connection

import pandas as pd
from canoe_schema.v4_0 import CommodityTypeCode, OperatorCode

from canoe.canoe_objects.array_types import (
    RegionalValuesArray,
    RegionPeriodArray,
    RegionSeasonArray,
    RegionSeasonTodArray,
    RegionVintageAgeArray,
    RegionVintageArray,
    RegionVintagePeriodArray,
)
from canoe.canoe_objects.commodity import AnnualCommodityEntity, FuelCommodityEntity
from canoe.canoe_objects.demand import DemandEntity, DemandSeriesArray
from canoe.canoe_objects.fuel_imports import declare_fuel_imports
from canoe.canoe_objects.technology import TechnologyEntity
from canoe.canoe_objects.technology_group import TechnologyGroupEntity
from canoe.common import (
    CANOEEmission,
    CANOEEmissionDeclaration,
    CANOEFuel,
    CANOEFuelImport,
    CANOEProvince,
    CANOESector,
)
from canoe.common.naming import (
    DatasetIdentifier,
    get_emission_commodity_name,
    get_fuel_commodity_in_sector,
)

from .technology_catalog import (
    Infrastructure,
    InfrastructureTechnology,
    Powertrain,
    RangeGroup,
    TransportClass,
    TransportDemand,
    VehicleTechnology,
    offroad_technology_name,
)


def build_demand(
    demand: TransportDemand,
    demands: pd.DataFrame,
    provinces: list[CANOEProvince],
    model_periods: list[int],
    notes: str,
    data_id: DatasetIdentifier,
) -> DemandEntity | None:
    """
    The demand `demand`, in its units (see `TransportDemand.units`), annual (no
    distribution over time slices: every technology serving it is annual).

    Rows are written where the demand is positive; None if it is nowhere.

    params:
    - demands: one row per (region, period, demand) with columns `region`
      (`CANOEProvince`), `period`, `demand` (`TransportDemand`) and `value`; only the
      rows of `demand` are read. Not modified.
    - notes: notes of the demand rows
    """
    # NOTE: enum columns are filtered with `isin`: with pandas 3 `str` columns,
    # `== TransportDemand.X` compares against str(TransportDemand.X) and may not match
    rows = demands.loc[demands["demand"].isin([demand]) & (demands["value"] > 0)]
    if rows.empty:
        return None
    return DemandEntity(
        name=demand.commodity(),
        commodity_description=f"transportation demand: {demand.description()}",
        unit=demand.units(),
        data_id=data_id,
    ).with_demand_series(
        DemandSeriesArray(region=provinces, period=model_periods).fill_from_df(
            rows, dims=["region", "period"], value_col="value"
        ),
        notes=notes,
    )


@dataclass(frozen=True)
class VehicleParameters:
    """
    Parameters of vehicle technologies (any number of them), one long frame per
    parameter, and the notes of each parameter's rows. Every frame has the columns
    `region` (`CANOEProvince`) and `transport_class` (`TransportClass`); those by
    technology also `powertrain` (`Powertrain`) and `vintage`. Rows of existing
    vintages belong to the existing technologies (`-EXS`), rows of model periods to
    the new ones (`-NEW`).

    Parameters
    ----------
    efficiency : pd.DataFrame
        By technology, column `efficiency`: activity (in the demand units of the
        class) per PJ of input, the same for every input.
    existing_capacity : pd.DataFrame
        By technology, column `capacity`, in the capacity units of the class (see
        `TransportClass.capacity_units`); existing vintages only.
    lifetime : pd.DataFrame
        By class and powertrain (columns `region`, `transport_class`, `powertrain`),
        column `lifetime` (years), the same for existing and new vintages.
    capacity_to_activity : pd.DataFrame
        By class, column `capacity_to_activity`: activity per unit of capacity and
        year (road vehicles: per thousand vehicles). Required for road vehicles;
        without rows, other classes get Temoa's default (1).
    capacity_factor : pd.DataFrame
        By class, column `factor` (0-1): the exact share of the yearly
        capacity-to-activity the vehicles deliver, the same for every powertrain and
        vintage. Required for road vehicles.
    input_split : pd.DataFrame
        Columns `region`, `transport_class`, `powertrain`, `period`, `fuel`
        (`CANOEFuel`) and `share` (0-1): the exact annual share of each fuel in the
        inputs of powertrains with several fuels (plug-in hybrids), which require
        it, in the model periods.
    investment_cost : pd.DataFrame
        By technology, column `cost`: M$ per unit of capacity; model periods only.
    variable_cost : pd.DataFrame
        By technology, columns `period` and `cost`: M$ per unit of activity; periods
        while the vintage is alive. A technology without rows has no variable cost.
    embodied_emission : pd.DataFrame
        By technology, columns `emission` (`CANOEEmission`) and `value`: kt emitted
        to build a unit of capacity (the vehicle cycle), counted on new capacity
        only, so model periods only. Only the gases: the central emissions step adds
        the CO2 equivalent. A technology without rows has none.
    survival_curve : pd.DataFrame
        By technology, columns `age` (years since the vintage) and `fraction` (0-1):
        the share of the vintage's capacity that survives at each age, starting at 1
        at age 0 and ending at 0 (see `TechnologyEntity.with_survival_curve`). The
        vintages with a curve retire along it instead of at the lifetime; existing
        vintages too, so their existing capacity is then the capacity installed, not
        the one surviving. A technology without rows has no curve; rows of
        (region, vintage)s without an efficiency are ignored.
    efficiency_notes, existing_capacity_notes, lifetime_notes,
    capacity_to_activity_notes, capacity_factor_notes, input_split_notes,
    investment_cost_notes, variable_cost_notes, embodied_emission_notes,
    survival_curve_notes : str
        Notes of the rows of each parameter.
    """

    efficiency: pd.DataFrame
    existing_capacity: pd.DataFrame
    lifetime: pd.DataFrame
    capacity_to_activity: pd.DataFrame
    capacity_factor: pd.DataFrame
    input_split: pd.DataFrame
    investment_cost: pd.DataFrame
    variable_cost: pd.DataFrame
    embodied_emission: pd.DataFrame
    survival_curve: pd.DataFrame
    efficiency_notes: str
    existing_capacity_notes: str
    lifetime_notes: str
    capacity_to_activity_notes: str
    capacity_factor_notes: str
    input_split_notes: str
    investment_cost_notes: str
    variable_cost_notes: str
    embodied_emission_notes: str
    survival_curve_notes: str


# NOTE: enum columns are filtered with `isin` (see `build_demand`)
def rows_of_class(frame: pd.DataFrame, transport_class: TransportClass) -> pd.DataFrame:
    """Rows of `frame` of `transport_class`."""
    return frame.loc[frame["transport_class"].isin([transport_class])]


def rows_of_powertrain(
    frame: pd.DataFrame, transport_class: TransportClass, powertrain: Powertrain
) -> pd.DataFrame:
    """Rows of `frame` of `powertrain` in `transport_class`, any vintage."""
    frame = rows_of_class(frame, transport_class)
    return frame.loc[frame["powertrain"].isin([powertrain])]


def rows_of_technology(
    frame: pd.DataFrame, technology: VehicleTechnology, vintages: list[int]
) -> pd.DataFrame:
    """Rows of `frame` of `technology` (its class and powertrain) in `vintages`."""
    frame = rows_of_powertrain(frame, technology.transport_class, technology.powertrain)
    return frame.loc[frame["vintage"].isin(vintages)]


def rows_in_regions(frame: pd.DataFrame, regions: list[CANOEProvince]) -> pd.DataFrame:
    """Rows of `frame` in `regions`."""
    return frame.loc[frame["region"].isin(regions)]


def in_vintages_of(frame: pd.DataFrame, efficiency: pd.DataFrame) -> pd.DataFrame:
    """
    `frame` (by region, no vintage) repeated for each (region, vintage) of
    `efficiency`: Temoa rejects parameters of vintages a technology doesn't have.
    """
    vintages = efficiency[["region", "vintage"]].drop_duplicates()
    return vintages.merge(frame, on="region")


def build_vehicle_technology(
    technology: VehicleTechnology,
    parameters: VehicleParameters,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> TechnologyEntity | None:
    """
    The vehicle technology `technology`: annual, with limited capacity and a
    lifetime, taking each of its inputs (see `VehicleTechnology.input_commodities`)
    with the same efficiency. Road vehicles also have a capacity to activity
    (capacity in thousand vehicles) and an exact annual capacity factor in every
    vintage; powertrains with several fuels (plug-in hybrids) an exact annual split
    of their inputs.

    An existing technology has the existing vintages and is written in the regions
    where it has existing capacity; a new technology has the model periods as
    vintages and an investment cost, and is written in the regions with an
    efficiency. Rows of `parameters` in other regions are ignored; None if no region
    is left. Vintages with a survival curve retire along it; the lifetime still
    holds for the others.

    params:
    - parameters: see `VehicleParameters`; only the rows of `technology` are read.
      Not modified.
    - existing_periods: vintages of the existing technologies
    - model_periods: vintages of the new technologies, and periods of the variable
      costs and input splits

    Raises
    ------
    ValueError
        If, in its regions, the technology has no lifetime (Temoa would silently use
        its default lifetime), a road vehicle no capacity to activity or capacity
        factor, or a powertrain with several fuels no input split.
    """
    transport_class = technology.transport_class
    vintages = existing_periods if technology.existing else model_periods

    efficiency = rows_of_technology(parameters.efficiency, technology, vintages)
    if technology.existing:
        capacity = rows_of_technology(
            parameters.existing_capacity, technology, vintages
        )
        capacity = capacity.loc[capacity["capacity"] > 0]
        present = set(capacity["region"])
    else:
        capacity = None
        present = set(efficiency["region"])
    regions = [p for p in provinces if p in present]
    if not regions:
        return None

    efficiency = rows_in_regions(efficiency, regions)
    lifetime = rows_in_regions(
        rows_of_powertrain(parameters.lifetime, transport_class, technology.powertrain),
        regions,
    )
    capacity_to_activity = rows_in_regions(
        rows_of_class(parameters.capacity_to_activity, transport_class), regions
    )
    capacity_factor = rows_in_regions(
        rows_of_class(parameters.capacity_factor, transport_class), regions
    )
    input_split = rows_in_regions(
        rows_of_powertrain(
            parameters.input_split, transport_class, technology.powertrain
        ),
        regions,
    )
    variable_cost = rows_in_regions(
        rows_of_technology(parameters.variable_cost, technology, vintages), regions
    )
    embodied_emission = rows_in_regions(
        rows_of_technology(parameters.embodied_emission, technology, vintages),
        regions,
    )
    # Only the vintages the technology has (Temoa rejects the others)
    survival_curve = rows_of_technology(
        parameters.survival_curve, technology, vintages
    ).merge(efficiency[["region", "vintage"]].drop_duplicates())
    fuels = technology.powertrain.fuels()
    # Several inputs need a split, or the model would choose the mix
    several_fuels = len(fuels) > 1
    missing = [
        name
        for name, frame, required in [
            ("lifetime", lifetime, True),
            ("capacity to activity", capacity_to_activity, transport_class.is_road()),
            ("capacity factor", capacity_factor, transport_class.is_road()),
            ("input split", input_split, several_fuels),
        ]
        if required and frame.empty
    ]
    if missing:
        raise ValueError(f"{technology.name()}: no {', '.join(missing)}")

    demand = transport_class.demand()
    capacity_units = transport_class.capacity_units()
    entity = TechnologyEntity(
        name=technology.name(),
        output_commodity=technology.output_commodity(),
        data_id=data_id,
        description=" - ".join(
            [
                transport_class.value,
                technology.powertrain.value,
                "existing" if technology.existing else "new",
            ]
        ),
        sector=CANOESector.Transportation,
    ).set_annual()
    for input_commodity in technology.input_commodities():
        entity = entity.with_efficiency(
            input_commodity,
            RegionVintageArray(regions, vintages).fill_from_df(
                efficiency, dims=["region", "vintage"], value_col="efficiency"
            ),
            notes=parameters.efficiency_notes,
            units=f"{demand.units()}/PJ",
        )
    entity = entity.with_lifetime(
        RegionalValuesArray(regions).fill_from_df(
            lifetime, dims=["region"], value_col="lifetime"
        ),
        notes=parameters.lifetime_notes,
    )
    if not survival_curve.empty:
        entity = entity.with_survival_curve(
            RegionVintageAgeArray(
                regions, vintages, sorted(set(survival_curve["age"]))
            ).fill_from_df(
                survival_curve,
                dims=["region", "vintage", "age"],
                value_col="fraction",
            ),
            notes=parameters.survival_curve_notes,
        )
    if not capacity_to_activity.empty:
        entity = entity.with_capacity_to_activity(
            RegionalValuesArray(regions).fill_from_df(
                capacity_to_activity, dims=["region"], value_col="capacity_to_activity"
            ),
            notes=parameters.capacity_to_activity_notes,
            units=f"{demand.units()}/{capacity_units}.y",
        )
    if not capacity_factor.empty:
        entity = entity.with_limit_annual_capacity_factor(
            RegionVintageArray(regions, vintages).fill_from_df(
                in_vintages_of(capacity_factor, efficiency),
                dims=["region", "vintage"],
                value_col="factor",
            ),
            operator=OperatorCode.E,
            notes=parameters.capacity_factor_notes,
        )
    for fuel in fuels if several_fuels else []:
        entity = entity.with_input_split(
            technology.input_commodity(fuel),
            RegionPeriodArray(regions, model_periods).fill_from_df(
                input_split.loc[input_split["fuel"].isin([fuel])],
                dims=["region", "period"],
                value_col="share",
            ),
            operator=OperatorCode.E,
            notes=parameters.input_split_notes,
        )
    if capacity is not None:
        entity = entity.with_existing_capacity(
            RegionVintageArray(regions, vintages).fill_from_df(
                capacity, dims=["region", "vintage"], value_col="capacity"
            ),
            notes=parameters.existing_capacity_notes,
            units=capacity_units,
        )
    else:
        entity = entity.with_investment_cost(
            RegionVintageArray(regions, vintages).fill_from_df(
                rows_in_regions(
                    rows_of_technology(
                        parameters.investment_cost, technology, vintages
                    ),
                    regions,
                ),
                dims=["region", "vintage"],
                value_col="cost",
            ),
            notes=parameters.investment_cost_notes,
            units=f"M$/{capacity_units}",
        )
    if not variable_cost.empty:
        entity = entity.with_variable_cost(
            RegionVintagePeriodArray(regions, vintages, model_periods).fill_from_df(
                variable_cost, dims=["region", "vintage", "period"], value_col="cost"
            ),
            notes=parameters.variable_cost_notes,
            units=f"M$/{demand.units()}",
        )
    for emission in CANOEEmission:
        rows = embodied_emission.loc[embodied_emission["emission"].isin([emission])]
        if rows.empty:
            continue
        entity = entity.with_embodied_emission(
            get_emission_commodity_name(emission),
            RegionVintageArray(regions, vintages).fill_from_df(
                rows, dims=["region", "vintage"], value_col="value"
            ),
            notes=parameters.embodied_emission_notes,
            units=f"kt/{capacity_units}",
        )
    return entity


def build_vehicle_technologies(
    technologies: list[VehicleTechnology],
    parameters: VehicleParameters,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> list[TechnologyEntity]:
    """
    The technologies of `technologies` written in some region, in order (see
    `build_vehicle_technology`); those without data anywhere are left out.
    """
    entities = [
        build_vehicle_technology(
            technology,
            parameters,
            provinces,
            existing_periods,
            model_periods,
            data_id,
        )
        for technology in technologies
    ]
    return [entity for entity in entities if entity is not None]


@dataclass(frozen=True)
class InfrastructureParameters:
    """
    Parameters of chargers and H2 stations, one long frame per parameter, and the
    notes of each parameter's rows. Every frame has the columns `region`
    (`CANOEProvince`) and `infrastructure` (`Infrastructure`); those by technology
    also `vintage`. Rows of existing vintages belong to the existing technologies
    (`-EXS`), rows of model periods to the new ones (`-NEW`).

    Parameters
    ----------
    efficiency : pd.DataFrame
        By technology, column `efficiency`: PJ supplied to the vehicles per PJ taken.
    existing_capacity : pd.DataFrame
        By technology, column `capacity`, in the capacity units of the
        infrastructure (see `Infrastructure.capacity_units`); existing vintages only.
    lifetime : pd.DataFrame
        By infrastructure, column `lifetime` (years), existing and new.
    capacity_to_activity : pd.DataFrame
        By infrastructure, column `capacity_to_activity`: PJ per unit of capacity
        and year. Required for chargers (capacity in GW); without rows, H2 stations
        get Temoa's default (1, capacity in PJ/y).
    capacity_factor : pd.DataFrame
        By infrastructure, columns `operator` (`OperatorCode`) and `factor` (0-1):
        limits of the annual capacity factor, the same for every vintage.
    seasonal_capacity_factor : pd.DataFrame
        By infrastructure, columns `region`, `season`, `operator` and `factor` (0-1):
        limits of the capacity factor over a season (a day), all vintages together
        (the light-duty chargers' floors, see `infrastructure.charging_seasonal_floors`).
    charging_profile : pd.DataFrame or None
        Columns `region`, `season`, `tod` and `factor` (0-1): the hourly capacity
        factor of the infrastructure that is not annual (light-duty chargers), the
        same for every vintage. None for no profile.
    investment_cost : pd.DataFrame
        By technology, column `cost`: M$ per unit of capacity; model periods only.
    fixed_cost : pd.DataFrame
        By technology, columns `period` and `cost`: M$ per unit of capacity and year;
        periods while the vintage is alive. A technology without rows has none.
    efficiency_notes, existing_capacity_notes, lifetime_notes,
    capacity_to_activity_notes, capacity_factor_notes, charging_profile_notes,
    investment_cost_notes, fixed_cost_notes : str
        Notes of the rows of each parameter.
    """

    efficiency: pd.DataFrame
    existing_capacity: pd.DataFrame
    lifetime: pd.DataFrame
    capacity_to_activity: pd.DataFrame
    capacity_factor: pd.DataFrame
    seasonal_capacity_factor: pd.DataFrame
    charging_profile: pd.DataFrame | None
    investment_cost: pd.DataFrame
    fixed_cost: pd.DataFrame
    efficiency_notes: str
    existing_capacity_notes: str
    lifetime_notes: str
    capacity_to_activity_notes: str
    capacity_factor_notes: str
    charging_profile_notes: str
    investment_cost_notes: str
    fixed_cost_notes: str


def rows_of_infrastructure(
    frame: pd.DataFrame, infrastructure: Infrastructure
) -> pd.DataFrame:
    """Rows of `frame` of `infrastructure`."""
    return frame.loc[frame["infrastructure"].isin([infrastructure])]


def rows_in_vintages(frame: pd.DataFrame, vintages: list[int]) -> pd.DataFrame:
    """Rows of `frame` in `vintages`."""
    return frame.loc[frame["vintage"].isin(vintages)]


def build_infrastructure_technology(
    technology: InfrastructureTechnology,
    parameters: InfrastructureParameters,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> TechnologyEntity | None:
    """
    The charger or H2 station technology `technology`: from the sector's
    electricity or hydrogen to the commodity the vehicles take (see
    `Infrastructure`), with limited capacity, a lifetime and annual capacity factor
    limits (the light-duty chargers' seasonal ones). Annual but for the light-duty
    chargers, which follow the charging profile, if any.

    An existing technology has the existing vintages, can retire early and is
    written in the regions where it has existing capacity; a new technology has the
    model periods as
    vintages and an investment cost, and is written in the regions with an
    efficiency. Rows of `parameters` in other regions are ignored; None if no region
    is left.

    params:
    - parameters: see `InfrastructureParameters`; only the rows of `technology` are
      read. Not modified.
    - existing_periods: vintages of the existing technologies
    - model_periods: vintages of the new technologies, and periods of the fixed
      costs

    Raises
    ------
    ValueError
        If, in its regions, the technology has no lifetime, or a charger no capacity
        to activity.
    """
    infrastructure = technology.infrastructure
    vintages = existing_periods if technology.existing else model_periods

    efficiency = rows_in_vintages(
        rows_of_infrastructure(parameters.efficiency, infrastructure), vintages
    )
    if technology.existing:
        capacity = rows_in_vintages(
            rows_of_infrastructure(parameters.existing_capacity, infrastructure),
            vintages,
        )
        capacity = capacity.loc[capacity["capacity"] > 0]
        present = set(capacity["region"])
    else:
        capacity = None
        present = set(efficiency["region"])
    regions = [p for p in provinces if p in present]
    if not regions:
        return None

    efficiency = rows_in_regions(efficiency, regions)
    lifetime = rows_in_regions(
        rows_of_infrastructure(parameters.lifetime, infrastructure), regions
    )
    capacity_to_activity = rows_in_regions(
        rows_of_infrastructure(parameters.capacity_to_activity, infrastructure),
        regions,
    )
    capacity_factor = rows_in_regions(
        rows_of_infrastructure(parameters.capacity_factor, infrastructure), regions
    )
    seasonal_factor = rows_in_regions(
        rows_of_infrastructure(parameters.seasonal_capacity_factor, infrastructure),
        regions,
    )
    fixed_cost = rows_in_regions(
        rows_in_vintages(
            rows_of_infrastructure(parameters.fixed_cost, infrastructure), vintages
        ),
        regions,
    )
    is_charger = infrastructure.input_fuel() is CANOEFuel.Electricity
    missing = [
        name
        for name, frame, required in [
            ("lifetime", lifetime, True),
            ("capacity to activity", capacity_to_activity, is_charger),
        ]
        if required and frame.empty
    ]
    if missing:
        raise ValueError(f"{technology.name()}: no {', '.join(missing)}")

    capacity_units = infrastructure.capacity_units()
    entity = (
        TechnologyEntity(
            name=technology.name(),
            output_commodity=infrastructure.output_commodity(),
            data_id=data_id,
            description=" - ".join(
                [
                    infrastructure.output_description(),
                    "existing" if technology.existing else "new",
                ]
            ),
            sector=CANOESector.Transportation,
        )
        .set_annual(infrastructure.is_annual())
        # Existing chargers can retire early: their capacity factor limits (annual,
        # or seasonal for the light-duty ones) force them to deliver (they can't sit idle), so without retirement a fleet
        # charging less than the existing chargers must deliver has no solution.
        # Only the existing technologies: they take no investment, so retirement
        # doesn't make building chargers look cheaper.
        .set_retirable(technology.existing)
        .with_efficiency(
            infrastructure.input_commodity(),
            RegionVintageArray(regions, vintages).fill_from_df(
                efficiency, dims=["region", "vintage"], value_col="efficiency"
            ),
            notes=parameters.efficiency_notes,
            units="PJ/PJ",
        )
        .with_lifetime(
            RegionalValuesArray(regions).fill_from_df(
                lifetime, dims=["region"], value_col="lifetime"
            ),
            notes=parameters.lifetime_notes,
        )
    )
    if not capacity_to_activity.empty:
        entity = entity.with_capacity_to_activity(
            RegionalValuesArray(regions).fill_from_df(
                capacity_to_activity, dims=["region"], value_col="capacity_to_activity"
            ),
            notes=parameters.capacity_to_activity_notes,
            units=f"PJ/{capacity_units}.y",
        )
    for operator in OperatorCode:
        factors = capacity_factor.loc[capacity_factor["operator"].isin([operator])]
        if factors.empty:
            continue
        entity = entity.with_limit_annual_capacity_factor(
            RegionVintageArray(regions, vintages).fill_from_df(
                in_vintages_of(factors, efficiency),
                dims=["region", "vintage"],
                value_col="factor",
            ),
            operator=operator,
            notes=parameters.capacity_factor_notes,
        )
    for operator in OperatorCode:
        floors = seasonal_factor.loc[seasonal_factor["operator"].isin([operator])]
        if floors.empty:
            continue
        entity = entity.with_limit_seasonal_capacity_factor(
            RegionSeasonArray(regions, sorted(set(floors["season"]))).fill_from_df(
                floors, dims=["region", "season"], value_col="factor"
            ),
            operator=operator,
            notes=parameters.capacity_factor_notes,
        )
    if not infrastructure.is_annual() and parameters.charging_profile is not None:
        profile = rows_in_regions(parameters.charging_profile, regions)
        entity = entity.with_capacity_factor(
            RegionSeasonTodArray(
                regions,
                sorted(set(profile["season"])),
                sorted(set(profile["tod"])),
            ).fill_from_df(
                profile, dims=["region", "season", "tod"], value_col="factor"
            ),
            notes=parameters.charging_profile_notes,
        )
    if capacity is not None:
        entity = entity.with_existing_capacity(
            RegionVintageArray(regions, vintages).fill_from_df(
                capacity, dims=["region", "vintage"], value_col="capacity"
            ),
            notes=parameters.existing_capacity_notes,
            units=capacity_units,
        )
    else:
        entity = entity.with_investment_cost(
            RegionVintageArray(regions, vintages).fill_from_df(
                rows_in_regions(
                    rows_in_vintages(
                        rows_of_infrastructure(
                            parameters.investment_cost, infrastructure
                        ),
                        vintages,
                    ),
                    regions,
                ),
                dims=["region", "vintage"],
                value_col="cost",
            ),
            notes=parameters.investment_cost_notes,
            units=f"M$/{capacity_units}",
        )
    if not fixed_cost.empty:
        entity = entity.with_fixed_cost(
            RegionVintagePeriodArray(regions, vintages, model_periods).fill_from_df(
                fixed_cost, dims=["region", "vintage", "period"], value_col="cost"
            ),
            notes=parameters.fixed_cost_notes,
            units=f"M$/{capacity_units}.y",
        )
    return entity


def build_infrastructure_technologies(
    technologies: list[InfrastructureTechnology],
    parameters: InfrastructureParameters,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> list[TechnologyEntity]:
    """
    The technologies of `technologies` written in some region, in order (see
    `build_infrastructure_technology`); those without data anywhere are left out.
    """
    entities = [
        build_infrastructure_technology(
            technology,
            parameters,
            provinces,
            existing_periods,
            model_periods,
            data_id,
        )
        for technology in technologies
    ]
    return [entity for entity in entities if entity is not None]


def build_range_group(
    group: RangeGroup,
    shares: pd.DataFrame,
    vehicles: list[TechnologyEntity],
    model_periods: list[int],
    notes: str,
    data_id: DatasetIdentifier,
) -> TechnologyGroupEntity | None:
    """
    The range group `group` (see `RangeGroup`): its members that were built, each
    with a lower bound (`ge`) on its share of the group's new capacity, in the
    regions where it is built. With bounds adding up to 1, they act as fixed shares.
    None if no member was built.

    params:
    - shares: columns `region`, `transport_class`, `powertrain` (the range
      variant), `vintage` (model periods) and `share` (0-1); only the rows of the
      group's members are read. Not modified.
    - vehicles: the vehicle technologies built (see `build_vehicle_technologies`)
    - notes: notes of the group and of the share rows
    """
    built = {vehicle.name: vehicle for vehicle in vehicles}
    members = [m for m in group.members() if m.name() in built]
    if not members:
        return None
    entity = TechnologyGroupEntity(
        group.name(),
        [m.name() for m in members],
        data_id,
        notes=f"new {group.family.value} of {group.transport_class.value}, by range",
    )
    for member in members:
        vehicle = built[member.name()]
        regions = vehicle.input_regions(vehicle.inputs[0])
        rows = rows_in_regions(
            rows_of_technology(shares, member, model_periods), regions
        )
        if rows.empty:
            continue
        entity = entity.with_limit_new_capacity_share(
            member.name(),
            RegionVintageArray(regions, model_periods).fill_from_df(
                rows, dims=["region", "vintage"], value_col="share"
            ),
            operator=OperatorCode.GE,
            notes=notes,
        )
    return entity


def build_offroad_energy(
    regions: list[CANOEProvince],
    model_periods: list[int],
    data_id: DatasetIdentifier,
) -> TechnologyEntity:
    """
    Off-road vehicles (`T_OFF`): the off-road energy demand is passed through from
    diesel with an efficiency of 1, in every model period. Annual, unlimited
    capacity, no lifetime or costs (as the previous module: Temoa's default lifetime
    applies).

    params:
    - regions: regions with an off-road demand
    """
    demand = TransportDemand.OffRoad
    return (
        TechnologyEntity(
            name=offroad_technology_name(),
            output_commodity=demand.commodity(),
            data_id=data_id,
            description="off-road vehicles - diesel pass-through",
            sector=CANOESector.Transportation,
        )
        .set_annual()
        .set_unlimited_capacity()
        .with_efficiency(
            get_fuel_commodity_in_sector(CANOESector.Transportation, CANOEFuel.Diesel),
            RegionVintageArray(regions, model_periods, fill=1.0),
            notes="Off-road energy demand, assumed to be diesel only",
            units=f"{demand.units()}/PJ",
        )
    )


@dataclass
class TransportationEntities:
    """
    Everything the transportation sector writes. `build` writes, in order: the
    demands, the commodities the technologies take or supply (the sector's fuels and
    the outputs of chargers and H2 stations), the technologies, then the range
    groups (their members must exist).
    """

    demands: list[DemandEntity]
    vehicles: list[TechnologyEntity]
    infrastructure: list[TechnologyEntity]
    offroad_energy: TechnologyEntity | None
    range_groups: list[TechnologyGroupEntity]
    data_id: DatasetIdentifier

    def technology_entities(self) -> list[TechnologyEntity]:
        """Every technology written, in build order"""
        offroad = [self.offroad_energy] if self.offroad_energy is not None else []
        return [*self.vehicles, *self.infrastructure, *offroad]

    def fuel_imports(self) -> list[CANOEFuelImport]:
        """
        The fuels the technologies take, where they take them, for the fuel module
        (and the electricity module, for electricity) to supply.
        """
        return declare_fuel_imports(
            CANOESector.Transportation, self.technology_entities()
        )

    def emissions(self) -> list[CANOEEmissionDeclaration]:
        """
        The gases the technologies emit (embodied emissions of new vehicles), for the
        central emissions step to check and convert to CO2 equivalent.
        """
        written = {
            commodity
            for technology in self.technology_entities()
            for commodity in technology.embodied_emissions
        }
        return [
            CANOEEmissionDeclaration(CANOESector.Transportation, emission)
            for emission in CANOEEmission
            if get_emission_commodity_name(emission) in written
        ]

    def build(self, db_conn: Connection):
        """
        Parameters
        ----------
        db_conn : Connection
            Open connection; the caller manages the transaction.
        """
        for demand in self.demands:
            demand.build(db_conn)
        for fuel_import in self.fuel_imports():
            FuelCommodityEntity(
                sector=CANOESector.Transportation,
                fuel=fuel_import.fuel,
                flag=CommodityTypeCode.P
                if fuel_import.fuel == CANOEFuel.Electricity
                else CommodityTypeCode.A,
                data_id=self.data_id,
            ).build(db_conn)
        # Charger and H2 station outputs balance over the year: the vehicles take them
        # flat across the year (annual technologies), while the light-duty chargers
        # deliver on the charging profile (pinned by their capacity factors), so an
        # hourly balance would force flat charging
        used = {c for t in self.technology_entities() for c in [*t.inputs, *t.outputs]}
        for infrastructure in Infrastructure:
            if infrastructure.output_commodity() in used:
                AnnualCommodityEntity(
                    name=infrastructure.output_commodity(),
                    description=infrastructure.output_description(),
                    data_id=self.data_id,
                ).build(db_conn)
        for technology in self.technology_entities():
            technology.build(db_conn)
        for group in self.range_groups:
            group.build(db_conn)
