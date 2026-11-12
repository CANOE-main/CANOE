"""
Temoa objects of the transportation sector.

Takes the parameters computed in `build.py` (tidy frames, see each function) and
turns them into `canoe_objects` entities. Nothing in here touches the database; the
caller decides when to `.build()` the returned entities, or builds them all, in
order, with `TransportationEntities.build`.

The demands, the vehicle technologies of the catalog (`VehicleTechnology`) and the
off-road energy pass-through (`T_OFF`), gathered in `TransportationEntities` with
the commodities they take and the fuel imports they need.
"""

from dataclasses import dataclass
from sqlite3 import Connection

import pandas as pd
from canoe_schema.v4_0 import CommodityTypeCode

from canoe.canoe_objects.array_types import (
    RegionalValuesArray,
    RegionVintageArray,
    RegionVintagePeriodArray,
)
from canoe.canoe_objects.commodity import FuelCommodityEntity, PhysicalCommodityEntity
from canoe.canoe_objects.demand import DemandEntity, DemandSeriesArray
from canoe.canoe_objects.fuel_imports import declare_fuel_imports
from canoe.canoe_objects.technology import TechnologyEntity
from canoe.common import CANOEFuel, CANOEFuelImport, CANOEProvince, CANOESector
from canoe.common.naming import DatasetIdentifier, get_fuel_commodity_in_sector

from .technology_catalog import (
    Infrastructure,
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
    `region` (`CANOEProvince`), `transport_class` (`TransportClass`) and, but for
    `lifetime`, `powertrain` (`Powertrain`) and `vintage`. Rows of existing vintages
    belong to the existing technologies (`-EXS`), rows of model periods to the new
    ones (`-NEW`).

    Parameters
    ----------
    efficiency : pd.DataFrame
        Column `efficiency`: activity (in the demand units of the class) per PJ of
        input.
    existing_capacity : pd.DataFrame
        Column `capacity`, in the capacity units of the class (see
        `TransportClass.capacity_units`); existing vintages only.
    lifetime : pd.DataFrame
        Columns `region`, `transport_class` and `lifetime` (years), the same for every
        powertrain, existing and new.
    investment_cost : pd.DataFrame
        Column `cost`: M$ per unit of capacity; model periods only.
    variable_cost : pd.DataFrame
        Columns `period` and `cost`: M$ per unit of activity; periods while the
        vintage is alive. A technology without rows has no variable cost.
    efficiency_notes, existing_capacity_notes, lifetime_notes, investment_cost_notes,
    variable_cost_notes : str
        Notes of the rows of each parameter.
    """

    efficiency: pd.DataFrame
    existing_capacity: pd.DataFrame
    lifetime: pd.DataFrame
    investment_cost: pd.DataFrame
    variable_cost: pd.DataFrame
    efficiency_notes: str
    existing_capacity_notes: str
    lifetime_notes: str
    investment_cost_notes: str
    variable_cost_notes: str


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
    with the same efficiency.

    An existing technology has the existing vintages and is written in the regions
    where it has existing capacity; a new technology has the model periods as
    vintages and an investment cost, and is written in the regions with an
    efficiency. Rows of `parameters` in other regions are ignored; None if no region
    is left.

    params:
    - parameters: see `VehicleParameters`; only the rows of `technology` are read.
      Not modified.
    - existing_periods: vintages of the existing technologies
    - model_periods: vintages of the new technologies, and periods of the variable
      costs

    Raises
    ------
    ValueError
        If the technology has no lifetime in its regions (Temoa would silently use
        its default lifetime).
    """
    transport_class = technology.transport_class
    vintages = existing_periods if technology.existing else model_periods

    # NOTE: enum columns are filtered with `isin` (see `build_demand`)
    def rows_of(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[
            frame["transport_class"].isin([transport_class])
            & frame["powertrain"].isin([technology.powertrain])
            & frame["vintage"].isin(vintages)
        ]

    efficiency = rows_of(parameters.efficiency)
    if technology.existing:
        capacity = rows_of(parameters.existing_capacity)
        capacity = capacity.loc[capacity["capacity"] > 0]
        present = set(capacity["region"])
    else:
        capacity = None
        present = set(efficiency["region"])
    regions = [p for p in provinces if p in present]
    if not regions:
        return None

    def in_regions(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["region"].isin(regions)]

    efficiency = in_regions(efficiency)
    lifetime = in_regions(
        parameters.lifetime.loc[
            parameters.lifetime["transport_class"].isin([transport_class])
        ]
    )
    if lifetime.empty:
        raise ValueError(f"{technology.name()}: no lifetime")
    variable_cost = in_regions(rows_of(parameters.variable_cost))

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
                in_regions(rows_of(parameters.investment_cost)),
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
    demands, the commodities the technologies take (the sector's fuels and the
    outputs of chargers and H2 stations), then the technologies.
    """

    demands: list[DemandEntity]
    vehicles: list[TechnologyEntity]
    offroad_energy: TechnologyEntity | None
    data_id: DatasetIdentifier

    def technology_entities(self) -> list[TechnologyEntity]:
        """Every technology written, in build order"""
        offroad = [self.offroad_energy] if self.offroad_energy is not None else []
        return [*self.vehicles, *offroad]

    def fuel_imports(self) -> list[CANOEFuelImport]:
        """
        The fuels the technologies take, where they take them, for the fuel module
        (and the electricity module, for electricity) to supply.
        """
        return declare_fuel_imports(
            CANOESector.Transportation, self.technology_entities()
        )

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
        inputs = {i for t in self.technology_entities() for i in t.inputs}
        for infrastructure in Infrastructure:
            if infrastructure.output_commodity() in inputs:
                PhysicalCommodityEntity(
                    name=infrastructure.output_commodity(),
                    description=infrastructure.output_description(),
                    data_id=self.data_id,
                ).build(db_conn)
        for technology in self.technology_entities():
            technology.build(db_conn)
