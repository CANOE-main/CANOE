"""
Configuration of the CANOE transportation sector, one TOML file per run (see
`configuration/transportation-default.toml`).

Every transportation demand (passenger-km, tonne-km, off-road energy) is served by
one class of vehicles, with existing technologies holding the stock of the existing
vintages and new technologies per powertrain (see `technology_catalog`). EV chargers
and H2 stations supply the vehicles. The catalog is fixed: the options below choose
how parameters are computed and which optional structures are written (survival
curves, range shares, embodied emissions, charging profile).
"""

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, model_validator

from canoe.common import (
    CANOEModule,
    CANOEModuleOutput,
    CANOEProvince,
    CANOESector,
    GoldConnectorConfig,
    naming,
)
from canoe.common.gdp import CERScenario, GDPProjectionPoint
from canoe.common.validation import ValidationBehavior
from canoe.transportation.build import build_transportation
from canoe.transportation.technology_catalog import RangeRepresentation

from ..common.module_inheritance import InheritsFromBase, inherit
from ..initializer import CANOEBaseConfig


class BeyondObservedYears(StrEnum):
    """How CEUD series are extended past their last observed year, up to the base
    year of the existing stock."""

    Constant = "constant"
    """Repeat the last observed value."""

    Extrapolated = "extrapolated"
    """Extend the historical trend."""


class CarDemandProjection(StrEnum):
    """How the passenger-km of cars are projected."""

    GDPIndexed = "gdp indexed"
    """With the GDP index, as every other demand."""

    Extrapolated = "extrapolated"
    """With the historical growth rate of car passenger-km (2013 onward, without
    2020 and 2021); passenger light trucks take the rest of the GDP-indexed
    projection of cars and passenger light trucks together."""


class ATBTrajectory(StrEnum):
    """Technology trajectory of the NREL Transportation ATB."""

    Mid = "Mid"
    """Moderate technology improvement."""
    Advanced = "Advanced"
    """Fast technology improvement."""
    Conservative = "Conservative"
    """Slow technology improvement."""
    Constant = "Constant"
    """Today's technology, no improvement."""


class SurvivalSource(StrEnum):
    """Source of the survival curves of cars, light trucks and trucks."""

    MOVES = "moves"
    """EPA MOVES6 survival rates (cars, light trucks, heavy-duty vehicles)."""

    NHTSAAndNEMS = "nhtsa nems"
    """NHTSA CAFE survival (cars, light trucks, class 2b/3) and EIA NEMS scrappage
    (classes 7-8)."""


class EmbodiedMaterials(StrEnum):
    """GREET vehicle-cycle materials of the light-duty vehicles."""

    Conventional = "conventional"
    """Conventional materials."""
    Lightweight = "lightweight"
    """Lightweight materials."""


class ChargingProfile(StrEnum):
    """Travel behaviour behind the hourly profile of the light-duty chargers (RAMP
    mobility simulation of Ontario BEVs, 2018 weather)."""

    NHTS = "nhts"
    """US National Household Travel Survey."""
    TTS = "tts"
    """Ontario Greater Golden Horseshoe Transportation Tomorrow Survey."""


class MediumTruckClassSource(StrEnum):
    """Source of the shares of the medium-truck GVWR classes."""

    MTO = "mto"
    """Ontario MTO registrations by gross weight (classes 2b to 7). Ontario only."""
    Wards = "wards"
    """Wards Intelligence national sales shares, 2020 (classes 3 to 7)."""


class SourceYears(BaseModel):
    """
    Years of the data sources, `[source_years]` in TOML.

    >>> SourceYears(ceud=2023, mto_vehicle_population=2025)
    SourceYears(ceud=2023, mto_vehicle_population=2025)
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    ceud: int
    """Last year of the NRCan CEUD transportation tables read (activity, stock,
    sales, energy use): the base year of the demands."""

    mto_vehicle_population: int
    """Year of the Ontario MTO vehicle population reports (class mix, ages, medium
    truck weights)."""


class LifetimesConfig(BaseModel):
    """Lifetimes of the road vehicles, `[lifetimes]` in TOML."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    survival_curves: bool = False
    """Write the survival curves of cars, light trucks and trucks
    (`lifetime_survival_curve`), with the existing stock as surviving cohorts;
    otherwise each class has a fixed lifetime, the median of its curve."""

    survival_source: SurvivalSource = SurvivalSource.MOVES
    """Source of the survival curves (and of the medians)."""

    tail_survival_threshold: float = Field(default=0.005, gt=0, lt=1)
    """Past the end of the source curve, vehicles keep retiring at its last rate
    until this share survives; the share is 0 the next year."""

    survival_curve_max_age: int | None = Field(default=None, gt=0)
    """Age at which no vehicle survives, if earlier than the tail gives."""


class ChargersConfig(BaseModel):
    """EV chargers, `[chargers]` in TOML."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    light_duty_evs_per_port: float = Field(default=1.0, gt=0)
    """Light-duty electric vehicles per charger port, for the existing chargers."""

    medium_heavy_duty_evs_per_port: float = Field(default=1.5, gt=0)
    """Medium- and heavy-duty electric vehicles per charger port, for the existing
    chargers."""

    charging_profile: ChargingProfile | None = ChargingProfile.NHTS
    """Hourly profile of the light-duty chargers; None writes none (they are then
    limited only by their annual utilisation)."""


class EmbodiedEmissionsConfig(BaseModel):
    """
    Vehicle-cycle emissions of the new road vehicles (GREET), `[embodied_emissions]`
    in TOML. Written if and only if the table is present.
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    materials: EmbodiedMaterials = EmbodiedMaterials.Conventional
    """Materials of the light-duty vehicles."""


class ProxiesConfig(BaseModel):
    """
    Whose data each province uses where a source doesn't cover every province,
    `[proxies]` in TOML.

    Examples
    --------
    >>> proxies = ProxiesConfig(fuel_shares={"AB": "CA"})
    >>> proxies.fuel_shares
    {<CANOEProvince.ALBERTA: 'Alberta'>: 'CA'}
    >>> ProxiesConfig(light_duty_class_mix="QC")
    Traceback (most recent call last):
    ...
    pydantic_core._pydantic_core.ValidationError: 1 validation error for ProxiesConfig
      Value error, light_duty_class_mix: only Ontario has data (MTO), got QC [type=value_error, input_value={'light_duty_class_mix': 'QC'}, input_type=dict]
    ...
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    light_duty_class_mix: CANOEProvince = CANOEProvince.ONTARIO
    """Province whose registrations (MTO Report A) give every province the mix of
    vehicle size classes of cars and light trucks. Only Ontario has data."""

    vehicle_ages: CANOEProvince = CANOEProvince.ONTARIO
    """Province whose registrations by age (MTO Report 5) give every province the
    ages of the existing vehicles. Only Ontario has data."""

    charging_profile: CANOEProvince = CANOEProvince.ONTARIO
    """Province whose charging profile every province takes. Only Ontario has
    data."""

    medium_truck_classes: dict[CANOEProvince, MediumTruckClassSource] = {
        CANOEProvince.ONTARIO: MediumTruckClassSource.MTO
    }
    """Source of the medium-truck class shares by province; provinces not listed use
    `medium_truck_classes_default`."""

    medium_truck_classes_default: MediumTruckClassSource = MediumTruckClassSource.Wards
    """Source of the medium-truck class shares of the provinces not listed."""

    fuel_shares: dict[CANOEProvince, Literal["CA"] | CANOEProvince] = {
        CANOEProvince.ALBERTA: "CA",
        CANOEProvince.NEWFOUNDLAND_AND_LABRADOR: "CA",
    }
    """Province (or "CA", Canada) whose StatCan registrations by fuel give the fuel
    shares of the existing stock, for provinces whose own data is suppressed; the
    others use their own."""

    zev_rebate_min_vehicles: int = Field(default=100, ge=0)
    """Transport Canada iZEV rebates: a province with fewer BEVs or PHEVs than this
    uses the national records for their efficiency."""

    @model_validator(mode="after")
    def _check_available(self) -> Self:
        for name in ("light_duty_class_mix", "vehicle_ages", "charging_profile"):
            province: CANOEProvince = getattr(self, name)
            if province is not CANOEProvince.ONTARIO:
                raise ValueError(
                    f"{name}: only Ontario has data (MTO), got {province.short()}"
                )
        sources = [*self.medium_truck_classes.items()]
        mto = [p.short() for p, s in sources if s is MediumTruckClassSource.MTO]
        if any(p != "ON" for p in mto):
            raise ValueError(
                f"medium_truck_classes: MTO covers Ontario only, got {mto}"
            )
        return self


class CANOETransportationConfig(InheritsFromBase, CANOEModule):
    """
    Transportation sector, `module_name = "transportation"`.

    Fields marked as inherited take their value from `[compiler.base]` unless set in
    the sector TOML.
    """

    model_config = ConfigDict(  # pyright: ignore[reportUnannotatedClassAttribute]
        extra="forbid", arbitrary_types_allowed=True, use_attribute_docstrings=True
    )

    module_name: Literal["transportation"]
    """Selects this sector in the pipeline."""

    # Fields inherited as-is need no entry here; only renames/derivations do.
    _INHERIT_RESOLVERS: ClassVar[dict[str, Callable[[CANOEBaseConfig], Any]]] = {
        "database_file": lambda base: Path(base.db_output_dir),
        "demand_projection_point": lambda base: base.gdp_projection_point,
    }

    # Identity
    data_version: str = inherit()
    """Version in the data set codes (e.g. TRPHR003). Inherited."""

    # File paths
    database_file: Path = inherit()
    """Database written to. Inherited from `db_output_dir`."""

    data_cache_config: GoldConnectorConfig = inherit()
    """Location and date of the data lake cache. Inherited."""

    # Model scope
    future_periods: list[int] = inherit()
    """Model periods, the ones written. Inherited."""

    existing_periods: list[int] = inherit()
    """Existing periods, the vintages the existing stock is binned into. Inherited."""

    period_step: int = inherit()
    """Length of the last period and years between existing vintages. Inherited."""

    provinces: list[CANOEProvince] = inherit()
    """Regions written. Inherited."""

    source_years: SourceYears
    """Years of the data sources."""

    # Demand projections
    demand_projection_point: GDPProjectionPoint = inherit()
    """Year of each period at which the demand driver is read. Inherited from
    `gdp_projection_point`."""

    gdp_scenario: CERScenario = inherit()
    """CER scenario of the GDP projections. Inherited."""

    car_demand: CarDemandProjection = CarDemandProjection.GDPIndexed
    """How the passenger-km of cars are projected."""

    beyond_observed_years: BeyondObservedYears = BeyondObservedYears.Constant
    """How CEUD series are extended past `source_years.ceud`."""

    # Technologies
    atb_efficiency_trajectory: ATBTrajectory = ATBTrajectory.Mid
    """ATB trajectory of the efficiencies of the new vehicles."""

    atb_cost_trajectory: ATBTrajectory = ATBTrajectory.Mid
    """ATB trajectory of the costs of the new vehicles."""

    range_representation: RangeRepresentation = RangeRepresentation.NewCapacityShares
    """How new light-duty BEVs and PHEVs are represented."""

    lifetimes: LifetimesConfig = LifetimesConfig()
    """Lifetimes of the road vehicles."""

    chargers: ChargersConfig = ChargersConfig()
    """EV chargers."""

    embodied_emissions: EmbodiedEmissionsConfig | None = None
    """Vehicle-cycle emissions of the new road vehicles; none if the table is
    absent."""

    proxies: ProxiesConfig = ProxiesConfig()
    """Whose data each province uses where a source doesn't cover them all."""

    # Costs
    model_currency_year: int = inherit()
    """Year of the Canadian dollars the costs are written in. Inherited."""

    # Existing stock
    existing_capacity_tolerance: float = Field(default=0.001, ge=0)
    """Existing capacity below this (k vehicles, Gpkm/y or Gtkm/y, GW) is left
    out."""

    # Runtime switches
    validation_behavior: ValidationBehavior = "error"
    """What to do when the database lacks the periods, regions or time slices this
    sector needs."""

    missing_data_behavior: ValidationBehavior = "warning"
    """What to do when data the sector needs is missing."""

    @override
    def get_dataset_code(self) -> str:
        return naming.get_dataset_code(
            sector=CANOESector.Transportation,
            resolution_str="HR",
            version_code=self.data_version,
            province=None,
        )

    @override
    def run(self) -> CANOEModuleOutput:
        return build_transportation(self)
