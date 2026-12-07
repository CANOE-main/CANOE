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
from canoe.common.projections import DemandProjectionPoint, GDPSource
from canoe.common.validation import ValidationBehavior
from canoe.transportation.build import build_transportation
from canoe.transportation.technology_catalog import RangeRepresentation

from ..common.module_inheritance import InheritsFromBase, inherit
from ..initializer import CANOEBaseConfig

# How CEUD series are extended past their last observed year: repeat the last value
# or extend the historical trend
BeyondObservedYears = Literal["constant", "extrapolated"]

# How car passenger-km are projected: with the GDP index like every other demand, or
# with their historical growth (2013 onward, without 2020-21), passenger light trucks
# then taking the rest of the GDP-indexed projection of both
CarDemandProjection = Literal["gdp_indexed", "extrapolated"]

# Technology trajectory of the NREL Transportation ATB: moderate, fast or slow
# improvement, or none (today's technology)
ATBTrajectory = Literal["Mid", "Advanced", "Conservative", "Constant"]

# Survival curves of cars, light trucks and trucks: EPA MOVES6, or NHTSA CAFE (cars,
# light trucks, class 2b/3) with EIA NEMS scrappage (classes 7-8)
SurvivalSource = Literal["moves", "nhtsa_nems"]

# GREET vehicle-cycle materials of the light-duty vehicles
EmbodiedMaterials = Literal["conventional", "lightweight"]

# Travel survey behind the light-duty charging profile (RAMP simulation of Ontario
# BEVs, 2018 weather): US NHTS or Ontario GGH Transportation Tomorrow Survey
ChargingProfile = Literal["nhts", "tts"]

# Source of the medium-truck GVWR class shares: Ontario MTO registrations (classes 2b
# to 7, Ontario only) or Wards national sales shares, 2020 (classes 3 to 7)
MediumTruckClassSource = Literal["mto", "wards"]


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

    survival_source: SurvivalSource = "moves"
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

    charging_profile: ChargingProfile | None = None
    """Hourly profile of the light-duty chargers; none if absent (they are then
    limited only by their annual utilisation)."""

    light_duty_utilisation: float = Field(default=0.2, gt=0, le=1)
    """Annual utilisation of the light-duty chargers: the energy they deliver in a
    year as a share of what they would deliver at full power all year. Exact without
    a charging profile; with one, the mean of the profile (see
    `light_duty_charging_flexibility`)."""

    light_duty_charging_flexibility: float = Field(default=0.02, ge=0, lt=1)
    """With a charging profile, the share of the year's light-duty charging the model
    may move away from the profile. The profile caps every hour and the chargers must
    deliver at least `1 - flexibility` of its mean over the year, so with 0 they
    charge exactly on the profile, and with 0.02 they can leave up to 2% of the
    profile's energy unused in some hours and charge it in any other (even another
    season: the charger output balances over the year). The old module's 2% (an
    annual floor of 0.98 times the utilisation) is the default."""

    medium_heavy_duty_utilisation: float = Field(default=0.2, gt=0, le=1)
    """Exact annual utilisation of the medium- and heavy-duty chargers (no hourly
    profile)."""


class EmbodiedEmissionsConfig(BaseModel):
    """
    Vehicle-cycle emissions of the new road vehicles (GREET), `[embodied_emissions]`
    in TOML. Written if and only if the table is present.
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    materials: EmbodiedMaterials = "conventional"
    """Materials of the light-duty vehicles."""


class RetailPriceEquivalentConfig(BaseModel):
    """
    Investment costs of the new road vehicles at their manufacturing cost instead of
    their retail price, `[retail_price_equivalent]` in TOML; retail prices if the
    table is absent.

    The retail price equivalent (RPE) is a vehicle's retail price over its direct
    manufacturing cost: the difference pays the manufacturer's overhead, R&D and
    warranty, transport, the dealer's margin and profit. The retail price divided by
    it is the manufacturing cost. Applied to the NREL Transportation ATB prices;
    motorcycles (GCAM) and intercity buses (REGEN) keep their retail prices.
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    light_duty: float = Field(default=1.5, ge=1)
    """RPE of cars and light trucks."""

    medium_heavy_duty: float = Field(default=1.2, ge=1)
    """RPE of medium and heavy trucks and buses."""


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
        CANOEProvince.ONTARIO: "mto"
    }
    """Source of the medium-truck class shares by province; provinces not listed use
    `medium_truck_classes_default`."""

    medium_truck_classes_default: MediumTruckClassSource = "wards"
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
        mto = [p.short() for p, s in self.medium_truck_classes.items() if s == "mto"]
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
    demand_projection_point: DemandProjectionPoint = inherit()
    """Year of each period at which the demand driver is read. Inherited."""

    gdp: GDPSource = inherit()
    """Source of the projected GDP. Inherited."""

    car_demand: CarDemandProjection = "gdp_indexed"
    """How the passenger-km of cars are projected."""

    beyond_observed_years: BeyondObservedYears = "constant"
    """How CEUD series are extended past `source_years.ceud`."""

    # Technologies
    atb_efficiency_trajectory: ATBTrajectory = "Mid"
    """ATB trajectory of the efficiencies of the new vehicles."""

    atb_cost_trajectory: ATBTrajectory = "Mid"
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

    retail_price_equivalent: RetailPriceEquivalentConfig | None = None
    """Vehicle investment costs at manufacturing cost (retail price / RPE); retail
    prices if the table is absent."""

    # Existing stock
    existing_capacity_tolerance: float = Field(default=0.001, ge=0)
    """Existing capacity below this (k vehicles, billion passenger-km or tonne-km per
    year, GW) is left out."""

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
    def get_sector(self) -> CANOESector:
        return CANOESector.Transportation

    @override
    def run(self) -> CANOEModuleOutput:
        return build_transportation(self)
