"""
Configuration of the CANOE industry sector, one TOML file per run (see
`configuration/industry-default.toml`).

Each industry subsector of the NRCan CEUD is modelled with one of two
representations (`SubsectorRepresentation`), chosen per subsector:

- fuel mix: a technology (e.g. `I_PULP`) with unlimited capacity that turns the
  industry fuels into the subsector's energy demand (`I_D_PULP`) with efficiency 1.
  The demand is the CEUD energy use of the subsector, projected with GDP, and the
  fuel mix is fixed by annual input splits from the CEUD fuel shares.
- process heat: the subsector's process heat is a demand for useful heat met by
  fossil and electric heat technologies, and the rest of its energy use is a fixed
  fuel mix. Only where the process heat data covers the subsector; elsewhere it is
  modelled as fuel mix.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, override

from canoe_schema.v4_0 import OperatorCode
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from canoe.common import (
    CANOEFuel,
    CANOEModule,
    CANOEModuleOutput,
    CANOEProvince,
    CANOESector,
    GoldConnectorConfig,
    naming,
)
from canoe.common.projections import (
    DemandProjectionPoint,
    GDPSource,
    RejectsDeprecatedProjectionFields,
)
from canoe.common.validation import ValidationBehavior
from canoe.industry.build import build_industry
from canoe.industry.demand import OtherFuelsTreatment
from canoe.industry.loaders import CEUD_INDUSTRY_SOURCES
from canoe.industry.process_heat.heat import HeatGrade
from canoe.industry.subsectors import IndustrySubsector, SubsectorRepresentation

from ..common.module_inheritance import InheritsFromBase, inherit
from ..initializer import CANOEBaseConfig

SUPPORTED_FUELS: tuple[CANOEFuel, ...] = tuple(
    f for f in CEUD_INDUSTRY_SOURCES.values() if f != CANOEFuel.Other
)
"""Fuels with their own row in the NRCan CEUD industry tables, which the fuel module
supplies: ELC, NG, DSL, HFO, PCK, NGL, COAL, COKE and WOOD. "Other" (`OTH`) is not
listed in `fuels`; `other_fuels` decides what happens to it."""


def _check_fuel_list(value: list[CANOEFuel]) -> list[CANOEFuel]:
    """Fuels of the sector or of a subsector: at least one, no duplicates, supported"""
    if not value:
        raise ValueError("at least one fuel is needed")
    duplicates = {f for f in value if value.count(f) > 1}
    if duplicates:
        raise ValueError(f"fuels listed more than once: {duplicates}")
    if CANOEFuel.Other in value:
        raise ValueError(
            "OTH is not listed in fuels: other_fuels decides whether it is deducted "
            + "from the demands or supplied for free"
        )
    unsupported = [f for f in value if f not in SUPPORTED_FUELS]
    if unsupported:
        raise ValueError(
            f"fuels {[f.value for f in unsupported]} are not in the NRCan CEUD "
            + f"industry tables. Options: {[f.value for f in SUPPORTED_FUELS]}"
        )
    return value


class IndustrySubsectorConfig(BaseModel):
    """
    One industry subsector, `[subsectors."<subsector>"]` in TOML. Every subsector is
    modelled unless its table sets `skip = true`.

    Examples
    --------
    >>> IndustrySubsectorConfig(fuels=["ELC", "NG"]).fuels
    [Electricity, NaturalGas]
    >>> IndustrySubsectorConfig().skip, IndustrySubsectorConfig().fuels
    (False, None)
    >>> IndustrySubsectorConfig(representation="process_heat").representation
    ProcessHeat
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    skip: bool = False
    """Leave the subsector out of the model: no demand and no technology."""

    representation: SubsectorRepresentation = SubsectorRepresentation.FuelMix
    """How the subsector is modelled: `fuel_mix` (a single technology with the CEUD
    fuel mix) or `process_heat` (process heat met by fossil and electric heat, and the
    rest of the energy use as a fixed fuel mix). `process_heat` is only for the
    subsectors the process heat data covers; in the provinces it doesn't cover, the
    subsector is modelled as `fuel_mix`."""

    fuels: list[CANOEFuel] | None = None
    """Fuels the subsector's technology consumes, among `SUPPORTED_FUELS`, instead of
    the sector's `fuels`. Leave out to use the sector's."""

    @field_validator("fuels")
    @classmethod
    def _check_fuels(cls, value: list[CANOEFuel] | None) -> list[CANOEFuel] | None:
        return None if value is None else _check_fuel_list(value)

    @model_validator(mode="after")
    def _check_skipped_without_options(self) -> Self:
        if self.skip and self.model_fields_set & {"fuels", "representation"}:
            raise ValueError(
                "fuels and representation do not apply to a skipped subsector"
            )
        return self


class ElectrificationFirstPeriods(BaseModel):
    """
    First period electric process heat of each temperature grade can be built,
    `[process_heat.electrification_first_period]` in TOML. The electric heat of a
    grade gets its first vintage in the first model period whose label is at least
    the year given, so a year after the last model period means never.

    The defaults are the pipeline's electrification stages: low temperature first
    (2030), then medium (2040), then high (2045).

    Examples
    --------
    >>> ElectrificationFirstPeriods().of(HeatGrade.Medium)
    2040
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    low: int = 2030
    """First period of low-temperature electric heat."""

    medium: int = 2040
    """First period of medium-temperature electric heat."""

    high: int = 2045
    """First period of high-temperature electric heat."""

    def of(self, grade: HeatGrade) -> int:
        """First period of `grade`"""
        return {
            HeatGrade.Low: self.low,
            HeatGrade.Medium: self.medium,
            HeatGrade.High: self.high,
        }[grade]


class ProcessHeatConfig(BaseModel):
    """
    Options of the subsectors modelled as process heat, `[process_heat]` in TOML.
    Ignored when no subsector is.
    """

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)  # pyright: ignore[reportUnannotatedClassAttribute]

    fossil_share_operator: OperatorCode = OperatorCode.LE
    """Operator of the share of each fossil fuel in a subsector's process heat, at
    its base-year share: `le` (upper bound) lets electric heat replace fossil heat,
    `e` freezes the base-year mix."""

    existing_capacity_vintage: int = 2024
    """Vintage of the existing fossil heat capacity (the heat each fuel delivered in
    the base year). Must be before the first model period and an existing period of
    the database. It retires all at once after the 30-year lifetime of the heat
    technologies (in 2054 with the default), and new vintages replace it."""

    electrification_first_period: ElectrificationFirstPeriods = Field(
        default_factory=ElectrificationFirstPeriods
    )
    """First period electric heat of each temperature grade can be built."""


class CANOEIndustryConfig(
    RejectsDeprecatedProjectionFields, InheritsFromBase, CANOEModule
):
    """
    Industry sector, `module_name = "industry"`.

    Fields marked as inherited take their value from `[compiler.base]` unless set in
    the sector TOML.

    Examples
    --------
    >>> config = CANOEIndustryConfig.model_validate(
    ...     {
    ...         "module_name": "industry",
    ...         "data_version": "001",
    ...         "database_file": "canoe.sqlite",
    ...         "data_cache_config": {"cache_date": "2026-08-10"},
    ...         "future_periods": [2025, 2030],
    ...         "period_step": 5,
    ...         "provinces": ["ON", "PEI"],
    ...         "gdp": {"source": "cer", "scenario": "Canada Net-zero"},
    ...         "demand_projection_point": "period_end",
    ...         "model_currency_year": 2020,
    ...         "ceud_data_year": 2022,
    ...         "fuels": ["ELC", "NG", "DSL"],
    ...         "subsectors": {
    ...             "construction": {"skip": True},
    ...             "cement": {"fuels": ["ELC", "COAL"]},
    ...         },
    ...     }
    ... )
    >>> [s.short_desc() for s in config.modelled_subsectors()]
    ['PULP', 'SMELT', 'REFINING', 'CEMENT', 'CHEM', 'STEEL', 'OTH_MAN', 'FOR', 'MINING']
    >>> config.fuels_of(IndustrySubsector.Cement), config.fuels_of(IndustrySubsector.Mining)
    ([Electricity, Coal], [Electricity, NaturalGas, Diesel])
    >>> free = config.model_copy(update={"other_fuels": OtherFuelsTreatment.Free})
    >>> free.input_fuels_of(IndustrySubsector.Cement)
    [Electricity, Coal, Other]
    """

    model_config = ConfigDict(  # pyright: ignore[reportUnannotatedClassAttribute]
        extra="forbid", arbitrary_types_allowed=True, use_attribute_docstrings=True
    )

    module_name: Literal["industry"]
    """Selects this sector in the pipeline."""

    # Fields inherited as-is need no entry here; only renames/derivations do.
    _INHERIT_RESOLVERS: ClassVar[dict[str, Callable[[CANOEBaseConfig], Any]]] = {
        "database_file": lambda base: Path(base.db_output_dir),
    }

    # Identity
    data_version: str = inherit()
    """Version in the data set codes (e.g. INDHR003). Inherited."""

    # File paths
    database_file: Path = inherit()
    """Database written to. Inherited from `db_output_dir`."""

    data_cache_config: GoldConnectorConfig = inherit()
    """Location and date of the data lake cache. Inherited."""

    # Model scope
    future_periods: list[int] = inherit()
    """Model periods, the ones written. Inherited."""

    period_step: int = inherit()
    """Length of the last period, in years; the GDP of its end year scales its
    demands. Inherited."""

    provinces: list[CANOEProvince] = inherit()
    """Regions written. Inherited."""

    # Demand projections
    gdp: GDPSource = inherit()
    """Source of the projected GDP that grows the demands. Inherited."""

    demand_projection_point: DemandProjectionPoint = inherit()
    """Year of each period at which GDP scales the demands. Inherited."""

    # Costs
    model_currency_year: int = inherit()
    """Year of the Canadian dollars the costs are written in (process heat
    technologies only). Inherited."""

    ceud_data_year: int
    """Year of the NRCan CEUD industry data read (energy use and fuel mix of each
    subsector). GDP projections are indexed to this year. Must be a year of the
    cached tables."""

    # Subsectors and fuels
    subsectors: dict[IndustrySubsector, IndustrySubsectorConfig] = Field(
        default_factory=dict
    )
    """Options of each subsector, one table each. Every subsector is modelled, with
    the sector's `fuels`, unless its table says otherwise; subsectors with no table
    take the defaults of `IndustrySubsectorConfig`."""

    fuels: list[CANOEFuel]
    """Fuels the subsector technologies consume, among `SUPPORTED_FUELS`, unless a
    subsector sets its own. In each province, the share of the energy use of a
    subsector's fuels not listed is spread over its fuels in proportion to their
    shares, and a fuel with no energy use is left out. "Other" (`OTH`) is not listed
    here, see `other_fuels`."""

    other_fuels: OtherFuelsTreatment = OtherFuelsTreatment.Free
    """What happens to the CEUD "Other" energy use of each subsector: deducted from
    its demand (`deduct`) or supplied for free (`free`). Applies to every
    subsector."""

    input_split_operator: OperatorCode = OperatorCode.GE
    """Operator of the input splits: lower bound (`ge`), upper bound (`le`) or exact
    share (`e`)."""

    process_heat: ProcessHeatConfig = Field(default_factory=ProcessHeatConfig)
    """Options of the subsectors modelled as process heat."""

    # Runtime switches
    validation_behavior: ValidationBehavior = "error"
    """What to do when the database lacks the periods or regions this sector needs,
    or the process heat data is not for `ceud_data_year`."""

    missing_data_behavior: ValidationBehavior = "warning"
    """What to do when data a modelled subsector needs is missing: energy use NRCan
    does not publish, or energy use in the Atlantic table of a subsector with no
    StatCan share in any Atlantic province."""

    @field_validator("fuels")
    @classmethod
    def _check_fuels(cls, value: list[CANOEFuel]) -> list[CANOEFuel]:
        return _check_fuel_list(value)

    @model_validator(mode="after")
    def _check_some_subsector_modelled(self) -> Self:
        if not self.modelled_subsectors():
            raise ValueError("every industry subsector is skipped")
        return self

    @model_validator(mode="after")
    def _check_existing_capacity_vintage(self) -> Self:
        vintage = self.process_heat.existing_capacity_vintage
        if vintage >= self.future_periods[0]:
            raise ValueError(
                f"process_heat.existing_capacity_vintage ({vintage}) must be before "
                + f"the first model period ({self.future_periods[0]})"
            )
        return self

    @model_validator(mode="after")
    def _check_process_heat_subsectors(self) -> Self:
        without_data = [
            s.value
            for s, options in self.subsectors.items()
            if options.representation == SubsectorRepresentation.ProcessHeat
            and not s.has_process_heat_data()
        ]
        if without_data:
            covered = [s.value for s in IndustrySubsector if s.has_process_heat_data()]
            raise ValueError(
                f"subsectors {without_data} have no process heat data; process_heat "
                + f"is only for {covered}"
            )
        return self

    def subsector_config(self, subsector: IndustrySubsector) -> IndustrySubsectorConfig:
        """Options of `subsector`: its table, or the defaults if it has none"""
        return self.subsectors.get(subsector, IndustrySubsectorConfig())

    def modelled_subsectors(self) -> list[IndustrySubsector]:
        """Subsectors not skipped, in the order of `IndustrySubsector`"""
        return [s for s in IndustrySubsector if not self.subsector_config(s).skip]

    def requested_representation(
        self, subsector: IndustrySubsector
    ) -> SubsectorRepresentation:
        """
        Representation asked for `subsector`. The one built in each province is
        decided with the data, see `representation.split_routes`.
        """
        return self.subsector_config(subsector).representation

    def fuels_of(self, subsector: IndustrySubsector) -> list[CANOEFuel]:
        """Fuels of `subsector`: its own, or the sector's"""
        return self.subsector_config(subsector).fuels or self.fuels

    def input_fuels_of(self, subsector: IndustrySubsector) -> list[CANOEFuel]:
        """Inputs of the technology of `subsector`: its fuels, and "Other" fuels
        (`OTH`) when they are supplied for free"""
        other = (
            [CANOEFuel.Other] if self.other_fuels == OtherFuelsTreatment.Free else []
        )
        return self.fuels_of(subsector) + other

    @override
    def get_dataset_code(self) -> str:
        return naming.get_dataset_code(
            sector=CANOESector.Industry,
            resolution_str="HR",
            version_code=self.data_version,
            province=None,
        )

    @override
    def get_sector(self) -> CANOESector:
        return CANOESector.Industry

    @override
    def run(self) -> CANOEModuleOutput:
        return build_industry(self)
