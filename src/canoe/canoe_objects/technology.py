"""
A single Temoa technology and the parameter tables that describe it.

`TechnologyEntity` is the building block for anything that converts input
commodities into output commodities. Higher-level entities, such as
`FuelServingTechnologyEntity`, decide how many technologies to create and hand the
values to `TechnologyEntity` objects.

Examples in this module run against `db`, an in-memory CANOE database prepared in
`canoe_objects/conftest.py` (data sets `COMDOC*`, regions ON/QC, periods 2020-2035,
commodity labels `C_elc`, `C_ng`, `C_D_DOC`, `C_D_SPH`, `C_D_SPC`).
"""

from dataclasses import dataclass
from sqlite3 import Connection
from typing import Any

import numpy as np
from canoe_schema.v4_0 import (
    CapacityFactorProcess,
    CapacityFactorTech,
    CapacityToActivity,
    CostFixed,
    CostInvest,
    CostVariable,
    Efficiency,
    EmissionActivity,
    EmissionEmbodied,
    ExistingCapacity,
    LifetimeProcess,
    LifetimeSurvivalCurve,
    LifetimeTech,
    LimitActivity,
    LimitAnnualCapacityFactor,
    LimitCapacity,
    LimitSeasonalCapacityFactor,
    LimitTechInputSplit,
    LimitTechInputSplitAnnual,
    OperatorCode,
    RampDownHourly,
    RampUpHourly,
    ReserveCapacityDerate,
    StorageDuration,
    Technology,
    TechnologyTypeCode,
)

from canoe.canoe_objects.array_types import (
    RegionalValuesArray,
    RegionPeriodArray,
    RegionSeasonArray,
    RegionSeasonTodArray,
    RegionVintageAgeArray,
    RegionVintageArray,
    RegionVintagePeriodArray,
    RegionVintageSeasonArray,
    RegionVintageSeasonTodArray,
)
from canoe.canoe_objects.parameter import Parameter, ParameterMetadata, RowOptions
from canoe.common import CANOEProvince, CANOESector, DataQualityProfile
from canoe.common.db_tools import write_label
from canoe.common.naming import DatasetIdentifier


@dataclass(frozen=True)
class InputSplit:
    """
    Share of one input commodity in a technology's inputs, by region and period.

    Parameters
    ----------
    parameter : Parameter[RegionPeriodArray]
        Shares (0-1) and their metadata.
    operator : OperatorCode
        Whether the share is an upper bound (`le`), lower bound (`ge`) or exact (`e`).
    annual : bool
        Enforce the share over the year (`limit_tech_input_split_annual`) instead of
        in every time slice (`limit_tech_input_split`).
    """

    parameter: Parameter[RegionPeriodArray]
    operator: OperatorCode
    annual: bool


@dataclass(frozen=True)
class CapacityFactorLimit:
    """
    Limit on the annual capacity factor, by region and vintage.

    Parameters
    ----------
    parameter : Parameter[RegionVintageArray]
        Capacity factors (0-1) and their metadata.
    operator : OperatorCode
        Whether the factor is an upper bound (`le`), lower bound (`ge`) or exact (`e`).
    """

    parameter: Parameter[RegionVintageArray]
    operator: OperatorCode


@dataclass(frozen=True)
class InputEmissionFactor:
    """
    Emissions per unit of one input commodity (e.g. kt CO2 per PJ of natural gas).

    Parameters
    ----------
    values : float or RegionVintageArray
        One factor for every region and vintage, or a factor by region and vintage.
    metadata : ParameterMetadata
        Notes, data source, data quality and units of the written emission activities.
    """

    values: float | RegionVintageArray
    metadata: ParameterMetadata


class TechnologyEntity:
    """
    A single technology: one row in `technology`, with any number of input and output
    commodities (one efficiency per (input, output) pair, see `with_efficiency`).

    Configure it with the `set_*` and `with_*` methods (they return the entity, so
    calls can be chained) and write it with `build`. Every parameter is a labeled
    array; `build` writes one row per non-NaN cell, converting regions to their short
    code and filling notes, data source, data quality and `data_id` as described by
    `RowOptions`. Input and output commodities must already exist in the database.

    The `with_*` methods share these optional metadata arguments, stored as a
    `ParameterMetadata`: `notes`, `data_quality`, `reference_code` and, for tables
    with a units column, `units`.

    `validate` (called by `build`) catches inconsistencies Temoa would otherwise
    silently drop or turn into an infeasible model:

    - the technology has no inputs, or non-positive efficiencies
    - a parameter was set but has no values (all NaN)
    - input splits for commodities that are not inputs, or adding up to more than 1
    - existing capacity or investment costs for a (region, vintage) without any
      efficiency
    - fixed or variable costs for periods before the vintage or after the end of its
      lifetime, and variable costs for a (region, vintage) without any efficiency
    - capacity factor limits for commodities that are not outputs, or for a (region,
      vintage) without any efficiency (Temoa rejects vintages a technology lacks)
    - emission factors for commodities that are not inputs, or for a (region, vintage)
      without efficiency for that input
    - embodied emissions for a (region, vintage) without any efficiency
    - survival curves for a (region, vintage) without any efficiency or with a process
      lifetime, or breaking Temoa's rules (1 at age 0, never increasing, positive
      until they end at 0)
    - a storage duration or seasonal storage on a technology that is not storage
    - reserve capacity derates on a technology not in the reserve, or for a
      (region, vintage) without any efficiency
    - retirement on storage or on a technology with unlimited capacity
    - ramp rates outside (0, 1]

    Parameters
    ----------
    name : str
        Technology name (`tech` column).
    output_commodity : str
        Main commodity produced by the technology: the output used by
        `with_efficiency` and `with_limit_annual_capacity_factor` unless they are
        given another one.
    data_id : DatasetIdentifier
        Data set the rows belong to.
    description : str, optional
        Description in the `technology` table.
    sector : CANOESector, optional
        Sector of the technology, also registered in `sector_label`.
    flag : TechnologyTypeCode
        Technology type, production (`p`) by default.
    include_region_in_data_id, notes_only_on_first, reference_only_on_first : bool
        How metadata is spread over rows, see `RowOptions`.

    Examples
    --------
    A natural gas furnace available in 2025 and 2030 in Ontario and Quebec:

    >>> from canoe.canoe_objects.array_types import RegionalValuesArray, RegionVintageArray
    >>> from canoe.common import CANOEProvince, CANOESector
    >>> from canoe.common.naming import DatasetIdentifier
    >>> regions = [CANOEProvince.ONTARIO, CANOEProvince.QUEBEC]
    >>> furnace = (
    ...     TechnologyEntity(
    ...         name="C_SPH_NG_FRN",
    ...         output_commodity="C_D_DOC",
    ...         data_id=DatasetIdentifier(CANOESector.Commercial, "DOC", "001"),
    ...         description="natural gas furnace",
    ...         sector=CANOESector.Commercial,
    ...     )
    ...     .set_annual()
    ...     .with_efficiency(
    ...         "C_ng",
    ...         RegionVintageArray(regions, [2025, 2030], fill=0.9),
    ...         notes="AEO typical gas furnace",
    ...     )
    ...     .with_lifetime(RegionalValuesArray(regions, fill=19.6))
    ... )
    >>> furnace.inputs
    ['C_ng']
    >>> furnace.build(db)
    >>> db.execute("SELECT tech, flag, sector, annual FROM technology").fetchall()
    [('C_SPH_NG_FRN', 'p', 'commercial', 1)]
    >>> for row in db.execute(
    ...     "SELECT region, input_comm, vintage, output_comm, efficiency, notes, data_id"
    ...     " FROM efficiency"
    ... ):
    ...     print(row)
    ('ON', 'C_ng', 2025, 'C_D_DOC', 0.9, 'AEO typical gas furnace', 'COMDOCON001')
    ('ON', 'C_ng', 2030, 'C_D_DOC', 0.9, None, 'COMDOCON001')
    ('QC', 'C_ng', 2025, 'C_D_DOC', 0.9, None, 'COMDOCQC001')
    ('QC', 'C_ng', 2030, 'C_D_DOC', 0.9, None, 'COMDOCQC001')

    Lifetimes are rounded to whole years:

    >>> db.execute("SELECT region, tech, lifetime, units FROM lifetime_tech").fetchall()
    [('ON', 'C_SPH_NG_FRN', 20.0, 'year'), ('QC', 'C_SPH_NG_FRN', 20.0, 'year')]
    """

    def __init__(
        self,
        name: str,
        output_commodity: str,
        data_id: DatasetIdentifier,
        description: str | None = None,
        sector: CANOESector | None = None,
        flag: TechnologyTypeCode = TechnologyTypeCode.P,
        include_region_in_data_id: bool = True,
        notes_only_on_first: bool = True,
        reference_only_on_first: bool = True,
    ) -> None:
        self.name: str = name
        self.output_commodity: str = output_commodity
        self.description: str | None = description
        self.sector: CANOESector | None = sector
        self.flag: TechnologyTypeCode = flag
        self.row_options: RowOptions = RowOptions(
            data_id=data_id,
            include_region_in_data_id=include_region_in_data_id,
            notes_only_on_first=notes_only_on_first,
            reference_only_on_first=reference_only_on_first,
        )

        self.annual: int = 0
        self.unlimited_capacity: int = 0
        self.reserve: int = 0
        self.curtailable: int = 0
        self.retirable: int = 0
        self.seasonal_storage: int = 0

        # Set-able parameters
        # -------------------
        # (input commodity, output commodity) -> efficiencies
        self.efficiencies: dict[tuple[str, str], Parameter[RegionVintageArray]] = {}
        # input commodity -> input split
        self.input_splits: dict[str, InputSplit] = {}
        self.lifetime: Parameter[RegionalValuesArray] | None = None
        self.process_lifetime: Parameter[RegionVintageArray] | None = None
        self.survival_curve: Parameter[RegionVintageAgeArray] | None = None
        self.capacity_to_activity: Parameter[RegionalValuesArray] | None = None
        self.existing_capacity: Parameter[RegionVintageArray] | None = None
        self.investment_cost: Parameter[RegionVintageArray] | None = None
        self.fixed_cost: Parameter[RegionVintagePeriodArray] | None = None
        self.variable_cost: Parameter[RegionVintagePeriodArray] | None = None
        # (output commodity, operator) -> capacity factor limit
        self.capacity_factor_limits: dict[
            tuple[str, OperatorCode], CapacityFactorLimit
        ] = {}
        # (emission commodity, input commodity) -> emission factor
        self.input_emission_factors: dict[tuple[str, str], InputEmissionFactor] = {}
        # emission commodity -> emissions per unit of new capacity
        self.embodied_emissions: dict[str, Parameter[RegionVintageArray]] = {}
        self.storage_duration: Parameter[RegionalValuesArray] | None = None
        # operator -> activity limit
        self.activity_limits: dict[OperatorCode, Parameter[RegionPeriodArray]] = {}
        # operator -> capacity limit
        self.capacity_limits: dict[OperatorCode, Parameter[RegionPeriodArray]] = {}
        # Time-sliced (hourly), written as plain tuples, see `build`
        self.capacity_factors: Parameter[RegionSeasonTodArray] | None = None
        self.process_capacity_factors: Parameter[RegionVintageSeasonTodArray] | None = (
            None
        )
        # operator -> seasonal capacity factor limit
        self.seasonal_capacity_factor_limits: dict[
            OperatorCode, Parameter[RegionSeasonArray]
        ] = {}
        # Reserve margin: derates (dynamic). CANOE does not write capacity credits,
        # the static reserve margin's parameter: Temoa runs with the dynamic one.
        self.reserve_capacity_derate: Parameter[RegionVintageSeasonArray] | None = None
        self.ramp_up: Parameter[RegionalValuesArray] | None = None
        self.ramp_down: Parameter[RegionalValuesArray] | None = None

    @property
    def inputs(self) -> list[str]:
        """Input commodities, in the order they were added with `with_efficiency`"""
        return list(dict.fromkeys(i for i, _ in self.efficiencies))

    @property
    def outputs(self) -> list[str]:
        """Output commodities, in the order they were added with `with_efficiency`"""
        return list(dict.fromkeys(o for _, o in self.efficiencies))

    def input_regions(self, input_commodity: str) -> list[CANOEProvince]:
        """
        Regions where the technology takes `input_commodity` as input: those with an
        efficiency for it (any output or vintage), in order of first appearance.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> furnace = TechnologyEntity(
        ...     "C_NG_FRN", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ... ).with_efficiency(
        ...     "C_ng",
        ...     RegionVintageArray([CANOEProvince.ONTARIO, CANOEProvince.QUEBEC], [2025]),
        ... )
        >>> furnace.input_regions("C_ng")
        []
        >>> furnace.efficiencies[("C_ng", "C_D_DOC")].values.set(
        ...     0.9, region=CANOEProvince.QUEBEC, vintage=2025
        ... )
        >>> furnace.input_regions("C_ng")
        [<CANOEProvince.QUEBEC: 'Quebec'>]
        """
        regions = (
            record["region"]
            for (i, _), efficiency in self.efficiencies.items()
            if i == input_commodity
            for record in efficiency.values.to_records()
        )
        return list(dict.fromkeys(regions))

    def set_annual(self, annual: bool = True):
        """
        Mark the technology as annual (`annual` column): its activity is decided per
        year instead of per time slice, following the demand profile.
        """
        self.annual = int(annual)
        return self

    def set_unlimited_capacity(self, unlimited: bool = True):
        """
        Mark the technology as having unlimited capacity (`unlim_cap` column): Temoa
        does not track its capacity, only its activity.
        """
        self.unlimited_capacity = int(unlimited)
        return self

    def set_reserve(self, reserve: bool = True):
        """
        Mark the technology as counting towards the planning reserve margin
        (`reserve` column).
        """
        self.reserve = int(reserve)
        return self

    def set_curtailable(self, curtailable: bool = True):
        """
        Mark the technology's output as curtailable (`curtail` column): it may
        produce less than its capacity factor allows, e.g. wind and solar.
        """
        self.curtailable = int(curtailable)
        return self

    def set_retirable(self, retirable: bool = True):
        """
        Let the model retire the technology's capacity before the end of its lifetime
        (`retire` column, Temoa's economic retirement): retired capacity stops
        producing and paying fixed costs, while the investment already made is still
        paid. Not for storage (Temoa can't retire it) or unlimited capacity.

        Retirement is an option the model values when choosing what to build, so
        setting it on a technology with new capacity makes building it cheaper in
        effect; set it on technologies that only hold existing capacity unless that
        is intended.
        """
        self.retirable = int(retirable)
        return self

    def set_seasonal_storage(self, seasonal: bool = True):
        """
        Mark a storage technology (flag `ps`) as seasonal (`seas_stor` column): its
        stored energy carries over from one season to the next.
        """
        self.seasonal_storage = int(seasonal)
        return self

    def with_efficiency(
        self,
        input_commodity: str,
        efficiencies: RegionVintageArray,
        output_commodity: str | None = None,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Add a conversion from `input_commodity` to `output_commodity`, making them an
        input and an output of the technology.

        Writes `efficiency`: one row per (region, vintage) with a value. The vintages
        with a value are the ones the technology can be built in (or, for existing
        capacity, was built in). Calling it again with the same input and output
        replaces their efficiencies.

        Parameters
        ----------
        input_commodity : str
            Name of the input commodity.
        efficiencies : RegionVintageArray
            Output per unit of input, by region and vintage. Must be positive.
        output_commodity : str, optional
            Name of the output commodity, the entity's `output_commodity` by default.

        Examples
        --------
        A technology can have several inputs, e.g. a dual-fuel heater:

        >>> from canoe.common import CANOESector
        >>> data_id = DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        >>> regions = [CANOEProvince.ONTARIO]
        >>> heater = (
        ...     TechnologyEntity("C_DUAL", "C_D_DOC", data_id)
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025], fill=0.8))
        ... )
        >>> heater.inputs
        ['C_elc', 'C_ng']

        Or several outputs, e.g. a heat pump serving heating and cooling:

        >>> heat_pump = (
        ...     TechnologyEntity("C_SPHC_HP", "C_D_SPH", data_id)
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=3.4))
        ...     .with_efficiency(
        ...         "C_elc",
        ...         RegionVintageArray(regions, [2025], fill=4.1),
        ...         output_commodity="C_D_SPC",
        ...     )
        ... )
        >>> heat_pump.inputs, heat_pump.outputs
        (['C_elc'], ['C_D_SPH', 'C_D_SPC'])
        >>> heat_pump.build(db)
        >>> db.execute("SELECT input_comm, output_comm, efficiency FROM efficiency").fetchall()
        [('C_elc', 'C_D_SPH', 3.4), ('C_elc', 'C_D_SPC', 4.1)]
        """
        output = output_commodity or self.output_commodity
        self.efficiencies[(input_commodity, output)] = Parameter(
            efficiencies,
            ParameterMetadata(notes, reference_code, data_quality, units),
        )
        return self

    def with_input_split(
        self,
        input_commodity: str,
        splits: RegionPeriodArray,
        operator: OperatorCode = OperatorCode.LE,
        annual: bool = True,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Limit the share of `input_commodity` in the technology's inputs.

        Writes `limit_tech_input_split_annual` (or `limit_tech_input_split` if not
        `annual`): one row per (region, period) with a value. `input_commodity` must
        be an input (see `with_efficiency`), and the shares of all inputs must add up
        to at most 1 in every region and period.

        Parameters
        ----------
        input_commodity : str
            Name of the input commodity.
        splits : RegionPeriodArray
            Share (0-1) of the input, by region and period.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact share (`e`).
        annual : bool
            Enforce the share over the year instead of in every time slice.

        Examples
        --------
        Fix the fuel mix of a dual-fuel technology to 70% electricity, 30% gas:

        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> periods = [2025, 2030]
        >>> dual = (
        ...     TechnologyEntity(
        ...         "C_DUAL", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_input_split("C_elc", RegionPeriodArray(regions, periods, fill=0.7))
        ...     .with_input_split("C_ng", RegionPeriodArray(regions, periods, fill=0.3))
        ... )
        >>> dual.build(db)
        >>> for row in db.execute(
        ...     "SELECT region, period, input_comm, operator, proportion"
        ...     " FROM limit_tech_input_split_annual"
        ... ):
        ...     print(row)
        ('ON', 2025, 'C_elc', 'le', 0.7)
        ('ON', 2030, 'C_elc', 'le', 0.7)
        ('ON', 2025, 'C_ng', 'le', 0.3)
        ('ON', 2030, 'C_ng', 'le', 0.3)
        """
        self.input_splits[input_commodity] = InputSplit(
            Parameter(splits, ParameterMetadata(notes, reference_code, data_quality)),
            operator,
            annual,
        )
        return self

    def with_lifetime(
        self,
        lifetimes: RegionalValuesArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = "year",
    ):
        """
        Set the technical lifetime.

        Writes `lifetime_tech`: one row per region with a value, rounded to whole
        years. Without it, Temoa uses its default lifetime.

        Parameters
        ----------
        lifetimes : RegionalValuesArray
            Lifetime in years, by region.
        units : str, optional
            Defaults to "year".
        """
        self.lifetime = Parameter(
            lifetimes, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_lifetime_process(
        self,
        lifetimes: RegionVintageArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = "year",
    ):
        """
        Set the lifetime of each vintage, for technologies whose lifetime changes
        between vintages.

        Writes `lifetime_process`: one row per (region, vintage) with a value, rounded
        to whole years. Where it is set, it overrides the technology's lifetime (see
        `with_lifetime`).

        Parameters
        ----------
        lifetimes : RegionVintageArray
            Lifetime in years by region and vintage.

        Examples
        --------
        LED lamps whose lifetime falls between vintages:

        >>> from canoe.common import CANOEProvince, CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> lifetimes = RegionVintageArray(regions, [2025, 2030])
        >>> lifetimes.set(36.0, vintage=2025)
        >>> lifetimes.set(24.0, vintage=2030)
        >>> led = (
        ...     TechnologyEntity(
        ...         "C_LGT_LED", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025, 2030], fill=2.8))
        ...     .with_lifetime_process(lifetimes)
        ... )
        >>> led.build(db)
        >>> db.execute("SELECT vintage, lifetime FROM lifetime_process").fetchall()
        [(2025, 36.0), (2030, 24.0)]
        """
        self.process_lifetime = Parameter(
            lifetimes, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_survival_curve(
        self,
        fractions: RegionVintageAgeArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Retire the capacity of each vintage gradually: the share that survives at each
        age, instead of all of it at the end of a fixed lifetime.

        Writes `lifetime_survival_curve`: one row per (region, vintage, age) with a
        value, at the year `vintage + age` (Temoa interpolates the years between two
        rows). Each curve must start at 1 at age 0, never increase, stay positive and
        end at 0; the age where it ends is the vintage's lifetime, written to
        `lifetime_process` with the same metadata. So the vintages with a curve can't
        also have a process lifetime (see `with_lifetime_process`); other vintages keep
        the technology's lifetime.

        Parameters
        ----------
        fractions : RegionVintageAgeArray
            Share (0-1) of the vintage's capacity that survives at each age, by region
            and vintage (existing vintages too).

        Examples
        --------
        Cars that all survive their first 10 years, half of them 15 and none 20:

        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> curve = RegionVintageAgeArray(regions, [2025], [0, 10, 15, 20])
        >>> curve.set_block(
        ...     [1.0, 1.0, 0.5, 0.0], ["age"], region=CANOEProvince.ONTARIO, vintage=2025
        ... )
        >>> car = (
        ...     TechnologyEntity(
        ...         "C_CAR", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_survival_curve(curve)
        ... )
        >>> car.build(db)
        >>> db.execute(
        ...     "SELECT region, period, vintage, fraction FROM lifetime_survival_curve"
        ... ).fetchall()
        [('ON', 2025, 2025, 1.0), ('ON', 2035, 2025, 1.0), ('ON', 2040, 2025, 0.5), ('ON', 2045, 2025, 0.0)]
        >>> db.execute("SELECT vintage, lifetime FROM lifetime_process").fetchall()
        [(2025, 20.0)]

        A curve that doesn't reach 0 has no end of life:

        >>> curve = RegionVintageAgeArray(regions, [2025], [0, 10], fill=1.0)
        >>> car.with_survival_curve(curve).validate()
        Traceback (most recent call last):
        ...
        ValueError: Technology C_CAR: survival curve at Ontario, 2025 ends at 1.0 instead of 0
        """
        self.survival_curve = Parameter(
            fractions, ParameterMetadata(notes, reference_code, data_quality)
        )
        return self

    def _survival_curves(
        self,
    ) -> dict[tuple[CANOEProvince, int], list[tuple[int, float]]]:
        """(region, vintage) -> its survival curve, as (age, fraction) sorted by age"""
        curves: dict[tuple[CANOEProvince, int], list[tuple[int, float]]] = {}
        if self.survival_curve is None:
            return curves
        for record in self.survival_curve.values.to_records():
            key = (record["region"], record["vintage"])
            curves.setdefault(key, []).append((int(record["age"]), record["value"]))
        return {key: sorted(curve) for key, curve in curves.items()}

    def with_capacity_to_activity(
        self,
        capacity_to_activity: RegionalValuesArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Set the capacity-to-activity ratio: the activity one unit of capacity
        produces when fully used for a year (e.g. 1 for capacity in PJ/y and
        activity in PJ).

        Writes `capacity_to_activity`: one row per region with a value.

        Parameters
        ----------
        capacity_to_activity : RegionalValuesArray
            Ratio by region.
        """
        self.capacity_to_activity = Parameter(
            capacity_to_activity,
            ParameterMetadata(notes, reference_code, data_quality, units),
        )
        return self

    def with_existing_capacity(
        self,
        existing_capacity: RegionVintageArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Set the capacity installed before the first model period.

        Writes `existing_capacity`: one row per (region, vintage) with a value.
        Every (region, vintage) with capacity needs an efficiency for at least one
        input (checked by `validate`).

        Parameters
        ----------
        existing_capacity : RegionVintageArray
            Installed capacity by region and (existing) vintage.
        """
        self.existing_capacity = Parameter(
            existing_capacity,
            ParameterMetadata(notes, reference_code, data_quality, units),
        )
        return self

    def with_investment_cost(
        self,
        investment_cost: RegionVintageArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Set the cost of building one unit of new capacity.

        Writes `cost_invest`: one row per (region, vintage) with a value. Every
        (region, vintage) with a cost needs an efficiency for at least one input
        (checked by `validate`).

        Parameters
        ----------
        investment_cost : RegionVintageArray
            Cost by region and (new) vintage.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> boiler = (
        ...     TechnologyEntity(
        ...         "C_ELC_BLR", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025, 2030], fill=0.98))
        ...     .with_investment_cost(
        ...         RegionVintageArray(regions, [2025, 2030], fill=2.4), units="M$/PJ/y"
        ...     )
        ... )
        >>> boiler.build(db)
        >>> db.execute("SELECT region, tech, vintage, cost, units FROM cost_invest").fetchall()
        [('ON', 'C_ELC_BLR', 2025, 2.4, 'M$/PJ/y'), ('ON', 'C_ELC_BLR', 2030, 2.4, 'M$/PJ/y')]
        """
        self.investment_cost = Parameter(
            investment_cost,
            ParameterMetadata(notes, reference_code, data_quality, units),
        )
        return self

    def with_fixed_cost(
        self,
        fixed_cost: RegionVintagePeriodArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Set the fixed operation and maintenance cost per unit of capacity.

        Writes `cost_fixed`: one row per (region, vintage, period) with a value. Only
        periods in which the vintage is alive are allowed: not before the vintage,
        and (if a lifetime is set) before `vintage + lifetime` (checked by `validate`).

        Parameters
        ----------
        fixed_cost : RegionVintagePeriodArray
            Cost by region, vintage and period.
        """
        self.fixed_cost = Parameter(
            fixed_cost, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_variable_cost(
        self,
        variable_cost: RegionVintagePeriodArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Set the variable cost per unit of activity (output), e.g. the price of a fuel
        supplied.

        Writes `cost_variable`: one row per (region, vintage, period) with a value.
        Every (region, vintage) with a cost needs an efficiency for at least one
        input, and only periods in which the vintage is alive are allowed (checked
        by `validate`).

        Parameters
        ----------
        variable_cost : RegionVintagePeriodArray
            Cost by region, vintage and period.

        Examples
        --------
        A 2025 furnace whose operation costs 0.5 per unit of heat in 2025 and 0.6 in
        2030:

        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> cost = RegionVintagePeriodArray(regions, [2025], [2025, 2030])
        >>> cost.set(0.5, region=CANOEProvince.ONTARIO, vintage=2025, period=2025)
        >>> cost.set(0.6, region=CANOEProvince.ONTARIO, vintage=2025, period=2030)
        >>> furnace = (
        ...     TechnologyEntity(
        ...         "C_NG_FRN", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025], fill=0.9))
        ...     .with_variable_cost(cost, units="M$/PJ")
        ... )
        >>> furnace.build(db)
        >>> db.execute(
        ...     "SELECT region, period, tech, vintage, cost, units FROM cost_variable"
        ... ).fetchall()
        [('ON', 2025, 'C_NG_FRN', 2025, 0.5, 'M$/PJ'), ('ON', 2030, 'C_NG_FRN', 2025, 0.6, 'M$/PJ')]
        """
        self.variable_cost = Parameter(
            variable_cost, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_limit_annual_capacity_factor(
        self,
        capacity_factors: RegionVintageArray,
        operator: OperatorCode = OperatorCode.LE,
        output_commodity: str | None = None,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Limit the annual capacity factor of one output: the fraction of the year's
        full-capacity output the technology can deliver.

        Writes `limit_annual_capacity_factor`: one row per (region, vintage) with a
        value. An output can have one limit per operator (e.g. a lower and an upper
        bound); calling it again with the same output and operator replaces that
        limit.

        Parameters
        ----------
        capacity_factors : RegionVintageArray
            Capacity factor (0-1) by region and vintage.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact factor (`e`).
        output_commodity : str, optional
            Output the limit applies to, the entity's `output_commodity` by default.
            Must be an output (see `with_efficiency`).

        Examples
        --------
        A band: at least 95% and at most 100% of a capacity factor of 0.2:

        >>> from canoe.common import CANOEProvince, CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> heater = (
        ...     TechnologyEntity(
        ...         "C_ELC_HTR", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_limit_annual_capacity_factor(
        ...         RegionVintageArray(regions, [2025], fill=0.19), OperatorCode.GE
        ...     )
        ...     .with_limit_annual_capacity_factor(
        ...         RegionVintageArray(regions, [2025], fill=0.2), OperatorCode.LE
        ...     )
        ... )
        >>> heater.build(db)
        >>> db.execute(
        ...     "SELECT output_comm, operator, factor FROM limit_annual_capacity_factor"
        ... ).fetchall()
        [('C_D_DOC', 'ge', 0.19), ('C_D_DOC', 'le', 0.2)]
        """
        output = output_commodity or self.output_commodity
        self.capacity_factor_limits[(output, operator)] = CapacityFactorLimit(
            Parameter(
                capacity_factors,
                ParameterMetadata(notes, reference_code, data_quality),
            ),
            operator,
        )
        return self

    def with_input_emission_factor(
        self,
        emission_commodity: str,
        input_commodity: str,
        factor: float | RegionVintageArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Emit `emission_commodity` per unit of `input_commodity` consumed, e.g. the
        combustion emissions of a fuel.

        Writes `emission_activity`: Temoa emission activities are per unit of output, so
        one row is written per efficiency row of `input_commodity` (every output and
        vintage) with `activity = factor / efficiency`. Calling it again with the same
        emission and input replaces the factor.

        Parameters
        ----------
        emission_commodity : str
            Emission commodity, see `get_emission_commodity_name`.
        input_commodity : str
            Input whose consumption emits. Must be an input (see `with_efficiency`).
        factor : float or RegionVintageArray
            Emissions per unit of input: one value for every efficiency row, or by
            region and vintage (cells without a value are not written).
        units : str, optional
            Units of the written activities (emissions per unit of output), e.g. "kt/PJ".

        Examples
        --------
        A gas furnace emitting 50 kt of CO2 per PJ of gas burned; with efficiency 0.8,
        that is 62.5 kt per PJ of heat delivered:

        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> furnace = (
        ...     TechnologyEntity(
        ...         "C_NG_FRN", "C_D_DOC", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025, 2030], fill=0.8))
        ...     .with_input_emission_factor("co2", "C_ng", 50.0, units="kt/PJ")
        ... )
        >>> furnace.build(db)
        >>> db.execute(
        ...     "SELECT region, emis_comm, input_comm, vintage, output_comm, activity, units"
        ...     " FROM emission_activity"
        ... ).fetchall()
        [('ON', 'co2', 'C_ng', 2025, 'C_D_DOC', 62.5, 'kt/PJ'), ('ON', 'co2', 'C_ng', 2030, 'C_D_DOC', 62.5, 'kt/PJ')]
        """
        self.input_emission_factors[(emission_commodity, input_commodity)] = (
            InputEmissionFactor(
                factor, ParameterMetadata(notes, reference_code, data_quality, units)
            )
        )
        return self

    def with_embodied_emission(
        self,
        emission_commodity: str,
        emissions: RegionVintageArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Emit `emission_commodity` when capacity is built, e.g. the emissions of
        manufacturing a vehicle.

        Writes `emission_embodied`: one row per (region, vintage) with a value. Temoa
        counts the emissions of the new capacity of a vintage in the period of that
        vintage, spread evenly over its years; existing vintages are not counted.
        Calling it again with the same emission replaces the values.

        Parameters
        ----------
        emission_commodity : str
            Emission commodity, see `get_emission_commodity_name`.
        emissions : RegionVintageArray
            Emissions per unit of new capacity, by region and vintage.
        units : str, optional
            Units of the emissions per unit of capacity, e.g. "kt/kunit" for vehicles
            counted in thousands.

        Examples
        --------
        Heat pumps whose manufacture emits 2 kt of CO2 per PJ/y of capacity:

        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> vintages = [2025, 2030]
        >>> heat_pump = (
        ...     TechnologyEntity(
        ...         "C_SPH_HP", "C_D_SPH", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, vintages, fill=3.0))
        ...     .with_embodied_emission(
        ...         "co2", RegionVintageArray(regions, vintages, fill=2.0), units="kt/(PJ/y)"
        ...     )
        ... )
        >>> heat_pump.build(db)
        >>> db.execute(
        ...     "SELECT region, emis_comm, tech, vintage, value, units FROM emission_embodied"
        ... ).fetchall()
        [('ON', 'co2', 'C_SPH_HP', 2025, 2.0, 'kt/(PJ/y)'), ('ON', 'co2', 'C_SPH_HP', 2030, 2.0, 'kt/(PJ/y)')]

        Embodied emissions need an efficiency for their vintage:

        >>> heat_pump.with_embodied_emission(
        ...     "co2", RegionVintageArray(regions, [2035], fill=2.0)
        ... ).validate()
        Traceback (most recent call last):
        ...
        ValueError: Technology C_SPH_HP: co2 embodied emission without efficiency at Ontario, 2035
        """
        self.embodied_emissions[emission_commodity] = Parameter(
            emissions, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_storage_duration(
        self,
        hours: RegionalValuesArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Set the energy a storage technology (flag `ps`) holds, in hours of output at
        full capacity.

        Writes `storage_duration`: one row per region with a value.

        Parameters
        ----------
        hours : RegionalValuesArray
            Duration in hours, by region.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> battery = (
        ...     TechnologyEntity(
        ...         "C_BAT", "C_elc", DatasetIdentifier(CANOESector.Commercial, "DOC", "001"),
        ...         flag=TechnologyTypeCode.PS,
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=0.85))
        ...     .with_storage_duration(RegionalValuesArray(regions, fill=4))
        ... )
        >>> battery.build(db)
        >>> db.execute("SELECT region, tech, duration FROM storage_duration").fetchall()
        [('ON', 'C_BAT', 4.0)]
        """
        self.storage_duration = Parameter(
            hours, ParameterMetadata(notes, reference_code, data_quality)
        )
        return self

    def with_limit_activity(
        self,
        activity: RegionPeriodArray,
        operator: OperatorCode = OperatorCode.LE,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Limit the technology's total output over each period's year, all vintages
        together.

        Writes `limit_activity`: one row per (region, period) with a value. The
        technology can have one limit per operator (e.g. a lower and an upper
        bound); calling it again with the same operator replaces that limit.

        Parameters
        ----------
        activity : RegionPeriodArray
            Annual output by region and period.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact output (`e`).

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> chp = (
        ...     TechnologyEntity(
        ...         "C_CHP", "C_elc", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025], fill=0.4))
        ...     .with_limit_activity(
        ...         RegionPeriodArray(regions, [2025], fill=9.5), OperatorCode.GE, units="PJ"
        ...     )
        ...     .with_limit_activity(
        ...         RegionPeriodArray(regions, [2025], fill=10.0), OperatorCode.LE, units="PJ"
        ...     )
        ... )
        >>> chp.build(db)
        >>> db.execute(
        ...     "SELECT region, period, tech_or_group, operator, activity, units"
        ...     " FROM limit_activity"
        ... ).fetchall()
        [('ON', 2025, 'C_CHP', 'ge', 9.5, 'PJ'), ('ON', 2025, 'C_CHP', 'le', 10.0, 'PJ')]
        """
        self.activity_limits[operator] = Parameter(
            activity, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_limit_capacity(
        self,
        capacity: RegionPeriodArray,
        operator: OperatorCode = OperatorCode.LE,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
        units: str | None = None,
    ):
        """
        Limit the technology's total installed capacity in each period, all vintages
        together, e.g. the resource available to a wind farm.

        Writes `limit_capacity`: one row per (region, period) with a value. The
        technology can have one limit per operator; calling it again with the same
        operator replaces that limit.

        Parameters
        ----------
        capacity : RegionPeriodArray
            Capacity by region and period.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact capacity (`e`).

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> panels = (
        ...     TechnologyEntity(
        ...         "C_PV", "C_elc", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_limit_capacity(
        ...         RegionPeriodArray(regions, [2025, 2030], fill=0.5), units="GW"
        ...     )
        ... )
        >>> panels.build(db)
        >>> db.execute(
        ...     "SELECT region, period, tech_or_group, operator, capacity, units"
        ...     " FROM limit_capacity"
        ... ).fetchall()
        [('ON', 2025, 'C_PV', 'le', 0.5, 'GW'), ('ON', 2030, 'C_PV', 'le', 0.5, 'GW')]
        """
        self.capacity_limits[operator] = Parameter(
            capacity, ParameterMetadata(notes, reference_code, data_quality, units)
        )
        return self

    def with_capacity_factor(
        self,
        capacity_factors: RegionSeasonTodArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Set the capacity factor of every vintage in each time slice: the fraction of
        its capacity the technology can use, e.g. the wind available in that hour.

        Writes `capacity_factor_tech`: one row per (region, season, time of day) with
        a value. Values must be within [0, 1].

        Parameters
        ----------
        capacity_factors : RegionSeasonTodArray
            Capacity factor by region and time slice.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> panels = (
        ...     TechnologyEntity(
        ...         "C_PV", "C_elc", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_capacity_factor(
        ...         RegionSeasonTodArray(regions, ["D001"], ["H01", "H02"], fill=0.0)
        ...     )
        ... )
        >>> panels.capacity_factors.values.set(0.3, tod="H02")
        >>> panels.build(db)
        >>> db.execute(
        ...     "SELECT region, season, tod, tech, factor FROM capacity_factor_tech"
        ... ).fetchall()
        [('ON', 'D001', 'H01', 'C_PV', 0.0), ('ON', 'D001', 'H02', 'C_PV', 0.3)]
        """
        self.capacity_factors = Parameter(
            capacity_factors, ParameterMetadata(notes, reference_code, data_quality)
        )
        return self

    def with_capacity_factor_process(
        self,
        capacity_factors: RegionVintageSeasonTodArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Set the capacity factor of each vintage in each time slice, for technologies
        whose profile changes between vintages. Where set, it overrides the
        technology's capacity factor (see `with_capacity_factor`).

        Writes `capacity_factor_process`: one row per (region, vintage, season, time
        of day) with a value. Values must be within [0, 1], and every (region,
        vintage) needs an efficiency.

        Parameters
        ----------
        capacity_factors : RegionVintageSeasonTodArray
            Capacity factor by region, vintage and time slice.
        """
        self.process_capacity_factors = Parameter(
            capacity_factors, ParameterMetadata(notes, reference_code, data_quality)
        )
        return self

    def with_limit_seasonal_capacity_factor(
        self,
        capacity_factors: RegionSeasonArray,
        operator: OperatorCode = OperatorCode.LE,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Limit the average capacity factor of the technology over each season, all
        vintages together, leaving its use within the season free (e.g. a
        reservoir's daily water).

        Writes `limit_seasonal_capacity_factor`: one row per (region, season) with a
        value. Values must be within [0, 1]. The technology can have one limit per
        operator; calling it again with the same operator replaces that limit.

        Parameters
        ----------
        capacity_factors : RegionSeasonArray
            Capacity factor by region and season.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact factor (`e`).
        """
        self.seasonal_capacity_factor_limits[operator] = Parameter(
            capacity_factors, ParameterMetadata(notes, reference_code, data_quality)
        )
        return self

    def with_reserve_capacity_derate(
        self,
        factors: RegionVintageSeasonArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Set the share of each vintage's available output that counts towards the
        planning reserve margin in each season, when Temoa runs with a dynamic
        reserve margin (storage: the share of its net discharge). Only for
        technologies in the reserve (see `set_reserve`); Temoa takes 1 where unset.

        Writes `reserve_capacity_derate`: one row per (region, season, vintage) with
        a value. Values must be within [0, 1], and every (region, vintage) needs an
        efficiency.

        Parameters
        ----------
        factors : RegionVintageSeasonArray
            Derate by region, vintage and season.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> turbine = (
        ...     TechnologyEntity(
        ...         "C_GT", "C_elc", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .set_reserve()
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025], fill=0.4))
        ...     .with_reserve_capacity_derate(
        ...         RegionVintageSeasonArray(regions, [2025], ["D001"], fill=0.9)
        ...     )
        ... )
        >>> turbine.build(db)
        >>> db.execute(
        ...     "SELECT region, season, tech, vintage, factor FROM reserve_capacity_derate"
        ... ).fetchall()
        [('ON', 'D001', 'C_GT', 2025, 0.9)]
        """
        self.reserve_capacity_derate = Parameter(
            factors, ParameterMetadata(notes, reference_code, data_quality)
        )
        return self

    def with_ramp_rates(
        self,
        up: RegionalValuesArray,
        down: RegionalValuesArray,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Limit the change of output from one time slice to the next, as a fraction of
        capacity per hour.

        Writes `ramp_up_hourly` and `ramp_down_hourly`: one row per region with a
        value. Values must be within (0, 1].

        Parameters
        ----------
        up, down : RegionalValuesArray
            Largest hourly increase and decrease, by region.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> regions = [CANOEProvince.ONTARIO]
        >>> rates = RegionalValuesArray(regions, fill=0.25)
        >>> turbine = (
        ...     TechnologyEntity(
        ...         "C_GT", "C_elc", DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        ...     )
        ...     .with_efficiency("C_ng", RegionVintageArray(regions, [2025], fill=0.4))
        ...     .with_ramp_rates(rates, rates)
        ... )
        >>> turbine.build(db)
        >>> db.execute("SELECT region, tech, rate FROM ramp_up_hourly").fetchall()
        [('ON', 'C_GT', 0.25)]
        >>> db.execute("SELECT region, tech, rate FROM ramp_down_hourly").fetchall()
        [('ON', 'C_GT', 0.25)]
        """
        metadata = ParameterMetadata(notes, reference_code, data_quality)
        self.ramp_up = Parameter(up, metadata)
        self.ramp_down = Parameter(down, metadata)
        return self

    def validate(self) -> None:
        """
        Check the parameters are consistent before writing them (called by `build`).

        Raises
        ------
        ValueError
            On the first inconsistency found; see the class docstring for the list.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> data_id = DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        >>> TechnologyEntity("C_EMPTY", "C_D_DOC", data_id).validate()
        Traceback (most recent call last):
        ...
        ValueError: Technology C_EMPTY has no inputs (no efficiencies)

        Existing capacity needs an efficiency for its vintage:

        >>> regions = [CANOEProvince.ONTARIO]
        >>> (
        ...     TechnologyEntity("C_OLD", "C_D_DOC", data_id)
        ...     .with_efficiency("C_elc", RegionVintageArray(regions, [2025], fill=1.0))
        ...     .with_existing_capacity(RegionVintageArray(regions, [2020], fill=5.0))
        ...     .validate()
        ... )
        Traceback (most recent call last):
        ...
        ValueError: Technology C_OLD: existing capacity without efficiency at Ontario, 2020
        """
        if not self.efficiencies:
            raise ValueError(f"Technology {self.name} has no inputs (no efficiencies)")

        # Parameters that were set but have no values (all NaN)
        parameters: dict[str, Parameter[Any] | None] = {
            **{
                f"efficiency ({i} -> {o})": p for (i, o), p in self.efficiencies.items()
            },
            **{f"input split ({i})": s.parameter for i, s in self.input_splits.items()},
            "lifetime": self.lifetime,
            "capacity to activity": self.capacity_to_activity,
            "existing capacity": self.existing_capacity,
            "investment cost": self.investment_cost,
            "fixed cost": self.fixed_cost,
            "variable cost": self.variable_cost,
            **{
                f"annual capacity factor limit ({o}, {operator})": limit.parameter
                for (o, operator), limit in self.capacity_factor_limits.items()
            },
            "process lifetime": self.process_lifetime,
            "survival curve": self.survival_curve,
            "storage duration": self.storage_duration,
            **{
                f"activity limit ({operator})": limit
                for operator, limit in self.activity_limits.items()
            },
            **{
                f"capacity limit ({operator})": limit
                for operator, limit in self.capacity_limits.items()
            },
            "ramp up rate": self.ramp_up,
            "ramp down rate": self.ramp_down,
            **{
                f"embodied emission ({emission})": emissions
                for emission, emissions in self.embodied_emissions.items()
            },
        }
        for parameter_name, parameter in parameters.items():
            if parameter is not None and not parameter.values.to_records():
                raise ValueError(
                    f"Technology {self.name}: {parameter_name} was set but has no values"
                )

        # Ramp rates within (0, 1]
        ramp_rates: dict[str, Parameter[Any] | None] = {
            "ramp up rate": self.ramp_up,
            "ramp down rate": self.ramp_down,
        }
        for parameter_name, parameter in ramp_rates.items():
            if parameter is None:
                continue
            for record in parameter.values.to_records():
                value = record["value"]
                if value > 1 or value <= 0:
                    raise ValueError(
                        f"Technology {self.name}: {parameter_name} {value} outside "
                        + f"(0, 1] at {record['region']}"
                    )

        # Temoa retires capacity of non-storage technologies with capacity only
        if self.retirable and (
            self.flag == TechnologyTypeCode.PS or self.unlimited_capacity
        ):
            raise ValueError(
                f"Technology {self.name}: retirement on a storage technology or one "
                + "with unlimited capacity"
            )

        # The reserve margin only counts technologies in the reserve
        if not self.reserve and self.reserve_capacity_derate:
            raise ValueError(
                f"Technology {self.name}: reserve capacity derate on a technology "
                + "that is not in the reserve (see set_reserve)"
            )

        # Capacity factors: checked on the arrays (millions of cells), within [0, 1]
        time_sliced: dict[str, Parameter[Any] | None] = {
            "capacity factor": self.capacity_factors,
            "process capacity factor": self.process_capacity_factors,
            **{
                f"seasonal capacity factor limit ({operator})": limit
                for operator, limit in self.seasonal_capacity_factor_limits.items()
            },
            "reserve capacity derate": self.reserve_capacity_derate,
        }
        for parameter_name, parameter in time_sliced.items():
            if parameter is None:
                continue
            data = parameter.values.data
            if np.isnan(data).all():
                raise ValueError(
                    f"Technology {self.name}: {parameter_name} was set but has no values"
                )
            if np.nanmin(data) < 0 or np.nanmax(data) > 1:
                raise ValueError(
                    f"Technology {self.name}: {parameter_name} outside [0, 1] "
                    + f"({np.nanmin(data)} to {np.nanmax(data)})"
                )

        # Storage parameters only for storage technologies
        if self.flag != TechnologyTypeCode.PS and (
            self.storage_duration or self.seasonal_storage
        ):
            raise ValueError(
                f"Technology {self.name}: storage duration or seasonal storage on a "
                + f"technology that is not storage (flag {self.flag})"
            )

        # (region, vintage) cells with at least one efficiency
        efficiency_cells: set[tuple[CANOEProvince, int]] = set()
        for (
            input_commodity,
            output_commodity,
        ), efficiency in self.efficiencies.items():
            for record in efficiency.values.to_records():
                if record["value"] <= 0:
                    raise ValueError(
                        f"Technology {self.name}: non-positive efficiency {record['value']} "
                        + f"for {input_commodity} -> {output_commodity} "
                        + f"at {record['region']}, {record['vintage']}"
                    )
                efficiency_cells.add((record["region"], record["vintage"]))

        # Capacity factor limits
        not_outputs = {o for o, _ in self.capacity_factor_limits} - set(self.outputs)
        if not_outputs:
            raise ValueError(
                f"Technology {self.name}: capacity factor limits for commodities that are not outputs: {not_outputs}"
            )

        # Emission factors
        for (emission, input_commodity), factor in self.input_emission_factors.items():
            if input_commodity not in self.inputs:
                raise ValueError(
                    f"Technology {self.name}: {emission} emission factor for "
                    + f"{input_commodity}, which is not an input"
                )
            if isinstance(factor.values, float | int):
                continue
            input_cells = {
                (record["region"], record["vintage"])
                for (i, _), efficiency in self.efficiencies.items()
                if i == input_commodity
                for record in efficiency.values.to_records()
            }
            factor_cells = [
                (record["region"], record["vintage"])
                for record in factor.values.to_records()
            ]
            if not factor_cells:
                raise ValueError(
                    f"Technology {self.name}: {emission} emission factor for "
                    + f"{input_commodity} was set but has no values"
                )
            for region, vintage in factor_cells:
                if (region, vintage) not in input_cells:
                    raise ValueError(
                        f"Technology {self.name}: {emission} emission factor for "
                        + f"{input_commodity} without efficiency at {region}, {vintage}"
                    )

        # Input splits
        not_inputs = set(self.input_splits) - set(self.inputs)
        if not_inputs:
            raise ValueError(
                f"Technology {self.name}: input splits for commodities that are not inputs: {not_inputs}"
            )
        split_totals: dict[tuple[CANOEProvince, int], float] = {}
        for split in self.input_splits.values():
            for record in split.parameter.values.to_records():
                key = (record["region"], record["period"])
                split_totals[key] = split_totals.get(key, 0.0) + record["value"]
        for (region, period), total in split_totals.items():
            if total > 1 + 1e-9:
                raise ValueError(
                    f"Technology {self.name}: input splits add up to {total} (> 1) "
                    + f"at {region}, {period}"
                )

        # Existing capacity, investment costs, embodied emissions and
        # annual capacity factor limits
        vintage_parameters = {
            "existing capacity": self.existing_capacity,
            "investment cost": self.investment_cost,
            **{
                f"{emission} embodied emission": emissions
                for emission, emissions in self.embodied_emissions.items()
            },
            **{
                f"{operator.value} capacity factor limit of {output}": limit.parameter
                for (output, operator), limit in self.capacity_factor_limits.items()
            },
        }
        for parameter_name, parameter in vintage_parameters.items():
            if parameter is None:
                continue
            for record in parameter.values.to_records():
                if (record["region"], record["vintage"]) not in efficiency_cells:
                    raise ValueError(
                        f"Technology {self.name}: {parameter_name} without efficiency "
                        + f"at {record['region']}, {record['vintage']}"
                    )

        # Variable costs need an efficiency for their vintage
        if self.variable_cost:
            for record in self.variable_cost.values.to_records():
                if (record["region"], record["vintage"]) not in efficiency_cells:
                    raise ValueError(
                        f"Technology {self.name}: variable cost without efficiency "
                        + f"at {record['region']}, {record['vintage']}"
                    )

        # Process capacity factors and derates need an efficiency for their vintage
        by_vintage_and_time: dict[str, Parameter[Any] | None] = {
            "process capacity factor": self.process_capacity_factors,
            "reserve capacity derate": self.reserve_capacity_derate,
        }
        for parameter_name, parameter in by_vintage_and_time.items():
            if parameter is None:
                continue
            values = parameter.values
            # (region, vintage) with any value, from the array (millions of cells)
            time_axes = tuple(range(2, values.data.ndim))
            has_value = ~np.isnan(values.data).all(axis=time_axes)
            for i, j in zip(*np.nonzero(has_value)):
                region = values.coords["region"][i]
                vintage = values.coords["vintage"][j]
                if (region, vintage) not in efficiency_cells:
                    raise ValueError(
                        f"Technology {self.name}: {parameter_name} without "
                        + f"efficiency at {region}, {vintage}"
                    )

        # Process lifetimes need an efficiency for their vintage
        if self.process_lifetime:
            for record in self.process_lifetime.values.to_records():
                if (record["region"], record["vintage"]) not in efficiency_cells:
                    raise ValueError(
                        f"Technology {self.name}: process lifetime without efficiency "
                        + f"at {record['region']}, {record['vintage']}"
                    )

        # Survival curves: 1 at age 0, never increasing, positive until they end at 0
        # (Temoa's rules); their end is the vintage's lifetime, so no process lifetime
        curves = self._survival_curves()
        process_lifetime_cells = (
            {
                (r["region"], r["vintage"])
                for r in self.process_lifetime.values.to_records()
            }
            if self.process_lifetime
            else set()
        )
        for (region, vintage), curve in curves.items():
            where = f"at {region}, {vintage}"
            if (region, vintage) not in efficiency_cells:
                raise ValueError(
                    f"Technology {self.name}: survival curve without efficiency {where}"
                )
            if (region, vintage) in process_lifetime_cells:
                raise ValueError(
                    f"Technology {self.name}: survival curve and process lifetime "
                    + f"{where}; the curve sets the lifetime"
                )
            first_age, first_fraction = curve[0]
            if first_age != 0 or first_fraction != 1:
                raise ValueError(
                    f"Technology {self.name}: survival curve {where} starts at "
                    + f"{first_fraction} at age {first_age} instead of 1 at age 0"
                )
            last_age, last_fraction = curve[-1]
            if last_fraction != 0:
                raise ValueError(
                    f"Technology {self.name}: survival curve {where} ends at "
                    + f"{last_fraction} instead of 0"
                )
            for (age, fraction), (_, previous) in zip(curve[1:], curve[:-1]):
                # Temoa's tolerance
                if fraction - previous > 1e-4:
                    raise ValueError(
                        f"Technology {self.name}: survival curve {where} increases "
                        + f"at age {age} ({previous} to {fraction})"
                    )
                # Temoa ends the curve at its first value below 1e-4
                if fraction < 1e-4 and age != last_age:
                    raise ValueError(
                        f"Technology {self.name}: survival curve {where} reaches 0 at "
                        + f"age {age}, before its last age {last_age}"
                    )

        # Fixed and variable costs only while the vintage is alive (the end of its
        # survival curve or its process lifetime where set, else the technology
        # lifetime)
        lifetimes: dict[CANOEProvince, float] = (
            {
                r["region"]: np.round(r["value"])
                for r in self.lifetime.values.to_records()
            }
            if self.lifetime
            else {}
        )
        process_lifetimes: dict[tuple[CANOEProvince, int], float] = (
            {
                (r["region"], r["vintage"]): np.round(r["value"])
                for r in self.process_lifetime.values.to_records()
            }
            if self.process_lifetime
            else {}
        ) | {key: curve[-1][0] for key, curve in curves.items()}
        period_parameters = {
            "fixed cost": self.fixed_cost,
            "variable cost": self.variable_cost,
        }
        for parameter_name, parameter in period_parameters.items():
            if parameter is None:
                continue
            for record in parameter.values.to_records():
                region = record["region"]
                vintage = record["vintage"]
                period = record["period"]
                if period < vintage:
                    raise ValueError(
                        f"Technology {self.name}: {parameter_name} for period {period} "
                        + f"before vintage {vintage} at {region}"
                    )
                lifetime = process_lifetimes.get(
                    (region, vintage), lifetimes.get(region)
                )
                if lifetime is not None and vintage + lifetime <= period:
                    raise ValueError(
                        f"Technology {self.name}: {parameter_name} for period {period} "
                        + f"after the end of life of vintage {vintage} at {region}"
                    )

    def build(self, db_conn: Connection):
        """
        Validate the technology and write it to the database.

        Writes the `technology` row (and its `technology_label`, plus `sector_label`
        if a sector is set), then one set of rows per parameter that was set. Rows
        that already exist are left untouched (insert or ignore).

        Parameters
        ----------
        db_conn : Connection
            Open connection; the caller manages the transaction.

        Raises
        ------
        ValueError
            If `validate` fails. Nothing is written in that case.
        """
        self.validate()
        options = self.row_options

        # Sector label
        if self.sector is not None:
            write_label(db_conn, self.sector)

        # Technology table
        technology = Technology(
            tech=self.name,
            flag=self.flag,
            # Same value `write_label` registers in sector_label
            sector=self.sector.name.lower() if self.sector is not None else None,
            description=self.description,
            unlim_cap=self.unlimited_capacity,
            annual=self.annual,
            reserve=self.reserve,
            curtail=self.curtailable,
            retire=self.retirable,
            seas_stor=self.seasonal_storage,
            data_id=options.dataset_code(),
        )
        sql, params = Technology.to_insert_or_ignore_sql(technology)
        write_label(db_conn, technology)
        db_conn.execute(sql, params)

        # Lifetimes
        if self.lifetime:
            meta = self.lifetime.metadata
            lifetimes = [
                LifetimeTech(
                    region=row["region"].short(),
                    tech=self.name,
                    lifetime=np.round(row["value"]),
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.lifetime.values.to_records())
            ]
            sql, params = LifetimeTech.bulk_insert_or_ignore_sql(
                lifetimes, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Lifetimes by vintage
        if self.process_lifetime:
            meta = self.process_lifetime.metadata
            process_lifetimes = [
                LifetimeProcess(
                    region=row["region"].short(),
                    tech=self.name,
                    vintage=row["vintage"],
                    lifetime=np.round(row["value"]),
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.process_lifetime.values.to_records())
            ]
            sql, params = LifetimeProcess.bulk_insert_or_ignore_sql(
                process_lifetimes, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Survival curves, at the year of each age, and the lifetimes they set
        if self.survival_curve:
            meta = self.survival_curve.metadata
            survival_curves = [
                LifetimeSurvivalCurve(
                    region=row["region"].short(),
                    period=row["vintage"] + int(row["age"]),
                    tech=self.name,
                    vintage=row["vintage"],
                    fraction=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.survival_curve.values.to_records())
            ]
            sql, params = LifetimeSurvivalCurve.bulk_insert_or_ignore_sql(
                survival_curves, include_nulls=True
            )
            db_conn.executemany(sql, params)
            curve_lifetimes = [
                LifetimeProcess(
                    region=region.short(),
                    tech=self.name,
                    vintage=vintage,
                    lifetime=curve[-1][0],
                    units="year",
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(region),
                    **options.data_quality(meta, i),
                )
                for i, ((region, vintage), curve) in enumerate(
                    self._survival_curves().items()
                )
            ]
            sql, params = LifetimeProcess.bulk_insert_or_ignore_sql(
                curve_lifetimes, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # C2A
        if self.capacity_to_activity:
            meta = self.capacity_to_activity.metadata
            capacity_to_activity = [
                CapacityToActivity(
                    region=row["region"].short(),
                    tech=self.name,
                    c2a=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.capacity_to_activity.values.to_records())
            ]
            sql, params = CapacityToActivity.bulk_insert_or_ignore_sql(
                capacity_to_activity, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Efficiencies (one set of rows per input and output)
        for (
            input_commodity,
            output_commodity,
        ), efficiency in self.efficiencies.items():
            meta = efficiency.metadata
            efficiencies = [
                Efficiency(
                    region=row["region"].short(),
                    input_comm=input_commodity,
                    tech=self.name,
                    vintage=row["vintage"],
                    output_comm=output_commodity,
                    efficiency=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(efficiency.values.to_records())
            ]
            sql, params = Efficiency.bulk_insert_or_ignore_sql(
                efficiencies, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Existing capacities
        if self.existing_capacity:
            meta = self.existing_capacity.metadata
            existing_capacities = [
                ExistingCapacity(
                    region=row["region"].short(),
                    tech=self.name,
                    vintage=row["vintage"],
                    capacity=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.existing_capacity.values.to_records())
            ]
            sql, params = ExistingCapacity.bulk_insert_or_ignore_sql(
                existing_capacities, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Investment costs
        if self.investment_cost:
            meta = self.investment_cost.metadata
            investment_costs = [
                CostInvest(
                    region=row["region"].short(),
                    tech=self.name,
                    vintage=row["vintage"],
                    cost=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.investment_cost.values.to_records())
            ]
            sql, params = CostInvest.bulk_insert_or_ignore_sql(
                investment_costs, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Fixed costs
        if self.fixed_cost:
            meta = self.fixed_cost.metadata
            fixed_costs = [
                CostFixed(
                    region=row["region"].short(),
                    period=row["period"],
                    tech=self.name,
                    vintage=row["vintage"],
                    cost=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.fixed_cost.values.to_records())
            ]
            sql, params = CostFixed.bulk_insert_or_ignore_sql(
                fixed_costs, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Variable costs
        if self.variable_cost:
            meta = self.variable_cost.metadata
            variable_costs = [
                CostVariable(
                    region=row["region"].short(),
                    period=row["period"],
                    tech=self.name,
                    vintage=row["vintage"],
                    cost=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.variable_cost.values.to_records())
            ]
            sql, params = CostVariable.bulk_insert_or_ignore_sql(
                variable_costs, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Annual capacity factor limits (one set of rows per output and operator)
        for (output_commodity, _), limit in self.capacity_factor_limits.items():
            meta = limit.parameter.metadata
            capacity_factors = [
                LimitAnnualCapacityFactor(
                    region=row["region"].short(),
                    tech_or_group=self.name,
                    vintage=row["vintage"],
                    output_comm=output_commodity,
                    operator=limit.operator,
                    factor=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(limit.parameter.values.to_records())
            ]
            sql, params = LimitAnnualCapacityFactor.bulk_insert_or_ignore_sql(
                capacity_factors, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Input splits (one set of rows per input)
        for input_commodity, split in self.input_splits.items():
            meta = split.parameter.metadata
            split_model = (
                LimitTechInputSplitAnnual if split.annual else LimitTechInputSplit
            )
            input_splits = [
                split_model(
                    region=row["region"].short(),
                    period=row["period"],
                    input_comm=input_commodity,
                    tech=self.name,
                    operator=split.operator,
                    proportion=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(split.parameter.values.to_records())
            ]
            sql, params = split_model.bulk_insert_or_ignore_sql(
                input_splits, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Emission activities (one set of rows per emission and input), per unit of
        # output: factor per unit of input divided by the efficiency of each flow
        for (emission, input_commodity), factor in self.input_emission_factors.items():
            meta = factor.metadata
            factor_by_cell: dict[tuple[CANOEProvince, int], float] | None = (
                None
                if isinstance(factor.values, float | int)
                else {
                    (r["region"], r["vintage"]): r["value"]
                    for r in factor.values.to_records()
                }
            )
            # (output commodity, efficiency record, factor) for every efficiency row
            # of the input that has a factor
            flows = [
                (
                    output_commodity,
                    record,
                    factor.values
                    if factor_by_cell is None
                    else factor_by_cell.get((record["region"], record["vintage"])),
                )
                for (i, output_commodity), efficiency in self.efficiencies.items()
                if i == input_commodity
                for record in efficiency.values.to_records()
            ]
            flows = [flow for flow in flows if flow[2] is not None]
            emission_activities = [
                EmissionActivity(
                    region=record["region"].short(),
                    emis_comm=emission,
                    input_comm=input_commodity,
                    tech=self.name,
                    vintage=record["vintage"],
                    output_comm=output_commodity,
                    activity=value / record["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(record["region"]),
                    **options.data_quality(meta, i),
                )
                for i, (output_commodity, record, value) in enumerate(flows)
            ]
            if not emission_activities:
                continue
            sql, params = EmissionActivity.bulk_insert_or_ignore_sql(
                emission_activities, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Embodied emissions
        for emission, emissions in self.embodied_emissions.items():
            meta = emissions.metadata
            embodied = [
                EmissionEmbodied(
                    region=row["region"].short(),
                    emis_comm=emission,
                    tech=self.name,
                    vintage=row["vintage"],
                    value=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(emissions.values.to_records())
            ]
            sql, params = EmissionEmbodied.bulk_insert_or_ignore_sql(
                embodied, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Storage duration
        if self.storage_duration:
            meta = self.storage_duration.metadata
            durations = [
                StorageDuration(
                    region=row["region"].short(),
                    tech=self.name,
                    duration=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(self.storage_duration.values.to_records())
            ]
            sql, params = StorageDuration.bulk_insert_or_ignore_sql(
                durations, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Activity limits (one set of rows per operator)
        for operator, limit in self.activity_limits.items():
            meta = limit.metadata
            activity_limits = [
                LimitActivity(
                    region=row["region"].short(),
                    period=row["period"],
                    tech_or_group=self.name,
                    operator=operator,
                    activity=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(limit.values.to_records())
            ]
            sql, params = LimitActivity.bulk_insert_or_ignore_sql(
                activity_limits, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Capacity limits (one set of rows per operator)
        for operator, limit in self.capacity_limits.items():
            meta = limit.metadata
            capacity_limits = [
                LimitCapacity(
                    region=row["region"].short(),
                    period=row["period"],
                    tech_or_group=self.name,
                    operator=operator,
                    capacity=row["value"],
                    units=meta.units,
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(limit.values.to_records())
            ]
            sql, params = LimitCapacity.bulk_insert_or_ignore_sql(
                capacity_limits, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Ramp rates
        for model, parameter in (
            (RampUpHourly, self.ramp_up),
            (RampDownHourly, self.ramp_down),
        ):
            if not parameter:
                continue
            meta = parameter.metadata
            rates = [
                model(
                    region=row["region"].short(),
                    tech=self.name,
                    rate=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(parameter.values.to_records())
            ]
            sql, params = model.bulk_insert_or_ignore_sql(rates, include_nulls=True)
            db_conn.executemany(sql, params)

        # Time-sliced tables: hourly, up to millions of rows, so plain tuples (one
        # per row, columns spelled out) streamed into SQLite instead of one model
        # per row; their values were checked on the arrays by `validate`
        quality_columns = ("dq_cred", "dq_geog", "dq_struc", "dq_tech", "dq_time")

        # Capacity factors
        if self.capacity_factors:
            meta = self.capacity_factors.metadata
            quality = options.data_quality(meta, 0)
            sql = (
                f"INSERT OR IGNORE INTO {CapacityFactorTech.__table_name__} "
                + "(region, season, tod, tech, factor, notes, data_source, "
                + "dq_cred, dq_geog, dq_struc, dq_tech, dq_time, data_id) "
                + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            db_conn.executemany(
                sql,
                (
                    (
                        row["region"].short(),  # region
                        row["season"],  # season
                        row["tod"],  # tod
                        self.name,  # tech
                        float(row["value"]),  # factor
                        options.notes(meta, i),  # notes
                        options.reference(meta, i),  # data_source
                        *(quality.get(c) if i == 0 else None for c in quality_columns),
                        options.dataset_code(row["region"]),  # data_id
                    )
                    for i, row in enumerate(self.capacity_factors.values.to_records())
                ),
            )

        # Capacity factors by vintage
        if self.process_capacity_factors:
            meta = self.process_capacity_factors.metadata
            quality = options.data_quality(meta, 0)
            sql = (
                f"INSERT OR IGNORE INTO {CapacityFactorProcess.__table_name__} "
                + "(region, season, tod, tech, vintage, factor, notes, data_source, "
                + "dq_cred, dq_geog, dq_struc, dq_tech, dq_time, data_id) "
                + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            db_conn.executemany(
                sql,
                (
                    (
                        row["region"].short(),  # region
                        row["season"],  # season
                        row["tod"],  # tod
                        self.name,  # tech
                        row["vintage"],  # vintage
                        float(row["value"]),  # factor
                        options.notes(meta, i),  # notes
                        options.reference(meta, i),  # data_source
                        *(quality.get(c) if i == 0 else None for c in quality_columns),
                        options.dataset_code(row["region"]),  # data_id
                    )
                    for i, row in enumerate(
                        self.process_capacity_factors.values.to_records()
                    )
                ),
            )

        # Seasonal capacity factor limits (one set of rows per operator)
        for operator, limit in self.seasonal_capacity_factor_limits.items():
            meta = limit.metadata
            quality = options.data_quality(meta, 0)
            sql = (
                f"INSERT OR IGNORE INTO {LimitSeasonalCapacityFactor.__table_name__} "
                + "(region, season, tech_or_group, operator, factor, notes, "
                + "data_source, dq_cred, dq_geog, dq_struc, dq_tech, dq_time, data_id) "
                + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            db_conn.executemany(
                sql,
                (
                    (
                        row["region"].short(),  # region
                        row["season"],  # season
                        self.name,  # tech_or_group
                        operator.value,  # operator
                        float(row["value"]),  # factor
                        options.notes(meta, i),  # notes
                        options.reference(meta, i),  # data_source
                        *(quality.get(c) if i == 0 else None for c in quality_columns),
                        options.dataset_code(row["region"]),  # data_id
                    )
                    for i, row in enumerate(limit.values.to_records())
                ),
            )

        # Reserve capacity derates
        if self.reserve_capacity_derate:
            meta = self.reserve_capacity_derate.metadata
            quality = options.data_quality(meta, 0)
            sql = (
                f"INSERT OR IGNORE INTO {ReserveCapacityDerate.__table_name__} "
                + "(region, season, tech, vintage, factor, notes, data_source, "
                + "dq_cred, dq_geog, dq_struc, dq_tech, dq_time, data_id) "
                + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            db_conn.executemany(
                sql,
                (
                    (
                        row["region"].short(),  # region
                        row["season"],  # season
                        self.name,  # tech
                        row["vintage"],  # vintage
                        float(row["value"]),  # factor
                        options.notes(meta, i),  # notes
                        options.reference(meta, i),  # data_source
                        *(quality.get(c) if i == 0 else None for c in quality_columns),
                        options.dataset_code(row["region"]),  # data_id
                    )
                    for i, row in enumerate(
                        self.reserve_capacity_derate.values.to_records()
                    )
                ),
            )
