"""
TEMPORARY (decision D7): simple dummy parameters of the transportation sector, to
build and inspect the goal models before the real parameters exist (step 4 of
`TRANSPORTATION_MIGRATION_PLAN.md`). Every frame has the shape the entity builders
take (see `entities.py`); the values are placeholders, not data. Delete this module
once the parameter functions replace it.

The values are sized so the model can be feasible: the existing stock serves half of
each demand in the first model period, and the chargers' forced output is small.
"""

import numpy as np
import pandas as pd

from canoe.common import CANOEEmission, CANOEFuel, CANOEProvince
from canoe.common.time_slices import TimeSlice

from .costs import manufacturing_costs
from .entities import InfrastructureParameters, VehicleParameters
from .infrastructure import charger_capacity_factors, charging_capacity_factors
from .technology_catalog import (
    Infrastructure,
    InfrastructureTechnology,
    TransportClass,
    TransportDemand,
    VehicleTechnology,
)
from .utilisation import road_capacity_to_activity


def dummy_notes() -> str:
    return "DUMMY placeholder (D7), not data"


def dummy_base_demands(provinces: list[CANOEProvince]) -> pd.DataFrame:
    """
    100 billion passenger-km or tonne-km of every demand (50 PJ off-road) in the base
    year.

    Returns columns `region`, `demand` (`TransportDemand`) and `value`.
    """
    return pd.DataFrame(
        [
            (region, demand, 50.0 if demand is TransportDemand.OffRoad else 100.0)
            for region in provinces
            for demand in TransportDemand
        ],
        columns=["region", "demand", "value"],
    )


def dummy_gdp_series() -> pd.DataFrame:
    """
    A national GDP growing 1% a year from 2000 to 2100, as the series tables of
    `canoe.common.projections` (columns `region`, `year`, `value`, `source`).
    """
    return pd.DataFrame(
        [(None, year, 1.01 ** (year - 2000), "DUMMY") for year in range(2000, 2101)],
        columns=["region", "year", "value", "source"],
    )


def dummy_car_growth_rates(provinces: list[CANOEProvince]) -> pd.DataFrame:
    """
    Cars growing 1.5% a year in every province (option `car_demand =
    "extrapolated"`). Returns columns `region` and `rate`.
    """
    return pd.DataFrame(
        [(region, 0.015) for region in provinces], columns=["region", "rate"]
    )


def dummy_source_survival() -> pd.Series:
    """
    A source survival curve stopping at 25 years with 4% still on the road: a
    Weibull curve (shape 3, scale 17 years), retiring faster with age, median 16
    years.
    """
    return pd.Series(
        [float(np.exp(-((age / 17) ** 3))) for age in range(26)], index=range(26)
    )


def dummy_fixed_lifetimes(provinces: list[CANOEProvince]) -> pd.DataFrame:
    """
    Lifetimes of the classes without a survival curve: 15 years (motorcycles,
    buses), 30 (air, rail, marine). Returns columns `region`, `transport_class` and
    `lifetime`.
    """
    return pd.DataFrame(
        [
            (region, c, 15.0 if c.is_road() else 30.0)
            for region in provinces
            for c in TransportClass
            if not c.has_survival_curve()
        ],
        columns=["region", "transport_class", "lifetime"],
    )


def dummy_vehicle_parameters(
    technologies: list[VehicleTechnology],
    demands: pd.DataFrame,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
    lifetime: pd.DataFrame,
    survival_curve: pd.DataFrame,
    retail_price_equivalent: tuple[float, float] | None,
    embodied_emissions: bool,
) -> VehicleParameters:
    """
    Dummy parameters of `technologies`:
    - efficiency: 2 (electricity), 1.2 (hydrogen), 1 (plug-in hybrids), 0.6 (other
      fuels) per PJ, every vintage
    - existing capacity, in the last existing vintage only: each existing powertrain
      of a class serves an equal share of half the class's first-period demand
    - capacity to activity of `road_capacity_to_activity` (road), capacity factor
      0.02 (road)
    - plug-in hybrids: 60% fuel, 40% electricity
    - investment cost: retail price 45 M$ per thousand vehicles (road), as
      manufacturing cost (`costs.manufacturing_costs`) with a
      `retail_price_equivalent` (light-duty, medium/heavy-duty), except motorcycles
      and intercity buses (not ATB prices); 5 M$ per unit of yearly service (air,
      rail, marine)
    - variable cost 1 M$ per unit of activity while alive (until the end of its
      survival curve, else its lifetime)
    - if `embodied_emissions`: 10 kt CO2, 0.02 kt CH4 and 0.001 kt N2O per thousand
      new light-duty vehicles and trucks (the classes the old module covered)

    params:
    - demands: projected, columns `region`, `period`, `demand`, `value`
    - lifetime, survival_curve: the frames of `VehicleParameters`, kept as they are
    """
    embodied = {
        CANOEEmission.CO2: 10.0,
        CANOEEmission.CH4: 0.02,
        CANOEEmission.N2O: 0.001,
    }
    embodied_classes = [
        TransportClass.Cars,
        TransportClass.PassengerLightTrucks,
        TransportClass.FreightLightTrucks,
        TransportClass.MediumTrucks,
        TransportClass.HeavyTrucks,
    ]
    first, last_existing = model_periods[0], existing_periods[-1]
    road_c2a = road_capacity_to_activity(provinces)
    # The same in every province
    capacity_to_activity = {
        row.transport_class: row.capacity_to_activity for row in road_c2a.itertuples()
    }
    capacity_factor = 0.02
    # Years until no vehicle of a vintage is left, by class (the same everywhere)
    end_of_life = {
        row.transport_class: row.lifetime for row in lifetime.itertuples()
    } | {
        transport_class: float(rows["age"].max())
        for transport_class, rows in survival_curve.groupby("transport_class")
    }
    not_atb = [TransportClass.Motorcycles, TransportClass.IntercityBuses]

    def efficiency(technology: VehicleTechnology) -> float:
        fuels = technology.powertrain.fuels()
        if len(fuels) > 1:
            return 1.0
        return {CANOEFuel.Electricity: 2.0, CANOEFuel.Hydrogen: 1.2}.get(fuels[0], 0.6)

    def activity_per_capacity(transport_class: TransportClass) -> float:
        if transport_class.is_road():
            return capacity_to_activity[transport_class] * capacity_factor
        return 1.0

    first_demand = {
        (row.region, row.demand): row.value
        for row in demands.loc[demands["period"] == first].itertuples()
    }

    def existing_capacity(
        region: CANOEProvince, technology: VehicleTechnology
    ) -> float:
        transport_class = technology.transport_class
        share = 0.5 / len(transport_class.existing_powertrains())
        activity = first_demand[(region, transport_class.demand())] * share
        return activity / activity_per_capacity(transport_class)

    def vintages(technology: VehicleTechnology) -> list[int]:
        return [last_existing] if technology.existing else model_periods

    keys = [
        (region, t, vintage)
        for t in technologies
        for region in provinces
        for vintage in vintages(t)
    ]
    columns = ["region", "transport_class", "powertrain", "vintage"]

    def row(region: CANOEProvince, t: VehicleTechnology, vintage: int) -> tuple:
        return (region, t.transport_class, t.powertrain, vintage)

    road_classes = [c for c in TransportClass if c.is_road()]
    retail = pd.DataFrame(
        [
            (*row(r, t, v), 45.0 if t.transport_class.is_road() else 5.0)
            for r, t, v in keys
            if not t.existing
        ],
        columns=[*columns, "cost"],
    )
    atb = retail["transport_class"].isin([c for c in road_classes if c not in not_atb])
    investment_cost = (
        retail
        if retail_price_equivalent is None
        else pd.concat(
            [
                manufacturing_costs(retail.loc[atb], *retail_price_equivalent),
                retail.loc[~atb],
            ]
        )
    )
    notes = dummy_notes()
    return VehicleParameters(
        efficiency=pd.DataFrame(
            [(*row(r, t, v), efficiency(t)) for r, t, v in keys],
            columns=[*columns, "efficiency"],
        ),
        existing_capacity=pd.DataFrame(
            [
                (*row(r, t, v), existing_capacity(r, t))
                for r, t, v in keys
                if t.existing
            ],
            columns=[*columns, "capacity"],
        ),
        lifetime=lifetime,
        capacity_to_activity=road_c2a,
        capacity_factor=pd.DataFrame(
            [(r, c, capacity_factor) for r in provinces for c in road_classes],
            columns=["region", "transport_class", "factor"],
        ),
        input_split=pd.DataFrame(
            [
                (r, t.transport_class, t.powertrain, period, fuel, share)
                for t in technologies
                if len(t.powertrain.fuels()) > 1
                for r in provinces
                for period in model_periods
                for fuel, share in zip(t.powertrain.fuels(), [0.6, 0.4], strict=True)
            ],
            columns=[
                "region",
                "transport_class",
                "powertrain",
                "period",
                "fuel",
                "share",
            ],
        ),
        investment_cost=investment_cost,
        variable_cost=pd.DataFrame(
            [
                (*row(r, t, v), period, 1.0)
                for r, t, v in keys
                for period in model_periods
                if v <= period < v + end_of_life[t.transport_class]
            ],
            columns=[*columns, "period", "cost"],
        ),
        embodied_emission=pd.DataFrame(
            [
                (*row(r, t, v), emission, value)
                for r, t, v in keys
                if embodied_emissions
                and not t.existing
                and t.transport_class in embodied_classes
                for emission, value in embodied.items()
            ],
            columns=[*columns, "emission", "value"],
        ),
        survival_curve=survival_curve,
        efficiency_notes=notes,
        existing_capacity_notes=notes,
        lifetime_notes=notes,
        capacity_to_activity_notes=notes,
        capacity_factor_notes=notes,
        input_split_notes=notes,
        investment_cost_notes=notes,
        variable_cost_notes=notes,
        embodied_emission_notes=notes,
        survival_curve_notes=notes,
    )


def dummy_range_shares(
    technologies: list[VehicleTechnology],
    provinces: list[CANOEProvince],
    model_periods: list[int],
) -> pd.DataFrame:
    """
    Equal shares of the ranges of each family (e.g. 0.25 for each of BEV150 to
    BEV400), in every region and model period.

    Returns columns `region`, `transport_class`, `powertrain`, `vintage` and `share`.
    """
    variants = [t for t in technologies if t.powertrain.range_family() is not None]

    def share(technology: VehicleTechnology) -> float:
        family = technology.powertrain.range_family()
        siblings = [
            t
            for t in variants
            if t.transport_class is technology.transport_class
            and t.powertrain.range_family() is family
        ]
        return 1.0 / len(siblings)

    return pd.DataFrame(
        [
            (region, t.transport_class, t.powertrain, period, share(t))
            for t in variants
            for region in provinces
            for period in model_periods
        ],
        columns=["region", "transport_class", "powertrain", "vintage", "share"],
    )


def dummy_infrastructure_parameters(
    technologies: list[InfrastructureTechnology],
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    model_periods: list[int],
    time_slices: list[TimeSlice] | None,
    light_duty_utilisation: float,
    light_duty_charging_flexibility: float,
    medium_heavy_duty_utilisation: float,
) -> InfrastructureParameters:
    """
    Dummy parameters of `technologies`, with the old module's structure:
    - efficiency 1 (chargers), 0.995 (H2 stations)
    - existing chargers: 0.01 GW in the last existing vintage
    - lifetime 15 years (chargers), 10 (H2 stations)
    - chargers: capacity to activity 31.536 PJ/GW; annual capacity factors of
      `infrastructure.charger_capacity_factors`
    - charging profile: a load 4 times higher overnight (19:00 to 07:00) than
      during the day in every time slice of `time_slices`, scaled to the light-duty
      utilisation (`infrastructure.charging_capacity_factors`); None for no profile
    - investment cost 500 M$/GW (chargers), 20 M$ per PJ/y (H2 stations); fixed cost
      10 M$/GW or 1 M$ per PJ/y and year while alive
    """
    last_existing = existing_periods[-1]
    light_duty = Infrastructure.LightDutyChargers
    medium_heavy_duty = Infrastructure.MediumHeavyDutyChargers
    chargers = [light_duty, medium_heavy_duty]

    def is_charger(infrastructure: Infrastructure) -> bool:
        return infrastructure in chargers

    def lifetime(infrastructure: Infrastructure) -> float:
        return 15.0 if is_charger(infrastructure) else 10.0

    keys = [
        (region, t.infrastructure, vintage, t.existing)
        for t in technologies
        for region in provinces
        for vintage in ([last_existing] if t.existing else model_periods)
    ]
    columns = ["region", "infrastructure", "vintage"]
    notes = dummy_notes()
    profile = (
        None
        if time_slices is None
        else charging_capacity_factors(
            pd.DataFrame(
                [
                    (
                        region,
                        t.season,
                        t.tod,
                        4.0 if t.hour % 24 >= 19 or t.hour % 24 < 7 else 1.0,
                    )
                    for region in provinces
                    for t in time_slices
                ],
                columns=["region", "season", "tod", "load"],
            ),
            light_duty_utilisation,
        )
    )
    return InfrastructureParameters(
        efficiency=pd.DataFrame(
            [(r, i, v, 1.0 if is_charger(i) else 0.995) for r, i, v, _ in keys],
            columns=[*columns, "efficiency"],
        ),
        existing_capacity=pd.DataFrame(
            [(r, i, v, 0.01) for r, i, v, existing in keys if existing],
            columns=[*columns, "capacity"],
        ),
        lifetime=pd.DataFrame(
            [(r, i, lifetime(i)) for r in provinces for i in Infrastructure],
            columns=["region", "infrastructure", "lifetime"],
        ),
        capacity_to_activity=pd.DataFrame(
            [(r, i, 31.536) for r in provinces for i in chargers],
            columns=["region", "infrastructure", "capacity_to_activity"],
        ),
        capacity_factor=charger_capacity_factors(
            provinces,
            light_duty_utilisation,
            light_duty_charging_flexibility,
            medium_heavy_duty_utilisation,
            with_profile=profile is not None,
        ),
        charging_profile=profile,
        investment_cost=pd.DataFrame(
            [
                (r, i, v, 500.0 if is_charger(i) else 20.0)
                for r, i, v, existing in keys
                if not existing
            ],
            columns=[*columns, "cost"],
        ),
        fixed_cost=pd.DataFrame(
            [
                (r, i, v, period, 10.0 if is_charger(i) else 1.0)
                for r, i, v, _ in keys
                for period in model_periods
                if v <= period < v + lifetime(i)
            ],
            columns=[*columns, "period", "cost"],
        ),
        efficiency_notes=notes,
        existing_capacity_notes=notes,
        lifetime_notes=notes,
        capacity_to_activity_notes=notes,
        capacity_factor_notes=notes,
        charging_profile_notes=notes,
        investment_cost_notes=notes,
        fixed_cost_notes=notes,
    )
