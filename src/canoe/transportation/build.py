# pyright: reportImportCycles=false

from dataclasses import replace
from typing import TYPE_CHECKING

import pandas as pd
from canoe_schema.v4_0 import DataSet
from loguru import logger

from canoe.common import CANOEModuleOutput, CANOESector, atomic_transaction
from canoe.common.naming import DatasetIdentifier
from canoe.common.projections import growth_by_period
from canoe.common.time_slices import TimeSlice

from .demand import car_growth_by_period, project_demands
from .dummy_parameters import (
    dummy_base_demands,
    dummy_car_growth_rates,
    dummy_fixed_lifetimes,
    dummy_gdp_series,
    dummy_infrastructure_parameters,
    dummy_notes,
    dummy_range_shares,
    dummy_source_survival,
    dummy_vehicle_parameters,
)
from .entities import (
    TransportationEntities,
    build_demand,
    build_infrastructure_technologies,
    build_offroad_energy,
    build_range_group,
    build_vehicle_technologies,
)
from .stocks import without_negligible_capacity
from .survival import median_lifetimes, survival_curves, survival_with_tail
from .technology_catalog import (
    TransportClass,
    TransportDemand,
    infrastructure_technologies,
    range_groups,
    vehicle_technologies,
)
from .validation import validate_db_against_config

if TYPE_CHECKING:
    from .config import CANOETransportationConfig


def build_transportation(cfg: "CANOETransportationConfig") -> CANOEModuleOutput:
    """
    Main function of the CANOE transportation sector.

    Units: activity in billion passenger-km or billion tonne-km, off-road energy in
    PJ; capacity in thousand vehicles (road), billion passenger-km or tonne-km per
    year (air, rail, marine), GW (chargers) and PJ/y (H2 stations); costs in M$ of the
    model currency year.

    TEMPORARY (D7): every parameter is a dummy placeholder (see `dummy_parameters`),
    to inspect the structure of the goal models until the real parameters (step 4)
    replace them.
    """
    logger.info(
        f"Running TRANSPORTATION (high-resolution) sector on {cfg.database_file}...\n"
    )
    logger.warning(
        "Transportation writes DUMMY parameters (migration step 3, D7): the "
        + "structure is the goal model's, the values are placeholders"
    )

    sector_data_id: DatasetIdentifier = DatasetIdentifier(
        sector=CANOESector.Transportation,
        code_description="HR",
        version=cfg.data_version,
    )
    logger.debug(f"Transportation data set: {sector_data_id.get_dataset_code()}")
    vehicles = vehicle_technologies(cfg.range_representation)
    infrastructure = infrastructure_technologies()
    logger.debug(
        f"Transportation: {len(vehicles)} vehicle technologies; ranges as "
        + f"{cfg.range_representation.value}; "
        + ("survival curves" if cfg.lifetimes.survival_curves else "fixed lifetimes")
        + f"; embodied emissions {'on' if cfg.embodied_emissions else 'off'}"
    )

    # Wrap everything in an atomic transaction
    with atomic_transaction(cfg.database_file) as db_conn:
        # Validate canoe-base DB structure against module config
        validate_db_against_config(cfg, db_conn)

        # Load and pre-process data sources
        # ----------------------------------
        # TODO (step 5): NRCan CEUD transportation, NREL Transportation ATB, NRCan
        # ratings, MTO vehicle population, StatCan, iZEV, survival sources, OMEGA,
        # GREET, BEAN, charging profiles, manual tables, CER GDP

        # Compute parameters
        # ------------------
        # TODO (step 4): base demands, existing stock, utilisation, efficiencies
        # and PHEV splits, costs, chargers, range shares, embodied emissions from
        # the sources. Until then, dummy inputs (D7) through the functions the
        # options drive.
        base_year = cfg.source_years.ceud
        gdp_growth = growth_by_period(
            dummy_gdp_series(),
            cfg.provinces,
            base_year,
            cfg.future_periods,
            cfg.period_step,
            cfg.demand_projection_point,
        )
        demands = project_demands(
            dummy_base_demands(cfg.provinces),
            gdp_growth,
            car_growth_by_period(
                dummy_car_growth_rates(cfg.provinces),
                base_year,
                cfg.future_periods,
                cfg.period_step,
                cfg.demand_projection_point,
            )
            if cfg.car_demand == "extrapolated"
            else None,
        )

        # Classes with a survival curve: the median as lifetime (for the vintages
        # without a curve, or every vintage if curves are off)
        curves = {
            transport_class: survival_with_tail(
                dummy_source_survival(),
                cfg.lifetimes.tail_survival_threshold,
                cfg.lifetimes.survival_curve_max_age,
            )
            for transport_class in TransportClass
            if transport_class.has_survival_curve()
        }
        lifetime = pd.concat(
            [
                median_lifetimes(curves, cfg.provinces),
                dummy_fixed_lifetimes(cfg.provinces),
            ]
        )
        survival_curve = survival_curves(
            curves if cfg.lifetimes.survival_curves else {},
            vehicles,
            cfg.provinces,
            cfg.existing_periods,
            cfg.future_periods,
        )
        rpe = cfg.retail_price_equivalent
        vehicle_parameters = dummy_vehicle_parameters(
            vehicles,
            demands,
            cfg.provinces,
            cfg.existing_periods,
            cfg.future_periods,
            lifetime,
            survival_curve,
            (rpe.light_duty, rpe.medium_heavy_duty) if rpe is not None else None,
            embodied_emissions=cfg.embodied_emissions is not None,
        )
        vehicle_parameters = replace(
            vehicle_parameters,
            existing_capacity=without_negligible_capacity(
                vehicle_parameters.existing_capacity, cfg.existing_capacity_tolerance
            ),
        )
        range_shares = dummy_range_shares(vehicles, cfg.provinces, cfg.future_periods)
        infrastructure_parameters = dummy_infrastructure_parameters(
            infrastructure,
            cfg.provinces,
            cfg.existing_periods,
            cfg.future_periods,
            TimeSlice.all_year() if cfg.chargers.charging_profile is not None else None,
            cfg.chargers.light_duty_utilisation,
            cfg.chargers.light_duty_charging_flexibility,
            cfg.chargers.medium_heavy_duty_utilisation,
        )
        infrastructure_parameters = replace(
            infrastructure_parameters,
            existing_capacity=without_negligible_capacity(
                infrastructure_parameters.existing_capacity,
                cfg.existing_capacity_tolerance,
            ),
        )

        # Build TEMOA Objects
        # -------------------
        # Write data_id labels (first because they impact everything)
        datasets = [
            DataSet(data_id=sector_data_id.get_dataset_code(province=province))
            for province in cfg.provinces + [None]
        ]
        sql, params = DataSet.bulk_insert_or_ignore_sql(
            datasets, include_nulls=True, include_defaults=True
        )
        db_conn.executemany(sql, params)

        demand_entities = [
            build_demand(
                demand,
                demands,
                cfg.provinces,
                cfg.future_periods,
                dummy_notes(),
                sector_data_id,
            )
            for demand in TransportDemand
        ]
        offroad = demands.loc[
            demands["demand"].isin([TransportDemand.OffRoad]) & (demands["value"] > 0)
        ]
        vehicle_entities = build_vehicle_technologies(
            vehicles,
            vehicle_parameters,
            cfg.provinces,
            cfg.existing_periods,
            cfg.future_periods,
            sector_data_id,
        )
        infrastructure_entities = build_infrastructure_technologies(
            infrastructure,
            infrastructure_parameters,
            cfg.provinces,
            cfg.existing_periods,
            cfg.future_periods,
            sector_data_id,
        )
        offroad_energy = (
            build_offroad_energy(
                [p for p in cfg.provinces if p in set(offroad["region"])],
                cfg.future_periods,
                sector_data_id,
            )
            if not offroad.empty
            else None
        )
        range_group_entities = [
            build_range_group(
                range_group,
                range_shares,
                vehicle_entities,
                cfg.future_periods,
                dummy_notes(),
                sector_data_id,
            )
            for range_group in range_groups(cfg.range_representation)
        ]
        entities = TransportationEntities(
            demands=[d for d in demand_entities if d is not None],
            vehicles=vehicle_entities,
            infrastructure=infrastructure_entities,
            offroad_energy=offroad_energy,
            range_groups=[g for g in range_group_entities if g is not None],
            data_id=sector_data_id,
        )
        logger.info(
            f"Building {len(entities.demands)} transportation demands, "
            + f"{len(entities.vehicles)} vehicle and "
            + f"{len(entities.infrastructure)} infrastructure technologies, "
            + f"{len(entities.range_groups)} range groups"
        )
        entities.build(db_conn)

    # The fuels the technologies take, where they take them, and the gases they emit
    return CANOEModuleOutput(
        fuel_imports=entities.fuel_imports(), emissions=entities.emissions()
    )
