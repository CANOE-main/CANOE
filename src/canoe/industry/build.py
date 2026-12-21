# pyright: reportImportCycles=false

from typing import TYPE_CHECKING

from canoe_schema.v4_0 import DataSet
from loguru import logger

from canoe.common import CANOEFuel, CANOEModuleOutput, CANOESector, atomic_transaction
from canoe.common.naming import DatasetIdentifier
from canoe.common.projections import (
    DemandProjectionPoint,
    get_gdp_table,
    growth_by_period,
    growth_notes,
)

from .demand import OtherFuelsTreatment, align_demand_and_splits, compute_demand
from .energy_use import (
    check_atlantic_shares,
    check_energy_use,
    compute_energy_use,
    compute_energy_use_by_source,
    load_ceud_tables,
)
from .entities import build_fuel_mix_entities, build_industry_entities
from .input_splits import compute_ceud_shares, compute_input_splits
from .loaders import get_statcan_atlantic_industry_shares
from .process_heat.entities import ProcessHeatEntities
from .process_heat.loaders import get_process_heat_baseline
from .representation import split_routes
from .subsectors import IndustrySubsector, SubsectorRepresentation
from .validation import validate_db_against_config

if TYPE_CHECKING:
    from .config import CANOEIndustryConfig


def build_industry(cfg: "CANOEIndustryConfig") -> CANOEModuleOutput:
    """
    Main function of the CANOE industry sector.

    Units hard-coded to PJ because that is the unit of the data.
    """
    logger.info(
        f"Running INDUSTRY (high-resolution) sector on {cfg.database_file}...\n"
    )

    sector_data_id: DatasetIdentifier = DatasetIdentifier(
        sector=CANOESector.Industry,
        code_description="HR",
        version=cfg.data_version,
    )
    logger.debug(f"Industry data set: {sector_data_id.get_dataset_code()}")
    subsectors = cfg.modelled_subsectors()
    logger.debug(
        _settings_summary(
            cfg.fuels,
            {s: cfg.fuels_of(s) for s in subsectors},
            {s: cfg.requested_representation(s) for s in subsectors},
            cfg.other_fuels,
        )
    )

    # Wrap everything in an atomic transaction
    with atomic_transaction(cfg.database_file) as db_conn:
        # Validate canoe-base DB structure against module config
        validate_db_against_config(cfg, db_conn)

        # Load and pre-process data sources
        # ----------------------------------
        # NRCan CEUD: energy use (PJ) of each subsector, total and by energy source,
        # with the Atlantic tables split among the Atlantic provinces by StatCan
        # shares
        ceud = load_ceud_tables(
            cfg.provinces, subsectors, cfg.ceud_data_year, cfg.data_cache_config
        )
        atlantic_shares = get_statcan_atlantic_industry_shares()
        check_atlantic_shares(ceud, atlantic_shares, cfg.missing_data_behavior)
        energy_use = compute_energy_use(ceud, atlantic_shares)
        energy_use_by_source = compute_energy_use_by_source(ceud, atlantic_shares)
        check_energy_use(energy_use, cfg.missing_data_behavior)
        # Process heat data of the industrial electrification pipeline
        heat_baseline = get_process_heat_baseline()
        # Projected GDP (national or by province, see `gdp`)
        gdp_table = get_gdp_table(cfg.gdp, cfg.data_cache_config)
        logger.debug(
            f"Loaded industry energy use of {len(subsectors)} subsectors in "
            + f"{len(cfg.provinces)} provinces ({energy_use['energy_use'].sum():.1f} "
            + f"PJ in {cfg.ceud_data_year}, {len(energy_use_by_source)} rows by "
            + f"source) and {len(gdp_table)} GDP projections"
        )

        # Compute parameters
        # ------------------
        # Representation of each (province, subsector): process heat where asked for
        # and the data has it, fuel mix everywhere else. Decided here only; each
        # route below sees only its own data.
        routes = split_routes(
            {s: cfg.requested_representation(s) for s in subsectors},
            energy_use,
            energy_use_by_source,
            heat_baseline,
            cfg.missing_data_behavior,
        )
        if not routes.process_heat.is_empty():
            raise NotImplementedError("Process heat subsectors are not implemented yet")
        fuel_mix = routes.fuel_mix

        # Fuel mix route
        # - Shares (province, subsector, fuel) of each source in the CEUD energy use,
        #   with the sources NRCan does not publish sharing the rest
        shares = compute_ceud_shares(fuel_mix.energy_use_by_source)
        # - Demand (region, period, subsector): CEUD energy use (less "Other" fuels
        #   with other_fuels = "deduct") indexed to the projected gdp growth of the
        #   province
        gdp_growth = growth_by_period(
            gdp_table,
            cfg.provinces,
            cfg.ceud_data_year,
            cfg.future_periods,
            cfg.period_step,
            cfg.demand_projection_point,
        )
        demand_df = compute_demand(
            fuel_mix.energy_use,
            fuel_mix.energy_use_by_source,
            shares,
            gdp_growth,
            cfg.other_fuels,
        )
        # - Input splits (region, period, subsector, fuel): the CEUD fuel mix, with
        #   the share of the sources a subsector does not model spread over its fuels
        input_fuels_of = {s: cfg.input_fuels_of(s) for s in fuel_mix.subsectors()}
        input_split_df = compute_input_splits(
            shares, input_fuels_of, cfg.future_periods
        )
        # Only where a subsector has both a demand and fuels to meet it
        demand_df, input_split_df = align_demand_and_splits(
            demand_df, input_split_df, cfg.missing_data_behavior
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

        # Fuel mix route: a demand and a technology per subsector
        fuel_mix_entities = build_fuel_mix_entities(
            demand_df,
            input_split_df,
            input_fuels_of,
            cfg.provinces,
            cfg.future_periods,
            cfg.input_split_operator,
            demand_notes=_demand_notes(
                cfg.ceud_data_year,
                growth_notes(gdp_growth),
                cfg.demand_projection_point,
                cfg.other_fuels,
            ),
            split_notes=_input_split_notes(cfg.ceud_data_year),
            data_id=sector_data_id,
        )
        # Process heat route (empty until its parameters are computed, see the
        # check after `split_routes`)
        process_heat_entities = ProcessHeatEntities.empty()
        # Both routes (demands first: the technologies output them), then the free
        # supply of "Other" fuels if a technology of either takes them
        entities = build_industry_entities(
            fuel_mix_entities,
            process_heat_entities,
            cfg.future_periods,
            lifetime=cfg.period_step,
            data_id=sector_data_id,
        )
        logger.info(
            f"Building {len(fuel_mix_entities.demands)} industry demands and "
            + "technologies"
            + (
                ", and the free supply of other fuels"
                if entities.free_other_supply is not None
                else ""
            )
        )
        entities.build(db_conn)

    return CANOEModuleOutput(
        # The fuels the technologies take, where they take them ("Other" fuels are
        # supplied by the industry itself)
        fuel_imports=entities.fuel_imports()
    )


def _settings_summary(
    fuels: list[CANOEFuel],
    fuels_of: dict[IndustrySubsector, list[CANOEFuel]],
    requested: dict[IndustrySubsector, SubsectorRepresentation],
    other_fuels: OtherFuelsTreatment,
) -> str:
    """
    One-line summary of the industry settings for the log: the modelled subsectors
    (keys of `fuels_of`), the sector's fuels, the subsectors with their own fuels,
    the treatment of "Other" fuels and the subsectors asked to be process heat.
    """
    own_fuels = "".join(
        f"; {s.short_desc()} fuels: {', '.join(f.value for f in subsector_fuels)}"
        for s, subsector_fuels in fuels_of.items()
        if subsector_fuels != fuels
    )
    process_heat = [
        s.short_desc()
        for s, r in requested.items()
        if r == SubsectorRepresentation.ProcessHeat
    ]
    return (
        f"Industry subsectors: {', '.join(s.short_desc() for s in fuels_of)}; "
        + f"fuels: {', '.join(f.value for f in fuels)}{own_fuels}; "
        + f"other fuels: {other_fuels}; "
        + f"asked to be process heat: {', '.join(process_heat) or 'none'}"
    )


def _demand_notes(
    ceud_data_year: int,
    gdp_source: str,
    demand_projection_point: DemandProjectionPoint,
    other_fuels: OtherFuelsTreatment,
) -> str:
    point = {
        DemandProjectionPoint.PeriodEnd: "at the end of each period",
        DemandProjectionPoint.PeriodStart: "at the start of each period",
        DemandProjectionPoint.Legacy: "at the start of each period, relative to the first",
    }[demand_projection_point]
    other = {
        OtherFuelsTreatment.Deduct: ", less its 'Other' fuels,",
        OtherFuelsTreatment.Free: "",
    }[other_fuels]
    return (
        f"Energy use of the industry subsector (NRCan, {ceud_data_year}){other} "
        + f"indexed to projected gdp growth {point} ({gdp_source}). Atlantic "
        + "provinces split by their share of the subsector's energy use (StatCan, "
        + f"{2023})"
    )


def _input_split_notes(ceud_data_year: int) -> str:
    return (
        f"Shares of the subsector's energy use by source (NRCan, {ceud_data_year}), "
        + "rounded to 3 decimals; sources not published share the rest evenly, and "
        + "the shares of the sources not modelled are spread over the modelled fuels "
        + "in proportion"
    )
