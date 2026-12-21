# pyright: reportImportCycles=false

from typing import TYPE_CHECKING

from canoe_schema.v4_0 import DataSet
from loguru import logger

from canoe.common import CANOEFuel, CANOEModuleOutput, CANOESector, atomic_transaction
from canoe.common.loaders import get_exchange_and_inflation_tables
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
from .process_heat.entities import (
    ProcessHeatEntities,
    ProcessHeatNotes,
    build_process_heat_entities,
)
from .process_heat.heat import HeatGrade
from .process_heat.loaders import (
    get_electrification_options,
    get_fossil_heat_costs,
    get_process_heat_baseline,
)
from .process_heat.parameters import (
    check_base_year,
    compute_process_heat_parameters,
)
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
        # Process heat data of the industrial electrification pipeline: base-year
        # heat by fuel and grade, electric heat options, fossil heat costs
        heat_baseline = get_process_heat_baseline()
        electrification = get_electrification_options()
        fossil_heat_costs = get_fossil_heat_costs()
        exchange, inflation = get_exchange_and_inflation_tables()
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
        # Inputs of each subsector's technologies: its fuels, and "Other" fuels when
        # supplied for free
        input_fuels_of = {s: cfg.input_fuels_of(s) for s in subsectors}
        # Representation of each (province, subsector): process heat where asked for
        # and the data has heat from the subsector's fuels, fuel mix everywhere else.
        # Decided here only; each route below sees only its own data.
        routes = split_routes(
            {s: cfg.requested_representation(s) for s in subsectors},
            input_fuels_of,
            energy_use,
            energy_use_by_source,
            heat_baseline,
            electrification,
            fossil_heat_costs,
            cfg.missing_data_behavior,
        )
        fuel_mix = routes.fuel_mix
        # Growth (region, period) of the projected gdp of each province from the CEUD
        # year, which grows the demands of both routes
        gdp_growth = growth_by_period(
            gdp_table,
            cfg.provinces,
            cfg.ceud_data_year,
            cfg.future_periods,
            cfg.period_step,
            cfg.demand_projection_point,
        )

        # Fuel mix route
        # - Shares (province, subsector, fuel) of each source in the CEUD energy use,
        #   with the sources NRCan does not publish sharing the rest
        shares = compute_ceud_shares(fuel_mix.energy_use_by_source)
        # - Demand (region, period, subsector): CEUD energy use (less "Other" fuels
        #   with other_fuels = "deduct") indexed to the projected gdp growth of the
        #   province
        demand_df = compute_demand(
            fuel_mix.energy_use,
            fuel_mix.energy_use_by_source,
            shares,
            gdp_growth,
            cfg.other_fuels,
        )
        # - Input splits (region, period, subsector, fuel): the CEUD fuel mix, with
        #   the share of the sources a subsector does not model spread over its fuels
        fuel_mix_inputs_of = {s: input_fuels_of[s] for s in fuel_mix.subsectors()}
        input_split_df = compute_input_splits(
            shares, fuel_mix_inputs_of, cfg.future_periods
        )
        # Only where a subsector has both a demand and fuels to meet it
        demand_df, input_split_df = align_demand_and_splits(
            demand_df, input_split_df, cfg.missing_data_behavior
        )

        # Process heat route: process heat met by fossil and electric heat, and the
        # rest of the energy use as a fixed fuel mix (see `process_heat.parameters`)
        process_heat = routes.process_heat
        if not process_heat.is_empty():
            check_base_year(process_heat, cfg.ceud_data_year, cfg.validation_behavior)
        process_heat_params = (
            None
            if process_heat.is_empty()
            else compute_process_heat_parameters(
                process_heat,
                input_fuels_of,
                gdp_growth,
                cfg.other_fuels,
                cfg.future_periods,
                cfg.process_heat.existing_capacity_vintage,
                {
                    g: cfg.process_heat.electrification_first_period.of(g)
                    for g in HeatGrade
                },
                cfg.model_currency_year,
                exchange,
                inflation,
                cfg.missing_data_behavior,
            )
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
            fuel_mix_inputs_of,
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
        # Process heat route: per subsector, the process heat and non-process
        # demands, their technologies and the group of the heat technologies
        process_heat_entities = (
            ProcessHeatEntities.empty()
            if process_heat_params is None
            else build_process_heat_entities(
                process_heat_params,
                _process_heat_notes(
                    cfg.ceud_data_year,
                    growth_notes(gdp_growth),
                    cfg.demand_projection_point,
                    cfg.model_currency_year,
                ),
                {s: input_fuels_of[s] for s in process_heat.subsectors()},
                cfg.provinces,
                cfg.future_periods,
                cfg.input_split_operator,
                cfg.process_heat.fossil_share_operator,
                data_id=sector_data_id,
            )
        )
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
            f"Building {len(fuel_mix_entities.demands)} fuel mix and "
            + f"{len(process_heat_entities.groups)} process heat industry subsectors"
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


def _process_heat_notes(
    ceud_data_year: int,
    gdp_source: str,
    demand_projection_point: DemandProjectionPoint,
    model_currency_year: int,
) -> ProcessHeatNotes:
    """Notes of the rows of the process heat route"""
    point = {
        DemandProjectionPoint.PeriodEnd: "at the end of each period",
        DemandProjectionPoint.PeriodStart: "at the start of each period",
        DemandProjectionPoint.Legacy: "at the start of each period, relative to the first",
    }[demand_projection_point]
    pipeline = f"industrial electrification pipeline (base year {ceud_data_year})"
    growth = f"indexed to projected gdp growth {point} ({gdp_source})"
    currency = f"M$ of {model_currency_year} CAD"
    return ProcessHeatNotes(
        heat_demand=f"Useful process heat of the subsector ({pipeline}), by the "
        + f"modelled fuels, {growth}",
        nph_demand=f"Energy use of the subsector (NRCan, {ceud_data_year}) less the "
        + f"fuel its process heat burned ({pipeline}), {growth}",
        nph_splits="Shares by source of the energy use other than process heat "
        + f"(NRCan, {ceud_data_year}, less the process heat fuel), rounded to 3 "
        + "decimals; sources not published share the rest, and the shares of the "
        + "sources not modelled are spread over the modelled fuels in proportion",
        fossil_efficiency="Useful heat over fuel burned over the temperature grades "
        + f"of the fuel ({pipeline})",
        fossil_capacity=f"Capacity that delivered the base-year heat ({pipeline}); "
        + "heat of unlisted fuels moved to the listed ones",
        fossil_costs="Natural gas boiler cost curve at the subsector's heat "
        + f"({pipeline}), {currency}",
        fossil_shares=f"Share of the fuel in the base-year process heat ({pipeline})",
        electric_efficiency=f"Electric heat efficiency ({pipeline})",
        electric_costs=f"Electric heat costs ({pipeline}), {currency}",
        electric_potential=f"Technical potential ({pipeline}), capped at the "
        + f"base-year heat of the grade, {growth}",
        lifetime=f"Heat equipment lifetime ({pipeline})",
        capacity_to_activity="PJ of heat a GW delivers in 8,000 hours",
    )


def _input_split_notes(ceud_data_year: int) -> str:
    return (
        f"Shares of the subsector's energy use by source (NRCan, {ceud_data_year}), "
        + "rounded to 3 decimals; sources not published share the rest evenly, and "
        + "the shares of the sources not modelled are spread over the modelled fuels "
        + "in proportion"
    )
