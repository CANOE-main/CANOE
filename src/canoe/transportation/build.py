# pyright: reportImportCycles=false

from typing import TYPE_CHECKING

import pandas as pd
from canoe_schema.v4_0 import DataSet, OperatorCode
from loguru import logger

from canoe.common import CANOEModuleOutput, CANOESector, atomic_transaction
from canoe.common.currency import currency_conversion_factor
from canoe.common.loaders import get_exchange_and_inflation_tables
from canoe.common.naming import DatasetIdentifier
from canoe.common.projections import (
    DemandProjectionPoint,
    get_gdp_table,
    growth_by_period,
    growth_notes,
)

from .atb_classes import bus_class_weights, medium_heavy_classes, with_bus_weights
from .demand import (
    base_year_demands,
    car_growth_by_period,
    car_growth_rates,
    offroad_activity,
    project_demands,
    projection_years,
)
from .efficiencies import (
    bus_atb_consumption,
    offroad_efficiencies,
    offroad_efficiency_notes,
    road_efficiencies,
    road_efficiency_notes,
    road_load_factors,
    truck_class_weights,
    truck_consumption_by_province,
    truck_efficiencies,
    truck_efficiency_notes,
)
from .embodied import embodied_emission_notes, embodied_emissions
from .entities import (
    InfrastructureParameters,
    TransportationEntities,
    VehicleParameters,
    build_demand,
    build_infrastructure_technologies,
    build_offroad_energy,
    build_range_group,
    build_vehicle_technologies,
)
from .ev_ranges import (
    classify_bev_ratings,
    new_capacity_range_shares,
    omega_range_shares,
    range_share_notes,
)
from .infrastructure import (
    alive_periods,
    charger_capacity_factors,
    charger_capacity_to_activity,
    charging_capacity_factors,
    charging_load_by_time_slice,
    charging_seasonal_floors,
    existing_charger_capacity,
    infrastructure_keys,
    infrastructure_notes,
)
from .infrastructure_costs import (
    infrastructure_fixed_cost_notes,
    infrastructure_fixed_costs,
    infrastructure_investment_cost_notes,
    infrastructure_investment_costs,
    port_shares,
)
from .ldv_efficiencies import (
    class_ratings,
    classify_ratings,
    cohort_weights,
    ldv_atb_consumption,
    ldv_efficiencies,
    ldv_efficiency_notes,
)
from .lifetimes import (
    bus_lifetimes,
    lifetime_notes,
    survival_curve_notes,
    vehicle_lifetimes,
)
from .loaders import (
    atb_price_basis,
    ceud_bus_energy,
    ceud_ldv_distance,
    ceud_offroad_energy,
    ceud_offroad_fuel_energy,
    ceud_offroad_intensity,
    ceud_road_activity,
    ceud_road_fleet,
    ceud_road_use,
    ceud_truck_use,
    dunsky_charger_ports,
    dunsky_port_costs,
    dunsky_port_powers,
    get_afdc_public_ports,
    get_atb_phev,
    get_atb_vehicles,
    get_bean_maintenance,
    get_burnham_ldv_maintenance,
    get_bus_useful_life,
    get_epa_propulsion,
    get_faa_aircraft_service,
    get_freight_trucking,
    get_gcam_motorcycle_intensity,
    get_gcam_motorcycle_maintenance,
    get_gcam_motorcycle_price,
    get_greet_vehicle_cycle,
    get_ldv_class_weights,
    get_manual_charger_parameters,
    get_manual_infrastructure_costs,
    get_manual_lifetimes,
    get_manual_offroad_capital_costs,
    get_manual_offroad_efficiencies,
    get_manual_offroad_variable_ratios,
    get_moves_survival_rates,
    get_mto_gvwr_counts,
    get_mto_model_years,
    get_nems_scrappage_rates,
    get_new_registrations,
    get_nhtsa_survival,
    get_nrcan_bev_ratings,
    get_nrcan_conventional_ratings,
    get_nrcan_phev_ratings,
    get_omega_sales,
    get_ramp_charging_load,
    get_regen_intercity_efficiency,
    get_regen_intercity_price,
    get_vehicle_registrations,
    read_ceud_transportation,
    read_dunsky_report_cells,
)
from .offroad_costs import (
    offroad_investment_cost_notes,
    offroad_investment_costs,
    offroad_variable_cost_notes,
    offroad_variable_costs,
)
from .phev import (
    atb_phev_energy,
    bus_phev_consumption,
    classify_phev_ratings,
    ldv_phev_atb,
    ldv_utility_factors,
)
from .phev_splits import phev_input_split_notes, phev_input_splits
from .purchase_costs import (
    gcam_regen_investment_costs,
    investment_cost_notes,
    ldv_atb_prices,
    mhdv_prices_by_class,
    price_basis,
    price_points,
    road_investment_costs,
)
from .stocks import (
    bus_powertrain_shares,
    bus_relative_consumption,
    bus_stock,
    existing_road_stock,
    existing_stock_notes,
    motorcycle_stock,
    mto_age_shares,
    offroad_stock,
    road_fuel_shares,
    sales_cohorts,
    without_negligible_capacity,
)
from .survival import class_survival_curves, survival_curves, survival_with_tail
from .technology_catalog import (
    Infrastructure,
    TransportClass,
    TransportDemand,
    infrastructure_technologies,
    range_groups,
    vehicle_technologies,
)
from .utilisation import (
    capacity_factor_notes,
    capacity_to_activity_notes,
    road_capacity_factors,
    road_capacity_to_activity,
)
from .validation import validate_db_against_config
from .variable_costs import (
    atb_class_prices,
    ldv_variable_costs,
    loads_at,
    mhdv_variable_costs,
    motorcycle_variable_costs,
    variable_cost_notes,
)
from .vehicle_keys import (
    alive_vehicle_periods,
    input_split_keys,
    vehicle_keys,
    with_every_key,
)

if TYPE_CHECKING:
    from .config import CANOETransportationConfig


def build_transportation(cfg: "CANOETransportationConfig") -> CANOEModuleOutput:
    """
    Main function of the CANOE transportation sector.

    Units: activity in billion passenger-km or billion tonne-km, off-road energy in
    PJ; capacity in thousand vehicles (road), billion passenger-km or tonne-km per
    year (air, rail, marine), GW (chargers) and PJ/y (H2 stations); costs in M$ of the
    model currency year.
    """
    logger.info(
        f"Running TRANSPORTATION (high-resolution) sector on {cfg.database_file}...\n"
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
        ceud = read_ceud_transportation(cfg.data_cache_config)
        road_activity = ceud_road_activity(ceud)
        activity = pd.concat(
            [
                road_activity,
                offroad_activity(
                    ceud_offroad_energy(ceud), ceud_offroad_intensity(ceud)
                ),
            ]
        )
        gdp_table = get_gdp_table(cfg.gdp, cfg.data_cache_config)

        # Compute parameters
        # ------------------
        # Demands: base-year activity (CEUD) times the GDP growth; cars optionally
        # at their own historical growth
        base_year = cfg.source_years.ceud
        gdp_growth = growth_by_period(
            gdp_table,
            cfg.provinces,
            base_year,
            cfg.future_periods,
            cfg.period_step,
            cfg.demand_projection_point,
        )
        car_growth = (
            car_growth_by_period(
                car_growth_rates(road_activity, cfg.provinces),
                base_year,
                cfg.future_periods,
                cfg.period_step,
                cfg.demand_projection_point,
            )
            if cfg.car_demand == "extrapolated"
            else None
        )
        demands = project_demands(
            base_year_demands(
                activity,
                base_year,
                cfg.provinces,
                extrapolate=cfg.beyond_observed_years == "extrapolated",
            ),
            gdp_growth,
            car_growth,
        )

        # Lifetimes: classes with a survival curve (cars, light trucks, trucks) take
        # its median (for the vintages without a curve, or every vintage if curves
        # are off); buses the StatCan useful life; the rest the manual table
        source_curves = class_survival_curves(
            cfg.lifetimes.survival_source,
            get_moves_survival_rates(cfg.data_cache_config),
            get_nhtsa_survival(cfg.data_cache_config),
            get_nems_scrappage_rates(cfg.data_cache_config),
        )
        curves = {
            transport_class: survival_with_tail(
                curve,
                cfg.lifetimes.tail_survival_threshold,
                cfg.lifetimes.survival_curve_max_age,
            )
            for transport_class, curve in source_curves.items()
        }
        manual_lifetimes, infrastructure_lifetime = get_manual_lifetimes(
            cfg.data_cache_config
        )
        lifetime = vehicle_lifetimes(
            vehicles,
            cfg.provinces,
            curves,
            bus_lifetimes(
                get_bus_useful_life(cfg.data_cache_config), vehicles, cfg.provinces
            ),
            manual_lifetimes,
        )
        # Existing stock of the sales classes: yearly sales cohorts scaled to the
        # CEUD stock at the first model period, split by StatCan registrations
        first_period = cfg.future_periods[0]
        fleet = ceud_road_fleet(ceud)
        cohorts = sales_cohorts(
            fleet,
            curves,
            cfg.provinces,
            first_year=int(fleet["year"].min()),
            reference_year=first_period,
            extrapolate=cfg.beyond_observed_years == "extrapolated",
        )
        road_shares = road_fuel_shares(
            get_new_registrations(cfg.data_cache_config),
            get_vehicle_registrations(cfg.data_cache_config),
            sorted(cohorts["year"].unique()),
            cfg.provinces,
            {
                province: None if source == "CA" else source
                for province, source in cfg.proxies.fuel_shares.items()
            },
        )
        road_stock, road_curves = existing_road_stock(
            cohorts,
            road_shares,
            curves,
            lifetime,
            cfg.existing_periods,
            first_period,
            with_curves=cfg.lifetimes.survival_curves,
        )
        # Motorcycles and buses: the CEUD stock spread by Ontario's ages (MTO) and,
        # for buses, by vehicle-km per powertrain; air, rail and marine: cohorts
        # explaining their yearly service
        extrapolate = cfg.beyond_observed_years == "extrapolated"
        model_years = get_mto_model_years(
            cfg.data_cache_config, cfg.source_years.mto_vehicle_population
        )
        report_year = cfg.source_years.mto_vehicle_population
        motorcycles = motorcycle_stock(
            fleet,
            mto_age_shares(model_years, "MOTORCYCLE", report_year, first_period),
            lifetime,
            cfg.provinces,
            cfg.existing_periods,
            first_year=int(fleet["year"].min()),
            reference_year=first_period,
            extrapolate=extrapolate,
        )
        atb = get_atb_vehicles(cfg.data_cache_config)
        atb_classes = medium_heavy_classes(atb)
        bus_weights = bus_class_weights(atb_classes)
        buses = bus_stock(
            fleet,
            mto_age_shares(model_years, "BUS", report_year, first_period),
            bus_powertrain_shares(
                ceud_bus_energy(ceud),
                bus_relative_consumption(
                    atb,
                    cfg.atb_efficiency_trajectory,
                    first_period,
                    bus_weights[TransportClass.TransitBuses],
                ),
            ),
            lifetime,
            cfg.provinces,
            cfg.existing_periods,
            reference_year=first_period,
            extrapolate=extrapolate,
        )
        offroad = offroad_stock(
            ceud_offroad_fuel_energy(ceud),
            ceud_offroad_intensity(ceud),
            lifetime,
            cfg.provinces,
            cfg.existing_periods,
            reference_year=first_period,
            extrapolate=extrapolate,
        )
        # Vintages under the tolerance are left out of the model altogether: their
        # parameters would be rows of processes with no capacity, which Temoa rejects
        existing_stock = without_negligible_capacity(
            pd.concat([road_stock, motorcycles, buses, offroad]),
            cfg.existing_capacity_tolerance,
        )
        # New vintages retire along their class's curve; existing ones along the
        # curve of their cohorts
        survival_curve = pd.concat(
            [
                survival_curves(
                    curves if cfg.lifetimes.survival_curves else {},
                    [t for t in vehicles if not t.existing],
                    cfg.provinces,
                    cfg.existing_periods,
                    cfg.future_periods,
                ),
                road_curves,
            ]
        )
        # Capacity factor of each road class: its activity in the first model period's
        # label year (the demand method at the period start) over the stock's full use
        reference_demands = project_demands(
            base_year_demands(activity, base_year, cfg.provinces, extrapolate),
            growth_by_period(
                gdp_table,
                cfg.provinces,
                base_year,
                [first_period],
                cfg.period_step,
                DemandProjectionPoint.PeriodStart,
            ),
            car_growth_by_period(
                car_growth_rates(road_activity, cfg.provinces),
                base_year,
                [first_period],
                cfg.period_step,
                DemandProjectionPoint.PeriodStart,
            )
            if cfg.car_demand == "extrapolated"
            else None,
        )
        capacity_to_activity = road_capacity_to_activity(cfg.provinces)
        capacity_factor = road_capacity_factors(
            reference_demands,
            fleet,
            capacity_to_activity,
            cfg.provinces,
            first_period,
            extrapolate,
        )
        rpe = cfg.retail_price_equivalent
        # The rows the vehicle parameters need: every technology's vintages, the new
        # ones, and the periods each vintage is alive. Each parameter is the rows of
        # the functions of its classes, checked to fill them (`with_every_key`).
        efficiency_keys = ["region", "transport_class", "powertrain", "vintage"]
        technology_vintages = vehicle_keys(
            vehicles, cfg.provinces, existing_stock, cfg.future_periods
        )
        new_vintages = technology_vintages.loc[
            technology_vintages["vintage"].isin(cfg.future_periods)
        ]
        alive_vintages = alive_vehicle_periods(
            technology_vintages, lifetime, survival_curve, cfg.future_periods
        )
        model_projection_years = projection_years(
            cfg.future_periods, cfg.period_step, cfg.demand_projection_point
        )
        offroad_efficiency = offroad_efficiencies(
            technology_vintages,
            ceud_offroad_intensity(ceud),
            *get_manual_offroad_efficiencies(cfg.data_cache_config),
            cfg.existing_periods,
            first_period,
            base_year,
            model_projection_years,
        )
        road_use = ceud_road_use(ceud)
        truck_use = ceud_truck_use(ceud)
        load = road_load_factors(
            road_activity,
            fleet.loc[fleet["series"] == "stock"],
            pd.concat(
                [
                    road_use.loc[road_use["series"] == "distance"],
                    truck_use.loc[truck_use["series"] == "distance"],
                    ceud_ldv_distance(ceud),
                ]
            ),
        )
        ldv_weights = get_ldv_class_weights()
        omega_shares = omega_range_shares(get_omega_sales(cfg.data_cache_config))
        phev_energy = atb_phev_energy(
            *get_atb_phev(cfg.data_cache_config), cfg.atb_efficiency_trajectory
        )
        ldv_efficiency = ldv_efficiencies(
            technology_vintages,
            load,
            class_ratings(
                pd.concat(
                    [
                        classify_ratings(
                            get_nrcan_conventional_ratings(cfg.data_cache_config),
                            get_epa_propulsion(cfg.data_cache_config),
                        ),
                        classify_bev_ratings(
                            get_nrcan_bev_ratings(cfg.data_cache_config)
                        ),
                        classify_phev_ratings(
                            get_nrcan_phev_ratings(cfg.data_cache_config),
                            ldv_utility_factors(phev_energy),
                        ),
                    ]
                ),
                ldv_weights,
            ),
            {
                **ldv_atb_consumption(atb, cfg.atb_efficiency_trajectory, ldv_weights),
                **{
                    key: total
                    for key, (total, _) in ldv_phev_atb(
                        phev_energy, ldv_weights
                    ).items()
                },
            },
            cohort_weights(cohorts, road_shares),
            omega_shares,
            cfg.existing_periods,
            first_period,
            base_year,
            model_projection_years,
        )
        truck_weights = truck_class_weights(
            atb_classes,
            get_mto_gvwr_counts(
                cfg.data_cache_config, cfg.source_years.mto_vehicle_population
            ),
            get_freight_trucking(cfg.data_cache_config),
            cfg.provinces,
        )
        heavy_weights = with_bus_weights(truck_weights, bus_weights, cfg.provinces)
        truck_efficiency = truck_efficiencies(
            technology_vintages,
            load,
            truck_use.loc[truck_use["series"] != "distance"],
            truck_consumption_by_province(
                atb, cfg.atb_efficiency_trajectory, truck_weights, phev_energy
            ),
            cfg.existing_periods,
            first_period,
            base_year,
            model_projection_years,
        )
        road_efficiency = road_efficiencies(
            technology_vintages,
            load,
            road_use.loc[road_use["series"] == "intensity"],
            pd.concat(
                [
                    bus_atb_consumption(
                        atb,
                        get_regen_intercity_efficiency(cfg.data_cache_config),
                        cfg.atb_efficiency_trajectory,
                        bus_weights,
                    ),
                    bus_phev_consumption(phev_energy, bus_weights),
                ]
            ),
            get_gcam_motorcycle_intensity(cfg.data_cache_config),
            cfg.existing_periods,
            first_period,
            base_year,
            model_projection_years,
        )
        efficiency = with_every_key(
            technology_vintages,
            [offroad_efficiency, road_efficiency, truck_efficiency, ldv_efficiency],
            efficiency_keys,
            "efficiency",
        )
        ldv_prices = ldv_atb_prices(atb, cfg.atb_cost_trajectory, ldv_weights)
        mhdv_atb_prices_by_class = mhdv_prices_by_class(
            atb, cfg.atb_cost_trajectory, heavy_weights
        )
        currency_tables = get_exchange_and_inflation_tables()
        motorcycle_prices = get_gcam_motorcycle_price(cfg.data_cache_config)
        intercity_prices = get_regen_intercity_price(cfg.data_cache_config)
        offroad_incumbents, offroad_multipliers = get_manual_offroad_capital_costs(
            cfg.data_cache_config
        )
        faa = get_faa_aircraft_service(cfg.data_cache_config)
        cims_conversion = currency_conversion_factor(
            *price_basis(offroad_incumbents), cfg.model_currency_year, *currency_tables
        )
        investment_cost = with_every_key(
            new_vintages,
            [
                road_investment_costs(
                    new_vintages,
                    ldv_prices,
                    mhdv_atb_prices_by_class,
                    omega_shares,
                    model_projection_years,
                    currency_conversion_factor(
                        *atb_price_basis(atb), cfg.model_currency_year, *currency_tables
                    ),
                    (rpe.light_duty, rpe.medium_heavy_duty)
                    if rpe is not None
                    else None,
                ),
                gcam_regen_investment_costs(
                    new_vintages,
                    price_points(motorcycle_prices),
                    price_points(intercity_prices),
                    mhdv_atb_prices_by_class,
                    model_projection_years,
                    currency_conversion_factor(
                        *price_basis(motorcycle_prices),
                        cfg.model_currency_year,
                        *currency_tables,
                    ),
                    currency_conversion_factor(
                        *price_basis(intercity_prices),
                        cfg.model_currency_year,
                        *currency_tables,
                    ),
                ),
                offroad_investment_costs(
                    new_vintages,
                    offroad_incumbents,
                    faa,
                    offroad_multipliers,
                    model_projection_years,
                    cims_conversion,
                ),
            ],
            efficiency_keys,
            "investment cost",
        )
        base_loads = loads_at(load, base_year)
        cost_keys = alive_vintages
        burnham = get_burnham_ldv_maintenance(cfg.data_cache_config)
        bean = get_bean_maintenance(cfg.data_cache_config)
        motorcycle_maintenance = get_gcam_motorcycle_maintenance(cfg.data_cache_config)
        motorcycle_distance = road_use.loc[
            (road_use["series"] == "distance")
            & (road_use["transport_class"] == TransportClass.Motorcycles)
            & (road_use["year"] == base_year)
        ]
        variable_cost = with_every_key(
            alive_vintages,
            [
                ldv_variable_costs(
                    cost_keys,
                    atb_class_prices(atb, cfg.atb_cost_trajectory),
                    ldv_weights,
                    omega_shares,
                    burnham,
                    base_loads,
                    cfg.existing_periods,
                    first_period,
                    model_projection_years,
                    currency_conversion_factor(
                        *price_basis(burnham[0]),
                        cfg.model_currency_year,
                        *currency_tables,
                    ),
                ),
                mhdv_variable_costs(
                    cost_keys,
                    atb_classes,
                    bean,
                    heavy_weights,
                    mhdv_atb_prices_by_class,
                    price_points(intercity_prices),
                    base_loads,
                    cfg.existing_periods,
                    first_period,
                    model_projection_years,
                    (
                        currency_conversion_factor(
                            *price_basis(bean),
                            cfg.model_currency_year,
                            *currency_tables,
                        ),
                        currency_conversion_factor(
                            *atb_price_basis(atb),
                            cfg.model_currency_year,
                            *currency_tables,
                        ),
                        currency_conversion_factor(
                            *price_basis(intercity_prices),
                            cfg.model_currency_year,
                            *currency_tables,
                        ),
                    ),
                ),
                offroad_variable_costs(
                    cost_keys,
                    offroad_incumbents,
                    faa,
                    offroad_multipliers,
                    get_manual_offroad_variable_ratios(cfg.data_cache_config),
                    cfg.existing_periods,
                    first_period,
                    model_projection_years,
                    cims_conversion,
                    currency_conversion_factor(
                        *price_basis(faa), cfg.model_currency_year, *currency_tables
                    ),
                ),
                motorcycle_variable_costs(
                    cost_keys,
                    price_points(motorcycle_maintenance),
                    dict(
                        zip(motorcycle_distance["region"], motorcycle_distance["value"])
                    ),
                    base_loads,
                    cfg.existing_periods,
                    first_period,
                    model_projection_years,
                    currency_conversion_factor(
                        *price_basis(motorcycle_maintenance),
                        cfg.model_currency_year,
                        *currency_tables,
                    ),
                ),
            ],
            [*efficiency_keys, "period"],
            "variable cost",
        )
        # Embodied emissions of the new vehicles, if the option is on
        if cfg.embodied_emissions is not None:
            embodied_emission = embodied_emissions(
                new_vintages,
                get_greet_vehicle_cycle(cfg.data_cache_config),
                cfg.embodied_emissions.materials,
                ldv_weights,
                heavy_weights,
                omega_shares,
            )
            embodied_notes = embodied_emission_notes(cfg.embodied_emissions.materials)
        else:
            embodied_emission = pd.DataFrame(
                columns=[*efficiency_keys, "emission", "value"]
            )
            embodied_notes = ""
        split_years = [
            min(model_projection_years.values()),
            max(model_projection_years.values()),
        ]
        vehicle_parameters = VehicleParameters(
            efficiency=efficiency,
            existing_capacity=existing_stock,
            lifetime=lifetime,
            capacity_to_activity=capacity_to_activity,
            capacity_factor=capacity_factor,
            input_split=phev_input_splits(
                input_split_keys(vehicles, cfg.provinces, cfg.future_periods),
                phev_energy,
                ldv_weights,
                heavy_weights,
                omega_shares,
                split_years,
            ),
            investment_cost=investment_cost,
            variable_cost=variable_cost,
            embodied_emission=embodied_emission,
            survival_curve=survival_curve,
            efficiency_notes=offroad_efficiency_notes(base_year)
            + "; "
            + road_efficiency_notes(base_year)
            + "; "
            + truck_efficiency_notes(base_year)
            + "; "
            + ldv_efficiency_notes(base_year),
            existing_capacity_notes=existing_stock_notes(base_year),
            lifetime_notes=lifetime_notes(cfg.lifetimes.survival_source),
            capacity_to_activity_notes=capacity_to_activity_notes(),
            capacity_factor_notes=capacity_factor_notes(
                first_period, cfg.beyond_observed_years
            ),
            input_split_notes=phev_input_split_notes(split_years),
            investment_cost_notes=investment_cost_notes(rpe is not None)
            + "; "
            + offroad_investment_cost_notes(),
            variable_cost_notes=variable_cost_notes()
            + "; "
            + offroad_variable_cost_notes(),
            embodied_emission_notes=embodied_notes,
            survival_curve_notes=survival_curve_notes(cfg.lifetimes.survival_source),
        )
        range_shares = new_capacity_range_shares(
            vehicles, omega_shares, cfg.provinces, cfg.future_periods
        )
        # Chargers and H2 stations
        port_costs, station_costs, charger_fixed_ratio = (
            get_manual_infrastructure_costs(cfg.data_cache_config)
        )
        charger_efficiency, home_port_shares = get_manual_charger_parameters(
            cfg.data_cache_config
        )
        dunsky = read_dunsky_report_cells(cfg.data_cache_config)
        dunsky_ports = dunsky_charger_ports(dunsky)
        port_powers = dunsky_port_powers(dunsky)
        port_costs = pd.concat(
            [dunsky_port_costs(dunsky), port_costs], ignore_index=True
        )
        infrastructure_cost_args = (
            port_shares(dunsky_ports),
            port_powers,
            port_costs,
            station_costs,
        )
        # the existing medium/heavy-duty port mix is Dunsky's first year's (2025)
        existing_mhdv_mix = {
            port: share
            for (i, port), share in port_shares(
                dunsky_ports.loc[dunsky_ports["year"] == dunsky_ports["year"].min()]
            ).items()
            if i == Infrastructure.MediumHeavyDutyChargers
        }
        infrastructure_conversions = {
            basis: currency_conversion_factor(
                *basis, cfg.model_currency_year, *currency_tables
            )
            for basis in {
                *zip(port_costs["currency"], port_costs["currency_year"].astype(int)),
                *zip(
                    station_costs["currency"],
                    station_costs["currency_year"].astype(int),
                ),
            }
        }
        keys = infrastructure_keys(
            infrastructure, cfg.provinces, cfg.existing_periods, cfg.future_periods
        )
        charging_profile = (
            None
            if cfg.chargers.charging_profile is None
            else charging_capacity_factors(
                charging_load_by_time_slice(
                    get_ramp_charging_load(
                        cfg.data_cache_config, cfg.chargers.charging_profile
                    ),
                    cfg.provinces,
                ),
                cfg.chargers.light_duty_utilisation,
            )
        )
        floors = (
            pd.DataFrame(columns=["region", "season", "factor"])
            if charging_profile is None
            else charging_seasonal_floors(
                charging_profile, cfg.chargers.light_duty_charging_flexibility
            )
        )
        notes = infrastructure_notes()
        infrastructure_parameters = InfrastructureParameters(
            efficiency=keys.merge(charger_efficiency, on="infrastructure"),
            existing_capacity=without_negligible_capacity(
                existing_charger_capacity(
                    existing_stock.groupby(
                        ["region", "transport_class", "powertrain"], as_index=False
                    )["capacity"].sum(),
                    get_afdc_public_ports(cfg.data_cache_config),
                    home_port_shares,
                    existing_mhdv_mix,
                    port_powers,
                    {
                        Infrastructure.LightDutyChargers: cfg.chargers.light_duty_evs_per_port,
                        Infrastructure.MediumHeavyDutyChargers: cfg.chargers.medium_heavy_duty_evs_per_port,
                    },
                    first_period,
                    cfg.existing_periods[-1],
                ),
                cfg.existing_capacity_tolerance,
            ),
            lifetime=pd.DataFrame(
                [
                    (region, r.infrastructure, r.lifetime)
                    for region in cfg.provinces
                    for r in infrastructure_lifetime.itertuples()
                ],
                columns=["region", "infrastructure", "lifetime"],
            ),
            capacity_to_activity=charger_capacity_to_activity(cfg.provinces),
            capacity_factor=charger_capacity_factors(
                cfg.provinces,
                cfg.chargers.light_duty_utilisation,
                cfg.chargers.medium_heavy_duty_utilisation,
                with_profile=charging_profile is not None,
            ),
            seasonal_capacity_factor=pd.DataFrame(
                [
                    (
                        r.region,
                        Infrastructure.LightDutyChargers,
                        r.season,
                        OperatorCode.GE,
                        r.factor,
                    )
                    for r in floors.itertuples()
                ],
                columns=["region", "infrastructure", "season", "operator", "factor"],
            ),
            charging_profile=charging_profile,
            investment_cost=infrastructure_investment_costs(
                keys,
                *infrastructure_cost_args,
                infrastructure_conversions,
                model_projection_years,
            ),
            fixed_cost=infrastructure_fixed_costs(
                alive_periods(keys, infrastructure_lifetime, cfg.future_periods),
                *infrastructure_cost_args,
                charger_fixed_ratio,
                infrastructure_conversions,
                cfg.existing_periods,
                first_period,
                model_projection_years,
            ),
            efficiency_notes=notes["efficiency"],
            existing_capacity_notes=notes["existing_capacity"],
            lifetime_notes=notes["lifetime"],
            capacity_to_activity_notes=notes["capacity_to_activity"],
            capacity_factor_notes=notes["capacity_factor"],
            charging_profile_notes=notes["charging_profile"],
            investment_cost_notes=infrastructure_investment_cost_notes(),
            fixed_cost_notes=infrastructure_fixed_cost_notes(charger_fixed_ratio),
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

        demand_notes = (
            f"NRCan CEUD {base_year} activity (air, rail and marine: provincial energy "
            + "use over the national energy intensity) indexed to projected GDP growth "
            + f"({growth_notes(gdp_growth)})"
            + (
                "; cars at their 10-year historical growth, passenger light trucks the "
                + "rest of the GDP-indexed total of both"
                if car_growth is not None
                else ""
            )
        )
        demand_entities = [
            build_demand(
                demand,
                demands,
                cfg.provinces,
                cfg.future_periods,
                demand_notes,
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
                range_share_notes(),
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
