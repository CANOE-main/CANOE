# pyright: reportImportCycles=false

from typing import TYPE_CHECKING

from loguru import logger

from canoe.common import CANOEModuleOutput, CANOESector, atomic_transaction
from canoe.common.naming import DatasetIdentifier

from .technology_catalog import vehicle_technologies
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
    technologies = vehicle_technologies(cfg.range_representation)
    logger.debug(
        f"Transportation: {len(technologies)} vehicle technologies; ranges as "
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
        # TODO (step 4): demands, lifetimes, existing stock, utilisation,
        # efficiencies and PHEV splits, costs, chargers, range shares, embodied
        # emissions

        # Build TEMOA Objects
        # -------------------
        # TODO (step 3): demands, off-road, existing and new road vehicles,
        # chargers and H2 stations, range groups, embodied emissions

    return CANOEModuleOutput(fuel_imports=[])
