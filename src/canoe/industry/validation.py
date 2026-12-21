"""
Pre-run validation for canoe-industry.

Combines the read-only checks of `canoe.common.validation` that the industry config
needs, before any writes.
"""

from sqlite3 import Connection
from typing import TYPE_CHECKING

from canoe.common.validation import (
    check_missing_existing_periods,
    check_missing_periods,
    check_missing_regions,
)

from .subsectors import SubsectorRepresentation

if TYPE_CHECKING:
    from .config import CANOEIndustryConfig


def validate_db_against_config(config: "CANOEIndustryConfig", db_conn: Connection):
    """
    Validate the canoe-base DB against this module's config before any writes.
    Raises ValueError on missing structure unless validation_behavior='warning'.
    """
    behavior = config.validation_behavior

    check_missing_periods(db_conn, config.future_periods, behavior)
    check_missing_regions(db_conn, config.provinces, behavior)
    # Existing fossil heat capacity, only written if a subsector is process heat
    if any(
        config.requested_representation(s) == SubsectorRepresentation.ProcessHeat
        for s in config.modelled_subsectors()
    ):
        check_missing_existing_periods(
            db_conn, [config.process_heat.existing_capacity_vintage], behavior
        )
