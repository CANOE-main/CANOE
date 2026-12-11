"""
Pre-run validation for canoe-transportation.

Combines the read-only checks of `canoe.common.validation` that the transportation
config needs, before any writes.
"""

from sqlite3 import Connection
from typing import TYPE_CHECKING

from canoe.common.time_slices import AllTimeSlices
from canoe.common.validation import (
    check_missing_existing_periods,
    check_missing_periods,
    check_missing_regions,
    check_missing_time_slices,
)

if TYPE_CHECKING:
    from .config import CANOETransportationConfig


def validate_db_against_config(
    config: "CANOETransportationConfig", db_conn: Connection
):
    """
    Validate the canoe-base DB against this module's config before any writes.
    Raises ValueError on missing structure unless validation_behavior='warning'.
    """
    behavior = config.validation_behavior

    check_missing_periods(db_conn, config.future_periods, behavior)
    check_missing_existing_periods(db_conn, config.existing_periods, behavior)
    check_missing_regions(db_conn, config.provinces, behavior)
    if config.chargers.charging_profile is not None:
        # The charging profile is written for every hour of the year
        check_missing_time_slices(db_conn, AllTimeSlices(), behavior)
