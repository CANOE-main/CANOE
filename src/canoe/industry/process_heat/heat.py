"""
Classifications of industrial process heat, as in the facility-level industrial
electrification pipeline: the temperature grade of the heat and how it is delivered.
"""

from enum import StrEnum
from typing import override


class HeatGrade(StrEnum):
    """
    Temperature grade of process heat. Every subsector uses the same three grades.
    Configs take the value (e.g. `"medium"`).

    Fossil heat converts fuel to heat with an efficiency that depends on the grade,
    and electric heat is a separate option per grade, each available from its own
    period (low temperature first).

    TODO: the temperature range of each grade, as defined by the pipeline.
    """

    Low = "low"
    """Low-temperature heat."""

    Medium = "medium"
    """Medium-temperature heat."""

    High = "high"
    """High-temperature heat."""

    def short_desc(self) -> str:
        """
        Short description in technology names (e.g. `I_STEEL_PH_ELC_MED_BOILER`).

        Examples
        --------
        >>> HeatGrade.Medium.short_desc()
        'MED'
        """
        return {HeatGrade.Low: "LOW", HeatGrade.Medium: "MED", HeatGrade.High: "HIGH"}[
            self
        ]

    @override
    def __str__(self):
        return str(self.name)

    @override
    def __repr__(self):
        return str(self.name)


class HeatDelivery(StrEnum):
    """
    How process heat reaches the process: the pipeline splits the heat of each grade
    between the two, and electric heat is a separate option for each, with its own
    efficiency, costs and technical potential.

    TODO: confirm the definitions with the pipeline.
    """

    Boiler = "boiler"
    """Steam (or hot water) raised in a boiler and distributed to the process; its
    efficiency includes the steam distribution losses."""

    Process = "process"
    """Heat applied directly in the process (kilns, furnaces, dryers, ...)."""

    def short_desc(self) -> str:
        """
        Short description in technology names (e.g. `I_STEEL_PH_ELC_MED_BOILER`).

        Examples
        --------
        >>> HeatDelivery.Boiler.short_desc()
        'BOILER'
        """
        return {HeatDelivery.Boiler: "BOILER", HeatDelivery.Process: "PROCESS"}[self]

    @override
    def __str__(self):
        return str(self.name)

    @override
    def __repr__(self):
        return str(self.name)
