from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .emissions import CANOEEmission
from .fuels import CANOEFuel
from .provinces import CANOEProvince
from .sectors import CANOESector


@dataclass(frozen=True)
class CANOEFuelImport:
    """
    A fuel a sector consumes, in the provinces where it consumes it: where some of
    its technologies take the sector's fuel commodity (e.g. `C_ng`) as input. The
    fuel module supplies it there. See
    `canoe.canoe_objects.fuel_imports.declare_fuel_imports`.
    """

    sector: CANOESector
    fuel: CANOEFuel
    provinces: tuple[CANOEProvince, ...]


@dataclass(frozen=True)
class CANOEEmissionDeclaration:
    """
    A gas a sector accounts for: it wrote emission activities for it. The central
    emissions step checks declarations against the rows in the database.
    """

    sector: CANOESector
    emission: CANOEEmission


class CANOEModuleOutput:
    """
    This is the interface for a module to communicate to the CANOE engine
    context what it needs hadled with global effects.
    """

    fuel_imports: list[CANOEFuelImport]
    emissions: list[CANOEEmissionDeclaration]

    def __init__(
        self,
        fuel_imports: list[CANOEFuelImport],
        emissions: list[CANOEEmissionDeclaration] | None = None,
    ) -> None:
        self.fuel_imports = fuel_imports
        self.emissions = emissions or []

    def to_json_dict(self) -> dict[str, Any]:
        """
        The output as plain JSON values (enum values and lists), for the build
        cache to store next to its database snapshot. `from_json_dict` reads it back.
        """
        return {
            "fuel_imports": [
                {
                    "sector": fuel_import.sector.value,
                    "fuel": fuel_import.fuel.value,
                    "provinces": [p.value for p in fuel_import.provinces],
                }
                for fuel_import in self.fuel_imports
            ],
            "emissions": [
                {"sector": e.sector.value, "emission": e.emission.value}
                for e in self.emissions
            ],
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "CANOEModuleOutput":
        """The output `to_json_dict` wrote."""
        return cls(
            fuel_imports=[
                CANOEFuelImport(
                    sector=CANOESector(item["sector"]),
                    fuel=CANOEFuel(item["fuel"]),
                    provinces=tuple(CANOEProvince(p) for p in item["provinces"]),
                )
                for item in data["fuel_imports"]
            ],
            emissions=[
                CANOEEmissionDeclaration(
                    sector=CANOESector(item["sector"]),
                    emission=CANOEEmission(item["emission"]),
                )
                for item in data["emissions"]
            ],
        )


class CANOEModule(ABC):
    @abstractmethod
    def run(self) -> CANOEModuleOutput:
        pass

    @abstractmethod
    def get_dataset_code(self) -> str:
        pass

    @abstractmethod
    def get_sector(self) -> CANOESector:
        """End-use sector the module builds; at most one module per sector."""
