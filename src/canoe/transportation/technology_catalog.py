"""
Catalog of the transportation technologies.

Every demand (`TransportDemand`) is served by one class of vehicles
(`TransportClass`): cars, light trucks, motorcycles, trucks, buses, aircraft, trains
and ships. Each class has one technology per powertrain (`Powertrain`): existing
technologies (`-EXS`) hold the stock of the existing vintages, new technologies
(`-NEW`) are built in the model periods. Off-road vehicles are one pass-through
technology (`T_OFF`). Infrastructure (`Infrastructure`) supplies the vehicles: EV
chargers turn electricity into charger electricity, H2 stations hydrogen into
dispensed hydrogen.

The catalog is fixed; the configuration only chooses how the battery-electric and
plug-in hybrid light-duty ranges are represented (`RangeRepresentation`).
"""

from dataclasses import dataclass
from enum import StrEnum

from canoe.common import CANOEFuel, CANOESector
from canoe.common.naming import get_commodity_name, get_fuel_commodity_in_sector


class RangeRepresentation(StrEnum):
    """How new light-duty BEVs and PHEVs are represented."""

    NewCapacityShares = "new_capacity_shares"
    """One technology per electric range (BEV 150 to 400 miles, PHEV 35 and 50
    miles), whose shares of the new BEV (PHEV) capacity of each class are fixed by
    the US sales by range (EPA OMEGA)."""

    Unconstrained = "unconstrained"
    """One technology per electric range, with no constraint on their shares."""

    RepresentativeArchetype = "representative_archetype"
    """One technology per class for BEVs and one for PHEVs, with the parameters of
    the ranges averaged with the US sales by range (EPA OMEGA)."""


class TransportDemand(StrEnum):
    """Transportation demands, in passenger-km, tonne-km or PJ."""

    Cars = "PKM_LDV_C"
    """Passenger-km driven by cars."""
    PassengerLightTrucks = "PKM_LDV_T"
    """Passenger-km driven by passenger light trucks."""
    FreightLightTrucks = "TKM_LDV_T"
    """Tonne-km driven by freight light trucks."""
    Motorcycles = "PKM_LDV_M"
    """Passenger-km driven by motorcycles."""
    MediumTrucks = "TKM_MDV_T"
    """Tonne-km driven by medium-duty trucks."""
    HeavyTrucks = "TKM_HDV_T"
    """Tonne-km driven by heavy-duty trucks."""
    SchoolBuses = "PKM_HDV_BS"
    """Passenger-km driven by school and employee buses."""
    TransitBuses = "PKM_HDV_BT"
    """Passenger-km driven by urban transit buses."""
    IntercityBuses = "PKM_HDV_BIC"
    """Passenger-km driven by intercity buses."""
    PassengerAir = "PKM_HDV_AJ"
    """Passenger-km flown by jet aircraft."""
    FreightAir = "TKM_HDV_AJ"
    """Tonne-km flown by jet aircraft."""
    PassengerRail = "PKM_HDV_R"
    """Passenger-km by intercity and urban transit rail."""
    FreightRail = "TKM_HDV_R"
    """Tonne-km by freight rail."""
    FreightMarine = "TKM_HDV_WT"
    """Tonne-km by marine vessels."""
    OffRoad = "PJ_OFF"
    """Energy used by off-road vehicles."""

    def commodity(self) -> str:
        """
        Name of the demand commodity.

        >>> TransportDemand.Cars.commodity()
        'T_D_PKM_LDV_C'
        """
        return get_commodity_name(CANOESector.Transportation, self.value, True)

    def description(self) -> str:
        """
        >>> TransportDemand.FreightMarine.description()
        'tonne-km by marine vessels'
        """
        D = TransportDemand
        descriptions = {
            D.Cars: "passenger-km driven by cars",
            D.PassengerLightTrucks: "passenger-km driven by passenger light trucks",
            D.FreightLightTrucks: "tonne-km driven by freight light trucks",
            D.Motorcycles: "passenger-km driven by motorcycles",
            D.MediumTrucks: "tonne-km driven by medium-duty trucks",
            D.HeavyTrucks: "tonne-km driven by heavy-duty trucks",
            D.SchoolBuses: "passenger-km driven by school and employee buses",
            D.TransitBuses: "passenger-km driven by urban transit buses",
            D.IntercityBuses: "passenger-km driven by intercity buses",
            D.PassengerAir: "passenger-km flown by jet aircraft",
            D.FreightAir: "tonne-km flown by jet aircraft",
            D.PassengerRail: "passenger-km by intercity and urban transit rail",
            D.FreightRail: "tonne-km by freight rail",
            D.FreightMarine: "tonne-km by marine vessels",
            D.OffRoad: "energy used by off-road vehicles",
        }
        return descriptions[self]

    def units(self) -> str:
        """
        Units of the demand: billion passenger-km, billion tonne-km or PJ.

        >>> TransportDemand.FreightRail.units()
        'billion tonne-km'
        """
        if self is TransportDemand.OffRoad:
            return "PJ"
        if self.value.startswith("PKM"):
            return "billion passenger-km"
        return "billion tonne-km"


class Powertrain(StrEnum):
    """Powertrain of a vehicle technology, as it appears in the technology name."""

    Gasoline = "GSL"
    """Internal combustion engine on gasoline."""
    Diesel = "DSL"
    """Internal combustion engine on diesel."""
    CompressedNaturalGas = "CNG"
    """Internal combustion engine on compressed natural gas."""
    LiquefiedNaturalGas = "LNG"
    """Engine on liquefied natural gas (rail, marine)."""
    JetFuel = "JTF"
    """Jet engine on conventional jet fuel."""
    SyntheticJetFuel = "SPK"
    """Jet engine on synthetic paraffinic kerosene."""
    MarineDieselOil = "MDO"
    """Marine engine on marine diesel oil."""
    HeavyFuelOil = "HFO"
    """Marine engine on heavy fuel oil."""
    Hydrogen = "H2"
    """Hydrogen locomotive."""
    GasolineHybrid = "GSL_HEV"
    """Gasoline hybrid electric vehicle."""
    DieselHybrid = "DSL_HEV"
    """Diesel hybrid electric vehicle."""
    GasolinePlugInHybrid = "GSL_PHEV"
    """Gasoline plug-in hybrid, existing light-duty stock (all ranges)."""
    GasolinePlugInHybrid35 = "GSL_PHEV35"
    """Gasoline plug-in hybrid, 35 miles of electric range."""
    GasolinePlugInHybrid50 = "GSL_PHEV50"
    """Gasoline plug-in hybrid, 50 miles of electric range."""
    GasolinePlugInHybridArchetype = "GSL_PHEV_REP"
    """Gasoline plug-in hybrid, the sales-weighted average of the ranges."""
    DieselPlugInHybrid = "DSL_PHEV"
    """Diesel plug-in hybrid (trucks, buses)."""
    BatteryElectric = "BEV"
    """Battery electric vehicle: existing light-duty stock (all ranges), trucks,
    buses and motorcycles."""
    BatteryElectric150 = "BEV150"
    """Battery electric vehicle, 150 miles of range."""
    BatteryElectric200 = "BEV200"
    """Battery electric vehicle, 200 miles of range."""
    BatteryElectric300 = "BEV300"
    """Battery electric vehicle, 300 miles of range."""
    BatteryElectric400 = "BEV400"
    """Battery electric vehicle, 400 miles of range."""
    BatteryElectricArchetype = "BEV_REP"
    """Battery electric vehicle, the sales-weighted average of the ranges."""
    FuelCell = "FCEV"
    """Fuel cell electric vehicle (trucks, buses)."""
    FuelCell400 = "FCEV400"
    """Light-duty fuel cell electric vehicle, 400 miles of range."""
    FuelCellHybrid = "FCHEV"
    """Fuel cell hybrid electric vehicle (trucks, buses)."""

    def fuels(self) -> list[CANOEFuel]:
        """
        Fuels the powertrain runs on: one, or for plug-in hybrids their combustion
        fuel and electricity.

        >>> [f.value for f in Powertrain.GasolinePlugInHybrid35.fuels()]
        ['GSL', 'ELC']
        >>> [f.value for f in Powertrain.BatteryElectric300.fuels()]
        ['ELC']
        """
        P = Powertrain
        F = CANOEFuel
        fuels = {
            P.Gasoline: [F.Gasoline],
            P.Diesel: [F.Diesel],
            P.CompressedNaturalGas: [F.CompressedNaturalGas],
            P.LiquefiedNaturalGas: [F.LiquifiedNaturalGas],
            P.JetFuel: [F.JetFuel],
            P.SyntheticJetFuel: [F.SyntheticJetFuel],
            P.MarineDieselOil: [F.MarineDieselOil],
            P.HeavyFuelOil: [F.HeavyFuelOil],
            P.Hydrogen: [F.Hydrogen],
            P.GasolineHybrid: [F.Gasoline],
            P.DieselHybrid: [F.Diesel],
            P.GasolinePlugInHybrid: [F.Gasoline, F.Electricity],
            P.GasolinePlugInHybrid35: [F.Gasoline, F.Electricity],
            P.GasolinePlugInHybrid50: [F.Gasoline, F.Electricity],
            P.GasolinePlugInHybridArchetype: [F.Gasoline, F.Electricity],
            P.DieselPlugInHybrid: [F.Diesel, F.Electricity],
            P.BatteryElectric: [F.Electricity],
            P.BatteryElectric150: [F.Electricity],
            P.BatteryElectric200: [F.Electricity],
            P.BatteryElectric300: [F.Electricity],
            P.BatteryElectric400: [F.Electricity],
            P.BatteryElectricArchetype: [F.Electricity],
            P.FuelCell: [F.Hydrogen],
            P.FuelCell400: [F.Hydrogen],
            P.FuelCellHybrid: [F.Hydrogen],
        }
        return fuels[self]

    def range_family(self) -> "Powertrain | None":
        """
        The powertrain of all ranges that a range variant belongs to (BEV for BEV150
        to BEV400, GSL_PHEV for GSL_PHEV35 and GSL_PHEV50); None for the others.

        >>> Powertrain.BatteryElectric300.range_family()
        <Powertrain.BatteryElectric: 'BEV'>
        """
        P = Powertrain
        families = {
            P.BatteryElectric150: P.BatteryElectric,
            P.BatteryElectric200: P.BatteryElectric,
            P.BatteryElectric300: P.BatteryElectric,
            P.BatteryElectric400: P.BatteryElectric,
            P.GasolinePlugInHybrid35: P.GasolinePlugInHybrid,
            P.GasolinePlugInHybrid50: P.GasolinePlugInHybrid,
        }
        return families.get(self)

    def is_battery_electric(self) -> bool:
        """Battery-electric vehicle of any range (the representative one too).

        >>> Powertrain.BatteryElectric300.is_battery_electric()
        True
        >>> Powertrain.DieselPlugInHybrid.is_battery_electric()
        False
        """
        return (
            self == Powertrain.BatteryElectric
            or (self.range_family() == Powertrain.BatteryElectric)
            or self == Powertrain.BatteryElectricArchetype
        )

    def is_plug_in_hybrid(self) -> bool:
        """Plug-in hybrid electric vehicle."""
        return self in (
            Powertrain.GasolinePlugInHybrid,
            Powertrain.GasolinePlugInHybrid35,
            Powertrain.GasolinePlugInHybrid50,
            Powertrain.GasolinePlugInHybridArchetype,
            Powertrain.DieselPlugInHybrid,
        )


class Infrastructure(StrEnum):
    """EV chargers and H2 stations, which supply the vehicles."""

    LightDutyChargers = "LDV_CHRG"
    """Chargers of light-duty vehicles and motorcycles. Not annual: they follow an
    hourly charging profile."""
    MediumHeavyDutyChargers = "MHDV_CHRG"
    """Chargers of trucks and buses."""
    LightDutyH2Stations = "H2_LDV_REFUEL"
    """Hydrogen stations of light-duty fuel cell vehicles."""
    MediumHeavyDutyH2Stations = "H2_MHDV_REFUEL"
    """Hydrogen stations of trucks, buses and trains."""

    def input_fuel(self) -> CANOEFuel:
        """Fuel imported by the sector that the infrastructure takes."""
        if self in (
            Infrastructure.LightDutyChargers,
            Infrastructure.MediumHeavyDutyChargers,
        ):
            return CANOEFuel.Electricity
        return CANOEFuel.Hydrogen

    def input_commodity(self) -> str:
        """
        >>> Infrastructure.LightDutyH2Stations.input_commodity()
        'T_h2'
        """
        return get_fuel_commodity_in_sector(
            CANOESector.Transportation, self.input_fuel()
        )

    def output_commodity(self) -> str:
        """
        Commodity supplied to the vehicles.

        >>> Infrastructure.MediumHeavyDutyChargers.output_commodity()
        'T_elc_mhdv_chrg'
        """
        outputs = {
            Infrastructure.LightDutyChargers: "T_elc_ldv_chrg",
            Infrastructure.MediumHeavyDutyChargers: "T_elc_mhdv_chrg",
            Infrastructure.LightDutyH2Stations: "T_h2_ldv",
            Infrastructure.MediumHeavyDutyH2Stations: "T_h2_mhdv",
        }
        return outputs[self]

    def output_description(self) -> str:
        """Description of the commodity supplied to the vehicles."""
        descriptions = {
            Infrastructure.LightDutyChargers: "electricity from light-duty chargers",
            Infrastructure.MediumHeavyDutyChargers: "electricity from medium- and "
            + "heavy-duty chargers",
            Infrastructure.LightDutyH2Stations: "hydrogen from light-duty stations",
            Infrastructure.MediumHeavyDutyH2Stations: "hydrogen from medium- and "
            + "heavy-duty stations",
        }
        return descriptions[self]

    def has_existing_stock(self) -> bool:
        """Chargers have existing stock; H2 stations don't."""
        return self in (
            Infrastructure.LightDutyChargers,
            Infrastructure.MediumHeavyDutyChargers,
        )

    def is_annual(self) -> bool:
        """Light-duty chargers are not: they follow an hourly charging profile."""
        return self is not Infrastructure.LightDutyChargers

    def capacity_units(self) -> str:
        """
        GW for chargers, PJ/y of dispensed hydrogen for H2 stations.

        >>> Infrastructure.MediumHeavyDutyH2Stations.capacity_units()
        'PJ/y'
        """
        if self.input_fuel() is CANOEFuel.Electricity:
            return "GW"
        return "PJ/y"


class TransportClass(StrEnum):
    """A class of vehicles, serving one demand."""

    Cars = "cars"
    """Passenger cars."""
    PassengerLightTrucks = "passenger light trucks"
    """Light trucks (SUVs, pickups, vans) carrying passengers."""
    FreightLightTrucks = "freight light trucks"
    """Light trucks carrying freight."""
    Motorcycles = "motorcycles"
    """Motorcycles."""
    MediumTrucks = "medium trucks"
    """Medium-duty trucks (GVWR classes 2b to 7)."""
    HeavyTrucks = "heavy trucks"
    """Heavy-duty trucks (GVWR class 8)."""
    SchoolBuses = "school buses"
    """School and employee buses."""
    TransitBuses = "transit buses"
    """Urban transit buses."""
    IntercityBuses = "intercity buses"
    """Intercity buses."""
    PassengerAir = "passenger air"
    """Passenger jet aircraft."""
    FreightAir = "freight air"
    """Freight jet aircraft."""
    PassengerRail = "passenger rail"
    """Intercity and urban transit trains."""
    FreightRail = "freight rail"
    """Freight trains."""
    FreightMarine = "freight marine"
    """Marine freight vessels."""

    def code(self) -> str:
        """
        Group and class in the technology names.

        >>> TransportClass.MediumTrucks.code()
        'MDV_T'
        """
        C = TransportClass
        codes = {
            C.Cars: "LDV_C",
            C.PassengerLightTrucks: "LDV_LTP",
            C.FreightLightTrucks: "LDV_LTF",
            C.Motorcycles: "LDV_M",
            C.MediumTrucks: "MDV_T",
            C.HeavyTrucks: "HDV_T",
            C.SchoolBuses: "HDV_BS",
            C.TransitBuses: "HDV_BT",
            C.IntercityBuses: "HDV_BIC",
            C.PassengerAir: "HDV_AJP",
            C.FreightAir: "HDV_AJF",
            C.PassengerRail: "HDV_RICP",
            C.FreightRail: "HDV_RF",
            C.FreightMarine: "HDV_WTF",
        }
        return codes[self]

    def demand(self) -> TransportDemand:
        """Demand the class serves."""
        C = TransportClass
        D = TransportDemand
        demands = {
            C.Cars: D.Cars,
            C.PassengerLightTrucks: D.PassengerLightTrucks,
            C.FreightLightTrucks: D.FreightLightTrucks,
            C.Motorcycles: D.Motorcycles,
            C.MediumTrucks: D.MediumTrucks,
            C.HeavyTrucks: D.HeavyTrucks,
            C.SchoolBuses: D.SchoolBuses,
            C.TransitBuses: D.TransitBuses,
            C.IntercityBuses: D.IntercityBuses,
            C.PassengerAir: D.PassengerAir,
            C.FreightAir: D.FreightAir,
            C.PassengerRail: D.PassengerRail,
            C.FreightRail: D.FreightRail,
            C.FreightMarine: D.FreightMarine,
        }
        return demands[self]

    def capacity_units(self) -> str:
        """
        Units of the capacity: thousand vehicles for road vehicles, the yearly
        service of the demand for air, rail and marine.

        >>> TransportClass.Cars.capacity_units()
        'thousand vehicles'
        >>> TransportClass.FreightRail.capacity_units()
        'billion tonne-km/y'
        """
        if self.is_road():
            return "thousand vehicles"
        return f"{self.demand().units()}/y"

    def is_road(self) -> bool:
        """Road vehicles; air, rail and marine are not."""
        return self not in TransportClass.offroad_modes()

    def is_light_duty(self) -> bool:
        """Light-duty vehicles and motorcycles, which use the light-duty chargers and
        H2 stations."""
        return self in (
            TransportClass.Cars,
            TransportClass.PassengerLightTrucks,
            TransportClass.FreightLightTrucks,
            TransportClass.Motorcycles,
        )

    def has_survival_curve(self) -> bool:
        """Classes with a source survival curve (cars, light trucks and trucks), which
        get it with `survival_curves`; the others keep a fixed lifetime."""
        return self in (
            TransportClass.Cars,
            TransportClass.PassengerLightTrucks,
            TransportClass.FreightLightTrucks,
            TransportClass.MediumTrucks,
            TransportClass.HeavyTrucks,
        )

    @staticmethod
    def offroad_modes() -> tuple["TransportClass", ...]:
        """Aircraft, trains and ships: capacity in service per year, not vehicles."""
        return (
            TransportClass.PassengerAir,
            TransportClass.FreightAir,
            TransportClass.PassengerRail,
            TransportClass.FreightRail,
            TransportClass.FreightMarine,
        )

    def existing_powertrains(self) -> list[Powertrain]:
        """
        Powertrains of the existing stock (technologies `-EXS`).

        >>> [p.value for p in TransportClass.TransitBuses.existing_powertrains()]
        ['GSL', 'DSL', 'CNG', 'BEV']
        """
        C = TransportClass
        P = Powertrain
        light_duty = [
            P.Gasoline,
            P.Diesel,
            P.BatteryElectric,
            P.GasolineHybrid,
            P.GasolinePlugInHybrid,
        ]
        powertrains = {
            C.Cars: light_duty,
            C.PassengerLightTrucks: light_duty,
            C.FreightLightTrucks: light_duty,
            C.Motorcycles: [P.Gasoline],
            C.MediumTrucks: [P.Gasoline, P.Diesel, P.BatteryElectric],
            C.HeavyTrucks: [P.Diesel],
            C.SchoolBuses: [P.Gasoline, P.Diesel, P.CompressedNaturalGas],
            C.TransitBuses: [
                P.Gasoline,
                P.Diesel,
                P.CompressedNaturalGas,
                P.BatteryElectric,
            ],
            C.IntercityBuses: [P.Gasoline, P.Diesel],
            C.PassengerAir: [P.JetFuel],
            C.FreightAir: [P.JetFuel],
            C.PassengerRail: [P.Diesel],
            C.FreightRail: [P.Diesel],
            C.FreightMarine: [P.MarineDieselOil, P.HeavyFuelOil],
        }
        return powertrains[self]

    def new_powertrains(self, ranges: RangeRepresentation) -> list[Powertrain]:
        """
        Powertrains that can be built (technologies `-NEW`). Light-duty BEVs and
        PHEVs come by range or as one archetype each, as `ranges` says.

        >>> archetypes = RangeRepresentation.RepresentativeArchetype
        >>> [p.value for p in TransportClass.Cars.new_powertrains(archetypes)]
        ['GSL', 'DSL', 'CNG', 'GSL_HEV', 'GSL_PHEV_REP', 'BEV_REP', 'FCEV400']
        """
        C = TransportClass
        P = Powertrain
        if ranges is RangeRepresentation.RepresentativeArchetype:
            plug_ins = [P.GasolinePlugInHybridArchetype, P.BatteryElectricArchetype]
        else:
            plug_ins = [
                P.GasolinePlugInHybrid35,
                P.GasolinePlugInHybrid50,
                P.BatteryElectric150,
                P.BatteryElectric200,
                P.BatteryElectric300,
                P.BatteryElectric400,
            ]
        light_duty = [
            P.Gasoline,
            P.Diesel,
            P.CompressedNaturalGas,
            P.GasolineHybrid,
            *plug_ins,
            P.FuelCell400,
        ]
        heavy_duty = [
            P.Diesel,
            P.DieselHybrid,
            P.DieselPlugInHybrid,
            P.BatteryElectric,
            P.FuelCell,
            P.FuelCellHybrid,
        ]
        buses = [
            P.Gasoline,
            P.Diesel,
            P.CompressedNaturalGas,
            P.DieselHybrid,
            P.DieselPlugInHybrid,
            P.BatteryElectric,
            P.FuelCell,
            P.FuelCellHybrid,
        ]
        powertrains = {
            C.Cars: light_duty,
            C.PassengerLightTrucks: light_duty,
            C.FreightLightTrucks: light_duty,
            C.Motorcycles: [P.Gasoline, P.BatteryElectric],
            C.MediumTrucks: [P.Gasoline, *heavy_duty],
            C.HeavyTrucks: heavy_duty,
            C.SchoolBuses: buses,
            C.TransitBuses: buses,
            C.IntercityBuses: [
                P.Gasoline,
                P.Diesel,
                P.DieselHybrid,
                P.BatteryElectric,
                P.FuelCell,
            ],
            C.PassengerAir: [P.JetFuel, P.SyntheticJetFuel],
            C.FreightAir: [P.JetFuel, P.SyntheticJetFuel],
            C.PassengerRail: [P.Diesel, P.Hydrogen],
            C.FreightRail: [P.Diesel, P.Hydrogen, P.LiquefiedNaturalGas],
            C.FreightMarine: [
                P.MarineDieselOil,
                P.HeavyFuelOil,
                P.LiquefiedNaturalGas,
            ],
        }
        return powertrains[self]

    def infrastructure(self, fuel: CANOEFuel) -> Infrastructure | None:
        """
        Infrastructure that supplies the class with `fuel`: chargers for
        electricity, H2 stations for hydrogen, none for the other fuels.

        >>> TransportClass.PassengerRail.infrastructure(CANOEFuel.Hydrogen)
        <Infrastructure.MediumHeavyDutyH2Stations: 'H2_MHDV_REFUEL'>
        """
        light = self.is_light_duty()
        if fuel is CANOEFuel.Electricity:
            return (
                Infrastructure.LightDutyChargers
                if light
                else Infrastructure.MediumHeavyDutyChargers
            )
        if fuel is CANOEFuel.Hydrogen:
            return (
                Infrastructure.LightDutyH2Stations
                if light
                else Infrastructure.MediumHeavyDutyH2Stations
            )
        return None


@dataclass(frozen=True)
class VehicleTechnology:
    """
    A vehicle technology: a class, a powertrain, existing or new.

    Examples
    --------
    >>> phev = VehicleTechnology(TransportClass.Cars, Powertrain.GasolinePlugInHybrid35, False)
    >>> phev.name()
    'T_LDV_C_GSL_PHEV35-NEW'
    >>> phev.input_commodities()
    ['T_gsl', 'T_elc_ldv_chrg']
    >>> phev.output_commodity()
    'T_D_PKM_LDV_C'
    """

    transport_class: TransportClass
    powertrain: Powertrain
    existing: bool

    def name(self) -> str:
        suffix = "EXS" if self.existing else "NEW"
        return f"T_{self.transport_class.code()}_{self.powertrain.value}-{suffix}"

    def input_commodities(self) -> list[str]:
        """
        Commodities the technology takes, one per fuel of its powertrain (see
        `input_commodity`).
        """
        return [self.input_commodity(fuel) for fuel in self.powertrain.fuels()]

    def output_commodity(self) -> str:
        return self.transport_class.demand().commodity()

    def input_commodity(self, fuel: CANOEFuel) -> str:
        """
        Commodity through which the technology takes `fuel`: the output of a charger
        or H2 station for electricity and hydrogen, the sector's fuel otherwise.

        >>> bus = VehicleTechnology(TransportClass.TransitBuses, Powertrain.BatteryElectric, False)
        >>> bus.input_commodity(CANOEFuel.Electricity)
        'T_elc_mhdv_chrg'
        """
        infrastructure = self.transport_class.infrastructure(fuel)
        if infrastructure is not None:
            return infrastructure.output_commodity()
        return get_fuel_commodity_in_sector(CANOESector.Transportation, fuel)


@dataclass(frozen=True)
class InfrastructureTechnology:
    """
    A charger or H2 station technology: existing or new.

    Examples
    --------
    >>> InfrastructureTechnology(Infrastructure.LightDutyChargers, True).name()
    'T_LDV_CHRG-EXS'
    """

    infrastructure: Infrastructure
    existing: bool

    def name(self) -> str:
        suffix = "EXS" if self.existing else "NEW"
        return f"T_{self.infrastructure.value}-{suffix}"


def infrastructure_technologies() -> list[InfrastructureTechnology]:
    """
    Every charger and H2 station technology: existing ones for the infrastructure
    with existing stock, new ones for all.

    >>> [t.name() for t in infrastructure_technologies()]
    ['T_LDV_CHRG-EXS', 'T_LDV_CHRG-NEW', 'T_MHDV_CHRG-EXS', 'T_MHDV_CHRG-NEW', 'T_H2_LDV_REFUEL-NEW', 'T_H2_MHDV_REFUEL-NEW']
    """
    return [
        InfrastructureTechnology(infrastructure, existing)
        for infrastructure in Infrastructure
        for existing in (True, False)
        if not existing or infrastructure.has_existing_stock()
    ]


@dataclass(frozen=True)
class RangeGroup:
    """
    The new BEVs (or PHEVs) of one class, one technology per range, whose shares of
    the group's new capacity are limited.

    Examples
    --------
    >>> group = RangeGroup(TransportClass.Cars, Powertrain.GasolinePlugInHybrid)
    >>> group.name()
    'T_LDV_C_GSL_PHEV_RANGES'
    >>> [t.name() for t in group.members()]
    ['T_LDV_C_GSL_PHEV35-NEW', 'T_LDV_C_GSL_PHEV50-NEW']
    """

    transport_class: TransportClass
    family: Powertrain

    def name(self) -> str:
        return f"T_{self.transport_class.code()}_{self.family.value}_RANGES"

    def members(self) -> list[VehicleTechnology]:
        """The new technologies of the class, one per range of the family"""
        ranges = RangeRepresentation.NewCapacityShares
        return [
            VehicleTechnology(self.transport_class, powertrain, False)
            for powertrain in self.transport_class.new_powertrains(ranges)
            if powertrain.range_family() is self.family
        ]


def range_groups(ranges: RangeRepresentation) -> list[RangeGroup]:
    """
    The range groups whose shares are limited: a BEV and a PHEV group per
    light-duty class with range variants, for `new_capacity_shares` only.

    >>> [g.name() for g in range_groups(RangeRepresentation.NewCapacityShares)][:2]
    ['T_LDV_C_BEV_RANGES', 'T_LDV_C_GSL_PHEV_RANGES']
    >>> range_groups(RangeRepresentation.Unconstrained)
    []
    """
    if ranges is not RangeRepresentation.NewCapacityShares:
        return []
    groups = [
        RangeGroup(transport_class, family)
        for transport_class in TransportClass
        for family in (Powertrain.BatteryElectric, Powertrain.GasolinePlugInHybrid)
    ]
    return [group for group in groups if group.members()]


def vehicle_technologies(ranges: RangeRepresentation) -> list[VehicleTechnology]:
    """
    Every vehicle technology, existing then new, class by class.

    Examples
    --------
    >>> technologies = vehicle_technologies(RangeRepresentation.NewCapacityShares)
    >>> len(technologies), sum(t.existing for t in technologies)
    (116, 35)
    >>> len(vehicle_technologies(RangeRepresentation.RepresentativeArchetype))
    104
    """
    return [
        VehicleTechnology(transport_class, powertrain, existing)
        for transport_class in TransportClass
        for existing, powertrains in (
            (True, transport_class.existing_powertrains()),
            (False, transport_class.new_powertrains(ranges)),
        )
        for powertrain in powertrains
    ]


def offroad_technology_name() -> str:
    """Pass-through technology serving the off-road energy demand (diesel)."""
    return "T_OFF"
