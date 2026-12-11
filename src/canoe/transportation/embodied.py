"""
Embodied (vehicle-cycle) emissions of the new cars, light trucks and trucks: the GREET
emissions of building one vehicle, kt per thousand vehicles (grams per vehicle ×
1e-6), the same for every vintage (GREET solved for 2025), as the previous module.

Each class takes the GREET classes that stand for it, weighted as in the efficiencies
(`greet_class_weights`), and each powertrain a GREET powertrain
(`greet_powertrain`). Buses, motorcycles, air, rail and marine have none (GREET has
no case for them).
"""

import pandas as pd

from canoe.common import CANOEEmission, CANOEProvince

from .ldv_efficiencies import ceud_class
from .technology_catalog import Powertrain, TransportClass


def greet_class_weights(
    transport_class: TransportClass,
    ldv_weights: pd.DataFrame,
    heavy_weights: dict[str, float],
) -> dict[str, float]:
    """
    Weight of each GREET vehicle class in a model class (summing to 1):

    - cars: "Car";
    - light trucks: "Pickup" and "SUV" (small and midsize), by the fleet of the ATB
      classes (the `basis == "atb"` rows of `loaders.get_ldv_class_weights`);
    - medium trucks: "Class 6 PnD Trucks" for every GVWR class (the previous
      module's choice);
    - heavy trucks: "Class 8 Day-Cab Trucks" (beverage, drayage, regional) and
      "Class 8 Sleeper-Cab Trucks" (long haul), by the province's ATB class weights.

    params:
    - heavy_weights: the heavy trucks' ATB class weights of the province (see
      `atb_classes.with_bus_weights`)

    Raises
    ------
    ValueError
        If a class has no GREET class, or an ATB class none here.
    """
    LIGHT_TRUCKS = {"Pickup": "Pickup", "Small SUV": "SUV", "Midsize SUV": "SUV"}
    HEAVY = {
        "Class 8 Beverage DayCab": "Class 8 Day-Cab Trucks",
        "Class 8 Drayage DayCab": "Class 8 Day-Cab Trucks",
        "Class 8 Regional DayCab": "Class 8 Day-Cab Trucks",
        "Class 8 Longhaul Sleeper": "Class 8 Sleeper-Cab Trucks",
    }
    C = TransportClass
    if transport_class == C.Cars:
        return {"Car": 1.0}
    if transport_class == C.MediumTrucks:
        return {"Class 6 PnD Trucks": 1.0}
    if transport_class in (C.PassengerLightTrucks, C.FreightLightTrucks):
        rows = ldv_weights.loc[
            (ldv_weights["basis"] == "atb")
            & (ldv_weights["ceud_class"] == "Light Truck")
        ]
        native = dict(
            zip(rows["vehicle_class"], rows["fit_active_stock"].astype(float))
        )
        mapping = LIGHT_TRUCKS
    elif transport_class == C.HeavyTrucks:
        native, mapping = heavy_weights, HEAVY
    else:
        raise ValueError(f"No GREET class for {transport_class.value}")
    unknown = set(native) - set(mapping)
    if unknown:
        raise ValueError(f"No GREET class for ATB classes {sorted(unknown)}")
    total = sum(native.values())
    weights: dict[str, float] = {}
    for atb, weight in native.items():
        weights[mapping[atb]] = weights.get(mapping[atb], 0.0) + weight / total
    return weights


def greet_powertrain(
    powertrain: Powertrain,
    range_shares: dict[Powertrain, float],
) -> dict[tuple[str, int], float]:
    """
    GREET powertrain and range (miles) of a model powertrain, with weights: gasoline,
    diesel and natural gas are icev; hybrids hev (the medium/heavy-duty plug-in
    hybrid too, as the previous module, GREET's trucks have no plug-in hybrid); fuel
    cells fcev; plug-in hybrids and BEVs phev or bev of their range. The archetype
    BEV and PHEV weight the ranges by `range_shares` (OMEGA sales of the family, see
    `ev_ranges.omega_range_shares`).

    >>> greet_powertrain(Powertrain.BatteryElectric300, {})
    {('bev', 300): 1.0}
    >>> greet_powertrain(Powertrain.GasolinePlugInHybridArchetype,
    ...     {Powertrain.GasolinePlugInHybrid35: 0.8, Powertrain.GasolinePlugInHybrid50: 0.2})
    {('phev', 35): 0.8, ('phev', 50): 0.2}

    Raises
    ------
    ValueError
        If the powertrain has no GREET powertrain.
    """
    P = Powertrain
    FIXED = {
        P.Gasoline: ("icev", 0),
        P.Diesel: ("icev", 0),
        P.CompressedNaturalGas: ("icev", 0),
        P.GasolineHybrid: ("hev", 0),
        P.DieselHybrid: ("hev", 0),
        P.DieselPlugInHybrid: ("hev", 0),
        P.FuelCell400: ("fcev", 0),
        P.FuelCell: ("fcev", 0),
        P.FuelCellHybrid: ("fcev", 0),
        P.GasolinePlugInHybrid35: ("phev", 35),
        P.GasolinePlugInHybrid50: ("phev", 50),
        P.BatteryElectric150: ("bev", 150),
        P.BatteryElectric200: ("bev", 200),
        P.BatteryElectric300: ("bev", 300),
        P.BatteryElectric400: ("bev", 400),
        P.BatteryElectric: ("bev", 0),
    }
    if powertrain in (P.GasolinePlugInHybridArchetype, P.BatteryElectricArchetype):
        return {FIXED[q]: share for q, share in range_shares.items() if share > 0}
    if powertrain not in FIXED:
        raise ValueError(f"No GREET powertrain for {powertrain.value}")
    return {FIXED[powertrain]: 1.0}


def embodied_emissions(
    keys: pd.DataFrame,
    greet: pd.DataFrame,
    materials: str,
    ldv_weights: pd.DataFrame,
    heavy_weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
) -> pd.DataFrame:
    """
    Embodied emissions (kt per thousand vehicles) of the new cars, light trucks and
    trucks of `keys`: the GREET grams per vehicle of each gas, weighted over the
    GREET classes (`greet_class_weights`) and powertrains (`greet_powertrain`), ×
    1e-6.

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`, the new
      technologies; other classes are left out
    - greet: see `loaders.get_greet_vehicle_cycle`
    - materials: of the light-duty vehicles, option `[embodied_emissions]`
    - ldv_weights: see `loaders.get_ldv_class_weights`
    - heavy_weights: see `atb_classes.with_bus_weights`
    - range_shares: see `ev_ranges.omega_range_shares`

    Returns `keys`' kept rows × gases, with columns `emission` and `value`.

    Raises
    ------
    ValueError
        If GREET has no case for a class, powertrain, range and gas.
    """
    LIGHT = (
        TransportClass.Cars,
        TransportClass.PassengerLightTrucks,
        TransportClass.FreightLightTrucks,
    )
    HEAVY = (TransportClass.MediumTrucks, TransportClass.HeavyTrucks)
    FAMILIES = {
        Powertrain.BatteryElectricArchetype: "BEV",
        Powertrain.GasolinePlugInHybridArchetype: "PHEV",
    }
    cases = {
        (
            r.family,
            r.vehicle_class,
            r.powertrain,
            r.materials,
            r.range_miles,
            r.emission,
        ): r.value
        for r in greet.itertuples()
    }
    rows = []
    for r in keys.itertuples():
        c = r.transport_class
        if c not in LIGHT + HEAVY:
            continue
        family, mats = ("ldv", materials) if c in LIGHT else ("mhdv", "none")
        classes = greet_class_weights(
            c, ldv_weights, heavy_weights.get((r.region, c), {})
        )
        powertrains = greet_powertrain(
            r.powertrain,
            range_shares.get((ceud_class(c), FAMILIES.get(r.powertrain, "")), {}),
        )
        for emission in CANOEEmission:
            grams = 0.0
            for vehicle_class, class_weight in classes.items():
                for (kind, miles), weight in powertrains.items():
                    case = (family, vehicle_class, kind, mats, miles, emission)
                    if case not in cases:
                        raise ValueError(f"No GREET case {case}")
                    grams += class_weight * weight * cases[case]
            rows.append((r.region, c, r.powertrain, r.vintage, emission, grams * 1e-6))
    return pd.DataFrame(
        rows,
        columns=[
            "region",
            "transport_class",
            "powertrain",
            "vintage",
            "emission",
            "value",
        ],
    )


def embodied_emission_notes(materials: str) -> str:
    """Note of the embodied emission rows."""
    return (
        "ANL R&D GREET 2025 Rev.1 vehicle-cycle emissions (no end-of-life credits, "
        + f"solved for 2025, light-duty {materials} materials) of the GREET classes "
        + "and powertrains standing for the class: cars Car; light trucks Pickup and "
        + "SUV by the ATB fleet; medium trucks Class 6 PnD; heavy trucks Class 8 "
        + "day-cab and sleeper-cab by the ATB class weights; plug-in hybrid trucks as "
        + "hybrids; archetypes weighted by the OMEGA range shares"
    )
