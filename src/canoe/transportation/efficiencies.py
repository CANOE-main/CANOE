"""
Efficiencies of the vehicle technologies: activity delivered per PJ of fuel (billion
passenger-km or tonne-km per PJ).

- Air, rail and marine: the national CEUD intensity of the mode, relative to its
  incumbent fuel (`offroad_efficiencies`).
- School, transit and intercity buses and motorcycles: the load per vehicle-km over
  the energy per vehicle-km of the NREL ATB (buses) or GCAM (motorcycles), indexed to
  the CEUD history (`road_efficiencies`).
- Medium and heavy trucks: the load over the CEUD fleet consumption, indexed to the
  NREL ATB for the other powertrains and for new vehicles (`truck_efficiencies`).
"""

import numpy as np
import pandas as pd

from canoe.common import CANOEProvince

from .phev import heavy_phev_atb
from .stocks import existing_vintage
from .technology_catalog import Powertrain, TransportClass


def vintage_years(
    vintage: int,
    existing_periods: list[int],
    first_year: int,
    reference_year: int,
    projection_years: dict[int, int],
) -> tuple[list[int], bool]:
    """
    The years whose values an efficiency of `vintage` averages, and whether the
    vintage is new. An existing vintage holds the years `stocks.existing_vintage`
    assigns to it between `first_year` (the first year of data) and `reference_year`
    (the first model period); a new one takes its period's projection year.

    >>> vintage_years(2020, [2015, 2020], 2000, 2025, {2025: 2030})
    ([2021, 2022, 2023, 2024, 2025], True)
    >>> vintage_years(2015, [2015, 2020], 2000, 2025, {2025: 2030})[0]
    [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020]
    >>> vintage_years(2025, [2015, 2020], 2000, 2025, {2025: 2030})
    ([2030], False)
    """
    if vintage in existing_periods:
        years = [
            y
            for y in range(first_year, reference_year + 1)
            if existing_vintage(y, existing_periods) == vintage
        ]
        return years, True
    return [projection_years[vintage]], False


def previous_observation(series: pd.Series, year: int) -> float:
    """
    The value of `series` (by year) at the last observed year at or before `year`, or
    at its first year if all are after it.

    >>> series = pd.Series({2020: 1.0, 2030: 2.0})
    >>> [previous_observation(series, y) for y in (2015, 2020, 2029, 2040)]
    [1.0, 1.0, 1.0, 2.0]
    """
    series = series.sort_index()
    before = series.loc[series.index <= year]
    return float(before.iloc[-1] if not before.empty else series.iloc[0])


def with_rows_replaced(
    table: pd.DataFrame, rows: pd.DataFrame, on: list[str]
) -> pd.DataFrame:
    """
    `table` with the rows whose `on` columns match a row of `rows` taken out, and
    `rows` added: the real values over the dummy ones of the same technologies and
    vintages (temporary, with the dummy parameters).

    >>> table = pd.DataFrame({"tech": ["a", "b"], "value": [1, 2]})
    >>> with_rows_replaced(table, pd.DataFrame({"tech": ["b"], "value": [9]}), ["tech"])
      tech  value
    0    a      1
    1    b      9
    """
    replaced = table.merge(
        rows[on].drop_duplicates(), on=on, how="left", indicator=True
    )
    kept = table.loc[(replaced["_merge"] == "left_only").to_numpy()]
    return pd.concat([kept, rows]).reset_index(drop=True)


def offroad_efficiency_notes(ceud_year: int) -> str:
    """Note of the off-road efficiency rows."""
    return (
        "Air, rail and marine: inverse of the NRCan CEUD national energy intensity "
        + f"of the mode ({ceud_year} held after it) × EPRI US-REGEN / GREET "
        + "consumption relative to the incumbent fuel × US-REGEN yearly improvement; "
        + "existing vintages average the years they hold"
    )


def offroad_consumption_ratio(
    ratios: pd.DataFrame,
    transport_class: TransportClass,
    powertrain: Powertrain,
    year: int,
) -> float:
    """
    Energy use of an off-road powertrain relative to its mode's incumbent fuel in
    `year`. The incumbent (jet fuel; diesel for rail; marine diesel oil) is 1, and so
    is synthetic jet fuel; any other fuel needs rows in `ratios` (see
    `loaders.get_manual_offroad_efficiencies`). A year takes the last period that ends
    at or before it, or the first period before them all.

    Raises
    ------
    ValueError
        If the powertrain is not an incumbent and has no ratio.
    """
    incumbents = {
        TransportClass.PassengerAir: Powertrain.JetFuel,
        TransportClass.FreightAir: Powertrain.JetFuel,
        TransportClass.PassengerRail: Powertrain.Diesel,
        TransportClass.FreightRail: Powertrain.Diesel,
        TransportClass.FreightMarine: Powertrain.MarineDieselOil,
    }
    if powertrain in (incumbents[transport_class], Powertrain.SyntheticJetFuel):
        return 1.0
    rows = ratios.loc[
        (ratios["transport_class"] == transport_class)
        & (ratios["powertrain"] == powertrain)
    ].sort_values("until_year", na_position="first")
    if rows.empty:
        raise ValueError(
            f"No consumption ratio for {transport_class.value} {powertrain.value}"
        )
    ended = rows.loc[rows["until_year"].isna() | (rows["until_year"] <= year)]
    chosen = ended.iloc[-1] if not ended.empty else rows.iloc[0]
    return float(chosen["consumption_ratio"])


def offroad_improvement_rate(
    rates: pd.DataFrame, transport_class: TransportClass, powertrain: Powertrain
) -> float:
    """
    Yearly efficiency improvement of an off-road powertrain: its own rate, else the
    mode's other powertrains' (see `loaders.get_manual_offroad_efficiencies`).

    Raises
    ------
    ValueError
        If there is not exactly one applicable rate.
    """
    own = rates.loc[rates["transport_class"] == transport_class]
    specific = own.loc[own["powertrain"] == powertrain]
    rows = specific if not specific.empty else own.loc[own["powertrain"].isna()]
    if len(rows) != 1:
        raise ValueError(
            f"No single improvement rate for {transport_class.value} {powertrain.value}"
        )
    return float(rows["rate"].iloc[0])


def offroad_efficiencies(
    keys: pd.DataFrame,
    intensity: pd.DataFrame,
    ratios: pd.DataFrame,
    rates: pd.DataFrame,
    existing_periods: list[int],
    reference_year: int,
    base_year: int,
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Efficiency of the air, rail and marine technologies: the inverse of their energy
    consumption per passenger-km or tonne-km, which is

        national intensity of the mode (CEUD, held at `base_year` after it)
        × consumption relative to the mode's incumbent fuel
        (`offroad_consumption_ratio`)
        × (1 + improvement rate)^-(year - base_year), after `base_year`
        (`offroad_improvement_rate`).

    An existing vintage averages the consumption of the years it holds (see
    `vintage_years`, from the first CEUD year of the mode to `reference_year`); a new
    one takes its period's projection year (`demand.projection_years`).

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`, the
      technologies and vintages to give an efficiency; other classes are ignored
    - intensity: see `loaders.ceud_offroad_intensity`
    - ratios, rates: see `loaders.get_manual_offroad_efficiencies`
    - existing_periods: the existing vintages; any other vintage of `keys` is new
    - projection_years: model period -> year read

    Returns `keys` of the off-road classes with an `efficiency` column.

    Raises
    ------
    ValueError
        If a non-incumbent powertrain has no ratio, a rate is missing for a year
        after `base_year`, or an existing vintage holds no year with an intensity.

    >>> from canoe.common import CANOEProvince
    >>> from canoe.transportation.technology_catalog import TransportDemand
    >>> ON, C, P = CANOEProvince.ONTARIO, TransportClass.PassengerAir, Powertrain
    >>> keys = pd.DataFrame(
    ...     [(ON, C, P.JetFuel, 2020), (ON, C, P.JetFuel, 2030)],
    ...     columns=["region", "transport_class", "powertrain", "vintage"],
    ... )
    >>> intensity = pd.DataFrame(
    ...     {"demand": TransportDemand.PassengerAir, "year": [2018, 2019, 2020, 2021, 2022, 2023],
    ...      "value": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]}
    ... )
    >>> rates = pd.DataFrame({"transport_class": [C], "powertrain": [None], "rate": [0.0]})
    >>> ratios = pd.DataFrame(columns=["transport_class", "powertrain", "until_year", "consumption_ratio"])
    >>> offroad_efficiencies(keys, intensity, ratios, rates, [2015, 2020], 2023, 2023, {2030: 2035})["efficiency"].tolist()
    [0.5, 0.5]
    """
    modes = TransportClass.offroad_modes()
    by_class = {c.demand(): c for c in modes}
    history = {
        (by_class[row.demand], int(row.year)): float(row.value)
        for row in intensity.itertuples()
        if row.demand in by_class
    }
    offroad = keys.loc[[c in modes for c in keys["transport_class"]]]
    efficiencies: list[float] = []
    for row in offroad.itertuples():
        first_year = min((y for c, y in history if c == row.transport_class), default=0)
        years, _ = vintage_years(
            row.vintage, existing_periods, first_year, reference_year, projection_years
        )
        if not years or first_year == 0:
            raise ValueError(
                f"{row.transport_class.value} vintage {row.vintage} holds no year "
                + "with an intensity"
            )
        consumption = []
        for year in years:
            value = history[(row.transport_class, min(year, base_year))]
            value *= offroad_consumption_ratio(
                ratios, row.transport_class, row.powertrain, year
            )
            if year > base_year:
                rate = offroad_improvement_rate(
                    rates, row.transport_class, row.powertrain
                )
                value *= (1 + rate) ** -(year - base_year)
            consumption.append(value)
        efficiencies.append(1 / float(np.mean(consumption)))
    return offroad.assign(efficiency=efficiencies).reset_index(drop=True)


def road_load_factors(
    activity: pd.DataFrame, stock: pd.DataFrame, distance: pd.DataFrame
) -> pd.DataFrame:
    """
    Passengers per vehicle-km (load factor) of the road classes by province and year:
    the activity over the vehicle-km driven, stock × average distance. Billion
    passenger-km over thousand vehicles × km is 1e6 passengers.

    params:
    - activity: see `loaders.ceud_road_activity`
    - stock: the "stock" rows of `loaders.ceud_road_fleet` (thousand vehicles)
    - distance: the "distance" rows of `loaders.ceud_road_use` (km)

    Returns columns `region`, `transport_class`, `year` and `load` of the classes
    that have all three.

    >>> from canoe.common import CANOEProvince
    >>> from canoe.transportation.technology_catalog import TransportDemand
    >>> ON, C = CANOEProvince.ONTARIO, TransportClass.Cars
    >>> activity = pd.DataFrame({"region": [ON], "demand": [TransportDemand.Cars], "year": [2023], "value": [84.0]})
    >>> stock = pd.DataFrame({"region": [ON], "transport_class": [C], "year": [2023], "value": [6000.0]})
    >>> distance = pd.DataFrame({"region": [ON], "transport_class": [C], "year": [2023], "value": [10000.0]})
    >>> road_load_factors(activity, stock, distance)["load"].round(2).tolist()
    [1.4]
    """
    by_demand = {c.demand(): c for c in TransportClass}
    keys = ["region", "transport_class", "year"]
    served = activity.assign(
        transport_class=[by_demand[d] for d in activity["demand"]]
    ).rename(columns={"value": "activity"})
    joined = (
        served[[*keys, "activity"]]
        .merge(stock[[*keys, "value"]].rename(columns={"value": "stock"}), on=keys)
        .merge(
            distance[[*keys, "value"]].rename(columns={"value": "distance"}), on=keys
        )
    )
    joined["load"] = 1e6 * joined["activity"] / (joined["stock"] * joined["distance"])
    return joined[[*keys, "load"]]


def atb_energy_per_km(
    miles_per_gallon_equivalent: float, battery_electric: bool, fuel: str = "diesel"
) -> float:
    """
    Energy per vehicle-km (MJ) of an NREL ATB fuel economy in miles per gallon
    equivalent of `fuel` ("diesel" for the medium and heavy duty ATB, "gasoline" for
    the light duty one): the HHV of a gallon of the fuel (GREET: 38.6 and 33.6 MJ per
    litre) for combustion and fuel cell powertrains, the ATB's energy per gallon
    equivalent (37.95 and 33.7 kWh) for battery-electric ones.

    >>> round(atb_energy_per_km(10.0, False), 2)
    9.08
    >>> round(atb_energy_per_km(10.0, True), 2)
    8.49
    >>> round(atb_energy_per_km(10.0, False, "gasoline"), 2)
    7.9
    """
    hhv = {"diesel": 38.59941622386618, "gasoline": 33.568202923012876}  # MJ per litre
    wh_per_gallon_equivalent = {"diesel": 37945.66929133858, "gasoline": 33700.0}  # Wh per gallon eq.
    per_gallon = (
        wh_per_gallon_equivalent[fuel] * 0.0036 if battery_electric else hhv[fuel] * 3.785411784
    )
    return per_gallon / miles_per_gallon_equivalent / 1.609344


def bus_atb_consumption(
    atb: pd.DataFrame,
    regen: pd.DataFrame,
    trajectory: str,
    bus_weights: dict[TransportClass, dict[str, float]],
) -> pd.DataFrame:
    """
    Energy per vehicle-km of each bus powertrain in each ATB year, in MJ.

    School and transit buses are the mean of the ATB classes of `bus_weights`
    (`atb_classes.bus_class_weights`). The ATB gives miles per diesel gallon equivalent:
    combustion and fuel cell powertrains turn it to energy with the HHV of a gallon
    of diesel (GREET), battery-electric ones with the ATB's 37.95 kWh per gallon
    equivalent. The ATB has no gasoline or natural gas bus, so they take diesel's (as
    the previous module); plug-in hybrids (`DSL_PHEV`) come from
    `phev.bus_phev_consumption` and are not returned.

    Intercity buses have no ATB class: diesel and gasoline take the transit bus's
    diesel consumption, and the other powertrains that times the consumption of
    US-REGEN's intercity bus relative to its diesel one (its diesel, battery-electric
    and hydrogen fuel cell mpg-e, at the last REGEN year at or before the ATB year);
    the hybrid takes the transit hybrid's.

    params:
    - atb: see `loaders.get_atb_vehicles`
    - regen: see `loaders.get_regen_intercity_efficiency`
    - trajectory: the ATB technology trajectory
    - bus_weights: the ATB classes of the school and transit buses

    Returns columns `transport_class`, `powertrain`, `year` and `consumption`.

    Raises
    ------
    ValueError
        If a class lacks a powertrain in a year the others have.
    """
    proxies = {Powertrain.Diesel: [
        Powertrain.Diesel,
        Powertrain.Gasoline,
        Powertrain.CompressedNaturalGas,
    ]}
    economy = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["metric"] == "fuel_economy")
        & (atb["segment"] == "medium_heavy")
        & ~atb["powertrain"].isin([Powertrain.DieselPlugInHybrid])
    ]
    rows: list[tuple[TransportClass, Powertrain, int, float]] = []
    for transport_class, weights in bus_weights.items():
        selected = economy.loc[economy["vehicle_class"].isin(list(weights))]
        for (powertrain, year), group in selected.groupby(["powertrain", "year"]):
            if sorted(group["vehicle_class"]) != sorted(weights):
                raise ValueError(
                    f"ATB {trajectory} {year}: {powertrain.value} lacks some of "
                    + f"{sorted(weights)}"
                )
            energy = sum(
                weights[r.vehicle_class]
                * atb_energy_per_km(
                    r.value, powertrain.is_battery_electric(), r.gallon_equivalent
                )
                for r in group.itertuples()
            )
            rows.extend(
                (transport_class, p, int(year), float(energy))
                for p in proxies.get(powertrain, [powertrain])
            )
    transit = pd.DataFrame(
        rows, columns=["transport_class", "powertrain", "year", "consumption"]
    )
    intercity: list[tuple[TransportClass, Powertrain, int, float]] = []
    transit_by_year = transit.loc[
        transit["transport_class"] == TransportClass.TransitBuses
    ]
    # The REGEN powertrain whose consumption an intercity bus powertrain follows
    regen_powertrain = {
        Powertrain.Diesel: Powertrain.Diesel,
        Powertrain.Gasoline: Powertrain.Diesel,
        Powertrain.BatteryElectric: Powertrain.BatteryElectric,
        Powertrain.FuelCell: Powertrain.FuelCell,
    }
    for row in transit_by_year.itertuples():
        if row.powertrain in regen_powertrain:
            ratio = regen_consumption(
                regen, regen_powertrain[row.powertrain], row.year
            ) / regen_consumption(regen, Powertrain.Diesel, row.year)
            diesel = transit_by_year.loc[
                (transit_by_year["powertrain"] == Powertrain.Diesel)
                & (transit_by_year["year"] == row.year),
                "consumption",
            ].iloc[0]
            intercity.append(
                (
                    TransportClass.IntercityBuses,
                    row.powertrain,
                    row.year,
                    diesel * ratio,
                )
            )
        elif row.powertrain == Powertrain.DieselHybrid:
            intercity.append(
                (
                    TransportClass.IntercityBuses,
                    row.powertrain,
                    row.year,
                    row.consumption,
                )
            )
    return pd.concat(
        [
            transit,
            pd.DataFrame(
                intercity,
                columns=["transport_class", "powertrain", "year", "consumption"],
            ),
        ]
    ).reset_index(drop=True)


def regen_consumption(regen: pd.DataFrame, powertrain: Powertrain, year: int) -> float:
    """Energy use per mile (inverse of the mpg-e) of a REGEN intercity bus powertrain
    at the last REGEN year at or before `year` (the first if all are after it)."""
    rows = regen.loc[regen["powertrain"] == powertrain]
    if rows.empty:
        raise ValueError(f"REGEN intercity bus: no {powertrain.value}")
    return 1 / previous_observation(rows.set_index("year")["value"], year)


def bus_year(
    load: dict[tuple[TransportClass, int], float],
    intensity: dict[tuple[TransportClass, int], float],
    consumption: dict[tuple[TransportClass, Powertrain, int], float],
    transport_class: TransportClass,
    powertrain: Powertrain,
    year: int,
    base_year: int,
    new: bool,
) -> tuple[float, float]:
    """
    Load (passengers per vehicle-km) and energy per vehicle-km (MJ) of a bus
    powertrain in `year`, for one province: the ATB consumption of `base_year` (of
    `year` for a new vehicle after it), scaled back in time by the CEUD intensity
    (MJ per passenger-km) and load of the year relative to the base year's, since the
    ATB describes today's buses. Years after `base_year` are the base year's.

    params:
    - load, intensity: by class and year (`road_load_factors`, `loaders.ceud_road_use`)
    - consumption: by class, powertrain and year (`bus_atb_consumption`)
    - new: for a vehicle of a model period; the ATB year is exact (no interpolation)

    Raises
    ------
    ValueError
        If the ATB has no value for the class, powertrain and year.
    """
    year_used = min(year, base_year)
    atb_year = max(base_year, year) if new else base_year
    try:
        atb = consumption[(transport_class, powertrain, atb_year)]
        load_used = load[(transport_class, year_used)]
        scale = (
            intensity[(transport_class, year_used)]
            / intensity[(transport_class, base_year)]
            * load_used
            / load[(transport_class, base_year)]
        )
    except KeyError as error:
        raise ValueError(
            f"No ATB or CEUD value for {transport_class.value} {powertrain.value} "
            + f"in {year} (ATB year {atb_year}): {error}"
        ) from error
    return load_used, atb * scale


def motorcycle_year(
    load: dict[tuple[TransportClass, int], float],
    intensity: dict[tuple[TransportClass, int], float],
    gcam: pd.DataFrame,
    powertrain: Powertrain,
    year: int,
    base_year: int,
) -> tuple[float, float]:
    """
    Load (passengers per vehicle-km) and energy per vehicle-km (MJ) of a motorcycle
    powertrain in `year`, for one province: the CEUD intensity (MJ per passenger-km)
    of the year, or of `base_year` after it, times the load, times after `base_year`
    the GCAM vehicle intensity of the powertrain relative to the base year's
    gasoline motorcycle, each at its last GCAM year at or before.
    """
    C = TransportClass.Motorcycles
    year_used = min(year, base_year)
    index = 1.0
    if year > base_year:
        if powertrain not in (Powertrain.Gasoline, Powertrain.BatteryElectric):
            raise ValueError(f"No GCAM motorcycle intensity for {powertrain.value}")
        series = {
            technology: gcam.loc[gcam["powertrain"] == technology].set_index("year")[
                "value"
            ]
            for technology in (Powertrain.Gasoline, powertrain)
        }
        index = previous_observation(series[powertrain], year) / previous_observation(
            series[Powertrain.Gasoline], base_year
        )
    try:
        load_used = load[(C, year_used)]
        return load_used, intensity[(C, year_used)] * index * load_used
    except KeyError as error:
        raise ValueError(f"No CEUD motorcycle value in {year}: {error}") from error


def road_efficiency_notes(ceud_year: int) -> str:
    """Note of the bus and motorcycle efficiency rows."""
    return (
        f"Buses: load factor ({ceud_year} NRCan CEUD activity per vehicle-km) over "
        + "the NREL ATB 2024 energy per vehicle-km (GREET HHV; intercity: transit bus "
        + "× EPRI US-REGEN), indexed to the CEUD intensity and load of each year "
        + "before; motorcycles: inverse of the CEUD intensity indexed by GCAM; "
        + "existing vintages average the years they hold"
    )


def road_efficiencies(
    keys: pd.DataFrame,
    load: pd.DataFrame,
    intensity: pd.DataFrame,
    consumption: pd.DataFrame,
    gcam: pd.DataFrame,
    existing_periods: list[int],
    reference_year: int,
    base_year: int,
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Efficiency of the bus and motorcycle technologies: the load factor over the
    energy per vehicle-km, as `bus_year` and `motorcycle_year` give them for each
    year of the vintage (see `vintage_years`), the mean load over the mean energy. A
    passenger-km per MJ is a billion passenger-km per PJ.

    Every technology of these classes needs a value in `consumption` (the plug-in
    hybrid buses' come from `phev.bus_phev_consumption`).

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`; other
      classes are ignored
    - load: see `road_load_factors`
    - intensity: the "intensity" rows of `loaders.ceud_road_use`
    - consumption: see `bus_atb_consumption`
    - gcam: see `loaders.get_gcam_motorcycle_intensity`

    Returns the kept rows of `keys` with an `efficiency` column.

    Raises
    ------
    ValueError
        If a technology lacks a value, or a vintage holds no year with data.
    """
    classes = [
        TransportClass.SchoolBuses,
        TransportClass.TransitBuses,
        TransportClass.IntercityBuses,
        TransportClass.Motorcycles,
    ]
    wanted = keys.loc[[c in classes for c in keys["transport_class"]]]
    atb = {
        (row.transport_class, row.powertrain, row.year): row.consumption
        for row in consumption.itertuples()
    }
    loads = {
        region: {(r.transport_class, r.year): r.load for r in rows.itertuples()}
        for region, rows in load.groupby("region")
    }
    intensities = {
        region: {(r.transport_class, r.year): r.value for r in rows.itertuples()}
        for region, rows in intensity.groupby("region")
    }
    efficiencies: list[float] = []
    for row in wanted.itertuples():
        region_load = loads.get(row.region, {})
        region_intensity = intensities.get(row.region, {})
        first_year = min(
            (y for c, y in region_load if c == row.transport_class), default=0
        )
        years, existing = vintage_years(
            row.vintage, existing_periods, first_year, reference_year, projection_years
        )
        if not years or first_year == 0:
            raise ValueError(
                f"{row.transport_class.value} vintage {row.vintage} in "
                + f"{row.region.short()} holds no year with data"
            )
        pairs = [
            motorcycle_year(
                region_load, region_intensity, gcam, row.powertrain, y, base_year
            )
            if row.transport_class == TransportClass.Motorcycles
            else bus_year(
                region_load,
                region_intensity,
                atb,
                row.transport_class,
                row.powertrain,
                y,
                base_year,
                new=not existing,
            )
            for y in years
        ]
        efficiencies.append(
            float(np.mean([p[0] for p in pairs]) / np.mean([p[1] for p in pairs]))
        )
    return wanted.assign(efficiency=efficiencies).reset_index(drop=True)


def medium_truck_weights(counts: pd.Series, classes: pd.DataFrame) -> dict[str, float]:
    """
    Weight of each NREL ATB medium-duty class in the medium truck: the share of
    each GVWR class in the registered fleet, split equally between the freight
    vocations the ATB has for that class (school, transit and refuse trucks are not
    freight).

    params:
    - counts: vehicles by GVWR class number (see `loaders.get_mto_gvwr_counts`)
    - classes: the ATB's medium and heavy-duty classes (`atb_classes.medium_heavy_classes`)

    >>> classes = pd.DataFrame({
    ...     "vehicle_class": ["Van3", "School3", "Box4", "Service4"],
    ...     "gvwr_class": [3, 3, 4, 4], "vocation": ["other", "school", "other", "other"],
    ... })
    >>> medium_truck_weights(pd.Series({3: 3.0, 4: 1.0}), classes)
    {'Van3': 0.75, 'Box4': 0.125, 'Service4': 0.125}

    Raises
    ------
    ValueError
        If a GVWR class has no freight class in the ATB.
    """
    freight = classes.loc[~classes["vocation"].isin(["school", "transit", "refuse"])]
    weights: dict[str, float] = {}
    for gvwr, count in counts.items():
        labels = sorted(freight.loc[freight["gvwr_class"] == gvwr, "vehicle_class"])
        if not labels:
            raise ValueError(f"The ATB has no freight vehicle of class {gvwr}")
        share = float(count) / float(counts.sum())
        weights.update({c: share / len(labels) for c in labels})
    return weights


def haul_shares(
    freight: pd.DataFrame, provinces: list[CANOEProvince]
) -> dict[CANOEProvince, dict[str, float]]:
    """
    Share of the tonne-km of heavy for-hire trucks in each province that is regional
    and long haul. A shipment group (year, origin, destination, commodity) counts for a
    province if it starts or ends there. Its trucks are heavy if the mean shipment
    weight plus a 13 t truck (the average class 8 truck of the Autonomie TEA) reaches
    14,970 kg, and regional if the mean shipment distance is up to 350 miles (halfway
    between the regional and long-haul ranges of that study).

    params:
    - freight: see `loaders.get_freight_trucking`

    Returns {province: {"regional": share, "long_haul": share}}.

    Raises
    ------
    ValueError
        If a province has no heavy tonne-km of one of the hauls.
    """
    groups = freight.loc[freight["shipments"] > 0]
    heavy = groups.loc[groups["weight"] / groups["shipments"] + 13000 >= 14970]
    regional = heavy["distance"] / heavy["shipments"] <= 350 * 1.609344
    shares: dict[CANOEProvince, dict[str, float]] = {}
    for province in provinces:
        mine = (heavy["origin"] == province) | (heavy["destination"] == province)
        tonne_km = {
            "regional": float(heavy.loc[mine & regional, "tonne_km"].sum()),
            "long_haul": float(heavy.loc[mine & ~regional, "tonne_km"].sum()),
        }
        if min(tonne_km.values()) <= 0:
            raise ValueError(f"No regional and long-haul heavy trucking in {province.short()}")
        total = sum(tonne_km.values())
        shares[province] = {haul: value / total for haul, value in tonne_km.items()}
    return shares


def heavy_truck_weights(
    shares: dict[str, float], classes: pd.DataFrame
) -> dict[str, float]:
    """
    Weight of each NREL ATB heavy-duty class in the heavy truck: the regional share
    split equally between the regional-haul classes (the day cabs), the long-haul
    share between the long-haul ones (the sleeper cab).

    params:
    - shares: see `haul_shares`
    - classes: see `medium_truck_weights`

    >>> classes = pd.DataFrame({
    ...     "vehicle_class": ["A", "B", "S", "R"], "gvwr_class": [8] * 4,
    ...     "vocation": ["regional_haul", "regional_haul", "long_haul", "refuse"],
    ... })
    >>> heavy_truck_weights({"regional": 0.75, "long_haul": 0.25}, classes)
    {'A': 0.375, 'B': 0.375, 'S': 0.25}

    Raises
    ------
    ValueError
        If the ATB has no class of a haul.
    """
    weights: dict[str, float] = {}
    for haul, vocation in (("regional", "regional_haul"), ("long_haul", "long_haul")):
        names = sorted(classes.loc[classes["vocation"] == vocation, "vehicle_class"])
        if not names:
            raise ValueError(f"The ATB has no {vocation} truck")
        weights.update({name: shares[haul] / len(names) for name in names})
    return weights


def truck_atb_consumption(
    atb: pd.DataFrame, trajectory: str, weights: dict[str, float]
) -> dict[tuple[Powertrain, int], float]:
    """
    Energy per vehicle-km (MJ) of each truck powertrain in each ATB year: the mean
    over the ATB classes of `weights` (summing to 1), as `atb_energy_per_km` converts
    each. The ATB has no gasoline truck, which takes diesel's consumption (as the
    previous module); plug-in hybrids come from `phev.heavy_phev_atb` and are not
    returned.

    Raises
    ------
    ValueError
        If a class lacks a powertrain in a year the others have.
    """
    proxies = {Powertrain.Diesel: [Powertrain.Diesel, Powertrain.Gasoline]}
    economy = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["metric"] == "fuel_economy")
        & (atb["segment"] == "medium_heavy")
        & ~atb["powertrain"].isin([Powertrain.DieselPlugInHybrid])
        & atb["vehicle_class"].isin(list(weights))
    ]
    consumption: dict[tuple[Powertrain, int], float] = {}
    for (powertrain, year), group in economy.groupby(["powertrain", "year"]):
        if sorted(group["vehicle_class"]) != sorted(weights):
            raise ValueError(
                f"ATB {trajectory} {year}: {powertrain.value} lacks some of {sorted(weights)}"
            )
        energy = sum(
            weights[row.vehicle_class]
            * atb_energy_per_km(
                row.value, powertrain.is_battery_electric(), row.gallon_equivalent
            )
            for row in group.itertuples()
        )
        for p in proxies.get(powertrain, [powertrain]):
            consumption[(p, int(year))] = float(energy)
    return consumption


def truck_efficiency_notes(ceud_year: int) -> str:
    """Note of the truck efficiency rows."""
    return (
        f"Trucks: load factor ({ceud_year} NRCan CEUD tonne-km per vehicle-km) over "
        + "the CEUD on-road fleet consumption (gasoline and diesel; other powertrains "
        + "and new vehicles indexed to the NREL ATB 2024, classes weighted by Ontario "
        + "MTO GVWR counts, heavy ones by StatCan haul tonne-km); existing vintages "
        + "average the years they hold"
    )


def truck_class_weights(
    classes: pd.DataFrame,
    medium_counts: pd.Series,
    freight: pd.DataFrame,
    provinces: list[CANOEProvince],
) -> dict[tuple[CANOEProvince, TransportClass], dict[str, float]]:
    """
    Weight of each ATB class in each truck class and province: medium trucks by the
    GVWR classes of `medium_counts` (Ontario's registered fleet, for every province),
    heavy ones by the province's regional and long-haul tonne-km (`haul_shares`).

    params:
    - classes: the ATB's medium and heavy-duty classes (`atb_classes.medium_heavy_classes`)
    """
    medium = medium_truck_weights(medium_counts, classes)
    shares = haul_shares(freight, provinces)
    weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]] = {}
    for province in provinces:
        weights[(province, TransportClass.MediumTrucks)] = medium
        weights[(province, TransportClass.HeavyTrucks)] = heavy_truck_weights(
            shares[province], classes
        )
    return weights


def truck_consumption_by_province(
    atb: pd.DataFrame,
    trajectory: str,
    weights: dict[tuple[CANOEProvince, TransportClass], dict[str, float]],
    phev_energy: pd.DataFrame,
) -> dict[tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]]:
    """
    ATB consumption of each class of truck in each province, the mean of the ATB
    classes of `weights` (`truck_class_weights`): `truck_atb_consumption` for the
    conventional, hybrid, electric and fuel cell powertrains, `phev.heavy_phev_atb`
    for the plug-in hybrid (`phev_energy`, see `phev.atb_phev_energy`).
    """
    result: dict[
        tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]
    ] = {}
    for key, class_weights in weights.items():
        consumption = truck_atb_consumption(atb, trajectory, class_weights)
        for year, (total, _) in heavy_phev_atb(phev_energy, class_weights).items():
            consumption[(Powertrain.DieselPlugInHybrid, year)] = total
        result[key] = consumption
    return result


def truck_year(
    load: dict[tuple[TransportClass, int], float],
    fuel_use: dict[tuple[TransportClass, str, int], float],
    consumption: dict[tuple[TransportClass, Powertrain, int], float],
    transport_class: TransportClass,
    powertrain: Powertrain,
    year: int,
    base_year: int,
    new: bool,
) -> tuple[float, float]:
    """
    Load (tonnes per vehicle-km, the tonne-km over the vehicle-km) and energy per
    vehicle-km (MJ) of a truck powertrain in `year`, for one province:

    - The fleet's CEUD on-road consumption of the year (of `base_year` after it) of
      its fuel: gasoline and diesel for medium trucks, diesel for heavy ones, at
      their HHV (GREET: 33.6 and 38.6 MJ per litre).
    - Other powertrains take diesel's, times their ATB consumption relative to
      diesel's in `base_year`.
    - A new vehicle after `base_year` gets that of `base_year` times its ATB
      consumption of `year` relative to its own in `base_year` (exact ATB years, no
      interpolation).
    - A year's load is the CEUD's, `base_year`'s after it.

    params:
    - load: by class and year (`road_load_factors`)
    - fuel_use: litres per 100 km by class, fuel ("diesel", "gasoline") and year
      (`loaders.ceud_truck_use`)
    - consumption: by class, powertrain and year (`truck_atb_consumption`)

    Raises
    ------
    ValueError
        If a CEUD or ATB value is missing.
    """
    hhv = {"diesel": 38.59941622386618, "gasoline": 33.568202923012876}  # MJ per litre
    year_used = min(year, base_year)
    fuel = (
        "gasoline"
        if powertrain == Powertrain.Gasoline and transport_class == TransportClass.MediumTrucks
        else "diesel"
    )
    own = Powertrain.Gasoline if fuel == "gasoline" else Powertrain.Diesel
    try:
        energy = fuel_use[(transport_class, fuel, year_used)] * hhv[fuel] / 100
        if powertrain != own:
            energy *= (
                consumption[(transport_class, powertrain, base_year)]
                / consumption[(transport_class, own, base_year)]
            )
        if new and year > base_year:
            energy *= (
                consumption[(transport_class, powertrain, year)]
                / consumption[(transport_class, powertrain, base_year)]
            )
        load_used = load[(transport_class, year_used)]
    except KeyError as error:
        raise ValueError(
            f"No CEUD or ATB value for {transport_class.value} {powertrain.value} "
            + f"in {year}: {error}"
        ) from error
    return load_used, energy


def truck_efficiencies(
    keys: pd.DataFrame,
    load: pd.DataFrame,
    fuel_use: pd.DataFrame,
    consumption: dict[tuple[CANOEProvince, TransportClass], dict[tuple[Powertrain, int], float]],
    existing_periods: list[int],
    reference_year: int,
    base_year: int,
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Efficiency of the medium and heavy truck technologies: the load over the energy
    per vehicle-km, as `truck_year` gives them for each year of the vintage (see
    `vintage_years`), the mean load over the mean energy. A tonne-km per MJ is a
    billion tonne-km per PJ.

    Every technology of these classes needs a value in `consumption`.

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`; other
      classes are ignored
    - load: see `road_load_factors`
    - fuel_use: see `loaders.ceud_truck_use` ("diesel" and "gasoline" rows)
    - consumption: the ATB consumption of each province and class
      (`truck_atb_consumption`, with the province's class weights)

    Returns the kept rows of `keys` with an `efficiency` column.

    Raises
    ------
    ValueError
        If a technology lacks a value, or a vintage holds no year with data.
    """
    classes = [TransportClass.MediumTrucks, TransportClass.HeavyTrucks]
    wanted = keys.loc[[c in classes for c in keys["transport_class"]]]
    loads = {
        region: {(r.transport_class, r.year): r.load for r in rows.itertuples()}
        for region, rows in load.groupby("region")
    }
    fuels = {
        region: {(r.transport_class, r.series, r.year): r.value for r in rows.itertuples()}
        for region, rows in fuel_use.groupby("region")
    }
    efficiencies: list[float] = []
    for row in wanted.itertuples():
        region_load = loads.get(row.region, {})
        first_year = min(
            (y for c, y in region_load if c == row.transport_class), default=0
        )
        years, existing = vintage_years(
            row.vintage, existing_periods, first_year, reference_year, projection_years
        )
        if not years or first_year == 0:
            raise ValueError(
                f"{row.transport_class.value} vintage {row.vintage} in "
                + f"{row.region.short()} holds no year with data"
            )
        atb = {
            (row.transport_class, p, y): v
            for (p, y), v in consumption[(row.region, row.transport_class)].items()
        }
        pairs = [
            truck_year(
                region_load,
                fuels.get(row.region, {}),
                atb,
                row.transport_class,
                row.powertrain,
                y,
                base_year,
                new=not existing,
            )
            for y in years
        ]
        efficiencies.append(
            float(np.mean([p[0] for p in pairs]) / np.mean([p[1] for p in pairs]))
        )
    return wanted.assign(efficiency=efficiencies).reset_index(drop=True)
