"""
Efficiencies of the light-duty vehicle technologies (cars, passenger and freight
light trucks): the load per vehicle-km over the energy per vehicle-km.

- Existing vintages: the NRCan fuel consumption ratings of the model years they hold,
  summarised by size class and weighted by the Ontario registered fleet
  (`class_ratings`), and averaged over the vintage's years with the cohorts of the
  existing stock as weights.
- New vintages: the cohort-weighted rating of the latest existing vintage, indexed by
  the NREL ATB consumption of the vintage's year over the base year's.
- Powertrains without ratings (compressed natural gas, fuel cell) are the gasoline
  baseline times the ATB ratio.

Gasoline, diesel and hybrid-electric vehicles here; battery-electric and plug-in
hybrid ones come with their own cards.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from .efficiencies import atb_energy_per_km, vintage_years
from .technology_catalog import Powertrain, TransportClass

LDV_CLASSES = (
    TransportClass.Cars,
    TransportClass.PassengerLightTrucks,
    TransportClass.FreightLightTrucks,
)


def ceud_class(transport_class: TransportClass) -> str:
    """The class of the ratings and weights a light-duty class takes: "Car" or
    "Light Truck" (passenger and freight light trucks share them).

    >>> ceud_class(TransportClass.FreightLightTrucks)
    'Light Truck'
    """
    return "Car" if transport_class == TransportClass.Cars else "Light Truck"


def classify_ratings(ratings: pd.DataFrame, epa: pd.DataFrame) -> pd.DataFrame:
    """
    Powertrain and energy per vehicle-km (MJ, at the GREET HHV of the fuel) of the
    conventional ratings. Gasoline vehicles are hybrids if the model name says so
    ("Hybrid", "MHEV" or "eTorque") or if the EPA lists the same model year, make and
    model (compared without punctuation or case) only as hybrids. A gasoline vehicle
    that is neither named a hybrid nor listed by the EPA as a conventional or hybrid
    one is left out, since its propulsion is unknown. Ethanol, natural gas and
    special purpose vehicles are left out too.

    params:
    - ratings: see `loaders.get_nrcan_conventional_ratings`
    - epa: see `loaders.get_epa_propulsion`

    Returns the kept rows with columns `year`, `make`, `model`, `vehicle_class`,
    `powertrain` and `mj`.

    >>> ratings = pd.DataFrame({
    ...     "year": [2020] * 4, "make": ["A", "B", "C", "D"],
    ...     "model": ["Car", "Camry Hybrid", "Prius", "Mystery"],
    ...     "vehicle_class": ["Compact"] * 4, "fuel": ["X", "X", "X", "X"],
    ...     "consumption": [10.0, 5.0, 4.0, 8.0],
    ... })
    >>> epa = pd.DataFrame({
    ...     "year": [2020, 2020], "make": ["A", "c"], "model": ["Car", "PRIUS"],
    ...     "propulsion": ["", "Hybrid"],
    ... })
    >>> classify_ratings(ratings, epa)[["model", "powertrain"]].values.tolist()
    [['Car', <Powertrain.Gasoline: 'GSL'>], ['Camry Hybrid', <Powertrain.GasolineHybrid: 'GSL_HEV'>], ['Prius', <Powertrain.GasolineHybrid: 'GSL_HEV'>]]
    """
    gasoline_hhv, diesel_hhv = 33.568202923012876, 38.59941622386618  # MJ per litre

    def normalised(values: pd.Series) -> pd.Series:
        return values.fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)

    eligible = epa.loc[~epa["propulsion"].isin(["EV", "Plug-in Hybrid"])]
    labels = (
        eligible.assign(make=normalised(eligible["make"]), model=normalised(eligible["model"]))
        .groupby(["year", "make", "model"])["propulsion"]
        .agg(lambda values: frozenset(values))
    )
    rows = ratings.loc[
        ratings["fuel"].isin(["X", "Z", "D"])
        & (ratings["vehicle_class"] != "Special purpose vehicle")
    ].copy()
    keys = list(zip(rows["year"], normalised(rows["make"]), normalised(rows["model"])))
    listed = [labels.get(k, frozenset()) for k in keys]
    named = (
        rows["model"]
        .str.contains(r"(?i)\b(?:hybrid|MHEV|eTorque)\b", na=False)
        .to_numpy(dtype=bool)
    )
    hybrid = np.array([s == {"Hybrid"} for s in listed], dtype=bool)
    resolved = np.array([len(s) > 0 for s in listed], dtype=bool)
    gasoline = rows["fuel"].isin(["X", "Z"]).to_numpy(dtype=bool)
    keep = ~gasoline | named | resolved
    rows = rows.loc[keep]
    gasoline, named, hybrid = gasoline[keep], named[keep], hybrid[keep]
    rows["powertrain"] = [
        Powertrain.Diesel
        if not g
        else Powertrain.GasolineHybrid
        if n or h
        else Powertrain.Gasoline
        for g, n, h in zip(gasoline, named, hybrid)
    ]
    rows["mj"] = rows["consumption"] * np.where(gasoline, gasoline_hhv, diesel_hhv) / 100
    return rows[["year", "make", "model", "vehicle_class", "powertrain", "mj"]].reset_index(
        drop=True
    )


def class_ratings(
    classified: pd.DataFrame, weights: pd.DataFrame
) -> dict[tuple[str, Powertrain, int], float]:
    """
    Energy per vehicle-km (MJ) of the light-duty fleet by CEUD class ("Car" or "Light
    Truck"), powertrain and model year, from `classify_ratings`:

    1. The median of the trims of each model (make and model) in each size class and
       year, so that a model with many trims does not count more.
    2. The median of the models of each size class.
    3. The mean of the size classes weighted by the Ontario registered fleet, over the
       classes with a rating that year (the weights are renormalised). An unsplit
       "Sport utility vehicle" class (the ratings before 2011) takes the weight of the
       small and standard ones together.

    params:
    - weights: see `loaders.get_ldv_class_weights`, the `basis == "nrcan"` rows
    """
    models = classified.groupby(
        ["year", "powertrain", "vehicle_class", "make", "model"], as_index=False
    )["mj"].median()
    classes = models.groupby(["year", "powertrain", "vehicle_class"], as_index=False)[
        "mj"
    ].median()
    result: dict[tuple[str, Powertrain, int], float] = {}
    for ceud, group in weights.loc[weights["basis"] == "nrcan"].groupby("ceud_class"):
        stock = group.set_index("vehicle_class")["fit_active_stock"].astype(float)
        stock["Sport utility vehicle"] = stock.get(
            "Sport utility vehicle: Small", 0.0
        ) + stock.get("Sport utility vehicle: Standard", 0.0)
        for (year, powertrain), cell in classes.groupby(["year", "powertrain"]):
            if {"Sport utility vehicle", "Sport utility vehicle: Small"} <= set(
                cell["vehicle_class"]
            ):
                raise ValueError(
                    f"Unsplit and split SUV ratings together in {year}: needs review"
                )
            weight = cell["vehicle_class"].map(stock).fillna(0.0)
            if weight.sum() > 0:
                result[(str(ceud), powertrain, int(year))] = float(
                    np.average(cell["mj"], weights=weight)
                )
    return result


def ldv_atb_consumption(
    atb: pd.DataFrame, trajectory: str, weights: pd.DataFrame
) -> dict[tuple[str, Powertrain, int], float]:
    """
    Energy per vehicle-km (MJ) of the light-duty ATB powertrains by CEUD class and ATB
    year, the mean of the ATB size classes weighted by the Ontario registered fleet
    (the `basis == "atb"` rows of `loaders.get_ldv_class_weights`). The ATB gives miles
    per gasoline gallon equivalent; the conventional, hybrid and fuel cell powertrains
    take the HHV of a gallon of gasoline (GREET) per gallon equivalent, the
    battery-electric ones 33.7 kWh.

    Raises
    ------
    ValueError
        If a size class lacks a powertrain in a year the others have.
    """
    details = {
        "Gasoline ICE Vehicle (spark ignition)": Powertrain.Gasoline,
        "Diesel Conventional Compression Ignition Vehicle": Powertrain.Diesel,
        "Compressed Natural Gas Conventional Vehicle": Powertrain.CompressedNaturalGas,
        "Gasoline Power Split Hybrid Electric Vehicle": Powertrain.GasolineHybrid,
        "Hydrogen Fuel Cell Electric Vehicle": Powertrain.FuelCell400,
        "Battery Electric Vehicle (150-mile range)": Powertrain.BatteryElectric150,
        "Battery Electric Vehicle (200-mile range)": Powertrain.BatteryElectric200,
        "Battery Electric Vehicle (300-mile range)": Powertrain.BatteryElectric300,
        "Battery Electric Vehicle (400-mile range)": Powertrain.BatteryElectric400,
    }
    economy = atb.loc[
        (atb["trajectory"] == trajectory)
        & (atb["weight_category"] == "Light Duty")
        & (atb["metric"] == "Fuel Economy (mi/gge)")
        & atb["detail"].isin(list(details))
    ]
    result: dict[tuple[str, Powertrain, int], float] = {}
    for ceud, group in weights.loc[weights["basis"] == "atb"].groupby("ceud_class"):
        stock = group.set_index("vehicle_class")["fit_active_stock"].astype(float)
        share = stock / stock.sum()
        mine = economy.loc[economy["vehicle_class"].isin(list(share.index))]
        for (detail, year), cell in mine.groupby(["detail", "year"]):
            if sorted(cell["vehicle_class"]) != sorted(share.index):
                raise ValueError(f"ATB {trajectory} {year}: {detail} lacks some {ceud} classes")
            electric = "Battery Electric" in str(detail)
            result[(str(ceud), details[str(detail)], int(year))] = float(
                sum(
                    share[row.vehicle_class]
                    * atb_energy_per_km(row.value, electric, "gasoline")
                    for row in cell.itertuples()
                )
            )
    return result


def analogue(powertrain: Powertrain) -> Powertrain:
    """
    The powertrain whose ratings stand in when one has none (the previous module's
    chain): hybrids follow the 150-mile battery-electric vehicle, plug-in hybrids the
    hybrid, longer-range battery-electric vehicles the shorter ones; the rest, and the
    end of every chain, the gasoline incumbent.

    >>> analogue(Powertrain.BatteryElectric400).value
    'BEV300'
    >>> analogue(Powertrain.Gasoline).value
    'GSL'
    """
    P = Powertrain
    chain = {
        P.GasolineHybrid: P.BatteryElectric150,
        P.GasolinePlugInHybrid35: P.GasolineHybrid,
        P.GasolinePlugInHybrid50: P.GasolineHybrid,
        P.BatteryElectric200: P.BatteryElectric150,
        P.BatteryElectric300: P.BatteryElectric150,
        P.BatteryElectric400: P.BatteryElectric300,
    }
    return chain.get(powertrain, P.Gasoline)


def analogues(powertrain: Powertrain) -> list[Powertrain]:
    """The powertrain, its analogue, theirs... down to gasoline.

    >>> [p.value for p in analogues(Powertrain.GasolinePlugInHybrid35)]
    ['GSL_PHEV35', 'GSL_HEV', 'BEV150', 'GSL']
    """
    chain = [powertrain]
    while chain[-1] != Powertrain.Gasoline:
        chain.append(analogue(chain[-1]))
    return chain


def rating_ratio(
    ratings: dict[tuple[str, Powertrain, int], float],
    ceud: str,
    powertrain: Powertrain,
    year: int,
    reference_year: int,
) -> float | None:
    """The rating of `powertrain` in `year` over that of `reference_year`, or the
    same ratio of the first of its analogues (see `analogues`) that has both; None if
    none does."""
    for candidate in analogues(powertrain):
        a = ratings.get((ceud, candidate, year))
        b = ratings.get((ceud, candidate, reference_year))
        if a is not None and b is not None:
            return a / b
    return None


def baseline(
    ratings: dict[tuple[str, Powertrain, int], float],
    atb: dict[tuple[str, Powertrain, int], float],
    ceud: str,
    powertrain: Powertrain,
    base_year: int,
) -> float:
    """
    Energy per vehicle-km (MJ) of `powertrain` in `base_year`:

    - its rating that year;
    - else its latest rating times the ratio of its analogue's rating that year over
      the analogue's in the latest year;
    - else its analogue's baseline times the ATB ratio of the powertrain over the
      analogue's in `base_year` (compressed natural gas, fuel cell).

    Raises
    ------
    ValueError
        If none of them can be computed.
    """
    own = ratings.get((ceud, powertrain, base_year))
    if own is not None:
        return own
    years = [y for (c, p, y) in ratings if c == ceud and p == powertrain and y < base_year]
    if years:
        latest = max(years)
        ratio = rating_ratio(ratings, ceud, powertrain, base_year, latest)
        if ratio is not None:
            return ratings[(ceud, powertrain, latest)] * ratio
    other = analogue(powertrain)
    if other == powertrain:
        raise ValueError(f"No {ceud} {powertrain.value} rating up to {base_year}")
    try:
        return (
            baseline(ratings, atb, ceud, other, base_year)
            * atb[(ceud, powertrain, base_year)]
            / atb[(ceud, other, base_year)]
        )
    except KeyError as error:
        raise ValueError(f"No ATB for {ceud} {powertrain.value}: {error}") from error


def atb_at(
    atb: dict[tuple[str, Powertrain, int], float],
    ceud: str,
    powertrain: Powertrain,
    year: int,
) -> float:
    """The ATB consumption in `year`, linearly interpolated between ATB years.

    >>> atb = {("Car", Powertrain.Gasoline, 2025): 2.0, ("Car", Powertrain.Gasoline, 2030): 1.0}
    >>> atb_at(atb, "Car", Powertrain.Gasoline, 2028)
    1.4

    Raises
    ------
    ValueError
        If `year` is outside the ATB years.
    """
    points = sorted(
        (y, v) for (c, p, y), v in atb.items() if c == ceud and p == powertrain
    )
    if not points or not points[0][0] <= year <= points[-1][0]:
        raise ValueError(f"No ATB consumption for {ceud} {powertrain.value} in {year}")
    return float(np.interp(year, [y for y, _ in points], [v for _, v in points]))


def cohort_weights(
    cohorts: pd.DataFrame, shares: pd.DataFrame
) -> dict[tuple, float]:
    """
    Vehicles of each yearly cohort still in the stock of the first period, by region,
    class, year and powertrain: the survivors (`stocks.sales_cohorts`) times the
    powertrain's share of the cohort (`stocks.road_fuel_shares`). A powertrain with no
    share anywhere (compressed natural gas, fuel cell) takes the survivors of the
    cohort, as a stand-in for its own.
    """
    survivors = {
        (r.region, r.transport_class, r.year): r.survivors for r in cohorts.itertuples()
    }
    share = {
        (r.region, r.transport_class, r.year, r.powertrain): r.share
        for r in shares.itertuples()
    }
    known = {(r, c, p) for r, c, _, p in share}
    weights: dict[tuple, float] = {}
    for (region, transport_class, year), alive in survivors.items():
        for powertrain in Powertrain:
            if (region, transport_class, powertrain) in known:
                weights[(region, transport_class, year, powertrain)] = alive * share.get(
                    (region, transport_class, year, powertrain), 0.0
                )
            else:
                weights[(region, transport_class, year, powertrain)] = alive
    return weights


def aggregate(powertrain: Powertrain) -> Powertrain:
    """The existing powertrain (all ranges) whose stock a range variant is part of,
    which weights its years; any other powertrain is its own.

    >>> aggregate(Powertrain.BatteryElectric300).value
    'BEV'
    """
    family = powertrain.range_family()
    return family if family is not None else powertrain


def existing_means(
    ratings: dict[tuple[str, Powertrain, int], float],
    atb: dict[tuple[str, Powertrain, int], float],
    ceud: str,
    powertrain: Powertrain,
    years: list[int],
    base_year: int,
    region_load: dict[tuple[TransportClass, int], float],
    transport_class: TransportClass,
    weight: Callable[[int], float],
) -> tuple[float, float]:
    """
    Mean load and mean energy per vehicle-km (MJ) of an existing vintage of
    `powertrain` over its `years`, weighted by `weight(year)` (equally if none has
    any). Years after `base_year` take its rating and load. A year without rating is
    left out (its weight renormalised); a vintage with no rated year takes the
    powertrain's `baseline` times the ratio of its analogue's rating that year over the
    base year's.

    Raises
    ------
    ValueError
        If no year has a value.
    """
    used_years = {y: min(y, base_year) for y in years}
    rated = any((ceud, powertrain, k) in ratings for k in used_years.values())
    base = baseline(ratings, atb, ceud, powertrain, base_year)
    energy: dict[int, float] = {}
    for y, k in used_years.items():
        if (ceud, powertrain, k) in ratings:
            energy[y] = ratings[(ceud, powertrain, k)]
        elif not rated:
            ratio = rating_ratio(ratings, ceud, powertrain, k, base_year)
            if ratio is not None:
                energy[y] = base * ratio
    if not energy:
        raise ValueError(f"{transport_class.value} {powertrain.value}: no rated year")
    used = list(energy)
    w = [weight(y) for y in used]
    if sum(w) <= 0:
        w = [1.0] * len(used)
    return (
        float(
            np.average(
                [region_load[(transport_class, used_years[y])] for y in used], weights=w
            )
        ),
        float(np.average([energy[y] for y in used], weights=w)),
    )


def new_means(
    ratings: dict[tuple[str, Powertrain, int], float],
    atb: dict[tuple[str, Powertrain, int], float],
    ceud: str,
    powertrain: Powertrain,
    year: int,
    base_year: int,
    region_load: dict[tuple[TransportClass, int], float],
    transport_class: TransportClass,
    anchor_years: list[int],
    weight: Callable[[int], float],
) -> tuple[float, float]:
    """
    Load and energy per vehicle-km (MJ) of a new vehicle of `powertrain` in `year`:
    the anchor's rating (the powertrain's own, except for battery-electric ranges,
    which take the 300-mile one's) averaged over the `anchor_years` that have it,
    weighted by `weight(year)`, or the `baseline` if none has; times the ATB
    consumption of `powertrain` in `year` over that of the anchor in `base_year`
    (linearly interpolated, `atb_at`). The load is `base_year`'s.
    """
    anchor = (
        Powertrain.BatteryElectric300
        if powertrain.range_family() == Powertrain.BatteryElectric
        else powertrain
    )
    rated = [y for y in anchor_years if y <= base_year and (ceud, anchor, y) in ratings]
    if rated:
        w = [weight(y) for y in rated]
        value = float(
            np.average(
                [ratings[(ceud, anchor, y)] for y in rated],
                weights=w if sum(w) > 0 else None,
            )
        )
    else:
        value = baseline(ratings, atb, ceud, anchor, base_year)
    return (
        region_load[(transport_class, base_year)],
        value * atb_at(atb, ceud, powertrain, year) / atb_at(atb, ceud, anchor, base_year),
    )


def ldv_efficiencies(
    keys: pd.DataFrame,
    load: pd.DataFrame,
    ratings: dict[tuple[str, Powertrain, int], float],
    atb: dict[tuple[str, Powertrain, int], float],
    weights: dict[tuple, float],
    range_shares: dict[tuple[str, str], dict[Powertrain, float]],
    existing_periods: list[int],
    reference_year: int,
    base_year: int,
    projection_years: dict[int, int],
) -> pd.DataFrame:
    """
    Efficiency of the light-duty gasoline, diesel, hybrid, plug-in hybrid, natural gas,
    fuel cell and battery-electric technologies: the mean load over the mean energy per
    vehicle-km, weighted by the cohorts of the existing stock (`cohort_weights`).

    - Existing vintage (`existing_means`): the ratings (`class_ratings`) and load of the
      years it holds, those after `base_year` taking its values. The existing
      battery-electric and plug-in hybrid stocks, of all ranges, are the mean over the
      ranges weighted by the share of each in the US sales (`range_shares`).
    - New vintage (`new_means`): the cohort-weighted rating of the latest existing
      vintage's years, times the ATB consumption of the vintage's projection year
      over `base_year`'s, with the load of `base_year`. Every battery-electric range
      is anchored on the 300-mile one's ratings, the plug-in hybrid ones on their own.
      The archetypes (`BEV_REP`, `GSL_PHEV_REP`) have the sales-weighted harmonic
      efficiency of the ranges: the average energy per service.

    Other classes are left out.

    params:
    - keys: columns `region`, `transport_class`, `powertrain` and `vintage`
    - load: see `efficiencies.road_load_factors`
    - ratings, atb: see `class_ratings`, `ldv_atb_consumption` (the latter with the
      plug-in hybrids' totals of `phev.ldv_phev_atb` added)
    - range_shares: the shares of the ranges by market ("Car" or "Light Truck") and
      family ("BEV" or "PHEV"), see `ev_ranges.omega_range_shares`

    Returns the kept rows of `keys` with an `efficiency` column.

    Raises
    ------
    ValueError
        If a technology lacks a value, or a vintage holds no year with data.
    """
    P = Powertrain
    served = {
        P.Gasoline,
        P.Diesel,
        P.GasolineHybrid,
        P.CompressedNaturalGas,
        P.FuelCell400,
        P.BatteryElectric,
        P.BatteryElectric150,
        P.BatteryElectric200,
        P.BatteryElectric300,
        P.BatteryElectric400,
        P.BatteryElectricArchetype,
        P.GasolinePlugInHybrid,
        P.GasolinePlugInHybrid35,
        P.GasolinePlugInHybrid50,
        P.GasolinePlugInHybridArchetype,
    }
    aggregates = {P.BatteryElectric: "BEV", P.GasolinePlugInHybrid: "PHEV"}
    archetypes = {
        P.BatteryElectricArchetype: "BEV",
        P.GasolinePlugInHybridArchetype: "PHEV",
    }
    wanted = keys.loc[
        [
            c in LDV_CLASSES and p in served
            for c, p in zip(keys["transport_class"], keys["powertrain"])
        ]
    ]
    loads = {
        region: {(r.transport_class, r.year): r.load for r in rows.itertuples()}
        for region, rows in load.groupby("region")
    }
    latest = max(existing_periods)
    efficiencies: list[float] = []
    for row in wanted.itertuples():
        region_load = loads.get(row.region, {})
        c, p, ceud = row.transport_class, row.powertrain, ceud_class(row.transport_class)
        first_year = min((y for k, y in region_load if k == c), default=0)
        years, existing = vintage_years(
            row.vintage, existing_periods, first_year, reference_year, projection_years
        )
        if not years or first_year == 0:
            raise ValueError(
                f"{c.value} vintage {row.vintage} in {row.region.short()} holds no year with data"
            )

        market = ceud_class(c)
        anchor_years = vintage_years(
            latest, existing_periods, first_year, reference_year, projection_years
        )[0]
        weight_of = {
            q: (lambda y, q=q: weights.get((row.region, c, y, aggregate(q)), 0.0))
            for q in Powertrain
        }
        if existing and p in aggregates:
            # All ranges of the existing stock: the ranges' means, weighted by the
            # sales of each range
            shares = range_shares[(market, aggregates[p])]
            parts = {
                q: existing_means(
                    ratings, atb, ceud, q, years, base_year, region_load, c, weight_of[p]
                )
                for q, s in shares.items()
                if s > 0
            }
            mean_load = sum(shares[q] * m[0] for q, m in parts.items())
            mean_energy = sum(shares[q] * m[1] for q, m in parts.items())
            efficiencies.append(mean_load / mean_energy)
        elif existing:
            mean_load, mean_energy = existing_means(
                ratings, atb, ceud, p, years, base_year, region_load, c, weight_of[p]
            )
            efficiencies.append(mean_load / mean_energy)
        elif p in archetypes:
            # One technology for all ranges: the sales-weighted harmonic efficiency
            # (the energy per service of the ranges, averaged)
            shares = range_shares[(market, archetypes[p])]
            energy_per_service = 0.0
            for q, share in shares.items():
                if share == 0:
                    continue
                mean_load, mean_energy = new_means(
                    ratings, atb, ceud, q, years[0], base_year, region_load, c,
                    anchor_years, weight_of[q],
                )
                energy_per_service += share * mean_energy / mean_load
            efficiencies.append(1 / energy_per_service)
        else:
            mean_load, mean_energy = new_means(
                ratings, atb, ceud, p, years[0], base_year, region_load, c,
                anchor_years, weight_of[p],
            )
            efficiencies.append(mean_load / mean_energy)
    return wanted.assign(efficiency=efficiencies).reset_index(drop=True)


def ldv_efficiency_notes(ceud_year: int) -> str:
    """Note of the light-duty efficiency rows."""
    return (
        f"Light-duty gasoline, diesel, hybrid, plug-in hybrid, natural gas, fuel cell "
        + f"and battery-electric: load factor "
        + f"({ceud_year} NRCan CEUD activity per vehicle-km) over the NRCan fuel "
        + "consumption ratings (median of the models of each size class, weighted by "
        + "Ontario's MTO registered fleet) of the model years each vintage holds; new "
        + "vintages indexed to the NREL ATB 2024; natural gas and fuel cell from the "
        + "gasoline baseline times the ATB ratio"
    )
