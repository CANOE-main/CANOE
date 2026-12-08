"""
Plug-in hybrid vehicles: energy per vehicle-km and the share of it that is
electricity, from the NREL ATB inputs (all classes) and the NRCan ratings (existing
light-duty vehicles).

A plug-in hybrid runs on electricity in its charge-depleting (CD) mode and on liquid
fuel in its charge-sustaining (CS) mode; the utility factor (UF) is the share of the
distance in CD mode. Per vehicle-km, the electricity is UF × the CD consumption, the
fuel (1 - UF) × the CS one (plus any fuel the CD mode burns, for NRCan ratings). The
energy of both adds at the HHV of the fuel and 3.6 MJ per kWh.
"""

import re

import numpy as np
import pandas as pd

from .technology_catalog import Powertrain, TransportClass

MILE = 1.609344
GALLON = 3.785411784  # litres
HHV = {"gasoline": 33.568202923012876, "diesel": 38.59941622386618}  # MJ per litre


def atb_phev_energy(
    inputs: pd.DataFrame,
    uf_ldv: pd.DataFrame,
    uf_mdhd: pd.DataFrame,
    trajectory: str,
) -> pd.DataFrame:
    """
    Fuel and electricity per vehicle-km (MJ, utility-weighted) of the ATB plug-in
    hybrids by class and year.

    - Light duty: the 35 and 50-mile extended-range archetypes, with the CS fuel
      economy (miles per gasoline gallon equivalent) and CD electricity (Wh per mile)
      of the ATB inputs; the UF is the ATB's at their range, linearly interpolated.
    - Medium and heavy duty: the diesel series plug-in hybrid. Its CS fuel economy
      (miles per diesel gallon equivalent) and CD electricity are combined over the
      three driving cycles, the weights being the share of each cycle: the fuel
      consumption (inverse economy) and the electricity are averaged. The UF is the
      ATB's of the class.

    params:
    - inputs: see `loaders.get_atb_phev`
    - uf_ldv, uf_mdhd: the ATB utility factors, by range and by class

    Returns columns `year`, `weight_category`, `vehicle_class`, `range_mi`, `uf`,
    `fuel_mj` and `electricity_mj`.

    Raises
    ------
    ValueError
        If a class has no utility factor, or the cycle contributions do not sum to 1.
    """
    rows = inputs.loc[inputs["trajectory"] == trajectory]
    ranges = uf_ldv.sort_values("range(mi)")
    results: list[tuple[int, str, str, float, float, float, float]] = []
    for row in rows.itertuples():
        if row.weight_category == "Light Duty":
            if "Extended Range" not in row.detail or row.range_mi not in (35.0, 50.0):
                continue
            uf = float(np.interp(row.range_mi, ranges["range(mi)"], ranges["phev_uf"]))
            economy, electricity, fuel = row.cs, row.cd, "gasoline"
        else:
            if row.detail != "Diesel Series Plug-in Hybrid Electric Vehicle":
                continue
            matched = uf_mdhd.loc[uf_mdhd["vehicle_class"] == row.vehicle_class, "phev_uf"]
            if matched.empty:
                raise ValueError(f"No ATB PHEV utility factor for {row.vehicle_class}")
            uf = float(matched.iloc[0])
            contribution = [row.arb_share, row.epa55_share, row.epa65_share]
            if abs(sum(contribution) - 1) > 1e-6:
                raise ValueError(f"ATB cycle contributions of {row.vehicle_class} do not sum to 1")
            economy = 1 / sum(
                w / cs for w, cs in zip(contribution, [row.arb_cs, row.epa55_cs, row.epa65_cs])
            )
            electricity = sum(
                w * cd for w, cd in zip(contribution, [row.arb_cd, row.epa55_cd, row.epa65_cd])
            )
            fuel = "diesel"
        results.append(
            (
                int(row.year),
                row.weight_category,
                row.vehicle_class,
                float(row.range_mi),
                uf,
                (1 - uf) / economy * HHV[fuel] * GALLON / MILE,
                uf * electricity * 0.0036 / MILE,
            )
        )
    return pd.DataFrame(
        results,
        columns=[
            "year",
            "weight_category",
            "vehicle_class",
            "range_mi",
            "uf",
            "fuel_mj",
            "electricity_mj",
        ],
    )


def ldv_phev_atb(
    energy: pd.DataFrame, weights: pd.DataFrame
) -> dict[tuple[str, Powertrain, int], tuple[float, float]]:
    """
    Total energy and electricity per vehicle-km (MJ) of the light-duty ATB plug-in
    hybrids by CEUD class, range technology (35 or 50 miles) and year, the mean of the
    ATB size classes weighted by the Ontario registered fleet (the `basis == "atb"`
    rows of `loaders.get_ldv_class_weights`).

    Raises
    ------
    ValueError
        If a size class lacks a plug-in hybrid some other one has.
    """
    light = energy.loc[energy["weight_category"] == "Light Duty"]
    technologies = {
        35.0: Powertrain.GasolinePlugInHybrid35,
        50.0: Powertrain.GasolinePlugInHybrid50,
    }
    result: dict[tuple[str, Powertrain, int], tuple[float, float]] = {}
    for ceud, group in weights.loc[weights["basis"] == "atb"].groupby("ceud_class"):
        stock = group.set_index("vehicle_class")["fit_active_stock"].astype(float)
        share = stock / stock.sum()
        mine = light.loc[light["vehicle_class"].isin(list(share.index))]
        for (range_mi, year), cell in mine.groupby(["range_mi", "year"]):
            if sorted(cell["vehicle_class"]) != sorted(share.index):
                raise ValueError(f"ATB PHEV {year}: {range_mi} mi lacks some {ceud} classes")
            weight = cell["vehicle_class"].map(share).to_numpy()
            result[(str(ceud), technologies[float(range_mi)], int(year))] = (
                float(np.sum(weight * (cell["fuel_mj"] + cell["electricity_mj"]))),
                float(np.sum(weight * cell["electricity_mj"])),
            )
    return result


def heavy_phev_atb(
    energy: pd.DataFrame, weights: dict[str, float]
) -> dict[int, tuple[float, float]]:
    """
    Total energy and electricity per vehicle-km (MJ) of the medium and heavy-duty ATB
    plug-in hybrid by year: the mean of the ATB classes of `weights` (summing to 1).

    Raises
    ------
    ValueError
        If a class has no plug-in hybrid in a year the others have.
    """
    heavy = energy.loc[
        (energy["weight_category"] != "Light Duty")
        & energy["vehicle_class"].isin(list(weights))
    ]
    result: dict[int, tuple[float, float]] = {}
    for year, cell in heavy.groupby("year"):
        if sorted(cell["vehicle_class"]) != sorted(weights):
            raise ValueError(f"ATB PHEV {year}: lacks some of {sorted(weights)}")
        weight = cell["vehicle_class"].map(weights).to_numpy()
        result[int(year)] = (
            float(np.sum(weight * (cell["fuel_mj"] + cell["electricity_mj"]))),
            float(np.sum(weight * cell["electricity_mj"])),
        )
    return result


def ldv_utility_factors(energy: pd.DataFrame) -> dict[Powertrain, float]:
    """The utility factor of each light-duty range technology (see
    `atb_phev_energy`)."""
    light = energy.loc[energy["weight_category"] == "Light Duty"]
    technologies = {
        35.0: Powertrain.GasolinePlugInHybrid35,
        50.0: Powertrain.GasolinePlugInHybrid50,
    }
    return {
        technologies[float(r)]: float(light.loc[light["range_mi"] == r, "uf"].iloc[0])
        for r in technologies
    }


def bus_phev_weights() -> dict[TransportClass, dict[str, float]]:
    """The ATB classes of each bus class and their weights: the school bus is the mean
    of the class 3 and class 7 school buses, the transit bus the class 8 transit bus
    (there is no intercity plug-in hybrid)."""
    return {
        TransportClass.SchoolBuses: {
            "Class 3 Medium School": 0.5,
            "Class 7 Medium School": 0.5,
        },
        TransportClass.TransitBuses: {"Class 8 Transit Heavy": 1.0},
    }


def bus_phev_consumption(energy: pd.DataFrame) -> pd.DataFrame:
    """
    Energy per vehicle-km (MJ) of the school and transit bus plug-in hybrid (diesel)
    by year, like `efficiencies.bus_atb_consumption`: the school bus is the mean of
    the ATB class 3 and class 7 school buses, the transit bus the class 8 transit bus.

    Returns columns `transport_class`, `powertrain`, `year` and `consumption`.
    """
    rows = [
        (transport_class, Powertrain.DieselPlugInHybrid, year, total)
        for transport_class, weights in bus_phev_weights().items()
        for year, (total, _) in heavy_phev_atb(energy, weights).items()
    ]
    return pd.DataFrame(
        rows, columns=["transport_class", "powertrain", "year", "consumption"]
    )


def electricity_share(by_year: dict[int, tuple[float, float]], years: list[int]) -> float:
    """
    Share of the energy of a plug-in hybrid that is electricity, over the horizon: the
    mean over `years` of the electricity over the total of each (a split that stays the
    same in every period, as the ATB's utility factors do).

    >>> electricity_share({2030: (4.0, 1.0), 2050: (2.0, 1.0)}, [2030, 2050])
    0.375

    Raises
    ------
    ValueError
        If a year has no value.
    """
    missing = [y for y in years if y not in by_year]
    if missing:
        raise ValueError(f"No plug-in hybrid energy in {missing}")
    return float(np.mean([by_year[y][1] / by_year[y][0] for y in years]))


def parse_charge_depleting(text: pd.Series) -> pd.DataFrame:
    """
    The electricity (kWh per 100 km) and any fuel (L per 100 km) of the charge-
    depleting mode in NRCan's "Combined Le/100 km" text: "2.5 (22.3 kWh/100 km)" is
    electricity only, "4.3 ([22.3 kWh + 1.2 L]/100 km)" electricity and fuel.

    >>> parse_charge_depleting(pd.Series(["2.5 (22.3 kWh/100 km)", "4.3 ([22.3 kWh + 1.2 L]/100 km)"])).values.tolist()
    [[22.3, 0.0], [22.3, 1.2]]

    Raises
    ------
    ValueError
        If a text has neither form.
    """
    pattern = (
        r"\s*[0-9.]+\s*\((?P<bracket>\[)?(?P<kwh>[0-9.]+)\s+kWh"
        + r"(?(bracket)\s*\+\s*(?P<litres>[0-9.]+)\s+L\])\s*/\s*100\s*km\)\s*"
    )
    parsed = text.astype(str).str.extract(pattern)
    bad = parsed["kwh"].isna()
    if bad.any():
        raise ValueError(
            f"Unsupported NRCan charge-depleting text: {text[bad].iloc[0]!r}"
        )
    return pd.DataFrame(
        {
            "kwh": parsed["kwh"].astype(float),
            "litres": parsed["litres"].fillna("0").astype(float),
        }
    )


def classify_phev_ratings(
    ratings: pd.DataFrame, utility_factor: dict[Powertrain, float]
) -> pd.DataFrame:
    """
    Range technology and energy per vehicle-km (MJ) of the NRCan plug-in hybrid
    ratings: UF × (electricity of the CD mode + its fuel) + (1 - UF) × the fuel of the
    CS mode, with the ATB utility factor of the range technology (under 35 miles of
    electric range the 35-mile one, else the 50-mile one).

    params:
    - ratings: see `loaders.get_nrcan_phev_ratings`
    - utility_factor: the ATB utility factor of each range technology

    Returns the rows with columns `year`, `make`, `model`, `vehicle_class`,
    `powertrain` and `mj`.

    >>> ratings = pd.DataFrame({
    ...     "year": [2022], "make": ["A"], "model": ["B"], "vehicle_class": ["Compact"],
    ...     "range": [80.0], "fuel": ["X"], "cs": [5.0], "cd": ["2.5 (20.0 kWh/100 km)"],
    ... })
    >>> uf = {Powertrain.GasolinePlugInHybrid35: 0.5, Powertrain.GasolinePlugInHybrid50: 0.5}
    >>> float(round(classify_phev_ratings(ratings, uf)["mj"].iloc[0], 4))
    1.1992

    Raises
    ------
    ValueError
        If a range technology has no utility factor.
    """
    from .ev_ranges import range_bucket

    rows = ratings.copy()
    rows["powertrain"] = [range_bucket("PHEV", km / MILE) for km in rows["range"]]
    missing = set(rows["powertrain"]) - set(utility_factor)
    if missing:
        raise ValueError(f"No ATB utility factor for {sorted(p.value for p in missing)}")
    uf = rows["powertrain"].map(utility_factor)
    cd = parse_charge_depleting(rows["cd"])
    hhv = rows["fuel"].map({"X": HHV["gasoline"], "Z": HHV["gasoline"]})
    if hhv.isna().any():
        raise ValueError("NRCan plug-in hybrid with a fuel other than gasoline")
    rows["mj"] = (
        uf * cd["kwh"] * 3.6 + (uf * cd["litres"] + (1 - uf) * rows["cs"]) * hhv
    ) / 100
    return rows[["year", "make", "model", "vehicle_class", "powertrain", "mj"]]
