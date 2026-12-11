"""
Existing stocks of vehicles and chargers.

The road classes with sales data (cars, light trucks, medium and heavy trucks) are
rebuilt from their yearly sales: each year's sales, minus what has retired since
(the class's survival curve), scaled so the survivors add up to the CEUD stock, and
split by powertrain with StatCan registrations. The years are grouped into the
configured existing vintages (`existing_vintage`).
"""

from bisect import bisect_left

import pandas as pd

from canoe.common import CANOEProvince

from .demand import extend_beyond_observed
from .technology_catalog import Powertrain, TransportClass


def existing_stock_notes(ceud_year: int) -> str:
    """Note of the existing capacity rows of the vehicles."""
    return (
        f"NRCan CEUD {ceud_year} stock. Cars, light, medium and heavy trucks: yearly "
        + "sales times the survival curve, scaled to the stock, split by powertrain "
        + "with StatCan new registrations (light-duty) and vehicle registrations "
        + "(medium trucks), heavy trucks diesel; motorcycles and buses: MTO Report 5 "
        + "age shares (Ontario), buses split by fuel with CEUD energy; air, rail and "
        + "marine: yearly service (CEUD energy over intensity) in linear-retirement "
        + "cohorts. Grouped into the existing vintages"
    )


def without_negligible_capacity(
    capacity: pd.DataFrame, tolerance: float
) -> pd.DataFrame:
    """
    `capacity` without the rows below `tolerance` (option
    `existing_capacity_tolerance`): a few vehicles of a vintage (e.g. a handful of
    20-year-old hydrogen cars) add technologies and rows to the model without
    changing it.

    params:
    - capacity: column `capacity` (thousand vehicles, billion passenger-km or
      tonne-km per year, GW), any others kept

    >>> capacity = pd.DataFrame({"vintage": [2015, 2020], "capacity": [0.0004, 2.0]})
    >>> without_negligible_capacity(capacity, 0.001)["vintage"].tolist()
    [2020]
    """
    return capacity.loc[capacity["capacity"] >= tolerance].reset_index(drop=True)


def existing_vintage(year: int, existing_periods: list[int]) -> int:
    """
    The existing vintage a vehicle built in `year` belongs to: the existing period
    just before it, so a vintage v holds the years after it up to the next one
    ((v, next]); years up to the first period go to the first. This is the previous
    module's convention (vintage 2020 held 2021-2025 with 5-year periods): data of a
    model period p is read at its end, p + 5.

    >>> periods = [2010, 2015, 2020, 2022, 2024]
    >>> [existing_vintage(y, periods) for y in (2005, 2015, 2016, 2021, 2023, 2025)]
    [2010, 2010, 2015, 2020, 2022, 2024]
    """
    return existing_periods[max(0, bisect_left(existing_periods, year) - 1)]


def sales_classes() -> tuple[TransportClass, ...]:
    """The road classes whose existing stock is rebuilt from sales (CEUD tables 21
    and 37 have their sales)."""
    return (
        TransportClass.Cars,
        TransportClass.PassengerLightTrucks,
        TransportClass.FreightLightTrucks,
        TransportClass.MediumTrucks,
        TransportClass.HeavyTrucks,
    )


def fleet_series(
    fleet: pd.DataFrame,
    region: CANOEProvince,
    transport_class: TransportClass,
    series: str,
    last_year: int,
    extrapolate: bool,
) -> pd.Series:
    """
    One series of `fleet` (see `loaders.ceud_road_fleet`) by year, extended to
    `last_year` past the last observed one (`demand.extend_beyond_observed`, option
    `beyond_observed_years`).

    Raises
    ------
    ValueError
        If the series is missing.
    """
    rows = fleet.loc[
        (fleet["region"] == region)
        & (fleet["transport_class"] == transport_class)
        & (fleet["series"] == series)
    ]
    if rows.empty:
        raise ValueError(
            f"No CEUD {series} of {transport_class.value} in {region.short()}"
        )
    return extend_beyond_observed(
        rows.set_index("year")["value"], last_year, extrapolate
    )


def survival_at(curve: pd.Series, age: int) -> float:
    """Share of a cohort alive at `age` on `curve` (by age, ending at 0); 1 before
    age 0 (not yet sold), 0 past its end."""
    if age <= 0:
        return 1.0
    return float(curve.get(age, 0.0))


def sales_cohorts(
    fleet: pd.DataFrame,
    curves: dict[TransportClass, pd.Series],
    provinces: list[CANOEProvince],
    first_year: int,
    reference_year: int,
    extrapolate: bool,
) -> pd.DataFrame:
    """
    The yearly cohorts of each class of `sales_classes` in each province, from
    `first_year` to `reference_year` (the first model period): every year's sales,
    scaled by one factor per province and class so that the cohorts still alive in
    `reference_year` (sales × survival at their age) add up to the CEUD stock of that
    year. The factor corrects the sales for what CEUD's stock and sales disagree on
    (imports, exports, scrappage the curve misses). Sales and stock past the last
    CEUD year are extended (`fleet_series`); cohorts before `first_year` are not
    rebuilt, so the stock is carried by the later ones.

    params:
    - fleet: see `loaders.ceud_road_fleet`
    - curves: survival curve of each class, with its tail (see
      `survival.survival_with_tail`)

    Returns columns `region`, `transport_class`, `year`, `acquisitions` (calibrated
    sales, thousand vehicles) and `survivors` (the part alive in `reference_year`).

    Raises
    ------
    ValueError
        If no cohort of a province and class would be alive in `reference_year`.
    """
    rows: list[tuple[CANOEProvince, TransportClass, int, float, float]] = []
    years = list(range(first_year, reference_year + 1))
    for region in provinces:
        for transport_class in sales_classes():
            sales = fleet_series(
                fleet, region, transport_class, "sales", reference_year, extrapolate
            )
            stock = fleet_series(
                fleet, region, transport_class, "stock", reference_year, extrapolate
            )[reference_year]
            curve = curves[transport_class]
            alive = [
                float(sales[y]) * survival_at(curve, reference_year - y) for y in years
            ]
            if sum(alive) <= 0:
                raise ValueError(
                    f"No {transport_class.value} sold since {first_year} alive in "
                    + f"{reference_year} in {region.short()}"
                )
            factor = float(stock) / sum(alive)
            rows.extend(
                (region, transport_class, y, float(sales[y]) * factor, a * factor)
                for y, a in zip(years, alive)
            )
    return pd.DataFrame(
        rows,
        columns=["region", "transport_class", "year", "acquisitions", "survivors"],
    )


def registration_powertrains() -> dict[str, Powertrain]:
    """StatCan fuel types of the registration tables -> existing powertrain. "Other
    fuel types" has none and is left out (the others are renormalised)."""
    return {
        "Gasoline": Powertrain.Gasoline,
        "Diesel": Powertrain.Diesel,
        "Battery electric": Powertrain.BatteryElectric,
        "Hybrid electric": Powertrain.GasolineHybrid,
        "Plug-in hybrid electric": Powertrain.GasolinePlugInHybrid,
    }


def shares_of_year(
    counts: pd.DataFrame, year: int, fuels: list[str]
) -> dict[str, float]:
    """
    Fuel shares of the cohort of `year` from registration `counts` (columns `year`,
    `fuel_type`, `count`, one source region and vehicle group): the latest year with
    data (not suppressed) at or before it, else the first one; a year before the
    table starts only takes gasoline and diesel (electric drivetrains were
    negligible). Counts are summed over the rows of a year and fuel; fuels outside
    `fuels` and NaN counts are left out, the rest normalised to 1.
    """
    table_start = int(counts["year"].min())
    observed = counts.loc[counts["fuel_type"].isin(fuels) & counts["count"].notna()]
    data_years = sorted(observed["year"].unique())
    if not data_years:
        raise ValueError(f"All registrations of {fuels} suppressed")
    earlier = [y for y in data_years if y <= year]
    source_year = earlier[-1] if earlier else data_years[0]
    eligible = fuels if year >= table_start else ["Gasoline", "Diesel"]
    rows = counts.loc[
        (counts["year"] == source_year) & counts["fuel_type"].isin(eligible)
    ]
    totals = rows.groupby("fuel_type")["count"].sum(min_count=1).dropna()
    if totals.sum() <= 0:
        raise ValueError(f"No registrations of {eligible} in {source_year}")
    return (totals / totals.sum()).to_dict()


def road_fuel_shares(
    new_registrations: pd.DataFrame,
    registrations: pd.DataFrame,
    years: list[int],
    provinces: list[CANOEProvince],
    proxies: dict[CANOEProvince, CANOEProvince | None],
) -> pd.DataFrame:
    """
    Powertrain shares of each yearly cohort of the sales classes:

    - Cars, passenger and freight light trucks: StatCan new registrations
      (`loaders.get_new_registrations`) of the year, passenger cars for cars and
      pickups, multi-purpose vehicles and vans for both light trucks (StatCan
      doesn't separate passenger and freight use). Provinces in `proxies` take
      another region's shares (None: Canada's), for suppressed data (option
      `[proxies] fuel_shares`).
    - Medium trucks: the registered stock of vehicles of 4,536 to 11,793 kg
      (StatCan 23-10-0308-01, classes 3 to 6) by fuel, gasoline, diesel and battery
      electric, in every cohort (the stock mix of a year stands for that year's
      sales). A suppressed value is an error, never a 0.
    - Heavy trucks: all diesel.

    Cohorts before a table's first year take its first year's gasoline and diesel
    only (see `shares_of_year`).

    Returns columns `region`, `transport_class`, `year`, `powertrain` and `share`.

    Raises
    ------
    ValueError
        If a province has no registrations, or a medium-truck count is suppressed.
    """
    C = TransportClass
    powertrains = registration_powertrains()
    groups = {
        C.Cars: ["Passenger cars"],
        C.PassengerLightTrucks: ["Pickup trucks", "Multi-purpose vehicles", "Vans"],
        C.FreightLightTrucks: ["Pickup trucks", "Multi-purpose vehicles", "Vans"],
    }
    medium = "Total, vehicles weighing 4,536 to 11,793 kilograms"
    medium_fuels = ["Gasoline", "Diesel", "Battery electric"]
    rows: list[tuple[CANOEProvince, TransportClass, int, Powertrain, float]] = []
    for region in provinces:
        source = proxies.get(region, region)
        for transport_class, types in groups.items():
            counts = new_registrations.loc[
                new_registrations["region"].isin([source])
                if source is not None
                else new_registrations["region"].isna()
            ]
            counts = counts.loc[counts["vehicle_type"].isin(types)]
            if counts.empty:
                raise ValueError(f"No new registrations for {region.short()}")
            for year in years:
                shares = shares_of_year(counts, year, list(powertrains))
                rows.extend(
                    (region, transport_class, year, powertrains[f], s)
                    for f, s in shares.items()
                )
        trucks = registrations.loc[
            registrations["region"].isin([region])
            & (registrations["vehicle_type"] == medium)
            & registrations["fuel_type"].isin(medium_fuels)
        ]
        suppressed = trucks.loc[trucks["count"].isna()]
        if trucks.empty or not suppressed.empty:
            raise ValueError(
                f"Medium-truck registrations of {region.short()} missing or suppressed "
                + f"in {sorted(suppressed['year'].unique())}"
            )
        for year in years:
            shares = shares_of_year(trucks, year, medium_fuels)
            rows.extend(
                (region, C.MediumTrucks, year, powertrains[f], s)
                for f, s in shares.items()
            )
            rows.append((region, C.HeavyTrucks, year, Powertrain.Diesel, 1.0))
    return pd.DataFrame(
        rows, columns=["region", "transport_class", "year", "powertrain", "share"]
    )


def existing_road_stock(
    cohorts: pd.DataFrame,
    shares: pd.DataFrame,
    curves: dict[TransportClass, pd.Series],
    lifetime: pd.DataFrame,
    existing_periods: list[int],
    reference_year: int,
    with_curves: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Existing capacity of the sales classes by powertrain and vintage, and the
    survival curve of each existing vintage (option `[lifetimes] survival_curves`):

    - With curves: the capacity of a vintage is what was installed (calibrated
      sales of its years, by powertrain), and its curve is the share of it alive at
      each age, every year of sales on the class's curve. Temoa retires the vintage
      along it, so the stock alive in `reference_year` is the CEUD stock. Shares
      below Temoa's 1e-4 end the curve; vintages with nothing alive in
      `reference_year` are left out.
    - Without curves: the capacity is the stock alive in `reference_year`, and the
      vintage retires at once at its lifetime. Cohorts that lifetime would retire
      before `reference_year` (by their year or their vintage's) are left out and
      their stock spread over the other cohorts of the technology, so its total stays
      the CEUD stock.

    params:
    - cohorts: see `sales_cohorts`
    - shares: see `road_fuel_shares`
    - lifetime: the `lifetime` frame of `VehicleParameters` (without curves)

    Returns the existing capacity (columns `region`, `transport_class`,
    `powertrain`, `vintage`, `capacity`, thousand vehicles) and the survival curves
    (columns `region`, `transport_class`, `powertrain`, `vintage`, `age`,
    `fraction`; empty without curves).
    """
    keys = ["region", "transport_class", "powertrain"]
    split = cohorts.merge(shares, on=["region", "transport_class", "year"])
    split = split.assign(
        acquisitions=split["acquisitions"] * split["share"],
        survivors=split["survivors"] * split["share"],
        vintage=[existing_vintage(y, existing_periods) for y in split["year"]],
    )
    curve_columns = [*keys, "vintage", "age", "fraction"]
    if not with_curves:
        lifetimes = split.merge(lifetime, on=keys)
        eligible = (lifetimes["year"] + lifetimes["lifetime"] > reference_year) & (
            lifetimes["vintage"] + lifetimes["lifetime"] > reference_year
        )
        total = lifetimes.groupby(keys)["survivors"].transform("sum")
        kept_total = (
            lifetimes["survivors"]
            .where(eligible, 0.0)
            .groupby([lifetimes[k] for k in keys])
            .transform("sum")
        )
        capacity = lifetimes.loc[eligible].assign(
            capacity=(lifetimes["survivors"] * total / kept_total)[eligible]
        )
        stock = capacity.groupby([*keys, "vintage"], as_index=False)["capacity"].sum()
        return stock, pd.DataFrame(columns=curve_columns)

    capacity_rows: list[tuple] = []
    curve_rows: list[tuple] = []
    temoa_zero = 1e-4
    for (region, transport_class, powertrain, vintage), group in split.groupby(
        [*keys, "vintage"]
    ):
        basis = float(group["acquisitions"].sum())
        if basis <= 0:
            continue
        curve = curves[transport_class]
        fractions: list[float] = []
        for age in range(int(curve.index.max()) + reference_year - int(vintage) + 1):
            alive = sum(
                a * survival_at(curve, int(vintage) + age - int(y))
                for a, y in zip(group["acquisitions"], group["year"])
            )
            # At most 1 (exactly 1 at age 0, when no vehicle of the vintage has
            # retired yet), whatever the floating-point sum gives
            fraction = 1.0 if age == 0 else min(1.0, alive / basis)
            if fraction < temoa_zero:
                fractions.append(0.0)
                break
            fractions.append(fraction)
        else:
            fractions.append(0.0)
        if len(fractions) - 1 <= reference_year - int(vintage):
            continue  # nothing left when the model starts
        capacity_rows.append((region, transport_class, powertrain, vintage, basis))
        curve_rows.extend(
            (region, transport_class, powertrain, vintage, age, f)
            for age, f in enumerate(fractions)
        )
    return (
        pd.DataFrame(capacity_rows, columns=[*keys, "vintage", "capacity"]),
        pd.DataFrame(curve_rows, columns=curve_columns),
    )


def mto_age_shares(
    model_years: pd.DataFrame,
    mto_class: str,
    report_year: int,
    reference_year: int,
    max_age: int = 35,
) -> pd.Series:
    """
    Share of the Ontario vehicles of an MTO class by the year they were built,
    shifted to `reference_year`: a vehicle of age a in the report is taken as built
    in `reference_year - a`. Model years after the report's year (next year's
    models sold early) and ages above `max_age` (collector vehicles) are left out.
    The same shares stand for every province (option `[proxies] vehicle_ages`).

    params:
    - model_years: see `loaders.get_mto_model_years`

    Returns the share by cohort year, adding up to 1.
    """
    rows = model_years.loc[model_years["vehicle_class"] == mto_class]
    age = report_year - rows["model_year"]
    rows = rows.loc[(age >= 0) & (age <= max_age)]
    counts = rows.groupby(reference_year - (report_year - rows["model_year"]))[
        "count"
    ].sum()
    if counts.sum() <= 0:
        raise ValueError(f"No MTO registrations of {mto_class}")
    return counts / counts.sum()


def keep_alive(
    cohorts: pd.DataFrame, keys: list[str], reference_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The cohorts of a fixed-lifetime class still alive in `reference_year`, by their
    year and by their vintage (Temoa retires a vintage at vintage + lifetime): the
    others are left out and their capacity spread over the alive cohorts of the same
    `keys`, in proportion, so each total is kept.

    params:
    - cohorts: columns `keys`, `year`, `vintage`, `lifetime` and `capacity`

    Returns the alive cohorts (same columns) and the totals of the `keys` with no
    cohort alive (columns `keys` and `capacity`), for the caller to place.
    """
    alive = (cohorts["year"] + cohorts["lifetime"] > reference_year) & (
        cohorts["vintage"] + cohorts["lifetime"] > reference_year
    )
    group = [cohorts[k] for k in keys]
    total = cohorts.groupby(group)["capacity"].transform("sum")
    kept_total = cohorts["capacity"].where(alive, 0.0).groupby(group).transform("sum")
    orphans = cohorts.loc[(kept_total == 0) & (total > 0)]
    kept = cohorts.loc[alive & (kept_total > 0)]
    kept = kept.assign(capacity=(cohorts["capacity"] * total / kept_total)[kept.index])
    return (
        kept.reset_index(drop=True),
        orphans.groupby(keys, as_index=False)["capacity"].sum(),
    )


def motorcycle_stock(
    fleet: pd.DataFrame,
    age_shares: pd.Series,
    lifetime: pd.DataFrame,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    first_year: int,
    reference_year: int,
    extrapolate: bool,
) -> pd.DataFrame:
    """
    Existing motorcycles (all gasoline) by vintage: the CEUD stock of
    `reference_year` (`fleet_series`) spread over the years built by `age_shares`
    (Ontario's, `mto_age_shares`). Years before `first_year` (the first CEUD year)
    are left out and the shares renormalised; cohorts the lifetime retires before
    `reference_year` are dropped and their stock spread (`keep_alive`).

    Returns columns `region`, `transport_class`, `powertrain`, `vintage` and
    `capacity` (thousand vehicles).

    Raises
    ------
    ValueError
        If no cohort is alive in `reference_year`.
    """
    shares = age_shares.loc[age_shares.index >= first_year]
    shares = shares / shares.sum()
    keys = ["region", "transport_class", "powertrain"]
    life = {
        (row.region, row.transport_class, row.powertrain): row.lifetime
        for row in lifetime.itertuples()
    }
    C, P = TransportClass.Motorcycles, Powertrain.Gasoline
    cohorts = pd.DataFrame(
        [
            (
                region,
                C,
                P,
                int(year),
                existing_vintage(int(year), existing_periods),
                life[(region, C, P)],
                float(stock) * share,
            )
            for region in provinces
            for stock in [
                fleet_series(fleet, region, C, "stock", reference_year, extrapolate)[
                    reference_year
                ]
            ]
            for year, share in shares.items()
        ],
        columns=[*keys, "year", "vintage", "lifetime", "capacity"],
    )
    kept, orphans = keep_alive(cohorts, keys, reference_year)
    if not orphans.empty:
        raise ValueError(f"No motorcycle cohort alive in {reference_year}")
    return kept.groupby([*keys, "vintage"], as_index=False)["capacity"].sum()


def bus_relative_consumption(
    atb: pd.DataFrame,
    trajectory: str,
    year: int,
    transit_classes: dict[str, float],
) -> dict[tuple[TransportClass, Powertrain], float]:
    """
    Energy use per vehicle-km of each existing bus powertrain relative to diesel, to
    turn energy use by fuel into vehicle-km. The NREL ATB has no gasoline or
    natural gas buses, so they take diesel's (1, as the previous module); urban
    transit battery-electric buses take the ATB class 8 transit bus ratio (diesel
    over battery-electric fuel economy, in miles per gallon equivalent) of
    `trajectory` in `year`. Pairs not returned are 1.

    params:
    - atb: see `loaders.get_atb_vehicles`
    - transit_classes: the ATB classes of the transit bus (the transit entry of
      `atb_classes.bus_class_weights`); their mean ratio

    Raises
    ------
    ValueError
        If the ATB lacks the transit bus fuel economy of `trajectory` in `year`.
    """
    rows = atb.loc[
        atb["vehicle_class"].isin(list(transit_classes))
        & (atb["trajectory"] == trajectory)
        & (atb["year"] == year)
        & (atb["metric"] == "fuel_economy")
    ]
    ratios = []
    for name in transit_classes:
        mine = rows.loc[rows["vehicle_class"] == name]
        economy = dict(zip(mine["powertrain"], mine["value"]))
        if (
            Powertrain.Diesel not in economy
            or Powertrain.BatteryElectric not in economy
        ):
            raise ValueError(
                f"ATB: no {name} fuel economy of both diesel and battery-electric "
                + f"({trajectory}, {year})"
            )
        ratios.append(economy[Powertrain.Diesel] / economy[Powertrain.BatteryElectric])
    return {
        (TransportClass.TransitBuses, Powertrain.BatteryElectric): float(
            sum(w * r for w, r in zip(transit_classes.values(), ratios))
        )
    }


def bus_powertrain_shares(
    energy: pd.DataFrame,
    relative_consumption: dict[tuple[TransportClass, Powertrain], float],
) -> pd.DataFrame:
    """
    Share of each bus class's vehicle-km by existing powertrain, by province and
    year: each powertrain's energy use over its energy per vehicle-km (relative to
    diesel, `bus_relative_consumption`). Vehicle-km, not energy, because an electric
    bus uses about a third of a diesel bus's energy for the same distance. CEUD
    fuels: gasoline and ethanol (gasoline), diesel and biodiesel (diesel), natural
    gas (CNG), electricity (battery electric); propane has no bus technology and is
    left out.

    params:
    - energy: see `loaders.ceud_bus_energy`

    Returns columns `region`, `transport_class`, `year`, `powertrain` and `share`.

    Raises
    ------
    ValueError
        If a class uses a fuel none of its existing technologies takes.
    """
    P = Powertrain
    fuels = {
        "gasoline": P.Gasoline,
        "ethanol": P.Gasoline,
        "diesel": P.Diesel,
        "biodiesel": P.Diesel,
        "natural_gas": P.CompressedNaturalGas,
        "electricity": P.BatteryElectric,
    }
    rows = energy.loc[energy["fuel"].isin(list(fuels)) & (energy["value"] > 0)]
    rows = rows.assign(powertrain=rows["fuel"].map(fuels))
    foreign = rows.loc[
        [
            p not in c.existing_powertrains()
            for c, p in zip(rows["transport_class"], rows["powertrain"])
        ]
    ]
    if not foreign.empty:
        raise ValueError(
            "Bus energy without a technology: "
            + ", ".join(
                sorted(
                    {
                        f"{r.transport_class.value} {r.fuel}"
                        for r in foreign.itertuples()
                    }
                )
            )
        )
    keys = ["region", "transport_class", "year", "powertrain"]
    distance = rows.groupby(keys, as_index=False)["value"].sum()
    distance = distance.assign(
        value=distance["value"]
        / [
            relative_consumption.get((c, p), 1.0)
            for c, p in zip(distance["transport_class"], distance["powertrain"])
        ]
    )
    total = distance.groupby(["region", "transport_class", "year"])["value"].transform(
        "sum"
    )
    return distance.assign(share=distance["value"] / total).drop(columns="value")


def bus_stock(
    fleet: pd.DataFrame,
    age_shares: pd.Series,
    powertrain_shares: pd.DataFrame,
    lifetime: pd.DataFrame,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    reference_year: int,
    extrapolate: bool,
) -> pd.DataFrame:
    """
    Existing buses (school, transit, intercity) by powertrain and vintage: the CEUD
    stock of each class in `reference_year` (`fleet_series`), spread over the years
    built by `age_shares` (Ontario's, `mto_age_shares`) and, within each year, over
    powertrains by that year's vehicle-km shares (`bus_powertrain_shares`; years
    outside the CEUD take the nearest one). Cohorts the lifetime retires before
    `reference_year` are dropped and their stock spread over the technology's other
    cohorts (`keep_alive`); a technology with none left passes its stock to the other
    technologies of its class, in proportion, so each class keeps the CEUD stock.

    Returns columns `region`, `transport_class`, `powertrain`, `vintage` and
    `capacity` (thousand vehicles).
    """
    keys = ["region", "transport_class", "powertrain"]
    life = {
        (row.region, row.transport_class, row.powertrain): row.lifetime
        for row in lifetime.itertuples()
    }
    first, last = powertrain_shares["year"].min(), powertrain_shares["year"].max()
    shares = {
        (row.region, row.transport_class, row.year): []
        for row in powertrain_shares.itertuples()
    }
    for row in powertrain_shares.itertuples():
        shares[(row.region, row.transport_class, row.year)].append(
            (row.powertrain, row.share)
        )
    buses = (
        TransportClass.SchoolBuses,
        TransportClass.TransitBuses,
        TransportClass.IntercityBuses,
    )
    rows = []
    for region in provinces:
        for transport_class in buses:
            stock = fleet_series(
                fleet, region, transport_class, "stock", reference_year, extrapolate
            )[reference_year]
            for year, age_share in age_shares.items():
                data_year = min(max(int(year), first), last)
                for powertrain, share in shares.get(
                    (region, transport_class, data_year), []
                ):
                    rows.append(
                        (
                            region,
                            transport_class,
                            powertrain,
                            int(year),
                            existing_vintage(int(year), existing_periods),
                            life[(region, transport_class, powertrain)],
                            float(stock) * age_share * share,
                        )
                    )
    cohorts = pd.DataFrame(
        rows, columns=[*keys, "year", "vintage", "lifetime", "capacity"]
    )
    kept, orphans = keep_alive(cohorts, keys, reference_year)
    stock = kept.groupby([*keys, "vintage"], as_index=False)["capacity"].sum()
    # Technologies with nothing alive: their stock to the class's other technologies
    for orphan in orphans.itertuples():
        same_class = (stock["region"] == orphan.region) & (
            stock["transport_class"] == orphan.transport_class
        )
        recipients = stock.loc[same_class, "capacity"].sum()
        if recipients <= 0:
            raise ValueError(
                f"No {orphan.transport_class.value} alive in {orphan.region.short()} "
                + f"in {reference_year}"
            )
        stock.loc[same_class, "capacity"] *= 1 + orphan.capacity / recipients
    return stock


def linear_cohorts(capacity: pd.Series, lifetime: float) -> pd.Series:
    """
    The yearly additions that explain a capacity series when each addition retires
    linearly over `lifetime` years (a cohort of age a keeps 1 - a / lifetime of
    itself): going forward in time, a year adds what its capacity needs beyond what
    is left of the earlier additions. If more is left than the capacity (activity
    fell), the earlier cohorts are scaled down to it, i.e. retired early. The first
    year's capacity is all one addition.

    params:
    - capacity: capacity by year (index), every year

    Returns each year's addition, after any later early retirement scaled it.

    With a 2-year lifetime, the first 100 is half gone a year later (50 added to
    keep 100) and gone the year after, when 25 of the second is left (125 added):

    >>> linear_cohorts(pd.Series([100.0, 100.0, 150.0], index=[2000, 2001, 2002]), 2).tolist()
    [100.0, 50.0, 125.0]
    """
    years = sorted(capacity.index)
    sizes: dict[int, float] = {}
    for year in years:
        left = sum(s * max(0.0, 1 - (year - y) / lifetime) for y, s in sizes.items())
        if left > capacity[year] and left > 0:
            scale = capacity[year] / left
            sizes = {y: s * scale for y, s in sizes.items()}
            left = capacity[year]
        sizes[year] = max(0.0, float(capacity[year]) - left)
    return pd.Series(sizes)


def offroad_stock(
    fuel_energy: pd.DataFrame,
    intensity: pd.DataFrame,
    lifetime: pd.DataFrame,
    provinces: list[CANOEProvince],
    existing_periods: list[int],
    reference_year: int,
    extrapolate: bool,
) -> pd.DataFrame:
    """
    Existing aircraft, trains and ships by fuel and vintage, in yearly service: each
    year's capacity is the province's energy use (`loaders.ceud_offroad_fuel_energy`)
    over the national energy intensity of the mode (`loaders.ceud_offroad_intensity`)
    in the same year, extended to `reference_year` past the CEUD
    (`demand.extend_beyond_observed`); the vintages are the additions that explain
    it, retiring linearly over the lifetime (`linear_cohorts`). The two marine fuels
    share a fleet: the cohorts are estimated on their sum and split by the fuel
    shares of `reference_year`. Cohorts the lifetime retires before
    `reference_year` are dropped and their capacity spread (`keep_alive`), so each
    technology keeps its capacity of `reference_year`.

    Returns columns `region`, `transport_class`, `powertrain`, `vintage` and
    `capacity` (billion passenger-km or tonne-km per year).

    Raises
    ------
    ValueError
        If a mode has energy use in a year without a national intensity.
    """
    keys = ["region", "transport_class", "powertrain"]
    by_class = {c.demand(): c for c in TransportClass.offroad_modes()}
    national = intensity.assign(
        transport_class=[by_class[d] for d in intensity["demand"]]
    )[["transport_class", "year", "value"]]
    service = fuel_energy.merge(
        national,
        on=["transport_class", "year"],
        how="left",
        suffixes=("", "_intensity"),
    )
    if service["value_intensity"].isna().any():
        raise ValueError("Off-road energy use in a year without a national intensity")
    service = service.assign(capacity=service["value"] / service["value_intensity"])
    life = {
        (row.region, row.transport_class, row.powertrain): row.lifetime
        for row in lifetime.itertuples()
    }
    rows = []
    for region in provinces:
        for transport_class in TransportClass.offroad_modes():
            modes = service.loc[
                (service["region"] == region)
                & (service["transport_class"] == transport_class)
            ]
            by_fuel = {
                powertrain: extend_beyond_observed(
                    fuel_rows.set_index("year")["capacity"], reference_year, extrapolate
                )
                for powertrain, fuel_rows in modes.groupby("powertrain")
            }
            if not by_fuel:
                continue
            pool = sum(by_fuel.values())
            if pool[reference_year] <= 0:
                continue
            powertrain = next(iter(by_fuel))
            additions = linear_cohorts(
                pool, life[(region, transport_class, powertrain)]
            )
            for fuel, series in by_fuel.items():
                share = series[reference_year] / pool[reference_year]
                fuel_lifetime = life[(region, transport_class, fuel)]
                rows.extend(
                    (
                        region,
                        transport_class,
                        fuel,
                        int(year),
                        existing_vintage(int(year), existing_periods),
                        fuel_lifetime,
                        size
                        * max(0.0, 1 - (reference_year - year) / fuel_lifetime)
                        * share,
                    )
                    for year, size in additions.items()
                )
    cohorts = pd.DataFrame(
        rows, columns=[*keys, "year", "vintage", "lifetime", "capacity"]
    )
    kept, orphans = keep_alive(
        cohorts.loc[cohorts["capacity"] > 0], keys, reference_year
    )
    if not orphans.empty:
        raise ValueError(
            f"Off-road technologies with no cohort alive: {orphans.to_dict('records')}"
        )
    return kept.groupby([*keys, "vintage"], as_index=False)["capacity"].sum()
