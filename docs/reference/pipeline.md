# Pipeline and shared settings

Settings under `[compiler.base]` of the pipeline TOML, shared by every sector.

## Base configuration

::: canoe.initializer.CANOEBaseConfig
    options:
      show_source: false
      filters: ["!^_", "!^validate_from_toml$"]

## Data cache

`[compiler.base.data_cache_config]`

::: canoe.common.cache_connector.config.GoldConnectorConfig
    options:
      show_source: false

## Build cache

`[compiler.base.build_cache]`

The compiler builds the database in stages: `base` (the empty database and the emission
commodities), each sector under its key in `[compiler.sectors]`, then `electricity` and
`fuel` if configured. With a build cache, the compiler stores a snapshot of the database
after the stages you list in `snapshot_after`. A later run restores the deepest snapshot
whose configuration is unchanged and builds only the stages after it. Without the
section, everything is built on every run.

A snapshot is valid while these are the same, for its stage and every stage before it
(the order of `[compiler.sectors]` counts): the version of `canoe`, `[compiler.base]`
(including the data lake `cache_date`), the stage configs, and the content of the files
they name (e.g. a CSV series). Where the database is written and where the data lake
lives do not matter. Changing a sector therefore rebuilds it and everything after it, so
list the stages you do not edit often first, and snapshot after them:

```toml
[compiler.base.build_cache]
dir = ".build-cache"
snapshot_after = ["residential", "electricity"]
```

On the command line, `canoe run --no-build-cache` ignores the cache and
`canoe run --rebuild-from STAGE` builds that stage and the ones after it again (also for
`canoe compile`).

::: canoe.build_cache.BuildCacheConfig
    options:
      show_source: false

## GDP and population projections

The projected GDP and population that grow the demands of every sector, the sources
they come from (`gdp` and `population` of `[compiler.base]`) and the format of a
user's series file.

::: canoe.common.projections.CERGDPSource
    options:
      show_source: false

::: canoe.common.projections.StatCanPopulationSource
    options:
      show_source: false

::: canoe.common.projections.CSVSeriesSource
    options:
      show_source: false

::: canoe.common.projections.read_series_table
    options:
      show_source: false

::: canoe.common.projections.CERScenario
    options:
      show_source: false

::: canoe.common.projections.DemandProjectionPoint
    options:
      show_source: false

## Emissions

`[compiler.base.emissions]`

::: canoe.emissions.config.EmissionsConfig
    options:
      show_source: false

::: canoe.common.emissions.GlobalWarmingPotential
    options:
      show_source: false
      filters: ["!^_", "!^factors$"]

## Provinces and fuels

::: canoe.common.provinces.CANOEProvince
    options:
      show_source: false
      filters: ["!^_", "!^short$", "!^is_atlantic$", "!^get_nrcan_code$"]

::: canoe.common.fuels.CANOEFuel
    options:
      show_source: false
      filters: ["!^_", "!^get_desc_name$", "!^get_price_fuel$", "!^from_str$"]
