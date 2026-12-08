import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from canoe.build_cache import find_deepest_hit, stage_keys
from canoe.build_cache import restore as restore_snapshot
from canoe.build_cache import store as store_snapshot
from canoe.common import CANOEFuel, CANOEModuleOutput, CANOESector, atomic_transaction
from canoe.common.cache_connector.install import missing_from_cache
from canoe.common.config_paths import ConfigPath, config_dir_of, join_config_dir
from canoe.common.naming import DatasetIdentifier
from canoe.electricity.config import CANOEElectricityConfig
from canoe.emissions import processing as emissions_processing
from canoe.fuel.config import CANOEFuelConfig
from canoe.representative_periods.build import build_representative_periods
from canoe.representative_periods.config import RepresentativePeriodsConfig

from .initializer import CANOEBaseConfig
from .initializer import run as run_initializer
from .sector_config import SectorConfig, resolve_sector_config
from .temoa_protocol import CANOETemoaConfig, run_temoa


class CANOECompilerConfig(BaseModel):
    base: CANOEBaseConfig
    sectors: dict[str, SectorConfig] = Field(default_factory=dict)
    electricity: CANOEElectricityConfig | None = None
    """Supplies the electricity the sectors import, from the path of its TOML (directly
    or as `config_file` of the table); none supplied if left out."""
    fuel: CANOEFuelConfig | None = None
    """Supplies the fuels the sectors and the electricity module import; none
    supplied if left out."""

    @field_validator("sectors", mode="before")
    @classmethod
    def _resolve_sectors(cls, value: Any, info: ValidationInfo) -> Any:
        if not isinstance(value, dict):
            return value
        base = (info.data or {}).get("base")
        config_dir = config_dir_of(info)
        return {
            key: resolve_sector_config(item, base, config_dir)
            for key, item in value.items()
        }

    @field_validator("sectors")
    @classmethod
    def _check_one_module_per_sector(
        cls, value: dict[str, SectorConfig]
    ) -> dict[str, SectorConfig]:
        # Modules of the same sector would write the same data sets and commodities
        names_by_sector: dict[CANOESector, list[str]] = {}
        for name, sector_config in value.items():
            names_by_sector.setdefault(sector_config.get_sector(), []).append(name)
        repeated = {s: names for s, names in names_by_sector.items() if len(names) > 1}
        if repeated:
            raise ValueError(
                "more than one module per sector: "
                + "; ".join(f"{s}: {', '.join(names)}" for s, names in repeated.items())
            )
        return value

    @field_validator("sectors")
    @classmethod
    def _check_sector_keys_are_not_stage_names(
        cls, value: dict[str, SectorConfig]
    ) -> dict[str, SectorConfig]:
        # Stages are named by sector key, and the build cache refers to them by name
        reserved = sorted({"base", "electricity", "fuel"} & value.keys())
        if reserved:
            raise ValueError(
                f"sector keys {reserved} are the names of other compiler stages"
            )
        return value

    @model_validator(mode="after")
    def _check_build_cache_stages(self) -> "CANOECompilerConfig":
        cache = self.base.build_cache
        if cache is None:
            return self
        names = [name for name, _ in compiler_stages(self)]
        asked = list(cache.snapshot_after)
        if cache.rebuild_from is not None:
            asked.append(cache.rebuild_from)
        unknown = [name for name in asked if name not in names]
        if unknown:
            raise ValueError(
                f"build_cache names stages that do not run: {unknown}; "
                + f"the stages are {names}"
            )
        return self

    @field_validator("electricity", mode="before")
    @classmethod
    def _resolve_electricity(cls, value: Any, info: ValidationInfo) -> Any:
        # Path to its TOML, a table naming it in `config_file`, or the table itself
        # (e.g. in tests): validated with `base` in context so inherited fields resolve.
        # The TOML's path is relative to the pipeline TOML, the paths inside it to its
        # own folder
        config_dir = config_dir_of(info)
        if isinstance(value, (str, Path)):
            value = {"config_file": value}
        if isinstance(value, dict) and "config_file" in value:
            path = join_config_dir(Path(value["config_file"]), config_dir)
            with path.open("rb") as f:
                value = tomllib.load(f)
            config_dir = path.parent
        if not isinstance(value, dict):
            return value
        base = (info.data or {}).get("base")
        return CANOEElectricityConfig.model_validate(
            value, context={"base": base, "config_dir": config_dir}
        )

    @field_validator("fuel", mode="before")
    @classmethod
    def _resolve_fuel(cls, value: Any, info: ValidationInfo) -> Any:
        # Inline table: validated with `base` in context so inherited fields resolve
        if not isinstance(value, dict):
            return value
        base = (info.data or {}).get("base")
        return CANOEFuelConfig.model_validate(
            value, context={"base": base, "config_dir": config_dir_of(info)}
        )


class CANOEPipelineConfig(BaseModel):
    working_directory: ConfigPath = Path("./canoe-pwd")
    compiler: CANOECompilerConfig | None = None
    input_database: ConfigPath | None = None
    representative_periods_config: RepresentativePeriodsConfig | None = None
    temoa_config: CANOETemoaConfig | None = None

    @model_validator(mode="after")
    def check_exclusive_fields(self) -> "CANOEPipelineConfig":
        fields_set = sum(
            1 for field in (self.compiler, self.input_database) if field is not None
        )

        if fields_set != 1:
            raise ValueError(
                "You must provide exactly one of 'compiler' or 'input_database'."
            )

        return self

    @property
    def db_path(self) -> Path:
        if self.input_database is not None:
            return self.input_database
        if self.compiler is not None:
            return self.compiler.base.db_output_dir
        raise RuntimeError("No database path source is set.")


def load_pipeline_config(path: Path) -> CANOEPipelineConfig:
    """
    The pipeline configuration in the TOML at `path`, with the sector and electricity
    TOMLs it names.

    Relative paths in each TOML are relative to that TOML's folder, so the
    configuration means the same whichever folder it is run from (see
    `canoe.common.config_paths`).
    """
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return CANOEPipelineConfig.model_validate(raw, context={"config_dir": path.parent})


def compiler_stages(config: CANOECompilerConfig) -> list[tuple[str, BaseModel]]:
    """
    The stages the compiler runs, as `(name, config)` pairs in run order: `base` (the
    empty database and the emission commodities), each sector under its key in
    `[compiler.sectors]`, then `electricity` and `fuel` if configured. The emissions
    check that closes the run is not a stage: it is cheap and reads every output.
    """
    stages: list[tuple[str, BaseModel]] = [("base", config.base)]
    stages.extend(config.sectors.items())
    if config.electricity is not None:
        stages.append(("electricity", config.electricity))
    if config.fuel is not None:
        stages.append(("fuel", config.fuel))
    return stages


def _run_stage(
    config: CANOECompilerConfig, name: str, module_outputs: list[CANOEModuleOutput]
) -> CANOEModuleOutput | None:
    """
    Run the stage `name` of `compiler_stages` on the database, given the outputs of
    the stages before it; return its output (None for `base`, which declares nothing).
    """
    # The fuel imports the earlier stages declared: the electricity module supplies
    # the electricity in them, and the fuel module the rest (including the fuels of
    # the electricity generators)
    fuel_imports = [i for output in module_outputs for i in output.fuel_imports]
    if name == "base":
        run_initializer(config.base)
        with atomic_transaction(config.base.db_output_dir) as db_conn:
            # Emission commodities, before the sectors write emission activities
            emissions_processing.init(
                db_conn,
                config.base.emissions,
                config.base.provinces,
                config.base.future_periods,
                DatasetIdentifier(
                    sector=CANOESector.Electricity,
                    code_description="HR",
                    version=config.base.data_version,
                ),
            )
        return None
    if name == "electricity" and config.electricity is not None:
        return config.electricity.run(fuel_imports)
    if name == "fuel" and config.fuel is not None:
        return config.fuel.run(fuel_imports)
    return config.sectors[name].run()


def run_compiler(config: CANOECompilerConfig):
    if config.base.data_cache_config.force_sync:
        raise NotImplementedError(
            "Forcing canoe-lake sync has not been implemented yet."
        )
    # Before building anything: the loaders would fail deep in a module otherwise
    missing = missing_from_cache(config.base.data_cache_config)
    if missing is not None:
        raise FileNotFoundError(missing)

    stages = compiler_stages(config)
    names = [name for name, _ in stages]
    cache = config.base.build_cache
    canoe_version = version("canoe")
    keys = stage_keys(stages, canoe_version) if cache is not None else []

    # Start from the deepest snapshot of the build cache, if there is one
    module_outputs: list[CANOEModuleOutput] = []
    first_stage = 0
    if cache is not None:
        hit = find_deepest_hit(cache, names, keys)
        if hit is not None:
            logger.info(f"Restoring the build cache snapshot after stage {names[hit]}")
            module_outputs = restore_snapshot(
                cache, keys[hit], config.base.db_output_dir
            )
            first_stage = hit + 1

    for i in range(first_stage, len(stages)):
        logger.info(f"Running stage: {names[i]}")
        output = _run_stage(config, names[i], module_outputs)
        if output is not None:
            logger.info(f"Stage {names[i]} output: {output}")
            module_outputs.append(output)
        if cache is not None and names[i] in cache.snapshot_after:
            logger.info(f"Storing the build cache snapshot after stage {names[i]}")
            store_snapshot(
                cache,
                keys[i],
                names[i],
                canoe_version,
                config.base.db_output_dir,
                module_outputs,
            )

    # Imports no module supplies
    fuel_imports = [i for output in module_outputs for i in output.fuel_imports]
    if config.electricity is None and any(
        i.fuel == CANOEFuel.Electricity for i in fuel_imports
    ):
        logger.warning(
            "No [compiler.electricity] configured: the electricity imports of the "
            + "sectors are not supplied"
        )
    if config.fuel is None and fuel_imports:
        logger.warning(
            f"No [compiler.fuel] configured: {len(fuel_imports)} fuel imports of "
            + "the sectors are not supplied"
        )

    logger.info("Processing emissions...")
    with atomic_transaction(config.base.db_output_dir) as db_conn:
        # Emissions: check declarations and derive CO2-equivalents
        emissions_processing.finalize(
            db_conn,
            config.base.emissions,
            [d for output in module_outputs for d in output.emissions],
        )


def run(config: CANOEPipelineConfig):
    # Potentially changing throughout the pipeline
    db_path = config.db_path

    # Compiler
    if config.compiler is not None:
        run_compiler(config.compiler)

    # Representative periods: a reduced copy of the database, which Temoa runs on
    # with the settings it needs
    temoa_config = config.temoa_config
    if config.representative_periods_config is not None:
        logger.info("Processing representative periods...")
        reduced = build_representative_periods(
            db_path, config.working_directory, config.representative_periods_config
        )

        # Update workflow with output of rep. periods
        db_path = reduced.db_path
        if temoa_config is not None:
            temoa_config = temoa_config.model_copy(
                update={"time_sequencing": reduced.time_sequencing}
            )

    # Run TEMOA
    if temoa_config is not None:
        logger.info("Running TEMOA...")
        run_temoa(db_path, temoa_config)
