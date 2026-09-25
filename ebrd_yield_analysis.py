#!/usr/bin/env python
"""EBRD crop yield / production zonal-statistics workflow."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

import config
from raster_ops import scale_raster, scale_raster_with_suitability
from zonal_stats_utils import (
    compute_zonal_sum,
    rename_crop_index,
    results_to_dataframe,
    split_by_water,
    stats_to_value,
)

logger = logging.getLogger("ebrd_yield_analysis")

ACTUAL_VALUE_COLUMNS = [
    "Actual_Area_Harvested_2020_rainfed (ha)",
    "Actual_Production_2020_rainfed (t)",
    "Actual_Area_Harvested_2020_irrigated (ha)",
    "Actual_Production_2020_irrigated (t)",
]


@dataclass(frozen=True)
class WaterMode:
    key: str
    long_key: str
    is_irrigated: bool


@dataclass(frozen=True)
class ZoneConfig:
    """Generic zonal boundary configuration.

    mode:
        - "admin": existing country/admin boundary processing
        - "watershed": watershed polygons, e.g. HydroBASINS level 10
    """

    mode: str
    path: Path
    country_field: str | None
    name_field: str | None
    code_field: str | None
    level: int


WATER_MODES = [
    WaterMode("rf", "rainfed", False),
    WaterMode("irr", "irrigated", True),
]

# Each water mode has two management (input) levels: high-input and
# low-input. These used to be collapsed into a single "best of the two"
# raster via a per-pixel max -- see compute_potential_values -- but are now
# processed and reported independently, so both are listed explicitly
# rather than just picking a winner.
# POTENTIAL_MANAGEMENT_GROUPS = {
#     "irr": {"HILM", "LILM"},
#     "rf": {"HRLM", "LRLM"},
# }
MANAGEMENT_TO_WATER = {
    "HILM": "irr",
    "HRLM": "rf",
    "LILM": "irr",
    "LRLM": "rf",
}

# POTENTIAL_VALUE_COLUMNS = [
#     col
#     for mode in WATER_MODES
#     for management in sorted(POTENTIAL_MANAGEMENT_GROUPS[mode.key])
#     for col in (
#         f"Potential_Production_{mode.long_key}_{management} (t)",
#         f"Potential_Production_{mode.long_key}_{management}_{config.SUITABILITY_DATASET} (t)",
#     )
# ]
SCENARIO_FOLDER_PATTERN = re.compile(
    r"^(?P<window>[A-Z]{2}\d{4})_"
    r"(?P<climate_product>[A-Z0-9-]+)_"
    r"(?P<ssp>SSP\d{3})_"
    r"(?P<management>[A-Z0-9]+)$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, order=True)
class PotentialScenario:
    """Metadata encoded in a future RES05 scenario folder."""

    window: str
    climate_product: str
    ssp: str
    management: str

    @property
    def water_key(self) -> str:
        try:
            return MANAGEMENT_TO_WATER[self.management]
        except KeyError as exc:
            raise ValueError(
                f"Unknown management code: {self.management!r}"
            ) from exc

    @property
    def water_long_key(self) -> str:
        return {
            "irr": "irrigated",
            "rf": "rainfed",
        }[self.water_key]

    @property
    def output_tag(self) -> str:
        """Compact identifier safe for output column names."""
        return (
            f"{self.window}_"
            f"{self.climate_product}_"
            f"{self.ssp}_"
            f"{self.management}"
        )


def parse_scenario_folder(folder_name: str) -> PotentialScenario:
    """Parse names such as FP2140_ENSEMBLE_SSP126_HILM."""

    match = SCENARIO_FOLDER_PATTERN.fullmatch(folder_name)

    if match is None:
        raise ValueError(
            "Unexpected future scenario folder name: "
            f"{folder_name!r}. Expected a name such as "
            "'FP2140_ENSEMBLE_SSP126_HILM'."
        )

    values = {
        key: value.upper()
        for key, value in match.groupdict().items()
    }

    return PotentialScenario(**values)

def scenario_from_raster_path(
    raster_path: Path,
    root: Path,
) -> PotentialScenario | None:
    """Return scenario metadata found between root and the raster."""

    try:
        relative_path = raster_path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Raster {raster_path} is not below scenario root {root}"
        ) from exc

    # Search from the raster's nearest parent upwards.
    folder_parts = relative_path.parts[:-1]

    for folder_name in reversed(folder_parts):
        if SCENARIO_FOLDER_PATTERN.fullmatch(folder_name):
            return parse_scenario_folder(folder_name)

    return None

country_boundaries: dict[str, gpd.GeoDataFrame] = {}

# =============================================================================
# Helper & Configuration Functions
# =============================================================================


def select_countries(
    all_countries: dict[str, list[str]], subset: list[str] | None
) -> dict[str, list[str]]:
    """Return requested subset of countries or all if none specified."""
    if not subset:
        return dict(all_countries)
    missing = set(subset) - set(all_countries)
    if missing:
        raise ValueError(f"Unknown countries in subset: {sorted(missing)}")
    return {c: all_countries[c] for c in subset}


def build_crop_selection(
    countries_subset: list[str] | None,
    crops_override: list[str] | None,
    crop_map_path: Path | None,
) -> dict[str, list[str]]:
    """Build the working ``{country: [crop_code, ...]}`` map for this run."""
    if crop_map_path is not None:
        with open(crop_map_path, encoding="utf-8") as f:
            crop_map: dict[str, list[str]] = json.load(f)
        if countries_subset:
            missing = set(countries_subset) - set(crop_map)
            if missing:
                raise ValueError(
                    f"Countries missing from --crop-map: {sorted(missing)}"
                )
            crop_map = {c: crop_map[c] for c in countries_subset}
        return crop_map

    if crops_override is not None:
        if not countries_subset:
            raise ValueError("--crops requires --countries to specify target countries")
        return {country: list(crops_override) for country in countries_subset}

    return select_countries(config.LIST_COUNTRIES, countries_subset)


def resolve_boundary_config(
    args: argparse.Namespace, paths: config.Paths
) -> config.BoundaryConfig:
    """Resolve boundary configuration based on CLI options or preset values."""
    if args.boundary_path is not None:
        if args.admin_level is None or args.country_field is None:
            raise ValueError(
                "--boundary-path requires --admin-level and --country-field "
                "(and --name-field/--code-field if --admin-level > 0)"
            )
        return config.BoundaryConfig(
            path=paths.resolve_boundary_path(args.boundary_path),
            admin_level=args.admin_level,
            country_field=args.country_field,
            name_field=args.name_field,
            code_field=args.code_field,
        )

    preset = config.BOUNDARY_PRESETS[args.boundary_preset]
    return config.BoundaryConfig(
        path=paths.resolve_boundary_path(preset.path),
        admin_level=preset.admin_level,
        country_field=preset.country_field,
        name_field=preset.name_field,
        code_field=preset.code_field,
    )


def resolve_zone_config(
    args: argparse.Namespace,
    paths: config.Paths,
) -> ZoneConfig:
    """Resolve whether to use administrative or watershed boundaries."""
    if args.zone_mode == "watershed":
        if args.watershed_path is None:
            raise ValueError("--zone-mode watershed requires --watershed-path")

        return ZoneConfig(
            mode="watershed",
            path=paths.resolve_boundary_path(args.watershed_path),
            country_field=args.watershed_country_field,
            name_field=args.watershed_name_field,
            code_field=args.watershed_id_field,
            level=args.watershed_level,
        )

    boundary_cfg = resolve_boundary_config(args, paths)

    return ZoneConfig(
        mode="admin",
        path=boundary_cfg.path,
        country_field=boundary_cfg.country_field,
        name_field=boundary_cfg.name_field,
        code_field=boundary_cfg.code_field,
        level=boundary_cfg.admin_level,
    )


def _prepare_zone_boundaries(
    boundaries: gpd.GeoDataFrame,
    zone_cfg: ZoneConfig,
) -> dict[str, gpd.GeoDataFrame]:
    """Prepare boundary vectors for zonal processing.

    For admin mode:
        Returns {country: GeoDataFrame}

    For watershed mode:
        If a country field is supplied, returns {country: watershed GeoDataFrame}
        Otherwise returns {"__ALL_WATERSHEDS__": full watershed GeoDataFrame}
    """
    if zone_cfg.country_field:
        return {
            str(country): cast(gpd.GeoDataFrame, group)
            for country, group in boundaries.groupby(
                zone_cfg.country_field, observed=True
            )
        }

    if zone_cfg.mode == "watershed":
        return {"__ALL_WATERSHEDS__": boundaries}

    raise ValueError(
        "Administrative boundary processing requires a valid country field."
    )


def iter_processing_zones(
    zone_cfg: ZoneConfig,
    list_countries: dict[str, list[str]],
    country_boundaries: dict[str, gpd.GeoDataFrame],
    crop_type: str,
):
    """Yield processing zones for a crop.

    Admin mode:
        Yields one vector per selected country where the crop is requested.

    Watershed mode:
        - If watershed layer has a country field, yields watersheds per selected country.
        - If no country field exists, yields the full watershed layer once.
    """
    if zone_cfg.mode == "admin":
        for country, crops in list_countries.items():
            if crop_type not in crops or country not in country_boundaries:
                continue
            yield country, country_boundaries[country]
        return

    # watershed mode
    if zone_cfg.country_field:
        for country, crops in list_countries.items():
            if crop_type not in crops or country not in country_boundaries:
                continue
            yield country, country_boundaries[country]
    else:
        # One global watershed layer. Crop filtering is based on unique crops.
        yield "watersheds", country_boundaries["__ALL_WATERSHEDS__"]


# =============================================================================
# Computation Pipelines
# =============================================================================
def parse_res06_filename(path: Path) -> tuple[str, str, str]:
    """Parse RES06 actual harvested area / production filename.

    Example
    -------
    GAEZ-V5.RES06-HAR.BRL.WSI.tif

    Returns
    -------
    dataset:
        RES06-HAR or RES06-PRD
    crop:
        lower-case crop code, e.g. brl
    water:
        WSI or WSR
    """
    parts = path.stem.split(".")

    if len(parts) < 4:
        raise ValueError(f"Unexpected RES06 filename format: {path.name}")

    dataset = parts[1].upper()
    crop = parts[2].lower()
    water = parts[3].upper()

    return dataset, crop, water


def compute_actual_values(
    paths: config.Paths,
    list_countries: dict[str, list[str]],
    country_boundaries: dict[str, gpd.GeoDataFrame],
    zone_cfg: ZoneConfig,
    unique_crop_types: set[str],
) -> tuple[dict[str, Any], dict[tuple[str, str], np.ndarray]]:
    """Zonal sums of actual production and harvested area using RES06 filenames."""

    results_act: dict[str, Any] = {}
    har_layers: dict[tuple[str, str], np.ndarray] = {}

    for mode in WATER_MODES:
        logger.info("Computing actual values: %s case", mode.long_key)

        folders = [
            paths.harvested_folder(mode.is_irrigated),
            paths.production_folder(mode.is_irrigated),
        ]

        raster_files: list[Path] = []
        for folder in folders:
            if not folder.exists():
                raise FileNotFoundError(f"Actual raster folder not found: {folder}")

            raster_files.extend(sorted(p for p in folder.rglob("*.tif") if p.is_file()))

        if not raster_files:
            raise FileNotFoundError(f"No actual raster files found for {mode.long_key}")

        dicts_har_prd: dict[str, dict[str, Any]] = {}

        for filepath in raster_files:
            file_name = filepath.name
            dataset, crop_type, water_code = parse_res06_filename(filepath)
            unique_crop_types = sorted(
                {
                    crop
                    for crops in list_countries.values()
                    for crop in crops
                }
            )
            crop_type = normalise_crop_code(crop_type)


            if crop_type not in unique_crop_types:
                continue

            expected_water = "WSI" if mode.is_irrigated else "WSR"
            if water_code != expected_water:
                continue

            is_harvested_area = dataset == "RES06-HAR"
            is_production = dataset == "RES06-PRD"

            if not is_harvested_area and not is_production:
                continue

            value_name = (
                f"Actual_Area_Harvested_2020_{mode.long_key} (ha)"
                if is_harvested_area
                else f"Actual_Production_2020_{mode.long_key} (t)"
            )

            logger.debug("  %s (%s)", file_name, mode.long_key)

            with rasterio.open(filepath) as src:
                raster_data = src.read(1)
                transform = src.transform

            output_raster = scale_raster(raster_data, scale_factor=1000)

            if is_harvested_area:
                har_layers[(mode.key, crop_type)] = output_raster

            dicts_countries: dict[str, dict[str, Any]] = {}

            for zone_name, vector in iter_processing_zones(
                zone_cfg,
                list_countries,
                country_boundaries,
                crop_type,
            ):
                stats = compute_zonal_sum(
                    vector,
                    output_raster,
                    transform,
                    nodata=0,
                    name_field=zone_cfg.name_field,
                    code_field=zone_cfg.code_field,
                )

                dicts_countries[zone_name] = {
                    value_name: stats_to_value(
                        stats,
                        zone_cfg.level,
                        zone_cfg.name_field,
                        zone_cfg.code_field,
                    )
                }

            dicts_har_prd[file_name] = dicts_countries

        results_act[mode.key] = dicts_har_prd

    return results_act, har_layers


def parse_res05_filename(path: Path) -> tuple[str, str, str]:
    """Parse RES05 YXX/SX* filename.

    Example
    -------
    GAEZ-V5.RES05-YXX.HP0120.AGERA5.HIST.BRL.HILM.tif

    Returns
    -------
    dataset:
        RES05-YXX or RES05-SX*
    crop:
        lower-case crop code, e.g. brl
    management:
        upper-case management code, e.g. HILM
    """
    parts = path.stem.split(".")

    if len(parts) < 7:
        raise ValueError(f"Unexpected RES05 filename format: {path.name}")

    dataset = parts[1].upper()
    crop = parts[-2].lower()
    management = parts[-1].upper()

    return dataset, crop, management


def build_res05_lookup(
    root: Path,
    expected_dataset: str,
) -> dict[tuple[PotentialScenario, str], Path]:
    """Build lookup keyed by future scenario and crop.

    Key
    ---
    (PotentialScenario, crop_code)
    """

    lookup: dict[tuple[PotentialScenario, str], Path] = {}

    if not root.exists():
        raise FileNotFoundError(f"RES05 folder not found: {root}")

    raster_files = sorted(
        fp for fp in root.rglob("*.tif")
        if fp.is_file()
    )

    if not raster_files:
        raise FileNotFoundError(f"No RES05 rasters found below: {root}")

    for fp in raster_files:
        dataset, crop, filename_management = parse_res05_filename(fp)

        if dataset != expected_dataset:
            continue

        scenario = scenario_from_raster_path(fp, root)

        if scenario is None:
            logger.debug(
                "Skipping RES05 raster outside a recognised future "
                "scenario folder: %s",
                fp,
            )
            continue

        if scenario.management not in MANAGEMENT_TO_WATER:
            logger.warning(
                "Skipping unsupported management code %s in %s",
                scenario.management,
                fp,
            )
            continue

        if filename_management != scenario.management:
            raise ValueError(
                "Management mismatch between folder and filename: "
                f"folder={scenario.management}, "
                f"filename={filename_management}, "
                f"file={fp}"
            )

        crop = normalise_crop_code(crop)

        if crop in config.CROPS_TO_IGNORE:
            continue


        key = (scenario, crop)

        if key in lookup:
            raise ValueError(
                "Duplicate RES05 raster for "
                f"scenario={scenario.output_tag}, crop={crop}: "
                f"{lookup[key]} and {fp}"
            )

        lookup[key] = fp

    return lookup

def build_optional_res05_lookup(
    root: Path,
    expected_dataset: str,
) -> dict[tuple[PotentialScenario, str], Path]:
    """Build an optional RES05 lookup.

    Return an empty lookup if the directory or matching rasters
    are unavailable.
    """

    if not root.exists():
        logger.info(
            "Optional RES05 folder is unavailable: %s",
            root,
        )
        return {}

    raster_files = [
        fp
        for fp in root.rglob("*.tif")
        if fp.is_file()
    ]

    if not raster_files:
        logger.info(
            "No optional RES05 TIFF files found below: %s",
            root,
        )
        return {}

    return build_res05_lookup(
        root,
        expected_dataset,
    )

def select_potential_scenarios(
    yxx_lookup: dict[tuple[PotentialScenario, str], Path],
    climate_windows: set[str] | None = None,
    ssps: set[str] | None = None,
    climate_products: set[str] | None = None,
    managements: set[str] | None = None,
) -> list:
    """Return unique discovered scenarios matching optional filters."""

    discovered = {
        scenario
        for scenario, _crop in yxx_lookup
    }

    selected = [
        scenario
        for scenario in discovered
        if climate_windows is None
        or scenario.window in climate_windows
    ]

    selected = [
        scenario
        for scenario in selected
        if ssps is None
        or scenario.ssp in ssps
    ]

    selected = [
        scenario
        for scenario in selected
        if climate_products is None
        or scenario.climate_product in climate_products
    ]

    selected = [
        scenario
        for scenario in selected
        if managements is None
        or scenario.management in managements
    ]

    return sorted(selected)

def compute_potential_values(
    paths: config.Paths,
    unique_crop_types: list[str],
    list_countries: dict[str, list[str]],
    country_boundaries: dict[str, gpd.GeoDataFrame],
    zone_cfg: ZoneConfig,
    har_layers: dict[tuple[str, str], np.ndarray],
    conversion_factors: dict[str, float],
    climate_windows: set[str] | None = None,
    ssps: set[str] | None = None,
    climate_products: set[str] | None = None,
    managements: set[str] | None = None,
) -> tuple[dict[str, Any], list[str], list[PotentialScenario]]:
    """Zonal sums of potential production using RES05 YXX/SX* filenames.

    RES05 potential yield and suitability files are organised by management
    class rather than rainfed/irrigated folders.

    Management mapping:
        HILM, LILM -> irrigated
        HRLM, LRLM -> rainfed

    Each management (input) level is computed and reported SEPARATELY.
    This used to stack the two management rasters (e.g. HILM and LILM) and
    take a per-pixel max -- reporting only whichever management yielded
    more at each pixel, blended into one "best of" raster -- which hid the
    high-input vs low-input distinction entirely. Now each management level
    is read, scaled, masked, zonal-summed, and reported on its own, with
    output columns suffixed by the raw management code (e.g.
    "Potential_Production_rainfed_HRLM (t)",
    "Potential_Production_rainfed_LRLM (t)"). There's no "winner" to pick
    anymore, so the stack/argmax/take_along_axis machinery is gone too.
    """

    with rasterio.open(paths.area_pixel) as src:
        area_pixel_ha = src.read(1) * 100.0

    yxx_lookup = build_res05_lookup(
        paths.yxx_root,
        "RES05-YXX",
    )

    suitability_lookup = build_optional_res05_lookup(
        paths.suitability_root,
        f"RES05-{config.SUITABILITY_DATASET}",
    )

    scenarios = select_potential_scenarios(
        yxx_lookup=yxx_lookup,
        climate_windows=climate_windows,
        ssps=ssps,
        climate_products=climate_products,
        managements=managements,
    )

    if not scenarios:
        raise ValueError(
            "No future potential scenarios matched the requested filters."
        )

    logger.info(
        "Selected future scenarios: %s",
        [scenario.output_tag for scenario in scenarios],
    )

    results_pot: dict[str, Any] = {
        "rf": {},
        "irr": {},
    }

    potential_value_columns: list[str] = []

    for scenario in scenarios:
        mode_key = scenario.water_key
        mode_long_key = scenario.water_long_key

        logger.info(
            "Computing scenario=%s, water=%s",
            scenario.output_tag,
            mode_long_key,
        )

        scenario_prod_col = (
            f"Potential_Production_{mode_long_key}_"
            f"{scenario.output_tag} (t)"
        )

        scenario_prod_sx_col = (
            f"Potential_Production_{mode_long_key}_"
            f"{scenario.output_tag}_"
            f"{config.SUITABILITY_DATASET} (t)"
        )

        potential_value_columns.extend(
            [
                scenario_prod_col,
                scenario_prod_sx_col,
            ]
        )

        mode_results = results_pot[mode_key]

        for crop_type_raw in unique_crop_types:
            crop_type = crop_type_raw.lower()
            crop_type = config.CROP_CODE_MAPPING.get(
                crop_type,
                crop_type,
            )

            yxx_path = yxx_lookup.get(
                (scenario, crop_type)
            )

            suitability_path = suitability_lookup.get(
                (scenario, crop_type)
            )

            # YXX is essential for future potential yield.
            if yxx_path is None:
                logger.debug(
                    "Missing YXX raster: scenario=%s, crop=%s; "
                    "skipping this crop-scenario combination",
                    scenario.output_tag,
                    crop_type,
                )
                continue

            # Suitability is optional.
            if suitability_path is None:
                logger.info(
                    "No %s raster: scenario=%s, crop=%s; "
                    "calculating YXX-based metrics only",
                    config.SUITABILITY_DATASET,
                    scenario.output_tag,
                    crop_type,
                )

            har_mask = har_layers.get(
                (mode_key, crop_type)
            )

            if har_mask is None:
                logger.warning(
                    "No baseline harvested-area raster for "
                    "crop=%s, water=%s; skipping scenario=%s",
                    crop_type,
                    mode_long_key,
                    scenario.output_tag,
                )
                continue


            with rasterio.open(yxx_path) as src:
                yield_data = src.read(1)
                transform = src.transform
                yield_shape = src.shape
                yield_crs = src.crs

            suitability_data: np.ndarray | None = None

            if suitability_path is not None:
                with rasterio.open(suitability_path) as src:
                    suitability_data = src.read(1)
                    suitability_shape = src.shape
                    suitability_crs = src.crs
                    suitability_transform = src.transform

                if suitability_shape != yield_shape:
                    raise ValueError(
                        "YXX and suitability raster shapes differ for "
                        f"scenario={scenario.output_tag}, crop={crop_type}: "
                        f"YXX={yield_shape}, "
                        f"{config.SUITABILITY_DATASET}={suitability_shape}"
                    )

                if suitability_crs != yield_crs:
                    raise ValueError(
                        "YXX and suitability raster CRS differ for "
                        f"scenario={scenario.output_tag}, crop={crop_type}: "
                        f"YXX={yield_crs}, "
                        f"{config.SUITABILITY_DATASET}={suitability_crs}"
                    )

                if not suitability_transform.almost_equals(transform):
                    raise ValueError(
                        "YXX and suitability raster transforms differ for "
                        f"scenario={scenario.output_tag}, crop={crop_type}"
                    )

            if har_mask.shape != yield_shape:
                raise ValueError(
                    "Baseline harvested area and future yield raster "
                    f"shapes differ for crop={crop_type}, "
                    f"scenario={scenario.output_tag}: "
                    f"{har_mask.shape} vs {yield_shape}. "
                    "The harvested-area raster must be aligned or "
                    "resampled before multiplication."
                )

            if area_pixel_ha.shape != yield_shape:
                raise ValueError(
                    "Pixel-area and future yield raster shapes differ "
                    f"for scenario={scenario.output_tag}: "
                    f"{area_pixel_ha.shape} vs {yield_shape}"
                )

            if crop_type not in conversion_factors:
                logger.warning(
                    "Missing conversion factor for crop=%s; "
                    "skipping scenario=%s",
                    crop_type,
                    scenario.output_tag,
                )
                continue

            scale_factor = 0.001 / conversion_factors[crop_type]

            # ---------------------------------------------------------
            # 1. YXX-based potential yield
            # ---------------------------------------------------------
            future_yield = scale_raster(
                yield_data,
                scale_factor,
            )

            # Restrict future yield to the current harvested footprint.
            future_yield_on_current_area = np.where(
                har_mask > 0,
                future_yield,
                0,
            )

            # Potential production on the current harvested area.
            potential_production = (
                future_yield_on_current_area * har_mask
            )

            # ---------------------------------------------------------
            # 2. Optional suitability-adjusted calculation
            # ---------------------------------------------------------
            potential_production_suitability = None

            if suitability_data is not None:
                future_yield_suitability = (
                    scale_raster_with_suitability(
                        yield_data,
                        scale_factor,
                        suitability_data,
                    )
                )

                potential_production_suitability = (
                    future_yield_suitability * area_pixel_ha
                )

            # ---------------------------------------------------------
            # 3. Zonal statistics
            # ---------------------------------------------------------
            crop_results = mode_results.setdefault(
                crop_type,
                {},
            )

            for zone_name, vector in iter_processing_zones(
                zone_cfg,
                list_countries,
                country_boundaries,
                crop_type,
            ):
                zone_metrics = crop_results.setdefault(
                    zone_name,
                    {},
                )

                # Always calculate YXX-based production when YXX is present.
                stats_prod = compute_zonal_sum(
                    vector,
                    potential_production,
                    transform,
                    nodata=0,
                    name_field=zone_cfg.name_field,
                    code_field=zone_cfg.code_field,
                )

                zone_metrics[scenario_prod_col] = stats_to_value(
                    stats_prod,
                    zone_cfg.level,
                    zone_cfg.name_field,
                    zone_cfg.code_field,
                )

                # Calculate suitability-adjusted production only when
                # a matching suitability raster exists.
                if potential_production_suitability is not None:
                    stats_prod_suitability = compute_zonal_sum(
                        vector,
                        potential_production_suitability,
                        transform,
                        nodata=0,
                        name_field=zone_cfg.name_field,
                        code_field=zone_cfg.code_field,
                    )

                    zone_metrics[scenario_prod_sx_col] = stats_to_value(
                        stats_prod_suitability,
                        zone_cfg.level,
                        zone_cfg.name_field,
                        zone_cfg.code_field,
                    )

    # Remove duplicates while retaining insertion order.
    potential_value_columns = list(
        dict.fromkeys(potential_value_columns)
    )

    return results_pot, potential_value_columns, scenarios

# =============================================================================
# Dataframe Transformation Functions
# =============================================================================


def build_actual_table(df_pivot: pd.DataFrame) -> pd.DataFrame:
    """Reshape actual RES06 values into a unified zone/crop DataFrame.

    Supports GAEZ V5 RES06 filenames such as:

        GAEZ-V5.RES06-HAR.BRL.WSI.tif
        GAEZ-V5.RES06-PRD.BRL.WSR.tif

    where:
        RES06-HAR = actual harvested area
        RES06-PRD = actual production
        WSI       = irrigated
        WSR       = rainfed
    """

    irr, rf = split_by_water(df_pivot)

    def _extract_metric(
        df: pd.DataFrame,
        dataset_pattern: str,
        col_name: str,
    ) -> pd.DataFrame:
        """Extract one metric from the pivot table using RES06 dataset code."""
        file_index = df.index.get_level_values("file")

        mask = file_index.str.contains(
            dataset_pattern,
            case=False,
            regex=False,
            na=False,
        )

        subset = df.loc[mask, [col_name]]

        if subset.empty:
            logger.warning(
                "No rows found for dataset pattern '%s' and column '%s'",
                dataset_pattern,
                col_name,
            )

        return rename_crop_index(subset)

    rf_har = _extract_metric(
        rf,
        "RES06-HAR",
        "Actual_Area_Harvested_2020_rainfed (ha)",
    )

    irr_har = _extract_metric(
        irr,
        "RES06-HAR",
        "Actual_Area_Harvested_2020_irrigated (ha)",
    )

    rf_prod = _extract_metric(
        rf,
        "RES06-PRD",
        "Actual_Production_2020_rainfed (t)",
    )

    irr_prod = _extract_metric(
        irr,
        "RES06-PRD",
        "Actual_Production_2020_irrigated (t)",
    )

    merged = pd.concat(
        [
            rf_har,
            irr_har,
            rf_prod,
            irr_prod,
        ],
        axis=1,
    )

    merged["Actual_Yield_2020_rainfed (t/ha)"] = (
        merged["Actual_Production_2020_rainfed (t)"]
        / merged["Actual_Area_Harvested_2020_rainfed (ha)"]
    )

    merged["Actual_Yield_2020_irrigated (t/ha)"] = (
        merged["Actual_Production_2020_irrigated (t)"]
        / merged["Actual_Area_Harvested_2020_irrigated (ha)"]
    )

    return merged


def build_final_table(
    merged_actual: pd.DataFrame,
    df_potential_pivot: pd.DataFrame,
    scenarios: list[PotentialScenario],
) -> pd.DataFrame:
    """Merge available future potential metrics with actual values.

    YXX-based production is handled independently of optional
    suitability-adjusted production.
    """

    irr, rf = split_by_water(df_potential_pivot)

    irr = rename_crop_index(irr)
    rf = rename_crop_index(rf)

    merged = merged_actual.copy()

    water_frames = {
        "rainfed": rf,
        "irrigated": irr,
    }

    for scenario in scenarios:
        mode_long_key = scenario.water_long_key
        src_df = water_frames[mode_long_key]

        har_col = (
            f"Actual_Area_Harvested_2020_"
            f"{mode_long_key} (ha)"
        )

        prod_col = (
            f"Potential_Production_{mode_long_key}_"
            f"{scenario.output_tag} (t)"
        )

        prod_sx_col = (
            f"Potential_Production_{mode_long_key}_"
            f"{scenario.output_tag}_"
            f"{config.SUITABILITY_DATASET} (t)"
        )

        yield_col = (
            f"Potential_Yield_{mode_long_key}_"
            f"{scenario.output_tag} (t/ha)"
        )

        yield_sx_col = (
            f"Potential_Yield_{mode_long_key}_"
            f"{scenario.output_tag}_"
            f"{config.SUITABILITY_DATASET} (t/ha)"
        )

        if har_col not in merged.columns:
            logger.warning(
                "Harvested-area column is unavailable: %s; "
                "skipping scenario=%s",
                har_col,
                scenario.output_tag,
            )
            continue

        scenario_df = src_df.reindex(merged.index)

        harvested_area = merged[har_col].replace(
            0,
            np.nan,
        )

        # -------------------------------------------------
        # Regular YXX-based production and yield
        # -------------------------------------------------
        if (
            prod_col in scenario_df.columns
            and scenario_df[prod_col].notna().any()
        ):
            merged[prod_col] = scenario_df[prod_col]

            merged[yield_col] = (
                merged[prod_col] / harvested_area
            )
        else:
            logger.warning(
                "No valid YXX-based production values for "
                "scenario=%s, water=%s",
                scenario.output_tag,
                mode_long_key,
            )

        # -------------------------------------------------
        # Optional suitability-adjusted production and yield
        # -------------------------------------------------
        if (
            prod_sx_col in scenario_df.columns
            and scenario_df[prod_sx_col].notna().any()
        ):
            merged[prod_sx_col] = scenario_df[
                prod_sx_col
            ]

            merged[yield_sx_col] = (
                merged[prod_sx_col] / harvested_area
            )
        else:
            logger.info(
                "No suitability-adjusted values for "
                "scenario=%s, water=%s",
                scenario.output_tag,
                mode_long_key,
            )

    return merged

def normalise_crop_code(crop: str) -> str:
    crop = crop.strip().lower()

    return config.CROP_CODE_MAPPING.get(
        crop,
        crop,
    )


def normalise_crop_selection(
    crop_selection: dict[str, list[str]],
) -> dict[str, list[str]]:
    return {
        country: [
            normalise_crop_code(crop)
            for crop in crops
        ]
        for country, crops in crop_selection.items()
    }

def normalise_filter(
    values: Iterable[str] | None,
) -> set[str] | None:
    """Normalise optional command-line scenario filters."""

    if values is None:
        return None

    cleaned = {
        str(value).strip().upper()
        for value in values
        if str(value).strip()
    }

    return cleaned or None

# =============================================================================
# Execution Control
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Directory containing 'Input_data/' (default: working directory)",
    )

    boundary_group = parser.add_argument_group("boundary layer")
    boundary_group.add_argument(
        "--boundary-preset",
        choices=sorted(config.BOUNDARY_PRESETS),
        default=config.DEFAULT_BOUNDARY_PRESET,
        help="Built-in boundary source selection",
    )
    boundary_group.add_argument(
        "--boundary-path",
        type=Path,
        default=None,
        help="Custom boundary vector file path",
    )
    boundary_group.add_argument(
        "--admin-level",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="Admin level for custom boundary layer (0, 1, 2)",
    )
    boundary_group.add_argument(
        "--country-field",
        default=None,
        help="Field used to filter by country in custom vector",
    )
    boundary_group.add_argument(
        "--name-field",
        default=None,
        help="Sub-national unit name field",
    )
    boundary_group.add_argument(
        "--code-field",
        default=None,
        help="Sub-national unit code field",
    )
    zone_group = parser.add_argument_group("zonal boundary mode")
    zone_group.add_argument(
        "--zone-mode",
        choices=("admin", "watershed"),
        default="admin",
        help=(
            "Zonal boundary mode. Use 'admin' for country/admin boundaries "
            "and 'watershed' for HydroSHEDS/HydroBASINS-style watershed polygons."
        ),
    )
    zone_group.add_argument(
        "--watershed-path",
        type=Path,
        default=None,
        help="Path to watershed boundary vector, e.g. HydroBASINS level 10 shapefile/GeoPackage.",
    )
    zone_group.add_argument(
        "--watershed-level",
        type=int,
        default=10,
        help="Watershed level label used in output file naming, e.g. 10 for HydroBASINS level 10.",
    )
    zone_group.add_argument(
        "--watershed-id-field",
        default="HYBAS_ID",
        help="Unique watershed identifier field. Default: HYBAS_ID.",
    )
    zone_group.add_argument(
        "--watershed-name-field",
        default=None,
        help="Optional watershed name field if available.",
    )
    zone_group.add_argument(
        "--watershed-country-field",
        default=None,
        help=(
            "Optional country field in the watershed layer. "
            "If provided, watersheds can be filtered by selected countries."
        ),
    )
    scenario_group = parser.add_argument_group("future potential scenarios")

    scenario_group.add_argument(
        "--climate-windows",
        nargs="*",
        default=None,
        help=(
            "Future climate windows to process, for example FP2030 FP2050. "
            "If omitted, all discovered windows are processed."
        ),
    )

    scenario_group.add_argument(
        "--ssps",
        nargs="*",
        default=None,
        help=(
            "SSPs to process, for example SSP126 SSP370 SSP585. "
            "If omitted, all discovered SSPs are processed."
        ),
    )

    scenario_group.add_argument(
        "--climate-products",
        nargs="*",
        default=None,
        help=(
            "Climate products to process, for example ENSEMBLE. "
            "If omitted, all discovered products are processed."
        ),
    )

    scenario_group.add_argument(
        "--managements",
        nargs="*",
        default=None,
        help=(
            "Management classes to process, for example HILM HRLM. "
            "If omitted, all available supported managements are processed."
        ),
    )

    crop_group = parser.add_argument_group("country/crop selection")
    crop_group.add_argument(
        "--countries",
        nargs="*",
        default=config.COUNTRIES_SUBSET or None,
        help="Subset of countries to process",
    )
    crop_group.add_argument(
        "--crops",
        nargs="*",
        default=None,
        help="Explicit crop codes to run for selected countries",
    )
    crop_group.add_argument(
        "--crop-map",
        type=Path,
        default=None,
        help="JSON file defining custom {country: [crops]} mapping",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug-level logging"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    paths = config.Paths(args.base_dir)
    zone_cfg = resolve_zone_config(args, paths)
    logger.info("Zonal boundary mode: %s", zone_cfg.mode)
    logger.info("Boundary layer loaded: %s", zone_cfg.path)

    list_countries = normalise_crop_selection(
        build_crop_selection(
            args.countries,
            args.crops,
            args.crop_map,
        )
    )

    unique_crop_types = sorted(
        {crop for crops in list_countries.values() for crop in crops}
    )
    logger.info("Target Countries: %s", sorted(list_countries))
    logger.info("Target Crops: %s", unique_crop_types)

    # Load boundaries once and group by country for high-performance lookup
    boundaries_gdf = gpd.read_file(zone_cfg.path)

    if zone_cfg.code_field and zone_cfg.code_field not in boundaries_gdf.columns:
        raise ValueError(
            f"Watershed/admin code field '{zone_cfg.code_field}' not found in boundary layer"
        )

    if zone_cfg.name_field and zone_cfg.name_field not in boundaries_gdf.columns:
        raise ValueError(
            f"Boundary name field '{zone_cfg.name_field}' not found in boundary layer"
        )

    if zone_cfg.country_field and zone_cfg.country_field not in boundaries_gdf.columns:
        raise ValueError(
            f"Boundary country field '{zone_cfg.country_field}' not found in boundary layer"
        )

    country_boundaries = _prepare_zone_boundaries(boundaries_gdf, zone_cfg)

    # Execute actual values processing
    results_act, har_layers = compute_actual_values(
        paths, list_countries, country_boundaries, zone_cfg, set(unique_crop_types)
    )
    df_actual_pivot = results_to_dataframe(
        results_act, zone_cfg.level, ACTUAL_VALUE_COLUMNS
    )
    merged_actual = build_actual_table(df_actual_pivot)

    # Execute potential values processing
    # Execute future potential values processing
    results_pot, potential_value_columns, scenarios = compute_potential_values(
        paths=paths,
        unique_crop_types=unique_crop_types,
        list_countries=list_countries,
        country_boundaries=country_boundaries,
        zone_cfg=zone_cfg,
        har_layers=har_layers,
        conversion_factors=config.CONVERSION_FACTORS,
        climate_windows=normalise_filter(args.climate_windows),
        ssps=normalise_filter(args.ssps),
        climate_products=normalise_filter(args.climate_products),
        managements=normalise_filter(args.managements),
    )

    df_potential_pivot = results_to_dataframe(
        results_pot,
        zone_cfg.level,
        potential_value_columns,
    )

    # Merge final table and write output
    merged_final = build_final_table(
        merged_actual,
        df_potential_pivot,
        scenarios,
    )

    window_tag = "-".join(
        sorted({scenario.window for scenario in scenarios})
    )

    ssp_tag = "-".join(
        sorted({scenario.ssp for scenario in scenarios})
    )

    output_name = (
        f"Results_EBRD_future_{window_tag}_{ssp_tag}_"
        f"{zone_cfg.mode}_level{zone_cfg.level}.csv"
    )
    merged_final.to_csv(output_name, index=True, encoding="utf-8")
    logger.info("Successfully wrote output to %s", output_name)


if __name__ == "__main__":
    main()
