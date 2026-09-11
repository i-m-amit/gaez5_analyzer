#!/usr/bin/env python
"""EBRD crop yield / production zonal-statistics workflow."""

from __future__ import annotations

import argparse
import json
import logging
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
    country_field: str|None
    name_field: str|None
    code_field: str|None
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
POTENTIAL_MANAGEMENT_GROUPS = {
    "irr": {"HILM", "LILM"},
    "rf": {"HRLM", "LRLM"},
}

POTENTIAL_VALUE_COLUMNS = [
    col
    for mode in WATER_MODES
    for management in sorted(POTENTIAL_MANAGEMENT_GROUPS[mode.key])
    for col in (
        f"Potential_Production_{mode.long_key}_{management} (t)",
        f"Potential_Production_{mode.long_key}_{management}_{config.SUITABILITY_DATASET} (t)",
    )
]


country_boundaries: dict[str, gpd.GeoDataFrame] = {}

# =============================================================================
# Helper & Configuration Functions
# =============================================================================


def select_countries(
    all_countries: dict[str, list[str]], subset: list[str]|None
) -> dict[str, list[str]]:
    """Return requested subset of countries or all if none specified."""
    if not subset:
        return dict(all_countries)
    missing = set(subset) - set(all_countries)
    if missing:
        raise ValueError(f"Unknown countries in subset: {sorted(missing)}")
    return {c: all_countries[c] for c in subset}


def build_crop_selection(
    countries_subset: list[str]|None,
    crops_override: list[str]|None,
    crop_map_path: Path|None,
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
    root: Path, expected_dataset: str
) -> dict[tuple[str, str], Path]:
    """Build RES05 raster lookup keyed by (crop, management)."""

    lookup: dict[tuple[str, str], Path] = {}

    if not root.exists():
        raise FileNotFoundError(f"RES05 folder not found: {root}")

    for fp in sorted(root.rglob("*.tif")):
        dataset, crop, management = parse_res05_filename(fp)
        if dataset != expected_dataset:
            continue
        crop = crop.lower()
        if crop in config.CROPS_TO_IGNORE:
            continue
        crop = config.CROP_CODE_MAPPING.get(crop, crop)
        key = (crop, management)

        if key in lookup:
            raise ValueError(
                f"Duplicate RES05 raster for crop={crop}* management={management}: "
                f"{lookup[key]} and {fp}"
            )

        lookup[key] = fp

    return lookup


def compute_potential_values(
    paths: config.Paths,
    unique_crop_types: list[str],
    list_countries: dict[str, list[str]],
    country_boundaries: dict[str, gpd.GeoDataFrame],
    zone_cfg: ZoneConfig,
    har_layers: dict[tuple[str, str], np.ndarray],
    conversion_factors: dict[str, float],
) -> dict[str, Any]:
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
        area_pixel_ha = src.read(1) * 100.0  # km2 -> ha

    # Build filename-based lookups once
    yxx_lookup = build_res05_lookup(paths.yxx_root, "RES05-YXX")
    suitability_lookup = build_res05_lookup(
        paths.suitability_root, f"RES05-{config.SUITABILITY_DATASET}"
    )

    results_pot: dict[str, Any] = {}

    for mode in WATER_MODES:
        logger.info("Computing potential values: %s case", mode.long_key)

        valid_managements = sorted(POTENTIAL_MANAGEMENT_GROUPS[mode.key])

        dicts_pot: dict[str, dict[str, Any]] = {}

        for crop_type in unique_crop_types:
            crop_type = crop_type.lower()

            # Actual harvested area doesn't depend on management level, so
            # look it up once per crop/water case rather than once per
            # management. Uses .get() rather than a raw dict index: a crop
            # can be present in the RES05 potential/suitability data but
            # have no matching RES06-HAR raster at all (missing file,
            # naming mismatch, or a crop that's simply not in the actual
            # dataset for this water case) -- skip cleanly with a clear
            # reason instead of crashing the whole run on a KeyError.
            har_mask = har_layers.get((mode.key, crop_type))
            if har_mask is None:
                logger.warning(
                    "No actual harvested area raster found for crop=%r (%s) -- "
                    "skipping potential production for this crop/water "
                    "combination (potential production can't be masked by "
                    "actual harvested area without it).",
                    crop_type,
                    mode.long_key,
                )
                continue

            dicts_zones: dict[str, dict[str, Any]] = {}

            for management in valid_managements:
                yxx_path = yxx_lookup.get((crop_type, management))
                suitability_path = suitability_lookup.get((crop_type, management))

                if yxx_path is None:
                    logger.debug(
                        "Missing YXX raster for crop=%s management=%s",
                        crop_type,
                        management,
                    )
                    continue

                if suitability_path is None:
                    logger.debug(
                        "Missing SX* raster for crop=%s management=%s",
                        crop_type,
                        management,
                    )
                    continue

                logger.debug(
                    "  %s %s %s: yxx=%s sx=%s",
                    crop_type,
                    mode.long_key,
                    management,
                    yxx_path.name,
                    suitability_path.name,
                )

                with rasterio.open(yxx_path) as src:
                    yield_data = src.read(1)
                    transform = src.transform

                with rasterio.open(suitability_path) as src:
                    suitability_data = src.read(1)

                scale_factor = 0.001 / conversion_factors[crop_type]

                # Potential yield, t/ha
                output_raster = scale_raster(yield_data, scale_factor)
                output_raster = np.where(har_mask == 0, 0, output_raster)

                # Suitability-adjusted potential yield
                output_raster_suitability = scale_raster_with_suitability(
                    yield_data,
                    scale_factor,
                    suitability_data,
                )

                # Production based on actual harvested area
                pot_prod = output_raster * har_mask

                # Suitability-adjusted production based on suitable pixel area
                pot_prod_suitability = output_raster_suitability * area_pixel_ha

                prod_col = f"Potential_Production_{mode.long_key}_{management} (t)"
                prod_sx_col = (
                    f"Potential_Production_{mode.long_key}_{management}_"
                    f"{config.SUITABILITY_DATASET} (t)"
                )

                for zone_name, vector in iter_processing_zones(
                    zone_cfg,
                    list_countries,
                    country_boundaries,
                    crop_type,
                ):
                    stats_prod = compute_zonal_sum(
                        vector,
                        pot_prod,
                        transform,
                        nodata=0,
                        name_field=zone_cfg.name_field,
                        code_field=zone_cfg.code_field,
                    )

                    stats_prod_suitability = compute_zonal_sum(
                        vector,
                        pot_prod_suitability,
                        transform,
                        nodata=0,
                        name_field=zone_cfg.name_field,
                        code_field=zone_cfg.code_field,
                    )

                    zone_metrics = dicts_zones.setdefault(zone_name, {})
                    zone_metrics[prod_col] = stats_to_value(
                        stats_prod,
                        zone_cfg.level,
                        zone_cfg.name_field,
                        zone_cfg.code_field,
                    )
                    zone_metrics[prod_sx_col] = stats_to_value(
                        stats_prod_suitability,
                        zone_cfg.level,
                        zone_cfg.name_field,
                        zone_cfg.code_field,
                    )

            if not dicts_zones:
                logger.warning(
                    "No RES05 YXX/SX* raster pairs found for crop=%s, mode=%s",
                    crop_type,
                    mode.long_key,
                )

            dicts_pot[crop_type] = dicts_zones

        results_pot[mode.key] = dicts_pot

    return results_pot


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
    merged_actual: pd.DataFrame, df_potential_pivot: pd.DataFrame
) -> pd.DataFrame:
    """Merge potential-value columns onto actual-values and compute yields.

    Potential production/yield are reported separately per management
    (input) level -- e.g. HRLM and LRLM show up as distinct column pairs
    rather than being collapsed into one "best of" column -- see
    compute_potential_values.
    """
    irr, rf = split_by_water(df_potential_pivot)
    irr = rename_crop_index(irr)
    rf = rename_crop_index(rf)

    merged = merged_actual.copy()
    water_frames = {"rainfed": rf, "irrigated": irr}

    for mode in WATER_MODES:
        src_df = water_frames[mode.long_key]
        har_col = f"Actual_Area_Harvested_2020_{mode.long_key} (ha)"

        for management in sorted(POTENTIAL_MANAGEMENT_GROUPS[mode.key]):
            prod_col = f"Potential_Production_{mode.long_key}_{management} (t)"
            prod_sx_col = (
                f"Potential_Production_{mode.long_key}_{management}_"
                f"{config.SUITABILITY_DATASET} (t)"
            )
            yield_col = f"Potential_Yield_{mode.long_key}_{management} (t/ha)"
            yield_sx_col = (
                f"Potential_Yield_{mode.long_key}_{management}_"
                f"{config.SUITABILITY_DATASET} (t/ha)"
            )

            if not merged.index.equals(src_df.index):
                raise ValueError(
                    f"Index mismatch when merging {prod_col}: "
                    f"{merged.index.names} vs {src_df.index.names}"
                )

            merged[prod_col] = src_df[prod_col]
            merged[prod_sx_col] = src_df[prod_sx_col]
            merged[yield_col] = merged[prod_col] / merged[har_col]
            merged[yield_sx_col] = merged[prod_sx_col] / merged[har_col]

    return merged


# =============================================================================
# Execution Control
# =============================================================================


def parse_args(argv: list[str]|None = None) -> argparse.Namespace:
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


def main(argv: list[str]|None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    paths = config.Paths(args.base_dir)
    zone_cfg = resolve_zone_config(args, paths)
    logger.info("Zonal boundary mode: %s", zone_cfg.mode)
    logger.info("Boundary layer loaded: %s", zone_cfg.path)

    list_countries = build_crop_selection(args.countries, args.crops, args.crop_map)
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
    results_pot = compute_potential_values(
        paths,
        unique_crop_types,
        list_countries,
        country_boundaries,
        zone_cfg,
        har_layers,
        config.CONVERSION_FACTORS,
    )
    df_potential_pivot = results_to_dataframe(
        results_pot, zone_cfg.level, POTENTIAL_VALUE_COLUMNS
    )

    # Merge final table and write output
    merged_final = build_final_table(merged_actual, df_potential_pivot)
    output_name = f"Results_EBRD_rev9_{zone_cfg.mode}_level{zone_cfg.level}.csv"
    merged_final.to_csv(output_name, index=True, encoding="utf-8")
    logger.info("Successfully wrote output to %s", output_name)


if __name__ == "__main__":
    main()
