#!/usr/bin/env python
"""EBRD crop yield / production zonal-statistics workflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional
from typing import cast
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from dataclasses import dataclass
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

POTENTIAL_VALUE_COLUMNS = [
    "Potential_Production_rainfed (t)",
    "Potential_Production_irrigated (t)",
    "Potential_Production_rainfed_VS_S_MS (t)",
    "Potential_Production_irrigated_VS_S_MS (t)",
]





@dataclass(frozen=True)
class WaterMode:
    key: str
    long_key: str
    is_irrigated: bool


WATER_MODES = [
    WaterMode("rf", "rainfed", False),
    WaterMode("irr", "irrigated", True),
]
country_boundaries: dict[str, gpd.GeoDataFrame] = {}

# =============================================================================
# Helper & Configuration Functions
# =============================================================================

def select_countries(
    all_countries: dict[str, list[str]], subset: Optional[list[str]]
) -> dict[str, list[str]]:
    """Return requested subset of countries or all if none specified."""
    if not subset:
        return dict(all_countries)
    missing = set(subset) - set(all_countries)
    if missing:
        raise ValueError(f"Unknown countries in subset: {sorted(missing)}")
    return {c: all_countries[c] for c in subset}


def build_crop_selection(
    countries_subset: Optional[list[str]],
    crops_override: Optional[list[str]],
    crop_map_path: Optional[Path],
) -> dict[str, list[str]]:
    """Build the working ``{country: [crop_code, ...]}`` map for this run."""
    if crop_map_path is not None:
        with open(crop_map_path, encoding="utf-8") as f:
            crop_map: dict[str, list[str]] = json.load(f)
        if countries_subset:
            missing = set(countries_subset) - set(crop_map)
            if missing:
                raise ValueError(f"Countries missing from --crop-map: {sorted(missing)}")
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


def _preindex_boundaries(
    boundaries: gpd.GeoDataFrame, country_field: str
) -> dict[str, gpd.GeoDataFrame]:
    """Group boundary vectors by country once to prevent repetitive slicing inside processing loops."""
    return {
        str(country): cast(gpd.GeoDataFrame, group)
        for country, group in boundaries.groupby(country_field, observed=True)
    }


# =============================================================================
# Computation Pipelines
# =============================================================================

def compute_actual_values(
    paths: config.Paths,
    list_countries: dict[str, list[str]],
    country_boundaries: dict[str, gpd.GeoDataFrame],
    boundary_cfg: config.BoundaryConfig,
) -> tuple[dict[str, Any], dict[tuple[str, str], np.ndarray]]:
    """Zonal sums of actual production and harvested area by country."""
    results_act: dict[str, Any] = {}
    har_layers: dict[tuple[str, str], np.ndarray] = {}

    for mode in WATER_MODES:
        folder = paths.actual(mode.is_irrigated)
        logger.info("Computing actual values: %s case", mode.long_key)

        raster_files = sorted(p for p in folder.iterdir() if p.is_file())
        if not raster_files:
            raise FileNotFoundError(f"No raster files found in {folder}")

        dicts_har_prd: dict[str, dict[str, Any]] = {}

        for filepath in raster_files:
            file_name = filepath.name
            crop_type = file_name.split("_")[0]
            is_harvested_area = "har" in file_name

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
            for country, crops in list_countries.items():
                if crop_type not in crops or country not in country_boundaries:
                    continue

                vector = country_boundaries[country]
                stats = compute_zonal_sum(
                    vector,
                    output_raster,
                    transform,
                    nodata=0,
                    name_field=boundary_cfg.name_field,
                    code_field=boundary_cfg.code_field,
                )
                dicts_countries[country] = {
                    value_name: stats_to_value(
                        stats,
                        boundary_cfg.admin_level,
                        boundary_cfg.name_field,
                        boundary_cfg.code_field,
                    )
                }

            dicts_har_prd[file_name] = dicts_countries

        results_act[mode.key] = dicts_har_prd

    return results_act, har_layers


def compute_potential_values(
    paths: config.Paths,
    unique_crop_types: list[str],
    list_countries: dict[str, list[str]],
    country_boundaries: dict[str, gpd.GeoDataFrame],
    boundary_cfg: config.BoundaryConfig,
    har_layers: dict[tuple[str, str], np.ndarray],
    conversion_factors: dict[str, float],
) -> dict[str, Any]:
    """Zonal sums of potential production with and without suitability adjustments."""
    with rasterio.open(paths.area_pixel) as src:
        area_pixel_ha = src.read(1) * 100.0  # km^2 -> ha

    results_pot: dict[str, Any] = {}

    for mode in WATER_MODES:
        folder = paths.potential(mode.is_irrigated)
        sx2_folder = paths.sx2(mode.is_irrigated)

        logger.info("Computing potential values: %s case", mode.long_key)
        all_files = sorted(p for p in folder.iterdir() if p.is_file())
        all_sx2_files = sorted(p for p in sx2_folder.iterdir() if p.is_file())

        if not all_files:
            raise FileNotFoundError(f"No raster files found in {folder}")

        dicts_pot: dict[str, dict[str, Any]] = {}

        for crop_type in unique_crop_types:
            # Use strict matching instead of simple 'in' search to avoid cross-crop collision
            crop_files = [f for f in all_files if f.name.startswith(f"{crop_type}_") or crop_type in f.name]
            sx2_files = [f for f in all_sx2_files if f.name.startswith(f"{crop_type}_") or crop_type in f.name]

            if not crop_files:
                continue

            logger.debug(
                "  %s: crop rasters=%s sx2 rasters=%s",
                crop_type,
                [f.name for f in crop_files],
                [f.name for f in sx2_files],
            )

            rasters_crop, rasters_sx2 = [], []
            transform = None

            for filepath in crop_files:
                with rasterio.open(filepath) as src:
                    rasters_crop.append(src.read(1))
                    transform = src.transform
            assert transform is not None
            for filepath in sx2_files:
                with rasterio.open(filepath) as src:
                    rasters_sx2.append(src.read(1))

            # Reduce crop rasters by cell-wise maximum
            stacked_crop = np.stack(rasters_crop, axis=0)
            yield_data = np.max(stacked_crop, axis=0)
            max_indices = np.argmax(stacked_crop, axis=0)

            # Extract corresponding suitability index
            stacked_sx2 = np.stack(rasters_sx2, axis=0)
            sx2_data = np.take_along_axis(
                stacked_sx2, max_indices[None, :, :], axis=0
            ).squeeze(0)

            scale_factor = 0.001 / conversion_factors[crop_type]
            output_raster = scale_raster(yield_data, scale_factor)  # t/ha
            output_raster_sx2 = scale_raster_with_suitability(
                yield_data, scale_factor, sx2_data
            )

            # Mask potential yields by actual harvested area layer
            har_mask = har_layers[(mode.key, crop_type)]
            output_raster = np.where(har_mask == 0, 0, output_raster)

            pot_prod = output_raster * har_mask
            pot_prod_sx2 = output_raster_sx2 * area_pixel_ha

            dicts_countries: dict[str, dict[str, Any]] = {}
            for country, crops in list_countries.items():
                if crop_type not in crops or country not in country_boundaries:
                    continue

                vector = country_boundaries[country]
                stats_prod = compute_zonal_sum(
                    vector,
                    pot_prod,
                    transform,
                    nodata=0,
                    name_field=boundary_cfg.name_field,
                    code_field=boundary_cfg.code_field,
                )
                stats_prod_sx2 = compute_zonal_sum(
                    vector,
                    pot_prod_sx2,
                    transform,
                    nodata=0,
                    name_field=boundary_cfg.name_field,
                    code_field=boundary_cfg.code_field,
                )

                dicts_countries[country] = {
                    f"Potential_Production_{mode.long_key} (t)": stats_to_value(
                        stats_prod,
                        boundary_cfg.admin_level,
                        boundary_cfg.name_field,
                        boundary_cfg.code_field,
                    ),
                    f"Potential_Production_{mode.long_key}_VS_S_MS (t)": stats_to_value(
                        stats_prod_sx2,
                        boundary_cfg.admin_level,
                        boundary_cfg.name_field,
                        boundary_cfg.code_field,
                    ),
                }

            dicts_pot[crop_type] = dicts_countries

        results_pot[mode.key] = dicts_pot

    return results_pot


# =============================================================================
# Dataframe Transformation Functions
# =============================================================================

def build_actual_table(df_pivot: pd.DataFrame) -> pd.DataFrame:
    """Reshape actual values pivot table into a unified country/crop DataFrame."""
    irr, rf = split_by_water(df_pivot)

    def _extract_metric(df: pd.DataFrame, file_pattern: str, col_name: str) -> pd.DataFrame:
        mask = df.index.get_level_values("file").str.contains(file_pattern)
        return rename_crop_index(df.loc[mask, [col_name]])

    rf_har = _extract_metric(rf, "har", "Actual_Area_Harvested_2020_rainfed (ha)")
    irr_har = _extract_metric(irr, "har", "Actual_Area_Harvested_2020_irrigated (ha)")
    rf_prod = _extract_metric(rf, "prd", "Actual_Production_2020_rainfed (t)")
    irr_prod = _extract_metric(irr, "prd", "Actual_Production_2020_irrigated (t)")

    merged = pd.concat([rf_har, irr_har, rf_prod, irr_prod], axis=1)

    merged["Actual_Yield_2020_rainfed (t/ha)"] = (
        merged["Actual_Production_2020_rainfed (t)"] / merged["Actual_Area_Harvested_2020_rainfed (ha)"]
    )
    merged["Actual_Yield_2020_irrigated (t/ha)"] = (
        merged["Actual_Production_2020_irrigated (t)"] / merged["Actual_Area_Harvested_2020_irrigated (ha)"]
    )
    return merged


def build_final_table(
    merged_actual: pd.DataFrame, df_potential_pivot: pd.DataFrame
) -> pd.DataFrame:
    """Merge potential-value columns onto actual-values and compute yields."""
    irr, rf = split_by_water(df_potential_pivot)
    irr = rename_crop_index(irr)
    rf = rename_crop_index(rf)

    merged = merged_actual.copy()

    potential_cols = [
        ("Potential_Production_rainfed (t)", rf),
        ("Potential_Production_irrigated (t)", irr),
        ("Potential_Production_rainfed_VS_S_MS (t)", rf),
        ("Potential_Production_irrigated_VS_S_MS (t)", irr),
    ]
    for col_name, src_df in potential_cols:
        merged[col_name] = src_df[col_name]

    # Calculate standard potential yields
    merged["Potential_Yield_rainfed (t)"] = (
        merged["Potential_Production_rainfed (t)"] / merged["Actual_Area_Harvested_2020_rainfed (ha)"]
    )
    merged["Potential_Yield_irrigated (t)"] = (
        merged["Potential_Production_irrigated (t)"] / merged["Actual_Area_Harvested_2020_irrigated (ha)"]
    )

    # Calculate suitability-adjusted potential yields
    merged["Potential_Yield_rainfed_VS_S_MS (t)"] = (
        merged["Potential_Production_rainfed_VS_S_MS (t)"] / merged["Actual_Area_Harvested_2020_rainfed (ha)"]
    )
    merged["Potential_Yield_irrigated_VS_S_MS (t)"] = (
        merged["Potential_Production_irrigated_VS_S_MS (t)"] / merged["Actual_Area_Harvested_2020_irrigated (ha)"]
    )
    return merged


# =============================================================================
# Execution Control
# =============================================================================

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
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


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    paths = config.Paths(args.base_dir)
    boundary_cfg = resolve_boundary_config(args, paths)
    logger.info("Boundary layer loaded: %s", boundary_cfg.path)

    list_countries = build_crop_selection(args.countries, args.crops, args.crop_map)
    unique_crop_types = sorted(
        {crop for crops in list_countries.values() for crop in crops}
    )
    logger.info("Target Countries: %s", sorted(list_countries))
    logger.info("Target Crops: %s", unique_crop_types)

    # Load boundaries once and group by country for high-performance lookup
    boundaries_gdf = gpd.read_file(boundary_cfg.path)
    country_boundaries = _preindex_boundaries(boundaries_gdf, boundary_cfg.country_field)

    # Execute actual values processing
    results_act, har_layers = compute_actual_values(
        paths, list_countries, country_boundaries, boundary_cfg
    )
    df_actual_pivot = results_to_dataframe(
        results_act, boundary_cfg.admin_level, ACTUAL_VALUE_COLUMNS
    )
    merged_actual = build_actual_table(df_actual_pivot)

    # Execute potential values processing
    results_pot = compute_potential_values(
        paths,
        unique_crop_types,
        list_countries,
        country_boundaries,
        boundary_cfg,
        har_layers,
        config.CONVERSION_FACTORS,
    )
    df_potential_pivot = results_to_dataframe(
        results_pot, boundary_cfg.admin_level, POTENTIAL_VALUE_COLUMNS
    )

    # Merge final table and write output
    merged_final = build_final_table(merged_actual, df_potential_pivot)
    output_name = f"Results_EBRD_rev6_level{boundary_cfg.admin_level}.csv"
    merged_final.to_csv(output_name, index=True, encoding="utf-8")
    logger.info("Successfully wrote output to %s", output_name)


if __name__ == "__main__":
    main()
