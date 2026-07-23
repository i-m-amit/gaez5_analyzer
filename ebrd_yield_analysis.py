#!/usr/bin/env python
"""EBRD crop yield / production zonal-statistics workflow.

Workflow:
    1. Priority crops per country (default: ``config.LIST_COUNTRIES``, but
       can be overridden per-run with ``--crops`` or ``--crop-map``).
    2. Zonal sum of actual 2020 Production and Harvested Area rasters
       (irrigated + rainfed), per country/region, against a configurable
       boundary layer (BNDA, GAUL level 1, GAUL level 2, or any other
       polygon layer — see ``--boundary-preset``/``--boundary-path``).
    3. Zonal sum of potential production (from GAEZ yx/sx2 layers), with
       and without the sx2 suitability adjustment, masked to actual
       harvested area.
    4. Merge actual + potential results and derive yield columns.
    5. Export to CSV.

Run with ``python ebrd_yield_analysis.py --help`` for options.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional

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

POTENTIAL_VALUE_COLUMNS = [
    "Potential_Production_rainfed (t)",
    "Potential_Production_irrigated (t)",
    "Potential_Production_rainfed_VS_S_MS (t)",
    "Potential_Production_irrigated_VS_S_MS (t)",
]


def select_countries(
    all_countries: dict[str, list[str]], subset: Optional[list[str]]
) -> dict[str, list[str]]:
    """Return the requested subset of countries, or all of them if none given."""
    if not subset:
        return dict(all_countries)
    missing = [c for c in subset if c not in all_countries]
    if missing:
        raise ValueError(f"Unknown countries in subset: {missing}")
    return {c: all_countries[c] for c in subset}


def build_crop_selection(
    countries_subset: Optional[list[str]],
    crops_override: Optional[list[str]],
    crop_map_path: Optional[Path],
) -> dict[str, list[str]]:
    """Build the working ``{country: [crop_code, ...]}`` map for this run.

    This is what decouples crop selection from the hardcoded per-country
    top-3 priority list. Precedence (first one given wins):

    1. ``crop_map_path``: a JSON file of ``{country: [crop_code, ...]}``,
       fully custom — country names don't need to appear in
       ``config.LIST_COUNTRIES`` at all (useful once you're driving country
       selection off a GAUL boundary layer rather than the curated list).
    2. ``crops_override`` + ``countries_subset``: apply the exact same crop
       list to every named country, bypassing the curated priority list
       entirely.
    3. Default: ``config.LIST_COUNTRIES``, optionally filtered down to
       ``countries_subset``.
    """
    if crop_map_path is not None:
        with open(crop_map_path, encoding="utf-8") as f:
            crop_map: dict[str, list[str]] = json.load(f)
        if countries_subset:
            missing = [c for c in countries_subset if c not in crop_map]
            if missing:
                raise ValueError(f"Countries missing from --crop-map: {missing}")
            crop_map = {c: crop_map[c] for c in countries_subset}
        return crop_map

    if crops_override is not None:
        if not countries_subset:
            raise ValueError(
                "--crops requires --countries to specify which countries to run"
            )
        return {country: list(crops_override) for country in countries_subset}

    return select_countries(config.LIST_COUNTRIES, countries_subset)


def resolve_boundary_config(
    args: argparse.Namespace, paths: config.Paths
) -> config.BoundaryConfig:
    """Resolve the boundary layer to use: a custom path (fully specified via
    ``--boundary-path``/``--admin-level``/``--country-field``/etc.), or one
    of the built-in presets (``--boundary-preset``, e.g. ``gaul_l1``).
    """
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


def compute_actual_values(
    paths: config.Paths,
    list_countries: dict[str, list[str]],
    boundaries: gpd.GeoDataFrame,
    boundary_cfg: config.BoundaryConfig,
) -> tuple[dict[str, Any], dict[tuple[str, str], np.ndarray]]:
    """Zonal sums of actual 2020 production & harvested area, by country.

    Returns
    -------
    results_act:
        ``{water: {file: {country: {metric: value}}}}``, ready for
        ``results_to_dataframe``.
    har_layers:
        ``{(water_key, crop_type): harvested_area_raster}``, needed by
        ``compute_potential_values`` to mask out pixels with no actual
        harvested area. Keyed by ``(water_key, crop_type)`` rather than a
        reconstructed filename string (the original script rebuilt the
        filename as ``f'{key}_{crop_type}_2020_har.tif'``, which silently
        breaks if the naming convention ever changes).
    """
    results_act: dict[str, Any] = {}
    har_layers: dict[tuple[str, str], np.ndarray] = {}

    for irrigated in (False, True):
        key, long_key = ("irr", "irrigated") if irrigated else ("rf", "rainfed")
        folder = paths.actual(irrigated)

        logger.info("Computing actual values: %s case", long_key)
        file_list = sorted(p.name for p in folder.iterdir() if p.is_file())
        if not file_list:
            raise FileNotFoundError(f"No raster files found in {folder}")

        dicts_har_prd: dict[str, dict[str, Any]] = {}
        for file_name in file_list:
            crop_type = file_name.split("_")[0]
            is_harvested_area = "har" in file_name
            value_name = (
                f"Actual_Area_Harvested_2020_{long_key} (ha)"
                if is_harvested_area
                else f"Actual_Production_2020_{long_key} (t)"
            )
            logger.debug("  %s (%s)", file_name, long_key)

            with rasterio.open(folder / file_name) as src:
                raster_data = src.read(1)
                transform = src.transform

            output_raster = scale_raster(raster_data, scale_factor=1000)

            if is_harvested_area:
                har_layers[(key, crop_type)] = output_raster

            dicts_countries: dict[str, dict[str, Any]] = {}
            for country, crops in list_countries.items():
                if crop_type not in crops:
                    continue
                vector = boundaries[boundaries[boundary_cfg.country_field] == country]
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

        results_act[key] = dicts_har_prd

    return results_act, har_layers


def compute_potential_values(
    paths: config.Paths,
    unique_crop_types: list[str],
    list_countries: dict[str, list[str]],
    boundaries: gpd.GeoDataFrame,
    boundary_cfg: config.BoundaryConfig,
    har_layers: dict[tuple[str, str], np.ndarray],
    conversion_factors: dict[str, float],
) -> dict[str, Any]:
    """Zonal sums of potential production, with and without the sx2
    suitability adjustment, by country.

    Behaviour changes vs. the original script, worth flagging explicitly
    rather than fixing silently:

    1. Zonal sums use exactextract (see ``zonal_stats_utils.compute_zonal_sum``)
       instead of rasterstats, so there's no ``all_touched`` flag anymore —
       exactextract weights each pixel by its fractional coverage instead
       of making a binary in/out decision.
    2. Performance: in the original, ``output_raster``/``output_raster_sx2``/
       ``pot_prod``/``pot_prod_sx2`` were recomputed inside the per-country
       loop even though none of them depend on ``country`` — only on
       ``crop_type``/``key``. Here they're computed once per crop and
       reused across countries.
    3. Two open logic gaps from the original script are preserved as
       TODOs rather than resolved, since the correct behaviour is a
       domain decision:
         a. The potential area associated with the sx2-adjusted
            production (``pot_prod_sx2``) is computed but never saved.
         b. The sx2-adjusted potential yield (computed in ``main()``) is
            divided by *actual* harvested area; the original author's own
            comment says it should instead be divided by the *potential*
            area: ``sum(yx * sx * area) / sum(area)``.
       (The original script had these two notes typed directly as bare
       Italian text in the middle of executable code — not as comments —
       which is a ``SyntaxError``/``NameError`` waiting to happen the
       moment either code path actually runs.)
    """
    with rasterio.open(paths.area_pixel) as src:
        area_pixel_ha = src.read(1) * 100  # km^2 -> ha

    results_pot: dict[str, Any] = {}

    for irrigated in (False, True):
        key, long_key = ("irr", "irrigated") if irrigated else ("rf", "rainfed")
        folder = paths.potential(irrigated)
        sx2_folder = paths.sx2(irrigated)

        logger.info("Computing potential values: %s case", long_key)
        file_list = sorted(p.name for p in folder.iterdir() if p.is_file())
        sx2_file_list = sorted(p.name for p in sx2_folder.iterdir() if p.is_file())
        if not file_list:
            raise FileNotFoundError(f"No raster files found in {folder}")

        dicts_pot: dict[str, dict[str, Any]] = {}
        for crop_type in unique_crop_types:
            crop_files = [f for f in file_list if crop_type in f]
            sx2_files = [f for f in sx2_file_list if crop_type in f]
            if not crop_files:
                continue
            logger.debug(
                "  %s: crop rasters=%s sx2 rasters=%s", crop_type, crop_files, sx2_files
            )

            rasters_crop: list[np.ndarray] = []
            rasters_sx2: list[np.ndarray] = []
            transform = None
            for file_name in crop_files:
                with rasterio.open(folder / file_name) as src:
                    rasters_crop.append(src.read(1))
                    transform = src.transform
            for file_name in sx2_files:
                with rasterio.open(sx2_folder / file_name) as src:
                    rasters_sx2.append(src.read(1))

            stacked_crop = np.stack(rasters_crop, axis=0)
            yield_data = np.max(stacked_crop, axis=0)
            max_indices = np.argmax(stacked_crop, axis=0)

            stacked_sx2 = np.stack(rasters_sx2, axis=0)
            sx2_data = np.take_along_axis(
                stacked_sx2, max_indices[None, :, :], axis=0
            ).squeeze(0)

            # These four depend only on crop_type/key, so compute once
            # per crop rather than once per country (see docstring, point 2).
            scale_factor = 0.001 / conversion_factors[crop_type]
            output_raster = scale_raster(yield_data, scale_factor)  # t/ha
            output_raster_sx2 = scale_raster_with_suitability(
                yield_data, scale_factor, sx2_data
            )

            har_mask = har_layers[(key, crop_type)]  # ha
            output_raster = np.where(har_mask == 0, 0, output_raster)

            pot_prod = output_raster * har_mask
            pot_prod_sx2 = output_raster_sx2 * area_pixel_ha
            # TODO(sx2 potential area): not tracked yet — see docstring point 3a.

            dicts_countries: dict[str, dict[str, Any]] = {}
            for country, crops in list_countries.items():
                if crop_type not in crops:
                    continue
                vector = boundaries[boundaries[boundary_cfg.country_field] == country]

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
                    f"Potential_Production_{long_key} (t)": stats_to_value(
                        stats_prod,
                        boundary_cfg.admin_level,
                        boundary_cfg.name_field,
                        boundary_cfg.code_field,
                    ),
                    f"Potential_Production_{long_key}_VS_S_MS (t)": stats_to_value(
                        stats_prod_sx2,
                        boundary_cfg.admin_level,
                        boundary_cfg.name_field,
                        boundary_cfg.code_field,
                    ),
                }

            dicts_pot[crop_type] = dicts_countries

        results_pot[key] = dicts_pot

    return results_pot


def build_actual_table(df_pivot: pd.DataFrame) -> pd.DataFrame:
    """Reshape the actual-values pivot table into one row per country/crop,
    with harvested area, production and derived yield as columns."""
    irr, rf = split_by_water(df_pivot)

    irr_har = rename_crop_index(
        irr.loc[irr.index.get_level_values("file").str.contains("har")][
            ["Actual_Area_Harvested_2020_irrigated (ha)"]
        ]
    )
    irr_prod = rename_crop_index(
        irr.loc[irr.index.get_level_values("file").str.contains("prd")][
            ["Actual_Production_2020_irrigated (t)"]
        ]
    )
    rf_har = rename_crop_index(
        rf.loc[rf.index.get_level_values("file").str.contains("har")][
            ["Actual_Area_Harvested_2020_rainfed (ha)"]
        ]
    )
    rf_prod = rename_crop_index(
        rf.loc[rf.index.get_level_values("file").str.contains("prd")][
            ["Actual_Production_2020_rainfed (t)"]
        ]
    )

    merged = pd.concat([rf_har, irr_har, rf_prod, irr_prod], axis=1)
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
    """Merge potential-value columns onto the actual-values table and
    derive potential yield columns."""
    irr, rf = split_by_water(df_potential_pivot)
    irr = rename_crop_index(irr)
    rf = rename_crop_index(rf)

    merged = merged_actual.copy()
    merged["Potential_Production_rainfed (t)"] = rf["Potential_Production_rainfed (t)"]
    merged["Potential_Production_irrigated (t)"] = irr[
        "Potential_Production_irrigated (t)"
    ]
    merged["Potential_Production_rainfed_VS_S_MS (t)"] = rf[
        "Potential_Production_rainfed_VS_S_MS (t)"
    ]
    merged["Potential_Production_irrigated_VS_S_MS (t)"] = irr[
        "Potential_Production_irrigated_VS_S_MS (t)"
    ]

    merged["Potential_Yield_rainfed (t)"] = (
        merged["Potential_Production_rainfed (t)"]
        / merged["Actual_Area_Harvested_2020_rainfed (ha)"]
    )
    merged["Potential_Yield_irrigated (t)"] = (
        merged["Potential_Production_irrigated (t)"]
        / merged["Actual_Area_Harvested_2020_irrigated (ha)"]
    )

    # TODO: per the original author's own note, this should be divided by
    # the *potential* area rather than actual harvested area:
    #   sum(yx * sx * area) / sum(area)
    # Left as-is (matching original runtime behaviour) pending that fix.
    merged["Potential_Yield_rainfed_VS_S_MS (t)"] = (
        merged["Potential_Production_rainfed_VS_S_MS (t)"]
        / merged["Actual_Area_Harvested_2020_rainfed (ha)"]
    )
    merged["Potential_Yield_irrigated_VS_S_MS (t)"] = (
        merged["Potential_Production_irrigated_VS_S_MS (t)"]
        / merged["Actual_Area_Harvested_2020_irrigated (ha)"]
    )
    return merged


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Directory containing 'Input_data/' (default: current working directory)",
    )

    boundary_group = parser.add_argument_group("boundary layer")
    boundary_group.add_argument(
        "--boundary-preset",
        choices=sorted(config.BOUNDARY_PRESETS),
        default=config.DEFAULT_BOUNDARY_PRESET,
        help=(
            "Built-in boundary source: 'bnda_l0' (country only), "
            "'bnda_l1' (BNDA province, default), 'gaul_l1' (GAUL level 1 "
            "province/state), 'gaul_l2' (GAUL level 2 district). "
            "Ignored if --boundary-path is given."
        ),
    )
    boundary_group.add_argument(
        "--boundary-path",
        type=Path,
        default=None,
        help="Custom boundary vector file (shapefile/GeoPackage/etc.), overrides --boundary-preset",
    )
    boundary_group.add_argument(
        "--admin-level",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="Required with --boundary-path: 0=country, 1=province/state, 2=district",
    )
    boundary_group.add_argument(
        "--country-field",
        default=None,
        help="Required with --boundary-path: field used to filter to one country",
    )
    boundary_group.add_argument(
        "--name-field",
        default=None,
        help="Required with --boundary-path when --admin-level > 0: sub-national unit name field",
    )
    boundary_group.add_argument(
        "--code-field",
        default=None,
        help="Required with --boundary-path when --admin-level > 0: sub-national unit code field",
    )

    crop_group = parser.add_argument_group("country/crop selection")
    crop_group.add_argument(
        "--countries",
        nargs="*",
        default=config.COUNTRIES_SUBSET or None,
        help="Subset of countries to process (default: all countries in config.LIST_COUNTRIES)",
    )
    crop_group.add_argument(
        "--crops",
        nargs="*",
        default=None,
        help=(
            "Explicit crop codes to run for every country in --countries, bypassing "
            "the curated per-country priority list in config.LIST_COUNTRIES entirely. "
            "Requires --countries."
        ),
    )
    crop_group.add_argument(
        "--crop-map",
        type=Path,
        default=None,
        help=(
            "JSON file of {country: [crop_code, ...]} for full custom control; "
            "takes precedence over --crops and config.LIST_COUNTRIES."
        ),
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
    logger.info(
        "Boundary layer: %s (admin_level=%d, country_field=%r, name_field=%r, code_field=%r)",
        boundary_cfg.path,
        boundary_cfg.admin_level,
        boundary_cfg.country_field,
        boundary_cfg.name_field,
        boundary_cfg.code_field,
    )

    list_countries = build_crop_selection(args.countries, args.crops, args.crop_map)
    unique_crop_types = sorted(
        {crop for crops in list_countries.values() for crop in crops}
    )
    logger.info("Countries: %s", sorted(list_countries))
    logger.info("Crops: %s", unique_crop_types)

    boundaries = gpd.read_file(boundary_cfg.path)

    results_act, har_layers = compute_actual_values(
        paths, list_countries, boundaries, boundary_cfg
    )
    df_actual_pivot = results_to_dataframe(
        results_act, boundary_cfg.admin_level, ACTUAL_VALUE_COLUMNS
    )
    merged_actual = build_actual_table(df_actual_pivot)

    results_pot = compute_potential_values(
        paths,
        unique_crop_types,
        list_countries,
        boundaries,
        boundary_cfg,
        har_layers,
        config.CONVERSION_FACTORS,
    )
    df_potential_pivot = results_to_dataframe(
        results_pot, boundary_cfg.admin_level, POTENTIAL_VALUE_COLUMNS
    )
    merged_final = build_final_table(merged_actual, df_potential_pivot)

    output_name = f"Results_EBRD_rev6_level{boundary_cfg.admin_level}.csv"
    merged_final.to_csv(output_name, index=True, encoding="utf-8")
    logger.info("Wrote results to %s", output_name)


if __name__ == "__main__":
    main()
