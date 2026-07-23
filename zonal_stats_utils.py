"""Zonal-statistics helpers: computing sums per country/province and turning
the resulting nested dictionaries into tidy DataFrames.

Zonal sums are computed with exactextract rather than rasterstats. The key
behavioural difference: exactextract's ``sum`` operation multiplies each
pixel by the *fraction* of that pixel covered by the polygon (coverage
fraction), rather than making a binary in/out decision per pixel. This
replaces the ``all_touched`` flag entirely — there's no equivalent knob to
tune because there's no longer a binary include/exclude decision being
made. Results will differ slightly from either the old ``all_touched=True``
or ``all_touched=False`` behaviour, and are generally more accurate for
polygons that are small or irregular relative to the raster's pixel size
(as many ADM1/ADM2 units are, relative to GAEZ's ~5 arcmin grid).

Field names are no longer hardcoded to BNDA's ``ADM1NM``/``ADM1CD``: every
function here takes the relevant field names as parameters (see
``config.BoundaryConfig``), so the same code works against BNDA, GAUL
level 1, GAUL level 2, or any other polygon layer.

This module also replaces two problems in the original script:

1. ``eval_stat`` read a module-level global named ``vector`` instead of
   taking it as a parameter, so its behaviour silently depended on
   whichever loop had last assigned that global. ``stats_to_value`` below
   takes the exactextract result DataFrame explicitly instead.
2. The flatten-dict-into-DataFrame-then-pivot logic was duplicated
   verbatim for the actual-values workflow and the potential-values
   workflow. ``results_to_dataframe`` replaces both copies.
"""
from __future__ import annotations

from typing import Any, Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource
from rasterio.transform import array_bounds


def compute_zonal_sum(
    vector: gpd.GeoDataFrame,
    raster: np.ndarray,
    transform: Affine,
    nodata: float,
    name_field: Optional[str] = None,
    code_field: Optional[str] = None,
) -> pd.DataFrame:
    """Zonal sum of ``raster`` for each feature in ``vector``, via exactextract.

    Returns one row per feature, with a ``sum`` column plus ``name_field``/
    ``code_field`` if given (carried through via ``include_cols`` so callers
    don't need to re-align rows by position). Pass ``name_field``/
    ``code_field`` as ``None`` for country-level (admin_level 0) boundaries
    that have no sub-national breakdown to carry through.
    """
    height, width = raster.shape
    xmin, ymin, xmax, ymax = array_bounds(height, width, transform)
    crs_wkt = vector.crs.to_wkt() if vector.crs is not None else None

    raster_source = NumPyRasterSource(
        raster, xmin, ymin, xmax, ymax, nodata=nodata, srs_wkt=crs_wkt
    )
    include_cols = [f for f in (name_field, code_field) if f and f in vector.columns]

    return exact_extract(raster_source, vector, ["sum"], include_cols=include_cols, output="pandas")


def stats_to_value(
    stats: pd.DataFrame,
    admin_level: int,
    name_field: Optional[str] = None,
    code_field: Optional[str] = None,
) -> Union[float, dict[str, list[Any]]]:
    """Convert an exactextract result DataFrame into a single float
    (admin_level 0, or a single-feature result) or a
    ``{region_name: [sum, region_code]}`` dict (admin_level 1 or 2, multiple
    features).

    Direct, global-free replacement for the original ``eval_stat``.
    """
    if admin_level == 0 or len(stats) == 1:
        return float(stats["sum"].iloc[0])

    if name_field is None or code_field is None:
        raise ValueError("name_field and code_field are required when admin_level > 0")

    records = stats.to_dict(orient="records")
    return {r[name_field]: [r["sum"], r[code_field]] for r in records}


def rename_crop_index(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the raw filename index down to its 3-letter crop code."""
    new_index = df.index.get_level_values("file").str[:3]
    df = df.reset_index(level="file", drop=True)
    df = df.set_index(new_index, append=True)
    return df.rename_axis(index={"file": "Name_Crop"})


def results_to_dataframe(
    nested_results: dict[str, dict[str, dict[str, dict[str, Any]]]],
    admin_level: int,
    value_columns: list[str],
) -> pd.DataFrame:
    """Flatten a ``{water: {file: {country: {metric: value}}}}`` structure
    into a tidy, pivoted DataFrame.

    Replaces two nearly-identical flatten/pivot blocks in the original
    script (one for actual values, one for potential values). Sub-national
    rows use generic ``Region``/``RegionCode`` columns regardless of
    whether the boundary layer represents provinces (GAUL level 1 / BNDA
    ADM1) or districts (GAUL level 2) — the original's ``Province``/
    ``ADM1CD`` names assumed one specific level.
    """
    flat_rows: list[dict[str, Any]] = []
    has_subnational = admin_level > 0

    for water, files in nested_results.items():
        for file_name, countries in files.items():
            for country, metrics in countries.items():
                for metric, value in metrics.items():
                    if isinstance(value, float) or value is None:
                        flat_rows.append(
                            {"Country_name": country, "water": water, "file": file_name, metric: value}
                        )
                    else:
                        for region, (stat_value, region_code) in value.items():
                            flat_rows.append(
                                {
                                    "Country_name": country,
                                    "water": water,
                                    "file": file_name,
                                    "Region": region,
                                    "RegionCode": region_code,
                                    metric: stat_value,
                                }
                            )

    df = pd.DataFrame(flat_rows).fillna(-1)

    index_cols = (
        ["Country_name", "water", "file", "Region", "RegionCode"]
        if has_subnational
        else ["Country_name", "water", "file"]
    )
    pivoted = df.pivot_table(index=index_cols, values=value_columns, aggfunc="max")
    return pivoted.replace(-1, np.nan)


def split_by_water(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a pivoted DataFrame into (irrigated, rainfed), dropping the
    now-redundant 'water' index level."""
    irr = df.loc[df.index.get_level_values("water") == "irr"].reset_index(level="water", drop=True)
    rf = df.loc[df.index.get_level_values("water") == "rf"].reset_index(level="water", drop=True)
    return irr, rf
