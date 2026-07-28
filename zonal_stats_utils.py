"""Zonal-statistics helpers for exactextract-based crop yield workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, TypeAlias, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource
from rasterio.transform import array_bounds


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

ScalarStatValue: TypeAlias = float
RegionCode: TypeAlias = Any
RegionName: TypeAlias = str

RegionalStatValue: TypeAlias = dict[RegionName, tuple[float, RegionCode]]
StatValue: TypeAlias = ScalarStatValue | RegionalStatValue | None

MetricName: TypeAlias = str
CountryOrZoneName: TypeAlias = str
FileName: TypeAlias = str
WaterKey: TypeAlias = str

MetricDict: TypeAlias = dict[MetricName, StatValue]
CountryResults: TypeAlias = dict[CountryOrZoneName, MetricDict]
FileResults: TypeAlias = dict[FileName, CountryResults]
NestedResults: TypeAlias = dict[WaterKey, FileResults]


# ---------------------------------------------------------------------------
# Zonal statistics
# ---------------------------------------------------------------------------

def compute_zonal_sum(
    vector: gpd.GeoDataFrame,
    raster: np.ndarray[Any, Any],
    transform: Affine,
    nodata: float,
    name_field: Optional[str] = None,
    code_field: Optional[str] = None,
) -> pd.DataFrame:
    """Compute zonal sum of a raster for each polygon feature.

    Uses exactextract, which weights raster cells by polygon coverage fraction.
    """

    height, width = raster.shape
    xmin, ymin, xmax, ymax = array_bounds(height, width, transform)

    crs_wkt: Optional[str] = (
        vector.crs.to_wkt()
        if vector.crs is not None
        else None
    )

    raster_source = NumPyRasterSource(
        raster,
        xmin,
        ymin,
        xmax,
        ymax,
        nodata=nodata,
        srs_wkt=crs_wkt,
    )

    include_cols: list[str] = [
        field
        for field in (name_field, code_field)
        if field is not None and field in vector.columns
    ]

    result = exact_extract(
        raster_source,
        vector,
        ["sum"],
        include_cols=include_cols,
        output="pandas",
    )

    return cast(pd.DataFrame, result)


def stats_to_value(
    stats: pd.DataFrame,
    admin_level: int,
    name_field: Optional[str] = None,
    code_field: Optional[str] = None,
) -> StatValue:
    """Convert exactextract output into scalar or region-level dictionary.

    For admin-level 0, alwasy returns a float.

    For admin-level > 0 (including watershed-style layers, e.g. HydroBASINS
    level 10), *always* returns the region-keyed dict form:

        {
            "region_or_watershed_name": (sum_value, region_code)
        }
        -- even when only one feature happened to match. This used to collapse
        to a bare float whenever ``len(stats) == 1``, regardless of
        ``admin_level``. That was a real bug: ``results_to_dataframe`` decides
        once per run whether to expect ``Region``/``RegionCode`` columns based
        on ``admin_level > 0``, but was fed a mix of dict-valued rows (2+
        features) and float-valued rows (exactly 1 feature) for the *same*
        admin_level. The float rows ended up with ``NaN`` in ``Region``/
        ``RegionCode`` once flattened into a DataFrame, and ``pivot_table``'s
        underlying ``groupby`` drops ``NaN`` index keys by default -- so any
        zone that happened to intersect exactly one sub-unit silently vanished
        from the final output. This is far more likely to trigger with
        fine-grained watershed polygons than with admin provinces, but isn't
        watershed-specific. If ``name_field`` is ``None`` (baseline watershed
        layers often only have an ID, not a readable name), ``code_field`` is
        used as the display name too.
    Notes
    -----
    This function is intentionally compatible with watershed levels such as
    HydroBASINS level 10. Any level > 0 is treated as a multi-zone output,
    provided at least ``code_field`` is available.
    """

    if "sum" not in stats.columns:
        raise ValueError("Expected 'sum' column in exactextract output.")

    if len(stats) == 0:
        return None

    if admin_level == 0:
        value = stats["sum"].iloc[0]
        return float(value) if pd.notna(value) else 0.0

    if code_field is None:
        raise ValueError(
            "code_field are required for multi-feature outputs."
        )

    if name_field is not None and name_field not in stats.columns:
        raise ValueError(f"name_field '{name_field}' not found in stats output.")

    if code_field not in stats.columns:
        raise ValueError(f"code_field '{code_field}' not found in stats output.")

    output: RegionalStatValue = {}

    for record in stats.to_dict(orient="records"):
        region_code = record[code_field]
        region_name_raw = record[name_field] if name_field is not None else region_code
        stat_raw = record["sum"]

        region_name = str(region_name_raw)
        stat_value = float(stat_raw) if pd.notna(stat_raw) else 0.0

        output[region_name] = (stat_value, region_code)

    return output


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

def crop_from_file_name(file_name: str) -> str:
    """Extract crop code from old and new filename formats.

    Supported examples
    ------------------
    Old format:
        brl_har.tif
        brl_prd.tif

    New RES06 actual format:
        GAEZ-V5.RES06-HAR.BRL.WSI.tif
        GAEZ-V5.RES06-PRD.BRL.WSR.tif

    New RES05 potential/suitability format:
        GAEZ-V5.RES05-YXX.HP0120.AGERA5.HIST.BRL.HILM.tif
        GAEZ-V5.RES05-SX2.HP0120.AGERA5.HIST.BRL.HILM.tif
    """

    stem = Path(file_name).stem

    if stem.startswith("GAEZ-V5."):
        parts = stem.split(".")

        if len(parts) >= 4 and parts[1].upper().startswith("RES06-"):
            return parts[2].lower()

        if len(parts) >= 7 and parts[1].upper().startswith("RES05-"):
            return parts[-2].lower()

    return stem.split("_")[0].lower()


def rename_crop_index(df: pd.DataFrame) -> pd.DataFrame:
    """Replace raw filename index level with a crop-code index level.

    Input index must contain a level named ``file``.
    """

    if "file" not in df.index.names:
        raise ValueError("Expected DataFrame index to contain a 'file' level.")

    file_values = df.index.get_level_values("file")

    crop_codes = pd.Index(
        [crop_from_file_name(str(file_name)) for file_name in file_values],
        name="Name_Crop",
    )

    output = df.reset_index(level="file", drop=True)
    output = output.set_index(crop_codes, append=True)

    return output


# ---------------------------------------------------------------------------
# Nested results to DataFrame
# ---------------------------------------------------------------------------

def results_to_dataframe(
    nested_results: NestedResults,
    admin_level: int,
    value_columns: list[str],
) -> pd.DataFrame:
    """Flatten nested zonal-stat result dictionaries into a pivoted DataFrame.

    Expected structure
    ------------------
    {
        water: {
            file: {
                country_or_zone: {
                    metric: value
                }
            }
        }
    }

    ``value`` may be:
        - float
        - None
        - dict[str, tuple[float, region_code]]

    This function remains compatible with:
        - admin level 0, 1, 2
        - watershed level 10 or similar
    """

    flat_rows: list[dict[str, Any]] = []
    has_subnational = admin_level > 0

    for water, files in nested_results.items():
        for file_name, zone_results in files.items():
            for zone_name, metrics in zone_results.items():
                for metric, value in metrics.items():

                    if value is None or isinstance(value, float):
                        flat_rows.append(
                            {
                                "Country_name": zone_name,
                                "water": water,
                                "file": file_name,
                                metric: value,
                            }
                        )
                        continue

                    if isinstance(value, dict):
                        for region_name, region_payload in value.items():
                            stat_value, region_code = region_payload

                            flat_rows.append(
                                {
                                    "Country_name": zone_name,
                                    "water": water,
                                    "file": file_name,
                                    "Region": region_name,
                                    "RegionCode": region_code,
                                    metric: stat_value,
                                }
                            )
                        continue

                    raise TypeError(
                        f"Unsupported stat value type for metric '{metric}': "
                        f"{type(value).__name__}"
                    )

    if not flat_rows:
        index_cols = (
            ["Country_name", "water", "file", "Region", "RegionCode"]
            if has_subnational
            else ["Country_name", "water", "file"]
        )

        empty_index = pd.MultiIndex.from_arrays(
            [[] for _ in index_cols],
            names=index_cols,
        )

        return pd.DataFrame(columns=value_columns, index=empty_index)

    df = pd.DataFrame(flat_rows)

    index_cols = (
        ["Country_name", "water", "file", "Region", "RegionCode"]
        if has_subnational
        else ["Country_name", "water", "file"]
    )

    missing_cols = [col for col in index_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing expected index columns in flattened results: {missing_cols}"
        )

    available_value_columns = [
        col for col in value_columns
        if col in df.columns
    ]

    if not available_value_columns:
        return pd.DataFrame(
            index=df.set_index(index_cols).index.unique(),
            columns=value_columns,
        )

    pivoted = cast(pd.DataFrame, df.pivot_table(
        index=index_cols,
        values=available_value_columns,
        aggfunc="max",
    ),)

    # Ensure all requested value columns are present, even if missing in results.
    for col in value_columns:
        if col not in pivoted.columns:
            pivoted[col] = np.nan

    return cast(pd.DataFrame, pivoted.loc[:, value_columns])


# ---------------------------------------------------------------------------
# Water split
# ---------------------------------------------------------------------------

def split_by_water(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a pivoted DataFrame into irrigated and rainfed tables.

    The input DataFrame must contain a MultiIndex level named ``water`` with:
        - ``irr`` for irrigated
        - ``rf`` for rainfed
    """

    if "water" not in df.index.names:
        raise ValueError("Expected DataFrame index to contain a 'water' level.")

    water_index = df.index.get_level_values("water")

    irr_mask = water_index == "irr"
    rf_mask = water_index == "rf"

    irr = df.loc[irr_mask].reset_index(level="water", drop=True)
    rf = df.loc[rf_mask].reset_index(level="water", drop=True)

    return irr, rf
