"""Raster algebra helpers used across the actual/potential yield workflows.

Both functions are pure (no I/O, no globals), which makes them trivial to
unit-test in isolation from rasterio/geopandas.
"""
from __future__ import annotations

import numpy as np
import rasterio

def scale_raster(raster: np.ndarray, scale_factor: float) -> np.ndarray:
    """Apply a scale factor and clip negative values to zero.

    Equivalent to the original ``raster_calculation``. The source raster's
    nodata value is 0, so any negative value produced by scaling is a
    numerical artefact rather than a real observation, and is zeroed out.
    """
    output = raster * scale_factor
    return np.where(output < 0, 0, output)


def scale_raster_with_suitability(
    raster: np.ndarray,
    scale_factor: float,
    suitability_raster: np.ndarray,
    nodata: float = -9.0
) -> np.ndarray:
    """Scale a raster and modulate it by a suitability index (sx1/sx2/sx3).

    GAEZ suitability rasters store scaled percentages (0–10,000 where 10,000 = 100%).
    Invalid/NoData cells (< 0 or == nodata) are explicitly masked to zero.
    """
    # 1. Mask out invalid/NoData pixels from suitability and raster data
    valid_mask = (suitability_raster > 0) & (raster > 0)

    # 2. Compute scaled suitability yield safely using float32 precision
    # Division by 10000 converts 0-10000 index to 0.0-1.0 fraction
    output = np.zeros(raster.shape, dtype=np.float32)

    np.multiply(
        raster,
        scale_factor * (suitability_raster / 10000.0),
        out=output,
        where=valid_mask
    )

    return output


def calculate_pixel_area_ha_wgs84(src: rasterio.DatasetReader) -> np.ndarray:
    """Compute exact cell area in hectares on the WGS84 ellipsoid for EPSG:4326.

    Matches Equal-Area projection math without reprojecting raster pixels.
    """
    height, width = src.shape
    transform = src.transform

    d_lon = abs(transform.a)
    _d_lat = abs(transform.e)

    rows = np.arange(height)
    lat_top = transform.f + rows * transform.e
    lat_bottom = lat_top + transform.e

    # WGS84 ellipsoid parameters
    a = 6378137.0  # Semi-major axis (m)
    e = 0.081819190842622  # Eccentricity

    def _authalic_lat_area(lat_deg: np.ndarray) -> np.ndarray:
        """Integral of surface area element for WGS84 ellipsoid."""
        lat_rad = np.radians(lat_deg)
        sin_lat = np.sin(lat_rad)

        # Ellipsoidal area factor
        qp = 1.0 - ((1.0 - e**2) / (2.0 * e)) * np.log((1.0 - e) / (1.0 + e))
        q = (1.0 - e**2) * (
            sin_lat / (1.0 - e**2 * sin_lat**2)
            - (1.0 / (2.0 * e)) * np.log((1.0 - e * sin_lat) / (1.0 + e * sin_lat))
        )
        return 0.5 * (a**2) * np.pi * (q / qp)

    # Compute area slice per row in m^2
    col_ratio = d_lon / 360.0
    row_areas_m2 = col_ratio * np.abs(_authalic_lat_area(lat_top) - _authalic_lat_area(lat_bottom))

    # Convert to hectares and broadcast to 2D array
    row_areas_ha = (row_areas_m2 / 10000.0).astype(np.float32)
    return np.tile(row_areas_ha[:, np.newaxis], (1, width))
