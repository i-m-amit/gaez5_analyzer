"""Raster algebra helpers used across the actual/potential yield workflows.

Both functions are pure (no I/O, no globals), which makes them trivial to
unit-test in isolation from rasterio/geopandas.
"""
from __future__ import annotations

import numpy as np


def scale_raster(raster: np.ndarray, scale_factor: float) -> np.ndarray:
    """Apply a scale factor and clip negative values to zero.

    Equivalent to the original ``raster_calculation``. The source raster's
    nodata value is 0, so any negative value produced by scaling is a
    numerical artefact rather than a real observation, and is zeroed out.
    """
    output = raster * scale_factor
    return np.where(output < 0, 0, output)


def scale_raster_with_suitability(
    raster: np.ndarray, scale_factor: float, suitability_raster: np.ndarray
) -> np.ndarray:
    """Scale a raster and modulate it by a suitability index (sx1/sx2/sx3).

    Equivalent to the original ``raster_calculation_sx``. The suitability
    raster's nodata value is -9, so the product can go negative; those
    values are clipped to zero for the same reason as in ``scale_raster``.
    """
    output = (raster * scale_factor) * (suitability_raster / 10000)
    return np.where(output < 0, 0, output)
