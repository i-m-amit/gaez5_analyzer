"""Configuration for the EBRD crop yield zonal-statistics workflow.

All the values that were previously hardcoded inline in the original
script (paths, flags, lookup tables) live here so the workflow can be
reconfigured without touching any logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Run-time flags (previously hardcoded booleans in the middle of the script)
# ---------------------------------------------------------------------------
COUNTRIES_SUBSET: list[str] = []  # e.g. ["Tunisia", "Albania"]; [] = all countries

# Note: there used to be an ALL_TOUCHED_FLAG here controlling rasterstats'
# all_touched behaviour. Zonal sums now use exactextract, which weights
# each pixel by its fractional coverage rather than making a binary
# in/out decision, so that flag no longer has an equivalent.

# ---------------------------------------------------------------------------
# Conversion factors: dry matter -> fresh matter, by 3-letter crop code
# ---------------------------------------------------------------------------
CONVERSION_FACTORS: dict[str, float] = {
    "brl": 0.87,
    "cot": 0.33,
    "mze": 0.86,
    "olv": 0.22,
    "rcw": 0.87,
    "rsd": 0.90,
    "sfl": 0.92,
    "soy": 0.90,
    "whe": 0.87,
    "srg": 0.87,
    "mlt": 0.90,
    "rt2": 0.35,
    "rt3": 0.35,
    "sub": 0.14,
    "suc": 0.10,
    "grd": 0.65,
    "olp": 0.25,
    "ban": 0.25,
    "tob": 0.75,
}

# ---------------------------------------------------------------------------
# Top-3 priority crops per country (FAOSTAT-derived). This is the *default*
# crop selection; it can be overridden per-run without editing this file —
# see resolve_crop_selection() in ebrd_yield_analysis.py.
# ---------------------------------------------------------------------------
LIST_COUNTRIES: dict[str, list[str]] = {
    "Republic of Moldova": ["whe", "mze", "brl", "srg", "mlt", "soy", "sfl", "rsd"],
    "Romania": ["whe", "mze", "brl", "srg", "mlt", "soy", "sfl", "rsd"],
    "Serbia": ["whe", "mze", "brl", "srg", "mlt", "soy", "sfl", "rsd"],
    "Ukraine": ["whe", "mze", "brl", "srg", "mlt", "soy", "sfl", "rsd"],
}

CROP_CODE_MAPPING: dict[str, str] = {
    # GAEZ -> Actual statistics
    "fml": "mlt",  # foxtail millet -> millet
    # "fiml": "mlt",   # finger millet -> millet
}

CROPS_TO_IGNORE = {
    "fiml",
}

SUITABILITY_DATASET: str = "SX2"


@dataclass(frozen=True)
class BoundaryConfig:
    """Describes one boundary (administrative unit) layer.

    This is what makes the boundary source pluggable instead of hardcoded
    to the original BNDA/BNDA_A1 shapefiles and their ``ROMNAM``/``ADM1NM``/
    ``ADM1CD`` field names. Any polygon layer works as long as you supply
    the field names it actually uses.

    Attributes
    ----------
    path:
        Path to the boundary vector file. If relative, it's resolved
        against ``Paths.base_dir`` at run time.
    admin_level:
        0 = country only, 1 = province/state (e.g. GAUL level 1), 2 =
        district/county (e.g. GAUL level 2). Determines whether results
        get a sub-national breakdown at all.
    country_field:
        Field used to filter features down to one country (e.g.
        ``"ROMNAM"`` for BNDA, ``"ADM0_NAME"`` for GAUL).
    name_field:
        Field holding the sub-national unit's name (e.g. ``"ADM1NM"`` for
        BNDA level 1, ``"ADM1_NAME"``/``"ADM2_NAME"`` for GAUL levels 1/2).
        Required when ``admin_level > 0``.
    code_field:
        Field holding the sub-national unit's code (e.g. ``"ADM1CD"`` for
        BNDA level 1, ``"ADM1_CODE"``/``"ADM2_CODE"`` for GAUL). Required
        when ``admin_level > 0``.
    """

    path: Path
    admin_level: int
    country_field: str
    name_field: str | None = None
    code_field: str | None = None

    def __post_init__(self):
        if self.admin_level < 0:
            raise ValueError(f"admin_level must be >= 0, got {self.admin_level!r}")

        if self.admin_level > 0 and (
            self.name_field is None or self.code_field is None
        ):
            raise ValueError(
                "name_field and code_field are required when admin_level > 0"
            )


# ---------------------------------------------------------------------------
# Built-in boundary presets. GAUL paths are placeholders (GAUL shapefiles
# aren't bundled with this workflow's Input_data/ folder) -- point them at
# your actual GAUL download, or pass --boundary-path/--country-field/
# --name-field/--code-field/--admin-level on the command line instead of
# using a preset at all. Field names below match FAO's GAUL 2015 schema;
# double-check against your actual file if it's a different GAUL vintage.
# ---------------------------------------------------------------------------
BOUNDARY_PRESETS: dict[str, BoundaryConfig] = {
    "bnda_l0": BoundaryConfig(
        path=Path("Input_data/Countries/BNDA.shp"),
        admin_level=0,
        country_field="ROMNAM",
    ),
    "bnda_l1": BoundaryConfig(
        path=Path("Input_data/Countries/BNDA_A1.shp"),
        admin_level=1,
        country_field="ROMNAM",
        name_field="ADM1NM",
        code_field="ADM1CD",
    ),
    "gaul_l1": BoundaryConfig(
        path=Path("Input_data/Countries/GAUL/gaul_2025_l1.shp"),
        admin_level=1,
        country_field="GAUL0_NAME",
        name_field="GAUL1_NAME",
        code_field="GAUL1_CODE",
    ),
    "gaul_l2": BoundaryConfig(
        path=Path("Input_data/Countries/GAUL/gaul_2025_l2.shp"),
        admin_level=2,
        country_field="GAUL0_NAME",
        name_field="GAUL2_NAME",
        code_field="GAUL2_CODE",
    ),
}
DEFAULT_BOUNDARY_PRESET = "bnda_l1"


class Paths:
    def __init__(self, base_dir=None):

        self.base_dir = Path(base_dir) if base_dir else Path.cwd()

        self.input_data = self.base_dir / "Input_data"

        self.res06_root = self.input_data / "downloads_res06"

        self.res06_har = self.res06_root / "RES06-HAR"
        self.res06_prd = self.res06_root / "RES06-PRD"

        self.res05_root = self.input_data / "downloads_res05"

        self.yxx_root = self.res05_root / "YXX"
        self.suitability_root = self.res05_root / SUITABILITY_DATASET  # or "sx1/sx3"

        self.area_pixel = self.input_data / "area_pixel_5arcmin" / "New_AREA_5min1.tif"

    def resolve_boundary_path(self, boundary_path: Path) -> Path:
        return (
            boundary_path
            if boundary_path.is_absolute()
            else self.base_dir / boundary_path
        )

    def harvested_folder(self, irrigated: bool) -> Path:
        return (
            self.res06_har / "NA_NA_NA_WSI"
            if irrigated
            else self.res06_har / "NA_NA_NA_WSR"
        )

    def production_folder(self, irrigated: bool) -> Path:
        return (
            self.res06_prd / "NA_NA_NA_WSI"
            if irrigated
            else self.res06_prd / "NA_NA_NA_WSR"
        )
