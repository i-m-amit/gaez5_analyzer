# EBRD Yield Analysis — Refactor Notes

Original single script split into:

- `config.py` — flags, conversion factors, country/crop lookup, cross-platform paths
- `raster_ops.py` — pure raster algebra (easy to unit test)
- `zonal_stats_utils.py` — zonal-stats + dataframe reshaping helpers
- `ebrd_yield_analysis.py` — orchestration + CLI entry point (`python ebrd_yield_analysis.py --help`)

## Bugs fixed

1. **Crash-on-run syntax errors.** Two lines of Italian text
   (`DEVO SALVARE L'AREA POTENZIALE...`, `QUESTO YIELD VA RICALCOLATO...`)
   were left in as bare executable statements, not comments. Python would
   raise `NameError` the instant either line executed. Converted to `TODO`
   comments — see point 4 below, since they flag real unresolved logic,
   not just syntax noise.
2. **Global-state bug in `eval_stat`.** It read a module-level `vector`
   variable instead of receiving it as an argument, so its output secretly
   depended on whatever the enclosing loop last assigned to that name.
   Replaced by `stats_to_value(stats, vector, level1_flag)`, which takes
   `vector` explicitly.
3. **Fragile filename reconstruction.** `har_layers` was originally keyed
   by a rebuilt string (`f'{key}_{crop_type}_2010_har.tif'`) that silently
   breaks if the file naming convention ever changes. Now keyed by
   `(water_key, crop_type)` directly.
4. **Redundant per-country raster math.** In the potential-values loop,
   `output_raster`, `output_raster_sx2`, `pot_prod`, and `pot_prod_sx2`
   were recomputed inside the per-country loop even though none of them
   depend on the country — only on the crop type. Moved outside the loop.
5. **Windows-only paths.** `cwd + r"\Input_data\Irrigated"` replaced with
   `pathlib.Path`, so it runs unmodified on Linux/macOS/Windows.

## Left as TODOs (not silently resolved)

Two logic gaps flagged by the original author's own inline notes are
**preserved as TODOs**, not fixed, because the correct fix is a domain
decision, not a code-cleanliness one:

- The potential area associated with the sx2-adjusted production is
  computed but never saved (`compute_potential_values` docstring).
- The sx2-adjusted potential yield is divided by *actual* harvested area;
  the original comment says it should be divided by *potential* area
  instead (`sum(yx * sx * area) / sum(area)`). See `build_final_table`.

## Zonal statistics: exactextract instead of rasterstats

`zonal_stats_utils.compute_zonal_sum` now uses `exactextract` instead of
`rasterstats.zonal_stats`. Practical implications:

- **No more `all_touched` flag.** rasterstats made a binary in/out decision
  per pixel (centroid test, or "touched at all"). exactextract instead
  weights each pixel by the *fraction* of it covered by the polygon, so
  there's no equivalent knob — it's neither of the old two behaviors, and
  is generally more accurate for small/irregular ADM1 polygons relative to
  GAEZ's ~5 arcmin grid. `config.ALL_TOUCHED_FLAG` and `--all-touched` were
  removed.
- `NumPyRasterSource` needs `(xmin, ymin, xmax, ymax)` bounds rather than an
  affine transform directly — `compute_zonal_sum` converts your existing
  `transform` via `rasterio.transform.array_bounds()`.
- The result comes back as a pandas DataFrame with `ADM1NM`/`ADM1CD`
  already attached via `include_cols`, so `stats_to_value` no longer needs
  the `vector` argument to re-align rows by position.
- Verified against synthetic rasters/polygons (full coverage, multi-province
  split, and fractional/partial pixel coverage) — see git history / ask if
  you want the test script.
- Add `exactextract` to your environment (`pip install exactextract`);
  `rasterstats` is no longer a dependency.

## Flexible boundary source & crop selection

Two more hardcoded assumptions were pulled out into configuration:

**Boundary source.** The country/name/code field names (previously hardcoded
as `ROMNAM`/`ADM1NM`/`ADM1CD`, matching only the specific BNDA shapefiles)
are now parameters, via `config.BoundaryConfig`:

```bash
# Built-in presets: bnda_l0, bnda_l1 (default), gaul_l1, gaul_l2
python ebrd_yield_analysis.py --boundary-preset gaul_l2

# Or fully custom (any polygon layer, any field names):
python ebrd_yield_analysis.py \
  --boundary-path /path/to/my_boundaries.shp \
  --admin-level 1 --country-field ADM0_NAME \
  --name-field ADM1_NAME --code-field ADM1_CODE
```

`admin_level` (0/1/2) controls whether results get a sub-national
breakdown at all. Output columns for the sub-national unit are now
generic (`Region`/`RegionCode`) rather than assuming ADM1 specifically,
since GAUL level 2 represents districts, not provinces. GAUL preset paths
are placeholders — point them at your actual GAUL download, or just use
`--boundary-path` directly.

**Crop selection.** No longer welded to `config.LIST_COUNTRIES`'s curated
top-3-per-country list:

```bash
# Default: use config.LIST_COUNTRIES, optionally filtered
python ebrd_yield_analysis.py --countries Tunisia Albania

# Explicit crops applied to every named country
python ebrd_yield_analysis.py --countries Tunisia Albania --crops whe olv cot

# Fully custom per-country crop map (countries don't need to be in LIST_COUNTRIES)
python ebrd_yield_analysis.py --crop-map my_crops.json
# my_crops.json: {"Tunisia": ["whe", "olv"], "SomeOtherCountry": ["mze"]}
```

Precedence: `--crop-map` > `--crops` (+ `--countries`) > default
`config.LIST_COUNTRIES` (+ `--countries` filter).

Validated end-to-end against synthetic rasters + a GAUL-L1-style boundary
(two provinces, hand-computed expected sums) and against an admin_level-0
boundary and a `--crop-map` override — all matched expected values exactly.

## Other changes

- `print(...)` / `beeprint.pp(...)` → `logging` (`-v` for debug output),
  so log verbosity is controllable and messages are timestamped.
- Added `argparse` CLI: `--base-dir`, `--level0`, `--all-touched`,
  `--countries`, `-v`.
- Type hints and docstrings throughout.
- All four modules pass `python -m py_compile`.

## Not yet done

- No automated tests included — `raster_ops.py` and `zonal_stats_utils.py`
  are pure functions and would be the easiest place to start.
- Behavior is otherwise intended to match the original script exactly
  (same math, same output columns, same CSV naming) so it's a drop-in
  replacement once your `Input_data/` folder is in place.
# gaez5_analyzer
