# gaez5_analyzer

A Python workflow for computing **actual (RES06) and future potential (RES05) crop production/yield zonal statistics** from GAEZ v5 data, over administrative or watershed boundaries.

---

## Overview

The script (`ebrd_yield_analysis.py`) does three things:

1. **Actual values** — zonal sums of 2020 harvested area and production from RES06 rasters (rainfed + irrigated).
2. **Future potential values** — zonal sums of potential production from RES05 YXX rasters, optionally adjusted by suitability (`RES05-SX*`), under multiple climate/SSP/management scenarios.
3. **Final table** — merges everything into one CSV with actual yields, potential production, and potential yields per zone × crop × scenario.

---

## Installation

```bash
git clone https://github.com/i-m-amit/gaez5_analyzer.git
cd gaez5_analyzer
pip install -r requirements.txt
```

Required packages: `geopandas`, `rasterio`, `numpy`, `pandas`.

You also need the local modules `config.py`, `raster_ops.py`, and `zonal_stats_utils.py`, plus a `config.Paths` layout pointing at your GAEZ data (see **Data layout** below).

---

## Help

```bash
python ebrd_yield_analysis.py --help
```

Full option reference (from `parse_args`):

### Boundary layer
| Flag | Description |
|---|---|
| `--boundary-preset` | Built-in boundary preset (choices from `config.BOUNDARY_PRESETS`, default `config.DEFAULT_BOUNDARY_PRESET`) |
| `--boundary-path` | Custom boundary vector file (`.shp`, `.gpkg`, …) |
| `--admin-level` | `0`, `1`, or `2` — admin level of a custom layer |
| `--country-field` | Field used to filter by country |
| `--name-field` | Sub-national unit name field |
| `--code-field` | Sub-national unit code field |

### Zonal boundary mode
| Flag | Default | Description |
|---|---|---|
| `--zone-mode` | `admin` | `admin` or `watershed` |
| `--watershed-path` | — | Watershed vector (e.g. HydroBASINS level 10) |
| `--watershed-level` | `10` | Level label used in output filename |
| `--watershed-id-field` | `HYBAS_ID` | Unique watershed ID field |
| `--watershed-name-field` | — | Optional watershed name field |
| `--watershed-country-field` | — | Optional country field to filter watersheds by country |

### Future potential scenarios
| Flag | Default | Description |
|---|---|---|
| `--climate-windows` | all discovered | e.g. `FP2030 FP2050` |
| `--ssps` | all discovered | e.g. `SSP126 SSP370 SSP585` |
| `--climate-products` | all discovered | e.g. `ENSEMBLE` |
| `--managements` | all discovered | e.g. `HILM HRLM` (input level codes) |

### Country/crop selection
| Flag | Description |
|---|---|
| `--countries` | Subset of countries (defaults to `config.COUNTRIES_SUBSET`) |
| `--crops` | Explicit crop codes to run for selected countries |
| `--crop-map` | JSON file of `{country: [crops]}` |

### Misc
| Flag | Description |
|---|---|
| `--base-dir` | Directory containing `Input_data/` (default: working directory) |
| `-v`, `--verbose` | Debug logging |

---

## Running examples

### 1. Default run
Uses the default boundary preset and all countries/crops in `config.LIST_COUNTRIES`:

```bash
python ebrd_yield_analysis.py
```

### 2. Restrict to specific countries and crops

```bash
python ebrd_yield_analysis.py \
  --countries Tunisia Egypt \
  --crops whe brl
```

### 3. Custom crop map per country

Create `crop_map.json`:

```json
{
  "Tunisia": ["whe", "olv"],
  "Egypt": ["mze", "cot"]
}
```

```bash
python ebrd_yield_analysis.py --crop-map crop_map.json
```

### 4. Custom boundary layer (admin level 1)

```bash
python ebrd_yield_analysis.py \
  --boundary-path data/boundaries/admin1.gpkg \
  --admin-level 1 \
  --country-field ADM0_NAME \
  --name-field ADM1_NAME \
  --code-field ADM1_CODE
```

### 5. Watershed mode (HydroBASINS level 10)

```bash
python ebrd_yield_analysis.py \
  --zone-mode watershed \
  --watershed-path data/HydroBASINS/hybas_l10.gpkg \
  --watershed-level 10 \
  --watershed-id-field HYBAS_ID \
  --watershed-country-field COUNTRY
```

If `--watershed-country-field` is omitted, the full watershed layer is processed once (all watersheds, not filtered by country).

### 6. Filter future scenarios

Process only the 2050 window under SSP126 and SSP585, for high- and low-input irrigated management:

```bash
python ebrd_yield_analysis.py \
  --climate-windows FP2050 \
  --ssps SSP126 SSP585 \
  --managements HILM LILM
```

### 7. Different base directory + verbose

```bash
python ebrd_yield_analysis.py \
  --base-dir /mnt/data/gaez \
  -v
```

---

## Data layout

The script expects `config.Paths(base_dir)` to expose (at minimum):

- `paths.harvested_folder(is_irrigated)` and `paths.production_folder(is_irrigated)` — folders of RES06 rasters
- `paths.yxx_root` — root of RES05 YXX rasters
- `paths.suitability_root` — root of RES05 SX* rasters (optional)
- `paths.area_pixel` — pixel-area raster (ha)
- `paths.resolve_boundary_path(...)` — resolves preset/custom boundary paths

`config` must also define:

- `BOUNDARY_PRESETS`, `DEFAULT_BOUNDARY_PRESET`
- `LIST_COUNTRIES`, `COUNTRIES_SUBSET`
- `CROPS_TO_IGNORE`, `CROP_CODE_MAPPING`
- `CONVERSION_FACTORS`
- `SUITABILITY_DATASET` (e.g. `"SX1"` or similar)

### Expected RES06 filename format

```
GAEZ-V5.RES06-HAR.BRL.WSI.tif    # harvested area, irrigated
GAEZ-V5.RES06-PRD.BRL.WSR.tif    # production, rainfed
```

Parsed as `dataset = RES06-HAR / RES06-PRD`, `crop = brl`, `water = WSI (irrigated) / WSR (rainfed)`.

### Expected RES05 filename format

```
GAEZ-V5.RES05-YXX.HP0120.AGERA5.HIST.BRL.HILM.tif
```

- `dataset` = `RES05-YXX` or `RES05-SX*`
- `crop` = second-to-last part (`BRL`)
- `management` = last part (`HILM`, `LILM`, `HRLM`, `LRLM`)

### Future scenario folder names

RES05 rasters must sit inside a folder whose name matches:

```
<WINDOW>_<CLIMATE_PRODUCT>_<SSP>_<MANAGEMENT>
```

e.g. `FP2140_ENSEMBLE_SSP126_HILM`. Example path:

```
yxx_root/FP2140_ENSEMBLE_SSP126_HILM/GAEZ-V5.RES05-YXX.HP0120.AGERA5.FP2140.BRL.HILM.tif
```

The folder's `MANAGEMENT` must match the filename's management code.

---

## Management codes

| Code | Water regime |
|---|---|
| `HILM` | irrigated |
| `LILM` | irrigated |
| `HRLM` | rainfed |
| `LRLM` | rainfed |

Each management level is computed and reported **separately** — there is no per-pixel "best of" max. Output columns carry the raw management code and the full scenario tag, e.g.:

```
Potential_Production_rainfed_FP2140_ENSEMBLE_SSP126_HRLM (t)
Potential_Production_rainfed_FP2140_ENSEMBLE_SSP126_HRLM_SX1 (t)
```

The `_SX1` (or whatever `config.SUITABILITY_DATASET` is) column only appears when a matching suitability raster exists; otherwise only the YXX-based column is produced.

---

## Output

A CSV named:

```
Results_Kry_future_<windows>_<ssps>_<zone_mode>_level<level>.csv
```

written to the current working directory. Index = zone (name/code). Columns include:

- `Actual_Area_Harvested_2020_rainfed (ha)`, `..._irrigated (ha)`
- `Actual_Production_2020_rainfed (t)`, `..._irrigated (t)`
- `Actual_Yield_2020_rainfed (t/ha)`, `..._irrigated (t/ha)`
- Per scenario × management:
  - `Potential_Production_<water>_<scenario_tag> (t)`
  - `Potential_Production_<water>_<scenario_tag>_<SUITABILITY> (t)` (optional)
  - `Potential_Yield_<water>_<scenario_tag> (t/ha)`
  - `Potential_Yield_<water>_<scenario_tag>_<SUITABILITY> (t/ha)` (optional)

Potential yield is `potential production / actual harvested area` (0 replaced by NaN).

---

## Key behaviours / caveats

- **YXX is mandatory** for a crop-scenario combination; missing YXX is skipped with a debug log. **Suitability is optional** — if missing, only YXX-based metrics are computed.
- **Harvested-area mask**: future yield is masked to `har_mask > 0` (current harvested footprint) before multiplying by harvested area. If no baseline harvested-area raster exists for a crop/water, that scenario is skipped with a warning.
- **Grid alignment** is validated: YXX vs suitability must match shape, CRS, and transform; harvested-area and pixel-area rasters must match the YXX shape. Mismatches raise `ValueError`.
- **Duplicate RES05 rasters** for the same `(scenario, crop)` raise `ValueError`.
- **Scenario folder vs filename management mismatch** raises `ValueError`.
- `--crop-map` takes precedence over `--crops`; `--crops` requires `--countries`.
- `config.CROPS_TO_IGNORE` crops are dropped from the RES05 lookup.
- Crop codes are normalised via `config.CROP_CODE_MAPPING` (lower-case input).
- Conversion factor scaling: `scale_factor = 0.001 / conversion_factors[crop]`; missing conversion factor → scenario skipped with a warning.
- The `--base-dir` default is the current working directory, which must contain `Input_data/` (or whatever `config.Paths` expects).

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `Boundary name/code/country field '...' not found in boundary layer` | Field name doesn't match the vector's columns — check with `gpd.read_file(path).columns` |
| `Unexpected future scenario folder name` | RES05 folder doesn't match `WINDOW_PRODUCT_SSP_MANAGEMENT` |
| `Management mismatch between folder and filename` | Folder management code ≠ filename management code |
| `No future potential scenarios matched the requested filters` | Filters (`--climate-windows`, `--ssps`, etc.) exclude everything discovered |
| `Baseline harvested area and future yield raster shapes differ` | RES06 and RES05 rasters are on different grids — resample/align first |
| `No actual raster files found for irrigated` | `paths.harvested_folder(True)` / `production_folder(True)` are empty or missing |

Run with `-v` to see per-file debug messages (which rasters are skipped and why).

---

*Note: the repository page could not be fetched directly; this README is derived from the `ebrd_yield_analysis.py` source you provided. Verify flags and paths against `config.py` in the repo.*
