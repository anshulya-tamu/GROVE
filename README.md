# GROVE v0.1

Code for the paper *Cloud-Corrected OPERA Water Extent Improves Global Reservoir Storage
Monitoring in the SWOT Era*, which introduces the Global Reservoir Observations of Volume
Change and Extent (GROVE) dataset.

Clouds leave many OPERA DSWx-HLS scenes of a reservoir partly unresolved. This code
fills the unresolved pixels from OPERA observations on neighbouring dates (optical and
radar) and from a contour of historical water occurrence chosen by the shoreline still
visible in each scene. It then gives every scene a quality class and an area
uncertainty, and pairs the areas with SWOT water-surface elevation to build
area–elevation curves and relative storage-change records.

The repository is organized as a tutorial that follows the Methods section of the
paper for one reservoir, Lake Buchanan (Texas, USA; Figure 3d).

## How the repository follows the paper

| Paper | Tutorial notebook | Code (`src/global_opera/`) |
|---|---|---|
| 2.1 Reservoir inventory and input datasets | [01_reservoirs_and_input_data](tutorial/01_reservoirs_and_input_data.ipynb) | `catalog.py`, `download.py`, `earth_engine.py`, `analysis/swot.py` |
| 2.2 Preprocessing and cloud contamination metrics | [02_preprocessing_and_cloud_contamination](tutorial/02_preprocessing_and_cloud_contamination.ipynb) | `preprocess.py`, `prepare_inputs.py`, `core/masks.py`, `analysis/cloud_contamination.py` |
| 2.3 Shoreline-constrained cloud correction | [03_cloud_correction](tutorial/03_cloud_correction.ipynb) | `scene_steps.py`, `core/temporal_fill.py`, `core/shoreline.py`, `core/jrc_fill.py`, `s1_aggregation.py`, `ice_correction.py` |
| 2.4 Area validation, scene quality, temporal observability | [04_validation_quality_observability](tutorial/04_validation_quality_observability.ipynb) | `analysis/quality.py`, `analysis/area_uncertainty.py`, `analysis/validation.py`, `analysis/observability.py` |
| 2.5 OPERA–SWOT area–elevation curves and storage change | [05_swot_area_elevation_storage](tutorial/05_swot_area_elevation_storage.ipynb) | `analysis/swot.py`, `analysis/area_elevation.py` |

The notebooks are stored with their outputs, so they can be read without running
anything.

## Running the tutorial

### 1. Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
pip install -e .
python -m pytest          # 49 tests on synthetic inputs; a few seconds, no data needed
```

`requirements.txt` lists the versions the code was tested with. The fitted quality
models in `models/` were saved with scikit-learn 1.7.2 and should be loaded with that
version.

### 2. Edit `config.json`

`config.json` holds everything that is specific to a user. All commands and notebooks
read it.

| Section | What to set |
|---|---|
| `paths.data_dir` | Folder for all inputs and outputs (default: `data/` in the repository) |
| `reservoirs` | The reservoir polygon file and the fields that hold the reservoir ID and name |
| `selection.reservoirs` | The reservoirs to process, e.g. `["1280_lake-buchanan"]`; an empty list means all |
| `earth_engine` | Your Google Earth Engine cloud project and the Drive folders for the exports |
| `analysis` | Where the in situ records, the reservoir-to-SWOT-lake table and the SWOT files are |
| `download`, `preprocess`, `prepare`, `algorithm`, `s1_aggregation` | Number of parallel workers |

The method settings are in `configs/defaults.json`, which `config.json` loads first.
They are the settings of the run behind the paper and need no change; any of them can
be overridden in `config.json`. A mistyped key is reported as an error with the
nearest valid name.

### 3. Accounts

| Service | Needed for | Set up |
|---|---|---|
| NASA Earthdata | Downloading OPERA granules | Login in `~/.netrc`: `machine urs.earthdata.nasa.gov login <user> password <password>` |
| Google Earth Engine | JRC occurrence and ERA5-Land exports | `earthengine authenticate`; project name in `config.json` |

Searching for OPERA granules, downloading SWOT LakeSP and downloading the Lake
Buchanan gauge record need no account.

### 4. Get the inputs and run

Notebook 1 walks through the inputs. In short:

```bash
# reservoir boundaries: union of the GRanD v1.3 and GLRSED polygons (download both first)
python -m global_opera catalog build --grand <GRanD shapefile> --glrsed <GLRSED shapefile> \
    --out-geojson data/reservoirs/reservoirs.geojson --out-fgb data/reservoirs/reservoirs.fgb

python -m global_opera run --config config.json --stages download     # OPERA DSWx-HLS and DSWx-S1
python -m global_opera earth-engine jrc  --config config.json         # then copy from Drive to data/jrc/source/
python -m global_opera earth-engine era5 --config config.json         # then copy from Drive to data/era5/
python -m global_opera analysis swot-download --config config.json    # SWOT LakeSP (Hydrocron)
```

Then run the notebooks in order (`jupyter lab tutorial/`), or the pipeline directly:

```bash
python -m global_opera run --config config.json --stages preprocess prepare daily-hls s1-agg daily
```

For Lake Buchanan the OPERA granules take about 170 MB, and the five pipeline stages
take about three minutes on a workstation.

## Pipeline stages

`python -m global_opera run --config config.json --stages <stages>` runs any subset, in
this order:

| Stage | What it does | Writes (under `data/`) |
|---|---|---|
| `download` | Searches NASA CMR for the granules over each reservoir and downloads them | `opera/tiles/` |
| `preprocess` | Mosaics same-date tiles and puts every date on the reservoir's fixed 30 m grid | `preprocessed/` |
| `prepare` | Aligns JRC occurrence to the grid, rasterizes the boundary, screens for ice with ERA5-Land | `jrc/aligned/`, `preprocessed/cache/`, `manifests/` |
| `daily-hls` | Cloud correction with DSWx-HLS only (gives the ice state used by the next stage) | `results/hls_only/` |
| `s1-agg` | Prepares the DSWx-S1 scenes so they can serve as temporal neighbours | inside `preprocessed/opera-dswx-s1/` |
| `daily` | Cloud correction with both products: the final record | `results/grove/<reservoir ID>/` |

Reservoirs are independent of each other. To process many, list them in
`selection.reservoirs`, pass `--slug` several times, or give a text file with
`--slug-file`; `prepare` also writes chunked lists (`manifests/grove_slugs_chunk_*.txt`)
for batch jobs. A reservoir that fails is reported at the end of the stage and does not
stop the others.

The result for a reservoir is `scene_timeseries.csv`, one row per scene with the
initial and corrected area, the cloud contamination before and after, the selected
occurrence threshold and the shoreline-match distance; `scene_timeseries.meta.json`,
which records the configuration and the polygon file used; and
`corrected_rasters.zip`. Notebook 3 describes the columns.

## Main method settings

All in `configs/defaults.json`.

| Setting | Value | Meaning |
|---|---|---|
| `preprocess.buffer_deg`, `algorithm.match_buffer_deg` | 0.01 | Buffer around the analysis boundary (degrees) |
| `algorithm.partial_water_weight` | 0.5 | Weight of partial-water pixels in area |
| `algorithm.jrc_zero_land_buffer_px` | 2 | Pixels with zero JRC occurrence farther than this from historical water are set to land |
| `algorithm.min_cloud_pct_to_agg` | 5 | Scenes with at least this CCF (%) are corrected |
| `algorithm.window_days` | 14 | Full width of the temporal window for neighbouring scenes (days): ±7 days around the scene |
| `algorithm.img_weight_floor` | 0.025 | Minimum weight of a neighbouring scene |
| `algorithm.water_frac_thr` | 0.25 | Weighted share of valid neighbours that must show water |
| `algorithm.thr_coarse`, `fine_half`, `fine_step` | 5–95 by 5; ±5 by 1 | JRC occurrence thresholds searched |
| `algorithm.shoreline_candidate_morph_px` | 1 | Opening and closing of candidate extents (pixels) |
| `algorithm.shoreline_visibility_ring_px` | 4 | Shoreline distance is scored within this many pixels of both valid water and valid land |
| `algorithm.shoreline_perimeter_penalty_weight` | 5 | Penalty, in metres per unit log length ratio, when the candidate and visible shorelines differ in length |
| `s1_aggregation.hls_half_window_days`, `hls_min_clear_obs`, `hls_consensus_fraction` | 5, 2, 0.67 | Reconciling DSWx-S1 with nearby DSWx-HLS observations |
| `s1_aggregation.jrc_water_clip_margin`, `ice_land_fill_offset` | 10, 5 | Occurrence margins for DSWx-S1 water and, in ice periods, land |
| `prepare.ice_min_lake_ice_days` | 7 | ERA5-Land lake-ice days for an ice candidate |
| `ice.opera_winter_ice_p90_min`, `opera_winter_max_cloud` | 0.05, 0.3 | OPERA winter ice evidence for an ice-active reservoir |
| `ice.lowess_frac`, `post_smooth_days`, `ice_suspect_buffer_days` | 0.25, 11, 21 | Daily ice target |

The quality-class limits (initial CCF ≤ 10 %, residual ≤ 10 %, U90 ≤ 10 %) are in
`analysis/quality.py`; the SWOT pairing and curve settings (±1 day, at least 10 points
over 0.5 m, WSE uncertainty ≤ 0.2 m) are in `analysis/area_elevation.py`.

## What is in the repository

```
config.json            user settings: data directory, reservoirs, accounts, workers
configs/defaults.json  method settings and the folder layout under the data directory
tutorial/              five notebooks, one per Methods section, and helpers.py
models/                fitted U90 and area-uncertainty models
src/global_opera/      the package (see the table above)
tests/                 unit tests on synthetic inputs
LICENSE, CITATION.cff  MIT licence; how to cite the code
```

Input data are not included. GRanD v1.3 is available from
[Global Dam Watch](https://www.globaldamwatch.org) and its licence does not allow
redistribution; GLRSED is described by Bai et al. (2025). The agency sources of the in
situ records are listed in Table S2 of the paper; each has its own format and units,
and notebook 1 shows the conversion for Lake Buchanan (Texas Water Development Board).

## Data directory

Everything is under `paths.data_dir`:

```
reservoirs/reservoirs.fgb           reservoir polygons                          (you provide)
opera/tiles/                        OPERA granules, each stored once            (download)
jrc/source/<reservoir ID>.tif       JRC occurrence as exported                  (earth-engine jrc)
era5/era5_temp_*.csv                ERA5-Land daily series                      (earth-engine era5)
validation/swot_lake_ids.csv        reservoir_id, pld_id                        (you provide)
validation/swot/raw/                SWOT LakeSP, one file per lake              (analysis swot-download)
validation/in_situ/<reservoir ID>.csv   date, area_skm, elevation_m, storage_km3, datum   (you provide)
jrc/aligned/  preprocessed/  manifests/  work/      written by the pipeline
results/hls_only/  results/grove/                   scene tables and corrected rasters
analysis/                           outputs of the analysis commands and notebook 5
```

## Citation

The code: Yadav, A., & Gao, H. (2026). GROVE v0.1: cloud-corrected OPERA reservoir area and
SWOT-based storage change [Software]. See `CITATION.cff`.

The paper: Yadav, A., Gao, H., Zhu, Y., Shah, D., Huang, C.-H., Thurman, H., Allen, G., & Holman, K.
Cloud-Corrected OPERA Water Extent Improves Global Reservoir Storage Monitoring in the
SWOT Era. Submitted to *Geophysical Research Letters*.

The GROVE dataset: Yadav, A., & Gao, H. (2026). Global Reservoir Observations of Volume
Change and Extent (GROVE) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24515073

## License

MIT; see `LICENSE`. Input datasets are not part of this repository and keep their own terms.
