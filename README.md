# Vs30

Calculates Vs30 (time-averaged shear-wave velocity in the top 30 m) and its
standard deviation for New Zealand, either over a regular grid (GeoTIFF output)
or at a list of locations (CSV output).

Two models are built from measured Vs30 sites and then combined:

- **Geology model**: GNS QMAP geology categories, with an optional
  slope-based (hybrid) correction.
- **Terrain model**: Iwahashi & Yamazaki terrain categories.

Each model is also spatially adjusted towards nearby measurements with a
multivariate normal (MVN) update.

Everything is computed in NZTM2000 (EPSG:2193, easting/northing). WGS84
(EPSG:4326, longitude/latitude) is only used for input location files.

## Installation

GDAL needs compiled system libraries, so install it with conda (conda-forge)
rather than pip.

```shell
conda create -n Vs30Map -c conda-forge python=3.11 gdal pyproj numpy pandas scipy scikit-learn
conda activate Vs30Map

git clone https://github.com/elshawy/Vs30_2026.git
cd Vs30_2026
pip install -e .
```

`pip install -e .` (editable) is recommended: the large data files are
extracted inside the repository the first time they are needed (see
[Data](#data)). A normal `pip install .` also works; the files are then
extracted inside the installed package folder, which must be writable.

Installing adds the `run-vs30calc` command. Without installing, run
`python run_vs30calc.py` from the repository root instead.

## Data

All input data is in `vs30/data/`:

| Path | Contents |
|---|---|
| `QMAP/NZL_GNS_Classified_Polygons.*` | Geology category polygons (field `gid`) |
| `IWAHASHIYAMAZAKI22.tif` | Terrain category raster |
| `slope.tif` | Slope raster used by the geology hybrid correction |
| `Vs30_DATA/*.csv` | Measured Vs30 sites (see below) |
| `qgis_points.qgz`, `qgis_rasters.qgz` | QGIS project templates copied to the output folder |
| `archive/` | Split, compressed copies of the large files |

### Large files

`IWAHASHIYAMAZAKI22.tif`, `slope.tif` and `QMAP/NZL_GNS_Classified_Polygons.shp`
are too large for GitHub. They are not tracked by git; instead `vs30/data/archive/`
holds xz-compressed copies split into parts under 100 MB, and
`archive/manifest.json` records each file's size and SHA-256 checksum.

The files are restored automatically the first time `vs30.model_geology` or
`vs30.model_terrain` is imported (this can take a few minutes and prints
`vs30: extracting ...`). The checksum is verified after extraction. To restore
them manually:

```shell
python -m vs30.data_setup
```

After replacing any of these files, rebuild the archive and commit
`vs30/data/archive/`:

```shell
python -m vs30.data_setup pack
```

The list of large files is `LARGE_FILES` in `vs30/data_setup.py`.

### Measured sites

`Vs30_DATA/` contains three CSV files, loaded by `vs30/sites_load.py`:

| File | `source` | Description |
|---|---|---|
| `Vs30_NSHM_trim.csv` | `nshm` | NSHM site database |
| `Vs30_NZGD_SW.csv` | `nzgd_sw` | NZGD surface-wave measurements |
| `Vs30_CPTSPT_trim.csv` | `cptspt` | Vs30 inferred from CPT/SPT |

Required columns (case-insensitive): `Station`, `Latitude`, `Longitude`,
`Vs30`, `Q`, `sigma_lnVs30`. The CPT/SPT file also needs `type`
(1 = CPT, 2 = SPT).

## Usage

Grid mode (default) covers the whole country at 100 m spacing:

```shell
python run_vs30calc.py --out ./vs30map
```

Smaller test region:

```shell
python run_vs30calc.py --out ./vs30map_test --xmin 1470100 --xmax 1580100 --ymin 5150000 --ymax 5250000
```

Point mode, from a file of longitude/latitude rows:

```shell
python run_vs30calc.py --out ./vs30points --ll-path locations.ll
```

The defaults reproduce the production setup (weighted category models, hybrid slope
correction on, inverse-variance model combination with `k = 1`), so no model
options are needed for a standard run.

## Parameters

All options are defined in `vs30/params.py`. Run
`python run_vs30calc.py --help` for the full list.

### General

| Option | Default | Description |
|---|---|---|
| `--out` | `./vs30map_newgidtid` | Output folder. The run stops if it already exists. |
| `--overwrite` | off | Delete and recreate the output folder if it exists. |
| `--nproc` | number of CPUs | Number of processes for the MVN update. |

### Grid

Used for the grid mode extent, and in point mode for intermediate rasters
(e.g. the resampled slope map). Units are NZTM metres.

| Option | Default | Description |
|---|---|---|
| `--xmin` | `1060100` | Minimum easting |
| `--xmax` | `2120100` | Maximum easting |
| `--dx` | `100` | Easting spacing |
| `--ymin` | `4730000` | Minimum northing |
| `--ymax` | `6250100` | Maximum northing |
| `--dy` | `100` | Northing spacing |

### Point mode

| Option | Default | Description |
|---|---|---|
| `--ll-path` | none | Location file. Setting it switches to point mode. |
| `--lon-col-ix` | `0` | Column index of longitude |
| `--lat-col-ix` | `1` | Column index of latitude |
| `--col-sep` | `" "` | Column separator |
| `--skip-rows` | `0` | Header rows to skip |

### Model

| Option | Default | Description |
|---|---|---|
| `--no-ghybrid` | hybrid on | Turn off the geology slope (hybrid) correction. |
| `--no-stdv-weight` | weighting on | Combine geology and terrain with equal weights (0.5 each) instead of standard-deviation-based weights. |
| `--k` | `1.0` | Exponent of the combination weight, `w = (sigma^2)^-k`. `k = 1` is inverse-variance weighting. |
| `--source` | `original` | Measured site set. `original` uses all three CSV files. (`cpt` is not working at the moment.) |

## Method

1. **Measured sites** are loaded and given a geology ID (`gid`) and terrain ID
   (`tid`) from their location.
2. **Weighted category model** (`vs30/model.py`, `weighted_category_model`):
   for each category, Vs30 is the weighted geometric mean of the sites in it,
   and the standard deviation is the weighted standard deviation of ln(Vs30)
   around that mean (the scatter between sites, not the uncertainty of the
   mean). No prior model is used, so this is an empirical weighted average
   rather than a Bayesian posterior update. Each site's weight is
   `w = w_ui * w_si`:
   - `w_ui = 1 / sigma_lnVs30^2` (measurement uncertainty)
   - `w_si = p_k / (n_k + 3)` (source balance), where `p_k` is 0.50 for
     measured sites (`nshm`, `nzgd_sw`), 0.25 for CPT and 0.25 for SPT, and
     `n_k` is the number of sites of that group in the category.

   Categories with 3 or fewer sites get a standard deviation of 0.5.
3. **Geology hybrid correction** (`vs30/model_geology.py`): for the geology
   groups in `HYBRID_VS30`, Vs30 is interpolated from log slope (capped at
   1500 m/s), and the standard deviation is scaled by the factors in
   `HYBRID_SRF`.
4. **MVN update** (`vs30/mvn.py`): the Bayesian step. Model values are
   conditioned on nearby measured sites using an exponential correlation with distance
   (correlation length 439 m for geology, 1199 m for terrain).
5. **Combination** (`vs30/model.py`, `combine_models`): geology and terrain
   are combined in log space with weights `w = (sigma^2)^-k`, normalised to
   sum to 1. The combined standard deviation includes the spread between the
   two models.

## Outputs

Grid mode, in the output folder:

| File | Contents |
|---|---|
| `geology.tif`, `terrain.tif` | Model Vs30 (band 1) and standard deviation (band 2) |
| `geology_mvn.tif`, `terrain_mvn.tif` | The same after the MVN update |
| `combined.tif`, `combined_mvn.tif` | Combined geology + terrain |
| `gid.tif`, `tid.tif`, `slope.tif` | Intermediate category and slope rasters |
| `measured_sites.csv` | Measured sites with model values at each site |
| `qgis.qgz` | QGIS project for viewing the rasters |

Point mode writes `vs30points.csv` (all model, MVN and combined values per
location), `measured_sites.csv` and `qgis.qgz`.

## Repository layout

```
run_vs30calc.py        command line entry point
vs30/
  vs30calc.py          main workflow
  params.py            parameters and command line options
  model.py             weighted category model, raster helpers, model combination
  model_geology.py     geology model and hybrid slope correction
  model_terrain.py     terrain model
  mvn.py               multivariate normal spatial update
  sites_load.py        measured site loading
  sites_cluster.py     site clustering (used by --source cpt)
  data_setup.py        packing / extraction of large data files
  data/                input data
```
