# New Zealand Vs30 model

Estimate the time-averaged shear-wave velocity in the upper 30 m of the ground
(Vs30) and the standard deviation of its natural logarithm, σlnVs30, across
New Zealand. The package produces GeoTIFFs for a regular grid or a CSV for
user-specified locations.

The workflow uses measurement-based Vs30 records from the National Seismic
Hazard Model (NSHM) and the New Zealand Geotechnical Database (NZGD), together
with Vs30 estimates inferred from cone penetration tests (CPT) and standard
penetration tests (SPT). It fits separate geology and terrain models, updates
each using nearby observations, and combines their predictions.

For the **combined prediction after spatial conditioning**, use
`combined_mvn.tif` in grid mode or the `mvn_vs30` and `mvn_stdv` columns of
`vs30points.csv` in point mode.

## Installation

Install GDAL and its Python bindings through conda-forge. Grid mode also
requires the `gdal_calc.py` command on your PATH.

```bash
conda create -n Vs30Map -c conda-forge python=3.11 gdal pyproj numpy pandas scipy geopandas
conda activate Vs30Map

git clone --branch refactor/cleanup-data https://github.com/elshawy/Vs30_2026.git
cd Vs30_2026
python -m pip install -e .
```

The commands below assume you are in the repository root. The editable
installation also provides the `run-vs30calc` command, which you can use in
place of `python run_vs30calc.py`.

On first import of either model module, the package restores the large spatial
datasets from split archives. This can take several minutes, even when
requesting `--help`. An editable installation keeps the restored files in
the repository. With a regular installation, the installed package directory
must be writable. See [Large spatial datasets](#large-spatial-datasets).

## Quick start

### Predict at your own locations

Create a plain-text file named `locations.ll` with one WGS84 longitude and
latitude pair per row, in decimal degrees. The default format uses a single
space as the separator and has no header.

```text
172.6362 -43.5321
174.7762 -41.2866
```

```bash
python run_vs30calc.py --out ./vs30points --ll-path locations.ll
```

For a CSV with a header and columns `longitude,latitude`, add
`--col-sep ',' --skip-rows 1`.

### Generate a grid

For a regional run, specify the grid bounds in NZTM2000 meters (EPSG:2193).

```bash
python run_vs30calc.py --out ./vs30map_test --xmin 1470100 --xmax 1580100 --ymin 5150000 --ymax 5250000
```

For the default national extent at 100 m × 100 m resolution, run

```bash
python run_vs30calc.py --out ./vs30map
```

The grid bounds define cell edges. Predictions are evaluated at cell centers.
Valid coverage depends on the available spatial inputs.

**Choose a new output directory for each run.** The program stops if the
directory exists. Adding `--overwrite` deletes the entire directory and its
contents before recreating it.

## Outputs

Vs30 values are in **m/s**. Standard deviations are **dimensionless** and
refer to ln(Vs30). For example, a predicted Vs30 of 300 m/s with a log
standard deviation of 0.3 has a one-standard-deviation interval of
approximately 222–405 m/s under a lognormal model.

### Grid mode

Each prediction GeoTIFF contains Vs30 in band 1 and σlnVs30 in band 2.
Baseline predictions include the optional geology slope adjustment and
precede multivariate normal (MVN) conditioning.

| Model | Baseline | After MVN conditioning |
|---|---|---|
| Geology | `geology.tif` | `geology_mvn.tif` |
| Terrain | `terrain.tif` | `terrain_mvn.tif` |
| Combined | `combined.tif` | `combined_mvn.tif` |

The single-band rasters `gid.tif` and `tid.tif` contain the geology and
terrain category IDs. Grid runs with the hybrid geology model enabled also
produce `slope.tif`. Combined predictions require valid predictions from
both models.

### Point mode

`vs30points.csv` contains WGS84 longitude and latitude, NZTM2000 easting and
northing, category IDs (`gid`, `tid`), and the following prediction pairs.

| Model | Baseline Vs30 and σlnVs30 | Conditioned Vs30 and σlnVs30 |
|---|---|---|
| Geology | `geology_vs30`, `geology_stdv` | `geology_mvn_vs30`, `geology_mvn_stdv` |
| Terrain | `terrain_vs30`, `terrain_stdv` | `terrain_mvn_vs30`, `terrain_mvn_stdv` |
| Combined | `vs30`, `stdv` | `mvn_vs30`, `mvn_stdv` |

Missing CSV values are written as `NA`.

### Both modes

- `measured_sites.csv` retains its historical filename. It contains all loaded
  measurement-based and inferred records, their assigned categories, and
  baseline geology and terrain predictions at the input locations. These
  records contribute to model fitting and therefore do not constitute an
  independent validation dataset.
- `qgis.qgz` is a copy of the QGIS project template for the selected mode.

## Input data

Prepared inputs are read from [vs30/data](vs30/data/):

- `Vs30_DATA/`: Vs30 records (measurement-based and CPT/SPT-inferred), each
  with WGS84 coordinates, Vs30 in m/s and a record-specific σlnVs30. See
  [sites_load.py](vs30/sites_load.py) for the required columns.
- `QMAP/`: geology category polygons (Heron, 2023).
- `IWAHASHIYAMAZAKI22.tif`: terrain categories (Iwahashi and Yamazaki, 2022).
- `slope.tif`: slope raster used by the hybrid geology model.
- `qgis_points.qgz`, `qgis_rasters.qgz`: QGIS templates copied to the output.

Profile screening and the conversion of CPT and SPT data to Vs30 take place
before this workflow.

## Method

1. **Categories.** Each record and prediction location is assigned a geology
   category and a terrain category from its location.
2. **Category models.** For each category, Vs30 and σlnVs30 are estimated from
   the records in it, weighting each record by its uncertainty and its source.
3. **Baseline predictions.** The geology model can make Vs30 depend on slope
   within selected categories (hybrid model). The terrain model uses the
   category values directly.
4. **Spatial conditioning.** Each model is updated towards nearby records with
   a multivariate normal (MVN) update, using the residuals at the records.
5. **Combination.** Geology and terrain predictions are combined in log space,
   by default with inverse-variance weights. The combined σlnVs30 includes the
   spread between the two models.

Model parameters are set in the code: see the modules listed under
[Repository layout](#repository-layout).

## Command-line options

Run `python run_vs30calc.py --help` for the parser defined in
[params.py](vs30/params.py).

| Option | Default | Meaning |
|---|---|---|
| `--out` | `./vs30map_newgidtid` | Output directory |
| `--overwrite` | Off | Delete and recreate an existing output directory |
| `--nproc` | CPU count | Worker processes for MVN conditioning |
| `--xmin`, `--xmax` | 1060100, 2120100 | Western and eastern grid edges in NZTM2000 meters |
| `--ymin`, `--ymax` | 4730000, 6250100 | Southern and northern grid edges in NZTM2000 meters |
| `--dx`, `--dy` | 100, 100 | Easting and northing grid spacing in meters |
| `--ll-path` | Unset | Supply a location file to enable point mode |
| `--lon-col-ix`, `--lat-col-ix` | 0, 1 | Zero-based longitude and latitude column indices |
| `--col-sep` | Single space | Input location field separator |
| `--skip-rows` | 0 | Number of leading rows to skip |
| `--no-ghybrid` | Off | Disable slope-dependent geology predictions and scatter scaling |
| `--no-stdv-weight` | Off | Give geology and terrain equal weights of 0.5 each |
| `--k` | 1.0 | Variance exponent for model combination, ignored with equal weights |

The last two options control how geology and terrain predictions are
combined. They do not change the weights assigned to individual input
records during category fitting.

## Large spatial datasets

The terrain raster, slope raster, and QMAP `.shp` file are distributed as
split xz archives under `vs30/data/archive/`. The manifest records the
expected file sizes and SHA-256 checksums. Automatic restoration checks for
missing files and size mismatches, then verifies each newly extracted file
against its checksum.

To restore the files manually, run

```bash
python -m vs30.data_setup
```

Maintainers who replace a large spatial input should review `LARGE_FILES`
in [data_setup.py](vs30/data_setup.py), rebuild the archives, and commit the
updated archive parts and manifest.

```bash
python -m vs30.data_setup pack
```

## Repository layout

| File | Role |
|---|---|
| [run_vs30calc.py](run_vs30calc.py) | Command-line entry point |
| [vs30/vs30calc.py](vs30/vs30calc.py) | Workflow, parallel point processing, and output |
| [vs30/params.py](vs30/params.py) | Command-line arguments and defaults |
| [vs30/sites_load.py](vs30/sites_load.py) | Input records and coordinate transformation |
| [vs30/model.py](vs30/model.py) | Category fitting, raster utilities, and model combination |
| [vs30/model_geology.py](vs30/model_geology.py) | Geology categories and slope relationships |
| [vs30/model_terrain.py](vs30/model_terrain.py) | Terrain categories and predictions |
| [vs30/mvn.py](vs30/mvn.py) | Spatial conditioning for points and grids |
| [vs30/data_setup.py](vs30/data_setup.py) | Spatial data restoration and archive creation |
