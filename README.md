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

The package reads prepared inputs from [vs30/data](vs30/data/). Profile
screening, conversion of CPT and SPT measurements to shear-wave velocity,
and extrapolation of shallow profiles to 30 m take place before this workflow.

### Vs30 records

[sites_load.py](vs30/sites_load.py) reads three files from
[Vs30_DATA](vs30/data/Vs30_DATA/).

| File | Source code | Weighting group |
|---|---|---|
| `Vs30_NSHM_trim.csv` | `nshm` | Measurement-based |
| `Vs30_NZGD_SW.csv` | `nzgd_sw` | Measurement-based, surface-wave measurements |
| `Vs30_CPTSPT_trim.csv` | `cptspt` | CPT-inferred for `type=1`, SPT-inferred for `type=2` |

Required column names are case-insensitive.

| Column | Meaning |
|---|---|
| `Station` | Input record identifier |
| `Longitude`, `Latitude` | WGS84 coordinates in decimal degrees (EPSG:4326) |
| `Vs30` | Measurement-based or inferred Vs30 in m/s |
| `sigma_lnVs30` | Record-specific standard deviation of ln(Vs30) |
| `Q` | Quality code retained for reporting |
| `type` | Required only for the CPT/SPT file, with numeric values 1 or 2 |

The loader converts coordinates to NZTM2000 for spatial calculations and
copies `sigma_lnVs30` directly to `uncertainty`. It does not assign
uncertainties or exclude records based on `Q`. The standard workflow loads
the CPT/SPT file without spatial downsampling. Record counts may exceed the
number of distinct locations.

### Spatial inputs

| Path relative to `vs30/data/` | Purpose |
|---|---|
| `QMAP/NZL_GNS_Classified_Polygons.*` | Classified New Zealand QMAP polygons (Heron, 2023), with category field `gid` |
| `IWAHASHIYAMAZAKI22.tif` | Terrain categories from Iwahashi and Yamazaki (2022) |
| `slope.tif` | Source slope raster for the hybrid geology model |
| `qgis_points.qgz`, `qgis_rasters.qgz` | QGIS templates for point and grid outputs |
| `archive/` | Split spatial data archives and their manifest |

## Method

### 1. Assign geology and terrain categories

For input records and requested points, assign the geology category from
the intersecting QMAP polygon and the terrain category from the source
raster cell containing the location. For grid predictions, rasterize the
geology polygons and resample the terrain raster onto the same NZTM2000
grid using nearest-neighbor resampling.

### 2. Estimate category-specific Vs30 and variability

[model.py](vs30/model.py) fits each geology and terrain category separately.
Records used in a category must have a positive category ID, a positive
Vs30, and a positive input uncertainty, all finite.

For record $i$ in source group $g$, let $u_i$ denote the supplied standard
deviation of ln(Vs30) and $n_g$ the number of eligible records from that
group in the current category. The record weight is

$$
w_i = \frac{1}{u_i^2}\frac{p_g}{n_g+\alpha}, \qquad \alpha=3.
$$

The source factors $p_g$ are 0.50 for measurement-based records, 0.25 for
CPT and 0.25 for SPT. NSHM and NZGD surface-wave records share one group.
The resulting contribution of each group depends on both its sample count
and the uncertainties of its records.

With $y_i = \ln(V_{s30,i})$, the category estimate is the weighted geometric
mean, $\exp(\mu)$, where

$$
\mu = \frac{\sum_i w_i y_i}{\sum_i w_i}, \qquad
\sigma = \sqrt{\frac{\sum_i w_i (y_i-\mu)^2}{\sum_i w_i}}.
$$

Here $\sigma$ describes the spread of log Vs30 across records within the
category. It is distinct from the standard error of the category mean.
Categories with one to three eligible records use a fallback log standard
deviation of 0.5 before any slope-related adjustment.

### 3. Evaluate the baseline models

**Geology.** By default, [model_geology.py](vs30/model_geology.py) uses
predefined slope relationships for the 14 categories in `HYBRID_VS30`.
It interpolates ln(Vs30) linearly against ln(slope) and uses the endpoint
values outside the tabulated slope range. It multiplies the corresponding
category standard deviations by the factors in `HYBRID_SRF`. Other categories
retain their category estimates, subject to the hybrid-mode cap of 1,500 m/s
on geology predictions.

Input records and requested points use the original slope raster. Grid mode
samples slope at grid cell centers. Where a hybrid geology cell lacks slope,
the grid workflow uses the nearest valid grid slope if it lies within 2 km.
This gap filling applies only to the grid. A point prediction can therefore
differ from the value of the grid cell containing that point, particularly
near the coast.

**Terrain.** [model_terrain.py](vs30/model_terrain.py) looks up the fitted
terrain category parameters. At prediction time, TID 12 uses TID 11
parameters. The reported terrain ID retains the source classification.

### 4. Condition each model on nearby Vs30 records

[mvn.py](vs30/mvn.py) applies MVN conditioning separately to the geology
and terrain models. For each input record, the residual is

$$
r_i=\ln(V_{s30,i}^{\mathrm{data}})-\ln(V_{s30,i}^{\mathrm{model}}).
$$

The update uses these unstandardized log residuals. Spatial correlation
parameters are specified in the code and are not fitted during a map run.

The search includes records within 10 km, up to the distance of the 500th
nearest available record, including ties. For each pair of locations,
the covariance combines distance decay with a reduction factor based on
the difference between the two baseline log predictions:

$$
K_{ij}=\sigma_i\sigma_j
\exp\left(-\frac{\max(h_{ij},0.1)}{\phi}\right)
\exp\left(-2|\mu_i-\mu_j|\right).
$$

Here $h_{ij}$ is separation in meters, $\mu_i$ is the baseline log prediction,
and $\sigma_i$ is its model log standard deviation. The exponential
correlation length $\phi$ is **439 m for geology** and **1,199 m for terrain**.
The covariance reduction factor applies to observation–observation and
prediction–observation pairs. The default update adds $u_i^2$ to each
observation diagonal entry to account for input uncertainty.

### 5. Combine the two models

The workflow combines the baseline predictions and the conditioned
predictions separately. For model $j$ (geology or terrain), the default
weighting uses $k=1$, giving inverse-variance weights in log space:

$$
a_j=\frac{(\sigma_j^2)^{-k}}{\sum_l(\sigma_l^2)^{-k}}, \qquad
\mu_c=\sum_j a_j\mu_j.
$$

The reported combined Vs30 is $\exp(\mu_c)$. The combined variance includes
the variance within each model and the spread between the two predictions:

$$
\sigma_c^2=\sum_j a_j\left[\sigma_j^2+(\mu_j-\mu_c)^2\right].
$$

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
