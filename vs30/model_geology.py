"""
Geology model functions based on GNS QMAP geology categories and AhdiAk values.
"""
import os

import geopandas as gpd
import numpy as np
from osgeo import gdal, osr
from scipy import ndimage

from vs30.data_setup import ensure_data
from vs30.model import ID_NODATA, interpolate_raster, resample_raster, sample_raster

gdal.UseExceptions()
ensure_data()  # extract large data files from vs30/data/archive if missing

data = os.path.join(os.path.dirname(__file__), "data")
QMAP = os.path.join(data, "QMAP", "NZL_GNS_Classified_Polygons.shp")
#QMAP = os.path.join(data, "qmap4", "NZL_GNS_Classified_Polygons_V3.shp")
SLOPE = os.path.join(data, "slope.tif")
# map-grid slope: hybrid geology cells without slope take the nearest valid
# slope within this distance (m), see slope_map()
SLOPE_FILL_MAX_DIST = 2000.0
MODEL_NODATA = -32767
# hybrid model vs30 based on interpolation of slope
# group ID, log10(slope) array, vs30 array
HYBRID_VS30 = [
    [1,   np.log([0.0004, 0.161 ]), np.log([170, 242])],
    [2,   np.log([0.00177, 0.4 ]), np.log([221, 309])],
    [3,   np.log([0.00015, 0.151  ]), np.log([159, 244])],
    [4,   np.log([0.00007, 0.438 ]), np.log([160,303])],
    [5,   np.log([0.00055, 0.302  ]), np.log([133,354])],
    [6,   np.log([0.00033, 0.293  ]), np.log([189,311])],
    [7,   np.log([0.00028, 0.340   ]), np.log([188,352])],
    [8,   np.log([0.00411, 0.287  ]), np.log([144,601])],
    [11,  np.log([0.02245, 0.237  ]), np.log([192,292])],
    [12,  np.log([0.00045, 0.240  ]), np.log([121,239])],
    [13,  np.log([0.01047, 0.388  ]), np.log([192,1000])],
    [15,  np.log([0.00170, 0.427  ]), np.log([186,253])],
    [16,  np.log([0.01712, 0.494 ]), np.log([212,1859])],
    [17,  np.log([0.02087, 0.693  ]), np.log([817,1654])],
]
# hybrid model sigma reduction factors
HYBRID_SRF = np.array([1, 2,3,4,5,6,7,8,11,12,13,15,16,17]), np.array([0.994,0.963,0.889,0.965,0.951,0.941,0.941,0.793,0.888,0.931,0.752,0.917,0.458,0.84])


def model_id(points):
    """
    Returns the category ID index (including 0 for water) for given locations.
    points: 2D numpy array of NZTM coords

    Uses a spatial join (STRtree index) instead of an OGR spatial filter per
    point, which scanned the whole shapefile for every point (~12 minutes for
    the ~25k measured sites, now a few seconds).
    """
    polygons = gpd.read_file(QMAP, columns=["gid"])
    pts = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(points[:, 0], points[:, 1]), crs=polygons.crs
    )
    hits = gpd.sjoin(pts, polygons, how="inner", predicate="intersects")
    # a point on a shared boundary can match several polygons: keep the lowest
    # feature id, as the OGR layer scan returned the first matching feature
    hits = hits.sort_values("index_right", kind="stable")
    hits = hits[~hits.index.duplicated(keep="first")]

    # ocean is NaN while water polygons are 0
    values = np.full(len(points), ID_NODATA, dtype=np.uint8)
    values[hits.index.to_numpy()] = hits["gid"].to_numpy().astype(np.uint8)
    return values


def model_id_fast(points, paths, grid):
    """
    Faster version of model_id that uses rasterisation instead of polygons.
    points: 2D numpy array of NZTM coords
    """
    gid_tif = model_id_map(paths, grid)
    return interpolate_raster(points, gid_tif)


def model_id_map(paths, grid):
    """
    Optimised polygon search using geotiff rasterisation.
    """
    path = os.path.join(paths.out, "gid.tif")
    if os.path.isfile(path):
        return path
    # make sure output raster has a nicely defined projection
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(2193)
    # calling Rasterize without saving result to variable will fail
    ds = gdal.Rasterize(
        path,
        QMAP,
        creationOptions=["COMPRESS=DEFLATE", "BIGTIFF=YES"],
        outputSRS=srs,
        outputBounds=[grid.xmin, grid.ymin, grid.xmax, grid.ymax],
        xRes=grid.dx,
        yRes=grid.dy,
        noData=ID_NODATA,
        attribute="gid",
        outputType=gdal.GDT_Byte,
    )
    band = ds.GetRasterBand(1)
    band.SetDescription("Geology ID Index")
    band = None
    ds = None
    return path


def slope_map(paths, grid):
    """
    Slope on the mapping grid, written to <out>/slope.tif and used for the map
    only (model_val_map). Sites/points do not use it: model_val reads the
    original SLOPE at their exact location (see sample_raster).

    1. Resample: the original slope (SLOPE) is nearest-resampled to match the
       mapping grid extent and resolution (grid.xmin..xmax, ymin..ymax, dx, dy),
       i.e. each cell gets the original slope pixel under its centre.
    2. Fill (extend): on that same mapping grid, cells of a hybrid geology group
       (gid.tif, same grid) with no slope take the slope of the nearest cell that
       has one, if it is within SLOPE_FILL_MAX_DIST m. These are mostly coastal
       cells whose centre falls on a no-data pixel of the original slope.
       Cells that have a slope are not changed, and no other cell is filled.
       Water and ocean cells (gid 0 / ID_NODATA) are not filled either; they
       get no vs30 later in the map step anyway (_hyb_calc leaves them NaN).
    """
    dst = os.path.join(paths.out, "slope.tif")
    if os.path.isfile(dst):
        ds = gdal.Open(dst, gdal.GA_ReadOnly)
        done = ds.GetMetadataItem("SLOPE_FILL_MAX_DIST") is not None
        ds = None
        if done:
            return dst
        # written by an older version without the fill: rebuild it
        os.remove(dst)
    resample_raster(
        SLOPE, dst, grid.xmin, grid.xmax, grid.ymin, grid.ymax, grid.dx, grid.dy
    )
    _fill_slope_gaps(dst, model_id_map(paths, grid), SLOPE_FILL_MAX_DIST)
    return dst


def _fill_slope_gaps(slope_tif, gid_tif, max_dist):
    """
    In place: give hybrid geology cells without slope the nearest valid slope
    within max_dist (m). slope_tif and gid_tif share the mapping grid.
    """
    ds = gdal.Open(slope_tif, gdal.GA_Update)
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    slope = band.ReadAsArray()
    gds = gdal.Open(gid_tif, gdal.GA_ReadOnly)
    gid = gds.GetRasterBand(1).ReadAsArray()
    gds = None
    dx, dy = abs(ds.GetGeoTransform()[1]), abs(ds.GetGeoTransform()[5])

    missing = (slope == nodata) | ~np.isfinite(slope)
    gap = missing & np.isin(gid, [spec[0] for spec in HYBRID_VS30])
    del gid
    n_filled = 0
    if gap.any() and not missing.all():
        # index of the nearest cell with slope, for every cell
        ir, ic = ndimage.distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        del missing
        r, c = np.nonzero(gap)
        nr, nc = ir[r, c], ic[r, c]
        del ir, ic
        ok = np.hypot((nr - r) * dy, (nc - c) * dx) <= max_dist
        slope[r[ok], c[ok]] = slope[nr[ok], nc[ok]]
        n_filled = int(ok.sum())
        band.WriteArray(slope)
    ds.SetMetadataItem("SLOPE_FILL_MAX_DIST", str(max_dist))
    ds.SetMetadataItem("SLOPE_FILLED_CELLS", str(n_filled))
    ds.SetMetadataItem("SLOPE_UNFILLED_CELLS", str(int(gap.sum()) - n_filled))
    band = None
    ds = None


def _hyb_calc(
    geol, model, gid, slope=None, nan=np.nan
):
    """
    Return model values given inputs.
    """
    # sigma reduction factors
    if geol.hybrid:
        model = np.copy(model)
        model[HYBRID_SRF[0] - 1, 1] *= HYBRID_SRF[1]
    # output
    vs30 = np.full(gid.shape, nan, dtype=np.float32)
    stdv = np.copy(vs30)
    # water points are NaN
    w_mask = (gid != ID_NODATA) & (gid != 0)
    vs30[w_mask], stdv[w_mask] = model[gid[w_mask] - 1].T
    if geol.hybrid:
        # slope must be NaN where unknown (no data): vs30 and stdv are NaN
        # there, log() is only applied to valid slope
        slope = np.array(slope, dtype=np.float32)
        s_valid = np.isfinite(slope)
        # prevent -Inf from log(0)
        slope[s_valid & (slope == 0)] = 1e-9
        for spec in HYBRID_VS30:
            in_group = gid == spec[0]
            no_slope = in_group & ~s_valid
            vs30[no_slope] = np.nan
            stdv[no_slope] = np.nan
            w_mask = np.where(in_group & s_valid)
            vs30[w_mask] = np.exp(np.interp(np.log(slope[w_mask]), spec[1], spec[2]))
            vs30[~np.isnan(vs30)] = np.minimum(vs30[~np.isnan(vs30)], 1500.0)

    return vs30, stdv


def model_val(ids, model, opts, paths=None, points=None, grid=None):
    """
    Return model values for IDs (vs30, stdv).
    """
    # collect inputs
    ids = model_id(points) if ids is None else ids
    slope = None
    if opts.hybrid:
        # Sites/points take slope from the ORIGINAL raster (SLOPE) at their exact
        # location, not from the resampled map-grid slope.tif written by
        # slope_map(): that file holds each 100 m cell's centre value (nearest
        # resampling), which can be up to ~70 m from the site and fall on a
        # different (or no-data) pixel. NaN where no data / outside the raster.
        slope = sample_raster(points, SLOPE).astype(np.float32)
    # run
    return np.column_stack(_hyb_calc(opts, model, ids, slope=slope))


def model_val_map(paths, grid, model, opts):
    """
    Make a tif map of model values.
    """
    path = os.path.join(paths.out, "geology.tif")
    # geology grid
    gid_tif = model_id_map(paths, grid)
    gds = gdal.Open(gid_tif, gdal.GA_ReadOnly)
    g_band = gds.GetRasterBand(1)
    s_val = None
    if opts.hybrid:
        slope_tif = slope_map(paths, grid)
        sds = gdal.Open(slope_tif, gdal.GA_ReadOnly)
        s_band = sds.GetRasterBand(1)
        s_nodata = s_band.GetNoDataValue()
    # output
    driver = gdal.GetDriverByName("GTiff")
    ods = driver.Create(
        path,
        xsize=grid.nx,
        ysize=grid.ny,
        bands=2,
        eType=gdal.GDT_Float32,
        options=["COMPRESS=DEFLATE", "BIGTIFF=YES"],
    )
    ods.SetGeoTransform(gds.GetGeoTransform())
    ods.SetProjection(gds.GetProjection())
    band_vs30 = ods.GetRasterBand(1)
    band_stdv = ods.GetRasterBand(2)
    band_vs30.SetDescription("Vs30")
    band_stdv.SetDescription("Standard Deviation")
    band_vs30.SetNoDataValue(MODEL_NODATA)
    band_stdv.SetNoDataValue(MODEL_NODATA)

    # processing chunk/block sizing
    block = band_vs30.GetBlockSize()
    nxb = (int)((grid.nx + block[0] - 1) / block[0])
    nyb = (int)((grid.ny + block[1] - 1) / block[1])

    for x in range(nxb):
        xoff = x * block[0]
        # last block may be smaller
        if x == nxb - 1:
            block[0] = grid.nx - x * block[0]
        # reset y block size
        block_y = block[1]

        for y in range(nyb):
            yoff = y * block[1]
            # last block may be smaller
            if y == nyb - 1:
                block_y = grid.ny - y * block[1]

            # determine results on block
            g_val = g_band.ReadAsArray(
                xoff=xoff, yoff=yoff, win_xsize=block[0], win_ysize=block_y
            )
            if opts.hybrid:
                s_val = s_band.ReadAsArray(
                    xoff=xoff, yoff=yoff, win_xsize=block[0], win_ysize=block_y
                ).astype(np.float32)
                if s_nodata is not None:
                    s_val[s_val == s_nodata] = np.nan
            result_vs30, result_stdv = _hyb_calc(
                opts, model, g_val, slope=s_val, nan=MODEL_NODATA
            )
            # write results
            band_vs30.WriteArray(result_vs30, xoff=xoff, yoff=yoff)
            band_stdv.WriteArray(result_stdv, xoff=xoff, yoff=yoff)
    # close
    band_vs30 = None
    band_stdv = None
    ods = None
    return path
