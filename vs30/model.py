"""
Shared model functions for processing GIS data and processing/combining models.
"""

from math import exp, log, sqrt
import os
import pandas as pd
import numpy as np
from osgeo import gdal, gdalconst

gdal.UseExceptions()

ID_NODATA = 255


def interpolate_raster(points, raster, band=1):
    """
    Returns values of raster at points (nearneighbour).
    points: 2D numpy array of coords in raster srs.
    """
    r = gdal.Open(raster, gdal.GA_ReadOnly)
    t = r.GetGeoTransform()
    b = r.GetRasterBand(band)
    n = b.GetNoDataValue()

    x = np.floor((points[:, 0] - t[0]) / t[1]).astype(np.int32)
    y = np.floor((points[:, 1] - t[3]) / t[5]).astype(np.int32)
    valid = np.where((x >= 0) & (x < r.RasterXSize) & (y >= 0) & (y < r.RasterYSize))
    v = np.full(
        len(points), ID_NODATA, dtype=b.ReadAsArray(win_xsize=1, win_ysize=1).dtype
    )
    v[valid] = b.ReadAsArray()[y[valid], x[valid]]
    # defined nodata in case nodata in tif is different, so model_val() understands
    if n != ID_NODATA:
        v = np.where(v == n, ID_NODATA, v)

    b = None
    r = None
    return v


def resample_raster(
    src, dst, xmin, xmax, ymin, ymax, xd, yd, alg=gdalconst.GRIORA_NearestNeighbour
):
    """
    Resample Tif File.
    """
    gdal.Warp(
        dst,
        src,
        creationOptions=["COMPRESS=DEFLATE", "BIGTIFF=YES"],
        outputBounds=[xmin, ymin, xmax, ymax],
        xRes=xd,
        yRes=yd,
        resampleAlg=alg,
    )


def combine_models(opts, vs30a, stdva, vs30b, stdvb):
    """
    Combine 2 models.
    """
    if opts.stdv_weight:
        m_a = (stdva**2) ** -opts.k
        m_b = (stdvb**2) ** -opts.k
        w_a = m_a / (m_a + m_b)
        w_b = m_b / (m_a + m_b)
    else:
        w_a = 0.5
        w_b = 0.5

    log_ab = np.log(vs30a) * w_a + np.log(vs30b) * w_b
    stdv = np.sqrt(w_a * ((np.log(vs30a) - log_ab) ** 2 + stdva**2)+ w_b * ((np.log(vs30b) - log_ab) ** 2 + stdvb**2))
    #stdv = np.sqrt(w_a * (stdva**2) + w_b * (stdvb**2))
    return np.exp(log_ab), stdv


def combine_tiff(out_dir, filename, grid, opts, a, b):
    """
    Combine geology and terrain models (given path to geotiff files).
    """
    # model a
    ads = gdal.Open(a, gdal.GA_ReadOnly)
    a_vs30 = ads.GetRasterBand(1)
    a_stdv = ads.GetRasterBand(2)
    # model b
    bds = gdal.Open(b, gdal.GA_ReadOnly)
    b_vs30 = bds.GetRasterBand(1)
    b_stdv = bds.GetRasterBand(2)
    # output
    driver = gdal.GetDriverByName("GTiff")
    ods = driver.Create(
        os.path.join(out_dir, filename),
        xsize=grid.nx,
        ysize=grid.ny,
        bands=2,
        eType=gdal.GDT_Float32,
        options=["COMPRESS=DEFLATE", "BIGTIFF=YES"],
    )
    ods.SetGeoTransform(ads.GetGeoTransform())
    ods.SetProjection(ads.GetProjection())
    o_vs30 = ods.GetRasterBand(1)
    o_stdv = ods.GetRasterBand(2)
    o_vs30.SetDescription("Vs30")
    o_stdv.SetDescription("Standard Deviation")
    vnd = a_vs30.GetNoDataValue()
    snd = a_stdv.GetNoDataValue()
    o_vs30.SetNoDataValue(vnd)
    o_stdv.SetNoDataValue(snd)

    # processing chunk/block sizing
    block = o_vs30.GetBlockSize()
    nxb = int((grid.nx + block[0] - 1) / block[0])
    nyb = int((grid.ny + block[1] - 1) / block[1])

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
            avv = a_vs30.ReadAsArray(
                xoff=xoff, yoff=yoff, win_xsize=block[0], win_ysize=block_y
            )
            avv[avv == vnd] = np.nan
            asv = a_stdv.ReadAsArray(
                xoff=xoff, yoff=yoff, win_xsize=block[0], win_ysize=block_y
            )
            asv[asv == snd] = np.nan
            bvv = b_vs30.ReadAsArray(
                xoff=xoff, yoff=yoff, win_xsize=block[0], win_ysize=block_y
            )
            bvv[bvv == vnd] = np.nan
            bsv = b_stdv.ReadAsArray(
                xoff=xoff, yoff=yoff, win_xsize=block[0], win_ysize=block_y
            )
            bsv[bsv == snd] = np.nan
            vs30, stdv = combine_models(opts, avv, asv, bvv, bsv)

            # write results
            o_vs30.WriteArray(vs30, xoff=xoff, yoff=yoff)
            o_stdv.WriteArray(stdv, xoff=xoff, yoff=yoff)
    # close
    o_vs30 = None
    o_stdv = None
    ods = None


def cluster_update(prior, sites, letter):
    # creates a model from the distribution of measured sites as clustered
    # prior: prior model, values only taken if no measurements available for ID
    posterior = np.copy(prior)
    # looping through model IDs
    for m in range(len(posterior)):
        vs_sum = 0
        # add 1 because IDs being used start at 1 in tiffs
        idtable = sites[sites[f"{letter}id"] == m + 1]
        clusters = idtable[f"{letter}cluster"].value_counts()
        # overall N is one per cluster, clusters labeled -1 are individual clusters
        n = len(clusters)
        if -1 in clusters.index:
            n += clusters[-1] - 1
        if n == 0:
            continue
        w = np.repeat(1 / n, len(idtable))
        for c in clusters.index:
            cidx = idtable[f"{letter}cluster"] == c
            ctable = idtable[cidx]
            if c == -1:
                # values not part of cluster, weight = 1 per value
                vs_sum += sum(np.log(ctable.vs30.values))
            else:
                # values in cluster, weight = 1 / cluster_size per value
                vs_sum += sum(np.log(ctable.vs30)) / len(ctable)
                w[cidx] /= len(ctable)
        posterior[m, 0] = exp(vs_sum / n)
        posterior[m, 1] = np.sqrt(
            sum(w * (np.log(idtable.vs30.values) - vs_sum / n) ** 2)
        )

    return posterior


def _new_mean(mu_0, n0, var, y):
    return exp((n0 / var * log(mu_0) + log(y) / var) / (n0 / var + 1 / var))


def _new_var(sigma_0, n0, uncertainty, mu_0, y):
    mean_shift = (n0 / (n0 + 1)) * (log(y) - log(mu_0)) ** 2
    return (n0 * sigma_0 * sigma_0 + uncertainty * uncertainty + mean_shift) / (n0 + 1)


def _get_wsi_weights(subset, alpha=1):
    """
    Computes the dynamic source-dependent weighting factor (w_si)
    for each sample.

    Group definitions and target proportions (pk):
      - Measured: source in ["nshm", "nzgd_sw"] -> pk = 0.50
      - CPT: source == "cptspt" and type == 1 -> pk = 0.25
      - SPT: source == "cptspt" and type == 2 -> pk = 0.25

    Formula:
        w_si = pk / (n_k + alpha)
    """

    N = len(subset)
    w_si = np.ones(N, dtype=float)

    if "source" not in subset.columns:
        return w_si

    source = subset["source"].astype(str).str.lower()

    if "type" in subset.columns:
        type_series = pd.to_numeric(
            subset["type"], errors="coerce"
        )
    else:
        type_series = pd.Series(
            np.nan, index=subset.index
        )

    # Validate CPT/SPT type
    invalid_type = (
        (source == "cptspt")
        & ~type_series.isin([1, 2])
    )

    if invalid_type.any():
        raise ValueError(
            f"{invalid_type.sum()} CPT/SPT rows have "
            "invalid or missing type. "
            "Expected numeric type 1 or 2."
        )

    # 1. Identify data groups
    measured_mask = source.isin(["nshm", "nzgd_sw"])

    cpt_mask = (
        (source == "cptspt") & (type_series == 1)
    )

    spt_mask = (
        (source == "cptspt") & (type_series == 2)
    )

    # 2. Calculate sample counts
    n_measured = int(measured_mask.sum())
    n_cpt = int(cpt_mask.sum())
    n_spt = int(spt_mask.sum())

    # 3. Apply source-dependent weights
    if n_measured > 0:
        w_si[measured_mask.to_numpy()] = (
            0.50 / (n_measured + alpha)
        )

    if n_cpt > 0:
        w_si[cpt_mask.to_numpy()] = (
            0.25 / (n_cpt + alpha)
        )

    if n_spt > 0:
        w_si[spt_mask.to_numpy()] = (
            0.25 / (n_spt + alpha)
        )

    # 4. Fallback for unmatched rows
    unmatched = w_si == 1.0

    if np.any(unmatched):
        n_unmatched = int(unmatched.sum())
        w_si[unmatched] = (
            1.0 / (n_unmatched + alpha)
        )

    return w_si

def posterior(sites, idcol, n_prior=3, min_sigma=0.5, method="weighted"):
    """
    Fast posterior model generation from measured sites leveraging dynamic w_si and w_ui weights.
    Calculates the representative Vs30 (geometric mean) and standard deviation strictly in the log-domain.

    sites: DataFrame containing vs30, uncertainty, and source
    idcol: model ID column name in sites, e.g., 'gid' or 'tid'
    n_prior: retained for compatibility, not used
    min_sigma: minimum model_stdv allowed
    method: only "weighted" is supported
    """

    if method != "weighted":
        raise ValueError(
            "Bayesian method is not supported in this version. Use method='weighted' instead."
        )

    if not isinstance(sites, pd.DataFrame):
        raise TypeError(f"sites must be a pandas DataFrame, got {type(sites)}")

    if idcol not in sites.columns:
        raise ValueError(
            f"Column '{idcol}' not found in sites DataFrame. "
            f"Available columns: {sites.columns.tolist()}"
        )

    required_cols = ["vs30", "uncertainty"]
    for col in required_cols:
        if col not in sites.columns:
            raise ValueError(f"Column '{col}' not found in sites DataFrame.")

    # ---------------------------------------------------------
    # Clean data once
    # ---------------------------------------------------------
    df = sites.copy()

    df[idcol] = pd.to_numeric(df[idcol], errors="coerce")
    df["vs30"] = pd.to_numeric(df["vs30"], errors="coerce")
    df["uncertainty"] = pd.to_numeric(df["uncertainty"], errors="coerce")

    valid = (
        np.isfinite(df[idcol])
        & np.isfinite(df["vs30"])
        & np.isfinite(df["uncertainty"])
        & (df["uncertainty"] > 0)
        & (df["vs30"] > 0)
    )

    df = df.loc[valid].copy()

    if len(df) == 0:
        return np.column_stack((np.zeros(0), np.zeros(0)))

    df[idcol] = df[idcol].astype(int)
    max_id = int(df[idcol].max())

    vs30 = np.zeros(max_id, dtype=float)
    stdv = np.full(max_id, min_sigma, dtype=float)

    # ---------------------------------------------------------
    # Fast groupby loop
    # ---------------------------------------------------------
    for class_id, subset in df.groupby(idcol, sort=False):
        if class_id < 1:
            continue

        idx = class_id - 1

        v = subset["vs30"].to_numpy(dtype=float)
        u = subset["uncertainty"].to_numpy(dtype=float)

        # 1. Calculate measurement uncertainty weight (w_ui)
        w_ui = 1.0 / (u ** 2)

        # 2. Calculate source-dependent regularization weight (w_si)
        # Using alpha=3 to control saturation threshold
        w_si = _get_wsi_weights(subset, alpha=3)

        # 3. Combine both constraints into final sample weight
        w = w_ui * w_si

        # Convert Vs30 data into the natural logarithmic domain
        ln_v = np.log(v)
        
        # Calculate the log-weighted mean (mu_ln) utilizing the combined weights
        ln_mean = np.average(ln_v, weights=w)

        # Derive the final representative Vs30 (geometric mean) by applying the exponential function
        # This ensures the representative value strictly corresponds to the log-domain central tendency
        vs30[idx] = np.exp(ln_mean)

        eff_count = len(subset)

        if eff_count > 3:
            # Model uncertainty is rigorously quantified through the standard deviation 
            # of the within-borehole bias in the log-domain. The term (ln_v - ln_mean) 
            # explicitly captures this bias for robust regional spatial characterization.
            sigma = np.sqrt(
                np.average((ln_v - ln_mean) ** 2, weights=w)
            )

            if np.isfinite(sigma):
                stdv[idx] = sigma
            else:
                stdv[idx] = min_sigma
        else:
            stdv[idx] = min_sigma

    return np.column_stack((vs30, stdv))
