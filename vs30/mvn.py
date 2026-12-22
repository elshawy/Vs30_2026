"""
MVN (multivariate normal distribution)
for modifying vs30 values based on proximity to measured values.

Key change (noisy handling):
- sites.uncertainty is assumed to be STD DEV in natural-log space of vs30.
- Treat measurement noise as a nugget term R added to the observation covariance:
    A = K + R
  rather than shrinking residuals by omega.

Other speedups (no math change):
- np.exp instead of np.e ** x
- cache pandas columns to NumPy arrays
- avoid explicit inverse (inv) -> linear solves
"""
import os
import time
import logging
from multiprocessing import Pool
from shutil import copyfile

import numpy as np
from osgeo import gdal
from threadpoolctl import threadpool_limits

from vs30.log_utils import format_duration

logger = logging.getLogger(__name__)


def _corr_func(distances, model):
    """
    Correlation function by distance.
    """
    if model == "geology":
        phi = 439
    elif model == "terrain":
        phi = 1199
    else:
        raise ValueError("unknown model")
    return np.exp(-(np.maximum(0.1, distances) / phi))


def _tcrossprod(x):
    """Outer product from 1d array."""
    return x[:, np.newaxis] * x


def _dists(x):
    """Euclidean distance from 2d diff array."""
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def _xy2complex(x):
    """Convert 2D coordinates to complex numbers."""
    c = x[:, 0].astype(np.complex64)
    c.imag += x[:, 1]
    return c


def _dist_mat(x):
    """Distance matrix between complex numbers or scalar values."""
    return np.abs(x[:, np.newaxis] - x)


def _mvn(
    model_locs,
    model_vs30,
    model_stdv,
    sites,
    model_name,
    cov_reduc=2, # need to be changed into 2 , if the ratio btw 2 Vs30 data is 3, then barely correlated
    noisy=True,
    #tau=0.15,
    max_dist=10000,
    max_points=500,
):
    """
    Modify model with observed locations.

    Assumptions:
    - model_stdv and sites.uncertainty are in ln(vs30) standard deviation units.
    - If noisy=True, measurement noise enters as nugget:
        A = K + R, R = diag(uncertainty^2)
      (and residuals are NOT shrunk).
    """
    # cut not-applicable sites to prevent nan propagation
    sites = sites[~np.isnan(sites[f"{model_name}_vs30"])]

    # ---- Cache columns to NumPy once ----
    obs_e = sites.easting.to_numpy()
    obs_n = sites.northing.to_numpy()
    obs_locs = np.column_stack((obs_e, obs_n)).astype(np.float32, copy=False)

    obs_model_stdv = sites[f"{model_name}_stdv"].to_numpy()  # ln-std of model at obs
    obs_model_vs30 = sites[f"{model_name}_vs30"].to_numpy()
    obs_vs30 = sites.vs30.to_numpy()
    obs_unc_ln = sites.uncertainty.to_numpy() if noisy else None  # ln-std measurement noise

    # residuals in ln-space
    obs_residuals = np.log(obs_vs30 / obs_model_vs30)

    # default outputs if no sites closeby
    pred = np.log(model_vs30)
    var = model_stdv**2 * _corr_func(0, model_name)

    prev_model_loc = None
    min_dist = None

    for i, model_loc in enumerate(model_locs):
        if np.isnan(model_vs30[i]):
            continue

        # skip recomputation if last closest obs is still too far given movement
        if prev_model_loc is not None:
            movement = _dists(np.atleast_2d(model_loc - prev_model_loc))[0]
            if (min_dist is not None) and (min_dist - movement > max_dist):
                continue

        distances = _dists(obs_locs - model_loc)

        # Keep original behavior (note: -1 is a bit odd but kept to avoid output change)
        max_points_i = min(max_points, len(distances)) - 1
        min_dist, cutoff_dist = np.partition(distances, [0, max_points_i])[[0, max_points_i]]
        prev_model_loc = model_loc

        if min_dist > max_dist:
            continue

        loc_mask = distances <= min(max_dist, cutoff_dist)

        # Build covariance among [prediction point + selected observation points]
        cov_matrix = _dist_mat(_xy2complex(np.vstack((model_loc, obs_locs[loc_mask]))))
        cov_matrix = _corr_func(cov_matrix, model_name)

        # scale by process std devs (ln-space)
        cov_matrix *= _tcrossprod(np.insert(obs_model_stdv[loc_mask], 0, model_stdv[i]))

        # cov reduction factors (unchanged)
        if cov_reduc > 0:
            cov_matrix *= np.exp(
                -cov_reduc
                * _dist_mat(
                    np.insert(
                        np.log(obs_model_vs30[loc_mask]),
                        0,
                        pred[i],
                    )
                )
            )

        # ---- Noisy observation handling (nugget) ----
        # K = covariance among observation points
        # k = covariance between prediction point and observations
        K = cov_matrix[1:, 1:]
        k = cov_matrix[0, 1:]

        # A = K + R (R is diagonal measurement-noise variance in ln-space)
        if noisy:
            # R is diag(sigma_eps^2)
            # NOTE: if you also want to include additional "representativeness error",
            # you can do: obs_unc_eff = sqrt(obs_unc_ln^2 + tau^2)
            tightness_factor = 1
            R_diag = ( (obs_unc_ln[loc_mask] * tightness_factor) ** 2 )
            #R_diag = (obs_unc_ln[loc_mask] ** 2).astype(K.dtype, copy=False)
            #obs_unc_eff = np.sqrt(obs_unc_ln[loc_mask]**2 + tau**2)
            #R_diag = (obs_unc_eff ** 2).astype(K.dtype, copy=False)
            A = K.copy()
            A[np.diag_indices_from(A)] += R_diag
        else:
            A = K

        b = obs_residuals[loc_mask]
        c = cov_matrix[1:, 0]  # same as k.T if symmetric

        # Solve A x = b and A y = c (avoid inverse)
        x = np.linalg.solve(A, b)
        y = np.linalg.solve(A, c)

        pred[i] += k @ x
        var[i] = cov_matrix[0, 0] - (k @ y)

    return model_vs30 * np.exp(pred - np.log(model_vs30)), np.sqrt(var)


def mvn_table(table, sites, model_name):
    """Run MVN over DataFrame. multiprocessing.Pool.map friendly."""
    ix0_table = table.reset_index(drop=True)
    logger.debug(
        f"Running MVN on {len(ix0_table)} points for "
        f"model {model_name} on process {os.getpid()}"
    )
    result = np.column_stack(
        _mvn(
            ix0_table[["easting", "northing"]].values,
            # plain arrays as in mvn_tiff: on a pandas Series, _mvn's in-place
            # pred[i] += ... (float64 into float32) is refused by pandas
            ix0_table[f"{model_name}_vs30"].to_numpy(),
            ix0_table[f"{model_name}_stdv"].to_numpy(),
            sites,
            model_name,
        )
    )
    logger.debug(
        f"Completed MVN on {len(ix0_table)} points for "
        f"model {model_name} on process {os.getpid()}"
    )
    return result


def _mvn_tiff_worker(tif_path, x_offset, y_offset, x_size, y_size, sites, model_name):
    """Works on single tif block as split by mvn_tiff."""
    tif_ds = gdal.Open(tif_path, gdal.GA_ReadOnly)
    tif_trans = tif_ds.GetGeoTransform()
    vs30_band = tif_ds.GetRasterBand(1)
    stdv_band = tif_ds.GetRasterBand(2)
    vs30_nd = vs30_band.GetNoDataValue()
    stdv_nd = stdv_band.GetNoDataValue()

    vs30_val = vs30_band.ReadAsArray(
        xoff=x_offset, yoff=y_offset, win_xsize=x_size, win_ysize=y_size
    ).flatten()
    vs30_val[vs30_val == vs30_nd] = np.nan

    stdv_val = stdv_band.ReadAsArray(
        xoff=x_offset, yoff=y_offset, win_xsize=x_size, win_ysize=y_size
    ).flatten()
    stdv_val[stdv_val == stdv_nd] = np.nan

    locs = np.vstack(
        np.mgrid[
            tif_trans[0] + (x_offset + 0.5) * tif_trans[1] : tif_trans[0]
            + (x_offset + 0.5 + x_size) * tif_trans[1] : tif_trans[1],
            tif_trans[3] + (y_offset + 0.5) * tif_trans[5] : tif_trans[3]
            + (y_offset + 0.5 + y_size) * tif_trans[5] : tif_trans[5],
        ].T
    ).astype(np.float32)

    vs30_band = None
    stdv_band = None
    tif_ds = None

    vs30_mvn, stdv_mvn = _mvn(locs, vs30_val, stdv_val, sites, model_name)
    return (
        x_offset,
        y_offset,
        vs30_mvn.reshape(y_size, x_size),
        stdv_mvn.reshape(y_size, x_size),
    )


# per worker process state, set once by _init_tiff_worker
_WORKER_SITES = None
_WORKER_MODEL_NAME = None


def _init_tiff_worker(sites, model_name):
    """
    Pool initializer: limit BLAS to 1 thread and keep sites in the worker.

    Each worker already solves its own small linear systems, so BLAS threads
    only oversubscribe the CPU (n_procs x BLAS threads on n_procs cores).
    Some OpenBLAS builds start a full thread pool in every forked worker,
    which makes the MVN step orders of magnitude slower.
    """
    global _WORKER_SITES, _WORKER_MODEL_NAME
    threadpool_limits(limits=1)
    _WORKER_SITES = sites
    _WORKER_MODEL_NAME = model_name


def _mvn_tiff_job(job):
    """Run _mvn_tiff_worker on one block using the worker's sites."""
    return _mvn_tiff_worker(*job, _WORKER_SITES, _WORKER_MODEL_NAME)


def mvn_tiff(out_dir, model_name, sites, nproc=1):
    """Run MVN over GeoTIFF."""
    in_tiff = os.path.join(out_dir, f"{model_name}.tif")
    out_tiff = os.path.join(out_dir, f"{model_name}_mvn.tif")
    copyfile(in_tiff, out_tiff)

    tif_ds = gdal.Open(out_tiff, gdal.GA_Update)
    nx = tif_ds.RasterXSize
    ny = tif_ds.RasterYSize
    vs30_band = tif_ds.GetRasterBand(1)
    stdv_band = tif_ds.GetRasterBand(2)

    block = vs30_band.GetBlockSize()
    nxb = (int)((nx + block[0] - 1) / block[0])
    nyb = (int)((ny + block[1] - 1) / block[1])

    jobs = []
    for x in range(nxb):
        xoff = x * block[0]
        if x == nxb - 1:
            block[0] = nx - x * block[0]
        block_y = block[1]

        for y in range(nyb):
            yoff = y * block[1]
            if y == nyb - 1:
                block_y = ny - y * block[1]

            jobs.append((in_tiff, xoff, yoff, block[0], block_y))

    # Blocks differ hugely in cost (sea / far from sites vs dense site areas),
    # so hand them out one at a time: idle workers pick up the next block
    # instead of waiting on a large pre-assigned chunk.
    n_jobs = len(jobs)
    next_report = 0.1
    start_time = time.time()
    with Pool(
        nproc, initializer=_init_tiff_worker, initargs=(sites, model_name)
    ) as pool:
        for i, (xoff, yoff, vs30_mvn, stdv_mvn) in enumerate(
            pool.imap_unordered(_mvn_tiff_job, jobs, chunksize=1), start=1
        ):
            vs30_band.WriteArray(vs30_mvn, xoff=xoff, yoff=yoff)
            stdv_band.WriteArray(stdv_mvn, xoff=xoff, yoff=yoff)
            if i / n_jobs >= next_report:
                elapsed = time.time() - start_time
                # rough: blocks differ in cost, so ETA assumes the average rate
                eta = elapsed / i * (n_jobs - i)
                logger.info(
                    f"[{model_name}] MVN progress: {i:,}/{n_jobs:,} raster blocks ({i / n_jobs:.0%}) | "
                    f"Elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}"
                )
                next_report += 0.1

    vs30_band = None
    stdv_band = None
    tif_ds = None

    return out_tiff
