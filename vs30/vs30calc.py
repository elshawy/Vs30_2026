import time
import logging
import os
from shutil import copyfile, rmtree
import sys
import tempfile
from multiprocessing import get_context

import numpy as np
import pandas as pd
from pyproj import Transformer
from threadpoolctl import threadpool_limits

from vs30 import (
    data_setup,
    log_utils,
    model,
    model_geology,
    model_terrain,
    mvn,
    params,
    sites_load,
)

WGS2NZTM = Transformer.from_crs(4326, 2193, always_xy=True)

# ---------------------------------------------------------------------
# Globals for multiprocessing workers
# ---------------------------------------------------------------------
_GLOBAL_TABLE = None
_GLOBAL_SITES = None
_GLOBAL_MODEL_NAME = None


def init_mvn_worker(table, sites, model_name):
    """
    Initializer for each worker process.
    Large shared inputs are set once per worker instead of being passed
    repeatedly in every task.
    """
    global _GLOBAL_TABLE, _GLOBAL_SITES, _GLOBAL_MODEL_NAME
    # one BLAS thread per worker: avoid n_procs x BLAS threads oversubscription
    threadpool_limits(limits=1)
    _GLOBAL_TABLE = table
    _GLOBAL_SITES = sites
    _GLOBAL_MODEL_NAME = model_name


def make_index_chunks(n_rows: int, chunk_size: int = 2000):
    """
    Split row indices into chunks like [(0, 2000), (2000, 4000), ...]
    """
    return [(i, min(i + chunk_size, n_rows)) for i in range(0, n_rows, chunk_size)]


def mvn_worker_index_range(idx_range):
    """
    Worker function:
    - slices the global table by row range
    - computes mvn_table for that chunk
    - writes result to temporary .npy file
    - returns only small metadata (start, end, temp path)

    This avoids sending large numpy arrays back through multiprocessing pipes.
    """
    start, end = idx_range

    chunk = _GLOBAL_TABLE.iloc[start:end].copy()

    arr = mvn.mvn_table(
        chunk,
        sites=_GLOBAL_SITES,
        model_name=_GLOBAL_MODEL_NAME,
    )

    fd, tmp_path = tempfile.mkstemp(suffix=".npy", prefix="mvn_chunk_")
    os.close(fd)
    np.save(tmp_path, arr)

    return (start, end, tmp_path)


def run_parallel_mvn_table(
    table: pd.DataFrame,
    measured_sites: pd.DataFrame,
    model_name: str,
    n_procs: int,
    chunk_size: int = 2000,
):
    """
    Parallel MVN computation without passing large arrays through pipes.

    Returns
    -------
    np.ndarray
        Concatenated result array from mvn.mvn_table over all chunks.
    """
    chunks = make_index_chunks(len(table), chunk_size=chunk_size)
    results = []

    # spawn is safer than fork for heavy scientific workloads
    ctx = get_context("spawn")

    with ctx.Pool(
        processes=n_procs,
        initializer=init_mvn_worker,
        initargs=(table, measured_sites, model_name),
        maxtasksperchild=20,
    ) as pool:
        for item in pool.imap_unordered(mvn_worker_index_range, chunks):
            results.append(item)

    # restore original row order
    results.sort(key=lambda x: x[0])

    arrays = []
    try:
        for _, _, tmp_path in results:
            arrays.append(np.load(tmp_path))
        out = np.concatenate(arrays, axis=0)
    finally:
        for _, _, tmp_path in results:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return out


def _log_run_settings(logger, p_paths, p_grid, p_ll, p_geol, p_comb, n_procs):
    """Log the run parameters once at start-up."""
    if p_ll is not None:
        mode = f"Point ({p_ll.ll_path})"
    else:
        mode = f"Grid ({p_grid.nx:,} x {p_grid.ny:,} cells, {p_grid.dx} x {p_grid.dy} m)"
    if p_geol.hybrid:
        geology = "Hybrid (slope-dependent)"
    else:
        geology = "Category only (no slope correction)"
    if p_comb.stdv_weight:
        combination = (
            "Inverse-variance weighting (k=1)" if p_comb.k == 1
            else f"Weights proportional to variance^(-k) (k={p_comb.k:g})"
        )
    else:
        combination = "Equal weights (0.5 / 0.5)"

    logger.info("[run] Calculation settings")
    logger.info(f"    Mode              : {mode}")
    logger.info(f"    Output directory  : {p_paths.out}"
                + (" (overwrite)" if p_paths.overwrite else ""))
    logger.info(f"    Processes         : {n_procs:,}")
    logger.info(f"    Geology model     : {geology}")
    logger.info(f"    Terrain raster    : {os.path.basename(model_terrain.MODEL_RASTER)}")
    logger.info(f"    Model combination : {combination}")


def _log_sites_summary(logger, sites):
    """Summarize input Vs30 records by source before category assignment."""
    labels = {
        "nshm": "NSHM",
        "nzgd_sw": "NZGD surface wave",
        "cptspt": "CPT/SPT-inferred",
    }
    logger.info(f"    Total records     : {len(sites):,}")
    for source, sub in sites.groupby("source"):
        logger.info(
            f"    {labels.get(source, source):<18}: {len(sub):>7,} records | Median Vs30 "
            f"{sub.vs30.median():.0f} m/s | Range {sub.vs30.min():.0f}"
            f"-{sub.vs30.max():.0f} m/s"
        )


def run_vs30calc(
    p_paths: params.PathsParams,
    p_grid: params.GridParams | None,
    p_ll: params.LLFileParams | None,
    p_geol: params.GeologyParams,
    p_terr: params.TerrainParams,
    p_comb: params.CombinationParams,
    n_procs: int,
):
    """
    Run the Vs30 calculation for the specified parameters.

    Parameters
    ----------
    p_paths : params.PathsParams
        Paths parameters.
    p_grid : params.GridParams | None
        Grid parameters.
    p_ll : params.LLFileParams | None
        Latitude/longitude file parameters.
    p_geol : params.GeologyParams
        Geology model parameters.
    p_terr : params.TerrainParams
        Terrain model parameters.
    p_comb : params.CombinationParams
        Combined model parameters.
    n_procs : int
        Number of processes to use.
    """
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        level=logging.INFO,
    )
    logger = logging.getLogger(__name__)
    run_start = time.time()
    logger.info("New Zealand Vs30 model")
    _log_run_settings(logger, p_paths, p_grid, p_ll, p_geol, p_comb, n_procs)

    # -----------------------------------------------------------------
    # Output setup
    # -----------------------------------------------------------------
    if os.path.exists(p_paths.out):
        if p_paths.overwrite:
            rmtree(p_paths.out)
        else:
            sys.exit("output exists")
    os.makedirs(p_paths.out)

    # -----------------------------------------------------------------
    # Input locations
    # -----------------------------------------------------------------
    if p_ll is not None:
        logger.info("[input] Loading prediction locations...")
        start_time = time.time()
        table = pd.read_csv(
            p_ll.ll_path,
            usecols=(p_ll.lon_col_ix, p_ll.lat_col_ix),
            names=["longitude", "latitude"],
            engine="c",
            skiprows=p_ll.skip_rows,
            dtype=np.float64,
            sep=p_ll.col_sep,
        )
        table["easting"], table["northing"] = WGS2NZTM.transform(
            table.longitude.values, table.latitude.values
        )
        table_points = table[["easting", "northing"]].values
        logger.info(
            f"    {len(table):,} prediction locations | "
            f"Elapsed time: {log_utils.format_duration(time.time() - start_time)}"
        )

    # -----------------------------------------------------------------
    # Measured sites
    # -----------------------------------------------------------------
    logger.info("[input] Loading measurement-based and inferred Vs30 records...")
    measured_sites = sites_load.load_vs()
    measured_sites_points = np.column_stack(
        (measured_sites.easting.values, measured_sites.northing.values)
    )
    _log_sites_summary(logger, measured_sites)

    MODEL_MAPPING = {
        "geology": model_geology,
        "terrain": model_terrain,
    }

    # -----------------------------------------------------------------
    # Model loop
    # -----------------------------------------------------------------
    tiffs = []
    tiffs_mvn = []

    for model_setup in [p_geol, p_terr]:
        tag = f"[{model_setup.name}]"
        model_module = MODEL_MAPPING[model_setup.name]

        def took(start):
            logger.info(
                f"{tag} Elapsed time: {log_utils.format_duration(time.time() - start)}"
            )

        # -------------------------------------------------------------
        # Model update: category model from measured sites, then
        # model values at the measured sites
        # -------------------------------------------------------------
        logger.info(f"{tag} Assigning categories, fitting category statistics and evaluating measured sites...")
        start_time = time.time()

        measured_sites[f"{model_setup.letter}id"] = model_module.model_id(
            measured_sites_points
        )

        # category model from measured sites
        model_table = model.weighted_category_model(
            measured_sites, f"{model_setup.letter}id"
        )


        (
            measured_sites[f"{model_setup.name}_vs30"],
            measured_sites[f"{model_setup.name}_stdv"],
        ) = model_module.model_val(
            measured_sites[f"{model_setup.letter}id"].values,
            model_table,
            model_setup,
            paths=p_paths,
            points=measured_sites_points,
            grid=p_grid,
        ).T

        took(start_time)

        # -------------------------------------------------------------
        # Point mode
        # -------------------------------------------------------------
        if p_ll is not None:
            logger.info(f"{tag} Evaluating baseline predictions at requested locations...")
            start_time = time.time()

            table[f"{model_setup.letter}id"] = model_module.model_id(table_points)

            (
                table[f"{model_setup.name}_vs30"],
                table[f"{model_setup.name}_stdv"],
            ) = model_module.model_val(
                table[f"{model_setup.letter}id"].values,
                model_table,
                model_setup,
                paths=p_paths,
                points=table_points,
                grid=p_grid,
            ).T

            took(start_time)

            # ---------------------------------------------------------
            # MVN update at points
            # ---------------------------------------------------------
            logger.info(f"{tag} Applying MVN conditioning at requested locations...")
            start_time = time.time()

            if n_procs == 1:
                (
                    table[f"{model_setup.name}_mvn_vs30"],
                    table[f"{model_setup.name}_mvn_stdv"],
                ) = mvn.mvn_table(
                    table,
                    sites=measured_sites,
                    model_name=model_setup.name,
                ).T
            else:
                arr = run_parallel_mvn_table(
                    table=table,
                    measured_sites=measured_sites,
                    model_name=model_setup.name,
                    n_procs=n_procs,
                    chunk_size=2000,   # reduce to 1000 if still memory heavy
                )
                (
                    table[f"{model_setup.name}_mvn_vs30"],
                    table[f"{model_setup.name}_mvn_stdv"],
                ) = arr.T

            took(start_time)

        # -------------------------------------------------------------
        # Raster mode
        # -------------------------------------------------------------
        else:
            logger.info(f"{tag} Generating the baseline Vs30 grid...")
            start_time = time.time()
            tiffs.append(
                model_module.model_val_map(p_paths, p_grid, model_table, model_setup)
            )
            took(start_time)

            logger.info(f"{tag} Applying MVN conditioning to the prediction grid...")
            start_time = time.time()
            tiffs_mvn.append(
                mvn.mvn_tiff(p_paths.out, model_setup.name, measured_sites, n_procs)
            )
            took(start_time)

    # -----------------------------------------------------------------
    # Combine geology and terrain
    # -----------------------------------------------------------------
    logger.info("[combine] Combining geology and terrain (baseline and MVN)...")
    start_time = time.time()

    if p_ll is not None:
        for prefix in ["", "mvn_"]:
            table[f"{prefix}vs30"], table[f"{prefix}stdv"] = (
                model.combine_models(
                    p_comb,
                    table[f"geology_{prefix}vs30"],
                    table[f"geology_{prefix}stdv"],
                    table[f"terrain_{prefix}vs30"],
                    table[f"terrain_{prefix}stdv"],
                )
            )
    else:
        model.combine_tiff(
            p_paths.out, "combined.tif", p_grid, p_comb, *tiffs
        )
        model.combine_tiff(
            p_paths.out, "combined_mvn.tif", p_grid, p_comb, *tiffs_mvn
        )

    logger.info(f"[combine] Elapsed time: {log_utils.format_duration(time.time() - start_time)}")

    # -----------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------
    measured_sites.to_csv(
        os.path.join(p_paths.out, "measured_sites.csv"),
        na_rep="NA",
        index=False,
    )

    if p_ll is not None:
        table.to_csv(
            os.path.join(p_paths.out, "vs30points.csv"),
            na_rep="NA",
            index=False,
        )
        copyfile(
            os.path.join(data_setup.DATA_DIR, "qgis_points.qgz"),
            os.path.join(p_paths.out, "qgis.qgz"),
        )
    else:
        copyfile(
            os.path.join(data_setup.DATA_DIR, "qgis_rasters.qgz"),
            os.path.join(p_paths.out, "qgis.qgz"),
        )

    logger.info(
        f"[run] Calculation complete | Total elapsed time: {log_utils.format_duration(time.time() - run_start)}"
    )


def main():
    """Command line entry point: parse arguments and run the calculation."""
    run_vs30calc(*params.load_args())


if __name__ == "__main__":
    main()
