"""
Loads Vs30 sites from updated datasets.

Input datasets:
    Vs30_NSHM.csv
    Vs30_NZGD_SW.csv
    Vs30_CPTSPT.csv

Common input columns:
    Station
    Latitude
    Longitude
    Vs30
    Q
    sigma_lnVs30

Additional column for CPTSPT:
    type

Input CRS:
    WGS84 (EPSG:4326)

Output CRS:
    NZTM2000 (EPSG:2193)
"""

import os
from math import sqrt

import numpy as np
import pandas as pd

from pyproj import Transformer
from scipy.spatial import distance_matrix


# ============================================================
# Input files
# ============================================================

data = os.path.join(
    os.path.dirname(__file__),
    "data", "Vs30_DATA"
)

DATA_NSHM = os.path.join(
    data, "Vs30_NSHM_trim.csv"
)

DATA_NZGD_SW = os.path.join(
    data, "Vs30_NZGD_SW.csv"
)

DATA_CPTSPT = os.path.join(
    data, "Vs30_CPTSPT_trim.csv"
)


# ============================================================
# Coordinate transformation
# ============================================================

# WGS84 -> NZTM2000
wgs2nztm = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:2193",
    always_xy=True
)


# ============================================================
# Common output columns
# ============================================================

COMMON_COLS = [
    "station",
    "easting",
    "northing",
    "vs30",
    "uncertainty",
    "q",
    "type",
    "source"
]


# ============================================================
# CPT/SPT downsampling function
# ============================================================

def downsample_cptspt(sites_df, res=1000):
    """
    Resample CPT/SPT sites on a coarse grid.

    Parameters
    ----------
    sites_df : pandas.DataFrame
        Site data with NZTM coordinates.

    res : float
        Grid resolution in metres.

    Notes
    -----
    Retained from the original downsampling function.
    Not applied during default data loading.
    """

    max_dist = sqrt(res**2 * 2) / 2

    x = sites_df["easting"].values
    y = sites_df["northing"].values

    # Original grid extent logic
    xmin = min(x)
    nx = round((max(x) - xmin) / res)

    if ((max(x) - xmin) / res) % 1 < 0.5:
        xmin += res / 2.0
        xmax = (nx - 1) * res + xmin

    else:
        xmax = nx * res + xmin

    ymax = max(y) - res
    ny = round((ymax - min(y)) / res) + 1

    if ((ymax - min(x)) / res) % 1 < 0.5:
        ymax -= res / 2.0
        ymin = ymax - (ny - 2) * res

    else:
        ymax += res / 2.0
        ymin = ymax - (ny - 1) * res

    # Coarse grid
    grid_x = np.linspace(xmin, xmax, nx)
    grid_y = np.linspace(ymin, ymax, ny)[::-1]

    grid = np.dstack(
        np.meshgrid(grid_x, grid_y)
    ).reshape(-1, 2)

    # Nearest-neighbour search
    dist = distance_matrix(
        grid,
        np.column_stack((x, y))
    )

    nn = np.argmin(dist, axis=1)

    # Exclude grid points without nearby observations
    nn = nn[
        dist[np.arange(nn.size), nn] <= max_dist
    ]

    # Remove duplicates introduced by downsampling
    cptspt = sites_df.iloc[nn]

    return cptspt.drop_duplicates()


# ============================================================
# Common CSV loading function
# ============================================================

def load_site_csv(filepath, source):
    """
    Load a Vs30 dataset with standardised input columns.

    Parameters
    ----------
    filepath : str
        Input CSV file path.

    source : str
        Dataset identifier:
            nshm
            nzgd_sw
            cptspt

    Returns
    -------
    pandas.DataFrame
        Standardised Vs30 dataset with NZTM coordinates.
    """

    # --------------------------------------------------------
    # Check input file
    # --------------------------------------------------------

    if not os.path.isfile(filepath):
        raise FileNotFoundError(
            f"Input file not found: {filepath}"
        )

    # --------------------------------------------------------
    # Read CSV
    # --------------------------------------------------------

    df = pd.read_csv(
        filepath,
        dtype=str,
        encoding="utf-8-sig",
        low_memory=False
    )

    # Standardise column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required_cols = [
        "station",
        "latitude",
        "longitude",
        "vs30",
        "q",
        "sigma_lnvs30"
    ]

    if source == "cptspt":
        required_cols.append("type")

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing columns in {filepath}: "
            f"{missing_cols}"
        )

    # --------------------------------------------------------
    # Station
    # --------------------------------------------------------

    df["station"] = (
        df["station"]
        .astype("string")
        .str.strip()
    )

    # --------------------------------------------------------
    # Convert numerical columns
    # --------------------------------------------------------

    numeric_cols = [
        "latitude",
        "longitude",
        "vs30",
        "sigma_lnvs30"
    ]

    for col in numeric_cols:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        ).astype(np.float64)

    # --------------------------------------------------------
    # Convert Q values
    # --------------------------------------------------------

    # Supported formats:
    # Q1, Q2, Q3
    # 1, 2, 3
    # 1.0, 2.0, 3.0

    df["q"] = pd.to_numeric(
        df["q"]
        .astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"^Q\s*", "", regex=True),
        errors="raise"
    ).astype(np.float64)

    # --------------------------------------------------------
    # Coordinate transformation
    # --------------------------------------------------------

    # All input coordinates are WGS84.
    #
    # Input:
    #     Longitude, Latitude
    #
    # Output:
    #     Easting, Northing

    easting, northing = wgs2nztm.transform(
        df["longitude"].to_numpy(dtype=np.float64),
        df["latitude"].to_numpy(dtype=np.float64)
    )

    df["easting"] = easting
    df["northing"] = northing

    # --------------------------------------------------------
    # Vs30 uncertainty
    # --------------------------------------------------------

    # Directly use the input sigma_lnVs30.
    #
    # No Q-based uncertainty assignment.
    # No additional logarithmic transformation.

    df["uncertainty"] = df["sigma_lnvs30"]

    # --------------------------------------------------------
    # Data type
    # --------------------------------------------------------

    if source == "cptspt":

        # Required numeric group identifiers for downstream weighting.
        type_numeric = pd.to_numeric(df["type"], errors="coerce")
        invalid = ~type_numeric.isin([1, 2])

        if invalid.any():
            examples = df.loc[invalid, ["station", "type"]].head(10)
            raise ValueError(
                f"{filepath}: {invalid.sum()} invalid type values. "
                "CPT/SPT type must be 1 or 2.\\n"
                + examples.to_string(index=False)
            )

        df["type"] = type_numeric.astype(np.int64)

    else:
        # Measured datasets have no CPT/SPT group identifier.
        df["type"] = np.nan

    # --------------------------------------------------------
    # Source identifier
    # --------------------------------------------------------

    df["source"] = source

    # --------------------------------------------------------
    # Standardise output columns
    # --------------------------------------------------------

    df = df[COMMON_COLS].copy()

    return df.reset_index(drop=True)


# ============================================================
# Load NSHM Vs30
# ============================================================

def load_nshm_vs():
    """
    Load Vs30 from the NSHM site database.

    Input:
        Vs30_NSHM.csv

    Source:
        nshm
    """

    nshm = load_site_csv(
        filepath=DATA_NSHM,
        source="nshm"
    )

    return nshm


# ============================================================
# Load NZGD surface-wave Vs30
# ============================================================

def load_nzgd_sw_vs():
    """
    Load Vs30 from NZGD surface-wave investigations.

    Input:
        Vs30_NZGD_SW.csv

    Source:
        nzgd_sw
    """

    nzgd_sw = load_site_csv(
        filepath=DATA_NZGD_SW,
        source="nzgd_sw"
    )

    return nzgd_sw


# ============================================================
# Load CPT/SPT-inferred Vs30
# ============================================================

def load_cptspt_vs(downsample=False):
    """
    Load CPT/SPT-inferred Vs30.

    Input:
        Vs30_CPTSPT.csv

    Source:
        cptspt

    Additional column:
        type
    """

    cptspt = load_site_csv(
        filepath=DATA_CPTSPT,
        source="cptspt"
    )

    # Downsampling remains intentionally disabled,
    # consistent with the original workflow.
    #
    # if downsample:
    #     cptspt = downsample_cptspt(cptspt)

    return cptspt


# ============================================================
# Load combined Vs30 dataset
# ============================================================

def load_vs(source="original"):
    """
    Load individual or combined Vs30 datasets.

    Available source options:
        original : All three datasets (legacy option)
        all      : All three datasets
        nshm     : NSHM dataset
        nzgd_sw  : NZGD surface-wave dataset
        cptspt   : CPT/SPT dataset

    Output columns:
        station
        easting
        northing
        vs30
        uncertainty
        q
        type
        source
    """

    source = source.strip().lower()

    # --------------------------------------------------------
    # Combined dataset
    # --------------------------------------------------------

    if source in ["original", "all"]:

        cptspt = load_cptspt_vs()
        nzgd_sw = load_nzgd_sw_vs()
        nshm = load_nshm_vs()

        combined = pd.concat(
            [
                cptspt,
                nzgd_sw,
                nshm
            ],
            ignore_index=True
        )

        return combined[COMMON_COLS]

    # --------------------------------------------------------
    # Individual datasets
    # --------------------------------------------------------

    if source == "nshm":
        return load_nshm_vs()

    if source == "nzgd_sw":
        return load_nzgd_sw_vs()

    if source == "cptspt":
        return load_cptspt_vs()

    # --------------------------------------------------------
    # Invalid source
    # --------------------------------------------------------

    raise ValueError(
        f"Unknown source option: {source}. "
        "Available options: original, all, "
        "nshm, nzgd_sw, cptspt"
    )


# ============================================================
# Standalone execution: dataset summary
# ============================================================

if __name__ == "__main__":

    sites = load_vs(source="all")

    print("=" * 70)
    print("Vs30 DATASET SUMMARY")
    print("=" * 70)

    print(f"\nTotal number of sites: {len(sites):,}")

    # --------------------------------------------------------
    # Dataset counts
    # --------------------------------------------------------

    print("\nNumber of records by source:")

    print(
        sites["source"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Quality distribution
    # --------------------------------------------------------

    print("\nNumber of records by source and Q:")

    print(
        pd.crosstab(
            sites["source"],
            sites["q"],
            margins=True
        ).to_string()
    )

    # --------------------------------------------------------
    # CPT/SPT type distribution
    # --------------------------------------------------------

    print("\nCPT/SPT type distribution:")

    print(
        sites.loc[
            sites["source"] == "cptspt",
            "type"
        ]
        .value_counts(dropna=False)
        .to_string()
    )

    # --------------------------------------------------------
    # Vs30 summary
    # --------------------------------------------------------

    print("\nVs30 summary by source:")

    print(
        sites.groupby("source")["vs30"]
        .agg([
            "count",
            "min",
            "median",
            "mean",
            "max"
        ])
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # Uncertainty summary
    # --------------------------------------------------------

    print("\nUncertainty summary by source:")

    print(
        sites.groupby("source")["uncertainty"]
        .agg([
            "count",
            "min",
            "median",
            "mean",
            "max"
        ])
        .round(4)
        .to_string()
    )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print("\nMissing values by source:")

    print(
        sites.groupby("source")[
            [
                "station",
                "easting",
                "northing",
                "vs30",
                "uncertainty",
                "q",
                "type"
            ]
        ]
        .agg(lambda x: x.isna().sum())
        .to_string()
    )

    # --------------------------------------------------------
    # Preview
    # --------------------------------------------------------

    print("\nFirst five records:")

    print(
        sites.head().to_string(index=False)
    )

    print("\nOutput columns:")
    print(sites.columns.tolist())

    print("\nInput CRS: WGS84 (EPSG:4326)")
    print("Output CRS: NZTM2000 (EPSG:2193)")

    print("=" * 70)
