"""Central configuration for the AGESIM / ELDER-Net pipeline.

All paths, constants and plotting defaults live here so that every other
module imports a single source of truth. The base directory can be
overridden with the environment variable AGESIM_BASE_DIR (useful for CI or
for running on another machine); on the author's workstation the default
Windows path below is used.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_BASE_DIR = Path(
    r"C:\Users\nfpm5\OneDrive - Northumbria University - Production Azure AD"
    r"\Desktop\Agesim article"
)
BASE_DIR = Path(os.environ.get("AGESIM_BASE_DIR", str(DEFAULT_BASE_DIR)))

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"                  # the five EEOC csv files supplied by the author
EXTERNAL_DIR = BASE_DIR / "data_external"     # scraped / API data cached here
CACHE_DIR = EXTERNAL_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"
LOG_DIR = RESULTS_DIR / "logs"

PROVIDED_FILES = {
    "crosswalk": "basis_grouped_basis_crosswalk.csv",
    "by_year": "cases_by_year.csv",
    "by_basis": "cases_by_basis.csv",
    "by_basis_closure": "cases_by_basis_and_closure_action.csv",
    "by_grouped_basis": "cases_by_grouped_basis.csv",
}

SEED = 20261219
FIG_DPI = 600
FIG_FORMATS = ("png", "pdf")     # 600 dpi png plus vector pdf; add "tiff" if the journal asks for it
N_JOBS = 1

STATE_CODES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO",
    "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]
STATE_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09",
    "DE": "10", "DC": "11", "FL": "12", "GA": "13", "HI": "15", "ID": "16", "IL": "17",
    "IN": "18", "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24",
    "MA": "25", "MI": "26", "MN": "27", "MS": "28", "MO": "29", "MT": "30", "NE": "31",
    "NV": "32", "NH": "33", "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38",
    "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46",
    "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54",
    "WI": "55", "WY": "56",
}
FIPS_STATE = {v: k for k, v in STATE_FIPS.items()}

# Census regions used for grouped cross-validation and facet ordering
CENSUS_REGION = {
    **{s: "Northeast" for s in ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"]},
    **{s: "Midwest" for s in ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"]},
    **{s: "South" for s in ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"]},
    **{s: "West" for s in ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"]},
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def ensure_dirs() -> None:
    """Create every output directory (idempotent)."""
    for d in (DATA_DIR, EXTERNAL_DIR, CACHE_DIR, RESULTS_DIR, FIG_DIR, TAB_DIR, MODEL_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def locate_provided_file(key: str) -> Path:
    """Find one of the author's csv files in data/, the base dir or next to the code."""
    name = PROVIDED_FILES[key]
    for folder in (DATA_DIR, BASE_DIR, CODE_DIR / "data", CODE_DIR):
        candidate = folder / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{name} not found. Put the five EEOC csv files in: {DATA_DIR}"
    )
