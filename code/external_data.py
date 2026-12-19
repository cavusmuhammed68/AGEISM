"""Download, cache and harmonise the open state-level covariates used by SAGE-F.

Sources (all open, no API key needed):
  * U.S. Census Bureau population estimates by age (state files, 2010-2023)
  * U.S. Bureau of Labor Statistics LAUS annual unemployment rates (public API v1)
  * U.S. Census Bureau Business Dynamics Statistics (BDS) state time series
  * U.S. Census Bureau cartographic boundary file for state polygons
  * EEOC charge receipts by state (see eeoc_state_scraper.py)

Everything is cached under <base>/data_external so that a re-run is offline.
Fiscal year t of the EEOC (Oct t-1 to Sep t) is matched to calendar year t.
"""
from __future__ import annotations

import io
import json
import time
import zipfile

import numpy as np
import pandas as pd
import requests

import config
from eeoc_state_scraper import build_state_panel

POPEST_OLD = ("https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/state/asrh/"
              "SC-EST2020-AGESEX-{fips}.csv")
POPEST_NEW = ("https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/state/asrh/"
              "sc-est2023-agesex-civ.csv")
BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
BDS_URL = "https://www2.census.gov/programs-surveys/bds/tables/time-series/2022/bds2022_st.csv"
BOUNDARY_URL = "https://www2.census.gov/geo/tiger/GENZ2018/shp/cb_2018_us_state_20m.zip"

YEARS = list(range(2010, 2023))


def _get(url: str, **kw) -> requests.Response:
    last = None
    for attempt in range(4):
        try:
            r = requests.get(url, headers=config.HEADERS, timeout=90, **kw)
            if r.status_code == 200:
                return r
            last = r
        except requests.RequestException as exc:  # network hiccup
            last = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url} ({last})")


def fetch_population(force: bool = False) -> pd.DataFrame:
    out = config.EXTERNAL_DIR / "state_population_age.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    rows = []
    band_cols = ["AGE4044", "AGE4549", "AGE5054", "AGE5559", "AGE6064", "AGE6569",
                 "AGE7074", "AGE7579", "AGE8084", "AGE85PLUS"]
    for code, fips in config.STATE_FIPS.items():
        cache = config.CACHE_DIR / f"popest_old_{fips}.csv"
        if cache.exists() and not force:
            d = pd.read_csv(cache)
        else:
            d = pd.read_csv(io.StringIO(_get(POPEST_OLD.format(fips=fips)).text))
            d.to_csv(cache, index=False)
        for _, r in d.iterrows():
            yr = int(r["YEAR"])
            if 3 <= yr <= 12:
                year = 2007 + yr
            elif yr == 14:
                year = 2020
            else:
                continue
            p40 = sum(r[f"{c}_TOT"] for c in band_cols)
            p55 = sum(r[f"{c}_TOT"] for c in band_cols[3:])
            p65 = r["AGE65PLUS_TOT"]
            rows.append(dict(state=code, year=year, pop_total=r["POPESTIMATE"],
                             pop_16plus=r["AGE16PLUS_TOT"], pop_40plus=p40,
                             pop_55plus=p55, pop_65plus=p65, median_age=r["MEDIAN_AGE_TOT"]))
    old = pd.DataFrame(rows)
    old = old[old.year <= 2019]

    cache = config.CACHE_DIR / "popest_new.csv"
    if cache.exists() and not force:
        n = pd.read_csv(cache)
    else:
        n = pd.read_csv(io.StringIO(_get(POPEST_NEW).text))
        n.to_csv(cache, index=False)
    n = n[(n.SEX == 0) & (n.AGE != 999) & (n.SUMLEV == 40)].copy()
    n["state"] = n["STATE"].astype(int).map(lambda x: config.FIPS_STATE.get(f"{x:02d}"))
    n = n.dropna(subset=["state"])
    new_rows = []
    for yr in (2020, 2021, 2022):
        col = f"POPEST{yr}_CIV"
        for code, g in n.groupby("state"):
            g = g.sort_values("AGE")
            ages, pop = g["AGE"].to_numpy(), g[col].to_numpy().astype(float)
            cum = np.cumsum(pop) / pop.sum()
            med = float(ages[np.searchsorted(cum, 0.5)])
            new_rows.append(dict(state=code, year=yr, pop_total=pop.sum(),
                                 pop_16plus=pop[ages >= 16].sum(), pop_40plus=pop[ages >= 40].sum(),
                                 pop_55plus=pop[ages >= 55].sum(), pop_65plus=pop[ages >= 65].sum(),
                                 median_age=med))
    pop = pd.concat([old, pd.DataFrame(new_rows)], ignore_index=True).sort_values(["state", "year"])
    pop.to_csv(out, index=False)
    return pop


def fetch_unemployment(force: bool = False) -> pd.DataFrame:
    out = config.EXTERNAL_DIR / "state_unemployment.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    ids = {f"LAUST{fips}0000000000003": code for code, fips in config.STATE_FIPS.items()}
    series = list(ids)
    rows = []
    for (y0, y1) in ((2009, 2018), (2019, 2022)):
        for i in range(0, len(series), 25):
            batch = series[i:i + 25]
            payload = {"seriesid": batch, "startyear": str(y0), "endyear": str(y1), "annualaverage": True}
            r = requests.post(BLS_URL, data=json.dumps(payload),
                              headers={"Content-type": "application/json"}, timeout=90)
            js = r.json()
            if js.get("status") != "REQUEST_SUCCEEDED":
                raise RuntimeError(f"BLS API problem: {js.get('message')}")
            for s in js["Results"]["series"]:
                for d in s["data"]:
                    if d["period"] == "M13":
                        rows.append(dict(state=ids[s["seriesID"]], year=int(d["year"]),
                                         unemp_rate=float(d["value"])))
            time.sleep(1.0)
    df = pd.DataFrame(rows).drop_duplicates(["state", "year"]).sort_values(["state", "year"])
    df.to_csv(out, index=False)
    return df


def fetch_bds(force: bool = False) -> pd.DataFrame:
    """Census Business Dynamics Statistics: firm size and job churn by state and year."""
    out = config.EXTERNAL_DIR / "state_bds.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    cache = config.CACHE_DIR / "bds2022_st.csv"
    if force or not cache.exists():
        cache.write_bytes(_get(BDS_URL).content)
    raw = pd.read_csv(cache, dtype={"st": str})
    raw["state"] = raw["st"].str.zfill(2).map(config.FIPS_STATE)
    raw = raw.dropna(subset=["state"])
    raw = raw[raw.year.between(min(YEARS), max(YEARS))]
    res = raw[["state", "year", "firms", "estabs", "emp", "job_creation_rate",
               "job_destruction_rate", "reallocation_rate", "estabs_exit_rate"]].copy()
    res["avg_firm_size"] = res["emp"] / res["firms"]
    res.to_csv(out, index=False)
    return res


def fetch_boundaries(force: bool = False):
    """Return a GeoDataFrame of the 50 states + DC (Census cartographic boundary, 1:20m)."""
    import geopandas as gpd
    zpath = config.CACHE_DIR / "cb_2018_us_state_20m.zip"
    if force or not zpath.exists():
        zpath.write_bytes(_get(BOUNDARY_URL).content)
    folder = config.CACHE_DIR / "cb_2018_us_state_20m"
    if not folder.exists():
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(folder)
    gdf = gpd.read_file(folder / "cb_2018_us_state_20m.shp")
    gdf = gdf.rename(columns={"STUSPS": "state"})
    gdf = gdf[gdf.state.isin(config.STATE_CODES)].copy()
    return gdf[["state", "NAME", "geometry"]].reset_index(drop=True)


def build_state_covariates(force: bool = False) -> pd.DataFrame:
    out = config.EXTERNAL_DIR / "state_covariates.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    pop = fetch_population(force)
    une = fetch_unemployment(force)
    bds = fetch_bds(force)
    une = une.sort_values(["state", "year"]).copy()
    une["d_unemp"] = une.groupby("state")["unemp_rate"].diff()
    cov = pop.merge(une, on=["state", "year"], how="left").merge(bds, on=["state", "year"], how="left")
    cov["share_40plus"] = cov["pop_40plus"] / cov["pop_16plus"]
    cov["share_55plus_of_40plus"] = cov["pop_55plus"] / cov["pop_40plus"]
    cov["share_65plus"] = cov["pop_65plus"] / cov["pop_total"]
    cov["emp_per_capita"] = cov["emp"] / cov["pop_16plus"]
    cov.to_csv(out, index=False)
    return cov


def build_state_year_panel(force: bool = False) -> pd.DataFrame:
    """EEOC charge receipts (long, by basis) joined to covariates; FY t <-> calendar year t."""
    charges = build_state_panel(force=False)
    cov = build_state_covariates(force=force)
    charges = charges.rename(columns={"fiscal_year": "year"})
    return charges.merge(cov, on=["state", "year"], how="inner")


if __name__ == "__main__":
    config.ensure_dirs()
    cov = build_state_covariates()
    print(cov.shape)
    print(cov.isna().sum()[cov.isna().sum() > 0])
    panel = build_state_year_panel()
    print(panel.shape, panel.year.min(), panel.year.max())
