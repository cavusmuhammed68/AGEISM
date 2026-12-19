"""Feature engineering for the filing module (SAGE-F): panel, groups, lags, scaling and folds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
import external_data as ed
import spatial as sp
from eeoc_state_scraper import build_state_panel

BASES = ["Age", "Race", "Sex", "National Origin", "Religion", "Color",
         "Retaliation (All)", "Disability", "TOTAL CHARGES"]
BASE_LABEL = {"Retaliation (All)": "Retaliation", "TOTAL CHARGES": "All charges"}
AGE = 0

GROUP_COLS = {
    "dem": ["share_40plus", "share_55plus_of_40plus", "share_65plus", "median_age"],
    "lab": ["unemp_rate", "d_unemp", "job_destruction_rate", "job_creation_rate",
            "reallocation_rate", "estabs_exit_rate"],
    "firm": ["avg_firm_size", "emp_per_capita"],
    "time": ["year_c", "post_covid"],
    "spatial": ["lat", "lon", "reg_MW", "reg_S", "reg_W", "nbr_lag_age", "nbr_lag_other"],
}
GROUP_LABEL = {
    "dem": "Demographic ageing",
    "lab": "Labour-market dynamics",
    "firm": "Employer structure",
    "time": "Time context",
    "spatial": "Spatial context",
}
FEATURE_LABEL = {
    "share_40plus": "Share aged 40+", "share_55plus_of_40plus": "Share 55+ among 40+",
    "share_65plus": "Share aged 65+", "median_age": "Median age",
    "unemp_rate": "Unemployment rate", "d_unemp": "Change in unemployment",
    "job_destruction_rate": "Job destruction rate", "job_creation_rate": "Job creation rate",
    "reallocation_rate": "Job reallocation rate", "estabs_exit_rate": "Establishment exit rate",
    "avg_firm_size": "Average firm size", "emp_per_capita": "Employment per capita",
    "year_c": "Fiscal year", "post_covid": "Post-2019 indicator",
    "lat": "Latitude", "lon": "Longitude", "reg_MW": "Midwest", "reg_S": "South", "reg_W": "West",
    "nbr_lag_age": "Neighbour age filing rate", "nbr_lag_other": "Neighbour other filing rate",
}


def build_panel() -> pd.DataFrame:
    """One row per state-year (51 x 13) with charge counts, exposures and open covariates."""
    charges = build_state_panel()
    wide = (charges.pivot_table(index=["state", "fiscal_year"], columns="basis", values="charges", aggfunc="first")
            .reset_index().rename(columns={"fiscal_year": "year"}))
    cov = ed.build_state_covariates()
    panel = wide.merge(cov, on=["state", "year"], how="inner")
    gdf = sp.load_states()[["state", "lat", "lon", "region"]]
    panel = panel.merge(gdf, on="state", how="left")
    panel["year_c"] = (panel["year"] - 2016) / 6.0
    panel["post_covid"] = (panel["year"] >= 2020).astype(float)
    for r, col in [("Midwest", "reg_MW"), ("South", "reg_S"), ("West", "reg_W")]:
        panel[col] = (panel["region"] == r).astype(float)
    panel["E40"] = panel["pop_40plus"].astype(float)
    panel["E16"] = panel["pop_16plus"].astype(float)
    panel["lr_age"] = np.log((panel["Age"] + 0.5) / panel["E40"] * 1e5)
    panel["lr_other"] = np.log((panel["TOTAL CHARGES"] - panel["Age"] + 0.5) / panel["E16"] * 1e5)
    return panel.sort_values(["state", "year"]).reset_index(drop=True)


def make_folds(states: list[str], regions: dict[str, str], n_folds: int, seed: int) -> list[list[str]]:
    """Region-stratified assignment of whole states to folds (spatial hold-out)."""
    rng = np.random.default_rng(seed)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    k = 0
    for region in sorted(set(regions.values())):
        members = [s for s in states if regions[s] == region]
        rng.shuffle(members)
        for s in members:
            folds[k % n_folds].append(s)
            k += 1
    return folds


def neighbor_lags(panel: pd.DataFrame, neighbors: dict[str, list[str]], train_states: set[str]) -> pd.DataFrame:
    """Same-year mean log filing rate of training neighbours (age and non-age) with region and national fallbacks."""
    la = panel.pivot(index="state", columns="year", values="lr_age")
    lo = panel.pivot(index="state", columns="year", values="lr_other")
    region = panel.drop_duplicates("state").set_index("state")["region"].to_dict()
    tr = sorted(train_states)
    out_a, out_o = [], []
    for s, y in zip(panel["state"], panel["year"]):
        nbrs = [n for n in neighbors[s] if n in train_states]
        if not nbrs:
            nbrs = [n for n in tr if region[n] == region[s] and n != s]
        if not nbrs:
            nbrs = [n for n in tr if n != s]
        out_a.append(la.loc[nbrs, y].mean())
        out_o.append(lo.loc[nbrs, y].mean())
    res = panel.copy()
    res["nbr_lag_age"], res["nbr_lag_other"] = out_a, out_o
    return res


@dataclass
class FilingData:
    meta: pd.DataFrame
    groups: dict[str, np.ndarray]
    state_idx: np.ndarray
    y: np.ndarray
    log_exp: np.ndarray
    names: dict[str, list[str]]

    @property
    def n(self) -> int:
        return len(self.meta)

    def flat(self, groups: list[str] | None = None) -> np.ndarray:
        keys = groups or list(self.groups)
        return np.hstack([self.groups[k] for k in keys])

    def flat_names(self, groups: list[str] | None = None) -> list[str]:
        keys = groups or list(self.groups)
        return [n for k in keys for n in self.names[k]]

    def take(self, idx: np.ndarray) -> "FilingData":
        return FilingData(self.meta.iloc[idx].reset_index(drop=True), {k: v[idx] for k, v in self.groups.items()},
                          self.state_idx[idx], self.y[idx], self.log_exp[idx], self.names)

    def subset(self, mask: np.ndarray) -> "FilingData":
        return FilingData(self.meta.loc[mask].reset_index(drop=True),
                          {k: v[mask] for k, v in self.groups.items()},
                          self.state_idx[mask], self.y[mask], self.log_exp[mask], self.names)


class Scaler:
    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, df: pd.DataFrame) -> "Scaler":
        self.mean = df[self.cols].mean()
        self.std = df[self.cols].std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        z = (df[self.cols] - self.mean) / self.std
        return z.clip(-4.0, 4.0)


def to_filing_data(df: pd.DataFrame, scaler: Scaler, order: list[str]) -> FilingData:
    z = scaler.transform(df)
    groups = {g: z[cols].to_numpy(dtype=np.float32) for g, cols in GROUP_COLS.items()}
    idx = {s: i for i, s in enumerate(order)}
    y = df[BASES].to_numpy(dtype=np.float32)
    exposure = np.where(np.arange(len(BASES)) == AGE, 1, 0)[None, :] * df[["E40"]].to_numpy() + \
        (1 - np.where(np.arange(len(BASES)) == AGE, 1, 0))[None, :] * df[["E16"]].to_numpy()
    log_exp = np.log(exposure / 1e5).astype(np.float32)
    return FilingData(df.reset_index(drop=True), groups, df["state"].map(idx).to_numpy(), y, log_exp, dict(GROUP_COLS))


def prepare_split(panel: pd.DataFrame, order: list[str], neighbors: dict[str, list[str]],
                  train_states: list[str], test_states: list[str] | None = None, reveal_until: int | None = None):
    """Return (train, test, scaler).

    Scenario A (reveal_until=None): test states are completely unseen.
    Scenario B (reveal_until=year): test states reveal their rows up to that fiscal year for training and
    are evaluated on later years (few-shot jurisdictions). Lags always use the training states only.
    """
    tr_set = set(train_states)
    full = neighbor_lags(panel, neighbors, tr_set)
    all_cols = [c for cols in GROUP_COLS.values() for c in cols]
    is_train = full["state"].isin(tr_set)
    is_test = pd.Series(False, index=full.index)
    if test_states:
        te_set = set(test_states)
        in_te = full["state"].isin(te_set)
        if reveal_until is None:
            is_test = in_te
        else:
            is_train = is_train | (in_te & (full["year"] <= reveal_until))
            is_test = in_te & (full["year"] > reveal_until)
    scaler = Scaler(all_cols).fit(full[is_train])
    train = to_filing_data(full[is_train], scaler, order)
    test = to_filing_data(full[is_test], scaler, order) if is_test.any() else None
    return train, test, scaler
