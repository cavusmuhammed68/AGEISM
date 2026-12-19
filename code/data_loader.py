"""Loading, validating and harmonising the five EEOC csv files supplied by the author.

The closure-action table is the backbone of the redress module (SAGE-R). Two
accounting identities that hold in the raw files are verified here and reported
as data-integrity checks:
  closed_cases      = sum over the 21 closure actions
  relief_cases      = settlement with benefits + successful conciliation
                      + withdrawal with benefits + case settled by legal unit
  meritorious_cases = successful conciliation + conciliation failure
                      + case settled by legal unit
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

CLOSURE_PREFIX = "cases_"

RELIEF_ACTIONS = ["settlement with benefits", "successful conciliation",
                  "withdrawal with benefits", "case settled by legal unit"]
MERIT_ACTIONS = ["successful conciliation", "conciliation failure", "case settled by legal unit"]

FAMILY_OF_ACTION = {
    "no cause finding issued": "No-cause finding",
    "nrts issued at cp request": "Right-to-sue request",
    "cp withdrawal - no ben.": "Withdrawal without benefit",
    "settlement with benefits": "Negotiated relief",
    "withdrawal with benefits": "Negotiated relief",
    "case settled by legal unit": "Negotiated relief",
    "successful conciliation": "Conciliation",
    "conciliation failure": "Conciliation",
}
OTHER_FAMILY = "Administrative or jurisdictional"
FAMILY_ORDER = ["No-cause finding", "Right-to-sue request", "Withdrawal without benefit",
                "Negotiated relief", "Conciliation", OTHER_FAMILY]


def load_provided() -> dict[str, pd.DataFrame]:
    """Read the five csv files; normalise column names and strip whitespace."""
    out = {}
    for key in config.PROVIDED_FILES:
        df = pd.read_csv(config.locate_provided_file(key))
        df.columns = [c.strip() for c in df.columns]
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(str).str.strip()
        out[key] = df
    return out


def action_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(CLOSURE_PREFIX) and not c.endswith("_pct")]


def action_name(col: str) -> str:
    return col[len(CLOSURE_PREFIX):]


def build_pathway_matrix(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Basis x 21 closure actions count matrix, with the grouped basis attached."""
    wide = dfs["by_basis_closure"].copy()
    cols = action_columns(wide)
    mat = wide[["basis"] + cols].rename(columns={c: action_name(c) for c in cols})
    mat = mat.merge(dfs["crosswalk"], on="basis", how="left")
    mat[[action_name(c) for c in cols]] = mat[[action_name(c) for c in cols]].fillna(0).astype(int)
    return mat


def pathway_names(mat: pd.DataFrame) -> list[str]:
    return [c for c in mat.columns if c not in ("basis", "grouped_basis")]


def family_of(action: str) -> str:
    return FAMILY_OF_ACTION.get(action, OTHER_FAMILY)


def family_matrix(mat: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the 21 actions into six interpretable pathway families."""
    names = pathway_names(mat)
    fam = pd.DataFrame({"basis": mat["basis"], "grouped_basis": mat["grouped_basis"]})
    for f in FAMILY_ORDER:
        fam[f] = mat[[a for a in names if family_of(a) == f]].sum(axis=1)
    return fam


def validate(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Accounting identities and coverage checks, returned as a tidy table."""
    mat = build_pathway_matrix(dfs)
    names = pathway_names(mat)
    cb = dfs["by_basis"].set_index("basis")
    m = mat.set_index("basis")
    common = m.index.intersection(cb.index)
    rows = []

    def add(name, ok, detail):
        rows.append({"check": name, "passed": bool(ok), "detail": detail})

    closed = m.loc[common, names].sum(axis=1)
    add("closure actions sum to closed_cases", (closed == cb.loc[common, "closed_cases"]).all(),
        f"{int((closed == cb.loc[common, 'closed_cases']).sum())} of {len(common)} bases match")
    relief = m.loc[common, RELIEF_ACTIONS].sum(axis=1)
    add("relief_cases identity", (relief == cb.loc[common, "relief_cases"]).all(),
        f"{int((relief == cb.loc[common, 'relief_cases']).sum())} of {len(common)} bases match")
    merit = m.loc[common, MERIT_ACTIONS].sum(axis=1)
    add("meritorious_cases identity", (merit == cb.loc[common, "meritorious_cases"]).all(),
        f"{int((merit == cb.loc[common, 'meritorious_cases']).sum())} of {len(common)} bases match")
    cw = dfs["crosswalk"]
    add("every basis has one grouped basis", cw["basis"].is_unique and cw["grouped_basis"].notna().all(),
        f"{len(cw)} bases mapped to {cw['grouped_basis'].nunique()} groups")
    gb = dfs["by_grouped_basis"].set_index("grouped_basis")
    by_group = cb.join(cw.set_index("basis")).groupby("grouped_basis")["all_cases"]
    upper, lower = by_group.sum(), by_group.max()
    ok = ((gb["all_cases"] <= upper + 10) & (gb["all_cases"] >= lower - 10)).all()
    add("grouped totals lie between the largest basis and the sum of bases", ok,
        "a charge that cites several bases of one group is counted once at group level")
    yr = dfs["by_year"]
    add("years are consecutive fiscal years", list(yr["fiscal_year"]) == [f"FY{y}" for y in range(2010, 2018)],
        f"{yr['fiscal_year'].iloc[0]} to {yr['fiscal_year'].iloc[-1]}")
    missing = sorted(set(cb.index) - set(m.index))
    add("bases without closure records", True, ", ".join(missing) if missing else "none")
    return pd.DataFrame(rows)


def wilson_interval(k, n, z: float = 1.96):
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, centre - half, centre + half


def grouped_cascade(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Charge cascade (closed, merit, relief, monetary) for every grouped basis with Wilson intervals."""
    g = dfs["by_grouped_basis"].copy()
    out = pd.DataFrame({"grouped_basis": g["grouped_basis"], "all_cases": g["all_cases"],
                        "closed_cases": g["closed_cases"]})
    for key, col in [("merit", "meritorious_cases"), ("relief", "relief_cases"),
                     ("monetary", "monetary_benefits_cases")]:
        p, lo, hi = wilson_interval(g[col], g["closed_cases"])
        out[f"{key}_rate"], out[f"{key}_lo"], out[f"{key}_hi"] = p, lo, hi
    p, lo, hi = wilson_interval(g["closed_cases"], g["all_cases"])
    out["closed_rate"], out["closed_lo"], out["closed_hi"] = p, lo, hi
    return out


def yearly_cascade(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    y = dfs["by_year"].copy()
    y["year"] = y["fiscal_year"].str.replace("FY", "").astype(int)
    for key, col in [("merit", "meritorious_cases"), ("relief", "relief_cases"),
                     ("monetary", "monetary_benefits_cases")]:
        p, lo, hi = wilson_interval(y[col], y["closed_cases"])
        y[f"{key}_rate"], y[f"{key}_lo"], y[f"{key}_hi"] = p, lo, hi
    return y


def age_vs_reference(fam: pd.DataFrame, mat: pd.DataFrame) -> dict[str, np.ndarray]:
    """Counts for age (ADEA basis), all other bases pooled, and every other grouped basis (families)."""
    age = fam.loc[fam["basis"] == "Age", FAMILY_ORDER].to_numpy(dtype=float).ravel()
    rest = fam.loc[fam["grouped_basis"] != "Age", FAMILY_ORDER].sum().to_numpy(dtype=float)
    out = {"Age": age, "All other bases": rest}
    for g, sub in fam.groupby("grouped_basis"):
        if g == "Age":
            continue
        out[g] = sub[FAMILY_ORDER].sum().to_numpy(dtype=float)
    return out
