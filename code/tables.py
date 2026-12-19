"""Table writers: every table is stored as csv, xlsx and LaTeX (booktabs) under results/tables."""
from __future__ import annotations

import pandas as pd

import config

REGISTRY: list[str] = []


def _fmt(df: pd.DataFrame, digits: int) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    return out


def save_table(df: pd.DataFrame, name: str, caption: str = "", digits: int = 3, index: bool = False) -> pd.DataFrame:
    """Write Table_<name> in csv, xlsx and tex; returns the unformatted frame."""
    config.ensure_dirs()
    base = config.TAB_DIR / name
    out = df.reset_index() if index else df
    out.to_csv(f"{base}.csv", index=False, encoding="utf-8-sig")
    out.to_excel(f"{base}.xlsx", index=False)
    latex = _fmt(out, digits).to_latex(index=False, escape=True, column_format="l" + "r" * (out.shape[1] - 1))
    if caption:
        latex = "% " + caption.replace("\n", " ") + "\n" + latex
    with open(f"{base}.tex", "w", encoding="utf-8") as fh:
        fh.write(latex)
    REGISTRY.append(name)
    return out


def compile_workbook(path=None) -> str:
    """Collect every csv table in results/tables into one Excel workbook (one sheet per table)."""
    path = path or config.TAB_DIR / "All_tables.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for f in sorted(config.TAB_DIR.glob("Table_*.csv")):
            pd.read_csv(f).to_excel(xw, sheet_name=f.stem[:31], index=False)
    return str(path)


def ci_string(est: float, lo: float, hi: float, digits: int = 2, pct: bool = False) -> str:
    scale = 100.0 if pct else 1.0
    suffix = "%" if pct else ""
    return f"{est*scale:.{digits}f}{suffix} [{lo*scale:.{digits}f}, {hi*scale:.{digits}f}]"
