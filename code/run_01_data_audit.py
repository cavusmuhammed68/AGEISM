"""Step 1: audit of the five EEOC csv files, national resolution cascade and pathway families (Fig. 4, Tables 1 to 4)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import data_loader as dl
import plotting as P
import tables as T
import utils_io as U

log = U.get_logger("step01")


def main() -> None:
    config.ensure_dirs()
    P.setup_style()
    dfs = dl.load_provided()
    chk = dl.validate(dfs)
    T.save_table(chk, "Table_01_data_integrity_checks", "Accounting identities of the supplied EEOC files")
    log.info("integrity checks passed: %d of %d", int(chk["passed"].sum()), len(chk))

    mat = dl.build_pathway_matrix(dfs)
    fam = dl.family_matrix(mat)
    names = dl.pathway_names(mat)
    inv = pd.DataFrame([
        ["cases_by_basis.csv", "EEOC charge outcomes by basis", "86 bases", "FY2010 to FY2017", "supplied"],
        ["cases_by_grouped_basis.csv", "Outcomes by 11 grouped bases", "11 groups", "FY2010 to FY2017", "supplied"],
        ["cases_by_year.csv", "National charge cascade by fiscal year", "8 years", "FY2010 to FY2017", "supplied"],
        ["cases_by_basis_and_closure_action.csv", "Closure-action counts by basis", f"{len(mat)} bases x {len(names)} actions",
         "FY2010 to FY2017", "supplied"],
        ["basis_grouped_basis_crosswalk.csv", "Basis to grouped-basis mapping", f"{len(dfs['crosswalk'])} rows", "n/a", "supplied"],
        ["eeoc_state_charges_long.csv", "EEOC charge receipts by state, basis and fiscal year", "51 jurisdictions x 12 bases x 14 years",
         "FY2009 to FY2022", "scraped from eeoc.gov"],
        ["state_population_age.csv", "Resident population by age band (Census Bureau)", "51 x 13", "2010 to 2022", "open file"],
        ["state_unemployment.csv", "Annual unemployment rate (BLS LAUS)", "51 x 14", "2009 to 2022", "BLS API v1"],
        ["state_bds.csv", "Firm size and job churn (Census BDS)", "51 x 13", "2010 to 2022", "open file"],
    ], columns=["file", "content", "dimension", "period", "origin"])
    T.save_table(inv, "Table_02_data_inventory", "Data sources used in the study")

    casc = dl.grouped_cascade(dfs)
    cas_tab = pd.DataFrame({
        "Grouped basis": casc["grouped_basis"],
        "Basis-level charges": casc["all_cases"],
        "Closed (%)": casc["closed_rate"] * 100,
        "Merit (%)": casc["merit_rate"] * 100, "Merit CI": [f"[{a*100:.2f}, {b*100:.2f}]" for a, b in zip(casc["merit_lo"], casc["merit_hi"])],
        "Relief (%)": casc["relief_rate"] * 100, "Relief CI": [f"[{a*100:.2f}, {b*100:.2f}]" for a, b in zip(casc["relief_lo"], casc["relief_hi"])],
        "Monetary (%)": casc["monetary_rate"] * 100, "Monetary CI": [f"[{a*100:.2f}, {b*100:.2f}]" for a, b in zip(casc["monetary_lo"], casc["monetary_hi"])],
    }).sort_values("Basis-level charges", ascending=False)
    T.save_table(cas_tab, "Table_03_resolution_cascade_by_grouped_basis", "Share of closed charges ending in merit, relief or monetary benefit", digits=2)

    ycas = dl.yearly_cascade(dfs)
    T.save_table(ycas[["fiscal_year", "all_cases", "closed_cases", "pct_all_cases_closed", "merit_rate", "relief_rate", "monetary_rate"]],
                 "Table_03b_yearly_cascade", "National cascade by fiscal year (all bases)", digits=4)

    # pathway families by grouped basis
    fam_g = fam.groupby("grouped_basis")[dl.FAMILY_ORDER].sum()
    share = fam_g.div(fam_g.sum(axis=1), axis=0) * 100
    share.insert(0, "Closed charges", fam_g.sum(axis=1).astype(int))
    T.save_table(share.reset_index().rename(columns={"grouped_basis": "Grouped basis"}).sort_values("Closed charges", ascending=False),
                 "Table_04_pathway_family_shares", "Closure-pathway family shares by grouped basis (percent of closed charges)", digits=2)

    # key numbers
    cb = dfs["by_basis"].set_index("basis")
    age = cb.loc["Age"]
    rest = casc[casc["grouped_basis"] != "Age"]
    pooled = {k: rest[k].sum() for k in ["all_cases", "closed_cases"]}
    g = dfs["by_grouped_basis"].set_index("grouped_basis")
    oth = g.drop(index="Age")
    ref_rates = {m: oth[c].sum() / oth["closed_cases"].sum() for m, c in
                 [("merit", "meritorious_cases"), ("relief", "relief_cases"), ("monetary", "monetary_benefits_cases")]}
    age_g = g.loc["Age"]
    yr = dfs["by_year"]
    fa = fam_g.loc["Age"] / fam_g.loc["Age"].sum()
    fo = fam_g.drop(index="Age").sum() / fam_g.drop(index="Age").sum().sum()
    U.update_key_results({
        "n_bases": int(len(cb)), "n_groups": int(len(g)),
        "age_basis_cases": int(age["all_cases"]), "age_closed": int(age["closed_cases"]),
        "age_closed_rate": float(age["closed_cases"] / age["all_cases"]),
        "age_merit_rate": float(age_g["meritorious_cases"] / age_g["closed_cases"]),
        "age_relief_rate": float(age_g["relief_cases"] / age_g["closed_cases"]),
        "age_monetary_rate": float(age_g["monetary_benefits_cases"] / age_g["closed_cases"]),
        "other_merit_rate": float(ref_rates["merit"]), "other_relief_rate": float(ref_rates["relief"]),
        "other_monetary_rate": float(ref_rates["monetary"]),
        "total_unique_charges_FY2010_2017": int(yr["all_cases"].sum()),
        "age_share_of_unique_charges": float(age["all_cases"] / yr["all_cases"].sum()),
        "basis_level_records_total": int(g["all_cases"].sum()),
        "family_share_age": {k: float(v) for k, v in fa.items()},
        "family_share_other": {k: float(v) for k, v in fo.items()},
        "closed_rate_by_year": {r.fiscal_year: float(r.pct_all_cases_closed) for r in yr.itertuples()},
        "merit_rate_by_year": {r.fiscal_year: float(r.pct_closed_cases_meritorious) for r in yr.itertuples()},
    })

    # Figure 4: stacked family shares
    order = share.sort_values(dl.FAMILY_ORDER[0]).index.tolist()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    left = np.zeros(len(order))
    for f, col in zip(dl.FAMILY_ORDER, P.FAMILY_COLORS):
        vals = share.loc[order, f].to_numpy()
        ax.barh(order, vals, left=left, color=col, edgecolor="white", linewidth=0.5, label=f, height=0.72)
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of closed charges (%)")
    ax.grid(axis="y", visible=False)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "Age":
            lab.set_fontweight("bold"); lab.set_color(P.PALETTE["age"])
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7)
    P.save_fig(fig, "Fig04_pathway_families_by_grouped_basis")
    log.info("step 1 finished")


if __name__ == "__main__":
    main()
