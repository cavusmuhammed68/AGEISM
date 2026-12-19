"""Step 2: state-level filing panel, descriptive tables, spatial autocorrelation and maps (Figs. 2 and 3)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config
import features as F
import plotting as P
import spatial as sp
import tables as T
import utils_io as U

log = U.get_logger("step02")


def main() -> None:
    config.ensure_dirs()
    P.setup_style()
    panel = F.build_panel()
    gdf = sp.load_states()
    order = gdf["state"].tolist()
    nb = sp.build_adjacency(gdf)
    W = sp.weights_matrix(nb, order)
    gmap = sp.albers_usa(gdf)

    panel["rate_age"] = panel["Age"] / panel["E40"] * 1e5
    panel["rate_other"] = (panel["TOTAL CHARGES"] - panel["Age"]) / panel["E16"] * 1e5
    panel["age_share"] = panel["Age"] / panel["TOTAL CHARGES"] * 100

    desc_cols = {
        "Age-based charges (count)": "Age", "Age charges per 100,000 aged 40+": "rate_age",
        "Other charges per 100,000 aged 16+": "rate_other", "Age share of all charges (%)": "age_share",
        "Unemployment rate (%)": "unemp_rate", "Share aged 55+ among 40+": "share_55plus_of_40plus",
        "Median age (years)": "median_age", "Job destruction rate (%)": "job_destruction_rate",
        "Job reallocation rate (%)": "reallocation_rate", "Average firm size (employees)": "avg_firm_size",
        "Employment per resident aged 16+": "emp_per_capita",
    }
    rows = []
    for lab, c in desc_cols.items():
        x = panel[c]
        rows.append([lab, x.mean(), x.std(), x.min(), x.median(), x.max()])
    T.save_table(pd.DataFrame(rows, columns=["Variable", "Mean", "SD", "Minimum", "Median", "Maximum"]),
                 "Table_05_panel_descriptives", "Descriptive statistics of the 663 state-year observations", digits=2)

    yr_rows = []
    for y, g in panel.groupby("year"):
        s = g.set_index("state")["rate_age"].reindex(order)
        mi = sp.morans_i(np.log(s.to_numpy()), W, n_perm=499, seed=y)
        top5 = g.nlargest(5, "Age")["Age"].sum() / g["Age"].sum()
        yr_rows.append(dict(year=y, national_age_charges=int(g["Age"].sum()), national_all_charges=int(g["TOTAL CHARGES"].sum()),
                            age_share_pct=g["Age"].sum() / g["TOTAL CHARGES"].sum() * 100,
                            mean_state_rate=s.mean(), median_state_rate=s.median(), cv_state_rate=s.std() / s.mean(),
                            top5_volume_share=top5, morans_I=mi["I"], morans_p=mi["p_value"]))
    yt = pd.DataFrame(yr_rows)
    T.save_table(yt, "Table_06_yearly_filing_and_spatial_autocorrelation", "National totals, dispersion and Moran's I of log age filing rates", digits=3)

    st = panel.groupby("state").agg(mean_rate=("rate_age", "mean"), age_charges=("Age", "sum"), mean_share=("age_share", "mean"),
                                    mean_other_rate=("rate_other", "mean")).sort_values("mean_rate", ascending=False)
    tb = pd.concat([st.head(8), st.tail(8)]).reset_index().rename(columns={"state": "State"})
    T.save_table(tb, "Table_07_highest_and_lowest_filing_states", "Eight highest and eight lowest states by mean age filing rate", digits=2)

    rho_all = stats.spearmanr(panel["rate_age"], panel["rate_other"])[0]
    rho_state = stats.spearmanr(st["mean_rate"], st["mean_other_rate"])[0]
    f10, f22 = yt.iloc[0], yt.iloc[-1]
    U.update_key_results({
        "panel_rows": int(len(panel)), "panel_states": int(panel["state"].nunique()),
        "age_charges_FY2010": int(f10.national_age_charges), "age_charges_FY2022": int(f22.national_age_charges),
        "age_charge_change_pct": float((f22.national_age_charges / f10.national_age_charges - 1) * 100),
        "mean_state_rate_FY2010": float(f10.mean_state_rate), "mean_state_rate_FY2022": float(f22.mean_state_rate),
        "age_share_FY2010": float(f10.age_share_pct), "age_share_FY2022": float(f22.age_share_pct),
        "spearman_age_vs_other_rate_panel": float(rho_all), "spearman_age_vs_other_rate_states": float(rho_state),
        "morans_I_mean": float(yt["morans_I"].mean()), "morans_I_min": float(yt["morans_I"].min()),
        "morans_I_max": float(yt["morans_I"].max()), "morans_sig_years": int((yt["morans_p"] < 0.05).sum()),
        "top5_volume_share_mean": float(yt["top5_volume_share"].mean()),
        "state_rate_range": [float(st["mean_rate"].min()), float(st["mean_rate"].max())],
        "highest_states": st.head(5).index.tolist(), "lowest_states": st.tail(5).index.tolist(),
    })

    # Figure 2: 2 x 2 maps with a shared logarithmic scale
    cmap = plt.get_cmap("YlOrRd")
    norm = P.log_norm(1, 30)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for ax, yr, lab in zip(axes.ravel(), [2010, 2014, 2018, 2022], ["(a)", "(b)", "(c)", "(d)"]):
        P.draw_map(ax, gmap, panel[panel.year == yr].set_index("state")["rate_age"], cmap, norm)
        P.panel_label(ax, lab)
    fig.subplots_adjust(wspace=0.02, hspace=0.12)
    P.shared_colorbar(fig, axes, cmap, norm, "Age-based charges per 100,000 residents aged 40+", ticks=[1, 2, 5, 10, 20, 30], fmt="%g")
    P.save_fig(fig, "Fig02_age_filing_rate_maps")

    # Figure 3: 2 x 2 regional trajectories with shared axes
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True, sharey=True)
    cols = [P.PALETTE["blue"], P.PALETTE["teal"], P.PALETTE["age"], P.PALETTE["violet"]]
    for ax, reg, lab, col in zip(axes.ravel(), ["Northeast", "Midwest", "South", "West"], ["(a)", "(b)", "(c)", "(d)"], cols):
        sub = panel[panel.region == reg]
        for s, g in sub.groupby("state"):
            ax.plot(g["year"], g["rate_age"], color="#B8BEC8", lw=0.8)
        med = sub.groupby("year")["rate_age"].median()
        ax.plot(med.index, med.values, color=col, lw=2.2)
        ax.set_yscale("log")
        ax.set_ylim(0.3, 80)
        ax.set_xlim(2010, 2022)
        P.panel_label(ax, lab)
    for ax in axes[1]:
        ax.set_xlabel("Fiscal year")
    for ax in axes[:, 0]:
        ax.set_ylabel("Charges per 100,000 aged 40+")
    fig.subplots_adjust(wspace=0.08, hspace=0.25)
    P.save_fig(fig, "Fig03_regional_trajectories")
    log.info("step 2 finished")


if __name__ == "__main__":
    main()
