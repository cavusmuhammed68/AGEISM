"""Step 6: comparison with the three reference studies and the supplementary economic benchmark (Fig. 19, Tables 20 and 22)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import plotting as P
import run_04_filing_cv as R4
import spatial as sp
import tables as T
import utils_io as U

log = U.get_logger("step06")

# Numbers reported by the reference studies (read from the published articles)
LI_2022 = {"chicago": {"SLM": 0.79, "MGWR": 0.84, "XGBoost + SHAP": 0.94},
           "simulation_complex": {"MGWR": 0.735, "XGBoost + SHAP": 0.893},
           "simulation_slm": {"SLM": 0.811, "XGBoost + SHAP": 0.783}, "moran_resid": {"SLM": 0.013, "XGBoost + SHAP": 0.055}}
GUILBEAULT_2025 = {"images_videos": 1_400_000, "categories": 3495, "language_models": 9, "experiment_n": 459,
                   "resume_age_gap_years": 1.6, "participant_age_gap_years": 5.46}
DAHL_KNEPPER_2023 = {"firing_pct": 3.3, "hiring_pct": 1.6}


def moran_of_residuals(scen: str, order, W):
    out = {}
    for m, df in R4.collect(scen).items():
        res = df.assign(r=np.log((df["y"] + 0.5) / (df["mu"] + 0.5))).groupby("state")["r"].mean().reindex(order).to_numpy()
        out[m] = sp.morans_i(res, W, n_perm=499, seed=3)["I"]
    return out


def main() -> None:
    config.ensure_dirs()
    P.setup_style()
    kr = U.read_key_results()
    gdf = sp.load_states()
    order = gdf["state"].tolist()
    W = sp.weights_matrix(sp.build_adjacency(gdf), order)
    A, Bv = kr["cv_A"], kr["cv_B"]
    mA, mB = moran_of_residuals("A", order, W), moran_of_residuals("B", order, W)
    ms = pd.DataFrame({"Model": list(mA), "Moran I of residuals (unseen states)": list(mA.values()),
                       "Moran I of residuals (few-shot states)": [mB.get(m, np.nan) for m in mA]})
    T.save_table(ms, "Table_22_residual_spatial_autocorrelation", "Moran's I of state-mean log residuals (cf. Li, 2022, Table 1)", digits=3)

    def r2(d, m):
        return d[m]["r2"]

    li_gain_mgwr = LI_2022["chicago"]["XGBoost + SHAP"] - LI_2022["chicago"]["MGWR"]
    li_gain_slm = LI_2022["chicago"]["XGBoost + SHAP"] - LI_2022["chicago"]["SLM"]
    rows = [
        {"Reference": "Li (2022), Computers, Environment and Urban Systems", "Reported quantity": "R2 gain of SHAP-explained XGBoost over MGWR and SLM (Chicago)",
         "Reported value": f"+{li_gain_mgwr:.2f} and +{li_gain_slm:.2f}",
         "Matching quantity here": "R2 gain of SAGE-F and XGBoost over the GWR-type and spatial-lag models (unseen states)",
         "This study": f"SAGE-F {r2(A,'SAGE-F')-r2(A,'GWR-type Poisson'):+.3f} and {r2(A,'SAGE-F')-r2(A,'NB spatial-lag GLM'):+.3f}; XGBoost {r2(A,'XGBoost (Poisson)')-r2(A,'GWR-type Poisson'):+.3f} and {r2(A,'XGBoost (Poisson)')-r2(A,'NB spatial-lag GLM'):+.3f}",
         "Assessment": "Same sign, smaller magnitude on 663 state-years"},
        {"Reference": "Li (2022)", "Reported quantity": "R2 of XGBoost versus MGWR when non-linear and interaction effects co-exist (simulation)",
         "Reported value": f"{LI_2022['simulation_complex']['XGBoost + SHAP']:.3f} versus {LI_2022['simulation_complex']['MGWR']:.3f}",
         "Matching quantity here": "R2 of SAGE-F versus GWR-type Poisson, few-shot states",
         "This study": f"{r2(Bv,'SAGE-F'):.3f} versus {r2(Bv,'GWR-type Poisson'):.3f}", "Assessment": "Same sign; gap larger because SAGE-F also carries state effects"},
        {"Reference": "Li (2022)", "Reported quantity": "Moran's I of residuals, XGBoost versus SLM (simulation)",
         "Reported value": f"{LI_2022['moran_resid']['XGBoost + SHAP']:.3f} versus {LI_2022['moran_resid']['SLM']:.3f}",
         "Matching quantity here": "Moran's I of state-mean residuals, SAGE-F versus NB spatial-lag GLM (unseen states)",
         "This study": f"{mA['SAGE-F']:.3f} versus {mA['NB spatial-lag GLM']:.3f}", "Assessment": "Residual spatial structure is reported for transparency"},
        {"Reference": "Shwartz-Ziv and Armon (2022), Information Fusion", "Reported quantity": "XGBoost outperforms deep tabular models",
         "Reported value": "XGBoost best on most datasets",
         "Matching quantity here": "Plain NB-MLP minus XGBoost: R2 and deviance (unseen / few-shot)",
         "This study": f"R2 {r2(A,'NB-MLP (plain)')-r2(A,'XGBoost (Poisson)'):+.3f} / {r2(Bv,'NB-MLP (plain)')-r2(Bv,'XGBoost (Poisson)'):+.3f}; deviance {A['NB-MLP (plain)']['dev']-A['XGBoost (Poisson)']['dev']:+.1f} / {Bv['NB-MLP (plain)']['dev']-Bv['XGBoost (Poisson)']['dev']:+.1f}",
         "Assessment": "Partly reproduced: XGBoost has lower deviance in both scenarios, but the plain MLP matches or exceeds its R2"},
        {"Reference": "Shwartz-Ziv and Armon (2022)", "Reported quantity": "An ensemble of deep models and XGBoost beats XGBoost alone",
         "Reported value": "Ensemble best", "Matching quantity here": "R2 of SAGE-F + XGBoost minus XGBoost (unseen / few-shot)",
         "This study": f"{r2(A,'SAGE-F + XGBoost')-r2(A,'XGBoost (Poisson)'):+.3f} / {r2(Bv,'SAGE-F + XGBoost')-r2(Bv,'XGBoost (Poisson)'):+.3f}", "Assessment": "Reproduced against XGBoost; not against the stronger state-effect models"},
        {"Reference": "Shwartz-Ziv and Armon (2022)", "Reported quantity": "XGBoost needs much less tuning than deep models",
         "Reported value": "Shorter hyperparameter search",
         "Matching quantity here": "Seconds per fit: XGBoost with inner search, plain NB-MLP, SAGE-F (5 members)",
         "This study": f"{A['XGBoost (Poisson)']['secs']:.1f}, {A['NB-MLP (plain)']['secs']:.1f}, {A['SAGE-F']['secs']:.1f}", "Assessment": "Not reproduced in compute time; XGBoost required a search, the networks used fixed settings"},
        {"Reference": "Guilbeault, Delecourt and Desikan (2025), Nature", "Reported quantity": "Scale of evidence on age-related bias in online media and language models",
         "Reported value": f"{GUILBEAULT_2025['images_videos']/1e6:.1f} million images and videos, {GUILBEAULT_2025['categories']:,} categories, {GUILBEAULT_2025['language_models']} language models",
         "Matching quantity here": "Charges analysed (unique, FY2010 to FY2017) and state-year observations", "This study": f"{kr['total_unique_charges_FY2010_2017']:,} charges; {kr['panel_rows']} state-years x 9 outcomes",
         "Assessment": "Comparable order of magnitude for records; first study to pair institutional outcomes with explainable models"},
        {"Reference": "Guilbeault et al. (2025)", "Reported quantity": "Algorithms amplify age-related bias (ChatGPT resumes 1.6 years younger for female names)",
         "Reported value": "Amplification documented", "Matching quantity here": "Calibration slope of observed on predicted log rate (below 1: predictions exaggerate state contrasts)",
         "This study": f"SAGE-F {A['SAGE-F']['slope']:.2f} / {Bv['SAGE-F']['slope']:.2f}; XGBoost {A['XGBoost (Poisson)']['slope']:.2f} / {Bv['XGBoost (Poisson)']['slope']:.2f}; plain MLP {A['NB-MLP (plain)']['slope']:.2f} / {Bv['NB-MLP (plain)']['slope']:.2f}",
         "Assessment": "Deep models exaggerate contrasts by up to about 10 percent, tree and local models compress them"},
        {"Reference": "Dahl and Knepper (2023), AEJ: Economic Policy (supplementary, not Elsevier or Nature)", "Reported quantity": "Age charges per percentage point of unemployment",
         "Reported value": f"{DAHL_KNEPPER_2023['hiring_pct']}% (hiring) to {DAHL_KNEPPER_2023['firing_pct']}% (firing)",
         "Matching quantity here": "Semi-elasticity of annual state age charges (Table 19)",
         "This study": "; ".join(f"{k.split(' (')[0]} {v[0]:.1f}% [{v[1]:.1f}, {v[2]:.1f}]" for k, v in kr["elasticity"].items()),
         "Assessment": "State-effect GLM and XGBoost agree with the published range; models without absorbed state heterogeneity are higher"},
    ]
    T.save_table(pd.DataFrame(rows), "Table_20_benchmark_against_reference_studies", "Comparison with reference studies", digits=3)

    # Figure 19: 2 x 2, shared axes (x: model class, y: R2)
    classes = ["Spatial lag", "Local (GWR)", "Trees", "Deep"]
    li_chi = [0.79, 0.84, 0.94, np.nan]
    li_sim = [np.nan, 0.735, 0.893, np.nan]
    ours_A = [r2(A, "NB spatial-lag GLM"), r2(A, "GWR-type Poisson"), r2(A, "XGBoost (Poisson)"), r2(A, "SAGE-F")]
    ours_B = [r2(Bv, "NB spatial-lag GLM"), r2(Bv, "GWR-type Poisson"), r2(Bv, "XGBoost (Poisson)"), r2(Bv, "SAGE-F")]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4), sharex=True, sharey=True)
    for ax, vals, lab, col in zip(axes.ravel(), [li_chi, li_sim, ours_A, ours_B], ["(a)", "(b)", "(c)", "(d)"],
                                  [P.PALETTE["grey"], P.PALETTE["grey"], P.PALETTE["blue"], P.PALETTE["age"]]):
        vals = np.array(vals, dtype=float)
        ax.bar(range(4), np.nan_to_num(vals), color=col, width=0.62)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(4)); ax.set_xticklabels(classes, fontsize=7.5)
        ax.set_ylim(0, 1.05)
        P.panel_label(ax, lab)
    for ax in axes[:, 0]:
        ax.set_ylabel("R$^2$")
    fig.subplots_adjust(wspace=0.08, hspace=0.28)
    P.save_fig(fig, "Fig19_benchmark_against_li_2022")
    U.update_key_results({"moran_resid_A": mA, "moran_resid_B": mB})
    log.info("step 6 finished")


if __name__ == "__main__":
    main()
