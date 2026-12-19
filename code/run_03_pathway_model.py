"""Step 3: SAGE-R, the redress module. Held-out likelihood, compositional gap attribution and counterfactual relief
(Figs. 5 to 8 and Tables 8 to 11)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import data_loader as dl
import plotting as P
import sage_r as R
import tables as T
import utils_io as U

log = U.get_logger("step03")
STRATA = [("< 100", 0, 100), ("100 to 999", 100, 1000), ("1,000 to 9,999", 1000, 10000), (">= 10,000", 10000, 1e12)]
SHORT = {"No-cause finding": "No cause", "Right-to-sue request": "Right to sue", "Withdrawal without benefit": "Withdrawal",
         "Negotiated relief": "Negotiated relief", "Conciliation": "Conciliation", "Administrative or jurisdictional": "Administrative"}


def held_out_cv(N, gidx, n_group, reps=8):
    sizes = N.sum(1)
    rows = []
    for r in range(reps):
        rng = np.random.default_rng(config.SEED + r)
        tr, te = R.thin_counts(N, 0.7, rng)
        probs = {"Maximum likelihood": R.mle_probs(tr), "Laplace smoothing": R.laplace_probs(tr),
                 "Group pooled": R.group_pooled_probs(tr, gidx), "Global pooled": R.global_probs(tr),
                 "Dirichlet empirical Bayes": R.dm_eb_probs(tr, gidx)[0]}
        m = R.PathwayModel(seed=r).fit(tr, gidx, n_group)
        probs["SAGE-R"] = m.predict(np.arange(len(N)), gidx, tr.sum(1))
        for name, p in probs.items():
            per = np.array([R.heldout_logloss(te[i], p[i]) if te[i].sum() > 0 else np.nan for i in range(len(N))])
            row = dict(rep=r, model=name, micro=R.heldout_logloss(te, p), macro=np.nanmean(per))
            for lab, lo, hi in STRATA:
                sel = (sizes >= lo) & (sizes < hi)
                row[lab] = np.nanmean(per[sel]) if sel.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def leave_basis_out(N, gidx, n_group, n_folds=7):
    rng = np.random.default_rng(config.SEED)
    perm = rng.permutation(len(N))
    folds = np.array_split(perm, n_folds)
    res = {"SAGE-R (group embedding)": np.zeros(len(N)), "Group pooled": np.zeros(len(N)), "Global pooled": np.zeros(len(N))}
    for f in folds:
        tr_mask = np.ones(len(N), bool)
        tr_mask[f] = False
        m = R.PathwayModel(seed=1).fit(N[tr_mask], gidx[tr_mask], n_group)
        p_s = m.predict(np.zeros(len(f), int), gidx[f], N[f].sum(1), use_basis=False)
        gl = R.global_probs(N[tr_mask])[0]
        for j, i in enumerate(f):
            same = tr_mask & (gidx == gidx[i])
            gp = (N[same].sum(0) + 0.5) / (N[same].sum() + 0.5 * N.shape[1]) if same.any() else gl
            res["SAGE-R (group embedding)"][i] = R.heldout_logloss(N[i], p_s[j])
            res["Group pooled"][i] = R.heldout_logloss(N[i], gp)
            res["Global pooled"][i] = R.heldout_logloss(N[i], gl)
    return res


def main() -> None:
    config.ensure_dirs()
    P.setup_style()
    dfs = dl.load_provided()
    mat = dl.build_pathway_matrix(dfs)
    names = dl.pathway_names(mat)
    N = mat[names].to_numpy().astype(int)
    basis = mat["basis"].to_numpy()
    cats = pd.Categorical(mat["grouped_basis"])
    gidx, n_group = cats.codes, len(cats.categories)
    K = len(names)
    fam_of = np.array([dl.FAMILY_ORDER.index(dl.family_of(a)) for a in names])
    Fm = np.zeros((K, len(dl.FAMILY_ORDER)))
    Fm[np.arange(K), fam_of] = 1.0
    sizes = N.sum(1)

    # 1. held-out likelihood under record thinning
    cv = held_out_cv(N, gidx, n_group)
    agg = cv.groupby("model").agg(["mean", "std"])
    order = ["Maximum likelihood", "Laplace smoothing", "Global pooled", "Group pooled", "Dirichlet empirical Bayes", "SAGE-R"]
    tab = pd.DataFrame({"Model": order})
    tab["Pooled log-loss"] = [agg.loc[m, ("micro", "mean")] for m in order]
    tab["Per-basis log-loss"] = [agg.loc[m, ("macro", "mean")] for m in order]
    tab["SD over splits"] = [agg.loc[m, ("macro", "std")] for m in order]
    for lab, _, _ in STRATA:
        tab[f"n {lab}"] = [agg.loc[m, (lab, "mean")] for m in order]
    T.save_table(tab, "Table_08_pathway_model_heldout_logloss", "Held-out log-loss (nats per charge) under 70/30 record thinning", digits=4)
    best_base = tab.iloc[:5].sort_values("Per-basis log-loss").iloc[0]
    sage = tab[tab["Model"] == "SAGE-R"].iloc[0]

    # 2. leave-basis-out
    lbo = leave_basis_out(N, gidx, n_group)
    sg, gp, gl_ = lbo["SAGE-R (group embedding)"], lbo["Group pooled"], lbo["Global pooled"]
    lbo_tab = pd.DataFrame({"Model": list(lbo), "Mean log-loss": [v.mean() for v in lbo.values()],
                            "Median": [np.median(v) for v in lbo.values()],
                            "Win rate of SAGE-R (%)": [np.nan, float(np.mean(sg <= gp) * 100), float(np.mean(sg <= gl_) * 100)]})
    T.save_table(lbo_tab, "Table_09_leave_basis_out", "Prediction of an entirely unseen basis from its group and size", digits=4)

    # 3. final model and compositional gap analysis
    model = R.PathwayModel(seed=0).fit(N, gidx, n_group)
    Pall = model.predict(np.arange(len(N)), gidx, sizes)
    relief_idx = [names.index(a) for a in dl.RELIEF_ACTIONS]
    merit_idx = [names.index(a) for a in dl.MERIT_ACTIONS]
    refs = {"All other bases": gidx != list(cats.categories).index("Age")}
    for g in cats.categories:
        if g != "Age":
            refs[g] = (cats.codes == list(cats.categories).index(g))
    age_mask = cats.codes == list(cats.categories).index("Age")

    def pooled(p, mask):
        w = sizes[mask][:, None] * p[mask]
        return w.sum(0) / sizes[mask].sum()

    def metrics(p):
        pa = pooled(p, age_mask)
        out = {}
        for name, mask in refs.items():
            pr = pooled(p, mask)
            fa, fr = pa @ Fm, pr @ Fm
            out[name] = dict(
                dist=R.aitchison(fa, fr), contrib=R.clr_contributions(fa, fr), logratio=R.log_ratio(fa, fr),
                lr_action=R.log_ratio(pa, pr),
                relief_gap=(pa[relief_idx].sum() - pr[relief_idx].sum()) * 100, merit_gap=(pa[merit_idx].sum() - pr[merit_idx].sum()) * 100,
                relief_parts=(pa[relief_idx] - pr[relief_idx]) * 100, fam_diff=(fa - fr) * 100,
                extra_relief=sizes[age_mask].sum() * (pr[relief_idx].sum() - pa[relief_idx].sum()))
        return out

    base = metrics(Pall)
    rng = np.random.default_rng(config.SEED)
    boots = []
    for b in range(500):
        Nb = np.array([rng.multinomial(sizes[i], Pall[i] / Pall[i].sum()) for i in range(len(N))])
        boots.append(metrics((Nb + 0.5) / (sizes[:, None] + 0.5 * K)))

    def ci(name, key, idx=None):
        arr = np.array([b[name][key] if idx is None else b[name][key][idx] for b in boots])
        return np.percentile(arr, 2.5, axis=0), np.percentile(arr, 97.5, axis=0)

    rows = []
    for name in refs:
        d_lo, d_hi = ci(name, "dist"); r_lo, r_hi = ci(name, "relief_gap"); m_lo, m_hi = ci(name, "merit_gap"); e_lo, e_hi = ci(name, "extra_relief")
        rows.append({"Comparator": name, "Aitchison distance": base[name]["dist"], "Distance CI": f"[{d_lo:.3f}, {d_hi:.3f}]",
                     "Relief gap (pp)": base[name]["relief_gap"], "Relief CI": f"[{r_lo:.2f}, {r_hi:.2f}]",
                     "Merit gap (pp)": base[name]["merit_gap"], "Merit CI": f"[{m_lo:.2f}, {m_hi:.2f}]",
                     "Extra relief outcomes": base[name]["extra_relief"], "Extra CI": f"[{e_lo:,.0f}, {e_hi:,.0f}]"})
    gap_tab = pd.DataFrame(rows).sort_values("Aitchison distance", ascending=False)
    T.save_table(gap_tab, "Table_10_age_gap_versus_comparators", "Age versus comparator pathway profiles (negative gaps: age lower)", digits=3)

    ref = "All other bases"
    fam_rows = []
    for j, f in enumerate(dl.FAMILY_ORDER):
        lo, hi = ci(ref, "logratio", j); dlo, dhi = ci(ref, "fam_diff", j)
        c_tot = base[ref]["contrib"].sum()
        fam_rows.append({"Pathway family": f, "Age share (%)": (pooled(Pall, age_mask) @ Fm)[j] * 100,
                         "Reference share (%)": (pooled(Pall, refs[ref]) @ Fm)[j] * 100,
                         "Difference (pp)": base[ref]["fam_diff"][j], "Difference CI": f"[{dlo:.2f}, {dhi:.2f}]",
                         "Log ratio": base[ref]["logratio"][j], "Log ratio CI": f"[{lo:.3f}, {hi:.3f}]",
                         "Share of squared distance (%)": base[ref]["contrib"][j] / c_tot * 100})
    T.save_table(pd.DataFrame(fam_rows), "Table_11_family_level_decomposition_age_vs_all_other", "Aitchison decomposition of the age pathway profile", digits=3)

    pa_all, pr_all = pooled(Pall, age_mask), pooled(Pall, refs[ref])
    act = pd.DataFrame({"action": names, "age_share": pa_all * 100, "ref_share": pr_all * 100,
                        "log_ratio": base[ref]["lr_action"], "lo": ci(ref, "lr_action")[0], "hi": ci(ref, "lr_action")[1]})
    T.save_table(act.sort_values("age_share", ascending=False), "Table_11b_action_level_log_ratios", "Age versus all other bases at the level of 21 closure actions", digits=3)

    U.update_key_results({
        "sage_r_tau": float(model.tau),
        "sage_r_per_basis_logloss": float(sage["Per-basis log-loss"]), "best_baseline_per_basis_logloss": float(best_base["Per-basis log-loss"]),
        "best_baseline_name": str(best_base["Model"]),
        "sage_r_gain_vs_laplace": float(tab.set_index("Model").loc["Laplace smoothing", "Per-basis log-loss"] - sage["Per-basis log-loss"]),
        "sage_r_gain_vs_mle": float(tab.set_index("Model").loc["Maximum likelihood", "Per-basis log-loss"] - sage["Per-basis log-loss"]),
        "lbo_logloss": {k: float(v.mean()) for k, v in lbo.items()},
        "gap_all_other": {k: (float(v) if np.isscalar(v) else [float(x) for x in np.ravel(v)]) for k, v in base[ref].items() if k in ("dist", "relief_gap", "merit_gap", "extra_relief")},
        "gap_all_other_ci": {"dist": [float(x) for x in ci(ref, "dist")], "relief": [float(x) for x in ci(ref, "relief_gap")],
                             "merit": [float(x) for x in ci(ref, "merit_gap")], "extra": [float(x) for x in ci(ref, "extra_relief")]},
        "gap_disability_extra_relief": float(base["Disability/Medical"]["extra_relief"]), "gap_sex_extra_relief": float(base["Sex"]["extra_relief"]),
        "family_table": fam_rows,
    })

    # Figure 5: 2 x 3 percentage-point differences by family (shared axes)
    comps = ["All other bases", "Disability/Medical", "Sex", "Race", "Retaliation", "Ancestry/National Origin"]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0), sharex=True, sharey=True)
    for ax, name, lab in zip(axes.ravel(), comps, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]):
        d = base[name]["fam_diff"]
        lo = np.array([ci(name, "fam_diff", j)[0] for j in range(6)]); hi = np.array([ci(name, "fam_diff", j)[1] for j in range(6)])
        ax.bar(range(6), d, color=P.FAMILY_COLORS, edgecolor="white", yerr=[np.maximum(d - lo, 0), np.maximum(hi - d, 0)], error_kw=dict(lw=0.8, capsize=2))
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(range(6))
        ax.set_xticklabels([SHORT[f] for f in dl.FAMILY_ORDER], rotation=60, ha="right", fontsize=7)
        P.panel_label(ax, lab)
    for ax in axes[:, 0]:
        ax.set_ylabel("Age minus comparator (pp)")
    fig.subplots_adjust(wspace=0.08, hspace=0.45)
    P.save_fig(fig, "Fig05_pathway_family_gaps_by_comparator")

    # Figure 6: action-level log ratios
    top = act[act["age_share"] > 0.3].sort_values("log_ratio")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = [P.FAMILY_COLORS[dl.FAMILY_ORDER.index(dl.family_of(a))] for a in top["action"]]
    ax.errorbar(top["log_ratio"], range(len(top)), xerr=[np.maximum(top["log_ratio"] - top["lo"], 0), np.maximum(top["hi"] - top["log_ratio"], 0)], fmt="none", ecolor="#444", lw=0.8, capsize=2)
    ax.scatter(top["log_ratio"], range(len(top)), c=colors, s=38, edgecolor="black", linewidth=0.5, zorder=3)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([a.capitalize() for a in top["action"]], fontsize=7)
    ax.set_xlabel("Log ratio of age share to all other bases")
    ax.grid(axis="y", visible=False)
    P.save_fig(fig, "Fig06_action_level_log_ratios")

    # Figure 15: SAGE-R held-out performance by basis size
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    w = 0.13
    cols = ["#9AA3AF", "#C7A27C", "#7A8FA6", "#6FAF9F", "#B08BBF", P.PALETTE["age"]]
    for i, (m, c) in enumerate(zip(order, cols)):
        vals = [agg.loc[m, (lab, "mean")] for lab, _, _ in STRATA]
        sds = [agg.loc[m, (lab, "std")] for lab, _, _ in STRATA]
        ax.bar(np.arange(4) + (i - 2.5) * w, vals, w, yerr=sds, color=c, edgecolor="white", label=m, error_kw=dict(lw=0.7, capsize=1.5))
    ax.set_xticks(range(4))
    ax.set_xticklabels([s[0] for s in STRATA])
    ax.set_xlabel("Closed charges per basis")
    ax.set_ylabel("Held-out log-loss (nats per charge)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7)
    P.save_fig(fig, "Fig08_pathway_model_heldout_by_size")

    # Figure 16: counterfactual relief outcomes
    gt = gap_tab[gap_tab["Comparator"] != "All other bases"].sort_values("Extra relief outcomes")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    vals = gt["Extra relief outcomes"].to_numpy()
    lo = np.array([ci(c, "extra_relief")[0] for c in gt["Comparator"]]); hi = np.array([ci(c, "extra_relief")[1] for c in gt["Comparator"]])
    ax.barh(gt["Comparator"], vals, color=[P.PALETTE["teal"] if v > 0 else P.PALETTE["grey"] for v in vals], xerr=[np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)], error_kw=dict(lw=0.8, capsize=2))
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Relief outcomes gained among closed age charges")
    ax.grid(axis="y", visible=False)
    P.save_fig(fig, "Fig07_counterfactual_relief_outcomes")
    log.info("step 3 finished")


if __name__ == "__main__":
    main()
