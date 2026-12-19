"""Step 5: SAGE-X explanations of the final models (Figs. 14 to 18 and Tables 17 to 19, 21)."""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import baselines as B
import config
import explain as X
import features as F
import plotting as P
import run_04_filing_cv as R4
import sage_f as S
import spatial as sp
import tables as T
import utils_io as U

log = U.get_logger("step05")
GL = F.GROUP_LABEL
PD_FEATURES = [("unemp_rate", "lab"), ("d_unemp", "lab"), ("share_55plus_of_40plus", "dem"), ("median_age", "dem"),
               ("job_destruction_rate", "lab"), ("reallocation_rate", "lab"), ("avg_firm_size", "firm"),
               ("emp_per_capita", "firm"), ("nbr_lag_other", "spatial")]


def np_groups(net, data, u_mode="own"):
    X_, _, _, sidx = S._tensors(data)
    g = net.groups_for(X_, sidx, u_mode)
    return {k: v.detach().numpy().copy() for k, v in g.items()}


def main() -> None:
    config.ensure_dirs()
    P.setup_style()
    t0 = time.time()
    panel = F.build_panel()
    gdf = sp.load_states()
    order = gdf["state"].tolist()
    nb = sp.build_adjacency(gdf)
    reg = dict(zip(gdf["state"], gdf["region"]))
    edges = sp.edge_list(nb, order)
    gmap = sp.albers_usa(gdf)
    train, _, scaler = F.prepare_split(panel, order, nb, order, None)
    cfg = S.SAGEConfig()
    ens = S.fit_ensemble(train, order, nb, reg, edges, cfg, seed=11)
    xg = B.XGBPoisson(seed=0).fit(train)
    log.info("final models fitted in %.0f s", time.time() - t0)

    # exact group Shapley values for the final models
    phi_m, v_m, masks = X.nn_shapley(ens, train, train, base=S.AGE, u_mode="own", n_bg=40, seed=0)
    phi = phi_m.mean(0)
    phi_x, v_x, _ = X.xgb_shapley(xg, train, train, n_bg=40, seed=0)
    full_idx = int(np.where(masks.all(axis=1))[0][0]); empty_idx = int(np.where(~masks.any(axis=1))[0][0])
    eff_err_nn = float(np.max(np.abs(phi_m.sum(2) - (v_m[:, full_idx, :] - v_m[:, empty_idx, :]))))
    eff_err_x = float(np.max(np.abs(phi_x.sum(1) - (v_x[full_idx] - v_x[empty_idx]))))
    tree_phi = X.tree_shap_by_group(xg, train)
    tree_corr = [float(np.corrcoef(tree_phi[:, g], phi_x[:, g])[0, 1]) for g in range(len(X.G_ORDER))]
    # faithfulness: Shapley value versus the effect of deleting the group from the full model
    del_nn = X.deletion_effects(v_m.mean(0), masks)
    del_x = X.deletion_effects(v_x, masks)
    faith_nn = float(stats.spearmanr(phi.ravel(), del_nn.ravel())[0])
    faith_x = float(stats.spearmanr(phi_x.ravel(), del_x.ravel())[0])
    top_nn = np.abs(np.take_along_axis(del_nn, np.abs(phi).argmax(1)[:, None], 1)).mean() / np.abs(del_nn).mean()
    top_x = np.abs(np.take_along_axis(del_x, np.abs(phi_x).argmax(1)[:, None], 1)).mean() / np.abs(del_x).mean()

    # retrained models: stability of attributions and uncertainty of importance and elasticity
    K = 5
    rng = np.random.default_rng(config.SEED)
    imp_nn, imp_x, phis_nn, phis_x, lrs_boot = [], [], [], [], []
    el = {"SAGE-F": [], "XGBoost (Poisson)": [], "NB spatial-lag GLM": [], "NB GLM + ridge state effects": []}
    i_unemp_lab = F.GROUP_COLS["lab"].index("unemp_rate")
    flat_idx = train.flat_names().index("unemp_rate")
    dz = 1.0 / float(scaler.std["unemp_rate"])
    cfg3 = S.variant(cfg, n_members=3)
    for k in range(K):
        sub = train.take(rng.integers(0, train.n, train.n))
        e_k = S.fit_ensemble(sub, order, nb, reg, edges, cfg3, seed=100 + k)
        pk, _, _ = X.nn_shapley(e_k, train, train, u_mode="own", n_bg=30, seed=k)
        phis_nn.append(pk.mean(0)); imp_nn.append(X.global_importance(pk.mean(0)))
        lrs_boot.append(e_k.raw_log_rate(train, "own")[:, :, S.AGE].mean(0))
        x_k = B.XGBPoisson(seed=k).fit(sub)
        px, _, _ = X.xgb_shapley(x_k, train, train, n_bg=30, seed=k)
        phis_x.append(px); imp_x.append(X.global_importance(px))
        el["SAGE-F"].append(np.mean([X.semi_elasticity(X.nn_predict_fn(n), np_groups(n, train), "lab", i_unemp_lab, dz) for n in e_k.members]))
        gx = {g: train.groups[g].copy() for g in X.G_ORDER}
        fx = x_k.log_rate_fn()
        el["XGBoost (Poisson)"].append(X.semi_elasticity(lambda mix: fx(np.hstack([mix[g] for g in X.G_ORDER])), gx, "lab", i_unemp_lab, dz))
        g1 = B.GLM(True, True).fit(sub)
        el["NB spatial-lag GLM"].append(float(np.exp(g1.params[1 + g1.cols.index("unemp_rate")] * dz) - 1))
        g2 = B.RidgeStateNB(seed=k).fit(sub)
        el["NB GLM + ridge state effects"].append(float(np.exp(g2.beta[flat_idx] * dz) - 1))
        log.info("retrain %d done (%.0f s)", k, time.time() - t0)
    imp_nn, imp_x = np.array(imp_nn), np.array(imp_x)
    stab = {"SAGE-F": (X.rank_stability(list(imp_nn)), X.instance_cosine(phis_nn)),
            "XGBoost (Poisson)": (X.rank_stability(list(imp_x)), X.instance_cosine(phis_x))}

    names = [GL[g] for g in X.G_ORDER]
    t17 = pd.DataFrame({"Feature group": names,
                        "SAGE-F importance (log points)": imp_nn.mean(0), "SAGE-F SD over retrains": imp_nn.std(0, ddof=1),
                        "SAGE-F share (%)": imp_nn.mean(0) / imp_nn.mean(0).sum() * 100,
                        "XGBoost importance (log points)": imp_x.mean(0), "XGBoost SD over retrains": imp_x.std(0, ddof=1),
                        "XGBoost share (%)": imp_x.mean(0) / imp_x.mean(0).sum() * 100})
    T.save_table(t17, "Table_17_group_importance", "Mean absolute group contribution to log incidence of age charges", digits=3)
    t18 = pd.DataFrame([
        {"Metric": "Efficiency error (max abs, log points)", "SAGE-F": eff_err_nn, "XGBoost (Poisson)": eff_err_x},
        {"Metric": "Rank stability of group importance (mean pairwise Spearman)", "SAGE-F": stab["SAGE-F"][0]["spearman_mean"], "XGBoost (Poisson)": stab["XGBoost (Poisson)"][0]["spearman_mean"]},
        {"Metric": "Minimum pairwise Spearman", "SAGE-F": stab["SAGE-F"][0]["spearman_min"], "XGBoost (Poisson)": stab["XGBoost (Poisson)"][0]["spearman_min"]},
        {"Metric": "Instance attribution cosine similarity across retrains", "SAGE-F": stab["SAGE-F"][1], "XGBoost (Poisson)": stab["XGBoost (Poisson)"][1]},
        {"Metric": "Faithfulness: Spearman of Shapley value and deletion effect", "SAGE-F": faith_nn, "XGBoost (Poisson)": faith_x},
        {"Metric": "Top-group deletion effect relative to the average group", "SAGE-F": float(top_nn), "XGBoost (Poisson)": float(top_x)},
        {"Metric": "Agreement with path-dependent TreeSHAP (mean Pearson r over groups)", "SAGE-F": np.nan, "XGBoost (Poisson)": float(np.mean(tree_corr))},
    ])
    T.save_table(t18, "Table_18_explanation_quality", "Stability, faithfulness and consistency of group attributions", digits=3)
    rows = []
    for m, v in el.items():
        v = np.array(v) * 100
        rows.append({"Model": m, "Semi-elasticity (% per pp)": v.mean(), "Lower": v.mean() - 1.96 * v.std(ddof=1), "Upper": v.mean() + 1.96 * v.std(ddof=1)})
    t19 = pd.DataFrame(rows)
    T.save_table(t19, "Table_19_unemployment_semi_elasticity", "Percent change in age charges for one percentage point higher unemployment", digits=2)

    sm = pd.DataFrame(phi, columns=X.G_ORDER)
    sm["state"] = train.meta["state"].to_numpy()
    st_phi = sm.groupby("state").mean()
    oof = R4.collect("A")["SAGE-F"]
    oof = oof.assign(lr=np.log((oof["y"] + 0.5) / (oof["mu"] + 0.5)), obs=oof["y"] / oof["e"] * 1e5, exp=oof["mu"] / oof["e"] * 1e5)
    st_oof = oof.groupby("state")[["lr", "obs", "exp"]].mean()
    lr_members = ens.raw_log_rate(train, "own")[:, :, S.AGE]
    spread = pd.DataFrame({"state": train.meta["state"].to_numpy(), "sd": lr_members.std(0, ddof=1)}).groupby("state")["sd"].mean()
    boot_sd = pd.DataFrame({"state": train.meta["state"].to_numpy(), "sd": np.array(lrs_boot).std(0, ddof=1)}).groupby("state")["sd"].mean()
    t21 = st_phi.rename(columns=GL).join(st_oof.rename(columns={"lr": "Out-of-fold log ratio", "obs": "Observed rate", "exp": "Expected rate"})).join(spread.rename("Ensemble SD")).join(boot_sd.rename("Bootstrap SD"))
    T.save_table(t21.reset_index(), "Table_21_state_attributions_and_residuals", "State means of group contributions (log points) and out-of-fold residuals", digits=3)

    # Figure 14: 2 x 3 maps of contributions
    norm = P.diverging_norm(0.8)
    cmap = plt.get_cmap("RdBu_r")
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6))
    series = [st_phi[g] for g in ["dem", "lab", "firm", "spatial"]] + [st_phi.sum(axis=1), st_oof["lr"]]
    for ax, s, lab in zip(axes.ravel(), series, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]):
        P.draw_map(ax, gmap, s, cmap, norm)
        P.panel_label(ax, lab)
    fig.subplots_adjust(wspace=0.02, hspace=0.1)
    P.shared_colorbar(fig, axes, cmap, norm, "Contribution to log incidence of age charges (log points)", ticks=[-0.8, -0.4, 0, 0.4, 0.8], fmt="%g")
    P.save_fig(fig, "Fig14_group_attribution_maps")

    # Figure 15: 2 x 2 maps of observed, expected, residual and uncertainty
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    cm1, n1 = plt.get_cmap("YlOrRd"), P.log_norm(1, 30)
    P.draw_map(axes[0, 0], gmap, oof.groupby("state")["obs"].mean(), cm1, n1); P.panel_label(axes[0, 0], "(a)")
    P.draw_map(axes[0, 1], gmap, oof.groupby("state")["exp"].mean(), cm1, n1); P.panel_label(axes[0, 1], "(b)")
    P.draw_map(axes[1, 0], gmap, st_oof["lr"], plt.get_cmap("RdBu_r"), P.diverging_norm(1.0)); P.panel_label(axes[1, 0], "(c)")
    cm3 = plt.get_cmap("Purples"); n3 = plt.Normalize(0, float(boot_sd.max()))
    P.draw_map(axes[1, 1], gmap, boot_sd, cm3, n3); P.panel_label(axes[1, 1], "(d)")
    fig.subplots_adjust(wspace=0.02, hspace=0.18)
    P.shared_colorbar(fig, axes[0], cm1, n1, "Charges per 100,000 aged 40+", ticks=[1, 2, 5, 10, 20, 30], fmt="%g", shrink=0.8, pad=0.02)
    P.shared_colorbar(fig, axes[1, 0], plt.get_cmap("RdBu_r"), P.diverging_norm(1.0), "Observed minus expected (log points)", shrink=0.9, pad=0.04)
    P.shared_colorbar(fig, axes[1, 1], cm3, n3, "Bootstrap SD of fitted log incidence (log points)", shrink=0.9, pad=0.04)
    P.save_fig(fig, "Fig15_observed_expected_residual_uncertainty_maps")

    # Figure 16: 3 x 3 partial dependence on standardised features
    grid = np.linspace(-2.5, 2.5, 21)
    mid = 10
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 6.4), sharex=True, sharey=True)
    curves_nn = {f: [] for f, _ in PD_FEATURES}
    for net in ens.members:
        gnp = np_groups(net, train)
        fn = X.nn_predict_fn(net)
        for f, g in PD_FEATURES:
            ci_ = F.GROUP_COLS[g].index(f)
            c = X.partial_dependence(fn, gnp, f, ci_, g, grid)
            curves_nn[f].append(c - c[mid])
    gx = {g: train.groups[g].copy() for g in X.G_ORDER}
    fx = xg.log_rate_fn()
    for ax, (f, g), lab in zip(axes.ravel(), PD_FEATURES, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)"]):
        arr = np.array(curves_nn[f])
        ax.fill_between(grid, arr.min(0), arr.max(0), color=P.PALETTE["blue"], alpha=0.25, lw=0)
        ax.plot(grid, arr.mean(0), color=P.PALETTE["blue"], lw=1.8)
        c = X.partial_dependence(lambda mix: fx(np.hstack([mix[k] for k in X.G_ORDER])), gx, f, F.GROUP_COLS[g].index(f), g, grid)
        ax.plot(grid, c - c[mid], color=P.PALETTE["age"], lw=1.2, ls="--")
        ax.axhline(0, color="black", lw=0.6)
        P.panel_label(ax, lab)
    for ax in axes[-1]:
        ax.set_xlabel("Standardised feature value (z)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in log incidence")
    fig.subplots_adjust(wspace=0.08, hspace=0.28)
    P.save_fig(fig, "Fig16_partial_dependence_standardised")

    # Figure 17: group importance with retrain uncertainty
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    yy = np.arange(len(names))
    ax.barh(yy - 0.18, imp_nn.mean(0), 0.34, xerr=1.96 * imp_nn.std(0, ddof=1), color=P.PALETTE["blue"], label="SAGE-F", error_kw=dict(lw=0.8, capsize=2))
    ax.barh(yy + 0.18, imp_x.mean(0), 0.34, xerr=1.96 * imp_x.std(0, ddof=1), color=P.PALETTE["grey"], label="XGBoost", error_kw=dict(lw=0.8, capsize=2))
    ax.set_yticks(yy); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel("Mean absolute contribution to log incidence (log points)")
    ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
    P.save_fig(fig, "Fig17_group_importance")

    # Figure 18: elasticity versus Dahl and Knepper (2023)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    order_m = list(el)
    est = t19.set_index("Model").loc[order_m]
    ax.axvspan(1.6, 3.3, color=P.PALETTE["gold"], alpha=0.35, lw=0)
    ax.errorbar(est["Semi-elasticity (% per pp)"], range(len(order_m)), xerr=[est["Semi-elasticity (% per pp)"] - est["Lower"], est["Upper"] - est["Semi-elasticity (% per pp)"]],
                fmt="o", color=P.PALETTE["blue"], ms=5, lw=1.1, capsize=2)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(range(len(order_m))); ax.set_yticklabels(order_m); ax.invert_yaxis()
    ax.set_xlabel("Change in age charges per one percentage point of unemployment (%)")
    ax.grid(axis="y", visible=False)
    P.save_fig(fig, "Fig18_unemployment_semi_elasticity")

    U.update_key_results({
        "efficiency_error_nn": eff_err_nn, "efficiency_error_xgb": eff_err_x,
        "group_importance_nn": dict(zip(names, imp_nn.mean(0).tolist())), "group_share_nn": dict(zip(names, (imp_nn.mean(0) / imp_nn.mean(0).sum() * 100).tolist())),
        "group_importance_xgb": dict(zip(names, imp_x.mean(0).tolist())), "group_share_xgb": dict(zip(names, (imp_x.mean(0) / imp_x.mean(0).sum() * 100).tolist())),
        "stability_nn": stab["SAGE-F"][0], "stability_xgb": stab["XGBoost (Poisson)"][0], "cosine_nn": stab["SAGE-F"][1], "cosine_xgb": stab["XGBoost (Poisson)"][1],
        "faith_nn": faith_nn, "faith_xgb": faith_x, "topdel_nn": float(top_nn), "topdel_xgb": float(top_x), "treeshap_corr": float(np.mean(tree_corr)),
        "elasticity": {r["Model"]: [float(r["Semi-elasticity (% per pp)"]), float(r["Lower"]), float(r["Upper"])] for _, r in t19.iterrows()},
        "residual_top_states": st_oof["lr"].sort_values(ascending=False).head(6).round(3).to_dict(),
        "residual_bottom_states": st_oof["lr"].sort_values().head(6).round(3).to_dict(),
        "spatial_phi_top_states": st_phi["spatial"].sort_values(ascending=False).head(6).round(3).to_dict(),
    })
    log.info("step 5 finished in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
