"""Step 4: spatial cross-validation of SAGE-F and the benchmark models in two scenarios.

Scenario A  unseen states: the whole history of each held-out state is withheld.
Scenario B  few-shot states: the held-out states reveal FY2010 to FY2013 and are evaluated on FY2014 to FY2022.
Jobs are cached, so the script can be re-run until it reports that every job is complete.
"""
from __future__ import annotations

import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import baselines as B
import config
import evaluation as E
import features as F
import plotting as P
import sage_f as S
import spatial as sp
import tables as T
import utils_io as U

log = U.get_logger("step04")
SCENARIOS = {"A": None, "B": 2013}
N_REPEATS, N_FOLDS = 2, 5
MAIN = ["Year-rate benchmark", "Poisson GLM", "NB spatial-lag GLM", "NB GLM + ridge state effects", "GWR-type Poisson",
        "XGBoost (Poisson)", "NB-MLP (plain)", "SAGE-F", "SAGE-F + XGBoost", "SAGE-F + state-effect GLM"]
ABLATIONS = {"SAGE-F w/o spatial prior": dict(use_spatial_prior=False), "SAGE-F w/o Laplacian smoothing": dict(lam_lap=0.0), "SAGE-F w/o multi-task": dict(multitask=False),
             "SAGE-F w/o group encoders": dict(grouped=False), "SAGE-F single member": dict(n_members=1),
             "SAGE-F w/o imputation dropout": dict(impute_drop=0.0)}


def _interval(y, samples):
    m = E.interval_metrics(y, samples, 0.90)
    return {"coverage90": m["coverage_90"], "is90": m["interval_score_90"], "width90": m["width_90"]}


def run_job(panel, order, nb, reg, edges, scen, rep, fold, folds, with_ablation):
    reveal = SCENARIOS[scen]
    test_states = folds[fold]
    train_states = [s for s in order if s not in test_states]
    train, test, _ = F.prepare_split(panel, order, nb, train_states, test_states, reveal_until=reveal)
    y, e = test.y[:, AGE_I], np.exp(test.log_exp[:, AGE_I]) * 1e5
    u_mode = "imputed" if scen == "A" else "own"
    meta = test.meta[["state", "year"]].copy()
    res: dict[str, dict] = {}

    def rec(name, mu, alpha=None, samples=None, secs=0.0, extra=None):
        if samples is None:
            samples = E.nb_samples(mu, alpha, 300, seed=fold)
        d = {"pred": meta.assign(y=y, e=e, mu=mu), "secs": secs, "alpha": alpha}
        d.update(_interval(y, samples))
        d.update(extra or {})
        res[name] = d

    t = time.time(); m = B.YearRate().fit(train); p = m.predict(test); rec("Year-rate benchmark", p["mu"], None, secs=time.time() - t)
    t = time.time(); m = B.GLM(False, False).fit(train); p = m.predict(test); rec("Poisson GLM", p["mu"], None, secs=time.time() - t)
    t = time.time(); m = B.GLM(True, True).fit(train); p = m.predict(test); rec("NB spatial-lag GLM", p["mu"], p["alpha"], secs=time.time() - t)
    t = time.time(); m = B.GWRPoisson().fit(train); p = m.predict(test); rec("GWR-type Poisson", p["mu"], None, secs=time.time() - t)
    t = time.time(); xg = B.XGBPoisson(seed=rep).fit(train); px = xg.predict(test)
    rec("XGBoost (Poisson)", px["mu"], px["alpha"], secs=time.time() - t, extra={"n_trials": xg.n_trials, "n_rounds": xg.n_rounds})
    base = S.SAGEConfig()
    seed = (config.SEED % 1000) + rep * 10 + fold

    def nn_model(name, cfg):
        t = time.time()
        ens = S.fit_ensemble(train, order, nb, reg, edges, cfg, seed=seed)
        p = ens.predict(test, u_mode)
        samples = ens.sample_counts(test, S.AGE, 60, seed=fold, u_mode=u_mode)
        rec(name, p["mu"][:, S.AGE], float(p["alpha"][:, S.AGE].mean()), samples=samples, secs=time.time() - t)
        return p["mu"][:, S.AGE], samples

    nn_model("NB-MLP (plain)", S.variant(base, grouped=False, use_spatial_prior=False, multitask=False, n_members=1,
                                          impute_drop=0.0, skip=False))
    mu_s, smp_s = nn_model("SAGE-F", base)
    rng = np.random.default_rng(fold)
    smp_x = E.nb_samples(px["mu"], px["alpha"], smp_s.shape[0], seed=fold)
    pick = rng.random(smp_s.shape) < 0.5
    rec("SAGE-F + XGBoost", 0.5 * mu_s + 0.5 * px["mu"], None, samples=np.where(pick, smp_s, smp_x), secs=0.0)
    t = time.time(); gm = B.RidgeStateNB(seed=rep).fit(train); pg = gm.predict(test)
    rec("NB GLM + ridge state effects", pg["mu"], pg["alpha"], secs=time.time() - t)
    smp_g = E.nb_samples(pg["mu"], pg["alpha"], smp_s.shape[0], seed=fold + 7)
    rec("SAGE-F + state-effect GLM", 0.5 * mu_s + 0.5 * pg["mu"], None, samples=np.where(rng.random(smp_s.shape) < 0.5, smp_s, smp_g), secs=0.0)
    if with_ablation:
        for name, kw in ABLATIONS.items():
            if name == "SAGE-F w/o Laplacian smoothing":
                continue
            nn_model(name, S.variant(base, **kw))
    if with_ablation:
        nn_model("SAGE-F w/o Laplacian smoothing", S.variant(base, lam_lap=0.0))
    return res


def collect(scen):
    rows = {}
    for rep in range(N_REPEATS):
        for fold in range(N_FOLDS):
            fp = U.cache_path(f"cv_{scen}_{rep}_{fold}.pkl")
            if not fp.exists():
                continue
            for name, d in pickle.load(open(fp, "rb")).items():
                rows.setdefault(name, []).append(d["pred"].assign(rep=rep, fold=fold, coverage90=d["coverage90"],
                                                                  is90=d["is90"], width90=d["width90"], secs=d["secs"]))
    return {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}


def _r2(y, mu, e):
    o, p = np.log((y + 0.5) / e * 1e5), np.log((mu + 0.5) / e * 1e5)
    return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def _dev(y, mu):
    return E.poisson_deviance(y, mu).mean()


def _slope(y, mu, e):
    return np.polyfit(np.log((mu + 0.5) / e * 1e5), np.log((y + 0.5) / e * 1e5), 1)[0]


def _align(data, names):
    ref = data["SAGE-F"][["rep", "state", "year", "y", "e"]].sort_values(["rep", "state", "year"]).reset_index(drop=True)
    cols = {}
    for m in names:
        if m in data:
            cols[m] = ref.merge(data[m][["rep", "state", "year", "mu"]], on=["rep", "state", "year"], how="left")["mu"].to_numpy()
    return ref, cols


def _evaluate(names, ref, mu, data, mask, n_boot=300):
    y, e, st = ref["y"].to_numpy(), ref["e"].to_numpy(), ref["state"].to_numpy()
    idx_all = np.where(mask)[0]
    states = np.unique(st[idx_all])
    by_state = {s: idx_all[st[idx_all] == s] for s in states}
    rng = np.random.default_rng(config.SEED)
    draws = [np.concatenate([by_state[s] for s in rng.choice(states, len(states))]) for _ in range(n_boot)]
    rows, boot = [], {}
    for m in names:
        if m not in mu:
            continue
        ok = ~np.isnan(mu[m])
        use = idx_all[ok[idx_all]]
        if len(use) == 0:
            continue
        pm = E.point_metrics(y[use], mu[m][use], e[use], st[use])
        dr = [d[ok[d]] for d in draws]
        r2 = np.array([_r2(y[i], mu[m][i], e[i]) for i in dr])
        dv = np.array([_dev(y[i], mu[m][i]) for i in dr])
        sl = np.array([_slope(y[i], mu[m][i], e[i]) for i in dr])
        dm = data[m]
        dm = dm[dm["rep"].isin(np.unique(ref["rep"].to_numpy()[use]))]
        boot[m] = dict(r2=r2, dev=dv, slope=sl)
        rows.append({"Model": m, "R2 (log rate)": pm["r2_log_rate"], "R2 CI": f"[{np.percentile(r2, 2.5):.3f}, {np.percentile(r2, 97.5):.3f}]",
                     "Poisson deviance": pm["poisson_deviance"], "Deviance CI": f"[{np.percentile(dv, 2.5):.1f}, {np.percentile(dv, 97.5):.1f}]",
                     "MAE per 100k": pm["mae_rate_per100k"], "Spearman (states)": pm["spearman_states"],
                     "Calibration slope": pm["calib_slope"], "Slope CI": f"[{np.percentile(sl, 2.5):.2f}, {np.percentile(sl, 97.5):.2f}]",
                     "90% coverage": dm["coverage90"].mean(), "Interval score": dm["is90"].mean(), "Seconds per fit": dm["secs"].mean()})
    return pd.DataFrame(rows), boot


def report():
    P.setup_style()
    summary, key = {}, {}
    for scen, label in [("A", "Unseen states"), ("B", "Few-shot states")]:
        data = collect(scen)
        names_all = [m for m in list(MAIN) + list(ABLATIONS) if m in data]
        ref, mu = _align(data, names_all)
        tab, boot = _evaluate([m for m in MAIN if m in mu], ref, mu, data, np.ones(len(ref), bool))
        tab0, boot0 = _evaluate(["SAGE-F"] + [a for a in ABLATIONS if a in mu], ref, mu, data, (ref["rep"] == 0).to_numpy())
        lab = label.replace(" ", "_").lower()
        T.save_table(tab, f"Table_{'12' if scen == 'A' else '13'}_filing_cv_{lab}", f"Out-of-sample performance of age filing models: {label}", digits=3)
        diff = []
        for m in boot:
            if m == "SAGE-F":
                continue
            dr = boot["SAGE-F"]["r2"] - boot[m]["r2"]
            dd = boot[m]["dev"] - boot["SAGE-F"]["dev"]
            diff.append({"Comparator": m, "R2 gain of SAGE-F": float(np.mean(dr)), "R2 gain CI": f"[{np.percentile(dr, 2.5):.3f}, {np.percentile(dr, 97.5):.3f}]",
                         "Deviance reduction": float(np.mean(dd)), "Deviance CI": f"[{np.percentile(dd, 2.5):.1f}, {np.percentile(dd, 97.5):.1f}]"})
        T.save_table(pd.DataFrame(diff), f"Table_{'14' if scen == 'A' else '15'}_paired_differences_{lab}", f"Paired cluster-bootstrap differences with SAGE-F: {label}", digits=3)
        summary[scen] = dict(tab=tab, boot=boot, tab0=tab0, boot0=boot0, mu=mu, ref=ref, diff=pd.DataFrame(diff))
        key[f"cv_{scen}"] = {r["Model"]: dict(r2=float(r["R2 (log rate)"]), dev=float(r["Poisson deviance"]), slope=float(r["Calibration slope"]),
                                              cov90=float(r["90% coverage"]), spearman=float(r["Spearman (states)"]), secs=float(r["Seconds per fit"]),
                                              is90=float(r["Interval score"]))
                             for _, r in tab.iterrows()}
        key[f"cv0_{scen}"] = {r["Model"]: dict(r2=float(r["R2 (log rate)"]), dev=float(r["Poisson deviance"])) for _, r in tab0.iterrows()}
        key[f"paired_{scen}"] = pd.DataFrame(diff).set_index("Comparator").to_dict(orient="index")
    U.update_key_results(key)

    show = ["NB spatial-lag GLM", "GWR-type Poisson", "XGBoost (Poisson)", "NB-MLP (plain)", "SAGE-F", "SAGE-F + XGBoost", "SAGE-F + state-effect GLM"]
    for scen, fname in [("A", "Fig09_calibration_unseen_states"), ("B", "Fig10_calibration_few_shot_states")]:
        s = summary[scen]
        y, e = s["ref"]["y"].to_numpy(), s["ref"]["e"].to_numpy()
        fig, axes = plt.subplots(3, 2, figsize=(6.0, 8.2), sharex=True, sharey=True)
        for ax, m, lab in zip(axes.ravel(), show, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]):
            obs, prd = y / e * 1e5, s["mu"][m] / e * 1e5
            ax.scatter(prd, obs, s=7, alpha=0.35, color=P.PALETTE["blue"], edgecolor="none")
            q = pd.qcut(np.log(prd), 10, duplicates="drop")
            g = pd.DataFrame({"p": prd, "o": obs, "q": q}).groupby("q", observed=True).mean()
            ax.plot(g["p"], g["o"], "o-", color=P.PALETTE["age"], ms=3.5, lw=1.2)
            ax.plot([0.2, 150], [0.2, 150], color="black", lw=0.8, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.3, 120); ax.set_ylim(0.3, 120)
            P.panel_label(ax, lab)
        for ax in axes[-1]:
            ax.set_xlabel("Predicted charges per 100,000 aged 40+")
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed charges per 100,000")
        fig.subplots_adjust(wspace=0.08, hspace=0.22)
        P.save_fig(fig, fname)

    names = [m for m in MAIN if m != "Year-rate benchmark" and m in summary["A"]["boot"]]
    yy = np.arange(len(names))
    for metric, xlabel, fname in [("r2", "Out-of-sample R$^2$ on the log incidence rate", "Fig11_out_of_sample_r2_forest"),
                                  ("slope", "Calibration slope of observed on predicted log rate", "Fig12_calibration_slope_amplification")]:
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        col_name = "R2 (log rate)" if metric == "r2" else "Calibration slope"
        for off, scen, col, lab in [(-0.16, "A", P.PALETTE["blue"], "Unseen states"), (0.16, "B", P.PALETTE["age"], "Few-shot states")]:
            tab = summary[scen]["tab"].set_index("Model")
            est = np.array([tab.loc[m, col_name] for m in names])
            lo = np.array([np.percentile(summary[scen]["boot"][m][metric], 2.5) for m in names])
            hi = np.array([np.percentile(summary[scen]["boot"][m][metric], 97.5) for m in names])
            ax.errorbar(est, yy + off, xerr=[np.maximum(est - lo, 0), np.maximum(hi - est, 0)], fmt="o", color=col, ms=4.5, lw=1, capsize=2, label=lab)
        if metric == "slope":
            ax.axvline(1.0, color="black", lw=0.8, ls=":")
        ax.set_yticks(yy); ax.set_yticklabels(names); ax.invert_yaxis()
        ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False); ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=7)
        P.save_fig(fig, fname)

    abl = []
    for scen in ["A", "B"]:
        tab = summary[scen]["tab0"].set_index("Model")
        for m in tab.index:
            abl.append({"Scenario": SCEN_LABEL[scen], "Variant": m, "R2 (log rate)": tab.loc[m, "R2 (log rate)"], "Poisson deviance": tab.loc[m, "Poisson deviance"],
                        "Calibration slope": tab.loc[m, "Calibration slope"], "90% coverage": tab.loc[m, "90% coverage"], "Interval score": tab.loc[m, "Interval score"]})
    T.save_table(pd.DataFrame(abl), "Table_16_ablation_study", "Ablation of SAGE-F components (first repeat)", digits=3)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharex=True, sharey=True)
    for ax, scen, lab in zip(axes, ["A", "B"], ["(a)", "(b)"]):
        tab = summary[scen]["tab0"].set_index("Model")
        vars_ = [a for a in ABLATIONS if a in tab.index]
        d = [tab.loc[a, "R2 (log rate)"] - tab.loc["SAGE-F", "R2 (log rate)"] for a in vars_]
        ax.barh(vars_, d, color=[P.PALETTE["age"] if v < 0 else P.PALETTE["teal"] for v in d])
        ax.axvline(0, color="black", lw=0.8)
        ax.grid(axis="y", visible=False); P.panel_label(ax, lab)
        ax.set_xlabel("Change in R$^2$ relative to full SAGE-F")
    axes[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.08)
    P.save_fig(fig, "Fig13_ablation_effects")
    log.info("report written")


AGE_I = 0
SCEN_LABEL = {"A": "Unseen states", "B": "Few-shot states"}


def main(budget_seconds: float = 230.0) -> None:
    config.ensure_dirs()
    panel = F.build_panel()
    gdf = sp.load_states()
    order = gdf["state"].tolist()
    nb = sp.build_adjacency(gdf)
    reg = dict(zip(gdf["state"], gdf["region"]))
    edges = sp.edge_list(nb, order)
    bud = U.Budget(budget_seconds)
    todo = 0
    for scen in SCENARIOS:
        for rep in range(N_REPEATS):
            folds = F.make_folds(order, reg, N_FOLDS, config.SEED + rep)
            for fold in range(N_FOLDS):
                fp = U.cache_path(f"cv_{scen}_{rep}_{fold}.pkl")
                fp.parent.mkdir(parents=True, exist_ok=True)
                if fp.exists() and "SAGE-F + state-effect GLM" in pickle.load(open(fp, "rb")):
                    continue
                if bud.exhausted():
                    todo += 1
                    continue
                t = time.time()
                res = run_job(panel, order, nb, reg, edges, scen, rep, fold, folds, with_ablation=(rep == 0))
                pickle.dump(res, open(fp, "wb"))
                log.info("scenario %s repeat %d fold %d done in %.0f s", scen, rep, fold, time.time() - t)
    if todo:
        log.info("%d jobs remain: run this script again", todo)
        return
    report()


if __name__ == "__main__":
    main()
