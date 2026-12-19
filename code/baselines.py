"""Benchmark models for the filing task: trivial, statistical (global and local) and tree-ensemble baselines."""
from __future__ import annotations

import time
import warnings

import numpy as np
import statsmodels.api as sm
import xgboost as xgb

from features import AGE, FilingData

LAGS = ("nbr_lag_age", "nbr_lag_other")
GWR_FEATURES = ("unemp_rate", "share_55plus_of_40plus", "share_65plus", "avg_firm_size", "year_c",
                "nbr_lag_age", "nbr_lag_other")


def _design(data: FilingData, drop=()):
    names = data.flat_names()
    keep = [i for i, n in enumerate(names) if n not in drop]
    return data.flat()[:, keep], [names[i] for i in keep]


class YearRate:
    """National age-charge rate of the training states in each fiscal year (no covariates)."""
    name = "Year-rate benchmark"

    def fit(self, data: FilingData):
        df = data.meta.assign(y=data.y[:, AGE], e=np.exp(data.log_exp[:, AGE]))
        g = df.groupby("year")[["y", "e"]].sum()
        self.rate = (g["y"] / g["e"]).to_dict()
        return self

    def predict(self, data: FilingData):
        r = data.meta["year"].map(self.rate).to_numpy()
        return {"mu": r * np.exp(data.log_exp[:, AGE]), "alpha": None}


class GLM:
    """Poisson or negative-binomial GLM with an exposure offset; optional neighbour-lag (SLM-type) terms."""

    def __init__(self, nb: bool = False, use_lags: bool = False, name: str = "GLM"):
        self.nb, self.use_lags, self.name = nb, use_lags, name

    def fit(self, data: FilingData):
        drop = () if self.use_lags else LAGS
        X, self.cols = _design(data, drop)
        Xc = sm.add_constant(X, has_constant="add")
        y, off = data.y[:, AGE].astype(float), data.log_exp[:, AGE].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.GLM(y, Xc, family=sm.families.Poisson(), offset=off).fit(maxiter=300)
            self.alpha = None
            if self.nb:
                mu = fit.mu
                self.alpha = float(max(1e-3, np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)))
                fit = sm.GLM(y, Xc, family=sm.families.NegativeBinomial(alpha=self.alpha), offset=off).fit(maxiter=300)
        self.params = np.asarray(fit.params)
        return self

    def predict(self, data: FilingData):
        drop = () if self.use_lags else LAGS
        X, _ = _design(data, drop)
        eta = sm.add_constant(X, has_constant="add") @ self.params + data.log_exp[:, AGE]
        return {"mu": np.exp(np.clip(eta, -12, 14)), "alpha": self.alpha}


def _haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


class GWRPoisson:
    """Local (geographically weighted) Poisson regression with adaptive Gaussian kernels."""
    name = "GWR-type Poisson"

    def __init__(self, k_nn: int = 12):
        self.k_nn = k_nn

    def fit(self, data: FilingData):
        names = data.flat_names()
        self.cols = [names.index(f) for f in GWR_FEATURES]
        self.X = data.flat()[:, self.cols]
        self.y, self.off = data.y[:, AGE].astype(float), data.log_exp[:, AGE].astype(float)
        self.meta = data.meta[["state", "lat", "lon"]].copy()
        self.global_fit = GLM(nb=False, use_lags=True).fit(data)
        return self

    def predict(self, data: FilingData):
        names = data.flat_names()
        Xt = data.flat()[:, [names.index(f) for f in GWR_FEATURES]]
        mu = np.zeros(data.n)
        tr_states = self.meta.drop_duplicates("state").set_index("state")
        for s in data.meta["state"].unique():
            rows = np.where(data.meta["state"].to_numpy() == s)[0]
            lat, lon = data.meta.loc[rows[0], ["lat", "lon"]]
            d = _haversine(lat, lon, tr_states["lat"].to_numpy(), tr_states["lon"].to_numpy())
            h = np.sort(d[np.isfinite(d)])[min(self.k_nn, len(d) - 1) - 1]
            w_state = np.exp(-0.5 * (np.where(np.isfinite(d), d, 1e9) / h) ** 2)
            w = self.meta["state"].map(dict(zip(tr_states.index, w_state))).to_numpy()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = sm.GLM(self.y, sm.add_constant(self.X, has_constant="add"), family=sm.families.Poisson(),
                                 offset=self.off, freq_weights=w).fit(maxiter=200)
                beta = np.asarray(fit.params)
                eta = sm.add_constant(Xt[rows], has_constant="add") @ beta + data.log_exp[rows, AGE]
                mu[rows] = np.exp(np.clip(eta, -12, 14))
            except Exception:
                mu[rows] = self.global_fit.predict(data.subset(np.isin(np.arange(data.n), rows)))["mu"]
        return {"mu": mu, "alpha": None}


class XGBPoisson:
    """Gradient-boosted trees with a Poisson objective and exposure as base margin (tuned by inner spatial CV)."""
    name = "XGBoost (Poisson)"

    def __init__(self, seed: int = 0, depths=(2, 3, 4), etas=(0.03, 0.08)):
        self.seed, self.depths, self.etas = seed, depths, etas

    def fit(self, data: FilingData):
        X, y, off = data.flat(), data.y[:, AGE].astype(float), data.log_exp[:, AGE].astype(float)
        states = data.meta["state"].to_numpy()
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(np.unique(states))
        folds = []
        for i in range(3):
            te_s = set(perm[i::3])
            m = np.isin(states, list(te_s))
            folds.append((np.where(~m)[0], np.where(m)[0]))
        dtr = xgb.DMatrix(X, label=y, base_margin=off)
        t0, best = time.time(), None
        for depth in self.depths:
            for eta in self.etas:
                p = dict(objective="count:poisson", eta=eta, max_depth=depth, min_child_weight=2, subsample=0.8,
                         colsample_bytree=0.8, reg_lambda=2.0, nthread=1, seed=self.seed, eval_metric="poisson-nloglik")
                res = xgb.cv(p, dtr, num_boost_round=600, folds=folds, early_stopping_rounds=40,
                             seed=self.seed, verbose_eval=False)
                col = "test-poisson-nloglik-mean"
                score, n_round = float(res[col].min()), int(res[col].idxmin()) + 1
                if best is None or score < best[0]:
                    best = (score, p, n_round)
        self.params, self.n_rounds = best[1], best[2]
        self.booster = xgb.train(self.params, dtr, num_boost_round=self.n_rounds)
        oof = np.zeros(len(y))
        for tr, te in folds:
            b = xgb.train(self.params, xgb.DMatrix(X[tr], label=y[tr], base_margin=off[tr]), num_boost_round=self.n_rounds)
            oof[te] = b.predict(xgb.DMatrix(X[te], base_margin=off[te]))
        self.alpha = float(max(1e-3, np.sum((y - oof) ** 2 - oof) / np.sum(oof ** 2)))
        self.tune_seconds = time.time() - t0
        self.n_trials = len(self.depths) * len(self.etas)
        return self

    def predict(self, data: FilingData):
        d = xgb.DMatrix(data.flat(), base_margin=data.log_exp[:, AGE].astype(float))
        return {"mu": self.booster.predict(d), "alpha": self.alpha}

    def log_rate_fn(self):
        """Function of the flat feature matrix returning log incidence per 100k (no offset)."""
        return lambda X: self.booster.predict(xgb.DMatrix(X, base_margin=np.zeros(len(X))), output_margin=True)


class Blend:
    """Arithmetic average of two predictors' means (the ensemble idea of Shwartz-Ziv and Armon, 2022)."""

    def __init__(self, a, b, w: float = 0.5, name: str = "Blend"):
        self.a, self.b, self.w, self.name = a, b, w, name

    def predict(self, data_a, data_b=None):
        pa, pb = self.a.predict(data_a), self.b.predict(data_b if data_b is not None else data_a)
        return {"mu": self.w * pa["mu"] + (1 - self.w) * pb["mu"], "alpha": None}


class RidgeStateNB:
    """Negative-binomial GLM with ridge-penalised state intercepts (a random-intercept GLMM analogue).

    The penalty is chosen by three-fold row cross-validation among a small grid. States without
    training rows receive a zero effect, so the model reduces to a spatial-lag NB GLM for unseen states.
    """
    name = "NB GLM + ridge state effects"

    def __init__(self, lambdas=(0.02, 0.2, 2.0), seed: int = 0):
        self.lambdas, self.seed = lambdas, seed

    @staticmethod
    def _fit(Xt, y, off, sid, n_states, lam, alpha, iters=60):
        import torch
        from sage_f import nb_nll
        b0 = torch.tensor(float(np.log(max(y.mean() / np.exp(off).mean(), 1e-3))), requires_grad=True)
        beta = torch.zeros(Xt.shape[1], requires_grad=True)
        gam = torch.zeros(n_states, requires_grad=True)
        la = torch.tensor(float(np.log(alpha)))
        opt = torch.optim.LBFGS([b0, beta, gam], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            eta = off + b0 + Xt @ beta + gam[sid]
            loss = nb_nll(y, eta, la).mean() + lam * (gam ** 2).mean() + 1e-3 * (beta ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return b0.detach(), beta.detach(), gam.detach()

    def fit(self, data: FilingData):
        import torch
        from sage_f import nb_nll
        X = torch.tensor(data.flat(), dtype=torch.float32)
        y = torch.tensor(data.y[:, AGE], dtype=torch.float32)
        off = torch.tensor(data.log_exp[:, AGE], dtype=torch.float32)
        states = sorted(set(data.meta["state"]))
        self.sid_map = {s: i for i, s in enumerate(states)}
        sid = torch.tensor(data.meta["state"].map(self.sid_map).to_numpy(), dtype=torch.long)
        rng = np.random.default_rng(self.seed)
        fold = torch.tensor(rng.integers(0, 3, size=len(y)))
        alpha, best = 0.2, None
        for lam in self.lambdas:
            scores = []
            for k in range(3):
                tr, te = fold != k, fold == k
                b0, beta, gam = self._fit(X[tr], y[tr], off[tr], sid[tr], len(states), lam, alpha, iters=40)
                eta = off[te] + b0 + X[te] @ beta + gam[sid[te]]
                scores.append(float(nb_nll(y[te], eta, torch.tensor(float(np.log(alpha)))).mean()))
            if best is None or np.mean(scores) < best[0]:
                best = (np.mean(scores), lam)
        self.lam = best[1]
        for _ in range(2):
            b0, beta, gam = self._fit(X, y, off, sid, len(states), self.lam, alpha)
            mu = torch.exp(off + b0 + X @ beta + gam[sid]).numpy()
            alpha = float(max(1e-3, np.sum((y.numpy() - mu) ** 2 - mu) / np.sum(mu ** 2)))
        self.b0, self.beta, self.gam, self.alpha = float(b0), beta.numpy(), gam.numpy(), alpha
        return self

    def predict(self, data: FilingData):
        g = data.meta["state"].map(self.sid_map)
        gam = np.where(g.isna(), 0.0, self.gam[g.fillna(0).astype(int).to_numpy()])
        eta = data.log_exp[:, AGE] + self.b0 + data.flat() @ self.beta + gam
        return {"mu": np.exp(np.clip(eta, -12, 14)), "alpha": self.alpha}
