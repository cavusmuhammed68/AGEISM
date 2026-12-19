"""Metrics, calibration, interval scores and cluster-bootstrap utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def poisson_deviance(y, mu):
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    term = np.where(y > 0, y * np.log(np.clip(y, 1e-12, None) / mu), 0.0)
    return 2.0 * (term - (y - mu))


def nb_nll_np(y, mu, alpha):
    from scipy.special import gammaln
    r = 1.0 / alpha
    mu = np.clip(mu, 1e-9, None)
    return -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (np.log(r) - np.log(r + mu)) + y * (np.log(mu) - np.log(r + mu)))


def point_metrics(y, mu, exposure, states=None, alpha=None) -> dict[str, float]:
    y, mu, e = np.asarray(y, float), np.asarray(mu, float), np.asarray(exposure, float)
    obs = np.log((y + 0.5) / e * 1e5)
    prd = np.log((mu + 0.5) / e * 1e5)
    out = {
        "poisson_deviance": float(poisson_deviance(y, mu).mean()),
        "r2_log_rate": float(1 - ((obs - prd) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()),
        "rmse_log_rate": float(np.sqrt(((obs - prd) ** 2).mean())),
        "mae_rate_per100k": float(np.abs(y / e - mu / e).mean() * 1e5),
    }
    b = np.polyfit(prd, obs, 1)
    out["calib_slope"], out["calib_intercept"] = float(b[0]), float(b[1])
    if alpha is not None:
        out["nb_nll"] = float(nb_nll_np(y, mu, alpha).mean())
    if states is not None:
        df = pd.DataFrame({"s": states, "o": y / e, "p": mu / e}).groupby("s").mean()
        out["spearman_states"] = float(stats.spearmanr(df["o"], df["p"])[0])
    return out


def interval_metrics(y, samples, level: float = 0.90) -> dict[str, float]:
    """Coverage and interval score (Bracher et al., 2021 form) of central predictive intervals."""
    y = np.asarray(y, float)
    a = 1 - level
    lo = np.quantile(samples, a / 2, axis=0)
    hi = np.quantile(samples, 1 - a / 2, axis=0)
    cover = float(np.mean((y >= lo) & (y <= hi)))
    score = (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
    return {f"coverage_{int(level*100)}": cover, f"interval_score_{int(level*100)}": float(score.mean()),
            f"width_{int(level*100)}": float((hi - lo).mean())}


def nb_samples(mu, alpha, n_draws: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    if alpha is None or alpha <= 1e-6:
        return rng.poisson(np.asarray(mu)[None, :].repeat(n_draws, 0))
    r = 1.0 / alpha
    p = r / (r + np.asarray(mu))
    return rng.negative_binomial(r, p[None, :].repeat(n_draws, 0))


def state_bootstrap(frame: pd.DataFrame, fn, n_boot: int = 400, seed: int = 0) -> np.ndarray:
    """Cluster bootstrap over states; `fn` maps a resampled frame to a scalar."""
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in frame.groupby("state")}
    names = list(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(names, size=len(names), replace=True)
        vals.append(fn(pd.concat([groups[s] for s in pick], ignore_index=True)))
    return np.array(vals)


def ci(values, lo: float = 2.5, hi: float = 97.5):
    return float(np.percentile(values, lo)), float(np.percentile(values, hi))
