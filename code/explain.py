"""SAGE-X: exact group-level Shapley attributions, stability, faithfulness, partial dependence, elasticities.

All attributions are computed on the log incidence rate (log cases per 100,000 residents), so a group
contribution of 0.10 means a +10.5 percent multiplicative effect on the incidence rate (Eq. 11 and 12).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

import sage_f as S
from features import AGE, GROUP_COLS

G_ORDER = ["dem", "lab", "firm", "time", "spatial"]
KEYS = {"dem": ["dem"], "lab": ["lab"], "firm": ["firm"], "time": ["time"], "spatial": ["spatial", "u"]}


def _weights(G: int) -> dict[int, float]:
    return {s: math.factorial(s) * math.factorial(G - s - 1) / math.factorial(G) for s in range(G)}


def exact_group_shapley(predict, inst: dict[str, np.ndarray], bg: dict[str, np.ndarray], keys=KEYS,
                        groups=G_ORDER):
    """Interventional Shapley values over feature groups with 2^G coalitions.

    predict(dict of arrays with N*B rows) -> array (N*B,). Returns phi (N, G), the coalition values v
    (2^G, N) and the coalition masks.
    """
    G = len(groups)
    first = keys[groups[0]][0]
    N, B = len(inst[first]), len(bg[first])
    masks = np.array(list(itertools.product([0, 1], repeat=G)), dtype=bool)
    inst_rep = {k: np.repeat(a, B, axis=0) for k, a in inst.items()}
    bg_til = {k: np.tile(a, (N, 1)) for k, a in bg.items()}
    v = np.zeros((len(masks), N))
    for mi, m in enumerate(masks):
        mix = {}
        for gi, g in enumerate(groups):
            for k in keys[g]:
                mix[k] = inst_rep[k] if m[gi] else bg_til[k]
        v[mi] = predict(mix).reshape(N, B).mean(axis=1)
    w = _weights(G)
    index = {tuple(m.astype(int)): i for i, m in enumerate(masks)}
    phi = np.zeros((N, G))
    for gi in range(G):
        for m in masks:
            if m[gi]:
                continue
            m2 = m.copy()
            m2[gi] = True
            phi[:, gi] += w[int(m.sum())] * (v[index[tuple(m2.astype(int))]] - v[index[tuple(m.astype(int))]])
    return phi, v, masks


def deletion_effects(v: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Effect of removing one group from the full model: v(all) - v(all minus g), shape (N, G)."""
    G = masks.shape[1]
    index = {tuple(m.astype(int)): i for i, m in enumerate(masks)}
    full = index[tuple([1] * G)]
    out = np.zeros((v.shape[1], G))
    for g in range(G):
        m = [1] * G
        m[g] = 0
        out[:, g] = v[full] - v[index[tuple(m)]]
    return out


def nn_instances(ens: S.Ensemble, data, u_mode: str = "own"):
    """Group inputs (numpy) of a FilingData object, including the additive state effect u per member."""
    X, _, _, sidx = S._tensors(data)
    return X, sidx


def nn_shapley(ens: S.Ensemble, data, bg_data, base: int = AGE, u_mode: str = "own", n_bg: int = 40, seed: int = 0):
    """Group Shapley values for every ensemble member; arrays (M, N, G). Background rows use their own u."""
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(bg_data.n, size=min(n_bg, bg_data.n), replace=False)
    out_phi, out_v, masks = [], [], None
    Xi, si = S._tensors(data)[0], S._tensors(data)[3]
    Xb, sb = S._tensors(bg_data)[0], S._tensors(bg_data)[3]
    for net in ens.members:
        gi = net.groups_for(Xi, si, u_mode)
        gb = net.groups_for(Xb, sb, "own")
        inst = {k: gi[k].detach().numpy() for k in gi}
        bg = {k: gb[k].detach().numpy()[bg_idx] for k in gb}

        def predict(mix, net=net):
            with torch.no_grad():
                t = {k: torch.tensor(a, dtype=torch.float32) for k, a in mix.items()}
                return net.forward_groups(t)[:, base].numpy()

        phi, v, masks = exact_group_shapley(predict, inst, bg)
        out_phi.append(phi)
        out_v.append(v)
    return np.stack(out_phi), np.stack(out_v), masks


def xgb_shapley(model, data, bg_data, n_bg: int = 40, seed: int = 0):
    """Same estimator applied to the tree ensemble: groups map to blocks of columns of the flat matrix."""
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(bg_data.n, size=min(n_bg, bg_data.n), replace=False)
    inst = {g: data.groups[g] for g in G_ORDER}
    bg = {g: bg_data.groups[g][bg_idx] for g in G_ORDER}
    fn = model.log_rate_fn()

    def predict(mix):
        return fn(np.hstack([mix[g] for g in G_ORDER]))

    return exact_group_shapley(predict, inst, bg, keys={g: [g] for g in G_ORDER})


def tree_shap_by_group(model, data) -> np.ndarray:
    """Path-dependent TreeSHAP from xgboost aggregated to groups (consistency check for xgb_shapley)."""
    import xgboost as xgb
    contrib = model.booster.predict(xgb.DMatrix(data.flat(), base_margin=np.zeros(data.n)), pred_contribs=True)
    cols, out, start = data.names, [], 0
    for g in G_ORDER:
        d = len(cols[g])
        out.append(contrib[:, start:start + d].sum(axis=1))
        start += d
    return np.stack(out, axis=1)


def global_importance(phi: np.ndarray) -> np.ndarray:
    """Mean absolute contribution per group, shape (G,) (for ensembles pass phi.mean over members first)."""
    return np.abs(phi).mean(axis=0)


def rank_stability(importances: list[np.ndarray]) -> dict[str, float]:
    from scipy import stats
    rhos = [stats.spearmanr(a, b)[0] for a, b in itertools.combinations(importances, 2)]
    return {"spearman_mean": float(np.nanmean(rhos)), "spearman_min": float(np.nanmin(rhos))}


def instance_cosine(phis: list[np.ndarray]) -> float:
    """Mean cosine similarity of per-instance attribution vectors between pairs of retrained models."""
    sims = []
    for a, b in itertools.combinations(phis, 2):
        num = (a * b).sum(axis=1)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
        sims.append(np.mean(num / den))
    return float(np.mean(sims))


def partial_dependence(fn, groups: dict[str, np.ndarray], feature: str, col_index: int, group: str,
                       grid: np.ndarray, extra: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Mean predicted log-rate when one standardised feature is set to each grid value (others observed)."""
    out = []
    for z in grid:
        mod = {k: a.copy() for k, a in groups.items()}
        mod[group][:, col_index] = z
        out.append(float(fn(mod).mean()))
    return np.array(out)


def nn_predict_fn(net, base: int = AGE):
    def fn(mix):
        with torch.no_grad():
            t = {k: torch.tensor(a, dtype=torch.float32) for k, a in mix.items()}
            return net.forward_groups(t)[:, base].numpy()
    return fn


def semi_elasticity(fn, groups: dict[str, np.ndarray], group: str, col_index: int, delta_z: float) -> float:
    """Average percent change in incidence when one feature rises by delta_z standardised units."""
    base = fn(groups)
    mod = {k: a.copy() for k, a in groups.items()}
    mod[group][:, col_index] = mod[group][:, col_index] + delta_z
    return float(np.mean(np.exp(fn(mod) - base)) - 1.0)
