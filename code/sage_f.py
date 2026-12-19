"""SAGE-F: Spatially-regularised, Attribution-ready, Group-structured Ensemble network for filing intensity.

One negative-binomial head per charge basis (and one for all charges), five semantic feature
groups with their own encoders, a graph-regularised state embedding, neighbour-imputation dropout and
a deep ensemble. The same class, switched by SAGEConfig, also provides the ablation variants and the
plain NB-MLP baseline used in the benchmark study.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from features import AGE, FilingData

torch.set_num_threads(1)
GROUP_ORDER = ["dem", "lab", "firm", "time", "spatial"]


@dataclass
class SAGEConfig:
    h: int = 10
    H: int = 32
    u_dim: int = 3
    dropout: float = 0.10
    lr: float = 0.03
    lr_u: float = 0.10
    weight_decay: float = 1e-3
    lam_lap: float = 1.0
    lam_u: float = 0.5
    impute_drop: float = 0.30
    max_epochs: int = 600
    eval_every: int = 5
    patience: int = 14
    age_weight: float = 2.0
    n_members: int = 5
    grouped: bool = True
    use_spatial_prior: bool = True
    multitask: bool = True
    seed: int = 0
    skip: bool = True
    l2_skip: float = 0.02
    l2_deep: float = 0.05
    fixed_epochs: int | None = 300


def nb_nll(y: torch.Tensor, log_mu: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the NB2 distribution with mean mu and variance mu + alpha mu^2."""
    log_mu = log_mu.clamp(-12.0, 14.0)
    r = 1.0 / torch.exp(log_alpha).clamp(1e-4, 20.0)
    mu = torch.exp(log_mu)
    ll = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1.0)
          + r * (torch.log(r) - torch.log(r + mu)) + y * (log_mu - torch.log(r + mu)))
    return -ll


def imputation_matrix(order: list[str], neighbors: dict[str, list[str]], regions: dict[str, str],
                      train_states: set[str]) -> np.ndarray:
    """Row-normalised weights over training neighbours; region and global means as fallbacks (Eq. 6)."""
    idx = {s: i for i, s in enumerate(order)}
    W = np.zeros((len(order), len(order)), dtype=np.float32)
    tr = [s for s in order if s in train_states]
    for s in order:
        nb = [n for n in neighbors[s] if n in train_states]
        if not nb:
            nb = [n for n in tr if regions[n] == regions[s] and n != s]
        if not nb:
            nb = [n for n in tr if n != s]
        for n in nb:
            W[idx[s], idx[n]] = 1.0 / len(nb)
    return W


class SAGENet(nn.Module):
    def __init__(self, dims: dict[str, int], n_states: int, n_out: int, cfg: SAGEConfig, bias0: np.ndarray):
        super().__init__()
        self.cfg, self.n_out = cfg, n_out
        self.use_u = cfg.use_spatial_prior
        self.U = nn.Parameter(torch.zeros(n_states, n_out)) if self.use_u else None
        self.rho = nn.Parameter(torch.zeros(n_out)) if self.use_u else None
        self.register_buffer("W_imp", torch.zeros(n_states, n_states))
        in_dims = dict(dims)
        self.in_dims = in_dims
        if cfg.grouped:
            self.enc = nn.ModuleDict({g: nn.Sequential(nn.Linear(in_dims[g], cfg.h), nn.SiLU(),
                                                       nn.Linear(cfg.h, cfg.h), nn.SiLU()) for g in GROUP_ORDER})
            trunk_in = cfg.h * len(GROUP_ORDER)
        else:
            self.enc = None
            trunk_in = sum(in_dims[g] for g in GROUP_ORDER)
        self.trunk = nn.Sequential(nn.Linear(trunk_in, cfg.H), nn.SiLU(), nn.Dropout(cfg.dropout),
                                   nn.Linear(cfg.H, cfg.H), nn.SiLU())
        self.head = nn.Linear(cfg.H, n_out)
        self.skip = nn.Linear(sum(in_dims[g] for g in GROUP_ORDER), n_out, bias=False) if cfg.skip else None
        if self.skip is not None:
            nn.init.zeros_(self.skip.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor(bias0, dtype=torch.float32))
            self.head.weight.mul_(0.3)
        self.log_alpha = nn.Parameter(torch.full((n_out,), math.log(0.1)))

    def forward_groups(self, groups: dict[str, torch.Tensor]) -> torch.Tensor:
        flat = torch.cat([groups[g] for g in GROUP_ORDER], dim=1)
        z = torch.cat([self.enc[g](groups[g]) for g in GROUP_ORDER], dim=1) if self.enc is not None else flat
        out = self.head(self.trunk(z))
        if self.skip is not None:
            out = out + self.skip(flat)
        return out + groups["u"]

    def groups_for(self, X: dict[str, torch.Tensor], state_idx: torch.Tensor, u_mode: str = "own",
                   drop_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Group inputs plus the additive state effect u (own, neighbour-imputed, or mixed by dropout)."""
        g = {k: X[k] for k in GROUP_ORDER}
        n = X["dem"].shape[0]
        if not self.use_u:
            g["u"] = torch.zeros(n, self.n_out)
            return g
        own = self.U[state_idx]
        imp = torch.sigmoid(self.rho) * (self.W_imp @ self.U)[state_idx]
        if u_mode == "imputed":
            g["u"] = imp
        elif drop_mask is not None:
            g["u"] = torch.where(drop_mask[:, None], imp, own)
        else:
            g["u"] = own
        return g


def _tensors(data: FilingData):
    X = {g: torch.tensor(data.groups[g], dtype=torch.float32) for g in GROUP_ORDER}
    return (X, torch.tensor(data.y, dtype=torch.float32), torch.tensor(data.log_exp, dtype=torch.float32),
            torch.tensor(data.state_idx, dtype=torch.long))


def train_member(train: FilingData, n_states: int, W_imp: np.ndarray, edges: np.ndarray, train_mask: np.ndarray,
                 cfg: SAGEConfig, seed: int, epochs: int | None = None, val: FilingData | None = None,
                 val_u_mode: str = "imputed"):
    """Train one network. With `val` the validation curve (imputed embeddings) is returned for early stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y, off, sidx = _tensors(train)
    n_out = y.shape[1]
    rate0 = (y.sum(0) / torch.exp(off).sum(0)).clamp_min(1e-3)
    net = SAGENet({g: X[g].shape[1] for g in GROUP_ORDER}, n_states, n_out, cfg, torch.log(rate0).numpy())
    net.W_imp.copy_(torch.tensor(W_imp))
    wt = torch.ones(n_out)
    if cfg.multitask:
        wt[AGE] = cfg.age_weight
    else:
        wt = torch.zeros(n_out); wt[AGE] = 1.0
    u_params = [p for n, p in net.named_parameters() if n in ('U', 'rho')]
    o_params = [p for n, p in net.named_parameters() if n not in ('U', 'rho')]
    groups_ = [{'params': o_params, 'lr': cfg.lr}] + ([{'params': u_params, 'lr': cfg.lr_u}] if u_params else [])
    opt = torch.optim.AdamW(groups_, weight_decay=0.0)
    total = epochs if epochs is not None else cfg.max_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1), eta_min=cfg.lr * 0.05)
    deep_w = [p for n, p in net.named_parameters() if p.dim() > 1 and not n.startswith(('U', 'skip', 'W_imp', 'rho'))]
    skip_w = [p for n, p in net.named_parameters() if p.dim() > 1 and n.startswith('skip')]
    e_i = torch.tensor(edges[:, 0], dtype=torch.long) if len(edges) else None
    e_j = torch.tensor(edges[:, 1], dtype=torch.long) if len(edges) else None
    tmask = torch.tensor(train_mask)
    if val is not None:
        Xv, yv, offv, sv = _tensors(val)
    curve, best, best_ep, stall = [], float("inf"), 0, 0
    for ep in range(1, total + 1):
        net.train()
        drop = None
        if net.use_u and cfg.impute_drop > 0:
            drop = torch.tensor(rng.random(len(sidx)) < cfg.impute_drop)
        groups = net.groups_for(X, sidx, "own", drop)
        log_mu = net.forward_groups(groups) + off
        loss = (nb_nll(y, log_mu, net.log_alpha) * wt).sum(1).mean()
        if net.use_u:
            Uc = net.U
            lap = ((Uc[e_i] - Uc[e_j]) ** 2).mean() if e_i is not None else 0.0
            loss = loss + cfg.lam_lap * lap + cfg.lam_u * (Uc[tmask] ** 2).mean()
        loss = loss + cfg.l2_deep * sum((p ** 2).sum() for p in deep_w) + cfg.l2_skip * sum((p ** 2).sum() for p in skip_w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if val is not None and ep % cfg.eval_every == 0:
            net.eval()
            with torch.no_grad():
                gv = net.groups_for(Xv, sv, val_u_mode)
                vl = float(nb_nll(yv, net.forward_groups(gv) + offv, net.log_alpha)[:, AGE].mean())
            curve.append((ep, vl))
            if vl < best - 1e-4:
                best, best_ep, stall = vl, ep, 0
            else:
                stall += 1
            if stall >= cfg.patience:
                break
    net.eval()
    return net, curve, best_ep


@dataclass
class Ensemble:
    members: list
    cfg: SAGEConfig
    epochs: int
    order: list[str]
    W_imp: np.ndarray
    train_states: list[str]

    def raw_log_rate(self, data: FilingData, u_mode: str, member: int | None = None) -> np.ndarray:
        """Log incidence per 100k (before the exposure offset): array (M, N, B)."""
        X, _, _, sidx = _tensors(data)
        outs = []
        for i, net in enumerate(self.members):
            if member is not None and i != member:
                continue
            with torch.no_grad():
                outs.append(net.forward_groups(net.groups_for(X, sidx, u_mode)).numpy())
        return np.stack(outs)

    def predict(self, data: FilingData, u_mode: str = "imputed") -> dict[str, np.ndarray]:
        lr = self.raw_log_rate(data, u_mode)
        mu = np.exp(np.clip(lr + data.log_exp[None], -12, 14))
        alpha = np.stack([np.exp(np.clip(n.log_alpha.detach().numpy(), math.log(1e-4), math.log(20.0)))
                          for n in self.members])
        return {"mu_members": mu, "mu": mu.mean(0), "alpha": alpha, "log_rate": lr}

    def sample_counts(self, data: FilingData, base: int = AGE, n_draws: int = 100, seed: int = 0,
                      u_mode: str = "imputed") -> np.ndarray:
        """Draws from the equal-weight NB mixture over members (Eq. 7); shape (M*n_draws, N)."""
        p = self.predict(data, u_mode)
        rng = np.random.default_rng(seed)
        draws = []
        for m in range(p["mu_members"].shape[0]):
            mu = p["mu_members"][m][:, base]
            r = 1.0 / p["alpha"][m][base]
            prob = r / (r + mu)
            draws.append(rng.negative_binomial(r, prob[None, :].repeat(n_draws, 0)))
        return np.concatenate(draws, axis=0)


def choose_epochs(train: FilingData, order: list[str], neighbors, regions, edges_all, cfg: SAGEConfig,
                  seed: int, n_inner: int = 2) -> int:
    """Inner spatial validation: average the validation curves of two random 80/20 state splits."""
    states = sorted(set(train.meta["state"]))
    curves = []
    for k in range(n_inner):
        rng = np.random.default_rng(seed * 100 + k)
        perm = rng.permutation(len(states))
        val_states = {states[i] for i in perm[: max(3, int(0.2 * len(states)))]}
        tr_states = set(states) - val_states
        m_tr = train.meta["state"].isin(tr_states).to_numpy()
        tr, va = train.subset(m_tr), train.subset(~m_tr)
        W = imputation_matrix(order, neighbors, regions, tr_states)
        tmask = np.array([s in tr_states for s in order])
        edges = edges_all[tmask[edges_all[:, 0]] & tmask[edges_all[:, 1]]]
        _, curve, _ = train_member(tr, len(order), W, edges, tmask, cfg, seed * 10 + k, val=va)
        curves.append(dict(curve))
    eps = sorted(set.intersection(*[set(c) for c in curves])) if curves else [cfg.max_epochs]
    if not eps:
        return 150
    mean = [np.mean([c[e] for c in curves]) for e in eps]
    return int(eps[int(np.argmin(mean))])


def fit_ensemble(train: FilingData, order: list[str], neighbors, regions, edges_all, cfg: SAGEConfig,
                 seed: int = 0, epochs: int | None = None) -> Ensemble:
    states = sorted(set(train.meta["state"]))
    if epochs is None and cfg.fixed_epochs is not None:
        epochs = cfg.fixed_epochs
    if epochs is None:
        epochs = choose_epochs(train, order, neighbors, regions, edges_all, cfg, seed)
    W = imputation_matrix(order, neighbors, regions, set(states))
    tmask = np.array([s in set(states) for s in order])
    edges = edges_all[tmask[edges_all[:, 0]] & tmask[edges_all[:, 1]]]
    members = []
    for m in range(cfg.n_members):
        net, _, _ = train_member(train, len(order), W, edges, tmask, cfg, seed * 1000 + m, epochs=epochs)
        members.append(net)
    return Ensemble(members, cfg, epochs, order, W, states)


def variant(cfg: SAGEConfig, **kw) -> SAGEConfig:
    return replace(cfg, **kw)
