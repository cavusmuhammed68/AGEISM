"""SAGE-R: neural Dirichlet-multinomial model of closure pathways with compositional gap attribution.

Each basis b has pathway counts N_b (21 closure actions). Logits combine a global profile, a grouped-basis
offset, a shrunken basis offset and a small network of basis size; the likelihood is Dirichlet-multinomial
so that sampling noise and zero cells are handled without ad hoc replacement.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.special import gammaln

torch.set_num_threads(1)


def dm_loglik(N: torch.Tensor, p: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Dirichlet-multinomial log-likelihood per row (Eq. 8); N and p have shape (B, K)."""
    n = N.sum(1)
    a = tau * p
    return (torch.lgamma(n + 1) - torch.lgamma(N + 1).sum(1) + torch.lgamma(tau) - torch.lgamma(n + tau)
            + (torch.lgamma(N + a) - torch.lgamma(a)).sum(1))


class PathwayNet(nn.Module):
    def __init__(self, n_basis: int, n_group: int, K: int, d: int = 4, H: int = 16, global_logit=None):
        super().__init__()
        self.g0 = nn.Parameter(torch.tensor(global_logit, dtype=torch.float32))
        self.A = nn.Embedding(n_group, K)
        self.B = nn.Embedding(n_basis, K)
        self.eb = nn.Embedding(n_basis, d)
        self.eg = nn.Embedding(n_group, d)
        self.mlp = nn.Sequential(nn.Linear(2 * d + 1, H), nn.SiLU(), nn.Linear(H, K))
        for emb in (self.A, self.B):
            nn.init.zeros_(emb.weight)
        nn.init.normal_(self.eb.weight, std=0.1)
        nn.init.normal_(self.eg.weight, std=0.1)
        self.log_tau = nn.Parameter(torch.tensor(6.0))

    def logits(self, basis_idx, group_idx, size_z, use_basis: bool = True):
        eb = self.eb(basis_idx) if use_basis else self.eg(group_idx) * 0.0
        z = torch.cat([eb, self.eg(group_idx), size_z[:, None]], dim=1)
        lb = self.B(basis_idx) if use_basis else 0.0
        return self.g0[None, :] + self.A(group_idx) + lb + self.mlp(z)

    def probs(self, basis_idx, group_idx, size_z, use_basis: bool = True):
        return torch.softmax(self.logits(basis_idx, group_idx, size_z, use_basis), dim=1).clamp_min(1e-9)


class PathwayModel:
    """Fit/predict wrapper; `lam_b` and `lam_e` shrink basis effects towards their group (partial pooling)."""

    def __init__(self, lam_b: float = 2.0, lam_e: float = 0.5, epochs: int = 500, lr: float = 0.03, seed: int = 0):
        self.lam_b, self.lam_e, self.epochs, self.lr, self.seed = lam_b, lam_e, epochs, lr, seed

    def fit(self, N: np.ndarray, group_idx: np.ndarray, n_group: int):
        torch.manual_seed(self.seed)
        N = np.asarray(N, dtype=np.float32)
        n = N.sum(1)
        self.size_mu = np.log1p(n).mean()
        self.size_sd = np.log1p(n).std() + 1e-6
        size_z = torch.tensor((np.log1p(n) - self.size_mu) / self.size_sd, dtype=torch.float32)
        pooled = N.sum(0) + 0.5
        net = PathwayNet(len(N), n_group, N.shape[1], global_logit=np.log(pooled / pooled.sum()))
        Nt, gi = torch.tensor(N), torch.tensor(group_idx, dtype=torch.long)
        bi = torch.arange(len(N))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            p = net.probs(bi, gi, size_z)
            nll = -dm_loglik(Nt, p, torch.exp(net.log_tau).clamp(1.0, 1e7)).sum() / len(N)
            reg = self.lam_b * (net.B.weight ** 2).sum() + self.lam_e * (net.eb.weight ** 2).sum()
            loss = nll + reg
            opt.zero_grad(); loss.backward(); opt.step()
        self.net, self.group_idx, self.n = net, group_idx, n
        self.tau = float(torch.exp(net.log_tau).clamp(1.0, 1e7).detach())
        return self

    def predict(self, basis_idx, group_idx, sizes, use_basis: bool = True) -> np.ndarray:
        z = torch.tensor((np.log1p(sizes) - self.size_mu) / self.size_sd, dtype=torch.float32)
        with torch.no_grad():
            return self.net.probs(torch.tensor(basis_idx, dtype=torch.long), torch.tensor(group_idx, dtype=torch.long),
                                  z, use_basis).numpy()


# compositional tools (Eq. 9 and 10)
def clr(p: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(p, 1e-12, None))
    return lp - lp.mean(axis=-1, keepdims=True)


def aitchison(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(clr(p) - clr(q)))


def clr_contributions(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return (clr(p) - clr(q)) ** 2


def log_ratio(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-12, None) / np.clip(q, 1e-12, None))


# baselines for held-out counts
def heldout_logloss(test: np.ndarray, p: np.ndarray) -> float:
    return float(-(test * np.log(np.clip(p, 1e-6, None))).sum() / max(test.sum(), 1))


def mle_probs(train):
    n = train.sum(1, keepdims=True)
    return np.where(n > 0, train / np.clip(n, 1, None), 1.0 / train.shape[1])


def laplace_probs(train, a=0.5):
    return (train + a) / (train.sum(1, keepdims=True) + a * train.shape[1])


def group_pooled_probs(train, group_idx, a=0.5):
    out = np.zeros_like(train, dtype=float)
    for g in np.unique(group_idx):
        m = group_idx == g
        tot = train[m].sum(0) + a
        out[m] = tot / tot.sum()
    return out


def global_probs(train, a=0.5):
    tot = train.sum(0) + a
    return np.tile(tot / tot.sum(), (len(train), 1))


def dm_eb_probs(train, group_idx, tau_grid=(1, 3, 10, 30, 100, 300, 1000, 3000)):
    """Empirical-Bayes shrinkage of each basis towards its group mean with a precision tau fitted by DM likelihood."""
    gm = group_pooled_probs(train, group_idx)
    best, best_ll = None, -np.inf
    for tau in tau_grid:
        p = (train + tau * gm) / (train.sum(1, keepdims=True) + tau)
        ll = sum(gammaln(r.sum() + 1) - gammaln(r + 1).sum() + gammaln(tau) - gammaln(r.sum() + tau)
                 + (gammaln(r + tau * g) - gammaln(tau * g)).sum() for r, g in zip(train, gm))
        if ll > best_ll:
            best, best_ll = tau, ll
    return (train + best * gm) / (train.sum(1, keepdims=True) + best), best


def thin_counts(N: np.ndarray, frac: float, rng) -> tuple[np.ndarray, np.ndarray]:
    train = rng.binomial(N.astype(int), frac)
    return train, N.astype(int) - train
