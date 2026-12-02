"""Step 1 of CALICO: calibrate the error of every connection from its pairwise dataset alone.

For each connection the residual is r = observed downstream response - downstream prediction through the interface.
  * Residual cross-fitting: interfaces trained on three folds predict the fourth, so every unit gets a held-out
    residual (Eq. 4); the deployed interface is trained on all units.
  * Error binning: the held-out residuals are split into four equal-mass bins of the predicted level, each with its
    own mean and standard deviation (Eq. 5).
  * Persistence: rho = correlation between the two tests of a unit, the share of error variance that persists
    across the queries of one rollout (Eq. 5).
The per-expert baseline instead calibrates each expert on its own local data (`local_stats`).
"""
from __future__ import annotations

import numpy as np
import torch

from ..common import DEV, T
from . import experts as X
from . import interfaces as I
from . import rigs

N_BINS = 4


def _stats(r0, r1):
    r = np.concatenate([r0, r1])
    rho = float(np.clip(np.corrcoef(r0, r1)[0, 1], 0.0, 1.0)) if len(r0) > 2 else 0.5
    return {"mu": float(r.mean()), "sigma": float(r.std()), "rho": rho}


@torch.no_grad()
def _heldout(tens, iface):
    """Residuals and the predicted downstream level they were made at, for both tests of every unit."""
    p0, p1 = tens["recv"](iface(tens["f0"])), tens["recv"](iface(tens["f1"]))
    return [x.cpu().numpy() for x in (tens["y0"] - p0, tens["y1"] - p1, p0, p1)]


def calibrate_edge(kind, rec, ex, folds=4, n_bins=N_BINS, seed=0):
    """Returns the deployed interface and the error distribution of the connection."""
    n = len(rec["y0"])
    perm = np.random.default_rng(seed).permutation(n)
    parts = []
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        net = I.train_interface(kind, I.pair_tensors(kind, rigs.take(rec, tr), ex), seed=seed + f)
        parts.append(_heldout(I.pair_tensors(kind, rigs.take(rec, te), ex), net))
    r0, r1, p0, p1 = (np.concatenate([p[i] for p in parts]) for i in range(4))
    iface = I.train_interface(kind, I.pair_tensors(kind, rec, ex), seed=seed)
    law = _stats(r0, r1)
    r, lvl = np.concatenate([r0, r1]), np.concatenate([p0, p1])
    edges = np.quantile(lvl, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.digitize(lvl, edges)
    law["bins"] = {"edges": torch.tensor(edges, dtype=torch.float32, device=DEV),
                   "mu": torch.tensor([r[b == j].mean() for j in range(n_bins)], dtype=torch.float32, device=DEV),
                   "sigma": torch.tensor([r[b == j].std() for j in range(n_bins)], dtype=torch.float32, device=DEV)}
    return iface, law


@torch.no_grad()
def local_stats(ex, n=4000, seed=0):
    """Per-expert baseline: each expert's residuals on its own held-out local data (no connection error)."""
    rng = np.random.default_rng(4242 + seed)
    Xc, Xa, Y = X.veh_local_data(n, rng)
    P = ex["veh"].predict(T(Xc), T(Xa)).cpu().numpy()
    lr = np.log(Y[:, :3].clip(1e-3)) - np.log(P[:, :3].clip(1e-3))
    dv = (Y[:, 3] - P[:, 3]) / 100.0
    st = {"veh_susp": lr[:, :2], "veh_I": lr[:, 2], "veh_v": dv}
    Xb, y = X.bridge_local_data(n, rng)
    st["br"] = y - ex["br"](T(Xb)).cpu().numpy()
    C, Tc, soc, rate, allow = X.battery_local_data(n, rng)
    st["bat_rate"] = np.log(rate) - np.log(ex["bat"].soc_rate(T(C), T(Tc)).cpu().numpy())
    st["bat_allow"] = np.log(allow) - np.log(ex["bat"].allowed(T(soc), T(Tc)).cpu().numpy())
    return {k: {"mu": float(v.mean()), "sigma": float(v.std()), "rho": 0.5} for k, v in st.items()}
