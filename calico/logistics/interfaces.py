"""Learned interfaces between the frozen experts.

An interface sees only the upstream expert's native output plus declared calibration fields:
  vb  vehicle -> bridge  : [suspension front/rear (mm), rest readings, nominal spring rate] -> axle loads (kN)
  ve  vehicle -> battery : [current (A @ 400 V reference), speed, pack kWh]                  -> C-rate
  ev  battery -> vehicle : [allowed C-rate, pack kWh]                                        -> power cap (kW)
Each interface is a small MLP in log space, trained through the frozen downstream expert so that the
downstream prediction matches the response observed on the pairwise rig (Eq. 3 of the paper).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..common import DEV, T, mlp

NOCAP = 1e4
DIMS = {"vb": (5, 2), "ve": (3, 1), "ev": (2, 1)}


def feat_vb(s, xc):
    """s: vehicle prediction (n, 4) = [rf, rr, current, v]; xc: vehicle context features (n, 18)."""
    return torch.stack([s[:, 0], s[:, 1], xc[:, 8], xc[:, 9], xc[:, 3]], -1)


def feat_ve(s, kwh):
    return torch.stack([s[:, 2], s[:, 3], kwh], -1)


def feat_ev(allowed, kwh):
    return torch.stack([allowed, kwh], -1)


class LogMLP(nn.Module):
    """Positive-valued map in log space: log y = f(normalised log x)."""

    def __init__(self, din, dout, h=64, n=2):
        super().__init__()
        self.f = mlp(din, dout, h, n)
        self.register_buffer("mu", torch.zeros(din))
        self.register_buffer("sd", torch.ones(din))

    def set_stats(self, x):
        lx = torch.log(x.clamp_min(1e-3))
        self.mu, self.sd = lx.mean(0).detach(), lx.std(0).detach() + 1e-3

    def forward(self, x):
        # the clamp only stops a diverged fit from overflowing; it is inactive within e^{+-12}
        return torch.exp(self.f((torch.log(x.clamp_min(1e-3)) - self.mu) / self.sd).clamp(-12.0, 12.0))


def _veh(ex, xc, mask, v, grade, cap):
    return ex["veh"].predict(xc, torch.cat([mask, v[:, None], grade[:, None], cap[:, None]], -1))


@torch.no_grad()
def pair_tensors(kind, rec, ex):
    """Upstream features f0, f1, the frozen downstream map `recv` and the observed responses y0, y1."""
    n = len(rec["y0"])
    out = {"y0": T(rec["y0"]), "y1": T(rec["y1"])}
    if kind == "vb":
        xc = T(rec["xc"])
        zero, cap = torch.zeros(n, device=DEV), torch.full((n,), NOCAP, device=DEV)
        for t in "01":
            out["f" + t] = feat_vb(_veh(ex, xc, T(rec["mask" + t]), T(rec["v" + t]), zero, cap), xc)
        S, d, Mc = T(rec["S"]), T(rec["d"]), T(rec["Mcap_eff"])
        out["recv"] = lambda port: torch.log(ex["br"].util(S, d, Mc, port[:, 0], port[:, 1]))
    elif kind == "ve":
        xc, kwh, Tc, gr = T(rec["xc"]), T(rec["kwh"]), T(rec["T"]), T(rec["grade"])
        cap = torch.full((n,), NOCAP, device=DEV)
        for t in "01":
            out["f" + t] = feat_ve(_veh(ex, xc, T(rec["mask" + t]), T(rec["v" + t]), gr, cap), kwh)
        out["recv"] = lambda port: torch.log(ex["bat"].soc_rate(port[:, 0], Tc))
    elif kind == "ev":
        xc, kwh, Tc, gr = T(rec["xc"]), T(rec["kwh"]), T(rec["T"]), T(rec["grade"])
        mask, v = T(rec["mask"]), T(rec["v"])
        for t in "01":
            out["f" + t] = feat_ev(ex["bat"].allowed(T(rec["soc" + t]), Tc), kwh)
        out["recv"] = lambda port: _veh(ex, xc, mask, v, gr, port[:, 0])[:, 3] / 100.0
    return out


def train_interface(kind, tens, steps=1500, lr=3e-3, wd=1e-4, seed=0, _attempt=0):
    """Fit the interface by full-batch Adam through the frozen downstream expert.
    A diverged fit (non-finite outputs) is retrained with a smaller step size."""
    net = _fit(kind, tens, steps, lr, wd, seed)
    with torch.no_grad():
        ok = bool(torch.isfinite(net(tens["f0"])).all()) and bool(torch.isfinite(tens["recv"](net(tens["f0"]))).all())
    if not ok and _attempt < 3:
        return train_interface(kind, tens, steps, lr / 3, wd, seed + 101, _attempt + 1)
    return net


def _fit(kind, tens, steps, lr, wd, seed):
    torch.manual_seed(seed)
    net = LogMLP(*DIMS[kind]).to(DEV)
    net.set_stats(torch.cat([tens["f0"], tens["f1"]]))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    recv = tens["recv"]
    for _ in range(steps):
        loss = ((recv(net(tens["f0"])) - tens["y0"]) ** 2).mean() + ((recv(net(tens["f1"])) - tens["y1"]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net
