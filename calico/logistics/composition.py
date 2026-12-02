"""Step 2 of CALICO: propagate the calibrated connection errors through the frozen experts.

One rollout chains the experts in causal order for every (context, plan) row:
    battery -> allowed C-rate -> [ev] -> power cap -> vehicle -> sensors -> [ve] -> C-rate -> battery -> SoC
    and, at the bridge step, sensors -> [vb] -> axle loads -> bridge -> utilisation -> collapse probability.
At the t-th query of connection e in rollout m the downstream prediction receives a sampled residual (Eq. 7)
    mu_{e,b} + sigma_{e,b} * (sqrt(rho_e) z_e^(m) + sqrt(1 - rho_e) eps_e^(m,t)),
where b is the bin of the predicted level and z_e^(m) persists over the rollout. Each plan is scored by its
mean return over M rollouts (Eq. 8), with common random numbers across plans. Point composition is the same
rollout with no residuals and M = 1. The per-expert baseline samples residuals at the experts' own outputs.
"""
from __future__ import annotations

import numpy as np
import torch

from ..common import DEV, T
from . import simulator as E
from .experts import veh_context_features
from .interfaces import feat_ev, feat_vb, feat_ve


@torch.no_grad()
def plan_scores(c, ex, ifaces, law=None, M=16, seed=0, chunk=12):
    """Predicted expected return and success probability of every plan, each (n_contexts, n_plans).

    ifaces: {"vb", "ve", "ev"} -> interface; law: residual distributions keyed by error site
    (connections "vb", "ve", "ev" for CALICO, expert outputs for the per-expert baseline); None = point composition.
    """
    law = law or {}
    if not law:
        M = 1
    n, P = len(c["m0"]), len(E.PLANS)
    R_out, ok_out = np.zeros((n, P)), np.zeros((n, P))
    xc_all = T(veh_context_features(c, np.random.default_rng(7)))
    g = torch.Generator(device=DEV).manual_seed(seed)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        m = b - a
        rows = m * M * P
        rep_ = lambda x: x.repeat_interleave(M * P, 0)  # noqa: E731
        cc = {k: rep_(T(v[a:b])) for k, v in c.items()}
        pl = T(E.PLANS).repeat(m * M, 1)
        xc = rep_(xc_all[a:b])

        def world():  # one standard normal per (context, rollout), shared by all plans
            return torch.randn(m * M, 1, generator=g, device=DEV).expand(m * M, P).reshape(-1)

        z = {k: world() for k in law}  # persistent part of each error site

        def eps(k, lvl=None):
            if k not in law:
                return torch.zeros(rows, device=DEV)
            s = law[k]
            if "bins" in s and lvl is not None:
                j = torch.bucketize(lvl, s["bins"]["edges"])
                mu, sd = s["bins"]["mu"][j], s["bins"]["sigma"][j]
            else:
                mu, sd = s["mu"], s["sigma"]
            return mu + sd * (np.sqrt(s["rho"]) * z[k] + np.sqrt(1 - s["rho"]) * world())

        mask, v_cmd, route, rep = pl[:, :4], pl[:, 4], pl[:, 5], pl[:, 6]
        L = torch.where(route == 0, cc["Lb"], cc["Lb"] * cc["detour"])
        grade = torch.where(route == 0, cc["grade_b"], cc["grade_d"])
        seg = L / E.K_STEPS
        soc = cc["soc0"] - rep * E.REPAIR_KWH / cc["kwh"]
        t = rep * E.REPAIR_TIME
        stranded = torch.zeros_like(soc, dtype=torch.bool)
        pc = torch.zeros_like(soc)
        for k in range(E.K_STEPS):
            allowed = ex["bat"].allowed(soc, cc["T"]) * torch.exp(eps("bat_allow"))
            cap = ifaces["ev"](feat_ev(allowed, cc["kwh"]))[:, 0]
            s = ex["veh"].predict(xc, torch.cat([mask, v_cmd[:, None], grade[:, None], cap[:, None]], -1))
            es = torch.exp(eps("veh_susp"))
            s = torch.stack([s[:, 0] * es, s[:, 1] * es, s[:, 2] * torch.exp(eps("veh_I")), s[:, 3] + 100 * eps("veh_v")], -1)
            v = (s[:, 3] + 100.0 * eps("ev", s[:, 3] / 100.0)).clamp(5.0, 100.0)
            C = ifaces["ve"](feat_ve(s, cc["kwh"]))[:, 0]
            rate0 = ex["bat"].soc_rate(C, cc["T"])
            rate = rate0 * torch.exp(eps("ve", torch.log(rate0.clamp_min(1e-6))) + eps("bat_rate"))
            dt = seg / v
            soc = soc - rate * dt
            t = t + dt
            stranded |= soc < 0.02
            if k == E.BRIDGE_STEP:
                loads = ifaces["vb"](feat_vb(s, xc))
                Mc = cc["Mcap"] * cc["integ"] * torch.where(rep == 1, E.REPAIR_GAIN, 1.0)
                u0 = ex["br"].util(cc["S"], cc["d"], Mc, loads[:, 0], loads[:, 1])
                u = u0 * torch.exp(eps("vb", torch.log(u0.clamp_min(1e-6))) + eps("br"))
                pc = torch.where(route == 0, 1 / (1 + torch.exp(-(u - 1) / 0.04)), torch.zeros_like(u))
        ok = (~stranded) & (t <= cc["deadline"])
        R = (1 - pc) * ok.float() * (mask * cc["item_v"]).sum(-1) - pc * E.COLLAPSE_PENALTY
        R_out[a:b] = R.view(m, M, P).mean(1).cpu().numpy()
        ok_out[a:b] = ok.float().view(m, M, P).mean(1).cpu().numpy()
    return R_out, ok_out
