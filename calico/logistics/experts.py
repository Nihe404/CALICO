"""Three separately trained experts, each in its own native representation.

vehicle : neural latent world model. Outputs sensor readings: suspension compression (mm, with the
          undocumented fleet calibration), motor current on a 400 V reference bus (A) and speed (km/h).
bridge  : message-passing graph model over span nodes. Input: front/rear axle loads (kN). Output: utilisation.
battery : program with fitted constants, structurally misspecified on purpose.
          Outputs: SoC consumed per hour at a C-rate, and the allowed C-rate.
Each expert is trained only on its own local data and never sees the other mechanisms.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares

from ..common import DEV, Norm, T, fit, mlp
from . import simulator as E


# ======================================================================= vehicle
def veh_context_features(c, rng=None):
    """What the vehicle model observes: spec sheet, rest suspension readings with the full manifest
    loaded, and the manifest (item masses and positions). (n, 18)"""
    full = np.ones_like(c["item_m"])
    Ff, Fr = E.axle_loads(c, full)
    rf = E.susp_reading(Ff, c, rng, 0.4)
    rr = E.susp_reading(Fr, c, rng, 0.4)
    spec = np.stack([c["m0"], c["ff0"], c["d"], c["k_nom"], c["CdA"], c["Crr"], c["eta"], c["Pmax"], rf, rr], -1)
    return np.concatenate([spec, c["item_m"], c["item_p"]], -1)


def veh_truth(c, mask, v_cmd, grade, cap, rng=None):
    mass = c["m0"] + (mask * c["item_m"]).sum(-1)
    v = E.speed_under_cap(c, mass, v_cmd, grade, cap)
    Ff, Fr = E.axle_loads(c, mask)
    daf = E.dyn_factor(v)
    rf = E.susp_reading(Ff * daf, c, rng, 0.5)
    rr = E.susp_reading(Fr * daf, c, rng, 0.5)
    current = E.elec_power(c, mass, v, grade) * 1000 / 400.0
    if rng is not None:
        current = current * (1 + rng.normal(0, 0.01, current.shape))
    return np.stack([rf, rr, current, v], -1)


class VehicleWM(nn.Module):
    """Encoder -> latent context z; head(z, action) -> sensor predictions."""

    def __init__(self, Xc, Xa, Y, zdim=24):
        super().__init__()
        self.nc, self.na, self.ny = Norm(Xc), Norm(Xa), Norm(Y)
        self.enc = mlp(Xc.shape[1], zdim, 256, 3)
        self.head = mlp(zdim + Xa.shape[1], Y.shape[1], 256, 3)

    def forward(self, xca):  # normalised prediction, used in training
        xc, xa = xca[:, :18], xca[:, 18:]
        return self.head(torch.cat([self.enc(self.nc(xc)), self.na(xa)], -1))

    def predict(self, xc, xa):
        return self.ny.inv(self.forward(torch.cat([xc, xa], -1)))


def veh_local_data(n, rng):
    c = E.sample_contexts(n, rng)
    mask = (rng.random((n, E.N_ITEMS)) < 0.6).astype(float)
    v_cmd = rng.uniform(40, 95, n)
    grade = rng.uniform(0, 0.045, n)
    cap = np.where(rng.random(n) < 0.5, rng.uniform(15, 400, n), 1e4)
    Xc = veh_context_features(c, rng)
    Xa = np.concatenate([mask, v_cmd[:, None], grade[:, None], cap[:, None]], -1)
    return Xc, Xa, veh_truth(c, mask, v_cmd, grade, cap, rng)


def train_vehicle(seed, n=200_000, epochs=60):
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(seed)
    Xc, Xa, Y = veh_local_data(n, rng)
    m = VehicleWM(Xc, Xa, Y).to(DEV)
    fit(m, torch.cat([T(Xc), T(Xa)], -1), m.ny(T(Y)), epochs=epochs)
    return m


# ======================================================================= bridge
N_NODES = 9


class BridgeGraphWM(nn.Module):
    """Chain graph over span nodes; message passing and pooled readout -> log utilisation."""

    def __init__(self, Xb, h=128, rounds=3):
        super().__init__()
        self.nb = Norm(Xb)
        self.inp = mlp(Xb.shape[1] + 1, h, h, 2)
        self.msg = nn.ModuleList([mlp(3 * h, h, h, 1) for _ in range(rounds)])
        self.out = mlp(2 * h, 1, h, 2)
        self.register_buffer("pos", torch.linspace(0, 1, N_NODES))

    def forward(self, xb):  # xb: (n, 6) = span, axle spacing, effective capacity, Ff, Fr, Ff + Fr
        n = xb.shape[0]
        g = self.nb(xb)[:, None, :].expand(n, N_NODES, -1)
        h = self.inp(torch.cat([g, self.pos[None, :, None].expand(n, N_NODES, 1)], -1))
        for f in self.msg:
            left = torch.cat([h[:, :1], h[:, :-1]], 1)
            right = torch.cat([h[:, 1:], h[:, -1:]], 1)
            h = h + f(torch.cat([h, left, right], -1))
        return self.out(torch.cat([h.max(1).values, h.mean(1)], -1)).squeeze(-1)

    def util(self, S, d, Mcap_eff, Ff, Fr):
        return torch.exp(self.forward(torch.stack([S, d, Mcap_eff, Ff, Fr, Ff + Fr], -1)))


def bridge_local_data(n, rng):
    S = rng.uniform(12, 45, n)
    d = rng.uniform(3.0, 6.5, n)
    Ff = rng.uniform(5, 160, n)
    Fr = rng.uniform(5, 160, n)
    M = E.midspan_moment({"S": S, "d": d}, Ff, Fr, np.ones(n))
    Mcap = M * np.exp(rng.uniform(-0.9, 0.9, n))  # load tests span utilisation 0.4..2.5
    u = M / Mcap * (1 + rng.normal(0, 0.01, n))
    return np.stack([S, d, Mcap, Ff, Fr, Ff + Fr], -1), np.log(u)


def train_bridge(seed, n=150_000, epochs=60):
    rng = np.random.default_rng(2000 + seed)
    torch.manual_seed(seed)
    Xb, y = bridge_local_data(n, rng)
    m = BridgeGraphWM(Xb).to(DEV)
    fit(m, T(Xb), T(y), epochs=epochs)
    return m


# ======================================================================= battery
class BatteryProgram(nn.Module):
    """soc_rate(C, T) = C / ((1 - a relu(15 - T) - b relu(T - 30)) (1 - c C))
       allowed(soc, T) = clip((al + be soc) (1 - ga relu(5 - T)), 0.1, 3)
    The structure deliberately differs from the true hinge forms; the constants are fitted locally."""

    def __init__(self, theta_rate, theta_allow):
        super().__init__()
        self.register_buffer("tr", torch.as_tensor(theta_rate, dtype=torch.float32))
        self.register_buffer("ta", torch.as_tensor(theta_allow, dtype=torch.float32))

    def soc_rate(self, C, Tc):
        a, b, c = self.tr
        fT = 1 - a * torch.relu(15 - Tc) - b * torch.relu(Tc - 30)
        return C / (fT * (1 - c * C).clamp_min(0.2))

    def allowed(self, soc, Tc):
        al, be, ga = self.ta
        return ((al + be * soc) * (1 - ga * torch.relu(5 - Tc))).clamp(0.1, 3.0)


def battery_local_data(n, rng):
    C = rng.uniform(0.05, 2.5, n)
    Tc = rng.uniform(-20, 40, n)
    soc = rng.uniform(0.02, 1.0, n)
    rate = E.soc_rate(C, 1.0, Tc) * (1 + rng.normal(0, 0.01, n))
    allow = E.allowed_crate(soc, Tc) * (1 + rng.normal(0, 0.01, n))
    return C, Tc, soc, rate, allow


def train_battery(seed, n=20_000):
    rng = np.random.default_rng(3000 + seed)
    C, Tc, soc, rate, allow = battery_local_data(n, rng)

    def r1(th):
        a, b, c = th
        fT = 1 - a * np.maximum(0, 15 - Tc) - b * np.maximum(0, Tc - 30)
        return C / (fT * np.maximum(1 - c * C, 0.2)) - rate

    def r2(th):
        al, be, ga = th
        return np.clip((al + be * soc) * (1 - ga * np.maximum(0, 5 - Tc)), 0.1, 3.0) - allow

    return BatteryProgram(least_squares(r1, [0.005, 0.002, 0.05]).x, least_squares(r2, [0.2, 2.0, 0.01]).x).to(DEV)


# ======================================================================= checkpoints
def train_all(seed) -> dict:
    return {"veh": train_vehicle(seed), "br": train_bridge(seed), "bat": train_battery(seed)}


def save_experts(ex: dict, path) -> None:
    torch.save({k: {n: t.cpu() for n, t in m.state_dict().items()} for k, m in ex.items()}, path)


def load_experts(path) -> dict:
    """Rebuild the frozen experts from a state-dict checkpoint (shapes only; buffers come from the file)."""
    sd = torch.load(path, map_location="cpu")
    ex = {"veh": VehicleWM(np.zeros((2, 18)), np.zeros((2, 7)), np.zeros((2, 4))),
          "br": BridgeGraphWM(np.zeros((2, 6))),
          "bat": BatteryProgram(np.zeros(3), np.zeros(3))}
    for k, m in ex.items():
        m.load_state_dict(sd[k])
        m.to(DEV).eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return ex
