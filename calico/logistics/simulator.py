"""Hidden ground-truth simulator of the coupled-logistics domain.

A truck carries up to four items, may reinforce a bridge or take a detour, and chooses a speed (144 plans).
Three mechanisms interact during a trip:

    vehicle (mass, speed, power cap)  -> dynamic axle loads, electric power, actual speed
    bridge  (axle loads, capacity)    -> utilisation -> collapse probability
    battery (power demand, SoC, temp) -> SoC trajectory, allowed power (derating)

The experts never see this module. It only provides their local training data, the pairwise
datasets of each connection and the true return of every plan for evaluation.
Units: mass t, force kN, speed km/h, distance km, energy kWh, power kW, time h.
"""
from __future__ import annotations

import numpy as np

G = 9.81
N_ITEMS = 4
SPEEDS = np.array([50.0, 70.0, 90.0])
K_STEPS = 10                        # trip segments
BRIDGE_STEP = 4                     # the bridge is crossed in this segment of the bridge route
REPAIR_TIME, REPAIR_KWH, REPAIR_GAIN = 0.12, 3.0, 1.35
COLLAPSE_PENALTY = 3.0
SENSOR_GAIN, SENSOR_OFFSET = 1.08, 2.5   # suspension-sensor calibration (fleet-wide, undocumented)


# ---------------------------------------------------------------- contexts
def sample_contexts(n: int, rng: np.random.Generator) -> dict:
    """Task contexts. `k_eps` is the hidden per-vehicle spring variation that no expert observes."""
    c = {}
    c["m0"] = rng.uniform(3.0, 7.0, n)
    c["ff0"] = rng.uniform(0.50, 0.62, n)          # empty-truck front weight fraction
    c["d"] = rng.uniform(3.5, 6.0, n)              # axle spacing m
    c["k_nom"] = rng.uniform(0.8, 1.6, n)          # documented spring rate kN/mm
    c["k_eps"] = rng.uniform(-0.12, 0.12, n)       # hidden unit-to-unit spring variation
    c["CdA"] = rng.uniform(3.0, 6.0, n)
    c["Crr"] = rng.uniform(0.006, 0.012, n)
    c["eta"] = rng.uniform(0.82, 0.93, n)
    c["Pmax"] = rng.uniform(150.0, 350.0, n)
    c["item_m"] = rng.uniform(0.3, 2.8, (n, N_ITEMS))
    c["item_v"] = rng.uniform(1.0, 5.0, (n, N_ITEMS))
    c["item_p"] = rng.uniform(0.0, 1.0, (n, N_ITEMS))
    c["kwh"] = rng.uniform(60.0, 160.0, n)
    c["T"] = rng.uniform(-15.0, 35.0, n)
    c["soc0"] = rng.uniform(0.25, 0.9, n)
    c["Lb"] = rng.uniform(15.0, 35.0, n)
    c["detour"] = rng.uniform(1.3, 2.0, n)
    c["grade_b"] = rng.uniform(0.0, 0.04, n)
    c["grade_d"] = rng.uniform(0.0, 0.03, n)
    c["S"] = rng.uniform(15.0, 40.0, n)            # bridge span m
    c["integ"] = rng.uniform(0.75, 1.0, n)
    # rated capacity (midspan moment, kNm) placed so that it binds for some plans
    full = np.ones((n, N_ITEMS))
    m_hi = midspan_moment(c, *axle_loads(c, full), dyn_factor(np.full(n, 90.0)))
    m_lo = midspan_moment(c, *axle_loads(c, np.zeros((n, N_ITEMS))), dyn_factor(np.full(n, 50.0)))
    q = rng.uniform(0.15, 1.05, n)
    c["Mcap"] = (m_lo + q * (m_hi - m_lo)) / c["integ"]
    c["deadline"] = c["Lb"] / 70.0 * rng.uniform(1.0, 1.9, n)
    return c


# ---------------------------------------------------------------- plans
def all_plans() -> np.ndarray:
    """Plan table, rows = (mask0..3, speed, route, repair); route 0 = bridge, 1 = detour."""
    rows = []
    for m in range(16):
        bits = [(m >> i) & 1 for i in range(N_ITEMS)]
        for v in SPEEDS:
            for route, rep in ((0, 0), (0, 1), (1, 0)):
                rows.append(bits + [v, route, rep])
    return np.array(rows, dtype=float)


PLANS = all_plans()  # (144, 7)


# ---------------------------------------------------------------- vehicle mechanism
def dyn_factor(v):
    return 1.0 + 0.002 * v + 0.00003 * v ** 2


def axle_loads(c, mask):
    """Static front/rear axle loads (kN) for a loaded-item mask (n, 4)."""
    m = c["m0"] + (mask * c["item_m"]).sum(-1)
    rear = c["m0"] * (1 - c["ff0"]) + (mask * c["item_m"] * (0.25 + 0.7 * c["item_p"])).sum(-1)
    return G * (m - rear), G * rear


def spring_mm(F, c):
    k = c["k_nom"] * (1 + c["k_eps"])
    return F / k * (1 - 0.2 * np.tanh(F / 100.0))


def susp_reading(F, c, rng=None, noise=0.0):
    r = SENSOR_GAIN * spring_mm(F, c) + SENSOR_OFFSET
    if rng is not None and noise > 0:
        r = r + rng.normal(0, noise, np.shape(r))
    return r


def elec_power(c, mass, v, grade):
    """Electric power (kW) at speed v (km/h) on a rolling grade."""
    vms = v / 3.6
    F = mass * 1000 * G * (c["Crr"] + 0.2 * grade) + 0.5 * 1.225 * c["CdA"] * vms ** 2
    return F * vms / 1000.0 / c["eta"] + 2.0


def speed_under_cap(c, mass, v_cmd, grade, cap):
    """Largest v <= v_cmd with elec_power <= cap (vectorised bisection)."""
    cap = np.minimum(cap, c["Pmax"])
    ok = elec_power(c, mass, v_cmd, grade) <= cap
    lo, hi = np.full_like(v_cmd, 5.0), v_cmd.copy()
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        good = elec_power(c, mass, mid, grade) <= cap
        lo = np.where(good, mid, lo)
        hi = np.where(good, hi, mid)
    return np.where(ok, v_cmd, lo)


# ---------------------------------------------------------------- bridge mechanism
def midspan_moment(c, Ff, Fr, daf, S=None, d=None):
    S = c["S"] if S is None else S
    d = c["d"] if d is None else d
    xs = np.linspace(0, 1, 65)[None, :] * (S + d)[:, None]

    def infl(y):
        y = np.clip(y, 0, S[:, None])
        return np.minimum(y, S[:, None] - y) / 2.0

    M = (Ff * daf)[:, None] * infl(xs) + (Fr * daf)[:, None] * infl(xs - d[:, None])
    return M.max(1)


def p_collapse(u):
    return 1.0 / (1.0 + np.exp(-(u - 1.0) / 0.04))


# ---------------------------------------------------------------- battery mechanism
def f_temp(T):
    return 1 - 0.008 * np.maximum(0, 15 - T) - 0.003 * np.maximum(0, T - 30)


def f_rate(C):
    return 1 - 0.12 * np.maximum(0, C - 0.5)


def soc_rate(P, kwh, T):
    """SoC consumed per hour at power P."""
    C = P / kwh
    return C / (f_temp(T) * f_rate(C))


def allowed_crate(soc, T):
    """Battery management: allowed discharge C-rate as a function of SoC and temperature."""
    base = 0.25 + 2.2 * np.maximum(0, soc - 0.12)
    cold = 1 - 0.015 * np.maximum(0, 5 - T)
    return np.clip(base * cold, 0.1, 3.0)


# ---------------------------------------------------------------- full trip (ground truth)
def rollout_truth(c: dict, plan: np.ndarray) -> dict:
    """Simulate one trip per context. plan: (n, 7) rows of the PLANS table."""
    n = len(c["m0"])
    mask, v_cmd, route, rep = plan[:, :4], plan[:, 4], plan[:, 5], plan[:, 6]
    mass = c["m0"] + (mask * c["item_m"]).sum(-1)
    Ff, Fr = axle_loads(c, mask)
    L = np.where(route == 0, c["Lb"], c["Lb"] * c["detour"])
    grade = np.where(route == 0, c["grade_b"], c["grade_d"])
    seg = L / K_STEPS
    soc = c["soc0"] - rep * REPAIR_KWH / c["kwh"]
    t = rep * REPAIR_TIME
    stranded = np.zeros(n, bool)
    v_bridge = v_cmd.copy()
    for k in range(K_STEPS):
        cap = allowed_crate(soc, c["T"]) * c["kwh"]
        v = speed_under_cap(c, mass, v_cmd, grade, cap)
        P = elec_power(c, mass, v, grade)
        dt = seg / v
        soc = soc - soc_rate(P, c["kwh"], c["T"]) * dt
        t = t + dt
        stranded |= soc < 0.02
        if k == BRIDGE_STEP:
            v_bridge = v
    u = midspan_moment(c, Ff, Fr, dyn_factor(v_bridge)) / (c["Mcap"] * c["integ"] * np.where(rep == 1, REPAIR_GAIN, 1.0))
    pc = np.where(route == 0, p_collapse(u), 0.0)
    ok = (~stranded) & (t <= c["deadline"])
    value = (mask * c["item_v"]).sum(-1)
    R = (1 - pc) * ok * value - pc * COLLAPSE_PENALTY
    return dict(R=R, ok=ok, pc=pc)


def evaluate_all_plans(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """True expected return and success indicator of every plan, each (n, 144)."""
    n = len(c["m0"])
    R, ok = np.zeros((n, len(PLANS))), np.zeros((n, len(PLANS)))
    for j, p in enumerate(PLANS):
        o = rollout_truth(c, np.repeat(p[None], n, 0))
        R[:, j], ok[:, j] = o["R"], o["ok"]
    return R, ok
