"""Pairwise datasets: each connection is measured on its own rig, never in a full joint trip.

vb  vehicle -> bridge  : the vehicle crosses an instrumented test bridge on external power.
                         Observed: bridge utilisation (log, strain gauges).
ve  vehicle -> battery : dynamometer drive without a bridge, battery far from its limits.
                         Observed: SoC consumed per hour (log, battery management system).
ev  battery -> vehicle : drive with the pack held at a given SoC.
                         Observed: actual vehicle speed (km/h / 100).
Every unit (one vehicle) is tested under two interventions (suffix 0 and 1): one cargo item toggled or
the speed changed (vb, ve), or two SoC levels (ev). The two tests of a unit share its hidden spring variation.
"""
from __future__ import annotations

import numpy as np

from . import simulator as E
from .experts import veh_context_features


def _speed_pair(v0, rng):
    d = rng.choice([-1, 1], len(v0)) * rng.uniform(10, 25, len(v0))
    v1 = v0 + d
    v1 = np.where((v1 < 30) | (v1 > 95), v0 - d, v1)
    return np.clip(v1, 30, 95)


def _pair_actions(n, rng):
    mask0 = (rng.random((n, E.N_ITEMS)) < 0.6).astype(float)
    v0 = rng.choice(E.SPEEDS, n)
    mask1 = mask0.copy()
    kind = rng.random(n) < 0.5  # True: cargo intervention, False: speed intervention
    j = rng.integers(0, E.N_ITEMS, n)
    mask1[np.arange(n), j] = np.where(kind, 1 - mask0[np.arange(n), j], mask0[np.arange(n), j])
    v1 = np.where(kind, v0, _speed_pair(v0, rng))
    return mask0, v0, mask1, v1


def make_vb(n, rng):
    c = E.sample_contexts(n, rng)
    m0, v0, m1, v1 = _pair_actions(n, rng)
    rec = {"xc": veh_context_features(c, rng), "S": c["S"], "d": c["d"], "Mcap_eff": c["Mcap"] * c["integ"]}
    for tag, m, v in (("0", m0, v0), ("1", m1, v1)):
        M = E.midspan_moment(c, *E.axle_loads(c, m), E.dyn_factor(v))
        rec["mask" + tag], rec["v" + tag] = m, v
        rec["y" + tag] = np.log(M / rec["Mcap_eff"] * (1 + rng.normal(0, 0.01, n)))
    return rec


def make_ve(n, rng):
    c = E.sample_contexts(n, rng)
    m0, v0, m1, v1 = _pair_actions(n, rng)
    grade = rng.uniform(0, 0.04, n)
    rec = {"xc": veh_context_features(c, rng), "grade": grade, "kwh": c["kwh"], "T": c["T"]}
    for tag, m, v in (("0", m0, v0), ("1", m1, v1)):
        mass = c["m0"] + (m * c["item_m"]).sum(-1)
        rate = E.soc_rate(E.elec_power(c, mass, v, grade), c["kwh"], c["T"]) * (1 + rng.normal(0, 0.01, n))
        rec["mask" + tag], rec["v" + tag] = m, v
        rec["y" + tag] = np.log(rate)
    return rec


def make_ev(n, rng):
    c = E.sample_contexts(n, rng)
    mask = (rng.random((n, E.N_ITEMS)) < 0.6).astype(float)
    v = rng.choice(E.SPEEDS, n)
    grade = rng.uniform(0, 0.04, n)
    s0 = np.clip(rng.uniform(0.03, 0.45, n), 0.02, 1.0)
    s1 = np.clip(s0 + rng.choice([-1, 1], n) * rng.uniform(0.03, 0.15, n), 0.02, 1.0)
    rec = {"xc": veh_context_features(c, rng), "grade": grade, "kwh": c["kwh"], "T": c["T"], "mask": mask, "v": v}
    mass = c["m0"] + (mask * c["item_m"]).sum(-1)
    for tag, s in (("0", s0), ("1", s1)):
        va = E.speed_under_cap(c, mass, v, grade, E.allowed_crate(s, c["T"]) * c["kwh"])
        rec["soc" + tag] = s
        rec["y" + tag] = va / 100.0 * (1 + rng.normal(0, 0.005, n))
    return rec


MAKERS = {"vb": make_vb, "ve": make_ve, "ev": make_ev}
EDGES = ("vb", "ve", "ev")


def take(rec, idx):
    return {k: v[idx] for k, v in rec.items()}
