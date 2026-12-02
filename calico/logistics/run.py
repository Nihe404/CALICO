"""Coupled logistics: regret and over-confidence of point composition, per-expert residuals and CALICO.

    python -m calico.logistics.run --seed 0            # one expert seed, 2000 unseen tasks, 1024 units per rig

Writes results/logistics_s{seed}.npz with, for every method, the regret of the chosen plan on each task and the
predicted and realised success of that plan.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import rigs
from . import simulator as E
from .calibration import calibrate_edge, local_stats
from .composition import plan_scores
from .experts import load_experts

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=2000, help="unseen joint tasks used for evaluation")
    ap.add_argument("--n_units", type=int, default=1024, help="units per pairwise rig")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    t0 = time.time()
    ex = load_experts(Path(a.ckpt) / f"logistics_experts_s{a.seed}.pt")
    ctx = E.sample_contexts(a.n_tasks, np.random.default_rng(9000 + a.seed))
    R_true, ok_true = E.evaluate_all_plans(ctx)

    rng = np.random.default_rng(31 * a.seed + a.n_units)
    data = {k: rigs.MAKERS[k](a.n_units, rng) for k in rigs.EDGES}
    ifaces, laws = {}, {}
    for k in rigs.EDGES:
        ifaces[k], laws[k] = calibrate_edge(k, data[k], ex, seed=a.seed)

    methods = {"point": None, "per_expert": local_stats(ex, seed=a.seed), "calico": laws}
    res = {}
    rows = np.arange(a.n_tasks)
    for name, law in methods.items():
        R_pred, ok_pred = plan_scores(ctx, ex, ifaces, law, seed=a.seed)
        ch = R_pred.argmax(1)
        res[f"{name}_regret"] = R_true.max(1) - R_true[rows, ch]
        res[f"{name}_pred_ok"], res[f"{name}_true_ok"] = ok_pred[rows, ch], ok_true[rows, ch]
        oc = 100 * (res[f"{name}_pred_ok"].mean() - res[f"{name}_true_ok"].mean())
        print(f"seed {a.seed} {name:10s} regret {res[f'{name}_regret'].mean():.3f}  over-confidence {oc:+5.1f} pp  "
              f"({time.time() - t0:.0f}s)", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"logistics_s{a.seed}.npz", **res)


if __name__ == "__main__":
    main()
