"""Aggregate the per-seed results into the logistics and wind columns of Table 2 and plot regret against K.

    python -m calico.report                         # reads results/, writes results/table.md and results/regret_vs_K.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"point": "Point composition", "per_expert": "Per-expert residuals", "calico": "CALICO (ours)"}
PAIRS = ("T1to3", "T2to3", "T4to6", "T5to6")


def logistics(files):
    D = [dict(np.load(f)) for f in files]
    reg = {m: np.mean([d[f"{m}_regret"].mean() for d in D]) for m in METHODS}
    oc = {m: np.mean([100 * (d[f"{m}_pred_ok"].mean() - d[f"{m}_true_ok"].mean()) for d in D]) for m in METHODS}
    return reg, oc


def wind(files, K=50):
    D = [dict(np.load(f)) for f in files]
    reg = {m: np.mean([np.mean([d[f"{p}_K{K}_{m}_regret"].mean() for p in PAIRS]) for d in D]) for m in METHODS}
    oc = {m: np.mean([100 * np.mean([d[f"{p}_K{K}_{m}_short"].mean() - d[f"{p}_K{K}_{m}_pshort"].mean() for p in PAIRS]) for d in D]) for m in METHODS}
    return reg, oc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    out = Path(a.results)
    cols = {}
    if files := sorted(out.glob("logistics_s*.npz")):
        cols[f"Logistics ({len(files)} seeds)"] = logistics(files)
    if wfiles := sorted(out.glob("wind_s*.npz")):
        cols[f"Wind farm ({len(wfiles)} splits)"] = wind(wfiles)
    if not cols:
        raise SystemExit(f"no results in {out}; run calico.logistics.run or calico.wind.run first")
    lines = ["| Method | " + " | ".join(f"{c} regret ↓ | over-confidence (pp) → 0" for c in cols) + " |",
             "|---|" + "---:|---:|" * len(cols)]
    for m, name in METHODS.items():
        cells = [f"{reg[m]:.3f} | {oc[m]:+.1f}" for reg, oc in cols.values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    (out / "table.md").write_text(table + "\n")

    if wfiles:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Ks = (5, 10, 20, 50, 100)
        style = {"point": ("#7b8794", "s", "--"), "per_expert": ("#d9822b", "^", "-."), "calico": ("#a33b2b", "D", "-")}
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        for m, name in METHODS.items():
            y = [wind(wfiles, K)[0][m] for K in Ks]
            c, mk, ls = style[m]
            ax.plot(Ks, y, color=c, marker=mk, ls=ls, lw=1.6, ms=5, label=name)
        ax.set_xscale("log")
        ax.set_xticks(Ks, [str(k) for k in Ks])
        ax.set_xlabel("number of candidate plans $K$")
        ax.set_ylabel("regret (MW)")
        ax.set_title("Kelmarsh wind farm", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "regret_vs_K.png", dpi=200)
        print(f"wrote {out / 'table.md'} and {out / 'regret_vs_K.png'}")


if __name__ == "__main__":
    main()
