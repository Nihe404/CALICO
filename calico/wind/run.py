"""Real wind farm (Kelmarsh, six Senvion MM92 turbines, 10-min SCADA, 2019).

Composition: upstream turbine measurements -> learned interface (MLP) -> downstream nacelle wind speed
-> downstream power-curve program (fitted logistic) -> downstream power.
Pairwise data: the interface is trained and cross-fitted on "rig 1" days, where the downstream wind speed was
measured; the power curve is fitted and cross-fitted on "rig 2" days. Test days use upstream measurements only.
Decision: commit one of K power levels in (0, rated] for the next 10 minutes. The reward is the committed power if
the realised power reaches it and -2 x the committed power otherwise. The realised power gives the counterfactual
reward of every level, so the regret of each method is exact.

    python -m calico.wind.run --seed 0             # five seeds = five random day splits in the paper

Writes results/wind_s{seed}.npz with, for each turbine pair, K and method, the regret on every test interval and
the realised and predicted shortfall of the chosen commitment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RATED, PENALTY, M, N_BINS = 2050.0, 2.0, 300, 4
KS = (5, 10, 20, 50, 100)
PAIRS = ((1, 3), (4, 6), (2, 3), (5, 6))        # (upstream, downstream) nearest-neighbour turbines
COLS = {"Wind speed (m/s)": "v", "Wind speed, Standard deviation (m/s)": "vsd", "Wind direction (°)": "dir", "Power (kW)": "p"}


def power_curve(v, v0, s):
    return RATED / (1 + np.exp(-(v - v0) / s))


def load(data_dir):
    T = {}
    for k in range(1, 7):
        f = next(Path(data_dir).glob(f"Turbine_Data_Kelmarsh_{k}_*.csv"))
        x = pd.read_csv(f, skiprows=9, usecols=["# Date and time"] + list(COLS)).rename(columns=COLS | {"# Date and time": "t"})
        T[k] = x.set_index("t")
    return T


def binned(r, level, n_bins):
    edges = np.quantile(level, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.digitize(level, edges)
    return edges, np.array([r[b == j].mean() for j in range(n_bins)]), np.array([r[b == j].std() for j in range(n_bins)])


def run_pair(T, up, dn, seed):
    X = T[up].join(T[dn], lsuffix="_u", rsuffix="_d", how="inner").dropna()
    X = X[(X.p_d > 5) & (X.p_u > 5) & (X.v_d > 0.5) & (X.v_u > 0.5)]          # drop stops and curtailment
    day = pd.to_datetime(X.index).dayofyear.values
    g = np.random.default_rng(seed * 10 + up)
    days = g.permutation(np.unique(day))
    role = {d: (1 if i < .35 * len(days) else 2 if i < .7 * len(days) else 3) for i, d in enumerate(days)}
    R_ = np.array([role[d] for d in day])
    i1, i2, it = (np.where(R_ == r)[0] for r in (1, 2, 3))

    def feat(idx):
        return np.c_[X.v_u.values[idx], X.vsd_u.values[idx], np.sin(np.radians(X.dir_u.values[idx])), np.cos(np.radians(X.dir_u.values[idx]))]

    sc = StandardScaler().fit(feat(i1))
    lv = np.log(X.v_d.values)

    def fit_interface(idx, s):
        return MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=400, early_stopping=True, random_state=s).fit(sc.transform(feat(idx)), lv[idx])

    # Step 1a: connection error of the interface, cross-fitted on rig-1 days and binned by the predicted level
    folds = np.array_split(g.permutation(i1), 4)
    pos = {v: k for k, v in enumerate(i1)}
    r1, q1 = np.zeros(len(i1)), np.zeros(len(i1))
    for k in range(4):
        te = folds[k]
        q = fit_interface(np.setdiff1d(i1, te), seed + k).predict(sc.transform(feat(te)))
        r1[[pos[v] for v in te]], q1[[pos[v] for v in te]] = lv[te] - q, q
    interface = fit_interface(i1, seed)
    e1, mu1, s1 = binned(r1, q1, N_BINS)

    # Step 1b: error of the downstream power curve, cross-fitted on rig-2 days and binned by the predicted power
    vd2, pd2 = X.v_d.values[i2], X.p_d.values[i2]
    th, _ = curve_fit(power_curve, vd2, pd2, p0=(9, 1.2), maxfev=20000)
    folds2 = np.array_split(g.permutation(np.arange(len(i2))), 4)
    r2 = np.zeros(len(i2))
    for k in range(4):
        te = folds2[k]
        tr = np.setdiff1d(np.arange(len(i2)), te)
        th_k, _ = curve_fit(power_curve, vd2[tr], pd2[tr], p0=th, maxfev=20000)
        r2[te] = pd2[te] - power_curve(vd2[te], *th_k)
    e2, mu2, s2 = binned(r2, power_curve(vd2, *th), N_BINS)

    # Step 2: Monte Carlo composition on the test days
    vh = np.exp(interface.predict(sc.transform(feat(it))))
    P = X.p_d.values[it]
    nT = len(it)
    gg = np.random.default_rng(seed * 7 + dn)
    bh = np.digitize(np.log(vh), e1)

    def samples(connection_error):
        z1, z2 = gg.standard_normal((nT, M)), gg.standard_normal((nT, M))
        v = vh[:, None] * (np.exp(mu1[bh][:, None] + s1[bh][:, None] * z1) if connection_error else 1.0)
        base = power_curve(v, *th)
        b = np.digitize(base, e2)
        return np.clip(base + mu2[b] + s2[b] * z2, 0, RATED)

    preds = {"point": power_curve(vh, *th)[:, None], "per_expert": samples(False)}
    for _ in range(2):              # keeps the random stream of the paper runs (a variant not reported here)
        gg.standard_normal((nT, M))
    preds["calico"] = samples(True)

    res = {}
    for K in KS:
        C = np.linspace(0, RATED, K + 1)[1:]                                    # commitment levels
        R_true = np.where(P[:, None] >= C[None], C[None], -PENALTY * C[None]) / 1000.0
        for name, S in preds.items():
            ER = np.where(S[:, :, None] >= C[None, None], C[None, None], -PENALTY * C[None, None]).mean(1) / 1000.0
            ch = ER.argmax(1)
            key = f"T{up}to{dn}_K{K}_{name}"
            res[key + "_regret"] = (R_true.max(1) - R_true[np.arange(nT), ch]).astype(np.float32)
            res[key + "_short"] = (P < C[ch]).astype(np.float32)
            res[key + "_pshort"] = (S < C[ch][:, None]).mean(1).astype(np.float32)
    print(f"seed {seed} T{up}->T{dn}: {nT} test intervals, regret at K=50 " +
          ", ".join(f"{m} {res[f'T{up}to{dn}_K50_{m}_regret'].mean():.3f}" for m in preds), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(ROOT / "data" / "kelmarsh" / "scada2019"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    T = load(a.data)
    res = {}
    for up, dn in PAIRS:
        res.update(run_pair(T, up, dn, a.seed))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"wind_s{a.seed}.npz", **res)


if __name__ == "__main__":
    main()
