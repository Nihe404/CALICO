<h1 align="center">CALICO</h1>

<h3 align="center">Why Planning Agents Become Overconfident When Composing Heterogeneous World Models</h3>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/Nihe404/CALICO"><img src="https://img.shields.io/badge/Code-GitHub-181717.svg" alt="Code"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg" alt="PyTorch 2.1+">
</p>

<p align="left">
Planning agents increasingly compose separately trained <b>heterogeneous world models</b>, each specialising in one mechanism and connected to the others by learned interfaces.
Composing them through point predictions makes the planner <b>overconfident</b>: hidden factors that no expert observes leave a residual error at every connection, even when the interface is perfect, and search selects exactly the plans whose failure risk this residual hides.
<b>CALICO</b> (pairwise-<b>cali</b>brated distributional <b>co</b>mposition) calibrates the error of each connection from pairwise data alone and propagates these errors through the frozen experts with Monte Carlo rollouts, so every plan is scored by its expected return and failure probability.
</p>

<p align="center">
  <img src="assets/framework.png" alt="CALICO overview" width="100%">
</p>

---

## 🔍 What this repository reproduces

The two settings of the paper's main results (Table 2) that carry the central claim, one simulated and one on real data, with the three methods compared there:

| Setting | Experts | Pairwise data | Decision |
|---|---|---|---|
| **Coupled logistics** (simulated) | neural vehicle model, graph bridge model, fitted battery program | three rigs, 1024 units each | choose cargo, speed, route and repair among 144 plans |
| **Kelmarsh wind farm** (real SCADA) | learned upstream→downstream wind interface, fitted power curve | separate days for each connection | commit one of K power levels for the next 10 minutes |

| Method | Logistics regret ↓ | Logistics over-confidence (pp) | Wind regret ↓ | Wind over-confidence (pp) |
|---|---:|---:|---:|---:|
| Point composition | 0.942 | +8.6 | 0.649 | +40.1 |
| Per-expert residuals | 0.512 | +2.0 | 0.283 | +10.4 |
| **CALICO (ours)** | **0.498** | **+0.5** | **0.242** | **+0.2** |

Over-confidence is the predicted minus the realised success rate of the chosen plan (percentage points, ideal 0). Values are means over five expert seeds (logistics) or five random day splits (wind, K = 50). The code in this repository reproduces these numbers exactly.

<p align="center">
  <img src="assets/regret_vs_K.png" alt="Wind regret against the number of candidate plans" width="46%">
</p>

As search considers more candidate commitments, point composition loses more and more to the hidden residual, whereas CALICO stays close to the best plan.

## 📦 Installation

```bash
git clone https://github.com/Nihe404/CALICO.git && cd CALICO
pip install -e .            # numpy, scipy, torch, scikit-learn, pandas, matplotlib
```

A GPU is used automatically when available (`CALICO_DEVICE=cpu` forces the CPU). The wind experiment runs on the CPU.

## 🚚 Coupled logistics

The trained experts of all five seeds are included in `checkpoints/`, so no training is needed.

```bash
for s in 0 1 2 3 4; do python -m calico.logistics.run --seed $s; done
```

Each seed generates the three pairwise datasets, calibrates every connection (cross-fitting, four level bins, persistence), and evaluates point composition, per-expert residuals and CALICO on 2000 unseen tasks. One seed takes about 7 minutes on a single GPU.

<details>
<summary>Retrain the experts</summary>

```bash
python -m calico.logistics.train_experts --seeds 0 1 2 3 4
```

The experts are trained only on their own local data (vehicle 200k samples, bridge 150k load tests, battery 20k bench measurements). GPU kernels are not bit-wise deterministic, so retrained experts give numbers close to, but not identical with, the released checkpoints.

</details>

## 🌬️ Kelmarsh wind farm

Download the public SCADA data (Zenodo [16807551](https://doi.org/10.5281/zenodo.16807551), CC-BY-4.0; 311 MB, checksum verified), then run the five day splits:

```bash
python -m calico.wind.download
for s in 0 1 2 3 4; do python -m calico.wind.run --seed $s; done
```

Four nearest-neighbour turbine pairs are used. The interface (upstream measurements → downstream wind speed) and the downstream power curve are each fitted on their own days, and the test days use upstream measurements only. One split takes about 2 minutes on a CPU.

## 📊 Results table

```bash
python -m calico.report
```

prints the table above from `results/` and writes `results/table.md` and `results/regret_vs_K.png`.

## 🗂️ Repository structure

```
calico/
├── common.py                 # device, MLPs, normalisation, trainer
├── logistics/
│   ├── simulator.py          # hidden ground truth (never seen by the experts)
│   ├── experts.py            # vehicle, bridge and battery experts, checkpoint I/O
│   ├── rigs.py               # pairwise datasets of the three connections
│   ├── interfaces.py         # learned interfaces, trained through the frozen downstream expert
│   ├── calibration.py        # Step 1: cross-fitted, level-binned connection errors and persistence
│   ├── composition.py        # Step 2: Monte Carlo propagation and plan scoring
│   ├── run.py                # experiment
│   └── train_experts.py
├── wind/
│   ├── download.py           # Kelmarsh SCADA from Zenodo
│   └── run.py                # interface, power curve, calibration and decisions
└── report.py                 # table and figure
checkpoints/                  # logistics experts, seeds 0-4
```

## Citation

```bibtex
@article{xie2026calico,
  title  = {{CALICO}: Why Planning Agents Become Overconfident When Composing Heterogeneous World Models},
  author = {Hengjie Xie and Qiang Chen and Hui Liu and Yi Xin and Hao Guo and Xiu Su and Yi Chen},
  year   = {2026},
}
```
