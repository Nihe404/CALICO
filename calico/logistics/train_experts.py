"""Train the three local experts of the logistics domain (only needed to rebuild the released checkpoints).

    python -m calico.logistics.train_experts --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .experts import save_experts, train_all

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints"))
    a = ap.parse_args()
    Path(a.ckpt).mkdir(parents=True, exist_ok=True)
    for s in a.seeds:
        t0 = time.time()
        save_experts(train_all(s), Path(a.ckpt) / f"logistics_experts_s{s}.pt")
        print(f"seed {s}: experts saved ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
