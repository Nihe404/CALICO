"""Shared torch helpers: device, tensor conversion, MLPs, input normalisation and a small trainer."""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

DEV = torch.device(os.environ.get("CALICO_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


def T(x) -> torch.Tensor:
    """numpy array (or scalar) -> float32 tensor on DEV."""
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def mlp(i: int, o: int, h: int = 256, n: int = 3, act=nn.SiLU) -> nn.Sequential:
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Norm(nn.Module):
    """Fixed affine normalisation with statistics taken from the training inputs."""

    def __init__(self, x: np.ndarray):
        super().__init__()
        self.register_buffer("mu", torch.tensor(x.mean(0), dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(x.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, x):
        return (x - self.mu) / self.sd

    def inv(self, y):
        return y * self.sd + self.mu


def fit(model, X, Y, epochs=60, bs=1024, lr=2e-3, wd=1e-5):
    """Mini-batch AdamW with a one-cycle schedule on a mean-squared error."""
    model.to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    steps = epochs * max(1, n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for b in range(max(1, n // bs)):
            idx = perm[b * bs:(b + 1) * bs]
            loss = ((model(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model
