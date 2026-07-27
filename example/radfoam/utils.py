"""Train utilities (LR schedules, metrics) — same formulas as radfoam."""

from __future__ import annotations

import numpy as np
import torch


def psnr(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    mse = ((img1 - img2) ** 2).view(-1, img1.shape[-1]).mean(0, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def get_cosine_lr_func(
    lr_init: float,
    lr_final: float,
    warmup_steps: int = 0,
    max_steps: int = 10_000,
):
    def helper(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return lr_init * step / warmup_steps
        if step > max_steps:
            return 0.0
        lr_cos = lr_final + 0.5 * (lr_init - lr_final) * (
            1
            + np.cos(
                np.pi
                * (step - warmup_steps)
                / max(max_steps - warmup_steps, 1)
            )
        )
        return float(lr_cos)

    return helper
