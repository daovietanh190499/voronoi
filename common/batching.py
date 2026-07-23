"""Shuffled infinite batch fetcher (pure PyTorch — replaces radfoam.BatchFetcher)."""

from __future__ import annotations

import torch


class BatchFetcher:
    """Yield random batches from a flat tensor forever."""

    def __init__(
        self,
        data: torch.Tensor,
        batch_size: int,
        shuffle: bool = True,
        device: torch.device | None = None,
    ):
        self.data = data if device is None else data.to(device)
        self.n = int(self.data.shape[0])
        self.batch_size = int(batch_size) if batch_size > 0 else self.n
        self.shuffle = shuffle
        self._perm = None
        self._i = 0
        self._reshuffle()

    def _reshuffle(self) -> None:
        if self.shuffle:
            self._perm = torch.randperm(self.n, device=self.data.device)
        else:
            self._perm = torch.arange(self.n, device=self.data.device)
        self._i = 0

    def next(self):
        if self._i >= self.n:
            self._reshuffle()
        end = min(self._i + self.batch_size, self.n)
        idx = self._perm[self._i : end]
        self._i = end
        # If last partial batch and shuffle mode for train, reshuffle next time
        if end >= self.n and self.batch_size < self.n:
            # pad by wrapping
            need = self.batch_size - idx.numel()
            if need > 0:
                self._reshuffle()
                idx = torch.cat([idx, self._perm[:need]], dim=0)
                self._i = need
        return (self.data[idx],)
