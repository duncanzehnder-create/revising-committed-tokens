"""Keyed random numbers.

Every random draw is keyed by a tuple of labels and integers, hashed with SHA-256, so two methods run with the same keys
share their random numbers (common random numbers), which is how matched comparisons are made. A sample's sampler and
re-solve noise (``RowNoise``) depends only on its own id. PRR's probe noise and block tie-break are keyed by the cycle,
the batch index (when given) and the row's position in its batch (see ``prr.loop.Keys``), so they also depend on how
samples are batched.

The default labels (``u28-noise``, and the prefixes and phases set in ``scripts/``) are the ones the paper's runs used,
kept so that the scripts regenerate the paper's samples.
"""
from __future__ import annotations

import hashlib

import torch


def keyed(*items) -> int:
    """A 63-bit seed from any sequence of printable items."""
    digest = hashlib.sha256("|".join(map(str, items)).encode()).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


class RowNoise:
    """Fresh Gaussian noise for every row and every round.

    Row ``i`` at round ``r`` draws from a generator seeded with ``keyed(label, seed, ids[i], phase, r)``, so each sample
    (identified by ``ids[i]``) has its own stream whatever batch it is run in. ``next()`` returns a ``(B, L, V)`` tensor
    and advances the round.
    """

    def __init__(self, ids, seed: int, phase: str, shape, device, dtype=torch.float32, label: str = "u28-noise"):
        self.ids = [int(i) for i in ids]
        self.seed, self.phase, self.label = int(seed), str(phase), str(label)
        self.shape = tuple(int(s) for s in shape)
        assert self.shape[0] == len(self.ids), "one id per row"
        self.device, self.dtype = torch.device(device), dtype
        self.round = 0

    def next(self) -> torch.Tensor:
        rows = []
        for i in self.ids:
            g = torch.Generator(device=self.device).manual_seed(keyed(self.label, self.seed, i, self.phase, self.round))
            rows.append(torch.randn(self.shape[1:], generator=g, device=self.device, dtype=self.dtype))
        self.round += 1
        return torch.stack(rows)


def shared_noise(key: tuple, length: int, vocab: int, device, dtype=torch.float32) -> torch.Tensor:
    """One ``(L, V)`` Gaussian tensor keyed by ``key``, shared by every row and block of a probe call."""
    g = torch.Generator(device=torch.device(device)).manual_seed(keyed(*key))
    return torch.randn((length, vocab), generator=g, device=torch.device(device), dtype=dtype)
