"""Datasets for six-outcome classical-shadow sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ShadowScan:
    """Flattened shadow samples and their conditioning parameters."""

    samples: np.ndarray
    gammas: np.ndarray
    unique_gammas: np.ndarray
    n: int


@dataclass(frozen=True)
class MultiNShadowData:
    """Padded shadow samples from multiple system sizes."""

    samples: np.ndarray
    gammas: np.ndarray
    ns: np.ndarray
    masks: np.ndarray
    unique_gammas: np.ndarray
    unique_ns: np.ndarray
    max_n: int


def load_shadow_scan(path: str | Path) -> ShadowScan:
    """Load one shadow `.npz` file and flatten gamma/sample axes."""

    data = np.load(path)
    samples = np.asarray(data["samples"], dtype=np.uint8)
    unique_gammas = np.asarray(data["gammas"], dtype=np.float32)

    if samples.ndim == 2:
        if unique_gammas.shape != (1,):
            raise ValueError("2D samples require exactly one gamma value")
        flat_samples = samples
        flat_gammas = np.full(samples.shape[0], unique_gammas[0], dtype=np.float32)
    elif samples.ndim == 3:
        if samples.shape[0] != unique_gammas.shape[0]:
            raise ValueError("first sample axis must match number of gammas")
        flat_samples = samples.reshape(-1, samples.shape[-1])
        flat_gammas = np.repeat(unique_gammas, samples.shape[1]).astype(np.float32)
    else:
        raise ValueError("samples must have shape (shots, N) or (num_gammas, shots, N)")

    if np.any(flat_samples >= 6):
        raise ValueError("samples contain tokens outside the six-outcome vocabulary")

    n = int(data["n"]) if "n" in data else int(flat_samples.shape[-1])
    if flat_samples.shape[-1] != n:
        raise ValueError("metadata n does not match sample sequence length")

    return ShadowScan(
        samples=np.ascontiguousarray(flat_samples),
        gammas=np.ascontiguousarray(flat_gammas),
        unique_gammas=unique_gammas,
        n=n,
    )


def load_multi_n_shadow_data(paths: list[str | Path]) -> MultiNShadowData:
    """Load several shadow `.npz` files and pad to the largest system size."""

    scans = [load_shadow_scan(path) for path in paths]
    if not scans:
        raise ValueError("at least one data path is required")

    max_n = max(scan.n for scan in scans)
    padded_samples = []
    masks = []
    gammas = []
    ns = []

    for scan in scans:
        count = scan.samples.shape[0]
        padded = np.full((count, max_n), 6, dtype=np.uint8)
        padded[:, : scan.n] = scan.samples
        mask = np.zeros((count, max_n), dtype=np.float32)
        mask[:, : scan.n] = 1.0

        padded_samples.append(padded)
        masks.append(mask)
        gammas.append(scan.gammas)
        ns.append(np.full(count, scan.n, dtype=np.int32))

    all_samples = np.concatenate(padded_samples, axis=0)
    all_masks = np.concatenate(masks, axis=0)
    all_gammas = np.concatenate(gammas, axis=0).astype(np.float32)
    all_ns = np.concatenate(ns, axis=0).astype(np.int32)

    return MultiNShadowData(
        samples=np.ascontiguousarray(all_samples),
        gammas=np.ascontiguousarray(all_gammas),
        ns=np.ascontiguousarray(all_ns),
        masks=np.ascontiguousarray(all_masks),
        unique_gammas=np.unique(all_gammas),
        unique_ns=np.unique(all_ns),
        max_n=max_n,
    )


def split_indices_by_gamma_and_n(
    gammas: np.ndarray,
    ns: np.ndarray,
    *,
    holdout_gammas: list[float] | None = None,
    holdout_ns: list[int] | None = None,
    val_fraction: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split samples, optionally holding out gamma values and system sizes."""

    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")

    all_indices = np.arange(gammas.shape[0])
    heldout_mask = np.zeros(gammas.shape[0], dtype=bool)

    if holdout_gammas:
        gamma_mask = np.zeros(gammas.shape[0], dtype=bool)
        for gamma in holdout_gammas:
            gamma_mask |= np.isclose(gammas, gamma, rtol=0.0, atol=1e-6)
        heldout_mask |= gamma_mask

    if holdout_ns:
        heldout_mask |= np.isin(ns, np.asarray(holdout_ns, dtype=np.int32))

    rng = np.random.default_rng(seed)
    candidate_indices = all_indices[~heldout_mask]
    rng.shuffle(candidate_indices)

    val_count = int(round(val_fraction * candidate_indices.shape[0]))
    val_indices = candidate_indices[:val_count]
    train_indices = candidate_indices[val_count:]
    heldout_indices = all_indices[heldout_mask]

    if train_indices.size == 0:
        raise ValueError("empty training split; reduce holdouts or val_fraction")

    return train_indices, val_indices, heldout_indices


def limit_indices(indices: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    """Return at most ``limit`` randomly selected indices."""

    if limit is None or indices.shape[0] <= limit:
        return indices
    rng = np.random.default_rng(seed)
    selected = rng.choice(indices, size=limit, replace=False)
    return np.asarray(selected, dtype=np.int64)


class MultiNShadowDataset:
    """Array-backed dataset returning padded ``(tokens, gamma, n, mask)`` batches."""

    def __init__(self, data: MultiNShadowData, indices: np.ndarray) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def batches(
        self,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_last: bool = False,
    ):
        rng = np.random.default_rng(seed)
        order = self.indices.copy()
        if shuffle:
            rng.shuffle(order)

        for start in range(0, order.shape[0], batch_size):
            batch_indices = order[start : start + batch_size]
            if drop_last and batch_indices.shape[0] < batch_size:
                continue
            yield (
                self.data.samples[batch_indices].astype(np.int32, copy=False),
                self.data.gammas[batch_indices].astype(np.float32, copy=False),
                self.data.ns[batch_indices].astype(np.float32, copy=False),
                self.data.masks[batch_indices].astype(np.float32, copy=False),
            )
