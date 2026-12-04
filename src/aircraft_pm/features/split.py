"""Engine-level holdout split. Rows from one engine never cross partitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class EngineSplit:
    train_engines: tuple[int, ...]
    validation_engines: tuple[int, ...]
    validation_fraction: float
    seed: int
    method: str = "numpy default_rng permutation of sorted unique engine ids"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def split_engines(
    engine_ids: np.ndarray, validation_fraction: float, seed: int
) -> EngineSplit:
    """Split unique engine IDs into train and validation sets deterministically."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    unique = np.sort(np.unique(engine_ids))
    if unique.size < 2:
        raise ValueError("need at least two engines to split")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = max(1, round(unique.size * validation_fraction))
    validation = np.sort(shuffled[:n_val])
    train = np.sort(shuffled[n_val:])
    overlap = set(map(int, train)) & set(map(int, validation))
    if overlap:  # defensive: the construction above cannot overlap
        raise AssertionError(f"engine leakage across partitions: {sorted(overlap)}")
    return EngineSplit(
        train_engines=tuple(int(e) for e in train),
        validation_engines=tuple(int(e) for e in validation),
        validation_fraction=validation_fraction,
        seed=seed,
    )
