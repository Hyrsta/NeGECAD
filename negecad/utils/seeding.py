"""Seeding for reproducible input draws."""

import random

import numpy as np
import torch
from torch.utils.data import Dataset

_SEED_MODULUS = 2**31 - 1


def seed_all(seed: int) -> None:
    """Seed NumPy, Python ``random`` and torch."""
    seed = int(seed) % _SEED_MODULUS
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


class SeededDataset(Dataset):
    """Seed the global random state with ``seed + index`` before each item is read.

    An item then gives the same draw whatever the number of DataLoader workers, the batch size
    or the order of the workers. The copies of a dataset in ``ConcatDataset([dataset] * n)`` have
    different indices, so each copy gets its own draw.
    """

    def __init__(self, base: Dataset, seed: int):
        self.base = base
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        seed_all(self.seed + index)
        return self.base[index]
