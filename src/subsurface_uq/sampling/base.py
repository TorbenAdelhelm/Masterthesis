from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

import numpy as np

Array = np.ndarray


@runtime_checkable
class PermeabilitySampler(Protocol):
    """Source of permeability batches shaped ``[B, H, W]``."""

    def __iter__(self) -> Iterator[Array]: ...

    def __len__(self) -> int: ...
