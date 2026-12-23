"""State objects shared by the instrument-analysis interface."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Recording:
    """A recording or derived signal held by the GUI."""

    name: str
    path: str
    samples: np.ndarray
    sample_rate: float
    markers: list[tuple[str, str, float, float]] = field(default_factory=list)

    @property
    def mono(self) -> np.ndarray:
        return self.samples if self.samples.ndim == 1 else self.samples.mean(axis=1)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate
