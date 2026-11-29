from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class VoxelGrid:
    """Cartesian cell grid using ``(x, y, z)`` array ordering."""

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any(value <= 0 for value in self.shape):
            raise ValueError("shape must contain three positive cell counts")
        if len(self.spacing) != 3 or any(value <= 0 for value in self.spacing):
            raise ValueError("spacing must contain three positive values")
        if len(self.origin) != 3:
            raise ValueError("origin must contain three coordinates")

    @property
    def cell_count(self) -> int:
        return int(np.prod(self.shape))

    @property
    def bounds(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        return tuple(
            (self.origin[i], self.origin[i] + self.shape[i] * self.spacing[i])
            for i in range(3)
        )  # type: ignore[return-value]

    def axis_centers(self, axis: int) -> npt.NDArray[np.float64]:
        return self.origin[axis] + (np.arange(self.shape[axis], dtype=float) + 0.5) * self.spacing[axis]

    def axis_nodes(self, axis: int) -> npt.NDArray[np.float64]:
        return self.origin[axis] + np.arange(self.shape[axis] + 1, dtype=float) * self.spacing[axis]

    def center_chunks(
        self, chunk_size_x: int
    ) -> Iterator[tuple[slice, npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        if chunk_size_x < 1:
            raise ValueError("chunk_size_x must be positive")
        yc = self.axis_centers(1)
        zc = self.axis_centers(2)
        for start in range(0, self.shape[0], chunk_size_x):
            stop = min(start + chunk_size_x, self.shape[0])
            xc = self.axis_centers(0)[start:stop]
            x, y, z = np.meshgrid(xc, yc, zc, indexing="ij")
            yield slice(start, stop), x, y, z

    @classmethod
    def from_bounds(
        cls,
        bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
        spacing: tuple[float, float, float],
        padding_cells: int = 0,
    ) -> "VoxelGrid":
        if padding_cells < 0:
            raise ValueError("padding_cells cannot be negative")
        origin = tuple(bounds[i][0] - padding_cells * spacing[i] for i in range(3))
        shape = tuple(
            int(np.ceil((bounds[i][1] - bounds[i][0]) / spacing[i])) + 2 * padding_cells
            for i in range(3)
        )
        return cls(shape=shape, spacing=spacing, origin=origin)
