from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..constants import REQUIRED_VOLUME_FIELDS
from .grid import VoxelGrid


@dataclass(slots=True)
class LabeledGrid:
    """Versioned cell-centred material grid with generator-specific optional fields."""
    grid: VoxelGrid
    fields: dict[str, npt.NDArray[Any]]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        material = self.fields["material_id"]
        if material.shape != self.grid.shape or material.dtype != np.uint16:
            raise ValueError("material_id must be a uint16 scalar per grid cell")
        for key, values in self.fields.items():
            if values.shape[:3] != self.grid.shape or values.ndim not in (3,4):
                raise ValueError(f"Invalid shape for {key}: {values.shape}")
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite value in {key}")

    def summary(self) -> dict[str, Any]:
        ids, counts = np.unique(self.fields["material_id"], return_counts=True)
        return dict(shape=self.grid.shape, spacing=self.grid.spacing, origin=self.grid.origin,
                    fields=list(self.fields), cell_count=self.grid.cell_count,
                    volume_fractions={"by_material": {int(k): float(v/self.grid.cell_count)
                                            for k,v in zip(ids,counts)}})


@dataclass(slots=True)
class MicrostructureVolume:
    """Voxel fields plus geometry and provenance metadata.

    ``material_id`` is the scalar material matrix. Richer identity and
    orientation information remains in sidecar fields instead of being folded
    into artificial material numbers.
    """

    grid: VoxelGrid
    fields: dict[str, npt.NDArray[Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    @property
    def material_id(self) -> npt.NDArray[np.uint16]:
        return np.asarray(self.fields["material_id"], dtype=np.uint16)

    @property
    def orientation(self) -> npt.NDArray[np.float32]:
        return np.asarray(self.fields["orientation_e1"], dtype=np.float32)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.grid.shape

    def validate(self) -> None:
        missing = [name for name in REQUIRED_VOLUME_FIELDS if name not in self.fields]
        if missing:
            raise ValueError(f"missing required volume fields: {missing}")
        for name, values in self.fields.items():
            array = np.asarray(values)
            expected = self.grid.shape + ((3,) if name.startswith("orientation_") else ())
            if array.shape != expected:
                raise ValueError(f"field '{name}' has shape {array.shape}; expected {expected}")

    def _fractions(self, field: str, *, inside_only: bool) -> dict[int, float]:
        mask = np.asarray(self.fields["inside"], dtype=bool) if inside_only else np.ones(self.shape, bool)
        selected = np.asarray(self.fields[field])[mask]
        if selected.size == 0:
            return {}
        ids, counts = np.unique(selected, return_counts=True)
        return {int(value): float(count / selected.size) for value, count in zip(ids, counts, strict=True)}

    def volume_fractions(self, *, inside_only: bool = True) -> dict[int, float]:
        return self._fractions("material_id", inside_only=inside_only)

    def role_fractions(self, *, inside_only: bool = True) -> dict[int, float]:
        return self._fractions("role_id", inside_only=inside_only)

    def ply_fractions(self, *, inside_only: bool = True) -> dict[int, float]:
        return self._fractions("ply_id", inside_only=inside_only)

    def summary(self) -> dict[str, Any]:
        nonzero_orientation = np.linalg.norm(self.orientation, axis=-1) > 0
        return {
            "shape": self.grid.shape,
            "spacing": self.grid.spacing,
            "origin": self.grid.origin,
            "cell_count": self.grid.cell_count,
            "inside_cells": int(np.count_nonzero(self.fields["inside"])),
            "oriented_cells": int(np.count_nonzero(nonzero_orientation)),
            "volume_fractions": {
                "by_material": self.volume_fractions(),
                "by_role": self.role_fractions(),
                "by_ply": self.ply_fractions(),
            },
        }
