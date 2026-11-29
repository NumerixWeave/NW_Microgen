from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(slots=True)
class SampledFields:
    material_id: npt.NDArray[np.uint16]
    ply_id: npt.NDArray[np.int16]
    role_id: npt.NDArray[np.uint8]
    instance_id: npt.NDArray[np.int32]
    orientation_e1: npt.NDArray[np.float32]
    orientation_e2: npt.NDArray[np.float32]
    fiber_volume_fraction: npt.NDArray[np.float32]
    inside: npt.NDArray[np.uint8]

    @classmethod
    def empty(cls, shape: tuple[int, ...], void_material_id: int) -> "SampledFields":
        return cls(
            material_id=np.full(shape, void_material_id, dtype=np.uint16),
            ply_id=np.full(shape, -1, dtype=np.int16),
            role_id=np.zeros(shape, dtype=np.uint8),
            instance_id=np.zeros(shape, dtype=np.int32),
            orientation_e1=np.zeros(shape + (3,), dtype=np.float32),
            orientation_e2=np.zeros(shape + (3,), dtype=np.float32),
            fiber_volume_fraction=np.zeros(shape, dtype=np.float32),
            inside=np.zeros(shape, dtype=np.uint8),
        )

    def as_dict(self) -> dict[str, npt.NDArray[np.generic]]:
        return {
            "material_id": self.material_id,
            "ply_id": self.ply_id,
            "role_id": self.role_id,
            "instance_id": self.instance_id,
            "orientation_e1": self.orientation_e1,
            "orientation_e2": self.orientation_e2,
            "fiber_volume_fraction": self.fiber_volume_fraction,
            "inside": self.inside,
        }
