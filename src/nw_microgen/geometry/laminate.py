from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..constants import Role
from ..core.fields import secondary_axis
from ..core.sampling import SampledFields
from ..models import LaminateSpec, MatrixLayerSpec, UDLayerSpec, WovenLayerSpec
from .weave import sample_woven_layer

if TYPE_CHECKING:  # pragma: no cover - a runtime import would cycle
    from .stochastic import SiliconField


@dataclass(frozen=True, slots=True)
class LaminateSampler:
    spec: LaminateSpec
    void_material_id: int
    #: Optional seeded silicon pocket set. Applied after the plies have been
    #: sampled, because a pocket's location class is a statement about the role
    #: it lands on — it can only be evaluated once that role is known.
    silicon: SiliconField | None = None

    @property
    def boundaries(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.spec.boundaries, dtype=np.float64)

    @property
    def midpoints(self) -> npt.NDArray[np.float64]:
        bounds = self.boundaries
        return 0.5 * (bounds[:-1] + bounds[1:])

    @property
    def total_thickness(self) -> float:
        return self.spec.total_thickness

    def layer_indices(self, w: npt.ArrayLike) -> npt.NDArray[np.int16]:
        values = np.asarray(w, dtype=np.float64)
        tolerance = 32.0 * np.finfo(np.float64).eps * max(1.0, self.total_thickness)
        # The tolerance makes decimal YAML boundaries such as 0.40 + 0.18 behave
        # as exact half-open interfaces despite binary floating-point addition.
        indices = np.searchsorted(
            self.boundaries[1:], values + tolerance, side="right"
        ).astype(np.int16)
        outside = (values < 0.0) | (values > self.total_thickness) | np.isclose(
            values, self.total_thickness, rtol=0.0, atol=tolerance
        )
        indices[outside] = -1
        return indices

    def sample(
        self,
        s: npt.ArrayLike,
        u: npt.ArrayLike,
        w: npt.ArrayLike,
        *,
        valid: npt.ArrayLike | None = None,
        layer_indices: npt.ArrayLike | None = None,
    ) -> SampledFields:
        s_values, u_values, w_values = np.broadcast_arrays(
            np.asarray(s, dtype=np.float64),
            np.asarray(u, dtype=np.float64),
            np.asarray(w, dtype=np.float64),
        )
        shape = s_values.shape
        flat_s = s_values.ravel()
        flat_u = u_values.ravel()
        flat_w = w_values.ravel()

        if layer_indices is None:
            flat_layers = self.layer_indices(flat_w).ravel()
        else:
            flat_layers = np.broadcast_to(np.asarray(layer_indices, dtype=np.int16), shape).ravel()
        if valid is None:
            flat_valid = flat_layers >= 0
        else:
            flat_valid = np.broadcast_to(np.asarray(valid, dtype=bool), shape).ravel() & (flat_layers >= 0)

        result = SampledFields.empty((flat_s.size,), self.void_material_id)
        bounds = self.boundaries

        for layer_id, layer in enumerate(self.spec.layers):
            selected = flat_valid & (flat_layers == layer_id)
            if not np.any(selected):
                continue
            z_local = flat_w[selected] - 0.5 * (bounds[layer_id] + bounds[layer_id + 1])
            if isinstance(layer, WovenLayerSpec):
                sampled = sample_woven_layer(
                    layer,
                    layer_id,
                    flat_s[selected],
                    flat_u[selected],
                    z_local,
                    self.void_material_id,
                )
            elif isinstance(layer, UDLayerSpec):
                sampled = self._sample_ud(layer, layer_id, selected.sum())
            elif isinstance(layer, MatrixLayerSpec):
                sampled = self._sample_matrix(layer, layer_id, selected.sum())
            else:  # pragma: no cover - discriminated union makes this unreachable
                raise TypeError(f"unsupported layer type: {type(layer)!r}")
            self._scatter(result, sampled, selected)

        if self.silicon is not None:
            self.silicon.claim(result, flat_s, flat_u, flat_w, flat_valid)

        return SampledFields(
            material_id=result.material_id.reshape(shape),
            ply_id=result.ply_id.reshape(shape),
            role_id=result.role_id.reshape(shape),
            instance_id=result.instance_id.reshape(shape),
            orientation_e1=result.orientation_e1.reshape(shape + (3,)),
            orientation_e2=result.orientation_e2.reshape(shape + (3,)),
            fiber_volume_fraction=result.fiber_volume_fraction.reshape(shape),
            inside=result.inside.reshape(shape),
        )

    def _sample_ud(self, layer: UDLayerSpec, layer_id: int, count: int) -> SampledFields:
        sampled = SampledFields.empty((count,), self.void_material_id)
        sampled.material_id.fill(layer.material_id)
        sampled.ply_id.fill(layer_id)
        sampled.role_id.fill(int(Role.UD))
        sampled.instance_id.fill((layer_id + 1) * 1_000_000)
        sampled.inside.fill(1)
        sampled.fiber_volume_fraction.fill(layer.fiber_volume_fraction)
        angle = np.deg2rad(layer.angle_deg)
        primary = np.tile(np.asarray([np.cos(angle), np.sin(angle), 0.0]), (count, 1))
        sampled.orientation_e1[:] = primary.astype(np.float32)
        sampled.orientation_e2[:] = secondary_axis(primary).astype(np.float32)
        return sampled

    def _sample_matrix(self, layer: MatrixLayerSpec, layer_id: int, count: int) -> SampledFields:
        sampled = SampledFields.empty((count,), self.void_material_id)
        sampled.material_id.fill(layer.material_id)
        sampled.ply_id.fill(layer_id)
        sampled.role_id.fill(int(Role.INTERLAYER if layer.interlayer else Role.MATRIX))
        sampled.instance_id.fill((layer_id + 1) * 1_000_000)
        sampled.inside.fill(1)
        return sampled

    @staticmethod
    def _scatter(target: SampledFields, source: SampledFields, selected: npt.NDArray[np.bool_]) -> None:
        target.material_id[selected] = source.material_id
        target.ply_id[selected] = source.ply_id
        target.role_id[selected] = source.role_id
        target.instance_id[selected] = source.instance_id
        target.orientation_e1[selected] = source.orientation_e1
        target.orientation_e2[selected] = source.orientation_e2
        target.fiber_volume_fraction[selected] = source.fiber_volume_fraction
        target.inside[selected] = source.inside
