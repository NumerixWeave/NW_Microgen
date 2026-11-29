from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import Role
from ..core.fields import normalize_vectors, secondary_axis
from ..core.sampling import SampledFields
from ..models import WovenLayerSpec
from .patterns import CrossoverPattern, pattern_from_spec
from .sections import inside_superellipse, superellipse_signed_distance


def _smoothstep(value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return value * value * (3.0 - 2.0 * value)


def _smoothstep_derivative(value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 6.0 * value * (1.0 - value)


def _interpolated_level(
    coordinate: npt.NDArray[np.float64],
    spacing: float,
    phase: float,
    first_index: npt.NDArray[np.int64],
    fixed_index: npt.NDArray[np.int64],
    pattern: CrossoverPattern,
    *,
    along_warp: bool,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    shifted = (coordinate - phase) / spacing
    lower = np.floor(shifted).astype(np.int64)
    fraction = shifted - lower
    blend = _smoothstep(fraction)
    derivative = _smoothstep_derivative(fraction) / spacing

    if along_warp:
        level0 = pattern.level(fixed_index, lower).astype(np.float64)
        level1 = pattern.level(fixed_index, lower + 1).astype(np.float64)
    else:
        level0 = -pattern.level(lower, fixed_index).astype(np.float64)
        level1 = -pattern.level(lower + 1, fixed_index).astype(np.float64)

    value = level0 + (level1 - level0) * blend
    slope = (level1 - level0) * derivative
    return value, slope


def _instance_ids(layer_id: int, family: int, line_index: npt.NDArray[np.int64]) -> npt.NDArray[np.int32]:
    # Stable for periodic/negative indices without requiring a global tow registry.
    local = np.mod(line_index, 400_000).astype(np.int64)
    encoded = (layer_id + 1) * 1_000_000 + family * 450_000 + local + 1
    return encoded.astype(np.int32)


@dataclass(frozen=True, slots=True)
class TowChart:
    """Everything the tow sampler derives about a batch of points in one woven ply.

    Extracted so the silicon location classifier can ask the same question the
    voxelizer asks — "which tow is this, and how far am I from its surface?" —
    without a second, drifting copy of the weave geometry.
    """

    shape: tuple[int, ...]
    cosine: float
    sine: float
    warp_index: npt.NDArray[np.int64]
    weft_index: npt.NDArray[np.int64]
    warp_offset_transverse: npt.NDArray[np.float64]
    warp_offset_vertical: npt.NDArray[np.float64]
    weft_offset_transverse: npt.NDArray[np.float64]
    weft_offset_vertical: npt.NDArray[np.float64]
    warp_slope: npt.NDArray[np.float64]
    weft_slope: npt.NDArray[np.float64]
    nearest_level: npt.NDArray[np.int64]


def tow_chart(
    layer: WovenLayerSpec,
    s: npt.ArrayLike,
    u: npt.ArrayLike,
    z_local: npt.ArrayLike,
) -> TowChart:
    """Map material coordinates into the textile chart of one woven layer."""

    s_values = np.asarray(s, dtype=np.float64)
    u_values = np.asarray(u, dtype=np.float64)
    z_values = np.asarray(z_local, dtype=np.float64)
    shape = np.broadcast_shapes(s_values.shape, u_values.shape, z_values.shape)
    s_values, u_values, z_values = np.broadcast_arrays(s_values, u_values, z_values)

    angle = np.deg2rad(layer.angle_deg)
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    shifted_s = s_values - layer.nesting_offset[0]
    shifted_u = u_values - layer.nesting_offset[1]

    # Coordinates in the textile chart: x follows warp, y follows weft.
    x = cosine * shifted_s + sine * shifted_u
    y = -sine * shifted_s + cosine * shifted_u

    warp = layer.weave.warp
    weft = layer.weave.weft
    pattern = pattern_from_spec(layer.weave.pattern)

    warp_index = np.rint((y - warp.phase) / warp.spacing).astype(np.int64)
    weft_index = np.rint((x - weft.phase) / weft.spacing).astype(np.int64)
    warp_center_y = warp.phase + warp_index * warp.spacing
    weft_center_x = weft.phase + weft_index * weft.spacing

    amplitude = 0.25 * (warp.height + weft.height) + 0.5 * layer.weave.crossover_gap

    warp_level, warp_slope_level = _interpolated_level(
        x,
        weft.spacing,
        weft.phase,
        weft_index,
        warp_index,
        pattern,
        along_warp=True,
    )
    weft_level, weft_slope_level = _interpolated_level(
        y,
        warp.spacing,
        warp.phase,
        warp_index,
        weft_index,
        pattern,
        along_warp=False,
    )
    warp_center_z = amplitude * warp_level
    weft_center_z = amplitude * weft_level

    return TowChart(
        shape=shape,
        cosine=cosine,
        sine=sine,
        warp_index=warp_index,
        weft_index=weft_index,
        warp_offset_transverse=y - warp_center_y,
        warp_offset_vertical=z_values - warp_center_z,
        weft_offset_transverse=x - weft_center_x,
        weft_offset_vertical=z_values - weft_center_z,
        warp_slope=amplitude * warp_slope_level,
        weft_slope=amplitude * weft_slope_level,
        nearest_level=pattern.level(warp_index, weft_index),
    )


def tow_signed_distances(
    layer: WovenLayerSpec,
    s: npt.ArrayLike,
    u: npt.ArrayLike,
    z_local: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Approximate signed distance to the warp and weft tow surfaces; negative inside."""

    chart = tow_chart(layer, s, u, z_local)
    warp = layer.weave.warp
    weft = layer.weave.weft
    return (
        superellipse_signed_distance(
            chart.warp_offset_transverse,
            chart.warp_offset_vertical,
            warp.width,
            warp.height,
            warp.section_power,
        ),
        superellipse_signed_distance(
            chart.weft_offset_transverse,
            chart.weft_offset_vertical,
            weft.width,
            weft.height,
            weft.section_power,
        ),
    )


def sample_woven_layer(
    layer: WovenLayerSpec,
    layer_id: int,
    s: npt.ArrayLike,
    u: npt.ArrayLike,
    z_local: npt.ArrayLike,
    void_material_id: int,
) -> SampledFields:
    chart = tow_chart(layer, s, u, z_local)
    shape = chart.shape
    cosine = chart.cosine
    sine = chart.sine
    warp_index = chart.warp_index
    weft_index = chart.weft_index
    warp_slope = chart.warp_slope
    weft_slope = chart.weft_slope

    fields = SampledFields.empty(shape, void_material_id)
    fields.inside.fill(1)
    fields.ply_id.fill(layer_id)
    fields.material_id.fill(layer.weave.matrix_material_id)
    fields.role_id.fill(int(Role.MATRIX))

    warp = layer.weave.warp
    weft = layer.weave.weft

    in_warp = inside_superellipse(
        chart.warp_offset_transverse,
        chart.warp_offset_vertical,
        warp.width,
        warp.height,
        warp.section_power,
    )
    in_weft = inside_superellipse(
        chart.weft_offset_transverse,
        chart.weft_offset_vertical,
        weft.width,
        weft.height,
        weft.section_power,
    )

    nearest_level = chart.nearest_level
    conflict = in_warp & in_weft
    take_warp = in_warp & (~conflict | (nearest_level > 0))
    take_weft = in_weft & (~conflict | (nearest_level < 0))

    warp_orientation = np.stack(
        [
            np.full(shape, cosine),
            np.full(shape, sine),
            warp_slope,
        ],
        axis=-1,
    )
    weft_orientation = np.stack(
        [
            np.full(shape, -sine),
            np.full(shape, cosine),
            weft_slope,
        ],
        axis=-1,
    )
    warp_orientation = normalize_vectors(warp_orientation)
    weft_orientation = normalize_vectors(weft_orientation)

    if np.any(take_warp):
        fields.material_id[take_warp] = layer.weave.warp_material_id
        fields.role_id[take_warp] = int(Role.WARP)
        fields.instance_id[take_warp] = _instance_ids(layer_id, 0, warp_index[take_warp])
        fields.orientation_e1[take_warp] = warp_orientation[take_warp].astype(np.float32)
        fields.orientation_e2[take_warp] = secondary_axis(warp_orientation[take_warp]).astype(np.float32)
        fields.fiber_volume_fraction[take_warp] = warp.fiber_volume_fraction

    if np.any(take_weft):
        fields.material_id[take_weft] = layer.weave.weft_material_id
        fields.role_id[take_weft] = int(Role.WEFT)
        fields.instance_id[take_weft] = _instance_ids(layer_id, 1, weft_index[take_weft])
        fields.orientation_e1[take_weft] = weft_orientation[take_weft].astype(np.float32)
        fields.orientation_e2[take_weft] = secondary_axis(weft_orientation[take_weft]).astype(np.float32)
        fields.fiber_volume_fraction[take_weft] = weft.fiber_volume_fraction

    return fields
