from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating]


def normalize_vectors(vectors: FloatArray, *, eps: float = 1e-14) -> npt.NDArray[np.float64]:
    values = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > eps)


def secondary_axis(primary: FloatArray) -> npt.NDArray[np.float64]:
    """Construct a stable axis orthogonal to ``primary``.

    The preferred reference is the local thickness axis. A fallback is used for
    the pathological case where the primary direction is nearly vertical.
    """

    e1 = normalize_vectors(primary)
    thickness = np.zeros_like(e1)
    thickness[..., 2] = 1.0
    e2 = np.cross(thickness, e1)
    weak = np.linalg.norm(e2, axis=-1) < 1e-10
    if np.any(weak):
        fallback = np.zeros_like(e1[weak])
        fallback[..., 1] = 1.0
        e2[weak] = np.cross(fallback, e1[weak])
    return normalize_vectors(e2)


def transform_local_vectors(
    vectors: FloatArray,
    tangent: FloatArray,
    width_axis: FloatArray,
    normal: FloatArray,
) -> npt.NDArray[np.float64]:
    """Map vectors expressed in the material ``(s, u, w)`` basis to global axes."""

    values = np.asarray(vectors, dtype=np.float64)
    mapped = (
        values[..., 0, None] * np.asarray(tangent, dtype=np.float64)
        + values[..., 1, None] * np.asarray(width_axis, dtype=np.float64)
        + values[..., 2, None] * np.asarray(normal, dtype=np.float64)
    )
    return normalize_vectors(mapped)
