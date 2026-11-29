from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt


def superellipse_measure(
    transverse: npt.ArrayLike,
    vertical: npt.ArrayLike,
    width: float,
    height: float,
    exponent: float,
) -> npt.NDArray[np.float64]:
    """Implicit function of a superellipse: ``<= 1`` inside, ``1`` on the surface."""

    transverse_values = np.asarray(transverse, dtype=np.float64)
    vertical_values = np.asarray(vertical, dtype=np.float64)
    radius_u = max(0.5 * width, np.finfo(float).eps)
    radius_w = max(0.5 * height, np.finfo(float).eps)
    return (np.abs(transverse_values) / radius_u) ** exponent + (
        np.abs(vertical_values) / radius_w
    ) ** exponent


def inside_superellipse(
    transverse: npt.ArrayLike,
    vertical: npt.ArrayLike,
    width: float,
    height: float,
    exponent: float,
) -> npt.NDArray[np.bool_]:
    return superellipse_measure(transverse, vertical, width, height, exponent) <= 1.0


def superellipse_signed_distance(
    transverse: npt.ArrayLike,
    vertical: npt.ArrayLike,
    width: float,
    height: float,
    exponent: float,
) -> npt.NDArray[np.float64]:
    """Signed distance to a superellipse surface; negative inside, zero on it.

    Taken on the *homogeneous* form ``h = f**(1/n)``, which grows linearly with
    radius, rather than on ``f`` itself: ``phi = (h - 1) / |grad h|`` is then
    exactly the Euclidean distance for a circle, exact along the axes of an
    ellipse, and first-order accurate elsewhere. That is more than the interface
    shell predicate needs — the shell is a settable band, not a metric guarantee —
    but the naive ``(f - 1) / |grad f|`` understates the distance by a factor of
    ``n`` at the surface, which would silently mis-scale ``interface_shell_voxels``.

    ``|grad h|`` is bounded below by ``1 / max(semi-axis)`` on the whole surface, so
    flooring it there keeps the section centre finite without disturbing anything
    outside it.
    """

    transverse_values = np.asarray(transverse, dtype=np.float64)
    vertical_values = np.asarray(vertical, dtype=np.float64)
    radius_u = max(0.5 * width, np.finfo(float).eps)
    radius_w = max(0.5 * height, np.finfo(float).eps)
    scaled_u = np.abs(transverse_values) / radius_u
    scaled_w = np.abs(vertical_values) / radius_w
    measure = scaled_u**exponent + scaled_w**exponent
    radial = measure ** (1.0 / exponent)
    safe_radial = np.maximum(radial, 1e-300)
    unit_u = scaled_u / safe_radial
    unit_w = scaled_w / safe_radial
    magnitude = np.hypot(
        unit_u ** (exponent - 1.0) / radius_u,
        unit_w ** (exponent - 1.0) / radius_w,
    )
    floor = 1.0 / max(radius_u, radius_w)
    return (radial - 1.0) / np.maximum(magnitude, floor)


def superellipse_gradient(
    transverse: npt.ArrayLike,
    vertical: npt.ArrayLike,
    width: float,
    height: float,
    exponent: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Outward gradient of the superellipse implicit, in ``(transverse, vertical)``.

    Returned unnormalized: only the *direction* is meaningful, and every monotone
    reparametrization of the implicit (the measure ``f``, its homogeneous root
    ``f**(1/n)``, the signed distance built from either) shares it. Taken on ``f``
    with the constant factor ``n`` dropped, which is the cheapest of the three and
    numerically the best behaved away from the section centre.

    The vector points *out* of the section — increasing implicit — so a caller that
    wants "out of the tow into the matrix" uses it as is.
    """

    transverse_values = np.asarray(transverse, dtype=np.float64)
    vertical_values = np.asarray(vertical, dtype=np.float64)
    radius_u = max(0.5 * width, np.finfo(float).eps)
    radius_w = max(0.5 * height, np.finfo(float).eps)
    scaled_u = transverse_values / radius_u
    scaled_w = vertical_values / radius_w
    grad_u = np.sign(scaled_u) * np.abs(scaled_u) ** (exponent - 1.0) / radius_u
    grad_w = np.sign(scaled_w) * np.abs(scaled_w) ** (exponent - 1.0) / radius_w
    return grad_u, grad_w


def superellipsoid_signed_distance(
    offsets: npt.ArrayLike,
    semi_axes: npt.ArrayLike,
    exponent: float,
) -> npt.NDArray[np.float64]:
    """Signed distance to a superellipsoid surface; negative inside, zero on it.

    The 3D twin of :func:`superellipse_signed_distance`, built the same way and for
    the same reason: on the homogeneous form ``h = f**(1/n)``, so ``phi = (h - 1) /
    |grad h|`` is exact for a sphere, exact along the axes of an ellipsoid, and
    first-order accurate elsewhere. Used to pick *which* silicon pocket a composite
    voxel sits against, where only the ranking of ``|phi|`` matters.
    """

    axes = np.asarray(semi_axes, dtype=np.float64).reshape(3)
    scaled = np.abs(np.asarray(offsets, dtype=np.float64)) / axes
    measure = np.sum(scaled**exponent, axis=-1)
    radial = measure ** (1.0 / exponent)
    safe_radial = np.maximum(radial, 1e-300)
    unit = scaled / safe_radial[..., None]
    magnitude = np.linalg.norm(unit ** (exponent - 1.0) / axes, axis=-1)
    floor = 1.0 / float(axes.max())
    return (radial - 1.0) / np.maximum(magnitude, floor)


def superellipsoid_gradient(
    offsets: npt.ArrayLike,
    semi_axes: npt.ArrayLike,
    exponent: float,
) -> npt.NDArray[np.float64]:
    """Outward gradient of the superellipsoid implicit; unnormalized, ``[..., 3]``.

    Same construction and same caveat as :func:`superellipse_gradient`: direction
    only, taken on the measure with the constant ``n`` dropped. At ``exponent = 2``
    and equal semi-axes this is exactly the radial direction, which is what makes a
    spherical silicon pocket's normal exact rather than merely accurate.
    """

    axes = np.asarray(semi_axes, dtype=np.float64).reshape(3)
    values = np.asarray(offsets, dtype=np.float64)
    scaled = values / axes
    return np.sign(scaled) * np.abs(scaled) ** (exponent - 1.0) / axes


def superellipsoid_shape_factor(exponent: float) -> float:
    """``Gamma(1 + 1/n)^3 / Gamma(1 + 3/n)`` — the volume coefficient of a superellipsoid."""

    if exponent <= 0.0:
        raise ValueError("superellipsoid exponent must be positive")
    return math.gamma(1.0 + 1.0 / exponent) ** 3 / math.gamma(1.0 + 3.0 / exponent)


def superellipsoid_volume(semi_axes: npt.ArrayLike, exponent: float) -> float:
    """Exact volume of ``|x/a|^n + |y/b|^n + |z/c|^n <= 1``.

    ``V = 8 a b c * Gamma(1 + 1/n)^3 / Gamma(1 + 3/n)``, which collapses to the
    familiar ``4/3 pi a b c`` at ``n = 2``.
    """

    axes = np.asarray(semi_axes, dtype=np.float64).reshape(3)
    return float(8.0 * np.prod(axes) * superellipsoid_shape_factor(exponent))


def superellipsoid_semi_axes(
    volume: float,
    ratios: npt.ArrayLike,
    exponent: float,
) -> tuple[float, float, float]:
    """Semi-axes in the requested ``ratios`` whose superellipsoid has ``volume``."""

    ratio_values = np.asarray(ratios, dtype=np.float64).reshape(3)
    if np.any(ratio_values <= 0.0):
        raise ValueError("axis ratios must be positive")
    if volume <= 0.0:
        raise ValueError("target volume must be positive")
    denominator = 8.0 * float(np.prod(ratio_values)) * superellipsoid_shape_factor(exponent)
    scale = (volume / denominator) ** (1.0 / 3.0)
    return (
        float(scale * ratio_values[0]),
        float(scale * ratio_values[1]),
        float(scale * ratio_values[2]),
    )


def inside_superellipsoid(
    offsets: npt.ArrayLike,
    semi_axes: npt.ArrayLike,
    exponent: float,
) -> npt.NDArray[np.bool_]:
    """Membership test for points already expressed relative to the centre."""

    axes = np.asarray(semi_axes, dtype=np.float64).reshape(3)
    scaled = np.abs(np.asarray(offsets, dtype=np.float64)) / axes
    return np.sum(scaled**exponent, axis=-1) <= 1.0
