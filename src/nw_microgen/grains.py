"""Periodic anisotropic Laguerre grains in a unit cube.

Positive power weights enlarge a grain. We fit weights to *measured* volume
fractions on a calibration grid and report achieved sizes on the requested grid.
The sampler queries the continuous power diagram, including translated seeds.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .core.random import GenerationContext
from .models import StrictModel


class GrainInputs(StrictModel):
    grain_count: int = Field(16, ge=4, le=64, title="Grain count")
    phase2_fraction: float = Field(0.4, ge=0, le=1, title="Target phase 2 volume fraction")
    size_distribution: Literal["equal", "lognormal", "bimodal"] = Field(
        "equal", title="Number-weighted grain size distribution"
    )
    size_basis: Literal["equivalent_diameter", "volume"] = Field(
        "equivalent_diameter", title="Prescribed size quantity"
    )
    size_cv: float = Field(
        0.2,
        ge=0,
        le=0.55,
        title="Size coefficient of variation",
        description="Relative sizes are normalized so target volumes tile the unit cube.",
    )
    grading: float = Field(
        0.0,
        ge=-0.65,
        le=0.65,
        title="Spatial size grading",
        description="Multiply local target diameter by 1 + grading × cos(2πx) at each seed.",
    )
    aspect_ratio: float = Field(
        1.0,
        ge=1,
        le=4,
        title="Metric aspect ratio",
        description="Stretch the power-distance metric along the specified specimen-frame direction.",
    )
    alignment_deg: float = Field(
        0.0, ge=-180, le=180, title="Long axis from specimen X in XY (degrees)"
    )
    inclination_deg: float = Field(
        0.0, ge=-90, le=90, title="Long axis elevation above XY (degrees)"
    )
    orientation_distribution: Literal["uniform", "component"] = Field(
        "component", title="Crystallographic orientation distribution"
    )
    crystal_symmetry: Literal["cubic", "triclinic"] = Field("cubic", title="Crystal symmetry")
    texture_angle_deg: float = Field(
        25.0, ge=-180, le=180, title="Texture component rotation angle (degrees)"
    )
    texture_axis_azimuth_deg: float = Field(
        0.0, ge=-180, le=180, title="Texture axis azimuth in XY (degrees)"
    )
    texture_axis_elevation_deg: float = Field(
        90.0, ge=-90, le=90, title="Texture axis elevation above XY (degrees)"
    )
    texture_spread_deg: float = Field(
        12.0,
        ge=0,
        le=60,
        title="Texture angular spread (degrees)",
        description="Standard deviation of a signed Gaussian angle about a uniform random axis.",
    )
    spatial_texture_deg: float = Field(
        0.0,
        ge=-90,
        le=90,
        title="Per-grain spatial texture (degrees)",
        description="Rotate each component mean about specimen Y by amplitude × sin(2π seed_x).",
    )
    intragranular_deg: float = Field(
        0.0,
        ge=-90,
        le=90,
        title="Intragranular field amplitude (degrees)",
        description="Local rotation about specimen X by amplitude × sin(2π(x − seed_x)).",
    )

    @model_validator(mode="after")
    def validate_texture(self):
        if self.orientation_distribution == "uniform" and self.spatial_texture_deg:
            raise ValueError(
                "Spatially varying texture requires a component orientation distribution"
            )
        return self


def _multiply(a, b):
    """Hamilton product; left multiplication rotates in specimen coordinates."""
    w, x, y, z = np.moveaxis(a, -1, 0)
    v, i, j, k = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            w * v - x * i - y * j - z * k,
            w * i + x * v + y * k - z * j,
            w * j - x * k + y * v + z * i,
            w * k + x * j - y * i + z * v,
        ),
        axis=-1,
    )


def _rotation(axis, degrees):
    half = np.deg2rad(degrees) / 2
    axes = np.broadcast_to(axis, half.shape + (3,))
    return np.concatenate((np.cos(half)[..., None], axes * np.sin(half)[..., None]), axis=-1)


def _cubic_group():
    """24 proper rotations of a cube, expressed in the crystal frame."""
    group = [np.array([1.0, 0, 0, 0])]
    for axis in np.eye(3):
        group.extend(_rotation(axis, np.array([90.0, 180.0, 270.0])))
    for a, b in combinations(range(3), 2):
        for sign in (-1, 1):
            axis = np.zeros(3)
            axis[[a, b]] = [1 / np.sqrt(2), sign / np.sqrt(2)]
            group.append(_rotation(axis, np.array(180.0)))
    for y, z in product((-1, 1), repeat=2):
        axis = np.array([1, y, z]) / np.sqrt(3)
        group.extend(_rotation(axis, np.array([120.0, 240.0])))
    return np.array(group)


def _representative(q, symmetry):
    """Choose the crystal-equivalent rotation of least angle, then choose its sign."""
    group = _cubic_group() if symmetry == "cubic" else np.array([[1.0, 0, 0, 0]])
    choices = _multiply(q[:, None, :], group)
    best = choices[np.arange(len(q)), np.argmax(np.abs(choices[:, :, 0]), axis=1)]
    return np.where(best[:, :1] < 0, -best, best)


def _orientations(spec, rng, centers):
    n = len(centers)
    if spec.orientation_distribution == "uniform":
        q = rng.normal(size=(n, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
    else:
        axes = rng.normal(size=(n, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        scatter = _rotation(axes, rng.normal(0, spec.texture_spread_deg, size=n))
        az, el = np.deg2rad([spec.texture_axis_azimuth_deg, spec.texture_axis_elevation_deg])
        axis = [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
        base = _rotation(axis, np.array(spec.texture_angle_deg))
        spatial = _rotation([0, 1, 0], spec.spatial_texture_deg * np.sin(2 * np.pi * centers[:, 0]))
        q = _multiply(scatter, _multiply(spatial, base))
    return _representative(q, spec.crystal_symmetry)


def _axes(q):
    w, x, y, z = q.T
    e1 = np.column_stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)))
    e2 = np.column_stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)))
    return e1, e2


class _Metric:
    def __init__(self, aspect, azimuth, elevation=0):
        az, el = np.deg2rad([azimuth, elevation])
        v = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        self.tensor = np.eye(3) + (aspect**-2 - 1) * np.outer(v, v)
        self.order = np.argsort(-np.abs(v))
        self.q = self.tensor[np.ix_(self.order, self.order)]
        # The wrapped displacement gives an upper bound of 3/4 on the cost.
        # Cauchy-Schwarz in the metric bounds each shift by its dual norm.
        self.reach = np.floor(0.5 + np.sqrt(0.75 * np.diag(np.linalg.inv(self.q)))).astype(int)
        for axis in range(3):
            if np.count_nonzero(np.abs(self.q[axis]) > 1e-14) == 1:
                self.reach[axis] = 0

    def nearest(self, delta, *, displacements=False):
        """Exact closest periodic image in the rotated anisotropic metric."""
        d = delta - np.rint(delta)
        if not self.reach.any():
            if displacements:
                return d
            return (d * d) @ np.diag(self.tensor)
        x, y, z = d[:, self.order].T
        a, b, c = self.q[0]
        best = np.full_like(x, np.inf)
        if displacements:
            result = np.empty_like(d)
        # Complete the square in X. For each possible Y,Z image the optimal
        # X image is one rounding, even when the long axis crosses two faces.
        for j, k in product(
            range(-self.reach[1], self.reach[1] + 1), range(-self.reach[2], self.reach[2] + 1)
        ):
            dy, dz = y + j, z + k
            off = (b * dy + c * dz) / a
            dx = x - np.rint(x + off)
            cost = (
                a * dx * dx
                + 2 * a * dx * off
                + self.q[1, 1] * dy * dy
                + 2 * self.q[1, 2] * dy * dz
                + self.q[2, 2] * dz * dz
            )
            if displacements:
                better = cost < best
                for axis, displacement in zip(self.order, (dx, dy, dz)):
                    result[better, axis] = displacement[better]
            np.minimum(best, cost, out=best)
        return result if displacements else best


def _grid(n):
    a = (np.arange(n) + 0.5) / n
    return np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1).reshape(-1, 3)


def _costs(points, centers, metric):
    costs = np.empty((len(points), len(centers)), dtype=np.float64)
    for j, center in enumerate(centers):
        costs[:, j] = metric.nearest(points - center)
    return costs


def _target_volumes(spec, rng, centers):
    n = len(centers)
    if spec.size_distribution == "lognormal":
        sigma = np.sqrt(np.log1p(spec.size_cv**2))
        relative = rng.lognormal(-0.5 * sigma * sigma, sigma, size=n)
    elif spec.size_distribution == "bimodal":
        relative = np.where(rng.permutation(n) < n // 2, 1 - spec.size_cv, 1 + spec.size_cv)
    else:
        relative = np.ones(n)
    base_volume = relative if spec.size_basis == "volume" else relative**3
    diameter_scale = 1 + spec.grading * np.cos(2 * np.pi * centers[:, 0])
    volumes = base_volume * diameter_scale**3
    return volumes / volumes.sum()


def _fit(costs, target, aspect):
    n = len(target)
    gain = 0.06 * (n / aspect**2) ** (1 / 3)
    weights = np.zeros(n)
    best = weights.copy()
    best_error = np.inf
    for _ in range(400):
        labels = np.argmin(costs - weights, axis=1)
        realized = np.bincount(labels, minlength=n) / len(costs)
        residual = target - realized
        error = np.max(np.abs(residual))
        if error < best_error:
            best, best_error = weights.copy(), error
        if np.all(np.abs(residual) <= np.maximum(1.5 / len(costs), 0.0075 * target)):
            break
        weights += gain * residual
        weights -= weights.mean()
    return best


def build(spec: GrainInputs, resolution: int, seed: int):
    """Return a deterministic continuous XYZ sampler and JSON-safe calibration report."""
    if isinstance(resolution, (tuple, list)) and len(resolution) == 3 and len(set(resolution)) == 1:
        resolution = resolution[0]
    if not isinstance(resolution, (int, np.integer)) or not 4 <= resolution <= 128:
        raise ValueError("Grain calibration requires a cubic resolution from 4 to 128")
    spec = GrainInputs.model_validate(spec)
    n = spec.grain_count
    streams = GenerationContext(seed)
    centers = streams.rng("grains.centers").random((n, 3))
    metric = _Metric(spec.aspect_ratio, spec.alignment_deg, spec.inclination_deg)
    target = _target_volumes(spec, streams.rng("grains.sizes"), centers)
    fit_grid = min(resolution, 28)
    fit_costs = _costs(_grid(fit_grid), centers, metric)
    weights = _fit(fit_costs, target, spec.aspect_ratio)
    del fit_costs

    def classify(points):
        ids = np.empty(len(points), dtype=np.int32)
        for start in range(0, len(points), 8192):
            stop = min(start + 8192, len(points))
            ids[start:stop] = np.argmin(
                _costs(points[start:stop], centers, metric) - weights, axis=1
            )
        return ids

    grid = _grid(resolution)
    ids = classify(grid)
    counts = np.bincount(ids, minlength=n)
    achieved = counts / len(grid)
    # Whole grains retain a single phase. Choose the closest cumulative volume
    # along a seeded random ordering and report the achieved fraction.
    order = streams.rng("grains.phases").permutation(n)
    split = np.argmin(np.abs(np.r_[0.0, np.cumsum(achieved[order])] - spec.phase2_fraction))
    phase = np.ones(n, dtype=np.uint16)
    phase[order[:split]] = 2
    base_q = _orientations(spec, streams.rng("grains.orientations"), centers)
    orientation_table, orientation_ids = np.unique(base_q, axis=0, return_inverse=True)
    target_d = np.cbrt(6 * target / np.pi)
    realized_d = np.cbrt(6 * achieved / np.pi)
    tol = np.maximum(2 / len(grid), 0.08 * target)
    passed = (counts > 0) & (np.abs(target - achieved) <= tol)
    records = []
    for j in range(n):
        pts = grid[ids == j]
        principal_axis, measured_aspect = None, None
        if len(pts) > 3:
            delta = metric.nearest(pts - centers[j], displacements=True)
            vals, vecs = np.linalg.eigh(np.cov(delta.T, bias=True))
            if vals[0] > 1e-14:
                measured_aspect = float(np.sqrt(vals[-1] / vals[0]))
                principal_axis = vecs[:, -1].tolist()
        records.append(
            dict(
                grain_id=j + 1,
                material_id=int(phase[j]),
                seed_xyz=centers[j].tolist(),
                base_orientation_id=int(orientation_ids[j]) + 1,
                target_volume=float(target[j]),
                realized_volume=float(achieved[j]),
                target_equivalent_diameter=float(target_d[j]),
                realized_equivalent_diameter=float(realized_d[j]),
                realized_cells=int(counts[j]),
                measured_aspect_ratio=measured_aspect,
                measured_long_axis_xyz=principal_axis,
            )
        )
    metrics = dict(
        domain="unit cube, translation-periodic in x,y,z",
        inputs=spec.model_dump(),
        algorithm="anisotropic periodic power diagram with capacity fitting",
        volume_target_convention="sample number-weighted relative sizes in size_basis, apply periodic diameter grading, normalize target volumes to unit total volume",
        calibration_resolution=int(fit_grid),
        measurement_resolution=int(resolution),
        grain_records=records,
        unresolved_grain_ids=(np.flatnonzero(counts == 0) + 1).tolist(),
        size_acceptance="at least one cell per requested grain and absolute realized volume error <= max(2 measurement voxels, 8% of each target volume)",
        size_tolerance_met=bool(passed.all()),
        out_of_tolerance_grain_ids=(np.flatnonzero(~passed) + 1).tolist(),
        max_absolute_volume_error=float(np.max(np.abs(target - achieved))),
        target_diameter_quantiles=np.quantile(target_d, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        realized_diameter_quantiles=np.quantile(realized_d, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        target_volume_quantiles=np.quantile(target, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        realized_volume_quantiles=np.quantile(achieved, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        target_phase2_fraction=spec.phase2_fraction,
        realized_phase2_fraction=float(achieved[phase == 2].sum()),
        material_labels={"1": "grain phase A", "2": "grain phase B"},
        crystal_symmetry=spec.crystal_symmetry,
        proper_symmetry_order=24 if spec.crystal_symmetry == "cubic" else 1,
        quaternion_convention="unit wxyz; active right-handed crystal-to-specimen rotation; columns e1/e2 expressed in global XYZ",
        orientation_id_convention="one-based index of base orientation; orientation_quaternion stores the local orientation including intragranular variation",
        base_orientation_table_wxyz=orientation_table.tolist(),
    )

    def sample(points):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite Nx3 sample points")
        g = classify(p)
        q = base_q[g]
        if spec.intragranular_deg:
            angle = spec.intragranular_deg * np.sin(2 * np.pi * (p[:, 0] - centers[g, 0]))
            q = _multiply(_rotation([1, 0, 0], angle), q)
        e1, e2 = _axes(q)
        return dict(
            material_id=phase[g],
            grain_id=g + 1,
            orientation_id=(orientation_ids[g] + 1).astype(np.int32),
            orientation_e1=e1.astype(np.float32),
            orientation_e2=e2.astype(np.float32),
            orientation_quaternion=q.astype(np.float32),
        )

    return sample, metrics
