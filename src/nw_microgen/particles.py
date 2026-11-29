"""Periodic hard spheres and coated short fibers in a unit cube.

Geometry is sampled directly on the three-torus. Lengths and surface gaps are
fractions of the cell edge. Random sequential placement is bounded and fails
explicitly if the requested particles cannot be accepted within its budget.
"""

from __future__ import annotations

from itertools import product
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, create_model, model_validator

from .models import StrictModel

Radius = Annotated[float, Field(gt=0, le=0.45, allow_inf_nan=False)]
Gap = Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=1, le=256)]
Fraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
_IMAGE_OFFSETS = np.asarray(list(product((-1, 0, 1), repeat=3)), dtype=float)


class PackingError(ValueError):
    """An unmet request, including generated coordinates and per-family shortfall."""

    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics


class InclusionFamily(StrictModel):
    radius: Radius = 0.07
    radius_max: Radius | None = None
    count: Count | None = None
    target_volume_fraction: Fraction | None = None
    fraction_tolerance: float = Field(default=0.003, ge=0, le=0.05, allow_inf_nan=False)
    surface_gap: Gap = 0.01

    @model_validator(mode="after")
    def check_request(self):
        if (self.count is None) == (self.target_volume_fraction is None):
            raise ValueError("Choose exactly one of count and target_volume_fraction")
        if self.radius_max is not None and self.radius_max < self.radius:
            raise ValueError("Uniform radius_max must be at least radius")
        return self


class CrossGap(StrictModel):
    family_a: int = Field(ge=1, le=3)
    family_b: int = Field(ge=1, le=3)
    surface_gap: Gap

    @model_validator(mode="after")
    def check_pair(self):
        if self.family_a >= self.family_b:
            raise ValueError("Cross-family gap needs ascending distinct 1-based family IDs")
        return self


class InclusionSpec(StrictModel):
    families: list[InclusionFamily] = Field(min_length=1, max_length=3)
    cross_gaps: list[CrossGap] = Field(default_factory=list, max_length=3)
    search_budget: int = Field(default=2000, ge=1, le=10_000)

    @model_validator(mode="after")
    def check_gaps(self):
        pairs = {(item.family_a, item.family_b) for item in self.cross_gaps}
        if len(pairs) != len(self.cross_gaps) or any(b > len(self.families) for _, b in pairs):
            raise ValueError("Cross-family gaps must name unique pairs of configured families")
        return self


class FiberSpec(StrictModel):
    count: Count = 24
    radius: Radius = 0.036
    segment_length: float = Field(default=0.24, gt=0, le=0.9, allow_inf_nan=False)
    coating: float = Field(default=0.012, ge=0, le=0.2, allow_inf_nan=False)
    gap: Gap = 0.012
    azimuth_deg: float = Field(default=35.0, ge=-180, le=180)
    elevation_deg: float = Field(default=10.0, ge=-90, le=90)
    cone_half_angle_deg: float = Field(default=22.0, ge=0, le=90)
    search_budget: int = Field(default=2000, ge=1, le=10_000)

    @model_validator(mode="after")
    def check_extent(self):
        if self.segment_length + 2 * (self.radius + self.coating) >= 1:
            raise ValueError("Coated fiber tip-to-tip length must be shorter than one period")
        return self


# Flat scalar authoring controls. The nested spec above remains the authority on
# each family's radius distribution, count/fraction choice and pairwise rules.
class _InclusionInputs(StrictModel):
    family_count: Literal[1, 2, 3] = Field(default=2, title="Inclusion families")
    surface_gap: Gap = Field(default=0.012, title="Within-family surface gap")
    gap_12: Gap = Field(default=0.018, title="Surface gap 1–2")
    gap_13: Gap = Field(default=0.018, title="Surface gap 1–3")
    gap_23: Gap = Field(default=0.018, title="Surface gap 2–3")
    fraction_tolerance: float = Field(
        default=0.003, ge=0, le=0.05, title="Absolute fraction tolerance"
    )

    def inclusion_spec(self):
        families = []
        for i in range(1, self.family_count + 1):
            radius = getattr(self, f"radius_{i}")
            spread = getattr(self, f"radius_spread_{i}", 0)
            target = getattr(self, f"fraction_{i}")
            families.append(
                InclusionFamily(
                    radius=radius * (1 - spread),
                    radius_max=radius * (1 + spread),
                    surface_gap=self.surface_gap,
                    fraction_tolerance=self.fraction_tolerance,
                    target_volume_fraction=target or None,
                    count=None if target else getattr(self, f"count_{i}"),
                )
            )
        return InclusionSpec(
            families=families,
            cross_gaps=[
                CrossGap(family_a=i, family_b=j, surface_gap=getattr(self, f"gap_{i}{j}"))
                for i in range(1, self.family_count + 1)
                for j in range(i + 1, self.family_count + 1)
            ],
        )


def _inclusion_inputs(name, polydisperse):
    fields = {}
    for i, (radius, count) in enumerate(((0.085, 18), (0.059, 22), (0.041, 30)), 1):
        fields[f"radius_{i}"] = (
            float,
            Field(
                default=radius,
                gt=0,
                le=0.25,
                title=f"Family {i} mean radius" if polydisperse else f"Family {i} radius",
            ),
        )
        fields[f"count_{i}"] = (Count, Field(default=count, title=f"Family {i} count"))
        fields[f"fraction_{i}"] = (
            float,
            Field(
                default=0.0,
                ge=0.0,
                le=1.0,
                title=f"Family {i} target fraction",
                description="Zero selects count control. Positive values select volume control.",
            ),
        )
        if polydisperse:
            fields[f"radius_spread_{i}"] = (
                float,
                Field(
                    default=0.35,
                    ge=0,
                    le=0.8,
                    title=f"Family {i} relative radius half-width",
                    description="Zero fixes this family’s radius. Positive values draw uniformly from mean × (1 ± relative half-width).",
                ),
            )
    return create_model(name, __base__=_InclusionInputs, **fields)


MonoInclusionInputs = _inclusion_inputs("MonoInclusionInputs", False)
PolyInclusionInputs = _inclusion_inputs("PolyInclusionInputs", True)
ShortFiberInputs = FiberSpec


def _minimum_image(delta):
    return delta - np.rint(delta)


def _sphere_volume(radius):
    return 4 * np.pi / 3 * radius**3


def _size_sequence(family, rng):
    radii = []
    volume = 0.0
    while family.count is None or len(radii) < family.count:
        radius = (
            family.radius
            if family.radius_max is None or family.radius_max == family.radius
            else float(rng.uniform(family.radius, family.radius_max))
        )
        next_volume = volume + _sphere_volume(radius)
        if family.count is None and next_volume >= family.target_volume_fraction:
            # Choose the closest of the two bounding complete-particle totals.
            # No radius is resized or redrawn to force agreement with the target.
            if (
                not radii
                or next_volume - family.target_volume_fraction
                <= family.target_volume_fraction - volume
            ):
                radii.append(radius)
                volume = next_volume
            break
        radii.append(radius)
        volume = next_volume
        if len(radii) == 256 and family.count is None:
            break
    return radii, volume


def _sphere_metrics(spec, particles, resolution):
    records = []
    min_gaps = {}
    for i, f in enumerate(spec.families, 1):
        radii = [p["radius"] for p in particles if p["family_id"] == i]
        volume = float(sum(_sphere_volume(r) for r in radii))
        records.append(
            dict(
                family_id=i,
                material_id=i + 1,
                requested=f.model_dump(),
                realized_count=len(radii),
                realized_analytic_fraction=volume,
                count_shortfall=None if f.count is None else max(0, f.count - len(radii)),
                fraction_error=None
                if f.target_volume_fraction is None
                else volume - f.target_volume_fraction,
                realized_radii=radii,
            )
        )
    for i, p in enumerate(particles):
        # An inclusion's nearest distinct periodic copy is one cell away.
        a = p["family_id"]
        label = f"{a}-{a}"
        min_gaps[label] = min(min_gaps.get(label, np.inf), 1 - 2 * p["radius"])
        for q in particles[:i]:
            b = q["family_id"]
            label = f"{min(a, b)}-{max(a, b)}"
            dist = np.linalg.norm(_minimum_image(np.subtract(p["center"], q["center"])))
            gap = float(dist - p["radius"] - q["radius"])
            min_gaps[label] = min(min_gaps.get(label, np.inf), gap)
    return dict(
        families=records,
        particles=particles,
        minimum_realized_surface_gap=min_gaps,
        cross_gap_policy="Explicit cross-family gap or max of the two within-family gaps",
        specified_cross_gaps=[g.model_dump() for g in spec.cross_gaps],
        **({"resolution": resolution} if resolution is not None else {}),
        cell_edge=1.0,
        periodic_axes=["x", "y", "z"],
        materials={
            "1": "Matrix",
            **{str(i + 2): f"Inclusion family {i + 1}" for i in range(len(spec.families))},
        },
    )


def pack_spheres(spec, seed, resolution=None):
    """Realize the seeded continuous packing; resolution only annotates grid exports."""
    sizes, positions = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    planned = []
    particles = []

    def fail(reason):
        metrics = _sphere_metrics(spec, particles, resolution)
        metrics["stopping_reason"] = reason
        raise PackingError(reason, metrics)

    for family_id, f in enumerate(spec.families, 1):
        radii, volume = _size_sequence(f, sizes)
        if (
            f.target_volume_fraction is not None
            and abs(volume - f.target_volume_fraction) > f.fraction_tolerance + 1e-14
        ):
            fail(
                f"Family {family_id}: complete sampled radii cannot meet target {f.target_volume_fraction:g} "
                f"within tolerance {f.fraction_tolerance:g} and 256 particles; planned fraction {volume:g}"
            )
        if min(1 - 2 * r for r in radii) < f.surface_gap:
            fail(f"Family {family_id}: surface gap to a periodic self-image is infeasible")
        planned.extend((r, family_id) for r in radii)
    if sum(_sphere_volume(r) for r, _ in planned) > 1:
        fail("Infeasible requested analytic inclusion volume exceeds the cell volume")
    matrix = np.maximum.outer(
        [f.surface_gap for f in spec.families], [f.surface_gap for f in spec.families]
    )
    for g in spec.cross_gaps:
        matrix[g.family_a - 1, g.family_b - 1] = matrix[g.family_b - 1, g.family_a - 1] = (
            g.surface_gap
        )
    # Finite largest-first random sequential placement; never give a rejected
    # large radius extra chances by replacing it with a smaller random draw.
    centers = np.empty((len(planned), 3))
    radii = np.empty(len(planned))
    family_ids = np.empty(len(planned), dtype=int)
    for k, (r, family_id) in enumerate(sorted(planned, key=lambda pair: -pair[0])):
        thresholds = r + radii[:k] + matrix[family_id - 1, family_ids[:k] - 1]
        for _ in range(spec.search_budget):
            candidate = positions.random(3)
            delta = _minimum_image(candidate - centers[:k])
            if np.all(np.einsum("ij,ij->i", delta, delta) >= thresholds**2):
                break
        else:
            fail(
                f"Family {family_id}: exhausted {spec.search_budget} center trials at radius {r:g}; "
                f"placed {k} of {len(planned)} inclusions"
            )
        centers[k], radii[k], family_ids[k] = candidate, r, family_id
        particles.append(
            dict(
                instance_id=k + 1,
                family_id=family_id,
                material_id=family_id + 1,
                radius=r,
                center=candidate.tolist(),
            )
        )
    return particles, _sphere_metrics(spec, particles, resolution)


def _cone_directions(spec, rng):
    """Axial fibers uniform in solid angle within a cone around the preferred axis."""
    azimuth, elevation = np.deg2rad([spec.azimuth_deg, spec.elevation_deg])
    axis = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    transverse = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    binormal = np.cross(axis, transverse)
    cosine = rng.uniform(np.cos(np.deg2rad(spec.cone_half_angle_deg)), 1, spec.count)
    rotation = rng.uniform(0, 2 * np.pi, spec.count)
    sine = np.sqrt(np.maximum(0, 1 - cosine**2))
    return (
        cosine[:, None] * axis
        + (sine * np.cos(rotation))[:, None] * transverse
        + (sine * np.sin(rotation))[:, None] * binormal
    )


def _segments_distance2(offsets, first, second):
    """Squared distances of segments [-first,first] to [d-second,d+second]."""

    def endpoint_to_segment(points, half_axis):
        t = np.clip(points @ half_axis / (half_axis @ half_axis), -1, 1)
        return np.sum((points - t[:, None] * half_axis) ** 2, axis=1)

    d2 = np.minimum.reduce(
        [endpoint_to_segment(offsets + sign * second, first) for sign in (-1, 1)]
        + [endpoint_to_segment(-offsets + sign * first, second) for sign in (-1, 1)]
    )
    # The closest points can also both be interior, even when no endpoints touch.
    aa, bb, ab = first @ first, second @ second, first @ second
    determinant = aa * bb - ab * ab
    if determinant > 1e-14 * aa * bb:
        ad, bd = offsets @ first, offsets @ second
        t = (bb * ad - ab * bd) / determinant
        u = (ab * ad - aa * bd) / determinant
        interior = (np.abs(t) <= 1) & (np.abs(u) <= 1)
        d2[interior] = np.minimum(
            d2[interior],
            np.sum(
                (t[interior, None] * first - offsets[interior] - u[interior, None] * second) ** 2,
                axis=1,
            ),
        )
    return d2


def _pack_fibers(spec, seed, resolution):
    shapes, positions = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    directions = _cone_directions(spec, shapes)
    half_axes = directions * (spec.segment_length / 2)
    outer = spec.radius + spec.coating
    clearance = 2 * outer + spec.gap
    bounding = spec.segment_length + clearance
    centers = np.empty((spec.count, 3))
    particles = []
    materials = {"1": "Matrix", "2": "Fiber core"}
    if spec.coating:
        materials["3"] = "Interphase"

    def metrics():
        n = len(particles)
        core = np.pi * spec.radius**2 * spec.segment_length + _sphere_volume(spec.radius)
        coated = np.pi * outer**2 * spec.segment_length + _sphere_volume(outer)
        return dict(
            requested=spec.model_dump(),
            realized_count=n,
            core_analytic_fraction=float(n * core),
            interphase_analytic_fraction=float(n * (coated - core)),
            realized_orientation_tensor=(directions[:n].T @ directions[:n] / n).tolist()
            if n
            else None,
            orientation_convention="Unit core director in global xyz; no transverse axis prescribed",
            particles=particles,
            materials=materials,
            resolution=resolution,
            cell_edge=1.0,
            periodic_axes=["x", "y", "z"],
        )

    for i, half in enumerate(half_axes):
        images = _IMAGE_OFFSETS[np.sum(_IMAGE_OFFSETS**2, axis=1) > 0]
        if np.min(_segments_distance2(images, half, half)) < clearance**2:
            raise PackingError(
                f"Fiber {i + 1}: required clearance to its periodic image is infeasible", metrics()
            )
        for _ in range(spec.search_budget):
            center = positions.random(3)
            offsets = _minimum_image(centers[:i] - center)
            neighbors = np.flatnonzero(np.sum(offsets**2, axis=1) <= bounding**2)
            for j in neighbors:
                displacements = offsets[j] + _IMAGE_OFFSETS
                near = displacements[np.sum(displacements**2, axis=1) <= bounding**2]
                if np.any(_segments_distance2(near, half, half_axes[j]) < clearance**2):
                    break
            else:
                break
        else:
            raise PackingError(
                f"Exhausted {spec.search_budget} center trials for fiber {i + 1}; placed {i}",
                metrics(),
            )
        centers[i] = center
        particles.append(
            dict(
                instance_id=i + 1,
                family_id=1,
                center=center.tolist(),
                radius=spec.radius,
                segment_length=spec.segment_length,
                axis=directions[i].tolist(),
                coating=spec.coating,
            )
        )
    return particles, metrics()


def build(spec: InclusionSpec | FiberSpec | _InclusionInputs, resolution: int, seed: int):
    """Return a global-xyz sampler and JSON-serializable realization metrics."""
    if isinstance(spec, _InclusionInputs):
        spec = spec.inclusion_spec()
    if isinstance(spec, InclusionSpec):
        particles, metrics = pack_spheres(spec, seed, resolution)
        fiber = False
    elif isinstance(spec, FiberSpec):
        particles, metrics = _pack_fibers(spec, seed, resolution)
        fiber = True
    else:
        raise TypeError("Expected an inclusion or short-fiber specification")

    def sample(points):
        xyz = np.asarray(points, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Sample points must be finite global coordinates of shape (n,3)")
        material = np.ones(len(xyz), dtype=np.uint16)
        instance = np.zeros(len(xyz), dtype=np.int32)
        families = np.zeros(len(xyz), dtype=np.uint8)
        fields = dict(material_id=material, instance_id=instance, family_id=families)
        if fiber:
            fields["orientation_e1"] = np.zeros((len(xyz), 3), dtype=np.float32)
        for p in particles:
            delta = _minimum_image(xyz - p["center"])
            if fiber:
                direction = np.asarray(p["axis"])
                half = p["segment_length"] / 2
                t = np.clip(delta @ direction, -half, half)
                delta -= t[:, None] * direction
            distance2 = np.einsum("ij,ij->i", delta, delta)
            core = distance2 <= p["radius"] ** 2
            if fiber:
                body = distance2 <= (p["radius"] + p["coating"]) ** 2
                material[body] = 3
                material[core] = 2
                fields["orientation_e1"][core] = direction
            else:
                body = core
                material[body] = p["material_id"]
            families[body] = p["family_id"]
            instance[body] = p["instance_id"]
        return fields

    return sample, metrics
