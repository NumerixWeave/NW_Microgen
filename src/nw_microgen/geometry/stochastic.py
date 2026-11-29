"""Seeded silicon pockets and pore records, as analytic fields in material coordinates.

Both processes obey the same rule the rest of the package obeys: the voxelizer asks
"is this point inside a silicon pocket?" exactly as it asks "is this point inside a
tow". Nothing here edits a finished array, so the voxel and mesh backends keep
seeing one structure and the result stays resolution independent.

Two invariants are load-bearing and easy to break by accident:

* **Silicon claims are periodic.** Point queries wrap into the unit cell on the x/y
  torus before testing pockets, which is what lets the periodicity check compare
  ``p`` against ``p + L`` and get the same answer. Pocket bodies never actually
  cross a face — the exclusion shell forbids it — so wrapping never splits a pocket.
* **Pores never appear in a field.** A pore is a kappa-floored damaged solid
  downstream, so it inherits whatever phase it landed on. The records travel as
  metadata and manifest entries; the voxel arrays are byte-identical with pores on
  and off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..constants import LOCATION_CLASSES, MATRIX_SIDE_ROLES, SILICON_INSTANCE_BASE, Role
from ..core.random import GenerationContext
from ..core.sampling import SampledFields
from ..models import (
    FlatDomainSpec,
    PoreFamilySpec,
    PoreSpec,
    ProjectSpec,
    SiliconSpec,
    WovenLayerSpec,
)
from .sections import (
    inside_superellipsoid,
    superellipsoid_semi_axes,
    superellipsoid_volume,
)
from .weave import tow_signed_distances

if TYPE_CHECKING:  # pragma: no cover - typing only, and a runtime import would cycle
    from .laminate import LaminateSampler

#: Deterministic quadrature used to estimate how much of a pocket its location class
#: actually permits. A fixed low-discrepancy set, not an RNG draw, so the estimate
#: does not depend on stream position and adding a feature cannot shift it.
_QUADRATURE_POINTS = 256

_ROLE_SLOTS = 16

#: Rotation of an ``axis_aligned`` pore: ``(w, x, y, z)``, the identity.
_IDENTITY_QUATERNION = (1.0, 0.0, 0.0, 0.0)

#: Half-width of the multiplicative jitter applied to the per-pocket volume share
#: in exact-count silicon mode. Small enough that the clip-and-redistribute pass
#: still converges on the target, large enough that the pockets are not clones.
_EXACT_VOLUME_JITTER = 0.20

#: Floor on the running permitted-volume yield used to size the next pocket in
#: exact-count mode. Without it a run whose first pockets forfeit almost everything
#: would ask for absurd volumes; the ``pocket_voxels`` clip would catch that anyway,
#: but a floor says so on purpose rather than by accident.
_MIN_PERMITTED_YIELD = 0.1


def _halton(count: int, base: int) -> npt.NDArray[np.float64]:
    values = np.empty(count, dtype=np.float64)
    for index in range(count):
        n = index + 1
        fraction = 1.0
        result = 0.0
        while n > 0:
            fraction /= base
            result += fraction * (n % base)
            n //= base
        values[index] = result
    return values


def _unit_quadrature(count: int = _QUADRATURE_POINTS) -> npt.NDArray[np.float64]:
    """``count`` low-discrepancy points spanning the cube ``[-1, 1)^3``."""

    return 2.0 * np.stack([_halton(count, base) for base in (2, 3, 5)], axis=-1) - 1.0


_QUADRATURE = _unit_quadrature()


def _allowed_roles(location_class: str) -> tuple[int, ...]:
    """Where a pocket of this class may claim a point.

    Precedence is ``silicon > tow > matrix``, but only *within* the permission its
    class grants: a matrix-class pocket overlapping a tow leaves the tow alone, and
    a warp-class pocket is an island confined to warp. Interface pockets sit in the
    shell around a tow surface and coat it from the matrix side, which is where
    residual silicon actually collects in melt-infiltrated CMCs.
    """

    if location_class in ("matrix", "interface"):
        return tuple(int(role) for role in MATRIX_SIDE_ROLES)
    if location_class == "warp":
        return (int(Role.WARP),)
    if location_class == "weft":
        return (int(Role.WEFT),)
    raise ValueError(f"unknown silicon location class: {location_class!r}")


@dataclass(frozen=True, slots=True)
class SiliconPocket:
    """One analytic silicon pocket, in physical units."""

    index: int
    center: tuple[float, float, float]
    semi_axes: tuple[float, float, float]
    exponent: float
    location_class: str
    analytic_volume: float
    permitted_fraction: float

    @property
    def radius(self) -> float:
        return max(self.semi_axes)

    @property
    def effective_volume(self) -> float:
        return self.analytic_volume * self.permitted_fraction

    def as_dict(self, voxel_volume: float) -> dict[str, Any]:
        return {
            "index": self.index,
            "center": list(self.center),
            "semi_axes": list(self.semi_axes),
            "exponent": self.exponent,
            "location_class": self.location_class,
            "analytic_volume": self.analytic_volume,
            "analytic_voxels": self.analytic_volume / voxel_volume,
            "permitted_fraction": self.permitted_fraction,
        }


@dataclass(frozen=True, slots=True)
class PoreRecord:
    """One pore, as geometry only. Maps 1:1 onto a tiprpo damage pattern config.

    ``shape`` travels with the record so the simulation side can pick the pattern
    the family actually asked for — a ``penny`` is exported as the oblate
    superellipsoid it is (``a = b = R``, ``c = thickness/2``, exponent 2), and the
    name is what lets tiprpo swap in its true penny-crack pattern later.

    ``quaternion`` is a unit ``(w, x, y, z)`` rotation carrying the pore's own axes
    to the global axes; it is the identity for ``orientation: axis_aligned``. It is
    *recorded*, not yet consumed: the tiprpo patterns are currently axis-aligned.

    ``source`` distinguishes a record the seeded pore process *drew* (``sampled``)
    from one extracted out of an imported defect mask (``imported``, v0.5.1). The
    two are deliberately the same kind of object — that is what lets an imported
    mask obey the "structure enters the sampling model, never the finished array"
    rule — but only the sampled ones are a function of the seed, so a consumer
    reproducing a run has to be able to tell them apart. ``voxel_count`` carries the
    number of mask voxels an imported component was reduced from, and is ``None``
    for a drawn pore, which has no such provenance.
    """

    index: int
    center: tuple[float, float, float]
    semi_axes: tuple[float, float, float]
    exponent: float
    phase_at_center: int
    role_at_center: str
    shape: str = "ellipsoid"
    family: str = "default"
    location: str = "any"
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    source: str = "sampled"
    voxel_count: int | None = None

    @property
    def radius(self) -> float:
        return max(self.semi_axes)

    @property
    def volume(self) -> float:
        return superellipsoid_volume(self.semi_axes, self.exponent)

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "center": list(self.center),
            "semi_axes": list(self.semi_axes),
            "exponent": self.exponent,
            "shape": self.shape,
            "family": self.family,
            "location": self.location,
            "quaternion": list(self.quaternion),
            "phase_at_center": self.phase_at_center,
            "role_at_center": self.role_at_center,
            "source": self.source,
        }
        if self.voxel_count is not None:
            payload["voxel_count"] = self.voxel_count
        return payload


@dataclass(frozen=True, slots=True)
class SiliconField:
    """The pocket set, in the form the sampler queries it."""

    material_id: int
    period: tuple[float, float]
    centers: npt.NDArray[np.float64]
    semi_axes: npt.NDArray[np.float64]
    exponents: npt.NDArray[np.float64]
    permissions: npt.NDArray[np.bool_]
    pockets: tuple[SiliconPocket, ...] = field(default=())

    @property
    def count(self) -> int:
        return int(self.centers.shape[0])

    def claim(
        self,
        fields: SampledFields,
        s: npt.NDArray[np.float64],
        u: npt.NDArray[np.float64],
        w: npt.NDArray[np.float64],
        valid: npt.NDArray[np.bool_],
    ) -> None:
        """Overwrite the points this pocket set owns, in place, on flat arrays."""

        if self.count == 0:
            return
        active = np.flatnonzero(valid)
        if active.size == 0:
            return

        # Wrapping is what makes the field periodic under a one-period translation.
        length, width = self.period
        sw = np.mod(s[active], length)
        uw = np.mod(u[active], width)
        wa = w[active]
        query = np.stack([sw, uw, wa], axis=-1)

        # Only pockets whose bounding box meets this batch can contribute. On the
        # chunked voxel path that reduces the per-chunk cost to the pockets in the
        # slab, which is what keeps a 256-cubed generation affordable.
        low = query.min(axis=0)
        high = query.max(axis=0)
        overlap = np.all(
            (self.centers - self.semi_axes <= high) & (self.centers + self.semi_axes >= low),
            axis=-1,
        )

        for pocket_index in np.flatnonzero(overlap):
            center = self.centers[pocket_index]
            semi = self.semi_axes[pocket_index]
            offsets = query - center
            box = np.all(np.abs(offsets) <= semi, axis=-1)
            candidates = np.flatnonzero(box)
            if candidates.size == 0:
                continue
            inside = inside_superellipsoid(
                offsets[candidates], semi, float(self.exponents[pocket_index])
            )
            selected = candidates[inside]
            if selected.size == 0:
                continue
            targets = active[selected]
            permitted = self.permissions[pocket_index][fields.role_id[targets]]
            targets = targets[permitted]
            if targets.size == 0:
                continue
            fields.material_id[targets] = self.material_id
            fields.role_id[targets] = int(Role.SILICON)
            fields.instance_id[targets] = SILICON_INSTANCE_BASE + int(pocket_index)
            fields.orientation_e1[targets] = 0.0
            fields.orientation_e2[targets] = 0.0
            fields.fiber_volume_fraction[targets] = 0.0


def _voxel_length(spec: ProjectSpec) -> float:
    """One isotropic length scale for voxel-denominated clearances and shells."""

    return float(np.prod(spec.voxel.spacing) ** (1.0 / 3.0))


def _cell_extents(spec: ProjectSpec) -> tuple[float, float, float]:
    domain = spec.domain
    assert isinstance(domain, FlatDomainSpec)  # enforced by ProjectSpec validation
    return (domain.length, domain.width, spec.laminate.total_thickness)


def _nearest_tow_distance(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
    points: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Unsigned distance from each point to the nearest tow surface in its own ply."""

    s, u, w = points[:, 0], points[:, 1], points[:, 2]
    layers = sampler.layer_indices(w)
    distance = np.full(s.shape, np.inf, dtype=np.float64)
    bounds = sampler.boundaries
    for layer_id, layer in enumerate(spec.laminate.layers):
        if not isinstance(layer, WovenLayerSpec):
            continue
        selected = layers == layer_id
        if not np.any(selected):
            continue
        z_local = w[selected] - 0.5 * (bounds[layer_id] + bounds[layer_id + 1])
        warp_phi, weft_phi = tow_signed_distances(layer, s[selected], u[selected], z_local)
        distance[selected] = np.minimum(np.abs(warp_phi), np.abs(weft_phi))
    return distance


def _draw_semi_axes(
    rng: np.random.Generator,
    size_voxels: tuple[float, float],
    voxel_volume: float,
    aspect_ratio_max: float,
    exponent: float,
    fixed_ratios: tuple[float, float, float] | None = None,
) -> tuple[tuple[float, float, float], float]:
    """Semi-axes whose analytic volume is uniform in the requested voxel range.

    The aspect ratios are drawn as ``A**(x - 1/2)`` with ``x`` uniform, so the ratio
    between the largest and smallest axis is bounded by ``A`` by construction rather
    than by rejection. ``fixed_ratios`` bypasses that draw entirely — the family has
    committed to one shape and only the volume varies — and consumes nothing extra
    from the stream, so families without it keep their exact draw sequence.
    """

    volume = float(rng.uniform(size_voxels[0], size_voxels[1])) * voxel_volume
    if fixed_ratios is not None:
        ratios = np.asarray(fixed_ratios, dtype=np.float64)
    else:
        ratios = aspect_ratio_max ** (rng.uniform(0.0, 1.0, size=3) - 0.5)
    return superellipsoid_semi_axes(volume, ratios, exponent), volume


def _toroidal_separation(
    centers: npt.NDArray[np.float64],
    candidate: npt.NDArray[np.float64],
    period: tuple[float, float],
) -> npt.NDArray[np.float64]:
    """Centre distances on the x/y torus, Euclidean through the thickness."""

    delta = np.abs(centers - candidate)
    delta[:, 0] = np.minimum(delta[:, 0], period[0] - delta[:, 0])
    delta[:, 1] = np.minimum(delta[:, 1], period[1] - delta[:, 1])
    return np.linalg.norm(delta, axis=-1)


def _permitted_fraction(
    sampler: "LaminateSampler",
    center: npt.NDArray[np.float64],
    semi: tuple[float, float, float],
    exponent: float,
    allowed: tuple[int, ...],
) -> float:
    """Share of the pocket its location class actually lets it claim.

    The design's volume-fraction control counts analytic pocket volume, but an
    interface pocket straddles a tow surface and forfeits everything on the tow
    side — accounting for it analytically would overshoot the target by the very
    margin the achieved-fraction check is meant to police. This is a deterministic
    quadrature over the same predicate the sampler applies, so the bookkeeping and
    the result agree.
    """

    axes = np.asarray(semi, dtype=np.float64)
    # The quadrature lives in the *unit* superellipsoid and is scaled to the pocket
    # afterwards; testing membership against the physical semi-axes would be a
    # units error that silently empties the point set.
    inside = inside_superellipsoid(_QUADRATURE, np.ones(3), exponent)
    points = center + _QUADRATURE[inside] * axes
    if points.shape[0] == 0:  # pragma: no cover - defensive; the centre is always inside
        return 0.0
    roles = sampler.sample(points[:, 0], points[:, 1], points[:, 2]).role_id
    return float(np.count_nonzero(np.isin(roles, allowed)) / points.shape[0])


def _place_exact_pockets(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
    config: SiliconSpec,
    rng: np.random.Generator,
    classes: npt.NDArray[Any],
    probabilities: npt.NDArray[np.float64],
) -> tuple[list[SiliconPocket], float, dict[str, int]]:
    """Place exactly ``config.pocket_count`` pockets summing to the target fraction.

    Clip-and-redistribute: each pocket asks for its share of what is *still owed*
    (``remaining / pockets left``), jittered, then clipped into the ``pocket_voxels``
    bounds. The accounting is on *permitted* volume, exactly as the vf-driven loop's
    is — a pocket only banks what its location class actually lets it claim.

    Which is why the share is divided by the forfeiture seen so far before it becomes
    an analytic volume. A pocket large enough to matter in a tow-dense cell always
    straddles a tow it may not claim; asking for the bare share would make every
    pocket land short and leave the arrears to the pockets behind it, which then hit
    the ``pocket_voxels`` ceiling with the debt still outstanding. Compensating from
    the running average instead means the *first* pocket after the process has any
    evidence already asks for the right size. The first pocket has none, so it starts
    optimistic and the redistribution absorbs the difference.

    Infeasible bounds fail here, loudly and before any geometry is generated: if
    ``count x max`` cannot reach the target, or ``count x min`` already overshoots
    it, no allocation exists and reporting a near-miss later would be a worse way to
    say so. Bounds that are only *just* feasible — where the target needs nearly
    every pocket at ``max`` — still fail, but downstream, in the achieved-fraction
    check, since whether they were reachable is a question about the geometry rather
    than about the numbers.
    """

    extents = np.asarray(_cell_extents(spec), dtype=np.float64)
    spacing = np.asarray(spec.voxel.spacing, dtype=np.float64)
    voxel_volume = float(np.prod(spacing))
    voxel_length = _voxel_length(spec)
    shell = spacing * config.exclusion_shell_voxels
    clearance = config.min_clearance_voxels * voxel_length
    interface_shell = config.interface_shell_voxels * voxel_length
    period = (float(extents[0]), float(extents[1]))

    count = int(config.pocket_count or 0)
    min_volume = config.pocket_voxels.min * voxel_volume
    max_volume = config.pocket_voxels.max * voxel_volume
    target_volume = config.target_volume_fraction * float(np.prod(extents))
    target_voxels = target_volume / voxel_volume
    if count * max_volume < target_volume or count * min_volume > target_volume:
        raise ValueError(
            f"silicon.pocket_count={count} cannot reach target_volume_fraction="
            f"{config.target_volume_fraction:g}: {count} pockets bounded by "
            f"pocket_voxels [{config.pocket_voxels.min:g}, {config.pocket_voxels.max:g}] "
            f"span [{count * config.pocket_voxels.min:g}, "
            f"{count * config.pocket_voxels.max:g}] voxels against a target of "
            f"{target_voxels:g} voxels at generation resolution"
        )

    pockets: list[SiliconPocket] = []
    centers: list[npt.NDArray[np.float64]] = []
    radii: list[float] = []
    claimed = 0.0
    rejected = {"oversized": 0, "class": 0, "clearance": 0, "empty": 0, "unplaced": 0}

    banked = 0.0  # permitted volume actually claimed, over analytic volume offered
    offered = 0.0

    for index in range(count):
        share = (target_volume - claimed) / (count - index)
        # What fraction of an offered volume has survived its location class so far.
        yield_so_far = banked / offered if offered > 0.0 else 1.0
        jitter = float(rng.uniform(1.0 - _EXACT_VOLUME_JITTER, 1.0 + _EXACT_VOLUME_JITTER))
        analytic_volume = float(
            np.clip(share * jitter / max(yield_so_far, _MIN_PERMITTED_YIELD), min_volume, max_volume)
        )
        location_class = str(rng.choice(classes, p=probabilities))
        allowed = _allowed_roles(location_class)
        ratios = config.aspect_ratio_max ** (rng.uniform(0.0, 1.0, size=3) - 0.5)
        semi = superellipsoid_semi_axes(analytic_volume, ratios, config.shape_exponent)
        axes = np.asarray(semi, dtype=np.float64)

        low = shell + axes
        high = extents - shell - axes
        if np.any(low >= high):
            rejected["oversized"] += 1
            rejected["unplaced"] += 1
            continue

        candidates = rng.uniform(low, high, size=(config.max_center_attempts, 3))
        sampled_roles = sampler.sample(
            candidates[:, 0], candidates[:, 1], candidates[:, 2]
        ).role_id
        acceptable = np.isin(sampled_roles, allowed)
        if location_class == "interface":
            distance = _nearest_tow_distance(spec, sampler, candidates)
            acceptable = acceptable & (distance <= interface_shell)
        if not np.any(acceptable):
            rejected["class"] += 1

        placed = False
        for attempt in np.flatnonzero(acceptable):
            candidate = candidates[attempt]
            if centers:
                separation = _toroidal_separation(np.asarray(centers), candidate, period)
                required = np.asarray(radii) + float(axes.max()) + clearance
                if np.any(separation < required):
                    rejected["clearance"] += 1
                    continue
            fraction = _permitted_fraction(
                sampler, candidate, semi, config.shape_exponent, allowed
            )
            if fraction <= 0.0:
                rejected["empty"] += 1
                continue
            pockets.append(
                SiliconPocket(
                    index=len(pockets),
                    center=(float(candidate[0]), float(candidate[1]), float(candidate[2])),
                    semi_axes=(float(axes[0]), float(axes[1]), float(axes[2])),
                    exponent=config.shape_exponent,
                    location_class=location_class,
                    analytic_volume=analytic_volume,
                    permitted_fraction=fraction,
                )
            )
            centers.append(candidate)
            radii.append(float(axes.max()))
            claimed += analytic_volume * fraction
            offered += analytic_volume
            banked += analytic_volume * fraction
            placed = True
            break
        if not placed:
            rejected["unplaced"] += 1

    return pockets, claimed, rejected


def build_silicon_field(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
) -> tuple[SiliconField, dict[str, Any]]:
    """Run the seeded pocket process and report what it did.

    Deliberately knows nothing about pores: silicon is placed first and pores yield
    to it, which is what keeps the voxel fields independent of whether pores are on.
    """

    config: SiliconSpec = spec.silicon  # type: ignore[assignment]
    rng = GenerationContext(spec.seed, spec.units).rng(config.seed_namespace)
    extents = np.asarray(_cell_extents(spec), dtype=np.float64)
    spacing = np.asarray(spec.voxel.spacing, dtype=np.float64)
    voxel_volume = float(np.prod(spacing))
    voxel_length = _voxel_length(spec)
    shell = spacing * config.exclusion_shell_voxels
    clearance = config.min_clearance_voxels * voxel_length
    interface_shell = config.interface_shell_voxels * voxel_length
    period = (float(extents[0]), float(extents[1]))

    weights = config.location_weights.normalized()
    classes = np.asarray(LOCATION_CLASSES)
    probabilities = np.asarray([weights[name] for name in LOCATION_CLASSES])

    target_volume = config.target_volume_fraction * float(np.prod(extents))
    ceiling = target_volume * (1.0 + config.vf_tolerance)

    if config.pocket_count is not None:
        # Exact-count mode is a different allocation, not a variation on the loop
        # below; keeping the two apart is what lets the vf-driven path stay
        # byte-identical to what it produced before this mode existed.
        exact_pockets, exact_claimed, exact_rejected = _place_exact_pockets(
            spec, sampler, config, rng, classes, probabilities
        )
        return _assemble_silicon(
            config, exact_pockets, extents, voxel_volume, exact_claimed, exact_rejected
        )

    pockets: list[SiliconPocket] = []
    centers: list[npt.NDArray[np.float64]] = []
    radii: list[float] = []
    claimed = 0.0
    rejected = {"oversized": 0, "class": 0, "clearance": 0, "empty": 0, "overshoot": 0}
    stalled = 0

    while claimed < target_volume and len(pockets) < config.max_pockets:
        if stalled >= config.max_center_attempts:
            # Nothing that still fits inside the tolerance can be placed; stop rather
            # than spin. The achieved-fraction check downstream is what decides
            # whether the shortfall is acceptable.
            break
        location_class = str(rng.choice(classes, p=probabilities))
        allowed = _allowed_roles(location_class)
        semi, analytic_volume = _draw_semi_axes(
            rng,
            (config.pocket_voxels.min, config.pocket_voxels.max),
            voxel_volume,
            config.aspect_ratio_max,
            config.shape_exponent,
        )
        axes = np.asarray(semi, dtype=np.float64)

        # The whole analytic shape has to clear the shell, not just the centre.
        low = shell + axes
        high = extents - shell - axes
        if np.any(low >= high):
            rejected["oversized"] += 1
            stalled += 1
            continue

        # One batched draw of every retry this pocket is allowed, so the stream
        # advances by a fixed amount per pocket regardless of how the tests land.
        attempts = config.max_center_attempts
        candidates = rng.uniform(low, high, size=(attempts, 3))
        sampled_roles = sampler.sample(
            candidates[:, 0], candidates[:, 1], candidates[:, 2]
        ).role_id
        acceptable = np.isin(sampled_roles, allowed)
        if location_class == "interface":
            # Matrix side *and* inside the shell. Allowing centres on the tow side
            # places pockets that the claim rule then refuses almost entirely — a
            # coating has to start from the matrix, which is where residual silicon
            # collects in the first place.
            distance = _nearest_tow_distance(spec, sampler, candidates)
            acceptable = acceptable & (distance <= interface_shell)

        placed = False
        for attempt in np.flatnonzero(acceptable):
            candidate = candidates[attempt]
            if centers:
                separation = _toroidal_separation(np.asarray(centers), candidate, period)
                required = np.asarray(radii) + float(axes.max()) + clearance
                if np.any(separation < required):
                    rejected["clearance"] += 1
                    continue
            fraction = _permitted_fraction(
                sampler, candidate, semi, config.shape_exponent, allowed
            )
            if fraction <= 0.0:
                rejected["empty"] += 1
                continue
            effective = analytic_volume * fraction
            if claimed + effective > ceiling:
                rejected["overshoot"] += 1
                continue
            pockets.append(
                SiliconPocket(
                    index=len(pockets),
                    center=(float(candidate[0]), float(candidate[1]), float(candidate[2])),
                    semi_axes=(float(axes[0]), float(axes[1]), float(axes[2])),
                    exponent=config.shape_exponent,
                    location_class=location_class,
                    analytic_volume=analytic_volume,
                    permitted_fraction=fraction,
                )
            )
            centers.append(candidate)
            radii.append(float(axes.max()))
            claimed += effective
            placed = True
            break

        if placed:
            stalled = 0
        else:
            if not np.any(acceptable):
                rejected["class"] += 1
            stalled += 1

    return _assemble_silicon(config, pockets, extents, voxel_volume, claimed, rejected)


def _assemble_silicon(
    config: SiliconSpec,
    pockets: list[SiliconPocket],
    extents: npt.NDArray[np.float64],
    voxel_volume: float,
    claimed: float,
    rejected: dict[str, int],
) -> tuple[SiliconField, dict[str, Any]]:
    """Turn a placed pocket list into the queried field plus its manifest report."""

    period = (float(extents[0]), float(extents[1]))
    permissions = np.zeros((len(pockets), _ROLE_SLOTS), dtype=bool)
    for row, pocket in enumerate(pockets):
        for role in _allowed_roles(pocket.location_class):
            permissions[row, role] = True

    silicon_field = SiliconField(
        material_id=config.material_id,
        period=period,
        centers=(
            np.asarray([pocket.center for pocket in pockets], dtype=np.float64)
            if pockets
            else np.zeros((0, 3))
        ),
        semi_axes=(
            np.asarray([pocket.semi_axes for pocket in pockets], dtype=np.float64)
            if pockets
            else np.zeros((0, 3))
        ),
        exponents=np.asarray([pocket.exponent for pocket in pockets], dtype=np.float64),
        permissions=permissions,
        pockets=tuple(pockets),
    )
    report = _silicon_report(config, pockets, extents, voxel_volume, claimed, rejected)
    return silicon_field, report


def _silicon_report(
    config: SiliconSpec,
    pockets: list[SiliconPocket],
    extents: npt.NDArray[np.float64],
    voxel_volume: float,
    claimed: float,
    rejected: dict[str, int],
) -> dict[str, Any]:
    """The manifest's ``silicon`` block."""

    cell_volume = float(np.prod(extents))
    voxels = np.asarray([pocket.analytic_volume / voxel_volume for pocket in pockets])
    counts = {name: 0 for name in LOCATION_CLASSES}
    for pocket in pockets:
        counts[pocket.location_class] += 1
    total = max(len(pockets), 1)
    weights = config.location_weights.normalized()
    histogram: dict[str, Any] = {}
    if voxels.size:
        edges = np.linspace(config.pocket_voxels.min, config.pocket_voxels.max, 9)
        histogram = {
            "bin_edges_voxels": [float(value) for value in edges],
            "counts": [int(value) for value in np.histogram(voxels, bins=edges)[0]],
            "min_voxels": float(voxels.min()),
            "max_voxels": float(voxels.max()),
            "mean_voxels": float(voxels.mean()),
        }
    return {
        "enabled": True,
        "material_id": config.material_id,
        "mode": "exact_count" if config.pocket_count is not None else "volume_fraction",
        "requested_pocket_count": config.pocket_count,
        "target_volume_fraction": config.target_volume_fraction,
        "vf_tolerance": config.vf_tolerance,
        "pocket_count": len(pockets),
        "analytic_volume_fraction": float(
            sum(pocket.analytic_volume for pocket in pockets) / cell_volume
        ),
        "permitted_volume_fraction": float(claimed / cell_volume),
        "location_counts": counts,
        "location_expected_counts": {
            name: float(weights[name] * len(pockets)) for name in LOCATION_CLASSES
        },
        "location_observed_fractions": {
            name: counts[name] / total for name in LOCATION_CLASSES
        },
        "pocket_volume_histogram": histogram,
        "rejected": rejected,
        "pockets": [pocket.as_dict(voxel_volume) for pocket in pockets],
    }


@dataclass(frozen=True, slots=True)
class PorePlacement:
    """A pore's geometry, before the phase it landed on has been looked up."""

    center: npt.NDArray[np.float64]
    semi_axes: npt.NDArray[np.float64]
    exponent: float
    shape: str = "ellipsoid"
    family: str = "default"
    location: str = "any"
    quaternion: tuple[float, float, float, float] = _IDENTITY_QUATERNION

    @property
    def radius(self) -> float:
        return float(self.semi_axes.max())


def _pore_family_namespace(config: PoreSpec, family: PoreFamilySpec) -> str:
    """One RNG stream per family, so families cannot reshuffle one another.

    The implicit family keeps the bare ``pores`` namespace: a v0.4 config that never
    heard of families reproduces its v0.4 records exactly.
    """

    if config.uses_implicit_family:
        return config.seed_namespace
    return f"{config.seed_namespace}:{family.name}"


def _draw_penny_axes(
    rng: np.random.Generator,
    family: PoreFamilySpec,
    voxel_volume: float,
    voxel_length: float,
) -> tuple[tuple[float, float, float], float]:
    """Semi-axes of one penny: an oblate spheroid of *prescribed* thickness.

    ``c`` comes from ``thickness_voxels`` and the drawn volume then fixes
    ``a = b = R``, rather than the aspect-ratio jitter every other shape uses. That
    is what makes the record a crack-like disc instead of a squashed blob. The
    ``exponent 2`` record is exact for it, and the ``shape: penny`` name rides along
    so the simulation side can later pick tiprpo's true penny pattern instead.
    """

    volume = float(rng.uniform(family.size_voxels.min, family.size_voxels.max)) * voxel_volume
    half_thickness = 0.5 * float(family.thickness_voxels) * voxel_length  # type: ignore[arg-type]
    radius = math.sqrt(volume / ((4.0 / 3.0) * math.pi * half_thickness))
    return (radius, radius, half_thickness), volume


def _pore_exponent(rng: np.random.Generator, family: PoreFamilySpec) -> float:
    """The exponent this draw uses. Consumes the stream only where v0.4 did."""

    if family.shape != "superellipsoid":
        return 2.0
    if family.exponent is not None:
        return family.exponent
    bounds = family.exponent_range
    if bounds is None:
        return 2.0
    return float(rng.uniform(bounds.min, bounds.max))


def _random_quaternion(rng: np.random.Generator) -> tuple[float, float, float, float]:
    """A uniformly distributed rotation as a unit ``(w, x, y, z)`` quaternion.

    Shoemake's construction: uniform on SO(3), not the "uniform Euler angles" that
    quietly bunch orientations around the poles.
    """

    u1, u2, u3 = (float(value) for value in rng.uniform(0.0, 1.0, size=3))
    r1 = math.sqrt(1.0 - u1)
    r2 = math.sqrt(u1)
    theta1 = 2.0 * math.pi * u2
    theta2 = 2.0 * math.pi * u3
    return (
        r2 * math.cos(theta2),
        r1 * math.sin(theta1),
        r1 * math.cos(theta1),
        r2 * math.sin(theta2),
    )


def _pore_location_allowed(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
    family: PoreFamilySpec,
    candidate: npt.NDArray[np.float64],
    interface_shell: float,
) -> bool:
    """The family's location predicate, on the same machinery silicon uses.

    ``any`` is the v0.4 behaviour and asks nothing (so it consumes no extra work and
    no extra stream). The other four are exactly the silicon location classes: a
    role test on the centre, plus a signed-distance shell test for ``interface``.
    """

    if family.location == "any":
        return True
    allowed = _allowed_roles(family.location)
    point = candidate.reshape(1, 3)
    role = sampler.sample(point[:, 0], point[:, 1], point[:, 2]).role_id
    if not bool(np.isin(role, allowed)[0]):
        return False
    if family.location == "interface":
        distance = _nearest_tow_distance(spec, sampler, point)
        return bool(distance[0] <= interface_shell)
    return True


def place_pores(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
    silicon: SiliconField | None = None,
) -> tuple[tuple[PorePlacement, ...], dict[str, Any]]:
    """Choose pore centres and shapes per family, clearing silicon and one another.

    Pores are placed **after** silicon and yield to it, never the other way round.
    Letting silicon route around pores would be kinder to the pore process, but it
    would make the voxel fields depend on whether pores were enabled — and the
    contract is that they do not, to the byte. So the ordering is fixed: silicon
    first, pores into what is left.

    That makes pore room the scarce resource. When a configuration packs silicon so
    densely that pores cannot be placed, ``attempts_exhausted`` records it and the
    ``pore_count`` check fails the run rather than silently shipping fewer pores.

    ``sampler`` is the final sampler, silicon included, which is what the location
    predicates are asked about — a ``matrix`` pore therefore also declines to sit
    inside a silicon pocket, which it had to clear anyway.

    Pure geometry — the phase each pore landed on is looked up later.
    """

    config: PoreSpec = spec.pores  # type: ignore[assignment]
    context = GenerationContext(spec.seed, spec.units)
    extents = np.asarray(_cell_extents(spec), dtype=np.float64)
    spacing = np.asarray(spec.voxel.spacing, dtype=np.float64)
    voxel_volume = float(np.prod(spacing))
    voxel_length = _voxel_length(spec)
    shell = spacing * config.exclusion_shell_voxels
    clearance = config.min_clearance_voxels * voxel_length
    interface_shell = config.interface_shell_voxels * voxel_length
    period = (float(extents[0]), float(extents[1]))

    placements: list[PorePlacement] = []
    rejected = {"oversized": 0, "clearance": 0, "location": 0, "attempts_exhausted": 0}
    per_family: list[dict[str, Any]] = []

    # Silicon pockets are immovable obstacles by the time this runs.
    fixed_centers = (
        [np.asarray(pocket.center) for pocket in silicon.pockets] if silicon is not None else []
    )
    fixed_radii = [pocket.radius for pocket in silicon.pockets] if silicon is not None else []

    for family in config.resolved_families():
        rng = context.rng(_pore_family_namespace(config, family))
        family_rejected = {"oversized": 0, "clearance": 0, "location": 0, "attempts_exhausted": 0}
        placed_here = 0
        for _ in range(family.count):
            placed = False
            for _attempt in range(config.max_attempts_per_pore):
                exponent = _pore_exponent(rng, family)
                semi, _volume = (
                    _draw_penny_axes(rng, family, voxel_volume, voxel_length)
                    if family.shape == "penny"
                    else _draw_semi_axes(
                        rng,
                        (family.size_voxels.min, family.size_voxels.max),
                        voxel_volume,
                        family.effective_aspect_ratio_max,
                        exponent,
                        fixed_ratios=family.semi_axis_ratios,
                    )
                )
                axes = np.asarray(semi, dtype=np.float64)
                low = shell + axes
                high = extents - shell - axes
                if np.any(low >= high):
                    family_rejected["oversized"] += 1
                    continue
                candidate = rng.uniform(low, high)
                if not _pore_location_allowed(
                    spec, sampler, family, candidate, interface_shell
                ):
                    family_rejected["location"] += 1
                    continue
                occupied = fixed_centers + [item.center for item in placements]
                if occupied:
                    radii = np.asarray(fixed_radii + [item.radius for item in placements])
                    separation = _toroidal_separation(np.asarray(occupied), candidate, period)
                    if np.any(separation < radii + float(axes.max()) + clearance):
                        family_rejected["clearance"] += 1
                        continue
                quaternion = (
                    _random_quaternion(rng)
                    if family.orientation == "random"
                    else _IDENTITY_QUATERNION
                )
                placements.append(
                    PorePlacement(
                        center=candidate,
                        semi_axes=axes,
                        exponent=exponent,
                        shape=family.shape,
                        family=family.name,
                        location=family.location,
                        quaternion=quaternion,
                    )
                )
                placed = True
                placed_here += 1
                break
            if not placed:
                family_rejected["attempts_exhausted"] += 1
        for key, value in family_rejected.items():
            rejected[key] += value
        entry: dict[str, Any] = {
            "name": family.name,
            "shape": family.shape,
            "location": family.location,
            "orientation": family.orientation,
            "requested": family.count,
            "placed": placed_here,
            "rejected": family_rejected,
        }
        if family.semi_axis_ratios is not None:
            entry["semi_axis_ratios"] = list(family.semi_axis_ratios)
        per_family.append(entry)

    rejected_report: dict[str, Any] = dict(rejected)
    rejected_report["families"] = per_family
    return tuple(placements), rejected_report


def finalize_pore_records(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
    placements: tuple[PorePlacement, ...],
    rejected: dict[str, Any],
) -> tuple[tuple[PoreRecord, ...], dict[str, Any]]:
    """Attach the phase each pore landed on and build the exported records.

    The lookup runs against the *final* sampler, silicon included, because
    ``phase_at_center`` is meant to say what the pore actually sits in.
    """

    config: PoreSpec = spec.pores  # type: ignore[assignment]
    extents = np.asarray(_cell_extents(spec), dtype=np.float64)
    records: list[PoreRecord] = []
    if placements:
        centers = np.asarray([item.center for item in placements])
        sampled = sampler.sample(centers[:, 0], centers[:, 1], centers[:, 2])
        for index, item in enumerate(placements):
            records.append(
                PoreRecord(
                    index=index,
                    center=tuple(float(value) for value in item.center),  # type: ignore[arg-type]
                    semi_axes=tuple(float(value) for value in item.semi_axes),  # type: ignore[arg-type]
                    exponent=item.exponent,
                    phase_at_center=int(sampled.material_id[index]),
                    role_at_center=Role(int(sampled.role_id[index])).name.lower(),
                    shape=item.shape,
                    family=item.family,
                    location=item.location,
                    quaternion=item.quaternion,
                )
            )

    cell_volume = float(np.prod(extents))
    achieved = float(sum(record.volume for record in records) / cell_volume)
    families = rejected.pop("families", []) if isinstance(rejected, dict) else []
    for entry in families:
        name = entry["name"]
        entry["analytic_volume_fraction"] = float(
            sum(record.volume for record in records if record.family == name) / cell_volume
        )
    report: dict[str, Any] = {
        "enabled": True,
        "requested_count": config.total_count,
        "count": len(records),
        "shape": config.shape,
        "families": families,
        "analytic_volume_fraction": achieved,
        "rejected": rejected,
        "records": [record.as_dict() for record in records],
    }
    if config.target_volume_fraction is not None:
        target = config.target_volume_fraction
        report["target_volume_fraction"] = target
        report["vf_tolerance"] = config.vf_tolerance
        report["vf_relative_error"] = float(abs(achieved - target) / target)
    return tuple(records), report


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    """Everything a backend needs to reproduce one seeded generation."""

    spec: ProjectSpec
    sampler: "LaminateSampler"
    silicon: SiliconField | None
    pores: tuple[PoreRecord, ...]
    report: dict[str, Any]
    #: Records extracted from an imported defect mask. Held apart from ``pores``
    #: rather than merged into it because the two answer different questions: a
    #: shortfall in ``pores`` is a failed draw the ``pore_count`` check must catch,
    #: while an imported record set is however many components the file contained.
    #: Both are the same kind of geometry and both reach a consumer through
    #: :meth:`defect_metadata` and the HDF5 ``pore_seeds`` table.
    defects: tuple[PoreRecord, ...] = ()

    def pore_metadata(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.pores]

    def defect_metadata(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.defects]

    def metadata(self) -> dict[str, Any]:
        """Sidecar entries describing the seeded content of one generation.

        ``pores`` is the contract the HDF5 exporter and the simulation-side damage
        seeder consume: geometry records in physical units, never a mask. Keys
        appear only when their feature is on, so a purely analytic run carries
        exactly the metadata it always did.
        """

        payload: dict[str, Any] = {}
        if "seeds" in self.report:
            payload["seeds"] = self.report["seeds"]
        if self.silicon is not None:
            payload["silicon"] = {
                "material_id": self.silicon.material_id,
                "role_id": int(Role.SILICON),
                "pocket_count": self.silicon.count,
            }
        if self.spec.pores_enabled:
            payload["pores"] = self.pore_metadata()
        if self.defects:
            payload["defects"] = self.defect_metadata()
        return payload

    def manifest_blocks(self) -> dict[str, Any]:
        """Top-level manifest additions: ``seeds``, ``silicon``, ``pores``, ``variability``."""

        return dict(self.report)


def build_generation_plan(spec: ProjectSpec) -> GenerationPlan:
    """Resolve variability, silicon, and pores into one sampler plus a provenance report.

    Deterministic and cheap to repeat: the backends and the periodicity check each
    call this so that all three speak about exactly the same structure.
    """

    from .laminate import LaminateSampler  # local: laminate types this module for free
    from .variability import apply_variability

    effective, variability_report = apply_variability(spec)
    base = LaminateSampler(effective.laminate, effective.void_material_id)

    report: dict[str, Any] = {}
    if effective.stochastic_enabled:
        context = GenerationContext(effective.seed, effective.units)
        namespaces = []
        if effective.variability.enabled:
            namespaces.append(effective.variability.seed_namespace)
        if effective.silicon_enabled:
            namespaces.append(effective.silicon.seed_namespace)  # type: ignore[union-attr]
        if effective.pores_enabled:
            namespaces.append(effective.pores.seed_namespace)  # type: ignore[union-attr]
        report["seeds"] = {
            "project_seed": effective.seed,
            "derived": context.derived_seeds(tuple(namespaces)),
        }
    if effective.variability.enabled:
        report["variability"] = {"enabled": True, "layers": variability_report}

    # Silicon first, then pores into what is left. The order is load-bearing: it is
    # what makes the voxel fields identical whether or not pores are enabled.
    silicon: SiliconField | None = None
    if effective.silicon_enabled:
        silicon, silicon_report = build_silicon_field(effective, base)
        report["silicon"] = silicon_report

    sampler = LaminateSampler(effective.laminate, effective.void_material_id, silicon)

    pores: tuple[PoreRecord, ...] = ()
    if effective.pores_enabled:
        placements, pore_rejected = place_pores(effective, sampler, silicon)
        pores, pore_report = finalize_pore_records(
            effective, sampler, placements, pore_rejected
        )
        report["pores"] = pore_report

    # Imported defects come last, and change nothing about the sampler: they are
    # measured geometry appended to the record stream, not another claim on the
    # fields. Placing them here is what lets each record report the phase it
    # actually sits in — silicon and all.
    defects: tuple[PoreRecord, ...] = ()
    if effective.imported_defects_enabled:
        from .defects import extract_imported_defects

        defects, defect_report = extract_imported_defects(effective, sampler)
        report["defects"] = defect_report

    return GenerationPlan(
        spec=effective,
        sampler=sampler,
        silicon=silicon,
        pores=pores,
        report=report,
        defects=defects,
    )
