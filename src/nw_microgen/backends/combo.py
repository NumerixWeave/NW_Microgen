"""Analytic combo-voxel sampling: sub-voxel phase fractions and interface normals.

Combo data is sampled **analytically
at coarse resolution** — no 1024-fine generation followed by coarsening. Every
coarse voxel of the project's own ``voxel`` grid is probed with a deterministic
``s**3`` midpoint lattice (``s = combo_voxel.subsamples_per_axis``), each probe
classified by the *same* :class:`~nw_microgen.geometry.laminate.LaminateSampler`
the voxelizer uses. No RNG is touched anywhere in this module: given a generation
plan, combo output is pure geometry.

Three things here are load-bearing and easy to break by accident.

**One classifier.** Fractions come from ``sampler.sample(...).role_id``, so the
phase precedence (silicon > tow > matrix, z-face matrix layers, pores absent from
every field) is not restated here — it is inherited. A second copy of that
precedence would drift from the voxelizer's within one release.

**Normals are analytic where a single implicit separates the pair.** Tow/matrix
normals come from the tow superellipse implicit, silicon/anything from the pocket
superellipsoid, both differentiated exactly and mapped into global ``xyz``. Only
pairs with no single separating surface — warp/weft at a crossover, matrix against
an adjacent interlayer, anything touching VOID — fall back to the least-squares
plane fit described in :func:`_plane_fit_normals`. The split is reported per SVE so
a consumer can see how much of a file rests on the fallback.

**Chunking bounds memory, not just time.** ``combo_voxel.max_chunk_points`` caps
sub-sample points per chunk; chunks are contiguous runs of the flattened ``(x, y)``
column index, so a chunk is an x-slab (plus at most one partial y-strip) and the
silicon field's bounding-box pruning still works. The normal pass re-evaluates
sub-samples only for the voxels that actually need the fallback, so the per-label
first moments never have to be carried through the counting pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..constants import Role
from ..core.grid import VoxelGrid
from ..geometry.laminate import LaminateSampler
from ..geometry.sections import (
    superellipse_gradient,
    superellipsoid_gradient,
    superellipsoid_signed_distance,
)
from ..geometry.stochastic import GenerationPlan, SiliconField, build_generation_plan
from ..geometry.weave import tow_chart
from ..models import ComboVoxelSpec, FlatDomainSpec, ProjectSpec, WovenLayerSpec

#: Role ids are small; a fixed slot table keeps the counting pass a plain scatter.
_ROLE_SLOTS = 16

#: Fractions are emitted as ``q / _FRACTION_QUANTUM`` with integer ``q`` summing to
#: the quantum. ``2**23`` is the largest power of two whose partial sums are all
#: exactly representable in float32 (the mantissa is 24 bits), which is what makes
#: ``vol_frac.sum(axis=0) == 1.0`` hold *bit-exactly, in any summation order* —
#: numpy's pairwise reduction included. Quantization costs at most one float32 ulp,
#: and for the common ``s in {2, 4, 8}`` it costs nothing at all: ``count / s**3``
#: is already an exact multiple of the quantum.
_FRACTION_QUANTUM = 1 << 23

#: Below this the analytic gradient is not a direction, only rounding noise (a
#: voxel centre sitting exactly on a tow axis, say). Those voxels take the fallback.
_GRADIENT_FLOOR = 1e-30

#: How a composite voxel's normal was obtained, in manifest-report order.
NORMAL_SOURCES = ("tow_implicit", "silicon_sdf", "plane_fit")

#: Degenerate tie-break for a plane fit with no gradient at all (a perfectly
#: balanced arrangement). Deterministic and unit, which is what the contract asks
#: for; it is counted as a plane fit and should be vanishingly rare.
_DEGENERATE_NORMAL = (0.0, 0.0, 1.0)

KIND_PURE = 0
KIND_TWO_PHASE = 1
KIND_MULTI = 2


@dataclass(frozen=True, slots=True)
class ComboField:
    """The staked combo contract, in memory, on the coarse ``[x, y, z]`` grid."""

    grid: VoxelGrid
    #: Phase labels (``role_id`` values), ascending. Row order of ``vol_frac``.
    labels: tuple[int, ...]
    label_names: tuple[str, ...]
    vol_frac: npt.NDArray[np.float32]  # [n_labels, nx, ny, nz]
    pair: npt.NDArray[np.uint8]  # [2, nx, ny, nz]
    normal: npt.NDArray[np.float32]  # [3, nx, ny, nz]
    kind: npt.NDArray[np.uint8]  # [nx, ny, nz]
    subsamples_per_axis: int
    multi_epsilon: float
    #: Largest ``|1 - sum(fractions)|`` seen *before* quantization, in float32.
    #: Zero by construction whenever ``s**3`` is a power of two; otherwise about one
    #: float32 ulp. A number far from either would mean a label went missing.
    max_fraction_residual: float
    normal_source_counts: dict[str, int]

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.grid.shape

    def labels_json_payload(self) -> list[dict[str, Any]]:
        """``labels_json``: row order of ``vol_frac``, as an ordered list."""

        return [
            {"row": row, "id": int(label), "name": name}
            for row, (label, name) in enumerate(zip(self.labels, self.label_names))
        ]

    def kind_histogram(self) -> dict[str, int]:
        counts = np.bincount(self.kind.ravel(), minlength=3)
        return {
            "pure": int(counts[KIND_PURE]),
            "two_phase": int(counts[KIND_TWO_PHASE]),
            "multi": int(counts[KIND_MULTI]),
        }

    def pair_counts(self) -> dict[str, int]:
        """Composite-voxel counts per ordered ``majority|minority`` pair."""

        composite = self.kind != KIND_PURE
        if not np.any(composite):
            return {}
        majority = self.pair[0][composite].astype(np.int64)
        minority = self.pair[1][composite].astype(np.int64)
        packed = majority * _ROLE_SLOTS + minority
        values, counts = np.unique(packed, return_counts=True)
        order = np.argsort(-counts, kind="stable")
        return {
            f"{_role_name(int(value) // _ROLE_SLOTS)}|{_role_name(int(value) % _ROLE_SLOTS)}": int(
                count
            )
            for value, count in zip(values[order], counts[order])
        }

    def report(self) -> dict[str, Any]:
        """The per-SVE ``combo`` manifest block."""

        return {
            "subsamples_per_axis": self.subsamples_per_axis,
            "subsamples_per_voxel": self.subsamples_per_axis**3,
            "multi_epsilon": self.multi_epsilon,
            "shape_xyz": [int(value) for value in self.shape],
            "labels": [
                {"row": entry["row"], "id": entry["id"], "name": entry["name"]}
                for entry in self.labels_json_payload()
            ],
            "composite_voxel_count": int(np.count_nonzero(self.kind != KIND_PURE)),
            "kind_histogram": self.kind_histogram(),
            "pair_counts": self.pair_counts(),
            "max_fraction_residual": self.max_fraction_residual,
            "normal_source_counts": dict(self.normal_source_counts),
        }


def _role_name(value: int) -> str:
    try:
        return Role(value).name
    except ValueError:
        return f"role_{value}"


def subsample_offsets(
    subsamples_per_axis: int, spacing: tuple[float, float, float]
) -> npt.NDArray[np.float64]:
    """Midpoint sub-sample offsets from a coarse voxel centre, ``[s**3, 3]``.

    The lattice is the cell-centre rule: offset ``((k + 0.5) / s - 0.5) * d`` per
    axis. Two properties follow and both are used elsewhere. It is symmetric about
    the voxel centre, so the plane fit's first moments of a field stratified along
    one axis vanish in the other two *to rounding*. And it coincides exactly with
    the centres of a uniform grid refined by ``s`` — which is what lets a brute-force
    fine voxelization at ``spacing / s`` be compared to these fractions block by
    block, and what lets the ComBoNormal oracle be fed the identical point set.
    """

    if subsamples_per_axis < 1:
        raise ValueError("subsamples_per_axis must be positive")
    fractions = (np.arange(subsamples_per_axis, dtype=np.float64) + 0.5) / subsamples_per_axis - 0.5
    axes = [fractions * float(component) for component in spacing]
    grid = np.meshgrid(*axes, indexing="ij")
    return np.stack([component.ravel() for component in grid], axis=-1)


def _second_moments(offsets: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Diagonal of the sub-sample design matrix ``sum(dp dp^T)``.

    Only the diagonal, because the midpoint lattice is a tensor product centred on
    the voxel: every off-diagonal entry is a product of two independent centred sums
    and is therefore exactly zero. Using the analytic diagonal rather than forming
    the matrix keeps the plane fit a division.
    """

    return np.sum(offsets * offsets, axis=0)


#: Translation of the in-domain window, in whole periods. Only the periodicity
#: check moves it; see :func:`sample_combo_field`.
_NO_SHIFT = (0.0, 0.0)


def _flat_valid(
    domain: FlatDomainSpec,
    total_thickness: float,
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    shift: tuple[float, float] = _NO_SHIFT,
) -> npt.NDArray[np.bool_]:
    """The voxel backend's in-domain test, verbatim, so both agree on VOID.

    ``shift`` slides the x/y window with the grid. It is deliberately *not* a wrap:
    making the test periodic would let a padded voxel report wrapped structure where
    the fine voxel backend reports VOID, and the block-consistency guarantee between
    the two would quietly stop holding.
    """

    return (
        (x >= shift[0])
        & (x < shift[0] + domain.length)
        & (y >= shift[1])
        & (y < shift[1] + domain.width)
        & (z >= 0.0)
        & (z < total_thickness)
    )


def _columns_per_chunk(config: ComboVoxelSpec, nz: int) -> int:
    """How many ``(x, y)`` columns fit inside the point budget. At least one."""

    per_column = nz * config.subsamples_per_voxel
    return max(1, config.max_chunk_points // max(per_column, 1))


def _count_subsamples(
    spec: ProjectSpec,
    sampler: LaminateSampler,
    grid: VoxelGrid,
    config: ComboVoxelSpec,
    offsets: npt.NDArray[np.float64],
    shift: tuple[float, float],
) -> npt.NDArray[np.uint16]:
    """Sub-sample role counts per coarse voxel, ``[_ROLE_SLOTS, nx, ny, nz]``.

    ``uint16`` is safe because ``s**3 <= 512``; the whole table is 16 slots regardless
    of how many phases the project actually has, which keeps the scatter a plain
    indexed assignment instead of a per-chunk label reconciliation.
    """

    domain = spec.domain
    assert isinstance(domain, FlatDomainSpec)  # enforced by ProjectSpec validation
    nx, ny, nz = grid.shape
    counts = np.zeros((_ROLE_SLOTS, nx, ny, nz), dtype=np.uint16)

    z_centers = grid.axis_centers(2)
    x_centers = grid.axis_centers(0)
    y_centers = grid.axis_centers(1)
    columns = nx * ny
    step = _columns_per_chunk(config, nz)

    for start in range(0, columns, step):
        stop = min(start + step, columns)
        column_index = np.arange(start, stop)
        ix = column_index // ny
        iy = column_index % ny

        # [columns, nz, s**3] — the chunk's whole point set, and the only place peak
        # memory is decided.
        px = x_centers[ix][:, None, None] + offsets[None, None, :, 0]
        py = y_centers[iy][:, None, None] + offsets[None, None, :, 1]
        pz = z_centers[None, :, None] + offsets[None, None, :, 2]
        px, py, pz = np.broadcast_arrays(px, py, pz)

        valid = _flat_valid(domain, sampler.total_thickness, px, py, pz, shift)
        roles = sampler.sample(px, py, pz, valid=valid).role_id

        for role in np.unique(roles):
            counts[int(role), ix, iy, :] = np.count_nonzero(roles == role, axis=-1).astype(
                np.uint16
            )

    return counts


def _quantized_fractions(
    counts: npt.NDArray[np.uint16], subsamples_per_voxel: int
) -> tuple[npt.NDArray[np.float32], float]:
    """Fractions that sum to exactly 1.0 in float32, plus the pre-normalization residual.

    Largest-remainder (Hamilton) apportionment of ``_FRACTION_QUANTUM`` units over
    the labels: floor each share, then hand the leftover units to the largest
    remainders, ties broken by ascending label row so the result is deterministic.
    Because every emitted value is ``q / 2**23`` with ``0 <= q <= 2**23``, each value
    *and every partial sum* is exact in float32 — the "sums to 1" clause of the
    contract holds bit-exactly rather than to a tolerance, whatever order a consumer
    reduces in.

    Runs blocked over the flattened voxel axis so the int64 working arrays never
    exist at full volume.
    """

    n_labels, nx, ny, nz = counts.shape
    flat = counts.reshape(n_labels, -1)
    total = flat.shape[1]
    result = np.empty((n_labels, total), dtype=np.float32)
    residual = 0.0

    block = max(1, 4_000_000 // max(n_labels, 1))
    scale = _FRACTION_QUANTUM / float(subsamples_per_voxel)
    rows = np.arange(n_labels, dtype=np.int64)[:, None]

    for start in range(0, total, block):
        stop = min(start + block, total)
        chunk = flat[:, start:stop].astype(np.float64)

        raw = (chunk / float(subsamples_per_voxel)).astype(np.float32)
        residual = max(residual, float(np.max(np.abs(1.0 - raw.sum(axis=0, dtype=np.float32)))))

        scaled = chunk * scale
        base = np.floor(scaled).astype(np.int64)
        deficit = _FRACTION_QUANTUM - base.sum(axis=0)
        remainder = scaled - base
        order = np.argsort(-remainder, axis=0, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(rows, order.shape), axis=0)
        base += (rank < deficit[None, :]).astype(np.int64)
        result[:, start:stop] = (base / _FRACTION_QUANTUM).astype(np.float32)

    return result.reshape(n_labels, nx, ny, nz), residual


def _pair_and_kind(
    fractions: npt.NDArray[np.float32],
    labels: npt.NDArray[np.uint8],
    multi_epsilon: float,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """``pair`` and ``kind`` from the normalized fractions.

    ``pair[0]`` is the volumetric majority. Ties between equal fractions resolve to
    the lower label id (stable sort over ascending label rows), which makes the pair
    a function of the geometry alone. A voxel with a single non-zero label is pure
    and repeats its own label in ``pair[1]``, per the contract.
    """

    n_labels = fractions.shape[0]
    flat = fractions.reshape(n_labels, -1)
    total = flat.shape[1]
    pair = np.empty((2, total), dtype=np.uint8)
    kind = np.empty(total, dtype=np.uint8)

    block = max(1, 4_000_000 // max(n_labels, 1))
    for start in range(0, total, block):
        stop = min(start + block, total)
        chunk = flat[:, start:stop]
        order = np.argsort(-chunk, axis=0, kind="stable")
        ranked = np.take_along_axis(chunk, order, axis=0)

        first = labels[order[0]]
        second_frac = ranked[1] if n_labels > 1 else np.zeros(stop - start, dtype=np.float32)
        pure = second_frac <= 0.0
        second = labels[order[1]] if n_labels > 1 else first
        pair[0, start:stop] = first
        pair[1, start:stop] = np.where(pure, first, second)

        third_frac = ranked[2] if n_labels > 2 else np.zeros(stop - start, dtype=np.float32)
        chunk_kind = np.where(third_frac > multi_epsilon, KIND_MULTI, KIND_TWO_PHASE)
        kind[start:stop] = np.where(pure, KIND_PURE, chunk_kind).astype(np.uint8)

    shape = fractions.shape[1:]
    return pair.reshape((2,) + shape), kind.reshape(shape)


def _voxel_centers(
    grid: VoxelGrid, indices: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    ix, iy, iz = np.unravel_index(indices, grid.shape)
    return np.stack(
        [
            grid.axis_centers(0)[ix],
            grid.axis_centers(1)[iy],
            grid.axis_centers(2)[iz],
        ],
        axis=-1,
    )


def _tow_normal_directions(
    layer: WovenLayerSpec,
    family: int,
    s_values: npt.NDArray[np.float64],
    u_values: npt.NDArray[np.float64],
    z_local: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Exact outward normal of one tow's superellipse envelope, in global ``xyz``.

    The tow implicit is written in the textile chart on ``(t, v)``: ``t`` is the
    transverse offset from the tow's own centre line and ``v`` the vertical offset
    from its undulating centre height. Both are affine-plus-undulation functions of
    the material coordinates, so the chain rule is closed form. Writing ``c``/``sn``
    for the ply angle's cosine/sine and ``m`` for the crossover slope
    ``amplitude * dlevel/dchart``, the warp family has

        dt = (-sn, c, 0)          dv = (-m c, -m sn, 1)

    and the weft family, whose chart axes swap roles,

        dt = (c, sn, 0)           dv = ( m sn, -m c, 1)

    so the global gradient is ``g_t * dt + g_v * dv`` with ``(g_t, g_v)`` the
    superellipse gradient. The result points *out* of the tow. It is exact, not a
    finite difference: at ``angle_deg = 0`` and zero slope it reduces to the
    section normal in the ``y``/``z`` plane, which is the check
    ``test_tow_normal_is_the_section_normal_without_undulation`` pins.
    """

    chart = tow_chart(layer, s_values, u_values, z_local)
    cosine = chart.cosine
    sine = chart.sine
    if family == int(Role.WARP):
        tow = layer.weave.warp
        transverse = chart.warp_offset_transverse
        vertical = chart.warp_offset_vertical
        slope = chart.warp_slope
        grad_t, grad_v = superellipse_gradient(
            transverse, vertical, tow.width, tow.height, tow.section_power
        )
        nx = grad_t * (-sine) + grad_v * (-slope * cosine)
        ny = grad_t * cosine + grad_v * (-slope * sine)
    else:
        tow = layer.weave.weft
        transverse = chart.weft_offset_transverse
        vertical = chart.weft_offset_vertical
        slope = chart.weft_slope
        grad_t, grad_v = superellipse_gradient(
            transverse, vertical, tow.width, tow.height, tow.section_power
        )
        nx = grad_t * cosine + grad_v * (slope * sine)
        ny = grad_t * sine + grad_v * (-slope * cosine)
    return np.stack([nx, ny, grad_v], axis=-1)


def _nearest_pocket(
    silicon: SiliconField,
    points: npt.NDArray[np.float64],
    slack: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """For each point, the pocket whose surface is nearest, and the offset to it.

    Queries wrap onto the x/y torus exactly as ``SiliconField.claim`` does, so a
    voxel near a face is measured against the same pocket that claimed its
    sub-samples. ``slack`` widens each pocket's bounding box by one coarse voxel per
    axis, which is what a composite voxel's centre can be away from a surface its
    sub-samples straddle — a pocket smaller than a voxel would otherwise be missed.
    Candidate pockets are narrowed by a sorted-x range query first; without it this
    is quadratic in a cell carrying thousands of pockets.

    Returns ``-1`` for points no pocket reaches; the caller sends those to the
    plane fit rather than inventing a surface.
    """

    count = points.shape[0]
    best = np.full(count, -1, dtype=np.int64)
    best_distance = np.full(count, np.inf, dtype=np.float64)
    offsets = np.zeros((count, 3), dtype=np.float64)
    if silicon.count == 0 or count == 0:
        return best, offsets

    length, width = silicon.period
    query = np.stack(
        [np.mod(points[:, 0], length), np.mod(points[:, 1], width), points[:, 2]], axis=-1
    )
    order = np.argsort(query[:, 0], kind="stable")
    sorted_x = query[order, 0]

    for pocket in range(silicon.count):
        center = silicon.centers[pocket]
        semi = silicon.semi_axes[pocket]
        reach = semi + slack
        low = int(np.searchsorted(sorted_x, center[0] - reach[0], side="left"))
        high = int(np.searchsorted(sorted_x, center[0] + reach[0], side="right"))
        if high <= low:
            continue
        candidates = order[low:high]
        delta = query[candidates] - center
        near = np.all(np.abs(delta) <= reach, axis=-1)
        candidates = candidates[near]
        if candidates.size == 0:
            continue
        delta = delta[near]
        distance = np.abs(
            superellipsoid_signed_distance(delta, semi, float(silicon.exponents[pocket]))
        )
        improved = distance < best_distance[candidates]
        chosen = candidates[improved]
        best[chosen] = pocket
        best_distance[chosen] = distance[improved]
        offsets[chosen] = delta[improved]

    return best, offsets


def _plane_fit_normals(
    spec: ProjectSpec,
    sampler: LaminateSampler,
    config: ComboVoxelSpec,
    offsets: npt.NDArray[np.float64],
    moments: npt.NDArray[np.float64],
    centers: npt.NDArray[np.float64],
    majority: npt.NDArray[np.uint8],
    minority: npt.NDArray[np.uint8],
    shift: tuple[float, float],
) -> npt.NDArray[np.float64]:
    """Least-squares interface normal from the sub-sample indicator field.

    **The estimator.** Give each sub-sample ``j`` of a voxel the signed indicator
    ``chi_j = +1`` when it classified as the majority phase, ``-1`` when it
    classified as the minority phase, and ``0`` for any third phase — that zero is
    the weighting, and it is why a ``multi`` voxel's normal still describes the
    exported pair rather than a three-way average. Fit the affine field
    ``phi(p) = a . (p - p_centre) + b`` to ``chi`` in the least-squares sense. The
    normal equations give ``a = M^-1 sum_j chi_j dp_j`` with ``M = sum_j dp_j dp_j^T``,
    and ``M`` is exactly diagonal for the midpoint lattice, so this is one division
    per axis. ``phi`` increases toward the majority, hence ``a`` points *out of the
    minority into the majority* — the staked convention, with no sign fixup.

    The precondition by ``M`` (rather than a bare centroid difference) is what keeps
    the estimator honest on anisotropic voxels: with ``dz != dx`` the raw moment is
    biased toward the long axis, and ``M^-1`` removes exactly that bias. For an
    interface perpendicular to an axis the other two components cancel by the
    lattice's symmetry, so a flat ply interface returns ``+/- z`` to rounding.

    Sub-samples are re-evaluated here rather than cached from the counting pass: the
    per-label first moments would be a ``[16, 3, nx, ny, nz]`` array, and only a few
    percent of voxels ever need them.
    """

    domain = spec.domain
    assert isinstance(domain, FlatDomainSpec)
    count = centers.shape[0]
    normals = np.zeros((count, 3), dtype=np.float64)
    if count == 0:
        return normals

    per_voxel = offsets.shape[0]
    block = max(1, config.max_chunk_points // per_voxel)
    for start in range(0, count, block):
        stop = min(start + block, count)
        points = centers[start:stop, None, :] + offsets[None, :, :]
        px = points[..., 0]
        py = points[..., 1]
        pz = points[..., 2]
        valid = _flat_valid(domain, sampler.total_thickness, px, py, pz, shift)
        roles = sampler.sample(px, py, pz, valid=valid).role_id
        chi = (roles == majority[start:stop, None]).astype(np.float64) - (
            roles == minority[start:stop, None]
        ).astype(np.float64)
        normals[start:stop] = (chi @ offsets) / moments

    return normals


def _normalize_rows(
    vectors: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    norms = np.linalg.norm(vectors, axis=-1)
    usable = norms > _GRADIENT_FLOOR
    result = np.zeros_like(vectors)
    result[usable] = vectors[usable] / norms[usable][:, None]
    return result, usable


def _composite_normals(
    spec: ProjectSpec,
    plan: GenerationPlan,
    grid: VoxelGrid,
    config: ComboVoxelSpec,
    pair: npt.NDArray[np.uint8],
    kind: npt.NDArray[np.uint8],
    offsets: npt.NDArray[np.float64],
    shift: tuple[float, float],
) -> tuple[npt.NDArray[np.float32], dict[str, int]]:
    """Unit normals for every composite voxel; zero vectors elsewhere.

    Routing, in order: a pair containing SILICON takes the pocket superellipsoid's
    gradient, a tow/matrix pair inside a woven ply takes that tow's superellipse
    gradient, and everything else — warp against weft at a crossover, matrix against
    an adjacent interlayer, any pair touching VOID — takes the plane fit. An analytic
    branch that returns a degenerate gradient (a voxel centred exactly on a tow axis,
    or a point no pocket reaches) is demoted to the fallback rather than emitting
    noise.
    """

    sampler = plan.sampler
    normal = np.zeros((3,) + grid.shape, dtype=np.float32)
    sources = dict.fromkeys(NORMAL_SOURCES, 0)

    composite = np.flatnonzero((kind != KIND_PURE).ravel())
    if composite.size == 0:
        return normal, sources

    centers = _voxel_centers(grid, composite)
    majority = pair[0].ravel()[composite]
    minority = pair[1].ravel()[composite]
    resolved = np.zeros((composite.size, 3), dtype=np.float64)
    done = np.zeros(composite.size, dtype=bool)

    silicon_value = int(Role.SILICON)
    is_silicon = (majority == silicon_value) | (minority == silicon_value)

    # --- silicon against anything: the pocket surface separates the pair ---------
    if plan.silicon is not None and np.any(is_silicon):
        selected = np.flatnonzero(is_silicon)
        slack = np.asarray(grid.spacing, dtype=np.float64)
        pocket, delta = _nearest_pocket(plan.silicon, centers[selected], slack)
        found = pocket >= 0
        if np.any(found):
            rows = selected[found]
            gradient = np.zeros((rows.size, 3), dtype=np.float64)
            for index in np.unique(pocket[found]):
                mask = pocket[found] == index
                gradient[mask] = superellipsoid_gradient(
                    delta[found][mask],
                    plan.silicon.semi_axes[index],
                    float(plan.silicon.exponents[index]),
                )
            unit, usable = _normalize_rows(gradient)
            # The gradient points out of the pocket; flip when silicon is the
            # majority so the vector still points out of pair[1] into pair[0].
            sign = np.where(minority[rows] == silicon_value, 1.0, -1.0)
            accepted = rows[usable]
            resolved[accepted] = unit[usable] * sign[usable][:, None]
            done[accepted] = True

    # --- tow against the matrix of its own woven ply -----------------------------
    tow_roles = (int(Role.WARP), int(Role.WEFT))
    matrix_role = int(Role.MATRIX)
    is_tow_matrix = (
        ~done
        & (
            (np.isin(majority, tow_roles) & (minority == matrix_role))
            | (np.isin(minority, tow_roles) & (majority == matrix_role))
        )
    )
    if np.any(is_tow_matrix):
        selected = np.flatnonzero(is_tow_matrix)
        layers = sampler.layer_indices(centers[selected, 2])
        bounds = sampler.boundaries
        for layer_id, layer in enumerate(spec.laminate.layers):
            if not isinstance(layer, WovenLayerSpec):
                continue
            in_layer = np.flatnonzero(layers == layer_id)
            if in_layer.size == 0:
                continue
            rows = selected[in_layer]
            family = np.where(
                np.isin(majority[rows], tow_roles), majority[rows], minority[rows]
            )
            mid = 0.5 * (bounds[layer_id] + bounds[layer_id + 1])
            for value in tow_roles:
                take = np.flatnonzero(family == value)
                if take.size == 0:
                    continue
                subset = rows[take]
                gradient = _tow_normal_directions(
                    layer,
                    value,
                    centers[subset, 0],
                    centers[subset, 1],
                    centers[subset, 2] - mid,
                )
                unit, usable = _normalize_rows(gradient)
                # Out of the tow; flip when the tow is the majority phase.
                sign = np.where(minority[subset] == value, 1.0, -1.0)
                accepted = subset[usable]
                resolved[accepted] = unit[usable] * sign[usable][:, None]
                done[accepted] = True
        sources["tow_implicit"] = int(np.count_nonzero(done & is_tow_matrix))

    sources["silicon_sdf"] = int(np.count_nonzero(done)) - sources["tow_implicit"]

    # --- everything else: least-squares plane fit on the indicator field ---------
    remaining = np.flatnonzero(~done)
    if remaining.size:
        moments = _second_moments(offsets)
        fitted = _plane_fit_normals(
            spec,
            sampler,
            config,
            offsets,
            moments,
            centers[remaining],
            majority[remaining],
            minority[remaining],
            shift,
        )
        unit, usable = _normalize_rows(fitted)
        unit[~usable] = _DEGENERATE_NORMAL
        resolved[remaining] = unit
        sources["plane_fit"] = int(remaining.size)

    flat = normal.reshape(3, -1)
    flat[:, composite] = resolved.T.astype(np.float32)
    return normal, sources


def sample_combo_field(
    spec: ProjectSpec,
    *,
    plan: GenerationPlan | None = None,
    grid: VoxelGrid | None = None,
    domain_shift: tuple[float, float] = _NO_SHIFT,
) -> ComboField:
    """Sample analytic combo-voxel fractions, pairs, normals, and kinds.

    ``plan`` lets a caller that already resolved the seeded content — the exporter,
    which also needs it for the fine voxel fields — avoid running the pocket process
    twice; building it here or passing it in gives the same result.

    ``grid`` and ``domain_shift`` together translate the sampled window by whole x/y
    periods, which is how periodicity is checked here: the sampler is queried at
    ``p`` and at ``p + L``, exactly as ``analysis.periodicity_mismatch`` does for the
    fine fields. Comparing a volume's first and last voxel layers instead would
    measure mirror symmetry about the origin and fail on any structure that is not
    even (a 5-harness satin whose repeat equals the domain length, for one); see
    "Periodicity validation" in ``docs/architecture.md``.

    The *structure* always comes from ``plan.spec`` (the variability-adjusted spec
    both backends share), but the ``combo_voxel`` settings come from the spec passed
    in. Variability never touches that block, so the two agree whenever the plan was
    built from this spec — and when they do not, the caller asked for a particular
    ``subsamples_per_axis`` and quietly sampling at the plan's would not be an answer.
    """

    from .voxel import build_voxel_grid  # local: voxel imports nothing from here

    config = spec.combo_voxel
    plan = plan if plan is not None else build_generation_plan(spec)
    spec = plan.spec
    if not isinstance(spec.domain, FlatDomainSpec):
        raise ValueError("combo-voxel sampling is only supported for flat domains")

    grid = grid if grid is not None else build_voxel_grid(spec)
    offsets = subsample_offsets(config.subsamples_per_axis, grid.spacing)

    counts = _count_subsamples(spec, plan.sampler, grid, config, offsets, domain_shift)
    present = np.flatnonzero(counts.reshape(_ROLE_SLOTS, -1).any(axis=1))
    labels = present.astype(np.uint8)

    fractions, residual = _quantized_fractions(counts[present], config.subsamples_per_voxel)
    del counts
    pair, kind = _pair_and_kind(fractions, labels, config.multi_epsilon)
    normal, sources = _composite_normals(
        spec, plan, grid, config, pair, kind, offsets, domain_shift
    )

    return ComboField(
        grid=grid,
        labels=tuple(int(value) for value in labels),
        label_names=tuple(_role_name(int(value)) for value in labels),
        vol_frac=fractions,
        pair=pair,
        normal=normal,
        kind=kind,
        subsamples_per_axis=config.subsamples_per_axis,
        multi_epsilon=config.multi_epsilon,
        max_fraction_residual=residual,
        normal_source_counts=sources,
    )


__all__ = [
    "KIND_MULTI",
    "KIND_PURE",
    "KIND_TWO_PHASE",
    "NORMAL_SOURCES",
    "ComboField",
    "sample_combo_field",
    "subsample_offsets",
]
