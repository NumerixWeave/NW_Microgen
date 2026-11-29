from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..backends.mesh import StructuredHexMesh
from ..constants import Role
from ..core.volume import MicrostructureVolume
from ..geometry.stochastic import GenerationPlan, build_generation_plan
from ..models import FlatDomainSpec, ProjectSpec

_MAX_SAMPLES_PER_AXIS = 64


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    passed: bool
    message: str
    value: float | int | str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _periodicity_lattice(spec: ProjectSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic sample lattice spanning one period of a flat domain.

    Resolution follows the requested voxel spacing so the check speaks about the
    field that actually gets exported, capped so that a fine grid does not turn a
    sanity check into a second full generation.
    """

    domain = spec.domain
    assert isinstance(domain, FlatDomainSpec)  # guarded by the caller
    extents = (domain.length, domain.width)
    axes = []
    for index, extent in enumerate(extents):
        count = min(int(np.ceil(extent / spec.voxel.spacing[index])), _MAX_SAMPLES_PER_AXIS)
        axes.append((np.arange(max(count, 1)) + 0.5) * extent / max(count, 1))
    boundaries = np.asarray(spec.laminate.boundaries, dtype=np.float64)
    midpoints = 0.5 * (boundaries[:-1] + boundaries[1:])
    quarters = boundaries[:-1] + 0.25 * np.diff(boundaries)
    w = np.sort(np.concatenate([midpoints, quarters]))
    return np.meshgrid(axes[0], axes[1], w, indexing="ij")


def periodicity_mismatch(
    spec: ProjectSpec,
    axis: str,
    field: str = "material_id",
) -> float:
    """Fraction of sample points whose field changes under a one-period translation.

    The laminate sampler is queried at ``p`` and at ``p + L`` along ``axis``, which
    is the only formulation that actually tests periodicity. Comparing the first and
    last voxel layers instead measures mirror symmetry about the domain origin: it
    passes an origin-centred plain weave and wrongly fails a satin whose repeat is
    perfectly periodic but not even about ``x = 0``.

    ``instance_id`` is deliberately not comparable this way — a tow one period over
    is a different tow instance by construction.
    """

    if axis not in ("x", "y"):
        raise ValueError(f"periodic axis must be 'x' or 'y', got {axis!r}")
    if not isinstance(spec.domain, FlatDomainSpec):
        raise ValueError("periodicity is only defined for flat domains")
    if field == "instance_id":
        raise ValueError("instance_id is not periodic by construction; compare roles or materials")

    s, u, w = _periodicity_lattice(spec)
    period = spec.domain.length if axis == "x" else spec.domain.width
    shift_s = s + period if axis == "x" else s
    shift_u = u if axis == "x" else u + period

    # The full generation plan, not a bare laminate sampler: with silicon enabled
    # the pockets are part of the structure whose periodicity is being asserted,
    # and a check that quietly ignored them would be worth nothing.
    sampler = build_generation_plan(spec).sampler
    base = sampler.sample(s, u, w)
    shifted = sampler.sample(shift_s, shift_u, w)

    left = np.asarray(getattr(base, field))
    right = np.asarray(getattr(shifted, field))
    if field.startswith("orientation_"):
        # A fibre axis is equivalent to its negation, so compare directions modulo sign.
        norms_left = np.linalg.norm(left, axis=-1)
        norms_right = np.linalg.norm(right, axis=-1)
        active = (norms_left > 1e-12) & (norms_right > 1e-12)
        both_absent = (norms_left <= 1e-12) & (norms_right <= 1e-12)
        alignment = np.abs(np.sum(left * right, axis=-1)) / np.where(
            active, norms_left * norms_right, 1.0
        )
        aligned = active & (alignment > 1.0 - 1e-5)
        return float(np.mean(~(aligned | both_absent)))
    return float(np.mean(left != right))


def check_periodicity(spec: ProjectSpec) -> list[CheckResult]:
    """Validate every axis the project declares periodic."""

    results: list[CheckResult] = []
    tolerance = spec.validation.periodicity_tolerance
    for axis in spec.validation.periodic_axes:
        for field in ("material_id", "role_id", "orientation_e1"):
            mismatch = periodicity_mismatch(spec, axis, field)
            results.append(
                CheckResult(
                    f"periodic_{axis}_{field}",
                    mismatch <= tolerance,
                    f"'{field}' repeats under a one-period translation along {axis}",
                    mismatch,
                )
            )
    return results


def check_volume(volume: MicrostructureVolume) -> list[CheckResult]:
    results: list[CheckResult] = []
    inside = np.asarray(volume.fields["inside"], dtype=bool)
    results.append(
        CheckResult(
            "nonempty_domain",
            bool(np.any(inside)),
            "at least one voxel lies inside the requested domain",
            int(np.count_nonzero(inside)),
        )
    )
    for name in ("orientation_e1", "orientation_e2"):
        vectors = np.asarray(volume.fields[name], dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=-1)
        active = norms > 1e-12
        maximum_error = float(np.max(np.abs(norms[active] - 1.0), initial=0.0))
        results.append(
            CheckResult(
                f"{name}_unit_norm",
                maximum_error < 1e-5,
                "non-zero orientation vectors are unit length",
                maximum_error,
            )
        )
    e1 = np.asarray(volume.fields["orientation_e1"], dtype=np.float64)
    e2 = np.asarray(volume.fields["orientation_e2"], dtype=np.float64)
    active = (np.linalg.norm(e1, axis=-1) > 1e-12) & (np.linalg.norm(e2, axis=-1) > 1e-12)
    orthogonality = float(np.max(np.abs(np.sum(e1[active] * e2[active], axis=-1)), initial=0.0))
    results.append(
        CheckResult(
            "orientation_frame_orthogonal",
            orthogonality < 1e-5,
            "primary and secondary material axes are orthogonal",
            orthogonality,
        )
    )
    return results


def _shell_mask(shape: tuple[int, int, int], layers: int) -> np.ndarray:
    """True on the ``layers``-voxel border of all six faces."""

    mask = np.ones(shape, dtype=bool)
    mask[layers:-layers, layers:-layers, layers:-layers] = False
    return mask


def silicon_voxel_fraction(volume: MicrostructureVolume) -> float:
    """Share of in-domain voxels the silicon role actually occupies.

    This is the number the achieved-fraction check is about: measured on the
    voxelized result, not carried over from the analytic bookkeeping.
    """

    inside = np.asarray(volume.fields["inside"], dtype=bool)
    role = np.asarray(volume.fields["role_id"])
    inside_cells = int(np.count_nonzero(inside))
    if inside_cells == 0:
        return 0.0
    return float(np.count_nonzero((role == int(Role.SILICON)) & inside) / inside_cells)


def check_silicon(volume: MicrostructureVolume, plan: GenerationPlan) -> list[CheckResult]:
    """Validate the achieved silicon fraction, pocket sizes, and the exclusion shell.

    The fraction is measured on the voxelized result rather than taken from the
    analytic bookkeeping, so a discretization that cannot resolve the requested
    pockets is reported as the failure it is.
    """

    spec = plan.spec
    config = spec.silicon
    if plan.silicon is None or config is None:
        return []

    results: list[CheckResult] = []
    role = np.asarray(volume.fields["role_id"])
    achieved = silicon_voxel_fraction(volume)
    target = config.target_volume_fraction
    relative_error = abs(achieved - target) / target
    results.append(
        CheckResult(
            "silicon_volume_fraction",
            relative_error <= config.vf_tolerance,
            (
                f"achieved silicon fraction {achieved:.4f} is within "
                f"{config.vf_tolerance:.0%} of the {target:.4f} target"
            ),
            achieved,
        )
    )

    voxel_volume = float(np.prod(spec.voxel.spacing))
    sizes = np.asarray(
        [pocket.analytic_volume / voxel_volume for pocket in plan.silicon.pockets]
    )
    in_range = bool(
        sizes.size == 0
        or (
            np.all(sizes >= config.pocket_voxels.min - 1e-9)
            and np.all(sizes <= config.pocket_voxels.max + 1e-9)
        )
    )
    results.append(
        CheckResult(
            "silicon_pocket_volumes",
            in_range,
            "every pocket volume lies in the requested voxel range at generation resolution",
            int(sizes.size),
        )
    )

    shell = _shell_mask(volume.grid.shape, config.exclusion_shell_voxels)
    intruding = int(np.count_nonzero((role == int(Role.SILICON)) & shell))
    results.append(
        CheckResult(
            "silicon_exclusion_shell",
            intruding == 0,
            "no silicon voxel intrudes into the face exclusion shell",
            intruding,
        )
    )

    if config.pocket_count is not None:
        # Exact-count mode promises a number, so a shortfall is its own failure
        # rather than a shortfall the volume-fraction tolerance might absorb.
        placed = len(plan.silicon.pockets)
        results.append(
            CheckResult(
                "silicon_pocket_count",
                placed == config.pocket_count,
                f"placed exactly the {config.pocket_count} requested pockets",
                placed,
            )
        )
    return results


def pore_volume_fraction(plan: GenerationPlan) -> float:
    """Summed analytic pore volume over the cell volume.

    Analytic, not voxelized, because pores never appear in a voxel field: there is
    nothing on the grid to count. This is the number ``pores.target_volume_fraction``
    is checked against.
    """

    spec = plan.spec
    extents = (
        spec.domain.length,
        spec.domain.width,
        spec.laminate.total_thickness,
    )
    cell_volume = float(np.prod(np.asarray(extents, dtype=np.float64)))
    return float(sum(record.volume for record in plan.pores) / cell_volume)


def check_pores(volume: MicrostructureVolume, plan: GenerationPlan) -> list[CheckResult]:
    """Validate pore placement. Pores are records only, so nothing here reads a field."""

    spec = plan.spec
    config = spec.pores
    if config is None or not config.enabled:
        return []

    results: list[CheckResult] = []
    requested = config.total_count
    results.append(
        CheckResult(
            "pore_count",
            len(plan.pores) == requested,
            f"placed all {requested} requested pores",
            len(plan.pores),
        )
    )

    if config.families:
        placed_per_family: dict[str, int] = {family.name: 0 for family in config.families}
        for record in plan.pores:
            placed_per_family[record.family] = placed_per_family.get(record.family, 0) + 1
        short = [
            f"{family.name} {placed_per_family.get(family.name, 0)}/{family.count}"
            for family in config.families
            if placed_per_family.get(family.name, 0) != family.count
        ]
        results.append(
            CheckResult(
                "pore_family_counts",
                not short,
                (
                    "every pore family placed its requested count"
                    if not short
                    else f"pore families fell short: {', '.join(short)}"
                ),
                len(config.families),
            )
        )

    if config.target_volume_fraction is not None:
        achieved = pore_volume_fraction(plan)
        target = config.target_volume_fraction
        relative_error = abs(achieved - target) / target
        results.append(
            CheckResult(
                "pore_volume_fraction",
                relative_error <= config.vf_tolerance,
                (
                    f"summed analytic pore fraction {achieved:.5f} is within "
                    f"{config.vf_tolerance:.0%} of the {target:.5f} target"
                ),
                achieved,
            )
        )

    spacing = np.asarray(spec.voxel.spacing, dtype=np.float64)
    shell = spacing * config.exclusion_shell_voxels
    extents = np.asarray(
        [spec.domain.length, spec.domain.width, spec.laminate.total_thickness],
        dtype=np.float64,
    )
    clear = True
    for record in plan.pores:
        center = np.asarray(record.center)
        semi = np.asarray(record.semi_axes)
        if np.any(center - semi < shell) or np.any(center + semi > extents - shell):
            clear = False
            break
    results.append(
        CheckResult(
            "pore_exclusion_shell",
            clear,
            "every pore body clears the face exclusion shell",
            len(plan.pores),
        )
    )
    return results


def check_imported_defects(plan: GenerationPlan) -> list[CheckResult]:
    """Validate the records extracted from an imported defect mask.

    Two results, and the second is the load-bearing one. Imported records are
    ordinary pore records, so they must respect the same face exclusion shell — the
    guarantee that nothing crosses a periodic boundary, which is what lets the
    periodicity check compare ``p`` against ``p + L`` at all. A mask whose defects
    touch the cell boundary breaks that, and it does so *loudly*: the offending
    indices and the first offending centre go into the message rather than the
    bodies being trimmed, dropped, or nudged inward. Trimming would ship a defect
    that is not the one that was measured.
    """

    spec = plan.spec
    config = spec.defects.imported if spec.defects is not None else None
    if config is None or not config.enabled or not plan.defects:
        return []

    results: list[CheckResult] = [
        CheckResult(
            "imported_defect_records",
            True,
            f"extracted {len(plan.defects)} record(s) from the imported defect mask",
            len(plan.defects),
        )
    ]

    spacing = np.asarray(spec.voxel.spacing, dtype=np.float64)
    shell = spacing * config.exclusion_shell_voxels
    extents = np.asarray(
        [spec.domain.length, spec.domain.width, spec.laminate.total_thickness],
        dtype=np.float64,
    )
    offenders: list[int] = []
    first = ""
    for index, record in enumerate(plan.defects):
        center = np.asarray(record.center, dtype=np.float64)
        semi = np.asarray(record.semi_axes, dtype=np.float64)
        if np.any(center - semi < shell) or np.any(center + semi > extents - shell):
            offenders.append(index)
            if not first:
                first = (
                    f"record {index} centred at "
                    f"({center[0]:.6g}, {center[1]:.6g}, {center[2]:.6g}) with semi-axes "
                    f"({semi[0]:.6g}, {semi[1]:.6g}, {semi[2]:.6g})"
                )
    results.append(
        CheckResult(
            "imported_defect_exclusion_shell",
            not offenders,
            (
                "every imported defect body clears the face exclusion shell"
                if not offenders
                else (
                    f"{len(offenders)} imported defect body/bodies intrude into the "
                    f"{config.exclusion_shell_voxels}-voxel face exclusion shell "
                    f"(indices {offenders[:8]}{'...' if len(offenders) > 8 else ''}); "
                    f"first offender: {first}. The mask has defects touching the cell "
                    "boundary, so it does not describe a periodic cell — crop or pad the "
                    "mask, or move it with defects.imported.origin."
                )
            ),
            len(offenders),
        )
    )
    return results


def check_mesh(mesh: StructuredHexMesh) -> list[CheckResult]:
    jacobian = mesh.center_jacobian_determinants()
    minimum = float(jacobian.min(initial=np.inf))
    results = [
        CheckResult(
            "nonempty_mesh",
            mesh.cell_count > 0 and mesh.point_count > 0,
            "mesh contains points and hexahedral cells",
            mesh.cell_count,
        ),
        CheckResult(
            "positive_center_jacobian",
            bool(np.all(jacobian > 0.0)),
            "all hexahedra have a positive center Jacobian",
            minimum,
        ),
    ]
    results.extend(check_periodic_maps(mesh))
    return results


def check_periodic_maps(mesh: StructuredHexMesh) -> list[CheckResult]:
    """Validate the periodic node/cell maps the mesh backend emitted, if any.

    The maps are only worth shipping if they are *verified* maps, so each axis gets
    two results: the paired coordinates differ by exactly the declared repeat vector
    (to a tolerance stated as a fraction of the cell, not an absolute number pulled
    out of the air), and the correspondence is a bijection on each face. A map that
    is merely nearly a bijection is a silently wrong constraint set downstream, not
    a slightly worse one.
    """

    results: list[CheckResult] = []
    for item in mesh.periodicity:
        results.append(
            CheckResult(
                f"periodic_mesh_{item.axis}_repeat_vector",
                item.node_residual <= item.tolerance
                and item.cell_residual <= item.tolerance,
                (
                    f"node and cell-face images along {item.axis} differ by exactly the "
                    f"repeat vector {list(item.repeat_vector)} (tolerance "
                    f"{item.tolerance:.3g})"
                ),
                max(item.node_residual, item.cell_residual),
            )
        )
        results.append(
            CheckResult(
                f"periodic_mesh_{item.axis}_bijection",
                item.bijective,
                f"the {item.axis} node and cell maps are bijections on their faces",
                item.node_pair_count,
            )
        )
    return results
