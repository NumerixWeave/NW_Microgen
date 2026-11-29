from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ..constants import PACKAGE_VERSION
from ..core.fields import transform_local_vectors
from ..core.grid import VoxelGrid
from ..core.sampling import SampledFields
from ..core.volume import MicrostructureVolume
from ..geometry.elbow import ElbowMap
from ..geometry.stochastic import GenerationPlan, build_generation_plan
from ..models import ElbowDomainSpec, FlatDomainSpec, ProjectSpec


def build_voxel_grid(spec: ProjectSpec) -> VoxelGrid:
    spacing = spec.voxel.spacing
    thickness = spec.laminate.total_thickness
    if isinstance(spec.domain, FlatDomainSpec):
        bounds = (
            (0.0, spec.domain.length),
            (0.0, spec.domain.width),
            (0.0, thickness),
        )
    elif isinstance(spec.domain, ElbowDomainSpec):
        bounds = ElbowMap(spec.domain, thickness).bounds()
    else:  # pragma: no cover - protected by the discriminated union
        raise TypeError(f"unsupported domain: {type(spec.domain)!r}")
    return VoxelGrid.from_bounds(bounds, spacing, spec.voxel.padding_cells)


def _scatter_chunk(target: SampledFields, source: SampledFields, x_slice: slice) -> None:
    target.material_id[x_slice] = source.material_id
    target.ply_id[x_slice] = source.ply_id
    target.role_id[x_slice] = source.role_id
    target.instance_id[x_slice] = source.instance_id
    target.orientation_e1[x_slice] = source.orientation_e1
    target.orientation_e2[x_slice] = source.orientation_e2
    target.fiber_volume_fraction[x_slice] = source.fiber_volume_fraction
    target.inside[x_slice] = source.inside


def generate_voxels(
    spec: ProjectSpec,
    *,
    plan: GenerationPlan | None = None,
) -> MicrostructureVolume:
    """Voxelize a project.

    ``plan`` lets a caller that already resolved the seeded content — the CLI, which
    also needs it for the checks and the manifest — avoid paying for the pocket
    process twice. Building it here or passing it in gives the same result.
    """

    if not spec.voxel.enabled:
        raise ValueError("voxel generation is disabled in the project specification")

    plan = plan if plan is not None else build_generation_plan(spec)
    spec = plan.spec
    grid = build_voxel_grid(spec)
    fields = SampledFields.empty(grid.shape, spec.void_material_id)
    sampler = plan.sampler
    elbow = (
        ElbowMap(spec.domain, sampler.total_thickness)
        if isinstance(spec.domain, ElbowDomainSpec)
        else None
    )

    for x_slice, x, y, z in grid.center_chunks(spec.voxel.chunk_size_x):
        if isinstance(spec.domain, FlatDomainSpec):
            valid = (
                (x >= 0.0)
                & (x < spec.domain.length)
                & (y >= 0.0)
                & (y < spec.domain.width)
                & (z >= 0.0)
                & (z < sampler.total_thickness)
            )
            sampled = sampler.sample(x, y, z, valid=valid)
        else:
            if elbow is None:  # pragma: no cover - defensive
                raise RuntimeError("elbow map was not initialized")
            route = elbow.inverse(x, y, z)
            layer_indices = sampler.layer_indices(route.w)
            valid = route.valid & (layer_indices >= 0)
            s = elbow.material_s(route, layer_indices, sampler.midpoints)
            sampled = sampler.sample(
                s,
                route.u,
                route.w,
                valid=valid,
                layer_indices=layer_indices,
            )
            tangent, width_axis, normal = elbow.basis(route)
            sampled.orientation_e1[:] = transform_local_vectors(
                sampled.orientation_e1, tangent, width_axis, normal
            ).astype(np.float32)
            sampled.orientation_e2[:] = transform_local_vectors(
                sampled.orientation_e2, tangent, width_axis, normal
            ).astype(np.float32)

        _scatter_chunk(fields, sampled, x_slice)

    metadata = {
        "generator": "nw-microgen",
        "generator_version": PACKAGE_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "units": spec.units,
        "project": spec.model_dump(mode="json"),
        "axis_order": "x,y,z",
        "orientation_convention": "orientation_e1/e2 are global unit vectors; zeros denote isotropic/unoriented cells",
    }
    metadata.update(plan.metadata())
    return MicrostructureVolume(grid=grid, fields=fields.as_dict(), metadata=metadata)
