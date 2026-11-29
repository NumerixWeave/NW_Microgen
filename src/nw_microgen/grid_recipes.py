"""Periodic, cell-centred reference microstructures with explicit physical identities."""

from pathlib import Path
import json
from typing import Literal

import numpy as np
from pydantic import Field

from . import grains, oblique, particles
from .backends.mesh import voxel_to_hex_mesh
from .backends.periodic import cartesian_periodic_maps
from .constants import PACKAGE_VERSION
from .core.grid import VoxelGrid
from .core.volume import LabeledGrid
from .io.manifest import artifact_record
from .io.npz import save_mesh_npz, save_volume_npz
from .io.vtk import write_vti, write_vtu
from .models import StrictModel

GRID = {
    "laminate.oblique.v1": ("Oblique periodic laminate", oblique.ObliqueInputs, oblique.build),
    "inclusions.mono.v1": (
        "Monodisperse inclusion families",
        particles.MonoInclusionInputs,
        particles.build,
    ),
    "inclusions.poly.v1": (
        "Polydisperse inclusion families",
        particles.PolyInclusionInputs,
        particles.build,
    ),
    "fibers.short.v1": (
        "Partially aligned short fibers",
        particles.ShortFiberInputs,
        particles.build,
    ),
    "grains.periodic.v1": ("Periodic multiphase grains", grains.GrainInputs, grains.build),
}


class SamplingInputs(StrictModel):
    resolution: Literal[16, 24, 32, 48, 64] = Field(32, title="Cells per unit-cell edge")
    seed: int = Field(5, ge=0, le=2147483647, title="Seed")


def validate_inputs(job):
    if job.operation != "grid-bundle" or job.options:
        raise ValueError(
            "Unit-cell samplers export the labeled grid bundle only; pfmic requires native role labels"
        )
    _, model, builder = GRID[job.preset]
    args = dict(job.parameters)
    sampling = SamplingInputs.model_validate(
        {k: args.pop(k) for k in SamplingInputs.model_fields if k in args}, strict=True
    )
    geometry = model.model_validate(args, strict=True)
    return sampling, geometry, builder


def preview_files(output: Path, fields, grid: VoxelGrid, descriptor, limit=(32, 32, 32)):
    shape = np.array(grid.shape)
    size = np.minimum(shape, limit)
    index = np.ix_(*[((np.arange(n) + 0.5) * m / n).astype(int) for n, m in zip(size, shape)])
    visible = {
        f"field__{key}": value[index]
        for key, value in fields.items()
        if key
        in (
            "material_id",
            "orientation_e1",
            "orientation_e2",
            "orientation_quaternion",
            "grain_id",
            "role_id",
            "ply_id",
            "orientation_id",
        )
    }
    np.savez_compressed(
        output / "preview.npz",
        grid_shape=size,
        grid_spacing=np.asarray(grid.spacing) * shape / size,
        grid_origin=grid.origin,
        **visible,
    )
    (output / "preview.json").write_text(json.dumps(descriptor, indent=2))


def export_grid(job, destination):
    sampling, geometry, builder = validate_inputs(job)
    try:
        sample, metrics = builder(geometry, sampling.resolution, sampling.seed)
    except particles.PackingError as exc:
        destination.mkdir(parents=True, exist_ok=False)
        report = destination / "packing-failure.json"
        report.write_text(
            json.dumps(
                dict(
                    status="failed",
                    request=job.model_dump(mode="json"),
                    reason=str(exc),
                    metrics=exc.metrics,
                ),
                indent=2,
            )
        )
        raise ValueError(f"{exc}. Realized packing and shortfalls: {report}") from exc
    n = sampling.resolution
    grid = VoxelGrid((n,) * 3, (1 / n,) * 3, (0.0,) * 3)
    values = {}
    for block, x, y, z in grid.center_chunks(4):
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        for name, field in sample(points).items():
            if name not in values:
                values[name] = np.empty(grid.shape + field.shape[1:], dtype=field.dtype)
            values[name][block] = field.reshape(x.shape + field.shape[1:])
    # Check actual periodic images of off-grid points on every declared axis.
    probes = np.random.default_rng(182).random((61, 3))
    base = sample(probes)
    for delta in np.eye(3):
        translated = sample(probes + delta)
        if any(not np.allclose(base[k], translated[k], atol=2e-6, rtol=0) for k in base):
            raise ValueError("Sampler failed whole-domain translation check")
    labels = metrics.get("materials") or metrics.get("material_labels") or metrics["phase_labels"]
    descriptor = dict(
        schema_version="labeled-grid/1",
        units="unit-cell",
        periodic_axes=list("xyz"),
        materials=[dict(id=int(i), name=label) for i, label in labels.items()],
    )
    parameters = sampling.model_dump() | geometry.model_dump(mode="json")
    resolved = job.model_dump(mode="json") | {"parameters": parameters}
    metadata = descriptor | dict(
        preset=job.preset,
        parameters=parameters,
        metrics=metrics,
        generator_version=PACKAGE_VERSION,
        axis_order="xyz",
        cell_fields=list(values),
    )
    volume = LabeledGrid(grid, values, metadata)
    mesh = voxel_to_hex_mesh(volume)
    mesh.periodicity = cartesian_periodic_maps(mesh.points, grid.shape, (1.0,) * 3, tuple("xyz"))
    for pair in mesh.periodicity:
        if not pair.bijective or max(pair.node_residual, pair.cell_residual) > pair.tolerance:
            raise ValueError("Invalid periodic boundary correspondence")
    mesh.metadata["periodicity"] = dict(
        axes=list("xyz"),
        repeat_vectors={p.axis: p.repeat_vector for p in mesh.periodicity},
        maps=[p.summary() for p in mesh.periodicity],
    )
    summary = mesh.summary()
    if summary["inverted_cells"]:
        raise ValueError("Invalid Hex8 orientation")
    destination.mkdir(parents=True, exist_ok=False)
    save_volume_npz(volume, destination / "rve-voxels.npz")
    write_vti(volume, destination / "rve-voxels.vti")
    save_mesh_npz(mesh, destination / "rve-mesh.npz")
    write_vtu(mesh, destination / "rve-mesh.vtu")
    preview_files(destination, values, grid, descriptor)
    (destination / "resolved-request.json").write_text(json.dumps(resolved, indent=2))
    manifest = metadata | dict(
        summaries=dict(volume=volume.summary(), mesh=summary),
        artifacts=[artifact_record(p) for p in sorted(destination.iterdir())],
        checks=dict(periodic_probe_count_per_axis=len(probes), map_validation=True),
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
