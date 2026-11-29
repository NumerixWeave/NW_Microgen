from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from ..constants import PACKAGE_VERSION
from ..core.fields import transform_local_vectors
from ..core.volume import LabeledGrid, MicrostructureVolume
from ..geometry.elbow import ElbowMap
from ..geometry.stochastic import GenerationPlan, build_generation_plan
from ..models import ElbowDomainSpec, FlatDomainSpec, ProjectSpec
from .periodic import PeriodicAxisMap, build_periodic_maps


@dataclass(slots=True)
class StructuredHexMesh:
    points: npt.NDArray[np.float64]
    cells: npt.NDArray[np.int64]
    cell_fields: dict[str, npt.NDArray[Any]]
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Node/cell correspondence maps for the declared periodic axes; empty unless
    #: the project declares ``validation.periodic_axes`` on a flat domain. The
    #: verdicts vouching for each map ride inside it, and ``check_mesh`` turns them
    #: into manifest check results.
    periodicity: tuple[PeriodicAxisMap, ...] = ()

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        self.cells = np.asarray(self.cells, dtype=np.int64)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("points must have shape (n, 3)")
        if self.cells.ndim != 2 or self.cells.shape[1] != 8:
            raise ValueError("hexahedral cells must have shape (m, 8)")
        for name, values in self.cell_fields.items():
            if np.asarray(values).shape[0] != self.cells.shape[0]:
                raise ValueError(f"cell field '{name}' does not match cell count")

    @property
    def cell_count(self) -> int:
        return int(self.cells.shape[0])

    @property
    def point_count(self) -> int:
        return int(self.points.shape[0])

    def center_jacobian_determinants(self) -> npt.NDArray[np.float64]:
        p = self.points[self.cells]
        dq = 0.25 * ((p[:, 1] - p[:, 0]) + (p[:, 2] - p[:, 3]) + (p[:, 5] - p[:, 4]) + (p[:, 6] - p[:, 7]))
        du = 0.25 * ((p[:, 3] - p[:, 0]) + (p[:, 2] - p[:, 1]) + (p[:, 7] - p[:, 4]) + (p[:, 6] - p[:, 5]))
        dw = 0.25 * ((p[:, 4] - p[:, 0]) + (p[:, 5] - p[:, 1]) + (p[:, 7] - p[:, 3]) + (p[:, 6] - p[:, 2]))
        return np.einsum("ij,ij->i", np.cross(dq, du), dw)

    def summary(self) -> dict[str, Any]:
        jacobian = self.center_jacobian_determinants()
        return {
            "point_count": self.point_count,
            "cell_count": self.cell_count,
            "minimum_center_jacobian": float(jacobian.min(initial=np.inf)),
            "maximum_center_jacobian": float(jacobian.max(initial=-np.inf)),
            "inverted_cells": int(np.count_nonzero(jacobian <= 0.0)),
        }


def _allocate_segment_cells(total: int, lengths: npt.ArrayLike) -> tuple[int, ...]:
    length_values = np.asarray(lengths, dtype=np.float64)
    if total < len(length_values):
        raise ValueError("cells_along is too small to represent all elbow segments")
    raw = total * length_values / length_values.sum()
    counts = np.maximum(1, np.floor(raw).astype(int))
    while counts.sum() < total:
        index = int(np.argmax(raw - counts))
        counts[index] += 1
    while counts.sum() > total:
        candidates = np.where(counts > 1)[0]
        if candidates.size == 0:
            raise ValueError("unable to allocate segment cells")
        index = int(candidates[np.argmax(counts[candidates] - raw[candidates])])
        counts[index] -= 1
    return tuple(int(value) for value in counts)


def _elbow_q_nodes(elbow: ElbowMap, cells_along: int) -> npt.NDArray[np.float64]:
    arc_length = elbow.spec.inner_radius * elbow.theta
    counts = _allocate_segment_cells(
        cells_along,
        [elbow.spec.first_leg_length, arc_length, elbow.spec.second_leg_length],
    )
    first = np.linspace(0.0, elbow.spec.first_leg_length, counts[0] + 1)
    arc_end = elbow.spec.first_leg_length + arc_length
    arc = np.linspace(elbow.spec.first_leg_length, arc_end, counts[1] + 1)[1:]
    second = np.linspace(arc_end, elbow.inner_path_length, counts[2] + 1)[1:]
    return np.concatenate([first, arc, second])


def _layered_w_nodes(spec: ProjectSpec) -> npt.NDArray[np.float64]:
    nodes: list[float] = [0.0]
    bounds = spec.laminate.boundaries
    for layer_id in range(len(spec.laminate.layers)):
        local = np.linspace(
            bounds[layer_id],
            bounds[layer_id + 1],
            spec.mesh.cells_per_layer + 1,
        )[1:]
        nodes.extend(float(value) for value in local)
    return np.asarray(nodes, dtype=np.float64)


def _hex_connectivity(nq: int, nu: int, nw: int) -> npt.NDArray[np.int64]:
    node_shape = (nq + 1, nu + 1, nw + 1)
    ids = np.arange(np.prod(node_shape), dtype=np.int64).reshape(node_shape)
    c000 = ids[:-1, :-1, :-1]
    c100 = ids[1:, :-1, :-1]
    c110 = ids[1:, 1:, :-1]
    c010 = ids[:-1, 1:, :-1]
    c001 = ids[:-1, :-1, 1:]
    c101 = ids[1:, :-1, 1:]
    c111 = ids[1:, 1:, 1:]
    c011 = ids[:-1, 1:, 1:]
    return np.stack([c000, c100, c110, c010, c001, c101, c111, c011], axis=-1).reshape(-1, 8)


def _flatten_cell_fields(sampled: Any) -> dict[str, npt.NDArray[Any]]:
    return {
        "material_id": sampled.material_id.reshape(-1),
        "ply_id": sampled.ply_id.reshape(-1),
        "role_id": sampled.role_id.reshape(-1),
        "instance_id": sampled.instance_id.reshape(-1),
        "orientation_e1": sampled.orientation_e1.reshape(-1, 3),
        "orientation_e2": sampled.orientation_e2.reshape(-1, 3),
        "fiber_volume_fraction": sampled.fiber_volume_fraction.reshape(-1),
        "inside": sampled.inside.reshape(-1),
    }


def generate_structured_mesh(
    spec: ProjectSpec,
    *,
    plan: GenerationPlan | None = None,
) -> StructuredHexMesh:
    if not spec.mesh.enabled:
        raise ValueError("mesh generation is disabled in the project specification")

    plan = plan if plan is not None else build_generation_plan(spec)
    spec = plan.spec
    sampler = plan.sampler
    w_nodes = _layered_w_nodes(spec)
    u_nodes = np.linspace(0.0, spec.domain.width, spec.mesh.cells_width + 1)

    if isinstance(spec.domain, FlatDomainSpec):
        q_nodes = np.linspace(0.0, spec.domain.length, spec.mesh.cells_along + 1)
        q_grid, u_grid, w_grid = np.meshgrid(q_nodes, u_nodes, w_nodes, indexing="ij")
        points = np.stack([q_grid, u_grid, w_grid], axis=-1).reshape(-1, 3)
    elif isinstance(spec.domain, ElbowDomainSpec):
        elbow = ElbowMap(spec.domain, sampler.total_thickness)
        q_nodes = _elbow_q_nodes(elbow, spec.mesh.cells_along)
        q_grid, u_grid, w_grid = np.meshgrid(q_nodes, u_nodes, w_nodes, indexing="ij")
        points = elbow.forward(q_grid, u_grid, w_grid).reshape(-1, 3)
    else:  # pragma: no cover
        raise TypeError(f"unsupported domain: {type(spec.domain)!r}")

    q_centers = 0.5 * (q_nodes[:-1] + q_nodes[1:])
    u_centers = 0.5 * (u_nodes[:-1] + u_nodes[1:])
    w_centers = 0.5 * (w_nodes[:-1] + w_nodes[1:])
    qc, uc, wc = np.meshgrid(q_centers, u_centers, w_centers, indexing="ij")

    if isinstance(spec.domain, FlatDomainSpec):
        sampled = sampler.sample(qc, uc, wc)
    else:
        elbow = ElbowMap(spec.domain, sampler.total_thickness)
        route = elbow.route_from_q(qc, uc, wc)
        layer_indices = sampler.layer_indices(wc)
        s = elbow.material_s(route, layer_indices, sampler.midpoints)
        sampled = sampler.sample(
            s,
            uc,
            wc,
            valid=route.valid,
            layer_indices=layer_indices,
        )
        tangent, width_axis, normal = elbow.basis(route)
        sampled.orientation_e1[:] = transform_local_vectors(
            sampled.orientation_e1, tangent, width_axis, normal
        ).astype(np.float32)
        sampled.orientation_e2[:] = transform_local_vectors(
            sampled.orientation_e2, tangent, width_axis, normal
        ).astype(np.float32)

    cells = _hex_connectivity(len(q_nodes) - 1, len(u_nodes) - 1, len(w_nodes) - 1)
    topology_shape = (len(q_nodes) - 1, len(u_nodes) - 1, len(w_nodes) - 1)
    metadata = {
        "generator": "nw-microgen",
        "generator_version": PACKAGE_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "units": spec.units,
        "project": spec.model_dump(mode="json"),
        "cell_type": "VTK_HEXAHEDRON",
        "topology_shape": list(topology_shape),
    }
    metadata.update(plan.metadata())

    # Periodic maps follow the axes the project already declares periodic, so there
    # is no second place to say "this cell repeats". ProjectSpec refuses
    # periodic_axes on an elbow, which is why this is guarded on the domain rather
    # than on the declaration.
    periodicity: tuple[PeriodicAxisMap, ...] = ()
    if spec.validation.periodic_axes and isinstance(spec.domain, FlatDomainSpec):
        periodicity = build_periodic_maps(spec, points, topology_shape)
        metadata["periodicity"] = {
            "axes": [item.axis for item in periodicity],
            "repeat_vectors": {item.axis: list(item.repeat_vector) for item in periodicity},
            "maps": [item.summary() for item in periodicity],
        }

    return StructuredHexMesh(
        points=points,
        cells=cells,
        cell_fields=_flatten_cell_fields(sampled),
        metadata=metadata,
        periodicity=periodicity,
    )


def voxel_to_hex_mesh(volume: MicrostructureVolume | LabeledGrid) -> StructuredHexMesh:
    x = volume.grid.axis_nodes(0)
    y = volume.grid.axis_nodes(1)
    z = volume.grid.axis_nodes(2)
    xg, yg, zg = np.meshgrid(x, y, z, indexing="ij")
    points = np.stack([xg, yg, zg], axis=-1).reshape(-1, 3)
    cells = _hex_connectivity(*volume.grid.shape)
    cell_fields = {
        name: np.asarray(values).reshape((-1,) + values.shape[3:])
        for name, values in volume.fields.items()
    }
    metadata = dict(volume.metadata)
    metadata["mesh_origin"] = "one hexahedron per voxel"
    return StructuredHexMesh(points=points, cells=cells, cell_fields=cell_fields, metadata=metadata)
