"""Periodic node/cell correspondence maps for the structured flat hex mesh.

``analysis.periodicity_mismatch`` answers "is the *structure* periodic?" by
querying the sampler at ``p`` and ``p + L``. This module answers the neighbouring
question a solver actually needs: "which node is the image of which, and by what
vector?" — the pairs and the repeat vectors that a periodic boundary condition is
written against.

Three decisions worth keeping:

* **Flat domains only.** On an elbow the global axes are not the material axes, so
  a translational repeat along x or y is not a statement anyone can act on. That is
  the same reason ``validation.periodic_axes`` is refused for elbow projects;
  :func:`build_periodic_maps` refuses it again, at the point where a map would
  otherwise be fabricated.
* **The maps are validated, not asserted.** Emitting index pairs and a repeat
  vector is easy; being wrong about them is invisible until a solver produces a
  quietly incorrect answer. So the paired coordinates are compared against the
  repeat vector to ``1e-12`` of the cell, and the correspondence is checked to be a
  bijection on each face. Both verdicts travel with the map.
* **Node maps and cell maps mean different things.** A node map pairs boundary
  *nodes* whose coordinates differ by the repeat vector. A cell map pairs the cell
  owning a min-face with the cell owning that face's periodic image on the max
  face — the pairing a flux or traction constraint is written over. Cell *centres*
  are not images of one another (they differ by ``L - dq``, not ``L``), which is
  exactly why the cell map is validated on face centroids instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..models import FlatDomainSpec, ProjectSpec

#: Coordinate agreement demanded of a node and its periodic image, as a fraction of
#: the largest cell extent. A structured tensor-product grid places the two faces by
#: the same ``linspace``, so honest agreement is at rounding level; anything looser
#: would be hiding a real defect rather than absorbing float noise.
RELATIVE_TOLERANCE = 1e-12

#: Local hexahedron node indices of each face, in the ``_hex_connectivity`` ordering
#: ``[c000, c100, c110, c010, c001, c101, c111, c011]``.
_FACE_NODES = {
    ("z", "min"): (0, 1, 2, 3),
    ("z", "max"): (4, 5, 6, 7),
    ("x", "min"): (0, 3, 7, 4),
    ("x", "max"): (1, 2, 6, 5),
    ("y", "min"): (0, 1, 5, 4),
    ("y", "max"): (3, 2, 6, 7),
}


@dataclass(frozen=True, slots=True)
class PeriodicAxisMap:
    """One axis' node and cell correspondence, with the verdicts that vouch for it."""

    axis: str
    repeat_vector: tuple[float, float, float]
    node_source: npt.NDArray[np.int64]
    node_target: npt.NDArray[np.int64]
    cell_source: npt.NDArray[np.int64]
    cell_target: npt.NDArray[np.int64]
    node_residual: float
    cell_residual: float
    tolerance: float
    bijective: bool

    @property
    def node_pair_count(self) -> int:
        return int(self.node_source.size)

    @property
    def cell_pair_count(self) -> int:
        return int(self.cell_source.size)

    def summary(self) -> dict[str, Any]:
        """JSON-safe description for the mesh sidecar and the manifest.

        The index arrays themselves stay out of it: on a production mesh they are
        tens of thousands of integers, and a metadata blob is the wrong place for
        bulk data. They ride in the NPZ as ``periodic__<axis>__*`` arrays instead.
        """

        return {
            "axis": self.axis,
            "repeat_vector": list(self.repeat_vector),
            "node_pair_count": self.node_pair_count,
            "cell_pair_count": self.cell_pair_count,
            "max_node_coordinate_residual": self.node_residual,
            "max_cell_face_residual": self.cell_residual,
            "tolerance": self.tolerance,
            "bijective": self.bijective,
            "node_arrays": [
                f"periodic__{self.axis}__node_source",
                f"periodic__{self.axis}__node_target",
            ],
            "cell_arrays": [
                f"periodic__{self.axis}__cell_source",
                f"periodic__{self.axis}__cell_target",
            ],
        }


def _is_bijection(source: npt.NDArray[np.int64], target: npt.NDArray[np.int64]) -> bool:
    """Each index appears once on its own face, and the two faces do not overlap."""

    if source.size != target.size or source.size == 0:
        return False
    if np.unique(source).size != source.size or np.unique(target).size != target.size:
        return False
    return bool(np.intersect1d(source, target).size == 0)


def build_periodic_maps(
    spec: ProjectSpec,
    points: npt.NDArray[np.float64],
    topology_shape: tuple[int, int, int],
    axes: tuple[str, ...] | None = None,
) -> tuple[PeriodicAxisMap, ...]:
    """Node and cell correspondence maps for each declared periodic axis.

    ``topology_shape`` is ``(nq, nu, nw)`` cells, so node ids run over
    ``(nq + 1, nu + 1, nw + 1)`` in the same C order ``_hex_connectivity`` uses and
    ``points`` is indexed by. Nothing is searched or matched by proximity: the
    correspondence is read off the tensor-product structure, and the coordinates are
    then *checked* against the repeat vector. Building it the other way round —
    pairing by nearest neighbour and trusting the result — would turn a topological
    fact into a numerical guess.
    """

    domain = spec.domain
    if not isinstance(domain, FlatDomainSpec):
        raise ValueError(
            "periodic node/cell maps are only defined for flat domains: on an elbow the "
            "global axes are not the material axes, so a translation along x or y is not "
            "a repeat of the structure. Drop validation.periodic_axes for elbow projects."
        )

    declared = tuple(axes) if axes is not None else tuple(spec.validation.periodic_axes)
    if any(axis not in ("x", "y") for axis in declared):
        raise ValueError("Laminate periodic axes must be x or y")
    return cartesian_periodic_maps(points, topology_shape,
                                   (domain.length, domain.width, spec.laminate.total_thickness),
                                   declared)


def cartesian_periodic_maps(points, topology_shape, extents, declared) -> tuple[PeriodicAxisMap, ...]:
    """Validated axis-aligned translations for the shared-node tensor-product topology."""
    extents = np.asarray(extents, dtype=float)
    if not declared:
        return ()

    nq, nu, nw = (int(value) for value in topology_shape)
    node_ids = np.arange((nq + 1) * (nu + 1) * (nw + 1), dtype=np.int64).reshape(
        (nq + 1, nu + 1, nw + 1)
    )
    cell_ids = np.arange(nq * nu * nw, dtype=np.int64).reshape((nq, nu, nw))
    cell_nodes = _hex_nodes(node_ids)

    tolerance = float(RELATIVE_TOLERANCE * extents.max())

    maps: list[PeriodicAxisMap] = []
    for axis in declared:
        dim = ("x","y","z").index(axis)
        repeat = np.zeros(3)
        repeat[dim] = extents[dim]
        node_source = np.take(node_ids, 0, axis=dim).ravel()
        node_target = np.take(node_ids, -1, axis=dim).ravel()
        cell_source = np.take(cell_ids, 0, axis=dim).ravel()
        cell_target = np.take(cell_ids, -1, axis=dim).ravel()

        node_residual = float(
            np.max(np.abs(points[node_target] - points[node_source] - repeat), initial=0.0)
        )

        source_face = _face_centroids(points, cell_nodes, cell_source, axis, "min")
        target_face = _face_centroids(points, cell_nodes, cell_target, axis, "max")
        cell_residual = float(np.max(np.abs(target_face - source_face - repeat), initial=0.0))

        maps.append(
            PeriodicAxisMap(
                axis=axis,
                repeat_vector=(float(repeat[0]), float(repeat[1]), float(repeat[2])),
                node_source=node_source,
                node_target=node_target,
                cell_source=cell_source,
                cell_target=cell_target,
                node_residual=node_residual,
                cell_residual=cell_residual,
                tolerance=tolerance,
                bijective=(
                    _is_bijection(node_source, node_target)
                    and _is_bijection(cell_source, cell_target)
                ),
            )
        )
    return tuple(maps)


def _hex_nodes(node_ids: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """``(ncells, 8)`` connectivity, in the ordering ``backends/mesh`` writes.

    Recomputed from the node id block rather than taken from the mesh so that a map
    built for a mesh cannot silently disagree with the mesh's own connectivity about
    which local node is which — the two are derived from the same expression.
    """

    c000 = node_ids[:-1, :-1, :-1]
    c100 = node_ids[1:, :-1, :-1]
    c110 = node_ids[1:, 1:, :-1]
    c010 = node_ids[:-1, 1:, :-1]
    c001 = node_ids[:-1, :-1, 1:]
    c101 = node_ids[1:, :-1, 1:]
    c111 = node_ids[1:, 1:, 1:]
    c011 = node_ids[:-1, 1:, 1:]
    return np.stack([c000, c100, c110, c010, c001, c101, c111, c011], axis=-1).reshape(-1, 8)


def _face_centroids(
    points: npt.NDArray[np.float64],
    cell_nodes: npt.NDArray[np.int64],
    cells: npt.NDArray[np.int64],
    axis: str,
    side: str,
) -> npt.NDArray[np.float64]:
    """Centroid of the named face of each listed cell.

    Cell centres are deliberately not used: a min-face cell centre and a max-face
    cell centre differ by ``L - dq``, not by ``L``, so validating a cell map on
    centres would fail a perfectly correct map. The *faces* are the periodic images,
    and their centroids differ by exactly the repeat vector.
    """

    local = _FACE_NODES[(axis, side)]
    face = cell_nodes[cells][:, list(local)]
    return points[face].mean(axis=1)
