from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..backends.mesh import StructuredHexMesh
from ..backends.periodic import PeriodicAxisMap
from ..core.grid import VoxelGrid
from ..core.volume import LabeledGrid, MicrostructureVolume


def _path_with_suffix(path: str | Path, suffix: str) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != suffix:
        destination = destination.with_suffix(suffix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def save_volume_npz(volume: MicrostructureVolume | LabeledGrid, path: str | Path) -> Path:
    destination = _path_with_suffix(path, ".npz")
    payload: dict[str, Any] = {f"field__{name}": values for name, values in volume.fields.items()}
    payload.update(
        {
            "artifact_kind": np.asarray("labeled-grid/1" if isinstance(volume, LabeledGrid) else "volume"),
            "grid_shape": np.asarray(volume.grid.shape, dtype=np.int64),
            "grid_spacing": np.asarray(volume.grid.spacing, dtype=np.float64),
            "grid_origin": np.asarray(volume.grid.origin, dtype=np.float64),
            "metadata_json": np.asarray(json.dumps(volume.metadata, sort_keys=True)),
        }
    )
    np.savez_compressed(destination, **payload)
    return destination


def load_volume_npz(path: str | Path) -> MicrostructureVolume | LabeledGrid:
    source = Path(path)
    with np.load(source, allow_pickle=False) as data:
        kind = str(data["artifact_kind"].item())
        if kind not in ("volume", "labeled-grid/1"):
            raise ValueError(f"'{source}' contains artifact_kind={kind!r}, not a volume")
        grid = VoxelGrid(
            shape=tuple(int(value) for value in data["grid_shape"]),
            spacing=tuple(float(value) for value in data["grid_spacing"]),
            origin=tuple(float(value) for value in data["grid_origin"]),
        )
        fields = {
            key.removeprefix("field__"): np.asarray(data[key])
            for key in data.files
            if key.startswith("field__")
        }
        metadata = json.loads(str(data["metadata_json"].item()))
    if kind == "labeled-grid/1":
        return LabeledGrid(grid, fields, metadata)
    return MicrostructureVolume(grid=grid, fields=fields, metadata=metadata)


def save_mesh_npz(mesh: StructuredHexMesh, path: str | Path) -> Path:
    destination = _path_with_suffix(path, ".npz")
    payload: dict[str, Any] = {
        "artifact_kind": np.asarray("mesh"),
        "points": mesh.points,
        "cells": mesh.cells,
        "metadata_json": np.asarray(json.dumps(mesh.metadata, sort_keys=True)),
    }
    payload.update({f"cell__{name}": values for name, values in mesh.cell_fields.items()})
    # Periodic maps travel as arrays, prefixed the way the fields are, rather than
    # inside metadata_json: on a production mesh they are tens of thousands of
    # integers, and a JSON blob is the wrong container for bulk data. The repeat
    # vectors and the verdicts stay in the metadata, where a reader after the
    # description rather than the indices will find them.
    for item in mesh.periodicity:
        payload[f"periodic__{item.axis}__node_source"] = item.node_source
        payload[f"periodic__{item.axis}__node_target"] = item.node_target
        payload[f"periodic__{item.axis}__cell_source"] = item.cell_source
        payload[f"periodic__{item.axis}__cell_target"] = item.cell_target
    np.savez_compressed(destination, **payload)
    return destination


def _load_periodicity(data: Any, metadata: dict[str, Any]) -> tuple[PeriodicAxisMap, ...]:
    """Rebuild the periodic maps from the stored arrays plus their metadata description."""

    block = metadata.get("periodicity")
    if not block:
        return ()
    maps: list[PeriodicAxisMap] = []
    for entry in block.get("maps", []):
        axis = str(entry["axis"])
        maps.append(
            PeriodicAxisMap(
                axis=axis,
                repeat_vector=tuple(float(value) for value in entry["repeat_vector"]),  # type: ignore[arg-type]
                node_source=np.asarray(data[f"periodic__{axis}__node_source"], dtype=np.int64),
                node_target=np.asarray(data[f"periodic__{axis}__node_target"], dtype=np.int64),
                cell_source=np.asarray(data[f"periodic__{axis}__cell_source"], dtype=np.int64),
                cell_target=np.asarray(data[f"periodic__{axis}__cell_target"], dtype=np.int64),
                node_residual=float(entry["max_node_coordinate_residual"]),
                cell_residual=float(entry["max_cell_face_residual"]),
                tolerance=float(entry["tolerance"]),
                bijective=bool(entry["bijective"]),
            )
        )
    return tuple(maps)


def load_mesh_npz(path: str | Path) -> StructuredHexMesh:
    source = Path(path)
    with np.load(source, allow_pickle=False) as data:
        kind = str(data["artifact_kind"].item())
        if kind != "mesh":
            raise ValueError(f"'{source}' contains artifact_kind={kind!r}, not a mesh")
        fields = {
            key.removeprefix("cell__"): np.asarray(data[key])
            for key in data.files
            if key.startswith("cell__")
        }
        metadata = json.loads(str(data["metadata_json"].item()))
        points = np.asarray(data["points"], dtype=np.float64)
        cells = np.asarray(data["cells"], dtype=np.int64)
        periodicity = _load_periodicity(data, metadata)
    return StructuredHexMesh(
        points=points,
        cells=cells,
        cell_fields=fields,
        metadata=metadata,
        periodicity=periodicity,
    )
