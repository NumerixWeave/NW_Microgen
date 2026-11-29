from __future__ import annotations

from pathlib import Path
from typing import TextIO

import numpy as np
import numpy.typing as npt

from ..backends.mesh import StructuredHexMesh
from ..core.volume import LabeledGrid, MicrostructureVolume
from ..exceptions import ExportError


_VTK_TYPES: dict[np.dtype[object], str] = {
    np.dtype(np.uint8): "UInt8",
    np.dtype(np.int8): "Int8",
    np.dtype(np.uint16): "UInt16",
    np.dtype(np.int16): "Int16",
    np.dtype(np.uint32): "UInt32",
    np.dtype(np.int32): "Int32",
    np.dtype(np.uint64): "UInt64",
    np.dtype(np.int64): "Int64",
    np.dtype(np.float32): "Float32",
    np.dtype(np.float64): "Float64",
}


def _destination(path: str | Path, suffix: str) -> Path:
    value = Path(path)
    if value.suffix.lower() != suffix:
        value = value.with_suffix(suffix)
    value.parent.mkdir(parents=True, exist_ok=True)
    return value


def _vtk_type(array: npt.NDArray[np.generic]) -> str:
    dtype = np.asarray(array).dtype
    try:
        return _VTK_TYPES[dtype]
    except KeyError as exc:
        raise ExportError(f"unsupported VTK dtype: {dtype}") from exc


def _write_values(stream: TextIO, values: npt.NDArray[np.generic]) -> None:
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.floating):
        array.tofile(stream, sep=" ", format="%.9g")
    else:
        array.tofile(stream, sep=" ", format="%d")
    stream.write("\n")


def _write_data_array(
    stream: TextIO,
    name: str,
    values: npt.NDArray[np.generic],
    *,
    components: int = 1,
) -> None:
    array = np.asarray(values)
    component_attr = f' NumberOfComponents="{components}"' if components != 1 else ""
    stream.write(
        f'<DataArray type="{_vtk_type(array)}" Name="{name}" format="ascii"{component_attr}>\n'
    )
    _write_values(stream, array)
    stream.write("</DataArray>\n")


def _vti_order(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    array = np.asarray(values)
    if array.ndim == 3:
        return array.transpose(2, 1, 0).reshape(-1)
    if array.ndim == 4 and array.shape[-1] >= 1:
        return array.transpose(2, 1, 0, 3).reshape(-1, array.shape[-1])
    raise ExportError(f"VTI cell field must be scalar 3D or vector 4D, got {array.shape}")


def write_vti(volume: MicrostructureVolume | LabeledGrid, path: str | Path) -> Path:
    destination = _destination(path, ".vti")
    nx, ny, nz = volume.grid.shape
    origin = " ".join(f"{value:.17g}" for value in volume.grid.origin)
    spacing = " ".join(f"{value:.17g}" for value in volume.grid.spacing)
    extent = f"0 {nx} 0 {ny} 0 {nz}"
    with destination.open("w", encoding="utf-8") as stream:
        stream.write('<?xml version="1.0"?>\n')
        stream.write('<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian">\n')
        stream.write(
            f'<ImageData WholeExtent="{extent}" Origin="{origin}" Spacing="{spacing}">\n'
        )
        stream.write(f'<Piece Extent="{extent}">\n<CellData>\n')
        for name, values in volume.fields.items():
            ordered = _vti_order(np.asarray(values))
            components = ordered.shape[1] if ordered.ndim == 2 else 1
            _write_data_array(stream, name, ordered, components=components)
        stream.write("</CellData>\n<PointData/>\n</Piece>\n</ImageData>\n</VTKFile>\n")
    return destination


def write_vtu(
    mesh: StructuredHexMesh,
    path: str | Path,
    *,
    encoding: str = "ascii",
    compression: str = "none",
) -> Path:
    """Write a VTU.

    ``encoding='ascii'`` is the dependency-free writer below and remains the
    default, so no existing project's output moves. ``encoding='binary'`` routes
    through the optional ``vtkio`` extra (meshio), imported lazily and named in the
    error when absent. Both paths describe the same mesh; only the payload encoding
    differs.
    """

    if encoding == "binary":
        from .meshio_backend import write_vtu_binary

        return write_vtu_binary(mesh, path, compression=compression)
    if encoding != "ascii":
        raise ExportError(f"unsupported VTU encoding {encoding!r}; expected 'ascii' or 'binary'")
    if compression != "none":
        raise ExportError(
            "VTK XML compresses binary blocks, not ASCII text; use encoding='binary' to "
            "compress a VTU"
        )
    destination = _destination(path, ".vtu")
    with destination.open("w", encoding="utf-8") as stream:
        stream.write('<?xml version="1.0"?>\n')
        stream.write('<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">\n')
        stream.write("<UnstructuredGrid>\n")
        stream.write(
            f'<Piece NumberOfPoints="{mesh.point_count}" NumberOfCells="{mesh.cell_count}">\n'
        )
        stream.write("<Points>\n")
        _write_data_array(stream, "Points", mesh.points, components=3)
        stream.write("</Points>\n<Cells>\n")
        _write_data_array(stream, "connectivity", mesh.cells.reshape(-1))
        _write_data_array(
            stream,
            "offsets",
            np.arange(1, mesh.cell_count + 1, dtype=np.int64) * 8,
        )
        _write_data_array(stream, "types", np.full(mesh.cell_count, 12, dtype=np.uint8))
        stream.write("</Cells>\n<CellData>\n")
        for name, values in mesh.cell_fields.items():
            array = np.asarray(values)
            components = array.shape[1] if array.ndim == 2 else 1
            _write_data_array(stream, name, array, components=components)
        stream.write("</CellData>\n<PointData/>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
    return destination
