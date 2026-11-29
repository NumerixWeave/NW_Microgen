"""Binary and compressed VTU output through the optional ``vtkio`` extra (meshio).

Like h5py, meshio is imported lazily: importing this module does not require it.
Only *calling* a writer does,
and the error names the extra rather than leaving a bare ``ModuleNotFoundError``.

**The default does not change.** ``mesh.vtk_encoding`` is ``"ascii"``, which keeps
using the built-in writer in ``io/vtk.py``; nothing routes through meshio unless a
project or a CLI flag asks for ``binary``. The built-in ASCII writer stays as the
dependency-free path, so a plain install still produces VTU files.

Scope is the **VTU (mesh) path only**, and that is a property of meshio rather than
a choice made here: meshio has no ImageData writer, so ``.vti`` cannot go through
it. Voxel VTI output therefore stays ASCII; ``docs/configuration.md`` says so, and
pretending otherwise with a switch that silently did nothing would be worse than
the gap.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from ..exceptions import ExportError

if TYPE_CHECKING:  # pragma: no cover - typing only; a runtime import would cycle
    from ..backends.mesh import StructuredHexMesh

#: meshio's own name for the VTK compressors it can drive.
_COMPRESSION = {"none": None, "zlib": "zlib", "lzma": "lzma"}


def require_meshio() -> ModuleType:
    """Import meshio or explain which extra provides it."""

    try:
        return importlib.import_module("meshio")
    except ModuleNotFoundError as exc:
        raise ExportError(
            "binary/compressed VTK output requires the optional 'vtkio' extra (meshio). "
            "Install it with `uv sync --extra vtkio` (or "
            "`pip install nw-microgen[vtkio]`), or leave "
            "mesh.vtk_encoding at 'ascii' to use the built-in writer."
        ) from exc


def meshio_status() -> dict[str, Any]:
    """Whether the binary VTK backend is usable."""

    try:
        module = require_meshio()
    except ExportError as exc:
        return {"available": False, "reason": str(exc)}
    return {
        "available": True,
        "version": getattr(module, "__version__", "unknown"),
        "module": getattr(module, "__file__", "unknown"),
    }


def to_meshio_mesh(mesh: "StructuredHexMesh", meshio_module: ModuleType | None = None) -> Any:
    """Wrap a :class:`StructuredHexMesh` as a meshio mesh without copying semantics.

    Cell field dtypes are handed over unchanged — ``uint16`` stays ``uint16``,
    ``int16`` stays ``int16`` — because the field contract states those widths and a
    round trip through a wider type would quietly relax it. VTK XML carries the
    dtype in each ``DataArray``, so a binary write and read is bit-exact.
    """

    module = meshio_module or require_meshio()
    cell_data = {
        name: [np.ascontiguousarray(values)] for name, values in mesh.cell_fields.items()
    }
    return module.Mesh(
        points=np.ascontiguousarray(mesh.points, dtype=np.float64),
        cells=[("hexahedron", np.ascontiguousarray(mesh.cells, dtype=np.int64))],
        cell_data=cell_data,
    )


def write_vtu_binary(
    mesh: "StructuredHexMesh",
    path: str | Path,
    *,
    compression: str = "none",
    meshio_module: ModuleType | None = None,
) -> Path:
    """Write a binary (optionally compressed) VTU through meshio."""

    if compression not in _COMPRESSION:
        raise ExportError(
            f"unsupported VTK compression {compression!r}; expected one of "
            f"{sorted(_COMPRESSION)}"
        )
    module = meshio_module or require_meshio()
    destination = Path(path)
    if destination.suffix.lower() != ".vtu":
        destination = destination.with_suffix(".vtu")
    destination.parent.mkdir(parents=True, exist_ok=True)
    module.write(
        destination,
        to_meshio_mesh(mesh, module),
        file_format="vtu",
        binary=True,
        compression=_COMPRESSION[compression],
    )
    return destination
