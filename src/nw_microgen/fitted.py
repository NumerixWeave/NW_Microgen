"""Versioned, local geometry-to-mesher registry and validated volume exports."""

from importlib.util import find_spec
import json
import os
import sys
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import Field

from .backends.fitted_stack import geo_for_stack
from .geometry.stochastic import build_generation_plan
from .models import StrictModel
from .native_presets import NATIVE


class StackMeshing(StrictModel):
    element_size: float = Field(
        0.18, ge=0.08, le=0.4, title="Target element size", json_schema_extra={"unit": "mm"}
    )
    edge_segments: int = Field(
        12,
        ge=6,
        le=32,
        title="Segments per horizontal perimeter edge",
        description="Number of first-order edge intervals before quadratic elevation.",
    )


STACKS = {"angle-ply.v1", "cross-ply.v1"}
GMSH = "gmsh.tet10"


def gmsh_api_status():
    try:
        import gmsh

        if gmsh.GMSH_API_VERSION_MAJOR != 4:
            raise ValueError("Gmsh 4 is required")
    except (ImportError, OSError, ValueError) as exc:
        return False, f"Configure Gmsh 4 Python bindings in the worker: {exc}"
    if not find_spec("meshio"):
        return False, "Install the worker vtkio extra and refresh."
    return True, ""


def gmsh_executable():
    local = Path(sys.prefix) / "bin" / "gmsh"
    return str(local) if os.access(local, os.X_OK) else shutil.which("gmsh")


def gmsh_status():
    exe = gmsh_executable()
    if not exe:
        return False, "Install Gmsh on the worker PATH and refresh."
    try:
        version = subprocess.check_output(
            [exe, "-version"], stderr=subprocess.STDOUT, text=True, timeout=5
        ).strip()
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"Gmsh version probe failed: {exc}"
    if not version.startswith("4."):
        return False, f"Expected Gmsh 4 on the worker, found {version}"
    if not find_spec("meshio"):
        return False, "Install Microgen's vtkio extra in the worker and refresh."
    return True, ""


def export_stack(job, output: Path):
    from .io.tet10_validation import validate_tet10

    if job.preset not in STACKS:
        raise ValueError(f"No verified Gmsh Tet10 route for {job.preset}")
    _, model, builder = NATIVE[job.preset]
    inputs = model.model_validate(job.parameters, strict=True)
    settings = StackMeshing.model_validate(job.options, strict=True)
    spec = builder(inputs)
    available, diagnostic = gmsh_status()
    if not available:
        raise ValueError(diagnostic)
    import meshio

    exe = gmsh_executable()
    version = subprocess.check_output(
        [exe, "-version"], stderr=subprocess.STDOUT, text=True
    ).strip()
    versions = {"gmsh": version}
    if job.backend_versions and job.backend_versions != versions:
        raise ValueError(f"Replay expects {job.backend_versions}, but found {versions}")
    levels = np.r_[0, np.cumsum([p.thickness for p in spec.laminate.layers])]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        geo = root / "geometry.geo"
        geo.write_text(
            geo_for_stack(
                spec.domain.length,
                spec.domain.width,
                levels,
                order=2,
                size_min=settings.element_size,
                size_max=settings.element_size,
                edge_segments=settings.edge_segments,
            )
        )
        msh = root / "geometry.msh"
        run = subprocess.run(
            [exe, str(geo), "-3", "-nt", "1", "-nopopup", "-o", str(msh)],
            capture_output=True,
            text=True,
            timeout=120,
            env=dict(os.environ, GMSH_HOME=str(root.resolve()) + "/"),
        )
        if run.returncode or "Error   :" in run.stdout + run.stderr:
            raise ValueError("Gmsh meshing failed: " + (run.stdout + run.stderr)[-1500:])
        mesh = meshio.read(msh)
        cells = mesh.cells_dict["tetra10"]
        centers = mesh.points[cells[:, :4]].mean(axis=1)
        fields = build_generation_plan(spec).sampler.sample(*centers.T).as_dict()
        physical = mesh.cell_data_dict["gmsh:physical"]["tetra10"] - 1
        np.testing.assert_array_equal(fields["ply_id"], physical)
        path = root / "fitted.vtu"
        meshio.write(
            path,
            meshio.Mesh(
                mesh.points, [("tetra10", cells)], cell_data={key: [v] for key, v in fields.items()}
            ),
        )
        checks = validate_tet10(path, "ply_id", ("x", "y"))
        # Each quadratic perimeter edge includes two intervals per linear seed interval.
        for z in levels:
            for axis, span in enumerate((spec.domain.length, spec.domain.width)):
                for fixed in (0, span):
                    edge_points = mesh.points[
                        np.isclose(mesh.points[:, 2], z, rtol=0, atol=1e-8)
                        & np.isclose(mesh.points[:, axis], fixed, rtol=0, atol=1e-8)
                    ]
                    if len(edge_points) != 2 * settings.edge_segments + 1:
                        raise ValueError("Gmsh did not honor horizontal perimeter edge seeding")
        checks["perimeter_edge_segments"] = settings.edge_segments
        request = job.model_copy(
            update={
                "parameters": inputs.model_dump(),
                "options": settings.model_dump(),
                "backend_versions": versions,
            }
        )
        (root / "request.json").write_text(request.model_dump_json(indent=2))
        (root / "mesh.json").write_text(
            json.dumps(
                dict(
                    protocol="nw-microgen.fitted/1",
                    geometry=job.preset,
                    mesher=job.operation,
                    version=version,
                    units=spec.units,
                    interfaces_mm=levels[1:-1].tolist(),
                    checks=checks,
                ),
                indent=2,
            )
        )
        msh.unlink()
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        root.rename(output)
