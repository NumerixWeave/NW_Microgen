"""Scalar Neper Voronoi cells and their optional CAD clipping and remeshing."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import Field, model_validator

from ..models import StrictModel
from ..io.tet10_validation import validate_tet10

MM = {"unit": "mm"}


class GrainSeeds(StrictModel):
    grain_count: int = Field(6, ge=3, le=16, title="Voronoi seeds in the bounding prism")
    seed: int = Field(5, ge=1, le=10000, title="Neper tessellation realization ID")


class CubeInputs(GrainSeeds):
    length: float = Field(1, ge=0.8, le=1.5, title="Cube edge length", json_schema_extra=MM)


class TubeInputs(GrainSeeds):
    outer_radius: float = Field(0.5, ge=0.45, le=0.7, title="Outer radius", json_schema_extra=MM)
    inner_radius: float = Field(0.25, ge=0.15, le=0.4, title="Bore radius", json_schema_extra=MM)
    height: float = Field(1, ge=0.8, le=1.5, title="Tube length", json_schema_extra=MM)
    notch_radius: float = Field(
        0.07, ge=0.05, le=0.10, title="One-turn groove cutter radius", json_schema_extra=MM
    )

    @model_validator(mode="after")
    def wall(self):
        if self.outer_radius - self.inner_radius < 2 * self.notch_radius:
            raise ValueError("The tube wall must be at least twice the cutter radius")
        return self


class GrainMesh(StrictModel):
    element_size: float = Field(
        0.14, ge=0.08, le=0.20, title="Target absolute element size", json_schema_extra=MM
    )


class TubeMesh(StrictModel):
    element_size: float = Field(
        0.085, ge=0.055, le=0.12, title="Target volume element size", json_schema_extra=MM
    )
    boundary_spacing: float = Field(
        0.055, ge=0.035, le=0.08, title="Target boundary mesh spacing", json_schema_extra=MM
    )


RECIPES = {
    "grains.neper.v1": ("Neper Voronoi grain cube", CubeInputs, "neper.tet10", GrainMesh),
    "tube.neper.v1": (
        "Hollow tube with a helical groove and grains",
        TubeInputs,
        "neper-gmsh.tet10",
        TubeMesh,
    ),
}


def executable():
    local = Path(sys.prefix) / "bin" / "neper"
    found = str(local) if os.access(local, os.X_OK) else shutil.which("neper")
    return Path(found).resolve() if found else None


def status(hybrid):
    import importlib.util

    exe = executable()
    if not exe:
        return False, "Install Neper 5 in the worker environment and refresh."
    try:
        version = subprocess.check_output(
            [exe, "--version"], stderr=subprocess.STDOUT, text=True, timeout=5
        ).strip()
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"Neper version probe failed: {exc}"
    if not version.startswith("5."):
        return False, f"Expected Neper 5 in the worker, found {version}"
    if importlib.util.find_spec("meshio") is None:
        return False, "Install the worker vtkio extra and refresh."
    if hybrid:
        try:
            import gmsh

            if gmsh.GMSH_API_VERSION_MAJOR != 4:
                raise ValueError("Unsupported Gmsh API")
        except (ImportError, ValueError, OSError) as exc:
            return False, f"Configure Gmsh 4 Python bindings in the worker: {exc}"
    elif not (exe.with_name("gmsh").exists() or shutil.which("gmsh")):
        return False, "Neper -M needs a Gmsh executable in its environment."
    return True, ""


def tess_data(path):
    lines = [s.strip() for s in path.read_text().splitlines()]

    def block(label, n, offset=1):
        start = lines.index(label) + offset
        return lines[start : start + n]

    count = int(block("**cell", 1)[0])
    ori = block("*ori", count + 1)
    if ori[0] != "rodrigues:passive" or block("*crysym", 1) != ["cubic"]:
        raise ValueError("Unexpected Neper orientation convention")
    seeds = np.array([list(map(float, s.split()[1:4])) for s in block("*seed", count)])
    return lines, seeds, np.array([list(map(float, s.split())) for s in ori[1:]])


def clipped_mesh(root, lines, spec, mesh):
    import gmsh

    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        occ = gmsh.model.occ

        def rows(key, stride=1):
            i = lines.index("**" + key)
            return [
                lines[i + 2 + j * stride : i + 2 + (j + 1) * stride]
                for j in range(int(lines[i + 1]))
            ]

        for (row,) in rows("vertex"):
            tag, x, y, z, _ = row.split()
            occ.addPoint(float(x), float(y), float(z), tag=int(tag))
        for (row,) in rows("edge"):
            tag, a, b, _ = map(int, row.split())
            occ.addLine(a, b, tag)
        for face, edge_row, _, _ in rows("face", 4):
            tag = int(face.split()[0])
            loop = occ.addCurveLoop(list(map(int, edge_row.split()[1:])))
            occ.addPlaneSurface([loop], tag)
        grains = []
        for (row,) in rows("polyhedron"):
            tag, _, *faces = map(int, row.split())
            shell = occ.addSurfaceLoop([abs(f) for f in faces], sewing=True)
            grains.append((3, occ.addVolume([shell], tag)))
        r, h, a = spec.outer_radius, spec.height, spec.notch_radius
        outer = occ.addCylinder(r, r, 0, 0, 0, h, r)
        bore = occ.addCylinder(r, r, 0, 0, 0, h, spec.inner_radius)
        annulus, _ = occ.cut([(3, outer)], [(3, bore)])
        # The extended spline takes the swept disk fully through both end planes.
        theta = np.linspace(-0.45, 2 * np.pi + 0.45, 77)
        xyz = np.column_stack(
            (r + r * np.cos(theta), r + r * np.sin(theta), h * theta / (2 * np.pi))
        )
        rail = occ.addWire([occ.addSpline([occ.addPoint(*p) for p in xyz])])
        tangent = [-r * np.sin(theta[0]), r * np.cos(theta[0]), h / (2 * np.pi)]
        disk = occ.addDisk(*xyz[0], a, a, zAxis=tangent)
        pipe = occ.addPipe([(2, disk)], rail, "Frenet")
        shape, _ = occ.cut(annulus, pipe)
        _, mapping = occ.fragment(shape, grains)
        inside = set(mapping[0])
        labels = {
            g: [t for d, t in fragments if (d, t) in inside and d == 3]
            for (_, g), fragments in zip(grains, mapping[len(shape) :])
        }
        if set((3, t) for tags in labels.values() for t in tags) != inside:
            raise ValueError("Unassigned grain fragment inside tube")
        occ.remove([dt for dt in occ.getEntities(3) if dt not in inside], recursive=True)
        # Drop the construction wire, cutter disk and detached construction points.
        occ.synchronize()
        for dim in (2, 1, 0):
            orphan = [
                dt
                for dt in gmsh.model.getEntities(dim)
                if not len(gmsh.model.getAdjacencies(*dt)[0])
            ]
            occ.remove(orphan, recursive=True)
            occ.synchronize()
        for grain, tags in labels.items():
            if tags:
                gmsh.model.addPhysicalGroup(3, tags, grain)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh.element_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh.boundary_spacing * 0.6)
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh.boundary_spacing)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)
        gmsh.model.mesh.optimize("HighOrder", niter=3)
        gmsh.write(str(root / "mesh.msh"))
        return gmsh.__version__
    finally:
        gmsh.finalize()


def export_grains(job, output):
    _, recipe, backend, options = RECIPES[job.preset]
    if job.operation != backend:
        raise ValueError("Incompatible grain geometry and fitted mesher")
    args = recipe.model_validate(job.parameters, strict=True)
    mesh = options.model_validate(job.options, strict=True)
    tube = isinstance(args, TubeInputs)
    ready, reason = status(tube)
    if not ready:
        raise ValueError(reason)
    import meshio

    exe = executable()
    version = subprocess.check_output([exe, "--version"], text=True).strip()
    dims = (
        (2 * args.outer_radius, 2 * args.outer_radius, args.height) if tube else (args.length,) * 3
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        env = dict(os.environ, OMP_NUM_THREADS="1", GMSH_HOME=str(root) + "/")

        def call(argv):
            cmd = [str(exe), "--rcfile", "none", *map(str, argv)]
            result = subprocess.run(
                cmd, cwd=root, env=env, text=True, capture_output=True, timeout=240
            )
            if result.returncode or "Error  :" in result.stdout or "Error  :" in result.stderr:
                raise ValueError("Neper failed: " + (result.stdout + result.stderr)[-1800:])

        call(
            [
                "-T",
                "-n",
                args.grain_count,
                "-id",
                args.seed,
                "-morpho",
                "voronoi",
                "-domain",
                "cube(" + ",".join(map(str, dims)) + ")",
                "-crysym",
                "cubic",
                "-o",
                "grains",
            ]
        )
        lines, seeds, rods = tess_data(root / "grains.tess")
        if tube:
            gmsh_version = clipped_mesh(root, lines, args, mesh)
        else:
            gmsh = exe.with_name("gmsh")
            if not gmsh.exists():
                gmsh = shutil.which("gmsh")
            gmsh_version = subprocess.check_output(
                [gmsh, "-version"], stderr=subprocess.STDOUT, text=True, env=env
            ).strip()
            call(
                [
                    "-M",
                    "grains.tess",
                    "-gmsh",
                    gmsh,
                    "-cl",
                    mesh.element_size,
                    "-order",
                    2,
                    "-format",
                    "msh",
                    "-o",
                    "mesh",
                ]
            )
        versions = {"neper": version, "gmsh": gmsh_version}
        if job.backend_versions and job.backend_versions != versions:
            raise ValueError(f"Replay expects {job.backend_versions}, but found {versions}")
        raw = meshio.read(root / "mesh.msh")
        cells = raw.cells_dict["tetra10"]
        grain = raw.cell_data_dict["gmsh:physical"]["tetra10"]
        used, remap = np.unique(cells, return_inverse=True)
        cells = remap.reshape(cells.shape)
        points = raw.points[used]
        centers = points[cells[:, :4]].mean(axis=1)
        nearest = np.linalg.norm(centers[:, None] - seeds, axis=2).argmin(axis=1) + 1
        if not np.array_equal(nearest, grain):
            raise ValueError("Grain physical tags disagree with native Voronoi seeds")
        data = dict(
            grain_id=grain,
            material_id=np.ones_like(grain),
            orientation_id=grain,
            orientation_rodrigues_passive=rods[grain - 1],
        )
        path = root / "fitted.vtu"
        meshio.write(
            path,
            meshio.Mesh(points, [("tetra10", cells)], cell_data={k: [v] for k, v in data.items()}),
        )
        checks = validate_tet10(path, "grain_id")
        if not checks["interface_faces"]:
            raise ValueError("No shared grain interface")
        replay = job.model_copy(
            update=dict(
                parameters=args.model_dump(), options=mesh.model_dump(), backend_versions=versions
            )
        )
        (root / "request.json").write_text(replay.model_dump_json(indent=2))
        (root / "mesh.json").write_text(
            json.dumps(
                dict(
                    protocol="nw-microgen.fitted/1",
                    geometry=job.preset,
                    mesher=backend,
                    neper_version=version,
                    gmsh_version=gmsh_version,
                    units="mm",
                    periodic_axes=[],
                    orientation="Neper rodrigues:passive",
                    crystal_symmetry="cubic",
                    material_id=1,
                    realized_grain_ids=np.unique(grain).tolist(),
                    checks=checks,
                ),
                indent=2,
            )
        )
        (root / "mesh.msh").unlink()
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        root.rename(output)
