"""Exact planar interfaces of the native frac(x+y+offset) periodic benchmark."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import Field

from ..grid_recipes import validate_inputs
from ..models import StrictModel
from ..io.tet10_validation import validate_tet10


class ObliqueMesh(StrictModel):
    element_size: float = Field(
        0.14, ge=0.08, le=0.20, title="Target element size", json_schema_extra={"unit": "cell edge"}
    )
    vertical_segments: int = Field(8, ge=5, le=20, title="Segments per vertical boundary edge")


def polygon_sections(offset, fraction):
    # Intersect x+y=t with the four sides of the unit square, then form each prism.
    levels = sorted(
        {0.0, 2.0, *(v for k in range(4) for v in (k - offset, k - offset + fraction) if 0 < v < 2)}
    )
    for lo, hi in zip(levels, levels[1:]):
        if hi - lo < 1e-8:
            raise ValueError("An oblique section is below CAD tolerance")
        pts = {(x, y) for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)) if lo <= x + y <= hi}
        for t in (lo, hi):
            pts.update(
                (x, y)
                for x, y in ((0, t), (t, 0), (1, t - 1), (t - 1, 1))
                if 0 <= x <= 1 and 0 <= y <= 1
            )
        xy = np.array(sorted(pts))
        delta = xy - xy.mean(axis=0)
        yield xy[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]


def export_oblique(job, output):
    from ..fitted import gmsh_api_status

    ready, reason = gmsh_api_status()
    if not ready:
        raise ValueError(reason)
    import gmsh
    import meshio

    sampling, args, builder = validate_inputs(
        job.model_copy(update=dict(operation="grid-bundle", options={}))
    )
    opts = ObliqueMesh.model_validate(job.options, strict=True)
    sampler, _ = builder(args, sampling.resolution, sampling.seed)
    versions = {"gmsh": gmsh.__version__}
    if job.backend_versions and job.backend_versions != versions:
        raise ValueError(f"Replay expects {job.backend_versions}, but found {versions}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        gmsh.initialize([], readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            occ = gmsh.model.occ
            for poly in polygon_sections(args.offset, args.phase_fraction):
                pts = [occ.addPoint(x, y, 0) for x, y in poly]
                face = occ.addPlaneSurface(
                    [occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])])]
                )
                occ.extrude([(2, face)], 0, 0, 1)
            occ.removeAllDuplicates()
            occ.synchronize()
            for _, tag in gmsh.model.getEntities(1):
                xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(1, tag)
                if xmax - xmin < 1e-5 and ymax - ymin < 1e-5 and zmax - zmin > 0.99:
                    gmsh.model.mesh.setTransfiniteCurve(tag, opts.vertical_segments + 1)
            for axis in range(3):
                faces = [
                    (tag, np.array(occ.getCenterOfMass(2, tag)))
                    for _, tag in gmsh.model.getEntities(2)
                ]
                shift = np.eye(3)[axis]
                tf = np.eye(4)
                tf[:3, 3] = shift
                for tag, center in faces:
                    if abs(center[axis]) < 1e-8:
                        (opp,) = [t for t, c in faces if np.linalg.norm(c - center - shift) < 1e-8]
                        gmsh.model.mesh.setPeriodic(2, [opp], [tag], tf.ravel())
            groups = {}
            for _, v in gmsh.model.getEntities(3):
                phase = int(sampler(np.array([occ.getCenterOfMass(3, v)]))["material_id"][0])
                groups.setdefault(phase, []).append(v)
            for phase, tags in groups.items():
                gmsh.model.addPhysicalGroup(3, tags, phase)
            gmsh.option.setNumber("Mesh.MeshSizeMin", opts.element_size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", opts.element_size)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(2)
            gmsh.write(str(root / "mesh.msh"))
        finally:
            gmsh.finalize()
        raw = meshio.read(root / "mesh.msh")
        cells = raw.cells_dict["tetra10"]
        field = raw.cell_data_dict["gmsh:physical"]["tetra10"]
        np.testing.assert_array_equal(
            field, sampler(raw.points[cells[:, :4]].mean(axis=1))["material_id"]
        )
        path = root / "fitted.vtu"
        meshio.write(
            path, meshio.Mesh(raw.points, [("tetra10", cells)], cell_data={"material_id": [field]})
        )
        for x in (0, 1):
            for y in (0, 1):
                edge = (np.abs(raw.points[:, 0] - x) < 1e-8) & (np.abs(raw.points[:, 1] - y) < 1e-8)
                if int(np.sum(edge)) != opts.vertical_segments * 2 + 1:
                    raise ValueError("Vertical edge seeding differs from the request")
        checks = validate_tet10(path, "material_id", ("x", "y", "z"))
        xyz = raw.points[cells[:, :4]]
        vol = np.linalg.det(xyz[:, 1:] - xyz[:, :1]) / 6
        np.testing.assert_allclose(vol[field == 1].sum(), args.phase_fraction, atol=1e-10)
        replay = job.model_copy(
            update=dict(
                parameters=sampling.model_dump() | args.model_dump(),
                options=opts.model_dump(),
                backend_versions=versions,
            )
        )
        (root / "request.json").write_text(replay.model_dump_json(indent=2))
        (root / "mesh.json").write_text(
            json.dumps(
                dict(
                    protocol="nw-microgen.fitted/1",
                    geometry=job.preset,
                    mesher=job.operation,
                    version=gmsh.__version__,
                    units="unit cell",
                    phase_a_volume=float(vol[field == 1].sum()),
                    checks=checks,
                ),
                indent=2,
            )
        )
        (root / "mesh.msh").unlink()
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        root.rename(output)
