"""Conforming laboratory coupons with structured hexahedra or optimized volume tetrahedra."""

from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
from .recipes import RECIPES, Cylinder, Disk, Pins, Sent, Shear, Seeding, section
from ..projection_rules import EDGES, rule
from ..io.meshio_backend import require_meshio

OPS = {
    "coupon.tet4": ("Tet4 · 1 point", "tetra", 4, 1),
    "coupon.tet10": ("Tet10 · 4 points", "tetra10", 11, 4),
    "coupon.hex8r": ("Hex8 reduced · 1 point", "hexahedron", 5, 1),
    "coupon.hex8f": ("Hex8 full · 2×2×2", "hexahedron", 5, 8),
    "coupon.hex20r": ("Hex20 reduced · 2×2×2", "hexahedron20", 17, 8),
}
HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def sweep(gmsh, section_points, polys, boundary, tags, s, settings, kind):
    layers = settings.layers
    step = s.height if isinstance(s, Cylinder) else s.thickness
    plane = np.asarray(section_points)
    n = len(plane)
    points = np.vstack(
        [np.column_stack((plane, np.full(n, z))) for z in np.linspace(0, step, layers + 1)]
    )
    base = np.column_stack((polys, polys + n))
    cells = np.vstack([base + k * n for k in range(layers)])
    faces = HEX_FACES
    outer = {}
    interior = set()
    for i, cell in enumerate(cells):
        for j, face in enumerate(faces):
            key = tuple(sorted(cell[list(face)]))
            if key in interior:
                raise ValueError("Nonmanifold support face")
            if key in outer:
                del outer[key]
                interior.add(key)
            else:
                outer[key] = (i, j)
    names = []
    surf = []
    for key, (i, j) in outer.items():
        face = cells[i, list(faces[j])]
        if max(key) < n:
            name = "grip_minus" if isinstance(s, Cylinder) else "back"
        elif min(key) >= layers * n:
            name = "grip_plus" if isinstance(s, Cylinder) else "front"
        else:
            edge = tuple(sorted(set(face % n)))
            if edge not in boundary:
                raise ValueError("Dangling or unmatched internal face")
            name = tags[boundary[edge]]
        names.append(name)
        surf.append(face)
    surf = np.asarray(surf)
    curved = kind == "hexahedron20"
    if curved:
        edges = EDGES
        unique, inverse = np.unique(
            np.sort(cells[:, edges], axis=2).reshape(-1, 2), axis=0, return_inverse=True
        )
        mid = points[unique].mean(axis=1)
        from .blocks import projectors

        project = projectors(gmsh, tags)
        for i, (a, b) in enumerate(unique):
            edge = tuple(sorted((a % n, b % n)))
            if edge in boundary:
                mid[i, :2] = project[boundary[edge]](mid[i, :2])
        first = len(points)
        mids = {tuple(e): i + first for i, e in enumerate(unique)}
        surface_mid = [
            [mids[tuple(sorted((a, b)))] for a, b in zip(face, np.roll(face, -1))] for face in surf
        ]
        points = np.vstack((points, mid))
        cells = np.column_stack((cells, first + inverse.reshape(len(cells), len(edges))))
        surf = np.column_stack((surf, surface_mid))
    return points, cells, surf, names


def integration(op):
    _, kind, _, count = OPS[op]
    if count == 1:
        refs, weights = (
            ([[0.0, 0.0, 0.0]], [8.0]) if kind == "hexahedron" else ([[0.25, 0.25, 0.25]], [1 / 6])
        )
    else:
        refs, weights = rule(kind, "gp4" if count == 4 else "gp8")
        refs, weights = refs.tolist(), weights.tolist()
    return dict(
        points=refs,
        reference_weights=weights,
        rule=op,
        point_count=count,
        projection_operation={
            "coupon.tet10": "assign.gp4",
            "coupon.hex8f": "assign.gp8",
            "coupon.hex20r": "assign.gp8",
        }.get(op),
    )


def build(job, root, attempt=0):
    import gmsh
    from meshio.gmsh.common import _meshio_to_gmsh_order

    meshio = require_meshio()
    s = RECIPES[job.preset][1].model_validate(job.parameters, strict=True)
    settings = Seeding.model_validate(job.options, strict=True)
    if job.operation not in OPS:
        raise ValueError("Unsupported coupon element or integration operation")
    if settings.feature_size > settings.bulk_size:
        raise ValueError("Feature size exceeds bulk size")
    versions = {"gmsh": gmsh.__version__}
    if job.backend_versions and job.backend_versions != versions:
        raise ValueError("Replay requires the recorded Gmsh version")
    _, kind, etype, _ = OPS[job.operation]
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("specimen")
        surface, tags = section(gmsh, s)
        if kind.startswith("hex"):
            from .blocks import partition

            pts, polys, edges = partition(gmsh, tags, s, settings)
            target = min(settings.feature_size, settings.bulk_size)
            height = s.height if isinstance(s, Cylinder) else s.thickness
            layers = max(settings.layers, ceil(height / (1.2 * target)), 4)
            sweep_settings = settings.model_copy(update={"layers": layers})
            points, cells, faces, names = sweep(
                gmsh, pts, polys, edges, tags, s, sweep_settings, kind
            )
        else:
            from .tet_mesh import generate

            points, cells, faces, names = generate(gmsh, surface, tags, s, settings, kind, attempt)
        gmsh.model.add("quality")
        entity = gmsh.model.addDiscreteEntity(3)
        gmsh.model.mesh.addNodes(3, entity, np.arange(1, len(points) + 1), points.ravel())
        labels = np.arange(1, len(cells) + 1)
        gmsh.model.mesh.addElementsByType(
            entity, etype, labels, (_meshio_to_gmsh_order(kind, cells) + 1).ravel()
        )
        jac = gmsh.model.mesh.getElementQualities(labels, "minDetJac")
        if len(jac) != len(cells) or not np.isfinite(jac).all() or jac.min() <= 0:
            raise ValueError("Invalid adaptive Gmsh minDetJac")
    except Exception as exc:
        raise ValueError(f"Specimen mesh rejected: {exc}") from exc
    finally:
        gmsh.finalize()
    from .quality import metrics, sampling, acceptance

    report = metrics(points, cells, kind)
    probes = sampling(points, cells, kind, faces, names, s)
    verdict = acceptance(report, probes, kind, settings)
    if not verdict["passed"]:
        diagnostic = "; ".join(verdict["issues"])
        if not kind.startswith("hex") and attempt < 2:
            return build(job, root, attempt + 1)
        raise ValueError(f"Unqualified {job.preset}/{job.operation}: {diagnostic}")
    (root / "quality.json").write_text(
        json.dumps(
            dict(metrics=report, sampling=probes, acceptance=verdict, attempt=attempt + 1), indent=2
        )
    )
    markers = {name: i + 1 for i, name in enumerate(sorted(set(names)))}
    if (
        not {"grip_plus", "grip_minus"} <= markers.keys()
        and not {"pin_plus", "pin_minus"} <= markers.keys()
    ):
        raise ValueError("Missing end markers")
    centres = points[cells[:, : 8 if kind.startswith("hex") else 4]].mean(axis=1)
    region = np.zeros(len(cells), np.int32)
    if isinstance(s, Shear):
        theta = np.deg2rad(s.angle)
        region = (
            (abs(centres[:, 0]) <= s.overlap / 2)
            & (abs(centres[:, 1] * np.cos(theta) - centres[:, 0] * np.sin(theta)) <= s.ligament / 2)
        ).astype(np.int32)
    elif isinstance(s, (Sent, Pins)):
        left = -s.diameter / 2 + s.chord_inset if isinstance(s, Disk) else -s.width / 2
        region = (
            (centres[:, 0] >= left + s.notch_depth)
            & (abs(centres[:, 1]) <= max(s.root_radius, settings.bulk_size / 2))
        ).astype(np.int32)
    if isinstance(s, (Sent, Pins, Shear)) and not region.any():
        raise ValueError("Ligament sampling region unresolved; refine mesh")
    vtk = meshio.Mesh(points, [(kind, cells)], cell_data={"ligament_region": [region]})
    meshio.write(root / "fitted.vtu", vtk)
    face_kind = {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8"}[faces.shape[1]]
    meshio.write(
        root / "boundary.vtu",
        meshio.Mesh(
            points,
            [(face_kind, faces)],
            cell_data={"boundary_id": [np.array([markers[n] for n in names], np.int32)]},
        ),
    )
    # Preserve the curved edge nodes in cyclic order for the Blender exterior.
    half = 3 if kind.startswith("tetra") else 4
    rings = (
        faces
        if faces.shape[1] == half
        else np.stack((faces[:, :half], faces[:, half:]), axis=-1).reshape(len(faces), -1)
    )
    shown = np.linspace(0, len(rings) - 1, min(24000, len(rings)), dtype=int)
    point_ids, indices = np.unique(rings[shown], return_inverse=True)
    np.savez_compressed(
        root / "preview.npz",
        points=points[point_ids],
        faces=indices.reshape(-1, rings.shape[1]),
        boundary_id=np.array([markers[names[i]] for i in shown]),
    )
    resolved = job.model_dump() | dict(
        parameters=s.model_dump(), options=settings.model_dump(), backend_versions=versions
    )
    (root / "request.json").write_text(json.dumps(resolved, indent=2))
    meta = dict(
        schema="nw-microgen.coupon/2",
        quality_report="quality.json",
        qualified=True,
        units="mm",
        preset=job.preset,
        element=kind,
        cell_count=len(cells),
        point_count=len(points),
        integration=integration(job.operation),
        min_det_jac=float(jac.min()),
        boundary_ids=markers,
        boundary_mesh="boundary.vtu",
        ligament_cells=int(region.sum()),
        ligament_convention="Cell-centre geometric sampling band ahead of notch or between opposed slot tips",
        periodic=False,
        classification="Generic laboratory geometry exemplar",
        backend_versions=versions,
    )
    (root / "mesh.json").write_text(json.dumps(meta, indent=2))
    return meta


def export(job, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        result = build(job, root)
        if destination.exists():
            raise FileExistsError(destination)
        root.rename(destination)
    return result
