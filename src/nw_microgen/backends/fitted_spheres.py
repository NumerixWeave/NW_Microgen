"""Shared CAD partitions and true cavities from the native periodic sphere packing."""

import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import Field
from ..particles import PolyInclusionInputs, pack_spheres
from ..models import StrictModel
from ..io.tet10_validation import _FACES, _periodic, validate_tet10
from ..fitted import gmsh_api_status

RECIPES = {
    "spheres.solid.v1": "Polydisperse solid spheres",
    "spheres.void.v1": "Polydisperse spherical cavities",
}
OP = "gmsh.spheres.tet10"
UNIT = {"unit": "cell edge"}
WARNING = "NOT PERIODIC / NOT RVE-READY"


class SphereInputs(PolyInclusionInputs):
    # The source rules and per-family validation come from the Cartesian authoring model.
    seed: int = Field(5, ge=0, le=2147483647, title="Packing seed")
    count_1: int = Field(2, ge=1, le=256, title="Family 1 count")
    count_2: int = Field(1, ge=1, le=256, title="Family 2 count")
    radius_1: float = Field(
        0.135, gt=0, le=0.25, title="Family 1 mean radius", json_schema_extra=UNIT
    )
    radius_2: float = Field(
        0.105, gt=0, le=0.25, title="Family 2 mean radius", json_schema_extra=UNIT
    )
    radius_spread_1: float = Field(0.18, ge=0, le=0.8, title="Family 1 relative radius half-width")
    radius_spread_2: float = Field(0.15, ge=0, le=0.8, title="Family 2 relative radius half-width")


class SphereMeshing(StrictModel):
    diameter_intervals: int = Field(
        6,
        ge=4,
        le=12,
        title="Target intervals per diameter",
        description="Target linear edge spacing h = diameter / intervals, before quadratic elevation.",
    )
    bulk_size: float = Field(
        0.16, ge=0.06, le=0.25, title="Bulk target element size", json_schema_extra=UNIT
    )
    gap_intervals: int = Field(
        2,
        ge=0,
        le=4,
        title="Target intervals across nearest surface gap",
        description="Zero disables gap refinement. Otherwise refine the nearby surfaces if the realized gap requires it.",
    )
    pairing: Literal["strict_rve", "non_rve"] = Field("strict_rve", title="Periodic acceptance")


def image_centers(particles):
    for p in particles:
        for shift in itertools.product((-1, 0, 1), repeat=3):
            center = np.asarray(p["center"]) + shift
            if np.all(center + p["radius"] > 0) and np.all(center - p["radius"] < 1):
                yield p, center


def cad_partition(gmsh, particles, void):
    occ = gmsh.model.occ
    block = occ.addBox(0, 0, 0, 1, 1, 1)
    images = list(image_centers(particles))
    tools = [(3, occ.addSphere(*c, p["radius"])) for p, c in images]
    if void:
        kept, _ = occ.cut([(3, block)], tools)
        solids = {}
        matrix = set(kept)
    else:
        _, mapping = occ.fragment([(3, block)], tools)
        kept = set(mapping[0])
        matrix = set(kept)
        solids = {}
        for (p, _), frags in zip(images, mapping[1:]):
            parts = set(frags) & kept
            matrix -= parts
            solids.setdefault(p["instance_id"], set()).update(parts)
        occ.remove([v for v in occ.getEntities(3) if v not in kept], recursive=True)
    occ.synchronize()
    if not matrix:
        raise ValueError("Missing matrix volume")
    gmsh.model.addPhysicalGroup(3, [t for _, t in sorted(matrix)], 1)
    for inst, volumes in solids.items():
        if not volumes:
            raise ValueError("Missing solid particle volume")
        gmsh.model.addPhysicalGroup(3, [t for _, t in sorted(volumes)], 1 + inst)
    sphere_faces = {p["instance_id"]: [] for p in particles}
    planes = [([], []) for _ in range(3)]
    for _, tag in gmsh.model.getEntities(2):
        kind = gmsh.model.getType(2, tag)
        if kind == "Sphere":
            lo, hi = gmsh.model.getParametrizationBounds(2, tag)
            uv = (np.array(lo) + hi) * 0.5
            pos = np.array(gmsh.model.getValue(2, tag, uv))
            normal = np.array(gmsh.model.getNormal(tag, uv))
            owners = [
                p["instance_id"]
                for p, c in images
                if min(np.linalg.norm(pos - c + s * p["radius"] * normal) for s in (-1, 1)) < 1e-7
            ]
            if len(owners) != 1:
                raise ValueError("Ambiguous spherical CAD face owner")
            sphere_faces[owners[0]].append(tag)
        elif kind == "Plane":
            com = np.array(occ.getCenterOfMass(2, tag))
            matches = [
                (axis, side) for axis in range(3) for side in (0, 1) if abs(com[axis] - side) < 1e-8
            ]
            if len(matches) != 1:
                raise ValueError("Unexpected planar CAD face")
            axis, side = matches[0]
            planes[axis][side].append((tag, com, occ.getMass(2, tag)))
        else:
            raise ValueError(f"Unexpected CAD face {kind}")
    for inst, tags in sphere_faces.items():
        if not tags:
            raise ValueError("Missing sphere surface")
        gmsh.model.addPhysicalGroup(2, tags, inst)
    for axis, (low, high) in enumerate(planes):
        shift = np.eye(3)[axis]
        tf = np.eye(4)
        tf[:3, 3] = shift
        remaining = {t for t, _, _ in high}
        for tag, c, area in low:
            matches = [
                t
                for t, p, a in high
                if np.linalg.norm(p - c - shift) < 1e-7 and abs(a - area) < 1e-8 and t in remaining
            ]
            if len(matches) != 1:
                raise ValueError("CAD partitions on opposite faces disagree")
            remaining.remove(matches[0])
            gmsh.model.mesh.setPeriodic(2, matches, [tag], tf.ravel())
        if remaining:
            raise ValueError("Unpaired periodic CAD face")
    volume = sum(occ.getMass(3, t) for _, t in matrix)
    analytic = sum(4 * np.pi * p["radius"] ** 3 / 3 for p in particles)
    if not np.isclose(volume, 1 - analytic, rtol=1e-7, atol=1e-9):
        raise ValueError("CAD matrix volume differs from packed sphere volume")
    return sphere_faces, len(images), volume


def mesh_sizes(gmsh, particles, faces, opts):
    field = gmsh.model.mesh.field
    fields = []
    sizes = {}
    for p in particles:
        inst = p["instance_id"]
        r = p["radius"]
        gap = 1 - 2 * r
        for q in particles:
            if p is q:
                continue
            delta = np.subtract(p["center"], q["center"])
            gap = min(gap, np.linalg.norm(delta - np.rint(delta)) - r - q["radius"])
        h = min(opts.bulk_size, 2 * r / opts.diameter_intervals)
        if opts.gap_intervals:
            h = min(h, gap / opts.gap_intervals)
        if h < 0.001:
            raise ValueError(
                f"Sphere {inst} needs h={h:g}, below this worker's 0.001 cell-edge budget"
            )
        sizes[inst] = h
        dist = field.add("Distance")
        field.setNumbers(dist, "SurfacesList", faces[inst])
        field.setNumber(dist, "Sampling", 40)
        ramp = field.add("Threshold")
        for key, val in dict(
            InField=dist, SizeMin=h, SizeMax=opts.bulk_size, DistMin=h, DistMax=3 * r
        ).items():
            field.setNumber(ramp, key, val)
        fields.append(ramp)
    m = field.add("Min")
    field.setNumbers(m, "FieldsList", fields)
    field.setAsBackgroundMesh(m)
    for key, val in dict(
        MeshSizeMin=min(sizes.values()),
        MeshSizeMax=opts.bulk_size,
        MeshSizeFromPoints=0,
        MeshSizeFromCurvature=0,
        MeshSizeExtendFromBoundary=0,
    ).items():
        gmsh.option.setNumber("Mesh." + key, val)
    return sizes


def pair_mesh(points, boundary, mode):
    maps = {}
    try:
        periodic = _periodic(points, boundary, ("x", "y", "z"), 1e-9, maps)
        for a, b in itertools.combinations(maps, 2):
            for n in maps[a].keys() & maps[b].keys():
                if maps[a].get(maps[b][n], -1) != maps[b].get(maps[a][n], -2):
                    raise ValueError(f"Edge/corner maps disagree on {a}/{b}")
    except ValueError as exc:
        if mode == "strict_rve":
            raise
        return {}, {}, f"{WARNING}: {exc}"
    return (
        periodic,
        maps,
        (
            ""
            if mode == "strict_rve"
            else f"{WARNING}: non-RVE specimen export selected; pairing check passed"
        ),
    )


def verify_markers(points, cells, inst, tris, owners, particles, void):
    # Sorted six-node signatures identify the exact boundary and shared interface
    # faces. Meshio reads the volume and surface blocks independently.
    faces = cells[:, _FACES].reshape(-1, 6)
    keys, first, inv, counts = np.unique(
        np.sort(faces), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    inv = inv.ravel()
    outside = keys[counts == 1]
    near = points[outside]
    planar = np.any(
        np.all(np.abs(near) < 1e-8, axis=1) | np.all(np.abs(near - 1) < 1e-8, axis=1), axis=1
    )
    if void:
        expected = outside[~planar]
    else:
        if not np.all(planar):
            raise ValueError("Open face inside solid CAD partition")
        low = np.full(len(keys), np.iinfo(np.int32).max)
        high = np.zeros(len(keys), int)
        np.minimum.at(low, inv, np.repeat(inst, 4))
        np.maximum.at(high, inv, np.repeat(inst, 4))
        expected = keys[low != high]
    marks = np.sort(tris)
    if len(marks) != len(expected) or not np.array_equal(np.unique(marks, axis=0), expected):
        raise ValueError("Particle triangle6 markers do not cover the volume interfaces exactly")
    for p in particles:
        nodes = np.unique(tris[owners == p["instance_id"]])
        d = points[nodes] - p["center"]
        d -= np.rint(d)
        if not len(nodes) or np.max(np.abs(np.linalg.norm(d, axis=1) - p["radius"])) > 1e-7:
            raise ValueError("Particle marker nodes differ from the analytic periodic sphere")
    return faces[first[counts == 1]]


def export_spheres(job, output):
    if job.preset not in RECIPES or job.operation != OP:
        raise ValueError("Incompatible fitted sphere recipe")
    args = SphereInputs.model_validate(job.parameters, strict=True)
    opts = SphereMeshing.model_validate(job.options, strict=True)
    ready, reason = gmsh_api_status()
    if not ready:
        raise ValueError(reason)
    import gmsh
    import meshio

    versions = {"gmsh": gmsh.__version__}
    if job.backend_versions and versions != job.backend_versions:
        raise ValueError("Gmsh replay version mismatch")
    particles, metrics = pack_spheres(args.inclusion_spec(), args.seed)
    void = job.preset == "spheres.void.v1"
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        gmsh.initialize([], readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.option.setNumber("Mesh.Reproducible", 1)
            faces, nimages, cad_matrix = cad_partition(gmsh, particles, void)
            sizes = mesh_sizes(gmsh, particles, faces, opts)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(2)
            typ = gmsh.model.mesh.getElementType("Tetrahedron", 2)
            tags, _ = gmsh.model.mesh.getElementsByType(typ)
            if not len(tags):
                raise ValueError("Missing quadratic volume mesh")
            quality = np.asarray(gmsh.model.mesh.getElementQualities(tags, "minDetJac"))
            initial_min = float(quality.min())
            if not np.isfinite(quality).all():
                raise ValueError("Nonfinite adaptive Jacobian")
            if quality.min() <= 0:
                gmsh.option.setNumber(
                    "Mesh.HighOrderFixBoundaryNodes", 2 if opts.pairing == "strict_rve" else 0
                )
                # This optional optimizer reports failure to reach its quality
                # target even with positive cells. Inspect every resulting
                # determinant ourselves; avoid its process-level abort.
                gmsh.option.setNumber("General.AbortOnError", 0)
                try:
                    gmsh.model.mesh.optimize("HighOrder", niter=3)
                finally:
                    gmsh.option.setNumber("General.AbortOnError", 2)
                quality = np.asarray(gmsh.model.mesh.getElementQualities(tags, "minDetJac"))
            if not np.isfinite(quality).all() or quality.min() <= 0:
                raise ValueError(f"Invalid adaptive minDetJac: {quality.min()}")
            gmsh.write(str(root / "partition.msh"))
        except Exception as exc:
            raise ValueError(f"Gmsh sphere meshing failed: {exc}") from exc
        finally:
            gmsh.finalize()
        raw = meshio.read(root / "partition.msh")
        cells = raw.cells_dict["tetra10"]
        pts = raw.points
        inst = raw.cell_data_dict["gmsh:physical"]["tetra10"] - 1
        tris = raw.cells_dict["triangle6"]
        owners = raw.cell_data_dict["gmsh:physical"]["triangle6"]
        mats = np.r_[1, [p["material_id"] for p in particles]][inst]
        fam = np.r_[0, [p["family_id"] for p in particles]]
        if void and inst.any():
            raise ValueError("Cavity contains material cells")
        # Evaluate the ten-node map at the reference barycentre. All cells must
        # be on their assigned side of the original minimum-image sphere field.
        xyz = pts[cells]
        centers = xyz[:, 4:].sum(axis=1) * 0.25 - xyz[:, :4].sum(axis=1) * 0.125
        expected = np.zeros(len(cells), dtype=int)
        for p in particles:
            delta = centers - p["center"]
            delta -= np.rint(delta)
            expected[np.einsum("ij,ij->i", delta, delta) < p["radius"] ** 2] = p["instance_id"]
        bad = np.flatnonzero(inst != expected)
        if len(bad):
            i = int(bad[0])
            raise ValueError(
                f"{len(bad)} volume element centroids fall on the wrong side of a packed surface; first {i}, assigned {inst[i]}, analytic {expected[i]}"
            )
        path = root / "fitted.vtu"
        data = dict(material_id=[mats], instance_id=[inst], family_id=[fam[inst]])
        meshio.write(path, meshio.Mesh(pts, [("tetra10", cells)], cell_data=data))
        checks = validate_tet10(path, "material_id")
        boundary = verify_markers(pts, cells, inst, tris, owners, particles, void)
        periodic, maps, warning = pair_mesh(pts, boundary, opts.pairing)
        checks["periodic"] = periodic
        analytic_void = 1 - cad_matrix
        from ..io.tet10_validation import _geometry

        actual_matrix = checks["integrated_volume"] if void else _geometry(pts, cells[inst == 0])[1]
        if abs(cad_matrix - actual_matrix) > max(0.001 * analytic_void, 1e-6):
            raise ValueError("Fitted volume error exceeds 0.1% of the packed sphere volume")
        if not void and abs(checks["integrated_volume"] - 1) > 1e-8:
            raise ValueError("Solid mesh does not fill unit cell")
        # Both standalone VTUs carry the same explicit readiness flags.
        flags = {"rve_ready": int(not warning), "NOT_PERIODIC_NOT_RVE_READY": int(bool(warning))}

        def with_flags(data, n):
            return data | {k: [np.full(n, v, np.uint8)] for k, v in flags.items()}

        meshio.write(
            path, meshio.Mesh(pts, [("tetra10", cells)], cell_data=with_flags(data, len(cells)))
        )
        ids, remap = np.unique(tris, return_inverse=True)
        meshio.write(
            root / "particle-surfaces.vtu",
            meshio.Mesh(
                pts[ids],
                [("triangle6", remap.reshape(-1, 6))],
                point_data={"volume_node_id": ids},
                cell_data=with_flags(
                    dict(instance_id=[owners], family_id=[fam[owners]]), len(tris)
                ),
            ),
        )
        if maps:
            np.savez_compressed(
                root / "periodic-pairs.npz",
                **{k: np.array(sorted(v.items()), dtype=np.int64) for k, v in maps.items()},
            )
        report = dict(
            protocol="nw-microgen.fitted/1",
            geometry=job.preset,
            mesher=job.operation,
            version=versions["gmsh"],
            units="unit cell",
            rve_ready=not warning,
            warning=warning,
            periodic_axes=[] if warning else list("xyz"),
            pairing_verified=bool(maps),
            surface_kind="cavity wall" if void else "solid/matrix interface",
            packed_sphere_fraction=analytic_void,
            meshed_sphere_fraction=1 - actual_matrix,
            packing=metrics,
            volume_materials={"1": "Matrix"} if void else metrics["materials"],
            marker_identity="Instance and family IDs refer to the native packing. Cavity markers carry no volume material.",
            cad_images=nimages,
            marked_triangle6=len(tris),
            surface_size_targets=sizes,
            adaptive_min_det_jac=float(quality.min()),
            initial_adaptive_min_det_jac=initial_min,
            edge_composition_nodes={
                a + b: len(maps[a].keys() & maps[b].keys())
                for a, b in itertools.combinations(maps, 2)
            },
            corner_composition_nodes=len(set.intersection(*(set(v) for v in maps.values())))
            if maps
            else 0,
            checks=checks,
        )
        (root / "mesh.json").write_text(json.dumps(report, indent=2))
        (root / "request.json").write_text(
            job.model_copy(
                update=dict(
                    parameters=args.model_dump(),
                    options=opts.model_dump(),
                    backend_versions=versions,
                )
            ).model_dump_json(indent=2)
        )
        (root / "partition.msh").unlink()
        if output.exists():
            raise ValueError("Output already exists")
        root.rename(output)
