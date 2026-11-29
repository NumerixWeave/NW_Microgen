"""Conforming analytic block meshes for the benchmark solid adaptations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import OPS, integration
from . import benchmark_charts as bc
from .quality import metrics, HEX_FACES, TET_FACES
from ..projection_rules import CORNERS, EDGES, TET_EDGES
from ..io.meshio_backend import require_meshio

MAPPED = {k.replace("coupon.", "coupon.mapped."): v for k, v in OPS.items()}


def operations(key):
    return ["coupon.mapped.hex20r"] if key == "coupon.slit-core.v1" else list(MAPPED)


def split(s, xyz, centres):
    """Append topology side to the node identity behind a crack front only."""
    x, y, z = np.moveaxis(xyz, -1, 0)
    if isinstance(s, bc.Core):
        return (x < -1e-9) & (abs(y) < 1e-9) & (centres[:, None, 1] < 0)
    if isinstance(s, bc.DCB):
        return (x < s.starter - 1e-9) & (abs(z) < 1e-9) & (centres[:, None, 2] < 0)
    if isinstance(s, bc.ThreeHole):
        return (
            (y < s.starter - 1e-9) & (abs(x - s.crack_x) < 1e-9) & (centres[:, None, 0] < s.crack_x)
        )
    return np.zeros(x.shape, bool)


def block_elements(s, kind):
    tet = kind.startswith("tetra")
    quadratic = kind in ("tetra10", "hexahedron20")
    blocks = []
    keys = []
    for x, y, z, mapping in bc.patches(s):
        if (len(x) - 1) * (len(y) - 1) * (len(z) - 1) * (6 if tet else 1) > 60000:
            raise ValueError("Block exceeds 60000-element limit")
        lo = np.stack(np.meshgrid(x[:-1], y[:-1], z[:-1], indexing="ij"), axis=-1).reshape(-1, 1, 3)
        widths = np.stack(
            np.meshgrid(np.diff(x), np.diff(y), np.diff(z), indexing="ij"), axis=-1
        ).reshape(-1, 1, 3)
        chart = lo + widths * (1 + CORNERS) / 2
        xyz = mapping(*np.moveaxis(chart, -1, 0))
        center = xyz.mean(axis=1)
        # Global lexicographic rank gives neighboring patches identical face diagonals.
        if tet:
            orders = np.lexsort(np.moveaxis(np.round(xyz, 9), -1, 0)[::-1], axis=1)
            rank = np.argsort(orders, axis=1)
            rows = []
            indices = []
            for face in np.array(HEX_FACES):
                active = np.where(~np.isin(orders[:, 0], face))[0]
                f = np.tile(face, (len(active), 1))
                pos = np.argmin(np.take_along_axis(rank[active], f, axis=1), axis=1)
                f = np.take_along_axis(f, (pos[:, None] + np.arange(4)) % 4, axis=1)
                for j in [1, 2]:
                    rows.append(active)
                    indices.append(
                        np.column_stack([orders[active, 0], f[:, 0], f[:, j], f[:, j + 1]])
                    )
            rows = np.concatenate(rows)
            indices = np.concatenate(indices)
            chart = chart[rows[:, None], indices]
            center = center[rows]
        if quadratic:
            edges = TET_EDGES if tet else EDGES
            chart = np.concatenate([chart, chart[:, edges].mean(axis=2)], axis=1)
        xyz = mapping(*np.moveaxis(chart, -1, 0))
        side = split(s, xyz, center)
        keys.append(np.concatenate((xyz.round(9), side[..., None]), axis=2))
        blocks.append((chart, xyz))
    key = np.concatenate(keys)
    if len(key) > 100000:
        raise ValueError("Mesh exceeds 100000-element limit")
    _, idx, inv = np.unique(key.reshape(-1, 4), axis=0, return_index=True, return_inverse=True)
    points = np.concatenate([b[1] for b in blocks]).reshape(-1, 3)[idx]
    return points, inv.reshape(key.shape[:2]), np.concatenate([b[0].mean(axis=1) for b in blocks])


def surfaces(cells, kind):
    tet = kind.startswith("tetra")
    fs = np.array(TET_FACES if tet else HEX_FACES)
    local = fs
    if kind in ("tetra10", "hexahedron20"):
        edges = TET_EDGES if tet else EDGES
        offset = 4 if tet else 8
        mids = {tuple(sorted(e)): offset + i for i, e in enumerate(edges)}
        local = np.column_stack(
            [fs, [[mids[tuple(sorted((a, b)))] for a, b in zip(f, np.roll(f, -1))] for f in fs]]
        )
    full = cells[:, local].reshape(-1, local.shape[1])
    _, first, inv, count = np.unique(
        np.sort(full[:, : fs.shape[1]], axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    inv = inv.ravel()
    if count.max() > 2:
        raise ValueError("Non-manifold face")
    if full.shape[1] > fs.shape[1] and not np.array_equal(
        np.sort(full, axis=1), np.sort(full[first[inv]], axis=1)
    ):
        raise ValueError("Inconsistent high-order face")
    return full, first, count


def classify(s, faces, points, owner, center):
    xyz = points[faces]
    p = xyz.mean(axis=1)

    def plane(axis, value):
        return np.max(abs(xyz[:, :, axis] - value), axis=1) < 1e-7

    names = np.full(len(faces), "", dtype="U32")
    if isinstance(s, (bc.Core, bc.Hole, bc.ThreeHole)):
        if isinstance(s, bc.Core):
            xmin = ymin = -s.length / 2
            xmax = ymax = -xmin
        elif isinstance(s, bc.Hole):
            xmin = -s.width / 2
            xmax = -xmin
            ymin = -s.length / 2
            ymax = -ymin
        else:
            xmin = ymin = 0
            xmax = 20
            ymax = 8
        for axis, m, M, lo, hi in [
            (0, xmin, xmax, "left", "right"),
            (1, ymin, ymax, "bottom", "top"),
            (2, 0, s.thickness, "back", "front"),
        ]:
            names[plane(axis, m)] = lo
            names[plane(axis, M)] = hi
        if isinstance(s, bc.Core):
            crack = plane(1, 0) & (p[:, 0] < 0)
            plus = center[owner, 1] > 0
        elif isinstance(s, bc.ThreeHole):
            crack = plane(0, s.crack_x) & (p[:, 1] < s.starter)
            plus = center[owner, 0] > s.crack_x
            for i, cy in enumerate([2.75, 4.75, 6.75]):
                hit = np.linalg.norm(xyz[:, :, :2] - [6, cy], axis=2)
                names[np.max(abs(hit - s.radius), axis=1) < 1e-6] = f"hole_{i + 1}"
        else:
            names[np.max(abs(np.linalg.norm(xyz[:, :, :2], axis=2) - s.radius), axis=1) < 1e-6] = (
                "hole"
            )
            crack = np.zeros(len(faces), bool)
            plus = crack
        names[crack & plus] = "crack_plus"
        names[crack & ~plus] = "crack_minus"
    elif isinstance(s, bc.DCB):
        for ax, m, M, lo, hi in [
            (0, 0, s.length, "mouth", "end"),
            (1, 0, s.width, "side_a", "side_b"),
            (2, -s.height / 2, s.height / 2, "bottom", "top"),
        ]:
            names[plane(ax, m)] = lo
            names[plane(ax, M)] = hi
        crack = plane(2, 0) & (p[:, 0] < s.starter)
        names[crack] = np.where(center[owner[crack], 2] > 0, "crack_plus", "crack_minus")
    elif isinstance(s, bc.Annulus):
        for r, label in [(s.inner, "bore"), (s.outer, "outer_wall")]:
            names[np.max(abs(np.linalg.norm(xyz[:, :, :2], axis=2) - r), axis=1) < 1e-6] = label
        names[plane(2, 0)] = "end_a"
        names[plane(2, s.length)] = "end_b"
    else:
        pipe = isinstance(s, bc.Pipe)
        r = s.bend_radius if pipe else s.inner
        alpha = np.deg2rad(s.sweep if pipe else 180 - s.included)
        x, z, _ = bc.route(s.arm_a + r * alpha + s.arm_b, r, s.arm_a, alpha)
        names[plane(0, 0)] = "end_a"
        names[
            np.max(
                abs((xyz[:, :, 0] - x) * np.cos(alpha) - (xyz[:, :, 2] - z) * np.sin(alpha)), axis=1
            )
            < 1e-7
        ] = "end_b"
        # Closest point on the analytic tangent–arc–tangent centerline.
        t = np.clip(np.arctan2(xyz[:, :, 0] - s.arm_a, xyz[:, :, 2] + r), 0, alpha)
        rem = np.maximum(
            0,
            (xyz[:, :, 0] - s.arm_a - r * np.sin(alpha)) * np.cos(alpha)
            - (xyz[:, :, 2] - r * (np.cos(alpha) - 1)) * np.sin(alpha),
        )
        xx = np.minimum(xyz[:, :, 0], s.arm_a) + r * np.sin(t) + rem * np.cos(alpha)
        zz = r * (np.cos(t) - 1) - rem * np.sin(alpha)
        d = (xyz[:, :, 0] - xx) * np.sin(t) + (xyz[:, :, 2] - zz) * np.cos(t)
        if pipe:
            radius = np.hypot(d, xyz[:, :, 1])
            for val, label in [(s.radius, "outer_wall"), (s.radius - s.thickness, "bore")]:
                names[np.max(abs(radius - val), axis=1) < 1e-6] = label
        else:
            names[np.max(abs(d), axis=1) < 1e-6] = "inner_wall"
            names[np.max(abs(d - s.thickness), axis=1) < 1e-6] = "outer_wall"
            names[plane(1, -s.width / 2)] = "width_minus"
            names[plane(1, s.width / 2)] = "width_plus"
    if np.any(names == ""):
        raise ValueError(f"Unmatched exterior face at {p[names == ''][0]}")
    return names


def build(job, root):
    import gmsh
    from meshio.gmsh.common import _meshio_to_gmsh_order

    io = require_meshio()
    if job.operation not in operations(job.preset) or job.options:
        raise ValueError("Unsupported mapped mesh selection or options")
    version = {"gmsh": gmsh.__version__}
    if job.backend_versions and job.backend_versions != version:
        raise ValueError("Replay backend version mismatch")
    s = bc.RECIPES[job.preset][1].model_validate(job.parameters, strict=True)
    _, kind, etype, _ = MAPPED[job.operation]
    tet = kind.startswith("tetra")
    nc = 4 if tet else 8
    nf = 4 if tet else 6
    corners = 3 if tet else 4
    points, cells, chart = block_elements(s, kind)
    full, first, count = surfaces(cells, kind)
    idx = first[count == 1]
    faces = full[idx]
    center = points[cells[:, :nc]].mean(axis=1)
    names = classify(s, faces, points, idx // nf, center)
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("mapped")
        ent = gmsh.model.addDiscreteEntity(3)
        labels = np.arange(1, len(cells) + 1)
        gmsh.model.mesh.addNodes(3, ent, np.arange(1, len(points) + 1), points.ravel())
        gmsh.model.mesh.addElementsByType(
            ent, etype, labels, (_meshio_to_gmsh_order(kind, cells) + 1).ravel()
        )
        det = float(np.min(gmsh.model.mesh.getElementQualities(labels, "minDetJac")))
    finally:
        gmsh.finalize()
    report = metrics(points, cells, kind)
    from .quality import shape_acceptance

    verdict = shape_acceptance(report, kind)
    if det <= 0 or not np.isfinite(det) or not verdict["passed"]:
        raise ValueError(f"Unqualified mesh: {verdict['issues']}; adaptive determinant {det}")
    data = {}
    extra = {}
    interface = None
    if isinstance(s, bc.Core):
        # The first chart is the Cartesian core. Independently verify its physical extent.
        core = np.arange(len(cells)) < s.nx * 2 * s.ny_half * s.nz
        vertices = points[cells[:, :8]]
        within = np.all(
            (vertices >= [-1e-9, -s.hy / 2 - 1e-9, -1e-9])
            & (vertices <= [s.hx + 1e-9, s.hy / 2 + 1e-9, s.thickness + 1e-9]),
            axis=(1, 2),
        )
        if not np.array_equal(core, within):
            raise ValueError("Core patch and realized Cartesian extent disagree")
        data.update(
            core_region_id=core.astype("i4"),
            bulk_material_id=np.where(core, -1, s.bulk_id).astype("i4"),
        )
        if s.elastic_metadata:
            data["bulk_young_modulus_mpa"] = np.where(core, 0, s.modulus)
            data["bulk_poisson_ratio"] = np.where(core, 0, s.poisson)
            extra["bulk_elastic_metadata"] = dict(
                young_modulus_mpa=s.modulus, poisson_ratio=s.poisson
            )
        extra.update(
            bulk_material="homogeneous isotropic elastic",
            core_bounds_mm=[[0, -s.hy / 2, 0], [s.hx, s.hy / 2, s.thickness]],
            core_cells=int(sum(core)),
            outer_cells=int(sum(~core)),
            slit="y=0, x<0, z in [0,Z]; +x ahead; common tip line",
        )
        edges = points[cells[:, EDGES[:, 0]]] - points[cells[:, EDGES[:, 1]]]
        lengths = np.linalg.norm(edges, axis=2)
        xy = lengths[:, :8]
        extra["outer_in_plane_max_mm"] = float(xy[~core].max())
        fine = (~core) & (xy.min(axis=1) <= max(s.hx / s.nx, s.hy / (2 * s.ny_half)) + 1e-8)
        extra["outer_cells_with_at_least_one_core_size_edge"] = int(fine.sum())
        extra["fine_outer_cell_centroid_bounds_mm"] = (
            [center[fine].min(axis=0).tolist(), center[fine].max(axis=0).tolist()]
            if fine.any()
            else None
        )
        corner_points = points[np.unique(cells[:, :8])]
        ray = corner_points[
            np.isclose(corner_points[:, 0], corner_points[:, 1])
            & (corner_points[:, 0] >= s.hx - 1e-8)
            & np.isclose(corner_points[:, 2], 0)
        ]
        strips = np.diff(np.sort(ray[:, 0])) * np.sqrt(2)
        extra["outer_diagonal_strip_widths_mm"] = strips.tolist()
        growth = np.max(strips[1:] / strips[:-1]) if len(strips) > 1 else 1.0
        extra["realized_diagonal_strip_growth"] = float(growth)
        if growth > s.growth + 1e-7:
            raise ValueError("Realized strip growth exceeds requested factor")
        if xy[~core].max() > s.bulk_cap + 1e-8:
            raise ValueError("Realized outer edges exceed requested cap")
    if isinstance(s, bc.Laminate):
        bounds = np.fromstring(s.sections, sep=",")
        theta = np.clip((chart[:, 0] - s.arm_a) / s.inner, 0, np.deg2rad(180 - s.included))
        c = np.cos(theta)
        z = np.zeros_like(c)
        sn = np.sin(theta)
        data.update(
            section_id=np.searchsorted(bounds[1:], chart[:, 2] / s.thickness).astype("i4"),
            section_coordinates_mm=chart,
            tangent=bc.cart(c, z, -sn),
            width_direction=bc.cart(z, z + 1, z),
            normal=bc.cart(sn, z, c),
        )
        extra.update(
            included_arm_angle_deg=s.included,
            sweep_deg=180 - s.included,
            sections_normalized=bounds.tolist(),
        )
    if isinstance(s, bc.DCB) and s.group_interface:
        internal = full[first[count == 2]]
        interface = internal[np.all(abs(points[internal, 2]) < 1e-9, axis=1)]
        if not len(interface):
            raise ValueError("Unresolved intact interface")
        extra["intact_cohesive_group"] = (
            "interface.vtu; shared faces only; no cohesive elements or law"
        )
    facekind = {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8"}[faces.shape[1]]
    if interface is not None:
        io.write(root / "interface.vtu", io.Mesh(points, [(facekind, interface)]))
    marker, ids = np.unique(names, return_inverse=True)
    markers = {name: int(i + 1) for i, name in enumerate(marker)}
    io.write(
        root / "fitted.vtu",
        io.Mesh(points, [(kind, cells)], cell_data={k: [v] for k, v in data.items()}),
    )
    io.write(
        root / "boundary.vtu",
        io.Mesh(points, [(facekind, faces)], cell_data={"boundary_id": [ids + 1]}),
    )
    rings = (
        faces
        if faces.shape[1] == corners
        else np.stack((faces[:, :corners], faces[:, corners:]), axis=-1).reshape(len(faces), -1)
    )
    chosen = np.linspace(0, len(rings) - 1, min(24000, len(rings)), dtype=int)
    nodes, indices = np.unique(rings[chosen], return_inverse=True)
    np.savez_compressed(
        root / "preview.npz",
        points=points[nodes],
        faces=indices.reshape(-1, rings.shape[1]),
        boundary_id=ids[chosen] + 1,
    )
    meta = dict(
        schema="nw-microgen.coupon/2",
        qualified=True,
        quality_report="quality.json",
        units="mm",
        preset=job.preset,
        element=kind,
        cell_count=len(cells),
        point_count=len(points),
        min_det_jac=det,
        boundary_ids=markers,
        boundary_mesh="boundary.vtu",
        periodic=False,
        integration=integration(job.operation.replace(".mapped", "")),
        backend_versions=version,
        **extra,
    )
    for name, obj in [
        ("quality", dict(metrics=report, acceptance=verdict)),
        ("request", job.model_dump() | dict(parameters=s.model_dump(), backend_versions=version)),
        ("mesh", meta),
    ]:
        (root / f"{name}.json").write_text(json.dumps(obj, indent=2))
    return meta


def export(job, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        result = build(job, root)
        if destination.exists():
            raise FileExistsError(destination)
        root.rename(destination)
    return result
