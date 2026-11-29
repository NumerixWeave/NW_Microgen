"""Reference-element shape diagnostics on the actual isoparametric mapping."""

from itertools import product
import numpy as np
from ..projection_rules import EDGES, TET_EDGES, derivatives

TET_FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def metrics(points, cells, kind):
    tet = kind.startswith("tetra")
    edges = TET_EDGES if tet else EDGES
    corners = 4 if tet else 8
    xyz = points[cells]
    v = xyz[:, :corners]
    cent = v.mean(axis=1)
    lengths = np.linalg.norm(v[:, edges[:, 0]] - v[:, edges[:, 1]], axis=2)
    edge_ratio = lengths.max(axis=1) / lengths.min(axis=1)
    if tet:
        # Normalize to the regular tetrahedron. The four corner frames catch all incident triplets.
        ideal = np.array(
            [[1, 0.5, 0.5], [0, np.sqrt(3) / 2, np.sqrt(3) / 6], [0, 0, np.sqrt(2 / 3)]]
        )
        frames = [
            np.stack(
                [np.eye(4, 3, k=-1)[j] - np.eye(4, 3, k=-1)[i] for j in range(4) if j != i], axis=1
            )
            for i in range(4)
        ]
        refs = np.array([p for p in product(np.arange(5) / 4, repeat=3) if sum(p) <= 1])
    else:
        ideal = np.eye(3)
        frames = [ideal]
        refs = np.array(list(product(np.linspace(-1, 1, 5), repeat=3)))
    basiskind = "tetra10" if tet else kind
    if kind == "tetra":
        deriv = np.array([[[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]])
    else:
        deriv = derivatives(basiskind, refs)
    scaled = np.ones(len(cells))
    shape = scaled.copy()
    minimum = np.full(len(cells), np.inf)
    size = np.exp(np.log(lengths).mean(axis=1))
    for d in deriv:
        jac = np.einsum("enx,nr->exr", xyz - xyz[:, :1], d)
        det = np.linalg.det(jac)
        minimum = np.minimum(minimum, det)
        for frame in frames:
            m = jac @ frame
            val = det / np.maximum(1e-300, np.linalg.norm(m, axis=1).prod(axis=1))
            scaled = np.minimum(scaled, val * (np.sqrt(2) if tet else 1))
        normalized = jac @ np.linalg.inv(ideal)
        shape = np.minimum(
            shape, 3 * np.cbrt(np.linalg.det(normalized)) ** 2 / np.sum(normalized**2, axis=(1, 2))
        )
    faces = TET_FACES if tet else HEX_FACES
    angles = []
    for face in faces:
        f = v[:, face]
        a = np.roll(f, -1, axis=1) - f
        b = np.roll(f, 1, axis=1) - f
        angles.append(
            np.rad2deg(
                np.arccos(
                    np.clip(
                        (a * b).sum(axis=2)
                        / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)),
                        -1,
                        1,
                    )
                )
            )
        )
    angles = np.column_stack(angles)
    growth = np.ones(len(cells))
    keys = np.sort(cells[:, faces].reshape(-1, len(faces[0])), axis=1)
    order = np.lexsort(keys.T)
    same = (keys[order[1:]] == keys[order[:-1]]).all(axis=1)
    left = order[:-1][same] // len(faces)
    right = order[1:][same] // len(faces)
    ratio = np.maximum(size[left] / size[right], size[right] / size[left])
    np.maximum.at(growth, left, ratio)
    np.maximum.at(growth, right, ratio)
    values = dict(
        scaled_jacobian=scaled,
        mean_ratio_shape=shape,
        edge_ratio=edge_ratio,
        min_face_angle=angles.min(axis=1),
        max_face_angle=angles.max(axis=1),
        neighbor_growth=growth,
        min_det=minimum,
    )
    ideal_angle = 60 if tet else 90
    values["equiangle_skew"] = np.maximum(
        (values["max_face_angle"] - ideal_angle) / (180 - ideal_angle),
        (ideal_angle - values["min_face_angle"]) / ideal_angle,
    )
    if tet:
        normals = []
        for face in faces:
            w = v[:, face]
            normal = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
            normals.append(normal / np.linalg.norm(normal, axis=1)[:, None])
        dihedrals = np.column_stack(
            [
                np.rad2deg(np.arccos(np.clip(-(normals[i] * normals[j]).sum(axis=1), -1, 1)))
                for i in range(4)
                for j in range(i)
            ]
        )
        values["min_dihedral"] = dihedrals.min(axis=1)
        values["max_dihedral"] = dihedrals.max(axis=1)
    report = {}
    for name, a in values.items():
        idx = int(
            np.argmax(a)
            if name
            in ("max_face_angle", "max_dihedral", "equiangle_skew", "neighbor_growth", "edge_ratio")
            else np.argmin(a)
        )
        report[name] = dict(
            zip(
                ("min", "p05", "median", "p95", "max"),
                np.quantile(a, [0, 0.05, 0.5, 0.95, 1]).tolist(),
            )
        )
        report[name].update(worst_cell=idx, worst_centroid_mm=cent[idx].tolist())
    return report


def sampling(points, cells, kind, faces, names, s):
    """Probe corner hulls on interior segments and count actual tagged front edges."""
    from .recipes import Pins, Disk, Shear, Sent, Cylinder

    tet = kind.startswith("tetra")
    v = points[cells[:, : 4 if tet else 8]]
    h = points[:, 2].max()

    def traversed(a, b):
        # Clip the line against the outward half-spaces of each linear corner hull.
        # Use open intervals so touching just a face or vertex doesn't count.
        a, b = np.array(a), np.array(b)
        lo = np.zeros(len(v))
        hi = np.ones(len(v))
        good = np.ones(len(v), bool)
        for face in TET_FACES if tet else HEX_FACES:
            q = v[:, face]
            normal = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            dist = ((a - q[:, 0]) * normal).sum(axis=1)
            rate = normal @ (b - a)
            parallel = abs(rate) < 1e-12
            good &= ~(parallel & (dist > 1e-10))
            t = -dist / np.where(parallel, 1, rate)
            lo = np.where(rate < -1e-12, np.maximum(lo, t), lo)
            hi = np.where(rate > 1e-12, np.minimum(hi, t), hi)
        return int((good & (hi - lo > 1e-8)).sum())

    if isinstance(s, Shear):
        angle = np.deg2rad(s.angle)
        u = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-u[1], u[0]])
        center = 0.013 * u
        start = center - 0.499 * s.ligament * normal
        end = center + 0.499 * s.ligament * normal
        title = "clear shear ligament normal to flanks"
    elif isinstance(s, (Sent, Pins)):
        xleft = -s.diameter / 2 + s.chord_inset if isinstance(s, Disk) else -s.width / 2
        right = s.diameter / 2 if isinstance(s, Disk) else s.width / 2
        start = np.array([xleft + s.notch_depth + 0.01, 0.031 * s.root_radius])
        end = np.array([right - 0.02, start[1]])
        title = "remaining ligament from notch tip to back edge"
    elif isinstance(s, Cylinder):
        start = np.array([-0.495 * s.diameter, 0.013 * s.diameter])
        end = np.array([-start[0], start[1]])
        title = "near-diameter section"
    else:
        start = np.array([0.031 * s.gauge_length, -0.499 * s.gauge_width])
        end = np.array([start[0], -start[1]])
        title = "across straight reduced gauge"

    def probe(a, b):
        return dict(start_mm=list(a), end_mm=list(b), cells=traversed(a, b))

    through = []
    for t in (0.207, 0.517, 0.783):
        x, y = (1 - t) * start + t * end
        through.append(probe([x, y, 0.00001 * h], [x, y, 0.99999 * h]))
    section = [probe([*start, z * h], [*end, z * h]) for z in (0.217, 0.413, 0.763)]
    front = {}
    names = np.array(names)
    for name in sorted(set(names)):
        if name in ("front", "back"):
            continue
        ff = faces[names == name, : 3 if tet else 4]
        edges = np.sort(np.stack((ff, np.roll(ff, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
        # On an axial cylinder the tagged end itself is a whole face, not a wall.
        if np.allclose(points[ff, 2], h) or np.allclose(points[ff, 2], 0):
            continue
        edges = np.unique(edges[np.isclose(points[edges, 2], h).all(axis=1)], axis=0)
        if not len(edges):
            continue
        lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        front[name] = dict(
            segments=len(edges),
            min_mm=float(lengths.min()),
            median_mm=float(np.median(lengths)),
            max_mm=float(lengths.max()),
        )
    return dict(through=through, section=section, section_name=title, front_wall_edges=front)


def shape_acceptance(metrics, kind):
    # Screening bounds for generic geometric coupons, independent of solver/load.
    tet = kind.startswith("tetra")
    lower = {
        "scaled_jacobian": (0.15 if tet else 0.5),
        "mean_ratio_shape": (0.30 if tet else 0.35),
        "min_face_angle": (12 if tet else 28),
        "min_det": 0,
    }
    upper = {
        "edge_ratio": (5 if tet else 6),
        "max_face_angle": (140 if tet else 150),
        "neighbor_growth": 2.0,
        "equiangle_skew": 0.8,
    }
    if tet:
        lower["min_dihedral"] = 10
        upper["max_dihedral"] = 155
    gates = [(k, "min", v, ">=") for k, v in lower.items()] + [
        (k, "max", v, "<=") for k, v in upper.items()
    ]
    gates += [
        ("scaled_jacobian", "p05", 0.35 if tet else 0.65, ">="),
        ("mean_ratio_shape", "p05", 0.62 if tet else 0.55, ">="),
    ]
    issues = []
    for k, stat, target, sense in gates:
        actual = metrics[k][stat]
        if (
            not np.isfinite(actual)
            or (actual < target if sense == ">=" else actual > target)
            or (k == "min_det" and actual <= 0)
        ):
            issues.append(
                f"{k} {stat}={actual:.4g} requires {sense}{target}; worst cell {metrics[k]['worst_cell']} at {metrics[k]['worst_centroid_mm']} mm"
            )
    return dict(passed=not issues, issues=issues, metric_gates=gates)


def acceptance(metrics, samples, kind, settings):
    shape = shape_acceptance(metrics, kind)
    issues, gates = shape["issues"], shape["metric_gates"]
    minimum = min(p["cells"] for p in samples["through"])
    if minimum < max(3, settings.layers):
        issues.append(f"Through-thickness probe encountered only {minimum} cells")
    minimum = min(p["cells"] for p in samples["section"])
    if minimum < 4:
        issues.append(f"{samples['section_name']} has only {minimum} cells")
    for wall, data in samples["front_wall_edges"].items():
        limit = (
            2 * settings.arc_intervals
            if wall.endswith(".root")
            else 4 * settings.arc_intervals
            if wall in ("pin_plus", "pin_minus", "rim")
            else 0
        )
        if data["segments"] < limit:
            issues.append(f"{wall}: {data['segments']} boundary segments; need {limit}")
    return dict(
        passed=not issues,
        issues=issues,
        metric_gates=gates,
        min_through_cells=max(3, settings.layers),
        min_section_cells=4,
    )
