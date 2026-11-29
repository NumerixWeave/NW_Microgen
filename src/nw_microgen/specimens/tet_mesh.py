"""Quality-optimized 3-D Delaunay tetrahedra in the bounded CAD solid."""

import numpy as np
from meshio.gmsh.common import _gmsh_to_meshio_order
from .recipes import Cylinder, Dogbone


def generate(g, surface, tags, s, settings, kind, attempt=0):
    h = s.height if isinstance(s, Cylinder) else s.thickness
    model = g.model
    mesh = model.mesh
    extruded = model.geo.extrude([(2, surface)], 0, 0, h)
    model.geo.synchronize()
    vol = next(k for dim, k in extruded if dim == 3)
    sided = {}
    for dim, k in model.getBoundary([(3, vol)], oriented=False):
        edges = model.getBoundary([(2, k)], oriented=False)
        original = [q for _, q in edges if q in tags]
        if k == surface or not original:
            name = (
                ("grip_minus" if k == surface else "grip_plus")
                if isinstance(s, Cylinder)
                else ("back" if k == surface else "front")
            )
        else:
            name = tags[original[0]]
        sided[k] = name
    bulk = min(settings.bulk_size, h / settings.layers)
    local = min(settings.feature_size, bulk)
    for key, val in (
        ("Mesh.Algorithm", 6),
        ("Mesh.Algorithm3D", 1),
        ("Mesh.Optimize", 1),
        ("Mesh.OptimizeThreshold", 0.5),
        ("Mesh.MeshSizeMin", min(local, 0.1)),
        ("Mesh.MeshSizeMax", bulk),
        ("Mesh.MeshSizeExtendFromBoundary", 0),
        ("Mesh.MeshSizeFromPoints", 0),
        ("Mesh.MeshSizeFromCurvature", 0),
    ):
        g.option.setNumber(key, val)
    radius = getattr(s, "root_radius", getattr(s, "slot_radius", None))
    samples = []
    targets = []
    for curve, name in tags.items():
        edge_target = local
        if name.endswith(".root"):
            edge_target = min(local, radius * np.pi / (2 * settings.arc_intervals))
        elif name.startswith("pin_"):
            edge_target = min(local, s.pin_radius * np.pi / (2 * settings.arc_intervals))
        elif name.endswith(".flank"):
            edge_target = min(local, getattr(s, "ligament", 4 * local) / 5)
        elif name not in ("gauge", "shoulder", "rim"):
            continue
        lo, hi = model.getParametrizationBounds(1, curve)
        samples.extend(
            model.getValue(1, curve, np.linspace(lo[0], hi[0], 41)).reshape(-1, 3)[:, :2]
        )
        targets.extend([edge_target] * 41)
    if min(targets) < bulk / 9:
        raise ValueError("Local to bulk size contrast exceeds the qualified 9:1 range")
    xy = np.asarray(samples)
    targets = np.asarray(targets)
    factor = (1.0, 0.9, 0.8)[attempt]

    def size(dim, tag, x, y, z, lc):
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        return factor * np.min(np.minimum(bulk, targets + 0.30 * np.maximum(0, d - targets)))

    mesh.setSizeCallback(size)
    try:
        mesh.generate(2)
        if attempt or isinstance(s, Dogbone):
            mesh.optimize("Relocate2D", niter=5)
        mesh.generate(3)
    finally:
        mesh.removeSizeCallback()
    mesh.optimize("", niter=8)
    mesh.optimize("Netgen", niter=4)
    mesh.optimize("", niter=8)
    improve_interior(mesh, vol)
    quadratic = kind == "tetra10"
    if quadratic:
        mesh.setOrder(2)
    types, _, conn = mesh.getElements(3, vol)
    if list(types) != [11 if quadratic else 4]:
        raise ValueError("Unexpected tet volume topology")
    cells = _gmsh_to_meshio_order(kind, conn[0].reshape(-1, 10 if quadratic else 4))
    used = np.unique(cells)
    alltags, coords, _ = mesh.getNodes()
    coords = coords.reshape(-1, 3)[np.argsort(alltags)]
    points = coords[np.searchsorted(np.sort(alltags), used)]
    faces = []
    names = []
    for k, name in sided.items():
        types, _, conn = mesh.getElements(2, k)
        if list(types) != [9 if quadratic else 2]:
            raise ValueError("Unexpected tet boundary topology")
        side = np.searchsorted(used, conn[0]).reshape(-1, 6 if quadratic else 3)
        faces.append(side)
        names.extend([name] * len(side))
    return points, np.searchsorted(used, cells), np.vstack(faces), names


def improve_interior(mesh, vol):
    """Minimize inverse mean ratio on free volume nodes before CAD order elevation."""
    xyz_ids, xyz, _ = mesh.getNodes()
    order = np.argsort(xyz_ids)
    tags = xyz_ids[order]
    coords = xyz.reshape(-1, 3)[order]
    original = coords.copy()
    free_ids = mesh.getNodes(3, vol)[0]
    free = np.searchsorted(tags, free_ids)
    cells = np.searchsorted(tags, mesh.getElements(3, vol)[2][0]).reshape(-1, 4)
    ideal = np.array([[1, 0.5, 0.5], [0, np.sqrt(3) / 2, np.sqrt(3) / 6], [0, 0, np.sqrt(2 / 3)]])
    transform = np.linalg.inv(ideal)

    def objective(x, grad=False):
        j = np.swapaxes(x[cells[:, 1:]] - x[cells[:, :1]], 1, 2) @ transform
        det = np.linalg.det(j)
        if det.min() <= 0:
            return np.inf, None
        norm2 = (j * j).sum(axis=(1, 2))
        energy = (norm2 / (3 * np.cbrt(det) ** 2)) ** 5
        if not grad:
            return energy.sum(), None
        dj = (
            10
            * energy[:, None, None]
            * (j / norm2[:, None, None] - np.swapaxes(np.linalg.inv(j), 1, 2) / 3)
        )
        vectors = np.swapaxes(dj @ transform.T, 1, 2)
        g = np.zeros_like(x)
        np.add.at(g, cells[:, 1:], vectors)
        np.add.at(g, cells[:, 0], -vectors.sum(axis=1))
        diag = np.zeros(len(x))
        np.add.at(diag, cells, np.broadcast_to((80 * energy / norm2)[:, None], cells.shape))
        return energy.sum(), g[free] / diag[free, None]

    for i in range(30):
        old, step = objective(coords, True)
        t = 1.0
        for _ in range(10):
            trial = coords.copy()
            trial[free] -= t * step
            if objective(trial)[0] < old:
                break
            t *= 0.5
        else:
            break
        coords = trial
    for idx in free:
        if np.linalg.norm(coords[idx] - original[idx]) > 1e-13:
            mesh.setNode(int(tags[idx]), coords[idx], [])
