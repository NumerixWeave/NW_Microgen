"""VTK isoparametric shape functions and ordered material integration points."""

from itertools import product

import numpy as np

CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    float,
)
EDGES = np.array(
    [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]
)
HEX20 = np.vstack((CORNERS, CORNERS[EDGES].mean(axis=1)))
TET_EDGES = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
TET_CORNERS = np.vstack((np.zeros(3), np.eye(3)))
TET10 = np.vstack((TET_CORNERS, TET_CORNERS[TET_EDGES].mean(axis=1)))
NODES = {"hexahedron": CORNERS, "hexahedron20": HEX20, "tetra10": TET10}


def rule(kind, scheme):
    if scheme == "center":
        return np.full((1, 3), 0.25 if kind == "tetra10" else 0), None
    if kind == "tetra10" and scheme == "gp4":
        g = (5 - np.sqrt(5)) / 20
        return np.vstack(
            (np.full((1, 3), g), np.full((3, 3), g) + np.eye(3) * (1 - 4 * g))
        ), np.full(4, 1 / 24)
    if (
        kind not in ("hexahedron", "hexahedron20")
        or scheme not in ("gp8", "gp27")
        or (kind == "hexahedron" and scheme == "gp27")
    ):
        raise ValueError(f"Unsupported material-point rule {kind}/{scheme}")
    x, w = np.polynomial.legendre.leggauss(2 if scheme == "gp8" else 3)
    indices = np.asarray(list(product(range(len(x)), repeat=3)))
    if kind == "hexahedron20":
        indices = indices[:, ::-1]
    return x[indices], w[indices].prod(axis=1)


def shape(kind, refs):
    p = np.asarray(refs)
    if kind == "tetra10":
        L = np.column_stack((1 - p.sum(axis=1), p))
        return np.column_stack((L * (2 * L - 1), 4 * L[:, TET_EDGES[:, 0]] * L[:, TET_EDGES[:, 1]]))
    H = (1 + p[:, None, :] * CORNERS).prod(axis=2) / 8
    if kind == "hexahedron":
        return H
    if kind != "hexahedron20":
        raise ValueError(f"Unknown cell {kind}")
    mid = HEX20[8:]
    factor = np.where(mid == 0, 1 - p[:, None, :] ** 2, 1 + p[:, None, :] * mid)
    return np.column_stack((H * (p @ CORNERS.T - 2), factor.prod(axis=2) / 4))


def derivatives(kind, refs):
    # Complex-step differentiation is exact to roundoff for these polynomials.
    return np.stack([shape(kind, refs + 1j * 1e-25 * d).imag / 1e-25 for d in np.eye(3)], axis=2)
