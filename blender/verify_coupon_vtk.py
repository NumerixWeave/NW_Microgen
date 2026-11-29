# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independently audit the shipped homogeneous volumes and tagged exterior with pvpython."""

import json
from pathlib import Path
import sys
from itertools import product
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def read(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.Update()
    return r.GetOutput()


def expected_volume(f, p):
    from math import pi, acos, sqrt, cos, radians

    if f == "cylinder":
        return pi * (p["diameter"] / 2) ** 2 * p["height"]
    if f == "dogbone":
        area = (
            p["gauge_length"] * p["gauge_width"]
            + 2 * p["grip_length"] * p["grip_width"]
            + p["transition"] * (p["grip_width"] + p["gauge_width"])
        )
    elif f == "scs":
        r = p["slot_radius"]
        area = p["width"] * p["height"] - 2 * (
            (p["width"] + p["overlap"]) / 2 / cos(radians(p["angle"])) * 2 * r + pi * r * r / 2
        )
    else:
        if f == "dct":
            r = p["diameter"] / 2
            d = r - p["chord_inset"]
            area = pi * r * r - (r * r * acos(d / r) - d * sqrt(r * r - d * d))
        else:
            area = p["width"] * p["height"]
        r = p["root_radius"]
        area -= 2 * r * (p["notch_depth"] - r) + pi * r * r / 2
        if f in ("ct", "dct"):
            area -= 2 * pi * p["pin_radius"] ** 2
    return area * p["thickness"]


def verify(path):
    req = json.loads((path / "request.json").read_text())
    meta = json.loads((path / "mesh.json").read_text())
    family = req["preset"].split(".")[1]
    op = req["operation"].split(".")[-1]
    mapped = ".mapped." in req["operation"]
    par = req["parameters"]
    mesh = read(path / "fitted.vtu")
    surf = read(path / "boundary.vtu")
    typ = {"tet4": 10, "tet10": 24, "hex8r": 12, "hex8f": 12, "hex20r": 25}[op]
    n = {10: 4, 24: 10, 12: 8, 25: 20}[typ]
    tet = typ in (10, 24)
    nc = 4 if tet else 8
    types = vtk_to_numpy(mesh.GetCellTypesArray())
    assert set(types) == {typ}
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())
    cells = vtk_to_numpy(mesh.GetCells().GetConnectivityArray()).reshape(-1, n)
    assert len(xyz) == len(np.unique(cells))
    if not mapped:
        assert len(np.unique(xyz, axis=0)) == len(xyz)
    assert len(np.unique(np.sort(cells[:, :nc], axis=1), axis=0)) == len(cells)
    connectivity = vtk.vtkConnectivityFilter()
    connectivity.SetInputData(mesh)
    connectivity.SetExtractionModeToAllRegions()
    connectivity.Update()
    assert connectivity.GetNumberOfExtractedRegions() == 1
    # Match full face incidence including midsides in VTK local order.
    cell = mesh.GetCell(0)
    corner = cell.GetPointIds()
    local = {corner.GetId(i): i for i in range(n)}
    face_tpl = []
    neighbor_edges = []
    for j in range(cell.GetNumberOfFaces()):
        face = cell.GetFace(j)
        face_tpl.append([local[face.GetPointId(i)] for i in range(face.GetNumberOfPoints())])
    for j in range(cell.GetNumberOfEdges()):
        e = cell.GetEdge(j)
        neighbor_edges.append([local[e.GetPointId(i)] for i in range(e.GetNumberOfPoints())])
    faces, counts = np.unique(
        np.sort(cells[:, face_tpl].reshape(-1, len(face_tpl[0])), axis=1),
        axis=0,
        return_counts=True,
    )
    assert counts.max() == 2
    sf = vtk_to_numpy(surf.GetCells().GetConnectivityArray()).reshape(-1, len(face_tpl[0]))
    assert np.array_equal(xyz, vtk_to_numpy(surf.GetPoints().GetData()))
    assert np.array_equal(faces[counts == 1], np.unique(np.sort(sf, axis=1), axis=0)) and (
        counts == 1
    ).sum() == len(sf)
    # VTK shape derivatives on nodes, integration points and an independent quadrature.
    ref = np.array(cell.GetParametricCoords()).reshape(-1, 3)
    integ = meta["integration"]
    refs = np.array(integ["points"])
    w = np.array(integ["reference_weights"])
    assert len(w) == {"tet4": 1, "tet10": 4, "hex8r": 1, "hex8f": 8, "hex20r": 8}[op]
    assert np.isclose(w.sum(), 1 / 6 if tet else 8)
    if tet:
        q = np.vstack(
            (np.ones(3) / 4, np.ones((4, 3)) / 6 + np.vstack((np.zeros(3), np.eye(3))) / 3)
        )
        weights = np.array([-0.8, 0.45, 0.45, 0.45, 0.45]) / 6
    else:
        x, g = np.polynomial.legendre.leggauss(3)
        idx = np.array(list(product(range(3), repeat=3)))
        q = (x[idx] + 1) / 2
        weights = np.prod(g[idx], axis=1) / 8
    probes = np.vstack((q, ref, refs if tet else (refs + 1) / 2))
    dets = []
    vertices = xyz[cells] - xyz[cells[:, :1]]
    for pt in probes:
        flat = [0.0] * (3 * n)
        cell.InterpolateDerivs(pt, flat)
        det = np.linalg.det(np.einsum("rn,enc->ecr", np.array(flat).reshape(3, n), vertices))
        dets.append(det)
    dets = np.array(dets)
    minimum = dets.min()
    assert minimum > 0
    volume = weights @ dets[: len(q)].sum(axis=1)
    if mapped:
        from verify_mapped_vtk import volume as analytic_volume

        exact = analytic_volume(family, par)
    else:
        exact = expected_volume(family, par)
    error = abs(volume / exact - 1)
    assert error < (0.002 if n > nc else 0.035), (family, op, volume, exact)
    names = meta["boundary_ids"]
    ids = vtk_to_numpy(surf.GetCellData().GetArray("boundary_id"))
    assert set(ids) == set(names.values())

    if mapped:
        from verify_mapped_vtk import identities

        identities(family, par, xyz, sf, ids, names, cells, mesh, path)
        return dict(
            family=family,
            operation=op,
            vtk_type=int(typ),
            cells=len(cells),
            points=len(xyz),
            exterior_faces=len(sf),
            volume_mm3=volume,
            relative_volume_error=error,
            vtk_min_det=minimum,
            rule_points=len(w),
            markers=names,
        )

    def points(name):
        return xyz[np.unique(sf[ids == names[name]])]

    def radial(name, center, r):
        p = points(name)
        assert np.max(abs(np.linalg.norm(p[:, :2] - center, axis=1) - r)) < 1e-7, (name, r)

    if family == "cylinder":
        radial("rim", [0, 0], par["diameter"] / 2)
    if family in ("ct", "dct", "sent"):
        left = -par["width"] / 2 if family != "dct" else -par["diameter"] / 2 + par["chord_inset"]
        r = par["root_radius"]
        radial("notch.root", [left + par["notch_depth"] - r, 0], r)
        if family in ("ct", "dct"):
            for sign, name in ((1, "pin_plus"), (-1, "pin_minus")):
                radial(
                    name,
                    [left + par["pin_inset"], sign * par["pin_spacing"] / 2],
                    par["pin_radius"],
                )
        if family == "dct":
            radial("disk_rim", [0, 0], par["diameter"] / 2)
    if family == "scs":
        th = np.deg2rad(par["angle"])
        r = par["slot_radius"]
        delta = (2 * r + par["ligament"]) / (2 * np.cos(th))
        for sign, name in ((1, "left_slot"), (-1, "right_slot")):
            x = sign * par["overlap"] / 2
            radial(name + ".root", [x, x * np.tan(th) + sign * delta], r)
            p = points(name + ".flank")
            distance = (p[:, 1] - p[:, 0] * np.tan(th) - sign * delta) * np.cos(th)
            assert np.allclose(abs(distance), r)
    curved = 0
    if n > nc:
        for a, b, m in neighbor_edges:
            curved += int(
                (
                    np.linalg.norm(
                        xyz[cells[:, m]] - (xyz[cells[:, a]] + xyz[cells[:, b]]) / 2, axis=1
                    )
                    > 1e-7
                ).sum()
            )
        assert curved
    # Compare tangential feature-edge lengths at the front surface and planar bulk edges.
    front_z = xyz[:, 2].max()
    focus = [k for k in names if k.endswith(".root") or k in ("shoulder", "rim")]
    lengths = []
    for k in focus:
        for face in sf[ids == names[k], : 3 if tet else 4]:
            top = xyz[face][np.isclose(xyz[face, 2], front_z)]
            if len(top) == 2:
                lengths.append(np.linalg.norm(top[0] - top[1]))
    bulk = []
    for a, b, *_ in neighbor_edges:
        delta = xyz[cells[:, a]] - xyz[cells[:, b]]
        bulk.extend(np.linalg.norm(delta[np.isclose(delta[:, 2], 0)], axis=1))
    return dict(
        family=family,
        operation=op,
        vtk_type=int(typ),
        cells=len(cells),
        points=len(xyz),
        validated_exterior_faces=len(sf),
        connected_components=1,
        volume_mm3=volume,
        exact_volume_mm3=exact,
        relative_volume_error=error,
        vtk_min_det=minimum,
        gmsh_adaptive_min_det=meta["min_det_jac"],
        curved_edge_incidences=curved,
        median_feature_edge_mm=float(np.median(lengths)),
        median_planar_edge_mm=float(np.median(bulk)),
        rule_points=len(w),
        boundary_ids=names,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = []
    for mode in ("default", "override"):
        for bundle in sorted((root / mode).glob("*/*/mesh.json")):
            row = verify(bundle.parent)
            row["case"] = mode
            rows.append(row)
        for family in set(r["family"] for r in rows):
            a = read(root / mode / family / "hex8r/fitted.vtu")
            b = read(root / mode / family / "hex8f/fitted.vtu")
            for x, y in [
                (a.GetPoints().GetData(), b.GetPoints().GetData()),
                (a.GetCells().GetConnectivityArray(), b.GetCells().GetConnectivityArray()),
            ]:
                assert np.array_equal(vtk_to_numpy(x), vtk_to_numpy(y))
    assert len(rows) == 60
    (root / "verification.json").write_text(json.dumps(rows, indent=2))
    print(len(rows), "VTU pairs verified")
