# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent geometric and crack-topology checks using VTK's own connectivity."""

import json
from pathlib import Path
from math import pi, radians
import sys
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy


def volume(f, p):
    if f == "forma03":
        return (p["width"] * p["length"] - pi * p["radius"] ** 2) * p["thickness"]
    if f == "ssnv112":
        return pi * (p["outer"] ** 2 - p["inner"] ** 2) * p["length"]
    if f == "forma08":
        return p["length"] * p["width"] * p["height"]
    if f == "sslp322":
        return (160 - 3 * pi * p["radius"] ** 2) * p["thickness"]
    if f == "slit-core":
        return p["length"] ** 2 * p["thickness"]
    if f == "curved-laminate":
        return (
            p["width"]
            * p["thickness"]
            * (
                p["arm_a"]
                + p["arm_b"]
                + (p["inner"] + p["thickness"] / 2) * radians(180 - p["included"])
            )
        )
    return (
        pi
        * (p["radius"] ** 2 - (p["radius"] - p["thickness"]) ** 2)
        * (p["arm_a"] + p["arm_b"] + p["bend_radius"] * radians(p["sweep"]))
    )


def identities(f, p, xyz, sf, ids, names, cells, mesh, path):
    def nodes(name):
        return np.unique(sf[ids == names[name]])

    _, counts = np.unique(xyz.round(8), axis=0, return_counts=True)
    if "crack_plus" in names:
        a, b = nodes("crack_plus"), nodes("crack_minus")

        def cloud(idx):
            return set(map(tuple, xyz[idx].round(8)))

        assert cloud(a) == cloud(b)
        axis = {"slit-core": 0, "forma08": 0, "sslp322": 1}[f]
        tip = 0 if f == "slit-core" else p["starter"]
        shared = np.intersect1d(a, b)
        assert len(shared) > 1 and np.array_equal(shared, a[np.isclose(xyz[a, axis], tip)])
        assert np.sum(counts == 2) == len(a) - len(shared) and counts.max() == 2

        def lattice(name):
            faces = sf[ids == names[name]]
            return {tuple(sorted(cloud(face))) for face in faces}

        assert lattice("crack_plus") == lattice("crack_minus")
    else:
        assert counts.max() == 1
    if f == "slit-core":
        reg = vtk_to_numpy(mesh.GetCellData().GetArray("core_region_id")).astype(bool)
        bulk = vtk_to_numpy(mesh.GetCellData().GetArray("bulk_material_id"))
        v = xyz[cells]
        lo = np.array([0, -p["hy"] / 2, 0])
        hi = np.array([p["hx"], p["hy"] / 2, p["thickness"]])
        assert np.array_equal(reg, np.all((v >= lo - 1e-8) & (v <= hi + 1e-8), axis=(1, 2)))
        assert np.all(bulk[~reg] == p["bulk_id"]) and np.all(bulk[reg] == -1)
        assert len(set(np.diff(np.sort(np.unique(v[reg, :, 2].round(8)))).round(6))) == 1
    if f == "curved-laminate":
        fields = mesh.GetCellData()
        t, w, n = (
            vtk_to_numpy(fields.GetArray(k)) for k in ["tangent", "width_direction", "normal"]
        )
        assert np.allclose(np.cross(t, w), n) and np.allclose(np.linalg.norm(t, axis=1), 1)
        bounds = np.fromstring(p["sections"], sep=",")
        q = vtk_to_numpy(fields.GetArray("section_coordinates_mm"))
        groups = vtk_to_numpy(fields.GetArray("section_id"))
        assert np.array_equal(groups, np.searchsorted(bounds[1:], q[:, 2] / p["thickness"]))
    if f == "forma08" and p["group_interface"]:
        from verify_coupon_vtk import read

        g = read(path / "interface.vtu")
        faces = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(g.GetNumberOfCells(), -1)
        assert (
            len(faces) > 0
            and np.allclose(xyz[faces, 2], 0)
            and xyz[faces, 0].min() >= p["starter"] - 1e-8
        )
    if f == "sslp322":
        for i, y in enumerate([2.75, 4.75, 6.75]):
            assert np.allclose(
                np.linalg.norm(xyz[nodes(f"hole_{i + 1}"), :2] - [6, y], axis=1), p["radius"]
            )


if __name__ == "__main__":
    from verify_coupon_vtk import verify

    root = Path(sys.argv[1])
    rows = []
    for path in sorted(
        p for mode in ("default", "override") for p in (root / mode).glob("*/*/mesh.json")
    ):
        row = verify(path.parent)
        row["case"] = path.parents[2].name
        rows.append(row)
    assert {(r["family"], r["operation"]) for r in rows if r["case"] == "default"} == {
        (r["family"], r["operation"]) for r in rows if r["case"] == "override"
    }
    assert len(rows) == 62
    (root / "verification.json").write_text(json.dumps(rows, indent=2))
    print(len(rows), "independent VTK audits")
