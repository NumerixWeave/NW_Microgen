# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent ParaView/VTK readback for fitted spheres and marked cavity walls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_fitted_paraview import make_locator  # noqa: E402


def read(path, expected, n):
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    types = vtk_to_numpy(grid.GetCellTypesArray())
    np.testing.assert_array_equal(np.unique(types), [expected])
    nodes = vtk_to_numpy(grid.GetPoints().GetData())
    cells = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1, n)
    arrays = grid.GetCellData()
    fields = {
        arrays.GetArrayName(i): vtk_to_numpy(arrays.GetArray(i))
        for i in range(arrays.GetNumberOfArrays())
    }
    return grid, nodes, cells, fields


def verify(root):
    meta = json.loads((root / "mesh.json").read_text())
    void = meta["geometry"] == "spheres.void.v1"
    grid, nodes, cells, data = read(root / "fitted.vtu", 24, 10)
    surf, sp, tri, sd = read(root / "particle-surfaces.vtu", 22, 6)
    source = vtk_to_numpy(surf.GetPointData().GetArray("volume_node_id"))
    np.testing.assert_array_equal(sp, nodes[source])
    ready = int(meta["rve_ready"])
    for arrays in (data, sd):
        assert np.all(arrays["rve_ready"] == ready)
        assert np.all(arrays["NOT_PERIODIC_NOT_RVE_READY"] == 1 - ready)
    locate = make_locator(grid, nodes, cells)
    spheres = meta["packing"]["particles"]
    probes = list(np.random.default_rng(9982).uniform(0.001, 0.999, (1200, 3)))
    seam = []
    for p in spheres:
        c = np.array(p["center"])
        r = p["radius"]
        probes.append(c)
        for direction in np.eye(3):
            for f in (0.7, 1.3):
                probes.append((c + direction * f * r) % 1)
        for axis in range(3):
            if min(c[axis], 1 - c[axis]) < r:
                for side in (1e-5, 1 - 1e-5):
                    pos = c.copy()
                    pos[axis] = side
                    seam.append(pos)
        marked = np.unique(tri[sd["instance_id"] == p["instance_id"]])
        assert len(marked) > 0
        delta = sp[marked] - c
        delta -= np.rint(delta)
        np.testing.assert_allclose(np.linalg.norm(delta, axis=1), r, atol=1e-7)
    xyz = np.array(probes + seam)
    gap = np.full(len(xyz), np.inf)
    expected = np.zeros(len(xyz), int)
    for p in spheres:
        d = xyz - p["center"]
        d -= np.rint(d)
        dr = np.linalg.norm(d, axis=1) - p["radius"]
        gap = np.minimum(gap, abs(dr))
        expected[dr < 0] = p["instance_id"]
    kept = gap > 5e-4
    found = locate(xyz[kept])
    wanted = expected[kept]
    if void:
        assert np.all(data["material_id"] == 1) and np.all(data["instance_id"] == 0)
        np.testing.assert_array_equal(found < 0, wanted > 0)
    else:
        assert np.all(found >= 0)
        np.testing.assert_array_equal(data["instance_id"][found], wanted)
    assert all(kept[len(probes) :]) and np.all(expected[len(probes) :] > 0)
    nmap = 0
    if ready:
        pairs = np.load(root / "periodic-pairs.npz", allow_pickle=False)
        for axis, k in enumerate("xyz"):
            low, high = pairs[k].T
            np.testing.assert_allclose(nodes[low] + np.eye(3)[axis], nodes[high], atol=1e-9, rtol=0)
            assert len(np.unique(low)) == len(low) == len(np.unique(high))
            nmap += len(low)
    return dict(
        volume_cell_type=24,
        marker_cell_type=22,
        elements=len(cells),
        marker_faces=len(tri),
        vtk_probes=int(sum(kept)),
        probes_inside_analytic_spheres=int(sum(wanted > 0)),
        seam_opening_probes=len(seam),
        periodic_node_pairs=nmap,
        near_interface_guard=0.0005,
        vtu_sha256=sha256((root / "fitted.vtu").read_bytes()).hexdigest(),
    )


def compare_replay(root, replay):
    a, b = [json.loads((d / "mesh.json").read_text()) for d in (root, replay)]
    for key in ("packing", "rve_ready", "pairing_verified", "geometry", "surface_size_targets"):
        if a[key] != b[key]:
            raise ValueError(f"Replay mismatch in {key}")
    report = {}
    for f, kind, n in [("fitted.vtu", 24, 10), ("particle-surfaces.vtu", 22, 6)]:
        _, p, c, d = read(root / f, kind, n)
        _, q, k, e = read(replay / f, kind, n)
        np.testing.assert_array_equal(c, k)
        for key in d:
            np.testing.assert_array_equal(d[key], e[key])
        identical = (root / f).read_bytes() == (replay / f).read_bytes()
        delta = float(np.linalg.norm(p - q, axis=1).max())
        if a["rve_ready"] and delta > 1e-12:
            raise ValueError(f"Strict fixture replay moved a node by {delta:g} cell edges")
        report[f] = dict(
            byte_identical=identical,
            max_coordinate_delta_cell_edges=delta,
            identical_connectivity_and_fields=True,
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--compare", type=Path)
    args = ap.parse_args()
    print(
        json.dumps(
            compare_replay(args.bundle, args.compare) if args.compare else verify(args.bundle),
            indent=2,
        )
    )
