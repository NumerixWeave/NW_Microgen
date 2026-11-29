# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent geometry and field checks. Run with ParaView's pvpython --no-mpi."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_tess(path):
    """Read only unweighted Neper seed coordinates and the native passive Rodrigues table."""
    lines = [line.strip() for line in path.read_text().splitlines()]
    n = int(lines[lines.index("**cell") + 1])
    start = lines.index("*seed") + 1
    rows = np.array([[float(x) for x in line.split()] for line in lines[start : start + n]])
    if rows.shape != (n, 5) or np.any(rows[:, 4] != 0):
        raise ValueError("Reference oracle requires unweighted 3D Neper seeds")
    ids = rows[:, 0].astype(int)
    np.testing.assert_array_equal(ids, np.arange(1, n + 1))
    start = lines.index("*ori") + 1
    if lines[start] != "rodrigues:passive":
        raise ValueError("Reference oracle requires native rodrigues:passive orientations")
    orientations = np.array(
        [[float(x) for x in line.split()] for line in lines[start + 1 : start + 1 + n]]
    )
    if orientations.shape != (n, 3) or not np.isfinite(orientations).all():
        raise ValueError("Invalid native Neper orientations")
    return rows[:, 1:4], orientations, lines[lines.index("*crysym") + 1]


def helix_distance(points, R, H, segments=512):
    """Distance to the one-turn cutter, extended 0.45 radians beyond each end plane."""
    t = np.linspace(-0.45 / (2 * np.pi), 1 + 0.45 / (2 * np.pi), segments + 1)
    curve = np.column_stack(
        (R * (1 + np.cos(2 * np.pi * t)), R * (1 + np.sin(2 * np.pi * t)), H * t)
    )
    chords = np.diff(curve, axis=0)
    norms = np.sum(chords * chords, axis=1)
    values = []
    for start in range(0, len(points), 192):
        delta = points[start : start + 192, None, :] - curve[None, :-1, :]
        u = np.clip(np.einsum("nki,ki->nk", delta, chords) / norms, 0, 1)
        deviation = delta - u[:, :, None] * chords
        values.extend(np.sqrt(np.einsum("nki,nki->nk", deviation, deviation).min(axis=1)))
    return np.array(values)


def grain_agreement(points, actual, seeds):
    count = tied = 0
    for start in range(0, len(points), 1024):
        p = points[start : start + 1024]
        dist2 = np.sum((p[:, None, :] - seeds[None, :, :]) ** 2, axis=-1)
        nearest = np.argmin(dist2, axis=1)
        smallest = np.partition(dist2, 1, axis=1)[:, :2]
        # Exclude points on ties at the precision of the text seed coordinates.
        distinct = np.abs(smallest[:, 1] - smallest[:, 0]) > 1e-9 * max(
            float(np.ptp(seeds, axis=0).max()) ** 2, 1e-12
        )
        np.testing.assert_array_equal(
            actual[start : start + len(p)][distinct], nearest[distinct] + 1
        )
        count += int(np.count_nonzero(distinct))
        tied += int(np.count_nonzero(~distinct))
    return count, tied


def check_tube(locate, args):
    R, ri, H, a = (
        float(args[k]) for k in ("outer_radius", "inner_radius", "height", "notch_radius")
    )
    if not 0 < a < R - ri or not 0 < ri < R or H <= 0:
        raise ValueError("Reference tube must have a blind groove shallower than its wall")

    def cylindrical(r, t, z):
        return np.column_stack((R + r * np.cos(t), R + r * np.sin(t), z))

    z = H * np.linspace(0.065, 0.935, 37)
    t = 2 * np.pi * z / H
    gap = min(a * 0.23, (R - ri - a) * 0.30, ri * 0.25)
    # Sample both sides of each analytic surface at clear offsets. An outside
    # point on the helical centreline alone would also pass on an ungrooved tube.
    groups = {
        "bore_empty": (False, cylindrical(ri - gap, t + np.pi, z)),
        "bore_neighbor_solid": (True, cylindrical(ri + gap, t + np.pi, z)),
        "outer_exterior": (False, cylindrical(R + gap, t + np.pi, z)),
        "outer_neighbor_solid": (True, cylindrical(R - gap, t + np.pi, z)),
        "helical_groove_empty": (False, cylindrical(R - a + gap, t, z)),
        "groove_floor_neighbor_solid": (True, cylindrical(R - a - gap, t, z)),
        "same_radius_opposite_groove_solid": (True, cylindrical(R - a + gap, t + np.pi, z)),
        "below_end_empty": (False, cylindrical((R + ri) / 2, t, z * 0 - gap)),
        "above_end_empty": (False, cylindrical((R + ri) / 2, t, z * 0 + H + gap)),
    }
    material_samples = []
    for name, (solid, pts) in groups.items():
        mask = locate(pts) >= 0
        if np.any(mask != solid):
            i = np.flatnonzero(mask != solid)[0]
            raise ValueError(
                f"{name}: {np.sum(mask != solid)}/{len(pts)} incorrect, first at {pts[i]}"
            )
        if solid:
            material_samples.extend(pts)
    # Probe the entire XY footprint at multiple heights, away from discretized
    # surfaces. Include groove shoulders at the same radius as neighbouring solid.
    rng = np.random.default_rng(1549)
    points = cylindrical(
        rng.uniform(max(0, ri - 2 * gap), R + 2 * gap, 3200),
        rng.uniform(0, 2 * np.pi, 3200),
        rng.uniform(0.015 * H, 0.985 * H, 3200),
    )
    r = np.linalg.norm(points[:, :2] - R, axis=1)
    distance = helix_distance(points, R, H)
    guard = min(0.13 * a, 0.1 * (R - ri - a))
    arc_error = R * (1 - np.cos((np.pi + 0.45) / 512))
    clear = (
        (np.abs(r - R) > guard)
        & (np.abs(r - ri) > guard)
        & (np.abs(distance - a) > guard + arc_error)
    )
    expected = (r < R) & (r > ri) & (distance > a)
    actual = locate(points[clear]) >= 0
    if not np.array_equal(actual, expected[clear]):
        bad = points[clear][actual != expected[clear]]
        raise ValueError(
            f"Analytic tube/helix occupancy mismatch at {len(bad)} guarded probes, first at {bad[0]}"
        )
    material_samples.extend(points[clear & expected])
    return dict(
        targeted_probes={k: len(v[1]) for k, v in groups.items()},
        randomized_kept=int(clear.sum()),
        randomized_solid=int((expected & clear).sum()),
        randomized_groove_void_inside_annulus=int(
            ((r > ri) & (r < R) & (distance < a) & clear).sum()
        ),
        randomized_excluded_near_surface=int((~clear).sum()),
        randomized_surface_guard_mm=float(guard),
        helix_polyline_error_bound_mm=float(arc_error),
    ), np.asarray(material_samples)


def make_locator(grid, nodes, cells):
    """Use VTK to find candidates, then test the quadratic isoparametric coordinates.

    vtkStaticCellLocator.FindCell can accept a nearby cell just outside its
    reference tetrahedron. The fallback searches the point neighbourhood in
    the same VTK locator and resolves the true owning cell at a tighter tolerance.
    """
    from vtkmodules.vtkCommonCore import vtkIdList
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

    locator = vtkStaticCellLocator()
    locator.SetDataSet(grid)
    locator.BuildLocator()
    edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
    a, b = edges.T
    reference_grad = np.vstack((-np.ones(3), np.eye(3)))
    refgrad_edges = reference_grad[a], reference_grad[b]
    coords = nodes[cells]
    span = np.max(np.ptp(nodes, axis=0))
    tol = span * 1e-10
    # Corner-linear map plus six edge displacements times 4*L_i*L_j.
    mid = coords[:, 4:] - (coords[:, a] + coords[:, b]) / 2
    linear = np.transpose(coords[:, 1:4] - coords[:, :1], (0, 2, 1))
    inverses = np.linalg.inv(linear)
    straight = np.max(np.abs(mid), axis=(1, 2)) <= tol

    def inside(idx, p):
        delta = p - coords[idx, 0]
        xyz = inverses[idx] @ delta
        for _ in range(9):
            L = np.r_[1 - xyz.sum(), xyz]
            if straight[idx]:
                return bool(L.min() >= -1e-9)
            residual = linear[idx] @ xyz + 4 * (L[a] * L[b]) @ mid[idx] - delta
            if np.max(np.abs(residual)) < tol:
                return bool(L.min() >= -1e-9)
            deriv = 4 * (L[a, None] * refgrad_edges[1] + L[b, None] * refgrad_edges[0])
            xyz -= np.linalg.solve(linear[idx] + mid[idx].T @ deriv, residual)
        return False

    def locate(points):
        found = np.full(len(points), -1, dtype=int)
        candidates = vtkIdList()
        for i, p in enumerate(points):
            idx = locator.FindCell(p)
            if idx >= 0 and inside(idx, p):
                found[i] = idx
                continue
            candidates.Reset()
            bounds = np.column_stack((p - tol, p + tol)).ravel()
            locator.FindCellsWithinBounds(bounds, candidates)
            for j in range(candidates.GetNumberOfIds()):
                idx = candidates.GetId(j)
                if inside(idx, p):
                    found[i] = idx
                    break
        return found

    return locate


def verify(directory):
    from paraview import servermanager, simple
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkVersion

    path = directory / "fitted.vtu"
    job = json.loads((directory / "request.json").read_text())
    meta = json.loads((directory / "mesh.json").read_text())
    reader = simple.XMLUnstructuredGridReader(FileName=[str(path.resolve())])
    reader.CellArrayStatus = reader.CellArrayStatus.Available
    try:
        reader.UpdatePipeline()
        grid = servermanager.Fetch(reader)
        if grid.GetNumberOfCells() == 0:
            raise ValueError("Empty VTK unstructured grid")
        types = vtk_to_numpy(grid.GetCellTypesArray())
        np.testing.assert_array_equal(np.unique(types), [24])
        data = grid.GetCellData()
        fields = {
            data.GetArrayName(i): vtk_to_numpy(data.GetArray(i))
            for i in range(data.GetNumberOfArrays())
        }
        nodes = vtk_to_numpy(grid.GetPoints().GetData())
        cells = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1, 10)
        locate = make_locator(grid, nodes, cells)
        bounds = np.array(grid.GetBounds()).reshape(3, 2)
        assert np.all(np.isfinite(nodes))
        report = dict(
            preset=job["preset"],
            cells=len(cells),
            points=len(nodes),
            vtk_version=vtkVersion.GetVTKVersion(),
            units=meta["units"],
            bounds=bounds.tolist(),
            cell_arrays=list(fields),
            vtu_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            vtk_cell_type=24,
        )
        expected_units = "unit cell" if job["preset"] == "laminate.oblique.v1" else "mm"
        if meta["units"] != expected_units:
            raise ValueError(f"Geometric oracle requires units {expected_units!r}")
        args = job["parameters"]
        if job["preset"] in ("cross-ply.v1", "angle-ply.v1"):
            np.testing.assert_allclose(bounds, [[0, 2], [0, 2], [0, 0.625]], atol=1e-8)
            angle = float(args.get("angle_deg", 0))
            angles = [0, 90] if job["preset"] == "cross-ply.v1" else [angle, -angle]
            rng = np.random.default_rng(713)
            points = rng.uniform([0.01, 0.01, 0.001], [1.99, 1.99, 0.624], size=(761, 3))
            selected = locate(points)
            assert np.all(selected >= 0)
            expected = np.searchsorted([0.25, 0.375], points[:, 2])
            np.testing.assert_array_equal(fields["ply_id"][selected], expected)
            np.testing.assert_array_equal(
                fields["material_id"][selected], np.where(expected == 1, 1, 2)
            )
            np.testing.assert_array_equal(
                fields["role_id"][selected], np.where(expected == 1, 5, 4)
            )
            for layer, degrees in zip((0, 2), angles):
                direction = [np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees)), 0]
                np.testing.assert_allclose(
                    fields["orientation_e1"][selected[expected == layer]] @ direction, 1, atol=1e-6
                )
            assert not fields["orientation_e1"][selected[expected == 1]].any()
            report["located_stack_probes"] = len(points)
        elif job["preset"] == "laminate.oblique.v1":
            np.testing.assert_allclose(bounds, [[0, 1]] * 3, atol=1e-8)
            fraction, offset = args["phase_fraction"], args["offset"]
            points = np.random.default_rng(275).uniform(0.002, 0.998, (1003, 3))
            selected = locate(points)
            assert np.all(selected >= 0)
            expected = np.where((points[:, 0] + points[:, 1] + offset) % 1 < fraction, 1, 2)
            np.testing.assert_array_equal(fields["material_id"][selected], expected)
            phi = (nodes[:, 0] + nodes[:, 1] + offset)[cells]
            base = np.floor(phi[:, :4].mean(axis=1))
            phase_a = fields["material_id"] == 1
            # All ten geometry nodes must belong to their element's unwrapped slab.
            lo = base + np.where(phase_a, 0, fraction)
            hi = base + np.where(phase_a, fraction, 1)
            assert np.all(phi.min(axis=1) >= lo - 1e-8) and np.all(phi.max(axis=1) <= hi + 1e-8)
            report["located_phase_probes"] = len(points)
            report["elements_with_ten_nodes_in_phase_slab"] = len(cells)
        else:
            seeds, rods, sym = read_tess(directory / "grains.tess")
            grain = fields["grain_id"]
            np.testing.assert_array_equal(fields["material_id"], np.ones(len(cells)))
            assert np.all((grain >= 1) & (grain <= len(seeds)))
            assert len(np.unique(grain)) >= 2
            np.testing.assert_allclose(
                fields["orientation_rodrigues_passive"], rods[grain - 1], atol=2e-7
            )
            np.testing.assert_array_equal(fields["orientation_id"], grain)
            if meta["crystal_symmetry"] != sym or meta["orientation"] != "Neper rodrigues:passive":
                raise ValueError("Mesh orientation metadata does not match the source tessellation")
            np.testing.assert_array_equal(np.unique(grain), meta["realized_grain_ids"])
            # Actual quadratic mapping at reference centroid (corners -1/8, midsides +1/4).
            centres = nodes[cells[:, 4:]].sum(axis=1) / 4 - nodes[cells[:, :4]].sum(axis=1) / 8
            ncenters, ties = grain_agreement(centres, grain, seeds)
            if job["preset"] == "tube.neper.v1":
                # On a curved surface the control-point bounding box can differ
                # slightly from its CAD extremum. Report bounds and test by occupancy.
                report["tube"], points = check_tube(locate, args)
            elif job["preset"] == "grains.neper.v1":
                side = float(args["length"])
                np.testing.assert_allclose(bounds, np.array([[0, side]] * 3), atol=1e-7)
                points = np.random.default_rng(925).uniform(0.005 * side, 0.995 * side, (1003, 3))
                outside = np.full((6, 3), side / 2)
                for i in range(3):
                    outside[2 * i, i] = -0.025 * side
                    outside[2 * i + 1, i] = 1.025 * side
                assert np.all(locate(outside) < 0)
                report["cube_exterior_probes"] = len(outside)
            else:
                raise ValueError(f"Unknown geometry {job['preset']}")
            selected = locate(points)
            assert np.all(selected >= 0)
            n, t = grain_agreement(points, grain[selected], seeds)
            report["grain_checks"] = dict(
                native_seed_count=len(seeds),
                represented_ids=np.unique(grain).tolist(),
                crystal_symmetry=sym,
                orientation_convention="rodrigues:passive",
                verified_orientation_rows=len(cells),
                grain_centres_compared=ncenters,
                grain_centres_tied=ties,
                located_points_compared=n,
                located_ties=t,
            )
        return report
    finally:
        simple.Delete(reader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="Optional new readback report JSON")
    args = parser.parse_args()
    result = json.dumps(verify(args.directory.resolve()), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as f:
            f.write(result + "\n")
    print(result)
