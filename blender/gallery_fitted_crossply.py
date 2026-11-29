# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build the atlas cross-ply Tet4 comparison with an existing Gmsh executable.

Usage: python blender/gallery_fitted_crossply.py RESOLVED-PROJECT.yaml NEW_OUTPUT_DIR
Scope is the original flat UD / matrix / UD gallery specimen. This is an external
meshing demonstration; the Microgen capability registry does not dispatch Gmsh.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import meshio
import numpy as np

from nw_microgen import build_generation_plan, load_project


from nw_microgen.backends.fitted_stack import geo_for_stack


def validate(points, tets, fields, physical_ply, levels, width, length):
    ply = fields["ply_id"]
    np.testing.assert_array_equal(ply, physical_ply)
    corners = points[tets]
    determinants = np.linalg.det(corners[:, 1:] - corners[:, :1])
    assert np.all(determinants > 0)
    volumes = determinants / 6
    assert len(points) == len(np.unique(points, axis=0))
    for layer, (lo, hi) in enumerate(zip(levels, levels[1:])):
        selected = ply == layer
        assert selected.any()
        assert corners[selected, :, 2].min() >= lo - 1e-8
        assert corners[selected, :, 2].max() <= hi + 1e-8
        np.testing.assert_allclose(volumes[selected].sum(), length * width * (hi - lo), atol=1e-9)
    # Topological interface test. Every internal plane triangle must be owned
    # by two tetrahedra of the adjacent plies with precisely the same node IDs.
    local_faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    tris = np.sort(tets[:, local_faces].reshape(-1, 3), axis=1)
    owners = np.repeat(ply, 4)
    interfaces = []
    for i, z in enumerate(levels[1:-1]):
        on_plane = np.max(np.abs(points[tris, 2] - z), axis=1) < 1e-8
        tids, indices, counts = np.unique(
            tris[on_plane], axis=0, return_inverse=True, return_counts=True
        )
        assert len(tids) and np.all(counts == 2)
        pair = np.sort(owners[on_plane][np.argsort(indices)].reshape(-1, 2), axis=1)
        assert np.all(pair[:, 0] == i) and np.all(pair[:, 1] == i + 1)
        p = points[tids]
        area = float(
            np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
        )
        np.testing.assert_allclose(area, width * length, atol=1e-9)
        interfaces.append(dict(z_mm=float(z), shared_triangles=len(tids), area_mm2=area))
    # Verify periodic triangulation including connectivity, not just the corners.
    maps = {}
    for axis, L in enumerate((length, width)):
        source = np.flatnonzero(np.isclose(points[:, axis], 0, atol=1e-8))
        target = np.flatnonzero(np.isclose(points[:, axis], L, atol=1e-8))
        remaining = np.delete(points, axis, axis=1).round(8)

        def order(rows):
            return np.lexsort(remaining[rows].T)

        source, target = source[order(source)], target[order(target)]
        shift = np.eye(3)[axis] * L
        np.testing.assert_allclose(points[source] + shift, points[target], atol=1e-8)
        ids = np.full(len(points), -1)
        ids[source] = target
        low = tris[np.max(np.abs(points[tris, axis]), axis=1) < 1e-8]
        high = tris[np.max(np.abs(points[tris, axis] - L), axis=1) < 1e-8]
        assert set(map(tuple, np.sort(ids[low], axis=1))) == set(map(tuple, high))
        label = "xy"[axis]
        maps[label] = dict(
            node_pairs=len(source),
            triangle_pairs=len(low),
            repeat_vector_mm=shift.tolist(),
            source=source.tolist(),
            target=target.tolist(),
        )
    return dict(
        shared_points=len(points),
        tetrahedra=len(tets),
        minimum_signed_volume_mm3=float(volumes.min()),
        total_volume_mm3=float(volumes.sum()),
        internal_interfaces=interfaces,
        periodic_node_maps=maps,
    )


def build(project_file, output):
    gmsh = shutil.which("gmsh")
    if not gmsh:
        raise RuntimeError("This comparison needs an existing Gmsh executable on PATH")
    project = load_project(project_file)
    if project.domain.type != "flat" or [p.type for p in project.laminate.layers] != [
        "ud",
        "matrix",
        "ud",
    ]:
        raise ValueError("Expected the flat cross-ply UD / matrix / UD gallery project")
    levels = np.r_[0.0, np.cumsum([p.thickness for p in project.laminate.layers])]
    length, width = project.domain.length, project.domain.width
    output.mkdir(parents=True, exist_ok=False)
    geo = output / "cross-ply.geo"
    geo.write_text(geo_for_stack(length, width, levels))
    msh = output / "cross-ply.msh"
    run = subprocess.run(
        [gmsh, str(geo), "-3", "-nt", "1", "-nopopup", "-o", str(msh)],
        capture_output=True,
        text=True,
    )
    (output / "gmsh.log").write_text(run.stdout + run.stderr)
    if run.returncode or "Error   :" in run.stdout + run.stderr:
        raise RuntimeError(f"Gmsh reported a meshing failure. See {output / 'gmsh.log'}")
    mesh = meshio.read(msh)
    tets = mesh.cells_dict["tetra"]
    physical_ply = mesh.cell_data_dict["gmsh:physical"]["tetra"] - 1
    points = mesh.points
    centroids = points[tets].mean(axis=1)
    fields = build_generation_plan(project).sampler.sample(*centroids.T).as_dict()
    report = validate(points, tets, fields, physical_ply, levels, width, length)
    path = output / "cross-ply-fitted.vtu"
    meshio.write(
        path, meshio.Mesh(points, [("tetra", tets)], cell_data={k: [v] for k, v in fields.items()})
    )
    # Read the deliverable again instead of relying on pre-write field ordering.
    actual = meshio.read(path)
    np.testing.assert_array_equal(actual.cells_dict["tetra"], tets)
    for name, field in fields.items():
        np.testing.assert_array_equal(actual.cell_data_dict[name]["tetra"], field)
    shutil.copyfile(project_file, output / "resolved-project.yaml")
    version = subprocess.run([gmsh, "-version"], capture_output=True, text=True, check=True)
    report.update(
        generator="Gmsh OpenCASCADE conforming linear Tet4",
        gmsh_version=(version.stdout + version.stderr).strip(),
        units=project.units,
        project_sha256=sha256(project_file.read_bytes()).hexdigest(),
        vtu_sha256=sha256(path.read_bytes()).hexdigest(),
        fields=list(fields),
        comparison="External ply-interface-conforming cross-ply demonstration; orientation and labels sampled from the native Microgen project.",
    )
    (output / "fitted-metadata.json").write_text(json.dumps(report, indent=2))
    print(path, report["tetrahedra"], report["shared_points"], report["internal_interfaces"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project_file", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.project_file.resolve(), args.output.resolve())
