# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read exported volume connectivity with meshio in the worker's environment."""

import sys
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import meshio
import numpy as np
import yaml


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def companion(bundle, work, worker):
    """Reconstruct the native SVE0 project, including its derived seed."""
    with h5py.File(bundle / "sve.h5") as f:
        group = f["sve0"]
        seed = int(group.attrs["seed"])
        role = group["phase_id"][:]
        spacing = np.array(group.attrs["voxel_spacing_zyx"])[::-1]
    project = yaml.safe_load((bundle / "resolved-project.yaml").read_text())
    project["seed"] = seed
    config = work / "sve0-project.yaml"
    config.write_text(yaml.safe_dump(project))
    out = work / "native-sve0"
    subprocess.run(
        [str(worker), "generate", str(config), "-o", str(out)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with np.load(out / "rve-voxels.npz") as z:
        np.testing.assert_array_equal(z["field__role_id"], role)
        np.testing.assert_allclose(z["grid_spacing"], spacing)
    return out, dict(
        sve="sve0",
        realization_seed=seed,
        shape=list(role.shape),
        hdf5_sha256=digest(bundle / "sve.h5"),
        all_native_voxel_roles_match=True,
    )


def prepare(bundle, work, worker):
    work.mkdir(parents=True, exist_ok=True)
    h5_source = bundle / "sve.h5"
    h5_info = None
    if (bundle / "sve.h5").is_file():
        bundle, h5_info = companion(bundle, work, worker)
    vtu = bundle / "rve-mesh.vtu"
    mesh = meshio.read(vtu)
    if len(mesh.cells) != 1 or mesh.cells[0].type != "hexahedron":
        raise ValueError(f"Expected a homogeneous linear Hex8 VTU at {vtu}")
    points, cells = mesh.points, mesh.cells[0].data
    if cells.shape[1] != 8 or cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("Invalid Hex8 connectivity")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Expected shared, unique point coordinates")
    fields = {k: v[0] for k, v in mesh.cell_data.items()}
    with np.load(bundle / "rve-mesh.npz") as z:
        mesh_meta = json.loads(str(z["metadata_json"]))
        np.testing.assert_array_equal(z["cells"], cells)
        np.testing.assert_allclose(z["points"], points, atol=1e-8)
        for k, field in fields.items():
            np.testing.assert_allclose(z["cell__" + k], field, atol=1e-7)
    corners = points[cells]
    # Isoparametric Jacobian at each element centre, with local [0,1]^3 coordinates.
    dxi = (corners[:, [1, 2, 5, 6]] - corners[:, [0, 3, 4, 7]]).mean(axis=1)
    deta = (corners[:, [3, 2, 7, 6]] - corners[:, [0, 1, 4, 5]]).mean(axis=1)
    dzeta = (corners[:, 4:] - corners[:, :4]).mean(axis=1)
    det = np.linalg.det(np.stack([dxi, deta, dzeta], axis=1))
    if not np.all(det > 0):
        raise ValueError("Nonpositive centre Jacobian in exported elements")
    with np.load(bundle / "rve-voxels.npz") as z:
        volume_meta = json.loads(str(z["metadata_json"]))
        config_key = "project" if "project" in volume_meta else "parameters"
        if mesh_meta[config_key] != volume_meta[config_key]:
            raise ValueError("Mesh and volume source configurations differ")
        dims = z["grid_shape"]
        spacing = z["grid_spacing"]
        origin = z["grid_origin"]
        relative = (corners.mean(axis=1) - origin) / spacing
        ijk = np.floor(relative).astype(int)
        if (ijk < 0).any() or (ijk >= dims).any():
            raise ValueError("Mesh cells outside voxel sampling grid")
        aligned = bool(
            len(cells) == np.prod(dims)
            and np.allclose(relative, ijk + 0.5, rtol=0, atol=1e-6)
            and np.allclose(
                (corners - origin) / spacing,
                np.rint((corners - origin) / spacing),
                rtol=0,
                atol=1e-6,
            )
        )
        if aligned:
            for k in fields:
                np.testing.assert_allclose(fields[k], z["field__" + k][tuple(ijk.T)], atol=1e-7)
        if h5_info:
            if not aligned:
                raise ValueError("SVE and mesh grids differ")
            with h5py.File(h5_source) as f:
                group = f["sve0"]
                np.testing.assert_array_equal(fields["role_id"], group["phase_id"][:][tuple(ijk.T)])
                if "combo" in group:
                    fields["minority_total"] = (1 - group["combo/vol_frac"][:].max(axis=0))[
                        tuple(ijk.T)
                    ]
            h5_info["all_hex_role_ids_match"] = True
    info = dict(
        element_type="VTK_HEXAHEDRON",
        elements=len(cells),
        points=len(points),
        vtu_sha256=digest(vtu),
        native_sidecar_verified=True,
        minimum_center_jacobian=float(det.min()),
        voxel_grid_aligned=aligned,
        native_cell_fields=list(mesh.cell_data),
        native_cell_matched_to_image=aligned,
        sve_companion=h5_info,
    )
    np.savez_compressed(
        work / "mesh-view.npz",
        points=points,
        cells=cells,
        **{"field__" + k: v for k, v in fields.items()},
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name in ("rve-mesh.vtu", "rve-voxels.npz"):
        entry = next(r for r in manifest["artifacts"] if r["path"] == name)
        if digest(bundle / name) != entry["sha256"]:
            raise ValueError(f"Source manifest digest differs for {name}")
    info["native_project_and_manifest_match"] = True
    return info


if __name__ == "__main__":
    if sys.argv[1:2] in (["--fitted"], ["--spheres"]):
        tet = meshio.read(sys.argv[2])
        kind = "tetra10" if "tetra10" in tet.cells_dict else "tetra"
        cells = tet.cells_dict[kind]
        fields = {k: v[kind] for k, v in tet.cell_data_dict.items()}
        markers = {}
        if sys.argv[1] == "--spheres":
            surface = meshio.read(Path(sys.argv[2]).with_name("particle-surfaces.vtu"))
            markers["wall_faces"] = surface.point_data["volume_node_id"][
                surface.cells_dict["triangle6"]
            ]
            markers["wall_colors"] = surface.cell_data_dict["family_id"]["triangle6"] + 1
        np.savez_compressed(
            sys.argv[3],
            **markers,
            points=tet.points,
            cells=cells,
            **{"field__" + k: v for k, v in fields.items()},
        )
        sys.exit(0)
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("worker", type=Path)
    opt = parser.parse_args()
    print(json.dumps(prepare(opt.bundle, opt.work, opt.worker)))
