# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read the Blender twill HDF5 fixture and compare to native fine-grid midpoint samples."""

import json
from pathlib import Path
import sys

import h5py
import numpy as np

from nw_microgen import generate_voxels, load_project
from nw_microgen.geometry.stochastic import build_generation_plan


def verify(bundle):
    spec = load_project(bundle / "resolved-project.yaml")
    sampling = spec.combo_voxel.subsamples_per_axis
    spacing = np.asarray(spec.voxel.spacing)
    with h5py.File(bundle / "sve.h5") as file:
        group = file["sve0/combo"]
        vf, pair, normal, kind = [group[name][:] for name in ("vol_frac", "pair", "normal", "kind")]
        label_rows = json.loads(group.attrs["labels_json"])
        assert label_rows == [
            {"id": i, "row": i - 1, "name": name}
            for i, name in enumerate(("MATRIX", "WARP", "WEFT"), 1)
        ]
        labels = np.array([row["id"] for row in label_rows])
        assert group.attrs["axis_order"] == "x,y,z"
        np.testing.assert_array_equal(group.attrs["voxel_spacing_zyx"], spacing[::-1])
        assert sampling == group.attrs["subsamples_per_axis"] == 4
        assert group.attrs["ell"] == 0.04
        np.testing.assert_array_equal(
            file["sve0/phase_id"][:], generate_voxels(spec).fields["role_id"]
        )
    nx, ny, nz = kind.shape
    assert (nx, ny, nz) == (16, 32, 8)
    fine = spec.model_copy(deep=True)
    fine.voxel.spacing = tuple(spacing / sampling)
    roles = (
        generate_voxels(fine)
        .fields["role_id"]
        .reshape(nx, sampling, ny, sampling, nz, sampling)
        .transpose(0, 2, 4, 1, 3, 5)
    )
    for label, fraction in zip(labels, vf):
        np.testing.assert_array_equal(fraction, (roles == label).mean(axis=(3, 4, 5)))
    np.testing.assert_array_equal(vf.sum(axis=0), np.ones(kind.shape, dtype=np.float32))
    rows = np.argsort(-vf, axis=0, kind="stable")
    pure = vf.max(axis=0) == 1
    np.testing.assert_array_equal(pair[0], labels[rows[0]])
    np.testing.assert_array_equal(pair[1], np.where(pure, pair[0], labels[rows[1]]))
    np.testing.assert_array_equal(
        kind, np.where(pure, 0, np.where(vf.min(axis=0) > spec.combo_voxel.multi_epsilon, 2, 1))
    )
    np.testing.assert_allclose(np.linalg.norm(normal, axis=0), ~pure, atol=1e-6)
    # Independent signed check: when endpoints along the reported global normal
    # straddle the two phases, the plus endpoint must be the majority.
    sampler = build_generation_plan(spec).sampler
    ijk = np.array(np.where((kind == 1) & (vf.min(axis=0) == 0)))
    center = (ijk + 0.5) * spacing[:, None]
    direction = normal[(slice(None), *ijk)]
    delta = direction * min(spacing) * 0.20
    plus = sampler.sample(*(center + delta)).role_id
    minus = sampler.sample(*(center - delta)).role_id
    majority, minority = pair[(slice(None), *ijk)]
    forward = (plus == majority) & (minus == minority)
    backward = (plus == minority) & (minus == majority)
    assert forward.sum() > 100 and not backward.any(), (forward.sum(), backward.sum())
    # Periodic images translate by a whole domain; neighbouring edge cell centres do not.
    for axis, L in enumerate((spec.domain.length, spec.domain.width)):
        offset = np.zeros((3, 1))
        offset[axis] = L
        np.testing.assert_array_equal(
            sampler.sample(*(center + offset)).role_id, sampler.sample(*center).role_id
        )
    assert np.any(vf[:, 0] != vf[:, -1])
    print(
        f"Verified {kind.size} coarse cells, {np.count_nonzero(~pure)} mixed, "
        f"{forward.sum()} signed normal crossings; role fractions {vf.mean(axis=(1, 2, 3))}"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
